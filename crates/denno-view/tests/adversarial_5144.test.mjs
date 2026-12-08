// task 5144: denno-view の非ゲーム系モジュールの敵対的入力の回帰テスト。
//
// 見ているもの:
//   1. createMapState.onFrame は layer が負 / 非整数 / 非有限のフレームを
//      例外を投げずに捨てる (st.*[-1] を叩いて落ちない)。正しい layer は通す。
//   2. RoleAct の roles に __proto__ / constructor が混ざっても
//      Object.prototype を汚さず、既知の 5 キーだけを取り込む。
//   3. nodes2d の DSL は __proto__ / constructor を型名・関数名として
//      引いて TypeError にせず、DslError で拒否する。
//   4. createSseParser は区切り (空行) の無いままバッファが上限を超えたら
//      捨てる (メモリを青天井にしない)。
//   5. src/*.mjs に外部ネットワーク URL のリテラルが無い。
//
// 決定論的。時刻・乱数・ネットワークには触らない。
import test from 'node:test';
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import { createMapState } from '../src/view2d.mjs';
import { buildTree, parseDsl, runDsl, DslError } from '../src/nodes2d.mjs';
import { createSseParser } from '../src/chat.mjs';

const SHAPE = {
  layers: 4,
  n_expert: 8,
  n_expert_used: 2,
  n_hc: 2,
  n_embd: 16,
  layer_kinds: ['attn', 'gdn', 'gdn', 'gdn'],
};

const BAD_LAYERS = [-1, -5, -0.5, -1.9, 0.5, 1.5, NaN, Infinity, -Infinity, 'x', null, undefined];

test('createMapState: 壊れた layer は例外を投げず false で捨てる', () => {
  const st = createMapState(SHAPE);
  const kinds = ['RouterTopK', 'RoleAct', 'LayerAct', 'ExpertResidency', 'ExpertSkip'];
  for (const kind of kinds) {
    for (const layer of BAD_LAYERS) {
      let r;
      assert.doesNotThrow(() => { r = st.onFrame({ kind, layer, experts: [0], weights: [1], roles: { attn: 1 }, vram: [0], idx: [0], val: [1] }); },
        kind + ' layer=' + String(layer));
      assert.equal(r, false, kind + ' layer=' + String(layer) + ' は捨てる');
    }
  }
  // 1 枚も取り込んでいないので状態は初期のまま。
  assert.equal(st.frames, 0);
  assert.equal(st.token, 0);
  assert.equal(st.role[0].attn, 0);
});

test('createMapState: 0..layers-1 の整数 layer は今まで通り通す', () => {
  const st = createMapState(SHAPE);
  assert.equal(st.onFrame({ kind: 'RouterTopK', layer: 0, experts: [1], weights: [0.5] }), true);
  assert.equal(st.onFrame({ kind: 'LayerAct', layer: 3, idx: [0], val: [1] }), true);
  assert.equal(st.onFrame({ kind: 'ExpertResidency', layer: 2, vram: [0, 1] }), true);
  assert.equal(st.onFrame({ kind: 'ExpertSkip', layer: 1, experts: [0] }), true);
  assert.equal(st.onFrame({ kind: 'RoleAct', layer: 0, roles: { attn: 0.5 } }), true);
  assert.equal(st.frames, 5);
  assert.equal(st.topk[0][1], 1);
  assert.equal(st.residency[2][0], 1);
  assert.equal(st.skip[1][0], 1);
  assert.equal(st.role[0].attn, 0.5);
  // 範囲外 (layers 以上) は従来どおり false。
  assert.equal(st.onFrame({ kind: 'RouterTopK', layer: 4, experts: [0], weights: [1] }), false);
});

test('createMapState: RoleAct の roles は 5 キーだけを取り込み prototype を汚さない', () => {
  const st = createMapState(SHAPE);
  const evil = JSON.parse('{"__proto__":{"attn":9,"polluted":1},"constructor":5,"attn":0.25,"gdn":0.5,"junk":1}');
  assert.equal(st.onFrame({ kind: 'RoleAct', layer: 0, roles: evil }), true);
  assert.deepEqual(Object.keys(st.role[0]).sort(), ['attn', 'gdn', 'ple', 'router', 'shex']);
  assert.equal(st.role[0].attn, 0.25);
  assert.equal(st.role[0].gdn, 0.5);
  assert.equal(st.role[0].junk, undefined);
  assert.equal(({}).polluted, undefined); // Object.prototype は無傷
  assert.equal(Object.prototype.attn, undefined);
  // NaN / Infinity は従来どおり保持する (表示側が clamp する)。
  st.onFrame({ kind: 'RoleAct', layer: 0, roles: { attn: NaN, gdn: Infinity } });
  assert.equal(Number.isNaN(st.role[0].attn), true);
  assert.equal(st.role[0].gdn, Infinity);
});

test('nodes2d DSL: __proto__ / constructor を型名にしても TypeError にせず DslError', () => {
  for (const name of ['__proto__', 'constructor', 'prototype', 'toString', 'valueOf']) {
    assert.throws(() => parseDsl(name + ': top'), (e) => {
      assert.ok(e instanceof DslError, name + ': ' + (e && e.constructor && e.constructor.name));
      return true;
    }, name);
  }
});

test('nodes2d DSL: __proto__ / constructor を関数名にしても TypeError にせず DslError', () => {
  const tree = buildTree(SHAPE);
  for (const name of ['constructor', 'toString', 'valueOf', 'hasOwnProperty']) {
    assert.throws(() => runDsl(name + '(1)', tree, {}), (e) => {
      assert.ok(e instanceof DslError, name + ': ' + (e && e.constructor && e.constructor.name));
      return true;
    }, name);
  }
});

test('createSseParser: 区切りの無い巨大バッファは上限で捨てる', () => {
  const p = createSseParser();
  const chunk = 'x'.repeat(64 * 1024);
  let threw = false;
  for (let i = 0; i < 64 && !threw; i++) {
    try { p.push(chunk); } catch (e) { threw = true; }
  }
  assert.equal(threw, true, '上限を超えたら throw する');
  assert.equal(p.pending(), '', '捨てたあとバッファは空');
  // 正常な event は今まで通り読める。
  const ok = createSseParser();
  assert.deepEqual(ok.push('event: ping\ndata: {"x":1}\n\n'), [{ event: 'ping', data: '{"x":1}' }]);
  assert.equal(ok.pending(), '');
});

test('src/*.mjs に外部ネットワーク URL のリテラルが無い', () => {
  const dir = fileURLToPath(new URL('../src/', import.meta.url));
  const files = readdirSync(dir).filter((f) => f.endsWith('.mjs'));
  assert.ok(files.length > 0, 'mjs がある');
  const bad = [];
  for (const f of files) {
    const src = readFileSync(dir + f, 'utf8');
    // コメント内の説明まで拾わないよう、クォートされたリテラルだけを見る。
    const m = src.match(/['"`](?:https?|wss?):\/\/[^'"`\s]+['"`]/);
    if (m) bad.push(f + ': ' + m[0]);
  }
  assert.deepEqual(bad, [], '外部 URL: ' + bad.join(', '));
});
