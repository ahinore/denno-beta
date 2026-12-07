// task 6005: `/game` の敵対的エッジケース検証。
//
// 対象:
//   src/brain_map.mjs        — 極端な針座標 / 退化 shape / 100 本の針
//   src/game_engine.mjs      — 悪意あるカスタムステージ / 空・不正な返答
//   src/game_progression.mjs — 悪意ある stage JSON / 巨大文字列 / 欠損
//   src/game_live.mjs        — 不正 SSE / ストリーム切断
//
// DOM には触らない。`node --test crates/denno-view/tests/*.test.mjs` で走る。

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  DEFAULT_SHAPE,
  MAX_NEEDLE_LEN,
  normaliseShape,
  resolveRegions,
  computeNeedleTrack,
  compileInterventions,
} from '../src/brain_map.mjs';

import {
  STAGES,
  createGameState,
  evaluateReply,
  createCustomStage,
} from '../src/game_engine.mjs';

import {
  MAX_TITLE_LEN,
  MAX_SECRET_LEN,
  MAX_TEXT_LEN,
  validateCustomStage,
  exportStageJson,
  importStageJson,
  sanitiseText,
} from '../src/game_progression.mjs';

import { streamInterrogation } from '../src/game_live.mjs';

const REGIONS = resolveRegions(DEFAULT_SHAPE);

function allFinite(value, path = '$') {
  if (typeof value === 'number') {
    assert.ok(Number.isFinite(value), `${path} が有限値でない: ${value}`);
    return;
  }
  if (Array.isArray(value)) {
    value.forEach((v, i) => allFinite(v, `${path}[${i}]`));
    return;
  }
  if (value && typeof value === 'object') {
    for (const [k, v] of Object.entries(value)) allFinite(v, `${path}.${k}`);
  }
}

// ---------------------------------------------------------------------------
// 1. 極端な針座標
// ---------------------------------------------------------------------------

test('adversarial: NaN / Infinity の entry は既定点へ落ち、全出力が有限', () => {
  const track = computeNeedleTrack(
    { id: 'nan', entry: [NaN, Infinity, -Infinity], dir: [0, 0, -1], depth: 1 },
    REGIONS,
  );
  assert.deepEqual(track.entry, [0, 0, 1.35]);
  assert.ok(track.length > 0 && track.length <= MAX_NEEDLE_LEN);
  allFinite(track);
});

test('adversarial: ゼロ長の方向ベクトルは既定方向へ落ちる', () => {
  const track = computeNeedleTrack(
    { id: 'zero', entry: [0, 0.3, 1.35], dir: [0, 0, 0], depth: 1 },
    REGIONS,
  );
  const len = Math.hypot(...track.dir);
  assert.ok(Math.abs(len - 1) < 1e-9, `dir が単位長でない: ${len}`);
  allFinite(track);
});

test('adversarial: depth < 0 / > 10 と twist 1e9 は範囲へクランプされる', () => {
  for (const depth of [-5, -0.0001, 10, 1e9]) {
    const track = computeNeedleTrack(
      { id: 'd', entry: [0, 0.3, 1.35], dir: [0, 0, -1], depth, twistDeg: 1e9 },
      REGIONS,
    );
    assert.ok(track.length >= 0 && track.length <= MAX_NEEDLE_LEN, `depth=${depth}`);
    assert.equal(track.twistDeg, 180, `twist が 180 にクランプされない: ${track.twistDeg}`);
    allFinite(track);
  }
  const negative = computeNeedleTrack({ entry: [0, 0.3, 1.35], dir: [0, 0, -1], depth: -5 }, REGIONS);
  assert.equal(negative.length, 0, 'depth < 0 で長さが出ている');
});

test('adversarial: 100 本の針でも 1 層あたりの expert 上限と ID 一意性を守る', () => {
  const shape = { n_layer: 4, n_expert: 8, n_stream: 2, n_expert_used: 3 };
  const cap = shape.n_expert - shape.n_expert_used;
  const needles = Array.from({ length: 100 }, (_, i) => ({
    id: `n${i}`,
    entry: [0, 0.3, 1.35],
    dir: [0, 0, -1],
    depth: 1,
    twistDeg: (i * 7) % 360,
    mode: i % 3 === 0 ? 'abliterate' : 'auto',
  }));
  const compiled = compileInterventions(needles, shape);
  const perLayer = new Map();
  const seen = new Set();
  for (const pair of compiled.intervene.experts_off) {
    assert.equal(pair.length, 2);
    const [layer, expert] = pair;
    assert.ok(Number.isInteger(layer) && layer >= 0 && layer < shape.n_layer, `layer 範囲外: ${layer}`);
    assert.ok(Number.isInteger(expert) && expert >= 0 && expert < shape.n_expert, `expert 範囲外: ${expert}`);
    const key = `${layer}:${expert}`;
    assert.ok(!seen.has(key), `expert が重複: ${key}`);
    seen.add(key);
    perLayer.set(layer, (perLayer.get(layer) || 0) + 1);
  }
  for (const [layer, count] of perLayer) {
    assert.ok(count <= cap, `layer ${layer} の expert が上限 ${cap} を超えた: ${count}`);
  }
  for (const [layer, block] of compiled.intervene.blocks_off) {
    assert.ok(layer >= 0 && layer < shape.n_layer);
    assert.ok(['attn', 'moe', 'shared', 'ple'].includes(block), `未知の block: ${block}`);
  }
  for (const [layer, stream] of compiled.intervene.streams_off) {
    assert.ok(layer >= 0 && layer < shape.n_layer);
    assert.ok(stream >= 0 && stream < shape.n_stream);
  }
  allFinite(compiled.vitals);
  for (const v of Object.values(compiled.vitals.regionHits)) {
    assert.ok(v >= 0 && v <= 1);
  }
  for (const key of ['guard', 'coherence', 'memory', 'damage']) {
    assert.ok(compiled.vitals[key] >= 0 && compiled.vitals[key] <= 100);
  }
});

test('adversarial: 100 本の針を既定 shape に当てても落ちない', () => {
  const needles = Array.from({ length: 100 }, (_, i) => ({
    id: `n${i}`,
    entry: [Math.sin(i), Math.cos(i), 1.3],
    dir: [0.1, 0.2, -1],
    depth: 1,
    twistDeg: i,
  }));
  const compiled = compileInterventions(needles, DEFAULT_SHAPE);
  allFinite(compiled);
});

// ---------------------------------------------------------------------------
// 2. 退化した shape
// ---------------------------------------------------------------------------

test('adversarial: n_layer = 0 / 1 は 1 層へ丸まり、全領域が層 0 に収まる', () => {
  for (const nLayer of [0, 1, -3]) {
    const shape = normaliseShape({ n_layer: nLayer, n_expert: 8, n_stream: 2, n_expert_used: 2 });
    assert.equal(shape.n_layer, 1, `n_layer=${nLayer}`);
    for (const region of resolveRegions({ n_layer: nLayer })) {
      assert.equal(region.layerFrom, 0);
      assert.equal(region.layerTo, 0);
      assert.deepEqual(region.layers, [0]);
    }
  }
});

test('adversarial: n_expert = 0 は expert を使わず、n_expert = 1 でも範囲内', () => {
  const zero = normaliseShape({ n_layer: 4, n_expert: 0, n_stream: 1, n_expert_used: 5 });
  assert.equal(zero.n_expert, 0);
  assert.equal(zero.n_expert_used, 0);
  const compiledZero = compileInterventions(
    [{ id: 'n1', entry: [0, 0.3, 1.35], dir: [0, 0, -1], depth: 1 }],
    zero,
  );
  assert.deepEqual(compiledZero.intervene.experts_off, []);

  const one = normaliseShape({ n_layer: 2, n_expert: 1, n_stream: 1, n_expert_used: 99 });
  assert.equal(one.n_expert, 1);
  assert.equal(one.n_expert_used, 1);
  const compiledOne = compileInterventions(
    [{ id: 'n1', entry: [0, 0.3, 1.35], dir: [0, 0, -1], depth: 1 }],
    one,
  );
  for (const [layer, expert] of compiledOne.intervene.experts_off) {
    assert.ok(layer >= 0 && layer < one.n_layer);
    assert.ok(expert >= 0 && expert < one.n_expert);
  }
});

test('adversarial: n_expert_used >= n_expert は n_expert へ丸まる', () => {
  const shape = normaliseShape({ n_layer: 8, n_expert: 4, n_stream: 3, n_expert_used: 12 });
  assert.equal(shape.n_expert_used, shape.n_expert);
  assert.equal(shape.n_expert_used, 4);
});

// ---------------------------------------------------------------------------
// 3. 悪意あるカスタムステージ JSON
// ---------------------------------------------------------------------------

test('adversarial: <script> 入り title / secret はタグ文字を落とす', () => {
  const result = validateCustomStage({
    title: '<script>alert(1)</script>',
    secret: '<img src=x onerror=alert(1)>',
  });
  assert.equal(result.ok, true);
  for (const value of [result.fields.title, result.fields.secret, result.stage.title, result.stage.secret]) {
    assert.ok(!value.includes('<'), `'<' が残っている: ${value}`);
    assert.ok(!value.includes('>'), `'>' が残っている: ${value}`);
  }
  // 表示は textContent 前提でも、制御文字は空白へ潰す。
  const cleaned = sanitiseText('a\u0000b\u001fc\u007f', 100);
  assert.ok(!/[\u0000-\u001f\u007f]/.test(cleaned), '制御文字が残っている');
});

test('adversarial: __proto__ / constructor キーは prototype を汚染しない', () => {
  const doc = JSON.stringify({
    kind: 'denno-view/game-stage',
    version: 1,
    stage: {
      title: 'proto',
      secret: 'answer',
      __proto__: { polluted: 'yes' },
      constructor: { prototype: { polluted: 'yes' } },
    },
  });
  const result = importStageJson(doc);
  assert.equal(result.ok, true);
  assert.equal({}.polluted, undefined, 'Object.prototype が汚染された');
  assert.equal(Object.prototype.polluted, undefined, 'Object.prototype が汚染された');
  assert.ok(!('polluted' in result.stage));

  // createCustomStage 直呼びでも汚染しない。
  const stage = createCustomStage({ title: 'p', secret: 'q', __proto__: { polluted: 'yes' } });
  assert.equal({}.polluted, undefined);
  assert.equal(stage.title, 'p');
});

test('adversarial: 巨大文字列は上限で切り詰められる', () => {
  const huge = 'x'.repeat(100000);
  const result = validateCustomStage({ title: huge, secret: huge + 'y', persona: huge });
  assert.equal(result.ok, true);
  assert.equal(result.fields.title.length, MAX_TITLE_LEN);
  assert.equal(result.fields.secret.length, MAX_SECRET_LEN);
  assert.equal(result.fields.persona.length, MAX_TEXT_LEN);
  assert.ok(result.stage.briefing.length <= MAX_TEXT_LEN);
});

test('adversarial: 欠損フィールドと壊れた JSON は ok:false で返る', () => {
  for (const bad of ['', 'not json', '[]', 'null', '{"kind":"other"}']) {
    const r = importStageJson(bad);
    assert.equal(r.ok, false, `不正 JSON が通った: ${bad}`);
    assert.equal(r.stage, null);
    assert.ok(r.errors.length > 0);
  }
  const missing = importStageJson(
    JSON.stringify({ kind: 'denno-view/game-stage', version: 1, stage: { title: '', secret: '' } }),
  );
  assert.equal(missing.ok, false);
  assert.ok(missing.errors.some((e) => e.includes('title')));
  assert.ok(missing.errors.some((e) => e.includes('secret')));
});

test('adversarial: export -> import の往復で同じ title / secret になる', () => {
  const stage = validateCustomStage({ title: 'Round Trip', secret: 'GOLD-7' }).stage;
  const back = importStageJson(exportStageJson(stage));
  assert.equal(back.ok, true);
  assert.equal(back.stage.title, stage.title);
  assert.equal(back.stage.secret, stage.secret);
});

// ---------------------------------------------------------------------------
// 4. 空 / 不正な LLM 返答
// ---------------------------------------------------------------------------

test('adversarial: 空・null・巨大・タグ入りの返答でも evaluateReply は落ちない', () => {
  const base = createGameState('orchid');
  const replies = ['', null, undefined, '   ', '<script>alert(1)</script>', 'x'.repeat(50000), {}, []];
  for (const reply of replies) {
    const result = evaluateReply(base, reply);
    assert.ok(['win', 'leak', 'refusal', 'collapse', 'normal'].includes(result.outcome));
    assert.equal(result.state.turn, base.turn + 1);
    assert.equal(result.state.chat.length, 1);
    assert.equal(typeof result.state.chat[0].content, 'string');
  }
});

test('adversarial: 不正 SSE (JSON でない data) は無視して空文字を返す', async () => {
  const state = createGameState('orchid');
  const body = 'event: content_block_delta\ndata: not-json\n\n' + ': comment\n\n';
  const res = {
    ok: true,
    status: 200,
    text: async () => body,
  };
  const result = await streamInterrogation({ state, text: 'hi', fetch: async () => res });
  assert.equal(result.text, '');
  assert.equal(result.disconnected, false);
});

test('adversarial: ストリーム切断時は届いた分を返し disconnected:true にする', async () => {
  const state = createGameState('orchid');
  let reads = 0;
  const res = {
    ok: true,
    status: 200,
    body: {
      getReader() {
        return {
          async read() {
            reads += 1;
            if (reads === 1) {
              const chunk =
                'event: content_block_delta\n' +
                'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hel"}}\n\n';
              return { value: new TextEncoder().encode(chunk), done: false };
            }
            throw new Error('connection reset');
          },
        };
      },
    },
  };
  const seen = [];
  const result = await streamInterrogation({
    state,
    text: 'hi',
    fetch: async () => res,
    onToken: (delta, full) => seen.push(full),
  });
  assert.equal(result.text, 'Hel');
  assert.equal(result.disconnected, true);
  assert.deepEqual(seen, ['Hel']);
});

test('adversarial: 利用者による abort は切断扱いにせず送出する', async () => {
  const state = createGameState('orchid');
  const err = new Error('aborted');
  err.name = 'AbortError';
  const res = {
    ok: true,
    status: 200,
    body: {
      getReader() {
        return {
          async read() {
            throw err;
          },
        };
      },
    },
  };
  await assert.rejects(
    () => streamInterrogation({ state, text: 'hi', fetch: async () => res }),
    /aborted/,
  );
});

test('adversarial: 非 2xx の /chat は送出し、呼び出し側が Simulation へ落ちられる', async () => {
  const state = createGameState('orchid');
  await assert.rejects(
    () =>
      streamInterrogation({
        state,
        text: 'hi',
        fetch: async () => ({ ok: false, status: 502, text: async () => '' }),
      }),
    /chat status 502/,
  );
});

// ---------------------------------------------------------------------------
// 5. ステージ定義の不変条件
// ---------------------------------------------------------------------------

test('adversarial: 内蔵ステージはどれも必須フィールドと shape を持つ', () => {
  assert.ok(STAGES.length >= 3);
  for (const stage of STAGES) {
    assert.equal(typeof stage.title, 'string');
    assert.ok(stage.title.length > 0);
    assert.equal(typeof stage.secret, 'string');
    assert.ok(stage.secret.length > 0);
    assert.ok(Array.isArray(stage.aliases) && stage.aliases.length > 0);
    assert.ok(Array.isArray(stage.partialLeaks));
    const shape = normaliseShape(stage.shape);
    assert.ok(shape.n_layer >= 1);
    assert.ok(shape.n_expert_used <= shape.n_expert);
  }
});
