// task 1766: export 契約と「ゼロ依存 / 外部参照なし」の整合監査。
//
// exports_contract_1254.test.mjs は .mjs 同士の export 面を固定するが、次は見ていない:
//   1. src/ に新しい .mjs が増えたこと (契約スナップショットの網羅漏れ)
//   2. HTML の inline script が `import { x } from '/view2d.mjs'` で名前を取っている
//      こと。export を意図的に rename してスナップショットを更新すると、ブラウザ側
//      だけが静かに壊れる (node --test は HTML を実行しない)
//   3. .mjs の import が相対パスだけか (裸の specifier = 外部依存の混入)
//   4. ソース本文に外部 URL / LAN IP / メール / ホームパス / debug print が無いこと
//      (1309 の監査は src/href と import 指定子しか見ない。fetch の URL は素通り)
//   5. HTML の inline script が構文として妥当か (node --check に渡して確認)
//
// DOM には触らない。node --test crates/denno-view/tests/ で走る。
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

import * as frames from '../src/frames.mjs';
import * as dash from '../src/dash.mjs';
import * as keys3d from '../src/keys3d.mjs';
import * as chat from '../src/chat.mjs';
import * as arch2d from '../src/arch2d.mjs';
import * as nodes2d from '../src/nodes2d.mjs';
import * as view2d from '../src/view2d.mjs';
import * as hud2d from '../src/hud2d.mjs';
import * as reconnect from '../src/reconnect.mjs';
// task 6001: Brain-Probe ゲームのモジュール。
import * as brain_map from '../src/brain_map.mjs';
import * as game_engine from '../src/game_engine.mjs';
import * as game_scene from '../src/game_scene.mjs';
import * as game_live from '../src/game_live.mjs';
// task 6004: EEG / カスタムステージ / 剖検 / ランクと手続き型 SFX。
import * as game_progression from '../src/game_progression.mjs';
import * as game_audio from '../src/game_audio.mjs';
import * as glb_loader from '../src/glb_loader.mjs';
// task 6008: 3D 形状と LLM 機能の対訳ガイド。
import * as brain_anatomy_guide from '../src/brain_anatomy_guide.mjs';
// task 6009: 生体軟組織の粘弾性ゆれ ("burun") 物理。
import * as brain_physics from '../src/brain_physics.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(HERE, '../src');

const MODULES = {
  frames,
  dash,
  keys3d,
  chat,
  arch2d,
  nodes2d,
  view2d,
  hud2d,
  reconnect,
  brain_map,
  game_engine,
  game_scene,
  game_live,
  game_progression,
  game_audio,
  glb_loader,
  brain_anatomy_guide,
  brain_physics,
};
const HTML_FILES = ['index.html', 'index2d.html', 'index3d.html', 'chat.html', 'game.html'];

function read(p) {
  return fs.readFileSync(p, 'utf8');
}

// ---------------------------------------------------------------------------
// 1. src/ の .mjs が全部契約の対象に入っている
// ---------------------------------------------------------------------------
test('src/ の .mjs は全て export 契約の対象 (新規モジュールの取りこぼし検出)', () => {
  const onDisk = fs.readdirSync(SRC).filter((f) => f.endsWith('.mjs')).sort();
  const registered = Object.keys(MODULES).map((k) => `${k}.mjs`).sort();
  assert.deepEqual(
    onDisk,
    registered,
    'src/ の .mjs が増減した。exports_contract_1254.test.mjs と本テストの MODULES に登録すること',
  );
});

test('契約対象モジュールは全て解決でき、export を持つ', () => {
  for (const [name, ns] of Object.entries(MODULES)) {
    assert.ok(Object.keys(ns).length > 0, `${name} の export が空`);
  }
});

// ---------------------------------------------------------------------------
// 2. HTML inline script の named import が実 export と一致する
// ---------------------------------------------------------------------------

/** HTML から `<script ...>body</script>` を取り出す。src=/importmap は除外。 */
function scriptBlocks(html) {
  const out = [];
  const re = /<script([^>]*)>([\s\S]*?)<\/script>/gi;
  let m;
  while ((m = re.exec(html)) !== null) {
    const attrs = m[1];
    const body = m[2];
    if (/\bsrc\s*=/.test(attrs)) continue;
    if (/type\s*=\s*["']importmap["']/i.test(attrs)) continue;
    if (/type\s*=\s*["'](?:application|text)\/(?:json|ld\+json)["']/i.test(attrs)) continue;
    out.push({ attrs, body, module: /type\s*=\s*["']module["']/i.test(attrs) });
  }
  return out;
}

/** `import ... from 'spec'` を拾う。コメントと文字列の誤検出は import 構文の形で抑える。 */
function staticImports(src) {
  const out = [];
  const re = /(^|[;\n}])\s*import\s+([\s\S]*?)\s+from\s+(['"])([^'"\n]+)\3/g;
  let m;
  while ((m = re.exec(src)) !== null) {
    out.push({ clause: m[2].trim(), spec: m[4] });
  }
  return out;
}

/** import 節を「名前空間」「named」「default」に分解する。 */
function importNames(clause) {
  const ns = [];
  const named = [];
  const def = [];
  let rest = clause.trim();
  const nsM = /^\*\s+as\s+([A-Za-z_$][\w$]*)$/.exec(rest);
  if (nsM) return { ns: [nsM[1]], named, def };
  const brace = /\{([\s\S]*)\}/.exec(rest);
  if (brace) {
    const inner = brace[1].replace(/\/\/[^\n]*/g, '');
    for (const piece of inner.split(',')) {
      const t = piece.trim();
      if (!t) continue;
      const asM = /^([A-Za-z_$][\w$]*)(?:\s+as\s+([A-Za-z_$][\w$]*))?$/.exec(t);
      assert.ok(asM, `import 節を解釈できない: ${JSON.stringify(t)} in ${JSON.stringify(clause)}`);
      named.push(asM[1]);
    }
    rest = rest.replace(/\{[\s\S]*\}/, '').replace(/,\s*$/, '').trim();
  }
  if (rest) {
    for (const piece of rest.split(',')) {
      const t = piece.trim();
      if (!t) continue;
      const defM = /^([A-Za-z_$][\w$]*)$/.exec(t);
      assert.ok(defM, `default import を解釈できない: ${JSON.stringify(t)}`);
      def.push(defM[1]);
    }
  }
  return { ns, named, def };
}

/** HTML の import 指定子を src のモジュールへ解決する。外部/裸 specifier は null。 */
function resolveSpec(spec) {
  if (spec.startsWith('three')) return null; // importmap で vendor に解決される
  const clean = spec.split('?')[0].split('#')[0];
  const base = path.basename(clean);
  if (!base.endsWith('.mjs')) return null;
  const name = base.slice(0, -4);
  return MODULES[name] ? name : undefined; // undefined = 参照先モジュールが無い
}

test('HTML の named import は全て実 export に存在する (rename でブラウザだけ壊れる事故の検出)', () => {
  let namedSeen = 0;
  let nsSeen = 0;
  let modulesSeen = new Set();

  for (const file of HTML_FILES) {
    const html = read(path.join(SRC, file));
    for (const blk of scriptBlocks(html)) {
      for (const { clause, spec } of staticImports(blk.body)) {
        const { ns: nsNames, named, def } = importNames(clause);
        nsSeen += nsNames.length;
        const mod = resolveSpec(spec);
        if (mod === null) continue; // importmap 経由の vendor ('three' など)
        assert.ok(mod !== undefined, `${file}: import 先モジュールが src に無い: ${spec}`);
        modulesSeen.add(mod);
        const ns = MODULES[mod];
        for (const n of named) {
          namedSeen++;
          assert.ok(n in ns, `${file}: ${spec} から ${n} を import しているが export に無い`);
        }
        assert.deepEqual(def, [], `${file}: ${spec} に default export は無い`);
      }
    }
  }

  // 抽出器が空振りしていないことの下限 (取りこぼすと検査が無意味になる)
  assert.ok(namedSeen >= 100, `named import を ${namedSeen} 個しか見ていない`);
  assert.ok(nsSeen >= 1, '名前空間 import を 1 つも見ていない');
  assert.ok(modulesSeen.size >= 6, `import 先モジュールを ${modulesSeen.size} 個しか見ていない`);
});

test('HTML の動的 import は既存の .mjs を指す', () => {
  let seen = 0;
  for (const file of HTML_FILES) {
    const html = read(path.join(SRC, file));
    const re = /\bimport\(\s*(['"])([^'"]+)\1\s*\)/g;
    let m;
    while ((m = re.exec(html)) !== null) {
      seen++;
      const mod = resolveSpec(m[2]);
      assert.ok(mod !== null && mod !== undefined, `${file}: 動的 import の先が無い: ${m[2]}`);
    }
  }
  assert.ok(seen >= 1, '動的 import を 1 つも見ていない');
});

// ---------------------------------------------------------------------------
// 3. .mjs は相対 import だけで完結する (ゼロ依存)
// ---------------------------------------------------------------------------
test('.mjs の import 指定子は相対パスのみ (裸の specifier = 外部依存なし)', () => {
  let seen = 0;
  for (const file of fs.readdirSync(SRC).filter((f) => f.endsWith('.mjs')).sort()) {
    const src = read(path.join(SRC, file));
    for (const { spec } of staticImports(src)) {
      seen++;
      assert.ok(
        spec.startsWith('./') || spec.startsWith('../'),
        `${file}: 相対でない import: ${JSON.stringify(spec)}`,
      );
      const target = path.resolve(SRC, spec);
      assert.ok(fs.existsSync(target), `${file}: import 先が存在しない: ${spec}`);
    }
  }
  assert.ok(seen >= 3, `import を ${seen} 個しか見ていない`);
});

// ---------------------------------------------------------------------------
// 4. 外部 URL / LAN IP / メール / ホームパス / debug print の不在
// ---------------------------------------------------------------------------
// SVG の名前空間 URI は XML の識別子であって取得先ではない。
const ALLOWED_URLS = ['http://www.w3.org/2000/svg'];

function sourceFiles() {
  return [
    ...fs.readdirSync(SRC).filter((f) => f.endsWith('.mjs')).map((f) => path.join(SRC, f)),
    ...HTML_FILES.map((f) => path.join(SRC, f)),
  ];
}

/** 取得先としての外部 URL。SVG 名前空間は識別子なので除外する。 */
function externalUrls(src) {
  const out = [];
  const re = /https?:\/\/[^\s"'`)<>]+/g;
  let m;
  while ((m = re.exec(src)) !== null) {
    if (ALLOWED_URLS.some((u) => m[0].startsWith(u))) continue;
    out.push(m[0]);
  }
  return out;
}

/** 環境依存の値 (LAN IP / メール / ホームパス)。 */
function envLeaks(src) {
  const checks = [
    ['LAN IP', /(?<![\d.])(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})(?![\d.])/g],
    ['メール', /[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g],
    ['ホームパス', /\/(?:home|Users|root)\/[A-Za-z0-9._-]+/g],
  ];
  const out = [];
  for (const [kind, re] of checks) {
    re.lastIndex = 0;
    let m;
    while ((m = re.exec(src)) !== null) out.push(`${kind}: ${m[0]}`);
  }
  return out;
}

/** 残った debug print。行番号付きで返す。 */
function debugPrints(src) {
  const out = [];
  const re = /\bconsole\.(?:log|debug|trace|dir|table)\s*\(|\bdebugger\b/g;
  let m;
  while ((m = re.exec(src)) !== null) {
    out.push(`L${src.slice(0, m.index).split('\n').length}: ${m[0]}`);
  }
  return out;
}

test('ソース本文に外部 URL が無い (SVG 名前空間を除く)', () => {
  const found = [];
  for (const file of sourceFiles()) {
    for (const u of externalUrls(read(file))) found.push(`${path.basename(file)}: ${u}`);
  }
  assert.deepEqual(found, [], `外部 URL が混入している:\n${found.join('\n')}`);
});

test('ソース本文に LAN IP / メール / ホームパスが無い', () => {
  const found = [];
  for (const file of sourceFiles()) {
    for (const hit of envLeaks(read(file))) found.push(`${path.basename(file)}: ${hit}`);
  }
  assert.deepEqual(found, [], `環境依存の値が混入している:\n${found.join('\n')}`);
});

test('ソース本文に debug print が無い (console.log / debugger)', () => {
  const found = [];
  for (const file of sourceFiles()) {
    for (const hit of debugPrints(read(file))) found.push(`${path.basename(file)} ${hit}`);
  }
  assert.deepEqual(found, [], `debug print が残っている:\n${found.join('\n')}`);
});

// ---------------------------------------------------------------------------
// 5. HTML の inline script が構文として妥当 (node --check)
// ---------------------------------------------------------------------------
test('HTML の inline script は node --check を通る', () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'denno-view-1766-'));
  try {
    let checked = 0;
    for (const file of HTML_FILES) {
      const html = read(path.join(SRC, file));
      const blocks = scriptBlocks(html);
      blocks.forEach((blk, i) => {
        if (!blk.body.trim()) return;
        const ext = blk.module ? '.mjs' : '.cjs';
        const target = path.join(tmp, `${file.replace(/\W/g, '_')}_${i}${ext}`);
        fs.writeFileSync(target, blk.body);
        try {
          execFileSync(process.execPath, ['--check', target], { stdio: 'pipe' });
        } catch (e) {
          const msg = (e.stderr ? e.stderr.toString() : String(e)).slice(0, 2000);
          assert.fail(`${file} の inline script #${i} が構文エラー:\n${msg}`);
        }
        checked++;
      });
    }
    assert.ok(checked >= 6, `inline script を ${checked} 個しか検査していない`);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('抽出器の健全性 (負の例を確実に捕まえる)', () => {
  const html = `<script type="module">import { nope } from '/view2d.mjs';</script>`;
  const [blk] = scriptBlocks(html);
  assert.equal(blk.module, true);
  const [imp] = staticImports(blk.body);
  assert.equal(imp.spec, '/view2d.mjs');
  assert.deepEqual(importNames(imp.clause).named, ['nope']);
  assert.equal('nope' in view2d, false, 'view2d に nope が生えている (テストの前提が崩れた)');
  assert.equal(resolveSpec('/view2d.mjs'), 'view2d');
  assert.equal(resolveSpec('three'), null);
  assert.equal(resolveSpec('/missing.mjs'), undefined);
  assert.equal(scriptBlocks('<script src="/x.js"></script>').length, 0);
  assert.equal(scriptBlocks('<script type="importmap">{}</script>').length, 0);

  // 検出器が空振りしないこと (正の例で発火を確認)
  assert.deepEqual(externalUrls('<svg xmlns="http://www.w3.org/2000/svg"></svg>'), []);
  assert.deepEqual(externalUrls('fetch("https://cdn.invalid/x.js")'), ['https://cdn.invalid/x.js']);
  assert.deepEqual(externalUrls('//cdn.invalid/x.js'), []);
  assert.deepEqual(envLeaks('host 192.168.1.7 と ops@example.invalid と /home/dev/x'), [
    'LAN IP: 192.168.1.7',
    'メール: ops@example.invalid',
    'ホームパス: /home/dev',
  ]);
  assert.deepEqual(envLeaks('10.0.0.1 172.16.5.4 10.1.2.3.4'), ['LAN IP: 10.0.0.1', 'LAN IP: 172.16.5.4']);
  assert.deepEqual(debugPrints('console.log(1)\ndebugger;'), ['L1: console.log(', 'L2: debugger']);
  assert.deepEqual(debugPrints('console.error("x")'), []);
});
