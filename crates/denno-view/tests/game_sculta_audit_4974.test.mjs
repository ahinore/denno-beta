// task 4974: denno-view の Sculta GLB ローダー / 解剖ガイド / 軟組織物理 /
// 合成 Web Audio の敵対的 CPU 監査 (純 JS 面)。
//
// 対象: glb_loader.mjs, brain_anatomy_guide.mjs, brain_physics.mjs,
//       game_audio.mjs, game_scene.mjs (静的不変条件), game.html (静的不変条件)。
//
// 方針: 悪意ある入力で /game が uncaught 例外・OOM・無限ループに落ちないこと。
//       throw してよいのは「clean な Error / 構文エラー」までで、DataView の
//       RangeError 漏れや TypeError は fail-closed 違反として扱う。
//
// `node --test crates/denno-view/tests/*.test.mjs` で走る。

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { parseGlb, computeCorticalShading } from '../src/glb_loader.mjs';
import * as P from '../src/brain_physics.mjs';
import { createGameAudio, cueFor } from '../src/game_audio.mjs';
import * as G from '../src/brain_anatomy_guide.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.join(HERE, '../src');

// ---------------------------------------------------------------------------
// GLB ビルダ (敵対ケースを手で組むための最小実装)
// ---------------------------------------------------------------------------

const MAGIC = 0x46546c67;
const CHUNK_JSON = 0x4e4f534a;
const CHUNK_BIN = 0x004e4942;

function u32(n) {
  const b = new Uint8Array(4);
  new DataView(b.buffer).setUint32(0, n >>> 0, true);
  return b;
}

function pad4(bytes, fill = 0) {
  const pad = (4 - (bytes.length % 4)) % 4;
  if (pad === 0) return bytes;
  const out = new Uint8Array(bytes.length + pad);
  out.set(bytes);
  out.fill(fill, bytes.length);
  return out;
}

function jsonChunk(obj) {
  return pad4(new TextEncoder().encode(JSON.stringify(obj)), 0x20);
}

function binChunk(bytes) {
  return pad4(bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes), 0);
}

/** @param {{magic?:number,version?:number,totalLen?:number|null,chunks?:{type:number,data:Uint8Array}[]}} o */
function glb(o = {}) {
  const chunks = (o.chunks || []).map((c) => ({ type: c.type, data: c.data }));
  const bodyLen = chunks.reduce((a, c) => a + 8 + c.data.length, 0);
  const total = o.totalLen == null ? 12 + bodyLen : o.totalLen;
  const out = new Uint8Array(12 + bodyLen);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, o.magic == null ? MAGIC : o.magic, true);
  dv.setUint32(4, o.version == null ? 2 : o.version, true);
  dv.setUint32(8, total >>> 0, true);
  let off = 12;
  for (const c of chunks) {
    dv.setUint32(off, c.data.length >>> 0, true);
    dv.setUint32(off + 4, c.type >>> 0, true);
    out.set(c.data, off + 8);
    off += 8 + c.data.length;
  }
  return out;
}

/** positions 3 頂点 + 対応する JSON を持つ最小 GLB。 */
function triangleGlb(extraAccessor = {}, extraBufferView = {}) {
  const pos = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  const bin = binChunk(new Uint8Array(pos.buffer));
  const json = jsonChunk({
    accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', ...extraAccessor }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 36, ...extraBufferView }],
    nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0 } }] }],
  });
  return glb({
    chunks: [
      { type: CHUNK_JSON, data: json },
      { type: CHUNK_BIN, data: bin },
    ],
  });
}

/** 例外が「clean」か: Error / SyntaxError / RangeError を許し、TypeError は拒否。 */
function expectCleanThrow(fn, label) {
  let threw = null;
  try {
    fn();
  } catch (err) {
    threw = err;
  }
  assert.ok(threw, `${label}: 例外も成功もしなかった`);
  assert.ok(
    threw instanceof Error && !(threw instanceof TypeError),
    `${label}: clean でない例外 ${threw && threw.constructor && threw.constructor.name}: ${threw && threw.message}`,
  );
}

// ---------------------------------------------------------------------------
// 1. GLB parser の敵対的ファジング
// ---------------------------------------------------------------------------

test('glb: 12 バイト未満・ヘッダ破損は clean に拒否する', () => {
  for (const n of [0, 1, 8, 11]) {
    expectCleanThrow(() => parseGlb(new Uint8Array(n)), `truncated ${n}B`);
  }
  // magic / version / totalLen は 12 バイト以上ないと読めない。20B 未満は
  // 一律 "file too short" で fail-closed。
  expectCleanThrow(() => parseGlb(new Uint8Array(19)), '19B');
});

test('glb: wrong magic / version / totalLen 超過を拒否する', () => {
  expectCleanThrow(() => parseGlb(glb({ magic: 0x12345678 })), 'wrong magic');
  expectCleanThrow(() => parseGlb(glb({ version: 1 })), 'version 1');
  expectCleanThrow(() => parseGlb(glb({ totalLen: 0xffffffff })), 'totalLen 0xffffffff');
  // 実体より小さい totalLen は「そこで切れたファイル」として扱う (JSON 無し)。
  expectCleanThrow(() => parseGlb(glb({ totalLen: 12 })), 'totalLen 12');
});

test('glb: chunk 長のバッファ超過・Uint32 wrap を拒否する', () => {
  const good = triangleGlb();
  // 先頭 chunk (JSON) の長さだけ 0xffffffff に差し替える。
  const wrapped = good.slice();
  new DataView(wrapped.buffer).setUint32(12, 0xffffffff, true);
  expectCleanThrow(() => parseGlb(wrapped), 'chunkLen 0xffffffff');

  const overflow = good.slice();
  new DataView(overflow.buffer).setUint32(12, 0xffffff00, true);
  expectCleanThrow(() => parseGlb(overflow), 'chunkLen 0xffffff00');
});

test('glb: missing BIN / invalid JSON を拒否する', () => {
  const json = jsonChunk({ nodes: [] });
  expectCleanThrow(
    () => parseGlb(glb({ chunks: [{ type: CHUNK_JSON, data: json }] })),
    'missing BIN',
  );
  const bad = pad4(new TextEncoder().encode('{not json'), 0x20);
  expectCleanThrow(
    () =>
      parseGlb(
        glb({
          chunks: [
            { type: CHUNK_JSON, data: bad },
            { type: CHUNK_BIN, data: binChunk(new Uint8Array(4)) },
          ],
        }),
      ),
    'invalid JSON',
  );
});

test('glb: accessor の OOB / count=1e9 / 負の offset・stride を fail-closed で拒否する', () => {
  // count=1e9 の DoS 試行: 確保より先に範囲検査で落ちる。
  expectCleanThrow(
    () => parseGlb(triangleGlb({ count: 1e9 })),
    'count 1e9',
  );
  // 範囲外 count。
  expectCleanThrow(
    () => parseGlb(triangleGlb({ count: 100 })),
    'count 100 (36B buffer)',
  );
  // 負の byteOffset / byteStride。DataView の RangeError を漏らさない。
  expectCleanThrow(
    () => parseGlb(triangleGlb({ byteOffset: -64 })),
    'negative accessor byteOffset',
  );
  expectCleanThrow(
    () => parseGlb(triangleGlb({}, { byteStride: -1024 })),
    'negative byteStride',
  );
  // 小数 offset も拒否。
  expectCleanThrow(
    () => parseGlb(triangleGlb({ byteOffset: 1.5 })),
    'fractional accessor byteOffset',
  );
});

test('glb: 範囲内だが非アラインな offset は安全に読める (throw しない)', () => {
  // byteOffset=1 の FLOAT VEC3 x3 は 1+36=37B 必要。BIN を 40B にして渡す。
  const pos = new Uint8Array(40);
  const json = jsonChunk({
    accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', byteOffset: 1 }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 40 }],
    nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0 } }] }],
  });
  const g = glb({
    chunks: [
      { type: CHUNK_JSON, data: json },
      { type: CHUNK_BIN, data: binChunk(pos) },
    ],
  });
  const { parts } = parseGlb(g);
  assert.equal(parts.length, 1);
  assert.equal(parts[0].positions.length, 9);
  for (const v of parts[0].positions) assert.ok(Number.isFinite(v));
});

test('glb: NaN / Infinity の頂点は computeCorticalShading で NaN を伝播しない', () => {
  const positions = new Float32Array([NaN, Infinity, -Infinity, 0, 0, 0, 1, 2, 3]);
  const normals = new Float32Array([NaN, 0, 1, 0, 1, 0, 1, 0, 0]);
  const indices = new Uint16Array([0, 1, 2]);
  const { colors, uvs } = computeCorticalShading(positions, normals, indices, 'cortex');
  assert.equal(colors.length, 9);
  assert.equal(uvs.length, 6);
  for (const v of colors) assert.ok(Number.isFinite(v), `colors に NaN: ${v}`);
  for (const v of uvs) assert.ok(Number.isFinite(v), `uvs に NaN: ${v}`);
});

test('glb: cyclic / 深い node 階層と巨大 primitive 数でハングしない', () => {
  const pos = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  const bin = binChunk(new Uint8Array(pos.buffer));
  const primitives = [];
  for (let i = 0; i < 2000; i++) primitives.push({ attributes: { POSITION: 0 } });
  const json = jsonChunk({
    accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3' }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 36 }],
    // 自己参照 + 相互参照する children。parser は階層を辿らないので停止する。
    nodes: [
      { mesh: 0, children: [0, 1] },
      { children: [0] },
      { mesh: 0 },
    ],
    meshes: [{ primitives }],
  });
  const g = glb({
    chunks: [
      { type: CHUNK_JSON, data: json },
      { type: CHUNK_BIN, data: bin },
    ],
  });
  const t0 = Date.now();
  const { parts } = parseGlb(g);
  assert.ok(Date.now() - t0 < 2000, 'parse が遅すぎる');
  // node[0] と node[2] が mesh 0 を指す。primitive は先頭だけ読む。
  assert.equal(parts.length, 2);
  assert.equal(parts[0].positions.length, 9);
});

test('glb: Uint8Array の非ゼロ byteOffset ビューでも正しく解析する', () => {
  const inner = triangleGlb();
  const outer = new Uint8Array(inner.length + 8);
  outer.set(inner, 8);
  const view = outer.subarray(8);
  assert.equal(view.byteOffset, 8);
  const { parts } = parseGlb(view);
  assert.equal(parts.length, 1);
  assert.deepEqual(Array.from(parts[0].positions), [0, 0, 0, 1, 0, 0, 0, 1, 0]);
});

test('glb: 実アセット brain_sculta.glb は 11 パーツを有限値で読める', () => {
  const buf = fs.readFileSync(path.join(SRC, 'assets/brain_sculta.glb'));
  const { parts } = parseGlb(buf);
  assert.equal(parts.length, 11);
  const names = parts.map((p) => p.name).sort();
  assert.deepEqual(names, [...G.ANATOMY_IDS].sort());
  for (const part of parts) {
    assert.ok(part.positions.length > 0, `${part.name} positions 空`);
    for (const v of part.positions) assert.ok(Number.isFinite(v), `${part.name} に非有限座標`);
    const { colors, uvs } = computeCorticalShading(part.positions, part.normals, part.indices);
    assert.equal(colors.length, part.positions.length);
    assert.equal(uvs.length, (part.positions.length / 3) * 2);
    for (const v of colors) assert.ok(Number.isFinite(v), `${part.name} colors に非有限値`);
  }
});

// ---------------------------------------------------------------------------
// 2. 物理 (brain_physics.mjs)
// ---------------------------------------------------------------------------

test('physics: dt の NaN / Infinity / 巨大値 / 負値で発散しない', () => {
  const st = P.createPhysicsState();
  P.impulseInsert(st, [0.2, 0.1, 0.3], [0, 0, -1], 0.8);
  for (const dt of [NaN, Infinity, -Infinity, -1e9, 1e9, 0, -0.5, 'x', null, undefined]) {
    assert.doesNotThrow(() => P.stepPhysics(st, dt), `dt=${String(dt)}`);
    assert.ok(Number.isFinite(st.time), `time が非有限: ${st.time}`);
    for (const arr of [st.pos, st.vel, st.rot, st.angVel, st.shear, st.shearVel]) {
      for (const v of arr) assert.ok(Number.isFinite(v), `state に NaN: dt=${String(dt)}`);
    }
  }
  const e = P.physicsEnergy(st);
  assert.ok(Number.isFinite(e) && e >= 0 && e <= 1, `energy 範囲外: ${e}`);
});

test('physics: impulse 系は NaN / Infinity の針座標・深さ・twist を握りつぶす', () => {
  const st = P.createPhysicsState();
  const calls = [
    () => P.impulseInsert(st, [NaN, Infinity, -Infinity], [NaN, NaN, NaN], NaN),
    () => P.impulseDepthDelta(st, [NaN, 0, 0], [0, 0, -1], NaN),
    () => P.impulseTwistDelta(st, [Infinity, 0, 0], [NaN, 0, -1], NaN),
    () => P.impulseTilt(st, [NaN, 0, 0], [NaN, Infinity, NaN]),
    () => P.impulseRemove(st, [NaN, NaN, NaN], [Infinity, NaN, 0]),
  ];
  for (const call of calls) {
    assert.doesNotThrow(call);
    for (const arr of [st.pos, st.vel, st.rot, st.angVel, st.shear, st.shearVel]) {
      for (const v of arr) assert.ok(Number.isFinite(v), 'impulse 後に NaN');
    }
  }
});

test('physics: 欠損 state / 非オブジェクト state でも例外を投げない', () => {
  for (const bad of [{}, { pos: [] }, 0, '', null, undefined]) {
    assert.doesNotThrow(() => P.impulseInsert(bad, [0, 0, 0], [0, 0, -1], 0.5), String(bad));
    assert.doesNotThrow(() => P.impulseRemove(bad, [0, 0, 0], [0, 0, -1]), String(bad));
  }
  // createPhysicsState 無しの素の object でも配列が用意される。
  const bare = {};
  P.impulseInsert(bare, [0.1, 0.2, 0.3], [0, 0, -1], 0.5);
  assert.ok(bare.vel instanceof Float64Array);
  assert.equal(bare.vel.length, 3);
  assert.ok(Number.isFinite(P.physicsEnergy(bare)));
});

test('physics: 波の大量 burst は maxWaves で上限化され有限のまま', () => {
  const st = P.createPhysicsState();
  for (let i = 0; i < 500; i++) {
    P.impulseInsert(st, [Math.sin(i), 0, Math.cos(i)], [0, 0, -1], (i % 10) / 10);
  }
  assert.ok(st.waves.length <= P.PHYSICS_DEFAULTS.maxWaves, `waves=${st.waves.length}`);
  for (const w of st.waves) {
    assert.ok(Number.isFinite(w.amp) && w.amp > 0);
    assert.ok(Number.isFinite(w.age));
  }
  assert.ok(Number.isFinite(P.physicsEnergy(st)));
});

test('physics: deformPartVertices は長さ不一致・NaN 入力でも安全に書く', () => {
  const st = P.createPhysicsState();
  P.impulseInsert(st, [0.1, 0.2, 0.3], [0, 0, -1], 0.7);

  // outPos が短すぎる -> 0 を返し書き込まない。
  assert.equal(P.deformPartVertices(st, [0, 0, 0, 1, 2, 3], null, new Float32Array(3), [], 0), 0);

  // restPos の長さが 3 の倍数でない / 法線が短い -> 例外なし、out は有限。
  const out = new Float32Array(9);
  assert.doesNotThrow(() =>
    P.deformPartVertices(st, [0, 0, 0, 1, 2], [0, 0, 1], out, [], NaN),
  );
  for (const v of out) assert.ok(Number.isFinite(v), 'deform が NaN を書いた');

  // 針の entry/dir/depth/twist が NaN でも例外なし。
  const out2 = new Float32Array(9);
  const needles = [{ entry: [NaN, NaN, NaN], dir: [NaN, NaN, NaN], depth: NaN, twistDeg: NaN }];
  assert.doesNotThrow(() =>
    P.deformPartVertices(st, [0, 0, 0, 1, 2, 3, 4, 5, 6], [0, 0, 1, 0, 0, 1, 0, 0, 1], out2, needles, NaN),
  );
  for (const v of out2) assert.ok(Number.isFinite(v), 'deform(needle NaN) が NaN を書いた');
});

// ---------------------------------------------------------------------------
// 3. 音声 (game_audio.mjs)
// ---------------------------------------------------------------------------

function stubGain() {
  return {
    gain: {
      value: 1,
      setValueAtTime() {},
      setTargetAtTime() {},
      linearRampToValueAtTime() {},
      exponentialRampToValueAtTime() {},
    },
    connect() {},
  };
}

test('audio: setVolume は NaN / 負 / 巨大値を 0..1 に clamp する', () => {
  const au = createGameAudio({ enabled: true });
  assert.equal(au.setVolume(NaN), 0);
  assert.equal(au.setVolume(-5), 0);
  assert.equal(au.setVolume(1e9), 1);
  // clamp は非有限値を安全側 (0) に倒す。Infinity でも例外にはしない。
  assert.equal(au.setVolume(Infinity), 0);
  assert.equal(au.setVolume(-Infinity), 0);
  assert.equal(au.setVolume(0.42), 0.42);
});

test('audio: AudioContext のメソッド欠損・throw でも play は false で止まる', () => {
  // 必須メソッドが無いコンテキスト。
  const bare = createGameAudio({ enabled: true, context: { currentTime: 0 } });
  assert.equal(bare.play('insert'), false);
  assert.doesNotThrow(() => bare.play('insert'));

  // createGain / createOscillator が throw するコンテキスト。
  const throwing = createGameAudio({
    enabled: true,
    context: {
      currentTime: 0,
      createGain() { throw new Error('no gain'); },
      createOscillator() { throw new Error('no osc'); },
      destination: {},
    },
  });
  assert.equal(throwing.play('insert'), false);
  assert.doesNotThrow(() => throwing.play('insert'));

  // currentTime getter が throw するコンテキスト (applyMaster / play 双方)。
  const badTime = createGameAudio({
    enabled: true,
    context: {
      get currentTime() { throw new Error('clock boom'); },
      createGain: stubGain,
      createOscillator() { throw new Error('no osc'); },
      destination: {},
    },
  });
  assert.doesNotThrow(() => badTime.setVolume(0.5));
  assert.doesNotThrow(() => badTime.setMuted(true));
  assert.equal(badTime.play('insert'), false);
});

test('audio: 連続 cue spam でも例外を投げず有界に止まる', () => {
  const ctx = {
    currentTime: 0,
    sampleRate: 44100,
    createGain: stubGain,
    destination: {},
    createOscillator() {
      return {
        type: 'sine',
        frequency: { setValueAtTime() {}, linearRampToValueAtTime() {}, exponentialRampToValueAtTime() {} },
        connect() {},
        start() {},
        stop() {},
      };
    },
    createBuffer(ch, len) {
      return { getChannelData: () => new Float32Array(len) };
    },
    createBufferSource() {
      return { buffer: null, connect() {}, start() {}, stop() {} };
    },
    createBiquadFilter() {
      return {
        type: 'lowpass',
        frequency: { setValueAtTime() {}, linearRampToValueAtTime() {}, exponentialRampToValueAtTime() {} },
        Q: { setValueAtTime() {} },
        connect() {},
      };
    },
  };
  const au = createGameAudio({ enabled: true, context: ctx });
  const cues = ['insert', 'remove', 'twist', 'tilt', 'groan', 'warning', 'success'];
  for (let i = 0; i < 500; i++) {
    assert.doesNotThrow(() => au.play(cues[i % cues.length], { energy: (i % 7) / 7 }));
  }
  // 未知 cue は false。
  assert.equal(au.play('__nope__'), false);
});

test('audio: cueFor は prototype 汚染キーで undefined を返す', () => {
  for (const key of ['__proto__', 'constructor', 'toString', 'hasOwnProperty']) {
    assert.equal(cueFor(key), null, key);
  }
});

// ---------------------------------------------------------------------------
// 4. 解剖ガイド (brain_anatomy_guide.mjs) のプロトタイプ汚染 / XSS 面
// ---------------------------------------------------------------------------

test('guide: 未知 ID と prototype キーは null を返す (pollution しない)', () => {
  for (const key of ['__proto__', 'constructor', 'prototype', 'toString', 'hasOwnProperty', '', null, undefined]) {
    assert.equal(G.getAnatomyGuide(key), null, String(key));
    assert.equal(G.resolveGuideForHit(key, key), null, String(key));
  }
  assert.equal(Object.prototype.polluted, undefined);
});

test('guide: 11 パーツ + 6 領域が解決でき、文字列フィールドに生 HTML が無い', () => {
  assert.equal(G.listAnatomyGuides().length, 11);
  assert.equal(G.listZoneGuides().length, 6);
  assert.equal(G.listAllGuides().length, 17);
  for (const id of G.ANATOMY_IDS) {
    const g = G.getAnatomyGuide(id);
    assert.ok(g && g.id === id, `guide 欠落: ${id}`);
    assert.equal(G.resolveGuideForHit(id, null), g);
  }
  for (const id of G.REGION_IDS) {
    assert.ok(G.getAnatomyGuide(id), `zone guide 欠落: ${id}`);
  }
  // UI は textContent 前提。innerHTML に流せるタグ/属性が混じっていないこと。
  for (const g of G.listAllGuides()) {
    for (const field of ['jaName', 'enName', 'shapeCue', 'anatomyRole', 'llmRole', 'probeEffect']) {
      const v = g[field];
      assert.equal(typeof v, 'string');
      assert.ok(!/[<>]/.test(v), `${g.id}.${field} に生 HTML: ${v}`);
      assert.ok(!/\bon\w+\s*=/i.test(v), `${g.id}.${field} に inline handler`);
    }
  }
});

// ---------------------------------------------------------------------------
// 5. 静的不変条件: 新モジュール / game.html に外部 URL・eval・inline script なし
// ---------------------------------------------------------------------------

const NEW_MODULES = [
  'glb_loader.mjs',
  'brain_anatomy_guide.mjs',
  'brain_physics.mjs',
  'game_audio.mjs',
  'game_scene.mjs',
];

test('new modules: 外部 URL / eval / new Function を持たない', () => {
  for (const name of NEW_MODULES) {
    const src = fs.readFileSync(path.join(SRC, name), 'utf8');
    assert.ok(!/https?:\/\//i.test(src), `${name} に外部 URL`);
    assert.ok(!/\/\/cdn\./i.test(src), `${name} に CDN 参照`);
    assert.ok(!/\beval\s*\(/.test(src), `${name} に eval`);
    assert.ok(!/\bnew\s+Function\s*\(/.test(src), `${name} に new Function`);
    assert.ok(!/document\.write\s*\(/.test(src), `${name} に document.write`);
  }
});

test('game.html: inline script / inline handler / 外部 URL が無い', () => {
  const html = fs.readFileSync(path.join(SRC, 'game.html'), 'utf8');
  const tags = [...html.matchAll(/<script([^>]*)>/gi)].map((m) => m[1]);
  assert.ok(tags.length > 0);
  for (const attrs of tags) {
    assert.match(attrs, /\bsrc\s*=/, `inline script: ${attrs}`);
  }
  assert.ok(!/\son[a-z]+\s*=/i.test(html), 'inline event handler がある');
  assert.ok(!/https?:\/\//i.test(html), 'game.html に外部 URL がある');
  assert.ok(!/javascript:/i.test(html), 'javascript: URL がある');
});
