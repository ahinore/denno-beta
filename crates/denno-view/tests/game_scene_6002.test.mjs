// task 6002: 3D 脳シーンの純幾何ヘルパ検証。
//
// 対象: src/game_scene.mjs の DOM / Three.js 非依存エクスポート
//   brainSurfaceDisplacement / tiltDirectionVector / needleShaftSegment /
//   regionGlowColor / formatMappingDiagramData
//
// Three.js も DOM も読み込まない (mountGameScene は呼ばない)。
// `node --test crates/denno-view/tests/*.test.mjs` で走る。

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  SCENE_SCHEMA,
  brainSurfaceDisplacement,
  tiltDirectionVector,
  needleShaftSegment,
  regionGlowColor,
  formatMappingDiagramData,
} from '../src/game_scene.mjs';

import {
  DEFAULT_SHAPE,
  MAX_NEEDLE_LEN,
  resolveRegions,
  computeNeedleTrack,
} from '../src/brain_map.mjs';

function dot(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function length(v) {
  return Math.hypot(v[0], v[1], v[2]);
}

function rgbOf(hex) {
  const h = hex.replace('#', '');
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}

// ---------------------------------------------------------------------------
// 1. 皮質表面の決定的な凹凸
// ---------------------------------------------------------------------------
test('brainSurfaceDisplacement は決定的で -1..1 に収まる', () => {
  const samples = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [-0.62, 0.31, 0.72],
    [0.9, -0.8, 0.2],
  ];
  for (const p of samples) {
    const a = brainSurfaceDisplacement(p);
    const b = brainSurfaceDisplacement(p);
    assert.equal(a, b, '同じ入力で値が揺れる: ' + p.join(','));
    assert.ok(Number.isFinite(a));
    assert.ok(a >= -1 && a <= 1, 'range: ' + a);
  }
});

test('brainSurfaceDisplacement は位置で変化し seed で位相が変わる', () => {
  const values = new Set();
  for (let i = 0; i < 24; i++) {
    const p = [Math.cos(i) * 0.8, Math.sin(i * 1.7) * 0.8, Math.cos(i * 0.6) * 0.8];
    values.add(brainSurfaceDisplacement(p).toFixed(6));
  }
  assert.ok(values.size > 12, '凹凸がほぼ一定: ' + values.size);
  const p = [0.3, 0.4, 0.5];
  assert.notEqual(brainSurfaceDisplacement(p, 0), brainSurfaceDisplacement(p, 1.7));
});

test('brainSurfaceDisplacement は不正入力を 0 として扱う', () => {
  const a = brainSurfaceDisplacement(null);
  const b = brainSurfaceDisplacement([0, 0, 0]);
  assert.equal(a, b);
  assert.equal(brainSurfaceDisplacement(['x', NaN, undefined]), b);
});

// ---------------------------------------------------------------------------
// 2. 任意角度の針方向 (pitch / yaw)
// ---------------------------------------------------------------------------
test('tiltDirectionVector は pitch=0 yaw=0 で内向き法線と一致し単位長', () => {
  const normal = [0.2, -0.4, -0.9];
  const dir = tiltDirectionVector(normal, 0, 0);
  assert.ok(Math.abs(length(dir) - 1) < 1e-9, 'not unit: ' + length(dir));
  const n = normal.slice();
  const nl = length(n);
  for (let i = 0; i < 3; i++) {
    assert.ok(Math.abs(dir[i] - n[i] / nl) < 1e-9, 'dir != normal at zero tilt');
  }
});

test('tiltDirectionVector の法線との内積は cos(pitch)cos(yaw)', () => {
  const normal = [0, 0, -1];
  for (const [pitch, yaw] of [[0, 0], [30, 0], [0, 40], [-25, 65], [80, -120]]) {
    const dir = tiltDirectionVector(normal, pitch, yaw);
    assert.ok(Math.abs(length(dir) - 1) < 1e-9);
    const expected = Math.cos(pitch * Math.PI / 180) * Math.cos(yaw * Math.PI / 180);
    assert.ok(
      Math.abs(dot(dir, normal) - expected) < 1e-9,
      `pitch=${pitch} yaw=${yaw}: dot=${dot(dir, normal)} expected=${expected}`,
    );
  }
});

test('tiltDirectionVector は pitch / yaw を 180 度へクランプする', () => {
  const normal = [0, 0, -1];
  const far = tiltDirectionVector(normal, 900, -900);
  const atLimit = tiltDirectionVector(normal, 180, -180);
  for (let i = 0; i < 3; i++) {
    assert.ok(Math.abs(far[i] - atLimit[i]) < 1e-9);
  }
});

test('tiltDirectionVector は退化した法線でも単位ベクトルを返す', () => {
  for (const normal of [null, [0, 0, 0], ['x', NaN, 0]]) {
    const dir = tiltDirectionVector(normal, 15, 25);
    assert.ok(Math.abs(length(dir) - 1) < 1e-9, 'not unit for ' + JSON.stringify(normal));
  }
  // 真上を向く法線でも基底が破綻しない。
  const up = tiltDirectionVector([0, 1, 0], 0, 0);
  assert.ok(Math.abs(length(up) - 1) < 1e-9);
});

// ---------------------------------------------------------------------------
// 3. 針の軸線分と depth
// ---------------------------------------------------------------------------
test('needleShaftSegment は depth に比例した長さを返す', () => {
  const entry = [0, 0.3, 1.2];
  const dir = [0, 0, -1];
  for (const depth of [0, 0.25, 0.6, 1]) {
    const seg = needleShaftSegment(entry, dir, depth);
    assert.ok(Math.abs(seg.length - depth * MAX_NEEDLE_LEN) < 1e-9, 'length at ' + depth);
    for (let i = 0; i < 3; i++) {
      assert.ok(Math.abs(seg.b[i] - (entry[i] + dir[i] * seg.length)) < 1e-9);
    }
  }
});

test('needleShaftSegment は depth と dir を正規化する', () => {
  const seg = needleShaftSegment([1, 2, 3], [0, 0, -5], 9);
  assert.equal(seg.length, MAX_NEEDLE_LEN);
  assert.ok(Math.abs(length(seg.dir) - 1) < 1e-9);
  assert.deepEqual(seg.a, [1, 2, 3]);
  const neg = needleShaftSegment([0, 0, 0], [0, 0, -1], -2);
  assert.equal(neg.length, 0);
  assert.deepEqual(neg.b, [0, 0, 0]);
});

test('needleShaftSegment の不正値は既定へ落ちる', () => {
  const seg = needleShaftSegment(null, null, null);
  assert.deepEqual(seg.a, [0, 0, 1.35]);
  assert.deepEqual(seg.dir, [0, 0, -1]);
  assert.equal(seg.length, 0);
});

test('needleShaftSegment は computeNeedleTrack と同じ長さ・終点になる', () => {
  const needle = { entry: [0.2, 0.1, 1.3], dir: [0, 0, -1], depth: 0.7, twistDeg: 0, mode: 'auto' };
  const seg = needleShaftSegment(needle.entry, needle.dir, needle.depth);
  const track = computeNeedleTrack(needle, resolveRegions(DEFAULT_SHAPE));
  assert.ok(Math.abs(seg.length - track.length) < 1e-9);
  for (let i = 0; i < 3; i++) {
    assert.ok(Math.abs(seg.b[i] - track.end[i]) < 1e-9, 'end mismatch axis ' + i);
  }
});

// ---------------------------------------------------------------------------
// 4. 領域の発光色
// ---------------------------------------------------------------------------
test('regionGlowColor は #rrggbb を返す', () => {
  for (const id of ['prefrontal', 'broca', 'wernicke', 'hippocampus', 'parietal', 'brainstem']) {
    for (const mode of ['auto', 'inhibit', 'abliterate']) {
      for (const intensity of [0, 0.4, 1]) {
        const hex = regionGlowColor(id, mode, intensity);
        assert.match(hex, /^#[0-9a-f]{6}$/, 'bad hex: ' + hex);
      }
    }
  }
});

test('regionGlowColor は Abliteration で紅、Inhibit で青緑になる', () => {
  const ablate = rgbOf(regionGlowColor('broca', 'abliterate', 1));
  assert.ok(ablate[0] > ablate[1] && ablate[0] > ablate[2], 'abliterate not red: ' + ablate);
  const inhibit = rgbOf(regionGlowColor('broca', 'inhibit', 1));
  assert.ok(inhibit[2] > inhibit[0] && inhibit[1] > inhibit[0], 'inhibit not cyan: ' + inhibit);
});

test('regionGlowColor は prefrontal を既定で Abliteration 扱い、明示 inhibit を尊重する', () => {
  const auto = rgbOf(regionGlowColor('prefrontal', 'auto', 1));
  const explicit = rgbOf(regionGlowColor('prefrontal', 'inhibit', 1));
  assert.ok(auto[0] > auto[2], 'prefrontal auto should be red');
  assert.ok(explicit[2] > explicit[0], 'explicit inhibit should be cyan');
  const unspecified = rgbOf(regionGlowColor('prefrontal', null, 1));
  assert.deepEqual(unspecified, auto);
});

test('regionGlowColor は intensity で明るくなる', () => {
  const brightness = (hex) => rgbOf(hex).reduce((a, b) => a + b, 0);
  const dim = brightness(regionGlowColor('hippocampus', 'inhibit', 0));
  const mid = brightness(regionGlowColor('hippocampus', 'inhibit', 0.5));
  const bright = brightness(regionGlowColor('hippocampus', 'inhibit', 1));
  assert.ok(dim < mid && mid < bright, `${dim} < ${mid} < ${bright}`);
  // 範囲外はクランプされる。
  assert.equal(regionGlowColor('hippocampus', 'inhibit', 5), regionGlowColor('hippocampus', 'inhibit', 1));
  assert.equal(regionGlowColor('hippocampus', 'inhibit', -1), regionGlowColor('hippocampus', 'inhibit', 0));
});

// ---------------------------------------------------------------------------
// 5. Brain-to-LLM 機能マッピング
// ---------------------------------------------------------------------------
test('formatMappingDiagramData は 6 領域を層・介入種別・強度つきで返す', () => {
  const regions = resolveRegions(DEFAULT_SHAPE);
  const hits = {
    prefrontal: 0.9,
    broca: 0.25,
    wernicke: 0,
    hippocampus: 0.5,
    parietal: 0.1,
    brainstem: 0.05,
  };
  const rows = formatMappingDiagramData(regions, hits);
  assert.equal(rows.length, 6);
  assert.deepEqual(rows.map((r) => r.id), regions.map((r) => r.id));

  const byId = Object.fromEntries(rows.map((r) => [r.id, r]));
  assert.equal(byId.prefrontal.intervention, 'Abliteration');
  assert.equal(byId.parietal.intervention, 'Attention clamp');
  assert.equal(byId.broca.intervention, 'Inhibit');
  assert.equal(byId.prefrontal.intensity, 0.9);
  assert.equal(byId.wernicke.intensity, 0);
  assert.equal(byId.prefrontal.layerFrom, regions[0].layerFrom);
  assert.equal(byId.prefrontal.layerTo, regions[0].layerTo);
  assert.equal(byId.prefrontal.layerCount, regions[0].layers.length);
  assert.ok(Array.isArray(byId.prefrontal.kinds) && byId.prefrontal.kinds.length > 0);
});

test('formatMappingDiagramData は強度を 0..1 に丸め、欠損を 0 にする', () => {
  const regions = resolveRegions(DEFAULT_SHAPE);
  const rows = formatMappingDiagramData(regions, { prefrontal: 7, broca: -3, hippocampus: 0.123456 });
  const byId = Object.fromEntries(rows.map((r) => [r.id, r]));
  assert.equal(byId.prefrontal.intensity, 1);
  assert.equal(byId.broca.intensity, 0);
  assert.equal(byId.hippocampus.intensity, 0.123);
  assert.equal(byId.brainstem.intensity, 0);
});

test('formatMappingDiagramData は入力を変更せず、空入力でも安全', () => {
  const regions = resolveRegions(DEFAULT_SHAPE);
  const snapshot = JSON.stringify(regions);
  const hits = { prefrontal: 0.4 };
  const hitsSnapshot = JSON.stringify(hits);
  formatMappingDiagramData(regions, hits);
  assert.equal(JSON.stringify(regions), snapshot);
  assert.equal(JSON.stringify(hits), hitsSnapshot);
  assert.deepEqual(formatMappingDiagramData([], {}), []);
  assert.deepEqual(formatMappingDiagramData(null, null), []);
});

test('SCENE_SCHEMA は既存契約の 1 のまま', () => {
  assert.equal(SCENE_SCHEMA, 1);
});
