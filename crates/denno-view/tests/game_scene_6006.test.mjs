// task 6006: 解剖学的な両側皮質 / ひだ / 頂点色 / スライダー更新の純ロジック検証。
//
// 対象: src/game_scene.mjs の DOM / Three.js 非依存エクスポート
//   corticalFoldDepth / cortexVertexColor / hemisphereSurfacePoint / needleSliderPatch
// と、game_engine.mjs の updateNeedle を組み合わせたスライダー更新の不変条件。
//
// Three.js も DOM も読み込まない (mountGameScene は呼ばない)。
// `node --test crates/denno-view/tests/*.test.mjs` で走る。

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  corticalFoldDepth,
  cortexVertexColor,
  hemisphereSurfacePoint,
  needleSliderPatch,
  needleFromInputs,
} from '../src/game_scene.mjs';

import {
  createGameState,
  addNeedle,
  updateNeedle,
} from '../src/game_engine.mjs';

function rgbOf(hex) {
  const h = hex.replace('#', '');
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}

function luminance(hex) {
  const [r, g, b] = rgbOf(hex);
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function sampleSurface(side, steps) {
  const out = [];
  const n = steps || 48;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= n * 2; j++) {
      out.push(hemisphereSurfacePoint(side, (i / n) * Math.PI, (j / (n * 2)) * Math.PI * 2, 0));
    }
  }
  return out;
}

function extents(points) {
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;
  for (const p of points) {
    minX = Math.min(minX, p[0]);
    maxX = Math.max(maxX, p[0]);
    minY = Math.min(minY, p[1]);
    maxY = Math.max(maxY, p[1]);
    minZ = Math.min(minZ, p[2]);
    maxZ = Math.max(maxZ, p[2]);
  }
  return { minX, maxX, minY, maxY, minZ, maxZ };
}

// ---------------------------------------------------------------------------
// 1. 皮質のひだ (gyri / sulci) の深さ
// ---------------------------------------------------------------------------
test('corticalFoldDepth は決定的で 0..1 に収まる', () => {
  const samples = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [-0.62, 0.31, 0.72],
    [0.9, -0.8, 0.2],
  ];
  for (const p of samples) {
    const a = corticalFoldDepth(p);
    const b = corticalFoldDepth(p);
    assert.equal(a, b, '同じ入力で値が揺れる: ' + p.join(','));
    assert.ok(Number.isFinite(a));
    assert.ok(a >= 0 && a <= 1, 'range: ' + a);
  }
});

test('corticalFoldDepth は位置で変化し、溝は少数派 (gyri が広い)', () => {
  const values = [];
  for (let i = 0; i < 4000; i++) {
    const p = [Math.sin(i * 1.7), Math.cos(i * 2.3), Math.sin(i * 0.9)];
    values.push(corticalFoldDepth(p));
  }
  const unique = new Set(values.map((v) => v.toFixed(5)));
  assert.ok(unique.size > 1000, 'ひだがほぼ一定: ' + unique.size);
  const deep = values.filter((v) => v > 0.5).length / values.length;
  assert.ok(deep > 0.02 && deep < 0.4, '深い溝の割合が極端: ' + deep.toFixed(3));
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  assert.ok(mean > 0.1 && mean < 0.5, '平均深さが極端: ' + mean.toFixed(3));
});

test('corticalFoldDepth は seed で位相が変わり、不正入力は原点扱い', () => {
  const p = [0.3, 0.4, 0.5];
  assert.notEqual(corticalFoldDepth(p, 0), corticalFoldDepth(p, 1.7));
  assert.equal(corticalFoldDepth(null), corticalFoldDepth([0, 0, 0]));
  assert.equal(corticalFoldDepth(['x', NaN, undefined]), corticalFoldDepth([0, 0, 0]));
});

// ---------------------------------------------------------------------------
// 2. 頂点色 (AO 付きの解剖学的カラー)
// ---------------------------------------------------------------------------
test('cortexVertexColor は指定した端点色を返す', () => {
  assert.equal(cortexVertexColor(0), '#dfb6ae');
  assert.equal(cortexVertexColor(1), '#441e26');
  // 中間のストップも文字列として有効。
  for (const d of [0.2, 0.34, 0.7, 0.9]) {
    assert.match(cortexVertexColor(d), /^#[0-9a-f]{6}$/);
  }
});

test('cortexVertexColor は深さとともに暗くなる (sulcus の AO)', () => {
  let prev = luminance(cortexVertexColor(0));
  for (let i = 1; i <= 20; i++) {
    const lum = luminance(cortexVertexColor(i / 20));
    assert.ok(lum <= prev + 1e-9, `depth=${i / 20} で明度が上がった: ${prev} -> ${lum}`);
    prev = lum;
  }
  const crown = rgbOf(cortexVertexColor(0));
  const sulcus = rgbOf(cortexVertexColor(1));
  assert.ok(crown[0] > crown[2], 'gyrus の頂は暖色 (r>b) であるべき');
  assert.ok(sulcus[0] > sulcus[2] && sulcus[1] < 60, 'sulcus は暗いマルーン');
  // 範囲外はクランプされる。
  assert.equal(cortexVertexColor(-5), cortexVertexColor(0));
  assert.equal(cortexVertexColor(5), cortexVertexColor(1));
});

// ---------------------------------------------------------------------------
// 3. 両側の大脳半球ジオメトリ
// ---------------------------------------------------------------------------
test('hemisphereSurfacePoint は左右で正中線を越えず、鏡映対称', () => {
  const right = sampleSurface(1, 24);
  const left = sampleSurface(-1, 24);
  assert.equal(right.length, left.length);
  for (let i = 0; i < right.length; i++) {
    const r = right[i];
    const l = left[i];
    // 内側の縁は正中でごく僅かに重なる (縦裂を閉じる) が、反対側へは越えない。
    assert.ok(r[0] > -0.06, '右半球が左側へ大きく越えた: ' + r[0]);
    assert.ok(l[0] < 0.06, '左半球が右側へ大きく越えた: ' + l[0]);
    assert.ok(Math.abs(r[0] + l[0]) < 1e-9, '左右が鏡映でない x');
    assert.ok(Math.abs(r[1] - l[1]) < 1e-9, '左右が鏡映でない y');
    assert.ok(Math.abs(r[2] - l[2]) < 1e-9, '左右が鏡映でない z');
  }
  // 外側の膨らみが主で、正中の扁平な内側面は薄い。
  const meanX = right.reduce((a, p) => a + p[0], 0) / right.length;
  assert.ok(meanX > 0.2, '右半球の重心が外側に無い: ' + meanX.toFixed(3));
  assert.ok(Math.max(...right.map((p) => p[0])) > 0.7, '外側へ張り出していない');
});

test('hemisphereSurfacePoint は前後 (Z) が左右 (X) より長い', () => {
  const e = extents(sampleSurface(1, 32));
  const ap = e.maxZ - e.minZ;
  const width = e.maxX - e.minX;
  assert.ok(ap > width * 1.1, `前後 ${ap.toFixed(3)} が左右 ${width.toFixed(3)} より長くない`);
});

test('hemisphereSurfacePoint は前頭極を丸め、後頭極を細く絞る', () => {
  const points = sampleSurface(1, 40);
  const widthNear = (z) => {
    let m = 0;
    for (const p of points) {
      if (Math.abs(p[2] - z) < 0.06) m = Math.max(m, Math.abs(p[0]));
    }
    return m;
  };
  const mid = widthNear(0.1);
  const frontal = widthNear(0.92);
  const occipital = widthNear(-0.92);
  assert.ok(frontal < mid * 0.85, `前頭極が丸くない: ${frontal.toFixed(3)} vs ${mid.toFixed(3)}`);
  assert.ok(occipital < mid * 0.85, `後頭極が細くない: ${occipital.toFixed(3)} vs ${mid.toFixed(3)}`);
});

test('hemisphereSurfacePoint は腹外側の側頭葉を張り出させる', () => {
  const points = sampleSurface(1, 48);
  let ventral = 0;
  for (const p of points) {
    if (p[1] < -0.35 && p[2] > -0.1 && p[2] < 0.5) ventral = Math.max(ventral, Math.abs(p[0]));
  }
  assert.ok(ventral > 0.6, '側頭葉の張り出しが小さい: ' + ventral.toFixed(3));
});

test('hemisphereSurfacePoint は決定的で全出力が有限', () => {
  for (let i = 0; i <= 16; i++) {
    for (let j = 0; j <= 32; j++) {
      const a = hemisphereSurfacePoint(1, (i / 16) * Math.PI, (j / 32) * Math.PI * 2, 3);
      const b = hemisphereSurfacePoint(1, (i / 16) * Math.PI, (j / 32) * Math.PI * 2, 3);
      assert.deepEqual(a, b);
      for (const v of a) assert.ok(Number.isFinite(v), 'non-finite surface point');
    }
  }
  // phi / theta の範囲外もクランプされて落ちない。
  for (const p of [
    hemisphereSurfacePoint(1, -9, 0),
    hemisphereSurfacePoint(-1, 9, 1e6),
    hemisphereSurfacePoint(0, NaN, NaN),
  ]) {
    for (const v of p) assert.ok(Number.isFinite(v));
  }
});

// ---------------------------------------------------------------------------
// 4. スライダー -> 針更新の不変条件
// ---------------------------------------------------------------------------
test('needleSliderPatch はスライダー範囲へ丸める', () => {
  assert.deepEqual(needleSliderPatch('depth', 5), { patch: { depth: 1 }, aim: null });
  assert.deepEqual(needleSliderPatch('depth', -2), { patch: { depth: 0 }, aim: null });
  assert.deepEqual(needleSliderPatch('twist', 1e9), { patch: { twistDeg: 180 }, aim: null });
  assert.deepEqual(needleSliderPatch('twist', -1e9), { patch: { twistDeg: -180 }, aim: null });
  assert.deepEqual(needleSliderPatch('pitch', 999), { patch: null, aim: { pitch: 80 } });
  assert.deepEqual(needleSliderPatch('pitch', -999), { patch: null, aim: { pitch: -80 } });
  assert.deepEqual(needleSliderPatch('yaw', 999), { patch: null, aim: { yaw: 180 } });
  assert.deepEqual(needleSliderPatch('yaw', -999), { patch: null, aim: { yaw: -180 } });
});

test('needleSliderPatch は未知フィールド・非数値を null にする', () => {
  for (const field of ['', 'mode', 'entry', 'nope', null, undefined]) {
    assert.equal(needleSliderPatch(field, 1), null, 'field=' + String(field));
  }
  for (const value of [NaN, Infinity, -Infinity, 'abc', null, undefined, {}]) {
    assert.equal(needleSliderPatch('depth', value), null, 'value=' + String(value));
  }
});

test('needleSliderPatch は同じ値で何度適用しても状態が変わらない (巻き戻りなし)', () => {
  let state = createGameState('orchid');
  state = addNeedle(state, needleFromInputs({ entryX: 0.2, entryY: 0.1, entryZ: 1.2, depth: 0.6 }));
  const id = state.needles[0].id;

  const apply = (field, value) => {
    const upd = needleSliderPatch(field, value);
    assert.ok(upd);
    if (upd.patch) state = updateNeedle(state, id, upd.patch);
    return upd;
  };

  apply('depth', 0.37);
  const once = JSON.stringify(state.needles[0]);
  apply('depth', 0.37);
  apply('depth', 0.37);
  assert.equal(JSON.stringify(state.needles[0]), once, 'depth が再適用で揺れる');
  assert.equal(state.needles[0].depth, 0.37);

  apply('twist', 42);
  const twistOnce = JSON.stringify(state.needles[0]);
  apply('twist', 42);
  assert.equal(JSON.stringify(state.needles[0]), twistOnce, 'twist が再適用で揺れる');
  assert.equal(state.needles[0].twistDeg, 42);

  // 角度系は aim 側だけを更新し、針の depth / twist を触らない。
  const before = JSON.stringify(state.needles[0]);
  const pitchUpd = apply('pitch', 25);
  assert.equal(pitchUpd.patch, null);
  assert.equal(JSON.stringify(state.needles[0]), before, 'pitch が針本体を書き換えた');
  const yawUpd = apply('yaw', -30);
  assert.equal(yawUpd.patch, null);
  assert.equal(JSON.stringify(state.needles[0]), before, 'yaw が針本体を書き換えた');
});

test('needleSliderPatch は他フィールドを保持し、元の state を変更しない', () => {
  const base = addNeedle(
    createGameState('orchid'),
    needleFromInputs({ entryX: 0, entryY: 0.3, entryZ: 1.1, depth: 0.5, twistDeg: 10, mode: 'inhibit' }),
  );
  const id = base.needles[0].id;
  const snapshot = JSON.stringify(base);

  const upd = needleSliderPatch('depth', 0.9);
  const next = updateNeedle(base, id, upd.patch);
  assert.equal(JSON.stringify(base), snapshot, 'updateNeedle が入力を変更した');
  assert.equal(next.needles[0].depth, 0.9);
  assert.equal(next.needles[0].twistDeg, 10, 'depth 更新で twist が消えた');
  assert.equal(next.needles[0].mode, 'inhibit', 'depth 更新で mode が消えた');
  assert.deepEqual(next.needles[0].entry, base.needles[0].entry, 'depth 更新で entry が動いた');

  // 範囲外の生値でもクランプ済み patch なので針は 0..1 に収まる。
  const clamped = updateNeedle(base, id, needleSliderPatch('depth', 4).patch);
  assert.equal(clamped.needles[0].depth, 1);
});
