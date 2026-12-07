// task 6009: 生体軟組織の粘弾性ゆれ ("burun") 物理の純ロジック検証。
//
// 対象: src/brain_physics.mjs (DOM / Three.js 非依存)。
// 見ているもの:
//   1. schema / パラメータの安全域
//   2. 巨大 dt・連続 impulse でも発散せず NaN が出ない / energy は 0..1
//   3. underdamped の符号反転 (本物の "burun" ゆれ)
//   4. 十分時間が経つと静止する
//   5. 刺入点の局所 dimple と、遠方頂点が動かないこと
//   6. twist が刺入軸まわりの接線方向へ変位させること
//   7. 脳幹基部 (y=-0.95) が上方より小さくしか動かない anchor
//   8. 表面波 ring buffer が 8 本で頭打ちになること
//   9. 静止時 fast path でも resting pulse だけは出て有限であること

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  PHYSICS_SCHEMA,
  PHYSICS_DEFAULTS,
  createPhysicsState,
  stepPhysics,
  impulseInsert,
  impulseDepthDelta,
  impulseTwistDelta,
  impulseTilt,
  impulseRemove,
  deformPartVertices,
  physicsEnergy,
} from '../src/brain_physics.mjs';

function finiteAll(state) {
  for (const key of ['pos', 'vel', 'rot', 'angVel', 'shear', 'shearVel']) {
    for (let i = 0; i < state[key].length; i++) {
      assert.ok(Number.isFinite(state[key][i]), `${key}[${i}] is not finite: ${state[key][i]}`);
    }
  }
}

test('schema と既定パラメータは要求された範囲に収まる', () => {
  assert.equal(PHYSICS_SCHEMA, 1);
  assert.ok(PHYSICS_DEFAULTS.f0 >= 4.2 && PHYSICS_DEFAULTS.f0 <= 6.5);
  assert.ok(PHYSICS_DEFAULTS.zeta >= 0.16 && PHYSICS_DEFAULTS.zeta <= 0.22);
  assert.ok(PHYSICS_DEFAULTS.maxDt <= 0.033);
  assert.ok(PHYSICS_DEFAULTS.maxWaves <= 8);

  const wild = createPhysicsState({ f0: 999, zeta: 99 });
  assert.ok(wild.f0 >= 4.2 && wild.f0 <= 6.5);
  assert.ok(wild.zeta >= 0.16 && wild.zeta <= 0.22);
  assert.equal(wild.waves.length, 0);
});

test('巨大 dt と連続 impulse でも発散せず energy は 0..1', () => {
  const state = createPhysicsState();
  for (let i = 0; i < 200; i++) {
    impulseInsert(state, [0.2 * (i % 3), 0.1, 0.9], [0, 0, -1], 1);
    impulseTwistDelta(state, [0.2, 0.1, 0.9], [0, 0, -1], 180);
    stepPhysics(state, 1e9); // clamp されるはず
  }
  finiteAll(state);
  const e = physicsEnergy(state);
  assert.ok(Number.isFinite(e));
  assert.ok(e >= 0 && e <= 1, `energy out of range: ${e}`);

  // 1000 頂点の変形も有限で、過大な変位を出さない。
  const n = 1000;
  const rest = new Float32Array(n * 3);
  const out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    rest[i * 3] = (i % 10) * 0.2 - 1;
    rest[i * 3 + 1] = ((i / 10) | 0) * 0.15 - 0.9;
    rest[i * 3 + 2] = Math.sin(i) * 0.4;
  }
  deformPartVertices(state, rest, null, out, [], 12.5);
  for (let i = 0; i < out.length; i++) {
    assert.ok(Number.isFinite(out[i]), `out[${i}] is not finite`);
    assert.ok(Math.abs(out[i] - rest[i]) < 12, `out[${i}] exploded: ${out[i] - rest[i]}`);
  }
});

test('impulseInsert は underdamped に符号反転する (burun)', () => {
  const state = createPhysicsState();
  impulseInsert(state, [0, 0, 1], [0, 0, -1], 0.9);
  const samples = [];
  for (let i = 0; i < 360; i++) {
    stepPhysics(state, 1 / 120);
    samples.push(state.pos[2]);
  }
  let reversals = 0;
  let prev = 0;
  for (const value of samples) {
    if (Math.abs(value) < 1e-6) continue;
    const sign = Math.sign(value);
    if (prev !== 0 && sign !== prev) reversals += 1;
    prev = sign;
  }
  assert.ok(reversals >= 2, `符号反転が ${reversals} 回しかない (burun していない)`);
  assert.ok(Math.max(...samples.map(Math.abs)) > 0.005, '刺入後の変位が小さすぎる');
});

test('十分時間が経つと静止し energy がほぼ 0 になる', () => {
  const state = createPhysicsState();
  impulseInsert(state, [0, 0, 1], [0, 0, -1], 1);
  impulseTwistDelta(state, [0, 0, 1], [0, 0, -1], 90);
  for (let i = 0; i < 2400; i++) stepPhysics(state, 1 / 120); // 20 秒
  assert.ok(physicsEnergy(state) < 0.01, `energy が残っている: ${physicsEnergy(state)}`);
  for (let i = 0; i < 3; i++) {
    assert.ok(Math.abs(state.pos[i]) < 0.003, `pos[${i}] が残っている: ${state.pos[i]}`);
    assert.ok(Math.abs(state.vel[i]) < 0.01, `vel[${i}] が残っている: ${state.vel[i]}`);
  }
  assert.equal(state.waves.length, 0);
});

test('刺入点だけが局所 dimple し、遠方頂点は動かない', () => {
  const state = createPhysicsState();
  const rest = new Float32Array([0, 0, 0, 2, 0, 0]);
  const out = new Float32Array(6);
  const needles = [{ entry: [0, 0, 0], dir: [0, 0, -1], depth: 1, twistDeg: 0 }];
  deformPartVertices(state, rest, null, out, needles, 0);

  const near = Math.hypot(out[0] - 0, out[1] - 0, out[2] - 0);
  const far = Math.hypot(out[3] - 2, out[4] - 0, out[5] - 0);
  assert.ok(near > 0.01, `刺入点が dimple していない: ${near}`);
  assert.ok(out[2] < -0.01, `dimple が針の内向き (-z) でない: ${out[2]}`);
  assert.ok(far < 0.001, `半径 0.24 の外の頂点が動いている: ${far}`);
});

test('twist は刺入軸まわりの接線方向へ変位させる', () => {
  const state = createPhysicsState();
  const rest = new Float32Array([0.1, 0, 0]);
  const outA = new Float32Array(3);
  const outB = new Float32Array(3);
  const base = [{ entry: [0, 0, 0], dir: [0, 0, -1], depth: 1, twistDeg: 0 }];
  const twisted = [{ entry: [0, 0, 0], dir: [0, 0, -1], depth: 1, twistDeg: 90 }];
  deformPartVertices(state, rest, null, outA, base, 0);
  deformPartVertices(state, rest, null, outB, twisted, 0);

  const diff = [outB[0] - outA[0], outB[1] - outA[1], outB[2] - outA[2]];
  // dir=(0,0,-1), radial=(1,0,0) の接線は -y 方向。
  assert.ok(Math.abs(diff[1]) > 0.002, `twist の接線変位が小さい: ${diff[1]}`);
  assert.ok(Math.abs(diff[0]) < 1e-6, `twist が半径方向へ漏れている: ${diff[0]}`);
  assert.ok(Math.abs(diff[2]) < 1e-6, `twist が軸方向へ漏れている: ${diff[2]}`);
});

test('脳幹基部 (y=-0.95) は上方より大きく動かない (anchor)', () => {
  const state = createPhysicsState();
  state.pos[0] = 0.1; // 直接 global sway を与える
  const rest = new Float32Array([0, -0.95, 0, 0, 0.9, 0]);
  const out = new Float32Array(6);
  deformPartVertices(state, rest, null, out, [], 0);

  const base = Math.abs(out[0] - 0);
  const top = Math.abs(out[3] - 0);
  assert.ok(top > 0.05, `上方頂点が sway していない: ${top}`);
  assert.ok(base < top * 0.35, `基部が anchor されていない: base=${base} top=${top}`);
});

test('表面波 ring buffer は 8 本で頭打ちになる', () => {
  const state = createPhysicsState();
  for (let i = 0; i < 40; i++) {
    impulseInsert(state, [0, 0, 1], [0, 0, -1], 1);
  }
  assert.ok(state.waves.length <= PHYSICS_DEFAULTS.maxWaves, `waves=${state.waves.length}`);
  assert.ok(state.waves.length > 0);
});

test('depth / tilt / remove の impulse も有限で energy を動かす', () => {
  const state = createPhysicsState();
  const before = physicsEnergy(state);
  impulseDepthDelta(state, [0, 0, 1], [0, 0, -1], 0.25);
  impulseTilt(state, [0, 0, 1], [0.05, 0, -0.02]);
  impulseRemove(state, [0, 0, 1], [0, 0, -1]);
  const after = physicsEnergy(state);
  assert.ok(after > before, 'impulse で energy が上がっていない');
  assert.ok(after <= 1);
  finiteAll(state);
});

test('静止時 fast path でも resting pulse だけは出て有限', () => {
  const state = createPhysicsState();
  const n = 64;
  const rest = new Float32Array(n * 3);
  const norm = new Float32Array(n * 3);
  const out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    rest[i * 3] = (i % 8) * 0.2 - 0.7;
    rest[i * 3 + 1] = ((i / 8) | 0) * 0.2 - 0.7;
    rest[i * 3 + 2] = 0;
    norm[i * 3 + 2] = 1;
  }
  const amp = deformPartVertices(state, rest, norm, out, [], 0.3);
  assert.equal(amp, 0, '静止時は deformation amplitude 0 のはず');
  let moved = 0;
  for (let i = 0; i < n * 3; i++) {
    assert.ok(Number.isFinite(out[i]));
    if (out[i] !== rest[i]) moved += 1;
  }
  assert.ok(moved > 0, 'resting pulse が全く出ていない');
  for (let i = 0; i < n; i++) {
    const d = Math.abs(out[i * 3 + 2] - rest[i * 3 + 2]);
    assert.ok(d < 0.003, `pulse が大きすぎる: ${d}`);
  }
});
