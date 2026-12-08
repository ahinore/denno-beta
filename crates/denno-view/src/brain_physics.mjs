// denno-view Brain-Probe ゲーム: 生体軟組織の粘弾性ゆれ ("burun") 物理 (task 6009)。
//
// DOM / Three.js 非依存の純モジュール。`/game` の 3D 脳は Sculta メッシュの
// `userData.restPositions` / `restNormals` を保持しているので、ここで 60 FPS の
// 頂点変形を計算して返すだけでよい。
//
// モデル:
//   (a) 脳全体の 6-DOF (並進 pos / 角ゆれ rot) + squash-stretch / shear (shear) を
//       減衰調和振動子 (semi-implicit Euler, dt <= 0.033 に clamp) で積分する。
//       f0 ~ 5.2 Hz, zeta ~ 0.18 の underdamped なので、刺入 impulse で 3-5 回
//       ゆらゆら揺れてから静まる。
//   (b) 表面を伝わる減衰弾性波を最大 8 本の ring buffer で保持する。
//   (c) deformPartVertices() が restPos から変形後 pos を書く。
//       global shear bending (脳幹基部 y=-0.95 で弱く anchor) + 進行波 +
//       刺入点の局所 dimple / ねじれ swirl + 安静時 1.1 Hz 微小拍動。
//
// すべての export は副作用なし・入力の配列を破壊しない (outPos への書き込みを除く)。

export const PHYSICS_SCHEMA = 1;

export const PHYSICS_DEFAULTS = Object.freeze({
  f0: 5.2, // 脳全体の固有振動数 (Hz)
  zeta: 0.18, // 減衰比 (underdamped)
  maxDt: 0.033, // 1 ステップの上限 (約 30 FPS 相当)
  maxWaves: 8, // 同時に保持する表面波の上限
  baseY: -0.95, // 脳幹基部。ここを anchor にして上方ほど大きくしなる
  dimpleRadius: 0.24, // 刺入点 dimple / swirl の影響半径
  pulseHz: 1.1, // 安静時脳血管拍動
  pulseAmp: 0.0025,
});

const TAU = Math.PI * 2;
const DEG = Math.PI / 180;

function finite(value, fallback) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function clamp(value, lo, hi) {
  if (!Number.isFinite(value)) return lo;
  return value < lo ? lo : value > hi ? hi : value;
}

function clamp01(value) {
  return clamp(value, 0, 1);
}

function vec3(value, fallback) {
  const src = Array.isArray(value) || (value && typeof value.length === 'number') ? value : null;
  const fb = Array.isArray(fallback) ? fallback : [0, 0, 0];
  if (!src) return [fb[0], fb[1], fb[2]];
  return [finite(src[0], fb[0]), finite(src[1], fb[1]), finite(src[2], fb[2])];
}

function unit3(value, fallback) {
  const v = vec3(value, fallback);
  const len = Math.hypot(v[0], v[1], v[2]);
  if (!(len > 1e-9)) {
    const f = vec3(fallback, [0, 0, -1]);
    const fl = Math.hypot(f[0], f[1], f[2]) || 1;
    return [f[0] / fl, f[1] / fl, f[2] / fl];
  }
  return [v[0] / len, v[1] / len, v[2] / len];
}

function cross3(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function smoothstep01(t) {
  const x = clamp01(t);
  return x * x * (3 - 2 * x);
}

function sumSq(arr) {
  if (!arr || typeof arr.length !== 'number') return 0;
  let s = 0;
  for (let i = 0; i < arr.length; i++) {
    const v = Number(arr[i]);
    if (Number.isFinite(v)) s += v * v;
  }
  return s;
}

function integrateAxis(x, v, k, c, dt) {
  for (let i = 0; i < x.length; i++) {
    const accel = -k * x[i] - c * v[i];
    let nextV = v[i] + accel * dt;
    if (!Number.isFinite(nextV)) nextV = 0;
    let nextX = x[i] + nextV * dt;
    if (!Number.isFinite(nextX)) {
      nextX = 0;
      nextV = 0;
    }
    v[i] = nextV;
    x[i] = nextX;
  }
}

function clampState(state) {
  const axes = [
    [state.pos, 0.75],
    [state.rot, 1.2],
    [state.shear, 0.9],
    [state.vel, 25],
    [state.angVel, 25],
    [state.shearVel, 25],
  ];
  for (const [arr, limit] of axes) {
    if (!arr) continue;
    for (let i = 0; i < arr.length; i++) {
      if (!Number.isFinite(arr[i])) arr[i] = 0;
      else if (arr[i] > limit) arr[i] = limit;
      else if (arr[i] < -limit) arr[i] = -limit;
    }
  }
}

/// impulse* は createPhysicsState() 以外の (欠損した) state を渡されても
/// 例外を投げずに no-op 相当で動く必要がある。6 本の軸配列を長さ 3 で用意する。
function ensureStateArrays(state) {
  for (const key of ['pos', 'vel', 'rot', 'angVel', 'shear', 'shearVel']) {
    const arr = state[key];
    if (!arr || typeof arr.length !== 'number' || arr.length < 3) {
      state[key] = new Float64Array(3);
    }
  }
}

/**
 * 物理状態を作る。opts.f0 / opts.zeta は安全域 (f0 4.2-6.5, zeta 0.16-0.22) に clamp。
 * @param {{f0?:number, zeta?:number}} [opts]
 */
export function createPhysicsState(opts) {
  const o = opts && typeof opts === 'object' ? opts : {};
  const f0 = clamp(finite(o.f0, PHYSICS_DEFAULTS.f0), 4.2, 6.5);
  const zeta = clamp(finite(o.zeta, PHYSICS_DEFAULTS.zeta), 0.16, 0.22);
  const omega0 = TAU * f0;
  return {
    schema: PHYSICS_SCHEMA,
    f0,
    zeta,
    omega0,
    time: 0,
    steps: 0,
    lastAmplitude: 0,
    pos: new Float64Array(3),
    vel: new Float64Array(3),
    rot: new Float64Array(3),
    angVel: new Float64Array(3),
    shear: new Float64Array(3),
    shearVel: new Float64Array(3),
    waves: [],
  };
}

/**
 * 1 ステップ進める。dt は [0, 0.033] に clamp するので、どれだけ大きな dt を
 * 渡しても発散しない。NaN / Infinity も握りつぶす。
 * @returns {object} state (same reference)
 */
export function stepPhysics(state, dt) {
  if (!state || typeof state !== 'object') return state;
  let d = finite(dt, 0);
  if (!(d > 0)) return state;
  if (d > PHYSICS_DEFAULTS.maxDt) d = PHYSICS_DEFAULTS.maxDt;

  if (!state.pos) state.pos = new Float64Array(3);
  if (!state.vel) state.vel = new Float64Array(3);
  if (!state.rot) state.rot = new Float64Array(3);
  if (!state.angVel) state.angVel = new Float64Array(3);
  if (!state.shear) state.shear = new Float64Array(3);
  if (!state.shearVel) state.shearVel = new Float64Array(3);
  ensureStateArrays(state);

  const w0 = finite(state.omega0, TAU * PHYSICS_DEFAULTS.f0);
  const zeta = clamp(finite(state.zeta, PHYSICS_DEFAULTS.zeta), 0.16, 0.22);
  const k = w0 * w0;
  const c = 2 * zeta * w0;

  integrateAxis(state.pos, state.vel, k, c, d);
  // 角ゆれはやや低め、shear (squash-stretch) はさらに低い固有振動数。
  integrateAxis(state.rot, state.angVel, k * 0.86, c, d);
  integrateAxis(state.shear, state.shearVel, k * 0.58, c * 0.92, d);
  clampState(state);

  state.time = finite(state.time, 0) + d;
  state.steps = (finite(state.steps, 0) | 0) + 1;

  const waves = Array.isArray(state.waves) ? state.waves : (state.waves = []);
  const alive = [];
  for (let i = 0; i < waves.length; i++) {
    const wave = waves[i];
    if (!wave) continue;
    wave.age = finite(wave.age, 0) + d;
    const life = finite(wave.life, 2);
    if (wave.age <= life) alive.push(wave);
  }
  state.waves = alive;
  return state;
}

function addWave(state, origin, dir, amp, opts) {
  const o = opts && typeof opts === 'object' ? opts : {};
  const a = finite(amp, 0);
  if (!(a > 0) || !state) return null;
  if (!Array.isArray(state.waves)) state.waves = [];
  const freq = clamp(finite(o.freq, 6.5), 0.5, 30);
  const waveSpeed = clamp(finite(o.waveSpeed, 1.1), 0.05, 8);
  const decay = clamp(finite(o.decay, 2.2), 0.05, 12);
  const lambda = clamp(finite(o.lambda, 0.55), 0.05, 4);
  const wave = {
    origin: vec3(origin, [0, 0, 0]),
    dir: unit3(dir, [0, 0, -1]),
    amp: clamp(a, 0, 0.25),
    freq,
    waveSpeed,
    decay,
    lambda,
    omega: TAU * freq,
    k: TAU * freq / waveSpeed,
    age: 0,
    life: Math.min(6, 5 / decay),
    mode: o.mode === 'vortex' ? 'vortex' : 'ripple',
    phase: finite(o.phase, 0),
  };
  state.waves.push(wave);
  while (state.waves.length > PHYSICS_DEFAULTS.maxWaves) state.waves.shift();
  return wave;
}

/**
 * 針の刺入。脳全体の recoil + 両半球へ広がる進行波を起こす。
 */
export function impulseInsert(state, point, dir, depth) {
  if (!state || typeof state !== 'object') return state;
  ensureStateArrays(state);
  const p = vec3(point, [0, 0, 0]);
  const d = unit3(dir, [0, 0, -1]);
  const dep = clamp01(finite(depth, 0.6));
  const gain = 0.55 + 0.75 * dep;

  for (let i = 0; i < 3; i++) {
    state.vel[i] += d[i] * 0.72 * gain;
    state.shearVel[i] += d[i] * 0.5 * gain;
  }
  const torque = cross3(p, d);
  for (let i = 0; i < 3; i++) state.angVel[i] += torque[i] * 0.9;
  clampState(state);

  addWave(state, p, d, 0.028 * (0.45 + 0.55 * dep), {
    freq: 6.4, waveSpeed: 1.15, decay: 2.1, lambda: 0.6,
  });
  addWave(state, p, d, 0.014 * (0.45 + 0.55 * dep), {
    freq: 9.5, waveSpeed: 1.7, decay: 3.4, lambda: 0.35, phase: 1.1,
  });
  return state;
}

/**
 * 針の深さ変化。押し込み / 引き抜きの軸力 + 組織抵抗の shudder。
 */
export function impulseDepthDelta(state, point, dir, deltaDepth) {
  if (!state || typeof state !== 'object') return state;
  ensureStateArrays(state);
  const dd = clamp(finite(deltaDepth, 0), -1, 1);
  if (Math.abs(dd) < 1e-6) return state;
  const p = vec3(point, [0, 0, 0]);
  const d = unit3(dir, [0, 0, -1]);
  const gain = dd * 1.4;
  for (let i = 0; i < 3; i++) {
    state.vel[i] += d[i] * gain;
    state.shearVel[i] += d[i] * Math.abs(dd) * 0.35;
  }
  clampState(state);
  addWave(state, p, d, 0.02 * Math.min(1, Math.abs(dd) * 4), {
    freq: 8.5, waveSpeed: 1.45, decay: 3.2, lambda: 0.3,
  });
  return state;
}

/**
 * 針のねじれ。脳全体の roll/yaw トルク + 刺入軸まわりの vortex shear。
 */
export function impulseTwistDelta(state, point, dir, deltaTwistDeg) {
  if (!state || typeof state !== 'object') return state;
  ensureStateArrays(state);
  const deg = clamp(finite(deltaTwistDeg, 0), -180, 180);
  if (Math.abs(deg) < 1e-6) return state;
  const p = vec3(point, [0, 0, 0]);
  const d = unit3(dir, [0, 0, -1]);
  const s = deg / 90;
  for (let i = 0; i < 3; i++) state.angVel[i] += d[i] * 2.4 * s;
  state.angVel[1] += 0.45 * s;
  state.shearVel[0] += 0.28 * s;
  state.shearVel[2] += 0.22 * s;
  clampState(state);
  addWave(state, p, d, 0.018 * Math.min(1, Math.abs(s)), {
    freq: 5.6, waveSpeed: 0.9, decay: 2.6, lambda: 0.45, mode: 'vortex',
  });
  return state;
}

/**
 * 針の狙い方向のドラッグ (tilt)。周囲の gyri を引きずり、脳全体を振り子のように揺らす。
 * deltaDir は旧 dir から新 dir への差分ベクトル。
 */
export function impulseTilt(state, point, deltaDir) {
  if (!state || typeof state !== 'object') return state;
  ensureStateArrays(state);
  const dd = vec3(deltaDir, [0, 0, 0]);
  const mag = Math.hypot(dd[0], dd[1], dd[2]);
  if (!(mag > 1e-6)) return state;
  const p = vec3(point, [0, 0, 0]);
  const torque = cross3(p, dd);
  for (let i = 0; i < 3; i++) state.angVel[i] += torque[i] * 2.2;
  state.angVel[0] += dd[2] * 0.4;
  state.angVel[2] -= dd[0] * 0.4;
  state.shearVel[0] += dd[0] * 0.45;
  state.shearVel[2] += dd[2] * 0.45;
  clampState(state);
  addWave(state, p, dd, 0.012 * clamp01(mag * 10), {
    freq: 4.8, waveSpeed: 0.8, decay: 2.4, lambda: 0.5,
  });
  return state;
}

/**
 * 針の抜去。組織が解放される snap-back ("poyon")。
 */
export function impulseRemove(state, point, dir) {
  if (!state || typeof state !== 'object') return state;
  ensureStateArrays(state);
  const p = vec3(point, [0, 0, 0]);
  const d = unit3(dir, [0, 0, -1]);
  for (let i = 0; i < 3; i++) {
    state.vel[i] -= d[i] * 0.85;
    state.shearVel[i] -= d[i] * 0.42;
  }
  clampState(state);
  addWave(state, p, d, 0.026, {
    freq: 4.4, waveSpeed: 1.3, decay: 1.8, lambda: 0.75, phase: 0.6,
  });
  return state;
}

/**
 * 0..1 の物理エネルギー。game_audio.mjs (Milestone 10) がこの値で
 * tremor 音の音量を直接駆動できる。常に有限で 0..1。
 */
export function physicsEnergy(state) {
  if (!state || typeof state !== 'object') return 0;
  const w0 = finite(state.omega0, TAU * PHYSICS_DEFAULTS.f0);
  const k = w0 * w0;
  let raw = 0;
  raw += 0.5 * (sumSq(state.vel) + 0.35 * sumSq(state.angVel) + 0.6 * sumSq(state.shearVel));
  raw += 0.5 * k * (sumSq(state.pos) + 0.35 * sumSq(state.rot) + 0.6 * sumSq(state.shear));

  const waves = Array.isArray(state.waves) ? state.waves : [];
  for (let i = 0; i < waves.length; i++) {
    const wave = waves[i];
    if (!wave) continue;
    const age = finite(wave.age, 0);
    const amp = finite(wave.amp, 0);
    raw += 0.5 * amp * amp * 40 * Math.exp(-2 * finite(wave.decay, 2) * age);
  }
  if (!Number.isFinite(raw) || raw <= 0) return 0;
  const e = 1 - Math.exp(-raw / 0.05);
  return clamp01(e);
}

function waveDisplacement(waves, x, y, z, out) {
  let dx = 0;
  let dy = 0;
  let dz = 0;
  for (let w = 0; w < waves.length; w++) {
    const wave = waves[w];
    if (!wave || !wave.origin) continue;
    const vx = x - wave.origin[0];
    const vy = y - wave.origin[1];
    const vz = z - wave.origin[2];
    const dist = Math.hypot(vx, vy, vz);
    const age = finite(wave.age, 0);
    const env = finite(wave.amp, 0) * Math.exp(-finite(wave.decay, 2) * age) * Math.exp(-dist / finite(wave.lambda, 0.5));
    if (!(env > 1e-6)) continue;
    const osc = Math.sin(finite(wave.k, 10) * dist - finite(wave.omega, 40) * age + finite(wave.phase, 0));
    const a = env * osc;
    const inv = dist > 1e-5 ? 1 / dist : 0;
    const ux = vx * inv;
    const uy = vy * inv;
    const uz = vz * inv;
    if (wave.mode === 'vortex') {
      // dir × radial の接線方向に swirl
      let tx = wave.dir[1] * uz - wave.dir[2] * uy;
      let ty = wave.dir[2] * ux - wave.dir[0] * uz;
      let tz = wave.dir[0] * uy - wave.dir[1] * ux;
      const tl = Math.hypot(tx, ty, tz);
      if (tl > 1e-6) {
        dx += (tx / tl) * a;
        dy += (ty / tl) * a;
        dz += (tz / tl) * a;
      }
    } else {
      const axial = ux * wave.dir[0] + uy * wave.dir[1] + uz * wave.dir[2];
      dx += (ux + wave.dir[0] * 0.35 * axial) * a;
      dy += (uy + wave.dir[1] * 0.35 * axial) * a;
      dz += (uz + wave.dir[2] * 0.35 * axial) * a;
    }
  }
  out[0] = dx;
  out[1] = dy;
  out[2] = dz;
}

const _waveOut = [0, 0, 0];

/**
 * restPos の各頂点を変形して outPos に書く。返り値は最大変形量 (resting pulse を除く)。
 *
 * @param {object} state createPhysicsState() の状態
 * @param {Float32Array|Float64Array|number[]} restPos 元の頂点座標 (x,y,z...)
 * @param {Float32Array|Float64Array|number[]|null} restNorm 元の法線
 * @param {Float32Array|Float64Array|number[]} outPos 書き込み先 (restPos と同じ長さ)
 * @param {Array} needles 現在刺さっている針 [{entry, dir, depth, twistDeg}]
 * @param {number} timeSec 経過秒
 */
export function deformPartVertices(state, restPos, restNorm, outPos, needles, timeSec) {
  const s = state && typeof state === 'object' ? state : {};
  const n = restPos && typeof restPos.length === 'number' ? (restPos.length / 3) | 0 : 0;
  if (!outPos || typeof outPos.length !== 'number' || outPos.length < n * 3) {
    return 0;
  }
  const pos = s.pos || [0, 0, 0];
  const rot = s.rot || [0, 0, 0];
  const shear = s.shear || [0, 0, 0];
  const t = finite(timeSec, finite(s.time, 0));
  const waves = Array.isArray(s.waves) ? s.waves : [];
  const needleList = Array.isArray(needles) ? needles : [];
  const activeNeedles = [];
  for (let i = 0; i < needleList.length; i++) {
    const needle = needleList[i];
    if (needle && finite(needle.depth, 0) > 0.001) activeNeedles.push(needle);
  }

  const energy = physicsEnergy(s);
  const fast = energy < 1e-4 && activeNeedles.length === 0 && waves.length === 0;
  const baseY = PHYSICS_DEFAULTS.baseY;
  const radius = PHYSICS_DEFAULTS.dimpleRadius;
  const pulseOmega = TAU * PHYSICS_DEFAULTS.pulseHz;
  let maxAmp = 0;

  for (let i = 0; i < n; i++) {
    const ix = i * 3;
    const x = finite(restPos[ix], 0);
    const y = finite(restPos[ix + 1], 0);
    const z = finite(restPos[ix + 2], 0);

    let dx = 0;
    let dy = 0;
    let dz = 0;

    if (!fast) {
      // 1. 脳全体の squash-stretch / shear bending。脳幹基部で弱く anchor。
      const yy = y - baseY;
      const anchor = 0.18 + 0.82 * smoothstep01(yy / 1.9);
      const rx = rot[1] * z - rot[2] * y;
      const ry = rot[2] * x - rot[0] * z;
      const rz = rot[0] * y - rot[1] * x;
      dx += anchor * (pos[0] + rx + shear[0] * yy);
      dy += anchor * (pos[1] + ry + shear[1] * yy);
      dz += anchor * (pos[2] + rz + shear[2] * yy);

      // 2. 表面を伝わる減衰進行波。
      if (waves.length > 0) {
        waveDisplacement(waves, x, y, z, _waveOut);
        dx += _waveOut[0];
        dy += _waveOut[1];
        dz += _waveOut[2];
      }

      // 3. 刺入点の持続 dimple / ねじれ swirl。
      for (let k = 0; k < activeNeedles.length; k++) {
        const needle = activeNeedles[k];
        const entry = vec3(needle.entry, [0, 0, 0]);
        const dir = unit3(needle.dir, [0, 0, -1]);
        const ex = x - entry[0];
        const ey = y - entry[1];
        const ez = z - entry[2];
        const ed = Math.hypot(ex, ey, ez);
        if (ed > radius) continue;
        const q = 1 - ed / radius;
        const fall = q * q * (3 - 2 * q);
        const dep = clamp01(finite(needle.depth, 0));
        const indent = 0.055 * fall * (0.35 + 0.65 * dep);
        dx += dir[0] * indent;
        dy += dir[1] * indent;
        dz += dir[2] * indent;

        const twistRad = clamp(finite(needle.twistDeg, 0), -180, 180) * DEG;
        if (Math.abs(twistRad) > 1e-4) {
          const along = ex * dir[0] + ey * dir[1] + ez * dir[2];
          const px = ex - dir[0] * along;
          const py = ey - dir[1] * along;
          const pz = ez - dir[2] * along;
          const pl = Math.hypot(px, py, pz);
          if (pl > 1e-5) {
            const tx = dir[1] * pz - dir[2] * py;
            const ty = dir[2] * px - dir[0] * pz;
            const tz = dir[0] * py - dir[1] * px;
            const swirl = Math.sin(twistRad) * 0.05 * fall * (0.3 + 0.7 * dep);
            dx += (tx / pl) * swirl;
            dy += (ty / pl) * swirl;
            dz += (tz / pl) * swirl;
          }
        }

        // 組織抵抗の微小 shudder (物理エネルギーに比例)。
        const shudder = 0.006 * fall * Math.sin(t * 9.0 + ed * 22.0) * Math.min(1, energy * 8);
        dx += dir[0] * shudder;
        dy += dir[1] * shudder;
        dz += dir[2] * shudder;
      }
    }

    const amp = Math.hypot(dx, dy, dz);
    if (amp > maxAmp) maxAmp = amp;

    // 4. 安静時 1.1 Hz の脳血管微小拍動 (法線方向)。
    const pulse = PHYSICS_DEFAULTS.pulseAmp * Math.sin(pulseOmega * t + x * 3.1 + y * 2.3 + z * 1.7);
    if (restNorm && restNorm.length >= ix + 3) {
      dx += pulse * finite(restNorm[ix], 0);
      dy += pulse * finite(restNorm[ix + 1], 0);
      dz += pulse * finite(restNorm[ix + 2], 0);
    } else {
      dy += pulse;
    }

    outPos[ix] = x + dx;
    outPos[ix + 1] = y + dy;
    outPos[ix + 2] = z + dz;
  }

  s.lastAmplitude = maxAmp;
  return maxAmp;
}
