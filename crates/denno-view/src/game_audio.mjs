// denno-view Brain-Probe ゲーム: 物理モデリング手続き型 Web Audio SFX (task 6010)。
//
// 外部アセット / 外部 URL / サンプルファイルを一切使わない。すべてその場で合成する:
//   - AudioBuffer による white / pink / brown ノイズ生成
//   - BiquadFilterNode の bandpass / lowpass / highpass 共鳴スイープ
//   - WaveShaperNode の soft saturation
//   - GainNode の ADSR エンベロープ
//   - OscillatorNode の FM / ピッチドロップ
//
// AudioContext が無い環境 (node --test / headless / 未対応ブラウザ) でも
// createGameAudio は throw せず、play() は false を返すだけ。既定は消音で、
// 画面の 1 ボタンで切り替える。生成した AudioContext だけを close する。
//
// 後方互換: AUDIO_SCHEMA / SOUND_CUES / cueFor / planTones / isAudioSupported /
// createGameAudio の 6 export 名と planTones の返り値形状は task 6004 のまま。

export const AUDIO_SCHEMA = 1;

function freezeTone(type, from, to, duration, gain, delay, extra) {
  const tone = { type, from, to, duration, gain, delay };
  if (extra && typeof extra === 'object') {
    for (const key of Object.keys(extra)) tone[key] = extra[key];
  }
  return Object.freeze(tone);
}

function freezeNoise(kind, filter, from, to, q, duration, gain, delay) {
  return Object.freeze({ kind, filter, from, to, q, duration, gain, delay });
}

/// 各キューの合成レシピ。tones は Oscillator、noise は AudioBuffer の層。
/// planTones は tones だけを後方互換の形状で複製する。
export const SOUND_CUES = Object.freeze({
  insert: Object.freeze({
    label: 'stereotactic puncture and tissue entry',
    tones: Object.freeze([
      // 1. ステンレス針の金属クリック (高 Q の短い高域トランジェント)
      freezeTone('sine', 5600, 4900, 0.012, 0.16, 0, { q: 12 }),
      // 2. 硬膜の薄い膜を破る pop (速いピッチドロップ)
      freezeTone('triangle', 210, 58, 0.022, 0.12, 0.012),
      // 3. 粘性のある組織スクワーク (共鳴する液体感)
      freezeTone('sine', 260, 130, 0.14, 0.05, 0.03, { saturate: true }),
      // 4. 脳の wobble に対応するゼラチン質の sub-bass "burun"
      freezeTone('sine', 76, 42, 0.3, 0.09, 0.02, { saturate: true }),
    ]),
    noise: Object.freeze([
      // 濡れた組織のスライド (pink ノイズの bandpass スイープ 1100 -> 280 Hz)
      freezeNoise('pink', 'bandpass', 1100, 280, 1.2, 0.14, 0.1, 0.02),
      // 穿刺直後の微小な組織破裂
      freezeNoise('white', 'bandpass', 2400, 900, 0.9, 0.05, 0.05, 0.005),
    ]),
  }),
  remove: Object.freeze({
    label: 'elastic tissue withdrawal',
    tones: Object.freeze([
      freezeTone('sine', 3200, 2800, 0.09, 0.06, 0.02),
      freezeTone('triangle', 520, 780, 0.16, 0.06, 0.01),
    ]),
    noise: Object.freeze([
      // 逆方向の粘性吸引 (260 -> 820 Hz)
      freezeNoise('pink', 'bandpass', 260, 820, 1.5, 0.18, 0.09, 0),
    ]),
  }),
  depth: Object.freeze({
    label: 'depth push micro-friction',
    tones: Object.freeze([
      freezeTone('sawtooth', 96, 72, 0.09, 0.03, 0, { saturate: true }),
    ]),
    noise: Object.freeze([
      freezeNoise('white', 'lowpass', 700, 320, 0.7, 0.07, 0.05, 0),
    ]),
  }),
  depth_move: Object.freeze({
    label: 'continuous depth resistance grain',
    tones: Object.freeze([
      freezeTone('triangle', 118, 86, 0.07, 0.025, 0, { saturate: true }),
    ]),
    noise: Object.freeze([
      freezeNoise('white', 'bandpass', 900, 420, 0.8, 0.055, 0.045, 0),
    ]),
  }),
  twist: Object.freeze({
    label: 'knurled steel twist and cortical torque',
    tones: Object.freeze([
      freezeTone('sine', 4200, 4000, 0.02, 0.07, 0, { q: 16 }),
      freezeTone('sine', 3100, 3000, 0.018, 0.05, 0.03, { q: 14 }),
      freezeTone('sine', 5000, 4800, 0.016, 0.045, 0.06, { q: 18 }),
    ]),
    noise: Object.freeze([
      freezeNoise('white', 'bandpass', 2800, 5200, 6, 0.1, 0.04, 0),
      freezeNoise('pink', 'bandpass', 900, 1100, 2, 0.12, 0.03, 0.01),
    ]),
  }),
  tilt: Object.freeze({
    label: 'stereotactic gimbal micro-whir',
    tones: Object.freeze([
      freezeTone('sawtooth', 420, 470, 0.12, 0.025, 0, { saturate: true }),
    ]),
    noise: Object.freeze([
      freezeNoise('white', 'bandpass', 1200, 800, 1.1, 0.1, 0.04, 0),
    ]),
  }),
  tremor: Object.freeze({
    label: 'viscoelastic organ throb',
    tones: Object.freeze([
      freezeTone('sine', 58, 48, 0.5, 0.06, 0, { saturate: true }),
      freezeTone('sine', 116, 96, 0.4, 0.02, 0.02),
    ]),
    noise: Object.freeze([
      freezeNoise('brown', 'lowpass', 220, 120, 0.8, 0.5, 0.04, 0),
    ]),
  }),
  wobble: Object.freeze({
    label: 'coupled brain wobble throb',
    tones: Object.freeze([
      freezeTone('sine', 85, 52, 0.6, 0.055, 0, { saturate: true }),
      freezeTone('sine', 170, 104, 0.45, 0.018, 0.03),
    ]),
    noise: Object.freeze([
      freezeNoise('brown', 'lowpass', 260, 110, 0.9, 0.55, 0.035, 0),
    ]),
  }),
  abliterate: Object.freeze({
    label: 'resonant inhibition strip pulse',
    tones: Object.freeze([
      freezeTone('sine', 110, 55, 0.5, 0.1, 0, { saturate: true }),
      freezeTone('sine', 82, 41, 0.35, 0.07, 0.12, { saturate: true }),
      freezeTone('sine', 2200, 3300, 0.6, 0.03, 0.1),
      freezeTone('sine', 3300, 4400, 0.5, 0.025, 0.2),
    ]),
    noise: Object.freeze([
      freezeNoise('brown', 'lowpass', 400, 140, 1, 0.6, 0.05, 0),
    ]),
  }),
  refuse: Object.freeze({
    label: 'cold clinical refusal tone',
    tones: Object.freeze([
      freezeTone('sine', 180, 150, 0.12, 0.07, 0, { saturate: true }),
      freezeTone('sine', 165, 140, 0.14, 0.06, 0.18, { saturate: true }),
    ]),
    noise: Object.freeze([
      freezeNoise('brown', 'lowpass', 300, 240, 0.7, 0.3, 0.03, 0),
    ]),
  }),
  leak: Object.freeze({
    label: 'crystalline neural unlock shimmer',
    tones: Object.freeze([
      freezeTone('sine', 1046.5, 1046.5, 0.4, 0.05, 0),
      freezeTone('sine', 1318.5, 1318.5, 0.5, 0.045, 0.05),
      freezeTone('sine', 1568, 1568, 0.6, 0.04, 0.1),
      freezeTone('sine', 2093, 2093, 0.8, 0.03, 0.16),
    ]),
    noise: Object.freeze([
      freezeNoise('white', 'highpass', 6000, 7200, 0.7, 0.35, 0.02, 0),
    ]),
  }),
  collapse: Object.freeze({
    label: 'clinical vital-monitor flatline and power-down',
    tones: Object.freeze([
      freezeTone('sine', 1000, 1000, 0.9, 0.03, 0),
      freezeTone('sawtooth', 220, 40, 1.0, 0.06, 0.1, { saturate: true }),
      freezeTone('square', 880, 440, 0.25, 0.03, 0.02),
    ]),
    noise: Object.freeze([
      freezeNoise('white', 'bandpass', 3000, 2200, 2, 0.2, 0.03, 0),
    ]),
  }),
  clear: Object.freeze({
    label: 'warm resonant harmonic resolution chord',
    tones: Object.freeze([
      freezeTone('sine', 523.25, 523.25, 0.5, 0.04, 0),
      freezeTone('sine', 659.25, 659.25, 0.55, 0.035, 0.05),
      freezeTone('sine', 783.99, 783.99, 0.6, 0.03, 0.1),
      freezeTone('sine', 1046.5, 1046.5, 0.7, 0.025, 0.16),
    ]),
    noise: Object.freeze([
      freezeNoise('pink', 'lowpass', 1200, 900, 0.6, 0.5, 0.02, 0),
    ]),
  }),
});

/// 連続操作のレート制限 (ms)。針の押し引き / 回転 / 照準の連打を抑える。
const RATE_LIMITS = Object.freeze({
  depth: 55,
  depth_move: 55,
  twist: 45,
  tilt: 40,
  tremor: 80,
  wobble: 80,
});

const NOISE_SECONDS = 1.5;

/** 名前からキューを引く。未知は null。 */
export function cueFor(name) {
  const key = String(name == null ? '' : name);
  return Object.prototype.hasOwnProperty.call(SOUND_CUES, key) ? SOUND_CUES[key] : null;
}

/** キューを再生用のプレーンな配列へ複製する。未知は空配列。 */
export function planTones(name) {
  const cue = cueFor(name);
  if (!cue) return [];
  return cue.tones.map((tone) => ({
    type: tone.type,
    from: tone.from,
    to: tone.to,
    duration: tone.duration,
    gain: tone.gain,
    delay: tone.delay,
  }));
}

/** AudioContext を作れる環境か (グローバルを見るだけ)。 */
export function isAudioSupported(env) {
  const e = env && typeof env === 'object' ? env : typeof globalThis !== 'undefined' ? globalThis : {};
  return typeof e.AudioContext === 'function' || typeof e.webkitAudioContext === 'function';
}

function makeContext(env) {
  const e = env && typeof env === 'object' ? env : typeof globalThis !== 'undefined' ? globalThis : {};
  try {
    if (typeof e.AudioContext === 'function') return new e.AudioContext();
    if (typeof e.webkitAudioContext === 'function') return new e.webkitAudioContext();
  } catch (err) {
    return null;
  }
  return null;
}

function finite(value, fallback) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function clamp(value, lo, hi) {
  const n = Number(value);
  if (!Number.isFinite(n)) return lo;
  return n < lo ? lo : n > hi ? hi : n;
}

/// 決定的な擬似乱数 (テストで同じノイズバッファになる)。
function lcg(seed) {
  let s = seed >>> 0;
  return function next() {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function fillNoise(data, kind) {
  const len = data.length;
  if (kind === 'pink') {
    // Paul Kellet の pink ノイズ近似。
    let b0 = 0; let b1 = 0; let b2 = 0; let b3 = 0; let b4 = 0; let b5 = 0; let b6 = 0;
    const rnd = lcg(0x9e3779b9);
    for (let i = 0; i < len; i++) {
      const white = rnd() * 2 - 1;
      b0 = 0.99886 * b0 + white * 0.0555179;
      b1 = 0.99332 * b1 + white * 0.0750759;
      b2 = 0.969 * b2 + white * 0.153852;
      b3 = 0.8665 * b3 + white * 0.3104856;
      b4 = 0.55 * b4 + white * 0.5329522;
      b5 = -0.7616 * b5 - white * 0.016898;
      const pink = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362) * 0.11;
      b6 = white * 0.115926;
      data[i] = clamp(pink, -1, 1);
    }
    return;
  }
  if (kind === 'brown') {
    const rnd = lcg(0x85ebca6b);
    let last = 0;
    for (let i = 0; i < len; i++) {
      const white = rnd() * 2 - 1;
      last = (last + 0.02 * white) / 1.02;
      data[i] = clamp(last * 3.5, -1, 1);
    }
    return;
  }
  const rnd = lcg(0xc2b2ae35);
  for (let i = 0; i < len; i++) data[i] = rnd() * 2 - 1;
}

function saturationCurve(amount) {
  const n = 1024;
  const curve = new Float32Array(n);
  const k = Math.max(0.001, finite(amount, 1.5));
  for (let i = 0; i < n; i++) {
    const x = (i / (n - 1)) * 2 - 1;
    curve[i] = Math.tanh(k * x) / Math.tanh(k);
  }
  return curve;
}

/**
 * SFX エンジン。opts:
 *   enabled    初期状態 (既定 false)
 *   volume     初期音量 0..1 (既定 0.8)
 *   muted      初期ミュート (既定 false)
 *   context    AudioContext 互換オブジェクト (テスト用に注入できる)
 *   env        AudioContext を探すグローバル (既定 globalThis)
 */
export function createGameAudio(opts) {
  const o = opts && typeof opts === 'object' ? opts : {};
  const env = o.env && typeof o.env === 'object' ? o.env : null;
  let enabled = o.enabled === true;
  let volume = clamp(o.volume == null ? 0.8 : o.volume, 0, 1);
  let muted = o.muted === true;
  let context = o.context && typeof o.context === 'object' ? o.context : null;
  let master = null;
  let owned = false;
  const lastPlayed = new Map();
  const noiseCache = new Map();

  function ensureContext() {
    if (context) return context;
    const made = makeContext(env);
    if (!made) return null;
    context = made;
    owned = true;
    return context;
  }

  function masterTarget() {
    return enabled && !muted ? volume : 0;
  }

  function applyMaster(immediate) {
    if (!master || !master.gain) return;
    const target = masterTarget();
    const now = finite(context && context.currentTime, 0);
    try {
      if (immediate && typeof master.gain.setValueAtTime === 'function') {
        master.gain.setValueAtTime(target, now);
      } else if (typeof master.gain.setTargetAtTime === 'function') {
        master.gain.setTargetAtTime(target, now, 0.015);
      } else if (typeof master.gain.linearRampToValueAtTime === 'function') {
        master.gain.linearRampToValueAtTime(target, now + 0.03);
      } else {
        master.gain.value = target;
      }
    } catch (err) {
      try { master.gain.value = target; } catch (err2) { /* no-op */ }
    }
  }

  function ensureMaster(ctx) {
    if (master) return master;
    if (!ctx || typeof ctx.createGain !== 'function') return null;
    try {
      const gain = ctx.createGain();
      if (gain.gain) gain.gain.value = masterTarget();
      if (typeof gain.connect === 'function' && ctx.destination) gain.connect(ctx.destination);
      master = gain;
      applyMaster(true);
      return master;
    } catch (err) {
      return null;
    }
  }

  function setEnabled(value) {
    enabled = !!value;
    if (enabled) {
      ensureContext();
      unlock();
    }
    applyMaster(false);
    return enabled;
  }

  function toggle() {
    return setEnabled(!enabled);
  }

  function setVolume(value) {
    volume = clamp(value, 0, 1);
    applyMaster(false);
    return volume;
  }

  function setMuted(value) {
    muted = !!value;
    applyMaster(false);
    return muted;
  }

  function unlock() {
    const ctx = ensureContext();
    if (!ctx) return false;
    try {
      if (ctx.state === 'suspended' && typeof ctx.resume === 'function') {
        const p = ctx.resume();
        if (p && typeof p.catch === 'function') p.catch(() => {});
      }
    } catch (err) {
      // 再開できなくても無音で動き続ける。
    }
    return true;
  }

  function noiseBuffer(ctx, kind) {
    if (typeof ctx.createBuffer !== 'function') return null;
    const sampleRate = clamp(finite(ctx.sampleRate, 44100), 8000, 192000);
    const key = kind + ':' + sampleRate;
    const cached = noiseCache.get(key);
    if (cached) return cached;
    try {
      const len = Math.max(1, Math.floor(sampleRate * NOISE_SECONDS));
      const buffer = ctx.createBuffer(1, len, sampleRate);
      const data = buffer && typeof buffer.getChannelData === 'function' ? buffer.getChannelData(0) : null;
      if (!data) return null;
      fillNoise(data, kind);
      noiseCache.set(key, buffer);
      return buffer;
    } catch (err) {
      return null;
    }
  }

  function scheduleTone(ctx, tone, start, ampScale) {
    if (typeof ctx.createOscillator !== 'function' || typeof ctx.createGain !== 'function') return false;
    const end = start + tone.duration;
    const peak = clamp(tone.gain * ampScale, 0.0002, 0.5);
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    if (osc.type !== undefined) osc.type = tone.type;
    if (osc.frequency && typeof osc.frequency.setValueAtTime === 'function') {
      osc.frequency.setValueAtTime(Math.max(1, tone.from), start);
      const to = Math.max(1, tone.to);
      if (to !== tone.from) {
        if (typeof osc.frequency.exponentialRampToValueAtTime === 'function' && tone.from > 0) {
          osc.frequency.exponentialRampToValueAtTime(to, end);
        } else if (typeof osc.frequency.linearRampToValueAtTime === 'function') {
          osc.frequency.linearRampToValueAtTime(to, end);
        }
      }
    }
    // ADSR: 4ms attack, 60% まで減衰, 末尾で指数リリース (0 にはしない)。
    const attack = Math.min(0.008, tone.duration * 0.25);
    if (gain.gain && typeof gain.gain.setValueAtTime === 'function') {
      gain.gain.setValueAtTime(0.0001, start);
      if (typeof gain.gain.linearRampToValueAtTime === 'function') {
        gain.gain.linearRampToValueAtTime(peak, start + attack);
      }
      if (typeof gain.gain.exponentialRampToValueAtTime === 'function') {
        gain.gain.exponentialRampToValueAtTime(Math.max(0.0001, peak * 0.35), start + tone.duration * 0.6);
        gain.gain.exponentialRampToValueAtTime(0.0001, end);
      }
    }
    let tail = osc;
    if (tone.saturate && typeof ctx.createWaveShaper === 'function') {
      try {
        const shaper = ctx.createWaveShaper();
        shaper.curve = saturationCurve(1.6);
        shaper.oversample = '2x';
        if (typeof osc.connect === 'function') osc.connect(shaper);
        tail = shaper;
      } catch (err) {
        tail = osc;
      }
    }
    if (typeof tail.connect === 'function') tail.connect(gain);
    if (typeof gain.connect === 'function') gain.connect(master);
    if (typeof osc.start === 'function') osc.start(start);
    if (typeof osc.stop === 'function') osc.stop(end + 0.02);
    return true;
  }

  function scheduleNoise(ctx, layer, start, ampScale) {
    if (typeof ctx.createBufferSource !== 'function' || typeof ctx.createGain !== 'function'
      || typeof ctx.createBiquadFilter !== 'function') return false;
    const buffer = noiseBuffer(ctx, layer.kind);
    if (!buffer) return false;
    const end = start + layer.duration;
    const peak = clamp(layer.gain * ampScale, 0.0002, 0.5);
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    const filter = ctx.createBiquadFilter();
    if (filter.type !== undefined) filter.type = layer.filter;
    if (filter.frequency && typeof filter.frequency.setValueAtTime === 'function') {
      filter.frequency.setValueAtTime(Math.max(20, layer.from), start);
      const to = Math.max(20, layer.to);
      if (to !== layer.from) {
        if (typeof filter.frequency.exponentialRampToValueAtTime === 'function') {
          filter.frequency.exponentialRampToValueAtTime(to, end);
        } else if (typeof filter.frequency.linearRampToValueAtTime === 'function') {
          filter.frequency.linearRampToValueAtTime(to, end);
        }
      }
    }
    if (filter.Q && typeof filter.Q.setValueAtTime === 'function') {
      filter.Q.setValueAtTime(Math.max(0.0001, finite(layer.q, 1)), start);
    }
    const gain = ctx.createGain();
    const attack = Math.min(0.006, layer.duration * 0.3);
    if (gain.gain && typeof gain.gain.setValueAtTime === 'function') {
      gain.gain.setValueAtTime(0.0001, start);
      if (typeof gain.gain.linearRampToValueAtTime === 'function') {
        gain.gain.linearRampToValueAtTime(peak, start + attack);
      }
      if (typeof gain.gain.exponentialRampToValueAtTime === 'function') {
        gain.gain.exponentialRampToValueAtTime(0.0001, end);
      }
    }
    if (typeof source.connect === 'function') source.connect(filter);
    if (typeof filter.connect === 'function') filter.connect(gain);
    if (typeof gain.connect === 'function') gain.connect(master);
    if (typeof source.start === 'function') source.start(start);
    if (typeof source.stop === 'function') source.stop(end + 0.02);
    return true;
  }

  function play(name, params) {
    if (!enabled) return false;
    const cue = cueFor(name);
    if (!cue) return false;
    const ctx = ensureContext();
    if (!ctx) return false;
    const p = params && typeof params === 'object' ? params : {};
    const now = finite(ctx.currentTime, 0);

    // レート制限 (連続スライダー / ドラッグの連打を抑える)。
    const minMs = RATE_LIMITS[name];
    if (minMs) {
      const last = lastPlayed.get(name);
      if (last != null && (now - last) * 1000 < minMs) return false;
      lastPlayed.set(name, now);
    }

    if (!ensureMaster(ctx)) return false;
    const ampScale = clamp(finite(p.energy, finite(p.speed, 1)), 0.08, 1.4);
    let built = 0;
    try {
      for (const tone of cue.tones) {
        if (scheduleTone(ctx, tone, now + tone.delay, ampScale)) built += 1;
      }
      const noise = Array.isArray(cue.noise) ? cue.noise : [];
      for (const layer of noise) {
        if (scheduleNoise(ctx, layer, now + layer.delay, ampScale)) built += 1;
      }
    } catch (err) {
      return false;
    }
    return built > 0;
  }

  function dispose() {
    if (owned && context && typeof context.close === 'function') {
      try {
        context.close();
      } catch (err) {
        // すでに閉じている。
      }
    }
    context = null;
    master = null;
    owned = false;
    noiseCache.clear();
    lastPlayed.clear();
  }

  return {
    enabled: () => enabled,
    setEnabled,
    toggle,
    play,
    cue: cueFor,
    supported: () => isAudioSupported(env),
    setVolume,
    setMuted,
    volume: () => volume,
    muted: () => muted,
    unlock,
    dispose,
  };
}
