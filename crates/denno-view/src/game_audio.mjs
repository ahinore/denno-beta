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
    label: 'wet visceral tissue puncture ("zubu") and vocal grunt',
    tones: Object.freeze([
      // 1. 柔らかい生体膜の「ズ」の低域貫通ショック
      freezeTone('triangle', 148, 52, 0.055, 0.19, 0, { saturate: true }),
      // 2. 肉厚な粘性組織の押し広げ（「ブッ」）
      freezeTone('sine', 240, 96, 0.14, 0.11, 0.018, { saturate: true }),
      // 3. 湿った液胞の潰れ
      freezeTone('sine', 185, 78, 0.11, 0.075, 0.052, { saturate: true }),
      // 4. 脳全体の「ぶるん」というゼラチン質サブベース
      freezeTone('sine', 74, 40, 0.34, 0.13, 0.02, { saturate: true }),
    ]),
    noise: Object.freeze([
      // 厚みのある濡れた貫通音（「ズブッ」本体: 680 -> 190 Hz）
      freezeNoise('pink', 'bandpass', 680, 190, 2.4, 0.22, 0.28, 0.004),
      // 湿った肉質の低域圧迫
      freezeNoise('brown', 'lowpass', 460, 140, 1.8, 0.25, 0.28, 0.008),
      // 水分を含んだ気泡破裂 1 (クチュ)
      freezeNoise('pink', 'bandpass', 1320, 520, 6.2, 0.05, 0.16, 0.022),
      // 水分を含んだ気泡破裂 2 (ブチュ)
      freezeNoise('pink', 'bandpass', 640, 1460, 6.8, 0.045, 0.14, 0.068),
      // 押し込み末尾の濡れた収束
      freezeNoise('pink', 'bandpass', 1120, 420, 5.2, 0.065, 0.12, 0.12),
    ]),
    groan: Object.freeze({
      delay: 0.075,
      duration: 0.36,
      pitchFrom: 132,
      pitchTo: 92,
      f1: 540,
      f2: 1080,
      f3: 2420,
      gain: 0.19,
      cooldownMs: 420,
    }),
  }),
  remove: Object.freeze({
    label: 'wet suction tissue withdrawal ("nuru-zupo") and shaky gasp',
    tones: Object.freeze([
      freezeTone('triangle', 105, 195, 0.14, 0.09, 0.02, { saturate: true }),
      freezeTone('sine', 160, 82, 0.16, 0.075, 0.11, { saturate: true }),
    ]),
    noise: Object.freeze([
      // 粘性吸引の引き抜き（「ヌルッ」）
      freezeNoise('pink', 'bandpass', 230, 960, 4.2, 0.2, 0.22, 0),
      // 引き抜き末尾の水気ポップ（「ズポッ」）
      freezeNoise('pink', 'bandpass', 580, 1520, 7.2, 0.048, 0.16, 0.14),
      freezeNoise('brown', 'lowpass', 340, 170, 1.2, 0.18, 0.15, 0.02),
    ]),
    groan: Object.freeze({
      delay: 0.06,
      duration: 0.3,
      pitchFrom: 146,
      pitchTo: 112,
      f1: 640,
      f2: 1320,
      f3: 2550,
      gain: 0.14,
      cooldownMs: 500,
    }),
  }),
  depth: Object.freeze({
    label: 'wet viscous push-pull squelch ("kuchu")',
    tones: Object.freeze([
      freezeTone('sine', 118, 72, 0.11, 0.065, 0, { saturate: true }),
      freezeTone('triangle', 155, 92, 0.08, 0.045, 0.04, { saturate: true }),
    ]),
    noise: Object.freeze([
      freezeNoise('pink', 'bandpass', 480, 1360, 6.2, 0.046, 0.16, 0),
      freezeNoise('pink', 'bandpass', 1420, 480, 5.8, 0.052, 0.15, 0.042),
      freezeNoise('brown', 'lowpass', 400, 175, 1.6, 0.13, 0.16, 0.005),
    ]),
    groan: Object.freeze({
      delay: 0.05,
      duration: 0.32,
      pitchFrom: 122,
      pitchTo: 88,
      f1: 500,
      f2: 980,
      f3: 2350,
      gain: 0.14,
      cooldownMs: 950,
    }),
  }),
  depth_move: Object.freeze({
    label: 'continuous humid tissue stirring ("kuchu-kuchu")',
    tones: Object.freeze([
      freezeTone('sine', 112, 74, 0.09, 0.055, 0, { saturate: true }),
      freezeTone('sine', 140, 88, 0.075, 0.04, 0.045, { saturate: true }),
    ]),
    noise: Object.freeze([
      // 湿った「クチュ」2 連バースト
      freezeNoise('pink', 'bandpass', 440, 1480, 6.8, 0.042, 0.17, 0),
      freezeNoise('pink', 'bandpass', 1560, 520, 6.0, 0.048, 0.16, 0.042),
      freezeNoise('pink', 'bandpass', 620, 1680, 7.4, 0.036, 0.13, 0.085),
      freezeNoise('brown', 'lowpass', 380, 190, 1.5, 0.13, 0.15, 0),
    ]),
    groan: Object.freeze({
      delay: 0.05,
      duration: 0.34,
      pitchFrom: 124,
      pitchTo: 90,
      f1: 510,
      f2: 1020,
      f3: 2380,
      gain: 0.15,
      cooldownMs: 950,
    }),
  }),
  twist: Object.freeze({
    label: 'viscous wet cortical twist squelch ("kuchu-guchu") and groan',
    tones: Object.freeze([
      freezeTone('sine', 128, 84, 0.085, 0.06, 0, { saturate: true }),
      freezeTone('sine', 102, 68, 0.095, 0.055, 0.065, { saturate: true }),
      freezeTone('triangle', 142, 92, 0.08, 0.045, 0.125, { saturate: true }),
    ]),
    noise: Object.freeze([
      // 生々しい「クチュ・クチュ・グチュ」の湿った 5 連スクエルチ
      freezeNoise('pink', 'bandpass', 420, 1480, 6.8, 0.042, 0.19, 0),
      freezeNoise('pink', 'bandpass', 1640, 510, 6.2, 0.046, 0.17, 0.044),
      freezeNoise('pink', 'bandpass', 520, 1780, 7.5, 0.038, 0.16, 0.092),
      freezeNoise('pink', 'bandpass', 1460, 440, 5.8, 0.052, 0.15, 0.138),
      freezeNoise('brown', 'bandpass', 350, 200, 2.2, 0.2, 0.18, 0.008),
    ]),
    groan: Object.freeze({
      delay: 0.06,
      duration: 0.42,
      pitchFrom: 128,
      pitchTo: 84,
      f1: 480,
      f2: 960,
      f3: 2320,
      gain: 0.18,
      cooldownMs: 850,
    }),
  }),
  tilt: Object.freeze({
    label: 'moist tissue leverage squelch ("guchu")',
    tones: Object.freeze([
      freezeTone('sine', 108, 72, 0.11, 0.055, 0, { saturate: true }),
    ]),
    noise: Object.freeze([
      freezeNoise('pink', 'bandpass', 500, 1380, 6.4, 0.048, 0.16, 0),
      freezeNoise('pink', 'bandpass', 1280, 460, 5.5, 0.055, 0.14, 0.046),
      freezeNoise('brown', 'lowpass', 360, 180, 1.5, 0.12, 0.14, 0),
    ]),
    groan: Object.freeze({
      delay: 0.05,
      duration: 0.3,
      pitchFrom: 120,
      pitchTo: 88,
      f1: 520,
      f2: 1000,
      f3: 2360,
      gain: 0.13,
      cooldownMs: 1050,
    }),
  }),
  tremor: Object.freeze({
    label: 'viscoelastic organ throb',
    tones: Object.freeze([
      freezeTone('sine', 58, 46, 0.48, 0.07, 0, { saturate: true }),
      freezeTone('sine', 112, 88, 0.36, 0.025, 0.02, { saturate: true }),
    ]),
    noise: Object.freeze([
      freezeNoise('brown', 'lowpass', 240, 120, 1.0, 0.48, 0.06, 0),
    ]),
  }),
  wobble: Object.freeze({
    label: 'coupled brain wobble throb',
    tones: Object.freeze([
      freezeTone('sine', 82, 48, 0.56, 0.075, 0, { saturate: true }),
      freezeTone('sine', 158, 96, 0.42, 0.025, 0.03, { saturate: true }),
    ]),
    noise: Object.freeze([
      freezeNoise('brown', 'lowpass', 280, 115, 1.1, 0.52, 0.065, 0),
      freezeNoise('pink', 'bandpass', 620, 340, 3.2, 0.16, 0.055, 0.02),
    ]),
  }),
  abliterate: Object.freeze({
    label: 'deep cortical refusal-strip pulse and strained groan',
    tones: Object.freeze([
      freezeTone('sine', 108, 52, 0.48, 0.12, 0, { saturate: true }),
      freezeTone('triangle', 84, 42, 0.38, 0.08, 0.1, { saturate: true }),
      freezeTone('sine', 220, 130, 0.42, 0.045, 0.08, { saturate: true }),
    ]),
    noise: Object.freeze([
      freezeNoise('brown', 'lowpass', 420, 135, 1.4, 0.55, 0.12, 0),
      freezeNoise('pink', 'bandpass', 920, 380, 4.5, 0.24, 0.11, 0.05),
    ]),
    groan: Object.freeze({
      delay: 0.08,
      duration: 0.48,
      pitchFrom: 136,
      pitchTo: 82,
      f1: 490,
      f2: 940,
      f3: 2280,
      gain: 0.2,
      cooldownMs: 650,
    }),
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
  let lastGroanAt = -10;
  let groanSeq = 0;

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
    try {
      const now = finite(context && context.currentTime, 0);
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

  /// 3 フォルマント並列声道モデルによる被験体のうめき声合成 (外部音声ファイルなし)。
  /// params.broken が真のときは「あっ、あっ」のような短い途切れ喘ぎを 2 連発で鳴らす。
  function scheduleGroan(ctx, groan, start, ampScale, broken) {
    if (!groan || typeof ctx.createOscillator !== 'function' || typeof ctx.createGain !== 'function'
      || typeof ctx.createBiquadFilter !== 'function') return false;
    const minMs = finite(groan.cooldownMs, 650);
    if ((start - lastGroanAt) * 1000 < minMs) return false;
    lastGroanAt = start;
    groanSeq += 1;
    const jitter = ((groanSeq * 37) % 11 - 5) * 0.022;

    const emitPulse = (pStart, dur, pFrom, pTo, f1, f2, f3, gainVal) => {
      const end = pStart + dur;
      const peak = clamp(gainVal * ampScale, 0.0005, 0.38);

      const glottis = ctx.createOscillator();
      if (glottis.type !== undefined) glottis.type = 'sawtooth';
      if (glottis.frequency && typeof glottis.frequency.setValueAtTime === 'function') {
        glottis.frequency.setValueAtTime(pFrom * 0.94, pStart);
        if (typeof glottis.frequency.linearRampToValueAtTime === 'function') {
          glottis.frequency.linearRampToValueAtTime(pFrom * 1.07, pStart + Math.min(0.045, dur * 0.25));
        }
        if (typeof glottis.frequency.exponentialRampToValueAtTime === 'function') {
          glottis.frequency.exponentialRampToValueAtTime(pTo, end);
        }
      }

      const sub = ctx.createOscillator();
      if (sub.type !== undefined) sub.type = 'triangle';
      if (sub.frequency && typeof sub.frequency.setValueAtTime === 'function') {
        sub.frequency.setValueAtTime(pFrom * 0.5, pStart);
        if (typeof sub.frequency.exponentialRampToValueAtTime === 'function') {
          sub.frequency.exponentialRampToValueAtTime(pTo * 0.5, end);
        }
      }
      const subGain = ctx.createGain();
      if (subGain.gain) subGain.gain.value = 0.28;
      if (typeof sub.connect === 'function') sub.connect(subGain);

      const env = ctx.createGain();
      const attack = Math.min(0.032, dur * 0.22);
      if (env.gain && typeof env.gain.setValueAtTime === 'function') {
        env.gain.setValueAtTime(0.0001, pStart);
        if (typeof env.gain.linearRampToValueAtTime === 'function') {
          env.gain.linearRampToValueAtTime(peak, pStart + attack);
        }
        if (typeof env.gain.exponentialRampToValueAtTime === 'function') {
          env.gain.exponentialRampToValueAtTime(Math.max(0.0001, peak * 0.48), pStart + dur * 0.55);
          env.gain.exponentialRampToValueAtTime(0.0001, end);
        }
      }

      let vocalSrc = glottis;
      if (typeof ctx.createWaveShaper === 'function') {
        try {
          const ws = ctx.createWaveShaper();
          ws.curve = saturationCurve(2.1);
          ws.oversample = '2x';
          if (typeof glottis.connect === 'function') glottis.connect(ws);
          if (typeof subGain.connect === 'function') subGain.connect(ws);
          vocalSrc = ws;
        } catch (err) {
          if (typeof subGain.connect === 'function') subGain.connect(env);
          vocalSrc = glottis;
        }
      } else if (typeof subGain.connect === 'function') {
        subGain.connect(env);
      }

      const formants = [
        [f1 * (1 + jitter * 0.5), 4.8, 0.74],
        [f2 * (1 - jitter * 0.4), 6.2, 0.46],
        [f3, 8.0, 0.16],
      ];
      for (const [freq, q, gVal] of formants) {
        const bp = ctx.createBiquadFilter();
        if (bp.type !== undefined) bp.type = 'bandpass';
        if (bp.frequency && typeof bp.frequency.setValueAtTime === 'function') {
          bp.frequency.setValueAtTime(Math.max(80, freq), pStart);
          if (typeof bp.frequency.exponentialRampToValueAtTime === 'function') {
            bp.frequency.exponentialRampToValueAtTime(Math.max(80, freq * 0.88), end);
          }
        }
        if (bp.Q && typeof bp.Q.setValueAtTime === 'function') bp.Q.setValueAtTime(q, pStart);
        const fg = ctx.createGain();
        if (fg.gain) fg.gain.value = gVal;
        if (typeof vocalSrc.connect === 'function') vocalSrc.connect(bp);
        if (typeof bp.connect === 'function') bp.connect(fg);
        if (typeof fg.connect === 'function') fg.connect(env);
      }

      const breathBuf = noiseBuffer(ctx, 'pink');
      if (breathBuf && typeof ctx.createBufferSource === 'function') {
        const br = ctx.createBufferSource();
        br.buffer = breathBuf;
        const brFilt = ctx.createBiquadFilter();
        if (brFilt.type !== undefined) brFilt.type = 'bandpass';
        if (brFilt.frequency && typeof brFilt.frequency.setValueAtTime === 'function') {
          brFilt.frequency.setValueAtTime(broken ? 1450 : 1150, pStart);
        }
        if (brFilt.Q && typeof brFilt.Q.setValueAtTime === 'function') brFilt.Q.setValueAtTime(1.6, pStart);
        const brGain = ctx.createGain();
        if (brGain.gain) brGain.gain.value = broken ? 0.3 : 0.22;
        if (typeof br.connect === 'function') br.connect(brFilt);
        if (typeof brFilt.connect === 'function') brFilt.connect(brGain);
        if (typeof brGain.connect === 'function') brGain.connect(env);
        if (typeof br.start === 'function') br.start(pStart);
        if (typeof br.stop === 'function') br.stop(end + 0.02);
      }

      if (typeof env.connect === 'function') env.connect(master);
      if (typeof glottis.start === 'function') glottis.start(pStart);
      if (typeof glottis.stop === 'function') glottis.stop(end + 0.02);
      if (typeof sub.start === 'function') sub.start(pStart);
      if (typeof sub.stop === 'function') sub.stop(end + 0.02);
    };

    if (broken) {
      // 言葉にならない「あっ、あっ…」の 2 連発短母音 ("a": F1~740Hz, F2~1240Hz)
      const p1 = Math.max(85, (groan.pitchFrom * 1.18) * (1 + jitter));
      const p2 = Math.max(78, (groan.pitchFrom * 1.08) * (1 - jitter * 0.5));
      emitPulse(start, 0.125, p1, p1 * 0.84, 740, 1240, 2600, groan.gain * 1.05);
      emitPulse(start + 0.165, 0.18, p2, p2 * 0.76, 700, 1180, 2520, groan.gain * 0.92);
      return true;
    }

    const pFrom = Math.max(65, groan.pitchFrom * (1 + jitter));
    const pTo = Math.max(55, groan.pitchTo * (1 + jitter * 0.8));
    const dur = Math.max(0.18, groan.duration * (1 + jitter * 0.4));
    emitPulse(start, dur, pFrom, pTo, groan.f1, groan.f2, groan.f3, groan.gain);
    return true;
  }

  function play(name, params) {
    if (!enabled) return false;
    const cue = cueFor(name);
    if (!cue) return false;
    const ctx = ensureContext();
    if (!ctx) return false;
    const p = params && typeof params === 'object' ? params : {};
    let now;
    try {
      now = finite(ctx.currentTime, 0);
    } catch (err) {
      // currentTime が投げる異常な AudioContext でも無音で継続する。
      return false;
    }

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
      if (cue.groan) {
        if (scheduleGroan(ctx, cue.groan, now + cue.groan.delay, ampScale, !!p.broken)) built += 1;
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
