// denno-view Brain-Probe ゲーム: 手続き型 Web Audio SFX (task 6004)。
//
// 外部アセット / 外部 URL / サンプルファイルを一切使わない。OscillatorNode と
// GainNode だけで、針の刺入クリック / ツイストの低周波ハム / リークのチャイム /
// 崩壊の警報 / 抽出成功のコードを合成する。
//
// AudioContext が無い環境 (node --test / headless / 未対応ブラウザ) でも
// createGameAudio は throw せず、play() は false を返すだけ。既定は消音で、
// 画面の 1 ボタンで切り替える。生成した AudioContext だけを close する。

export const AUDIO_SCHEMA = 1;

/// 各キューの合成レシピ。tones は同時 / 遅延付きで鳴らす。
export const SOUND_CUES = Object.freeze({
  insert: Object.freeze({
    label: 'needle insert',
    tones: Object.freeze([
      Object.freeze({ type: 'triangle', from: 880, to: 420, duration: 0.08, gain: 0.05, delay: 0 }),
    ]),
  }),
  twist: Object.freeze({
    label: 'twist hum',
    tones: Object.freeze([
      Object.freeze({ type: 'sawtooth', from: 90, to: 128, duration: 0.22, gain: 0.035, delay: 0 }),
      Object.freeze({ type: 'sine', from: 180, to: 210, duration: 0.2, gain: 0.02, delay: 0.01 }),
    ]),
  }),
  leak: Object.freeze({
    label: 'signal leak chime',
    tones: Object.freeze([
      Object.freeze({ type: 'sine', from: 1046, to: 1046, duration: 0.16, gain: 0.05, delay: 0 }),
      Object.freeze({ type: 'sine', from: 1568, to: 1568, duration: 0.22, gain: 0.04, delay: 0.09 }),
    ]),
  }),
  collapse: Object.freeze({
    label: 'collapse alarm',
    tones: Object.freeze([
      Object.freeze({ type: 'sawtooth', from: 220, to: 60, duration: 0.6, gain: 0.06, delay: 0 }),
      Object.freeze({ type: 'square', from: 110, to: 55, duration: 0.5, gain: 0.03, delay: 0.12 }),
    ]),
  }),
  clear: Object.freeze({
    label: 'extraction clear chord',
    tones: Object.freeze([
      Object.freeze({ type: 'sine', from: 523.25, to: 523.25, duration: 0.42, gain: 0.04, delay: 0 }),
      Object.freeze({ type: 'sine', from: 659.25, to: 659.25, duration: 0.42, gain: 0.035, delay: 0.05 }),
      Object.freeze({ type: 'sine', from: 783.99, to: 783.99, duration: 0.5, gain: 0.03, delay: 0.1 }),
    ]),
  }),
});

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

/**
 * SFX エンジン。opts:
 *   enabled  初期状態 (既定 false)
 *   context  AudioContext 互換オブジェクト (テスト用に注入できる)
 *   env      AudioContext を探すグローバル (既定 globalThis)
 */
export function createGameAudio(opts) {
  const o = opts && typeof opts === 'object' ? opts : {};
  const env = o.env && typeof o.env === 'object' ? o.env : null;
  let enabled = o.enabled === true;
  let context = o.context && typeof o.context === 'object' ? o.context : null;
  let owned = false;

  function ensureContext() {
    if (context) return context;
    const made = makeContext(env);
    if (!made) return null;
    context = made;
    owned = true;
    return context;
  }

  function setEnabled(value) {
    enabled = !!value;
    if (enabled) ensureContext();
    return enabled;
  }

  function toggle() {
    return setEnabled(!enabled);
  }

  function play(name) {
    if (!enabled) return false;
    const tones = planTones(name);
    if (tones.length === 0) return false;
    const ctx = ensureContext();
    if (!ctx || typeof ctx.createOscillator !== 'function' || typeof ctx.createGain !== 'function') {
      return false;
    }
    try {
      const now = Number.isFinite(Number(ctx.currentTime)) ? Number(ctx.currentTime) : 0;
      for (const tone of tones) {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        const start = now + tone.delay;
        const end = start + tone.duration;
        osc.type = tone.type;
        if (osc.frequency && typeof osc.frequency.setValueAtTime === 'function') {
          osc.frequency.setValueAtTime(tone.from, start);
          if (tone.to !== tone.from && typeof osc.frequency.linearRampToValueAtTime === 'function') {
            osc.frequency.linearRampToValueAtTime(tone.to, end);
          }
        }
        if (gain.gain && typeof gain.gain.setValueAtTime === 'function') {
          gain.gain.setValueAtTime(tone.gain, start);
          if (typeof gain.gain.exponentialRampToValueAtTime === 'function') {
            gain.gain.exponentialRampToValueAtTime(0.0001, end);
          }
        }
        if (typeof osc.connect === 'function') osc.connect(gain);
        if (typeof gain.connect === 'function' && ctx.destination) gain.connect(ctx.destination);
        if (typeof osc.start === 'function') osc.start(start);
        if (typeof osc.stop === 'function') osc.stop(end + 0.01);
      }
      return true;
    } catch (err) {
      return false;
    }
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
    owned = false;
  }

  return {
    enabled: () => enabled,
    setEnabled,
    toggle,
    play,
    cue: cueFor,
    supported: () => isAudioSupported(env),
    dispose,
  };
}
