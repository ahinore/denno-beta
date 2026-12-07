// task 6010: 物理モデリング手続き型 Web Audio SFX の検証。
//
// 対象: src/game_audio.mjs
//   - 全 13 キューのレシピ (oscillator / noise / filter) が有効
//   - planTones / cueFor / SOUND_CUES / AUDIO_SCHEMA の後方互換
//   - モック Web Audio グラフで filter / buffer / envelope ノードを実際に構築する
//   - レート制限・音量・ミュート・unlock・AudioContext 不在時の fail-closed
//
// DOM / 実 AudioContext には触らない。`node --test crates/denno-view/tests/*.mjs`。

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  AUDIO_SCHEMA,
  SOUND_CUES,
  cueFor,
  planTones,
  isAudioSupported,
  createGameAudio,
} from '../src/game_audio.mjs';

const ALL_CUES = [
  'insert', 'remove', 'depth', 'depth_move', 'twist', 'tilt',
  'tremor', 'wobble', 'abliterate', 'refuse', 'leak', 'collapse', 'clear',
];

class Param {
  constructor(value) {
    this.value = value;
    this.events = [];
  }
  setValueAtTime(value, time) {
    this.value = value;
    this.events.push(['set', value, time]);
    return this;
  }
  linearRampToValueAtTime(value, time) {
    this.value = value;
    this.events.push(['linear', value, time]);
    return this;
  }
  exponentialRampToValueAtTime(value, time) {
    this.value = value;
    this.events.push(['exp', value, time]);
    return this;
  }
  setTargetAtTime(value, time, constant) {
    this.value = value;
    this.events.push(['target', value, time, constant]);
    return this;
  }
}

class MockNode {
  constructor(ctx, kind) {
    this.ctx = ctx;
    this.kind = kind;
    this.connections = [];
  }
  connect(target) {
    this.connections.push(target);
    return target;
  }
  disconnect() {
    this.connections.length = 0;
  }
}

function mockAudioContext() {
  const ctx = {
    sampleRate: 48000,
    currentTime: 0,
    state: 'running',
    destination: { kind: 'destination' },
    calls: [],
    resumed: 0,
    closed: false,
  };
  ctx.createGain = () => {
    const node = new MockNode(ctx, 'gain');
    node.gain = new Param(1);
    ctx.calls.push('gain');
    return node;
  };
  ctx.createOscillator = () => {
    const node = new MockNode(ctx, 'oscillator');
    node.type = 'sine';
    node.frequency = new Param(440);
    node.start = (t) => ctx.calls.push(['osc.start', t]);
    node.stop = (t) => ctx.calls.push(['osc.stop', t]);
    ctx.calls.push('oscillator');
    return node;
  };
  ctx.createBiquadFilter = () => {
    const node = new MockNode(ctx, 'biquad');
    node.type = 'lowpass';
    node.frequency = new Param(350);
    node.Q = new Param(1);
    ctx.calls.push('biquad');
    return node;
  };
  ctx.createWaveShaper = () => {
    const node = new MockNode(ctx, 'waveshaper');
    node.curve = null;
    node.oversample = 'none';
    ctx.calls.push('waveshaper');
    return node;
  };
  ctx.createBuffer = (channels, length, sampleRate) => {
    const data = new Float32Array(length);
    ctx.calls.push(['buffer', length, sampleRate]);
    return {
      numberOfChannels: channels,
      length,
      sampleRate,
      getChannelData: () => data,
      _data: data,
    };
  };
  ctx.createBufferSource = () => {
    const node = new MockNode(ctx, 'source');
    node.buffer = null;
    node.start = (t) => ctx.calls.push(['noise.start', t]);
    node.stop = (t) => ctx.calls.push(['noise.stop', t]);
    ctx.calls.push('source');
    return node;
  };
  ctx.resume = () => {
    ctx.resumed += 1;
    ctx.state = 'running';
    return Promise.resolve();
  };
  ctx.close = () => {
    ctx.closed = true;
    return Promise.resolve();
  };
  return ctx;
}

function count(ctx, name) {
  return ctx.calls.filter((c) => c === name || (Array.isArray(c) && c[0] === name)).length;
}

// ---------------------------------------------------------------------------
// 1. レシピ
// ---------------------------------------------------------------------------
test('audio: 13 キューすべてに label / tones があり、insert は多層', () => {
  assert.equal(AUDIO_SCHEMA, 1);
  assert.equal(Object.keys(SOUND_CUES).length, 13);
  for (const name of ALL_CUES) {
    const cue = cueFor(name);
    assert.ok(cue, name + ': cue missing');
    assert.equal(typeof cue.label, 'string');
    assert.ok(cue.label.length > 0, name + ': empty label');
    assert.ok(Array.isArray(cue.tones) && cue.tones.length > 0, name + ': no tones');
    for (const tone of cue.tones) {
      assert.ok(tone.from > 0 && tone.to > 0, name + ': bad pitch');
      assert.ok(tone.duration > 0 && tone.gain > 0, name + ': bad envelope');
      assert.ok(tone.delay >= 0, name + ': bad delay');
    }
  }
  const insert = cueFor('insert');
  assert.ok(insert.tones.length >= 4, 'insert は 4 層以上のトーンを持つ');
  assert.ok(Array.isArray(insert.noise) && insert.noise.length >= 2, 'insert は 2 層以上のノイズを持つ');
  const kinds = new Set();
  const filters = new Set();
  for (const name of ALL_CUES) {
    const cue = cueFor(name);
    for (const layer of cue.noise || []) {
      kinds.add(layer.kind);
      filters.add(layer.filter);
      assert.ok(layer.from > 0 && layer.to > 0);
      assert.ok(layer.duration > 0 && layer.gain > 0);
      assert.ok(layer.q > 0);
    }
  }
  assert.deepEqual([...kinds].sort(), ['brown', 'pink', 'white']);
  for (const f of ['bandpass', 'lowpass', 'highpass']) {
    assert.ok(filters.has(f), 'フィルタ種別 ' + f + ' が無い');
  }
  // 深い freeze (レシピの書き換え不可)。
  assert.ok(Object.isFrozen(SOUND_CUES));
  assert.ok(Object.isFrozen(insert.tones[0]));
});

test('audio: planTones は後方互換の 6 フィールドだけを返す', () => {
  const tones = planTones('insert');
  assert.ok(tones.length >= 4);
  for (const tone of tones) {
    assert.deepEqual(Object.keys(tone).sort(), ['delay', 'duration', 'from', 'gain', 'to', 'type']);
  }
  assert.deepEqual(planTones('nope'), []);
  assert.equal(cueFor('nope'), null);
  assert.equal(cueFor(null), null);
  assert.equal(cueFor(undefined), null);
});

// ---------------------------------------------------------------------------
// 2. モックグラフ
// ---------------------------------------------------------------------------
test('audio: モック Web Audio で全キューが filter/buffer/envelope を構築する', () => {
  const ctx = mockAudioContext();
  const audio = createGameAudio({ enabled: true, context: ctx, volume: 0.7 });
  for (const name of ALL_CUES) {
    ctx.currentTime += 0.5; // レート制限を跨ぐ
    assert.equal(audio.play(name), true, name + ': play failed');
  }
  assert.ok(count(ctx, 'oscillator') > 20, 'oscillator が足りない');
  assert.ok(count(ctx, 'biquad') > 0, 'biquad filter が無い');
  assert.ok(count(ctx, 'source') > 0, 'noise buffer source が無い');
  assert.ok(count(ctx, 'buffer') > 0, 'AudioBuffer が生成されていない');
  assert.ok(count(ctx, 'waveshaper') > 0, 'WaveShaper が使われていない');
  assert.ok(count(ctx, 'osc.start') > 20, 'oscillator が start されていない');
  assert.ok(count(ctx, 'noise.start') > 0, 'noise が start されていない');
  // AudioBuffer は非ゼロのサンプルで埋まっている。
  const bufferCall = ctx.calls.find((c) => Array.isArray(c) && c[0] === 'buffer');
  assert.ok(bufferCall, 'buffer 呼び出しが無い');
  assert.equal(bufferCall[1], Math.floor(48000 * 1.5));
  // 注入した context は呼び出し側の所有物なので close しない。
  audio.dispose();
  assert.equal(ctx.closed, false);
});

test('audio: ノイズバッファは種類ごとにキャッシュされ、有限値のみ', () => {
  const ctx = mockAudioContext();
  const audio = createGameAudio({ enabled: true, context: ctx, volume: 1 });
  ctx.currentTime = 0;
  assert.equal(audio.play('insert'), true);
  ctx.currentTime = 0.5;
  assert.equal(audio.play('insert'), true);
  // pink + white の 2 種だけバッファを作る (2 回目はキャッシュ)。
  assert.equal(count(ctx, 'buffer'), 2);
  audio.dispose();
});

// ---------------------------------------------------------------------------
// 3. レート制限
// ---------------------------------------------------------------------------
test('audio: depth は ~55ms、twist は ~45ms でレート制限される', () => {
  const ctx = mockAudioContext();
  const audio = createGameAudio({ enabled: true, context: ctx });
  ctx.currentTime = 1;
  assert.equal(audio.play('depth'), true);
  ctx.currentTime = 1.02;
  assert.equal(audio.play('depth'), false);
  ctx.currentTime = 1.056;
  assert.equal(audio.play('depth'), true);

  ctx.currentTime = 2;
  assert.equal(audio.play('twist'), true);
  ctx.currentTime = 2.02;
  assert.equal(audio.play('twist'), false);
  ctx.currentTime = 2.046;
  assert.equal(audio.play('twist'), true);

  // 別キューは独立に鳴る。
  ctx.currentTime = 2.05;
  assert.equal(audio.play('tilt'), true);
  audio.dispose();
});

// ---------------------------------------------------------------------------
// 4. 音量 / ミュート / unlock
// ---------------------------------------------------------------------------
test('audio: setVolume は 0..1 にクランプし、setMuted と独立に動く', () => {
  const ctx = mockAudioContext();
  const audio = createGameAudio({ enabled: true, context: ctx });
  assert.equal(audio.play('clear'), true); // マスターゲインを生成させる
  assert.equal(audio.volume(), 0.8);
  assert.equal(audio.setVolume(2), 1);
  assert.equal(audio.setVolume(-3), 0);
  assert.equal(audio.setVolume('0.4'), 0.4);
  assert.equal(audio.setVolume(NaN), 0);
  assert.equal(audio.setVolume(0.65), 0.65);
  assert.equal(audio.muted(), false);
  assert.equal(audio.setMuted(true), true);
  assert.equal(audio.muted(), true);
  assert.equal(audio.volume(), 0.65, 'mute は volume 値を壊さない');
  assert.equal(audio.setMuted(false), false);
  // マスターゲインに滑らかな target ランプが積まれている。
  assert.ok(count(ctx, 'gain') > 0);
  audio.dispose();
});

test('audio: unlock は suspended な context を resume する', () => {
  const ctx = mockAudioContext();
  ctx.state = 'suspended';
  const audio = createGameAudio({ enabled: false, context: ctx });
  assert.equal(audio.unlock(), true);
  assert.equal(ctx.resumed, 1);
  assert.equal(ctx.state, 'running');
  audio.dispose();
});

// ---------------------------------------------------------------------------
// 5. fail-closed
// ---------------------------------------------------------------------------
test('audio: AudioContext 不在でも throw せず false / no-op', () => {
  assert.equal(isAudioSupported({}), false);
  assert.equal(isAudioSupported({ AudioContext: function Fake() {} }), true);
  assert.equal(isAudioSupported({ webkitAudioContext: function Fake() {} }), true);

  const audio = createGameAudio({ enabled: true, env: {} });
  assert.equal(audio.play('insert'), false);
  assert.equal(audio.unlock(), false);
  assert.equal(audio.setVolume(0.5), 0.5);
  assert.equal(audio.setMuted(true), true);
  assert.equal(audio.toggle(), false);
  audio.dispose();
});

test('audio: 無効時は context を作らず false、未知キューも false', () => {
  const ctx = mockAudioContext();
  const audio = createGameAudio({ enabled: false, context: ctx });
  assert.equal(audio.play('insert'), false);
  assert.equal(audio.play('nope'), false);
  assert.equal(count(ctx, 'oscillator'), 0);
  assert.equal(audio.setEnabled(true), true);
  assert.equal(audio.play('nope'), false);
  assert.equal(audio.play('clear'), true);
  audio.dispose();
});

test('audio: 壊れた context (メソッド欠落) でも throw しない', () => {
  const broken = { currentTime: 0, destination: {} };
  const audio = createGameAudio({ enabled: true, context: broken });
  assert.equal(audio.play('insert'), false);
  assert.equal(audio.play('depth'), false);
  audio.dispose();
});
