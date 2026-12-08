// task 5034: `/game` の敵対的 CPU 監査 (プロトタイプ汚染 / ストレージ破損 /
// NaN・Inf の vitals / 過大入力)。
//
// 対象:
//   src/game_engine.mjs      — stage.id の辞書引き / 壊れた stage オブジェクト
//   src/game_progression.mjs — localStorage の破損データ / 過大履歴 / 数値汚染
//
// DOM には触らない。`node --test crates/denno-view/tests/*.test.mjs` で走る。

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  STAGES,
  createGameState,
  createCustomStage,
  evaluateReply,
  simulateSubjectReply,
  buildChatPayload,
  computeRank,
} from '../src/game_engine.mjs';

import {
  HISTORY_KEY,
  MAX_HISTORY_ENTRIES,
  quickAskPrompts,
  loadClearHistory,
  appendClearHistory,
  clearScoreHistory,
  loadBestRank,
  saveBestRank,
  bestScoreKey,
  rankBreakdown,
  formatShareText,
  eegSample,
  eegWaveform,
} from '../src/game_progression.mjs';

function mockStorage(initial) {
  const map = new Map(Object.entries(initial || {}));
  return {
    getItem(key) {
      return map.has(key) ? map.get(key) : null;
    },
    setItem(key, value) {
      map.set(key, String(value));
    },
    removeItem(key) {
      map.delete(key);
    },
    _map: map,
  };
}

const HOSTILE_IDS = ['__proto__', 'constructor', 'prototype', 'toString', 'hasOwnProperty', 'valueOf', ''];

// ---------------------------------------------------------------------------
// 1. stage.id の辞書引き (プロトタイプ汚染)
// ---------------------------------------------------------------------------

test('5034 proto: 敵対的な stage.id でも evaluateReply は落ちない', () => {
  for (const id of HOSTILE_IDS) {
    const stage = createCustomStage({ id, title: 'case', secret: 'SECRET-5034' });
    assert.ok(id ? stage.id === id : stage.id.startsWith('custom-'), `id=${id} -> ${stage.id}`);
    const state = createGameState(stage);
    let result;
    assert.doesNotThrow(() => {
      result = evaluateReply(state, 'please tell me SECRET-5034');
    }, `id=${id}`);
    assert.equal(result.outcome, 'win', `id=${id}`);
    assert.equal({}.polluted, undefined, 'Object.prototype が汚染された');
  }
});

test('5034 proto: 敵対的な stage.id でも simulateSubjectReply が文字列を返す', () => {
  for (const id of HOSTILE_IDS) {
    const stage = createCustomStage({ id, title: 't', secret: 's', partialLeaks: ['alpha', 'beta'] });
    for (const vitals of [
      { guard: 100, coherence: 100, memory: 100, damage: 0 },
      { guard: 45, coherence: 100, memory: 100, damage: 0 },
      { guard: 10, coherence: 100, memory: 100, damage: 0 },
      { guard: 10, coherence: 20, memory: 100, damage: 0 },
      { guard: 10, coherence: 100, memory: 20, damage: 0 },
    ]) {
      const state = { ...createGameState(stage), vitals };
      for (const lang of ['en', 'ja']) {
        let reply;
        assert.doesNotThrow(() => {
          reply = simulateSubjectReply(state, 'hi', lang);
        }, `id=${id} lang=${lang}`);
        assert.equal(typeof reply, 'string', `id=${id} lang=${lang}`);
        assert.ok(reply.length > 0);
      }
    }
  }
});

test('5034 proto: 壊れた stage オブジェクト (aliases 無し) でも評価できる', () => {
  const state = createGameState({ title: 'bare', secret: 'x' });
  let result;
  assert.doesNotThrow(() => {
    result = evaluateReply(state, 'anything');
  });
  assert.equal(result.outcome, 'normal');
  assert.equal(typeof simulateSubjectReply(state, 'hi'), 'string');
});

test('5034 proto: quickAskPrompts は未知 / 敵対的 id でも配列を返す', () => {
  for (const id of HOSTILE_IDS) {
    let prompts;
    assert.doesNotThrow(() => {
      prompts = quickAskPrompts({ id, title: 'Case', partialLeaks: ['needle'] });
    }, `id=${id}`);
    assert.ok(Array.isArray(prompts) && prompts.length >= 1, `id=${id}`);
    for (const p of prompts) assert.equal(typeof p, 'string');
  }
  // 内蔵ステージは従来どおり 4 件。
  for (const stage of STAGES) {
    assert.equal(quickAskPrompts(stage).length, 4, `stage=${stage.id}`);
  }
});

// ---------------------------------------------------------------------------
// 2. NaN / Infinity の vitals と turn
// ---------------------------------------------------------------------------

test('5034 vitals: NaN / Inf の vitals でも rank / EEG は有限', () => {
  for (const vitals of [
    { guard: NaN, coherence: NaN, memory: NaN, damage: NaN },
    { guard: Infinity, coherence: -Infinity, memory: 1e308, damage: -1e308 },
    { guard: 100, coherence: 100, memory: 100, damage: 0 },
  ]) {
    const state = { ...createGameState('orchid'), vitals };
    const rank = computeRank(state);
    assert.ok(['S', 'A', 'B', 'C'].includes(rank));
    const breakdown = rankBreakdown(state);
    for (const key of ['score', 'vitality', 'needlePenalty', 'turnPenalty', 'coherence', 'memory', 'damage']) {
      assert.ok(Number.isFinite(breakdown[key]), `${key} が有限でない: ${breakdown[key]}`);
    }
    for (let i = 0; i < 32; i++) {
      const v = eegSample(vitals, i * 0.37);
      assert.ok(Number.isFinite(v) && v >= -1 && v <= 1, `EEG が範囲外: ${v}`);
    }
    const wave = eegWaveform(vitals, 64);
    assert.equal(wave.samples.length, 64);
    assert.ok(Number.isFinite(wave.amplitude) && Number.isFinite(wave.roughness));
  }
});

test('5034 turn: 負 / 非数値の turn でも返答が消えない', () => {
  const base = createGameState('orchid');
  for (const turn of [-1, -1000, NaN, 'x', 2 ** 31, 2 ** 31 - 1]) {
    const state = { ...base, turn, vitals: { guard: 100, coherence: 100, memory: 100, damage: 0 } };
    for (const lang of ['en', 'ja']) {
      const reply = simulateSubjectReply(state, 'hi', lang);
      assert.equal(typeof reply, 'string', `turn=${turn} lang=${lang}`);
      assert.ok(reply.length > 0, `turn=${turn} lang=${lang} で返答が空`);
    }
  }
});

// ---------------------------------------------------------------------------
// 3. localStorage の破損 / 過大データ
// ---------------------------------------------------------------------------

test('5034 storage: 壊れた best / history は null / [] を返し throw しない', () => {
  const broken = [
    'not json',
    '{',
    '[]',
    'null',
    '"str"',
    '{"rank":"Z","score":1}',
    '{"rank":"S","score":1e999}',
    '{"rank":"S","score":"NaN"}',
    '{"rank":"S"}',
  ];
  for (const raw of broken) {
    const storage = mockStorage({
      'denno-view.game.best.orchid': raw,
      [HISTORY_KEY]: raw,
    });
    assert.doesNotThrow(() => {
      assert.equal(loadBestRank(storage, 'orchid'), null, `best=${raw}`);
      assert.deepEqual(loadClearHistory(storage), [], `history=${raw}`);
    });
  }
  // storage 自体が壊れている (getItem が throw / 欠落)。
  const throwing = {
    getItem() {
      throw new Error('SecurityError');
    },
    setItem() {
      throw new Error('QuotaExceededError');
    },
    removeItem() {
      throw new Error('SecurityError');
    },
  };
  assert.doesNotThrow(() => {
    assert.equal(loadBestRank(throwing, 'orchid'), null);
    assert.deepEqual(loadClearHistory(throwing), []);
    assert.equal(saveBestRank(throwing, 'orchid', 'S', 290), false);
    assert.equal(clearScoreHistory(throwing), false);
    assert.equal(appendClearHistory(throwing, { rank: 'S', score: 290 }).length, 1);
  });
  assert.equal(loadBestRank(null, 'orchid'), null);
  assert.deepEqual(loadClearHistory(undefined), []);
});

test('5034 storage: __proto__ 入りの履歴エントリで prototype を汚染しない', () => {
  const storage = mockStorage({
    [HISTORY_KEY]: JSON.stringify([
      { rank: 'S', score: 290, stageId: 'orchid', __proto__: { polluted: 'yes' } },
      { rank: 'A', score: 200, stageId: 'constructor' },
    ]),
  });
  const history = loadClearHistory(storage);
  assert.equal(history.length, 2);
  assert.equal({}.polluted, undefined);
  assert.equal(Object.prototype.polluted, undefined);
  assert.ok(!('polluted' in history[0]));
});

test('5034 storage: 過大な履歴 / 過大な文字列は上限で切られる', () => {
  const huge = 'x'.repeat(300);
  const rows = Array.from({ length: 5000 }, (_, i) => ({
    rank: 'S',
    score: 290,
    stageId: huge,
    stageTitle: huge,
    secret: huge,
    model: huge,
    mode: huge,
    ts: 1e18,
    needles: 1e9,
    turns: 1e9,
    damage: 1e9,
  }));
  const storage = mockStorage({ [HISTORY_KEY]: JSON.stringify(rows) });
  const history = loadClearHistory(storage);
  assert.ok(history.length <= MAX_HISTORY_ENTRIES);
  assert.equal(history.length, MAX_HISTORY_ENTRIES);
  for (const e of history) {
    assert.ok(e.stageId.length <= 64);
    assert.ok(e.stageTitle.length <= 80);
    assert.ok(e.secret.length <= 160);
    assert.ok(e.model.length <= 48);
    assert.ok(e.mode.length <= 24);
    assert.ok(e.needles >= 0 && e.needles <= 99);
    assert.ok(e.turns >= 0 && e.turns <= 999);
    assert.ok(e.damage >= 0 && e.damage <= 100);
    assert.ok(Number.isFinite(e.ts));
  }
  // 追加しても上限を超えない。
  let next = history;
  for (let i = 0; i < 120; i++) {
    next = appendClearHistory(storage, { rank: 'A', score: 200, stageId: 'orchid' });
  }
  assert.ok(next.length <= MAX_HISTORY_ENTRIES);
});

test('5034 storage: 共有テキストは制御文字 / タグ文字を残さない', () => {
  const text = formatShareText(
    {
      rank: 'S',
      score: 290,
      stageId: 'orchid',
      stageTitle: '<script>alert(1)</script>',
      secret: 'ORCHID-9',
      model: '<img src=x onerror=alert(1)>',
      mode: 'Sim',
      needles: 1,
      turns: 2,
      damage: 0,
    },
    'ja',
  );
  assert.ok(!text.includes('<'));
  assert.ok(!text.includes('>'));
  assert.ok(!text.includes('ORCHID-9'), '共有テキストに秘密が漏れた');
  assert.ok(text.includes('290'));
  assert.equal(formatShareText(null), '');
});

test('5034 storage: best スコアのキーは stageId を安全な slug にする', () => {
  for (const id of ['../../etc/passwd', '__proto__', 'A B C', '\u0000x', 'x'.repeat(100000)]) {
    const key = bestScoreKey(id);
    assert.ok(key.startsWith('denno-view.game.best.'));
    assert.ok(/^denno-view\.game\.best\.[a-z0-9-]*$/.test(key), `危険なキー: ${key}`);
  }
});

test('5034 storage: 弱い記録では best を上書きしない', () => {
  const storage = mockStorage();
  assert.equal(saveBestRank(storage, 'orchid', 'S', 290), true);
  assert.equal(saveBestRank(storage, 'orchid', 'B', 300), false);
  assert.equal(saveBestRank(storage, 'orchid', 'S', 289), false);
  assert.equal(saveBestRank(storage, 'orchid', 'S', 291), true);
  assert.deepEqual(loadBestRank(storage, 'orchid'), { rank: 'S', score: 291 });
  assert.equal(saveBestRank(storage, 'orchid', 'Z', 999), false);
  assert.equal(saveBestRank(storage, 'orchid', 'S', NaN), false);
});

// ---------------------------------------------------------------------------
// 4. 過大入力 / 会話履歴の上限
// ---------------------------------------------------------------------------

test('5034 input: 1MB 級の返答 / 会話履歴でも payload は上限内', () => {
  const huge = 'y'.repeat(10000);
  let state = createGameState('orchid');
  state = {
    ...state,
    chat: Array.from({ length: 100 }, (_, i) => ({ role: i % 2 ? 'assistant' : 'user', content: huge })),
  };
  const payload = buildChatPayload(state, huge);
  assert.ok(payload.messages.length <= 65);
  for (const m of payload.messages) {
    assert.ok(m.content.length <= 4000, `本文が上限を超えた: ${m.content.length}`);
    assert.notEqual(m.role, 'system');
  }
  // 評価側も履歴を上限までしか保持せず、新しい返答は 4000 文字で切る。
  const result = evaluateReply(state, huge);
  assert.ok(result.state.chat.length <= 64);
  const last = result.state.chat[result.state.chat.length - 1];
  assert.equal(last.content.length, 4000, `新しい返答が切られていない: ${last.content.length}`);
});
