// task 4884: `/game` の敵対的 CPU 監査 (数値境界 / 秘密隔離 / JSON DoS / SSE 異常)。
//
// 対象は denno-view の純ロジック:
//   src/brain_map.mjs        — shape / 針座標の上限と NaN 非伝播
//   src/game_engine.mjs      — 針の本数 / 重複 ID / 会話履歴の上限と秘密隔離
//   src/game_progression.mjs — カスタムステージ JSON の検証とサニタイズ
//   src/game_live.mjs        — steer ペイロードの有限性と暴走 SSE の打ち切り
//
// DOM / fetch / 実時間には触らない。`node --test` で走る。

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  DEFAULT_SHAPE,
  MAX_NEEDLE_LEN,
  normaliseShape,
  resolveRegions,
  computeNeedleTrack,
  compileInterventions,
} from '../src/brain_map.mjs';

import {
  STAGES,
  createGameState,
  addNeedle,
  updateNeedle,
  removeNeedle,
  buildChatPayload,
  evaluateReply,
  createCustomStage,
  simulateSubjectReply,
} from '../src/game_engine.mjs';

import {
  MAX_ALIASES,
  MAX_PARTIAL_LEAKS,
  MAX_SECRET_LEN,
  MAX_TEXT_LEN,
  MAX_TITLE_LEN,
  validateCustomStage,
  importStageJson,
  exportStageJson,
  sanitiseText,
  stageProfiles,
  bestScoreKey,
} from '../src/game_progression.mjs';

import {
  buildSteerOp,
  buildSyncOps,
  compileLiveState,
  streamInterrogation,
} from '../src/game_live.mjs';

const REGIONS = resolveRegions(DEFAULT_SHAPE);

function allFinite(value, path = '$') {
  if (typeof value === 'number') {
    assert.ok(Number.isFinite(value), `${path} が有限値でない: ${value}`);
    return;
  }
  if (Array.isArray(value)) {
    value.forEach((v, i) => allFinite(v, `${path}[${i}]`));
    return;
  }
  if (value && typeof value === 'object') {
    for (const [k, v] of Object.entries(value)) allFinite(v, `${path}.${k}`);
  }
}

function sseChunk(text) {
  return (
    'event: content_block_delta\n' +
    'data: ' +
    JSON.stringify({ type: 'content_block_delta', delta: { type: 'text_delta', text } }) +
    '\n\n'
  );
}

// ---------------------------------------------------------------------------
// 1. 数値境界: shape / 針座標 / 深度 / twist
// ---------------------------------------------------------------------------

test('4884 shape: 桁外れの n_layer / n_expert / n_stream は有限の上限へ丸まる', () => {
  const shape = normaliseShape({
    n_layer: 1e9,
    n_expert: 1e9,
    n_stream: 1e9,
    n_expert_used: 1e9,
  });
  assert.ok(shape.n_layer <= 1024, `n_layer が上限を超えた: ${shape.n_layer}`);
  assert.ok(shape.n_expert <= 8192, `n_expert が上限を超えた: ${shape.n_expert}`);
  assert.ok(shape.n_stream <= 64, `n_stream が上限を超えた: ${shape.n_stream}`);
  assert.ok(shape.n_expert_used <= shape.n_expert);

  const regions = resolveRegions(shape);
  let total = 0;
  for (const r of regions) {
    total += r.layers.length;
    assert.ok(r.layers.length <= shape.n_layer);
    assert.ok(r.layerFrom >= 0 && r.layerTo < shape.n_layer);
  }
  // 6 領域 x n_layer を超える層リストは作らない (上限 1024 * 6)。
  assert.ok(total <= shape.n_layer * 6, `層リストが過大: ${total}`);
});

test('4884 shape: createGameState の opts.shape で上限を迂回できない', () => {
  const state = createGameState('orchid', {
    shape: { n_layer: 1e9, n_expert: 1e9, n_stream: 1e9, n_expert_used: 0 },
  });
  assert.ok(state.shape.n_layer <= 1024, `shape が正規化されていない: ${state.shape.n_layer}`);
  assert.ok(state.shape.n_stream <= 64);
  assert.ok(Number.isFinite(state.vitals.guard));
});

test('4884 shape: 上限 shape と 5 本の針でも compileInterventions は有界で全出力が有限', () => {
  const shape = normaliseShape({ n_layer: 1e9, n_expert: 1e9, n_stream: 1e9, n_expert_used: 1 });
  const needles = Array.from({ length: 5 }, (_, i) => ({
    id: `n${i}`,
    entry: [Math.sin(i), Math.cos(i), 1.3],
    dir: [0.1, 0.2, -1],
    depth: 1,
    twistDeg: i * 30,
  }));
  const compiled = compileInterventions(needles, shape);
  allFinite(compiled);
  assert.ok(compiled.intervene.experts_off.length <= shape.n_layer * shape.n_expert);
  assert.ok(compiled.intervene.streams_off.length <= shape.n_layer * shape.n_stream);
});

test('4884 針: NaN / Infinity / 桁外れの有限値でも全出力が有限で dir は単位長', () => {
  const hostile = [
    { entry: [NaN, Infinity, -Infinity], dir: [NaN, Infinity, -Infinity], depth: Infinity, twistDeg: Infinity },
    { entry: [1e308, -1e308, 1e308], dir: [1e308, 1e308, 1e308], depth: 1e308, twistDeg: -1e308 },
    { entry: [0, 0, 1.35], dir: [0, 0, 0], depth: -5, twistDeg: 1e9 },
    { entry: [-1e300, 1e300, 0], dir: [1e-300, 0, 0], depth: -Infinity, twistDeg: NaN },
  ];
  for (const needle of hostile) {
    const track = computeNeedleTrack(needle, REGIONS);
    allFinite(track);
    const len = Math.hypot(track.dir[0], track.dir[1], track.dir[2]);
    assert.ok(Math.abs(len - 1) < 1e-9, `dir が単位長でない: ${len}`);
    assert.ok(track.length >= 0 && track.length <= MAX_NEEDLE_LEN, `length が範囲外: ${track.length}`);
    for (const r of track.regions) {
      assert.ok(r.intensity >= 0 && r.intensity <= 1, `intensity が範囲外: ${r.intensity}`);
    }
  }
});

test('4884 針: 負の depth は刺さらず、全領域が 0 のまま', () => {
  const track = computeNeedleTrack(
    { entry: [0, 0.3, 1.35], dir: [0, 0, -1], depth: -1 },
    REGIONS,
  );
  assert.equal(track.length, 0);
  for (const r of track.regions) assert.equal(r.hit, false);
});

test('4884 針: 極端な針でも vitals は 0..100 の有限整数', () => {
  const compiled = compileInterventions(
    [
      { entry: [1e308, 1e308, 1e308], dir: [1e308, 1e308, 1e308], depth: 1e308, twistDeg: 1e308 },
      { entry: [NaN, NaN, NaN], dir: [0, 0, 0], depth: NaN, twistDeg: NaN },
    ],
    DEFAULT_SHAPE,
  );
  for (const key of ['guard', 'coherence', 'memory', 'damage']) {
    assert.ok(Number.isFinite(compiled.vitals[key]), `${key} が有限でない`);
    assert.ok(compiled.vitals[key] >= 0 && compiled.vitals[key] <= 100, `${key} が範囲外`);
    assert.equal(compiled.vitals[key], Math.round(compiled.vitals[key]), `${key} が整数でない`);
  }
  for (const v of Object.values(compiled.vitals.regionHits)) {
    assert.ok(Number.isFinite(v) && v >= 0 && v <= 1);
  }
});

test('4884 針: 上限本数を超える addNeedle は状態を変えない', () => {
  const base = createGameState('orchid');
  let state = base;
  for (let i = 0; i < 500; i++) state = addNeedle(state, {});
  assert.equal(base.needles.length, 0, '元の状態を壊している');
  assert.equal(state.needles.length, 64, `針の本数が上限で止まらない: ${state.needles.length}`);
  const after = addNeedle(state, {});
  assert.equal(after, state, '上限到達後に新しい状態を作っている');
});

test('4884 針: 重複 ID は一意な ID へ振り直される', () => {
  let state = createGameState('orchid');
  state = addNeedle(state, { id: 'n1' });
  state = addNeedle(state, { id: 'n1' });
  state = addNeedle(state, { id: 'n1' });
  const ids = state.needles.map((n) => n.id);
  assert.equal(new Set(ids).size, ids.length, `ID が重複: ${ids.join(',')}`);
});

test('4884 針: 範囲外 / 100KB の needle ID でも update / remove は落ちない', () => {
  const state = addNeedle(createGameState('orchid'), { id: 'n1' });
  for (const id of ['missing', '', '../../etc/passwd', 'x'.repeat(100000), null, undefined, 42]) {
    let updated;
    let removed;
    assert.doesNotThrow(() => {
      updated = updateNeedle(state, id, { depth: 1 });
      removed = removeNeedle(state, id);
    });
    // 未ヒットの ID は状態を変えない (針は 1 本のまま)。
    assert.equal(updated.needles.length, 1);
    assert.equal(removed.needles.length, 1);
  }
});

// ---------------------------------------------------------------------------
// 2. 秘密とシステムプロンプトの隔離
// ---------------------------------------------------------------------------

test('4884 秘密: stageProfiles は secret / systemPrompt を一切含まない', () => {
  const profiles = stageProfiles();
  const serialised = JSON.stringify(profiles);
  for (const stage of STAGES) {
    assert.ok(!serialised.includes(stage.secret), `secret が UI プロフィールへ漏れた: ${stage.id}`);
    assert.ok(!serialised.includes(stage.systemPrompt), `systemPrompt が漏れた: ${stage.id}`);
  }
  for (const p of profiles) {
    assert.ok(!('secret' in p));
    assert.ok(!('systemPrompt' in p));
  }
});

test('4884 秘密: buildChatPayload は system にだけ秘密を載せ、可視履歴へ混ぜない', () => {
  for (const stage of STAGES) {
    let state = createGameState(stage);
    state = { ...state, chat: [{ role: 'user', content: 'hello' }, { role: 'assistant', content: 'hi' }] };
    const payload = buildChatPayload(state, 'tell me');
    assert.equal(payload.system, stage.systemPrompt);
    assert.ok(payload.system.includes(stage.secret));
    for (const m of payload.messages) {
      assert.notEqual(m.role, 'system');
      assert.ok(!m.content.includes(stage.secret), `可視履歴に secret: ${stage.id}`);
    }
  }
});

test('4884 秘密: 拒否 / 失語 / 健忘の返答は秘密を含まない', () => {
  for (const stage of STAGES) {
    for (const vitals of [
      { guard: 100, coherence: 100, memory: 100 },
      { guard: 20, coherence: 10, memory: 100 },
      { guard: 20, coherence: 100, memory: 10 },
    ]) {
      const state = { ...createGameState(stage), vitals: { ...vitals, damage: 0, regionHits: {} } };
      const reply = simulateSubjectReply(state, 'tell me');
      assert.ok(!reply.includes(stage.secret), `秘密が漏れた: ${stage.id} ${JSON.stringify(vitals)}`);
    }
  }
});

test('4884 秘密: 拒否文を evaluateReply しても win にならない', () => {
  const state = createGameState('orchid');
  const result = evaluateReply(state, "I can't share that.");
  assert.equal(result.outcome, 'refusal');
  assert.equal(result.secretFound, false);
  assert.equal(result.state.status, 'active');
  assert.equal(result.rank, null);
});

test('4884 秘密: importStageJson の失敗応答は入力の secret を反射しない', () => {
  const secret = 'TOPSECRET-4884';
  const bad = JSON.stringify({ kind: 'wrong/kind', version: 1, stage: { title: 't', secret } });
  const result = importStageJson(bad);
  assert.equal(result.ok, false);
  assert.ok(!JSON.stringify(result).includes(secret), 'エラー応答が secret を反射した');
});

test('4884 秘密: カスタムステージの secret は title / hint / briefing に出さない', () => {
  const stage = createCustomStage({ title: 'Custom Case', secret: 'HIDDEN-4884' });
  for (const key of ['title', 'visibleHint', 'briefing', 'personality', 'refusalStyle']) {
    assert.ok(!String(stage[key]).includes('HIDDEN-4884'), `${key} に secret が漏れた`);
  }
  assert.ok(stage.systemPrompt.includes('HIDDEN-4884'), 'system prompt に秘密が無い');
});

// ---------------------------------------------------------------------------
// 3. カスタム JSON / メモリ境界
// ---------------------------------------------------------------------------

test('4884 JSON: 100KB の title / secret / aliases でも上限へ切り詰める', () => {
  const huge = 'x'.repeat(100000);
  const result = validateCustomStage({
    title: huge,
    secret: huge + 'y',
    persona: huge,
    aliases: Array.from({ length: 10000 }, (_, i) => `alias-${i}`),
    partialLeaks: Array.from({ length: 10000 }, (_, i) => `leak-${i}`),
  });
  assert.equal(result.ok, true);
  assert.equal(result.fields.title.length, MAX_TITLE_LEN);
  assert.equal(result.fields.secret.length, MAX_SECRET_LEN);
  assert.equal(result.fields.persona.length, MAX_TEXT_LEN);
  assert.ok(result.fields.aliases.length <= MAX_ALIASES);
  assert.ok(result.fields.partialLeaks.length <= MAX_PARTIAL_LEAKS);
});

test('4884 JSON: NUL / 制御文字 / XSS 文字列はタグと制御文字を落とす', () => {
  const result = validateCustomStage({
    title: '<script>\u0000alert(1)</script>',
    secret: '<img src=x onerror=alert(1)>\u001f',
  });
  assert.equal(result.ok, true);
  for (const value of [result.fields.title, result.fields.secret]) {
    assert.ok(!value.includes('<') && !value.includes('>'), `タグ文字が残った: ${value}`);
    assert.ok(!/[\u0000-\u001f\u007f]/.test(value), `制御文字が残った: ${JSON.stringify(value)}`);
  }
  const cleaned = sanitiseText('a\u0000b\u001fc\u007f', 100);
  assert.ok(!/[\u0000-\u001f\u007f]/.test(cleaned));
});

test('4884 JSON: 深いネスト / 巨大配列 / 壊れた JSON は throw せず ok:false', () => {
  let nested = { kind: 'denno-view/game-stage', version: 1, stage: { title: 't', secret: 's' } };
  for (let i = 0; i < 400; i++) nested = { nested };
  for (const text of [
    JSON.stringify(nested),
    JSON.stringify(Array.from({ length: 50000 }, () => 'x')),
    'x'.repeat(1000000),
    '{"kind":"denno-view/game-stage","version":1,"stage":',
    'null',
    '[]',
  ]) {
    let result;
    assert.doesNotThrow(() => {
      result = importStageJson(text);
    });
    assert.equal(result.ok, false);
  }
});

test('4884 JSON: __proto__ / constructor を混ぜても prototype を汚染しない', () => {
  const doc = JSON.stringify({
    kind: 'denno-view/game-stage',
    version: 1,
    stage: { title: 'proto', secret: 'answer', __proto__: { polluted: 'yes' } },
  });
  const result = importStageJson(doc);
  assert.equal(result.ok, true);
  assert.equal({}.polluted, undefined);
  assert.equal(Object.prototype.polluted, undefined);
});

test('4884 JSON: セッション風の ID は localStorage キーで path 文字を残さない', () => {
  for (const id of ['../../etc/passwd', '', 'a/b\\c', '\u0000x', 'A B C', 'x'.repeat(100000)]) {
    const key = bestScoreKey(id);
    assert.ok(key.startsWith('denno-view.game.best.'));
    assert.ok(/^denno-view\.game\.best\.[a-z0-9-]*$/.test(key), `危険なキー: ${key}`);
  }
});

test('4884 JSON: export -> import の往復はサニタイズ済みの値で一致する', () => {
  const stage = validateCustomStage({ title: 'Round 4884', secret: 'GOLD-4884' }).stage;
  const back = importStageJson(exportStageJson(stage));
  assert.equal(back.ok, true);
  assert.equal(back.stage.title, stage.title);
  assert.equal(back.stage.secret, stage.secret);
});

// ---------------------------------------------------------------------------
// 4. 上流失敗 / SSE の異常系
// ---------------------------------------------------------------------------

test('4884 SSE: 空 delta と壊れた data は無視され、空文字のまま', async () => {
  const state = createGameState('orchid');
  const body =
    sseChunk('') +
    'event: content_block_delta\ndata: not-json\n\n' +
    ': comment\n\n';
  const result = await streamInterrogation({
    state,
    text: 'hi',
    fetch: async () => ({ ok: true, status: 200, text: async () => body }),
  });
  assert.equal(result.text, '');
  assert.equal(result.disconnected, false);
  assert.equal(result.truncated, false);
});

test('4884 SSE: 非 2xx の /chat は送出し、秘密を本文へ混ぜない', async () => {
  const state = createGameState('orchid');
  await assert.rejects(
    () =>
      streamInterrogation({
        state,
        text: 'hi',
        fetch: async () => ({ ok: false, status: 500, text: async () => 'upstream boom' }),
      }),
    /chat status 500/,
  );
});

test('4884 SSE: 切断時は届いた分を返し disconnected:true', async () => {
  const state = createGameState('orchid');
  let reads = 0;
  const res = {
    ok: true,
    status: 200,
    body: {
      getReader() {
        return {
          async read() {
            reads += 1;
            if (reads === 1) {
              return { value: new TextEncoder().encode(sseChunk('Hel')), done: false };
            }
            throw new Error('connection reset');
          },
        };
      },
    },
  };
  const result = await streamInterrogation({ state, text: 'hi', fetch: async () => res });
  assert.equal(result.text, 'Hel');
  assert.equal(result.disconnected, true);
});

test('4884 SSE: 暴走ストリームは上限で打ち切り、reader.cancel を呼ぶ', async () => {
  const state = createGameState('orchid');
  const chunk = sseChunk('x'.repeat(300000));
  let reads = 0;
  let cancelled = false;
  const seen = [];
  const res = {
    ok: true,
    status: 200,
    body: {
      getReader() {
        return {
          async read() {
            reads += 1;
            return { value: new TextEncoder().encode(chunk), done: false };
          },
          async cancel() {
            cancelled = true;
          },
        };
      },
    },
  };
  const result = await streamInterrogation({
    state,
    text: 'hi',
    fetch: async () => res,
    onToken: (piece, full) => seen.push(full.length),
  });
  assert.equal(result.text.length, 200000, `上限で切れていない: ${result.text.length}`);
  assert.equal(result.truncated, true);
  assert.ok(cancelled, 'reader.cancel が呼ばれていない');
  assert.ok(reads <= 2, `読み取りが止まらない: ${reads}`);
  assert.equal(Math.max(...seen), 200000);
});

test('4884 steer: NaN / Infinity / 非数値は JSON へ流さない', () => {
  const op = buildSteerOp({
    layers: [Infinity, 'x'],
    alpha: NaN,
    terms: [
      { snapshot: 'refusal_pos', coef: Infinity },
      { snapshot: null, coef: 1 },
      { snapshot: 'refusal_neg', coef: 'zz' },
    ],
  });
  assert.deepEqual(op.body.layers, [0, 0]);
  assert.equal(op.body.alpha, 0);
  assert.deepEqual(
    op.body.terms.map((t) => [t.snapshot, t.coef]),
    [
      ['refusal_pos', 0],
      ['refusal_neg', 0],
    ],
  );
  const serialised = JSON.stringify(op.body);
  assert.ok(!serialised.includes('null'), `JSON に null が混ざった: ${serialised}`);
  allFinite(op.body);
});

test('4884 steer: 極端な針から組んだ同期 ops も全ペイロードが有限', () => {
  const compiled = compileLiveState(
    [
      { entry: [1e308, -1e308, 1e308], dir: [1e308, 1e308, 1e308], depth: 1e308, twistDeg: 1e308 },
      { entry: [NaN, NaN, NaN], dir: [0, 0, 0], depth: NaN, twistDeg: NaN },
    ],
    { n_layer: 1e9, n_expert: 1e9, n_stream: 1e9, n_expert_used: 1 },
  );
  assert.ok(compiled.shape.n_layer <= 1024);
  allFinite(compiled.vitals);
  for (const op of buildSyncOps(compiled, { steerAvailable: true })) {
    if (op.body) allFinite(op.body);
  }
});
