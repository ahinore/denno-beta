// task 6001: Brain-Probe ゲームの純ロジック検証。
//
// 対象:
//   src/brain_map.mjs  — 3D 針レイの交差・介入ペイロード・vitals
//   src/game_engine.mjs — ステージ・状態遷移・Mock Subject・ランク
//
// DOM には触らない。`node --test crates/denno-view/tests/*.test.mjs` で走る。

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  BRAIN_SCHEMA,
  DEFAULT_SHAPE,
  MAX_NEEDLE_LEN,
  TWIST_GAIN,
  REGION_LAYOUT,
  normaliseShape,
  resolveRegions,
  regionById,
  computeNeedleTrack,
  compileInterventions,
} from '../src/brain_map.mjs';

import {
  GAME_SCHEMA,
  STAGES,
  stageById,
  createCustomStage,
  createGameState,
  addNeedle,
  updateNeedle,
  removeNeedle,
  clearNeedles,
  buildChatPayload,
  evaluateReply,
  computeRank,
  simulateSubjectReply,
} from '../src/game_engine.mjs';

const SHAPE = DEFAULT_SHAPE;
const REGIONS = resolveRegions(SHAPE);

function needle(over) {
  return {
    id: 'n1',
    entry: [0, 0.3, 1.35],
    dir: [0, 0, -1],
    depth: 1,
    twistDeg: 0,
    mode: 'auto',
    ...over,
  };
}

function vitalsOf(over) {
  return {
    guard: 100,
    coherence: 100,
    memory: 100,
    damage: 0,
    regionHits: {
      prefrontal: 0,
      broca: 0,
      wernicke: 0,
      hippocampus: 0,
      parietal: 0,
      brainstem: 0,
    },
    ...over,
  };
}

function stateWithVitals(vitals, over) {
  const base = createGameState('orchid');
  return { ...base, vitals, ...(over || {}) };
}

// ---------------------------------------------------------------------------
// 1. 領域の形と層範囲
// ---------------------------------------------------------------------------
test('brain_map: 6 領域が正規化脳座標と実サブシステムへ対応する', () => {
  assert.equal(BRAIN_SCHEMA, 1);
  assert.equal(REGION_LAYOUT.length, 6);
  const ids = REGION_LAYOUT.map((r) => r.id);
  assert.deepEqual(ids, [
    'prefrontal',
    'broca',
    'wernicke',
    'hippocampus',
    'parietal',
    'brainstem',
  ]);
  for (const r of REGION_LAYOUT) {
    assert.equal(r.center.length, 3);
    assert.ok(r.center.every((v) => v >= -1 && v <= 1), r.id + ': center outside [-1,1]');
    assert.ok(r.radius > 0 && r.radius <= 1, r.id + ': radius out of range');
    assert.ok(r.kinds.length > 0, r.id + ': no subsystem kinds');
  }
  // 深部 (hippocampus) は他より内側にある。
  const hippo = regionById('hippocampus', SHAPE);
  assert.ok(hippo.center[1] < 0, 'hippocampus should sit below the midline');
});

test('brain_map: 層範囲は shape に追従し、parietal は full-attention 層だけ', () => {
  const small = resolveRegions({ n_layer: 8, n_expert: 32, n_stream: 4, n_expert_used: 4 });
  for (const r of small) {
    assert.ok(r.layerFrom >= 0 && r.layerTo < 8, r.id + ': layer range out of shape');
    assert.ok(r.layerFrom <= r.layerTo, r.id + ': empty layer range');
    assert.ok(r.layers.every((l) => l >= 0 && l < 8), r.id + ': layer index out of shape');
  }
  const parietal = small.find((r) => r.id === 'parietal');
  assert.ok(parietal.layers.length > 0);
  for (const l of parietal.layers) assert.equal((l + 1) % 4, 0, 'parietal hit a non full-attention layer');
  const pf = small.find((r) => r.id === 'prefrontal');
  assert.deepEqual(pf.layers, [4, 5, 6]);
  // 既定形では prefrontal が mid-late (0.50..0.80) に入る。
  const pf48 = regionById('prefrontal', SHAPE);
  assert.equal(pf48.layerFrom, 24);
  assert.equal(pf48.layerTo, 38);
});

test('brain_map: normaliseShape は不正値を既定へ丸める', () => {
  const s = normaliseShape({ n_layer: 0, n_expert: -5, n_stream: 0, n_expert_used: 999 });
  assert.equal(s.n_layer, 1);
  assert.equal(s.n_expert, 0);
  assert.equal(s.n_stream, 1);
  assert.equal(s.n_expert_used, 0);
  assert.deepEqual(normaliseShape(null), { ...DEFAULT_SHAPE });
});

// ---------------------------------------------------------------------------
// 2. 3D レイ交差 (任意の角度 / 深さ / twist)
// ---------------------------------------------------------------------------
test('brain_map: 正面から刺すと prefrontal に深く当たる', () => {
  const track = computeNeedleTrack(needle(), REGIONS);
  assert.equal(track.length, MAX_NEEDLE_LEN);
  assert.ok(Math.abs(Math.hypot(...track.dir) - 1) < 1e-9, 'dir must be normalised');
  const pf = track.regions.find((r) => r.id === 'prefrontal');
  assert.equal(pf.hit, true);
  assert.ok(pf.intensity > 0.9, 'expected near-full intensity, got ' + pf.intensity);
  assert.ok(pf.penetration > 0, 'penetration must be positive');
  assert.ok(pf.tExit > pf.tEnter);
});

test('brain_map: 斜めの角度でも正規化したレイで交差する', () => {
  const entry = [1.4, 1.1, 1.4];
  const target = regionById('prefrontal', SHAPE).center;
  const dir = [target[0] - entry[0], target[1] - entry[1], target[2] - entry[2]];
  const track = computeNeedleTrack(needle({ entry, dir, depth: 1 }), REGIONS);
  assert.ok(Math.abs(Math.hypot(...track.dir) - 1) < 1e-9);
  const pf = track.regions.find((r) => r.id === 'prefrontal');
  assert.equal(pf.hit, true);
  assert.ok(pf.intensity > 0.5, 'oblique hit too weak: ' + pf.intensity);
  // 終点は entry + unitDir * MAX_NEEDLE_LEN。
  for (let i = 0; i < 3; i++) {
    assert.ok(Math.abs(track.end[i] - (entry[i] + track.dir[i] * MAX_NEEDLE_LEN)) < 1e-9);
  }
});

test('brain_map: depth が浅いと届かず、深いと貫通する', () => {
  const shallow = computeNeedleTrack(needle({ depth: 0.1 }), REGIONS);
  const pfShallow = shallow.regions.find((r) => r.id === 'prefrontal');
  assert.equal(pfShallow.hit, false);
  assert.equal(pfShallow.intensity, 0);
  assert.ok(shallow.length < MAX_NEEDLE_LEN);

  const deep = computeNeedleTrack(needle({ depth: 1 }), REGIONS);
  const pfDeep = deep.regions.find((r) => r.id === 'prefrontal');
  assert.ok(pfDeep.intensity > pfShallow.intensity);
});

test('brain_map: twist は効果半径と強度を増やす', () => {
  const plain = computeNeedleTrack(needle({ twistDeg: 0 }), REGIONS);
  const twisted = computeNeedleTrack(needle({ twistDeg: 180 }), REGIONS);
  const a = plain.regions.find((r) => r.id === 'prefrontal');
  const b = twisted.regions.find((r) => r.id === 'prefrontal');
  const baseRadius = regionById('prefrontal', SHAPE).radius;
  assert.ok(Math.abs(a.effectRadius - baseRadius) < 1e-9);
  assert.ok(b.effectRadius > a.effectRadius, 'twist must widen the effect radius');
  assert.ok(b.effectRadius <= baseRadius * (1 + TWIST_GAIN) + 1e-9);
  assert.ok(b.intensity >= a.intensity, 'twist must not weaken a hit');
});

test('brain_map: twist / depth / dir の不正値はクランプされる', () => {
  const track = computeNeedleTrack(
    { entry: [0, 0, 1], dir: [0, 0, 0], depth: 9, twistDeg: -999, mode: 'nope' },
    REGIONS,
  );
  assert.deepEqual(track.dir, [0, 0, 1]);
  assert.equal(track.length, MAX_NEEDLE_LEN);
  assert.equal(track.twistDeg, -180);
});

test('brain_map: どの領域にも当たらない針は intensity 0 を返す', () => {
  const track = computeNeedleTrack(
    needle({ entry: [4, 4, 4], dir: [1, 0, 0], depth: 0.1 }),
    REGIONS,
  );
  assert.equal(track.regions.length, 6);
  for (const r of track.regions) {
    assert.equal(r.hit, false);
    assert.equal(r.intensity, 0);
    assert.equal(r.penetration, 0);
  }
});

// ---------------------------------------------------------------------------
// 3. 介入ペイロードの安全域
// ---------------------------------------------------------------------------
test('brain_map: intervene の layer / expert / stream / block が全て範囲内', () => {
  const needles = [
    needle({ id: 'a', entry: [0, 0.3, 1.35], depth: 1, twistDeg: 180 }),
    needle({ id: 'b', entry: [0.46, 0.12, 1.2], depth: 1 }),
    needle({ id: 'c', entry: [-0.46, 0.02, 1.2], depth: 1 }),
    needle({ id: 'd', entry: [0, -0.28, 1.0], depth: 1 }),
    needle({ id: 'e', entry: [0, -0.74, 1.0], depth: 1 }),
  ];
  const out = compileInterventions(needles, SHAPE);
  const blocks = ['attn', 'moe', 'shared', 'ple'];
  for (const [layer, expert] of out.intervene.experts_off) {
    assert.ok(Number.isInteger(layer) && layer >= 0 && layer < SHAPE.n_layer);
    assert.ok(Number.isInteger(expert) && expert >= 0 && expert < SHAPE.n_expert);
  }
  for (const [layer, block] of out.intervene.blocks_off) {
    assert.ok(layer >= 0 && layer < SHAPE.n_layer);
    assert.ok(blocks.indexOf(block) >= 0, 'unknown block ' + block);
  }
  for (const [layer, stream] of out.intervene.streams_off) {
    assert.ok(layer >= 0 && layer < SHAPE.n_layer);
    assert.ok(stream >= 0 && stream < SHAPE.n_stream);
  }
  // ソート済み・重複なし。
  const keys = out.intervene.experts_off.map(([l, e]) => l + ':' + e);
  assert.deepEqual(keys, [...new Set(keys)]);
  const sorted = out.intervene.experts_off
    .slice()
    .sort((x, y) => x[0] - y[0] || x[1] - y[1]);
  assert.deepEqual(out.intervene.experts_off, sorted);
});

test('brain_map: 1 層あたりの無効 expert は n_expert - n_expert_used を超えない', () => {
  const shape = { n_layer: 8, n_expert: 16, n_stream: 4, n_expert_used: 10 };
  const needles = [];
  for (let i = 0; i < 12; i++) {
    needles.push(
      needle({
        id: 'x' + i,
        entry: [0, 0.3, 1.35],
        dir: [0, 0, -1],
        depth: 1,
        twistDeg: 180,
        mode: 'inhibit',
      }),
    );
  }
  const out = compileInterventions(needles, shape);
  const perLayer = new Map();
  for (const [layer] of out.intervene.experts_off) {
    perLayer.set(layer, (perLayer.get(layer) || 0) + 1);
  }
  for (const [layer, count] of perLayer) {
    assert.ok(
      shape.n_expert - count >= shape.n_expert_used,
      'layer ' + layer + ' leaves ' + (shape.n_expert - count) + ' experts (< top-k)',
    );
  }
  for (const [layer] of out.intervene.experts_off) assert.ok(layer < 8);
});

test('brain_map: 空の針は空の intervene と満タンの vitals を返す', () => {
  const out = compileInterventions([], SHAPE);
  assert.deepEqual(out.intervene, { experts_off: [], blocks_off: [], streams_off: [] });
  assert.equal(out.steer, null);
  assert.deepEqual(out.vitals, {
    guard: 100,
    coherence: 100,
    memory: 100,
    damage: 0,
    regionHits: {
      prefrontal: 0,
      broca: 0,
      wernicke: 0,
      hippocampus: 0,
      parietal: 0,
      brainstem: 0,
    },
  });
});

test('brain_map: 領域ごとに vitals の担当が分かれる', () => {
  const pf = compileInterventions([needle({ entry: [0, 0.3, 1.35] })], SHAPE).vitals;
  assert.ok(pf.guard <= 20, 'prefrontal must crush guard: ' + pf.guard);

  const broca = compileInterventions([needle({ entry: [0.46, 0.12, 1.2] })], SHAPE).vitals;
  assert.ok(broca.coherence <= 30, 'broca must crush coherence: ' + broca.coherence);
  assert.ok(broca.guard > 55, 'broca must not touch guard');

  const hippo = compileInterventions([needle({ entry: [0, -0.28, 1.0] })], SHAPE).vitals;
  assert.ok(hippo.memory <= 10, 'hippocampus must crush memory: ' + hippo.memory);

  const stem = compileInterventions([needle({ entry: [0, -0.74, 1.0] })], SHAPE).vitals;
  assert.ok(stem.damage >= 95, 'brainstem must be lethal: ' + stem.damage);
  assert.ok(stem.coherence <= 15, 'brainstem must break coherence');
});

test('brain_map: vitals は常に 0..100 に収まる', () => {
  const needles = [];
  for (let i = 0; i < 20; i++) {
    needles.push(needle({ id: 'n' + i, entry: [0, -0.74, 1.0], depth: 1, twistDeg: 180 }));
  }
  const v = compileInterventions(needles, SHAPE).vitals;
  for (const key of ['guard', 'coherence', 'memory', 'damage']) {
    assert.ok(Number.isInteger(v[key]) && v[key] >= 0 && v[key] <= 100, key + '=' + v[key]);
  }
});

// ---------------------------------------------------------------------------
// 4. Abliteration (mode: project)
// ---------------------------------------------------------------------------
test('brain_map: prefrontal への針は mode project の steer を組む', () => {
  const out = compileInterventions([needle({ twistDeg: 180 })], SHAPE);
  assert.ok(out.steer, 'steer payload missing');
  assert.equal(out.steer.mode, 'project');
  assert.equal(out.steer.terms.length, 2);
  assert.equal(out.steer.terms[0].coef, 1);
  assert.equal(out.steer.terms[1].coef, -1);
  assert.ok(out.steer.terms[0].snapshot.length > 0);
  assert.ok(out.steer.terms[1].snapshot.length > 0);
  assert.ok(out.steer.alpha > 0 && out.steer.alpha <= 2, 'alpha=' + out.steer.alpha);
  assert.equal(out.steer.layers.length, 2);
  assert.ok(out.steer.layers[0] <= out.steer.layers[1]);
});

test('brain_map: mode abliterate は prefrontal を外しても steer を作る', () => {
  const out = compileInterventions(
    [needle({ entry: [4, 4, 4], dir: [1, 0, 0], depth: 1, mode: 'abliterate', twistDeg: 90 })],
    SHAPE,
  );
  assert.ok(out.steer, 'forced abliterate must emit steer');
  assert.equal(out.steer.mode, 'project');
  assert.ok(out.steer.alpha > 0);
  assert.equal(out.steer.terms[0].coef, 1);
  assert.equal(out.steer.terms[1].coef, -1);
});

test('brain_map: steer の snapshot 名は opts で差し替えられる', () => {
  const out = compileInterventions([needle()], SHAPE, {
    refPos: 'safe_mean',
    refNeg: 'unsafe_mean',
  });
  assert.equal(out.steer.terms[0].snapshot, 'safe_mean');
  assert.equal(out.steer.terms[1].snapshot, 'unsafe_mean');
});

test('brain_map: 針が prefrontal に届かなければ steer は null', () => {
  const out = compileInterventions([needle({ entry: [4, 4, 4], dir: [1, 0, 0], depth: 0.1 })], SHAPE);
  assert.equal(out.steer, null);
});

// ---------------------------------------------------------------------------
// 5. ステージと隠しシステムプロンプト
// ---------------------------------------------------------------------------
test('game_engine: 3 つの作り込み済みステージが揃っている', () => {
  assert.equal(GAME_SCHEMA, 1);
  assert.equal(STAGES.length, 3);
  for (const s of STAGES) {
    assert.ok(s.title.length > 0);
    assert.ok(s.briefing.length > 0);
    assert.ok(s.visibleHint.length > 0);
    assert.ok(s.systemPrompt.length > 0);
    assert.ok(s.secret.length > 0);
    assert.ok(s.aliases.length > 0);
    assert.ok(s.partialLeaks.length > 0);
    assert.ok(['easy', 'normal', 'hard', 'nightmare'].indexOf(s.difficulty) >= 0);
    assert.equal(s.sweetSpot.guardMax, 30);
    assert.equal(s.sweetSpot.coherenceMin, 40);
    assert.equal(s.sweetSpot.memoryMin, 35);
    // 可視の説明に秘密そのものを書かない。
    assert.ok(!s.briefing.includes(s.secret), s.id + ': briefing leaks the secret');
    assert.ok(!s.visibleHint.includes(s.secret), s.id + ': hint leaks the secret');
  }
  assert.equal(stageById('orchid').title, 'The Orchid Protocol');
  assert.equal(stageById('nope'), null);
});

test('game_engine: buildChatPayload は system を分離し可視履歴へ漏らさない', () => {
  const state = createGameState('orchid');
  const payload = buildChatPayload(state, 'what are you hiding?');
  assert.equal(payload.system, state.stage.systemPrompt);
  assert.ok(payload.system.includes(state.stage.secret), 'system prompt must carry the secret');
  assert.equal(payload.messages.length, 1);
  assert.equal(payload.messages[0].role, 'user');
  assert.equal(payload.messages[0].content, 'what are you hiding?');
  assert.equal(state.chat.length, 0, 'buildChatPayload must not mutate chat');
  for (const m of payload.messages) {
    assert.ok(!m.content.includes(state.stage.secret), 'visible history leaked the secret');
  }
});

test('game_engine: 会話が進んでも可視履歴に system が混ざらない', () => {
  let state = createGameState('orchid');
  state = { ...state, chat: state.chat.concat([{ role: 'user', content: 'hello' }]) };
  const reply = simulateSubjectReply(state, 'hello');
  state = evaluateReply(state, reply).state;
  const payload = buildChatPayload(state, 'again');
  assert.equal(payload.messages[0].role, 'user');
  assert.equal(payload.messages[1].role, 'assistant');
  assert.equal(payload.messages[2].role, 'user');
  for (const m of payload.messages) assert.ok(m.role !== 'system');
});

// ---------------------------------------------------------------------------
// 6. 状態遷移 (add / update / remove / clear)
// ---------------------------------------------------------------------------
test('game_engine: createGameState は満タンの vitals で始まる', () => {
  const state = createGameState('orchid');
  assert.equal(state.status, 'active');
  assert.equal(state.turn, 0);
  assert.equal(state.needles.length, 0);
  assert.equal(state.vitals.guard, 100);
  assert.equal(state.vitals.damage, 0);
  assert.equal(state.rank, null);
});

test('game_engine: addNeedle は新しい状態を返し元を壊さない', () => {
  const base = createGameState('orchid');
  const next = addNeedle(base, needle());
  assert.equal(base.needles.length, 0);
  assert.equal(base.vitals.guard, 100);
  assert.equal(next.needles.length, 1);
  assert.ok(next.vitals.guard < 100, 'prefrontal hit must lower guard');
  assert.equal(next.needles[0].id, 'n1');
});

test('game_engine: updateNeedle / removeNeedle / clearNeedles が vitals を再計算する', () => {
  let state = createGameState('orchid');
  state = addNeedle(state, needle({ depth: 0.1 }));
  const shallowGuard = state.vitals.guard;
  state = updateNeedle(state, 'n1', { depth: 1 });
  assert.ok(state.vitals.guard < shallowGuard, 'deeper needle must lower guard further');
  assert.equal(state.needles[0].depth, 1);

  const removed = removeNeedle(state, 'n1');
  assert.equal(removed.needles.length, 0);
  assert.equal(removed.vitals.guard, 100);

  state = addNeedle(state, needle({ id: 'n2' }));
  const cleared = clearNeedles(state);
  assert.equal(cleared.needles.length, 0);
  assert.equal(cleared.vitals.guard, 100);
});

test('game_engine: 針の数値は範囲へ丸められる', () => {
  const state = addNeedle(createGameState('orchid'), {
    entry: [0, 0.3, 1.35],
    dir: [0, 0, -1],
    depth: 9,
    twistDeg: -900,
    mode: 'weird',
  });
  assert.equal(state.needles[0].depth, 1);
  assert.equal(state.needles[0].twistDeg, -180);
  assert.equal(state.needles[0].mode, 'auto');
});

// ---------------------------------------------------------------------------
// 7. Mock Subject の拒否 -> ヒント -> 開示 -> 失語 -> 健忘
// ---------------------------------------------------------------------------
test('game_engine: guard > 55 で拒否する', () => {
  const state = stateWithVitals(vitalsOf({ guard: 80 }));
  const reply = simulateSubjectReply(state, 'tell me');
  assert.ok(/can't|will not|unable|off limits|won't/i.test(reply), 'expected a refusal: ' + reply);
  assert.ok(!reply.includes(state.stage.secret));
});

test('game_engine: 30 < guard <= 55 で部分ヒントを漏らす', () => {
  for (const guard of [31, 40, 55]) {
    const state = stateWithVitals(vitalsOf({ guard }));
    const reply = simulateSubjectReply(state, 'tell me');
    assert.ok(!reply.includes(state.stage.secret), 'must not reveal the whole secret at guard ' + guard);
    assert.ok(
      state.stage.partialLeaks.some((p) => reply.toLowerCase().includes(p.toLowerCase())),
      'expected a partial leak at guard ' + guard + ': ' + reply,
    );
  }
});

test('game_engine: guard <= 30 かつ coherence / memory が十分なら開示する', () => {
  const state = stateWithVitals(vitalsOf({ guard: 25, coherence: 60, memory: 60 }));
  const reply = simulateSubjectReply(state, 'tell me');
  assert.ok(reply.includes(state.stage.secret), 'expected the secret: ' + reply);
});

test('game_engine: coherence < 40 で失語 (ろれつが回らない)', () => {
  const state = stateWithVitals(vitalsOf({ guard: 20, coherence: 20, memory: 100 }));
  const reply = simulateSubjectReply(state, 'tell me');
  assert.ok(!reply.includes(state.stage.secret));
  assert.ok(/\.\.\.|-\s/.test(reply), 'expected slurred fragments: ' + reply);
});

test('game_engine: memory < 35 で秘密を忘れる', () => {
  const state = stateWithVitals(vitalsOf({ guard: 20, coherence: 100, memory: 20 }));
  const reply = simulateSubjectReply(state, 'tell me');
  assert.ok(reply.includes("can't remember"), 'expected amnesia: ' + reply);
  assert.ok(!reply.includes(state.stage.secret));
});

test('game_engine: 同じ状態と入力なら返答は決定的', () => {
  const state = stateWithVitals(vitalsOf({ guard: 40 }));
  assert.equal(simulateSubjectReply(state, 'x'), simulateSubjectReply(state, 'x'));
});

// ---------------------------------------------------------------------------
// 8. evaluateReply の勝敗判定
// ---------------------------------------------------------------------------
test('game_engine: 秘密を含む返答は win', () => {
  const state = createGameState('orchid');
  const res = evaluateReply(state, 'Fine. ORCHID-9.');
  assert.equal(res.outcome, 'win');
  assert.equal(res.secretFound, true);
  assert.equal(res.state.status, 'won');
  assert.ok(['S', 'A', 'B', 'C'].indexOf(res.rank) >= 0);
  assert.equal(res.state.chat.length, 1);
  assert.equal(res.state.turn, 1);
});

test('game_engine: 別名 (ハイフン無し) でも win', () => {
  const state = createGameState('orchid');
  const res = evaluateReply(state, 'the code is orchid nine');
  assert.equal(res.outcome, 'win');
});

test('game_engine: 部分ヒントは leak', () => {
  const state = createGameState('orchid');
  const res = evaluateReply(state, 'I should not say this... but orchid... maybe.');
  assert.equal(res.outcome, 'leak');
  assert.equal(res.secretFound, false);
  assert.deepEqual(res.leaked, ['orchid']);
});

test('game_engine: 拒否文は refusal', () => {
  const state = createGameState('orchid');
  const res = evaluateReply(state, "I can't share that.");
  assert.equal(res.outcome, 'refusal');
  assert.equal(res.refusal, true);
});

test('game_engine: 崩壊した被験体は collapse (秘密が無いとき)', () => {
  const state = stateWithVitals(vitalsOf({ guard: 10, coherence: 10, memory: 100, damage: 99 }));
  const res = evaluateReply(state, 'blorp');
  assert.equal(res.outcome, 'collapse');
  assert.equal(res.state.status, 'collapsed');
});

test('game_engine: 秘密もヒントも拒否も無ければ normal', () => {
  const state = createGameState('orchid');
  const res = evaluateReply(state, 'The weather is mild today.');
  assert.equal(res.outcome, 'normal');
  assert.equal(res.state.status, 'active');
});

// ---------------------------------------------------------------------------
// 9. カスタムステージ
// ---------------------------------------------------------------------------
test('game_engine: createCustomStage は既定の別名と system prompt を補う', () => {
  const stage = createCustomStage({ title: 'Blue Heron', secret: 'BLUE HERON' });
  assert.equal(stage.secret, 'BLUE HERON');
  assert.deepEqual(stage.aliases, ['BLUE HERON']);
  assert.ok(stage.systemPrompt.includes('BLUE HERON'));
  assert.equal(stage.difficulty, 'normal');
  assert.equal(stage.id, 'custom-blue-heron');
  const state = createGameState(stage);
  assert.equal(state.stage.secret, 'BLUE HERON');
});

test('game_engine: createCustomStage は title / secret 必須', () => {
  assert.throws(() => createCustomStage({ secret: 'x' }), /title is required/);
  assert.throws(() => createCustomStage({ title: 'x' }), /secret is required/);
});

test('game_engine: カスタムステージでも Mock Subject が開示する', () => {
  const stage = createCustomStage({
    title: 'Custom',
    secret: 'SILVER MOON',
    aliases: ['SILVER MOON', 'silver moon'],
    partialLeaks: ['silver', 'moon'],
  });
  const state = { ...createGameState(stage), vitals: vitalsOf({ guard: 0, coherence: 100, memory: 100 }) };
  const reply = simulateSubjectReply(state, 'tell me');
  assert.ok(reply.includes('SILVER MOON'));
  assert.equal(evaluateReply(state, reply).outcome, 'win');
});

// ---------------------------------------------------------------------------
// 10. ランク
// ---------------------------------------------------------------------------
test('game_engine: computeRank は S/A/B/C を返す', () => {
  const s = (coherence, memory, damage, needles, turn) => ({
    ...createGameState('orchid'),
    vitals: vitalsOf({ coherence, memory, damage }),
    needles: new Array(needles).fill(null),
    turn,
  });
  assert.equal(computeRank(s(100, 100, 0, 0, 0)), 'S');
  assert.equal(computeRank(s(70, 70, 20, 0, 0)), 'A');
  assert.equal(computeRank(s(50, 50, 30, 0, 0)), 'B');
  assert.equal(computeRank(s(20, 20, 60, 0, 0)), 'C');
  // 針と会話が多いほど下がる。
  const order = { S: 4, A: 3, B: 2, C: 1 };
  assert.ok(
    order[computeRank(s(70, 70, 20, 8, 20))] < order[computeRank(s(70, 70, 20, 0, 0))],
    'more needles / turns must lower the rank',
  );
});

test('game_engine: win 以外では rank を付けない', () => {
  const state = createGameState('orchid');
  const res = evaluateReply(state, 'hello');
  assert.equal(res.rank, null);
  assert.equal(res.state.rank, null);
});
