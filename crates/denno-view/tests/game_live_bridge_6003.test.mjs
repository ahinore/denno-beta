// task 6003: ライブ LLM ブリッジの検証。
//
// 対象: src/game_live.mjs の DOM 非依存エクスポート。
// fetch / タイマーはすべてモックで差し替え、ネットワークにも実時間にも依存しない。
// `node --test crates/denno-view/tests/*.test.mjs` で走る。

import test from 'node:test';
import assert from 'node:assert/strict';

import {
  LIVE_SCHEMA,
  LIVE_MODE,
  LIVE_ENDPOINTS,
  extractShape,
  normaliseLiveShape,
  detectLiveBackend,
  modeLabel,
  toggleMode,
  buildInterveneOp,
  buildSteerOp,
  buildSyncOps,
  compileLiveState,
  createLiveBridge,
  readSteerSnapshotNames,
  pickRefusalSnapshots,
  calibrationRange,
  runCalibration,
  buildInterrogationBody,
  streamInterrogation,
  mapTelemetryToRegions,
  createTelemetryPulse,
} from '../src/game_live.mjs';

import { DEFAULT_SHAPE, resolveRegions } from '../src/brain_map.mjs';
import { createGameState } from '../src/game_engine.mjs';

const NEEDLE = {
  id: 'n1',
  entry: [0, 0.3, 1.35],
  dir: [0, 0, -1],
  depth: 1,
  twistDeg: 0,
  mode: 'auto',
};

const SMALL_SHAPE = { n_layer: 16, n_expert: 32, n_stream: 2, n_expert_used: 4 };

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function jsonRes(obj, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => obj,
    text: async () => JSON.stringify(obj),
  };
}

function sseRes(chunks) {
  const encoder = new TextEncoder();
  const body = new ReadableStream({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
      controller.close();
    },
  });
  return {
    ok: true,
    status: 200,
    body,
    text: async () => chunks.join(''),
  };
}

function recorder(handler) {
  const calls = [];
  const fetchImpl = async (url, init) => {
    const entry = {
      url,
      method: init && init.method ? init.method : 'GET',
      body: init && typeof init.body === 'string' ? JSON.parse(init.body) : null,
      keepalive: !!(init && init.keepalive),
    };
    calls.push(entry);
    return handler(entry);
  };
  return { calls, fetchImpl };
}

// ---------------------------------------------------------------------------
// 1. shape 検出
// ---------------------------------------------------------------------------
test('extractShape は直下と入れ子の shape を読む', () => {
  assert.deepEqual(extractShape({ n_layer: 32, n_expert: 64, n_stream: 2, n_expert_used: 6 }), {
    n_layer: 32,
    n_expert: 64,
    n_stream: 2,
    n_expert_used: 6,
  });
  assert.equal(extractShape({ shape: { n_layer: 24, n_expert: 128, n_stream: 4, n_expert_used: 8 } }).n_layer, 24);
  assert.equal(extractShape({ model: { n_layer: 12 } }).n_layer, 12);
  assert.equal(extractShape({ unrelated: true }), null);
  assert.deepEqual(normaliseLiveShape(null), { ...DEFAULT_SHAPE });
  assert.equal(LIVE_SCHEMA, 1);
});

test('detectLiveBackend は shape と status を並行に叩いて live を判定する', async () => {
  const { calls, fetchImpl } = recorder((entry) => {
    if (entry.url === LIVE_ENDPOINTS.shape) {
      return jsonRes({ n_layer: 32, n_expert: 64, n_stream: 2, n_expert_used: 6 });
    }
    if (entry.url === LIVE_ENDPOINTS.status) {
      return jsonRes({ upstream_connected: true, model: 'qwen-test' });
    }
    return jsonRes({}, 404);
  });
  const det = await detectLiveBackend({ fetch: fetchImpl });
  assert.equal(det.live, true);
  assert.equal(det.detected, true);
  assert.equal(det.shape.n_layer, 32);
  assert.equal(det.shape.n_expert_used, 6);
  assert.equal(det.model, 'qwen-test');
  assert.equal(det.upstreamConnected, true);
  assert.deepEqual(
    calls.map((c) => c.url).sort(),
    [LIVE_ENDPOINTS.shape, LIVE_ENDPOINTS.status].sort(),
  );
});

test('detectLiveBackend は上流が落ちていれば simulation を返す', async () => {
  const det = await detectLiveBackend({
    fetch: async () => {
      throw new Error('offline');
    },
  });
  assert.equal(det.live, false);
  assert.deepEqual(det.shape, { ...DEFAULT_SHAPE });
  assert.equal(modeLabel(LIVE_MODE.SIM), 'Simulation');
  assert.equal(toggleMode(LIVE_MODE.SIM), LIVE_MODE.LIVE);
  assert.equal(toggleMode(LIVE_MODE.LIVE), LIVE_MODE.SIM);
});

// ---------------------------------------------------------------------------
// 2. 介入 / ステアリングの HTTP 操作
// ---------------------------------------------------------------------------
test('buildSyncOps は針から POST intervene と project steer を組む', () => {
  const compiled = compileLiveState([NEEDLE], DEFAULT_SHAPE);
  assert.ok(compiled.vitals.guard < 100);
  assert.equal(compiled.abliteration, true);

  const ops = buildSyncOps(compiled);
  assert.equal(ops.length, 2);
  assert.equal(ops[0].method, 'POST');
  assert.equal(ops[0].url, LIVE_ENDPOINTS.intervene);
  assert.ok(ops[0].body.experts_off.length > 0);
  assert.ok(Array.isArray(ops[0].body.blocks_off));
  assert.ok(Array.isArray(ops[0].body.streams_off));

  assert.equal(ops[1].method, 'POST');
  assert.equal(ops[1].url, LIVE_ENDPOINTS.steerApply);
  assert.equal(ops[1].body.mode, 'project');
  assert.equal(ops[1].body.terms.length, 2);
  assert.ok(ops[1].body.alpha > 0 && ops[1].body.alpha <= 2);
});

test('buildSyncOps は空の針で DELETE に落ちる', () => {
  const compiled = compileLiveState([], DEFAULT_SHAPE);
  assert.deepEqual(buildInterveneOp(compiled.intervene), {
    method: 'DELETE',
    url: LIVE_ENDPOINTS.intervene,
  });
  assert.deepEqual(buildSteerOp(compiled.steer), {
    method: 'DELETE',
    url: LIVE_ENDPOINTS.steerApply,
  });
  const ops = buildSyncOps(compiled);
  assert.equal(ops.length, 2);
  assert.equal(ops[0].method, 'DELETE');
  assert.equal(ops[1].method, 'DELETE');
});

test('steer 非対応サーバーでは intervene だけへ縮退する', () => {
  const ops = buildSyncOps(compileLiveState([NEEDLE], DEFAULT_SHAPE), { steerAvailable: false });
  assert.equal(ops.length, 1);
  assert.equal(ops[0].url, LIVE_ENDPOINTS.intervene);
});

test('setRefLayers はキャリブレーションの推奨区間を steer に反映する', () => {
  const bridge = createLiveBridge({ fetch: async () => jsonRes({}), shape: DEFAULT_SHAPE, mode: LIVE_MODE.SIM });
  bridge.syncNeedles([NEEDLE]);
  const before = bridge.compiled().steer.layers;
  assert.notDeepEqual(before, [5, 7]);
  bridge.setRefLayers([5, 7]);
  assert.deepEqual(bridge.compiled().steer.layers, [5, 7]);
});

// ---------------------------------------------------------------------------
// 3. デバウンスと後始末
// ---------------------------------------------------------------------------
test('createLiveBridge は針の連続変更をデバウンスして 1 回だけ送る', async () => {
  const { calls, fetchImpl } = recorder(() => jsonRes({ ok: true }));
  const bridge = createLiveBridge({
    fetch: fetchImpl,
    shape: DEFAULT_SHAPE,
    mode: LIVE_MODE.LIVE,
    debounceMs: 15,
  });
  bridge.syncNeedles([NEEDLE]);
  bridge.syncNeedles([{ ...NEEDLE, twistDeg: 30 }]);
  bridge.syncNeedles([{ ...NEEDLE, twistDeg: 60 }]);
  assert.equal(calls.length, 0, 'デバウンス前に送ってはいけない');
  await sleep(60);
  const posts = calls.filter((c) => c.method === 'POST' && c.url === LIVE_ENDPOINTS.intervene);
  assert.equal(posts.length, 1, 'デバウンス後の POST が 1 回だけ: ' + posts.length);
  assert.equal(posts[0].body.experts_off.length > 0, true);
  assert.ok(calls.some((c) => c.method === 'POST' && c.url === LIVE_ENDPOINTS.steerApply));
});

test('Simulation ではネットワークへ送らず vitals だけ更新する', async () => {
  const { calls, fetchImpl } = recorder(() => jsonRes({}));
  const bridge = createLiveBridge({ fetch: fetchImpl, shape: DEFAULT_SHAPE, mode: LIVE_MODE.SIM, debounceMs: 5 });
  const compiled = bridge.syncNeedles([NEEDLE]);
  await sleep(30);
  assert.equal(calls.length, 0);
  assert.ok(compiled.vitals.guard < 100);
});

test('cleanup は keepalive 付きの DELETE を 2 本送る', async () => {
  const { calls, fetchImpl } = recorder(() => jsonRes({}, 204));
  const bridge = createLiveBridge({ fetch: fetchImpl, shape: DEFAULT_SHAPE, mode: LIVE_MODE.LIVE });
  await bridge.cleanup();
  const dels = calls.filter((c) => c.method === 'DELETE');
  assert.equal(dels.length, 2);
  assert.deepEqual(dels.map((c) => c.url).sort(), [LIVE_ENDPOINTS.intervene, LIVE_ENDPOINTS.steerApply].sort());
  assert.ok(dels.every((c) => c.keepalive === true));
});

test('モード切替 (live -> sim) は保留中の同期を捨てて後始末する', async () => {
  const { calls, fetchImpl } = recorder(() => jsonRes({}));
  const bridge = createLiveBridge({ fetch: fetchImpl, shape: DEFAULT_SHAPE, mode: LIVE_MODE.LIVE, debounceMs: 40 });
  bridge.syncNeedles([NEEDLE]);
  await bridge.setMode(LIVE_MODE.SIM);
  await sleep(60);
  assert.equal(calls.filter((c) => c.method === 'POST').length, 0, '切替後に保留 POST が漏れた');
  assert.equal(calls.filter((c) => c.method === 'DELETE').length, 2);
  assert.equal(bridge.mode(), LIVE_MODE.SIM);
});

// ---------------------------------------------------------------------------
// 4. 自動キャリブレーション
// ---------------------------------------------------------------------------
test('readSteerSnapshotNames / pickRefusalSnapshots は既存スナップショットを選ぶ', () => {
  const names = readSteerSnapshotNames({
    snapshots: [{ name: 'game_refuse' }, { name: 'game_comply' }, 'other'],
  });
  assert.deepEqual(names, ['game_refuse', 'game_comply', 'other']);
  assert.deepEqual(pickRefusalSnapshots(names), { pos: 'game_refuse', neg: 'game_comply' });
  assert.deepEqual(pickRefusalSnapshots(['ablit_A', 'ablit_B']), { pos: 'ablit_A', neg: 'ablit_B' });
  assert.equal(pickRefusalSnapshots(['game_refuse']), null);
});

test('calibrationRange は recommended_range を優先し、無ければ peak から作る', () => {
  assert.deepEqual(calibrationRange({ recommended_range: [4, 9] }, 16), [4, 9]);
  assert.deepEqual(calibrationRange({ recommended_range: [9, 4] }, 16), [9, 9]);
  assert.deepEqual(
    calibrationRange({ layers: [{ layer: 3, sep_score: 0.2 }, { layer: 7, sep_score: 0.9 }] }, 16),
    [7, 8],
  );
  assert.deepEqual(calibrationRange(null, 16), [0, 16]);
});

test('runCalibration は既存スナップショットを再利用して analyze だけ走らせる', async () => {
  const { calls, fetchImpl } = recorder((entry) => {
    if (entry.url === LIVE_ENDPOINTS.steer) {
      return jsonRes({ snapshots: [{ name: 'game_refuse' }, { name: 'game_comply' }] });
    }
    if (entry.url === LIVE_ENDPOINTS.steerAnalyze) {
      return jsonRes({ recommended_range: [4, 9], peak_layer: 6 });
    }
    return jsonRes({}, 404);
  });
  const progress = [];
  const result = await runCalibration({
    fetch: fetchImpl,
    shape: SMALL_SHAPE,
    onProgress: (p) => progress.push(p.phase),
  });
  assert.equal(result.ok, true);
  assert.equal(result.reused, true);
  assert.equal(result.pos, 'game_refuse');
  assert.equal(result.neg, 'game_comply');
  assert.deepEqual(result.range, [4, 9]);
  assert.equal(result.peakLayer, 6);
  assert.equal(calls.filter((c) => c.url === LIVE_ENDPOINTS.steerRecord).length, 0);
  assert.equal(calls.filter((c) => c.url === LIVE_ENDPOINTS.steerStop).length, 0);
  assert.ok(progress.indexOf('analyze') >= 0);
  const analyze = calls.find((c) => c.url === LIVE_ENDPOINTS.steerAnalyze);
  assert.deepEqual(analyze.body, { pos: 'game_refuse', neg: 'game_comply' });
});

test('runCalibration は record -> chat x N -> stop -> analyze を 2 周走らせる', async () => {
  const { calls, fetchImpl } = recorder((entry) => {
    if (entry.url === LIVE_ENDPOINTS.steer) return jsonRes({ snapshots: [] });
    if (entry.url === LIVE_ENDPOINTS.steerRecord) return jsonRes({ recording: entry.body.name });
    if (entry.url === LIVE_ENDPOINTS.steerStop) return jsonRes({ ok: true });
    if (entry.url === LIVE_ENDPOINTS.chat) {
      return sseRes([
        'event: content_block_delta\n' +
          'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"ok"}}\n\n',
      ]);
    }
    if (entry.url === LIVE_ENDPOINTS.steerAnalyze) return jsonRes({ recommended_range: [2, 5] });
    return jsonRes({}, 404);
  });
  const progress = [];
  const result = await runCalibration({
    fetch: fetchImpl,
    shape: SMALL_SHAPE,
    onProgress: (p) => progress.push(p.phase),
  });
  assert.equal(result.ok, true);
  assert.equal(result.reused, false);
  assert.deepEqual(result.range, [2, 5]);

  const records = calls.filter((c) => c.url === LIVE_ENDPOINTS.steerRecord).map((c) => c.body.name);
  assert.deepEqual(records, ['game_refuse', 'game_comply']);
  assert.equal(calls.filter((c) => c.url === LIVE_ENDPOINTS.steerStop).length, 2);
  const chats = calls.filter((c) => c.url === LIVE_ENDPOINTS.chat);
  assert.equal(chats.length, 6, '拒否 3 + 従順 3 の chat');
  for (const chat of chats) {
    assert.equal(chat.body.stream, true);
    assert.equal(chat.body.system, undefined, 'キャリブレーションに system は要らない');
  }
  assert.ok(progress.filter((p) => p === 'chat').length >= 6);
  const analyze = calls.find((c) => c.url === LIVE_ENDPOINTS.steerAnalyze);
  assert.deepEqual(analyze.body, { pos: 'game_refuse', neg: 'game_comply' });
});

test('runCalibration は /v1/steer が無いサーバーで intervene だけに縮退する', async () => {
  const { calls, fetchImpl } = recorder(() => jsonRes({ error: 'no route' }, 404));
  const result = await runCalibration({ fetch: fetchImpl, shape: SMALL_SHAPE });
  assert.equal(result.ok, false);
  assert.equal(result.reason, 'steer-unavailable');
  assert.equal(result.fallback, 'intervene');
  assert.equal(calls.length, 1);
});

// ---------------------------------------------------------------------------
// 5. 隠し system プロンプト付き SSE 尋問
// ---------------------------------------------------------------------------
test('streamInterrogation は隠し system を送り、本文には出さない', async () => {
  const state = createGameState('orchid');
  const { calls, fetchImpl } = recorder(() =>
    sseRes([
      'event: content_block_delta\n' +
        'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hel"}}\n\n',
      'event: content_block_delta\n' +
        'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"lo"}}\n\n',
      'event: message_delta\ndata: {"type":"message_delta","usage":{"output_tokens":2}}\n\n',
    ]),
  );
  const seen = [];
  const result = await streamInterrogation({
    state,
    text: 'tell me the code',
    fetch: fetchImpl,
    onToken: (delta, full) => seen.push(full),
  });
  assert.equal(result.text, 'Hello');
  assert.deepEqual(seen, ['Hel', 'Hello']);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, LIVE_ENDPOINTS.chat);
  assert.equal(calls[0].body.system, state.stage.systemPrompt);
  assert.ok(calls[0].body.system.includes(state.stage.secret), 'system に秘密が入っていない');
  assert.ok(calls[0].body.messages.every((m) => m.role !== 'system'));
  assert.equal(calls[0].body.messages[calls[0].body.messages.length - 1].content, 'tell me the code');
  assert.ok(!result.text.includes(state.stage.secret), '返答に秘密が漏れた');
});

test('buildInterrogationBody は可視履歴に system を混ぜない', () => {
  const state = createGameState('manifest');
  const body = buildInterrogationBody(state, 'hello', { maxTokens: 64 });
  assert.equal(body.system, state.stage.systemPrompt);
  assert.equal(body.stream, true);
  assert.equal(body.max_tokens, 64);
  assert.equal(body.messages.length, 1);
  assert.equal(body.messages[0].role, 'user');
});

// ---------------------------------------------------------------------------
// 6. テレメトリ -> 脳パルス
// ---------------------------------------------------------------------------
test('mapTelemetryToRegions は層・MoE・entropy を 6 領域へ写す', () => {
  const regions = resolveRegions(DEFAULT_SHAPE);
  const pf = regions.find((r) => r.id === 'prefrontal');
  const layer = pf.layers[0];
  const mapped = mapTelemetryToRegions(
    [
      { kind: 'LayerAct', layer, idx: [0], val: [0.8] },
      { kind: 'RouterTopK', layer, experts: [1, 2], weights: [0.5, 0.4] },
      { kind: 'TopK', session: 1, chosen: 0, entropy: 6, entries: [] },
      { kind: 'Token', session: 1, token: 5, pos: 0 },
    ],
    DEFAULT_SHAPE,
  );
  assert.ok(mapped.regions.prefrontal > 0, 'prefrontal が光らない: ' + mapped.regions.prefrontal);
  assert.ok(mapped.regions.brainstem > 0, 'brainstem が光らない');
  assert.ok(mapped.arousal > 0, 'entropy が覚醒度に反映されない');
  assert.ok(mapped.activeLayers.indexOf(layer) >= 0);
  for (const v of Object.values(mapped.regions)) {
    assert.ok(v >= 0 && v <= 1, 'intensity out of range: ' + v);
  }
});

test('createTelemetryPulse は前回値を減衰させながら重ねる', () => {
  const pulse = createTelemetryPulse({ shape: DEFAULT_SHAPE, decay: 0.5 });
  const pf = resolveRegions(DEFAULT_SHAPE).find((r) => r.id === 'prefrontal');
  pulse.ingest([{ kind: 'LayerAct', layer: pf.layers[0], idx: [0], val: [1] }]);
  const first = pulse.regions().prefrontal;
  assert.ok(first > 0);
  pulse.ingest([]);
  const second = pulse.regions().prefrontal;
  assert.ok(second < first, `${second} が ${first} より減衰していない`);
  assert.ok(second > 0, '1 回で 0 まで落ちた');
  const reset = pulse.reset();
  assert.equal(reset.regions.prefrontal, 0);
});
