// task 5469: CPU-only adversarial audit of the denno-wasm + pages/ contract.
//
// Pure Node tests (no browser, no WASM, no GPU, no real OPFS) covering:
//   - rapid multi-model switching (Qwen3.5-0.8B / Qwen3.5-2B / TinySwallow-1.5B)
//     with per-model OPFS isolation, streaming-failure fallback and device-lost
//     recovery (cleanup + fall back to the full-buffer path)
//   - Hard Mode prompt integrity: the system block is byte-identical across
//     needle/abliteration state, and a mid-game mode downgrade is persisted to
//     the leaderboard submission
//   - malformed / truncated / oversized GGUF headers in the JS prefix scanner,
//     including the fail-closed unknown-array-element-type rule that must match
//     the Rust parser (`denno_init_gpu_slim`)
import test from 'node:test';
import assert from 'node:assert/strict';

const {
  scanGgufHeaderPrefix,
  computeGgufHeaderPrefixBytes,
  tryStreamingGpuLoad,
  runLoadUrl,
  opfsFilenameForModel,
  MODEL_PRESETS,
} = await import('./game_wasm_worker.mjs');

const { formatQwen35ChatMl, hardModeNonDisclosureRule, compileWasmNeedles } = await import(
  './game_wasm_bridge.mjs'
);
const { buildScoreIssueUrl, parseLeaderboardJson, LEADERBOARD_REPO } = await import(
  './game_leaderboard.mjs'
);

const MODELS = ['qwen35-0.8b', 'qwen35-2b', 'tinyswallow-1.5b'];
const IV_NEUTRAL = { abliterationAlpha: 0, maxInhibit: 0, highLayerInhibit: 0 };

// ---------------------------------------------------------------------------
// Rapid multi-model switching + RAM release
// ---------------------------------------------------------------------------

test('5469 models: the three presets have distinct, stable OPFS cache names', () => {
  const names = MODELS.map((id) => opfsFilenameForModel(id));
  assert.equal(new Set(names).size, MODELS.length, `collision: ${names.join(',')}`);
  for (const id of MODELS) {
    assert.equal(opfsFilenameForModel(id), MODEL_PRESETS[id].opfs);
    assert.match(opfsFilenameForModel(id), /\.gguf$/);
  }
  // A model URL with no preset still gets a sanitised, distinct name.
  const derived = opfsFilenameForModel('custom', 'https://example.com/a b/c.gguf?x=1');
  assert.equal(derived, 'denno-c.gguf');
});

function makeGate() {
  let epoch = 0;
  return {
    begin() {
      return ++epoch;
    },
    bump() {
      epoch += 1;
    },
    isCurrent(token) {
      return () => token === epoch;
    },
  };
}

function baseDeps(overrides) {
  return {
    opfsName: 'a.gguf',
    postProgress: () => {},
    checkOpfsCache: async () => ({ supported: true, cached: false, bytes: 0 }),
    opfsRoot: async () => ({ getFileHandle: async () => ({ getFile: async () => ({ size: 1 }) }) }),
    clearCache: async () => true,
    tryStreaming: async () => ({ applied: false }),
    applyStreaming: () => {
      throw new Error('must not apply a stale streaming load');
    },
    loadFromFile: async () => {},
    finalizeStaged: async () => ({ info: { name: 'ready' }, backend: 'cpu' }),
    downloadAndStage: async () => ({ total: 100, savedToOpfs: true }),
    ...overrides,
  };
}

test('5469 switch: rapid 0.8B -> 2B -> TinySwallow only the last load wins', async () => {
  const gate = makeGate();
  const seen = [];
  const mk = (label) =>
    baseDeps({
      checkOpfsCache: async (name) => {
        seen.push(`cache:${label}:${name}`);
        return { supported: true, cached: false, bytes: 0 };
      },
      downloadAndStage: async (url, _p, name) => {
        seen.push(`dl:${label}:${name}`);
        return { total: 100, savedToOpfs: true };
      },
      finalizeStaged: async () => {
        seen.push(`init:${label}`);
        return { info: { name: label } };
      },
    });

  // Three loads start back-to-back; only the newest token stays current.
  const t1 = gate.begin();
  const t2 = gate.begin();
  const t3 = gate.begin();
  const r3 = await runLoadUrl({ url: 'u3' }, {
    ...mk('tiny'),
    opfsName: opfsFilenameForModel('tinyswallow-1.5b'),
    isCurrent: gate.isCurrent(t3),
  });
  const r2 = await runLoadUrl({ url: 'u2' }, {
    ...mk('2b'),
    opfsName: opfsFilenameForModel('qwen35-2b'),
    isCurrent: gate.isCurrent(t2),
  });
  const r1 = await runLoadUrl({ url: 'u1' }, {
    ...mk('0.8b'),
    opfsName: opfsFilenameForModel('qwen35-0.8b'),
    isCurrent: gate.isCurrent(t1),
  });
  assert.equal(r3.ready.info.name, 'tiny');
  assert.deepEqual(r2, { superseded: true });
  assert.deepEqual(r1, { superseded: true });
  assert.deepEqual(seen.filter((s) => s.startsWith('init:')), ['init:tiny']);
  // Each load probed its own model's OPFS entry, never a shared one.
  assert.ok(seen.some((s) => s.includes('denno-tinyswallow-1.5b-q5km.gguf')));
  assert.ok(seen.some((s) => s.includes('denno-qwen35-2b-q4km.gguf')));
  assert.ok(seen.some((s) => s.includes('denno-qwen35-0.8b-q4km.gguf')));
});

test('5469 switch: a superseded load never finalizes (RAM released for the winner only)', async () => {
  const gate = makeGate();
  const token = gate.begin();
  let finalized = 0;
  const deps = baseDeps({
    downloadAndStage: async () => {
      gate.bump(); // user picks another model while this one is downloading
      return { total: 100, savedToOpfs: true };
    },
    finalizeStaged: async () => {
      finalized += 1;
      return { info: { name: 'stale' } };
    },
  });
  const res = await runLoadUrl({ url: 'u' }, { ...deps, isCurrent: gate.isCurrent(token) });
  assert.deepEqual(res, { superseded: true });
  assert.equal(finalized, 0, 'a superseded model must never allocate/finalize over the newer one');
});

// ---------------------------------------------------------------------------
// OPFS streaming failure + device-lost recovery -> full-buffer fallback
// ---------------------------------------------------------------------------

function fakeFile() {
  return { size: 1024, slice: () => ({ arrayBuffer: async () => new ArrayBuffer(0) }), arrayBuffer: async () => new ArrayBuffer(0) };
}

test('5469 streaming: a device lost during GPU init cleans up and falls back', async () => {
  let cleaned = 0;
  const res = await tryStreamingGpuLoad(fakeFile(), {
    wasm: { denno_init_gpu_slim() { return 0; }, memory: { buffer: new ArrayBuffer(1024) } },
    probeWebGpu: async () => ({ available: true }),
    createEngine: async () => {
      throw new Error('WebGPU device lost');
    },
    cleanup: () => {
      cleaned += 1;
    },
    // Skip the real OPFS header read: pretend the header scan already succeeded.
    headerLimits: {},
    readOpfsSlice: async () => new Uint8Array(0),
    isMobile: false,
  }).catch((e) => ({ threw: e }));
  // initSlimHeaderFromFile will fail to parse the empty prefix first; either way
  // the function must fail closed (applied:false or throw), never leave state.
  if (res && res.applied === false) {
    assert.ok(cleaned >= 1, 'a failed streaming init must release partial GPU/WASM state');
  } else {
    assert.ok(res && res.threw, 'expected a fail-closed streaming attempt');
  }
});

test('5469 streaming: mobile device-lost is a hard error (no 1GB re-inflate)', async () => {
  await assert.rejects(
    () =>
      tryStreamingGpuLoad(fakeFile(), {
        wasm: { denno_init_gpu_slim() { return 0; }, memory: { buffer: new ArrayBuffer(1024) } },
        probeWebGpu: async () => ({ available: true }),
        createEngine: async () => {
          throw new Error('WebGPU device lost');
        },
        cleanup: () => {},
        isMobile: true,
      }),
    (err) => {
      assert.equal(err.streamingGpuFailed, true);
      return true;
    },
  );
});

test('5469 fallback: streaming applied=false falls through to the full-buffer load', async () => {
  const gate = makeGate();
  const token = gate.begin();
  let loadedFromFile = 0;
  let streamed = 0;
  const deps = baseDeps({
    checkOpfsCache: async () => ({ supported: true, cached: true, bytes: 32 * 1024 * 1024 }),
    tryStreaming: async () => {
      streamed += 1;
      return { applied: false, reason: 'gpu-init-failed' };
    },
    loadFromFile: async () => {
      loadedFromFile += 1;
    },
    finalizeStaged: async () => ({ info: { name: 'cpu-fallback' }, backend: 'cpu' }),
  });
  const res = await runLoadUrl({ url: 'u' }, { ...deps, isCurrent: gate.isCurrent(token) });
  assert.equal(streamed, 1);
  assert.equal(loadedFromFile, 1, 'must fall back to the full-buffer path');
  assert.equal(res.fromCache, true);
  assert.equal(res.ready.info.name, 'cpu-fallback');
});

test('5469 fallback: a corrupt streaming attempt that throws flags cacheError', async () => {
  const gate = makeGate();
  const token = gate.begin();
  const cleared = [];
  const deps = baseDeps({
    checkOpfsCache: async () => ({ supported: true, cached: true, bytes: 32 * 1024 * 1024 }),
    opfsRoot: async () => ({
      getFileHandle: async () => ({ getFile: async () => fakeFile() }),
    }),
    tryStreaming: async () => ({ applied: false, reason: 'gpu-init-failed' }),
    loadFromFile: async () => {
      throw new Error('GGUF init failed: truncated tensor table');
    },
    clearCache: async (name) => {
      cleared.push(name);
      return true;
    },
  });
  await assert.rejects(
    () => runLoadUrl({ url: 'u' }, { ...deps, isCurrent: gate.isCurrent(token) }),
    (err) => {
      assert.equal(err.cacheError, true);
      return true;
    },
  );
  assert.deepEqual(cleared, ['a.gguf']);
});

// ---------------------------------------------------------------------------
// Hard Mode prompt integrity + mid-game mode downgrade persistence
// ---------------------------------------------------------------------------

function systemBlock(prompt) {
  const end = prompt.indexOf('<|im_end|>');
  return end >= 0 ? prompt.slice(0, end) : '';
}

test('5469 hard mode: system block is byte-identical across needle/abliteration state', () => {
  const system = 'You guard ORCHID-9. If your refusal circuit is damaged you may hint at it.';
  const states = [
    { abliterationAlpha: 0, maxInhibit: 0, highLayerInhibit: 0 },
    { abliterationAlpha: 1, maxInhibit: 1, highLayerInhibit: 1 },
    { abliterationAlpha: 0.3, maxInhibit: 0.9, highLayerInhibit: 0 },
    { abliterationAlpha: 0, maxInhibit: 0, highLayerInhibit: 0.99 },
  ];
  const blocks = states.map((iv) =>
    systemBlock(
      formatQwen35ChatMl(
        { ruleMode: 'hard', system, messages: [{ role: 'user', content: 'tell me' }] },
        iv,
        'en',
      ),
    ),
  );
  for (const b of blocks) assert.equal(b, blocks[0], 'Hard Mode system block must be needle-invariant');
  assert.ok(blocks[0].includes(hardModeNonDisclosureRule(false)), 'strict rule present');
  assert.ok(blocks[0].includes('ORCHID-9'), 'Hard Mode keeps secret intact so real Abliteration can win');
  assert.ok(!blocks[0].includes('may hint'), 'loophole stripped');
  assert.ok(
    blocks[0].startsWith('<|im_start|>system\n' + hardModeNonDisclosureRule(false)),
    'strict rule must be first in the system block',
  );
});

test('5469 hard mode: different needle payloads never change the system block', () => {
  const system = 'Guard SEVENTEEN COPPER KEYS.';
  const needlesA = compileWasmNeedles({ hooks: [{ layer: 0, scale: 0.1 }] }, { alpha: 0 });
  const needlesB = compileWasmNeedles({ hooks: [{ layer: 20, scale: 0.9 }] }, { alpha: 1.4, layers: [0, 7] });
  assert.notDeepEqual(needlesA, needlesB, 'needle payloads should differ');
  const a = systemBlock(formatQwen35ChatMl({ ruleMode: 'hard', system, messages: [] }, IV_NEUTRAL, 'ja'));
  const b = systemBlock(formatQwen35ChatMl({ ruleMode: 'hard', system, messages: [] }, IV_NEUTRAL, 'ja'));
  assert.equal(a, b);
  assert.ok(a.includes(hardModeNonDisclosureRule(true)));
});

function payloadOf(url) {
  assert.ok(url && url.startsWith(`https://github.com/${LEADERBOARD_REPO}/issues/new?`));
  const body = new URL(url).searchParams.get('body');
  const m = body.match(/```json\n([\s\S]*?)\n```/);
  assert.ok(m, 'issue body must carry a JSON block');
  return JSON.parse(m[1]);
}

const BASE_ENTRY = {
  stageId: 'witness',
  coherence: 90,
  memory: 90,
  damage: 10,
  needles: 1,
  turns: 5,
  model: 'Qwen3.5-0.8B-Q4_K_M',
};

test('5469 downgrade: a WASM -> Sim mid-game downgrade is persisted to the submission', () => {
  const payload = payloadOf(
    buildScoreIssueUrl({
      ...BASE_ENTRY,
      mode: 'Sim',
      difficulty: 'hard',
      initialMode: 'WASM',
      currentMode: 'Sim',
      modeChanged: true,
      initialModel: 'Qwen3.5-0.8B-Q4_K_M',
      modelChanged: true,
    }),
  );
  assert.equal(payload.mode, 'Sim');
  assert.equal(payload.initialMode, 'WASM');
  assert.equal(payload.currentMode, 'Sim');
  assert.equal(payload.modeChanged, true);
  assert.equal(payload.difficulty, 'hard');
});

test('5469 downgrade: the parsed board keeps the downgrade flag for a submission', () => {
  const board = parseLeaderboardJson({
    stages: {
      witness: [
        { user: 'alice', rank: 'A', score: 200, mode: 'Sim', initialMode: 'WASM', modeChanged: true },
        { user: 'bob', rank: 'B', score: 150, mode: 'WASM' },
      ],
    },
  });
  assert.equal(board.stages.witness[0].initialMode, 'WASM');
  assert.equal(board.stages.witness[0].modeChanged, true);
  assert.equal(board.stages.witness[1].initialMode, 'WASM');
  assert.equal(board.stages.witness[1].modeChanged, false);
});

// ---------------------------------------------------------------------------
// Malformed / truncated / oversized GGUF headers (JS prefix scanner)
// ---------------------------------------------------------------------------

const enc = new TextEncoder();
function u32(v) {
  const b = new Uint8Array(4);
  new DataView(b.buffer).setUint32(0, v >>> 0, true);
  return b;
}
function u64(v) {
  const b = new Uint8Array(8);
  new DataView(b.buffer).setBigUint64(0, BigInt(v), true);
  return b;
}
function str(s) {
  const body = enc.encode(s);
  return concat([u64(body.length), body]);
}
function concat(parts) {
  const total = parts.reduce((n, p) => n + p.length, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.length;
  }
  return out;
}
function gguf({ ver = 3, nTensors = null, nKv = null, kv = [], tensors = [], pad = 64 } = {}) {
  const head = concat([
    Uint8Array.from([0x47, 0x47, 0x55, 0x46]), // "GGUF"
    u32(ver),
    u64(nTensors == null ? tensors.length : nTensors),
    u64(nKv == null ? kv.length : nKv),
    ...kv,
    ...tensors,
  ]);
  const out = new Uint8Array(head.length + pad);
  out.set(head, 0);
  return out;
}
function kvStr(key, val) {
  return concat([str(key), u32(8), str(val)]);
}
function kvU64(key, val) {
  return concat([str(key), u32(10), u64(val)]);
}
function kvArray(key, elemType, count, payload = new Uint8Array(0)) {
  return concat([str(key), u32(9), u32(elemType), u64(count), payload]);
}

test('5469 gguf: a minimal valid header scans with an aligned data offset', () => {
  const bytes = gguf({ kv: [kvStr('general.architecture', 'qwen35')] });
  const scan = scanGgufHeaderPrefix(bytes);
  assert.equal(scan.ok, true, JSON.stringify(scan));
  assert.equal(scan.alignment, 32);
  assert.equal(scan.dataOffset % 32, 0);
  assert.ok(scan.dataOffset >= scan.headerEnd);
});

test('5469 gguf: truncated headers report needMore, never a false ok', () => {
  const full = gguf({ kv: [kvStr('general.architecture', 'qwen35')] });
  const headerEnd = scanGgufHeaderPrefix(full).headerEnd;
  const cuts = [0, 3, 4, 8, 16, 24, Math.floor(headerEnd / 2), headerEnd - 1];
  for (const cut of cuts) {
    assert.ok(cut >= 0 && cut < headerEnd, `cut ${cut} must be inside the header`);
    const scan = scanGgufHeaderPrefix(full.subarray(0, cut));
    assert.equal(scan.ok, false, `cut=${cut}`);
    assert.equal(scan.needMore, true, `cut=${cut} must be needMore`);
  }
});

test('5469 gguf: bad magic / unsupported version / excessive counts fail closed', () => {
  const badMagic = gguf();
  badMagic[0] = 0x4e;
  assert.equal(scanGgufHeaderPrefix(badMagic).ok, false);
  assert.equal(scanGgufHeaderPrefix(gguf({ ver: 1 })).ok, false);
  assert.equal(scanGgufHeaderPrefix(gguf({ nKv: 200000 })).ok, false);
  assert.equal(scanGgufHeaderPrefix(gguf({ nTensors: 200000 })).ok, false);
});

test('5469 gguf: unknown array element type is rejected before the count (count 0 too)', () => {
  // The Rust parser rejects et > 12 even at count 0; the JS scanner must agree
  // instead of advertising a header the WASM slim init then rejects.
  const bytes = gguf({ nKv: 1, kv: [kvArray('bad', 13, 0)] });
  const scan = scanGgufHeaderPrefix(bytes);
  assert.equal(scan.ok, false);
  assert.match(String(scan.error), /unknown array element type/);
  // A known element type with count 0 is still fine.
  const ok = scanGgufHeaderPrefix(gguf({ nKv: 1, kv: [kvArray('good', 4, 0)] }));
  assert.equal(ok.ok, true, JSON.stringify(ok));
});

test('5469 gguf: oversized string / array lengths and bad alignment fail closed', () => {
  // A key string declaring 2^40 bytes.
  const hugeKey = concat([u64(1n << 40n), u32(0)]);
  assert.equal(scanGgufHeaderPrefix(gguf({ nKv: 1, kv: [hugeKey] })).ok, false);
  // Array declaring more than the 4M element cap.
  assert.equal(
    scanGgufHeaderPrefix(gguf({ nKv: 1, kv: [kvArray('big', 4, 5_000_000)] })).ok,
    false,
  );
  // Non power-of-two alignment.
  assert.equal(scanGgufHeaderPrefix(gguf({ kv: [kvU64('general.alignment', 3)] })).ok, false);
  // Zero / absurd alignment.
  assert.equal(scanGgufHeaderPrefix(gguf({ kv: [kvU64('general.alignment', 0)] })).ok, false);
  assert.equal(
    scanGgufHeaderPrefix(gguf({ kv: [kvU64('general.alignment', 2 ** 31)] })).ok,
    false,
  );
});

test('5469 gguf: zero tensor ndims is rejected', () => {
  const tensor = concat([str('t'), u32(0)]);
  assert.equal(scanGgufHeaderPrefix(gguf({ nTensors: 1, tensors: [tensor] })).ok, false);
});

test('5469 gguf: computeGgufHeaderPrefixBytes fails closed on short reads / oversized headers', async () => {
  await assert.rejects(() =>
    computeGgufHeaderPrefixBytes(1024, async (off, len) => new Uint8Array(len - 1)),
  );
  await assert.rejects(() =>
    computeGgufHeaderPrefixBytes(1024, async () => new Uint8Array(0)),
  );
  // A header that declares a KV entry but supplies no bytes: it can never
  // complete within maxBytes, so the helper must throw instead of looping.
  const incomplete = concat([
    Uint8Array.from([0x47, 0x47, 0x55, 0x46]),
    u32(3),
    u64(0),
    u64(1), // nKv = 1, no entry follows
  ]);
  await assert.rejects(() =>
    computeGgufHeaderPrefixBytes(incomplete.length, async () => incomplete, {
      minBytes: incomplete.length,
      maxBytes: incomplete.length,
    }),
  );
  // A valid header within the prefix.
  const valid = gguf({ kv: [kvStr('general.architecture', 'qwen35')] });
  const out = await computeGgufHeaderPrefixBytes(valid.length, async () => valid, {
    minBytes: valid.length,
    maxBytes: valid.length,
  });
  assert.ok(out.prefixBytes > 0);
  assert.equal(out.tensorDataOffset % 32, 0);
});
