// task 5354: adversarial audit of the OPFS cache / download path in
// pages/game_wasm_worker.mjs. Deterministic Node tests (no browser, no WASM, no
// real OPFS) covering truncated entries, QuotaExceededError, partial-file
// cleanup, and rapid model switches.
import test from 'node:test';
import assert from 'node:assert/strict';

const {
  opfsCacheUsable,
  finalizeOpfsDownload,
  runLoadUrl,
} = await import('./game_wasm_worker.mjs');

const MIN = 16 * 1024 * 1024;

// A fake OPFS directory that records every mutation.
function makeRoot(opts = {}) {
  const o = opts;
  const log = { removed: [], moved: [], fileHandleCalls: [] };
  const root = {
    log,
    async removeEntry(name) {
      log.removed.push(name);
      if (o.removeEntryThrows) throw new Error('remove failed');
    },
    async getFileHandle(name, config) {
      log.fileHandleCalls.push({ name, config });
      if (name.endsWith('.part')) {
        if (o.tmpHandleThrows) throw new Error('quota: getFileHandle(.part)');
        return o.tmpHandle || {
          async move(dst) {
            log.moved.push(dst);
            if (o.moveThrows) throw new Error('QuotaExceededError: move');
          },
        };
      }
      return o.finalHandle || { createWritable: async () => ({ write: async () => {}, close: async () => {} }) };
    },
  };
  return root;
}

function makeSyncHandle(rec) {
  return {
    flush() {
      rec.flushed += 1;
    },
    close() {
      rec.closed += 1;
    },
    write() {},
    truncate() {},
  };
}

function makeWritable(rec) {
  return {
    async write() {},
    async close() {
      rec.closed += 1;
    },
    async abort() {
      rec.aborted += 1;
    },
  };
}

// ---------------------------------------------------------------------------
// Truncated OPFS cache entries
// ---------------------------------------------------------------------------

test('5354 cache: opfsCacheUsable rejects truncated (sub-minimum) entries', () => {
  assert.equal(opfsCacheUsable(MIN - 1), false, 'one byte short is a cache miss');
  assert.equal(opfsCacheUsable(0), false);
  assert.equal(opfsCacheUsable(NaN), false);
  assert.equal(opfsCacheUsable(MIN), true);
  assert.equal(opfsCacheUsable(MIN + 1), true);
  assert.equal(opfsCacheUsable(100, 50), true, 'honours a custom minimum');
});

test('5354 finalize: a truncated stream closes handles and removes the .part entry', async () => {
  const root = makeRoot();
  const rec = { flushed: 0, closed: 0, aborted: 0 };
  const out = await finalizeOpfsDownload({
    root,
    tmpName: 'm.gguf.part',
    finalName: 'm.gguf',
    total: 1000,
    offset: 400, // early EOF
    syncHandle: makeSyncHandle(rec),
  });
  assert.deepEqual(out, { savedToOpfs: false, incomplete: true });
  assert.equal(rec.closed, 1, 'sync handle closed');
  assert.deepEqual(root.log.removed, ['m.gguf.part'], 'orphaned partial file removed');
  assert.deepEqual(root.log.moved, [], 'never promoted a partial file');
});

test('5354 finalize: an aborted writable is torn down and the .part entry removed', async () => {
  const root = makeRoot();
  const rec = { flushed: 0, closed: 0, aborted: 0 };
  const out = await finalizeOpfsDownload({
    root,
    tmpName: 'm.gguf.part',
    finalName: 'm.gguf',
    total: 1000,
    offset: 100,
    writable: makeWritable(rec),
  });
  assert.equal(out.incomplete, true);
  assert.equal(rec.aborted, 1);
  assert.deepEqual(root.log.removed, ['m.gguf.part']);
});

// ---------------------------------------------------------------------------
// QuotaExceededError
// ---------------------------------------------------------------------------

test('5354 quota: a mid-stream write failure (handle dropped) still removes the .part entry', async () => {
  const root = makeRoot();
  // offset === total but both handles are null: exactly the state after every
  // opfs write threw QuotaExceededError and the handle was dropped.
  const out = await finalizeOpfsDownload({
    root,
    tmpName: 'm.gguf.part',
    finalName: 'm.gguf',
    total: 1000,
    offset: 1000,
    syncHandle: null,
    writable: null,
  });
  assert.deepEqual(out, { savedToOpfs: false, incomplete: false });
  assert.deepEqual(root.log.removed, ['m.gguf.part'], 'stale partial entry cleaned up');
});

test('5354 quota: a QuotaExceededError during the final move fails open and cleans up', async () => {
  const root = makeRoot({ moveThrows: true });
  const rec = { flushed: 0, closed: 0, aborted: 0 };
  const out = await finalizeOpfsDownload({
    root,
    tmpName: 'm.gguf.part',
    finalName: 'm.gguf',
    total: 1000,
    offset: 1000,
    syncHandle: makeSyncHandle(rec),
  });
  assert.equal(out.savedToOpfs, false, 'cache write failure does not throw');
  assert.equal(out.incomplete, false);
  assert.equal(rec.closed, 1);
  assert.deepEqual(root.log.removed, ['m.gguf.part'], 'temp entry removed after failed commit');
});

test('5354 quota: getFileHandle(.part) throwing at start is handled by the caller, not here', async () => {
  // The download path swallows the create failure and streams into WASM; this
  // asserts finalize still cleans up when the entry never materialised.
  const root = makeRoot({ removeEntryThrows: true });
  const out = await finalizeOpfsDownload({
    root,
    tmpName: 'm.gguf.part',
    finalName: 'm.gguf',
    total: 10,
    offset: 10,
    syncHandle: null,
    writable: null,
  });
  assert.equal(out.savedToOpfs, false, 'a throwing removeEntry must not propagate');
});

// ---------------------------------------------------------------------------
// Successful commit (move and copy fallbacks)
// ---------------------------------------------------------------------------

test('5354 finalize: a complete download is flushed, closed and moved into place', async () => {
  const root = makeRoot();
  const rec = { flushed: 0, closed: 0, aborted: 0 };
  const out = await finalizeOpfsDownload({
    root,
    tmpName: 'm.gguf.part',
    finalName: 'm.gguf',
    total: 1000,
    offset: 1000,
    syncHandle: makeSyncHandle(rec),
  });
  assert.deepEqual(out, { savedToOpfs: true, incomplete: false });
  assert.equal(rec.flushed, 1);
  assert.equal(rec.closed, 1);
  assert.deepEqual(root.log.moved, ['m.gguf']);
  assert.deepEqual(root.log.removed, [], 'a successful move leaves no temp entry to remove');
});

test('5354 finalize: without move(), copyToFinal writes the final file then removes the temp', async () => {
  let copied = 0;
  const root = makeRoot({ tmpHandle: {} }); // no move method
  const rec = { flushed: 0, closed: 0, aborted: 0 };
  const out = await finalizeOpfsDownload({
    root,
    tmpName: 'm.gguf.part',
    finalName: 'm.gguf',
    total: 1000,
    offset: 1000,
    writable: makeWritable(rec),
    copyToFinal: async () => {
      copied += 1;
    },
  });
  assert.equal(out.savedToOpfs, true);
  assert.equal(copied, 1, 'fallback copy ran');
  assert.equal(rec.closed, 1);
  assert.deepEqual(root.log.removed, ['m.gguf.part']);
});

test('5354 finalize: no OPFS root at all is a clean no-op', async () => {
  const out = await finalizeOpfsDownload({
    root: null,
    tmpName: 'm.gguf.part',
    finalName: 'm.gguf',
    total: 5,
    offset: 5,
    syncHandle: makeSyncHandle({ flushed: 0, closed: 0, aborted: 0 }),
  });
  assert.deepEqual(out, { savedToOpfs: false, incomplete: false });
});

// ---------------------------------------------------------------------------
// Rapid model switches (stale-epoch / stale-callback guards)
// ---------------------------------------------------------------------------

// Shared epoch, mirroring the worker's `loadEpoch`. `isCurrent` for a load
// captures its token and compares against this live counter.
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
    opfsRoot: async () => makeRoot(),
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

test('5354 switch: a load superseded during the cache probe returns superseded without loading', async () => {
  const gate = makeGate();
  const token = gate.begin();
  let downloaded = 0;
  let finalized = 0;
  const deps = baseDeps({
    checkOpfsCache: async () => {
      gate.bump(); // a newer model switch arrives while the probe is in flight
      return { supported: true, cached: false, bytes: 0 };
    },
    downloadAndStage: async () => {
      downloaded += 1;
      return { total: 1, savedToOpfs: false };
    },
    finalizeStaged: async () => {
      finalized += 1;
      return {};
    },
  });
  const res = await runLoadUrl({ url: 'u' }, { ...deps, isCurrent: gate.isCurrent(token) });
  assert.deepEqual(res, { superseded: true });
  assert.equal(downloaded, 0, 'the superseded load never started downloading');
  assert.equal(finalized, 0, 'the superseded load never applied model state');
});

test('5354 switch: a load superseded mid-download does not finalize the stale model', async () => {
  const gate = makeGate();
  const token = gate.begin();
  let finalized = 0;
  const deps = baseDeps({
    downloadAndStage: async () => {
      gate.bump(); // user switches model while the big GGUF is streaming
      return { total: 100, savedToOpfs: true };
    },
    finalizeStaged: async () => {
      finalized += 1;
      return { info: { name: 'stale' } };
    },
  });
  const res = await runLoadUrl({ url: 'u' }, { ...deps, isCurrent: gate.isCurrent(token) });
  assert.deepEqual(res, { superseded: true });
  assert.equal(finalized, 0, 'stale download must not initialise over the newer model');
});

test('5354 switch: the newest load wins and reports its own ready payload', async () => {
  const gate = makeGate();
  // First (slow) load starts.
  const t1 = gate.begin();
  // Second (fast) load starts and finishes first.
  const t2 = gate.begin();
  const seen = [];
  const mk = (label) =>
    baseDeps({
      downloadAndStage: async () => ({ total: 100, savedToOpfs: true }),
      finalizeStaged: async () => {
        seen.push(label);
        return { info: { name: label } };
      },
    });
  const r2 = await runLoadUrl({ url: 'u' }, { ...mk('second'), isCurrent: gate.isCurrent(t2) });
  const r1 = await runLoadUrl({ url: 'u' }, { ...mk('first'), isCurrent: gate.isCurrent(t1) });
  assert.equal(r2.ready.info.name, 'second');
  assert.deepEqual(r1, { superseded: true }, 'the older load is dropped after the newer one wins');
  assert.deepEqual(seen, ['second'], 'only the newest load initialised the model');
});

// ---------------------------------------------------------------------------
// Corrupt / truncated cached entry -> cacheError (one-shot bypass retry)
// ---------------------------------------------------------------------------

test('5354 cache: a size-valid but corrupt entry is deleted and flagged cacheError', async () => {
  const gate = makeGate();
  const token = gate.begin();
  const cleared = [];
  const deps = baseDeps({
    checkOpfsCache: async () => ({ supported: true, cached: true, bytes: MIN }),
    opfsRoot: async () => ({
      async getFileHandle() {
        return { async getFile() { return { size: MIN }; } };
      },
    }),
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
      assert.equal(err.cacheError, true, 'cacheError flag set so the bridge retries once');
      assert.match(err.message, /truncated/);
      return true;
    },
  );
  assert.deepEqual(cleared, ['a.gguf'], 'the corrupt entry is removed');
});

test('5354 cache: a valid cached entry loads without touching the network', async () => {
  const gate = makeGate();
  const token = gate.begin();
  let downloaded = 0;
  const deps = baseDeps({
    checkOpfsCache: async () => ({ supported: true, cached: true, bytes: MIN }),
    opfsRoot: async () => ({
      async getFileHandle() {
        return { async getFile() { return { size: MIN }; } };
      },
    }),
    downloadAndStage: async () => {
      downloaded += 1;
      return { total: 0, savedToOpfs: false };
    },
  });
  const res = await runLoadUrl({ url: 'u' }, { ...deps, isCurrent: gate.isCurrent(token) });
  assert.equal(res.fromCache, true);
  assert.equal(downloaded, 0);
});

test('iOS Safari OPFS: finalizeOpfsDownload uses 2-arg move(root, finalName) when 1-arg throws Not enough arguments', async () => {
  let moveArgs = null;
  const root = {
    async getFileHandle(name) {
      return {
        name,
        async move(...args) {
          if (args.length < 2) throw new TypeError('Not enough arguments');
          moveArgs = args;
        },
      };
    },
    async removeEntry() {},
  };
  let closed = false;
  let flushed = false;
  const syncHandle = { flush() { flushed = true; }, close() { closed = true; } };
  const res = await finalizeOpfsDownload({
    root,
    tmpName: 'm.gguf.part',
    finalName: 'm.gguf',
    total: 1024,
    offset: 1024,
    syncHandle,
  });
  assert.equal(res.savedToOpfs, true);
  assert.equal(res.incomplete, false);
  assert.equal(flushed, true);
  assert.equal(closed, true);
  assert.equal(moveArgs.length, 2);
  assert.equal(moveArgs[0], root);
  assert.equal(moveArgs[1], 'm.gguf');
});
