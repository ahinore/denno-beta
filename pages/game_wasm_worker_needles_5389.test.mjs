// task 5389: worker-boundary needle sanitisation (pages/game_wasm_worker.mjs).
// Pure Node test: no WASM, no OPFS, no Worker.
import test from 'node:test';
import assert from 'node:assert/strict';

const { normaliseNeedleSpecs, MAX_NEEDLE_SPECS, MAX_NEEDLE_LAYER } = await import(
  './game_wasm_worker.mjs'
);

test('5389 needles: non-finite / out-of-range fields are clamped to safe bounds', () => {
  const specs = normaliseNeedleSpecs([
    { zoneId: 99, mode: 7, depth: Infinity, twist: -Infinity, layerStart: Infinity, layerEnd: -Infinity },
    { zoneId: -3, mode: -1, depth: NaN, twist: NaN, layerStart: NaN, layerEnd: NaN },
    { zoneId: 1, mode: 1, depth: 5, twist: -9, layerStart: 2, layerEnd: 1 },
  ]);
  assert.equal(specs.length, 3);
  for (const s of specs) {
    assert.ok(Number.isFinite(s.depth) && s.depth >= 0 && s.depth <= 1, 'depth in [0,1]');
    assert.ok(Number.isFinite(s.twist) && s.twist >= -1 && s.twist <= 1, 'twist in [-1,1]');
    assert.ok(Number.isInteger(s.layerStart) && s.layerStart >= 0 && s.layerStart <= MAX_NEEDLE_LAYER);
    assert.ok(Number.isInteger(s.layerEnd) && s.layerEnd >= s.layerStart && s.layerEnd <= MAX_NEEDLE_LAYER);
    assert.ok(s.zoneId >= 0 && s.zoneId <= 4, 'zone enumerated');
    assert.ok(s.mode === 0 || s.mode === 1, 'mode enumerated');
  }
  assert.equal(specs[0].depth, 0, 'Infinity depth -> inert 0, not max inhibition');
  assert.equal(specs[1].depth, 0, 'NaN depth -> 0');
  assert.equal(specs[2].depth, 1);
  assert.equal(specs[2].twist, -1);
  assert.equal(specs[2].layerStart, 2);
  assert.equal(specs[2].layerEnd, 2, 'reversed range collapses to start');
});

test('5389 needles: junk input and oversized lists never throw', () => {
  for (const junk of [null, undefined, 'nope', 42, {}, [null, 42, 'x']]) {
    assert.deepEqual(normaliseNeedleSpecs(junk), []);
  }
  const many = Array.from({ length: MAX_NEEDLE_SPECS + 20 }, (_, i) => ({
    zoneId: 1,
    mode: 0,
    depth: 0.5,
    twist: 0,
    layerStart: i,
    layerEnd: i,
  }));
  assert.equal(normaliseNeedleSpecs(many).length, MAX_NEEDLE_SPECS, 'list capped');
});

test('5389 needles: integer coordinates are truncated deterministically', () => {
  const [s] = normaliseNeedleSpecs([{ zoneId: 1.9, mode: 0.9, depth: 0.25, twist: 0.5, layerStart: 3.9, layerEnd: 4.9 }]);
  assert.equal(s.zoneId, 1);
  assert.equal(s.mode, 0);
  assert.equal(s.layerStart, 3);
  assert.equal(s.layerEnd, 4);
  assert.equal(s.depth, 0.25);
  assert.equal(s.twist, 0.5);
});
