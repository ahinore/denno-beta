// task 5469: mid-game mode *downgrade* tracking (WASM/WebGPU -> Sim) feeding the
// leaderboard submission. Pure Node tests (no DOM, no WASM).
import test from 'node:test';
import assert from 'node:assert/strict';

import { deriveModeTracking, MODE_TAGS } from '../src/game_scene.mjs';

test('5469 downgrade: WASM -> Sim is recorded as a mode change', () => {
  const t = deriveModeTracking('WASM', 'Qwen3.5-0.8B-Q4_K_M', 'Sim', 'Simulation');
  assert.equal(t.initialMode, 'WASM');
  assert.equal(t.currentMode, 'Sim');
  assert.equal(t.modeChanged, true);
  assert.equal(t.modelChanged, true);
});

test('5469 downgrade: WebGPU -> WASM keeps the model but records the mode change', () => {
  const t = deriveModeTracking('WebGPU', 'Qwen3.5-2B-Q4_K_M', 'WASM', 'Qwen3.5-2B-Q4_K_M');
  assert.equal(t.initialMode, 'WebGPU');
  assert.equal(t.currentMode, 'WASM');
  assert.equal(t.modeChanged, true);
  assert.equal(t.modelChanged, false);
});

test('5469 downgrade: every ranked mode tag is accepted as an initial mode', () => {
  for (const tag of MODE_TAGS) {
    const t = deriveModeTracking(tag, 'm', 'Sim', 'Simulation');
    assert.equal(t.initialMode, tag);
    assert.equal(t.modeChanged, tag !== 'Sim');
  }
});

test('5469 downgrade: a hostile current tag cannot erase a real downgrade flag', () => {
  // The current tag collapses to 'Sim', which still differs from 'WASM'.
  const t = deriveModeTracking('WASM', 'm', '<script>', 'x');
  assert.equal(t.currentMode, 'Sim');
  assert.equal(t.modeChanged, true);
});
