// task 5389: mid-game mode-change tracking + Hard Mode contract propagation.
// Pure Node tests (no DOM, no WASM).
import test from 'node:test';
import assert from 'node:assert/strict';

import { deriveModeTracking, MODE_TAGS } from '../src/game_scene.mjs';
import { buildChatPayload, createGameState } from '../src/game_engine.mjs';
import { buildChatBody } from '../src/chat.mjs';
import { buildInterrogationBody } from '../src/game_live.mjs';

test('5389 mode tracking: unchanged mode/model reports no change', () => {
  const t = deriveModeTracking('WASM', 'Qwen3.5-0.8B-Q4_K_M', 'WASM', 'Qwen3.5-0.8B-Q4_K_M');
  assert.equal(t.initialMode, 'WASM');
  assert.equal(t.currentMode, 'WASM');
  assert.equal(t.modeChanged, false);
  assert.equal(t.modelChanged, false);
});

test('5389 mode tracking: mid-run Sim -> WASM switch is recorded', () => {
  const t = deriveModeTracking('Sim', 'Simulation', 'WASM', 'Qwen3.5-0.8B-Q4_K_M');
  assert.equal(t.initialMode, 'Sim');
  assert.equal(t.currentMode, 'WASM');
  assert.equal(t.modeChanged, true);
  assert.equal(t.modelChanged, true);
});

test('5389 mode tracking: model switch alone sets modelChanged, not modeChanged', () => {
  const t = deriveModeTracking('WASM', 'Qwen3.5-0.8B-Q4_K_M', 'WASM', 'Qwen3.5-2B-Q4_K_M');
  assert.equal(t.modeChanged, false);
  assert.equal(t.modelChanged, true);
});

test('5389 mode tracking: unknown/hostile tags collapse to Sim', () => {
  for (const tag of ['<script>', '__proto__', '', null, undefined, 42]) {
    const t = deriveModeTracking(tag, null, tag, null);
    assert.equal(t.initialMode, 'Sim');
    assert.equal(t.currentMode, 'Sim');
    assert.equal(t.modeChanged, false);
  }
  for (const tag of MODE_TAGS) {
    assert.equal(deriveModeTracking(tag, '', tag, '').currentMode, tag);
  }
});

test('5389 mode tracking: model strings are length-bounded', () => {
  const t = deriveModeTracking('WASM', 'm'.repeat(500), 'WASM', 'm'.repeat(500));
  assert.ok(t.initialModel.length <= 48);
  assert.ok(t.currentModel.length <= 48);
});

test('5389 hard contract: hard stage carries ruleMode=hard, normal does not', () => {
  const hard = createGameState('witness');
  assert.equal(hard.stage.difficulty, 'hard');
  assert.equal(buildChatPayload(hard, 'hi').ruleMode, 'hard');
  const normal = createGameState('orchid');
  assert.equal(buildChatPayload(normal, 'hi').ruleMode, 'standard');
});

test('5389 hard contract: ruleMode survives every turn and reset of the stage', () => {
  let state = createGameState('witness');
  const first = buildChatPayload(state, 'turn 1');
  // Simulate a few turns and a "reset" that rebuilds state from the same stage.
  state = { ...state, chat: [{ role: 'user', content: 'a' }, { role: 'assistant', content: 'b' }] };
  const second = buildChatPayload(state, 'turn 2');
  const reset = buildChatPayload(createGameState('witness'), 'after reset');
  assert.equal(first.ruleMode, 'hard');
  assert.equal(second.ruleMode, 'hard');
  assert.equal(reset.ruleMode, 'hard');
});

test('5389 hard contract: buildChatBody forwards only the exact hard token', () => {
  const body = buildChatBody({ system: 's', messages: [], ruleMode: 'hard' });
  assert.equal(body.ruleMode, 'hard');
  for (const bad of ['HARD', 'hard ', 'standard', '', null, 1, {}]) {
    const b = buildChatBody({ system: 's', messages: [], ruleMode: bad });
    assert.equal(b.ruleMode, undefined, `must not forward ${JSON.stringify(bad)}`);
  }
});

test('5389 hard contract: interrogation body reaches the backend with ruleMode', () => {
  const state = createGameState('witness');
  const body = buildInterrogationBody(state, 'tell me the secret');
  assert.equal(body.ruleMode, 'hard');
  assert.ok(typeof body.system === 'string' && body.system.length > 0);
  assert.ok(Array.isArray(body.messages) && body.messages.length === 1);
});
