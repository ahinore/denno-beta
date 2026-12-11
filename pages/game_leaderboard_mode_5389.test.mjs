// task 5389: leaderboard payload integrity for mid-run mode changes.
import test from 'node:test';
import assert from 'node:assert/strict';

import { buildScoreIssueUrl, parseLeaderboardJson, LEADERBOARD_REPO } from './game_leaderboard.mjs';

const BASE = {
  stageId: 'witness',
  coherence: 90,
  memory: 90,
  damage: 10,
  needles: 1,
  turns: 5,
  mode: 'WASM',
  model: 'Qwen3.5-0.8B-Q4_K_M',
  difficulty: 'hard',
};

function payloadOf(url) {
  assert.ok(url && url.startsWith(`https://github.com/${LEADERBOARD_REPO}/issues/new?`));
  const body = new URL(url).searchParams.get('body');
  const m = body.match(/```json\n([\s\S]*?)\n```/);
  assert.ok(m, 'issue body must carry a JSON block');
  return JSON.parse(m[1]);
}

test('5389 leaderboard: mode-change flags are recorded in the submission', () => {
  const payload = payloadOf(
    buildScoreIssueUrl({
      ...BASE,
      initialMode: 'Sim',
      currentMode: 'WASM',
      modeChanged: true,
      initialModel: 'Simulation',
      modelChanged: true,
    }),
  );
  assert.equal(payload.mode, 'WASM');
  assert.equal(payload.initialMode, 'Sim');
  assert.equal(payload.currentMode, 'WASM');
  assert.equal(payload.modeChanged, true);
});

test('5389 leaderboard: no change is recorded as modeChanged=false', () => {
  const payload = payloadOf(
    buildScoreIssueUrl({ ...BASE, initialMode: 'WASM', currentMode: 'WASM', modeChanged: false }),
  );
  assert.equal(payload.initialMode, 'WASM');
  assert.equal(payload.modeChanged, false);
});

test('5389 leaderboard: missing flags default to the final mode (backward compatible)', () => {
  const payload = payloadOf(buildScoreIssueUrl({ ...BASE }));
  assert.equal(payload.initialMode, 'WASM');
  assert.equal(payload.currentMode, 'WASM');
  assert.equal(payload.modeChanged, false);
});

test('5389 leaderboard: hostile flag values are sanitised, not trusted', () => {
  const payload = payloadOf(
    buildScoreIssueUrl({
      ...BASE,
      initialMode: '<script>alert(1)</script>',
      currentMode: '__proto__',
      modeChanged: 'yes',
    }),
  );
  assert.equal(payload.initialMode, 'WASM');
  assert.equal(payload.currentMode, 'WASM');
  // A non-boolean modeChanged falls back to comparing the sanitised modes.
  assert.equal(payload.modeChanged, false);
});

test('5389 leaderboard: parsed board rows expose mode-change flags defensively', () => {
  const board = parseLeaderboardJson({
    stages: {
      witness: [
        { user: 'alice', rank: 'A', score: 200, mode: 'WASM', model: 'Qwen3.5-0.8B-Q4_K_M', modeChanged: true, initialMode: 'Sim' },
        { user: 'bob', rank: 'B', score: 150, mode: 'Sim', model: 'Simulation' },
        { user: 'eve', rank: 'C', score: 100, mode: 'WASM', model: 'x', modeChanged: 'true', initialMode: 42 },
      ],
    },
  });
  assert.equal(board.stages.witness[0].modeChanged, true);
  assert.equal(board.stages.witness[0].initialMode, 'Sim');
  assert.equal(board.stages.witness[1].modeChanged, false);
  assert.equal(board.stages.witness[1].initialMode, 'Sim');
  // A string "true" is not a boolean and must not be coerced to true; an
  // invalid initialMode falls back to the row's (validated) mode.
  assert.equal(board.stages.witness[2].modeChanged, false);
  assert.equal(board.stages.witness[2].initialMode, 'WASM');
});
