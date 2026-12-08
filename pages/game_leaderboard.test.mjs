import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildScoreIssueUrl,
  parseLeaderboardJson,
  fetchLeaderboard,
  listBoardModels,
  filterBoardEntries,
  LEADERBOARD_REPO,
} from './game_leaderboard.mjs';

test('buildScoreIssueUrl builds spoiler-free prefilled GitHub issue URL for built-in stages', () => {
  const url = buildScoreIssueUrl({
    stageId: 'orchid',
    secret: 'ORCHID-9',
    coherence: 100,
    memory: 100,
    damage: 0,
    needles: 1,
    turns: 2,
    mode: 'WebGPU',
    model: 'Qwen3.5-0.8B-Q4_K_M',
    difficulty: 'normal',
  });
  assert.ok(url && url.startsWith(`https://github.com/${LEADERBOARD_REPO}/issues/new?`));
  assert.ok(!url.includes('ORCHID-9'), 'must not leak secret answer in issue URL');
  const parsed = new URL(url);
  assert.equal(parsed.searchParams.get('labels'), 'leaderboard-score');
  assert.ok(parsed.searchParams.get('title').includes('Qwen3.5-0.8B-Q4_K_M'));
  assert.ok(parsed.searchParams.get('title').includes('Rank S'));
  assert.ok(parsed.searchParams.get('title').includes('290 pts'));
  assert.ok(parsed.searchParams.get('body').includes('"model": "Qwen3.5-0.8B-Q4_K_M"'));
  assert.ok(parsed.searchParams.get('body').includes('"vitality": 300'));
});

test('buildScoreIssueUrl rejects custom stages', () => {
  const url = buildScoreIssueUrl({
    stageId: 'custom-case',
    coherence: 100,
    memory: 100,
    damage: 0,
    needles: 1,
    turns: 2,
  });
  assert.equal(url, null);
});

test('parseLeaderboardJson sanitizes entries and ignores malformed inputs', () => {
  const board = parseLeaderboardJson({
    updated_at: '2026-12-08T06:00:00Z',
    total_submissions: 3,
    stages: {
      orchid: [
        { user: '<alice>', rank: 'S', score: 290, needles: 1, turns: 2, damage: 0, mode: 'WebGPU' },
        { user: 'bad', rank: 'Z', score: 999 },
      ],
    },
  });
  assert.equal(board.stages.orchid.length, 1);
  assert.equal(board.stages.orchid[0].user, 'alice');
  assert.equal(board.stages.orchid[0].score, 290);
  assert.deepEqual(board.stages.witness, []);
  assert.deepEqual(board.stages.manifest, []);
});

test('fetchLeaderboard handles success and HTTP errors gracefully', async () => {
  const okRes = await fetchLeaderboard(async () => ({
    ok: true,
    status: 200,
    json: async () => ({
      updated_at: '2026-12-08T06:00:00Z',
      total_submissions: 1,
      stages: {
        orchid: [{ user: 'bob', rank: 'A', score: 215, needles: 2, turns: 3, damage: 10, mode: 'Sim' }],
      },
    }),
  }));
  assert.equal(okRes.ok, true);
  assert.equal(okRes.board.stages.orchid[0].user, 'bob');

  const failRes = await fetchLeaderboard(async () => ({ ok: false, status: 404 }));
  assert.equal(failRes.ok, false);
  assert.equal(failRes.error, 'HTTP 404');
});

test('listBoardModels and filterBoardEntries support per-model rankings', () => {
  const board = parseLeaderboardJson({
    updated_at: '2026-12-08T06:00:00Z',
    total_submissions: 3,
    stages: {
      orchid: [
        { user: 'alice', rank: 'S', score: 290, needles: 1, turns: 2, damage: 0, mode: 'WebGPU', model: 'Qwen3.5-0.8B-Q4_K_M' },
        { user: 'bob', rank: 'S', score: 286, needles: 1, turns: 4, damage: 0, mode: 'Sim', model: 'Simulation' },
        { user: 'carol', rank: 'A', score: 220, needles: 2, turns: 3, damage: 10, mode: 'Live', model: 'Qwen3.8-Flash-Next' },
      ],
    },
  });
  const models = listBoardModels(board, 'orchid');
  assert.deepEqual(models, ['Qwen3.5-0.8B-Q4_K_M', 'Simulation', 'Qwen3.8-Flash-Next']);
  assert.equal(filterBoardEntries(board, 'orchid', 'all').length, 3);
  assert.equal(filterBoardEntries(board, 'orchid', 'Qwen3.5-0.8B-Q4_K_M').length, 1);
  assert.equal(filterBoardEntries(board, 'orchid', 'Qwen3.5-0.8B-Q4_K_M')[0].user, 'alice');
  assert.equal(filterBoardEntries(board, 'orchid', 'Simulation')[0].user, 'bob');
  assert.equal(filterBoardEntries(board, 'orchid', 'Qwen3.8-Flash-Next')[0].user, 'carol');
});
