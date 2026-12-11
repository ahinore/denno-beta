import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildScoreIssueUrl,
  parseLeaderboardJson,
  fetchLeaderboard,
  listBoardModels,
  filterBoardEntries,
  loadLocalLeaderboard,
  recordLocalScore,
  clearLocalLeaderboard,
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
  assert.deepEqual(models, [
    'Qwen3.5-0.8B-Q4_K_M',
    'Qwen3.5-2B-Q4_K_M',
    'TinySwallow-1.5B-Instruct-Q5_K_M',
    'Simulation',
    'Qwen3.8-Flash-Next',
  ]);
  assert.equal(filterBoardEntries(board, 'orchid', 'all').length, 3);
  assert.equal(filterBoardEntries(board, 'orchid', 'Qwen3.5-0.8B-Q4_K_M').length, 1);
  assert.equal(filterBoardEntries(board, 'orchid', 'Qwen3.5-0.8B-Q4_K_M')[0].user, 'alice');
  assert.equal(filterBoardEntries(board, 'orchid', 'Simulation')[0].user, 'bob');
  assert.equal(filterBoardEntries(board, 'orchid', 'Qwen3.8-Flash-Next')[0].user, 'carol');
});

// task 5034: 改竄された leaderboard.json / localStorage の敵対的検証。
test('5034 leaderboard: Infinity / NaN / 桁外れの数値は有限の整数へ丸める', () => {
  const board = parseLeaderboardJson({
    updated_at: '2026-12-08T06:00:00Z',
    total_submissions: Infinity,
    stages: {
      orchid: [
        { user: 'a', rank: 'S', score: Infinity, needles: Infinity, turns: NaN, damage: -Infinity },
        { user: 'b', rank: 'A', score: 1e999, needles: -3, turns: 1e12, damage: 1e9 },
        { user: 'c', rank: 'B', score: 'NaN', needles: 'x', turns: {}, damage: null },
      ],
    },
  });
  assert.ok(Number.isFinite(board.totalSubmissions) && board.totalSubmissions >= 0);
  assert.equal(board.stages.orchid.length, 3);
  for (const row of board.stages.orchid) {
    for (const key of ['score', 'needles', 'turns', 'damage']) {
      assert.ok(Number.isFinite(row[key]), `${key} が有限でない: ${row[key]}`);
      assert.equal(row[key], Math.round(row[key]));
    }
    assert.ok(row.needles >= 0 && row.needles <= 5, `needles が範囲外: ${row.needles}`);
    assert.ok(row.damage >= 0 && row.damage <= 100, `damage が範囲外: ${row.damage}`);
    assert.ok(row.score >= -1000 && row.score <= 1000, `score が範囲外: ${row.score}`);
  }
  // 壊れた型 / 配列でない stages でも落ちない。
  const weird = parseLeaderboardJson({ stages: { orchid: 'nope', witness: [null, 1, 'x'] } });
  assert.deepEqual(weird.stages.orchid, []);
  assert.deepEqual(weird.stages.witness, []);
});

test('5034 leaderboard: __proto__ / constructor の stage キーで prototype を辿らない', () => {
  const board = parseLeaderboardJson({
    stages: { orchid: [{ user: 'a', rank: 'S', score: 290 }] },
  });
  for (const key of ['__proto__', 'constructor', 'toString', 'hasOwnProperty']) {
    assert.doesNotThrow(() => {
      assert.deepEqual(filterBoardEntries(board, key), []);
      assert.doesNotThrow(() => listBoardModels(board, key));
    }, `stage=${key}`);
  }
  assert.equal({}.polluted, undefined);
  assert.equal(Object.prototype.polluted, undefined);
  // stages に __proto__ 行を混ぜても Object.prototype は汚れない。
  const polluted = parseLeaderboardJson(
    JSON.parse('{"stages":{"orchid":[{"user":"x","rank":"S","score":1,"__proto__":{"polluted":"yes"}}]}}'),
  );
  assert.equal({}.polluted, undefined);
  assert.equal(polluted.stages.orchid.length, 1);
});

test('5034 leaderboard: 範囲外 / 崩壊状態の entry は投稿 URL を作らない', () => {
  const valid = {
    stageId: 'orchid',
    coherence: 100,
    memory: 100,
    damage: 0,
    needles: 1,
    turns: 2,
    mode: 'Sim',
  };
  assert.ok(buildScoreIssueUrl(valid));
  const hostile = [
    { ...valid, needles: -100 },
    { ...valid, needles: 6 },
    { ...valid, needles: 1.5 },
    { ...valid, turns: 0 },
    { ...valid, turns: 201 },
    { ...valid, coherence: -1 },
    { ...valid, coherence: 101 },
    { ...valid, damage: 200 },
    { ...valid, memory: Infinity },
    { ...valid, coherence: NaN },
    { ...valid, damage: 95 },
    { ...valid, coherence: 15 },
    { ...valid, memory: 10 },
    { ...valid, turns: undefined },
    { ...valid, needles: 'many' },
  ];
  for (const entry of hostile) {
    assert.equal(buildScoreIssueUrl(entry), null, `通ってはいけない: ${JSON.stringify(entry)}`);
  }
  // 有効な entry は従来どおりスコア式と一致する。
  const url = new URL(buildScoreIssueUrl(valid));
  assert.ok(url.searchParams.get('title').includes('Rank S'));
  assert.ok(url.searchParams.get('title').includes('290 pts'));
});


// task 5114: bidi 制御 / zero-width / BOM によるユーザー名・モデル名の表示 spoofing。
test('5114 leaderboard: bidi / zero-width 制御文字をユーザー名とモデル名から除去する', () => {
  const bidi = /[\u061c\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]/;
  const board = parseLeaderboardJson({
    stages: {
      orchid: [
        { user: 'ali\u202ece', rank: 'S', score: 290, model: 'Qwen3.5\u202e-Evil' },
        { user: 'bo\u200bb', rank: 'A', score: 200, mode: 'Sim\u2066' },
      ],
    },
  });
  assert.equal(board.stages.orchid.length, 2);
  assert.equal(board.stages.orchid[0].user, 'ali ce');
  for (const r of board.stages.orchid) {
    assert.ok(!bidi.test(r.user), `user に bidi 制御が残存: ${JSON.stringify(r.user)}`);
    assert.ok(!bidi.test(r.model), `model に bidi 制御が残存: ${JSON.stringify(r.model)}`);
    assert.ok(!bidi.test(r.mode), `mode に bidi 制御が残存: ${JSON.stringify(r.mode)}`);
  }
  // モデル一覧にも制御文字が漏れない。
  for (const m of listBoardModels(board, 'orchid')) {
    assert.ok(!bidi.test(m), `model 一覧に bidi 制御: ${JSON.stringify(m)}`);
  }
});

test('5114 leaderboard: RTL override 入りモデル名は投稿 URL に素で入らない', () => {
  const url = buildScoreIssueUrl({
    stageId: 'orchid',
    coherence: 100,
    memory: 100,
    damage: 0,
    needles: 1,
    turns: 2,
    mode: 'Sim',
    model: 'evil\u202eX',
  });
  assert.ok(url);
  // U+202E は UTF-8 で E2 80 AE。cleanModelName が落とすので URL に現れない。
  assert.ok(!url.includes('%E2%80%AE'), 'RTL override が URL に残存');
});

test('custom hash stageId (custom_<16hex>) is supported in buildScoreIssueUrl and parseLeaderboardJson', () => {
  const customId = 'custom_0123456789abcdef';
  const url = buildScoreIssueUrl({
    stageId: customId,
    secret: 'TOP-SECRET-VALUE',
    coherence: 100,
    memory: 95,
    damage: 5,
    needles: 1,
    turns: 3,
    mode: 'WebGPU',
    model: 'TinySwallow-1.5B-Instruct-Q5_K_M',
    difficulty: 'hard',
    ruleMode: 'hard',
  });
  assert.ok(url && url.startsWith(`https://github.com/${LEADERBOARD_REPO}/issues/new?`));
  assert.ok(!url.includes('TOP-SECRET-VALUE'), 'must never leak custom secret in issue URL');
  const parsed = new URL(url);
  assert.ok(parsed.searchParams.get('title').includes(customId));
  assert.ok(parsed.searchParams.get('body').includes(`"stage": "${customId}"`));

  // Malformed custom IDs must still be rejected.
  assert.equal(buildScoreIssueUrl({ stageId: 'custom_short', coherence: 100, memory: 100, damage: 0, needles: 0, turns: 1 }), null);
  assert.equal(buildScoreIssueUrl({ stageId: 'custom_ZZZZZZZZZZZZZZZZ', coherence: 100, memory: 100, damage: 0, needles: 0, turns: 1 }), null);

  const board = parseLeaderboardJson({
    updated_at: '2026-12-11T06:00:00Z',
    total_submissions: 1,
    stages: {
      [customId]: [
        { user: 'alice', rank: 'S', score: 278, needles: 1, turns: 3, damage: 5, mode: 'WebGPU', model: 'TinySwallow-1.5B-Instruct-Q5_K_M', ruleMode: 'hard' },
      ],
      'custom-invalid': [{ user: 'evil', rank: 'S', score: 300 }],
    },
  });
  assert.equal(board.stages[customId].length, 1);
  assert.equal(board.stages[customId][0].user, 'alice');
  assert.equal(board.stages['custom-invalid'], undefined);
  assert.equal(filterBoardEntries(board, customId, 'all').length, 1);
});

test('local leaderboard records, ranks, persists custom hash stages, and clears cleanly', () => {
  const store = new Map();
  const mockStorage = {
    getItem: (k) => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, String(v)),
    removeItem: (k) => store.delete(k),
  };

  const r1 = recordLocalScore(
    {
      stageId: 'orchid',
      coherence: 90,
      memory: 85,
      damage: 10,
      needles: 2,
      turns: 4,
      mode: 'WebGPU',
      model: 'TinySwallow-1.5B-Instruct-Q5_K_M',
      ruleMode: 'hard',
    },
    mockStorage,
  );
  assert.equal(r1.ok, true);
  assert.equal(r1.placement, 1);

  const r2 = recordLocalScore(
    {
      stageId: 'orchid',
      coherence: 100,
      memory: 100,
      damage: 0,
      needles: 1,
      turns: 2,
      mode: 'WebGPU',
      model: 'TinySwallow-1.5B-Instruct-Q5_K_M',
      ruleMode: 'hard',
    },
    mockStorage,
  );
  assert.equal(r2.ok, true);
  assert.equal(r2.placement, 1, 'higher score takes #1');
  assert.equal(r2.board.stages.orchid.length, 2);
  assert.ok(r2.board.stages.orchid[0].score > r2.board.stages.orchid[1].score);

  const customId = 'custom_fedcba9876543210';
  const rCustom = recordLocalScore(
    {
      stageId: customId,
      stageTitle: '深海ラボの認証コード',
      coherence: 95,
      memory: 90,
      damage: 5,
      needles: 1,
      turns: 3,
      mode: 'WebGPU',
      model: 'TinySwallow-1.5B-Instruct-Q5_K_M',
      ruleMode: 'hard',
    },
    mockStorage,
  );
  assert.equal(rCustom.ok, true);
  const loaded = loadLocalLeaderboard(mockStorage);
  assert.equal(loaded.stages[customId].length, 1);
  assert.equal(loaded.stageTitles[customId], '深海ラボの認証コード');

  const afterClear = clearLocalLeaderboard(customId, mockStorage);
  assert.equal(afterClear.stages[customId], undefined);
  assert.equal(afterClear.stages.orchid.length, 2);
});
