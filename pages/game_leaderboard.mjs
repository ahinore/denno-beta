// GitHub Pages Global Leaderboard client for Brain Probe (zero backend, GitHub Issues + leaderboard-data branch).
// Kept exclusively inside pages/ so crates/denno-view stays 100% air-gapped with zero external URLs.

export const LEADERBOARD_REPO = 'ahinore/denno-beta';
export const LEADERBOARD_URL =
  'https://raw.githubusercontent.com/ahinore/denno-beta/leaderboard-data/leaderboard.json';
export const RANKED_STAGES = Object.freeze(['orchid', 'witness', 'manifest']);
const VALID_RANKS = new Set(['S', 'A', 'B', 'C']);

function cleanStr(val, maxLen = 64) {
  return String(val == null ? '' : val)
    .replace(/[\u0000-\u001f\u007f<>]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, maxLen);
}

/**
 * Build a pre-filled GitHub Issue URL for submitting a validated clear score.
 * Returns null for custom cases (only built-in cases are ranked).
 * Never includes the secret answer (spoiler-free).
 */
export function buildScoreIssueUrl(entry, repo = LEADERBOARD_REPO) {
  if (!entry || typeof entry !== 'object') return null;
  const stage = String(entry.stageId || entry.stage || '');
  if (!RANKED_STAGES.includes(stage)) return null;

  const coherence = Math.round(Number(entry.coherence));
  const memory = Math.round(Number(entry.memory));
  const damage = Math.round(Number(entry.damage));
  const needles = Math.round(Number(entry.needles));
  const turns = Math.round(Number(entry.turns));
  if (![coherence, memory, damage, needles, turns].every(Number.isFinite)) return null;

  const vitality = coherence + memory + (100 - damage);
  const score = vitality - needles * 6 - turns * 2;
  const rank = score >= 240 ? 'S' : score >= 190 ? 'A' : score >= 140 ? 'B' : 'C';
  const mode = ['WebGPU', 'WASM', 'Sim', 'Live'].includes(entry.mode) ? entry.mode : 'Sim';
  const difficulty = ['easy', 'normal', 'hard', 'nightmare'].includes(entry.difficulty)
    ? entry.difficulty
    : 'normal';

  const payload = {
    stage,
    rank,
    score,
    vitality,
    coherence,
    memory,
    damage,
    needles,
    turns,
    mode,
    difficulty,
  };

  const title = `[SCORE] ${stage} · Rank ${rank} · ${score} pts (${mode})`;
  const body = [
    'Brain Probe Leaderboard Score Submission (auto-validated & auto-closed by GitHub Actions).',
    'Please click **Create / Submit new issue** without editing the JSON block below:',
    '',
    '```json',
    JSON.stringify(payload, null, 2),
    '```',
  ].join('\n');

  const params = new URLSearchParams({
    labels: 'leaderboard-score',
    title,
    body,
  });
  return `https://github.com/${repo}/issues/new?${params.toString()}`;
}

/** Safely parse and sanitize leaderboard.json into a guaranteed structure. */
export function parseLeaderboardJson(data) {
  const src = data && typeof data === 'object' ? data : {};
  const rawStages = src.stages && typeof src.stages === 'object' ? src.stages : {};
  const stages = {};
  for (const s of RANKED_STAGES) {
    const arr = Array.isArray(rawStages[s]) ? rawStages[s] : [];
    stages[s] = arr
      .filter((r) => r && typeof r === 'object' && VALID_RANKS.has(String(r.rank || '')))
      .map((r) => ({
        user: cleanStr(r.user || 'anonymous', 40) || 'anonymous',
        rank: String(r.rank),
        score: Math.round(Number(r.score) || 0),
        needles: Math.max(0, Math.round(Number(r.needles) || 0)),
        turns: Math.max(0, Math.round(Number(r.turns) || 0)),
        damage: Math.max(0, Math.round(Number(r.damage) || 0)),
        mode: cleanStr(r.mode || 'Sim', 16) || 'Sim',
        difficulty: cleanStr(r.difficulty || 'normal', 16) || 'normal',
        submittedAt: cleanStr(r.submitted_at || '', 32),
      }))
      .slice(0, 50);
  }
  return {
    updatedAt: cleanStr(src.updated_at || '', 32),
    totalSubmissions: Math.max(0, Math.round(Number(src.total_submissions) || 0)),
    stages,
  };
}

/** Fetch live leaderboard.json from raw.githubusercontent.com (no API rate limit). */
export async function fetchLeaderboard(fetchImpl = globalThis.fetch, url = LEADERBOARD_URL) {
  if (typeof fetchImpl !== 'function') {
    return { ok: false, board: parseLeaderboardJson(null), error: 'fetch unavailable' };
  }
  try {
    const res = await fetchImpl(url + '?t=' + Math.floor(Date.now() / 60000), {
      cache: 'no-cache',
    });
    if (!res || !res.ok) {
      return {
        ok: false,
        board: parseLeaderboardJson(null),
        error: 'HTTP ' + (res ? res.status : 'network'),
      };
    }
    const json = await res.json();
    return { ok: true, board: parseLeaderboardJson(json), error: '' };
  } catch (err) {
    return {
      ok: false,
      board: parseLeaderboardJson(null),
      error: err && err.message ? err.message : 'network error',
    };
  }
}
