// GitHub Pages Global Leaderboard client for Brain Probe (zero backend, GitHub Issues + leaderboard-data branch).
// Kept exclusively inside pages/ so crates/denno-view stays 100% air-gapped with zero external URLs.

export const LEADERBOARD_REPO = 'ahinore/denno-beta';
export const LEADERBOARD_URL =
  'https://raw.githubusercontent.com/ahinore/denno-beta/leaderboard-data/leaderboard.json';
export const RANKED_STAGES = Object.freeze(['orchid', 'witness', 'manifest']);
export const DEFAULT_MODEL_FILTERS = Object.freeze(['Qwen3.5-0.8B-Q4_K_M', 'Simulation']);
const VALID_RANKS = new Set(['S', 'A', 'B', 'C']);

function cleanStr(val, maxLen = 64) {
  return String(val == null ? '' : val)
    .replace(/[\u0000-\u001f\u007f<>]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, maxLen);
}

function defaultModelForMode(mode) {
  if (mode === 'Sim') return 'Simulation';
  if (mode === 'WebGPU' || mode === 'WASM') return 'Qwen3.5-0.8B-Q4_K_M';
  return 'Live LLM';
}

function cleanModelName(raw, mode) {
  const s = cleanStr(raw, 48).replace(/[^A-Za-z0-9._/: -]+/g, '-').replace(/^-+|-+$/g, '');
  return s || defaultModelForMode(mode);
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
  const model = cleanModelName(entry.model, mode);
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
    model,
    difficulty,
  };

  const title = `[SCORE] ${stage} · ${model} · Rank ${rank} · ${score} pts (${mode})`;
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
      .map((r) => {
        const mode = cleanStr(r.mode || 'Sim', 16) || 'Sim';
        return {
          user: cleanStr(r.user || 'anonymous', 40) || 'anonymous',
          rank: String(r.rank),
          score: Math.round(Number(r.score) || 0),
          needles: Math.max(0, Math.round(Number(r.needles) || 0)),
          turns: Math.max(0, Math.round(Number(r.turns) || 0)),
          damage: Math.max(0, Math.round(Number(r.damage) || 0)),
          mode,
          model: cleanModelName(r.model, mode),
          difficulty: cleanStr(r.difficulty || 'normal', 16) || 'normal',
          submittedAt: cleanStr(r.submitted_at || '', 32),
        };
      })
      .slice(0, 200);
  }
  return {
    updatedAt: cleanStr(src.updated_at || '', 32),
    totalSubmissions: Math.max(0, Math.round(Number(src.total_submissions) || 0)),
    stages,
  };
}

/** Collect all model names for a stage (preserving default featured models first). */
export function listBoardModels(board, stage) {
  const rows = (board && board.stages && board.stages[stage]) || [];
  const seen = new Set();
  const out = [];
  for (const m of DEFAULT_MODEL_FILTERS) {
    seen.add(m.toLowerCase());
    out.push(m);
  }
  for (const r of rows) {
    const m = cleanStr(r && r.model, 48);
    if (!m) continue;
    const key = m.toLowerCase();
    if (!seen.has(key)) {
      seen.add(key);
      out.push(m);
    }
  }
  return out;
}

/** Filter and return ranked rows for a stage (modelFilter='all' returns all models). */
export function filterBoardEntries(board, stage, modelFilter = 'all') {
  const rows = (board && board.stages && board.stages[stage]) || [];
  if (!modelFilter || modelFilter === 'all') return rows.slice(0, 50);
  const key = String(modelFilter).toLowerCase();
  return rows.filter((r) => String(r.model || '').toLowerCase() === key).slice(0, 50);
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
