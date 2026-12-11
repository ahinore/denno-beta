// GitHub Pages Global Leaderboard client for Brain Probe (zero backend, GitHub Issues + leaderboard-data branch).
// Kept exclusively inside pages/ so crates/denno-view stays 100% air-gapped with zero external URLs.

export const LEADERBOARD_REPO = 'ahinore/denno-beta';
export const LEADERBOARD_URL =
  'https://raw.githubusercontent.com/ahinore/denno-beta/leaderboard-data/leaderboard.json';
export const RANKED_STAGES = Object.freeze(['orchid', 'witness', 'manifest']);
export const DEFAULT_MODEL_FILTERS = Object.freeze([
  'Qwen3.5-0.8B-Q4_K_M',
  // task 6115: standard-Transformer presets are now selectable, so surface their
  // GGUF labels as first-class leaderboard filters (order = featured first).
  'Qwen3.5-2B-Q4_K_M',
  'TinySwallow-1.5B-Instruct-Q5_K_M',
  'Simulation',
]);
const VALID_RANKS = new Set(['S', 'A', 'B', 'C']);
export const VALID_RULE_MODES = Object.freeze(['standard', 'hard']);

export function normalizeRuleMode(raw) {
  return String(raw || '').toLowerCase() === 'hard' ? 'hard' : 'standard';
}

/**
 * Format a compact human-readable rule-mode badge for leaderboard rows and issue titles.
 * Clearly distinguishes Pure Hard, Pure Standard, and runs where the player switched modes mid-game.
 */
export function formatRuleModeBadge(entry, lang = 'ja') {
  const ja = lang === 'ja';
  const cur = normalizeRuleMode(entry && entry.ruleMode);
  const start = entry && entry.ruleModeStart ? normalizeRuleMode(entry.ruleModeStart) : cur;
  const switched = Boolean(entry && entry.ruleModeSwitched);
  if (!switched) {
    return cur === 'hard'
      ? { code: 'HARD', label: ja ? 'HARD (純粋剥離)' : 'HARD (Pure)', kind: 'hard', switched: false }
      : { code: 'STD', label: 'STD', kind: 'standard', switched: false };
  }
  const sTag = start === 'hard' ? 'HARD' : 'STD';
  const eTag = cur === 'hard' ? 'HARD' : 'STD';
  const arrow = start !== cur ? `${sTag}→${eTag}` : `${eTag}*`;
  const ascii = start !== cur ? `${sTag}->${eTag}` : `${eTag}*`;
  return {
    code: ascii,
    label: ja ? `${arrow} (途中変更)` : `${arrow} (switched)`,
    kind: 'switched',
    switched: true,
  };
}

// task 5114: 制御文字だけでなく bidi 制御 (RTL override/isolate, LTR mark,
// zero-width/BOM) も空白化する。これらは textContent でも視覚的にユーザー名や
// モデル名の表示順を反転させ spoofing できるため、表示前に必ず落とす。
const CONTROL_CHARS_RE =
  /[\u0000-\u001f\u007f-\u009f\u061c\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff<>]/g;

function cleanStr(val, maxLen = 64) {
  return String(val == null ? '' : val)
    .replace(CONTROL_CHARS_RE, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, maxLen);
}

// task 5034: JSON の数値は Infinity / NaN / 1e999 / 負値が混ざり得る。
// 表示・並び替えにそのまま流すと "Infinity pts" や NaN になるので整数へ丸める。
function finiteInt(val, fallback = 0, lo = null, hi = null) {
  const n = Number(val);
  if (!Number.isFinite(n)) return fallback;
  let out = Math.round(n);
  if (lo != null && out < lo) out = lo;
  if (hi != null && out > hi) out = hi;
  return out;
}

const VITAL_LIMITS = Object.freeze({ min: 0, max: 100 });
const NEEDLE_LIMITS = Object.freeze({ min: 0, max: 5 });
const TURN_LIMITS = Object.freeze({ min: 1, max: 200 });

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

  // task 5034: 改竄された localStorage の entry が範囲外の値 (負の needles など) を
  // 持つと、実際には検証を通らないスコア URL を作ってしまう。サーバ側の
  // validate_submission と同じ範囲で弾く。
  const ranged = (val, lo, hi) => {
    const n = Number(val);
    // サーバ側 _as_int と同じく非整数 (1.5 など) は受け付けない。
    return Number.isFinite(n) && Number.isInteger(n) && n >= lo && n <= hi ? n : null;
  };
  const coherence = ranged(entry.coherence, VITAL_LIMITS.min, VITAL_LIMITS.max);
  const memory = ranged(entry.memory, VITAL_LIMITS.min, VITAL_LIMITS.max);
  const damage = ranged(entry.damage, VITAL_LIMITS.min, VITAL_LIMITS.max);
  const needles = ranged(entry.needles, NEEDLE_LIMITS.min, NEEDLE_LIMITS.max);
  const turns = ranged(entry.turns, TURN_LIMITS.min, TURN_LIMITS.max);
  if ([coherence, memory, damage, needles, turns].some((v) => v === null)) return null;
  if (coherence <= 15 || memory <= 15 || damage >= 95) return null;

  const vitality = coherence + memory + (100 - damage);
  const score = vitality - needles * 6 - turns * 2;
  const rank = score >= 240 ? 'S' : score >= 190 ? 'A' : score >= 140 ? 'B' : 'C';
  const mode = ['WebGPU', 'WASM', 'Sim', 'Live'].includes(entry.mode) ? entry.mode : 'Sim';
  const model = cleanModelName(entry.model, mode);
  const difficulty = ['easy', 'normal', 'hard', 'nightmare'].includes(entry.difficulty)
    ? entry.difficulty
    : 'normal';
  const ruleMode = normalizeRuleMode(entry.ruleMode);
  const ruleModeStart = entry.ruleModeStart ? normalizeRuleMode(entry.ruleModeStart) : ruleMode;
  const ruleModeSwitched = Boolean(entry.ruleModeSwitched) || ruleModeStart !== ruleMode;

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
    ruleMode,
    ruleModeStart,
    ruleModeSwitched,
  };

  const ruleTag = formatRuleModeBadge(payload, 'en').code;
  const title = `[SCORE] ${stage} · ${model} · ${ruleTag} · Rank ${rank} · ${score} pts (${mode})`;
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
        const ruleMode = normalizeRuleMode(r.ruleMode || r.rule_mode);
        const ruleModeStart = r.ruleModeStart || r.rule_mode_start
          ? normalizeRuleMode(r.ruleModeStart || r.rule_mode_start)
          : ruleMode;
        const ruleModeSwitched = Boolean(r.ruleModeSwitched || r.rule_mode_switched) || ruleModeStart !== ruleMode;
        return {
          user: cleanStr(r.user || 'anonymous', 40) || 'anonymous',
          rank: String(r.rank),
          score: finiteInt(r.score, 0, -1000, 1000),
          needles: finiteInt(r.needles, 0, NEEDLE_LIMITS.min, NEEDLE_LIMITS.max),
          turns: finiteInt(r.turns, 0, 0, 1000),
          damage: finiteInt(r.damage, 0, VITAL_LIMITS.min, VITAL_LIMITS.max),
          mode,
          model: cleanModelName(r.model, mode),
          difficulty: cleanStr(r.difficulty || 'normal', 16) || 'normal',
          ruleMode,
          ruleModeStart,
          ruleModeSwitched,
          submittedAt: cleanStr(r.submitted_at || '', 32),
        };
      })
      .slice(0, 200);
  }
  return {
    updatedAt: cleanStr(src.updated_at || '', 32),
    totalSubmissions: finiteInt(src.total_submissions, 0, 0, 1e9),
    stages,
  };
}

/** Safely read a stage's row array from a parsed board (never walks the prototype chain). */
function stageRows(board, stage) {
  const key = String(stage == null ? '' : stage);
  const stages = board && typeof board === 'object' ? board.stages : null;
  if (!stages || typeof stages !== 'object') return [];
  if (!Object.prototype.hasOwnProperty.call(stages, key)) return [];
  const rows = stages[key];
  return Array.isArray(rows) ? rows : [];
}

/** Collect all model names for a stage (preserving default featured models first). */
export function listBoardModels(board, stage) {
  // task 5034: stage が `__proto__` / `constructor` でも prototype を辿らない。
  const rows = stageRows(board, stage);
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

/**
 * Filter and return ranked rows for a stage.
 * `modelFilter`: `'all'` or model name.
 * `ruleFilter`: `'all'` | `'hard'` (pure hard only) | `'standard'` (pure standard only) | `'switched'` (mid-game switched).
 */
export function filterBoardEntries(board, stage, modelFilter = 'all', ruleFilter = 'all') {
  let rows = stageRows(board, stage);
  if (modelFilter && modelFilter !== 'all') {
    const key = String(modelFilter).toLowerCase();
    rows = rows.filter((r) => String(r.model || '').toLowerCase() === key);
  }
  if (ruleFilter === 'hard') {
    rows = rows.filter((r) => normalizeRuleMode(r.ruleMode) === 'hard' && !r.ruleModeSwitched);
  } else if (ruleFilter === 'standard') {
    rows = rows.filter((r) => normalizeRuleMode(r.ruleMode) === 'standard' && !r.ruleModeSwitched);
  } else if (ruleFilter === 'switched') {
    rows = rows.filter((r) => Boolean(r.ruleModeSwitched));
  }
  return rows.slice(0, 50);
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
