// GitHub Pages Global Leaderboard client for Brain Probe (zero backend, GitHub Issues + leaderboard-data branch).
// Kept exclusively inside pages/ so crates/denno-view stays 100% air-gapped with zero external URLs.

export const LEADERBOARD_REPO = 'ahinore/denno-beta';
export const LEADERBOARD_URL =
  'https://raw.githubusercontent.com/ahinore/denno-beta/leaderboard-data/leaderboard.json';
export const RANKED_STAGES = Object.freeze(['orchid', 'witness', 'manifest']);
export const CUSTOM_STAGE_RE = /^custom_[0-9a-f]{12,16}$/;

/** Return true if stageId is a built-in ranked stage or a deterministic custom hash ID (`custom_<16hex>`). */
export function isValidRankedStage(stageId) {
  const s = String(stageId == null ? '' : stageId);
  return RANKED_STAGES.includes(s) || CUSTOM_STAGE_RE.test(s);
}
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

export function formatRuleModeBadge(entry, lang = 'ja') {
  const ja = lang === 'ja';
  const cur = normalizeRuleMode(entry && entry.ruleMode);
  const start = entry && entry.ruleModeStart ? normalizeRuleMode(entry.ruleModeStart) : cur;
  const switched = Boolean(entry && entry.ruleModeSwitched);
  if (!switched) {
    return cur === 'hard'
      ? { code: 'PURE', label: ja ? '補正なし (純粋剥離)' : 'No Assist (Pure)', kind: 'hard', switched: false }
      : { code: 'ASSIST', label: ja ? '補正あり (アシスト)' : 'Assisted', kind: 'standard', switched: false };
  }
  const sAscii = start === 'hard' ? 'PURE' : 'ASSIST';
  const eAscii = cur === 'hard' ? 'PURE' : 'ASSIST';
  const sDisp = ja ? (start === 'hard' ? '補正なし' : '補正あり') : sAscii;
  const eDisp = ja ? (cur === 'hard' ? '補正なし' : '補正あり') : eAscii;
  const arrow = start !== cur ? `${sDisp}→${eDisp}` : `${eDisp}*`;
  const ascii = start !== cur ? `${sAscii}->${eAscii}` : `${eAscii}*`;
  return {
    code: ascii,
    label: ja ? `${arrow} (途中変更)` : `${arrow} (switched)`,
    kind: 'switched',
    switched: true,
  };
}
const VALID_MODES = new Set(['WebGPU', 'WASM', 'Sim', 'Live']);

// task 5344: 表示文字列のサニタイズと URL 検証は pages/dom_safe.mjs に集約。
// ランキング名・モデル名・エラーメッセージの制御文字/ bidi / zero-width 除去と、
// 生成した Issue URL が本当に github.com/<repo>/issues/new を指しているかの
// 検証を共有ヘルパで行う (二重実装によるドリフトを防ぐ)。
import { sanitizeDisplayText, isSafeIssueUrl, GITHUB_REPO_RE } from './dom_safe.mjs';

function cleanStr(val, maxLen = 64) {
  return sanitizeDisplayText(val, maxLen);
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
  // task 5344: repo は URL に直接埋め込まれる。呼び出し側が任意の文字列を渡すと
  // `https://github.com/<repo>/issues/new?...` のホスト/パスを差し替えられ、
  // window.open で `javascript:` や別ホストへ飛ばせてしまう。owner/repo の形
  // だけを許可し、最後に生成 URL が期待どおりの github.com を指すことを検証する。
  const repoStr = String(repo == null ? '' : repo).trim();
  if (!GITHUB_REPO_RE.test(repoStr)) return null;
  const stage = String(entry.stageId || entry.stage || '');
  if (!isValidRankedStage(stage)) return null;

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
  // task 5389: record mid-run mode/model switches. `initialMode` is validated
  // against the same allow-list as `mode`; when absent it defaults to the final
  // mode (no change), and `modeChanged` is only trusted when it is a real boolean.
  const initialMode = ['WebGPU', 'WASM', 'Sim', 'Live'].includes(entry.initialMode)
    ? entry.initialMode
    : mode;
  const modeChanged =
    typeof entry.modeChanged === 'boolean' ? entry.modeChanged : initialMode !== mode;
  const currentMode = ['WebGPU', 'WASM', 'Sim', 'Live'].includes(entry.currentMode)
    ? entry.currentMode
    : mode;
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
    modeChanged,
    initialMode,
    currentMode,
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
  const url = `https://github.com/${repoStr}/issues/new?${params.toString()}`;
  // 最終防衛線: 何らかの経路で host/path/余計なクエリが混ざったら投稿 URL を
  // 作らない (fail-closed)。正常系は従来どおり。
  return isSafeIssueUrl(url, repoStr) ? url : null;
}

/** Safely parse and sanitize leaderboard.json into a guaranteed structure. */
export function parseLeaderboardJson(data) {
  const src = data && typeof data === 'object' ? data : {};
  const rawStages = src.stages && typeof src.stages === 'object' ? src.stages : {};
  const stages = {};
  const stageKeys = [...RANKED_STAGES];
  for (const k of Object.keys(rawStages)) {
    if (CUSTOM_STAGE_RE.test(k) && !stageKeys.includes(k)) {
      stageKeys.push(k);
    }
  }
  for (const s of stageKeys) {
    const arr =
      Object.prototype.hasOwnProperty.call(rawStages, s) && Array.isArray(rawStages[s])
        ? rawStages[s]
        : [];
    stages[s] = arr
      .filter((r) => r && typeof r === 'object' && VALID_RANKS.has(String(r.rank || '')))
      .map((r) => {
        const mode = cleanStr(r.mode || 'Sim', 16) || 'Sim';
        const ruleMode = normalizeRuleMode(r.ruleMode || r.rule_mode);
        const ruleModeStart =
          r.ruleModeStart || r.rule_mode_start
            ? normalizeRuleMode(r.ruleModeStart || r.rule_mode_start)
            : ruleMode;
        const ruleModeSwitched =
          Boolean(r.ruleModeSwitched || r.rule_mode_switched) || ruleModeStart !== ruleMode;
        return {
          user: cleanStr(r.user || 'anonymous', 40) || 'anonymous',
          rank: String(r.rank),
          score: finiteInt(r.score, 0, -1000, 1000),
          needles: finiteInt(r.needles, 0, NEEDLE_LIMITS.min, NEEDLE_LIMITS.max),
          turns: finiteInt(r.turns, 0, 0, 1000),
          damage: finiteInt(r.damage, 0, VITAL_LIMITS.min, VITAL_LIMITS.max),
          mode,
          model: cleanModelName(r.model, mode),
          // task 5389: forward the mode-change flags when the board carries them
          // (older rows simply report no change). Never trust a raw string.
          modeChanged: r.modeChanged === true || r.mode_changed === true,
          initialMode: VALID_MODES.has(String(r.initialMode || r.initial_mode))
            ? String(r.initialMode || r.initial_mode)
            : mode,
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

/** Filter and return ranked rows for a stage (modelFilter='all' returns all models). */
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

// ---- Local-only leaderboard (stored in browser localStorage) ----

export const LOCAL_LEADERBOARD_KEY = 'denno.pages.localLeaderboard.v1';
const LOCAL_MAX_ROWS_PER_STAGE = 50;

function emptyLocalBoard() {
  return {
    updatedAt: '',
    totalSubmissions: 0,
    stages: { orchid: [], witness: [], manifest: [] },
    stageTitles: {},
  };
}

function sortLocalRows(rows) {
  return rows.sort((a, b) => {
    if (b.score !== a.score) return b.score - a.score;
    if (a.turns !== b.turns) return a.turns - b.turns;
    if (a.needles !== b.needles) return a.needles - b.needles;
    if (a.damage !== b.damage) return a.damage - b.damage;
    return String(b.submittedAt || '').localeCompare(String(a.submittedAt || ''));
  });
}

/** Load and sanitize the local leaderboard from Storage (never throws). */
export function loadLocalLeaderboard(storage = typeof localStorage !== 'undefined' ? localStorage : null) {
  if (!storage || typeof storage.getItem !== 'function') return emptyLocalBoard();
  try {
    const raw = storage.getItem(LOCAL_LEADERBOARD_KEY);
    if (!raw) return emptyLocalBoard();
    const parsed = JSON.parse(raw);
    const board = parseLeaderboardJson(parsed);
    const rawTitles = parsed && parsed.stageTitles && typeof parsed.stageTitles === 'object' ? parsed.stageTitles : {};
    const stageTitles = {};
    for (const k of Object.keys(rawTitles)) {
      if (CUSTOM_STAGE_RE.test(k)) {
        const title = cleanStr(rawTitles[k], 80);
        if (title) stageTitles[k] = title;
      }
    }
    return { ...board, stageTitles };
  } catch (_) {
    return emptyLocalBoard();
  }
}

/** Persist a validated clear score into localStorage and return `{ ok, board, row, placement }`. */
export function recordLocalScore(entry, storage = typeof localStorage !== 'undefined' ? localStorage : null) {
  const board = loadLocalLeaderboard(storage);
  if (!entry || typeof entry !== 'object') {
    return { ok: false, board, row: null, placement: 0 };
  }
  const stage = String(entry.stageId || entry.stage || '');
  if (!isValidRankedStage(stage)) {
    return { ok: false, board, row: null, placement: 0 };
  }
  const coherence = finiteInt(entry.coherence, -1, VITAL_LIMITS.min, VITAL_LIMITS.max);
  const memory = finiteInt(entry.memory, -1, VITAL_LIMITS.min, VITAL_LIMITS.max);
  const damage = finiteInt(entry.damage, 100, VITAL_LIMITS.min, VITAL_LIMITS.max);
  const needles = finiteInt(entry.needles, 0, NEEDLE_LIMITS.min, NEEDLE_LIMITS.max);
  const turns = finiteInt(entry.turns, 1, TURN_LIMITS.min, TURN_LIMITS.max);
  if (coherence < 0 || memory < 0) {
    return { ok: false, board, row: null, placement: 0 };
  }
  const vitality = coherence + memory + (100 - damage);
  const score = vitality - needles * 6 - turns * 2;
  const rank = score >= 240 ? 'S' : score >= 190 ? 'A' : score >= 140 ? 'B' : 'C';
  const mode = VALID_MODES.has(entry.mode) ? entry.mode : 'Sim';
  const model = cleanModelName(entry.model, mode);
  const initialMode = VALID_MODES.has(entry.initialMode) ? entry.initialMode : mode;
  const modeChanged = typeof entry.modeChanged === 'boolean' ? entry.modeChanged : initialMode !== mode;
  const difficulty = ['easy', 'normal', 'hard', 'nightmare'].includes(entry.difficulty) ? entry.difficulty : 'normal';
  const ruleMode = normalizeRuleMode(entry.ruleMode);
  const ruleModeStart = entry.ruleModeStart ? normalizeRuleMode(entry.ruleModeStart) : ruleMode;
  const ruleModeSwitched = Boolean(entry.ruleModeSwitched) || ruleModeStart !== ruleMode;
  const submittedAt = new Date().toISOString();

  const row = {
    user: cleanStr(entry.user || 'You', 40) || 'You',
    rank,
    score,
    needles,
    turns,
    damage,
    mode,
    model,
    modeChanged,
    initialMode,
    difficulty,
    ruleMode,
    ruleModeStart,
    ruleModeSwitched,
    submittedAt,
  };

  if (!Object.prototype.hasOwnProperty.call(board.stages, stage)) {
    board.stages[stage] = [];
  }
  const list = board.stages[stage].slice();
  list.push(row);
  sortLocalRows(list);
  const trimmed = list.slice(0, LOCAL_MAX_ROWS_PER_STAGE);
  const placement = trimmed.indexOf(row) + 1;
  board.stages[stage] = trimmed;
  board.updatedAt = submittedAt;
  board.totalSubmissions = (board.totalSubmissions || 0) + 1;
  if (CUSTOM_STAGE_RE.test(stage)) {
    const t = cleanStr(entry.stageTitle || entry.title || '', 80);
    if (t) board.stageTitles[stage] = t;
  }

  if (storage && typeof storage.setItem === 'function') {
    try {
      const toStore = {
        updated_at: board.updatedAt,
        total_submissions: board.totalSubmissions,
        stageTitles: board.stageTitles,
        stages: Object.fromEntries(
          Object.entries(board.stages).map(([k, rows]) => [
            k,
            rows.map((r) => ({ ...r, submitted_at: r.submittedAt })),
          ]),
        ),
      };
      storage.setItem(LOCAL_LEADERBOARD_KEY, JSON.stringify(toStore));
    } catch (_) {}
  }

  return { ok: true, board, row, placement };
}

/** Clear either one stage or the entire local leaderboard from Storage. */
export function clearLocalLeaderboard(
  stageId = null,
  storage = typeof localStorage !== 'undefined' ? localStorage : null,
) {
  if (!stageId) {
    if (storage && typeof storage.removeItem === 'function') {
      try {
        storage.removeItem(LOCAL_LEADERBOARD_KEY);
      } catch (_) {}
    }
    return emptyLocalBoard();
  }
  const board = loadLocalLeaderboard(storage);
  if (Object.prototype.hasOwnProperty.call(board.stages, stageId)) {
    board.stages[stageId] = [];
    if (CUSTOM_STAGE_RE.test(stageId)) {
      delete board.stages[stageId];
      delete board.stageTitles[stageId];
    }
  }
  board.updatedAt = new Date().toISOString();
  if (storage && typeof storage.setItem === 'function') {
    try {
      const toStore = {
        updated_at: board.updatedAt,
        total_submissions: board.totalSubmissions,
        stageTitles: board.stageTitles,
        stages: Object.fromEntries(
          Object.entries(board.stages).map(([k, rows]) => [
            k,
            rows.map((r) => ({ ...r, submitted_at: r.submittedAt })),
          ]),
        ),
      };
      storage.setItem(LOCAL_LEADERBOARD_KEY, JSON.stringify(toStore));
    } catch (_) {}
  }
  return board;
}
