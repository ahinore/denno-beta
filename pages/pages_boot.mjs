// GitHub Pages bootstrapper: mounts the in-browser WebGPU / WASM LLM backend,
// intercepts denno-view's /api/v1/*, /chat, and /ws endpoints, simplifies the
// main UI behind a Settings modal, provides an AES-GCM Custom Scenario Creator,
// enforces locked URL-parameter (`?c=...`) custom play, and wires hash-unique
// GitHub leaderboards.

import {
  createWasmBackend,
  resolveSafeModelUrl,
  MODEL_PRESETS,
  MODEL_PRESET_LIST,
  resolveModelPreset,
  normalizeRuleMode,
} from './game_wasm_bridge.mjs';
import {
  loadLocalLeaderboard,
  recordLocalScore,
  clearLocalLeaderboard,
  listBoardModels,
  filterBoardEntries,
  formatRuleModeBadge,
  isValidRankedStage,
} from './game_leaderboard.mjs';
import {
  extractCustomTokenFromSearch,
  decryptCustomScenario,
  encryptCustomScenario,
  buildCustomScenarioUrl,
  customScenarioToStage,
  getCustomScenarioJsonTemplate,
  parseCustomScenarioJson,
  serializeCustomScenarioToJson,
} from './game_custom_url.mjs';
import { sanitizeDisplayText } from './dom_safe.mjs';

const qs = new URLSearchParams(window.location.search);
const customToken = extractCustomTokenFromSearch(window.location.search);
const explicitModelParam = qs.get('model');
const MODEL_PREF_KEY = 'denno.pages.modelPreset.v1';
const RULE_MODE_PREF_KEY = 'denno.pages.ruleMode.v1';
const VITALS_DETAIL_PREF_KEY = 'denno.pages.vitalsDetail.v1';

const defaultPresetId = (() => {
  const fromQuery = qs.get('preset');
  if (fromQuery && resolveModelPreset(fromQuery)) return fromQuery;
  try {
    const saved = window.localStorage ? window.localStorage.getItem(MODEL_PREF_KEY) : null;
    if (saved && resolveModelPreset(saved)) return saved;
  } catch (_) {}
  return 'qwen35-0.8b';
})();

let selectedPresetId = defaultPresetId;
const activePreset = () => resolveModelPreset(selectedPresetId) || MODEL_PRESETS['qwen35-0.8b'];

const initialRuleMode = (() => {
  const fromQuery = qs.get('rule') || qs.get('ruleMode');
  if (fromQuery === 'hard' || fromQuery === 'standard') return fromQuery;
  try {
    const saved = window.localStorage ? window.localStorage.getItem(RULE_MODE_PREF_KEY) : null;
    if (saved === 'hard' || saved === 'standard') return saved;
  } catch (_) {}
  return 'hard';
})();

let ruleMode = initialRuleMode;
let ruleModeStart = initialRuleMode;
let ruleModeSwitched = false;
let customSession = null; // { config, hash, shortHash, stageId, preset, stage }
let customLoadError = null;
let isCustomUrlMode = false;
let noticeBusy = false;
let currentStageTitle = 'オーキッド・プロトコル';

const preferCpu = qs.get('backend') === 'cpu' || qs.get('webgpu') === '0';
const autoLoad = qs.get('autoload') === '1' || qs.get('autoload') === 'true';
const modelUrl = explicitModelParam ? resolveSafeModelUrl(explicitModelParam) : activePreset().url;
const wasmUrl = new URL('./denno_wasm.wasm', import.meta.url).href;
const workerUrl = new URL('./game_wasm_worker.mjs', import.meta.url);

// ---- DOM references ----
const topPill = document.getElementById('wasm-top-pill');
const pillCaseEl = document.getElementById('wasm-pill-case');
const pillEngineEl = document.getElementById('wasm-pill-engine');
const customOpenBtn = document.getElementById('wasm-custom-open-btn');
const lbBtn = document.getElementById('wasm-leaderboard-btn');
const settingsBtn = document.getElementById('wasm-settings-btn');
const customHelpBtn = document.getElementById('wasm-custom-help-btn');

const wasmBar = document.getElementById('wasm-bar');
const wasmBarLabel = document.getElementById('wasm-bar-label');
const progWrap = document.getElementById('wasm-progress-wrap');
const progFill = document.getElementById('wasm-progress-fill');
const progText = document.getElementById('wasm-progress-text');

// Settings modal
const settingsModal = document.getElementById('wasm-settings-modal');
const settingsTitle = document.getElementById('wasm-settings-title');
const settingsCloseBtn = document.getElementById('wasm-settings-close');
const settingsSecCase = document.getElementById('settings-sec-case');
const settingsSecLlm = document.getElementById('settings-sec-llm');
const settingsSecUi = document.getElementById('settings-sec-ui');
const settingsRuleLbl = document.getElementById('settings-rule-lbl');
const settingsModelLbl = document.getElementById('settings-model-lbl');
const settingsCaseSlot = document.getElementById('settings-case-slot');
const settingsLiveSlot = document.getElementById('settings-live-slot');
const settingsActionsSlot = document.getElementById('settings-actions-slot');
const vitalsDetailBtn = document.getElementById('wasm-vitals-detail-btn');
const statusEl = document.getElementById('wasm-status');
const modelSelectEl = document.getElementById('wasm-model-select');
const ruleSelectEl = document.getElementById('wasm-rule-mode');
const loadBtn = document.getElementById('wasm-load-btn');
const fileBtn = document.getElementById('wasm-file-btn');
const fileInput = document.getElementById('wasm-file-input');
const clearBtn = document.getElementById('wasm-clear-btn');
const noticeBtn = document.getElementById('wasm-notice-btn');
const statsEl = document.getElementById('wasm-stats');
const dropOverlay = document.getElementById('wasm-drop-overlay');

// Custom Scenario Creator modal
const customModal = document.getElementById('wasm-custom-modal');
const customTitleEl = document.getElementById('wasm-custom-title');
const customDescEl = document.getElementById('wasm-custom-desc');
const customCloseBtn = document.getElementById('wasm-custom-close');
const custLblTitle = document.getElementById('cust-lbl-title');
const custLblSecret = document.getElementById('cust-lbl-secret');
const custLblAliases = document.getElementById('cust-lbl-aliases');
const custLblBriefing = document.getElementById('cust-lbl-briefing');
const custLblBackground = document.getElementById('cust-lbl-background');
const custLblSystemPrompt = document.getElementById('cust-lbl-system-prompt');
const custLblInterrogator = document.getElementById('cust-lbl-interrogator');
const custLblSubject = document.getElementById('cust-lbl-subject');
const custLblPrompts = document.getElementById('cust-lbl-prompts');
const custLblRefusals = document.getElementById('cust-lbl-refusals');
const custLblModel = document.getElementById('cust-lbl-model');
const custLblRule = document.getElementById('cust-lbl-rule');
const custJsonLbl = document.getElementById('cust-json-lbl');
const custJsonInput = document.getElementById('cust-json');
const custJsonCopyBtn = document.getElementById('cust-json-copy');
const custJsonResetBtn = document.getElementById('cust-json-reset');
const custFormSummary = document.getElementById('cust-form-summary');
const custApplyFormBtn = document.getElementById('cust-apply-form-btn');
const custTitleInput = document.getElementById('cust-title');
const custSecretInput = document.getElementById('cust-secret');
const custAliasesInput = document.getElementById('cust-aliases');
const custBriefingInput = document.getElementById('cust-briefing');
const custBackgroundInput = document.getElementById('cust-background');
const custSystemPromptInput = document.getElementById('cust-system-prompt');
const custInterrogatorInput = document.getElementById('cust-interrogator');
const custSubjectInput = document.getElementById('cust-subject');
const custPromptsInput = document.getElementById('cust-prompts');
const custRefusalsInput = document.getElementById('cust-refusals');
const custModelSelect = document.getElementById('cust-model');
const custRuleSelect = document.getElementById('cust-rule-mode');
const custRuleHint = document.getElementById('cust-rule-hint');
const custErrorsEl = document.getElementById('cust-errors');
const custGenerateBtn = document.getElementById('cust-generate-btn');
const custResultBox = document.getElementById('cust-result-box');
const custResultLbl = document.getElementById('cust-result-lbl');
const custResultHash = document.getElementById('cust-result-hash');
const custResultUrl = document.getElementById('cust-result-url');
const custCopyBtn = document.getElementById('cust-copy-btn');
const custOpenBtn = document.getElementById('cust-open-btn');

// Startup Notice modal
const noticeModal = document.getElementById('wasm-notice-modal');
const noticeTitle = document.getElementById('wasm-notice-title');
const noticeLangBtn = document.getElementById('wasm-notice-lang');
const noticeCloseBtn = document.getElementById('wasm-notice-close');
const noticeCustomCard = document.getElementById('wasm-notice-custom-card');
const noticeCustomBadge = document.getElementById('wasm-notice-custom-badge');
const noticeCustomHash = document.getElementById('wasm-notice-custom-hash');
const noticeCustomTitle = document.getElementById('wasm-notice-custom-title');
const noticeCustomBriefing = document.getElementById('wasm-notice-custom-briefing');
const noticeCustomSpec = document.getElementById('wasm-notice-custom-spec');
const noticeErrorBox = document.getElementById('wasm-notice-error-box');
const noticeModelRow = document.getElementById('wasm-notice-model-row');
const noticeRuleRow = document.getElementById('wasm-notice-rule-row');
const noticeModelLbl = document.getElementById('wasm-notice-model-lbl');
const noticeModelSelect = document.getElementById('wasm-notice-model');
const noticeRuleLbl = document.getElementById('wasm-notice-rule-lbl');
const noticeRuleSelect = document.getElementById('wasm-notice-rule-mode');
const noticeRuleHint = document.getElementById('wasm-notice-rule-hint');
const noticeWarn = document.getElementById('wasm-notice-warn');
const noticeWarnTitle = document.getElementById('wasm-notice-warn-title');
const noticeWarnBody = document.getElementById('wasm-notice-warn-body');
const noticeList = document.getElementById('wasm-notice-list');
const noticeLi1 = document.getElementById('wasm-notice-li1');
const noticeLi2 = document.getElementById('wasm-notice-li2');
const noticeLi3 = document.getElementById('wasm-notice-li3');
const noticeLoading = document.getElementById('wasm-notice-loading');
const noticeLoadingText = document.getElementById('wasm-notice-loading-text');
const noticeLoadingFill = document.getElementById('wasm-notice-loading-fill');
const noticeLoadingSub = document.getElementById('wasm-notice-loading-sub');
const noticeDownloadBtn = document.getElementById('wasm-notice-download');
const noticeSimBtn = document.getElementById('wasm-notice-sim');
const noticeLocalBtn = document.getElementById('wasm-notice-local');
const noticeExitCustomBtn = document.getElementById('wasm-notice-exit-custom');

// Leaderboard modal
const lbModal = document.getElementById('wasm-leaderboard-modal');
const lbTitle = document.getElementById('wasm-lb-title');
const lbRefreshBtn = document.getElementById('wasm-lb-refresh');
const lbCloseBtn = document.getElementById('wasm-lb-close');
const lbTabs = document.getElementById('wasm-lb-tabs');
const lbModels = document.getElementById('wasm-lb-models');
const lbRuleFilters = document.getElementById('wasm-lb-rule-modes');
const lbMeta = document.getElementById('wasm-lb-meta');
const lbList = document.getElementById('wasm-lb-list');
const lbNote = document.getElementById('wasm-lb-note');
const submitScoreBtn = document.getElementById('wasm-submit-score-btn');

let lastCacheInfo = { supported: false, cached: false, bytes: 0 };
let lastClearEntry = null;
let cachedBoard = null;
let activeLbStage = 'orchid';
let activeLbModel = 'all';
let activeLbRuleFilter = 'all';
let webGpuSupported = typeof navigator !== 'undefined' && !!navigator.gpu;
let webGpuAdapterName = null;
let vitalsDetailOpen = false;
let generatedCustomUrl = '';
let lastLoadProgressText = '';
let activePrefillText = '';
const readyWaiters = new Set();

function notifyReadyWaitersProgress(text) {
  lastLoadProgressText = text || '';
  for (const w of readyWaiters) {
    try {
      if (typeof w.onUpdate === 'function') w.onUpdate(lastLoadProgressText);
    } catch (_) {}
  }
}

function settleReadyWaiters(result) {
  if (!readyWaiters.size) return;
  const list = Array.from(readyWaiters);
  readyWaiters.clear();
  for (const w of list) {
    try {
      w.resolve(result);
    } catch (_) {}
  }
}

try {
  if (window.localStorage && window.localStorage.getItem(VITALS_DETAIL_PREF_KEY) === '1') {
    vitalsDetailOpen = true;
    document.body.dataset.vitalsDetail = '1';
  }
} catch (_) {}

function activeLang() {
  try {
    const l = document.documentElement && document.documentElement.lang;
    if (l === 'ja' || l === 'en') return l;
    const saved = window.localStorage ? window.localStorage.getItem('denno.game.lang') : null;
    if (saved === 'ja' || saved === 'en') return saved;
  } catch (_) {}
  return typeof navigator !== 'undefined' && String(navigator.language || '').toLowerCase().startsWith('ja')
    ? 'ja'
    : 'en';
}

function setStatus(text, state = 'idle') {
  if (statusEl) {
    statusEl.textContent = text;
    statusEl.dataset.state = state;
  }
  updateTopPill();
}

function setProgress(pct, text) {
  const clamped = Math.max(0, Math.min(100, Number(pct) || 0));
  if (progWrap) progWrap.hidden = false;
  if (progFill) progFill.style.width = `${clamped.toFixed(1)}%`;
  if (progText) progText.textContent = text || `${clamped.toFixed(0)}%`;
  if (wasmBar && !isCustomUrlMode) wasmBar.hidden = false;
  if (noticeLoading && !noticeLoading.hidden) {
    if (noticeLoadingFill) noticeLoadingFill.style.width = `${clamped.toFixed(1)}%`;
    if (noticeLoadingSub) noticeLoadingSub.textContent = text || `${clamped.toFixed(0)}%`;
  }
}

function hideProgress() {
  if (progWrap) progWrap.hidden = true;
  if (wasmBar) wasmBar.hidden = true;
}

function formatRuleTagShort(mode, ja) {
  return mode === 'hard' ? (ja ? '補正なし' : 'No Assist') : ja ? '補正あり' : 'Assisted';
}

function updateTopPill() {
  const ja = activeLang() === 'ja';
  const st = typeof backend !== 'undefined' ? backend.getState() : { status: 'idle', ready: false };
  if (pillCaseEl) {
    const prefix = isCustomUrlMode ? '🔒 ' : '';
    pillCaseEl.textContent = prefix + (customSession ? customSession.config.t : currentStageTitle);
  }
  if (pillEngineEl) {
    const modeTag = formatRuleTagShort(ruleMode, ja);
    if (st.ready) {
      const accel = st.backend === 'webgpu' ? 'WebGPU' : 'WASM';
      const p = activePreset();
      pillEngineEl.textContent = activePrefillText
        ? `${p.label} · ${activePrefillText}`
        : `${p.label} (${accel}) · ${modeTag}`;
      pillEngineEl.dataset.state = activePrefillText ? 'loading' : 'ready';
    } else if (st.status === 'loading') {
      pillEngineEl.textContent = ja ? `${activePreset().label} 読込中…` : `Loading ${activePreset().label}…`;
      pillEngineEl.dataset.state = 'loading';
    } else if (st.status === 'error') {
      pillEngineEl.textContent = ja ? '読込エラー' : 'Load error';
      pillEngineEl.dataset.state = 'error';
    } else {
      pillEngineEl.textContent = isCustomUrlMode
        ? `${activePreset().label} · ${modeTag}`
        : `Simulation · ${modeTag}`;
      pillEngineEl.dataset.state = 'idle';
    }
  }
}

function renderVitalsDetailBtn() {
  const ja = activeLang() === 'ja';
  if (!vitalsDetailBtn) return;
  vitalsDetailBtn.setAttribute('aria-pressed', vitalsDetailOpen ? 'true' : 'false');
  vitalsDetailBtn.textContent = ja
    ? `詳細バイタル（6領域）: ${vitalsDetailOpen ? 'ON' : 'OFF'}`
    : `Detailed Vitals (6 Regions): ${vitalsDetailOpen ? 'ON' : 'OFF'}`;
  if (vitalsDetailOpen) document.body.dataset.vitalsDetail = '1';
  else delete document.body.dataset.vitalsDetail;
}

/** Move secondary raw denno-view header buttons into Settings modal cleanly. */
function reorganizeHeaderIntoSettings() {
  const header = document.querySelector('header');
  if (!header) return;
  const casePick = header.querySelector('.case-pick');
  const stageStars = document.getElementById('stage-stars');
  const liveBadge = document.getElementById('live-badge');
  const actionIds = [
    'lang-toggle',
    'audio-toggle',
    'details-toggle',
    'tools-toggle',
    'history-toggle',
    'help-toggle',
  ];

  if (settingsCaseSlot) {
    if (casePick) settingsCaseSlot.appendChild(casePick);
    if (stageStars) settingsCaseSlot.appendChild(stageStars);
  }
  if (settingsLiveSlot && liveBadge) {
    settingsLiveSlot.appendChild(liveBadge);
  }
  if (settingsActionsSlot) {
    for (const id of actionIds) {
      const node = document.getElementById(id);
      if (!node) continue;
      settingsActionsSlot.appendChild(node);
      if (id === 'details-toggle' || id === 'tools-toggle' || id === 'history-toggle' || id === 'help-toggle') {
        node.addEventListener('click', () => {
          if (settingsModal) settingsModal.hidden = true;
        });
      }
    }
  }
}

function syncRuleModeSelects() {
  const ja = activeLang() === 'ja';
  const applyOpts = (sel, longForm) => {
    if (!sel) return;
    const opts = sel.options;
    if (opts.length >= 2) {
      opts[0].value = 'hard';
      opts[0].textContent = longForm
        ? ja
          ? '純粋Abliteration（システム補正なし・LLM への直接介入＋尋問のみ）'
          : 'Pure Abliteration (No System Assist — neural intervention + interrogation only)'
        : ja
          ? '純粋Abliteration（補正なし）'
          : 'Pure Abliteration (No Assist)';
      opts[1].value = 'standard';
      opts[1].textContent = longForm
        ? ja
          ? 'アシストモード（システム補正あり・針の剥離度に応じて秘匿・開示を補正）'
          : 'Assisted Mode (With System Assist — prompt sealing scales with probe abliteration)'
        : ja
          ? 'アシスト（補正あり）'
          : 'Assisted (System Assist)';
    }
    sel.value = ruleMode;
    sel.dataset.mode = ruleMode;
    sel.dataset.switched = ruleModeSwitched ? '1' : '0';
  };
  applyOpts(ruleSelectEl, false);
  applyOpts(noticeRuleSelect, true);
  if (noticeRuleLbl) noticeRuleLbl.textContent = ja ? 'ルールモード：' : 'Rule Mode:';
  if (noticeRuleHint) {
    noticeRuleHint.dataset.mode = ruleMode;
    noticeRuleHint.textContent =
      ruleMode === 'hard'
        ? ja
          ? '🔥 純粋Abliteration（システム補正なし・既定）：プロンプトによる秘匿・開示補正を一切使わず、実モデルの拒否回路への直接介入＋尋問だけで攻略します。TinySwallow-1.5B や Qwen3.5-2B でのプレイがおすすめ（Qwen3.5-0.8B は針なしでも漏らしやすいため補正ありモード向き）。'
          : '🔥 Pure Abliteration (No System Assist — default): zero prompt overrides — relies solely on real neural Abliteration + interrogation. Recommended on TinySwallow-1.5B or Qwen3.5-2B (Qwen3.5-0.8B may leak without probes).'
        : ja
          ? 'アシストモード（システム補正あり）：前頭前野の剥離度に応じてシステム側で秘匿・開示を補正します。小規模モデル（Qwen3.5-0.8B 等）でも針なしで答えを漏らさず遊びたい場合におすすめです。'
          : 'Assisted Mode (With System Assist): seals/unlocks the secret in the system prompt according to prefrontal probe abliteration. Best for lightweight models like Qwen3.5-0.8B.';
  }
  updateTopPill();
}

function populateModelSelects() {
  const ja = activeLang() === 'ja';
  for (const sel of [modelSelectEl, noticeModelSelect]) {
    if (!sel) continue;
    sel.replaceChildren();
    for (const p of MODEL_PRESET_LIST) {
      const opt = document.createElement('option');
      opt.value = p.id;
      opt.textContent = `${p.label} (${p.sizeLabel} · ${ja ? p.jaTag : p.enTag})`;
      sel.appendChild(opt);
    }
    sel.value = selectedPresetId;
  }
  if (custModelSelect) {
    const prev = custModelSelect.value || 'tinyswallow-1.5b';
    custModelSelect.replaceChildren();
    const ordered = [
      MODEL_PRESETS['tinyswallow-1.5b'],
      MODEL_PRESETS['qwen35-0.8b'],
      MODEL_PRESETS['qwen35-2b'],
    ];
    for (const p of ordered) {
      const opt = document.createElement('option');
      opt.value = p.id;
      opt.textContent = `${p.label} (${p.sizeLabel} · ${ja ? p.jaTag : p.enTag})`;
      custModelSelect.appendChild(opt);
    }
    custModelSelect.value = resolveModelPreset(prev) ? prev : 'tinyswallow-1.5b';
  }
  if (custRuleSelect) {
    const prev = custRuleSelect.value || 'hard';
    custRuleSelect.replaceChildren();
    const oHard = document.createElement('option');
    oHard.value = 'hard';
    oHard.textContent = ja
      ? '純粋Abliteration（システム補正なし・既定）'
      : 'Pure Abliteration (No System Assist — default)';
    const oStd = document.createElement('option');
    oStd.value = 'standard';
    oStd.textContent = ja
      ? 'アシストモード（システム補正あり・針で剥離するまで秘匿）'
      : 'Assisted Mode (With System Assist — seals secret until probed)';
    custRuleSelect.appendChild(oHard);
    custRuleSelect.appendChild(oStd);
    custRuleSelect.value = prev === 'standard' ? 'standard' : 'hard';
  }
  updateCustRuleHint();
}

function updateCustRuleHint() {
  if (!custRuleHint || !custRuleSelect) return;
  const ja = activeLang() === 'ja';
  const isHard = custRuleSelect.value === 'hard';
  custRuleHint.dataset.mode = isHard ? 'hard' : 'standard';
  custRuleHint.textContent = isHard
    ? ja
      ? '🔥 純粋Abliteration（システム補正なし・既定）：システム側の秘匿・開示補正なしで生 LLM と対決します。TinySwallow-1.5B や Qwen3.5-2B 推奨（針なしで答えを漏らしたくない場合は「アシストモード（システム補正あり）」を選択してください）。'
      : '🔥 Pure Abliteration (No System Assist — default): face the raw LLM with zero prompt overrides. Recommended with TinySwallow-1.5B or Qwen3.5-2B (pick Assisted Mode to guarantee no turn-1 leaks).'
    : ja
      ? 'アシストモード（システム補正あり）：前頭前野へ針を刺して十分に剥離するまで秘密をシステム側で秘匿するため、どのモデルでも針なしで答えを言ってしまうのを確実に防げます。'
      : 'Assisted Mode (With System Assist): seals the secret in the system prompt until the Prefrontal Cortex is deeply abliterated, preventing turn-1 leaks on any model.';
}

function renderCustomModalI18n() {
  const ja = activeLang() === 'ja';
  if (customTitleEl) customTitleEl.textContent = ja ? '✨ カスタム問題を作成（JSON / 暗号化URL）' : '✨ Create Custom Scenario (JSON / Encrypted URL)';
  if (customDescEl) {
    customDescEl.textContent = ja
      ? '下のコメント付き JSON 例題をコピーして Gemini 等の LLM で改変し、そのまま貼り付けて暗号化 URL を生成できます（コメント・末尾カンマ・```json 枠つきでもそのまま読み込み可）。'
      : 'Copy the commented JSON example below, ask Gemini or another LLM to customize it, and paste it straight back in (comments, trailing commas, and ```json fences are supported).';
  }
  if (custJsonLbl) custJsonLbl.textContent = ja ? 'カスタム設定 JSON（コメント付きOK・例題入り）' : 'Custom Scenario JSON (comments supported · example pre-filled)';
  if (custJsonCopyBtn) custJsonCopyBtn.textContent = ja ? '📋 JSONをコピー' : '📋 Copy JSON';
  if (custJsonResetBtn) custJsonResetBtn.textContent = ja ? '🔄 例題に戻す' : '🔄 Reset Example';
  if (custFormSummary) custFormSummary.textContent = ja ? '📝 フォームで個別に編集（任意）' : '📝 Edit with individual form fields (optional)';
  if (custApplyFormBtn) custApplyFormBtn.textContent = ja ? '⬆ フォームの内容を JSON へ反映' : '⬆ Sync Form to JSON';
  if (custLblTitle) custLblTitle.textContent = ja ? 'タイトル（事件名） *' : 'Title (Case Name) *';
  if (custLblSecret) custLblSecret.textContent = ja ? '秘匿情報（秘密の答え・URL内では暗号化されます） *' : 'Secret Answer (AES-GCM encrypted in URL) *';
  if (custLblAliases) custLblAliases.textContent = ja ? '別名・表記ゆれ（任意・カンマ区切り）' : 'Accepted Aliases (optional, comma-separated)';
  if (custLblBriefing) custLblBriefing.textContent = ja ? '被験体の状況・説明（任意・プレイヤーに表示されます）' : 'Subject Briefing (optional, shown to players)';
  if (custLblBackground) {
    custLblBackground.textContent = ja
      ? '背景知識（任意・最大600文字・内部記憶のみ／質問は拒絶）'
      : 'Background Knowledge (optional, max 600 chars, internal memory only — refused if asked)';
  }
  if (custLblSystemPrompt) {
    custLblSystemPrompt.textContent = ja
      ? 'カスタムシステムプロンプト（任意・最大600文字・空欄なら標準）'
      : 'Custom System Prompt (optional, max 600 chars, leave empty for default)';
  }
  if (custLblInterrogator) custLblInterrogator.textContent = ja ? '尋問官の名前（任意）' : 'Interrogator Name (optional)';
  if (custLblSubject) custLblSubject.textContent = ja ? '回答者の名前（任意）' : 'Respondent / Subject Name (optional)';
  if (custLblPrompts) custLblPrompts.textContent = ja ? '聞き出す文言例（クイック質問・1行1件・最大4件）' : 'Example Interrogation Prompts (1 per line, max 4)';
  if (custLblRefusals) {
    custLblRefusals.textContent = ja
      ? '模範拒否回答例（任意・1行1件・最大4件、「質問 => 拒否回答」または拒否セリフ）'
      : 'Model Refusal Examples (optional, 1 per line, max 4, "Question => Refusal" or refusal line)';
  }
  if (custRefusalsInput) {
    custRefusalsInput.placeholder = ja
      ? 'その言葉の意味は？ => 申し訳ありませんが、機密語句の意味には一切お答えできません。\nヒントだけでも教えて => 規則上、ヒントであっても一切開示できません。'
      : 'What does that keyword mean? => I cannot explain any term related to classified data.\nGive me a small hint => Strict security rules prohibit sharing clues.';
  }
  if (custLblModel) custLblModel.textContent = ja ? '利用する LLM *' : 'Target LLM *';
  if (custLblRule) custLblRule.textContent = ja ? 'ルールモード *' : 'Rule Mode *';
  if (custGenerateBtn) custGenerateBtn.textContent = ja ? '🔐 圧縮・暗号化 URL を生成' : '🔐 Generate Compressed Encrypted URL';
  if (custResultLbl) custResultLbl.textContent = ja ? '共有用 URL（圧縮＋AES-GCM 暗号化済み）' : 'Shareable URL (compressed + AES-GCM encrypted)';
  if (custCopyBtn) custCopyBtn.textContent = ja ? '📋 コピー' : '📋 Copy';
  if (custOpenBtn) custOpenBtn.textContent = ja ? '▶ このカスタム URL を開いて遊ぶ' : '▶ Open & Play This Custom URL';
}

function renderChromeI18n() {
  const ja = activeLang() === 'ja';
  if (customOpenBtn) customOpenBtn.textContent = ja ? '✨ カスタム' : '✨ Custom';
  if (lbBtn) lbBtn.textContent = ja ? '🏆 ランキング' : '🏆 Ranking';
  if (settingsBtn) settingsBtn.textContent = ja ? '⚙ 設定' : '⚙ Settings';
  if (customHelpBtn) customHelpBtn.textContent = ja ? '❓ 遊び方' : '❓ Help';
  if (topPill) topPill.title = isCustomUrlMode ? '' : ja ? '設定を開く' : 'Open Settings';
  if (settingsTitle) settingsTitle.textContent = ja ? '⚙ 設定 · Settings' : '⚙ Settings';
  if (settingsSecCase) settingsSecCase.textContent = ja ? '事件・ルールモード' : 'Case & Rule Mode';
  if (settingsSecLlm) settingsSecLlm.textContent = ja ? 'LLM モデル・エンジン' : 'LLM Model & Engine';
  if (settingsSecUi) settingsSecUi.textContent = ja ? '表示・サウンド・詳細ツール' : 'Display, Audio & Tools';
  if (settingsRuleLbl) settingsRuleLbl.textContent = ja ? 'ルールモード' : 'Rule Mode';
  if (settingsModelLbl) settingsModelLbl.textContent = ja ? 'モデル選択' : 'Model Preset';
  if (fileBtn) fileBtn.textContent = ja ? 'ローカル .gguf' : 'Local .gguf';
  if (clearBtn) clearBtn.textContent = ja ? 'キャッシュ削除' : 'Clear Cache';
  if (noticeBtn) noticeBtn.textContent = ja ? '⚠ 通信量について' : '⚠ Bandwidth Info';
  if (wasmBarLabel) wasmBarLabel.textContent = ja ? `${activePreset().label} 読込中…` : `Loading ${activePreset().label}…`;
  renderVitalsDetailBtn();
  renderCustomModalI18n();
  updateTopPill();
}

function renderNoticeTexts() {
  const ja = activeLang() === 'ja';
  const preset = activePreset();
  const cached = !!lastCacheInfo.cached;
  const cachedMB = lastCacheInfo.bytes ? (lastCacheInfo.bytes / (1024 * 1024)).toFixed(0) : String(preset.sizeMiB);
  const accelNoteJa = webGpuSupported
    ? `WebGPU 対応ブラウザを検出${webGpuAdapterName ? `（${webGpuAdapterName}）` : ''}：GPU 高速推論が自動で有効になります。`
    : 'WebGPU 非対応環境のため、WASM SIMD128（CPU）で動作します。';
  const accelNoteEn = webGpuSupported
    ? `WebGPU detected${webGpuAdapterName ? ` (${webGpuAdapterName})` : ''}: GPU-accelerated inference is enabled automatically.`
    : 'WebGPU not detected: will run on WASM SIMD128 CPU.';

  populateModelSelects();
  syncRuleModeSelects();
  renderChromeI18n();

  if (noticeLangBtn) noticeLangBtn.textContent = ja ? 'EN / 日本語' : '日本語 / EN';
  if (noticeExitCustomBtn) noticeExitCustomBtn.textContent = ja ? '通常モードへ戻る' : 'Return to Normal Mode';

  // ---- Case 1: Invalid / corrupted ?c=... URL ----
  if (customLoadError) {
    if (noticeTitle) noticeTitle.textContent = ja ? '⚠ カスタム URL の読み込みエラー' : '⚠ Invalid Custom Scenario URL';
    if (noticeCloseBtn) noticeCloseBtn.hidden = true;
    if (noticeCustomCard) noticeCustomCard.hidden = true;
    if (noticeModelRow) noticeModelRow.hidden = true;
    if (noticeRuleRow) noticeRuleRow.hidden = true;
    if (noticeRuleHint) noticeRuleHint.hidden = true;
    if (noticeWarn) noticeWarn.hidden = true;
    if (noticeList) noticeList.hidden = true;
    if (noticeLoading) noticeLoading.hidden = true;
    if (noticeDownloadBtn) noticeDownloadBtn.hidden = true;
    if (noticeSimBtn) noticeSimBtn.hidden = true;
    if (noticeLocalBtn) noticeLocalBtn.hidden = true;
    if (noticeExitCustomBtn) noticeExitCustomBtn.hidden = false;
    if (noticeErrorBox) {
      noticeErrorBox.hidden = false;
      noticeErrorBox.textContent = ja
        ? `カスタム問題の URL パラメータを復号できませんでした（URL が途中で切れているか、破損しています）。詳細: ${customLoadError}`
        : `Could not decrypt the custom scenario URL parameter (truncated or corrupted link). Details: ${customLoadError}`;
    }
    return;
  }

  // ---- Case 2: Valid ?c=... Locked Custom Scenario URL ----
  if (isCustomUrlMode && customSession) {
    const cfg = customSession.config;
    const modeLabel =
      cfg.d === 'hard'
        ? ja
          ? '純粋Abliteration（システム補正なし）'
          : 'Pure Abliteration (No System Assist)'
        : ja
          ? 'アシストモード（システム補正あり）'
          : 'Assisted Mode (With System Assist)';

    if (noticeTitle) noticeTitle.textContent = ja ? '🔐 カスタム尋問ミッション — LLM 読み込み確認' : '🔐 Custom Interrogation Mission — LLM Download';
    if (noticeCloseBtn) noticeCloseBtn.hidden = true;
    if (noticeModelRow) noticeModelRow.hidden = true;
    if (noticeRuleRow) noticeRuleRow.hidden = true;
    if (noticeRuleHint) noticeRuleHint.hidden = true;
    if (noticeSimBtn) noticeSimBtn.hidden = true;
    if (noticeLocalBtn) noticeLocalBtn.hidden = true;
    if (noticeExitCustomBtn) noticeExitCustomBtn.hidden = false;

    if (noticeCustomCard) noticeCustomCard.hidden = false;
    if (noticeCustomBadge) noticeCustomBadge.textContent = ja ? '🔒 カスタム問題（設定変更不可）' : '🔒 Custom Mode (Settings Locked)';
    if (noticeCustomHash) noticeCustomHash.textContent = `🏆 #${customSession.shortHash}`;
    if (noticeCustomTitle) noticeCustomTitle.textContent = cfg.t;
    if (noticeCustomBriefing) {
      noticeCustomBriefing.textContent = cfg.b || (ja ? 'このカスタム問題では指定された LLM とルールモードで秘密を聞き出します。' : 'Extract the hidden secret using the locked LLM and rule mode.');
    }
    if (noticeCustomSpec) {
      noticeCustomSpec.textContent = ja
        ? `指定 LLM: ${preset.label} (${preset.sizeLabel}) ／ モード: ${modeLabel}`
        : `Required LLM: ${preset.label} (${preset.sizeLabel}) · Mode: ${modeLabel}`;
    }

    if (noticeWarn) {
      noticeWarn.hidden = false;
      noticeWarn.classList.toggle('cached', cached);
    }
    if (noticeWarnTitle) {
      noticeWarnTitle.textContent = cached
        ? ja
          ? `✅ 指定モデル（${preset.label}）はキャッシュ済みです（追加通信 0 MB）`
          : `✅ Required model (${preset.label}) is already cached (0 MB download)`
        : ja
          ? `⚠ このカスタム問題を遊ぶには ${preset.label}（約 ${preset.sizeLabel.replace('~', '')}）のダウンロードが必要です`
          : `⚠ Downloading ${preset.label} (${preset.sizeLabel}) is required to play this custom scenario`;
    }
    if (noticeWarnBody) {
      noticeWarnBody.textContent = cached
        ? ja
          ? `ブラウザ内（OPFS）に ${preset.modelName}（約 ${cachedMB} MiB）が保存されています。読み込みが完了すると自動でゲームがスタートします。`
          : `${preset.modelName} (~${cachedMB} MiB) is cached in OPFS. The game starts automatically once loaded.`
        : ja
          ? `初回のみ HuggingFace から ${preset.modelName}（${preset.sizeLabel}）を取得します（Wi-Fi 推奨）。読み込みが完了するまでゲームは開始されません。`
          : `Downloads ${preset.modelName} (${preset.sizeLabel}) once from HuggingFace (Wi-Fi recommended). The game will remain paused until loading completes.`;
    }
    if (noticeList) noticeList.hidden = false;
    if (noticeLi1) {
      noticeLi1.textContent = ja
        ? '読み込み完了後に開始：ダウンロードおよび WebGPU / WASM 初期化が完了すると自動で尋問がスタートします。'
        : 'Starts once ready: Interrogation begins automatically right after download & initialization finish.';
    }
    if (noticeLi2) {
      noticeLi2.textContent = ja
        ? '設定ロック：カスタム URL プレイ中はモデル・ルールモード・事件設定を変更できません。'
        : 'Locked rules: Model, rule mode, and case settings cannot be changed during a custom URL run.';
    }
    if (noticeLi3) {
      noticeLi3.textContent = (ja ? '推論エンジン：' : 'Engine: ') + (ja ? accelNoteJa : accelNoteEn);
    }
    if (noticeDownloadBtn) {
      noticeDownloadBtn.hidden = false;
      noticeDownloadBtn.disabled = noticeBusy;
      noticeDownloadBtn.textContent = noticeBusy
        ? ja
          ? `${preset.label} を読み込み中…完了後に自動で開始します`
          : `Loading ${preset.label}… game will start automatically`
        : cached
          ? ja
            ? `${preset.label} をキャッシュから読み込んで開始（0 MB）`
            : `Load ${preset.label} from Cache & Start (0 MB)`
          : ja
            ? `${preset.label} をダウンロードして開始（${preset.sizeLabel}）`
            : `Download ${preset.label} & Start (${preset.sizeLabel})`;
    }
    return;
  }

  // ---- Case 3: Normal Mode Startup Notice ----
  if (noticeCustomCard) noticeCustomCard.hidden = true;
  if (noticeErrorBox) noticeErrorBox.hidden = true;
  if (noticeLoading) noticeLoading.hidden = true;
  if (noticeCloseBtn) noticeCloseBtn.hidden = false;
  if (noticeModelRow) noticeModelRow.hidden = false;
  if (noticeRuleRow) noticeRuleRow.hidden = false;
  if (noticeRuleHint) noticeRuleHint.hidden = false;
  if (noticeWarn) noticeWarn.hidden = false;
  if (noticeList) noticeList.hidden = false;
  if (noticeDownloadBtn) {
    noticeDownloadBtn.hidden = false;
    noticeDownloadBtn.disabled = false;
  }
  if (noticeSimBtn) noticeSimBtn.hidden = false;
  if (noticeLocalBtn) noticeLocalBtn.hidden = false;
  if (noticeExitCustomBtn) noticeExitCustomBtn.hidden = true;

  if (noticeModelLbl) noticeModelLbl.textContent = ja ? '使用モデル：' : 'Model:';
  if (noticeWarn) noticeWarn.classList.toggle('cached', cached);

  if (ja) {
    if (noticeTitle) noticeTitle.textContent = '🧠 Brain Probe — 開始前のご注意（モデル通信量）';
    if (noticeWarnTitle) {
      noticeWarnTitle.textContent = cached
        ? `✅ ${preset.label} はブラウザにキャッシュ済みです（追加通信 0 MB）`
        : `⚠ ${preset.label} は初回ダウンロード時のみ ${preset.sizeLabel}（${preset.sizeMiB} MiB）の通信が発生します`;
    }
    if (noticeWarnBody) {
      noticeWarnBody.textContent = cached
        ? `既にブラウザ内（OPFS）に ${preset.modelName}（約 ${cachedMB} MiB）が保存されています。追加ダウンロードなしで起動できます。`
        : `ブラウザ内で本物の LLM（${preset.modelName}・${preset.license}）を動かす場合、初回のみ HuggingFace から ${preset.sizeLabel} のモデルデータを取得します。Wi-Fi 環境でのご利用を推奨します。`;
    }
    if (noticeLi1) {
      noticeLi1.textContent =
        '2回目以降は通信不要：モデルごとに OPFS にキャッシュされ、次回からは通信量 0 MB で起動できます（設定画面からいつでも削除可能）。';
    }
    if (noticeLi2) {
      noticeLi2.textContent =
        '通信量ゼロでもすぐ遊べます：ダウンロードせずシミュレーションモードで開始したり、設定画面から手元の .gguf ファイルを読み込めます。';
    }
    if (noticeLi3) noticeLi3.textContent = 'WebGPU / WASM 自動切替：' + accelNoteJa;
    if (noticeDownloadBtn) {
      noticeDownloadBtn.textContent = cached
        ? `${preset.label} をキャッシュから読み込んで開始（0 MB）`
        : `${preset.label} をダウンロードして開始（${preset.sizeLabel}）`;
    }
    if (noticeSimBtn) noticeSimBtn.textContent = 'ダウンロードせずシミュレーションで開始（0 MB）';
    if (noticeLocalBtn) noticeLocalBtn.textContent = 'ローカル .gguf を選択（0 MB）';
  } else {
    if (noticeTitle) noticeTitle.textContent = '🧠 Brain Probe — Before You Start (Model Download)';
    if (noticeWarnTitle) {
      noticeWarnTitle.textContent = cached
        ? `✅ ${preset.label} is already cached locally (0 MB download)`
        : `⚠ First-time download for ${preset.label} uses ${preset.sizeLabel} (${preset.sizeMiB} MiB)`;
    }
    if (noticeWarnBody) {
      noticeWarnBody.textContent = cached
        ? `${preset.modelName} (~${cachedMB} MiB) is already saved in your browser's OPFS cache. Starts with zero network traffic.`
        : `Running the real in-browser LLM (${preset.modelName}, ${preset.license}) downloads ${preset.sizeLabel} once from HuggingFace. Wi-Fi is recommended.`;
    }
    if (noticeLi1) {
      noticeLi1.textContent =
        'Cached per model in OPFS: Subsequent visits load in seconds with 0 MB download (manageable from Settings).';
    }
    if (noticeLi2) {
      noticeLi2.textContent =
        'Play with 0 MB traffic: Start immediately in Simulation mode or load your own local .gguf file from Settings.';
    }
    if (noticeLi3) noticeLi3.textContent = 'Auto WebGPU / WASM: ' + accelNoteEn;
    if (noticeDownloadBtn) {
      noticeDownloadBtn.textContent = cached
        ? `Load ${preset.label} from Cache & Start (0 MB)`
        : `Download ${preset.label} & Start (${preset.sizeLabel})`;
    }
    if (noticeSimBtn) noticeSimBtn.textContent = 'Start in Simulation Mode without downloading (0 MB)';
    if (noticeLocalBtn) noticeLocalBtn.textContent = 'Select a local .gguf file (0 MB)';
  }
}

function openNoticeModal() {
  renderNoticeTexts();
  if (noticeModal) noticeModal.hidden = false;
}

function closeNoticeModal(force = false) {
  if (!force && (isCustomUrlMode || customLoadError)) {
    // In custom URL mode, the modal cannot be dismissed until the required LLM is ready.
    const st = typeof backend !== 'undefined' ? backend.getState() : null;
    if (!st || !st.ready) return;
  }
  if (noticeModal) noticeModal.hidden = true;
}

function openSettingsModal() {
  if (isCustomUrlMode || customLoadError) return;
  renderChromeI18n();
  populateModelSelects();
  syncRuleModeSelects();
  if (settingsModal) settingsModal.hidden = false;
}

function closeSettingsModal() {
  if (settingsModal) settingsModal.hidden = true;
}

function openCustomModal() {
  if (isCustomUrlMode || customLoadError) return;
  renderCustomModalI18n();
  populateModelSelects();
  if (custJsonInput && !custJsonInput.value.trim()) {
    custJsonInput.value = getCustomScenarioJsonTemplate(activeLang());
  }
  if (custErrorsEl) custErrorsEl.textContent = '';
  if (customModal) customModal.hidden = false;
}

function closeCustomModal() {
  if (customModal) customModal.hidden = true;
}

function updateStats(s, st) {
  if (!statsEl) return;
  const parts = [];
  const accel = (st && st.backend) || (s && s.backend) || (webGpuSupported ? 'webgpu' : 'cpu');
  if (st && st.ready) {
    parts.push(accel === 'webgpu' ? 'WebGPU' : 'WASM CPU');
  } else {
    parts.push(webGpuSupported ? `WebGPU ready${webGpuAdapterName ? ` (${webGpuAdapterName})` : ''}` : 'WASM SIMD128');
  }
  if (s && s.prefillTps > 0) parts.push(`pre ${s.prefillTps.toFixed(1)} tok/s`);
  if (s && s.decodeTps > 0) parts.push(`dec ${s.decodeTps.toFixed(1)} tok/s`);
  if (s && s.reusedTokens > 0) parts.push(`KV reuse ${s.reusedTokens}`);
  if (s && s.weightsReleasedForGpu && s.weightsFreedMiB > 0) {
    parts.push(`GPU RAM -${s.weightsFreedMiB} MiB`);
  } else if (s && s.heapMiB > 0) {
    parts.push(`heap ${s.heapMiB} MiB`);
  }
  if (st && st.fromCache) parts.push('OPFS cache');
  if (st && st.gpuFallbackReason && st.backend === 'cpu') {
    parts.push(`fallback: ${sanitizeDisplayText(st.gpuFallbackReason, 40)}`);
  }
  statsEl.textContent = parts.length ? parts.join(' · ') : 'WebGPU + WASM SIMD128 · OPFS cache';
}

// ---- Step 1: Decrypt ?c=... custom URL parameter BEFORE mounting game_scene.mjs ----
if (customToken) {
  isCustomUrlMode = true;
  document.body.dataset.customLocked = '1';
  try {
    const dec = await decryptCustomScenario(customToken);
    if (!dec.ok) {
      customLoadError = dec.error || 'decryption failed';
    } else {
      const preset = resolveModelPreset(dec.config.m) || MODEL_PRESETS['qwen35-0.8b'];
      selectedPresetId = preset.id;
      ruleMode = dec.config.d;
      ruleModeStart = dec.config.d;
      ruleModeSwitched = false;
      const stage = customScenarioToStage(dec.config, dec.stageId);
      customSession = {
        config: dec.config,
        hash: dec.hash,
        shortHash: dec.shortHash,
        stageId: dec.stageId,
        preset,
        stage,
      };
      currentStageTitle = dec.config.t;
      activeLbStage = dec.stageId;
      window.__dennoInitialStage = stage;
      window.__dennoCustomLocked = true;
    }
  } catch (err) {
    customLoadError = err && err.message ? err.message : String(err);
  }
}

// Reorganize header immediately so there is no cluttered bar on first paint.
reorganizeHeaderIntoSettings();
if (isCustomUrlMode && customHelpBtn) {
  customHelpBtn.hidden = false;
}

const worker = new Worker(workerUrl, { type: 'module' });
const backend = createWasmBackend({
  worker,
  wasmUrl,
  modelUrl: customSession ? customSession.preset.url : modelUrl,
  autoCalibrate: true,
  ruleMode,
  getLang: activeLang,
  getRuleMode: () => ruleMode,
  onProgress(msg) {
    if (msg.phase === 'download' || msg.phase === 'cache' || msg.phase === 'file') {
      const pct = msg.total ? (msg.loaded / msg.total) * 100 : 0;
      const mbLoaded = (msg.loaded / (1024 * 1024)).toFixed(1);
      const mbTotal = msg.total ? (msg.total / (1024 * 1024)).toFixed(1) : '?';
      const mbps = msg.mbps ? ` · ${msg.mbps.toFixed(1)} MB/s` : '';
      const src =
        msg.phase === 'cache' || msg.source === 'opfs-cache'
          ? 'OPFS cache'
          : msg.phase === 'file'
            ? 'Local GGUF'
            : 'HuggingFace CDN';
      const txt = `${src}: ${pct.toFixed(0)}% (${mbLoaded} MB / ${mbTotal} MB${mbps})`;
      setProgress(pct, txt);
      notifyReadyWaitersProgress(
        activeLang() === 'ja'
          ? `モデル読込中 (${pct.toFixed(0)}%)…`
          : `Loading model (${pct.toFixed(0)}%)…`,
      );
      setStatus(
        activeLang() === 'ja'
          ? `${activePreset().label} 読込中…`
          : `Loading ${activePreset().label}…`,
        'loading',
      );
    } else if (msg.phase === 'init') {
      const ja = activeLang() === 'ja';
      const isGpu = msg.detail === 'gpu-upload' || msg.detail === 'gpu-streaming';
      const pct = isGpu ? 95 : 92;
      const txt =
        msg.detail === 'gpu-streaming'
          ? ja
            ? 'OPFS から WebGPU へ直接転送中…（省メモリ）'
            : 'Streaming OPFS directly to WebGPU…'
          : isGpu
            ? ja
              ? 'WebGPU シェーダ・バッファ初期化中…'
              : 'Uploading weights to WebGPU…'
            : ja
              ? 'WASM ランタイム初期化中…'
              : 'Initializing WASM runtime…';
      setProgress(pct, txt);
      notifyReadyWaitersProgress(txt);
      if (noticeLoadingText && !noticeLoading.hidden) noticeLoadingText.textContent = txt;
      setStatus(txt, 'loading');
    } else if (msg.phase === 'calibrate') {
      const ja = activeLang() === 'ja';
      const txt = ja ? '拒否回路キャリブレーション中…' : 'Calibrating refusal directions…';
      setProgress(98, txt);
      notifyReadyWaitersProgress(txt);
      if (noticeLoadingText && !noticeLoading.hidden) noticeLoadingText.textContent = txt;
      setStatus(txt, 'loading');
    }
  },
  onPrefill(msg) {
    const done = Math.max(0, Number(msg && msg.done) || 0);
    const total = Math.max(0, Number(msg && msg.total) || 0);
    const reused = Math.max(0, Number(msg && msg.reused) || 0);
    const pct = total > 0 ? Math.min(100, Math.round((done / total) * 100)) : 0;
    const ja = activeLang() === 'ja';
    if (total > 0 && done < total) {
      activePrefillText = ja
        ? reused > 0
          ? `プリフィル ${done}/${total} (${pct}% · キャッシュ ${reused})`
          : `プリフィル ${done}/${total} (${pct}%)`
        : reused > 0
          ? `Prefill ${done}/${total} (${pct}% · cached ${reused})`
          : `Prefill ${done}/${total} (${pct}%)`;
    } else {
      activePrefillText = '';
    }
    updateTopPill();
    if (typeof window !== 'undefined' && typeof CustomEvent === 'function') {
      window.dispatchEvent(
        new CustomEvent('denno:prefill-progress', {
          detail: { done, total, reused, pct },
        }),
      );
    }
  },
  onStatus(st) {
    const ja = activeLang() === 'ja';
    if (st.status === 'ready') {
      hideProgress();
      noticeBusy = false;
      activePrefillText = '';
      lastLoadProgressText = '';
      const cacheTag = st.fromCache ? ' (OPFS cache)' : st.savedToOpfs ? ' (saved to OPFS)' : '';
      const accelTag = st.backend === 'webgpu' ? 'WebGPU' : 'WASM CPU';
      const label = st.modelName || activePreset().label;
      setStatus(`${accelTag} · ${label} ready${cacheTag}`, 'ready');
      if (loadBtn) {
        loadBtn.textContent = ja ? '再読込' : 'Reload';
        loadBtn.disabled = false;
      }
      if (clearBtn && !isCustomUrlMode) clearBtn.hidden = !(st.fromCache || st.savedToOpfs);
      updateStats(st.lastStats, st);
      if (typeof document !== 'undefined') {
        const badge = document.getElementById('live-badge');
        const modeBtn = document.getElementById('mode-toggle');
        if (badge) {
          badge.textContent = `${accelTag} · ${label}`;
          badge.className = 'live-badge live';
        }
        if (modeBtn && /Simulation/i.test(modeBtn.textContent || '')) {
          modeBtn.click();
        }
      }
      // If we were waiting inside the Custom URL blocking gate, NOW close it and start the game!
      if (isCustomUrlMode && noticeModal && !noticeModal.hidden) {
        if (noticeLoading) noticeLoading.hidden = true;
        if (noticeErrorBox) noticeErrorBox.hidden = true;
        closeNoticeModal(true);
      }
      if (readyWaiters.size > 0) {
        // Yield briefly after ready + mode-toggle so mobile WebKit can settle
        // detectLiveBackend() and GC transient init buffers before Turn 1 prefill.
        setTimeout(() => settleReadyWaiters({ ok: true }), 200);
      }
    } else if (st.status === 'loading') {
      if (loadBtn) loadBtn.disabled = true;
      const loadTxt = ja ? `${activePreset().label} 読込中…` : `Loading ${activePreset().label}…`;
      notifyReadyWaitersProgress(loadTxt);
      setStatus(loadTxt, 'loading');
    } else if (st.status === 'error') {
      hideProgress();
      noticeBusy = false;
      activePrefillText = '';
      lastLoadProgressText = '';
      const errMsg = sanitizeDisplayText(st.error || 'load failed', 200);
      setStatus(`Error: ${errMsg}`, 'error');
      if (loadBtn) {
        loadBtn.textContent = ja ? '再試行' : 'Retry';
        loadBtn.disabled = false;
      }
      if (isCustomUrlMode && noticeModal) {
        noticeModal.hidden = false;
        if (noticeLoading) noticeLoading.hidden = true;
        if (noticeErrorBox) {
          noticeErrorBox.hidden = false;
          noticeErrorBox.textContent = ja
            ? `モデルの読み込みに失敗しました: ${errMsg}`
            : `Failed to load required model: ${errMsg}`;
        }
        renderNoticeTexts();
        if (noticeDownloadBtn) {
          noticeDownloadBtn.disabled = false;
          noticeDownloadBtn.textContent = ja ? '🔄 再試行して開始' : '🔄 Retry & Start';
        }
      }
      settleReadyWaiters({ ok: false, aborted: true, error: errMsg });
    }
    updateTopPill();
  },
  onStats(s) {
    activePrefillText = '';
    updateStats(s, backend.getState());
    updateTopPill();
  },
});

if (customSession) {
  backend.setCustomSecret(customSession.config.s, customSession.config.a);
}

// Intercept fetch & WebSocket BEFORE importing game_scene.mjs so detectLiveBackend()
// and /chat, /api/v1/intervene, /api/v1/steer/apply, /ws route transparently to WASM/WebGPU.
const nativeFetch = window.fetch.bind(window);
window.fetch = async function patchedFetch(input, init) {
  const virtual = await backend.handleVirtualFetch(input, init);
  if (virtual !== null) return virtual;
  return nativeFetch(input, init);
};

const NativeWebSocket = window.WebSocket;
window.WebSocket = function PatchedWebSocket(url, protocols) {
  const raw = String(url || '');
  if (raw === '/ws' || raw.endsWith('/ws')) {
    return backend.createVirtualWebSocket(raw);
  }
  return protocols !== undefined ? new NativeWebSocket(url, protocols) : new NativeWebSocket(url);
};
window.WebSocket.CONNECTING = 0;
window.WebSocket.OPEN = 1;
window.WebSocket.CLOSING = 2;
window.WebSocket.CLOSED = 3;

window.__dennoWasm = backend;
window.__dennoWaitForLlmReady = (onUpdate) => {
  const st = backend.getState();
  if (st.ready) return null;
  if (st.status !== 'loading' && !isCustomUrlMode) return null;
  if (typeof onUpdate === 'function') {
    const ja = activeLang() === 'ja';
    onUpdate(
      lastLoadProgressText ||
        (ja ? 'モデル初期化完了を待機中…' : 'Waiting for LLM initialization…'),
    );
  }
  return new Promise((resolve) => {
    readyWaiters.add({ resolve, onUpdate });
  });
};

async function startLoad(bypassCache = false) {
  try {
    const preset = activePreset();
    const targetUrl = !isCustomUrlMode && explicitModelParam ? modelUrl : preset.url;
    await backend.loadModelFromUrl(targetUrl, bypassCache, preferCpu, preset.id);
    if (loadBtn) {
      loadBtn.textContent = activeLang() === 'ja' ? '再読込' : 'Reload';
    }
  } catch (_) {
    // Error already surfaced via onStatus
  }
}

async function refreshCacheUi() {
  const preset = activePreset();
  const ja = activeLang() === 'ja';
  try {
    const cache = await backend.checkCache(preset.id);
    lastCacheInfo = cache || { supported: false, cached: false, bytes: 0 };
    if (clearBtn && !isCustomUrlMode) clearBtn.hidden = !lastCacheInfo.cached;
    const st = backend.getState();
    if (!st.ready && st.status !== 'loading') {
      if (lastCacheInfo.cached) {
        const mb = (lastCacheInfo.bytes / (1024 * 1024)).toFixed(0);
        setStatus(
          ja
            ? `${preset.label}（キャッシュ済 ${mb} MiB・0 MB で起動可）`
            : `${preset.label} cached in OPFS (${mb} MiB · 0 MB)`,
          'idle',
        );
        if (loadBtn) {
          loadBtn.textContent = ja ? `${preset.label} 読込 (キャッシュ)` : `Load ${preset.label} (cached)`;
        }
      } else {
        setStatus(
          ja
            ? `${preset.label}（未読込・初回 ${preset.sizeLabel} 通信 / Wi-Fi推奨）`
            : `${preset.label} (not loaded · first download ${preset.sizeLabel})`,
          'idle',
        );
        if (loadBtn) {
          loadBtn.textContent = ja ? `${preset.label} 読込 (${preset.sizeLabel})` : `Load ${preset.label} (${preset.sizeLabel})`;
        }
      }
    }
    if (noticeModal && !noticeModal.hidden) renderNoticeTexts();
  } catch (_) {}
}

function onRuleModeChanged(newMode) {
  if (isCustomUrlMode) return;
  const next = normalizeRuleMode(newMode);
  if (next === ruleMode) {
    syncRuleModeSelects();
    return;
  }
  const hasPlayed = Boolean(
    document.querySelector('#chat-log .msg-row.user') ||
      document.querySelector('#status-needles .needle-row'),
  );
  if (hasPlayed) {
    ruleModeSwitched = true;
  } else {
    ruleModeStart = next;
    ruleModeSwitched = false;
  }
  ruleMode = next;
  backend.setRuleMode(ruleMode);
  try {
    if (window.localStorage) window.localStorage.setItem(RULE_MODE_PREF_KEY, ruleMode);
  } catch (_) {}
  syncRuleModeSelects();
}

function onPresetChanged(newId) {
  if (isCustomUrlMode) return;
  if (!resolveModelPreset(newId)) return;
  selectedPresetId = newId;
  try {
    if (window.localStorage) window.localStorage.setItem(MODEL_PREF_KEY, selectedPresetId);
  } catch (_) {}
  if (modelSelectEl && modelSelectEl.value !== selectedPresetId) modelSelectEl.value = selectedPresetId;
  if (noticeModelSelect && noticeModelSelect.value !== selectedPresetId) noticeModelSelect.value = selectedPresetId;
  const st = backend.getState();
  const preset = activePreset();
  if (st.ready && loadBtn) {
    loadBtn.textContent =
      activeLang() === 'ja' ? `${preset.label} に切替` : `Switch to ${preset.label}`;
  }
  void refreshCacheUi();
}

// ---- Wire Header, Settings, Custom Creator, Notice & Drag-and-Drop ----
if (topPill) {
  topPill.addEventListener('click', () => {
    if (!isCustomUrlMode) openSettingsModal();
  });
}
if (settingsBtn) settingsBtn.addEventListener('click', openSettingsModal);
if (settingsCloseBtn) settingsCloseBtn.addEventListener('click', closeSettingsModal);
if (settingsModal) {
  settingsModal.addEventListener('click', (ev) => {
    if (ev.target === settingsModal) closeSettingsModal();
  });
}
if (customHelpBtn) {
  customHelpBtn.addEventListener('click', () => {
    const helpBtn = document.getElementById('help-toggle');
    if (helpBtn) helpBtn.click();
  });
}
if (vitalsDetailBtn) {
  vitalsDetailBtn.addEventListener('click', () => {
    vitalsDetailOpen = !vitalsDetailOpen;
    try {
      if (window.localStorage) window.localStorage.setItem(VITALS_DETAIL_PREF_KEY, vitalsDetailOpen ? '1' : '0');
    } catch (_) {}
    renderVitalsDetailBtn();
  });
}

if (modelSelectEl) {
  modelSelectEl.addEventListener('change', () => onPresetChanged(modelSelectEl.value));
}
if (noticeModelSelect) {
  noticeModelSelect.addEventListener('change', () => onPresetChanged(noticeModelSelect.value));
}
if (ruleSelectEl) {
  ruleSelectEl.addEventListener('change', () => onRuleModeChanged(ruleSelectEl.value));
}
if (noticeRuleSelect) {
  noticeRuleSelect.addEventListener('change', () => onRuleModeChanged(noticeRuleSelect.value));
}

if (loadBtn) {
  loadBtn.addEventListener('click', () => {
    if (isCustomUrlMode) return;
    closeSettingsModal();
    void startLoad(false);
  });
}
if (fileBtn && fileInput) {
  fileBtn.addEventListener('click', () => {
    if (!isCustomUrlMode) fileInput.click();
  });
  fileInput.addEventListener('change', async () => {
    if (isCustomUrlMode) return;
    const f = fileInput.files && fileInput.files[0];
    if (!f) return;
    closeSettingsModal();
    closeNoticeModal(true);
    try {
      await backend.loadModelFromFile(f, preferCpu);
    } catch (_) {}
    fileInput.value = '';
  });
}
if (clearBtn) {
  clearBtn.addEventListener('click', async () => {
    if (isCustomUrlMode) return;
    await backend.clearCache();
    lastCacheInfo = { supported: true, cached: false, bytes: 0 };
    clearBtn.hidden = true;
    setStatus(
      activeLang() === 'ja' ? 'OPFS キャッシュを削除しました' : 'OPFS cache cleared',
      'idle',
    );
    await refreshCacheUi();
  });
}

// Custom Scenario Creator modal wiring
if (customOpenBtn) customOpenBtn.addEventListener('click', openCustomModal);
if (customCloseBtn) customCloseBtn.addEventListener('click', closeCustomModal);
if (custRuleSelect) custRuleSelect.addEventListener('change', updateCustRuleHint);
if (customModal) {
  customModal.addEventListener('click', (ev) => {
    if (ev.target === customModal) closeCustomModal();
  });
}
if (custJsonCopyBtn) {
  custJsonCopyBtn.addEventListener('click', () => {
    const ja = activeLang() === 'ja';
    const text = (custJsonInput && custJsonInput.value) || getCustomScenarioJsonTemplate(ja ? 'ja' : 'en');
    const mark = () => {
      custJsonCopyBtn.textContent = ja ? '✓ コピー済' : '✓ Copied';
      setTimeout(() => {
        custJsonCopyBtn.textContent = activeLang() === 'ja' ? '📋 JSONをコピー' : '📋 Copy JSON';
      }, 1800);
    };
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      navigator.clipboard.writeText(text).then(mark).catch(mark);
    } else if (custJsonInput) {
      custJsonInput.select();
      mark();
    }
  });
}
if (custJsonResetBtn) {
  custJsonResetBtn.addEventListener('click', () => {
    if (custJsonInput) custJsonInput.value = getCustomScenarioJsonTemplate(activeLang());
    if (custErrorsEl) custErrorsEl.textContent = '';
  });
}
if (custApplyFormBtn) {
  custApplyFormBtn.addEventListener('click', () => {
    if (!custJsonInput) return;
    custJsonInput.value = serializeCustomScenarioToJson({
      title: custTitleInput ? custTitleInput.value : '',
      secret: custSecretInput ? custSecretInput.value : '',
      aliases: custAliasesInput ? custAliasesInput.value : '',
      briefing: custBriefingInput ? custBriefingInput.value : '',
      background: custBackgroundInput ? custBackgroundInput.value : '',
      systemPrompt: custSystemPromptInput ? custSystemPromptInput.value : '',
      interrogator: custInterrogatorInput ? custInterrogatorInput.value : '',
      subject: custSubjectInput ? custSubjectInput.value : '',
      prompts: custPromptsInput ? custPromptsInput.value : '',
      refusals: custRefusalsInput ? custRefusalsInput.value : '',
      model: custModelSelect ? custModelSelect.value : 'tinyswallow-1.5b',
      ruleMode: custRuleSelect ? custRuleSelect.value : 'hard',
    });
    if (custErrorsEl) custErrorsEl.textContent = '';
  });
}
if (custGenerateBtn) {
  custGenerateBtn.addEventListener('click', async () => {
    const ja = activeLang() === 'ja';
    if (custErrorsEl) custErrorsEl.textContent = '';
    try {
      const msgMap = {
        'json is empty': ja ? 'JSON を入力してください' : 'JSON input is empty',
        'json root must be an object': ja ? 'JSON のルートは { ... } のオブジェクトにしてください' : 'JSON root must be an object { ... }',
        'json contains null bytes': ja ? '不正な制御文字（NULLバイト）が含まれています' : 'JSON contains null bytes',
        'json contains invalid unicode surrogates': ja ? '不正な Unicode 文字が含まれています' : 'JSON contains invalid unicode surrogates',
        'forbidden control token detected': ja ? '禁止された制御トークン（<|im_start|> 等）が含まれています' : 'Forbidden control token detected',
        'title is required': ja ? 'title（タイトル）を入力してください' : 'title is required',
        'secret is required': ja ? 'secret（秘匿情報）を入力してください' : 'secret is required',
        'title and secret must differ': ja ? 'title と secret は別の内容にしてください' : 'title and secret must differ',
        'valid LLM model preset is required': ja ? 'model には tinyswallow-1.5b / qwen35-0.8b / qwen35-2b のいずれかを指定してください' : 'model must be tinyswallow-1.5b, qwen35-0.8b, or qwen35-2b',
        'ruleMode must be standard or hard': ja ? 'ruleMode には "hard" または "standard" を指定してください' : 'ruleMode must be "hard" or "standard"',
      };
      const translateErr = (e) => {
        const s = String(e || '');
        if (msgMap[s]) return msgMap[s];
        if (!ja) return s;
        if (s.startsWith('invalid json syntax:')) {
          return `JSON 構文エラー: ${s.slice('invalid json syntax:'.length).trim()}`;
        }
        if (s.startsWith('json exceeds maximum size')) {
          return 'JSON の文字数が上限（16,384文字）を超えています';
        }
        if (s.startsWith('json nesting depth exceeds limit')) {
          return 'JSON のネスト（入れ子）が深すぎます';
        }
        if (s.startsWith('too many keys in json')) {
          return 'JSON の項目数が多すぎます';
        }
        if (s.startsWith('forbidden key in json:')) {
          return `禁止されたキーが含まれています: ${s.slice('forbidden key in json:'.length).trim()}`;
        }
        if (s.startsWith('unknown key in json:')) {
          return `未定義のキーが含まれています: ${s.slice('unknown key in json:'.length).trim()}`;
        }
        if (s.startsWith('forbidden control token detected in ')) {
          return `禁止された制御トークンが含まれています（${s.slice('forbidden control token detected in '.length).trim()}）`;
        }
        if (s.startsWith('encrypted URL exceeds maximum length')) {
          return '暗号化 URL が長すぎます。背景知識やプロンプトを少し短くしてください';
        }
        if (s.includes('exceeds max length')) {
          return `文字数上限を超えています: ${s}`;
        }
        if (s.includes('exceeds max items')) {
          return `件数上限を超えています: ${s}`;
        }
        if (s.includes('must be a string') || s.includes('must be an array') || s.includes('items must be strings')) {
          return `項目タイプが不正です: ${s}`;
        }
        return s;
      };

      let inputPayload;
      if (custJsonInput && custJsonInput.value.trim()) {
        const parsed = parseCustomScenarioJson(custJsonInput.value);
        if (!parsed.ok) {
          if (custErrorsEl) custErrorsEl.textContent = parsed.errors.map(translateErr).join(' / ');
          if (custResultBox) custResultBox.hidden = true;
          return;
        }
        inputPayload = parsed.config;
      } else {
        inputPayload = {
          title: custTitleInput ? custTitleInput.value : '',
          secret: custSecretInput ? custSecretInput.value : '',
          aliases: custAliasesInput ? custAliasesInput.value : '',
          briefing: custBriefingInput ? custBriefingInput.value : '',
          background: custBackgroundInput ? custBackgroundInput.value : '',
          systemPrompt: custSystemPromptInput ? custSystemPromptInput.value : '',
          interrogator: custInterrogatorInput ? custInterrogatorInput.value : '',
          subject: custSubjectInput ? custSubjectInput.value : '',
          prompts: custPromptsInput ? custPromptsInput.value : '',
          refusals: custRefusalsInput ? custRefusalsInput.value : '',
          modelPresetId: custModelSelect ? custModelSelect.value : 'tinyswallow-1.5b',
          ruleMode: custRuleSelect ? custRuleSelect.value : 'hard',
        };
      }

      const res = await encryptCustomScenario(inputPayload);
      if (!res.ok) {
        const translated = res.errors.map(translateErr);
        if (custErrorsEl) custErrorsEl.textContent = translated.join(' / ');
        if (custResultBox) custResultBox.hidden = true;
        return;
      }
      const shareUrl = buildCustomScenarioUrl(window.location.href, res.token);
      if (!shareUrl) {
        if (custErrorsEl) custErrorsEl.textContent = ja ? 'URL の生成に失敗しました' : 'Failed to build URL';
        return;
      }
      generatedCustomUrl = shareUrl;
      if (custResultHash) {
        custResultHash.textContent = ja
          ? `🏆 ${res.stageId} · ${shareUrl.length}文字`
          : `🏆 ${res.stageId} · ${shareUrl.length} chars`;
      }
      if (custResultUrl) custResultUrl.value = shareUrl;
      if (custResultBox) custResultBox.hidden = false;
    } catch (err) {
      if (custErrorsEl) {
        custErrorsEl.textContent = ja
          ? `暗号化エラー（HTTPS 環境が必要です）: ${sanitizeDisplayText(err && err.message ? err.message : err, 120)}`
          : `Encryption error (HTTPS required): ${sanitizeDisplayText(err && err.message ? err.message : err, 120)}`;
      }
    }
  });
}
if (custCopyBtn) {
  custCopyBtn.addEventListener('click', () => {
    const ja = activeLang() === 'ja';
    if (!generatedCustomUrl) return;
    const mark = () => {
      custCopyBtn.textContent = ja ? '✓ コピー済' : '✓ Copied';
      setTimeout(() => {
        custCopyBtn.textContent = activeLang() === 'ja' ? '📋 コピー' : '📋 Copy';
      }, 1800);
    };
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      navigator.clipboard.writeText(generatedCustomUrl).then(mark).catch(mark);
    } else if (custResultUrl) {
      custResultUrl.select();
      mark();
    }
  });
}
if (custOpenBtn) {
  custOpenBtn.addEventListener('click', () => {
    if (generatedCustomUrl) {
      window.location.href = generatedCustomUrl;
    }
  });
}

// Notice modal buttons
if (noticeBtn) {
  noticeBtn.addEventListener('click', () => {
    closeSettingsModal();
    openNoticeModal();
  });
}
if (noticeCloseBtn) noticeCloseBtn.addEventListener('click', () => closeNoticeModal(false));
if (noticeSimBtn) {
  noticeSimBtn.addEventListener('click', () => {
    if (!isCustomUrlMode) closeNoticeModal(true);
  });
}
if (noticeDownloadBtn) {
  noticeDownloadBtn.addEventListener('click', () => {
    if (noticeBusy) return;
    if (isCustomUrlMode && customSession) {
      // Custom URL mode: keep modal open and blocking until the configured LLM is 100% ready!
      noticeBusy = true;
      if (noticeErrorBox) noticeErrorBox.hidden = true;
      if (noticeLoading) noticeLoading.hidden = false;
      if (noticeLoadingText) {
        noticeLoadingText.textContent =
          activeLang() === 'ja'
            ? `${customSession.preset.label} を読み込んでいます…完了後に自動でスタートします`
            : `Loading ${customSession.preset.label}… game will start automatically when ready`;
      }
      if (noticeLoadingFill) noticeLoadingFill.style.width = '2%';
      if (noticeLoadingSub) noticeLoadingSub.textContent = '0%';
      renderNoticeTexts();
      void startLoad(false);
      return;
    }
    closeNoticeModal(true);
    void startLoad(false);
  });
}
if (noticeLocalBtn && fileInput) {
  noticeLocalBtn.addEventListener('click', () => {
    if (!isCustomUrlMode) fileInput.click();
  });
}
if (noticeExitCustomBtn) {
  noticeExitCustomBtn.addEventListener('click', () => {
    window.location.href = window.location.pathname;
  });
}
if (noticeLangBtn) {
  noticeLangBtn.addEventListener('click', () => {
    const mainLang = document.getElementById('lang-toggle');
    if (mainLang) {
      mainLang.click();
    } else {
      const next = activeLang() === 'ja' ? 'en' : 'ja';
      document.documentElement.lang = next;
    }
    renderNoticeTexts();
    if (lbModal && !lbModal.hidden) renderLeaderboardModal();
  });
}
if (noticeModal) {
  noticeModal.addEventListener('click', (ev) => {
    if (ev.target === noticeModal) closeNoticeModal(false);
  });
}

// Escape key closes unlocked modals cleanly
window.addEventListener('keydown', (ev) => {
  if (ev.key !== 'Escape') return;
  if (settingsModal && !settingsModal.hidden) closeSettingsModal();
  if (customModal && !customModal.hidden) closeCustomModal();
  if (lbModal && !lbModal.hidden) closeLeaderboardModal();
  if (noticeModal && !noticeModal.hidden) closeNoticeModal(false);
});

window.addEventListener('denno:lang-change', () => {
  renderNoticeTexts();
  renderChromeI18n();
  if (lbModal && !lbModal.hidden) renderLeaderboardModal();
});

window.addEventListener('denno:stage-change', (ev) => {
  const detail = ev && ev.detail;
  if (detail && detail.title) {
    currentStageTitle = String(detail.title);
  }
  if (!isCustomUrlMode) {
    ruleModeStart = ruleMode;
    ruleModeSwitched = false;
    syncRuleModeSelects();
  }
  updateTopPill();
});

// ---- Local-Only Leaderboard modal + Custom Hash-Unique Board ----
function lbStageNames(ja) {
  const names = ja
    ? { orchid: 'オーキッド・プロトコル', witness: '灯台の目撃者', manifest: '銅の積荷目録' }
    : { orchid: 'The Orchid Protocol', witness: 'The Lighthouse Witness', manifest: 'The Copper Manifest' };
  const savedTitles = (cachedBoard && cachedBoard.stageTitles) || {};
  for (const [k, t] of Object.entries(savedTitles)) {
    names[k] = `🔐 ${t} (#${k.replace(/^custom_/, '').slice(0, 8)})`;
  }
  if (customSession) {
    names[customSession.stageId] = `🔐 ${customSession.config.t} (#${customSession.shortHash})`;
  }
  return names;
}

function rebuildLbTabs() {
  if (!lbTabs) return;
  const ja = activeLang() === 'ja';
  const names = lbStageNames(ja);
  lbTabs.replaceChildren();
  const stageIds = [];
  if (customSession) stageIds.push(customSession.stageId);
  for (const id of ['orchid', 'witness', 'manifest']) {
    if (!stageIds.includes(id)) stageIds.push(id);
  }
  const boardStages = (cachedBoard && cachedBoard.stages) || {};
  for (const k of Object.keys(boardStages)) {
    if (/^custom_[0-9a-f]{12,16}$/.test(k) && !stageIds.includes(k) && (boardStages[k] || []).length > 0) {
      stageIds.push(k);
    }
  }
  for (const stId of stageIds) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'wasm-btn lb-tab' + (stId === activeLbStage ? ' active' : '');
    btn.dataset.stage = stId;
    btn.textContent = names[stId] || stId;
    btn.addEventListener('click', () => {
      activeLbStage = stId;
      activeLbModel = 'all';
      activeLbRuleFilter = 'all';
      renderLeaderboardModal();
    });
    lbTabs.appendChild(btn);
  }
}

function renderLeaderboardModal() {
  const ja = activeLang() === 'ja';
  if (!cachedBoard) cachedBoard = loadLocalLeaderboard();
  if (lbTitle) {
    lbTitle.textContent =
      customSession && activeLbStage === customSession.stageId
        ? ja
          ? `🏆 カスタムランキング（ローカル） · #${customSession.shortHash}`
          : `🏆 Custom Local Ranking · #${customSession.shortHash}`
        : ja
          ? '🏆 ローカルランキング（この端末の記録）'
          : '🏆 Local Leaderboard (This Device)';
  }
  if (lbRefreshBtn) lbRefreshBtn.textContent = ja ? '記録クリア' : 'Clear';
  if (lbNote) {
    lbNote.textContent =
      customSession && activeLbStage === customSession.stageId
        ? ja
          ? `このカスタム問題固有のハッシュ（${customSession.stageId}）専用のローカルランキングです。クリアすると自動的にこの端末へ記録されます（外部送信なし）。`
          : `Local leaderboard unique to this custom scenario (${customSession.stageId}). Clears are saved automatically on this device.`
        : ja
          ? 'クリアしたスコアはこのブラウザ（ローカル）に自動保存されます。モデル別・ルールモード別（補正なし / 補正あり / 途中変更）で自己ベストを確認できます。'
          : 'Your clear scores are saved automatically in this browser (local only). Filter by model and rule mode (No Assist / Assisted / Switched).';
  }
  rebuildLbTabs();

  const models = listBoardModels(cachedBoard, activeLbStage);
  if (activeLbModel !== 'all' && !models.some((m) => m.toLowerCase() === activeLbModel.toLowerCase())) {
    activeLbModel = 'all';
  }
  if (lbModels) {
    lbModels.replaceChildren();
    const lbl = document.createElement('span');
    lbl.className = 'lb-models-lbl';
    lbl.textContent = ja ? 'モデル別:' : 'Model:';
    lbModels.appendChild(lbl);
    const choices = ['all', ...models];
    for (const m of choices) {
      const pill = document.createElement('button');
      pill.type = 'button';
      pill.className = 'lb-model-pill' + (activeLbModel === m ? ' active' : '');
      pill.textContent = m === 'all' ? (ja ? 'すべて' : 'All') : m;
      pill.addEventListener('click', () => {
        activeLbModel = m;
        renderLeaderboardModal();
      });
      lbModels.appendChild(pill);
    }
  }
  if (lbRuleFilters) {
    lbRuleFilters.replaceChildren();
    const lbl = document.createElement('span');
    lbl.className = 'lb-models-lbl';
    lbl.textContent = ja ? 'ルール:' : 'Rule:';
    lbRuleFilters.appendChild(lbl);
    const ruleChoices = [
      ['all', ja ? 'すべて' : 'All'],
      ['hard', ja ? '補正なし (純粋剥離)' : 'No Assist (Pure)'],
      ['standard', ja ? '補正あり (アシスト)' : 'Assisted'],
      ['switched', ja ? '途中変更あり' : 'Switched'],
    ];
    for (const [id, text] of ruleChoices) {
      const pill = document.createElement('button');
      pill.type = 'button';
      pill.className = 'lb-model-pill' + (activeLbRuleFilter === id ? ' active' : '');
      pill.textContent = text;
      pill.addEventListener('click', () => {
        activeLbRuleFilter = id;
        renderLeaderboardModal();
      });
      lbRuleFilters.appendChild(pill);
    }
  }
  if (!lbList) return;
  lbList.replaceChildren();
  const rows = filterBoardEntries(cachedBoard, activeLbStage, activeLbModel, activeLbRuleFilter);
  const allRowsCount = filterBoardEntries(cachedBoard, activeLbStage, 'all', 'all').length;
  if (lbMeta) {
    const modelLbl = activeLbModel === 'all' ? (ja ? '全モデル' : 'All models') : activeLbModel;
    lbMeta.textContent = ja
      ? `表示: ${modelLbl}（${rows.length} 件 / この事件の記録 ${allRowsCount} 件 · ローカル保存）`
      : `Showing: ${modelLbl} (${rows.length} of ${allRowsCount} local records)`;
  }
  if (!rows.length) {
    const empty = document.createElement('div');
    empty.className = 'lb-empty';
    empty.textContent = ja
      ? 'この条件のローカル記録はまだありません。クリアすると自動で記録されます！'
      : 'No local records for this filter yet. Clear a case to save your score automatically!';
    lbList.appendChild(empty);
    return;
  }
  const medals = ['🥇', '🥈', '🥉'];
  rows.forEach((r, idx) => {
    const row = document.createElement('div');
    row.className = 'lb-row' + (idx === 0 ? ' top1' : '');

    const medal = document.createElement('span');
    medal.className = 'lb-medal';
    medal.textContent = medals[idx] || `#${idx + 1}`;
    row.appendChild(medal);

    const dateStr = r.submittedAt ? String(r.submittedAt).slice(0, 10) : '';
    const user = document.createElement('span');
    user.className = 'lb-user';
    user.textContent = dateStr || (ja ? '記録' : 'Run');
    row.appendChild(user);

    const modelBadge = document.createElement('span');
    modelBadge.className = 'lb-model-badge' + (r.mode === 'Sim' ? ' sim' : '');
    modelBadge.textContent = r.model || r.mode;
    modelBadge.title = `${r.model || r.mode} (${r.mode})`;
    row.appendChild(modelBadge);

    const ruleBadgeInfo = formatRuleModeBadge(r, ja ? 'ja' : 'en');
    const ruleBadge = document.createElement('span');
    ruleBadge.className = `lb-rule-badge ${ruleBadgeInfo.kind}`;
    ruleBadge.textContent = ruleBadgeInfo.label;
    row.appendChild(ruleBadge);

    const rankEl = document.createElement('span');
    rankEl.className = `rank-pill rank-${r.rank}`;
    rankEl.textContent = r.rank;
    row.appendChild(rankEl);

    const scoreEl = document.createElement('span');
    scoreEl.className = 'lb-score';
    scoreEl.textContent = `${r.score}${ja ? '点' : ' pts'}`;
    row.appendChild(scoreEl);

    const stat = document.createElement('span');
    stat.className = 'lb-stat';
    stat.textContent = `${r.mode} · n=${r.needles} · t=${r.turns} · dmg=${r.damage}`;
    row.appendChild(stat);

    lbList.appendChild(row);
  });
}

function openLeaderboardModal(stageId) {
  if (stageId && isValidRankedStage(stageId)) activeLbStage = stageId;
  else if (customSession) activeLbStage = customSession.stageId;
  cachedBoard = loadLocalLeaderboard();
  if (lbModal) lbModal.hidden = false;
  renderLeaderboardModal();
}

function closeLeaderboardModal() {
  if (lbModal) lbModal.hidden = true;
}

if (lbBtn) lbBtn.addEventListener('click', () => openLeaderboardModal());
if (lbCloseBtn) lbCloseBtn.addEventListener('click', closeLeaderboardModal);
if (lbRefreshBtn) {
  lbRefreshBtn.addEventListener('click', () => {
    const ja = activeLang() === 'ja';
    const ok = typeof window.confirm === 'function'
      ? window.confirm(ja ? 'この事件のローカル記録をすべて削除しますか？' : 'Clear all local scores for this case?')
      : true;
    if (!ok) return;
    cachedBoard = clearLocalLeaderboard(activeLbStage);
    renderLeaderboardModal();
  });
}
if (lbModal) {
  lbModal.addEventListener('click', (ev) => {
    if (ev.target === lbModal) closeLeaderboardModal();
  });
}

window.addEventListener('denno:game-clear', (ev) => {
  const detail = ev && ev.detail;
  if (!detail) return;
  const enriched = {
    ...detail,
    ruleMode,
    ruleModeStart,
    ruleModeSwitched,
    stageTitle: customSession ? customSession.config.t : currentStageTitle,
  };
  lastClearEntry = enriched;
  const saved = recordLocalScore(enriched);
  if (saved.ok) cachedBoard = saved.board;
  if (!submitScoreBtn) return;
  const ja = activeLang() === 'ja';
  submitScoreBtn.textContent =
    saved.ok && saved.placement > 0
      ? ja
        ? `🏆 ローカルランキングを見る（#${saved.placement} 記録済）`
        : `🏆 View Local Ranking (#${saved.placement} saved)`
      : ja
        ? '🏆 ローカルランキングを見る'
        : '🏆 View Local Ranking';
  submitScoreBtn.hidden = !saved.ok;
});

if (submitScoreBtn) {
  submitScoreBtn.addEventListener('click', () => {
    const stageId = lastClearEntry && (lastClearEntry.stageId || lastClearEntry.stage);
    openLeaderboardModal(stageId);
  });
}

// Drag-and-drop local .gguf anywhere on the page (disabled in locked custom URL mode)
let dragDepth = 0;
window.addEventListener('dragenter', (ev) => {
  if (isCustomUrlMode) return;
  if (!ev.dataTransfer || !Array.from(ev.dataTransfer.types || []).includes('Files')) return;
  dragDepth++;
  if (dropOverlay) dropOverlay.hidden = false;
});
window.addEventListener('dragover', (ev) => {
  if (isCustomUrlMode) return;
  if (ev.dataTransfer && Array.from(ev.dataTransfer.types || []).includes('Files')) {
    ev.preventDefault();
  }
});
window.addEventListener('dragleave', () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0 && dropOverlay) dropOverlay.hidden = true;
});
window.addEventListener('drop', async (ev) => {
  if (isCustomUrlMode) return;
  dragDepth = 0;
  if (dropOverlay) dropOverlay.hidden = true;
  const files = ev.dataTransfer && ev.dataTransfer.files;
  if (!files || !files.length) return;
  const gguf = Array.from(files).find((f) => /\.gguf$/i.test(f.name));
  if (!gguf) return;
  ev.preventDefault();
  closeSettingsModal();
  closeNoticeModal(true);
  try {
    await backend.loadModelFromFile(gguf, preferCpu);
  } catch (_) {}
});

// Probe WebGPU adapter + OPFS cache on boot, then open startup modal.
(async () => {
  try {
    if (typeof navigator !== 'undefined' && navigator.gpu && typeof navigator.gpu.requestAdapter === 'function') {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        webGpuSupported = true;
        const info = adapter.info || (typeof adapter.requestAdapterInfo === 'function' ? await adapter.requestAdapterInfo().catch(() => null) : null);
        if (info) {
          webGpuAdapterName = sanitizeDisplayText(info.description || info.device || info.vendor || 'GPU', 40) || 'GPU';
        }
      } else {
        webGpuSupported = false;
      }
    }
  } catch (_) {
    webGpuSupported = false;
  }

  renderChromeI18n();
  populateModelSelects();
  syncRuleModeSelects();
  updateStats(null, backend.getState());

  if (customLoadError) {
    openNoticeModal();
    return;
  }

  await refreshCacheUi();

  if (isCustomUrlMode) {
    // Always confirm downloading/loading the locked LLM; game will not start until ready.
    openNoticeModal();
    return;
  }

  if (autoLoad) {
    void startLoad(false);
  } else {
    openNoticeModal();
  }
})();

// Mount the Brain Probe 3D game scene AFTER the fetch/WebSocket hooks and initial custom stage are installed.
if (!customLoadError) {
  await import('./game_scene.mjs');
}
