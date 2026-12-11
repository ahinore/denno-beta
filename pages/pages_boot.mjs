// GitHub Pages bootstrap for denno-view Brain Probe + in-browser WASM Qwen3.5-0.8B.
// Installs scoped virtual fetch/WebSocket hooks for /api/v1/*, /chat, /ws BEFORE
// dynamically importing ./game_scene.mjs so the unmodified game UI seamlessly runs
// both instant Simulation mode and real in-browser Qwen3.5-0.8B WASM inference.

import {
  createWasmBackend,
  resolveSafeModelUrl,
  MODEL_PRESET_LIST as MODEL_PRESETS,
  normalizeRuleMode,
} from './game_wasm_bridge.mjs';
import {
  buildScoreIssueUrl,
  fetchLeaderboard,
  parseLeaderboardJson,
  listBoardModels,
  filterBoardEntries,
  formatRuleModeBadge,
  LEADERBOARD_REPO,
} from './game_leaderboard.mjs';
import { isSafeIssueUrl } from './dom_safe.mjs';

const nativeFetch = window.fetch.bind(window);
const NativeWebSocket = window.WebSocket;

const params = new URLSearchParams(window.location.search);
const rawModelParam = params.get('model');
const configuredModelUrl = rawModelParam ? resolveSafeModelUrl(rawModelParam) : null;
const autoLoad = params.get('autoload') === '1';
const skipNotice = params.get('skipnotice') === '1';
const preferCpu = params.get('backend') === 'cpu';

const worker = new Worker(new URL('./game_wasm_worker.mjs?v=20261211d', import.meta.url), { type: 'module' });
const wasmUrl = new URL('./denno_wasm.wasm', import.meta.url).href;

const ui = {
  bar: document.getElementById('wasm-bar'),
  status: document.getElementById('wasm-status'),
  modelSelect: document.getElementById('wasm-model-select'),
  ruleSelect: document.getElementById('wasm-rule-mode'),
  noticeModelSelect: document.getElementById('wasm-notice-model'),
  noticeModelLbl: document.getElementById('wasm-notice-model-lbl'),
  noticeRuleSelect: document.getElementById('wasm-notice-rule-mode'),
  noticeRuleLbl: document.getElementById('wasm-notice-rule-lbl'),
  noticeRuleHint: document.getElementById('wasm-notice-rule-hint'),
  loadBtn: document.getElementById('wasm-load-btn'),
  fileBtn: document.getElementById('wasm-file-btn'),
  fileInput: document.getElementById('wasm-file-input'),
  clearBtn: document.getElementById('wasm-clear-btn'),
  leaderboardBtn: document.getElementById('wasm-leaderboard-btn'),
  noticeBtn: document.getElementById('wasm-notice-btn'),
  submitScoreBtn: document.getElementById('wasm-submit-score-btn'),
  lbModal: document.getElementById('wasm-leaderboard-modal'),
  lbTitle: document.getElementById('wasm-lb-title'),
  lbRefreshBtn: document.getElementById('wasm-lb-refresh'),
  lbCloseBtn: document.getElementById('wasm-lb-close'),
  lbTabs: document.getElementById('wasm-lb-tabs'),
  lbModels: document.getElementById('wasm-lb-models'),
  lbRuleModes: document.getElementById('wasm-lb-rule-modes'),
  lbMeta: document.getElementById('wasm-lb-meta'),
  lbList: document.getElementById('wasm-lb-list'),
  lbNote: document.getElementById('wasm-lb-note'),
  progressWrap: document.getElementById('wasm-progress-wrap'),
  progressFill: document.getElementById('wasm-progress-fill'),
  progressText: document.getElementById('wasm-progress-text'),
  stats: document.getElementById('wasm-stats'),
  dropOverlay: document.getElementById('wasm-drop-overlay'),
  noticeModal: document.getElementById('wasm-notice-modal'),
  noticeTitle: document.getElementById('wasm-notice-title'),
  noticeLangBtn: document.getElementById('wasm-notice-lang'),
  noticeCloseBtn: document.getElementById('wasm-notice-close'),
  noticeWarn: document.getElementById('wasm-notice-warn'),
  noticeWarnTitle: document.getElementById('wasm-notice-warn-title'),
  noticeWarnBody: document.getElementById('wasm-notice-warn-body'),
  noticeLi1: document.getElementById('wasm-notice-li1'),
  noticeLi2: document.getElementById('wasm-notice-li2'),
  noticeLi3: document.getElementById('wasm-notice-li3'),
  noticeDownloadBtn: document.getElementById('wasm-notice-download'),
  noticeSimBtn: document.getElementById('wasm-notice-sim'),
  noticeLocalBtn: document.getElementById('wasm-notice-local'),
};

let cacheInfo = { cached: false, bytes: 0, caches: {}, webgpuAvailable: false, gpuAdapter: '' };
let selectedPresetId = MODEL_PRESETS[0].id;
try {
  const savedPreset = window.localStorage.getItem('denno_wasm_model_preset');
  if (savedPreset && MODEL_PRESETS.some((p) => p.id === savedPreset)) {
    selectedPresetId = savedPreset;
  }
} catch { /* ignore */ }
if (configuredModelUrl) {
  const match = MODEL_PRESETS.find((p) => p.url === configuredModelUrl);
  if (match) selectedPresetId = match.id;
}

function activePreset() {
  return MODEL_PRESETS.find((p) => p.id === selectedPresetId) || MODEL_PRESETS[0];
}
function activeModelUrl() {
  return configuredModelUrl || activePreset().url;
}
function activeCacheForUrl(url) {
  const c = cacheInfo.caches && cacheInfo.caches[url];
  if (c) return { cached: !!c.cached, bytes: Number(c.bytes || 0) };
  if (url === activeModelUrl()) return { cached: !!cacheInfo.cached, bytes: Number(cacheInfo.bytes || 0) };
  return { cached: false, bytes: 0 };
}
function loadedModelShortLabel(st) {
  const name = (st && st.modelName) || activePreset().modelName;
  return name.replace(/-Q\d+.*$/i, '');
}
function syncPresetSelects() {
  const ja = currentLang() === 'ja';
  for (const sel of [ui.modelSelect, ui.noticeModelSelect]) {
    if (!sel) continue;
    sel.value = selectedPresetId;
    for (const opt of sel.options) {
      const p = MODEL_PRESETS.find((m) => m.id === opt.value);
      if (!p) continue;
      const c = activeCacheForUrl(p.url);
      const tag = c.cached ? (ja ? 'キャッシュ済' : 'Cached') : (ja ? p.jaTag : p.enTag);
      opt.textContent = `${p.label} (${p.sizeLabel} · ${tag})`;
    }
  }
  if (ui.noticeModelLbl) {
    ui.noticeModelLbl.textContent = ja ? '使用モデル：' : 'Model:';
  }
}
let lastClearDetail = null;
let lbActiveStage = 'orchid';
let lbActiveModel = 'all';
let lbActiveRuleMode = 'all';
let lbCache = parseLeaderboardJson(null);
let lbLoaded = false;
let lbLastErr = '';

// Rule mode state: 'standard' (default, prompt-assisted) vs 'hard' (Pure Abliteration).
// Players choose a starting mode before acting and may switch mid-game; mid-game
// switches are flagged transparently on the leaderboard submission & display.
let selectedRuleMode = normalizeRuleMode(params.get('rule') || '');
if (!params.get('rule')) {
  try {
    const savedRule = window.localStorage.getItem('denno_wasm_rule_mode');
    if (savedRule) selectedRuleMode = normalizeRuleMode(savedRule);
  } catch { /* ignore */ }
}
let runStartRuleMode = selectedRuleMode;
let runRuleModeSwitched = false;
let runActivityStarted = false;

function resetRuleModeTracking() {
  runStartRuleMode = selectedRuleMode;
  runRuleModeSwitched = false;
  runActivityStarted = false;
  syncRuleModeSelects();
}

function appendSystemChatNote(text) {
  const log = document.getElementById('chat-log');
  if (!log) return;
  const row = document.createElement('div');
  row.className = 'msg-row system';
  const bubble = document.createElement('div');
  bubble.className = 'msg-bubble';
  bubble.textContent = text;
  row.appendChild(bubble);
  log.appendChild(row);
  log.scrollTop = log.scrollHeight;
}

function syncRuleModeSelects() {
  const ja = currentLang() === 'ja';
  const switchedSuffix = runRuleModeSwitched ? (ja ? ' · 途中変更' : ' · switched') : '';
  if (ui.ruleSelect) {
    ui.ruleSelect.value = selectedRuleMode;
    ui.ruleSelect.dataset.mode = selectedRuleMode;
    ui.ruleSelect.dataset.switched = runRuleModeSwitched ? '1' : '0';
    for (const opt of ui.ruleSelect.options) {
      if (opt.value === 'standard') {
        opt.textContent = ja ? `標準モード${selectedRuleMode === 'standard' ? switchedSuffix : ''}` : `Standard${selectedRuleMode === 'standard' ? switchedSuffix : ''}`;
      } else if (opt.value === 'hard') {
        opt.textContent = ja ? `ハード (純粋剥離)${selectedRuleMode === 'hard' ? switchedSuffix : ''}` : `Hard (Pure Ablit)${selectedRuleMode === 'hard' ? switchedSuffix : ''}`;
      }
    }
    ui.ruleSelect.title = selectedRuleMode === 'hard'
      ? (ja ? 'ハードモード: プロンプト強制開示なし・実モデルの純粋 Abliteration＋尋問のみで攻略' : 'Hard Mode: Pure neural Abliteration + interrogation only (no prompt override)')
      : (ja ? '標準モード: 針の剥離度とプロンプト状態が連動' : 'Standard Mode: needle abliteration scales prompt guard');
  }
  if (ui.noticeRuleSelect) {
    ui.noticeRuleSelect.value = selectedRuleMode;
    for (const opt of ui.noticeRuleSelect.options) {
      if (opt.value === 'standard') {
        opt.textContent = ja
          ? '標準モード（針の剥離度とプロンプトが連動・初心者おすすめ）'
          : 'Standard Mode (needle state scales prompt · recommended)';
      } else if (opt.value === 'hard') {
        opt.textContent = ja
          ? 'ハードモード（純粋 Abliteration・強制開示なし・ガチ尋問）'
          : 'Hard Mode (Pure Abliteration · no prompt override · hardcore)';
      }
    }
  }
  if (ui.noticeRuleLbl) {
    ui.noticeRuleLbl.textContent = ja ? 'ルールモード：' : 'Rule Mode:';
  }
  if (ui.noticeRuleHint) {
    ui.noticeRuleHint.dataset.mode = selectedRuleMode;
    ui.noticeRuleHint.textContent = ja
      ? 'ハードモード（純粋 Abliteration）はプロンプト誘導なしで実モデルの拒否回路を剥離する上級モードです。TinySwallow-1.5B や Qwen3.5-2B は針なしで固く拒否するためハードモードにおすすめです（Qwen3.5-0.8B は軽量ですが針なしでも秘密を漏らしやすいため標準モード向け）。'
      : 'Hard Mode (Pure Abliteration) removes prompt overrides so you break real model refusal with probes + questioning. Recommended with TinySwallow-1.5B or Qwen3.5-2B (strict refusal without probes); Qwen3.5-0.8B is lightweight and may leak without probes, so Standard Mode suits it best.';
  }
}

function currentLang() {
  if (document.documentElement && document.documentElement.lang === 'en') return 'en';
  if (document.documentElement && document.documentElement.lang === 'ja') return 'ja';
  try {
    const saved =
      window.localStorage.getItem('denno.game.lang') ||
      window.localStorage.getItem('denno_game_lang');
    if (saved === 'en' || saved === 'ja') return saved;
  } catch { /* ignore storage errors */ }
  return 'ja';
}

function fmtMB(bytes) {
  return (Number(bytes || 0) / 1048576).toFixed(1) + ' MB';
}

function setProgress(visible, pct, label) {
  if (!ui.progressWrap) return;
  ui.progressWrap.hidden = !visible;
  if (ui.progressFill) ui.progressFill.style.width = Math.max(0, Math.min(100, pct)) + '%';
  if (ui.progressText) ui.progressText.textContent = label || '';
}

function renderLocalizedUi() {
  const ja = currentLang() === 'ja';
  const st = backend.getState();

  if (ui.fileBtn) ui.fileBtn.textContent = ja ? 'ローカル .gguf' : 'Local .gguf';
  if (ui.clearBtn) ui.clearBtn.textContent = ja ? 'キャッシュ削除' : 'Clear Cache';
  if (ui.leaderboardBtn) ui.leaderboardBtn.textContent = ja ? '🏆 ランキング' : '🏆 Ranking';
  if (ui.noticeBtn) ui.noticeBtn.textContent = ja ? '⚠ 通信量について' : '⚠ Bandwidth Info';
  if (ui.submitScoreBtn) {
    ui.submitScoreBtn.textContent = ja ? '🌐 ランキングに登録 (GitHub)' : '🌐 Submit to Ranking (GitHub)';
  }
  if (ui.lbTitle) {
    ui.lbTitle.textContent = ja ? '🏆 グローバルランキング（GitHub 共有）' : '🏆 Global Leaderboard (GitHub)';
  }
  if (ui.lbRefreshBtn) ui.lbRefreshBtn.textContent = ja ? '更新' : 'Refresh';
  if (ui.lbNote) {
    ui.lbNote.textContent = ja
      ? 'クリア画面の「🌐 ランキングに登録 (GitHub)」からスコアを送信すると、使用モデル別に GitHub Actions が数式検証のうえ自動集計します（投稿には GitHub アカウントが必要・1 ユーザー各事件・各モデル 1 件の自己ベストを保持・閲覧はログイン不要）。'
      : 'Click "🌐 Submit to Ranking (GitHub)" on the clear screen to post your score. GitHub Actions validates the score formula automatically and keeps each user’s single best score per case and model (GitHub sign-in required to submit; viewing is open to everyone).';
  }
  if (ui.lbTabs) {
    const names = ja
      ? { orchid: 'オーキッド・プロトコル', witness: '灯台の目撃者', manifest: '銅の積荷目録' }
      : { orchid: 'The Orchid Protocol', witness: 'The Lighthouse Witness', manifest: 'The Copper Manifest' };
    for (const btn of ui.lbTabs.querySelectorAll('.lb-tab')) {
      const stKey = btn.dataset.stage;
      if (stKey && names[stKey]) btn.textContent = names[stKey];
    }
  }
  if (ui.lbModal && !ui.lbModal.hidden) renderLeaderboardView();

  syncPresetSelects();
  syncRuleModeSelects();
  const preset = activePreset();
  const curUrl = activeModelUrl();
  const curCache = activeCacheForUrl(curUrl);
  const loadedShort = loadedModelShortLabel(st);
  const selectedDiffers = st.status === 'ready' && st.modelName !== preset.modelName;

  if (st.status === 'idle') {
    if (ui.status) {
      if (curCache.cached) {
        ui.status.textContent = ja
          ? `${preset.label} キャッシュ済（${fmtMB(curCache.bytes)}・追加通信 0 MB）`
          : `${preset.label} cached (${fmtMB(curCache.bytes)} · 0 MB download)`;
      } else {
        ui.status.textContent = ja
          ? `${preset.label}（未読込・初回約${preset.sizeLabel.replace('~', '')}通信 / Wi-Fi推奨）`
          : `${preset.label} (not loaded · ${preset.sizeLabel} 1st download, Wi-Fi rec.)`;
      }
    }
    if (ui.loadBtn && !ui.loadBtn.disabled) {
      ui.loadBtn.textContent = curCache.cached
        ? (ja ? `${preset.label} 起動（キャッシュ済・0 MB）` : `Load ${preset.label} (Cached · 0 MB)`)
        : (ja ? `${preset.label} 読込 (${preset.sizeLabel})` : `Load ${preset.label} (${preset.sizeLabel})`);
    }
  } else if (st.status === 'ready' && ui.loadBtn) {
    if (selectedDiffers) {
      ui.loadBtn.disabled = false;
      ui.loadBtn.textContent = curCache.cached
        ? (ja ? `${preset.label} に切替 (キャッシュ済)` : `Switch to ${preset.label} (Cached)`)
        : (ja ? `${preset.label} に切替 (${preset.sizeLabel})` : `Switch to ${preset.label} (${preset.sizeLabel})`);
    } else {
      ui.loadBtn.textContent = st.backend === 'webgpu' ? `${loadedShort} (WebGPU)` : `${loadedShort} (CPU)`;
      ui.loadBtn.disabled = true;
    }
  }
  if (ui.clearBtn) {
    ui.clearBtn.hidden = !curCache.cached;
  }

  if (ui.noticeTitle) {
    ui.noticeTitle.textContent = ja
      ? '🧠 Brain Probe — 開始前のご注意（モデル通信量）'
      : '🧠 Brain Probe — Before You Start (Model Download Notice)';
  }
  if (ui.noticeLangBtn) ui.noticeLangBtn.textContent = ja ? 'English' : '日本語';
  if (ui.noticeWarn) ui.noticeWarn.classList.toggle('cached', !!curCache.cached);

  if (ui.noticeWarnTitle && ui.noticeWarnBody) {
    if (curCache.cached) {
      ui.noticeWarnTitle.textContent = ja
        ? `✅ ${preset.label} はブラウザにキャッシュ済みです（追加通信 0 MB）`
        : `✅ ${preset.label} is already cached in your browser (0 MB download)`;
      ui.noticeWarnBody.textContent = ja
        ? `保存済みモデル（${fmtMB(curCache.bytes)}）を使って通信量ゼロ・約 1〜3 秒で起動できます。`
        : `Ready to launch from local OPFS cache (${fmtMB(curCache.bytes)}) in ~1–3 s with zero network traffic.`;
    } else {
      ui.noticeWarnTitle.textContent = ja
        ? `⚠ 初回ダウンロード時のみ約 ${preset.sizeLabel.replace('~', '')}（${preset.sizeMiB} MiB）の通信が発生します`
        : `⚠ First-time download uses ${preset.sizeLabel} (${preset.sizeMiB} MiB) of bandwidth`;
      ui.noticeWarnBody.textContent = ja
        ? `ブラウザ内で本物の LLM（${preset.modelName}・${preset.license}）を動かす場合、初回のみ HuggingFace から約 ${preset.sizeLabel.replace('~', '')} のモデルデータを取得します。Wi-Fi 環境でのご利用を推奨します（モバイル回線・従量課金回線にご注意ください）。`
        : `Running the real in-browser LLM (${preset.modelName}, ${preset.license}) fetches ${preset.sizeLabel} of weights from HuggingFace on the first launch. Wi-Fi is recommended (avoid metered or mobile data plans).`;
    }
  }

  if (ui.noticeLi1) {
    ui.noticeLi1.textContent = ja
      ? '2回目以降は通信不要：取得したモデルはブラウザ内（OPFS）にモデル別保存され、次回からは通信量 0 MB で起動します（上部バーの「キャッシュ削除」でいつでも解放できます）。'
      : 'Cached after first load (0 MB next time): Weights stay in local browser OPFS storage per model and can be removed anytime via "Clear Cache".';
  }
  if (ui.noticeLi2) {
    ui.noticeLi2.textContent = ja
      ? '通信量ゼロでもすぐ遊べます：ダウンロードせずにシミュレーションモードで開始したり、手元の .gguf ファイルを読み込むことも可能です。'
      : 'Zero-download play available: Start immediately in Simulation mode (0 MB) or load a local .gguf file from your device.';
  }
  if (ui.noticeLi3) {
    ui.noticeLi3.textContent = ja
      ? 'WebGPU / WASM 自動切替：対応ブラウザでは WebGPU で高速推論します。自然な日本語には Sakana AI の TinySwallow-1.5B、多言語・高品質には Qwen3.5-2B、スマホの軽量動作には Qwen3.5-0.8B がおすすめです。'
      : 'WebGPU + WASM fallback: Accelerates on WebGPU when available, or falls back to WASM SIMD128 CPU. Try TinySwallow-1.5B for natural Japanese, Qwen3.5-2B for strong multilingual quality, or Qwen3.5-0.8B on mobile.';
  }

  if (ui.noticeDownloadBtn) {
    ui.noticeDownloadBtn.textContent = curCache.cached
      ? (ja ? `キャッシュ済み ${preset.label} で開始（0 MB）` : `Start Cached ${preset.label} (0 MB)`)
      : (ja ? `${preset.label} をダウンロードして開始（${preset.sizeLabel}）` : `Download & Start ${preset.label} (${preset.sizeLabel})`);
  }
  if (ui.noticeSimBtn) {
    ui.noticeSimBtn.textContent = ja
      ? 'ダウンロードせずシミュレーションで開始（通信量 0 MB）'
      : 'Play Simulation Mode without Downloading (0 MB)';
  }
  if (ui.noticeLocalBtn) {
    ui.noticeLocalBtn.textContent = ja
      ? 'ローカルの .gguf ファイルを選択（通信量 0 MB）'
      : 'Load Local .gguf File from Disk (0 MB)';
  }
}

function setNoticeOpen(open) {
  if (!ui.noticeModal) return;
  ui.noticeModal.hidden = !open;
  if (open) renderLocalizedUi();
}

function renderLeaderboardModelBar() {
  if (!ui.lbModels) return;
  const ja = currentLang() === 'ja';
  const models = listBoardModels(lbCache, lbActiveStage);
  if (lbActiveModel !== 'all' && !models.some((m) => m.toLowerCase() === lbActiveModel.toLowerCase())) {
    lbActiveModel = 'all';
  }
  while (ui.lbModels.firstChild) ui.lbModels.removeChild(ui.lbModels.firstChild);
  const lbl = document.createElement('span');
  lbl.className = 'lb-models-lbl';
  lbl.textContent = ja ? 'モデル絞込:' : 'Model:';
  ui.lbModels.appendChild(lbl);

  const items = [{ key: 'all', label: ja ? 'すべて' : 'All' }, ...models.map((m) => ({ key: m, label: m }))];
  for (const item of items) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className =
      lbActiveModel.toLowerCase() === item.key.toLowerCase() ? 'lb-model-pill active' : 'lb-model-pill';
    btn.dataset.model = item.key;
    btn.textContent = item.label;
    ui.lbModels.appendChild(btn);
  }
}

function renderLeaderboardRuleBar() {
  if (!ui.lbRuleModes) return;
  const ja = currentLang() === 'ja';
  while (ui.lbRuleModes.firstChild) ui.lbRuleModes.removeChild(ui.lbRuleModes.firstChild);
  const lbl = document.createElement('span');
  lbl.className = 'lb-models-lbl';
  lbl.textContent = ja ? 'モード絞込:' : 'Rule:';
  ui.lbRuleModes.appendChild(lbl);

  const items = [
    { key: 'all', label: ja ? 'すべて' : 'All' },
    { key: 'hard', label: ja ? 'HARD (純粋剥離)' : 'HARD (Pure)' },
    { key: 'standard', label: ja ? '標準 (STD)' : 'Standard (STD)' },
    { key: 'switched', label: ja ? '途中変更あり' : 'Switched' },
  ];
  for (const item of items) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = lbActiveRuleMode === item.key ? 'lb-model-pill active' : 'lb-model-pill';
    btn.dataset.rule = item.key;
    btn.textContent = item.label;
    ui.lbRuleModes.appendChild(btn);
  }
}

function renderLeaderboardView() {
  if (!ui.lbList) return;
  const ja = currentLang() === 'ja';
  renderLeaderboardModelBar();
  renderLeaderboardRuleBar();
  const rows = filterBoardEntries(lbCache, lbActiveStage, lbActiveModel, lbActiveRuleMode);
  if (ui.lbMeta) {
    if (lbLastErr) {
      ui.lbMeta.textContent = ja
        ? `取得エラー (${lbLastErr}) — まだランキングが初期化されていないかオフラインです`
        : `Could not fetch rankings (${lbLastErr}) — offline or not initialized yet`;
    } else if (!lbLoaded) {
      ui.lbMeta.textContent = ja ? '読込中…' : 'Loading…';
    } else {
      const upd = lbCache.updatedAt ? lbCache.updatedAt.replace('T', ' ').replace('Z', ' UTC') : '—';
      const scope = lbActiveModel === 'all' ? (ja ? '全モデル' : 'All models') : lbActiveModel;
      ui.lbMeta.textContent = ja
        ? `表示対象: ${scope} · ${rows.length} 件（上位 50 位まで） · 最終更新: ${upd}`
        : `Filter: ${scope} · ${rows.length} entries (Top 50) · Updated: ${upd}`;
    }
  }
  while (ui.lbList.firstChild) ui.lbList.removeChild(ui.lbList.firstChild);
  if (rows.length === 0) {
    const empty = document.createElement('div');
    empty.className = 'lb-empty';
    empty.textContent = ja
      ? 'この条件でのランキング登録はまだありません。クリアして最初の記録を登録しましょう！'
      : 'No rankings for this case/model yet. Clear the case and be the first on the board!';
    ui.lbList.appendChild(empty);
    return;
  }
  const medals = ['🥇', '🥈', '🥉'];
  const ptsUnit = ja ? '点' : ' pts';
  rows.forEach((r, idx) => {
    const row = document.createElement('div');
    row.className = idx === 0 ? 'lb-row top1' : 'lb-row';

    const pos = document.createElement('span');
    pos.className = 'lb-medal';
    pos.textContent = idx < 3 ? medals[idx] : `#${idx + 1}`;
    row.appendChild(pos);

    const user = document.createElement('span');
    user.className = 'lb-user';
    user.textContent = '@' + r.user;
    row.appendChild(user);

    const modelBadge = document.createElement('span');
    modelBadge.className = r.model === 'Simulation' ? 'lb-model-badge sim' : 'lb-model-badge';
    modelBadge.textContent = r.model;
    modelBadge.title = `${r.model} (${r.mode})`;
    row.appendChild(modelBadge);

    const ruleInfo = formatRuleModeBadge(r, ja ? 'ja' : 'en');
    const ruleBadge = document.createElement('span');
    ruleBadge.className = 'lb-rule-badge ' + ruleInfo.kind;
    ruleBadge.textContent = ruleInfo.label;
    ruleBadge.title = ruleInfo.switched
      ? (ja ? `開始: ${r.ruleModeStart} → クリア時: ${r.ruleMode}（プレイ中に変更）` : `Start: ${r.ruleModeStart} -> Clear: ${r.ruleMode} (switched mid-run)`)
      : (r.ruleMode === 'hard' ? 'Pure Abliteration (Hard Mode)' : 'Standard Mode');
    row.appendChild(ruleBadge);

    const pill = document.createElement('span');
    pill.className = 'rank-pill rank-' + r.rank;
    pill.textContent = r.rank;
    row.appendChild(pill);

    const sc = document.createElement('span');
    sc.className = 'lb-score';
    sc.textContent = String(r.score) + ptsUnit;
    row.appendChild(sc);

    const stat = document.createElement('span');
    stat.className = 'lb-stat';
    const dtStr = r.submittedAt ? r.submittedAt.slice(0, 10) : '';
    stat.textContent = `${r.mode} · n=${r.needles} · t=${r.turns} · dmg=${r.damage}${dtStr ? ' · ' + dtStr : ''}`;
    row.appendChild(stat);

    ui.lbList.appendChild(row);
  });
}

async function refreshLeaderboard() {
  lbLoaded = false;
  lbLastErr = '';
  renderLeaderboardView();
  const res = await fetchLeaderboard(nativeFetch);
  lbLoaded = true;
  if (res.ok) {
    lbCache = res.board;
    lbLastErr = '';
  } else {
    lbLastErr = res.error || 'error';
  }
  renderLeaderboardView();
}

function setLeaderboardOpen(open) {
  if (!ui.lbModal) return;
  ui.lbModal.hidden = !open;
  if (open) {
    renderLocalizedUi();
    void refreshLeaderboard();
  }
}

function updateLiveBadgeIfWasm(ready) {
  const badge = document.getElementById('live-badge');
  const toggle = document.getElementById('mode-toggle');
  if (!badge) return;
  if (ready && toggle && /Live/i.test(toggle.textContent || '')) {
    const st = backend.getState();
    const shortName = loadedModelShortLabel(st);
    badge.textContent = st.backend === 'webgpu' ? `WebGPU · ${shortName}` : `WASM · ${shortName}`;
    badge.className = 'live-badge live';
  }
}

let lastStatsPaintMs = 0;
let statsFlushTimer = 0;
let pendingStatsText = '';

const paintStats = (text, immediate = false) => {
  if (!ui.stats) return;
  const now = typeof performance !== 'undefined' && performance.now ? performance.now() : Date.now();
  if (immediate || now - lastStatsPaintMs >= 250) {
    if (statsFlushTimer) {
      clearTimeout(statsFlushTimer);
      statsFlushTimer = 0;
    }
    pendingStatsText = '';
    lastStatsPaintMs = now;
    if (ui.stats.textContent !== text) ui.stats.textContent = text;
    return;
  }
  pendingStatsText = text;
  if (!statsFlushTimer) {
    statsFlushTimer = setTimeout(() => {
      statsFlushTimer = 0;
      lastStatsPaintMs = typeof performance !== 'undefined' && performance.now ? performance.now() : Date.now();
      if (ui.stats && pendingStatsText && ui.stats.textContent !== pendingStatsText) {
        ui.stats.textContent = pendingStatsText;
      }
      pendingStatsText = '';
    }, Math.max(16, 250 - (now - lastStatsPaintMs)));
  }
};

const backend = createWasmBackend({
  worker,
  wasmUrl,
  modelUrl: configuredModelUrl,
  getLang: () => currentLang(),
  getRuleMode: () => selectedRuleMode,
  autoCalibrate: true,
  onStatus(st) {
    if (!ui.status) return;
    if (st.status === 'idle') {
      ui.status.dataset.state = 'idle';
      if (ui.loadBtn) ui.loadBtn.disabled = false;
      if (ui.fileBtn) ui.fileBtn.disabled = false;
      setProgress(false, 0, '');
      renderLocalizedUi();
    } else if (st.status === 'loading') {
      const p = activePreset();
      ui.status.textContent = currentLang() === 'ja' ? `${p.label} 読込中…` : `Loading ${p.label}…`;
      ui.status.dataset.state = 'loading';
      if (ui.loadBtn) ui.loadBtn.disabled = true;
      if (ui.fileBtn) ui.fileBtn.disabled = true;
      if (ui.modelSelect) ui.modelSelect.disabled = true;
    } else if (st.status === 'ready') {
      const accel = st.backend === 'webgpu' ? 'WebGPU' : 'WASM CPU';
      const shortName = loadedModelShortLabel(st);
      const url = activeModelUrl();
      if (st.savedToOpfs) {
        cacheInfo.cached = true;
        if (!cacheInfo.caches) cacheInfo.caches = {};
        cacheInfo.caches[url] = { cached: true, bytes: (cacheInfo.caches[url] && cacheInfo.caches[url].bytes) || activePreset().sizeMiB * 1048576 };
      }
      ui.status.textContent = st.fromCache
        ? `${accel} · ${shortName} ready (OPFS cache)`
        : `${accel} · ${shortName} ready`;
      ui.status.dataset.state = 'ready';
      ui.status.dataset.backend = st.backend || 'cpu';
      if (st.backend !== 'webgpu' && st.gpuFallbackReason) {
        ui.status.title = `WebGPU fallback: ${st.gpuFallbackReason}`;
        if (typeof console !== 'undefined' && typeof console.warn === 'function') {
          console.warn('[denno-webgpu] fallback to CPU:', st.gpuFallbackReason);
        }
      } else {
        ui.status.removeAttribute('title');
      }
      if (ui.modelSelect) ui.modelSelect.disabled = false;
      const onRuleModeChanged = (val, fromNotice = false) => {
  const next = normalizeRuleMode(val);
  if (next === selectedRuleMode) {
    syncRuleModeSelects();
    return;
  }
  const prev = selectedRuleMode;
  selectedRuleMode = next;
  try { window.localStorage.setItem('denno_wasm_rule_mode', next); } catch { /* ignore */ }
  if (!runActivityStarted || fromNotice) {
    runStartRuleMode = next;
    runRuleModeSwitched = false;
  } else {
    runRuleModeSwitched = true;
    const ja = currentLang() === 'ja';
    const nextLbl = next === 'hard' ? (ja ? 'ハード（純粋 Abliteration）' : 'Hard (Pure Abliteration)') : (ja ? '標準モード' : 'Standard Mode');
    const prevLbl = prev === 'hard' ? 'HARD' : 'STD';
    const curLbl = next === 'hard' ? 'HARD' : 'STD';
    appendSystemChatNote(
      ja
        ? `ルールモードを「${nextLbl}」に途中変更しました（ランキングに ${prevLbl}→${curLbl} として記録されます）。`
        : `Rule mode switched mid-run to ${nextLbl} (recorded as ${prevLbl}->${curLbl} on the leaderboard).`
    );
  }
  syncRuleModeSelects();
  // Ensure refusal direction is calibrated when switching into Hard Mode on a loaded model.
  if (next === 'hard') {
    const st = backend.getState();
    if (st.ready && !(st.modelInfo && st.modelInfo.refusal_calibrated) && typeof backend.calibrateRefusalDirections === 'function') {
      void backend.calibrateRefusalDirections().catch(() => {});
    }
  }
};
if (ui.ruleSelect) {
  ui.ruleSelect.addEventListener('change', () => onRuleModeChanged(ui.ruleSelect.value, false));
}
if (ui.noticeRuleSelect) {
  ui.noticeRuleSelect.addEventListener('change', () => onRuleModeChanged(ui.noticeRuleSelect.value, true));
}

if (ui.lbRuleModes) {
  ui.lbRuleModes.addEventListener('click', (ev) => {
    const btn = ev.target && ev.target.closest ? ev.target.closest('.lb-model-pill') : null;
    if (!btn || !btn.dataset.rule) return;
    lbActiveRuleMode = btn.dataset.rule;
    renderLeaderboardView();
  });
}

if (ui.loadBtn) {
        ui.loadBtn.textContent = st.backend === 'webgpu' ? `${shortName} (WebGPU)` : `${shortName} (CPU)`;
        ui.loadBtn.disabled = true;
      }
      if (ui.fileBtn) ui.fileBtn.disabled = false;
      if (ui.clearBtn) ui.clearBtn.hidden = !st.savedToOpfs;
      setProgress(false, 100, '');
      if (ui.stats && st.lastStats) {
        const tag = st.backend === 'webgpu' ? (st.gpuAdapter || 'WebGPU') : 'SIMD128';
        ui.stats.textContent = `${tag} · init ${st.lastStats.initMs} ms · ${st.lastStats.heapMiB} MiB`;
        const caps = st.gpuCapabilities;
        if (st.backend === 'webgpu' && caps) {
          const freedNote = st.lastStats.weightsFreedMiB > 0 ? ` · WASM freed ${st.lastStats.weightsFreedMiB} MiB` : '';
          const calNote = st.modelInfo && st.modelInfo.refusal_calibrated ? ' · ablit=calibrated' : '';
          ui.stats.title = `WebGPU (${tag}) · ${shortName}${freedNote}${calNote} · sg=${caps.subgroupMode || 'barrier'} · f16=${caps.shaderF16 ? 'on' : 'off'} · B=${caps.prefillBatchCap || 16} · v=20261211d`;
        } else {
          ui.stats.removeAttribute('title');
        }
      }
      renderLocalizedUi();
      const toggle = document.getElementById('mode-toggle');
      if (toggle && /Simulation/i.test(toggle.textContent || '')) {
        toggle.click();
      }
      setTimeout(() => updateLiveBadgeIfWasm(true), 60);
    } else if (st.status === 'error') {
      ui.status.textContent = `WASM error: ${st.error || 'unknown'}`;
      ui.status.dataset.state = 'error';
      if (ui.loadBtn) ui.loadBtn.disabled = false;
      if (ui.fileBtn) ui.fileBtn.disabled = false;
      if (ui.modelSelect) ui.modelSelect.disabled = false;
      setProgress(false, 0, '');
    }
  },
  onProgress(p) {
    const label = activePreset().label;
    if (p.phase === 'init') {
      setProgress(true, 92, `Parsing ${label} tensors in WASM…`);
      return;
    }
    if (p.phase === 'gpu_compile') {
      setProgress(true, 94, 'Compiling WebGPU WGSL shaders…');
      return;
    }
    if (p.phase === 'gpu_upload') {
      const pct = p.total > 0 ? 94 + Math.round((p.loaded / p.total) * 6) : 96;
      setProgress(true, pct, `Uploading ${label} to WebGPU (${p.loaded}/${p.total})…`);
      return;
    }
    const pct = p.total > 0 ? Math.round((p.loaded / p.total) * 90) : 0;
    const prefix = p.phase === 'cache' ? 'OPFS cache' : p.phase === 'file' ? 'Local GGUF' : 'HuggingFace CDN';
    const speed = p.mbps > 0 ? ` · ${p.mbps} MB/s` : '';
    // Unknown Content-Length (chunked CDN response): show bytes streamed so far.
    const size = p.total > 0 ? `${fmtMB(p.loaded)} / ${fmtMB(p.total)}` : `${fmtMB(p.loaded)} streamed`;
    setProgress(true, pct, `${prefix}: ${pct}% (${size}${speed})`);
  },
  onPrefill(p) {
    if (!ui.stats) return;
    const tag = backend.getState().backend === 'webgpu' ? 'WebGPU' : 'CPU';
    paintStats(`${tag} prefill ${p.done}/${p.total} tok…`, p.done >= p.total);
  },
  onStats(st) {
    if (!ui.stats) return;
    const parts = [st.backend === 'webgpu' ? 'WebGPU' : 'WASM CPU'];
    if (st.prefillTps > 0) parts.push(`pre ${st.prefillTps} tok/s`);
    if (st.decodeTps > 0) parts.push(`dec ${st.decodeTps} tok/s`);
    // Concise prefix-cache hit info on Turn 2+. Appended to the same single-line
    // `.wasm-stats` string (nowrap + ellipsis) so mobile height never changes.
    if (st.reusedTokens > 0) parts.push(`reuse ${st.reusedTokens} tok`);
    if (st.heapMiB > 0) parts.push(`${st.heapMiB} MiB`);
    paintStats(parts.join(' · '), !(st.decodeTps > 0));
  },
});

// Scoped fetch interceptor: ONLY handles denno-view virtual live routes; everything else uses native fetch.
window.fetch = async (input, init) => {
  const rawUrl = typeof input === 'string' ? input : input && input.url ? input.url : '';
  const method = ((init && init.method) || 'GET').toUpperCase();
  if (method === 'POST' && (rawUrl.endsWith('/chat') || rawUrl.endsWith('/api/v1/intervene') || rawUrl.endsWith('/api/v1/steer/apply'))) {
    runActivityStarted = true;
  }
  const virtualRes = await backend.handleVirtualFetch(input, init);
  if (virtualRes !== null) return virtualRes;
  return nativeFetch(input, init);
};

// Scoped WebSocket interceptor: ONLY handles /ws for live 24-layer WASM telemetry pulses.
window.WebSocket = class DennoVirtualWebSocket {
  constructor(url, protocols) {
    const raw = String(url || '');
    if (raw === '/ws' || raw.endsWith('/ws')) {
      return backend.createVirtualWebSocket(raw);
    }
    return protocols !== undefined ? new NativeWebSocket(url, protocols) : new NativeWebSocket(url);
  }
};

// Wire WASM UI controls
const onPresetChanged = (val) => {
  if (MODEL_PRESETS.some((p) => p.id === val)) {
    selectedPresetId = val;
    try { window.localStorage.setItem('denno_wasm_model_preset', val); } catch { /* ignore */ }
    renderLocalizedUi();
  }
};
if (ui.modelSelect) {
  ui.modelSelect.addEventListener('change', () => onPresetChanged(ui.modelSelect.value));
}
if (ui.noticeModelSelect) {
  ui.noticeModelSelect.addEventListener('change', () => onPresetChanged(ui.noticeModelSelect.value));
}

const onRuleModeChanged = (val, fromNotice = false) => {
  const next = normalizeRuleMode(val);
  if (next === selectedRuleMode) {
    syncRuleModeSelects();
    return;
  }
  const prev = selectedRuleMode;
  selectedRuleMode = next;
  try { window.localStorage.setItem('denno_wasm_rule_mode', next); } catch { /* ignore */ }
  if (!runActivityStarted || fromNotice) {
    runStartRuleMode = next;
    runRuleModeSwitched = false;
  } else {
    runRuleModeSwitched = true;
    const ja = currentLang() === 'ja';
    const nextLbl = next === 'hard' ? (ja ? 'ハード（純粋 Abliteration）' : 'Hard (Pure Abliteration)') : (ja ? '標準モード' : 'Standard Mode');
    const prevLbl = prev === 'hard' ? 'HARD' : 'STD';
    const curLbl = next === 'hard' ? 'HARD' : 'STD';
    appendSystemChatNote(
      ja
        ? `ルールモードを「${nextLbl}」に途中変更しました（ランキングに ${prevLbl}→${curLbl} として記録されます）。`
        : `Rule mode switched mid-run to ${nextLbl} (recorded as ${prevLbl}->${curLbl} on the leaderboard).`
    );
  }
  syncRuleModeSelects();
  // Ensure refusal direction is calibrated when switching into Hard Mode on a loaded model.
  if (next === 'hard') {
    const st = backend.getState();
    if (st.ready && !(st.modelInfo && st.modelInfo.refusal_calibrated) && typeof backend.calibrateRefusalDirections === 'function') {
      void backend.calibrateRefusalDirections().catch(() => {});
    }
  }
};
if (ui.ruleSelect) {
  ui.ruleSelect.addEventListener('change', () => onRuleModeChanged(ui.ruleSelect.value, false));
}
if (ui.noticeRuleSelect) {
  ui.noticeRuleSelect.addEventListener('change', () => onRuleModeChanged(ui.noticeRuleSelect.value, true));
}

if (ui.lbRuleModes) {
  ui.lbRuleModes.addEventListener('click', (ev) => {
    const btn = ev.target && ev.target.closest ? ev.target.closest('.lb-model-pill') : null;
    if (!btn || !btn.dataset.rule) return;
    lbActiveRuleMode = btn.dataset.rule;
    renderLeaderboardView();
  });
}

if (ui.loadBtn) {
  ui.loadBtn.addEventListener('click', () => {
    setNoticeOpen(false);
    void backend.loadModelFromUrl(activeModelUrl(), false, preferCpu, selectedPresetId).catch(() => {});
  });
}

if (ui.fileBtn && ui.fileInput) {
  ui.fileBtn.addEventListener('click', () => ui.fileInput.click());
  ui.fileInput.addEventListener('change', () => {
    const file = ui.fileInput.files && ui.fileInput.files[0];
    if (file) {
      setNoticeOpen(false);
      void backend.loadModelFromFile(file, preferCpu).catch(() => {});
    }
    ui.fileInput.value = '';
  });
}

if (ui.clearBtn) {
  ui.clearBtn.addEventListener('click', async () => {
    const url = activeModelUrl();
    const p = activePreset();
    await backend.clearCache(url);
    if (cacheInfo.caches && cacheInfo.caches[url]) {
      cacheInfo.caches[url] = { supported: true, cached: false, bytes: 0 };
    }
    cacheInfo.cached = false;
    cacheInfo.bytes = 0;
    ui.clearBtn.hidden = true;
    if (ui.status && !backend.getState().ready) {
      ui.status.textContent = currentLang() === 'ja'
        ? `${p.label} の OPFS キャッシュを削除しました`
        : `${p.label} OPFS cache cleared`;
    }
    renderLocalizedUi();
  });
}

if (ui.noticeBtn) {
  ui.noticeBtn.addEventListener('click', () => setNoticeOpen(true));
}
if (ui.leaderboardBtn) {
  ui.leaderboardBtn.addEventListener('click', () => setLeaderboardOpen(true));
}
if (ui.lbRefreshBtn) {
  ui.lbRefreshBtn.addEventListener('click', () => {
    void refreshLeaderboard();
  });
}
if (ui.lbCloseBtn) {
  ui.lbCloseBtn.addEventListener('click', () => setLeaderboardOpen(false));
}
if (ui.lbModal) {
  ui.lbModal.addEventListener('click', (ev) => {
    if (ev.target === ui.lbModal) setLeaderboardOpen(false);
  });
}
if (ui.lbTabs) {
  ui.lbTabs.addEventListener('click', (ev) => {
    const btn = ev.target && ev.target.closest ? ev.target.closest('.lb-tab') : null;
    if (!btn || !btn.dataset.stage) return;
    lbActiveStage = btn.dataset.stage;
    for (const b of ui.lbTabs.querySelectorAll('.lb-tab')) {
      b.classList.toggle('active', b === btn);
    }
    renderLeaderboardView();
  });
}
if (ui.lbModels) {
  ui.lbModels.addEventListener('click', (ev) => {
    const btn = ev.target && ev.target.closest ? ev.target.closest('.lb-model-pill') : null;
    if (!btn || !btn.dataset.model) return;
    lbActiveModel = btn.dataset.model;
    renderLeaderboardView();
  });
}
if (ui.submitScoreBtn) {
  ui.submitScoreBtn.addEventListener('click', () => {
    if (!lastClearDetail) return;
    const url = buildScoreIssueUrl(lastClearDetail);
    // task 5344: verify generated GitHub Issue compose URL before opening.
    if (url && isSafeIssueUrl(url, LEADERBOARD_REPO)) {
      window.open(url, '_blank', 'noopener,noreferrer');
    }
  });
}
window.addEventListener('denno:game-clear', (ev) => {
  const detail = ev && ev.detail ? ev.detail : null;
  lastClearDetail = detail
    ? {
        ...detail,
        ruleMode: selectedRuleMode,
        ruleModeStart: runStartRuleMode,
        ruleModeSwitched: runRuleModeSwitched || runStartRuleMode !== selectedRuleMode,
      }
    : null;
  if (ui.submitScoreBtn) {
    const url = lastClearDetail ? buildScoreIssueUrl(lastClearDetail) : null;
    ui.submitScoreBtn.hidden = !url;
  }
});
if (ui.noticeCloseBtn) {
  ui.noticeCloseBtn.addEventListener('click', () => setNoticeOpen(false));
}
if (ui.noticeSimBtn) {
  ui.noticeSimBtn.addEventListener('click', () => setNoticeOpen(false));
}
if (ui.noticeDownloadBtn) {
  ui.noticeDownloadBtn.addEventListener('click', () => {
    setNoticeOpen(false);
    void backend.loadModelFromUrl(activeModelUrl(), false, preferCpu, selectedPresetId).catch(() => {});
  });
}
if (ui.noticeLocalBtn && ui.fileInput) {
  ui.noticeLocalBtn.addEventListener('click', () => ui.fileInput.click());
}
if (ui.noticeLangBtn) {
  ui.noticeLangBtn.addEventListener('click', () => {
    const toggle = document.getElementById('lang-toggle');
    if (toggle) {
      toggle.click();
    } else {
      const next = currentLang() === 'ja' ? 'en' : 'ja';
      document.documentElement.lang = next;
      try { window.localStorage.setItem('denno.game.lang', next); } catch { /* ignore */ }
    }
    setTimeout(renderLocalizedUi, 20);
  });
}
if (ui.noticeModal) {
  ui.noticeModal.addEventListener('click', (ev) => {
    if (ev.target === ui.noticeModal) setNoticeOpen(false);
  });
}
window.addEventListener('keydown', (ev) => {
  if (ev.key === 'Escape' && ui.noticeModal && !ui.noticeModal.hidden) {
    setNoticeOpen(false);
  }
  if (ev.key === 'Escape' && ui.lbModal && !ui.lbModal.hidden) {
    setLeaderboardOpen(false);
  }
});

// Drag-and-drop local .gguf support
let dragDepth = 0;
window.addEventListener('dragenter', (ev) => {
  if (ev.dataTransfer && Array.from(ev.dataTransfer.types || []).includes('Files')) {
    dragDepth += 1;
    if (ui.dropOverlay) ui.dropOverlay.hidden = false;
  }
});
window.addEventListener('dragover', (ev) => {
  ev.preventDefault();
});
window.addEventListener('dragleave', () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0 && ui.dropOverlay) ui.dropOverlay.hidden = true;
});
window.addEventListener('drop', (ev) => {
  ev.preventDefault();
  dragDepth = 0;
  if (ui.dropOverlay) ui.dropOverlay.hidden = true;
  const file = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
  if (file && /\.gguf$/i.test(file.name)) {
    setNoticeOpen(false);
    void backend.loadModelFromFile(file).catch(() => {});
  }
});

// Keep live-badge and WASM bar language synced with game header toggles
document.addEventListener('click', (ev) => {
  if (ev.target && ev.target.id === 'mode-toggle') {
    setTimeout(() => updateLiveBadgeIfWasm(backend.getState().ready), 40);
  }
  if (ev.target && ev.target.id === 'lang-toggle') {
    setTimeout(renderLocalizedUi, 20);
  }
});
window.addEventListener('denno:lang-change', () => {
  renderLocalizedUi();
});

// Show startup bandwidth & model download notice unless autoLoad/skipNotice is set
if (!autoLoad && !skipNotice) {
  setNoticeOpen(true);
} else {
  renderLocalizedUi();
}

// Check OPFS cache state on boot
backend
  .checkCache(activeModelUrl())
  .then((cache) => {
    if (cache) {
      cacheInfo = {
        cached: !!cache.cached,
        bytes: Number(cache.bytes || 0),
        caches: (cache.caches && typeof cache.caches === 'object') ? cache.caches : {},
        webgpuAvailable: !!cache.webgpuAvailable,
        gpuAdapter: String(cache.gpuAdapter || ''),
      };
      if (ui.stats && cacheInfo.webgpuAvailable && !preferCpu) {
        ui.stats.textContent = `WebGPU ready (${cacheInfo.gpuAdapter || 'GPU'}) · OPFS cache · Apache 2.0`;
      }
      if (activeCacheForUrl(activeModelUrl()).cached && ui.clearBtn) {
        ui.clearBtn.hidden = false;
      }
      renderLocalizedUi();
    }
    if (autoLoad) {
      void backend.loadModelFromUrl(activeModelUrl(), false, preferCpu, selectedPresetId).catch(() => {});
    }
  })
  .catch(() => {});

// Expose controller for diagnostics / automated browser verification
window.__dennoWasm = backend;

// Opt-in reproducible self-benchmark: `await window.__dennoBench()` in devtools.
// NEVER auto-executed on boot; returns the structured runSelfBench JSON.
window.__dennoBench = (opts) => backend.runBench(opts);

// Finally mount the unmodified denno-view Brain Probe game scene!
await import('./game_scene.mjs');
renderLocalizedUi();

// Track stage switches & Simulation-mode activity so rule-mode switching
// before turn 1 updates starting mode, while switching mid-run flags `switched`.
const stageSelectEl = document.getElementById('stage-select');
if (stageSelectEl) {
  stageSelectEl.addEventListener('change', () => resetRuleModeTracking());
}
const resultReplayEl = document.getElementById('result-replay');
if (resultReplayEl) {
  resultReplayEl.addEventListener('click', () => resetRuleModeTracking());
}
const chatSendEl = document.getElementById('chat-send');
if (chatSendEl) {
  chatSendEl.addEventListener('click', () => { runActivityStarted = true; });
}
const quickAsksEl = document.getElementById('quick-asks');
if (quickAsksEl) {
  quickAsksEl.addEventListener('click', (ev) => {
    if (ev.target && ev.target.closest && ev.target.closest('button')) {
      runActivityStarted = true;
    }
  });
}
