// GitHub Pages bootstrap for denno-view Brain Probe + in-browser WASM Qwen3.5-0.8B.
// Installs scoped virtual fetch/WebSocket hooks for /api/v1/*, /chat, /ws BEFORE
// dynamically importing ./game_scene.mjs so the unmodified game UI seamlessly runs
// both instant Simulation mode and real in-browser Qwen3.5-0.8B WASM inference.

import { createWasmBackend, resolveSafeModelUrl } from './game_wasm_bridge.mjs';
import {
  buildScoreIssueUrl,
  fetchLeaderboard,
  parseLeaderboardJson,
  listBoardModels,
  filterBoardEntries,
} from './game_leaderboard.mjs';

const nativeFetch = window.fetch.bind(window);
const NativeWebSocket = window.WebSocket;

const params = new URLSearchParams(window.location.search);
const configuredModelUrl = resolveSafeModelUrl(params.get('model'));
const autoLoad = params.get('autoload') === '1';
const skipNotice = params.get('skipnotice') === '1';
const preferCpu = params.get('backend') === 'cpu';

const worker = new Worker(new URL('./game_wasm_worker.mjs?v=20261209c', import.meta.url), { type: 'module' });
const wasmUrl = new URL('./denno_wasm.wasm', import.meta.url).href;

const ui = {
  bar: document.getElementById('wasm-bar'),
  status: document.getElementById('wasm-status'),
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

let cacheInfo = { cached: false, bytes: 0, webgpuAvailable: false, gpuAdapter: '' };
let lastClearDetail = null;
let lbActiveStage = 'orchid';
let lbActiveModel = 'all';
let lbCache = parseLeaderboardJson(null);
let lbLoaded = false;
let lbLastErr = '';

function currentLang() {
  if (document.documentElement && document.documentElement.lang === 'en') return 'en';
  if (document.documentElement && document.documentElement.lang === 'ja') return 'ja';
  try {
    const saved = window.localStorage.getItem('denno_game_lang');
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

  if (st.status === 'idle') {
    if (ui.status) {
      if (cacheInfo.cached) {
        ui.status.textContent = ja
          ? `Qwen3.5-0.8B キャッシュ済（${fmtMB(cacheInfo.bytes)}・追加通信 0 MB）`
          : `Qwen3.5-0.8B cached (${fmtMB(cacheInfo.bytes)} · 0 MB download)`;
      } else {
        ui.status.textContent = ja
          ? 'Qwen3.5-0.8B（未読込・初回約533MB通信 / Wi-Fi推奨）'
          : 'Qwen3.5-0.8B (not loaded · ~533 MB 1st download, Wi-Fi rec.)';
      }
    }
    if (ui.loadBtn && !ui.loadBtn.disabled) {
      ui.loadBtn.textContent = cacheInfo.cached
        ? (ja ? 'Qwen3.5 起動（キャッシュ済・0 MB）' : 'Load Qwen3.5 (Cached · 0 MB)')
        : (ja ? 'Qwen3.5-0.8B 読込 (~533 MB)' : 'Load Qwen3.5-0.8B (~533 MB)');
    }
  }

  if (ui.noticeTitle) {
    ui.noticeTitle.textContent = ja
      ? '🧠 Brain Probe — 開始前のご注意（モデル通信量）'
      : '🧠 Brain Probe — Before You Start (Model Download Notice)';
  }
  if (ui.noticeLangBtn) ui.noticeLangBtn.textContent = ja ? 'English' : '日本語';
  if (ui.noticeWarn) ui.noticeWarn.classList.toggle('cached', !!cacheInfo.cached);

  if (ui.noticeWarnTitle && ui.noticeWarnBody) {
    if (cacheInfo.cached) {
      ui.noticeWarnTitle.textContent = ja
        ? `✅ Qwen3.5-0.8B はブラウザにキャッシュ済みです（追加通信 0 MB）`
        : `✅ Qwen3.5-0.8B is already cached in your browser (0 MB download)`;
      ui.noticeWarnBody.textContent = ja
        ? `保存済みモデル（${fmtMB(cacheInfo.bytes)}）を使って通信量ゼロ・約 1〜2 秒で起動できます。`
        : `Ready to launch from local OPFS cache (${fmtMB(cacheInfo.bytes)}) in ~1–2 s with zero network traffic.`;
    } else {
      ui.noticeWarnTitle.textContent = ja
        ? '⚠ 初回ダウンロード時のみ約 533 MB（508 MiB）の通信が発生します'
        : '⚠ First-time download uses ~533 MB (508 MiB) of bandwidth';
      ui.noticeWarnBody.textContent = ja
        ? 'ブラウザ内で本物の LLM（Qwen3.5-0.8B-Q4_K_M・Apache 2.0）を動かす場合、初回のみ HuggingFace から約 533 MB のモデルデータを取得します。Wi-Fi 環境でのご利用を推奨します（モバイル回線・従量課金回線にご注意ください）。'
        : 'Running the real in-browser LLM (Qwen3.5-0.8B-Q4_K_M, Apache 2.0) fetches ~533 MB of weights from HuggingFace on the first launch. Wi-Fi is recommended (avoid metered or mobile data plans).';
    }
  }

  if (ui.noticeLi1) {
    ui.noticeLi1.textContent = ja
      ? '2回目以降は通信不要：取得したモデルはブラウザ内（OPFS）に保存され、次回からは通信量 0 MB・約 1〜2 秒で起動します（上部バーの「キャッシュ削除」でいつでも解放できます）。'
      : 'Cached after first load (0 MB next time): Weights stay in local browser OPFS storage for ~1–2 s reload and can be removed anytime via "Clear Cache".';
  }
  if (ui.noticeLi2) {
    ui.noticeLi2.textContent = ja
      ? '通信量ゼロでもすぐ遊べます：ダウンロードせずにシミュレーションモードで開始したり、手元の .gguf ファイルを読み込むことも可能です。'
      : 'Zero-download play available: Start immediately in Simulation mode (0 MB) or load a local .gguf file from your device.';
  }
  if (ui.noticeLi3) {
    ui.noticeLi3.textContent = ja
      ? 'WebGPU / WASM 自動切替：対応ブラウザでは WebGPU で高速推論（非対応時は WASM SIMD128 CPU へ自動フォールバック）します。'
      : 'WebGPU + WASM fallback: Automatically accelerates inference on WebGPU when available, or falls back to WASM SIMD128 CPU.';
  }

  if (ui.noticeDownloadBtn) {
    ui.noticeDownloadBtn.textContent = cacheInfo.cached
      ? (ja ? 'キャッシュ済み Qwen3.5-0.8B で開始（0 MB・約1〜2秒）' : 'Start Cached Qwen3.5-0.8B (0 MB · ~1–2 s)')
      : (ja ? 'Qwen3.5-0.8B をダウンロードして開始（約 533 MB）' : 'Download & Start Qwen3.5-0.8B (~533 MB)');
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

function renderLeaderboardView() {
  if (!ui.lbList) return;
  const ja = currentLang() === 'ja';
  renderLeaderboardModelBar();
  const rows = filterBoardEntries(lbCache, lbActiveStage, lbActiveModel);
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
    badge.textContent = st.backend === 'webgpu' ? 'WebGPU · Qwen3.5-0.8B' : 'WASM · Qwen3.5-0.8B';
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
  onStatus(st) {
    if (!ui.status) return;
    if (st.status === 'idle') {
      ui.status.dataset.state = 'idle';
      if (ui.loadBtn) ui.loadBtn.disabled = false;
      if (ui.fileBtn) ui.fileBtn.disabled = false;
      setProgress(false, 0, '');
      renderLocalizedUi();
    } else if (st.status === 'loading') {
      ui.status.textContent = currentLang() === 'ja' ? 'Qwen3.5-0.8B 読込中…' : 'Loading Qwen3.5-0.8B…';
      ui.status.dataset.state = 'loading';
      if (ui.loadBtn) ui.loadBtn.disabled = true;
      if (ui.fileBtn) ui.fileBtn.disabled = true;
    } else if (st.status === 'ready') {
      const accel = st.backend === 'webgpu' ? 'WebGPU' : 'WASM CPU';
      if (st.savedToOpfs) cacheInfo.cached = true;
      ui.status.textContent = st.fromCache
        ? `${accel} · Qwen3.5-0.8B ready (OPFS cache)`
        : `${accel} · Qwen3.5-0.8B ready`;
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
      if (ui.loadBtn) {
        ui.loadBtn.textContent = st.backend === 'webgpu' ? 'Qwen3.5 (WebGPU)' : 'Qwen3.5 (CPU)';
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
          ui.stats.title = `WebGPU (${tag}) · sg=${caps.subgroupMode || 'barrier'} · f16=${caps.shaderF16 ? 'on' : 'off'} · B=${caps.prefillBatchCap || 16} · v=20261209c`;
        } else {
          ui.stats.removeAttribute('title');
        }
      }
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
      setProgress(false, 0, '');
    }
  },
  onProgress(p) {
    if (p.phase === 'init') {
      setProgress(true, 92, 'Parsing Qwen3.5-0.8B tensors in WASM…');
      return;
    }
    if (p.phase === 'gpu_compile') {
      setProgress(true, 94, 'Compiling WebGPU WGSL shaders…');
      return;
    }
    if (p.phase === 'gpu_upload') {
      const pct = p.total > 0 ? 94 + Math.round((p.loaded / p.total) * 6) : 96;
      setProgress(true, pct, `Uploading Qwen3.5-0.8B to WebGPU (${p.loaded}/${p.total})…`);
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
if (ui.loadBtn) {
  ui.loadBtn.addEventListener('click', () => {
    setNoticeOpen(false);
    void backend.loadModelFromUrl(configuredModelUrl, false, preferCpu).catch(() => {});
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
    await backend.clearCache();
    cacheInfo.cached = false;
    cacheInfo.bytes = 0;
    ui.clearBtn.hidden = true;
    if (ui.status && !backend.getState().ready) {
      ui.status.textContent = currentLang() === 'ja'
        ? 'OPFS キャッシュを削除しました（約 533 MB 解放）'
        : 'OPFS cache cleared (~533 MB freed)';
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
    if (url) window.open(url, '_blank', 'noopener,noreferrer');
  });
}
window.addEventListener('denno:game-clear', (ev) => {
  lastClearDetail = ev && ev.detail ? ev.detail : null;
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
    void backend.loadModelFromUrl(configuredModelUrl, false, preferCpu).catch(() => {});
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
      try { window.localStorage.setItem('denno_game_lang', next); } catch { /* ignore */ }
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

// Show startup bandwidth & model download notice unless autoLoad/skipNotice is set
if (!autoLoad && !skipNotice) {
  setNoticeOpen(true);
} else {
  renderLocalizedUi();
}

// Check OPFS cache state on boot
backend
  .checkCache()
  .then((cache) => {
    if (cache) {
      cacheInfo = {
        cached: !!cache.cached,
        bytes: Number(cache.bytes || 0),
        webgpuAvailable: !!cache.webgpuAvailable,
        gpuAdapter: String(cache.gpuAdapter || ''),
      };
      if (ui.stats && cacheInfo.webgpuAvailable && !preferCpu) {
        ui.stats.textContent = `WebGPU ready (${cacheInfo.gpuAdapter || 'GPU'}) · OPFS cache · Apache 2.0`;
      }
      if (cacheInfo.cached && ui.clearBtn) {
        ui.clearBtn.hidden = false;
      }
      renderLocalizedUi();
    }
    if (autoLoad) {
      void backend.loadModelFromUrl(configuredModelUrl, false, preferCpu).catch(() => {});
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
