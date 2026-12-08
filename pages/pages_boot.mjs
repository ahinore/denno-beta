// GitHub Pages bootstrap for denno-view Brain Probe + in-browser WASM Qwen3.5-0.8B.
// Installs scoped virtual fetch/WebSocket hooks for /api/v1/*, /chat, /ws BEFORE
// dynamically importing ./game_scene.mjs so the unmodified game UI seamlessly runs
// both instant Simulation mode and real in-browser Qwen3.5-0.8B WASM inference.

import { createWasmBackend, resolveSafeModelUrl } from './game_wasm_bridge.mjs';

const nativeFetch = window.fetch.bind(window);
const NativeWebSocket = window.WebSocket;

const params = new URLSearchParams(window.location.search);
const configuredModelUrl = resolveSafeModelUrl(params.get('model'));
const autoLoad = params.get('autoload') === '1';
const preferCpu = params.get('backend') === 'cpu';

const worker = new Worker(new URL('./game_wasm_worker.mjs', import.meta.url), { type: 'module' });
const wasmUrl = new URL('./denno_wasm.wasm', import.meta.url).href;

const ui = {
  bar: document.getElementById('wasm-bar'),
  status: document.getElementById('wasm-status'),
  loadBtn: document.getElementById('wasm-load-btn'),
  fileBtn: document.getElementById('wasm-file-btn'),
  fileInput: document.getElementById('wasm-file-input'),
  clearBtn: document.getElementById('wasm-clear-btn'),
  progressWrap: document.getElementById('wasm-progress-wrap'),
  progressFill: document.getElementById('wasm-progress-fill'),
  progressText: document.getElementById('wasm-progress-text'),
  stats: document.getElementById('wasm-stats'),
  dropOverlay: document.getElementById('wasm-drop-overlay'),
};

function fmtMB(bytes) {
  return (Number(bytes || 0) / 1048576).toFixed(1) + ' MB';
}

function setProgress(visible, pct, label) {
  if (!ui.progressWrap) return;
  ui.progressWrap.hidden = !visible;
  if (ui.progressFill) ui.progressFill.style.width = Math.max(0, Math.min(100, pct)) + '%';
  if (ui.progressText) ui.progressText.textContent = label || '';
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

const backend = createWasmBackend({
  worker,
  wasmUrl,
  modelUrl: configuredModelUrl,
  getLang: () => (document.documentElement && document.documentElement.lang === 'ja' ? 'ja' : 'en'),
  onStatus(st) {
    if (!ui.status) return;
    if (st.status === 'idle') {
      ui.status.textContent = 'WASM Qwen3.5-0.8B (not loaded)';
      ui.status.dataset.state = 'idle';
      if (ui.loadBtn) ui.loadBtn.disabled = false;
      if (ui.fileBtn) ui.fileBtn.disabled = false;
      setProgress(false, 0, '');
    } else if (st.status === 'loading') {
      ui.status.textContent = 'Loading Qwen3.5-0.8B…';
      ui.status.dataset.state = 'loading';
      if (ui.loadBtn) ui.loadBtn.disabled = true;
      if (ui.fileBtn) ui.fileBtn.disabled = true;
    } else if (st.status === 'ready') {
      const accel = st.backend === 'webgpu' ? 'WebGPU' : 'WASM CPU';
      ui.status.textContent = st.fromCache
        ? `${accel} · Qwen3.5-0.8B ready (OPFS cache)`
        : `${accel} · Qwen3.5-0.8B ready`;
      ui.status.dataset.state = 'ready';
      ui.status.dataset.backend = st.backend || 'cpu';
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
      }
      const toggle = document.getElementById('mode-toggle');
      if (toggle && /Simulation/i.test(toggle.textContent || '')) {
        toggle.click();
      }
      setTimeout(() => updateLiveBadgeIfWasm(true), 60);
    } else if (st.status === 'error') {
      ui.status.textContent = 'WASM error: ' + (st.error || 'load failed');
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
    setProgress(true, pct, `${prefix}: ${pct}% (${fmtMB(p.loaded)} / ${fmtMB(p.total)}${speed})`);
  },
  onPrefill(p) {
    if (ui.stats) {
      const tag = backend.getState().backend === 'webgpu' ? 'WebGPU' : 'CPU';
      ui.stats.textContent = `${tag} prefill ${p.done}/${p.total} tok…`;
    }
  },
  onStats(st) {
    if (!ui.stats) return;
    const parts = [st.backend === 'webgpu' ? 'WebGPU' : 'WASM CPU'];
    if (st.prefillTps > 0) parts.push(`pre ${st.prefillTps} tok/s`);
    if (st.decodeTps > 0) parts.push(`dec ${st.decodeTps} tok/s`);
    if (st.heapMiB > 0) parts.push(`${st.heapMiB} MiB`);
    ui.stats.textContent = parts.join(' · ');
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
    void backend.loadModelFromUrl(configuredModelUrl, false, preferCpu).catch(() => {});
  });
}

if (ui.fileBtn && ui.fileInput) {
  ui.fileBtn.addEventListener('click', () => ui.fileInput.click());
  ui.fileInput.addEventListener('change', () => {
    const file = ui.fileInput.files && ui.fileInput.files[0];
    if (file) void backend.loadModelFromFile(file, preferCpu).catch(() => {});
    ui.fileInput.value = '';
  });
}

if (ui.clearBtn) {
  ui.clearBtn.addEventListener('click', async () => {
    await backend.clearCache();
    ui.clearBtn.hidden = true;
    if (ui.status && !backend.getState().ready) {
      ui.status.textContent = 'OPFS cache cleared (508 MB freed)';
    }
  });
}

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
    void backend.loadModelFromFile(file).catch(() => {});
  }
});

// Keep live-badge synced when user toggles mode manually after WASM is ready
document.addEventListener('click', (ev) => {
  if (ev.target && ev.target.id === 'mode-toggle') {
    setTimeout(() => updateLiveBadgeIfWasm(backend.getState().ready), 40);
  }
});

// Check OPFS cache state on boot
backend
  .checkCache()
  .then((cache) => {
    if (cache) {
      if (ui.stats && cache.webgpuAvailable && !preferCpu) {
        ui.stats.textContent = `WebGPU ready (${cache.gpuAdapter || 'GPU'}) · OPFS cache · Apache 2.0`;
      }
      if (cache.cached) {
        if (ui.loadBtn) ui.loadBtn.textContent = 'Load Qwen3.5 (Cached · <1s)';
        if (ui.clearBtn) ui.clearBtn.hidden = false;
        if (ui.status) ui.status.textContent = `Qwen3.5-0.8B cached (${fmtMB(cache.bytes)})`;
      }
    }
    if (autoLoad) {
      void backend.loadModelFromUrl(configuredModelUrl, false, preferCpu).catch(() => {});
    }
  })
  .catch(() => {});

// Expose controller for diagnostics / automated browser verification
window.__dennoWasm = backend;

// Finally mount the unmodified denno-view Brain Probe game scene!
await import('./game_scene.mjs');
