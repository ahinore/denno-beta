#!/usr/bin/env bash
# Build the standalone GitHub Pages static bundle (dist/pages/) for the
# denno-view Brain Probe game powered by in-browser WebAssembly Qwen3.5-0.8B.
#
# Total output size is ~3.8 MB (no GGUF model weights are stored in the repo;
# the browser fetches Qwen3.5-0.8B-Q4_K_M.gguf directly from HuggingFace Hub
# into OPFS cache on first click, or loads a local .gguf file).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$ROOT/dist/pages}"

echo "[pages] Building denno-wasm (wasm32-unknown-unknown +simd128)..."
RUSTFLAGS="${RUSTFLAGS:-} -C target-feature=+simd128" \
  cargo build --manifest-path "$ROOT/crates/denno-wasm/Cargo.toml" \
    --target wasm32-unknown-unknown --release

TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/crates/denno-wasm/target}"
WASM_BIN="$TARGET_DIR/wasm32-unknown-unknown/release/denno_wasm.wasm"
if [ ! -f "$WASM_BIN" ]; then
  WASM_BIN="$ROOT/target/wasm32-unknown-unknown/release/denno_wasm.wasm"
fi
if [ ! -f "$WASM_BIN" ]; then
  echo "[pages] ERROR: denno_wasm.wasm not found" >&2
  exit 1
fi

echo "[pages] Assembling static site in $OUT ..."
rm -rf "$OUT"
mkdir -p "$OUT/assets" "$OUT/vendor"

cp "$WASM_BIN" "$OUT/denno_wasm.wasm"

# Copy shared denno-view ESM modules used by the Brain Probe game
for mjs in \
  brain_anatomy_guide.mjs \
  brain_map.mjs \
  brain_physics.mjs \
  chat.mjs \
  frames.mjs \
  game_audio.mjs \
  game_engine.mjs \
  game_live.mjs \
  game_progression.mjs \
  game_scene.mjs \
  glb_loader.mjs; do
  cp "$ROOT/crates/denno-view/src/$mjs" "$OUT/$mjs"
done

# Copy Three.js vendor tree and Sculta high-detail 3D brain mesh
cp -R "$ROOT/crates/denno-view/src/vendor/." "$OUT/vendor/"
cp "$ROOT/crates/denno-view/src/assets/brain_sculta.glb" "$OUT/assets/brain_sculta.glb"

# Copy GitHub Pages WASM + WebGPU runtime modules & notices
cp "$ROOT/pages/game_webgpu_engine.mjs" "$OUT/game_webgpu_engine.mjs"
cp "$ROOT/pages/game_wasm_worker.mjs" "$OUT/game_wasm_worker.mjs"
cp "$ROOT/pages/game_wasm_bridge.mjs" "$OUT/game_wasm_bridge.mjs"
cp "$ROOT/pages/pages_boot.mjs" "$OUT/pages_boot.mjs"
cp "$ROOT/pages/pages.css" "$OUT/pages.css"
cp "$ROOT/pages/THIRD_PARTY_NOTICES.md" "$OUT/THIRD_PARTY_NOTICES.md"
[ -f "$ROOT/LICENSE" ] && cp "$ROOT/LICENSE" "$OUT/LICENSE"
touch "$OUT/.nojekyll"

# Rewrite root-relative paths inside dist/pages/ for sub-path hosting (/denno-beta/)
python3 - "$ROOT/crates/denno-view/src/game.html" "$OUT" << 'PY'
import pathlib, sys

src_html = pathlib.Path(sys.argv[1]).read_text(encoding='utf-8')
out_dir = pathlib.Path(sys.argv[2])

# 1. Adapt game_scene.mjs & vendor/*.js imports to relative ./ paths
scene_path = out_dir / 'game_scene.mjs'
scene = scene_path.read_text(encoding='utf-8')
scene = scene.replace("'/vendor/", "'./vendor/").replace('"/vendor/', '"./vendor/')
scene = scene.replace("'/assets/brain_sculta.glb'", "'./assets/brain_sculta.glb'")
scene = scene.replace('"/assets/brain_sculta.glb"', '"./assets/brain_sculta.glb"')
scene_path.write_text(scene, encoding='utf-8')

# Fix any root-relative /vendor/ imports inside Three.js addons if present
for js_file in (out_dir / 'vendor').rglob('*.js'):
    txt = js_file.read_text(encoding='utf-8')
    if "'/vendor/" in txt or '"/vendor/' in txt:
        depth = len(js_file.relative_to(out_dir / 'vendor').parts) - 1
        prefix = '../' * depth if depth > 0 else './'
        txt = txt.replace("'/vendor/", f"'{prefix}").replace('"/vendor/', f'"{prefix}')
        js_file.write_text(txt, encoding='utf-8')

# 2. Generate dist/pages/index.html from game.html with WASM Qwen3.5-0.8B bar & CSP
csp_meta = (
    '<meta http-equiv="Content-Security-Policy" content="'
    "default-src 'self'; "
    "script-src 'self' 'wasm-unsafe-eval'; "
    "worker-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "connect-src 'self' https://huggingface.co https://*.hf.co https://*.huggingface.co; "
    "object-src 'none'; "
    "base-uri 'self'"
    '">\n'
    '<link rel="stylesheet" href="./pages.css">\n'
)

wasm_bar = """
<div id="wasm-bar" class="wasm-bar" role="region" aria-label="In-browser WASM LLM">
  <span id="wasm-status" class="wasm-status" data-state="idle">WASM Qwen3.5-0.8B (not loaded · Sim ready)</span>
  <button id="wasm-load-btn" class="wasm-btn" type="button">Load Qwen3.5-0.8B (508 MB)</button>
  <button id="wasm-file-btn" class="wasm-btn ghost" type="button">Local .gguf</button>
  <input id="wasm-file-input" type="file" accept=".gguf" hidden>
  <button id="wasm-clear-btn" class="wasm-btn ghost" type="button" hidden>Clear Cache</button>
  <div id="wasm-progress-wrap" class="wasm-progress-wrap" hidden>
    <div class="wasm-progress-track"><div id="wasm-progress-fill" class="wasm-progress-fill"></div></div>
    <span id="wasm-progress-text" class="wasm-progress-text">0%</span>
  </div>
  <span id="wasm-stats" class="wasm-stats">WebGPU + WASM SIMD128 · OPFS cache · Apache 2.0</span>
</div>
"""

license_details = """
  <details>
    <summary>WASM · Qwen3.5-0.8B &amp; licenses</summary>
    <div class="drawer-body wasm-license-box">
      <p>Runs <b>Qwen3.5-0.8B (Q4_K_M, 508 MB)</b> completely inside your browser via Rust WebAssembly SIMD128. Weights are fetched directly from HuggingFace Hub and cached locally in OPFS (or loaded from a local <code>.gguf</code> file).</p>
      <p>Model: <a href="https://huggingface.co/Qwen/Qwen3.5-0.8B" target="_blank" rel="noopener noreferrer">Qwen3.5-0.8B</a> (Alibaba Cloud / Qwen Team, <b>Apache License 2.0</b>) · GGUF: <a href="https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF" target="_blank" rel="noopener noreferrer">unsloth/Qwen3.5-0.8B-GGUF</a> · 3D: Three.js (MIT) &amp; Sculta · <a href="./THIRD_PARTY_NOTICES.md" target="_blank" rel="noopener noreferrer">Notices</a></p>
    </div>
  </details>
"""

drop_overlay = """
<div id="wasm-drop-overlay" class="wasm-drop-overlay" hidden>Drop local Qwen3.5-0.8B .gguf file to load into WebAssembly</div>
"""

html = src_html
assert '</head>' in html, 'missing </head>'
assert '</header>' in html, 'missing </header>'
assert '</aside>' in html, 'missing </aside>'
assert '<script type="module" src="/game_scene.mjs"></script>' in html, 'missing module script'

html = html.replace('</head>', csp_meta + '</head>', 1)
html = html.replace('</header>', '</header>' + wasm_bar, 1)
html = html.replace('</aside>', license_details + '</aside>', 1)
html = html.replace(
    '<script type="module" src="/game_scene.mjs"></script>',
    drop_overlay + '<script type="module" src="./pages_boot.mjs"></script>',
    1,
)
(out_dir / 'index.html').write_text(html, encoding='utf-8')
print('[pages] Generated index.html and rewrote relative module paths OK')
PY

echo "[pages] Bundle size summary:"
du -sh "$OUT"
ls -lh "$OUT/index.html" "$OUT/denno_wasm.wasm" "$OUT/assets/brain_sculta.glb"
