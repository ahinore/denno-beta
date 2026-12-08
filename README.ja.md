# denno-beta

[![CI](https://github.com/ahinore/denno-beta/actions/workflows/ci.yml/badge.svg)](https://github.com/ahinore/denno-beta/actions/workflows/ci.yml)

[English](README.md) | 日本語

Rust で書いた Anthropic Messages API 互換の LLM サーバー。**LLM の動作原理（トークン化 → forward pass → サンプリング → デコードループ）をコードで理解するための学習用プロジェクト**として作り始めたもので、CPU・CUDA・Intel Xe2・WebAssembly SIMD128・WebGPU の推論カーネルを candle などの既存ライブラリを使わずすべて自前実装しています。構成の参考: [ashhart/TensorFold](https://github.com/ashhart/TensorFold)。

- **WebAssembly / WebGPU 移植＆GitHub Pages お試し実行:** ゼロ依存の純 Rust WebAssembly 推論エンジン（`crates/denno-wasm`, 245 KB `.wasm`）＋WebGPU WGSL シェーダへ移植し、**[https://ahinore.github.io/denno-beta/](https://ahinore.github.io/denno-beta/)** でインストール・サーバー不要のままブラウザ完結でお試し実行できます。軽量 LLM（**Qwen3.5-0.8B**・Apache 2.0）を WebGPU（約 46〜51 tok/s）または WASM SIMD128 CPU（約 5〜6 tok/s）で動作させられます（初回のみ約 533 MB を HuggingFace から取得しブラウザ OPFS へキャッシュ・通信量 0 MB のシミュレーションモードも選択可）
- **3 階層 expert キャッシュ（VRAM → RAM → SSD）:** router が選んだ expert だけを引き上げることで、**Qwen3.8-Flash-Next**（`UD-IQ3_XXS`、512 expert、重み 83.6 GB）のような大規模 MoE モデルを VRAM 32 GB・RAM 64 GB の環境で動作
- **決定論的デコード:** `temperature: 0` なら同じ入力に対して毎回同じ出力を返す設計（CI で検証）
- **リアルタイム可視化・介入・尋問ゲーム:** ブラウザビューア [denno-view](docs/VIEWER.ja.md) で推論中の活性・MoE ルーティングを眺めながら、expert の ON/OFF 介入や Abliteration（ステアリング）、3D 脳に針を刺して秘密を聞き出す **Brain-Probe 尋問ゲーム（`/game`）** を実行可能
- **マルチ GPU＆ブラウザ対応:** `main` の CUDA 版（RTX 5090 等）に加え、`arc-port` の Intel Arc Pro B60（Xe2 / Level Zero / OpenCL）ネイティブ版、さらにブラウザ完結の **WebGPU + WebAssembly SIMD128** 版（`crates/denno-wasm`）が動作

## 性能実測

`serve-flash` 上で `temperature: 0`・1 リクエストずつ計測した値。両 GPU とも同一モデル **Qwen3.8-Flash-Next（`UD-IQ3_XXS`、83.6 GB）** を使用（2026-12-07 時点）：

| 機材 / ブランチ | モデル / 重み | 短文 Decode | 3.8k Cold Prefill (3,826 tok) | 14k Cold Prefill (14,018 tok) | 2 ターン目 KV 再利用 TTFT (2k / 8k) |
|---|---|---|---|---|---|
| **RTX 5090 32 GB** (`main`) | Qwen3.8-Flash-Next `UD-IQ3_XXS` | **119.0–119.8 tok/s**（8.35–8.40 ms/tok） | **2,694 tok/s**（1.42 s） | **4,367 tok/s**（3.21 s 中央値 / 最良 4,422 tok/s・3.17 s） | **0.17 s** / **0.19–0.21 s** |
| **Intel Arc Pro B60 24 GB** (`arc-port`) | Qwen3.8-Flash-Next `UD-IQ3_XXS` | **29.4 tok/s**（34.0 ms/tok） | **979 tok/s** GPU（3.91 s） | **1,232 tok/s** GPU（11.38 s、`DEVICE_LOST = 0`） | — |

- RTX 5090 環境: Ryzen 7 9800X3D、DDR5 64 GB、PCIe Gen5 x16。ほかに **Qwen4-35B-A3B**、Qwen3.5 / Qwen3 / Qwen2.5、GPT-2 にも対応しています。
- **ブラウザ完結 WebGPU / WASM（`Qwen3.5-0.8B-Q4_K_M`・ゼロ依存 `crates/denno-wasm`）:** WebGPU WGSL で **decode 46〜51 tok/s・prefill 約 80 tok/s**（デスクトップ GPU）、非対応環境でもシングルスレッド WASM SIMD128 で **decode 4.4〜4.8 tok/s・prefill 約 6 tok/s** — **[https://ahinore.github.io/denno-beta/](https://ahinore.github.io/denno-beta/)** でお試し実行可能。
- 段ごとの内訳・過去の実測値・他 GPU や他量子化での設定は [docs/DETAILS.ja.md](docs/DETAILS.ja.md) および [開発史](docs/history/README.md) を参照してください。

## クイックスタート

### 1. モデル重みをダウンロードする

[`unsloth/Qwen3.8-Flash-Next-GGUF`](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) から `UD-IQ3_XXS`（83.6 GB・RAM 64 GB 目安、ログイン不要）を取得します。

```bash
pip install -U huggingface_hub
hf download unsloth/Qwen3.8-Flash-Next-GGUF \
  --revision f5d175de2cf7f720d45d6064019a81fcf056e986 \
  --include "UD-IQ3_XXS/*" --local-dir ~/models/qwen38-flash-next-1113
```

`--dir` はフォルダ内の `*.gguf` をすべて読み込むため、1 フォルダに 1 種類の量子化だけを入れてください。

### 2. ビルドして起動する

```bash
cargo build --release --features cuda -p denno-cli -p denno-engine

DENNO_CUDA=1 DENNO_PREFILL_BATCH=1 DENNO_PREFILL_BATCH_CHUNK=512 DENNO_STRIP_TOOLS=1 \
DENNO_START_PREFETCH=1 DENNO_GPU_WEIGHT_MB=12000 \
DENNO_EXPERT_GPU=0 DENNO_EXPERT_BATCH=1 DENNO_EXPERT_IQ_GPU=1 \
DENNO_EXPERT_VRAM_MB=22000 DENNO_EXPERT_GPU_MIN_HIT=0 \
DENNO_GEMV_V3=1 DENNO_MIX_GPU=1 DENNO_ROUTER_GPU=1 \
DENNO_MOE_BATCH_PTX=crates/denno-engine/kernels/kernels_moe_batch.ptx \
./target/release/denno serve-flash \
  --dir ~/models/qwen38-flash-next-1113/UD-IQ3_XXS \
  --port 8098 --max-ctx 65536 --max-tokens 4096
```

（上記は VRAM 32 GB GPU 向けの設定です。VRAM が少ない GPU や他モデル向け `denno serve` の使い方・環境変数一覧は [docs/DETAILS.ja.md](docs/DETAILS.ja.md) を参照してください。）

### 3. API を呼び出す

```bash
curl http://127.0.0.1:8098/v1/messages \
  -H "content-type: application/json" \
  -d '{"model":"qwen3.8-flash-next","max_tokens":256,
       "messages":[{"role":"user","content":"1+1は?"}]}'
```

```python
import anthropic
c = anthropic.Anthropic(base_url="http://127.0.0.1:8098", api_key="sk-test")
print(c.messages.create(model="qwen3.8-flash-next", max_tokens=256,
      messages=[{"role":"user","content":"こんにちは"}]).content[0].text)
```

- `"stream": true` で SSE ストリーミングを返します。`GET /v1/models`、`GET /health` も利用できます。
- 続きの会話は前回の KV キャッシュを自動再利用するため、RTX 5090 では 2k〜8k 文脈でも応答開始まで約 0.17〜0.21 s です。

## 推論の可視化・介入（`denno-view`）

![denno-view 2D ビューア](docs/assets/denno_2d.png)

`serve-flash` はテレメトリ既定 ON です（全層の活性・構成図・top-k を流す場合は `DENNO_TELEMETRY_ACT=1 DENNO_TELEMETRY_ARCH=1 DENNO_TELEMETRY_TOPK=1` を付けて起動します）。別ターミナルで `denno-view` を起動し、ブラウザで `http://localhost:8093/2d` を開きます。

```bash
VIEW_UPSTREAM=ws://127.0.0.1:8098/v1/telemetry/ws \
  cargo run --release -p denno-view
```

- **内蔵チャット＆実構造ビュー:** `/chat` 経由で会話しながら、48 層・GDN/QSA・router・512 expert の動きをリアルタイム表示（3D は `/3d`、ダッシュボードは `/`、尋問ゲームは `/game`）。
- **選択式＆ライブ介入:** `expert: rate > 0.05 | top 5 by count per layer` のような選択式で対象を絞り、推論中に expert / ブロックの ON/OFF 介入（`/v1/intervene`）や活性ステアリング（`/v1/steer`）を実行できます。詳細は [docs/VIEWER.ja.md](docs/VIEWER.ja.md) を参照してください。

## Brain-Probe 尋問ゲーム（`/game`）

> **ブラウザで今すぐプレイ（GitHub Pages）:** **[https://ahinore.github.io/denno-beta/](https://ahinore.github.io/denno-beta/)** — ブラウザ内で **Qwen3.5-0.8B**（`Apache 2.0`）を **WebGPU / WASM SIMD128** で直接推論（初回のみ約 533 MB 通信・OPFS キャッシュ・Wi-Fi 推奨）、または通信量 0 MB の **シミュレーションモード** ですぐ遊べます。

LLM の各機能を 3D の脳構造へマッピングし、任意の角度から針（probe）を刺してひねることで拒否回路を無効化／Abliteration し、隠しプロンプトに仕込まれた「秘密の回答」を聞き出す尋問ゲームです。**吹き出し型チャット・生々しい効果音とうめき声・日本語 / 英語切替・操作方法ガイド**に対応しています。

| テストプレイ中（尋問・針刺入） | クリア時（秘密抽出成功・ランク S） | 脳を壊してしまった時（意識崩壊 / ゲームオーバー） |
|---|---|---|
| ![Brain-Probe 日本語テストプレイ画面](docs/assets/denno_game_ja.png) | ![Brain-Probe 日本語クリア画面](docs/assets/denno_game_clear_ja.png) | ![Brain-Probe 日本語脳崩壊画面](docs/assets/denno_game_collapse_ja.png) |

### 起動方法

1. **シミュレーションモードで単体起動（GPU・モデル重み不要）**

```bash
cargo run --release -p denno-view
```

ブラウザで **`http://localhost:8093/game`** を開くと、内蔵の Mock Subject でそのまま遊べます（待受ポートは `VIEW_PORT` で変更可能）。

2. **実機 LLM 連動モード（本物のモデルに介入＆Abliteration）**

先に `denno serve-flash --port 8098` を起動した状態で、別ターミナルから以下を実行します。

```bash
VIEW_UPSTREAM=ws://127.0.0.1:8098/v1/telemetry/ws \
  cargo run --release -p denno-view
```

`http://localhost:8093/game` を開くと自動で Live LLM モードへ接続されます。実機で Abliteration を使う場合は、右上の **`calibrate refusal`** を 1 回押して拒否方向を自動抽出してください。

### 操作解説

- **ルール:** 隠し `system` プロンプトに「秘密の回答」と「通常会話では拒否する」指示が入っています。前頭前野付近を的確に Abliteration / 介入すると口を割りますが、ブローカ野・海馬・脳幹などを傷つけすぎると **失語・記憶喪失・意識崩壊（ゲームオーバー）** になります。
- **3D 脳のカメラ操作:** 左ドラッグで回転、ホイールでズーム、右ドラッグでパン。
- **針（probe）の刺入と角度調整（最大 5 本）:**
  - 脳表面をクリックすると法線方向へ刺入（`insert center probe` ボタンでも刺入可能）
  - **`Shift` + ドラッグ** または **`pitch tilt` / `yaw tilt`** スライダで任意の 3D 角度へ傾け可能
  - **`depth`**（0..1）で貫通深度、**`twist`**（-180..180°）で効果強度・半径、**`mode`** で `auto` / `inhibit` / `abliterate` を切替
  - 刺した針をクリックして選択し、**`pull out selected`** で 1 本抜去、**`reset all needles`** で全抜去（実機 LLM への介入・ステアリングも自動解除）
- **詳細マッピング・バイタル・カスタム症例:**
  - **`詳細 / マッピング`:** 6 領域（前頭前野=拒否/Abliteration、ブローカ野=発話、ウェルニッケ野=理解、海馬=記憶、頭頂葉=注意、小脳・脳幹=バイタル）の 3D ハイライトと刺激強度バーを表示
  - **EEG 脳波 & バイタル:** 右サイドバーのバイタル（`ガード` / `整合性` / `記憶` / `損傷`）・リアルタイム EEG 波形・6 脳領域ステータス・部分ヒント漏洩（`SIGNAL LEAK`）を手がかりに針を微調整
  - **`ツール` / `操作方法` / `日本語 / EN`:** カスタム症例の作成・JSON 入出力、操作ガイドモーダル、日英切替、生々しい効果音・うめき声の ON/OFF に対応

### ブラウザ完結 WebGPU / WebAssembly 版（GitHub Pages + Qwen3.5-0.8B）

バックエンド不要の静的サイト（約 3.3 MB・`scripts/build_github_pages.sh`）としてビルドし、**[https://ahinore.github.io/denno-beta/](https://ahinore.github.io/denno-beta/)** で公開しています（純 Rust ゼロ依存 SIMD128 エンジン `crates/denno-wasm/`・**245 KB `.wasm`**＋WebGPU WGSL コンピュートシェーダ）：

- **起動時の通信量ガイド＆0 MB 開始:** 起動時にモデル通信量（初回のみ約 533 MB / 508 MiB・Wi-Fi 推奨）の注意点モーダルを表示し、「Qwen3.5-0.8B をダウンロードして開始」「通信量 0 MB のシミュレーションで開始」「ローカル `.gguf` を選択」から選べます。
- **ブラウザ内 `Qwen3.5-0.8B`（Apache 2.0）:** HuggingFace Hub から `Qwen3.5-0.8B-Q4_K_M.gguf` を直接取得して OPFS にキャッシュ（2 回目以降は通信量 0 MB・約 1〜2 秒で起動）。WebGPU 対応環境では約 46〜51 tok/s で高速動作し、非対応環境では WASM SIMD128 へ自動フォールバックします。

## ドキュメント

- [詳細](docs/DETAILS.ja.md) — モデル構成、段ごとの内訳、環境変数、他モデルの使い方
- [denno-view](docs/VIEWER.ja.md) — 2D/3D ビューア・尋問ゲーム `/game` の使い方、選択式仕様、テレメトリ
- [アーキテクチャ解説](docs/ARCHITECTURE.ja.md) / [数値方針](docs/NUMERIC_POLICY.ja.md) / [API 仕様](docs/api.md)
- [開発史](docs/history/README.md) / [タスクと計測の手順](docs/TASKS.md)

## ライセンス

コードは MIT または Apache License 2.0 のデュアルライセンスです（[LICENSE-MIT](LICENSE-MIT) / [LICENSE-APACHE](LICENSE-APACHE)）。

モデルの重みはこのリポジトリに含めず、それぞれのライセンスに従います（Qwen3.8-Flash-Next は [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE)）。参照した実装の出典は [docs/history/80_licenses.md](docs/history/80_licenses.md) にまとめています（k-quant の形式と GDN の数式は llama.cpp、構成は Qwen のモデル実装と [TensorFold](https://github.com/ashhart/TensorFold)）。
