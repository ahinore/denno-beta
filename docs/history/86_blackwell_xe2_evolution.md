# 第10巻 Blackwell (RTX 5090) 最適化・Intel Arc Pro B60 Xe2 実用化・5 体制自律開発（2026-11-18 〜 12-06）

この巻は、[第9巻](85_flash_next_autonomous.md)（2026-11-17 時点：RTX 5090 decode 15.3 ms/tok、prefill 3,826 tok 2.44 s / 14,018 tok 6.30 s）の続きとして、2026-11-18 から 2026-12-06 までの約 3 週間で到達した **RTX 5090 での decode 117.6 tok/s・14k prefill 4,367〜4,422 tok/s・2 ターン目 0.17〜0.20 s**、**Intel Arc Pro B60 (`arc-port`) での 14k prefill 1,235 tok/s・decode 約 33.3 tok/s**、および **品質・セキュリティ・CI 堅牢化**の記録である。

---

## 1. 開発体制と検証基盤の進化（4 dev → 5 dev 体制）

第9巻の 4 開発エージェント体制から、**CPU 専用の品質・セキュリティ・境界監査を担う `dev5`** を追加した 5 開発＋1 監督体制へ拡張した。

- **dev1 (RTX 5090)**: `flash-next-UD-IQ3_XXS` の **decode** 最適化（長期目標: `7.5 ms/tok` = 133.3 tok/s）
- **dev2 / dev3 (RTX 5090)**: **prefill** 最適化（長期目標: 3,826 tok `0.84 s` / 14,018 tok `1.75 s`）
- **dev4 (Intel Arc Pro B60, `arc-port`)**: Level Zero / OpenCL Xe2 (XMX DPAS) 最適化（`DEVICE_LOST = 0`・`spill = 0` 厳守）
- **dev5 (CPU 専用)**: パース・境界値・セキュリティ・並行決定論・CI 堅牢化の監査と回帰テスト拡充
- **ゲート台帳とモジュール分割**: 環境変数ゲートは 800 超へ拡大したため、`env_gates.rs` / `gate_audit.rs` による単一情報源と `docs/ENV_GATES.md` 自動生成、さらに `crates/denno-engine/tests/kernel_wiring/` へのテスト分割と per-file 不変条件検査（`br4314`）を導入した。

---

## 2. RTX 5090（`flash-next-UD-IQ3_XXS`）の性能推移

### 2.1 総合 KPI の推移（2026-11-17 → 2026-12-06、`int-auto` = `c36cd1cde4`）

| 指標 | 2026-11-17（第9巻末） | 2026-11-24（旧 README） | **2026-12-06（最新クリーン最良 / 中央値）** | 長期目標 |
|---|---:|---:|---:|---:|
| **short decode**（短文生成） | 15.3 ms/tok（65.4 tok/s） | 9.30 ms/tok（107.5 tok/s） | **8.50 ms/tok（117.6 tok/s）** / 単発 **8.4 ms（119.0 tok/s）** | 7.5 ms/tok |
| **c8000 decode**（14k 後） | — | 10.16 ms/tok（98.5 tok/s） | **10.05〜10.30 ms/tok（97〜100 tok/s）** | — |
| **c2000 cold prefill**（3,826 tok） | 2.44 s（1,568 tok/s） | 1.32 s (`pp2048`) | **1.42 s（2,694 tok/s）** | 0.84 s |
| **c8000 cold prefill**（14,018 tok） | 6.30 s（2,225 tok/s） | 4.88 s（2,870 tok/s） | **3.21 s 中央値（4,367 tok/s）** / **3.17 s 単発（4,422 tok/s）** | 1.75 s |
| **c2000 turn2**（KV 再利用） | — | 0.80 s | **0.17 s（目標 0.18 s 突破 ✅）** | 0.18 s |
| **c8000 turn2**（KV 再利用） | — | 0.86 s | **0.19〜0.20 s（目標 0.23 s 突破 ✅）** | 0.23 s |

### 2.2 主要ブレークスルー

1. **`tc8q3` INT8 Tensor Core 量子化 expert GEMM（11 月下旬〜12 月初頭）**
   - 512 expert の重み（`IQ2_S` / `IQ3_XXS` / `IQ4_NL` / `Q2_0`）をオンザフライ復号しながら INT8 Tensor Core (`mma.sync`) で処理する `kernels_exp_iq_tc8q3.cu` 群を整備し、14k prefill を 4.88 s → 3.2 s 帯へ大幅短縮。
2. **2 ターン目 prefill の目標両突破（`br4332`、`DENNO_PF_TURN2_OPT2` 既定 on）**
   - full attention 層の f32 KV ミラーを 1 行 D2D 保持することで、2 ターン目再利用時の H2D 転送量を **`695 MB → 0.08 MB`** へ激減。`c2000_turn2` を `-19.9%`（**`0.17 s`**）、`c8000_turn2` を `-20.2%`（**`0.19〜0.20 s`**）へ短縮し、長期目標（`0.18 s` / `0.23 s`）を両方突破した。
3. **expert 量子化の重複 10 倍排除（`P4451`、`DENNO_PF_EXP_GLUE_OPT` 既定 on）**
   - `dno_exp_tc8q3_quant` が同じトークン行をルーティング先 expert 数（約 10 回）だけ重複量子化（14k で `6,728,640` 行 = `68.9 GB` DRAM 読込）していた無駄を特定。チャンク層あたりトークン単位 1 回量子化（`6.9 GB`）＋`BYTOK` 版 `gu` カーネル 4 本で**ビット一致のまま** 14k `total gpu_busy -2.16〜-3.18%`・`experts -5.7%`（`-49.3 ms`）を達成した。
4. **0-OOM 2 勝束ね昇格（`P4476`、`DENNO_PF_ATTN9` + `DENNO_PF_GDN_OPT4` 既定 on）**
   - `P4452`（`DENNO_PF_ATTN9`：QK に `wmma.m16n16k16` を用いつつ softmax/PV をレジスタ常駐化＋`cp.async`＋2-head GQA 共有、`max_abs <= 7.3e-5`、14k `full -11.9%/-10.3%`）と、`P4441`（`DENNO_PF_GDN_OPT4`：`scan_opt3` `-19.2%`＋`wy_opt4` stride `128→136` バンク衝突解消 `-15%`、ビット一致）の 2 本を束ねて一括既定 on 化。
   - `depth8kaux`（0 OOM）で **14k `full -11.7〜-12.2%`・`ssm -4.7〜-5.3%`・`total gpu_busy -71.7〜-73.3 ms (-3.1〜-3.2%)`**（14k 純 GPU 時間 `~2,225 ms`、単発 `c8000_cold 3.17 s` / `c2000_cold 1.42 s`）を達成し、`int-auto`（`c36cd1cde4`）へ統合した。

---

## 3. Intel Arc Pro B60（`arc-port`、Xe2 / Level Zero / OpenCL）の飛躍

24 GB VRAM の Intel Arc Pro B60 上で `qwen38-swift15-abl/IQ3_S` を走らせる `arc-port` ブランチでは、`DEVICE_LOST = 0` と `spill = 0`（`audit_xe.py` 静的＋資源検査）を厳守しながら、12-05〜12-06 にかけて 5 連続の大型採用を達成した。

| 項目 | 2026-11-24（旧 README） | 2026-12-05 時点 | **2026-12-06 最新（serving 既定）** | 主な改善内容 |
|---|---:|---:|---:|---|
| **c8000 prefill**（14,018 tok） | 16.86 s (`pp8192`) | 12.65 s（1,108 tok/s） | **11.35 s（1,235 tok/s）** | **-1.30 s / +11.4%**（下記 5 連勝） |
| **c2000 prefill**（3,826 tok） | 4.74 s (`pp2048`) | 4.0 s 超 | **3.76〜3.84 s（996〜1,018 tok/s）** | 1,000 tok/s 突破 |
| **decode**（`a.json`） | 58.6 ms/tok（17.1 tok/s） | 41.0 ms/tok（計器込） | **約 30.0 ms/tok（約 33.3 tok/s）** | `P4448` で計器無し実運用値を確認（`KTIME` 込 35.0 ms） |

### B60 prefill の 5 連続採用（`DEVICE_LOST = 0`）

1. **P4373（`ssm` INT8 XMX + `int32` 累算）**: 行 1 スケール化＋`int32` 累算でブロック毎の `cvt+fma` 37% を撤去 → c8000 `ssm -117.5 ms (-10.0%)` / `total_gpu -122.3 ms`（`11.92 s`、12 秒壁突破）。
2. **P4378（`mix` INT8 XMX + bf16 gate）**: `mix up` の INT8 XMX 化＋bf16 gate で 574 MB×2 往復を半減（あわせて `kblocks % 4 != 0` の実 OOB バグも修正）→ c8000 `mix -170.7 ms (-26.9%)` / `total_gpu -184.0 ms`（`11.73 s`）。
3. **P4408（`full/pf_attn20` 因果マスク外出し）**: ホットループ内から因果マスク分岐を外出し（`spill=0`, `max_abs 2.4e-6`）→ c8000 `full -132.2 ms (-12.3%)` / `total_gpu -128.4 ms`（`11.67 s` = `1,201 tok/s`）。
4. **P4453（opt-in 3 勝束ね昇格）**: `ty1 IQ3_XXS`（`-89 ms`）＋`full i8hm2`（`-56 ms`）＋`mix down int32`（`-28 ms`）を一括既定 on → c8000 **`11.49 s`（`1,220 tok/s`、`-182.9 ms`）**・c2000 **`3.76 s`（`1,018 tok/s`）**。
5. **P4458（`shared` expert INT8 XMX 化）**: bf16 `pf_gemm_q8_m2` だった `shared` 連鎖を INT8 XMX へ移行 → **`shared 413.2 → 245.1 ms (-40.7%)`**・c8000 **`11.35 s`（`1,235 tok/s`、`-176.5 ms`）**。

---

## 4. 新モデル対応と品質・セキュリティ・CI 堅牢化（`dev5`）

- **Qwen4-35B-A3B 対応**: `qwen4exp` 経路での GGUF (`UD-IQ3_XXS`) 実機動作と性能計測を確認。
- **GitHub 2 vCPU CI の完全安定化（`br4394`）**: 2 vCPU 環境で稀に競合していた `chunked_radix_server_4289` および `stream_disconnect_recovery_2791` のタイミング依存を排除し、高負荷下 25/25 連続通過を検証。
- **実バグ・セキュリティ穴の継続修正**:
  - **P4409**: `.gguf` / `.GGUF` 大文字小文字の非対称を `gguf_ext.rs` へ統一。
  - **P4419**: `GgufTokenizer` のメッセージ本文に対する特殊トークン注入保護（`plain` エンコード経路）を実装。
  - **P4454**: `MtpFile::open` が重複テンソル名を後勝ち黙殺していた穴を `duplicate_tensor_name_in_header` 共有＋`usize::try_from` で修正（40 tests）。
  - **P4459**: `denno-view` の静的資産パストラバーサル（`%2e%2e` / `%5c` / `%00` / 生 NUL / `%ff`）・SSE 1B 分割・上流エラー衛生を固定（Rust 45 スイート＋Node 639 tests 全緑）。
  - **P4464**: `denno-telemetry` の `env_parse` が Unicode 空白まで落としていた不具合を ASCII 空白限定へ修正＋percentile 境界修正。
  - **P4474**: `router_softmax_rows` が `ne == 0` で `par_chunks_mut(0)` panic していた不具合を修正。
  - **P4484**: `prefix_cache::total_weight()` の合計加算を飽和加算 (`saturating_add`) へ修正（936 行モデル検証テスト）。
  - **P4494**: `sampler::is_greedy` の `NaN` 温度判定を `sample` 側と整合修正。
  - ほか `P4439` (specdec/MTP 13 tests)、`P4444` (server 背圧/token-bucket/graceful drain)、`P4449` (steering/`apply_logit_bias`)、`P4469` (PLE/SSD 境界 14 tests)、`P4489` (tool-calling/SSE delta 16 tests)、`P4499` (GGUF/kquant 破損ファズ)、`P4504` (chat-template/UTF-8 stop 26 tests)、`P4509` (GDN chunk64 vs recurrent・RoPE・RMSNorm 等価性 18 tests) をすべて自動統合済み。

---

## 5. 棄却カタログと決定的教訓

### 5.1 VRAM 0 追加規律（`br4321` OOM 事件）
- `br4321`（`Q8_I8MMA_PACK5`）は `thread_local` に 192 MiB の常駐パックキャッシュを持った結果、既定構成（`EXPERT_VRAM=22000 + WEIGHT=12000`、14k 層 36 の空き余裕はわずか ~23 MiB）で `depth8kaux` 層 36 `cuMemAlloc` OOM を引き起こした（即 revert、`a21f645a` で 0 OOM 回復）。
- また `P4462`（`mix` INT8 TC）は `mix -12.0% (-49 ms)` の勝ちを持ちながら、追加 21 MiB が VRAM expert 枠を圧迫して CPU 落ちを誘発し単独昇格を逃した。
- **教訓**: すべての prefill 最適化は **常駐 VRAM 追加 0（既存一時スクラッチ再利用のみ）** かつ **`SCENARIO=depth8kaux` 0 OOM 確認を必須関門** とする。

### 5.2 RTX 5090 decode の真因と閉じた道
- `P4392` / `P4430` / `P4450` / `P4460` / `P4475` / `P4480` の一連の計測で、decode `8.50 ms/tok` の実 GPU カーネル時間は **わずか `4.49 ms/tok`** であり、残る ~4 ms は ① `mix` のホスト CPU 作業 **`1.84 ms/tok`**、② 36 `ssm` 層末尾の blocking `to_vec` D2H 往復、③ 46 MoE 層の `EXP_SUM_ZC` ピン書込→ホスト残余加算→次層同期 H2D の **実データ依存待ち（定常 160 回/tok）** であると確定した。
- **閉じた道**: CUDA Graph 単体（`P4385` `full` / `P4430` `mix`、同期が残るため `+0.0 ms`）、同期を消さないルータ GPU 化（`P4455`、`+7.4%` 悪化）、既 drain 待ちだけの間引き（`P4475`、±0）。

### 5.3 物理床が確定し閉じた道（RTX 5090 / Arc Pro B60）
- **RTX 5090**:
  - `exp-pf-stream` ホスト写しは warm で既に DDR 2 ストリーム床 `31 GB/s`（`P4446`、`read(2)` は cold 先読みを壊し悪化）。
  - `tc8q3` expert GEMM は占有率律速ではない（`P4457` `gu_iq2s` 3 blk/SM 化で `+12.6%`、`P4371` `dn_iq4nl` 4 blk/SM 化で `+4.2%`）。奇数オフセット IQ 重みへの `ld.u16` は CUDA error 716（1B 安全読込必須）。`BM=256` は 3.8k 悪化＋14k OOM（`P4416`）。
- **Arc Pro B60**:
  - decode GPU の Q8_0 7 カーネル（9.9 ms）は DRAM 物理床（10.1 ms）に到達済み（`P4368`）。
  - `mix` 非 GEMM 2 本（`mix_norm_f2b_a2` / `mix_mixed_b16g`）は B60 実測天井 `398 GB/s` の 87〜88% に到達済み（`P4503`）。
  - GDN 非 GEMM 5 本は DRAM 帯域律速で SLM パディング無効（`P4468`、`w` bf16 往復のみ `-26 ms / -3.4%`）。
  - `pf_attn20` の softmax 残りは `7.7 ms/層` のみ、残 90%（`71 ms/層`）は QK/PV DPAS と K/V タイル読込（`P4473`）。
  - `pf_iq_gemm` の A 詰め `1,152 ms` の主因は SLM バンク衝突でなく n-tile 毎の 32 KiB A タイル・グローバル再読込（`P4443`）。別カーネルハンドル分割は `DEVICE_LOST`（`P4328`）。
