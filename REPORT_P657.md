ADOPT: no t657c

# task 657 (dev2): default model prefill, GDN scan の 3 パス版 (C = 64 / 32、BF16 mma)

## 結論

**採らない。** scan の GPU 時間は 3,826 で 193.6 -> 126.1 ms (-34.9%)、14k で
709.1 -> 473.8 ms (-33.2%) と狙いの -40% には届かず、なにより **採った 3 ラウンド
とも生成 text が壊れた** (t657a は smem 上限で wy5 にフォールバック = 未実行、
t657b / t657c は BROKEN)。ゲート `DENNO_PF_GDN_C64` / `DENNO_PF_GDN_C32` は
**既定 off のまま**。

最後の 1 個のバグ (pass 3 が U を voff 抜きで読む) は t657c の後に見つけて
commit したが、**lab のラウンドを使い切ったので未測定**。次に触る人はまず
`PTX=gdn_pf_c64` で 1 ラウンド取り、text を読んでから採否を決めること。

## 前提 (実測。自分で取ったもの)

既定モデル (flash-next-UD-IQ3_XXS)、depth8k、PROFILE=1、ベース env =
`DENNO_EXPERT_IQ_GPU=1 DENNO_EXPERT_VRAM_MB=22000 DENNO_EXPERT_GPU_MIN_HIT=0
DENNO_GPU_WEIGHT_MB=12000`。scan の時間は `[gdn-pf-kprof]` の `scan` (イベント計測)、
壁は `RESULT.md` の c2000_cold (3,826 tok) / c8000_cold (14,018 tok)。

| | scan 3,826 | scan 14k | wall c2000_cold | wall c8000_cold |
| --- | --- | --- | --- | --- |
| baseline (t657a k / t657c b) | 193.6 ms | 709.1 ms | 2.08-2.09 s | 4.95-5.40 s |
| c64 (t657c、壊れた出力での値) | 126.1 ms | 473.8 ms | 1.52 s | 4.43 s |
| 差 | -34.9% | -33.2% | -27% (参考外) | -18% / -8% (参考外) |

- wall の差は **出力が壊れている** ので採否の根拠にしない (router が壊れると
  expert の選択が変わり、experts 段の時間そのものが変わる)。
- 参考: t657a の 14k の内訳 (`[q4ledger-pf]`) は ssm busy 1,321.7 ms、うち scan
  709.1 ms = wall の 14.4%。scan が -40% になれば wall は -5.8% の見込みだった。

## 変えたこと

1. `crates/denno-engine/kernels/kernels_gdn_pf_c64.cu` (新規、3 カーネル)
   - pass 1 `dno_gdn_c64_pre`: conv1d + SiLU、L2 正規化、eg/beta/lam/rlm/eg を
     トークンタイル x ヘッド並列で 1 回だけ計算 (wy5 は v 列 4 ブロックが同じ
     conv を 4 回やっていた)。q/k は k-head ごとに 1 回。出力はチャンク優先 bf16。
   - pass 2 `dno_gdn_c64_wy`: チャンク並列。K K^T / Q K^T を wmma (bf16,
     FP32 アキュムレート) で出し、M = I + diag(b) A の前進代入で
     (W', U) = M^-1 [diag(b) diag(lam) K, diag(b) V] と G を作る。16 行ブロックの
     消去だけ mma、ブロック内 16x16 はスレッド 1 本 = 1 列。
   - pass 3 `dno_gdn_c64_scan`: ヘッド x v 列 1/4 並列でチャンクを逐次。
     D = U - W' S0、o = (lam Q) S0 + G D、S1 = lam_last S0 + K^T diag(rl) D。
     状態は FP32 のまま (mma の入力にだけ bf16 へ落とす)。
2. ホスト (`cuda.rs`): ゲート `DENNO_PF_GDN_C64` / `DENNO_PF_GDN_C32` (既定 off)、
   PTX は実行時読み込み (`kernels_gdn_pf_c64.ptx`、`DENNO_PF_GDN_C64_PTX` で差し替え)、
   作業域 10 本は `GDN_SCRATCH` の grow-only、選択は wy7q より前。
   smem は 3 本とも 99,072 B 以下 (RTX 5090 の 1 ブロック上限 101,376 B)。
3. `build_ptx.sh` に `gdn_pf_c64` (fmad / compute_90) を targets_all の末尾に追加。
4. 数値ミラー (`cuda.rs` の `gdn_c64_mirror_tests`): 3 パスをスカラーで書き写し、
   逐次デルタ則と比較。C=16/32/64、eg=0.2 / 0.1 (64 乗で f32 が 0 に落ちる) で
   o 2.3e-3〜4.5e-3 / 状態 2.7e-3〜4.3e-3 (相対、最大値で正規化)、2 回で同一ビット、
   端数ありも同桁。
5. `tests/kernel_invariants.rs` に配線テスト (`task657_gdn_pf_c64_kernel_is_wired`)、
   targets_all の末尾を新しい末尾に更新、間接キャストの期待値を 4 に更新。

## 数値の扱い

- 契約は「決定論」(docs/ARCHITECTURE.ja.md 8.2)。bf16 の mma と C = 64 の和の木で
  wy5 とは丸めが違う (md5 は変わる)。決定論はミラーで 2 回同一ビットを確認。
- ゲートは既定 off。on にしても wy5 と値は一致しない。

## lab の記録 (3 ラウンド)

- **t657a** (SHA 3eaee0b78、PTX=gdn_pf_c64、COND tw/b/k/c64):
  c64 の COND は `[gdn-pf-c64] wy の動的 smem 131584 B が上限 101376 B を超える
  → wy5 へ` で **一度も走っていない**。このときの実機の opt-in 上限は 99 KiB
  (227 KiB ではない)。baseline の scan = 193.6 ms (3,826) / 709.1 ms (14k)、
  wall 2.11 / 4.95 s。text は全 COND sane、md5 SAME。
- **t657b** (SHA 5de07ece7、smem を 98,816 B に縮めた版):
  `VERDICT c64 vs tw FAIL ... md5 DIFF`、text BROKEN。3,826 cold が 46.3 s
  (experts 45.9 s / lookups 73)。原因は pass 2 の係数 `lam_i / lam_j`。
  eg は 0.1 級まで下がりうるので 64 トークンの cumprod は f32 で 0 に落ち
  (0.1^64 = 0)、lam[j] = 0 の j との商が 0/0 = NaN → G の対角も NaN →
  o と状態が NaN → router が壊れて expert 経路が総崩れ。
- **t657c** (SHA f41f95095、減衰の比 Rdec を積で作る版):
  `VERDICT c64 vs tw FAIL` / `VERDICT c32 vs tw FAIL`、text BROKEN。
  scan 126.1 ms (3,826) / 473.8 ms (14k) = -34.9% / -33.2%。wall は
  c2000_cold 1.52 s / c8000_cold 4.43 s だが出力が壊れているので参考外。
  この後に **pass 3 が U を voff 抜きで読んでいた** (4 つの v ブロックが全部
  0..31 列を読む) のを見つけて commit した (未測定)。

## 見積り (推定)

- U の voff 修正で text が直るかは未確認。scan の時間は変わらない見込み
  (触ったのは列の選び方だけ)。
- -40% に届いていない分は、pass 1 が 3 本の kernel 起動と 2 回の全トークン
  書き出し (q/k/v を bf16 で ~290 MB @14k) を足しているため、というのが
  第一候補 (推定)。14k で 473.8 ms のうち pass 3 が 219 チャンク x 48 ヘッドを
  逐次に回る部分が残る。
- 次の候補 (推定): (a) pass 3 の C を 64 のまま v ブロックを 2 に増やす
  (smem が余る)、 (b) pass 2 の (W', U) を f32 で持って pass 3 の bf16 入力だけを
  丸める (精度も上がる)、 (c) pass 1 の q/k/v をチャンク優先のまま f32 で持つ
  のは帯域が増えるので不可。

## merge

- int-auto は ac4f7ecf3 -> **d0483acab** (merge: br640) に進んでいたので取り込み、
  `Merge branch 'int-auto' into br657` を作った (衝突なし。targets_all の末尾は
  `... sh_gu gdn_scan3 gdn_pf_c64)` のまま)。merge 後にテストを回し直した値が下。

## テスト (merge 後)

- `cargo test --release -p denno-engine --features cuda --lib -- --test-threads=1`:
  1438 passed / 0 failed。
- `--test kernel_invariants`: 156 passed / 0 failed。
- cuda 無しの `cargo build --workspace --release` と
  `cargo test --workspace --release -- --test-threads=1`: rc=0、
  FAILED 0 件 (merge 前の実行)。merge 後の `cargo build --workspace --release`
  (cuda 無し) も rc=0。

## GPU で確認してほしいこと

1. `PTX=gdn_pf_c64` で 1 ラウンド (tw / b / c64 / c32)。text が sane か、
   `[gdn-pf-kprof]` の scan が 3,826 で 126 ms 前後、14k で 470 ms 前後か。
   sane で -33% なら採否規則 (段で 2% 以上) は満たすが、task の目標
   (scan -40%、14k -4%) には届かない。
2. sane になったら decode after 14k が baseline と同じ 12.4 ms/tok に戻るか
   (t657c は 15.8 / 30.0 と壊れていた)。
3. PTX は **再生成が必要** (`bash build_ptx.sh gdn_pf_c64`)。このブランチには
   `kernels_gdn_pf_c64.ptx` を入れていない (t657c の PTX は .cu 修正前のもの)。

## 関門 (AGENTS.md)

- `CARGO_TARGET_DIR=/tmp/... cargo test --release -p denno-engine --features cuda
  --lib -- --test-threads=1` / `--test kernel_invariants` は緑。
- 既知の赤 (`qwen4exp_decode spec_batch_stops_at_eos`、`qwen4exp_params` の
  validate 2 件) は触っていない。
