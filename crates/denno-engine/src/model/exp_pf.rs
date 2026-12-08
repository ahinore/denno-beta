//! task 148: prefill の選択 expert を GPU で回すための入口 (GPU 非依存の部分)。
//!
//! # なぜ要るか
//!
//! prefill の選択 expert は丸ごと CPU で、cold prefill (3,826 tok) の 53% を占める
//! (lab t147a の台帳 `[q4ledger-pf]`: `experts` 47.4 s / `wall` 89.3 s。launch 0 /
//! sync 0 / H2D 0 = GPU を 1 度も通っていない)。
//!
//! prefill は 512 トークンのチャンクで回るので、1 層 1 チャンクで見ると
//! 「256 expert × 平均 20 行」の GEMM になる。decode の m=1 カーネル
//! (`kernels_exp_iq.cu`) を **行方向へ広げた** カーネルなら、重みの読みを
//! 1 回に畳んだまま 20 行ぶんの積和を回せる。
//!
//! # カーネルの契約 (`kernels_exp_iq_pf.cu` と共有)
//!
//! - 1 warp = 2 出力行 (PF_OUTS)。32 レーンが 8 要素ずつ (IQ4_NL / Q2_0 は
//!   1 レーン = 1 ブロック) 持ち、**行方向は 16 行ずつ** (PF_MR) まとめて
//!   レジスタに積む。重みは 1 回デコードして 16 行に配る。
//! - block = 4 warp = 8 出力行、grid = (ceil(n_out / 8), segment 数, 1)。
//! - 1 行ぶんの累積順は decode の m=1 カーネルと同じ (b 昇順 → j 昇順 →
//!   `__shfl_down_sync` の木)。**同じ行を m=1 と m 行で回すとビット一致する**
//!   (FMA の縮約は nvcc の既定でどちらも同じ)。
//! - segment 表 (1 segment = 4 語):
//!
//!   seg[s*4 + 0] = m        (この expert の行数)
//!   seg[s*4 + 1] = row_off  (`rows` の先頭添字。出力も同じ添字 × n_out)
//!   seg[s*4 + 2] = 0        (予約)
//!   seg[s*4 + 3] = 0        (予約)
//!
//! - `rows[i]` は行 i の**トークン番号**。入力は `xbase + rows[i] * n_in`。
//!   down 行列は入力が `act` (行が詰まっている) なので `rows[i] = i` を渡す。
//!
//! # 実測 (lab t151c、SHA 9bb62f7d6、swift15-abl IQ3_S、14T)
//!
//! 条件は `DENNO_EXPERT_IQ_GPU=1 DENNO_EXPERT_VRAM_MB=20000
//! DENNO_EXPERT_GPU_MIN_HIT=0 DENNO_GPU_WEIGHT_MB=12000`。off が PF=0 の基準。
//!
//! | 項目 | off | on (既定) |
//! | --- | --- | --- |
//! | c2000 cold prefill | 89.6 s | 63.6 s |
//! | c2000 turn2 prefill | 0.95 s | 0.69 s |
//! | c8000 cold prefill | 329.3 s | 218.3 s |
//! | c8000 turn2 prefill | 1.03 s | 0.75 s |
//! | decode 28 / 3,954 / 14,139 tok | 56 / 51 / 52 | 56 / 52 / 52 |
//! | md5 (a, b, c2000_cold, c2000_turn2) | 一致 | **一致** |
//!
//! c8000 の md5 だけ違う (丸めで greedy の 1 トークンが入れ替わる)。text は
//! ベースラインと同じ日本語の要約。
//!
//! **上げ直しを既定で切った理由**: `DENNO_EXPERT_IQ_PF_UPLOAD_MB=512` にすると
//! 14k の decode が 52 → 59 ms/tok (+13.5%、lab t151c の `onup`)。prefill が
//! 空きに積んだ expert が decode の作業集合を奪う。prefill は VRAM を**読むだけ**
//! にして、decode の在庫を変えないのを既定にする。
//!
//! # ゲート
//!
//! `DENNO_EXPERT_IQ_GPU_PF` (既定 on) かつ `DENNO_EXPERT_IQ_GPU=1` のときだけ。
//! 片方でも欠けたら [`pf_enabled`] が false を返し、呼び出し側は従来の CPU 経路
//! (`moe_experts_flat`) をそのまま回す (fail closed)。

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use crate::kquant::GgmlType;

/// `DENNO_EXPERT_IQ_GPU_PF=1`: prefill の選択 expert を GPU (m 行) で回す。
///
/// **`DENNO_EXPERT_IQ_GPU=1` が前提** (VRAM 常駐の LRU を使うため)。
pub const EXPERT_IQ_PF_ENV: &str = "DENNO_EXPERT_IQ_GPU_PF";

/// `DENNO_EXPERT_IQ_PF_MIN_HITS`: 1 層を GPU で回すのに要るヒット expert 数 (既定 4)。
///
/// 1 層 1 同期は prefill の実測で 30 us 前後 (t147a の `sync_floor`)。ヒットが
/// 数本しか無い層は CPU のままの方が安い。
pub const EXPERT_IQ_PF_MIN_HITS_ENV: &str = "DENNO_EXPERT_IQ_PF_MIN_HITS";

/// `DENNO_EXPERT_IQ_PF_UPLOAD_MB`: 1 チャンクで VRAM へ上げ直す上限 (MiB、**既定 0**)。
///
/// **LRU に空きがある間だけ**使う。埋まっているときの上げ直しは「1 本上げるために
/// 1 本追い出す」= 次のチャンクで同じだけミスが増えるだけで、H2D の時間が純損に
/// なる (ミス 1 本の CPU 計算 0.5 ms に対し H2D 0.27 ms)。
///
/// task 151: **既定 0 にした**。空きに積んだ expert は decode が使うはずだった
/// スロットを奪い、次の decode のヒット率が下がる (lab t151b: 14k の decode が
/// +17.3%)。prefill は VRAM を **読むだけ** (peek) にして、decode の作業集合を
/// 変えないのを既定にする。
pub const EXPERT_IQ_PF_UPLOAD_MB_ENV: &str = "DENNO_EXPERT_IQ_PF_UPLOAD_MB";

/// `DENNO_EXPERT_IQ_PF_UPLOAD_ROWS`: 上げ直すミスの最小行数 (既定 8)。
///
/// 19 トークンの prefill では 1 expert あたり平均 0.74 行なので、この床で
/// **短い prefill では 1 本も上げない** (0.97 s の next turn に 512 MB を
/// 載せるような真似をしない)。
pub const EXPERT_IQ_PF_UPLOAD_ROWS_ENV: &str = "DENNO_EXPERT_IQ_PF_UPLOAD_ROWS";

/// `DENNO_PF_STREAM=1`: prefill のミス expert を GPU のステージング領域へ
/// 上げて m 行カーネルで回す (task 162、task 156 の移植)。
///
/// decode の VRAM 常駐 ([`crate::model::expert_vram`]) は **読むだけ** (peek)
/// で、1 本も入れ替えない。ステージングは decode の在庫とは別の領域から取る。
pub const STREAM_ENV: &str = "DENNO_PF_STREAM";

/// `DENNO_PF_STREAM_MB`: ステージング領域の合計 (MiB、既定 512)。
///
/// 2 枚 (ダブルバッファ) に等分する。空き VRAM から取り、確保できなければ
/// 小さいサイズへ落とし、それでも駄目ならこのリクエストではストリーミング
/// しない (fail closed)。
pub const STREAM_MB_ENV: &str = "DENNO_PF_STREAM_MB";

/// `DENNO_PF_STREAM_MIN_TOK`: ストリーミングを始める最小トークン数 (既定 512)。
///
/// 19 トークンの next turn prefill と decode を変えないための床。
pub const STREAM_MIN_TOK_ENV: &str = "DENNO_PF_STREAM_MIN_TOK";

/// `DENNO_PF_STREAM_GROUP`: 1 回に上げる expert 数 (既定 32)。
///
/// 上げ (H2D) と m 行カーネルの計算を重ねる単位。小さいほど重なりは細かく
/// なるが、発行とイベントの固定費が増える。
pub const STREAM_GROUP_ENV: &str = "DENNO_PF_STREAM_GROUP";

/// task 3612: `DENNO_PF_STAGE_WAIT`: ステージングが 1 枚も取れないときに
/// 確保をやり直すか (lab t3612a で採ったので既定 on。`0` で切り戻す)。
///
/// VRAM が詰まってステージングを確保できない層は、従来そのまま CPU 経路へ
/// 落ちていた (t3512d/e/f では全層が落ち、14k の応答が空になった)。
/// on のときは「取れた枚を返す → 要求を半分にする → 期限まで再試行」を回し、
/// 小さいステージングでもストリーミングを続ける (グループが細るだけで
/// バイト列・丸め順は変わらない)。
pub const STAGE_WAIT_ENV: &str = "DENNO_PF_STAGE_WAIT";

/// `DENNO_PF_STAGE_WAIT_MS`: 上の再試行の期限 (ミリ秒、既定 1000、上限 10000)。
pub const STAGE_WAIT_MS_ENV: &str = "DENNO_PF_STAGE_WAIT_MS";

/// [`STAGE_WAIT_ENV`] の既定値。
pub const DEFAULT_STAGE_WAIT: bool = true;

/// [`STAGE_WAIT_MS_ENV`] の既定値。
pub const DEFAULT_STAGE_WAIT_MS: usize = 1000;

/// `DENNO_PF_STREAM_PIN`: 上げの経路 (既定 1)。
///
/// - `0` = pageable のまま同期コピー (task 156 と同じ。新リンク単体の効果を見る)
/// - `1` = pinned のバウンスバッファ経由 + 別ストリームの非同期コピー (既定)
///
/// どちらもデバイスへ渡るバイト列は同じ (数値には触らない)。
pub const STREAM_PIN_ENV: &str = "DENNO_PF_STREAM_PIN";

/// `DENNO_PF_STREAM_UT`: 上げを専用スレッドへ出すか (task 165)。
///
/// - `1` = ホストの写しと H2D の積み込みを上げ専用スレッドが行い、計算スレッドは
///   グループ g のカーネルを積みながら g+1 の上げを進める
/// - `0` = task 162 と同じ (写しと積み込みを計算スレッドが直列に行う。**既定**)
///
/// lab t165a の実測 (4 条件): ut=1 は 14k cold 102.10 s、ut=0 は 99.97 s。
/// 写しと DMA が同じメモリ帯域を食うのでスレッドを分けても速くならず、DMA を
/// 1 本しか積めないため `enq` が前の DMA の完了を待つ (enq_s 0.04 → 9.53)。
/// 数値には触らない (デバイスへ渡るバイト列は同じ)。
pub const STREAM_UT_ENV: &str = "DENNO_PF_STREAM_UT";

/// `DENNO_PF_STREAM_WC`: pinned のバウンスを write-combined にするか (task 165)。
///
/// バウンスは CPU が書いて DMA が読むだけなので、write-combined にすると
/// 書き込みの read-for-ownership が消え、DMA もキャッシュ coherence を
/// 取らないぶん速くなる。既定 **on** (lab t165b/t165c で採用)。
/// 確保に失敗したら通常の pinned へ落ちる (数値は同じ)。
pub const STREAM_WC_ENV: &str = "DENNO_PF_STREAM_WC";

/// ストリーミング時の層ループのチャンク既定 (task 162 の lab t162c の最良)。
///
/// `DENNO_PF_STREAM=1` のとき `DENNO_PREFILL_BATCH_CHUNK` 未設定ならこれを使う。
pub const DEFAULT_PREFILL_CHUNK_STREAM: usize = 1024;

/// `DENNO_PF_CHUNK`: prefill の層ループのチャンク (トークン数) を上書きする (task 197)。
///
/// **既定 = [`DEFAULT_PF_CHUNK_STREAM`] (1536、ストリーミング経路のとき)**。
/// `0` / `off` / 空 / 解析不能で旧経路 (`DENNO_PREFILL_BATCH_CHUNK` と既存の既定) に戻る。
///
/// なぜ効くか: ストリーミング経路は「1 層 1 チャンク」でミス expert を VRAM へ
/// 上げる。1 チャンク 512 トークンでも全 expert が選ばれるので、**チャンクを
/// 2 倍にすると同じ重みを上げる回数が半分になる** (アップロード量がほぼ半減)。
/// 台帳 (lab t199a の base) では 3,826 トークンで 105.5 GB / copy 7.11 s、
/// 14,018 トークンで 357.8 GB / copy 17.04 s を上げており、これが cold prefill の
/// 最大項目。`DEFAULT_PREFILL_CHUNK_STREAM` が 1024 なのに本番 env が 512 を
/// 明示しているため、1024 の利得が今は出ていない。
///
/// lab t197a (5 COND、depth8k、比較は base と base2 の両方):
///
/// | COND | 3,826 cold | 14,018 cold | 上げた量 (3.8k / 14k) | copy_s | md5 |
/// | --- | --- | --- | --- | --- | --- |
/// | base (chunk 512) | 13.21 s | 50.01 s | 105.5 / 357.8 GB | 4.13 / 14.78 | — |
/// | chunk 1024 | 10.36 s (-21.6%) | 36.87 s (-26.3%) | 71.0 / 223.6 GB | 2.78 / 8.70 | DIFF |
/// | chunk 1536 | 9.89 s (-25.1%) | 35.44 s (-29.1%) | 56.4 / 158.0 GB | 2.21 / 6.17 | DIFF |
/// | chunk 2048 | 13.22 s (+0.1%) | 69.81 s (+39.6%) | 41.6 / 92.3 GB | 1.68 / — | DIFF |
///
/// 2048 が落ちるのは容量ではなく `gdn_pf_chain_shape_ok` の
/// `nt >= GDN_CHUNK_MIN_TOKENS (2048)` で ssm のデバイス連鎖が外れるため
/// (ssm が 3.96 → 24.7 s、d2h 39.6 → 124.7 GB)。1536 はこの境界の 3/4 で、
/// 構造的に余裕がある。
///
/// **task 270: この 2048 の壁は `DENNO_PF_CHAIN_BIG=1` で外せる** (既定 off)。
/// 連鎖の判定は「単発 sigmoid スキャン (`dno_gdn_scan_sig`) が nt < 2048」で
/// 切られていたが、task 186/225 で v2/v3 (どちらもトークン長の上限を持たない)
/// が入り、既定では v3 が選ばれる。よって形 (dk = dv = 128 / d_conv = 4) が
/// 揃えば nt >= 2048 でも連鎖をそのまま使える。`gdn_pf_chain` 側も、投影を
/// 撃つ前にスキャンカーネルの有無を確かめてから進む (無ければ状態を触らずに
/// 従来経路へ)。`DENNO_PF_CHUNK` を 3072 以上にすると、14k のチャンク枚数が
/// 10 → 5 (3072) / 4 (4096) に減り、同じ expert 重みを上げる回数がその分減る。
///
/// lab t207a (merge 済み int-auto = br198 + br200 の上で測り直した 5 COND、
/// base は自分の run の `DENNO_PF_CHUNK=0`):
///
/// | COND | 3,826 cold | 14,018 cold | 3,826 turn2 | 14,018 turn2 |
/// | --- | --- | --- | --- | --- |
/// | old2 | 11.69 / 11.71 s | 40.41 s | 0.40 s | 0.47 s |
/// | old3 | 11.75 / 11.76 s | 39.67 s | 0.40 s | 0.47 s |
/// | def (既定) | 9.18 / 8.48 s | 31.48 s | 0.40 s | 0.47 s |
/// | def2 (既定) | 8.50 / 8.50 s | 30.47 s | 0.40 s | 0.47 s |
///
/// def/def2 の平均 vs old2/old3 の平均: **3,826 が -26.1%、14,018 が -22.6%**。
/// decode の層時間は 19.20/19.31 vs 19.24/19.34 ms/tok (3,826) で差なし。
/// md5 は 3,826 cold が全 COND 一致、14,018 cold と両 turn2 が DIFF (丸め順のみ、
/// 下の「なぜ md5 が変わるか」)。
///
/// なぜ md5 が変わるか: チャンクはトークンのまとめ方だけで、式も expert の選択も
/// 変えない。変わるのは **チャンク末尾が `DENNO_PF_STREAM_MIN_TOK (512)` を
/// 跨ぐかどうか**である。3,826 を 512 で切ると末尾が 242 トークン (< 512) になり
/// そのチャンクだけ従来経路 (常駐ヒット + ミスは CPU の flat) へ落ち、1536 で切ると
/// 末尾が 754 (>= 512) でストリーミング経路 (全行 GPU の m 行カーネル) になる。
/// GPU の m 行カーネルと CPU の flat は縮約順が違う (task 162 で許容済み) ので
/// ビットが変わる。14,018 は 512 でも 1536 でも末尾が 194 で同じ経路だが、
/// 常駐 (LRU) の履歴が違うため末尾チャンクの「ヒット / ミス」の分かれ方が変わる。
/// どちらも丸め・縮約順の差で、演算も expert 選択も同じ。
pub const PF_CHUNK_ENV: &str = "DENNO_PF_CHUNK";

/// [`PF_CHUNK_ENV`] の既定 (ストリーミング経路のとき)。lab t197a の最良。
pub const DEFAULT_PF_CHUNK_STREAM: usize = 1536;

/// `DENNO_PF_CHUNK_BALANCE`: チャンクをプロンプト長の**均等割り**で選ぶ (task 239)。
///
/// ミス expert は**チャンクごとに上げ直す**ので、転送量はほぼ
/// 「チャンク数 × 1 チャンクあたりの distinct expert 数」に比例する。
/// 既定は固定 1536 なので、3,222 トークンのプロンプトは 3 チャンクになり、
/// 3 回とも同じ expert を上げる (lab t239b の c8869: 3 チャンクで 17,510 本 /
/// 35.8 GB、c2000: 3 チャンクで 23,732 本 / 48.6 GB)。
///
/// on のとき「上限 [`CHUNK_BALANCE_CAP`] の下でチャンク数を最小にする」長さ
/// (= プロンプト長 / チャンク数 の切り上げ) を使う。3,222 なら 1,611 × 2 枚。
/// 1 枚の長さが上限を超えないので、GDN のデバイス連鎖の境界 (2048) は踏まない。
pub const CHUNK_BALANCE_ENV: &str = "DENNO_PF_CHUNK_BALANCE";

/// [`CHUNK_BALANCE_ENV`] の既定 (off = 従来の固定 1536)。
///
/// lab t239d (tools、c8869=3,222 tok / c2000=3,826 tok、base/bal/base2/bal2/bal3):
///
/// | cond | c8869 cold | c2000 cold | c8869 decode |
/// | --- | --- | --- | --- |
/// | base2 (基準) | 6.07 s | 7.13 s | 18.2 ms/tok |
/// | bal/bal2/bal3 | **5.53 s** | 6.91 s | 18.5-18.6 ms/tok |
///
/// prefill は -8.9% (c8869) / -3.1% (c2000) だが、c8869 の decode が +2%、
/// その機序は expert のヒット率 0.929 → 0.912 (最後のチャンクが LRU に残す
/// 集合が変わる)。目標の「decode は 1% 以内」を超えるので**既定 off**。
///
/// task 246 で 2 回測り直した (br239 を int-auto 1d36583f6 に載せ、ゲートは既定 off)。
/// t246a (5 COND: x0/base/bal/reseed/base2) と t246c (3 COND: x0/reseed/base2):
///
/// | cond | c8869 cold prefill | c2000 cold | c8869 cold decode | c8869 turn2 decode |
/// | --- | --- | --- | --- | --- |
/// | base / base2 | 6.35 / 6.01 s | 7.06 / 7.08 s | 18.8 / 18.7 | 19.6 / 19.5 |
/// | bal (balance のみ) | **5.46 s** | 6.87 s | 20.0 | 19.0 |
/// | reseed (balance + DEC_RESEED) | **5.47 / 5.48 s** | 6.84 / 6.82 s | 19.8 / 19.8 | 19.2 / 19.1 |
///
/// prefill は -9.0% (c8869) / -3.3% (c2000) で目標を満たすが、**c8869 cold の直後の
/// decode だけ +5.8%** が 2 run で再現する (turn2 の decode は -3% と逆)。
/// 機序は t239d のヒット率ではない: 同じ run の `[exp-iq]` は base も bal も
/// `lookups=46560 hits=42349 hit_rate=0.910 uploads=876` で**完全に一致**する。
/// 候補は生成列が変わることによる page cache (PLE 表で 1 回 216 ms の跳ねを観測)。
/// 目標 (decode +1% 以内) を満たさないので既定 off のまま。
pub const DEFAULT_CHUNK_BALANCE: bool = false;

/// 均等割りの 1 チャンク上限 (GDN 連鎖の境界 `GDN_CHUNK_MIN_TOKENS` = 2048 の手前)。
pub const CHUNK_BALANCE_CAP: usize = 2047;

/// [`CHUNK_BALANCE_ENV`] の解釈 (純関数)。**明示的な真値だけ on**。
pub fn chunk_balance_from_value(v: Option<&str>) -> bool { denno_telemetry::env_parse::bool_or(v, DEFAULT_CHUNK_BALANCE) }

/// 均等割りのチャンクを選ぶ (純関数)。
///
/// - `n <= base` なら 1 チャンク (`n`)。
/// - それ以外は「`cap` で割ったときのチャンク数」を保ったまま均等に割る
///   (端数の小さい最後の 1 枚を作らない)。
///
/// **どの枝でも `cap` を超えない** (task 915)。`n <= base` の枝が `cap` を
/// 見ていなかったため、`base > cap` (既定のストリーミング経路では起きないが、
/// 将来 `DEFAULT_PF_CHUNK_STREAM` を上げたときや、`DENNO_PREFILL_BATCH_CHUNK`
/// を直に大きくしたとき) に GDN 連鎖の境界 2048 を踏みうる。
pub fn balanced_chunk(n: usize, base: usize, cap: usize) -> usize {
    let base = base.max(1);
    let cap = cap.max(1);
    if n == 0 || n <= base {
        return n.max(1).min(base).min(cap);
    }
    let nch = n.div_ceil(cap);
    n.div_ceil(nch).clamp(1, cap)
}

/// この prefill のチャンク長 (純関数)。
///
/// 均等割りは「ストリーミング経路」「`DENNO_PF_CHUNK_BALANCE` が on」
/// 「`DENNO_PF_CHUNK` の**明示**指定が無い」の 3 つが揃ったときだけ効く。
/// 長いプロンプト (2 枚を超える) まで広げるのは `long_on`
/// ([`CHUNK_BALANCE_LONG_ENV`]) が on のときだけ (task 246 で追加)。
///
/// **`chunk_override()` で判定してはいけない**: あれは未設定のとき
/// `Some(DEFAULT_PF_CHUNK_STREAM)` を返すので、常に「明示指定あり」に見えて
/// ゲートが一度も発火しない (lab t239c で実際に踏んだ)。明示判定は
/// [`chunk_override_from_value`] に生の env を渡して行う。
pub fn chunk_for_prefill(
    n: usize,
    base: usize,
    cap: usize,
    balance_on: bool,
    long_on: bool,
    stream_on: bool,
    explicit_override: bool,
) -> usize {
    let cap = cap.max(1);
    if !balance_on || !stream_on || explicit_override {
        return base.max(1);
    }
    // 2 枚以内は task 239 の範囲。それを超える長さは long ゲートが要る。
    if n > cap.saturating_mul(2) && !long_on {
        return base.max(1);
    }
    balanced_chunk(n, base, cap)
}


/// 均等割りを使うか (プロセスで 1 回だけ env を読む)。
pub fn chunk_balance() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| chunk_balance_from_value(std::env::var(CHUNK_BALANCE_ENV).ok().as_deref()))
}

/// `DENNO_PF_CHUNK_BALANCE_LONG`: 均等割りを 2 枚を超える長さ (14k など) まで
/// 広げる (task 246)。
///
/// 3,222 トークンは 1,611 × 2 枚で済むが、14,018 は 1,536 固定だと 10 枚
/// (9 × 1,536 + 194) になり、同じ expert を 10 回上げる。上限
/// [`CHUNK_BALANCE_CAP`] (2,047) の下で枚数を最小にすると 2,003 × 7 枚になり、
/// 転送量が約 3 割減る見込み (推定)。
///
/// 既定は off (第 1 ラウンドの lab で測ってから決める)。
pub const CHUNK_BALANCE_LONG_ENV: &str = "DENNO_PF_CHUNK_BALANCE_LONG";

/// [`CHUNK_BALANCE_LONG_ENV`] の既定 (off = 従来の固定 1,536)。
///
/// lab t246b (depth8k、int-auto 1d36583f6 + br239、x0/base/lbal/lbal2/base2):
///
/// | cond | c8000 cold (14,018 tok) | 転送 up_MB | copy_s | c8000 cold decode | c2000 cold |
/// | --- | --- | --- | --- | --- | --- |
/// | base / base2 | 25.11 / 25.11 s | 151,898 | 5.89 | 18.4 / 18.4 | 7.07 / 7.09 s |
/// | lbal | 24.41 s | 122,068 | 4.80 | 18.9 | 6.80 s |
/// | lbal2 | 24.33 s | 122,068 | 4.74 | 18.3 | 6.80 s |
///
/// チャンクは 10 枚 (9 枚ストリーム + 194 トークンの従来経路) から 2,003 × 7 枚へ。
/// 転送は -20%、copy は -1.1 s だが**壁時計は -2.9%** にとどまる (14k の prefill は
/// 転送よりホスト側の計算が支配的で、7 枚が上限 = GDN 連鎖の境界 2,048 の手前)。
/// 目標の -5% に届かないので**既定 off**。
pub const DEFAULT_CHUNK_BALANCE_LONG: bool = false;

/// [`CHUNK_BALANCE_LONG_ENV`] の解釈 (純関数)。**明示的な真値だけ on**。
pub fn chunk_balance_long_from_value(v: Option<&str>) -> bool { denno_telemetry::env_parse::bool_or(v, DEFAULT_CHUNK_BALANCE_LONG) }

/// 長いプロンプトまで均等割りするか (プロセスで 1 回だけ env を読む)。
pub fn chunk_balance_long() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        chunk_balance_long_from_value(std::env::var(CHUNK_BALANCE_LONG_ENV).ok().as_deref())
    })
}

// ---------------------------------------------------------------------------
// task 2490: prefill の (チャンク, タイル) の自動選択を expert 経路に合わせる
// ---------------------------------------------------------------------------
//
// 層優先 prefill の `DENNO_PF_POOL_BIG` (既定 on) は、VRAM を借りてタイルを
// 全トークン (= 1 パス) まで上げる。これは dev MoE (GPU の expert カーネル) が
// 回るときの最適で、lab t279c では 14k cold が -39/-50% だった。
//
// ところが dev MoE のゲートが落ちるモデルでは、1 パスの**ホスト** MoE が
// ページフォールトで遅い。既定モデル (UD-IQ3_XXS、expert は IQ3_XXS / IQ2_S /
// IQ4_NL / IQ4_XS / type 42 の混在) は lab t2490a で全層 `理由: gate` により
// CPU へ落ち、同一 run・同一 chunk 512 で:
//
// | 形 | 14k cold | minflt | peak VRAM |
// | --- | ---: | ---: | ---: |
// | 1 パス (タイル 14,018、プール 4,094 MiB) | 205.70 s | 47.6M | 11,461 MiB |
// | 3 パス (タイル 5,120、プール 2,317 MiB) | 142.96 s | 5.9M | 9,159 MiB |
//
// タイルを上げる計画は、GPU の expert 経路が使えるときだけ効く。on では
// **dev MoE のゲートが落ちると分かっているとき**に大きい形を採らない。
// `DENNO_PF_ONEPASS=1` の明示指定は従来どおり優先する (実験の切り札)。

/// `DENNO_CUDA_PF_CHUNK_AUTO`: prefill の形 (チャンク / タイル) の自動選択を、
/// そのモデルで実際に走る expert 経路に合わせる (task 2490、既定 off)。
pub const CHUNK_AUTO_ENV: &str = "DENNO_CUDA_PF_CHUNK_AUTO";

/// [`CHUNK_AUTO_ENV`] の既定 (off = 従来どおりプールの大きい形を試す)。
pub const DEFAULT_CHUNK_AUTO: bool = false;

/// [`CHUNK_AUTO_ENV`] の解釈 (純関数)。**明示的な真値だけ on**。
pub fn chunk_auto_from_value(v: Option<&str>) -> bool { denno_telemetry::env_parse::bool_or(v, DEFAULT_CHUNK_AUTO) }

/// 自動選択を使うか (プロセスで 1 回だけ env を読む)。
pub fn chunk_auto() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| chunk_auto_from_value(std::env::var(CHUNK_AUTO_ENV).ok().as_deref()))
}

/// [`CHUNK_AUTO_ENV`] の判定 (純関数): プールの大きい形 (タイルを上げる計画) を
/// 採ってよいか。`auto` off なら常に true (従来)、on なら dev MoE が回るときだけ。
pub fn pf_pool_big_allowed(auto: bool, dev_moe_ok: bool) -> bool {
    !auto || dev_moe_ok
}

// ---------------------------------------------------------------------------
// task 246: prefill 終端で decode の作業集合を LRU の先頭へ寄せる
// ---------------------------------------------------------------------------
//
// 機序 (REPORT_P239): 固定 1,536 で切ると 3,222 トークンの末尾が 150 トークン
// (< `stream_min_tok` = 512) になり、その 1 枚だけ**従来経路**へ落ちる。従来経路は
// 1 トークンずつ `moe_ffn_quant` を通るので、ヒットした expert を `acquire` で
// 触る (= LRU の先頭へ寄せる)。均等割りで 2 枚にすると全チャンクがストリーミング
// 経路 (peek のみ = **LRU を触らない**) になり、末尾の温めが消える。これが
// c8869 の decode ヒット率 0.929 → 0.912 / decode +2% の正体。
//
// 対策は H2D を伴わない「触り直し」: 最後のチャンクの末尾 `TOK` トークンが選んだ
// expert を、**トークン順 → 層順 → j 順**に `touch_many` する。これは従来経路が
// やっていたことと同じ順序で、載っていない鍵は黙って飛ばす (アップロードしない)。
// `TOK` は従来経路に落ちていた末尾チャンクの長さ (c8869 で 150、14k で 194) を
// 覆う 256 を既定にする。

/// `DENNO_PF_DEC_RESEED`: prefill の終端で末尾トークンの expert を LRU の先頭へ
/// 寄せ直す (task 246、H2D なし)。
pub const DEC_RESEED_ENV: &str = "DENNO_PF_DEC_RESEED";

/// [`DEC_RESEED_ENV`] の既定 (off)。
///
/// lab t246a / t246c (tools) の実測: 発火はする (`[pf-reseed] tok=256 keys=122880
/// resident=89844 (73.1%) in 1.84ms`、`[pf-reseed] tok=19 ... in 0.25ms` = 短い
/// prefill でも末尾 19 トークンぶん)。decode のヒット率は 0.910 → 0.913 (+0.3 pp)
/// で、COND 全体の decode 中央値は 20.3 → 20.3 (変化なし)。
/// **c8869 cold の直後の decode +5.8% は消えない** (bal 20.0 / reseed 19.8 /
/// base 18.8) ので、目標 (decode +1% 以内) は満たさない。既定 off。
pub const DEFAULT_DEC_RESEED: bool = false;

/// `DENNO_PF_DEC_RESEED_TOK`: 何トークンぶんを寄せ直すか (既定 256)。
pub const DEC_RESEED_TOK_ENV: &str = "DENNO_PF_DEC_RESEED_TOK";

/// [`DEC_RESEED_TOK_ENV`] の既定。
pub const DEFAULT_DEC_RESEED_TOK: usize = 256;

/// [`DEC_RESEED_TOK_ENV`] の上限 (これを超える指定は丸める)。
pub const DEC_RESEED_TOK_MAX: usize = 4096;

/// [`DEC_RESEED_ENV`] の解釈 (純関数)。**明示的な真値だけ on**。
pub fn dec_reseed_from_value(v: Option<&str>) -> bool { denno_telemetry::env_parse::bool_or(v, DEFAULT_DEC_RESEED) }

/// 寄せ直しを使うか (プロセスで 1 回だけ env を読む)。
pub fn dec_reseed_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| dec_reseed_from_value(std::env::var(DEC_RESEED_ENV).ok().as_deref()))
}

/// [`DEC_RESEED_TOK_ENV`] の解釈 (純関数)。0 と解析不能は既定。
pub fn dec_reseed_tok_from_value(v: Option<&str>) -> usize {
    match v.map(str::trim).and_then(|s| s.parse::<usize>().ok()) {
        Some(n) if n > 0 => n.min(DEC_RESEED_TOK_MAX),
        _ => DEFAULT_DEC_RESEED_TOK,
    }
}

/// 寄せ直すトークン数 (プロセスで 1 回だけ env を読む)。
pub fn dec_reseed_tok() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| dec_reseed_tok_from_value(std::env::var(DEC_RESEED_TOK_ENV).ok().as_deref()))
}

/// 末尾トークンの選択を控える器。
///
/// `per_layer[layer]` は「層 `layer` の末尾 `tok` トークン × k 本」を
/// **トークン昇順 → j 昇順**で平らに持つ (先頭が `nt - tok` 番目のトークン)。
#[derive(Default)]
struct DecHot {
    /// 最後に観測したチャンクのトークン数 (層 0 で更新)。
    nt: usize,
    /// 1 トークンあたりの選択数 (層で同じ)。
    k: usize,
    /// 控えた末尾トークン数。
    tok: usize,
    /// 層 → 末尾トークンの選択 (平ら)。
    per_layer: Vec<Vec<u16>>,
}

thread_local! {
    static DEC_HOT: std::cell::RefCell<DecHot> = std::cell::RefCell::new(DecHot::default());
}

/// 1 層ぶんの選択を控える本体 (純粋・テスト可能)。
///
/// 層 0 がチャンクの先頭 (このエンジンは層を 0 から順に回す)。チャンクが
/// 変わると前のチャンクの内容は捨てるので、prefill が終わった時点では
/// **最後のチャンク**の末尾トークンだけが残る。
fn note_tail_into(h: &mut DecHot, layer: usize, nt: usize, k: usize, sels: &[usize], tok: usize) {
    if nt == 0 || k == 0 || tok == 0 || sels.len() != nt * k {
        return;
    }
    if layer == 0 || h.nt != nt || h.k != k {
        if layer != 0 {
            // 層によってチャンク長が違うのは想定外 (控えない方が安全)。
            return;
        }
        h.nt = nt;
        h.k = k;
        h.tok = tok.min(nt);
        h.per_layer.clear();
    }
    if h.tok != tok.min(nt) || h.k != k {
        return;
    }
    if h.per_layer.len() <= layer {
        h.per_layer.resize_with(layer + 1, Vec::new);
    }
    let lo = nt - h.tok;
    let row = &mut h.per_layer[layer];
    row.clear();
    row.extend(sels[lo * k..].iter().map(|&e| e as u16));
}

/// 1 層ぶんの選択を控える (`sels` は `nt * k` の平らな配列、行はトークン昇順)。
pub fn note_tail_selection(layer: usize, nt: usize, k: usize, sels: &[usize]) {
    if !dec_reseed_on() {
        return;
    }
    let tok = dec_reseed_tok();
    DEC_HOT.with(|c| note_tail_into(&mut c.borrow_mut(), layer, nt, k, sels, tok));
}

/// 控えた選択を「触る順」で取り出す本体 (純粋・テスト可能)。取り出したら消す。
///
/// 順序は従来経路 (1 トークンずつ回す経路) と同じ
/// 「トークン昇順 → 層昇順 → j 昇順」。`touch_many` は渡した順に新しくするので、
/// 最後のトークンの選択が一番「最近使った」になる。
fn take_dec_hot_from(h: &mut DecHot, tok: usize) -> (Vec<(u16, u16)>, usize) {
    let (ntok, k) = (h.tok.min(tok), h.k);
    let mut out: Vec<(u16, u16)> = Vec::new();
    if ntok > 0 && k > 0 {
        out.reserve(ntok * k * h.per_layer.len());
        for t in 0..ntok {
            for (layer, row) in h.per_layer.iter().enumerate() {
                if row.len() != ntok * k {
                    continue;
                }
                for j in 0..k {
                    out.push((layer as u16, row[t * k + j]));
                }
            }
        }
    }
    *h = DecHot::default();
    (out, ntok)
}

/// 控えた選択を「触る順」で取り出す (**取り出したら消す**)。ゲート off なら空。
///
/// 戻り値は `(keys, 末尾トークン数)`。
pub fn take_dec_hot_keys() -> (Vec<(u16, u16)>, usize) {
    if !dec_reseed_on() {
        return (Vec::new(), 0);
    }
    let tok = dec_reseed_tok();
    DEC_HOT.with(|c| take_dec_hot_from(&mut c.borrow_mut(), tok))
}

/// [`PF_CHUNK_ENV`] の解釈 (純関数)。0・空・偽値・解析不能は `None` (= 上書きしない)。
pub fn chunk_override_from_value(v: Option<&str>) -> Option<usize> {
    let s = v?.trim();
    if s.is_empty() {
        return None;
    }
    if matches!(
        s.to_ascii_lowercase().as_str(),
        "0" | "off" | "false" | "no"
    ) {
        return None;
    }
    let n: usize = s.parse().ok()?;
    if n == 0 {
        None
    } else {
        Some(n.clamp(1, 65536))
    }
}

/// 実際に使う上書き値。
///
/// 優先順: `DENNO_PF_CHUNK` (明示) > ストリーミング経路の既定
/// ([`DEFAULT_PF_CHUNK_STREAM`]) > 上書きなし (`DENNO_PREFILL_BATCH_CHUNK` の経路)。
pub fn chunk_override() -> Option<usize> {
    static N: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *N.get_or_init(|| match std::env::var(PF_CHUNK_ENV).ok().as_deref() {
        Some(s) => chunk_override_from_value(Some(s)),
        // 未設定: ストリーミング経路 (1 層 1 チャンクで上げる) のときだけ既定を当てる。
        // stream off では従来の `DENNO_PREFILL_BATCH_CHUNK` をそのまま使う。
        None => stream_enabled().then_some(DEFAULT_PF_CHUNK_STREAM),
    })
}

/// [`EXPERT_IQ_PF_MIN_HITS_ENV`] の既定値。
pub const DEFAULT_MIN_HITS: usize = 4;

/// [`EXPERT_IQ_PF_UPLOAD_MB_ENV`] の既定値 (0 = 上げ直さない)。
pub const DEFAULT_UPLOAD_MB: usize = 0;

/// [`EXPERT_IQ_PF_UPLOAD_ROWS_ENV`] の既定値。
pub const DEFAULT_UPLOAD_ROWS: usize = 8;

/// [`STREAM_ENV`] の既定値。**task 165 で採用して on**。
///
/// task 162 は lab t162c で不採用だった (14,018 が -12.4% で目標 -15% に届かず)。
/// task 165 の lab で残りを詰めた (depth8k、比較は各 run の off に対して):
///
/// | 条件 | 3,826 cold | 14,018 cold | decode |
/// | --- | --- | --- | --- |
/// | t165a ut=1 (スレッド) | 29.30 s | 102.10 s | 28 ms/tok |
/// | t165a ut=0 (直列) | 28.68 s | 99.97 s | 28 ms/tok |
/// | t165b g64+WC | 27.30 s (-22.5%) | 95.06 s (-15.3%) | 28 ms/tok |
/// | t165c g64+WC | 27.32 s (-22.7%) | 95.31 s (-15.3%) | 28 ms/tok |
///
/// 効いたのは **write-combined のバウンス** (probe 26.8 → 53.5 GB/s、copy も
/// 2 割減) と **グループ 64** (per-group の固定費が半分)。上げ専用スレッドは
/// 効かなかった (`STREAM_UT_ENV` を見よ)。
pub const DEFAULT_STREAM_ON: bool = true;

/// [`STREAM_MB_ENV`] の既定値 (2 枚で 512 MiB)。
pub const DEFAULT_STREAM_MB: usize = 512;

/// [`STREAM_MIN_TOK_ENV`] の既定値 (これ未満は従来経路)。
pub const DEFAULT_STREAM_MIN_TOK: usize = 512;

/// [`STREAM_GROUP_ENV`] の既定値 (1 回に上げる expert 数)。
///
/// task 165: 32 → 64 (固定費の削減。lab t165c: 14k cold は g32 96.81 s に対し
/// g64 95.31 s)。
///
/// task 324: **64 → 32**。カーネルの転送の裏への重なり (`DENNO_PF_UP_GPUWAIT`)
/// が既定になると、残る露出は**層の入口の段差** (最初のグループの転送) になる。
/// 段差はグループのバイト数に比例するので、g64 → g32 で半減する。lab t324b
/// (3,826 cold、2 ラウンド): g64 2,605 / 2,607 → g32 2,532 / 2,532 ms (-2.8%)、
/// 14k cold 6,641 → 6,517 (-1.9%)。`DENNO_PF_STREAM_GROUP=64` で切り戻せる。
///
/// task 550: UD-Q4_K_XL で **64 を測り直して棄却** (lab t550b)。ミス読みが
/// O_DIRECT (既定 on) になったので同時発行を増やす狙いだったが、3,826 cold の
/// `copy_s` は g32 7.69 / 7.24 に対し g64 **7.60 / 17.32 s** (2 ラウンド目に跳ねる)、
/// 14k は 8.35 → **14.99 s**。g64 + 512 KiB は 6.83 / 6.93 と速かったが、
/// t550c で再現しなかった (§REPORT_P550)。既定 32 のまま。
pub const DEFAULT_STREAM_GROUP: usize = 32;

/// [`STREAM_PIN_ENV`] の既定値 (1 = pinned バウンス + 非同期)。
pub const DEFAULT_STREAM_PIN: usize = 1;

/// [`STREAM_UT_ENV`] の既定値 (task 320: **on**。`0` / `off` / `false` で直列経路)。
///
/// task 165: 当時は既定 off だった (lab t165a、層優先になる前のチャンク優先で
/// ut=1 は 14k cold 102.10 s、ut=0 は 99.97 s)。当時は写しと DMA が同じ
/// 帯域を食ううえ、依頼が 1 グループ先だけだったため隠れなかった。
///
/// task 320 で層優先 + グループ 64 + 3 枚のステージングの経路で測り直した
/// (lab t320a / t320b、depth8k、比較は同じ run の base/base2):
///
/// | 条件 | 3,826 cold | 14k cold | decode |
/// | --- | --- | --- | --- |
/// | t320a ut=1 (load 4.7) | 2.891 s (対 base 3.112 / base2 2.818) | 7.30 s (対 base 8.56 / base2 8.72) | 17.1 (base 17.1) |
/// | t320b ut=1 (load 1.9) | **2.642 s (対 base 2.776 / base2 2.791)** | 6.77 s (対 base 6.80 / base2 6.84) | 17.3 (base 17.1) |
/// | t320b ut=1 + 先読み 2 | 2.647 s | 6.75 s | 17.4 |
///
/// 3,826 は 2 ラウンドの中央値で **-4.9%** (t320b、負荷の高い t320a でも -5%)。
/// 14k は負荷の高い run で -14.7%、空いている run では -0.4% (床は DDR 帯域)。
/// decode は 17.1-17.4 で 0.1 ms の刻み幅の範囲 (差は経路の外)。
/// `exposed_host` は 1,402 → 1,270 ms、`stage_copy` はワーカーへ移り
/// (`up_wait` 405 → 1,112 ms)、`gpu_busy` は 1,364 → 1,376 ms で変わらない。
pub const DEFAULT_STREAM_UT: bool = true;

/// `DENNO_PF_STREAM_LOOKAHEAD`: 上げ専用スレッドへ **何グループ先まで** 依頼するか
/// (task 320、既定 1 = task 165 のまま)。
///
/// 依頼を 1 つ先に限ると、計算スレッドが待つ `ev_up` は「1 反復ぶん前に
/// 依頼したグループ」のもので、そのグループはまだ写し (1 グループ 約 3 ms) と
/// DMA を終えていない。つまり写しがカーネルの裏に隠れず、直列のときと
/// ほとんど変わらない (lab t320a: ut=1 で wall -5.0%、`up_wait` 405 → 1,112 ms)。
/// 2 つ先まで依頼すると、待つグループは 2 反復前に依頼済みになり、写しは
/// カーネルの裏に隠れる。
///
/// 上限はステージングの枚数 - 1 ([`crate::cuda`] の 3 枚 = 2)。
/// 依頼が 2 つ先まで進むと 3 枚すべてが「上げ中」になり、スロットの再利用は
/// 前のグループのカーネル完了 (`ev_use`) を待つ (正しさは変わらない)。
pub const STREAM_LOOKAHEAD_ENV: &str = "DENNO_PF_STREAM_LOOKAHEAD";

/// [`STREAM_LOOKAHEAD_ENV`] の既定値 (1 = 1 つ先だけ)。
pub const DEFAULT_STREAM_LOOKAHEAD: usize = 1;

/// `DENNO_PF_STREAM_LOOKAHEAD_PREAD`: **pread を使うグループだけ** 何グループ先まで
/// 依頼するか (task 570、既定 2 = 3 枚のステージングを埋める)。
///
/// # なぜ「pread のときだけ」か
///
/// UD-Q4_K_XL の prefill はディスク律速で、深さがまだ効く (lab t566a、
/// `MODEL=flash-next-UD-Q4_K_XL`、depth8k、同じ run の b / b2 に対して):
///
/// | COND | 3,826 cold (r1 / r2) | 14k cold | `rd_max` | 平均同時 |
/// | --- | --- | --- | --- | --- |
/// | b (既定) | 7,339.4 / 6,765.4 ms | 11,370 ms | 64 | 19-22 本 |
/// | `d3` (lookahead 2 + workers 3) | **6,599.8 / 6,346.6 ms** | **10,860 ms** | 82-84 | 28-32 本 |
///
/// 14k の対照は末尾の b2 (11,440 ms) なので -5.1%。3,826 は b の中央値 7,052 に
/// 対して -8.2%、b2 の 6,730 に対しても -4.1%。decode は 12.9 ms/tok で不変、
/// md5 は `c2000_cold` / `c8000_cold` が全 COND SAME。
///
/// 一方 **既定モデル (UD-IQ3_XXS) はこの深さを要らない**: P379 が同じ既定モデルで
/// `DENNO_PF_STREAM_LOOKAHEAD=2` を測って 3,826 +2.4% / 14k +3% と**負けて**いる
/// (写しは DRAM 21 GB/s で、深くすると `pf_slot_prepare` の再利用待ちが増えるだけ)。
/// そこで**既定の lookahead は 1 のまま**にし、`pread` の立つグループだけ深くする。
/// 既定モデルの経路は 1 グループ先のまま (= P379 の設定そのもの) なので、
/// 既定モデルの数字は構造的に変わらない (lab t570b でも decode 32.3 / prefill
/// 28.98 -> 29.02 s、md5 SAME、errors 0 で不変を確認)。
///
/// `0` で「base と同じ」= このゲートを切った状態へ戻せる
/// (`DENNO_PF_STREAM_LOOKAHEAD_PREAD=0` または `DENNO_PF_STREAM_LOOKAHEAD=1` +
/// `DENNO_PF_UP_WORKERS=2` で t566a 以前と同じ)。
pub const STREAM_LOOKAHEAD_PREAD_ENV: &str = "DENNO_PF_STREAM_LOOKAHEAD_PREAD";

/// [`STREAM_LOOKAHEAD_PREAD_ENV`] の既定値 (2 = 3 グループを同時に流す)。
pub const DEFAULT_STREAM_LOOKAHEAD_PREAD: usize = 2;

/// 依頼を何グループ先まで出すか (純関数)。0..=2 に丸める。0 は「base と同じ」。
pub fn stream_lookahead_pread_from_value(v: Option<&str>) -> usize {
    let Some(s) = v.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_STREAM_LOOKAHEAD_PREAD;
    };
    match s.parse::<usize>() {
        Ok(n) => n.min(2),
        Err(_) => DEFAULT_STREAM_LOOKAHEAD_PREAD,
    }
}

/// pread のときの依頼先読み数 (プロセスで 1 回だけ env を読む)。
pub fn stream_lookahead_pread() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        stream_lookahead_pread_from_value(
            std::env::var(STREAM_LOOKAHEAD_PREAD_ENV).ok().as_deref(),
        )
    })
}

/// このグループの実効の依頼先読み数 (純関数)。
///
/// `pread` の立つグループだけ [`stream_lookahead_pread`] まで深くし、それ以外は
/// `base` のまま。値が小さい側へは動かさない (`max`)。
pub fn lookahead_for(pread: bool, base: usize, deep: usize) -> usize {
    if pread {
        base.max(deep)
    } else {
        base
    }
}

/// 依頼を何グループ先まで出すか (純関数)。1..=2 に丸める。
pub fn stream_lookahead_from_value(v: Option<&str>) -> usize {
    let Some(s) = v.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_STREAM_LOOKAHEAD;
    };
    match s.parse::<usize>() {
        Ok(n) => n.clamp(1, 2),
        Err(_) => DEFAULT_STREAM_LOOKAHEAD,
    }
}

/// 依頼を何グループ先まで出すか (プロセスで 1 回だけ env を読む)。
pub fn stream_lookahead() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        stream_lookahead_from_value(std::env::var(STREAM_LOOKAHEAD_ENV).ok().as_deref())
    })
}

/// `DENNO_PF_UP_WORKERS`: 上げ専用スレッドの本数 (task 554、既定 2)。
///
/// # なぜ (task 550 が残した「壁は同時発行の深さ」の続き)
///
/// UD-Q4_K_XL の 3,826 cold は壁 9.8 s の 90% が `up_wait` (ステージングの写し
/// 待ち) で、その中身はディスク読み。`[exp-pf-stream]` の実測 (t554a の b) では
/// ディスクのミスが **1 グループあたり 15.6 本** (`odb_n/grp` = 26,044/1,674)
/// しかなく、pread の枠 32 本に対して平均同時発行は 11.3 本 (`odb_ms/copy_s`)。
/// 写しは 1 グループずつの barrier なので、枠を増やしても (PREAD_THREADS 48/64)、
/// 読みを細かくしても (P530)、グループを広げても (P550 g64) 埋まらない。
/// **上げスレッドを 2 本にして 2 グループの写しを重ねる**と、グループの境目でも
/// プールに仕事が残り、ディスクが遊ばない。
///
/// lab の実測 (UD-Q4_K_XL、depth8k、baseline の 4 本 + `DENNO_PF_UP_WORKERS`)。
/// 壁時計は `[q4ledger-pf] tok=3826/14018 wall=`:
///
/// | lab | SHA | COND | 3,826 cold | 14k cold |
/// | --- | --- | --- | ---: | ---: |
/// | t554e | 8cc3e19 | b (1 本) | 9,034 ms | 12,400 ms |
/// | t554e | 8cc3e19 | d2 (既定 2 本) | **7,580 / 7,541 ms** | **11,138 ms** |
/// | t554e | 8cc3e19 | b2 (1 本、末尾) | 8,592 ms | 13,365 ms |
///
/// 3,826 で -16.1 / -16.5% (対 b)、-11.2 / -11.7% (対 b2)、14k で -10.2% (対 b)、
/// -16.7% (対 b2)。値はビット一致 (`c2000_cold` = `73510e1f`、`c8000_cold` =
/// `47c833e2` が全 COND SAME)、decode 13.1 ms/tok で不変。
///
/// 既定モデル (UD-IQ3_XXS) は t554h で 4 COND x 2 ラウンドとも
/// `c2000_cold` = `9b28e018` / decode 10.4 ms/tok / 3,826 cold 2,110-2,138 ms で
/// 差 0 (pread を使わない層はワーカー 0 にだけ送る)。
///
/// 1 本あたりの pread 本数は `DENNO_PF_PREAD_THREADS` (task 606 で 32 -> 16) で、2 本は
/// **1 本の pool を共有する**。2 本に分けた版 (2 x 32 本) は t554a/t554b で
/// 3,826 が -29%、14k が -19/-25% とさらに速かったが、**既定モデルの 3,826 cold が
/// 返らなくなった** (t554c/t554d) ので捨てた。
pub const UP_WORKERS_ENV: &str = "DENNO_PF_UP_WORKERS";

/// [`UP_WORKERS_ENV`] の既定値 (3 = 3 グループの写しを重ねる。task 570 で 2 -> 3)。
///
/// # なぜ 3 か (lab t566a、UD-Q4_K_XL、depth8k、同じ run の b / b2 に対して)
///
/// 2 本にしたとき (task 554) は 3,826 で -16% だったが、写しの壁はまだ
/// 「1 グループの最後の 1 本」で伸びていた (`rd_max` 63 に対し平均同時 19-22 本)。
/// 3 本にすると平均同時が 28-32 本・`rd_max` 82-84 になり、**3,826 cold が
/// 7,339.4 / 6,765.4 -> 6,599.8 / 6,346.6 ms、14k cold が 11,370 -> 10,860 ms**
/// (decode 12.9 ms/tok 不変、md5 全 COND SAME)。詳細は
/// [`STREAM_LOOKAHEAD_PREAD_ENV`] の doc。
///
/// **非 pread の層 (既定モデル) はワーカー 0 にしか送らない** ([`crate::cuda`] の
/// `PfUp::submit`) ので、既定モデルの経路は 2 本のときと同一 (t570b で
/// decode 32.3 / prefill 28.98 -> 29.02 s、md5 SAME、errors 0)。
pub const DEFAULT_UP_WORKERS: usize = 3;

/// 上げスレッドの本数の解釈 (純関数)。1..=3 に丸める。
///
/// 上限 3 はステージングの枚数 ([`crate::cuda`] の 3 枚) に合わせたもの
/// (計算側が 2 グループ先までしか依頼しないので、3 本目は待つだけ)。
pub fn up_workers_from_value(v: Option<&str>) -> usize {
    let Some(s) = v.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_UP_WORKERS;
    };
    match s.parse::<usize>() {
        Ok(n) => n.clamp(1, 3),
        Err(_) => DEFAULT_UP_WORKERS,
    }
}

/// 上げスレッドの本数 (プロセスで 1 回だけ env を読む)。
pub fn up_workers() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        up_workers_from_value(std::env::var(UP_WORKERS_ENV).ok().as_deref())
    })
}

/// `DENNO_PF_UP_DECOUPLE=1`: 上げ専用スレッドのホスト待ちを「pinned を前回
/// 読んだ DMA の完了」だけにし、VRAM ステージングの再利用待ち (カーネルの完了) は
/// 上げストリームの `cuStreamWaitEvent` として GPU に守らせる (task 320、既定 off)。
///
/// 既定 (off) ではワーカーがカーネルの完了をホストで待つので、写しは常に
/// 「前のグループのカーネルが終わってから」始まる。1 グループの内訳は
/// 写し 3.1 ms / DMA 2.5 ms (競合時 3.2) / カーネル 4.0 ms で、直列に近い
/// 並びだと壁時計は 3 つの和になる (lab t320b: 3,826 cold で
/// wall 2,644 = gpu_busy 1,376 + exposed 1,268、ut=1 のまま)。
/// 分離すると写しがカーネルの裏に入り、壁時計は「カーネル」と「転送」の
/// 大きいほうに近づく (推定)。
pub const UP_DECOUPLE_ENV: &str = "DENNO_PF_UP_DECOUPLE";

/// [`UP_DECOUPLE_ENV`] の解釈 (明示的な真値だけ on)。
pub fn up_decouple_from_value(v: Option<&str>) -> bool { denno_telemetry::env_parse::bool_or(v, false) }

/// ホスト待ちを DMA の完了だけにするか (プロセスで 1 回だけ env を読む)。
pub fn up_decouple_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| up_decouple_from_value(std::env::var(UP_DECOUPLE_ENV).ok().as_deref()))
}

/// `DENNO_PF_UP_GPUWAIT=1`: 計算スレッドがグループの H2D 完了を**ホストで待たず**、
/// 計算ストリームに `cuStreamWaitEvent` として入れる (task 324、既定 off)。
///
/// # なぜ要るか (lab t320c の台帳、3,826 cold、既定 ut=1)
///
/// 転送は写しが床 (22.65 GB / 1.08 s = 21 GB/s、DDR 律速) で、MoE のカーネルは
/// 同じ区間に 598 ms ある。ところが計算スレッドはグループごとに
/// `cuEventSynchronize(ev_up)` で H2D の完了を待ってからカーネルを積むので、
/// 待っているあいだ GPU は遊び、カーネルは転送の**後ろ**に直列に付く
/// (wall 2,604 = gpu_busy 1,375 + exposed 1,228、うち `up_wait` 1,111)。
///
/// 待ちを GPU の後ろへ送ると、GPU は前のグループの転送完了で自分から走り出し、
/// 計算スレッドは次の依頼を積み続けられる。壁時計は「転送」と「カーネル」の
/// 大きいほう (推定 1.1 s) に近づく。
///
/// 依頼 (`PfUpJob`) の H2D は**積まれた後**でないと `cuStreamWaitEvent` が
/// 古い記録を見るので、`ready` (ワーカーが ev_up を記録した) まではホストで待つ。
pub const UP_GPUWAIT_ENV: &str = "DENNO_PF_UP_GPUWAIT";

/// [`UP_GPUWAIT_ENV`] の既定値 (lab t324b で採ったので on)。
///
/// lab t324b (3,826 cold、2 ラウンド、t324b の `[q4ledger-pf]`): gpuwait + nosync +
/// group 32 で 2,532 / 2,532 ms、旧既定 (off) は 2,607 / 2,609 ms = **-2.9%**。
/// 14k cold は 6,517 対 6,655 = -2.1% (round 1 の 1 サンプル)。
pub const DEFAULT_UP_GPUWAIT: bool = true;

/// [`UP_GPUWAIT_ENV`] の解釈。未設定は [`DEFAULT_UP_GPUWAIT`]、
/// `0` / `off` などは偽。
pub fn up_gpuwait_from_value(v: Option<&str>) -> bool { denno_telemetry::env_parse::bool_or(v, DEFAULT_UP_GPUWAIT) }

/// グループの H2D 完了を計算ストリームの待ちにするか (プロセスで 1 回だけ env を読む)。
pub fn up_gpuwait_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| up_gpuwait_from_value(std::env::var(UP_GPUWAIT_ENV).ok().as_deref()))
}

/// `DENNO_PF_STREAM_NOSYNC=1`: 層優先 MoE の出力がデバイスのままのとき、
/// 層の終端で `cuCtxSynchronize` しない (task 324、既定 off)。
///
/// # なぜ要るか
///
/// 層の終端の同期は「最後のグループのカーネル + 累積」が終わるまでホストを
/// 止める。その間 GPU は遊び、次の層の attention はその後でしか積まれない。
/// 待たなくても、次の層のホスト側の書き込みは同期コピー (`cuMemcpyHtoD` /
/// `cuMemcpyDtoH`) なので、既定ストリームの前の仕事を待つ = 順序は保たれる。
/// 出力をホストへ戻す経路 (`PfStreamIo::Host`) は従来どおり待つ。
pub const STREAM_NOSYNC_ENV: &str = "DENNO_PF_STREAM_NOSYNC";

/// [`STREAM_NOSYNC_ENV`] の既定値 (gpuwait と一緒に lab t324b で採ったので on)。
///
/// 単独では効果なし (lab t324b の gwn 2,606 対 gw 2,611 ms) だが、採った形
/// (gpuwait + nosync + group 32) の一部なので同じ既定にする。
pub const DEFAULT_STREAM_NOSYNC: bool = true;

/// [`STREAM_NOSYNC_ENV`] の解釈。未設定は [`DEFAULT_STREAM_NOSYNC`]。
pub fn stream_nosync_from_value(v: Option<&str>) -> bool { denno_telemetry::env_parse::bool_or(v, DEFAULT_STREAM_NOSYNC) }

/// 層の終端で同期しないか (プロセスで 1 回だけ env を読む)。
pub fn stream_nosync_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| stream_nosync_from_value(std::env::var(STREAM_NOSYNC_ENV).ok().as_deref()))
}

/// `DENNO_PF_STAGE_NOSYNC`: prefill の mix / combine の終端でホストが待たない。
///
/// # なぜ要るか (lab t329b の台帳、UD-Q4_K_XL の 14k cold、1 サンプル)
///
/// 14k は 48 層 × 7 チャンク = 336 チャンク層で、1 層あたり mix 2 回 + combine 2 回。
/// `other` 5,169 ms のうち **combine の待ちが 1,668 ms** (672 回 × 2.5 ms)、
/// `mix` も 870 ms (672 回 × 1.3 ms) を待ちに使っていた。`cuCtxSynchronize` は
/// **文脈の全ストリーム**を待つので、上げ専用スレッドの非同期 H2D (non-blocking
/// ストリーム) まで毎回吸い付ける。GPU は 21.5 s 動いていて壁は 27.7 s、差の
/// 6.1 s がこの露出。
///
/// # なぜ外してよいか
///
/// 段の終端でホストが待たなくても、次の段は
/// - 同じ (レガシー既定) ストリームへの非同期起動、または
/// - 同じストリームの**同期**コピー (`cuMemcpyHtoD` / `cuMemcpyDtoH`)
///
/// のどちらかで、どちらもストリーム順で前のカーネルの完了を待つ。ホストが
/// デバイスの結果を読む経路は必ず同期コピーを通る (`pf_take_mixed` /
/// `pf_download_res` / KV の `to_slice`) ので、古いバイト列は読まない。
/// 数値には触らない (バイト列も丸め順も同じ)。
///
/// # 実測 (lab t334a / t334b、UD-Q4_K_XL、depth8k、PROFILE=1)
///
/// 14k cold: t334a の b1 28.74 → ng **27.23 s (-5.3%)**、t334b の b1 29.11 →
/// ngw **27.33 s (-6.1%)**。3,826 cold (各 2 ラウンドの中央値) は t334a
/// 10.41 → 10.18 (-2.2%)、t334b 10.22 → 9.86 (-3.5%)。md5 は 8 run すべて一致。
/// 採用は lab の 2 ラウンド中央値 -2.0% (14k) / -2.2 と -3.5% (3,826) による。
pub const STAGE_NOSYNC_ENV: &str = "DENNO_PF_STAGE_NOSYNC";

/// [`STAGE_NOSYNC_ENV`] の既定 (lab t334 で採ったので **on**)。
pub const DEFAULT_STAGE_NOSYNC: bool = true;

/// [`STAGE_NOSYNC_ENV`] の解釈。未設定 / 空は [`DEFAULT_STAGE_NOSYNC`]。
pub fn stage_nosync_from_value(v: Option<&str>) -> bool { denno_telemetry::env_parse::bool_or(v, DEFAULT_STAGE_NOSYNC) }

/// mix / combine の終端で待たないか (プロセスで 1 回だけ env を読む)。
pub fn stage_nosync_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| stage_nosync_from_value(std::env::var(STAGE_NOSYNC_ENV).ok().as_deref()))
}

/// `DENNO_PF_ATTN_NOSYNC`: prefill の attention 連鎖 (full 層 / ssm 層 / shared) の
/// **段の終端**でホストが待たない。
///
/// # なぜ要るか (lab t329b の台帳、UD-Q4_K_XL の 14k cold、1 サンプル)
///
/// 336 チャンク層の待ちは `ssm` 1,546 ms (756 回 = 36 層 × 7 チャンク × 3 段) /
/// `full` 631 ms (168 回) / `other` 1,656 ms / `mix` 826 ms で、合計 4.66 s。
/// 壁 27.7 s のうち GPU が 21.5 s しか動いていない差がこれ。
///
/// ssm の連鎖は 1 チャンク層につき 3 回 (`投影` / `スキャン` / `out_proj`) 待つ。
/// もともと「段ごとの壁時計を意味のある値にするため」に置かれたもので、
/// 待った直後にホストが読むのは**同期コピーで落とした結果**か、`out_proj` の
/// 出力をそのまま combine に渡すデバイス経路だけ。full 層の 3 本も
/// 「待ってから `to_slice` で D2H」の形で、`to_slice` 自体がストリーム順。
///
/// # 数値
///
/// 待つ位置を消すだけで、起動するカーネルも引数もバイト列も変えない
/// (lab t334 の 8 run で md5 一致)。段ごとの壁時計 (`phase_ns`) は
/// 「起動だけ」の値になる。
pub const ATTN_NOSYNC_ENV: &str = "DENNO_PF_ATTN_NOSYNC";

/// [`ATTN_NOSYNC_ENV`] の既定 (lab t334 で採ったので **on**)。
pub const DEFAULT_ATTN_NOSYNC: bool = true;

/// [`ATTN_NOSYNC_ENV`] の解釈。未設定 / 空は [`DEFAULT_ATTN_NOSYNC`]。
pub fn attn_nosync_from_value(v: Option<&str>) -> bool { denno_telemetry::env_parse::bool_or(v, DEFAULT_ATTN_NOSYNC) }

/// attention 連鎖の段の終端で待たないか (プロセスで 1 回だけ env を読む)。
pub fn attn_nosync_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| attn_nosync_from_value(std::env::var(ATTN_NOSYNC_ENV).ok().as_deref()))
}

/// `DENNO_PF_MIX_GAMMA_CACHE`: mix の norm (`gamma`) をデバイスに常駐させる。
///
/// 14k の層優先 prefill は 48 層 × 7 チャンク × 2 mix = 672 回、mix のたびに
/// 40 KB を `cuMemcpyHtoD` で上げ直していた。同期コピーなので、そのストリームに
/// 積まれた前のカーネルを待つ = 段の待ちを外した木では新しい直列点になる
/// (lab t334a の `g` で h2d 4,750.7 → 4,723.2 MB = -27.5 MB がこの 672 回ぶん)。
/// norm は層の定数なので、1 回上げて使い回せば同じバイト列になる。
pub const MIX_GAMMA_CACHE_ENV: &str = "DENNO_PF_MIX_GAMMA_CACHE";

/// [`MIX_GAMMA_CACHE_ENV`] の既定 (lab t334 で採ったので **on**)。
pub const DEFAULT_MIX_GAMMA_CACHE: bool = true;

/// [`MIX_GAMMA_CACHE_ENV`] の解釈。未設定 / 空は [`DEFAULT_MIX_GAMMA_CACHE`]。
pub fn mix_gamma_cache_from_value(v: Option<&str>) -> bool { denno_telemetry::env_parse::bool_or(v, DEFAULT_MIX_GAMMA_CACHE) }

/// mix の norm を常駐させるか (プロセスで 1 回だけ env を読む)。
pub fn mix_gamma_cache_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        mix_gamma_cache_from_value(std::env::var(MIX_GAMMA_CACHE_ENV).ok().as_deref())
    })
}

/// `DENNO_PF_GDN_WB_DIRECT`: GDN の状態のホスト書き戻しを、呼び出し側の配列へ
/// 直接 D2H する (**既定 off**)。
///
/// 従来は `to_vec` で 1.6 MB の Vec を確保して D2H し、`copy_from_slice` で
/// もう 1 回写していた (36 層 × 7 チャンク × 2 本 = 504 回、台帳の `ssm` の
/// d2h 823.7 MB)。`to_slice` は同じ同期 D2H を 1 回だけ行う。
/// デバイスへ渡るバイト列もホストの配列も同じ。
///
/// lab t334b の `ngw` (これ + 上の 3 本) は 14k cold 27.33 s (同じ run の b1
/// 29.11 に対して -6.1%) だったが、**3,826 cold が 10.45 対 10.22 (+2.3%)** で
/// 1 サンプルしか無いので既定 off のまま残す (`ssm` の cpu は 68 → 23 ms に
/// なっており、効かないのは待ちであって写しではない)。次のタスクで 2 ラウンド
/// 測り直すこと。
pub const GDN_WB_DIRECT_ENV: &str = "DENNO_PF_GDN_WB_DIRECT";

/// [`GDN_WB_DIRECT_ENV`] の既定 (測り直すまで off)。
pub const DEFAULT_GDN_WB_DIRECT: bool = false;

/// [`GDN_WB_DIRECT_ENV`] の解釈 (明示的な真値だけ on)。
pub fn gdn_wb_direct_from_value(v: Option<&str>) -> bool { denno_telemetry::env_parse::bool_or(v, false) }

/// 状態の書き戻しを直接 D2H にするか (プロセスで 1 回だけ env を読む)。
pub fn gdn_wb_direct_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| gdn_wb_direct_from_value(std::env::var(GDN_WB_DIRECT_ENV).ok().as_deref()))
}

/// `DENNO_PF_GDN_WB_LAST`: GDN 状態のホスト書き戻しを**層の最終チャンクだけ**にする
/// (task 379、lab t379a / t379b で採ったので既定 on。`=0` で切り戻す)。
///
/// # なぜ要るか (lab t377c の台帳、既定モデル、14k cold)
///
/// 層優先 prefill は 36 ssm 層 × 7 チャンク = 252 チャンク層で、各チャンク層の終端に
/// `gdn_host_writeback` (conv + ssm の **同期** D2H 2 本、計 1.63 MB) が入る。
/// 14k の `[q4ledger-pf]` は `ssm` の d2h **823.69 MB / 504 回**、`ssm` の
/// exposed 1,052.5 ms (その段の壁 2,610.4 の 40%) で、これが ssm 段でいちばん
/// 大きいホスト側の項目だった。同期 D2H はそのストリームの前のカーネルを待つので、
/// チャンク層ごとにホストが GPU の終わりを待つ直列点にもなっている。
///
/// # なぜ最終チャンクだけでよいか
///
/// prefill のスキャン状態はデバイスが正本 (`gdn_state_begin` は `valid[li]` なら
/// ホストから seed しない) なので、途中チャンクのホスト控えは次チャンクが読まない。
/// ホスト控えを読むのは prefill が終わったあとの decode (`GdnDecodeReq::conv_host`)
/// と CPU 経路だけで、どちらも層の最終チャンクのあと。層の中のチャンクは必ず
/// 昇順に回るので、最終チャンクの書き戻しで prefill 終端のホスト控えは従来と
/// 同じバイト列になる (値は 1 bit も変わらない)。
///
/// 途中チャンクで連鎖に乗れずホスト経路へ落ちる場合 (`DENNO_DEBUG_GDN_DUMP_LAYER`
/// の診断時) は、ホスト控えが古いので**飛ばさない** ([`crate::cuda`] の
/// `pf_gdn_last_chunk_skippable`)。
pub const GDN_WB_LAST_ENV: &str = "DENNO_PF_GDN_WB_LAST";

/// [`GDN_WB_LAST_ENV`] の既定 (lab t379a / t379b で採ったので **on**)。
///
/// lab 実測 (既定モデル、depth8k、PROFILE=1、`[q4ledger-pf]` の ssm 段):
///
/// | 段 | 3,826 cold | 14k cold |
/// | --- | --- | --- |
/// | ssm の壁 (ゲート off -> on) | 616.9/622.6/620.0/622.7 -> 456.1/449.2/454.6 | 2,609.2/2,610.5 -> 2,458.2/2,451.7 |
/// | ssm の d2h | 235.34 MB/144 -> 117.67 MB/72 | 823.69 MB/504 -> 117.67 MB/72 |
/// | ssm の exposed | 183.6/189.7 -> 23.1 | 1,052.9/1,053.0 -> 901.1/894.2 |
/// | wall | 2,451.5/2,462.6 -> 2,446.5/2,439.0 | 6,165.4 -> 6,001.4 |
///
/// 3,826 は ssm 段 **-26.5%** (2 run の 6 サンプル中央値) だが、その分の
/// 待ちは `mix` 段の壁 (137.3 -> 285.0 ms) へ移り、wall は -0.6% (同じ)。3,826 は
/// expert stream の写しが壁なので、ホストの待ちを消しても壁は動かない。
/// 14k は ssm 段 -5.8%、wall は 6,165.4 -> 6,001.4 = **-2.66%** (同じ run の対)。
/// md5 は 3 run の全 COND・全リクエストで SAME、decode 16.6 (0.1 ms 刻みで不変)。
pub const DEFAULT_GDN_WB_LAST: bool = true;

/// [`GDN_WB_LAST_ENV`] の解釈。未設定 / 空は [`DEFAULT_GDN_WB_LAST`]、
/// `0` / `off` などの明示的な偽値で切り戻せる。
pub fn gdn_wb_last_from_value(v: Option<&str>) -> bool { denno_telemetry::env_parse::bool_or(v, DEFAULT_GDN_WB_LAST) }

/// 最終チャンクだけ書き戻すか (プロセスで 1 回だけ env を読む)。
pub fn gdn_wb_last_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| gdn_wb_last_from_value(std::env::var(GDN_WB_LAST_ENV).ok().as_deref()))
}

/// `DENNO_PF_GDN_WB_ASYNC`: 状態の書き戻し (conv 窓 + ssm 状態) を
/// `cuMemcpyDtoHAsync` (pinned) + **null ストリームだけの待ち**にする (task 397)。
///
/// # なぜ要るか
///
/// `DevBuffer::to_slice` は `cuMemcpyDtoH` で、この API は**コンテキスト全体**
/// の完了を待つ (task 369 が full 層の k/v で測ったのと同じ性質)。14k の
/// prefill は層の最終チャンクで 1 回 = 36 回この待ちが入り、`[q4ledger-pf]` の
/// `ssm` 段の exposed 900 ms がここに乗っていた。pinned へ非同期で落としてから
/// null ストリームのイベントだけを待てば、**デバイスから出るバイト列は同じ**で
/// 待ちの範囲だけが狭くなる (mix の別ストリーム / expert の上げストリームを
/// 待たない)。
///
/// 既定 **off** (lab で採否を決める。既定 on は採ったあと)。
pub const GDN_WB_ASYNC_ENV: &str = "DENNO_PF_GDN_WB_ASYNC";

/// [`GDN_WB_ASYNC_ENV`] の既定 (測るまで off)。
pub const DEFAULT_GDN_WB_ASYNC: bool = false;

/// [`GDN_WB_ASYNC_ENV`] の解釈 (明示的な真値だけ on)。
pub fn gdn_wb_async_from_value(v: Option<&str>) -> bool { denno_telemetry::env_parse::bool_or(v, DEFAULT_GDN_WB_ASYNC) }

/// 状態の書き戻しを非同期 D2H で行うか (プロセスで 1 回だけ env を読む)。
pub fn gdn_wb_async_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| gdn_wb_async_from_value(std::env::var(GDN_WB_ASYNC_ENV).ok().as_deref()))
}

/// `DENNO_PF_STREAM_FIRST_G=<n>`: 層の**先頭グループ**の expert 数を n 本に絞る
/// (task 324、既定 0 = 絞らない。`DENNO_PF_UP_GPUWAIT=1` のときだけ効く)。
///
/// 先頭グループの転送は、層の入口で GPU が遊ぶ時間そのもの (lab t324b:
/// `experts` の exposed 849 ms のうち約 290 ms が 48 層ぶんの段差)。
pub const STREAM_FIRST_G_ENV: &str = "DENNO_PF_STREAM_FIRST_G";

/// [`STREAM_FIRST_G_ENV`] の解釈 (純関数)。読めない値・0 は「絞らない」。
pub fn stream_first_group_from_value(v: Option<&str>) -> usize {
    match v.map(str::trim) {
        Some(s) if !s.is_empty() => s.parse::<usize>().map(|n| n.min(256)).unwrap_or(0),
        _ => 0,
    }
}

/// 先頭グループの expert 数 (0 = 絞らない)。
pub fn stream_first_group() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        stream_first_group_from_value(std::env::var(STREAM_FIRST_G_ENV).ok().as_deref())
    })
}

/// [`STREAM_WC_ENV`] の既定値 (true = write-combined のバウンス)。
///
/// lab t165b: グループ 64 で 14k cold が 100.01 s (wc=0) → 95.06 s (wc=1)、
/// probe 27.3 → 53.5 GB/s。t165c でも 95.31 s で再現。
pub const DEFAULT_STREAM_WC: bool = true;

/// `DENNO_PF_PIN_GROW`: pinned バウンスを「必要量ちょうど」ではなく余裕を足して
/// 確保する (task 296、既定 off)。
///
/// 従来は 1 グループに必要なバイト数 `need` ちょうどで `cuMemHostAlloc` する。
/// グループの必要量は expert の本数で数 MB 刻みに変わるので、前より 1 バイトでも
/// 大きいグループが来ると **そのスロットの pinned を確保し直す**
/// (`cuMemHostFree` + `cuMemHostAlloc`)。3,826 cold prefill の MoE 段には
/// 写しでも DMA でも説明できない ~0.7 s が残っており、その候補がこれ
/// (`DENNO_PF_LM_DBG=1` の `pin=` と `x回数` で読む)。
///
/// `=1` で [`PF_PIN_GROW_ENV`] の余裕つき確保、未設定 / `0` で従来どおり。
pub const PIN_GROW_ENV: &str = "DENNO_PF_PIN_GROW";

/// 余裕の付け方 (純関数)。`need` に +25% (最低 16 MiB) を足し、8 MiB へ切り上げる。
/// 上限はステージング 1 枚 (`slot_cap`) で、それを超えるなら `need` のまま。
pub fn pin_grow_target(need: usize, slot_cap: usize) -> usize {
    if need == 0 {
        return 0;
    }
    const Q: usize = 8 << 20;
    let head = (need / 4).max(16 << 20);
    let want = need.saturating_add(head);
    let want = want.div_ceil(Q).saturating_mul(Q);
    if slot_cap > need {
        want.min(slot_cap)
    } else {
        need
    }
}

/// [`PIN_GROW_ENV`] の解釈 (明示的な真値だけ on)。
///
/// lab t296a / t296c: 余裕なし (従来) は 3,826 cold で 3.37 / 3.41 s、余裕ありは
/// 3.18 / 3.24 s (-5.6% / -5.1%)。pinned の確保し直しが 31 回・255 ms あった
/// (`[pf-lm-dbg] stream` の `pin=`)。task 296 の目標 (-8%) には届かなかったので
/// いったん既定 off にした (採否は REPORT_P296.md)。task 300 で既定 on へ。
///
/// [`PIN_GROW_ENV`] の解釈。未設定は [`DEFAULT_PIN_GROW`]。
pub fn pin_grow_from_value(v: Option<&str>) -> bool {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some(s) if matches!(s, "1" | "on" | "true" | "yes") => true,
        Some(s) if matches!(s, "0" | "off" | "false" | "no") => false,
        _ => DEFAULT_PIN_GROW,
    }
}

/// [`PIN_GROW_ENV`] の既定値。
///
/// task 300: **true**。task 296 の lab t296c は同じ木で 3,826 cold prefill を
/// 3.415 → 3.235 s (-5.3%、14k と decode は無傷、md5 全 SAME) にしたが、
/// task 296 の目標 -8% に届かないので既定 off のまま残されていた。task 300 の
/// 目標は -6% なので、そのまま採る (t300 の lab で測り直す)。
pub const DEFAULT_PIN_GROW: bool = true;

/// pinned バウンスを余裕つきで確保するか (既定 off)。
pub fn pin_grow() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| pin_grow_from_value(std::env::var(PIN_GROW_ENV).ok().as_deref()))
}

/// `DENNO_PF_STREAM_SPLIT`: ステージングの写しと H2D を何分割して重ねるか (task 239)。
///
/// 従来 (1) は「グループ全体を pinned へ写す → 非同期 H2D を 1 回積む → 完了を待つ」
/// なので、**写しと DMA が直列**になる。lab t239a の c8869 cold では
/// up_MB=35,799 に対して copy_s=1.39、probe_GBs=54.6 (DMA 0.66 s) で、
/// この 2.05 s が prefill 6.02 s の 34% を占めていた。
///
/// n 分割すると DMA(i) が写し(i+1) と重なる (DMA は非ブロッキングストリーム上)。
/// 端数は最後の 1 枚へ寄せるので、デバイスへ渡るバイト列は 1 分割と同一 (数値不変)。
pub const STREAM_SPLIT_ENV: &str = "DENNO_PF_STREAM_SPLIT";

/// [`STREAM_SPLIT_ENV`] の既定値 (1 = 従来の 1 回写し + 1 回 DMA)。
pub const DEFAULT_STREAM_SPLIT: usize = 1;

/// [`STREAM_SPLIT_ENV`] の解釈 (純関数)。0・解析不能は既定へ、上限 16。
pub fn stream_split_from_value(v: Option<&str>) -> usize {
    let Some(s) = v.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_STREAM_SPLIT;
    };
    match s.parse::<usize>() {
        Ok(n) if n > 0 => n.clamp(1, 16),
        _ => DEFAULT_STREAM_SPLIT,
    }
}

/// 写し / H2D の分割数 (プロセスで 1 回だけ env を読む)。
pub fn stream_split() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| stream_split_from_value(std::env::var(STREAM_SPLIT_ENV).ok().as_deref()))
}

/// 1 回の起動で受ける行数 (`kernels_exp_iq_pf.cu` の `PF_MR`)。
pub const ROWS_PER_LAUNCH: usize = 16;

/// 1 warp が受ける出力行数 (`PF_OUTS`)。256 要素ブロックの型だけ 2 行。
pub const OUT_PER_WARP: usize = 2;

/// 1 block の warp 数 (`PF_WARPS`)。
pub const WARPS: usize = 4;

/// このスロットの 1 block あたりの出力行数。
///
/// 256 要素ブロックの型 (IQ のスロット 0..=3、K の Q4_K / Q5_K / Q6_K) は
/// 1 warp = 2 行で 8 行 / block、32 要素ブロックの型 (IQ4_NL / Q2_0 と
/// K の Q5_1 / Q8_0) は 1 行で 4 行 / block (重み 32/64 要素をレジスタに
/// 持つので 2 行ぶんは入らない)。
pub fn tile_of(slot: usize) -> usize {
    if slot <= 3 || (K_SLOT0..K_SLOT0 + 3).contains(&slot) {
        WARPS * OUT_PER_WARP
    } else {
        WARPS
    }
}

/// IQ 系 (`kernels_exp_iq_pf.cu`) のスロット数。
pub const IQ_SLOTS: usize = 6;

/// K 系 (`kernels_exp_k_pf.cu`) のスロット数
/// (Q4_K / Q5_K / Q6_K / Q5_1 / Q8_0、task 309)。
pub const K_SLOTS: usize = 5;

/// K 系の最初のスロット。これ以上は `kernels_exp_k_pf.ptx` のカーネル。
pub const K_SLOT0: usize = IQ_SLOTS;

/// カーネルのスロット数 (IQ 6 + K 5)。
pub const SLOTS: usize = IQ_SLOTS + K_SLOTS;

/// K 系のスロットか (PTX のモジュールが違う)。
pub fn is_k_slot(slot: usize) -> bool {
    slot >= K_SLOT0
}

/// 既定で有効か (タスクの採否で決める)。
///
/// **true** (lab t151c で採用): `DENNO_EXPERT_IQ_GPU_PF` 未設定でも
/// `DENNO_EXPERT_IQ_GPU=1` なら prefill の選択 expert を GPU で回す。
/// `DENNO_EXPERT_IQ_GPU_PF=0` で従来の CPU 経路へ戻せる。
pub const DEFAULT_ON: bool = true;

/// `DENNO_EXPERT_IQ_GPU_PF` の解釈 (純関数)。`0` / `off` / `false` だけが偽で、
/// 未設定は [`DEFAULT_ON`]。**`iq_on` が false なら常に false**。
pub fn pf_from_value(iq_on: bool, v: Option<&str>) -> bool {
    if !iq_on {
        return false;
    }
    match v.map(str::trim) {
        Some(s) => match s.to_ascii_lowercase().as_str() {
            "1" | "on" | "true" | "yes" => true,
            "0" | "off" | "false" | "no" => false,
            _ => DEFAULT_ON,
        },
        None => DEFAULT_ON,
    }
}

/// ゲートが有効か (プロセスで 1 回だけ env を読む)。
pub fn pf_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        pf_from_value(
            crate::model::exp_iq::iq_gpu_enabled(),
            std::env::var(EXPERT_IQ_PF_ENV).ok().as_deref(),
        )
    })
}

/// `DENNO_PF_EXP_K=1`: prefill の選択 expert を **K 系の型**
/// (Q4_K / Q5_K / Q6_K / Q5_1 / Q8_0) でも GPU の m 行カーネル
/// (`kernels_exp_k_pf.cu`) で回す (task 309)。
///
/// **`DENNO_EXPERT_IQ_GPU=1` が前提** (VRAM 常駐の LRU とストリーミングを使うため。
/// [`pf_enabled`] が同じ条件で立つ)。既定は lab の採否で決める。
pub const K_ENV: &str = "DENNO_PF_EXP_K";

/// 既定値 (**on**。lab t309b で採用)。
///
/// t309b (UD-Q4_K_XL、depth8k、PROFILE=1) の採否の数字は REPORT_P309.md。
/// `DENNO_PF_EXP_K=0` で従来の CPU 経路へ戻せる。
pub const DEFAULT_K_ON: bool = true;

/// [`K_ENV`] の解釈 (純関数)。`iq_on` が false なら常に false。
/// 明示的な偽値 (`0` / `off` / `false`) だけが偽で、未設定は [`DEFAULT_K_ON`]。
pub fn k_from_value(iq_on: bool, v: Option<&str>) -> bool {
    if !iq_on {
        return false;
    }
    match v.map(str::trim) {
        Some(s) => match s.to_ascii_lowercase().as_str() {
            "1" | "on" | "true" | "yes" => true,
            "0" | "off" | "false" | "no" => false,
            _ => DEFAULT_K_ON,
        },
        None => DEFAULT_K_ON,
    }
}

/// K 系のゲートが有効か (プロセスで 1 回だけ env を読む)。
pub fn k_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        k_from_value(
            crate::model::exp_iq::iq_gpu_enabled(),
            std::env::var(K_ENV).ok().as_deref(),
        )
    })
}

/// `DENNO_PF_EXP_K_MIN_ROWS`: 1 expert を GPU に回すのに要る最小の行数 (既定 8)。
///
/// これ未満の expert は **CPU のまま**回す (重み 1 本 3 MB の転送が計算より
/// 高い。1 チャンクの expert 平均は実形で 20 行前後)。`0` で床を外す。
pub const K_MIN_ROWS_ENV: &str = "DENNO_PF_EXP_K_MIN_ROWS";

/// [`K_MIN_ROWS_ENV`] の既定値。
pub const DEFAULT_K_MIN_ROWS: usize = 8;

/// [`K_MIN_ROWS_ENV`] の解釈 (純関数)。
pub fn k_min_rows_from_value(v: Option<&str>) -> usize {
    match v.map(str::trim) {
        Some(s) if !s.is_empty() => s.parse().unwrap_or(DEFAULT_K_MIN_ROWS),
        _ => DEFAULT_K_MIN_ROWS,
    }
}

/// 1 expert を GPU に回す最小行数 (プロセスで 1 回だけ env を読む)。
pub fn k_min_rows() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| k_min_rows_from_value(std::env::var(K_MIN_ROWS_ENV).ok().as_deref()))
}

/// task 419: `DENNO_PF_EXP_IQ_MIN_ROWS` — **IQ 系**の expert にも行数の床を置く。
///
/// [`K_MIN_ROWS_ENV`] は K 系 (`UD-Q4_K_XL`) にしか効かない
/// (`!iq_expert_mode(lw)` の条件)。既定モデルの expert は
/// IQ3_XXS / IQ2_S / IQ4_NL / IQ4_XS / type 42 の混在 = **IQ 系**なので、
/// 行が 1-2 本しかない expert でも重み 2 MB を丸ごと GPU へ上げている
/// (lab t419a の `[exp-pf-stream]`: 14k で 13,616 本 27.9 GB、
/// 3,826 で 10,938 本 22.4 GB。1 本あたり 2.05 MB)。
/// 上げた重みで計算する行数が床未満なら、CPU の flat 経路
/// (`moe_experts_flat`) のほうが安い。
///
/// 既定 **0** (床なし = 従来どおり全部上げる)。
///
/// # 結果: **採らなかった** (lab t419c、`ADOPT: no`)
///
/// 既定モデル (UD-IQ3_XXS、depth8k、PROFILE=1、全 COND `DENNO_START_DROP_CACHE=1`):
/// 床 16 で 3,826 が 8.32 -> 12.43 s / 14k が 7.05 -> 13.38 s と **大幅に悪化**した
/// (CPU の flat 経路に回した expert の数だけ損をする。1 本 2 MB の読みより
/// そちらのほうが高い)。床 32 / 64 は 8.32 / 7.02 s で baseline と同じ
/// (分割が立っても差が出ない = CPU に回す量が変わるだけで得が無い)。
/// 掃引は 3 ラウンド目を使い切ったので、この枝は閉じる。
pub const IQ_MIN_ROWS_ENV: &str = "DENNO_PF_EXP_IQ_MIN_ROWS";

/// [`IQ_MIN_ROWS_ENV`] の既定値 (床なし)。
pub const DEFAULT_IQ_MIN_ROWS: usize = 0;

/// [`IQ_MIN_ROWS_ENV`] の解釈 (純関数)。
pub fn iq_min_rows_from_value(v: Option<&str>) -> usize {
    match v.map(str::trim) {
        Some(s) if !s.is_empty() => s.parse().unwrap_or(DEFAULT_IQ_MIN_ROWS),
        _ => DEFAULT_IQ_MIN_ROWS,
    }
}

/// IQ 系の行数の床 (プロセスで 1 回だけ env を読む)。
pub fn iq_min_rows() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| iq_min_rows_from_value(std::env::var(IQ_MIN_ROWS_ENV).ok().as_deref()))
}

/// この expert の行数を GPU に回すか (純関数。`min_rows = 0` は全部 GPU)。
pub fn k_expert_pays(rows: usize, min_rows: usize) -> bool {
    rows > 0 && rows >= min_rows
}

fn env_usize(key: &str, dflt: usize) -> usize {
    match std::env::var(key).ok() {
        Some(s) if !s.trim().is_empty() => s.trim().parse().unwrap_or(dflt),
        _ => dflt,
    }
}

/// 1 層を GPU で回すのに要るヒット本数。
pub fn min_hits_per_layer() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_usize(EXPERT_IQ_PF_MIN_HITS_ENV, DEFAULT_MIN_HITS))
}

/// 1 チャンクで上げ直す上限 (MiB)。
pub fn upload_mb() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_usize(EXPERT_IQ_PF_UPLOAD_MB_ENV, DEFAULT_UPLOAD_MB))
}

/// 上げ直すミスの最小行数。
pub fn upload_min_rows() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_usize(EXPERT_IQ_PF_UPLOAD_ROWS_ENV, DEFAULT_UPLOAD_ROWS))
}

/// `DENNO_PF_STREAM` の解釈 (純関数)。**`0` / `off` / `false` だけが偽**。
///
/// `pf_enabled()` (IQ ゲート + prefill ゲート) が偽なら常に偽。
pub fn stream_from_value(pf_on: bool, v: Option<&str>) -> bool {
    if !pf_on {
        return false;
    }
    match v.map(str::trim) {
        Some(s) => match s.to_ascii_lowercase().as_str() {
            "1" | "on" | "true" | "yes" => true,
            "0" | "off" | "false" | "no" => false,
            _ => DEFAULT_STREAM_ON,
        },
        None => DEFAULT_STREAM_ON,
    }
}

/// ミス expert のストリーミングが有効か (プロセスで 1 回だけ env を読む)。
pub fn stream_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| stream_from_value(pf_enabled(), std::env::var(STREAM_ENV).ok().as_deref()))
}

/// ステージング領域の合計 (バイト)。
pub fn stream_bytes() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_usize(STREAM_MB_ENV, DEFAULT_STREAM_MB).saturating_mul(1 << 20))
}

/// ストリーミングを始める最小トークン数。
pub fn stream_min_tok() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_usize(STREAM_MIN_TOK_ENV, DEFAULT_STREAM_MIN_TOK))
}

/// 1 回に上げる expert 数。
pub fn stream_group() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_usize(STREAM_GROUP_ENV, DEFAULT_STREAM_GROUP).clamp(1, 256))
}

/// task 3612: `DENNO_PF_STAGE_WAIT` の解釈 (純関数)。
/// **`0` / `off` / `false` / `no` だけが偽**、未設定は [`DEFAULT_STAGE_WAIT`]。
pub fn stage_wait_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        None | Some("") => DEFAULT_STAGE_WAIT,
        Some(s) => !matches!(s.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"),
    }
}

/// task 3612: ステージングの確保をやり直すか (プロセスで 1 回だけ env を読む)。
pub fn stage_wait_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| stage_wait_from_value(std::env::var(STAGE_WAIT_ENV).ok().as_deref()))
}

/// task 3612: `DENNO_PF_STAGE_WAIT_MS` の解釈 (純関数)。0..=10000 に丸める。
pub fn stage_wait_ms_from_value(v: Option<&str>) -> usize {
    match v.map(str::trim).filter(|s| !s.is_empty()) {
        None => DEFAULT_STAGE_WAIT_MS,
        Some(s) => match s.parse::<usize>() {
            Ok(n) => n.min(10_000),
            Err(_) => DEFAULT_STAGE_WAIT_MS,
        },
    }
}

/// task 3612: 再試行の期限 (ミリ秒)。
pub fn stage_wait_ms() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| stage_wait_ms_from_value(std::env::var(STAGE_WAIT_MS_ENV).ok().as_deref()))
}

/// 上げの経路 (0 = pageable 同期 / 1 = pinned + 非同期)。
pub fn stream_pin() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_usize(STREAM_PIN_ENV, DEFAULT_STREAM_PIN).min(1))
}

/// `DENNO_PF_STREAM_UT` の解釈 (純関数)。**`0` / `off` / `false` だけが偽**。
///
/// ストリーミング自体が無効なら常に偽。
pub fn stream_ut_from_value(pf_on: bool, v: Option<&str>) -> bool {
    if !pf_on {
        return false;
    }
    match v.map(str::trim) {
        Some(s) => match s.to_ascii_lowercase().as_str() {
            "1" | "on" | "true" | "yes" => true,
            "0" | "off" | "false" | "no" => false,
            _ => DEFAULT_STREAM_UT,
        },
        None => DEFAULT_STREAM_UT,
    }
}

/// 上げ専用スレッドを使うか (プロセスで 1 回だけ env を読む)。
pub fn stream_ut() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        stream_ut_from_value(
            stream_enabled(),
            std::env::var(STREAM_UT_ENV).ok().as_deref(),
        )
    })
}

/// task 333: ストリーミングが門で落ちたとき、写しを計算スレッドへ落として
/// **1 回だけ**やり直すか。
///
/// task 328 は 3 ラウンドとも層優先 dev MoE が `理由: stream` で落ちたが、
/// どの門かは分からなかった。上げスレッド / 表の不整合で落ちたときに限り、
/// 同じカーネル・同じ順序のまま転送の担い手だけを替えて再試行する。
/// 既定 on (落ちた経路でしか走らないので、正常時の数値は変わらない)。
pub const STREAM_RETRY_ENV: &str = "DENNO_PF_STREAM_RETRY";

/// [`STREAM_RETRY_ENV`] の既定値。
pub const DEFAULT_STREAM_RETRY: bool = true;

/// [`STREAM_RETRY_ENV`] の解釈 (純関数)。`0` / `off` / `false` / `no` だけが偽。
pub fn stream_retry_from_value(v: Option<&str>) -> bool { denno_telemetry::env_parse::bool_or(v, DEFAULT_STREAM_RETRY) }

/// 落ちた門の理由が、写しを計算スレッドへ落とす再試行で直りうるか (純関数)。
///
/// `no_upload` = 上げスレッドが居ない、`ptr_table` = 依頼したグループの
/// デバイスポインタ表が合わない (直列経路はポインタ表を自分で組む)。
/// `stage` (ステージングの確保) や `no_miss` (全 expert が常駐) は
/// 転送の担い手を替えても直らないので再試行しない。
pub fn stream_retry_pays(why: &str) -> bool {
    matches!(why, "no_upload" | "ptr_table")
}

/// 再試行するか (プロセスで 1 回だけ env を読む)。
pub fn stream_retry() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        stream_retry_from_value(std::env::var(STREAM_RETRY_ENV).ok().as_deref())
    })
}

/// `DENNO_PF_STREAM_WC` の解釈 (純関数)。**明示的な真値だけ on**。
///
/// ストリーミング自体が無効なら常に偽。
pub fn stream_wc_from_value(pf_on: bool, v: Option<&str>) -> bool {
    if !pf_on {
        return false;
    }
    match v.map(str::trim) {
        Some(s) => match s.to_ascii_lowercase().as_str() {
            "1" | "on" | "true" | "yes" => true,
            "0" | "off" | "false" | "no" => false,
            _ => DEFAULT_STREAM_WC,
        },
        None => DEFAULT_STREAM_WC,
    }
}

/// バウンスを write-combined にするか (既定 false)。
pub fn stream_wc() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        stream_wc_from_value(
            stream_enabled(),
            std::env::var(STREAM_WC_ENV).ok().as_deref(),
        )
    })
}

/// task 309: 層の expert 型が K 系のときの既定も込めた解釈 (純関数)。
///
/// 明示値 (`DENNO_PF_STREAM_WC`) はそのまま。**未設定のときだけ**型で変える:
/// IQ 系は従来どおり write-combined (lab t165b: probe 53.5 GB/s)、
/// K 系は通常の pinned (lab t309b: UD-Q4_K_XL の 3,826 cold が 17.0 s 対
/// write-combined の 29.6 s。WC だとホスト側の写しが 4.3 GB/s で頭打ち)。
pub fn stream_wc_for_from(v: Option<&str>, pf_on: bool, is_k: bool) -> bool {
    if !pf_on {
        return false;
    }
    match v.map(str::trim) {
        Some(s) => match s.to_ascii_lowercase().as_str() {
            "1" | "on" | "true" | "yes" => true,
            "0" | "off" | "false" | "no" => false,
            _ => !is_k,
        },
        None => !is_k,
    }
}

/// このモードの write-combined 既定 (プロセスで 1 回だけ env を読む)。
pub fn stream_wc_for(is_k: bool) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static ON_K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let init = || {
        stream_wc_for_from(
            std::env::var(STREAM_WC_ENV).ok().as_deref(),
            stream_enabled(),
            is_k,
        )
    };
    if is_k {
        *ON_K.get_or_init(init)
    } else {
        *ON.get_or_init(init)
    }
}

// ---------------------------------------------------------------------------
// task 4446: exp-pf-stream のホスト写しを並列ブロックへ割る (DENNO_PF_EXP_COPYMT)
// ---------------------------------------------------------------------------
//
// `[exp-pf-stream] copy_s` は既定モデル (UD-IQ3_XXS) の c2000 で 0.86-0.93 s
// (20.3 GB = 22-24 GB/s)。内訳は「page cache (mmap) を読む + pinned バウンスへ
// 書く」の 2 往復で、DDR の床 (63 GB/s) から見ると 3 割ほど余裕がある。
// ここでは写しを 1 MiB のブロックに割り、**ファイル位置を持つ区間は `read(2)`
// でページキャッシュから直接バウンスへ写す** (mmap のページフォルトを挟まない)。
// ブロックに割ることで、1 グループの `parts` が数本しかない層でも rayon の
// 仕事が増え、`DENNO_PF_EXP_COPYMT_THREADS` で写し専用プールの本数も振れる。
//
// 値は 1 バイトも変わらない (memcpy と `read(2)` は同じバイト列を書く)。
// 既定 off。

/// `DENNO_PF_EXP_COPYMT`: `exp-pf-stream` のホスト写しをブロック並列 +
/// `read(2)` で流すゲート (task 4446、既定 off)。
pub const EXP_COPYMT_ENV: &str = "DENNO_PF_EXP_COPYMT";

/// [`EXP_COPYMT_ENV`] の既定値 (off)。lab で採るまで production の写しは
/// 1 バイトも変わらない。
pub const DEFAULT_EXP_COPYMT: bool = false;

/// ゲートの解釈 (明示的な真値だけ on)。
pub fn exp_copymt_from_value(v: Option<&str>) -> bool {
    denno_telemetry::env_parse::bool_or(v, DEFAULT_EXP_COPYMT)
}

/// ゲートが on か (プロセスで 1 回だけ env を読む)。
pub fn exp_copymt_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| exp_copymt_from_value(std::env::var(EXP_COPYMT_ENV).ok().as_deref()))
}

// ---------------------------------------------------------------------------
// task 5096: 非 pread の上げ依頼を複数の上げスレッドへ振る (DENNO_PF_EXP_COPY_OPT2)
// ---------------------------------------------------------------------------
//
// 監査 (P5041 t5041c、14k c8000_cold) で、prefill の残る露出の最大は
// **experts の写し待ち 1,539.3 ms** (`up_MB=20,026` / `copy_s=1.85 s` /
// `ready_s=1.81 s`、GPU busy 780.6 ms) だった。`PfUp::submit` は
// **pread を使わない依頼 (= 既定モデルの page cache / mmap の写し) を全部
// ワーカー 0 に送る**ので、グループ g の写しが終わるまで g+1 の写しは始まらない。
// ここでは非 pread の依頼もグループ番号の剰余でワーカーへ振り、
// 写し(g) と 写し(g+1) を重ねられるようにする。
//
// 同時に、**分割 DMA の輪の合計バイトをワーカー数で割る**
// ([`up_ring_budget_for`])。輪はスレッドローカルなので、3 本に増やすと
// 生きているバウンスが 3 倍になり、task 637 が確かめた「同時 48-64 MiB なら
// DMA が直前の書き込みを L3 から読む」の前提が壊れる。1 本のときは
// [`UP_RING_BUDGET`] のままで、既定 (ゲート off) の経路は 1 バイトも変わらない。

/// `DENNO_PF_EXP_COPY_OPT2`: 非 pread の上げ依頼をワーカー 0 以外へも振り、
/// 分割 DMA の輪をワーカー数で割るゲート (task 5096、既定 off)。
///
/// `0` で切り戻す (従来どおり非 pread はワーカー 0 だけ、輪は 1 本ぶんの予算)。
pub const EXP_COPY_OPT2_ENV: &str = "DENNO_PF_EXP_COPY_OPT2";

/// [`EXP_COPY_OPT2_ENV`] の既定値 (off)。lab の ABBA で採るまで production の
/// 経路は不変 (非 pread はワーカー 0 だけ)。
pub const DEFAULT_EXP_COPY_OPT2: bool = false;

/// ゲートの解釈 (明示的な真値だけ on)。
pub fn exp_copy_opt2_from_value(v: Option<&str>) -> bool {
    denno_telemetry::env_parse::bool_or(v, DEFAULT_EXP_COPY_OPT2)
}

/// ゲートが on か (プロセスで 1 回だけ env を読む)。
pub fn exp_copy_opt2_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| exp_copy_opt2_from_value(std::env::var(EXP_COPY_OPT2_ENV).ok().as_deref()))
}

/// 分割 DMA の輪に使ってよい合計バイト (同時に生きるバウンスの上限)。
///
/// 既定 ([`UP_RING_BUDGET`] = 64 MiB) を、同時に写すワーカー数で割る。
/// 輪はワーカーのスレッドローカルなので、割らないとワーカーを増やしたぶんだけ
/// L3 (96 MB) を食い、task 481/637 の利得 (DMA が直前の書き込みを L3 から読む)
/// が消える。
pub fn up_ring_budget_for(workers: usize) -> usize {
    UP_RING_BUDGET / workers.max(1)
}

/// [`ring_chunk`] の予算指定版 (純関数)。`depth * chunk <= budget` に縮める。
pub fn ring_chunk_in(depth: usize, chunk: usize, budget: usize) -> usize {
    let d = depth.clamp(1, MAX_UP_RING);
    chunk.min((budget / d).max(1))
}

/// 非 pread の依頼をワーカー 0 以外へ回した回数 (発火の証拠)。
static UP_MULTIW: AtomicU64 = AtomicU64::new(0);

/// 1 回積む (ゲート on で非 pread の依頼がワーカー 0 以外へ行ったとき)。
pub fn note_up_multiw() {
    UP_MULTIW.fetch_add(1, Ordering::Relaxed);
}

/// 積んだ回数 (リクエスト境界で 0 に戻す)。
pub fn up_multiw_calls() -> u64 {
    UP_MULTIW.load(Ordering::Relaxed)
}

/// `DENNO_PF_EXP_COPYMT_THREADS`: 写し専用 rayon プールの本数 (既定 0 =
/// 共有プール)。スレッド数の天井を lab で読むためのゲート (1..=32)。
pub const EXP_COPYMT_THREADS_ENV: &str = "DENNO_PF_EXP_COPYMT_THREADS";
// ---------------------------------------------------------------------------
// task 4451: prefill の expert 非 GEMM 糊を減らす (DENNO_PF_EXP_GLUE_OPT)
// ---------------------------------------------------------------------------
//
// `nsys` の台帳 (t4362a、14k + 3.8k + decode の合計) で、非 GEMM の糊は
//
//   dno_exp_tc8q3_quant   1,376 発 / 72.2 ms (平均 52 us)
//   dno_router_softmax_topk 435 発 / 21.4 ms
//   dno_exp_pf_silu_mul     288 発 /  0.3 ms
//   dno_pf3_gather          180 発 /  0.6 ms
//
// だった。quant が最大で、`[exp-pf-stream] rows` を ntok と比べると
// **同じトークンの行を expert の数だけ量子化している** (14k で
// rows=6,728,640 対 ntok x 48 層 = 673,344 行 = 約 10 倍)。ここでは
// 量子化をトークン単位の 1 回にし、gu 側が `rows` (行 → トークン番号) で
// 引く版 (`dno_exp_tc8q3_gu_*_tok`) を使う。量子化の集合と丸めは 1 行 1 回で
// 同じなので**値はビット一致**する。
//
// 既定 off (lab の A/B 待ち)。PTX に BYTOK 版が無い回は従来経路のまま。

/// `DENNO_PF_EXP_GLUE_OPT`: prefill の expert 糊 (gather + 量子化) を
/// トークン単位へ畳むゲート (task 4451、既定 off)。
pub const EXP_GLUE_OPT_ENV: &str = "DENNO_PF_EXP_GLUE_OPT";

/// [`EXP_GLUE_OPT_ENV`] の既定値 (off)。lab で採るまで production の経路は不変。
pub const DEFAULT_EXP_GLUE_OPT: bool = false;

/// ゲートの解釈 (明示的な真値だけ on)。
pub fn exp_glue_opt_from_value(v: Option<&str>) -> bool {
    denno_telemetry::env_parse::bool_or(v, DEFAULT_EXP_GLUE_OPT)
}

/// ゲートが on か (プロセスで 1 回だけ env を読む)。
pub fn exp_glue_opt_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| exp_glue_opt_from_value(std::env::var(EXP_GLUE_OPT_ENV).ok().as_deref()))
}

/// トークン単位の量子化を撃った回数 (発火の証拠。既定 off では 0 のまま)。
static GLUE_QUANT_PRE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// トークン単位の量子化を 1 回積んだことを数える。
pub fn note_glue_quant_pre() {
    GLUE_QUANT_PRE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// 撃った回数 (テスト・台帳用)。
pub fn glue_quant_pre_calls() -> u64 {
    GLUE_QUANT_PRE.load(std::sync::atomic::Ordering::Relaxed)
}


// ---------------------------------------------------------------------------
// task 4831: prefill expert の非 GEMM 準備 (gather + Q8_1 量子化) を 1 パスへ
// (DENNO_PF_EXPMOE_PREP_OPT)
// ---------------------------------------------------------------------------
//
// task 4745 / 4806 の後で expert の**周辺** (GEMM でない糊) を監査した。
// `[exp-pf-kprof]` の台帳 (t4362a の nsys) で、experts 段のうち GEMM でない
// ものは quant (dno_exp_tc8q3_quant) が最大で、しかも**同じトークンの行を
// expert の数だけ量子化し直している** (14k で rows=6,728,640 対
// ntok x 48 層 = 673,344 行 = 約 10 倍)。
//
// ここでは gather と量子化を 1 パスに畳む:
//   - 層の活性 `x` (ntok x n_in の f32) を**トークン単位で 1 回だけ** int8 +
//     f32 スケールへ落とす (`xq` / `xs` は ntok 行で足りる)。
//   - gu は行表 `rows` (行 -> トークン番号) で `xq` を引く BYTOK 版を使う。
// gather した行の f32 は HBM を 1 往復しない (読むのは量子化の 1 回だけ)。
//
// 量子化の集合 (32 要素ブロック) と丸めは 1 行 1 回で同じなので、行単位に
// 量子化した値と**ビット一致**する (CPU テストで固定)。
//
// 実装は task 4451 の BYTOK 版 gu と機構を共有する。違いは
//   - 既定はこのゲート (`DENNO_PF_EXPMOE_PREP_OPT`) で、`DENNO_PF_EXP_GLUE_OPT`
//     は 4451 の単独 A/B 用に残す (どちらかが on なら同じ経路)。
//   - 発火の証拠を別カウンタ (`[pf-expmoe-prep]`) で出す。
// 既定 **on** (lab t4831c で採択。14k の experts 段 gpu busy -41.0 ms)。
// 追加 VRAM は 0 (xq/xs の置き場は ntok 行へ**縮む**)。

/// `DENNO_PF_EXPMOE_PREP_OPT`: prefill expert の非 GEMM 準備 (gather +
/// Q8_1 量子化) をトークン単位の 1 パスへ畳むゲート (task 4831、既定 off)。
pub const EXPMOE_PREP_OPT_ENV: &str = "DENNO_PF_EXPMOE_PREP_OPT";

/// [`EXPMOE_PREP_OPT_ENV`] の既定値 (**on**)。
///
/// lab t4831c (depth8kaux、nsys ではない通常の A/B、load 4.6-8.6) で採択:
/// 14k cold の experts 段 gpu busy 791.6 -> 750.6 ms (-5.2%)、total gpu_busy
/// 2,037.4 -> 1,998.1 ms (-1.9%)、3,826 は experts busy 342.9/344.1 ->
/// 329.9/325.7 ms (-3.8%/-5.3%)、launches 5,108 -> 4,496。md5 は 14k で一致
/// (37078bf1)、errors 0、VRAM 21,237 -> 21,425 MiB (+188 MiB = 予算内の揺れ)。
/// `DENNO_PF_EXPMOE_PREP_OPT=0` で切り戻せる。
pub const DEFAULT_EXPMOE_PREP_OPT: bool = true;

/// ゲートの解釈 (明示的な真値だけ on)。
pub fn expmoe_prep_opt_from_value(v: Option<&str>) -> bool {
    denno_telemetry::env_parse::bool_or(v, DEFAULT_EXPMOE_PREP_OPT)
}

/// ゲートが on か (プロセスで 1 回だけ env を読む)。
pub fn expmoe_prep_opt_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        expmoe_prep_opt_from_value(std::env::var(EXPMOE_PREP_OPT_ENV).ok().as_deref())
    })
}

/// 融合した準備を撃った回数 (発火の証拠。既定 off では 0 のまま)。
static EXPMOE_PREP_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// 融合した準備 (トークン単位の量子化) を 1 回積んだことを数える。
pub fn note_expmoe_prep() {
    EXPMOE_PREP_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// 撃った回数 (テスト・台帳用)。
pub fn expmoe_prep_calls() -> u64 {
    EXPMOE_PREP_CALLS.load(std::sync::atomic::Ordering::Relaxed)
}


/// [`EXP_COPYMT_THREADS_ENV`] の既定値 (0 = 共有プールを使う)。
pub const DEFAULT_EXP_COPYMT_THREADS: usize = 0;

/// 本数の解釈 (純関数)。0..=32 に丸める。
pub fn exp_copymt_threads_from_value(v: Option<&str>) -> usize {
    match v.map(str::trim).filter(|s| !s.is_empty()) {
        None => DEFAULT_EXP_COPYMT_THREADS,
        Some(s) => match s.parse::<usize>() {
            Ok(n) => n.min(32),
            Err(_) => DEFAULT_EXP_COPYMT_THREADS,
        },
    }
}

/// 写し専用プールの本数 (プロセスで 1 回だけ env を読む)。
pub fn exp_copymt_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        exp_copymt_threads_from_value(std::env::var(EXP_COPYMT_THREADS_ENV).ok().as_deref())
    })
}

/// 1 タスクの最大バイト (1 MiB)。小さすぎると rayon の固定費、大きすぎると
/// 端数の層で 1 本しか働かない。
pub const EXP_COPYMT_BLK: usize = 1 << 20;

/// 1 区間 `len` を [`EXP_COPYMT_BLK`] ずつに切った (開始, 長さ) の列 (純関数)。
pub fn exp_copymt_blocks(len: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    let mut k = 0usize;
    while k < len {
        let n = EXP_COPYMT_BLK.min(len - k);
        v.push((k, n));
        k += n;
    }
    v
}

/// task 4446: この写しが COPYMT 経路を通ったバイト数とタスク数 (発火の証拠)。
static COPYMT_BYTES: AtomicU64 = AtomicU64::new(0);
static COPYMT_TASKS: AtomicU64 = AtomicU64::new(0);

/// COPYMT 経路で `bytes` を写したことを数える。
pub fn note_copymt(bytes: usize) {
    COPYMT_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
    COPYMT_TASKS.fetch_add(1, Ordering::Relaxed);
}

/// 台帳 (`[exp-pf-stream]` の末尾へ足す。発火が無ければ空)。
pub fn copymt_stats() -> String {
    let b = COPYMT_BYTES.load(Ordering::Relaxed);
    if b == 0 {
        return String::new();
    }
    format!(
        " copymt_MB={:.1} copymt_tasks={} copymt_thr={}",
        b as f64 / 1e6,
        COPYMT_TASKS.load(Ordering::Relaxed),
        exp_copymt_threads()
    )
}

// ---------------------------------------------------------------------------
// task 227: 転送 (写し + DMA) の詰まりを取るための 3 本
// ---------------------------------------------------------------------------
//
// 台帳 (REPORT_P226 §2) では 14k の転送 14.76 s のうち写しが 5.90 s、
// H2D のブロックが 8.85 s。どちらも同じホストメモリ帯域を食い、しかも
// **1 グループ = 「全部写す → 1 回 DMA → 待つ」の直列**なので、
// バイトを減らしても時間が動かなかった。以下は独立に切り替えられる。

/// `DENNO_PF_STREAM_CHUNK_KB`: バウンスと DMA を何 KB ずつ交互に流すか
/// (0 = 従来どおりグループ全体を 1 回で写して 1 回で DMA)。
///
/// 小さく刻むと、DMA が読むバイトが L3 (16 MB) / L2 に残っている間に
/// 流せる可能性がある (推定。lab で測る)。値は 64 KiB..65536 KiB に丸める。
pub const STREAM_CHUNK_KB_ENV: &str = "DENNO_PF_STREAM_CHUNK_KB";

/// [`STREAM_CHUNK_KB_ENV`] の既定値 (0 = 従来の直列)。
pub const DEFAULT_STREAM_CHUNK_KB: usize = 0;

/// 1 回に流すバイト数 (0 = 従来経路)。
pub fn stream_chunk_bytes() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let kb = env_usize(STREAM_CHUNK_KB_ENV, DEFAULT_STREAM_CHUNK_KB);
        if kb == 0 {
            return 0;
        }
        kb.clamp(64, 65536) << 10
    })
}

/// `DENNO_PF_STREAM_SRC`: DMA の転送元。
///
/// - `pin` (既定): mmap → WC pinned のバウンスを挟む (task 162 の経路)
/// - `page`: mmap のページをそのまま pageable として DMA する (写しを消す。
///   driver が内部でバウンスする。ホスト側は呼び出しの間ブロックする)
/// - `reg`: mmap のページを `cuMemHostRegister` で pin して直接 DMA する
///   (写しを消し、DMA も pinned 速度。driver が file backed を拒否したら
///   スライス単位で `page` へ落ちる)
pub const STREAM_SRC_ENV: &str = "DENNO_PF_STREAM_SRC";

/// [`STREAM_SRC_ENV`] の既定値 (0 = pin バウンス)。
pub const DEFAULT_STREAM_SRC: u8 = 0;

/// 転送元の解釈 (純関数)。未知の値は既定 (pin) に落とす。
pub fn stream_src_from_value(v: Option<&str>) -> u8 {
    match v.map(str::trim) {
        Some("page") => 1,
        Some("reg") => 2,
        _ => DEFAULT_STREAM_SRC,
    }
}

/// 転送元 (`DENNO_PF_STREAM_SRC`、プロセスで 1 回だけ読む)。
pub fn stream_src() -> u8 {
    static N: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *N.get_or_init(|| stream_src_from_value(std::env::var(STREAM_SRC_ENV).ok().as_deref()))
}

/// `DENNO_PF_REG_MB`: `DENNO_PF_STREAM_SRC=reg` で pin する上限 (MiB、既定 16384)。
///
/// pin したページはカーネルが回収できないので、モデル全体 (約 50 GB) を
/// pin すると RAM が足りなくなる。上限を超えたぶんは pageable で積む。
pub const REG_MB_ENV: &str = "DENNO_PF_REG_MB";

/// [`REG_MB_ENV`] の既定値 (MiB)。
pub const DEFAULT_REG_MB: usize = 16384;

/// pin してよいバイト数。
pub fn reg_bytes() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_usize(REG_MB_ENV, DEFAULT_REG_MB).saturating_mul(1 << 20))
}

/// `DENNO_PF_TC_EXP=1`: prefill の expert グループを tensor core の grouped GEMM
/// (`kernels_exp_iq_tc.cu`) で回す (task 250、既定 off)。
///
/// 現行の m 行 GEMV は 1 block = 8 出力行なので、1 expert あたりの活性読みが
/// `n_out/8 × m × n_in × 4 B` になる。1 expert の重みは約 2 MB なので、
/// 行数が多い (m = 300 前後) layer major では活性の再読みが重みを上回る
/// (REPORT_P242)。新カーネルは 64 トークン × 64 行のタイルで受けるので、
/// 活性の読みが 8 分の 1 になり、積は bf16 の mma (FP32 アキュムレート) で行う。
///
/// 数値は変わる (重みと活性を bf16 に丸める。丸めだけの差)。
///
/// # 実測 (task 250、lab t250a / t250c / t250d、`DENNO_PF_LM_LAYER=1` と併用)
///
/// 層優先の MoE をこのカーネルに替えると prefill は大きく縮む。
/// 14k cold prefill は base の 25.1-26.4 s に対し **9.9 s (t250c)** /
/// **15.0 s (t250d、`DENNO_PF_LM_TILE` でトークン分割)**、3,826 は 7.03 → 3.25 s。
/// ところが 14k 後の decode が 18.4 → 32-52 ms/tok に落ちる。機序は作業域の
/// 確保で、VRAM はすでに expert 22 GB + 重みで埋まっているため、1.3-1.5 GB の
/// 連続確保が「空き 123 MiB」で失敗し、追い出し階段が expert を 33,497 MiB
/// **全捨て** する (decode のヒット率 0.95 → 0.86、moe experts 573 → 1,679 ms)。
/// `DENNO_PF_LM_RESERVE` / `DENNO_PF_LM_RELOAD` / トークン分割のどれでも
/// 確保そのものは通らず (予約 2,186 MiB でも実空き 1,243 MiB)、**採らない**
/// (`ADOPT: no` t250d)。ゲートは既定 off のまま残す。確保器が作業域のぶんを
/// 実際に返せるようになるまで (task 248 の領域)、この経路は既定にしない。
pub const TC_EXP_ENV: &str = "DENNO_PF_TC_EXP";

/// [`TC_EXP_ENV`] の解釈 (純関数)。**明示的な真値だけ on**。
pub fn tc_exp_from_value(v: Option<&str>) -> bool {
    // task 265 (2026-11-13, operator approved): default on; only an explicit
    // false value (0 / off / false / no) turns it off.
    !matches!(
        v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// グループ GEMM を tensor core で回すか (プロセスで 1 回だけ env を読む)。
pub fn tc_exp_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| tc_exp_from_value(std::env::var(TC_EXP_ENV).ok().as_deref()))
}

/// `DENNO_PF_IQ3_TC_FUSE`: prefill の expert グループを **int8 の tensor core**
/// (`mma.sync.aligned.m16n8k32` s8 x s8 -> s32、`kernels_exp_iq_tc8.cu`) で回す
/// (task 3861)。対象は gate/up が IQ2_S / IQ3_XXS、down が IQ4_NL / Q2_0 の層。
/// それ以外の型は従来の bf16 tensor core (`DENNO_PF_TC_EXP`) へ落ちる。
///
/// # 何が変わるか
///
/// 既定モデル (UD-IQ3_XXS) の c8000_cold は experts 段の gpu_busy が 1,376 ms で、
/// 重みは 1 パス 46.5 GB しかないので DRAM 帯域では説明できない。時間は重みの
/// デコード (dequant) が使っている: bf16 版は m タイル 64 行ごとに重みタイルを
/// デコードし直すので、1 expert 545 行では 9 回デコードされる。int8 版は
/// (a) タイルを 128 トークンに広げ、(b) デコードの出力を int8 の表引きにする
/// (IQ2_S / IQ3_XXS の格子値は整数、IQ4_NL は元から int8、Q2_0 は q-1)。
///
/// # 数値
///
/// 重みと活性を 32 要素ブロックごとに int8 へ量子化する (誤差 0.4% 程度、
/// IQ4_NL / Q2_0 の重みは厳密)。prefill の射影はビット一致契約の外。
///
/// # 実測 (task 3861、lab t3861a、depth8k、load 4.63)
///
/// c8000_cold (14,018) の experts 段 gpu_busy は base 1,378.4 / base2 1,382.1 ms
/// に対し **1,163.0 ms (-15.7%)**。全体の gpu_busy は 3,550.3 -> 3,337.3 ms
/// (-6.0%)、壁は 4.68 / 4.39 -> 4.21 s。c2000_cold (3,826) は experts が
/// 508.7 / 510.6 -> 499.9 ms (-1.7%) で、壁の差 (1.94 / 1.80 -> 2.10 s) は
/// up_wait の振れ (exposed_host 1,013.7 -> 1,191.8 ms。同じ env の base と
/// base2 でも 8% 開く)。decode は 9.8-9.9 ms/tok で不変。
pub const TC8_FUSE_ENV: &str = "DENNO_PF_IQ3_TC_FUSE";

/// 既定値 (**on**。lab t3861a で採用)。
pub const DEFAULT_TC8_FUSE_ON: bool = true;

/// [`TC8_FUSE_ENV`] の解釈 (純関数)。明示的な偽値 (`0` / `off` / `false` /
/// `no`) だけが偽で、未設定は [`DEFAULT_TC8_FUSE_ON`]。
pub fn tc8_fuse_from_value(v: Option<&str>) -> bool {
    denno_telemetry::env_parse::bool_or(v, DEFAULT_TC8_FUSE_ON)
}

/// int8 tensor core の expert GEMM を使うか (プロセスで 1 回だけ env を読む)。
pub fn tc8_fuse_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| tc8_fuse_from_value(std::env::var(TC8_FUSE_ENV).ok().as_deref()))
}

/// `DENNO_PF_TC8_AQ`: [`TC8_FUSE_ENV`] の int8 経路で、**活性の量子化を
/// 出力タイルのブロックの外へ出す** (`kernels_exp_iq_tc8q.cu`、task 3946)。
///
/// # 何が変わるか
///
/// tc8 版は活性の量子化 (`t8_q8`) をブロックごとにやり直す。gu は
/// grid.x = n_out/64 = 10、dn は 40 なので、同じ活性を 10 回 / 40 回
/// quantize し、そのたびに f32 を読み直していた (ncu t3946a: gu の
/// 過剰グローバルセクタ 69%、dn 64%、DRAM は 4.6% / 9.9% しか使っていない)。
/// この版はグループごとに 1 回だけ活性を int8 + f32 スケールへ落とし、
/// gu は silu(g)*u をその場で int8 にして書く。
///
/// # 数値
///
/// 量子化の数学 (32 要素の amax、127/amax、round-to-nearest-even、±127 飽和)
/// は tc8 版と同一なので、**出力は tc8 版とビット一致**する (md5 で確かめる)。
///
/// # 既定
///
/// **on** (lab t3946e、depth8k、`62ea5167`)。14k cold の `[q4ledger-pf]`
/// experts 段の gpu_busy が base 1,158 / 1,162 ms に対し aq 981 / 995 ms
/// (-15.3% / -14.4%)、gpu_busy 合計 3,185 / 3,144 → 2,957 / 2,977 ms
/// (-7.1% / -5.3%)、c8000_cold の壁は 5,126 / 4,581 → 4,943 / 4,072 ms で
/// 同じ位置の base より速い。`DENNO_PF_TC8_AQ=0` で tc8 版へ戻る。
pub const TC8_AQ_ENV: &str = "DENNO_PF_TC8_AQ";

/// 既定値 (on)。
pub const DEFAULT_TC8_AQ_ON: bool = true;

/// [`TC8_AQ_ENV`] の解釈 (純関数)。
pub fn tc8_aq_from_value(v: Option<&str>) -> bool {
    denno_telemetry::env_parse::bool_or(v, DEFAULT_TC8_AQ_ON)
}

/// 活性の量子化をブロックの外へ出すか (プロセスで 1 回だけ env を読む)。
pub fn tc8_aq_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| tc8_aq_from_value(std::env::var(TC8_AQ_ENV).ok().as_deref()))
}

/// `DENNO_PF_TC8Q2`: tc8q 版 (`kernels_exp_iq_tc8q.cu`) の smem の
/// **bank 衝突を消した第 2 版** (`kernels_exp_iq_tc8q2.cu`、task 4106)。
///
/// # 何が変わるか
///
/// ncu (t4106a / t4106b、int-auto f771faa2、depth、sm_120) で tc8q 版は
/// gu が register 138/thread で 1 ブロック/SM (占有 16.7%)、gu と dn の
/// 両方が「過剰 smem wavefront 37%」だった (重みタイルの 8 行が同じ 8 バンク群を
/// 2 回踏む)。この版は行の 16 B を (行 >> 2) & 1 で入れ替えて衝突を消し、
/// gu の silu 積の一時配列を 32 列ブロックで閉じて register を減らし、
/// register 上限の違う gu (2 ブロック / 3 ブロック) を PTX に 2 組持つ。
///
/// # 数値
///
/// mma の断片・積の順・量子化の集合と丸めは tc8q 版と同一。**出力は tc8q 版と
/// ビット一致**する (lab の md5 で確かめる)。
///
/// # 既定
///
/// **on** (task 4221 の lab t4221a / t4221b で採択: 14k cold の `experts`
/// gpu_busy は base2 比 -4.9% / -4.6%、gpu_busy 合計 -1.8% / -1.7%、
/// c2000_cold は `experts` -4.6% / -4.2%、合計 -2.4% / -2.1%。
/// 出力は md5 一致、errors 0、VRAM 21998-21999 MiB で不変)。
/// 値 `2` は gu の register 上限 3 ブロック版 (lab で負けたので使わない)。
pub const TC8Q2_ENV: &str = "DENNO_PF_TC8Q2";

/// 既定値 (on)。
pub const DEFAULT_TC8Q2_ON: bool = true;

/// [`TC8Q2_ENV`] の解釈 (純関数)。`2` は「gu の 3 ブロック版」を意味するので
/// 真。それ以外は通常の真偽値 (`1` / `true` / `yes` / `on` が真、`0` / `false` /
/// `no` / `off` / 空 / 未知は [`DEFAULT_TC8Q2_ON`])。
pub fn tc8q2_from_value(v: Option<&str>) -> bool {
    if v.map(|s| s.trim()) == Some("2") {
        return true;
    }
    denno_telemetry::env_parse::bool_or(v, DEFAULT_TC8Q2_ON)
}

/// smem の bank 衝突を消した第 2 版を使うか (プロセスで 1 回だけ env を読む)。
pub fn tc8q2_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| tc8q2_from_value(std::env::var(TC8Q2_ENV).ok().as_deref()))
}

/// [`TC8Q2_ENV`] が `2` のとき = gu の register 上限 3 ブロック版を使う
/// (プロセスで 1 回だけ env を読む)。
pub fn tc8q2_occ3() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var(TC8Q2_ENV)
            .ok()
            .map(|s| s.trim() == "2")
            .unwrap_or(false)
    })
}

/// `DENNO_PF_TC8Q_V3`: tc8q2 の gu (IQ2_S) だけ、重みの量子化ブロックを
/// `cp.async` で smem へ先読みしてから smem 上でデコードする版
/// (`kernels_exp_iq_tc8q3.cu`、task 4261)。
///
/// # 何が変わるか
///
/// ncu (t4261ncu、int-auto 7bd97774、depth、sm_120) で gu の IQ2_S
/// (`dno_exp_tc8q2_gu_iq2s`、572 us) は **lg_throttle が全ストールの 64.9%**
/// (L1 の LG 命令キューが詰まる) で、グローバル読みの 32 B あたり有効 16 B
/// (過剰セクタ 78%) だった。デコードが d / qh / sc / qs / sg を 1 バイトずつ
/// 4 レーン x 8 k ステップぶん読むため。v3 は生ブロック (82 B / 256 要素) を
/// 4 B の cp.async で 1 スーパーブロック先まで smem へ積み、デコードは smem から
/// 読む。mma の断片・積の順・量子化の集合と丸めは tc8q2 と同一。
///
/// # 既定
///
/// on (task 4292: gu-only 版を lab で採択。`DENNO_PF_TC8Q_V3=0` で tc8q2 へ戻る)。
pub const TC8Q3_ENV: &str = "DENNO_PF_TC8Q_V3";

/// 既定値 (on)。
pub const DEFAULT_TC8Q3_ON: bool = true;

/// [`TC8Q3_ENV`] の解釈 (純関数)。未知 / 空は [`DEFAULT_TC8Q3_ON`]。
pub fn tc8q3_from_value(v: Option<&str>) -> bool {
    denno_telemetry::env_parse::bool_or(v, DEFAULT_TC8Q3_ON)
}

/// cp.async 版の gu (v3) を使うか (プロセスで 1 回だけ env を読む)。
pub fn tc8q_v3_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| tc8q3_from_value(std::env::var(TC8Q3_ENV).ok().as_deref()))
}

/// `DENNO_PF_EXP_BM256`: prefill expert の gu (IQ2_S / IQ3_XXS) を
/// **BM=256 / 512 スレッド**で回す版 (`kernels_exp_iq_tc8q3.cu`、task 4416)。
///
/// # 何が変わるか
///
/// tc8q3 (v3) は 1 ブロック = 128 トークン (8 warp x 16 行) で、重みタイルの
/// デコードを 1 スレッドが gate と up の 2 枚ぶん行う。14k では expert あたり
/// ~700 行あるので同じ重みが 5-6 回デコードされる (P4371 の #1 残件)。
/// この版は 1 ブロック = 256 トークン (16 warp x 16 行) にし、デコードを
/// 前半 256 スレッド = gate、後半 256 スレッド = up の 1 枚ずつに分ける。
/// 重み 1 枚あたりのデコード回数が半減し、1 スレッドあたりのデコードも半分。
/// mma の断片・積の順・量子化の集合と丸め・epilogue は v3 と同一 (出力は
/// ビット一致)。smem は v3 と同じ 2 段 x 64 行で、device の確保は増やさない。
/// グループの最大行数が 256 未満のときは BM=128 の v3 で回す。
///
/// # 既定
///
/// off (lab で採るまで production の経路は 1 バイトも変わらない)。
///
/// # 実測 (task 4416、lab t4416f、depth = 3,826、nsys、load 4.2)
///
/// tc8q3 5 本の合計は 291.18 → 310.50 ms (**+6.6%**)、experts 段の gpu_busy は
/// 363.7 → 388.7 ms (+6.9%) で**遅くなる**。`gu_iq2s` は 364.0 → 388.3 us/呼び出し、
/// `gu_iq3xxs` は 235.8 → 287.5 us。14k では VRAM 22000 で層 40 が OOM する
/// (t4416e の on / on2)。デコード量を半分にしても、1 ブロック/SM になって
/// `__syncthreads()` の待ちを隠す相手が消える方が大きい (推定)。
pub const PF_EXP_BM256_ENV: &str = "DENNO_PF_EXP_BM256";

/// 既定値 (off)。
pub const DEFAULT_PF_EXP_BM256: bool = false;

/// [`PF_EXP_BM256_ENV`] の解釈 (純関数)。未知 / 空は [`DEFAULT_PF_EXP_BM256`]。
pub fn pf_exp_bm256_from_value(v: Option<&str>) -> bool {
    denno_telemetry::env_parse::bool_or(v, DEFAULT_PF_EXP_BM256)
}

/// BM=256 版の gu を使うか (プロセスで 1 回だけ env を読む)。
pub fn pf_exp_bm256_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| pf_exp_bm256_from_value(std::env::var(PF_EXP_BM256_ENV).ok().as_deref()))
}

// ---------------------------------------------------------------------------
// task 4661: gu (IQ2_S / IQ3_XXS) の dequant を整数化する (DENNO_PF_EXP_GU_OPT)
// ---------------------------------------------------------------------------
//
// ncu (t4362b の `gu_iq2s`、14k、520.96 us) で、最も忙しいパイプは **FP64 56.5%**
// (このカーネルに f64 演算は無いので実体は変換命令 = デコードの
// `__float2int_rn` と累算の `(float)(int)`)、次が ALU 26%、Compute 35.9%、
// 占有 30.2% (register 126 で 2 ブロック/SM)。IQ2_S のデコードは 8 値あたり
// 8 回の f32->s32 変換を撃つので、固定小数点の整数乗算 + シフトへ置き換える
// (丸めだけが変わる。値の集合と f32 スケールは同じ)。
//
// 既定 on (lab t4661a で採択、t4661d で収録 PTX のまま再現)。
// `DENNO_PF_EXP_GU_OPT=0` で切り戻せる。

/// `DENNO_PF_EXP_GU_OPT`: prefill expert の gu (IQ2_S / IQ3_XXS) の
/// dequant を整数の固定小数点へ置き換えるゲート (task 4661、既定 on)。
pub const PF_EXP_GU_OPT_ENV: &str = "DENNO_PF_EXP_GU_OPT";

/// [`PF_EXP_GU_OPT_ENV`] の既定値 (on)。lab t4661a で採択
/// (3,826 の gpu_busy -5〜-6%、experts 段 -9〜-13%。14k は -2.4% / -4.3%)。
/// t4661d (HEAD、収録 PTX、load_before=5.94) でも 3,826 の gpu_busy -4.2 / -6.1%、
/// experts 段 -7.4 / -10.6%、14k は gpu_busy -2.0% / experts -4.1%、decode 不変。
pub const DEFAULT_PF_EXP_GU_OPT: bool = true;

/// ゲートの解釈 (純関数)。未知 / 空は [`DEFAULT_PF_EXP_GU_OPT`]。
pub fn pf_exp_gu_opt_from_value(v: Option<&str>) -> bool {
    denno_telemetry::env_parse::bool_or(v, DEFAULT_PF_EXP_GU_OPT)
}

/// gu の整数 dequant 版を使うか (プロセスで 1 回だけ env を読む)。
pub fn pf_exp_gu_opt_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| pf_exp_gu_opt_from_value(std::env::var(PF_EXP_GU_OPT_ENV).ok().as_deref()))
}

/// `DENNO_PF_TC_EXP_K=1`: **K 系** (Q4_K / Q5_K / Q6_K / Q5_1 / Q8_0) の prefill
/// expert グループも tensor core の grouped GEMM (`kernels_exp_k_tc.cu`) で回す
/// (task 416、**既定 on** = lab t416b で採用)。
///
/// `DENNO_PF_TC_EXP` (IQ 系) とは別のゲートにしてある。IQ 系は 2026-11-13 から
/// 既定 on だが、K 系は新しいカーネルなので lab の A/B で採否を決めた。
/// 形が合わない (k がブロックで割り切れない / gate と up の型が違う) ときは
/// 従来の m 行 GEMV (`kernels_exp_k_pf.cu`) へ落ちる。
///
/// # 実測 (task 416、lab t416b、MODEL=flash-next-UD-Q4_K_XL、depth8k、PROFILE=1)
///
/// 14k cold prefill **17.98 s** 対 baseline 25.18 / 25.22 / 24.96 s = **-28.6%**。
/// experts 段の gpu_busy は 18.34 -> 0.43 s (3,826 は 4.70 -> 0.43 s)。
/// 3,826 cold は read (44.4 GB の pread) が律速になり、copy_s が 7.2 s の
/// ラウンドでは 8.76 s 対 baseline 9.13/9.17 s (-4%)、12.6 s のラウンドでは
/// 14.68 s (ディスクの振れ)。decode は 16.3 対 16.4 ms/tok で不変。
/// 既定モデル (IQ 系) は `exp_pf::slot` が IQ のスロットを返すので
/// `ktc_shapes_ok` が偽 = 構造的に不発 (lab t416c で md5 全一致)。
pub const TC_EXP_K_ENV: &str = "DENNO_PF_TC_EXP_K";

/// 既定値 (**on**。lab t416b で採用)。
pub const DEFAULT_TC_EXP_K_ON: bool = true;

/// [`TC_EXP_K_ENV`] の解釈 (純関数)。明示的な偽値 (`0` / `off` / `false` /
/// `no`) だけが偽で、未設定は [`DEFAULT_TC_EXP_K_ON`]。
pub fn tc_exp_k_from_value(v: Option<&str>) -> bool { denno_telemetry::env_parse::bool_or(v, DEFAULT_TC_EXP_K_ON) }

/// K 系のグループ GEMM ゲート (プロセスで 1 回だけ env を読む)。
pub fn tc_exp_k_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| tc_exp_k_from_value(std::env::var(TC_EXP_K_ENV).ok().as_deref()))
}

/// `DENNO_PF_POOL_K_PLAN=1`: prefill のプール計画 (タイル / 余白) を **K 系の
/// dev MoE + tensor core 経路**に合わせる (task 420)。
///
/// # 機序
///
/// task 318 (`DENNO_PF_LM_K_DEV`、既定 on) で層優先のデバイス MoE は K 系
/// (Q4_K / Q5_K / Q6_K / Q5_1 / Q8_0) でも回るようになり、task 416 で K 系の
/// TC grouped GEMM (`DENNO_PF_TC_EXP_K`、既定 on) が入った。ところがプール計画の
/// 2 か所は IQ 版の述語のままだった:
///
/// 1. `pf_pool_need_for` の `tc` が IQ の `tc_shapes_ok` だけを見るので、
///    UD-Q4_K_XL では **使わない g / u の作業域**を予約する (14k で 686 MiB)。
/// 2. `pf_pool_reserve_for` の `dev_ok` が `iq_expert_mode` のままで、UD は
///    「dev MoE が使えない」= CPU 経路と判定され、余白が 3,072 MiB になる
///    (dev 経路なら 1,024 MiB)。
///
/// その結果 14k の 1 パス (タイル = 14,018) が上限に収まらず、7,009 の 2 パスに
/// なっていた。2 パスは expert 重みの pread が 98.5 GB (1 パスの 2 倍) で、
/// 14k cold prefill の 74% を占める。
///
/// # 実測 (lab t420a、sha ff1a1ec、MODEL=flash-next-UD-Q4_K_XL、depth8k)
///
/// ゲート無しで `DENNO_PF_POOL_BIG_MB=8192` を渡すと 1 パスに届く
/// (`形を上げた (タイル 5120 → 14018 = 3 → 1 パス / 作業域 4779 MiB)`)。
/// 14k cold 17.47 / 17.50 s -> **15.03 s (-14.1%)**、`up_MB` 98,460 -> 53,323、
/// copy_s 12.69 -> 9.75。ただし作業域 4,779 MiB + 余白 3,072 MiB のぶん
/// expert を 1,500 本追い出して戻すため、14k 後の decode が 23-24 -> 26 ms/tok に
/// 落ちた。
///
/// # 実測 (lab t420b、sha b187ed1、同じモデル / シナリオ、本ゲート on)
///
/// 余白 1,024 MiB / 作業域 **4,094 MiB** (g / u を取らない) / 追い出し **543 本**
/// (base は 957 本) で 1 パス。14k cold **13.56 s** 対 base 17.53 / 17.76 s =
/// **-23%**、`up_MB` 98,173 -> 52,516、copy_s 21.64 (外れ回) / 8.64。
/// 3,826 cold 9.56 対 10.13 / 10.70 / 9.36 (差はノイズ)、14k 後 decode
/// **22.0 対 21.8 ms/tok** (悪化なし)、短い decode 16.4 対 16.2、md5 は全文脈 SAME。
/// 14k 後の decode が落ちた t420a の形 (作業域 4,779 + 余白 3,072) と違い、
/// 追い出しが base より少ないので悪化しない。
pub const POOL_K_PLAN_ENV: &str = "DENNO_PF_POOL_K_PLAN";

/// [`POOL_K_PLAN_ENV`] の既定 (**on**。lab t420b で採用)。
pub const DEFAULT_POOL_K_PLAN: bool = true;

/// [`POOL_K_PLAN_ENV`] の解釈 (純関数)。既定 on、**明示的な偽値だけ off**。
pub fn pool_k_plan_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        None | Some("") => DEFAULT_POOL_K_PLAN,
        Some(s) => !matches!(
            s.to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        ),
    }
}

/// K 系の dev MoE + TC 経路に合わせたプール計画を使うか (プロセスで 1 回だけ env を読む)。
pub fn pool_k_plan_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| pool_k_plan_from_value(std::env::var(POOL_K_PLAN_ENV).ok().as_deref()))
}

/// `DENNO_PF_LM_LAYER=1`: prefill の層ループを層優先にする (task 227、既定 off)。
///
/// いまはチャンク優先 (チャンク → 全 48 層) なので、1 つの expert が
/// **チャンクの数だけ** H2D で運ばれる (14k で 9 パス = 158.5 GB)。層優先にすると
/// 1 プロンプトで 1 回 (48 層 × 512 本 = 50 GB が上限) になり、VRAM の
/// expert キャッシュも要らない (同じ expert を二度使わない)。
/// 代償は、層のあいだ全チャンクの残差を保持すること (n_tokens × n_embd × hc × 4)。
///
/// # 実測 (lab t227b、sha 9de5b3d2b、depth8k)
///
/// バイトは狙いどおり減った: 14k の `[exp-pf-stream] up_MB` は 158.5 GB →
/// **46.7 GB (-70%)**、copy_s 5.90 → 2.40。ところが壁時計は 3.8k +2.3% /
/// 14k **+21.6%**、14k 後の decode は 18.4 → 36.0 ms/tok で、**採らない**
/// (`ADOPT: no`)。理由は層でまとめたぶん、全トークンの活性 (14k で 143 MB) を
/// router / shared / expert 段で 3 回上げ直し (48 層で 20.6 GB)、shared と
/// expert の出力 13.8 GB を戻すため。加えて MoE の作業域 2.7 GB と事前の
/// 追い出し 6 GB が decode のヒット率を落とす。
/// 次に採るなら **活性をデバイスに残したまま** 層優先を回すこと (REPORT_P227 §7)。
///
/// # 実測 (task 233 / 242 で活性をデバイスに残した版)
///
/// 往復 (14k で 34 GB) は消え、3,826 tok は base 比 -10〜12% まで来た回もある。
/// しかし 14,018 tok は **+8〜17%** で目標 (-10%) に届かず、14k 後の decode も
/// base の 1.6 倍 (lab t242c: ヒット率 0.829 対 0.973、decode 23.0 対 18.1 ms/tok)。
/// 原因は 3 つ:
/// (1) グループのポインタ表の同期 H2D (層あたり 243-410 ms) は非同期化しても
///     待ちが「ステージングの再利用待ち」に移っただけで、14k では消えない
///     (`use_s` 11.2-11.9 s)。層優先は 1 expert あたりの行数が多いので、GEMV が
///     重みではなく活性の再読みで律速になる。
/// (2) 14k では `h` (1,505 MiB) の連続確保が失敗し、追い出し階段が expert の
///     LRU を全部捨てる (slab がチャンク単位でしか返さない)。
/// (3) 作業域を小さくする `DENNO_PF_LM_GL` と、追い出した expert を戻す
///     `DENNO_PF_LM_RELOAD` はどちらも壁時計を改善しなかった (下記の各 doc)。
/// **採らない** (`ADOPT: no` t242c)。ゲートは 3 本とも既定 off のまま残す。
pub const LM_LAYER_ENV: &str = "DENNO_PF_LM_LAYER";

/// `DENNO_PF_LM_TILE`: 層優先 prefill の MoE を **何トークンずつ**回すか
/// (task 250、既定 0 = 分割しない)。
///
/// 層優先は 1 層ぶんの全トークンの expert 出力 `h` を連続領域で取る。
/// 14k では 1.5 GB になり、lab t250a / t250c では `cuMemAlloc` が
/// 「要求 1,505 MiB / 空き 1,243 MiB」で失敗し、追い出し階段が LRU を
/// **全部**捨てた (22 GB → 0、decode のヒット率 0.25)。トークンで割ると
/// `h` が 1/分割数になり、連続確保が通る。
///
/// 代償は expert の H2D が分割数だけ増えること (14k で 1 パス 46 GB、写し 2.5 s)。
/// 1024 未満は 1024 に丸める。
///
/// # 実測 (lab t250d、sha 35273d56e、depth8k)
///
/// `h` は 14k で 1.5 GB → 471 MiB (5,120) / 660 MiB (7,168) になり、
/// **それでも確保は通らなかった**。VRAM は expert 22 GB + 重みで埋まっていて、
/// 「要求 1,368 MiB / 空き 123 MiB」→ 追い出し階段が 33,497 MiB 全捨て、が再現する。
/// 14k cold prefill は 15.0 s (base 25.6 s の -41%)、3,826 は 3.25 s (-54%) だが、
/// 14k 後の decode は 18.4 → 31.9 ms/tok (+69%) で目標 (+1% 以内) に届かない。
/// 分割しない t250c の 52.0 ms/tok よりはましだが、採らない (`ADOPT: no` t250d)。
pub const LM_TILE_ENV: &str = "DENNO_PF_LM_TILE";

/// task 265: the token tile used when `DENNO_PF_LM_TILE` is unset (lab t265c).
pub const DEFAULT_LM_TILE: usize = 5120;

/// [`LM_TILE_ENV`] の解釈 (純関数)。0 / 解析不能は分割しない。
pub fn lm_tile_from_value(v: Option<&str>) -> usize {
    // task 265 (2026-11-13): unset or empty = 5120 (lab t265c); explicit 0 = no split.
    let Some(s) = v.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_LM_TILE;
    };
    match s.parse::<usize>() {
        Ok(n) if n >= 1024 => n,
        _ => 0,
    }
}

/// 1 回の MoE で受けるトークン数 (nt 以下に丸める。0 相当なら分割しない)。
///
/// task 814: `DENNO_PF_LM_TILE` が未設定ならメモリ空きに応じた配分
/// ([`super::pf_budget`]) を使う (空きが十分なら [`DEFAULT_LM_TILE`])。
pub fn lm_tile(nt: usize) -> usize {
    // task 1607: `DENNO_PF_ONEPASS=1` はタイル = 全トークン (1 パス) を要求する。
    // プールが借りられないときは呼び出し側がチャンク優先へ落ちるので、ここで
    // 上限を外しても安全側 (fail closed) のまま。
    if onepass_on() {
        return nt;
    }
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let t = V
        .get_or_init(|| {
            std::env::var(LM_TILE_ENV)
                .ok()
                .filter(|s| !s.trim().is_empty())
                .map(|s| lm_tile_from_value(Some(&s)))
        })
        .unwrap_or_else(|| super::pf_budget::tuning().lm_tile);
    if t == 0 || t >= nt {
        nt
    } else {
        t
    }
}

/// `DENNO_PF_ONEPASS=1`: 層優先 prefill の MoE を **1 パス** (タイル = 全トークン)
/// に固定し、大きい計画の上限を「実空き + 追い出せる expert の全部」まで広げる
/// (task 1607、**既定 off**)。
///
/// # 何を解くか
///
/// 14k では `h` (routed 行 + shared 行) が約 1.3 GB になり、`DENNO_PF_LM_TILE`
/// の既定 5,120 のままだと 3 パス = expert 重みの読みが 3 倍になる。task 279 の
/// `DENNO_PF_POOL_BIG` (既定 on) は空きが足りるとき既にタイルを 14,018 へ上げて
/// 1 パスにする (lab t1602a: `形を上げた ... 3 → 1 パス / 作業域 4094 MiB`)。
/// このゲートは、その昇格が **固定上限 4,864 MiB と余白 1,024 MiB** に阻まれる
/// 場合でも 1 パスを選ばせるための切り札 (代償は expert の追い出し増)。
///
/// # 既定 off の理由
///
/// 作業域をカードの実空きまで使うので、prefill 後の decode の作業集合
/// (expert の LRU) を削る。速度の A/B は lab で取り、既定は従来のままにする。
pub const ONEPASS_ENV: &str = "DENNO_PF_ONEPASS";

/// [`ONEPASS_ENV`] の解釈 (純関数)。**明示的な真値だけ on**。
pub fn onepass_from_value(v: Option<&str>) -> bool {
    matches!(
        v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

/// 1 パス固定が on か (プロセスで 1 回だけ env を読む)。
pub fn onepass_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| onepass_from_value(std::env::var(ONEPASS_ENV).ok().as_deref()))
}

/// `DENNO_PF_LM_RESERVE=1`: 層優先 prefill の作業域を **外部予約**として
/// expert の予算へ計上する (task 250、既定 off)。
///
/// いまは作業域 (14k で約 2 GB) を `DevBuffer::alloc_tagged` で取るので、
/// 確保のたびに LRU の追い出し階段が走り、確保したまま解放しない作業域のぶん
/// LRU の上限が縮んだままになる (lab t250a: 22 GB → 8.2 GB、decode の
/// ヒット率 0.247)。予約にすると上限が作業域のぶんだけ下がり、prefill の
/// 終端で返るので、次の decode で上限が戻る。
///
/// # 実測 (lab t250c、sha a57edfdec)
///
/// 予約自体は効いた (`作業域 2186 MiB を予約した (会計=true)`) が、
/// **確保は通らなかった**: 予約後の実空きは 1,243 MiB で、要求 1,505 MiB に
/// 足りず、追い出し階段が 39,171 MiB 全捨て。expert の slab はチャンクが
/// 空になるまで実メモリを返さないので、予約で LRU を 2 GB 削っても連続領域は
/// 空かない。14k 後の decode は 22.4 ms/tok (+24.8%) で目標に届かない。
pub const LM_RESERVE_ENV: &str = "DENNO_PF_LM_RESERVE";

/// [`LM_RESERVE_ENV`] の解釈 (純関数)。**明示的な真値だけ on**。
pub fn lm_reserve_from_value(v: Option<&str>) -> bool { denno_telemetry::env_parse::bool_or(v, false) }

/// 作業域を外部予約するか (プロセスで 1 回だけ env を読む)。
pub fn lm_reserve_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| lm_reserve_from_value(std::env::var(LM_RESERVE_ENV).ok().as_deref()))
}

/// `DENNO_PF_LM_LAYER` の解釈 (純関数)。**明示的な真値だけ on**。
pub fn lm_layer_from_value(v: Option<&str>) -> bool {
    // task 265 (2026-11-13, operator approved): default on; only an explicit
    // false value (0 / off / false / no) turns it off.
    !matches!(
        v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// 層優先 prefill を使うか (プロセスで 1 回だけ env を読む)。
pub fn lm_layer_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| lm_layer_from_value(std::env::var(LM_LAYER_ENV).ok().as_deref()))
}

/// `DENNO_PF_DMA_PROBE=1`: prefill の先頭で 1 回だけ H2D の素の速度を測る
/// (診断専用・既定 off)。測るのは `[pf-probe]` の 1 行群で、数値経路は変えない。
pub const DMA_PROBE_ENV: &str = "DENNO_PF_DMA_PROBE";

// ---------------------------------------------------------------------------
// task 325: 1 回目の読み (mmap → pinned) を速くする 2 本
// ---------------------------------------------------------------------------
//
// REPORT_P321 の実測: UD-Q4_K_XL の 1 パスは 52.4 GB / 20.2 s = 2.6 GB/s、
// 2 パスは 98.5 GB / 10.9 s = 9.0 GB/s (2 枚目は page cache)。つまり速さを
// 決めているのは **冷えたページの 1 回目の読み**で、これは写しスレッドが
// mmap をフォールトしながら memcpy しているため。候補は 2 つ:
//
// - `DENNO_PF_RA_GROUPS=n`: 写しの外 (専用スレッド) から、n グループ先の
//   mmap 範囲へ `MADV_WILLNEED` を投げる。フォールトは 128 KB ずつなので、
//   先読みを別スレッドから重ねると同時に飛ぶ I/O が増える (仮説)。
// - `DENNO_PF_PREAD=1`: フォールトをやめ、`read_at` で GGUF のパートから
//   pinned へ直接読む。1 回の長さは `DENNO_PF_PREAD_KB` (既定 4096 KiB)。
//   フォールトの 1.1M 回のトラップと 128 KB の readahead を消せる (仮説)。
//
// どちらも**バイト列は変えない** (同じ範囲を同じ順に置くだけ)。既定 off。

/// [`RA_GROUPS_ENV`] の既定値 (0 = 先読みしない)。
pub const DEFAULT_RA_GROUPS: usize = 0;

/// 先読みを何グループ先まで投げるか。
pub const RA_GROUPS_ENV: &str = "DENNO_PF_RA_GROUPS";

/// [`RA_GROUPS_ENV`] の解釈 (純関数)。0..=64 に丸める。未設定・解析不能は既定。
pub fn ra_groups_from_value(v: Option<&str>) -> usize {
    let Some(s) = v.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_RA_GROUPS;
    };
    match s.parse::<usize>() {
        Ok(n) => n.min(64),
        Err(_) => DEFAULT_RA_GROUPS,
    }
}

/// 先読みのグループ数 (プロセスで 1 回だけ env を読む)。
pub fn ra_groups() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| ra_groups_from_value(std::env::var(RA_GROUPS_ENV).ok().as_deref()))
}

/// `DENNO_PF_PREAD=1`: ミス expert の写しを `read_at` にする。
pub const PREAD_ENV: &str = "DENNO_PF_PREAD";

/// [`PREAD_ENV`] の既定値。**task 325 の lab t325a で採用して on**。
///
/// `mmap` をフォールトしながらの memcpy は 1 回の I/O が 128 KB (readahead) に
/// なる。GGUF のパートから `read_at` で直接 pinned へ読むと 1 回が 1-4 MB に
/// なり、同じホストで 1 回目の読みが速い (lab t325a、UD-Q4_K_XL、depth8k、
/// すべて同じ run の baseline との比較):
///
/// | 条件 | 3,826 cold (2 ラウンド) | `copy_s` (44.4 GB) | 実速度 | 14k cold |
/// | --- | --- | --- | --- | --- |
/// | b0t (baseline) | 14.74 / 12.78 s | 10.47 s | 4.2 GB/s | 29.03 s |
/// | **pread (14 本)** | **10.97 / 11.37 s** | **7.70 s** | **5.8 GB/s** | 27.12 s |
/// | pread + 32 本 | 10.28 / 11.33 s | 7.20 s | 6.2 GB/s | 26.79 s |
/// | b1 (baseline の repeat) | 14.88 / 14.72 s | 11.15 s | 4.0 GB/s | 32.98 s |
///
/// 3,826 は中央値で -19% (b0t) / -25% (b1)。14k は copy が page cache 律速
/// (9 GB/s) なので差が出ず、壁時計は -6.6% (b0t) / -18% (b1) で悪化しない。
/// md5 は c2000_cold / c8000_cold が全 COND で同一 (バイト列は変えない)。

/// [`PREAD_ENV`] の既定値。
pub const DEFAULT_PREAD: bool = true;

/// [`PREAD_ENV`] の解釈 (純関数)。未設定は既定 (on)、`0` 系だけが偽。
pub fn pread_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        None | Some("") => DEFAULT_PREAD,
        Some(s) => match s.to_ascii_lowercase().as_str() {
            "1" | "on" | "true" | "yes" => true,
            "0" | "off" | "false" | "no" => false,
            _ => DEFAULT_PREAD,
        },
    }
}

/// `read_at` 経路を使うか (プロセスで 1 回だけ env を読む)。
pub fn pread_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| pread_from_value(std::env::var(PREAD_ENV).ok().as_deref()))
}

/// 1 回の `read_at` の長さ (KiB)。
pub const PREAD_KB_ENV: &str = "DENNO_PF_PREAD_KB";

/// [`PREAD_KB_ENV`] の既定値 (**384 KiB**、task 530 で 4 MiB から下げた)。
///
/// # なぜ下げたか (lab t530a / t530b、UD-Q4_K_XL、PROFILE=1、depth8k)
///
/// 実区間は平均 0.93 MB なので、4 MiB の設定では**切られずに 1 本**になる。
/// 1 グループ (barrier) の中で 1 本のディスク待ちが残ると 31 本が遊ぶので、
/// 1 本を小さく切って並列度を上げる方が速い。3,826 cold の壁と `copy_s`:
///
/// | 1 回の長さ | t530a 3,826 cold (2 ラウンド) | t530b 3,826 cold | t530b 14k cold |
/// | --- | --- | --- | --- |
/// | 4 MiB (旧既定) | 17.14 / 17.24 s (`copy_s` 15.8) | 16.00 / 15.75 s | 19.96 / 20.45 s |
/// | 1024 KiB | 16.04 / 16.03 s | — | 20.56 s |
/// | 512 KiB | 13.00 / 13.14 s | 21.32 s (不安定) | 33.56 s (不安定) |
/// | **384 KiB** | — | **11.84 / 10.57 s** | **15.96 s** |
/// | 256 KiB | — | 11.75 / 10.39 s | 15.07 s |
///
/// 512 KiB だけ 2 ラウンド目に 20-30 s へ跳ねた (推定: カーネルの readahead の
/// 1 窓と同じ長さで、二重読みが起きる回がある)。384 / 256 は 2 ラウンドとも
/// 揃うので、呼び出し回数が少ない 384 を既定にした。
///
/// task 538: これは **広い塊 (`DENNO_PF_SPLIT_WIDE_KB`) が off のときの既定**。
/// 広い塊が on のときは 1 MiB を使う ([`pread_kb_default`])。1024 単独は
/// t530b で 16.0 s (384 は 11.8 s) と負けたが、広い塊と組にすると
/// t538b で 8.3 s (`copy_s`)、3,826 cold が 11.80 -> 9.48 s になった。
///
/// task 550: ミス側が O_DIRECT (既定 on) になった後の UD-Q4_K_XL で **512 と
/// 384 を測り直して棄却** (lab t550b / t550c)。3,826 cold の `copy_s` は
/// 1024 7.69 / 7.24 と 8.31 / 7.27 に対し 512 **7.28 / 7.39** と **7.64 / 7.33**、
/// 384 は 7.75 / 6.86。pread の本数は 30k → 58k (512) / 85k (384) へ増えるが、
/// 壁は同じ run の位置ドリフト (3,826 で b 8.31 → b2 7.16、-8%) の内側。
/// 14k は 512 が t550b で 8.35 → 7.32 s だったが t550c で 8.03 → 7.79 s と
/// 再現しなかった。**既定 1 MiB のまま** (詳細は REPORT_P550)。
pub const DEFAULT_PREAD_KB: usize = 384;

/// [`PREAD_KB_ENV`] の解釈 (純関数)。64..=65536 KiB に丸める。
pub fn pread_kb_from_value(v: Option<&str>) -> usize {
    let Some(s) = v.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_PREAD_KB;
    };
    match s.parse::<usize>() {
        Ok(n) if n > 0 => n.clamp(64, 65536),
        _ => DEFAULT_PREAD_KB,
    }
}

/// 1 回の `read_at` の長さ (バイト)。
///
/// task 538: `DENNO_PF_PREAD_KB` が**未設定**で広い塊 (`DENNO_PF_SPLIT_WIDE_KB`
/// > 0、既定 on) のときは **1 MiB** を既定にする。384 KiB のままだと広い塊の
/// 中身が細かすぎて 1 回の `pread` の固定費が効き、逆に 1024 単独 (t530b
/// 16.0 s) は 8 MiB の塊に 3 本しか入らず負ける。**2 つは組で効く**ので、
/// 既定も組で決める (明示値はいつでも優先)。
pub fn pread_kb_default(wide_on: bool) -> usize {
    if wide_on {
        1024
    } else {
        DEFAULT_PREAD_KB
    }
}

/// 1 回の `read_at` の長さ (バイト)。
///
/// task 814: `DENNO_PF_PREAD_KB` が未設定のとき、メモリが圧迫されていれば
/// 配分 ([`super::pf_budget`]) の上限 (`pread_kb_cap`) まで下げる。空きが
/// 十分なら上限は 0 で、従来の [`pread_kb_default`] のまま。明示値は常に勝つ。
pub fn pread_bytes() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let kb = *N.get_or_init(|| match std::env::var(PREAD_KB_ENV).ok().as_deref() {
        Some(s) if !s.trim().is_empty() => pread_kb_from_value(Some(s)),
        _ => {
            let d = pread_kb_default(split_wide_bytes() > 0);
            let cap = super::pf_budget::tuning().pread_kb_cap;
            if cap > 0 {
                d.min(cap)
            } else {
                d
            }
        }
    });
    kb << 10
}

/// `len` バイトを `blk` ずつに切った (転送元の中のオフセット, 長さ) の列。
///
/// 端数は最後の 1 個に寄せる (合計は必ず `len`)。切る位置が違うだけで、
/// 書くバイト列は 1 回読みと同一。
pub fn pread_blocks(len: usize, blk: usize) -> Vec<(usize, usize)> {
    let blk = blk.max(1);
    let mut out = Vec::with_capacity(len.div_ceil(blk));
    let mut at = 0usize;
    while at < len {
        let n = blk.min(len - at);
        out.push((at, n));
        at += n;
    }
    out
}

/// `DENNO_PF_UP_SPLIT_KB`: 上げスレッドの写しと DMA を何 KiB ずつ重ねるか
/// (**既定 8192 = 8 MiB**。`0` で従来の「全部写してから 1 回 DMA」)。
///
/// # なぜ要るか (task 481 の台帳)
///
/// 3,826 cold の `[exp-pf-stream]` は `up_MB=22455.5` に対して `copy_s=1.09`
/// (20.6 GB/s) で、これが壁 2,119 ms の 51%。中身は 3 往復:
///
/// 1. page cache を読む (22.4 GB)
/// 2. write-combined のバウンスへ書く (22.4 GB)
/// 3. DMA がバウンスを読み直す (22.4 GB。読み出しは 1 と帯域を食い合う)
///
/// 小さなバウンス 2 枚を交互に使い、写し(i+1) を DMA(i) と重ねると、DMA が
/// 読むのは**ついさっき書いた行**になる。キャッシュコヒーレントな PCIe では
/// その行がまだ L3 (9800X3D は 96 MB) にあれば DRAM を読み直さない。
///
/// # 実測 (lab t481b、`model=flash-next-UD-IQ3_XXS`、depth8k)
///
/// | | base2 (従来) | sp8 (8 MiB) | sp16 (16 MiB) |
/// | --- | --- | --- | --- |
/// | 3,826 cold | 2.12 s (copy 1.09) | **1.96 s** (copy 0.80) | 1.96 s |
/// | 14k cold | 5.18 s (copy 1.32) | **5.03 s** (copy 0.94) | 5.09 s |
/// | decode | 11.1 ms/tok | 11.2 | 11.2 |
///
/// copy_s が -27% / -29%、壁が -7.5% / -2.9%。md5 は全コンテキスト SAME。
///
/// 値は 1 バイトも変えない (デバイスへ渡るバイト列は 1 回写しと同一。
/// `pf_stream_tests` の分割一致テストが同じ契約を固定している)。
pub const UP_SPLIT_KB_ENV: &str = "DENNO_PF_UP_SPLIT_KB";

/// [`UP_SPLIT_KB_ENV`] の既定値 (8 MiB)。
///
/// lab t481b (3,826 / 14k cold、`model=flash-next-UD-IQ3_XXS`): 8 MiB と 16 MiB は
/// 同じだけ効いた (3,826 2.12 -> 1.96 / 1.96、14k 5.18 -> 5.03 / 5.09) ので、
/// L3 (96 MB) に余裕のある 8 MiB を既定にした。`DENNO_PF_UP_SPLIT_KB=0` で
/// 従来の「全部写してから 1 回 DMA」へ戻せる。
pub const DEFAULT_UP_SPLIT_KB: usize = 8192;

/// [`UP_SPLIT_KB_ENV`] の解釈 (純関数)。未設定 / 空 / 解析不能は既定 (8 MiB)、
/// 明示的な `0` / `off` は分割しない、正の値は 64..=65536 KiB に丸める。
pub fn up_split_kb_from_value(v: Option<&str>) -> usize {
    let Some(s) = v.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_UP_SPLIT_KB;
    };
    match s.parse::<usize>() {
        Ok(0) => 0,
        Ok(n) => n.clamp(64, 65536),
        Err(_) => match s.to_ascii_lowercase().as_str() {
            "off" | "false" | "no" => 0,
            _ => DEFAULT_UP_SPLIT_KB,
        },
    }
}

/// 分割の大きさ (バイト、0 = 分割しない)。プロセスで 1 回だけ env を読む。
pub fn up_split_bytes() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        up_split_kb_from_value(std::env::var(UP_SPLIT_KB_ENV).ok().as_deref()) << 10
    })
}

/// task 538: **ディスクから読むグループだけ**分割 DMA の塊を広げる大きさ (KiB)。
///
/// 530 の残りは「ステージング写しのディスク実効 1.6 GB/s」で、1 回の写し
/// (= 1 チャンク) の中にディスク読みが何本入っているかで決まる。8 MiB の
/// チャンクには 0.93 MB の区間が 8 本しか入らないので、`DENNO_PF_PREAD_KB`
/// を 1 MiB にすると**同時に飛ぶ本数が 3 本まで落ちる** (t530b で 1024 が
/// 16.0 s = 384 KiB の 11.8 s より遅かった理由)。塊を広げれば本数を戻せる。
///
/// ただし塊を広げるとバウンスが L3 (96 MB) から溢れて 481 の利得 (DMA が
/// L3 を読む) を失う。既定モデル (page cache 常駐) はまさにそれで、
/// t538a の実測: `DENNO_PF_UP_SPLIT_KB=32768` で 3,826 cold が
/// **1.89 -> 2.12 s (+12%、2 ラウンド同値)**。だからこのゲートは
/// **`src` を持つ (= ディスク読みを含む) グループにだけ**効かせる。
///
/// 0 = off (既定)。64..=262144 KiB。
pub const SPLIT_WIDE_KB_ENV: &str = "DENNO_PF_SPLIT_WIDE_KB";

/// [`SPLIT_WIDE_KB_ENV`] の既定値 (**16 MiB**、task 637 で 32 MiB から下げた)。
///
/// # task 538 で 32 MiB を選んだときとの違い
///
/// lab t538b (3,826 cold): 8 MiB のまま (b/b2 11.80 / 11.50) が 32 MiB で
/// **9.48 / 9.28**、64 MiB で 8.95、`copy_s` は 10.7 -> 8.3 -> 7.0 s。
/// 64 MiB は 14k が 13.01 -> 14.09 と逆に振れたので 32 MiB を既定にした。
/// **このとき上げスレッドは 2 本だった** (task 554)。
///
/// task 570 が上げスレッドを 3 本にした (既定 3) ので、同時に生きている
/// バウンスは 3 枚になった。32 MiB x 3 = 96 MiB は 9800X3D の L3 (96 MB) と
/// 同じ大きさで、task 481 の利得 (DMA が直前に書いた行を L3 から読む) が
/// 消える。16 MiB x 3 = 48 MiB なら L3 に余裕が残る。
///
/// # 実測 (lab t637c、既定モデル、depth8k、PROFILE=1、`x0 b sw8 sw16 b2`)
///
/// | COND | 3,826 cold r1/r2 (median) | 14k cold r1 |
/// | --- | --- | --- |
/// | b (32 MiB) | 2.08 / 2.10 (2.09) | 5.03 |
/// | sw8 (8 MiB 固定) | 1.99 / 1.85 (1.92) | 4.71 |
/// | **sw16 (16 MiB)** | **1.90 / 1.89 (1.895)** | **4.77** |
/// | b2 (32 MiB) | 2.07 / 2.10 (2.085) | 4.87 |
///
/// 3,826 は **-9.1%** (対 b2)、14k は -2.1% (対 b2) / -5.2% (対 b)。
/// decode 9.8 ms/tok 不変、md5 は全 COND 全 6 文脈 SAME、errors 0。
/// 0 で従来 (8 MiB 固定)、`=32768` で task 538 の値へ戻せる。
pub const DEFAULT_SPLIT_WIDE_KB: usize = 16384;

/// [`SPLIT_WIDE_KB_ENV`] の解釈 (純関数)。未設定 / 空 / 解析不能は既定 (off)。
pub fn split_wide_kb_from_value(v: Option<&str>) -> usize {
    let Some(s) = v.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_SPLIT_WIDE_KB;
    };

    match s.parse::<usize>() {
        Ok(0) => 0,
        Ok(n) => n.clamp(64, 262144),
        Err(_) => match s.to_ascii_lowercase().as_str() {
            "off" | "false" | "no" => 0,
            _ => DEFAULT_SPLIT_WIDE_KB,
        },
    }
}

/// 広い塊の大きさ (バイト、0 = off)。プロセスで 1 回だけ env を読む。
pub fn split_wide_bytes() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        split_wide_kb_from_value(std::env::var(SPLIT_WIDE_KB_ENV).ok().as_deref()) << 10
    })
}

/// 1 グループの分割の大きさを決める (純関数)。
///
/// `src` を持つ区間が 1 本でもあれば (= ファイルから読むグループ) 広い塊を
/// 使う。持たないグループ (mmap をそのまま写す = page cache / RAM) は
/// `base` のままにして L3 の利得を残す。
pub fn split_chunk_for(base: usize, wide: usize, has_src: bool) -> usize {
    if base == 0 {
        return 0;
    }
    if has_src && wide > base {
        wide
    } else {
        base
    }
}

// ---------------------------------------------------------------------------
// task 3941: 分割 DMA のバウンスを何枚の輪で回すか (`DENNO_PF_UP_RING`)
// ---------------------------------------------------------------------------
//
// task 481 は 2 枚のバウンスを交互に使い、写し (i+1) を DMA (i) と重ねた。
// 2 枚だと「写し i+2」は「DMA i」の完了を待つので、輪の深さは 2 段しかない。
// 上げスレッドが 1 本の既定モデルでは 1 グループ = 34 MB = 16 MiB の塊 3 個で、
// 2 枚の輪だとグループの境目で必ず 1 回 DMA の完了を待つ (`pf_up_run_split` の
// `esync`)。その待ちは `copy_s` / `enq_s` / `slotwait_s` のどれにも入らないので、
// 台帳では `ready_s` と `wall - gpu_busy` にだけ現れる。
//
// 深さ 3 にすると写しは DMA の 2 個先まで進める。バイト数は
// `up_ring_bytes` が 64 MiB で頭打ちにする (9800X3D の L3 96 MB に対して、
// task 637 が確かめた「同時に生きるバウンス 48-64 MiB」の範囲)。
pub const UP_RING_ENV: &str = "DENNO_PF_UP_RING";

/// 輪の深さの既定 (**3**、lab t3941a / t3941b で採った)。
///
/// 2 = task 481 の形 (切り戻しは `DENNO_PF_UP_RING=0` / `2`)。
pub const DEFAULT_UP_RING: usize = 3;

/// 輪の深さの上限 (メモリの上限の契約)。
pub const MAX_UP_RING: usize = 4;

/// 同時に生きてよいバウンスの合計 (バイト)。task 637 の 48-64 MiB に合わせる。
pub const UP_RING_BUDGET: usize = 64 << 20;

/// [`UP_RING_ENV`] の解釈 (純関数)。未設定 / 空 / 解析不能は既定 (3)。
///
/// `0` / `off` は **2 枚 = task 481 の形へ切り戻す**。`1` は真偽の on として
/// 既定と同じ (1 枚の輪は成り立たない)。正の値は 2..=[`MAX_UP_RING`] に丸める。
pub fn up_ring_from_value(v: Option<&str>) -> usize {
    let Some(s) = v.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_UP_RING;
    };
    match s.parse::<usize>() {
        Ok(0) => 2,
        Ok(1) => DEFAULT_UP_RING,
        Ok(n) => n.clamp(2, MAX_UP_RING),
        Err(_) => match s.to_ascii_lowercase().as_str() {
            "off" | "false" | "no" => 2,
            _ => DEFAULT_UP_RING,
        },
    }
}

/// 輪の深さ (プロセスで 1 回だけ env を読む)。
pub fn up_ring_depth() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| up_ring_from_value(std::env::var(UP_RING_ENV).ok().as_deref()))
}

/// 輪が 2 枚より深いか (既定 on の判定。`DENNO_PF_UP_RING=0` / `2` で off)。
pub fn up_ring_on_from_value(v: Option<&str>) -> bool {
    up_ring_from_value(v) > 2
}

/// バウンスの添字 (順序の契約)。
///
/// 依頼をまたいで 0,1,..,depth-1,0,.. と巡る。`depth` が 0 でも 0 を返す
/// (呼び出し側が 0 で割らない)。
pub fn ring_index(i: usize, depth: usize) -> usize {
    if depth == 0 {
        0
    } else {
        i % depth
    }
}

/// 輪が同時に持つバイト数 (上限の契約)。
///
/// `depth * chunk` が [`UP_RING_BUDGET`] を超えるときは、呼び出し側が
/// `ring_chunk` で塊を縮める。
pub fn up_ring_bytes(depth: usize, chunk: usize) -> usize {
    depth.clamp(1, MAX_UP_RING).saturating_mul(chunk)
}

/// 輪に入る 1 枚の大きさ (塊が大きすぎるときは縮める)。
pub fn ring_chunk(depth: usize, chunk: usize) -> usize {
    ring_chunk_in(depth, chunk, UP_RING_BUDGET)
}

/// 分割 DMA を積んだ回数 (診断。0 ならゲートが発火していない)。
static UP_SPLIT_CHUNKS: AtomicU64 = AtomicU64::new(0);

/// 分割 DMA を 1 回積んだ。
pub fn note_up_split() {
    UP_SPLIT_CHUNKS.fetch_add(1, Ordering::Relaxed);
}

/// task 3941: 輪のバウンスを前回の DMA が読み終えるのを待った時間 (ns)。
///
/// `copy_s` / `enq_s` / `slotwait_s` のどれにも入らない待ちで、輪を深くした
/// 効果はまずここに現れる。
static UP_BOUNCE_WAIT_NS: AtomicU64 = AtomicU64::new(0);

/// task 3941: バウンスの再利用待ちを 1 回ぶん積む。
pub fn note_up_bounce_wait(ns: u64) {
    UP_BOUNCE_WAIT_NS.fetch_add(ns, Ordering::Relaxed);
}

/// task 3941: バウンスの再利用待ちの合計 (ns、診断用)。
pub fn up_bounce_wait_ns() -> u64 {
    UP_BOUNCE_WAIT_NS.load(Ordering::Relaxed)
}

/// task 538: 広い塊 (`DENNO_PF_SPLIT_WIDE_KB`) で写した回数 (発火の証拠)。
static UP_SPLIT_WIDE_CHUNKS: AtomicU64 = AtomicU64::new(0);

/// task 538: 広い塊を 1 回使った。
pub fn note_up_split_wide() {
    UP_SPLIT_WIDE_CHUNKS.fetch_add(1, Ordering::Relaxed);
}

/// 分割 DMA を積んだ回数 (リクエスト境界で 0 に戻す)。
pub fn up_split_chunks() -> u64 {
    UP_SPLIT_CHUNKS.load(Ordering::Relaxed)
}

/// task 538: 広い塊で写した回数 (リクエスト単位。0 ならゲートが効いていない)。
pub fn up_split_wide_chunks() -> u64 {
    UP_SPLIT_WIDE_CHUNKS.load(Ordering::Relaxed)
}

/// `DENNO_PF_PREAD_THREADS`: pread の写し専用のスレッド数 (既定 **32**、
/// `0` で従来の共有プール = 14 本)。`read_at` は同期なので、デバイスが
/// レイテンシ律速なら本数を増やすと同時に飛ぶ I/O が増える。
pub const PREAD_THREADS_ENV: &str = "DENNO_PF_PREAD_THREADS";

/// [`PREAD_THREADS_ENV`] の既定値 (16)。task 606 で 32 -> 16 にした。
///
/// # task 358 の 32 が今は濃すぎる理由 (task 606 の lab t606b)
///
/// task 358 が 32 を選んだとき (t358b) は、pread のプールは **1 本** だったので
/// 同時に飛ぶ I/O は 32 本だった。task 558 以降は上げスレッドごとにプールを持つ
/// (`DENNO_PF_PREAD_POOL_PER_UP`、既定 on) ので、上げ 3 本 x 32 = **96 本**が
/// 同時に飛ぶ。0.79 MB の読みで 96 本は過剰で、1 グループの barrier が
/// 「最後の 1 本」を待つ時間が伸びる。さらに **先読み (既定 32 本) の窓が
/// 写しに食われる**ので、置き場へ入るバイトが減る。
///
/// lab t606b (UD-Q4_K_XL、depth8k、同じ run の b/b2 の柵と対。1 ラウンド 6 COND):
///
/// | 指標 (14k cold、1 サンプル) | b (32) | t (16) | b2 (32) |
/// | --- | ---: | ---: | ---: |
/// | 壁 (ms) | 10,849.3 | **9,570.7** | 10,248.2 |
/// | experts 段 | 7,332.6 | **6,070.3** | 6,607.6 |
/// | `copy_s` | 16.74 | **14.05** | 15.20 |
/// | `ready_s` | 6.31 | **5.41** | 5.77 |
/// | `nc_miss_MB` (ディスク) | 19,263.1 | **15,191.6** | 17,014.5 |
/// | `ra_MB` (先読みが置いた) | 16,910.3 | **18,084.8** | 17,821.7 |
///
/// 14k は b -11.8% / b2 -6.6%、`gpu_busy` は 3,594.7 / 3,601.6 / 3,601.2 で不変。
/// 3,826 は柵の内側 (r2: b -3.0% / b2 -1.7%、r1 は b2 が 19.7 s の外れで柵に
/// 使えない)。decode は 1.44/1.55 対 1.44/1.56 で不変、md5 は cold 2 文脈が
/// 全 COND SAME。切り戻しは `DENNO_PF_PREAD_THREADS=32` (テストで固定)。
pub const DEFAULT_PREAD_THREADS: usize = 16;

/// [`PREAD_THREADS_ENV`] の解釈 (純関数)。0..=64 に丸める。`0` = 共有プール。
pub fn pread_threads_from_value(v: Option<&str>) -> usize {
    let Some(s) = v.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_PREAD_THREADS;
    };
    match s.parse::<usize>() {
        Ok(n) => n.min(64),
        Err(_) => DEFAULT_PREAD_THREADS,
    }
}

/// pread 専用プールのスレッド数。
///
/// task 814: `DENNO_PF_PREAD_THREADS` が未設定なら `DENNO_PF_MEMADAPT` の
/// 計算 ([`super::pf_budget`]) を使う。空きが十分なら
/// [`DEFAULT_PREAD_THREADS`] と同じ値を返す (恒等)。
pub fn pread_threads() -> usize {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    match *V.get_or_init(|| {
        std::env::var(PREAD_THREADS_ENV)
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(|s| pread_threads_from_value(Some(&s)))
    }) {
        Some(n) => n,
        None => super::pf_budget::tuning().pread_threads,
    }
}

/// `DENNO_PF_PREAD_POOL_PER_UP`: pread のプールを**上げスレッドごとに**持つ。
/// 既定 on (task 558 で採用)。
///
/// # なぜ (task 554 が残した 1 行)
///
/// task 554 は上げスレッドを 2 本にして、2 グループの写しを重ねた
/// (`DENNO_PF_UP_WORKERS`、既定 2)。ただし **pread のプールは 1 本を共有** した
/// ままなので、同時に飛ぶ I/O は 32 本のまま。t554a/t554b でプールを 2 本に
/// 分けた版 (2 x 32 = 64 本) は 3,826 cold が -28/-29%、14k cold が -19/-25% と
/// さらに速かったが、**既定モデルの 3,826 cold が返らなくなった**ので捨てた。
/// そのハングの原因は後に分かった: 進捗を「連続した前線」で持っていたため、
/// `items` が空で依頼しないグループで待ちが止まっていた (task 554 で
/// グループ単位の旗 `done[g]` に直した)。つまり棄却理由は解消済みで、
/// 同時発行の深さそのものは**修正後のコードでは未測定**。
///
/// # 何が変わるか
///
/// 上げスレッド `wid` ごとに `DENNO_PF_PREAD_THREADS` (task 606 で 32 -> 16) 本のプールを持ち、
/// そのスレッドの `par_iter` は自分のプールで回す。2 本なら同時 64 本。
/// プールは**プロセスで 1 組**だけ作り (上げスレッドの番号で引く)、リクエストを
/// またいで使い回す。計算スレッドの経路 (番号なし) は従来の共有プールのまま。
/// デバイスへ渡るバイト列・値は 1 ビットも変わらない (読む順番だけが違う)。
///
/// # 既定モデルへの影響
///
/// `pread` を使わない写し (mmap からの memcpy だけ) はワーカー 0 にだけ行くので
/// 変わらない。ただし既定モデル (UD-IQ3_XXS) も expert が cold のときは
/// `pread_MB` が出る (t577a) ので、**その経路はプールが分かれる** (同時発行が
/// 32 → 64)。効果の有無は lab の既定モデル COND で確かめる。
pub const PREAD_POOL_PER_UP_ENV: &str = "DENNO_PF_PREAD_POOL_PER_UP";

/// [`PREAD_POOL_PER_UP_ENV`] の既定値 (on = task 558 で採用。`0` で 1 本共有へ)。
pub const DEFAULT_PREAD_POOL_PER_UP: bool = true;

/// [`PREAD_POOL_PER_UP_ENV`] の解釈 (純関数)。未設定は既定 (on)、`0` 系だけ off。
pub fn pread_pool_per_up_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        Some(s) => match s.to_ascii_lowercase().as_str() {
            "1" | "on" | "true" | "yes" => true,
            "0" | "off" | "false" | "no" => false,
            _ => DEFAULT_PREAD_POOL_PER_UP,
        },
        None => DEFAULT_PREAD_POOL_PER_UP,
    }
}

/// [`PREAD_POOL_PER_UP_ENV`] が有効か (プロセスで 1 回だけ env を読む)。
pub fn pread_pool_per_up_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        pread_pool_per_up_from_value(std::env::var(PREAD_POOL_PER_UP_ENV).ok().as_deref())
    })
}

/// `DENNO_PF_STREAM_PREAD`: task 349。IQ 系のストリームでも `read_at` を使う。
///
/// task 325 の pread は「pinned バウンスが write-combined でない」スロットだけ
/// で発火する (`pf_stage_plan` の `!pin_wc`)。IQ 系は
/// [`stream_wc_for`] の既定が WC なので、**IQ3_S では pread が一度も
/// 発火していなかった** (lab t343c の `[exp-pf-stream]` に `pread_` の欄が無い)。
///
/// このゲートを on にすると、ストリームのスロットだけ pin を**非 WC** に
/// 落として pread を発火させる (`DENNO_PF_STREAM_WC` より優先する)。
/// WC へ `read(2)` すると極端に遅いため (task 325)、WC のままでは使えない。
/// 既定 off: 非 WC のバウンスはホスト側の memcpy が遅いので、cold で勝つかを
/// lab で測ってから決める。
pub const STREAM_PREAD_ENV: &str = "DENNO_PF_STREAM_PREAD";

/// [`STREAM_PREAD_ENV`] の既定値 (off)。
pub const DEFAULT_STREAM_PREAD: bool = false;

/// [`STREAM_PREAD_ENV`] の解釈 (純関数)。未設定は既定、`1` 系だけが真。
pub fn stream_pread_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        None | Some("") => DEFAULT_STREAM_PREAD,
        Some(s) => matches!(
            s.to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        ),
    }
}

/// ストリームの pread を使うか (プロセスで 1 回だけ env を読む)。
pub fn stream_pread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| stream_pread_from_value(std::env::var(STREAM_PREAD_ENV).ok().as_deref()))
}

/// `DENNO_PF_PLE_PIPE`: task 349。プロンプト全体の PLE 行 gather を 1 本の
/// 生産スレッドで先に流す (パイプライン)。
///
/// 既存の `DENNO_PF_PLE_PRE` は **次の 1 チャンク**しか先読みしない。冷えた
/// page cache では 14k の gather が 2.7 s かかる (`ple.rs` の実測) のに、1 チャンクの
/// 層ループは 0.46 s しかないので、隠れずに `other` へ出る (lab t349a の
/// 14k cold: `other` 2,608 ms / 露出 2,334 ms、base は 830 ms)。
///
/// ここでは gather を 1 本のスレッドで **チャンク順に全部**作り、`sync_channel` で
/// 1 チャンクずつ渡す。層ループ (GPU) の裏でディスクのランダム読みが進むので、
/// 2.7 s のうち層ループに隠れる分が増える。並列度 (`DENNO_PLE_PAR`) も
/// 表の置き場所 (RAM 常駐) も変えない。
///
/// task 353: 層優先 (`forward_prefill_batch_resident_lm`) では gather が
/// **層ループの前に全チャンク直列**なので、パイプの生産スレッドは使わない。
/// 代わりに gather を 32 本の専用プール (`ple_par_parts` の上限 32) で引く。
/// 冷えた page cache の実測は [`DEFAULT_PLE_PIPE`] の doc を見ること。
pub const PLE_PIPE_ENV: &str = "DENNO_PF_PLE_PIPE";

/// [`PLE_PIPE_ENV`] の既定値。**task 353 の lab t353a で採ったので on**。
///
/// lab t353a (depth8k、`DENNO_START_DROP_CACHE=1` で全 COND を冷えた状態に揃え、
/// 同じ run の baseline b1/b2 = 8.85/8.82 s と 9.29/9.21 s):
///
/// | COND | 3,826 cold | 14k cold | `[pre-kprof]` ple (3.8k / 14k) | decode |
/// | --- | --- | --- | --- | --- |
/// | b1 (baseline) | 8.85 s | 9.29 s | 771 / 1,851 ms | 16.6 |
/// | pl (`DENNO_PF_PLE_PIPE=1`) | **8.41 s (-5.0%)** | **8.06 s (-13.2%)** | 328 / 681 ms | 16.7 |
/// | b2 (baseline) | 8.82 s | 9.24 s | — | 16.6 |
///
/// md5 は pl の 8 本すべて SAME (`a91e17da` / `5a8f5488` / `e2292eb6` / `561c6da8`)、
/// errors 0、text sane。効いているのは**層優先の先頭 gather の並列度**
/// (32 本、`ple_par_parts`) で、パイプ側 (`forward_prefill_batch_resident`) は
/// このモデルでは層優先経路が使われるため主因ではない (lab の ple 時間は
/// 1,851 → 681 ms に落ちた)。decode は 0.1 ms/tok の刻み内。
pub const DEFAULT_PLE_PIPE: bool = true;

/// [`PLE_PIPE_ENV`] の解釈 (純関数)。未設定は既定 (on)、`0` 系だけが偽。
pub fn ple_pipe_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        None | Some("") => DEFAULT_PLE_PIPE,
        Some(s) => matches!(s.to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"),
    }
}

/// PLE のパイプライン先読みを使うか (プロセスで 1 回だけ env を読む)。
pub fn ple_pipe() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| ple_pipe_from_value(std::env::var(PLE_PIPE_ENV).ok().as_deref()))
}

/// `DENNO_PF_PLE_THREADS`: task 357。層優先 prefill の PLE gather を引く専用
/// プールの本数 (= 同時に飛ぶ 90 B のランダム pread の数)。
///
/// task 353 は 32 本で固定していた (`qwen4exp.rs` の `PLE_PIPE_THREADS`)。1 行
/// 90 B の pread は **レイテンシ律速**で、14k cold の gather は 32 本でも
/// 681 ms かかる (lab t353a の pl、`[pre-kprof]` ple=681.3、166,728 reads =
/// 245k IOPS、1 本あたり 79 us)。ホストは 8C/16T だが pread はカーネル内で
/// 待つので、本数を増やすとデバイスのキューに同時に乗る読みが増える
/// (CPU は遊んだまま)。task 357 の lab t357a/t357b で 64/96/128 を測り、
/// task 419 の lab t419b で 128 本も測り、そちらが 8% 速かったので
/// **既定 128** にした ([`DEFAULT_PLE_THREADS`])。
pub const PLE_THREADS_ENV: &str = "DENNO_PF_PLE_THREADS";

/// [`PLE_THREADS_ENV`] の既定値 (**128 本**)。
///
/// task 357 が 96 本を既定にした (14k cold の gather は 32 本で 680 ms、
/// 64 本で 488 ms、96 本で 425 ms)。task 419 の lab t419b で 128 本を
/// 2 COND x 2 ラウンド測り、**ple 段が 14k 415.3 / 414.2 -> 381.4 / 382.9 ms
/// (-8.1%)、3,826 215.4 / 213.9 -> 197.4 / 196.9 ms (-8.2%)** と両方で
/// 同じだけ下がったので既定を 128 にした。壁への寄与は 14k で -0.4%
/// (7.02 -> 6.99 s)、3,826 は 0 (壁は expert の読み)、md5 は全 COND SAME。
/// pread はカーネル内で待つので、128 本でも CPU は遊んでいる。
pub const DEFAULT_PLE_THREADS: usize = 128;

/// [`PLE_THREADS_ENV`] の解釈 (純関数)。1..=128 に丸める。未設定・解析不能は既定。
///
/// task 423: 上限を 512 に上げて 256 本を lab t423a で測ったが、`ple_par_parts`
/// (ple.rs) 側にも 128 の丸めがあり、**ゲートを上げても 128 本のまま**だった
/// (ple 段 239.8 -> 241.2 ms で差なし)。ここは 128 に戻す。
pub fn ple_threads_from_value(v: Option<&str>) -> usize {
    let Some(s) = v.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_PLE_THREADS;
    };
    match s.parse::<usize>() {
        Ok(n) if n > 0 => n.min(128),
        _ => DEFAULT_PLE_THREADS,
    }
}

/// PLE gather の専用プールの本数 (プロセスで 1 回だけ env を読む)。
pub fn ple_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| ple_threads_from_value(std::env::var(PLE_THREADS_ENV).ok().as_deref()))
}

/// `DENNO_PF_EMBED_PAR`: 層優先 prefill の**埋め込み** (`token_embd` の行デコード)
/// を引く本数 (task 415)。
///
/// 層優先の prefill は層ループの前に全トークンぶんの埋め込みを引く。ここは
/// **1 トークン 1 回の直列ループ**で、1 行は 2,100 B (Q6_K) のランダム読み。
/// 表は 317 MB あるのでページキャッシュから落ちていることがあり、そのときは
/// 1 本 100 us のディスク待ちがトークン数だけ並ぶ (14k で 1.4 s 相当)。
/// 行は互いに独立なので N 本で引ける (値はビット一致)。
///
/// 既定 **16** (lab t415b で採った。ホストは 8C/16T)。
///
/// # 実測 (task 415、lab t415b、depth8k、PROFILE=1、既定モデル)
///
/// 14k cold の `[pre-kprof] embed` (同じ run): b1 (直列) **165.9 ms** ->
/// 16 本 **24.4** / 32 本 **27.3** = **-85%**。3,826 cold の壁は
/// b1 2,338.2 -> 16 本 2,282.5 ms (b2 2,306.2、直列)。decode 13.3-13.6、
/// md5 は全 COND・全文脈 SAME、errors 0。
pub const EMBED_PAR_ENV: &str = "DENNO_PF_EMBED_PAR";

/// [`EMBED_PAR_ENV`] の既定値 (16 本)。
pub const DEFAULT_EMBED_PAR: usize = 16;

/// [`EMBED_PAR_ENV`] の解釈 (純関数)。未設定・空・解析不能は既定、1..=64 に丸める。
/// `0` と `1` は従来の直列。
pub fn embed_par_from_value(v: Option<&str>) -> usize {
    let Some(s) = v.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_EMBED_PAR;
    };
    match s.parse::<usize>() {
        Ok(0) => 0,
        Ok(n) => n.min(64),
        Err(_) => DEFAULT_EMBED_PAR,
    }
}

/// 埋め込みを引く本数 (プロセスで 1 回だけ env を読む)。
pub fn embed_par() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| embed_par_from_value(std::env::var(EMBED_PAR_ENV).ok().as_deref()))
}

/// `DENNO_PF_EMBED_OVL`: PLE の gather を背景スレッドへ出し、その裏で埋め込みを
/// 引く (task 415)。
///
/// どちらもホストの**ファイル読み**で、待ちはカーネル内 (pread) かページフォルト。
/// 埋め込み (直列) と gather (96 本) は同じディスクを別々に叩くので、重ねると
/// 短いほうが丸ごと隠れる。読む行・綴じ方は変わらない (値はビット一致)。
///
/// 既定 **on** (lab t415b で採った: ovl は 14k で 5.63 s 対 b1 6.53 s、b2 5.70 s)。
/// `DENNO_PF_EMBED_PAR` が 1 以下のときは効かない (重ねる相手が無い)。
pub const EMBED_OVL_ENV: &str = "DENNO_PF_EMBED_OVL";

/// [`EMBED_OVL_ENV`] の既定値 (on)。
pub const DEFAULT_EMBED_OVL: bool = true;

/// [`EMBED_OVL_ENV`] の解釈 (純関数)。未設定・空は既定 (on)、
/// `0` 系の明示値だけ off。
pub fn embed_ovl_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        None | Some("") => DEFAULT_EMBED_OVL,
        Some(s) => !matches!(s.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"),
    }
}

/// PLE gather と埋め込みを重ねるか (プロセスで 1 回だけ env を読む)。
pub fn embed_ovl() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| embed_ovl_from_value(std::env::var(EMBED_OVL_ENV).ok().as_deref()))
}

/// `DENNO_PF_PLE_LJOIN`: 背景に出す PLE の gather を **層ループの PLE 層まで
/// 待たない** (task 423)。
///
/// 層優先 prefill は埋め込みの裏で gather を走らせる (`DENNO_PF_EMBED_OVL`) が、
/// 層ループへ入る**前に join** していた。gather は 90 B の pread が IOPS 律速で
/// 14k で約 380 ms / 3,826 で約 200 ms かかり、その待ちが丸ごと GPU の遊びになる。
/// PLE 層は層 1 で、行を使うのはその層の入口だけなので、join をそこへ移すと
/// 層 0 の 1 層ぶん (14k で約 140 ms / 3,826 で約 170 ms) が gather と重なる。
/// 受け渡しは**チャンクごと** (背景スレッドがチャンク順に送り、PLE 層が 1 チャンク
/// ずつ受ける) なので、層 1 の後半のチャンクは更に待たない。
/// 読む行・綴じ方は変えない (値はビット一致)。
///
/// # 実測 (lab t423a / t423b / t423c、既定モデル、depth8k、全 COND `DROP_CACHE=1`)
///
/// `[pre-kprof]` の **ple 段 (gather の待ち)**: 14k 378.8 / 377.8 -> 239.8 / 241.2 ms
/// (層の入口でまとめて待つ版、t423a/t423b)、**チャンクごとに受ける版 (t423c) で
/// 380.4 / 375.1 -> 37.1 / 21.8 ms**、3,826 200.4 / 200.9 -> **0.0 / 0.0 ms**。
/// 壁は 14k が t423c の交互の対で **7.20 / 6.97 -> 6.94 / 6.68 s (-3.6 / -4.2%)**、
/// 3,826 は 8.37 / 8.37 -> 8.30 / 8.36 (-0.8 / -0.2%。expert の読みで詰まっており、
/// gather を層ループへ移すとそのぶん層が伸びる)、decode 12.0-12.2 ms/tok 不変、
/// md5 は全 COND・全 6 文脈で SAME、errors 0、text sane。**既定 on**。
pub const PLE_LJOIN_ENV: &str = "DENNO_PF_PLE_LJOIN";

/// [`PLE_LJOIN_ENV`] の既定値 (on)。
pub const DEFAULT_PLE_LJOIN: bool = true;

/// [`PLE_LJOIN_ENV`] の解釈 (純関数)。未設定・空・解析不能は既定 (on)、
/// `0` 系の明示値だけ off。
pub fn ple_ljoin_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        None | Some("") => DEFAULT_PLE_LJOIN,
        Some(s) => !matches!(s.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"),
    }
}

/// PLE の gather を層ループの PLE 層まで待たないか (プロセスで 1 回だけ env を読む)。
pub fn ple_ljoin() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| ple_ljoin_from_value(std::env::var(PLE_LJOIN_ENV).ok().as_deref()))
}

/// パート番号ごとの読み口 (pread 経路だけが使う)。
///
/// モデルの構築時に 1 回だけ開く。開けなかったパートは `None` で、その
/// パートを含む区間は従来どおり memcpy へ落ちる (fail open)。
static PARTS: std::sync::OnceLock<Vec<Option<std::sync::Arc<std::fs::File>>>> =
    std::sync::OnceLock::new();

/// task 530: `O_DIRECT` 用の読み口 (ゲート on のときだけ開く)。
static PARTS_OD: std::sync::OnceLock<Vec<Option<std::sync::Arc<std::fs::File>>>> =
    std::sync::OnceLock::new();

/// Linux の `O_DIRECT` (`fcntl.h`)。x86_64 / aarch64 で同じ値。
#[cfg(unix)]
const O_DIRECT_FLAG: i32 = 0o40000;

/// GGUF のパートを開いて覚える (2 回目以降は捨てる)。
///
/// **添字はパート番号そのもの**。開けなかったパートは `None` を残す
/// (詰めると別のパートを読む事故になる)。
pub fn install_parts(paths: Vec<Option<std::path::PathBuf>>) {
    let files: Vec<Option<std::sync::Arc<std::fs::File>>> = paths
        .iter()
        .map(|p| {
            p.as_ref()
                .and_then(|p| std::fs::File::open(p).ok())
                .map(std::sync::Arc::new)
        })
        .collect();
    let opened = files.iter().filter(|f| f.is_some()).count();
    if PARTS.set(files).is_ok() && pread_on() {
        eprintln!("[pf-pread] 読み口: {opened} パートを開いた (DENNO_PF_PREAD=1)");
    }
    // task 530: ゲート on のときだけ O_DIRECT 用の読み口も開く。
    // task 546: バウンス経路 (`DENNO_PF_PREAD_ODIRECT_BOUNCE`) でも同じ読み口を使う。
    if odirect_on() || odb_on() {
        let od: Vec<Option<std::sync::Arc<std::fs::File>>> = paths
            .iter()
            .map(|p| {
                p.as_ref()
                    .and_then(|p| open_odirect(p).ok())
                    .map(std::sync::Arc::new)
            })
            .collect();
        let n = od.iter().filter(|f| f.is_some()).count();
        if odirect_on() {
            eprintln!("[pf-pread] O_DIRECT の読み口: {n} パート (DENNO_PF_PREAD_ODIRECT=1)");
        } else {
            eprintln!(
                "[pf-pread] O_DIRECT の読み口: {n} パート (DENNO_PF_PREAD_ODIRECT_BOUNCE=1)"
            );
        }
        let _ = PARTS_OD.set(od);
    }
    // task 522: ディスクの素の速さを測る (既定 off、診断専用)。
    if disk_probe_on() {
        run_disk_probe(&paths);
    }
}

/// task 530: `O_DIRECT` で開く (ゲート on のときだけ)。
#[cfg(unix)]
fn open_odirect(p: &std::path::Path) -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(O_DIRECT_FLAG)
        .open(p)
}

#[cfg(not(unix))]
fn open_odirect(_p: &std::path::Path) -> std::io::Result<std::fs::File> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "O_DIRECT は unix だけ",
    ))
}

/// パートが 1 本でも開けているか (診断用)。
pub fn parts_open() -> usize {
    PARTS
        .get()
        .map(|v| v.iter().filter(|f| f.is_some()).count())
        .unwrap_or(0)
}

/// `part` の `off` から `dst` (長さ `len`) を読み切る。成功したら true。
///
/// 失敗 (開けていない / 短読み / エラー) は false を返し、呼び出し側は
/// memcpy へ落ちる。**部分的な書き込みは残る**が、そのあと memcpy が同じ
/// 範囲を上書きするので中身は正しい。
///
/// # Safety
/// `dst` は `len` バイト書ける領域を指すこと。区間は呼び出し側が重複させない。
pub unsafe fn read_part_ptr(part: u32, off: u64, dst: *mut u8, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    let Some(Some(f)) = PARTS.get().and_then(|v| v.get(part as usize)) else {
        PREAD_FAIL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return false;
    };
    let buf = unsafe { std::slice::from_raw_parts_mut(dst, len) };
    // task 530: (c) の下調べ — bounce 無しで O_DIRECT に回せる内側が何バイト
    // あるかは、ゲートを入れなくても整数の計算だけで分かる (計器として常に数える)。
    let od_win = odirect_window(dst as usize, off, len, ODIRECT_ALIGN);
    if let Some((_delta, n)) = od_win {
        note_odirect(n, 1, 0, 0);
    }
    // task 530: 整列した内側だけ O_DIRECT で読む (bounce 無し)。
    // 条件が揃わない区間は 1 バイトも対象にならない (`od_win_MB` で数える)。
    if odirect_on() {
        if let Some(Some(fod)) = PARTS_OD.get().and_then(|v| v.get(part as usize)) {
            if let Some((delta, n)) = od_win {
                if read_full(f, off, &mut buf[..delta]).is_ok()
                    && read_full(fod, off + delta as u64, &mut buf[delta..delta + n]).is_ok()
                    && read_full(f, off + (delta + n) as u64, &mut buf[delta + n..]).is_ok()
                {
                    note_odirect(0, 0, n, 0);
                    PREAD_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    PREAD_BYTES.fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
                    return true;
                }
                // 失敗したら下の buffered 経路へ (部分的な書き込みは上書きされる)。
                note_odirect(0, 0, 0, 1);
            }
        }
    }
    #[cfg(unix)]
    {
        if read_full(f, off, buf).is_err() {
            PREAD_FAIL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return false;
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (buf, off);
        PREAD_FAIL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return false;
    }
    PREAD_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    PREAD_BYTES.fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
    true
}

/// `off` から `buf` を読み切る (短読みは続きを読む)。
#[cfg(unix)]
fn read_full(f: &std::fs::File, off: u64, buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    let mut done = 0usize;
    while done < buf.len() {
        match f.read_at(&mut buf[done..], off + done as u64) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "短読み",
                ))
            }
            Ok(n) => done += n,
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

static PREAD_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PREAD_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PREAD_FAIL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `[exp-pf-stream]` の末尾へ足す pread の台帳 (発火していなければ空)。
pub fn pread_stats() -> String {
    let calls = PREAD_CALLS.load(std::sync::atomic::Ordering::Relaxed);
    let fail = PREAD_FAIL.load(std::sync::atomic::Ordering::Relaxed);
    if calls == 0 && fail == 0 {
        return String::new();
    }
    let mb = PREAD_BYTES.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
    format!(" pread_MB={mb:.1} pread_calls={calls} pread_fail={fail}")
}

/// pread の台帳を 0 に戻す。
pub fn pread_stats_reset() {
    for c in [&PREAD_BYTES, &PREAD_CALLS, &PREAD_FAIL] {
        c.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------
// task 530: ステージング写し (pinned へ pread) の切り分け
// ---------------------------------------------------------------------------
//
// 前提 (P514 §6 / P522 §6): UD の prefill は `copy_s` 43.5 GB / 14 s = 3.0 GB/s
// で、そのうちディスクから来るのは 17 GB (`io_read_MB`) = 実効 1.2 GB/s。
// task 325 で同じ経路が 5.8-6.2 GB/s 出ていた。この差を次の 4 点で割る:
//
// (a) `DENNO_PF_PREAD_KB` を下げる (既存ゲート、コード変更なし)
// (b) 同時に飛ぶ pread の本数 (`DENNO_PF_PREAD_THREADS`、既存ゲート)
// (c) 整列した内側だけ O_DIRECT で読む (`DENNO_PF_PREAD_ODIRECT`、既定 off)
//     — **bounce 無し**。dst (pinned の中) とファイル位置の両方が 4 KiB に
//     整列している区間だけが対象。整列の食い違いで 1 バイトも対象に
//     ならないことがあるので、`od_win_MB` で「対象になった量」を数える。
// (d) page cache ヒットとディスク読みが **1 グループの中で直列化するか**。
//     グループは barrier (全タスク完了まで H2D を積まない) なので、最後の
//     1 本がディスク待ちだと 31 本が遊ぶ。予測は `mincore(2)` (mmap の
//     ページが page cache に載っているか、フォールトせずに分かる)。
//     `nc_hit_MB` / `grp_*` で「ミスを含むグループの時間」と「含まない
//     グループの時間」を別々に積む。

/// `DENNO_PF_PREAD_NC_FIRST`: グループ内で **page cache に載っていない区間を
/// 先に** 並べる。rayon は先頭から取り合うので、外側 (ディスク) の I/O が
/// 先に全部並んで走り、ヒットの写しがその後ろに回る。**バイト列は変えない**
/// (同じ区間を同じ場所へ写す。順序だけ)。
pub const NC_FIRST_ENV: &str = "DENNO_PF_PREAD_NC_FIRST";

/// [`NC_FIRST_ENV`] の既定値 (off)。
pub const DEFAULT_NC_FIRST: bool = false;

/// [`NC_FIRST_ENV`] の解釈 (純関数)。未設定・空は既定、`1` 系だけ真。
pub fn nc_first_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim).filter(|s| !s.is_empty()) {
        None => DEFAULT_NC_FIRST,
        Some(s) => matches!(
            s.to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        ),
    }
}

/// [`NC_FIRST_ENV`] が有効か (プロセスで 1 回だけ env を読む)。
pub fn nc_first_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| nc_first_from_value(std::env::var(NC_FIRST_ENV).ok().as_deref()))
}

/// `DENNO_PF_NC`: 常駐の予測 (mincore) を計器として回すか。**既定 on**
/// (診断専用、数値経路は変えない)。1 リクエストあたり区間数ぶんの
/// `mincore(2)` が増える (3,826 で約 4.5 万回)。
pub const NC_ENV: &str = "DENNO_PF_NC";

/// [`NC_ENV`] の既定値 (**off**)。task 530 の切り分けでは on で回した
/// (3,826 で 45,000 回の `mincore(2)` = 約 330 ms、`copy_s` の 2-3%)。
/// 計器なので採否の判断が済んだら既定 off に戻す。
pub const DEFAULT_NC: bool = false;

/// [`NC_ENV`] の解釈 (純関数)。未設定・空・解析不能は既定 (off)、
/// `1` 系だけ真、`0` 系は偽。
pub fn nc_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        Some(s) => match s.to_ascii_lowercase().as_str() {
            "1" | "on" | "true" | "yes" => true,
            "0" | "off" | "false" | "no" => false,
            _ => DEFAULT_NC,
        },
        None => DEFAULT_NC,
    }
}

/// [`NC_ENV`] が有効か (プロセスで 1 回だけ env を読む)。
pub fn nc_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| nc_from_value(std::env::var(NC_ENV).ok().as_deref()))
}

/// `DENNO_PF_PREAD_ODIRECT`: 整列した内側を `O_DIRECT` で読む。既定 off。
pub const ODIRECT_ENV: &str = "DENNO_PF_PREAD_ODIRECT";

/// [`ODIRECT_ENV`] の既定値 (off)。
pub const DEFAULT_ODIRECT: bool = false;

/// [`ODIRECT_ENV`] の解釈 (純関数)。未設定・空は既定、`1` 系だけ真。
pub fn odirect_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim).filter(|s| !s.is_empty()) {
        None => DEFAULT_ODIRECT,
        Some(s) => matches!(
            s.to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        ),
    }
}

/// [`ODIRECT_ENV`] が有効か (プロセスで 1 回だけ env を読む)。
pub fn odirect_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| odirect_from_value(std::env::var(ODIRECT_ENV).ok().as_deref()))
}

/// O_DIRECT の整列 (Linux のブロックは 512 でも、ページ単位の方が安全)。
pub const ODIRECT_ALIGN: usize = 4096;

/// `(dst, at, len)` のうち、**dst 側もファイル側も** `align` に整列している
/// 最大の内側区間 `(delta, n)` を返す。両方を同時に整列できないときは `None`
/// (= O_DIRECT は 1 バイトも使えない)。
///
/// bounce を作らないための条件がそのままここに出る: `dst + delta` と
/// `at + delta` が同じ `align` 境界に来るのは、`dst` と `at` が `align` を
/// 法として同じときだけ。
pub fn odirect_window(dst: usize, at: u64, len: usize, align: usize) -> Option<(usize, usize)> {
    if len == 0 || align == 0 || !align.is_power_of_two() {
        return None;
    }
    let m = align - 1;
    if (dst & m) != ((at as usize) & m) {
        return None;
    }
    let delta = (align - (dst & m)) & m;
    if delta >= len {
        return None;
    }
    let n = ((len - delta) / align) * align;
    if n == 0 {
        None
    } else {
        Some((delta, n))
    }
}

/// task 546: `DENNO_PF_PREAD_ODIRECT_BOUNCE`: **page cache に載っていない**
/// 区間だけ `O_DIRECT` + 整列バウンスで読む (page cache を経由しない)。既定 off。
///
/// # なぜ要るか (task 546 の fresh profile、3,826 cold)
///
/// `[exp-pf-stream] copy_s=9.19 s` / `up_MB=43586` / `pread_MB=43640` /
/// `[exp-ram-probe] io_read_MB=20707` = pread した 43.6 GB のうち 20.7 GB が
/// ディスク。**残り 22.9 GB は page cache から**来ているので、全部を
/// `O_DIRECT` にしてはいけない (page cache のヒットを捨てて全部ディスクになる)。
///
/// # 何をするか
///
/// `mincore(2)` で「載っていない」と分かった区間だけ、`O_DIRECT` の読み口から
/// 4096 に整列した広さ (`od_bounce_shape`) で thread-local のバウンスへ読み、
/// 必要な内側を `dst` へ写す。page cache を経由しないので
/// (a) ディスクの読みが page cache への write と readahead を伴わない、
/// (b) 読んだ 20 GB が常駐 (49-51 GB) を追い出さない、の 2 点を狙う。
/// 値は 1 バイトも変わらない (同じバイトを同じ場所へ書く)。
pub const ODB_ENV: &str = "DENNO_PF_PREAD_ODIRECT_BOUNCE";

/// [`ODB_ENV`] の既定値 (**on**、task 546 で採った)。
///
/// lab t546b (UD-Q4_K_XL、depth8k、2 ラウンド同順): 3,826 cold が
/// b 10,220 / 9,401 ms -> odb **9,197 / 8,730** (**-8.6 / -7.1%**)、
/// `copy_s` 8.80 / 8.00 -> **7.79 / 7.37**、ディスクの実効 2.19 -> 2.48 GB/s。
/// 14k cold は 13,690 -> 12,140 (-11.3%、1 サンプル)。decode は不変、
/// 既定モデルは `src` を持たないので不活性 (`odb_MB` が出ない)。
pub const DEFAULT_ODB: bool = true;

/// [`ODB_ENV`] の解釈 (純関数)。明示的な真値だけ on。
pub fn odb_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        Some(s) => match s.to_ascii_lowercase().as_str() {
            "1" | "on" | "true" | "yes" => true,
            "0" | "off" | "false" | "no" => false,
            _ => DEFAULT_ODB,
        },
        None => DEFAULT_ODB,
    }
}

/// [`ODB_ENV`] が有効か (プロセスで 1 回だけ env を読む)。
pub fn odb_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| odb_from_value(std::env::var(ODB_ENV).ok().as_deref()))
}

/// `(off, len)` を `align` 単位へ広げた `(start, total, delta)` を返す。
///
/// `start` は `off` を align へ切り下げたファイル位置、`total` は align の倍数の
/// 読み幅、`delta` は読み取ったバウンスの先頭から `dst` へ写す位置。
/// `off + len <= start + total` は常に成り立つ。
pub fn od_bounce_shape(off: u64, len: usize, align: usize) -> Option<(u64, usize, usize)> {
    if len == 0 || align == 0 || !align.is_power_of_two() {
        return None;
    }
    let m = (align - 1) as u64;
    let start = off & !m;
    let delta = (off - start) as usize;
    let total = (delta + len).div_ceil(align) * align;
    Some((start, total, delta))
}

static ODB_MB: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ODB_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ODB_SKIP_MB: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ODB_FAIL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ODB_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// task 546: バウンス経由で読んだ量 / 常駐なので buffered に回した量 / 失敗 / 時間。
pub fn note_odb(read_bytes: usize, skip_bytes: usize, fail: usize, ns: u64) {
    let o = std::sync::atomic::Ordering::Relaxed;
    if read_bytes > 0 {
        ODB_MB.fetch_add(read_bytes as u64, o);
        ODB_N.fetch_add(1, o);
    }
    ODB_SKIP_MB.fetch_add(skip_bytes as u64, o);
    ODB_FAIL.fetch_add(fail as u64, o);
    ODB_NS.fetch_add(ns, o);
}

/// task 546: `[exp-pf-stream]` の末尾へ足すバウンス経路の台帳 (発火が無ければ空)。
pub fn odb_stats() -> String {
    let o = std::sync::atomic::Ordering::Relaxed;
    let n = ODB_N.load(o);
    let fail = ODB_FAIL.load(o);
    if n == 0 && fail == 0 {
        return String::new();
    }
    format!(
        " odb_MB={:.1} odb_n={n} odb_skip_MB={:.1} odb_fail={fail} odb_ms={:.1}",
        ODB_MB.load(o) as f64 / 1e6,
        ODB_SKIP_MB.load(o) as f64 / 1e6,
        ODB_NS.load(o) as f64 / 1e6,
    )
}

/// task 546: バウンス経路の台帳を 0 に戻す。
pub fn odb_stats_reset() {
    let o = std::sync::atomic::Ordering::Relaxed;
    for c in [&ODB_MB, &ODB_N, &ODB_SKIP_MB, &ODB_FAIL, &ODB_NS] {
        c.store(0, o);
    }
}

thread_local! {
    /// task 546: O_DIRECT のバウンス (スレッドごとに 1 枚、足りなければ伸ばす)。
    static ODB_BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// task 546: `part` の `off` から `len` バイトを **O_DIRECT** + 整列バウンスで
/// `dst` へ読む。成功したら true。失敗 (読み口が無い / 短読み / エラー) は false で、
/// 呼び出し側は buffered の pread へ落ちる (部分的な書き込みは上書きされる)。
///
/// # Safety
/// `dst` は `len` バイト以上書けること。
pub unsafe fn read_part_ptr_od_bounce(part: u32, off: u64, dst: *mut u8, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    let Some(Some(f)) = PARTS_OD.get().and_then(|v| v.get(part as usize)) else {
        note_odb(0, 0, 1, 0);
        return false;
    };
    let Some((start, total, delta)) = od_bounce_shape(off, len, ODIRECT_ALIGN) else {
        note_odb(0, 0, 1, 0);
        return false;
    };
    let t = std::time::Instant::now();
    let ok = ODB_BUF.with(|cell| {
        let mut v = cell.borrow_mut();
        // 4096 に整列した先頭を切り出すので、余白を 1 ページぶん足す。
        if v.len() < total + ODIRECT_ALIGN {
            v.resize(total + ODIRECT_ALIGN, 0);
        }
        let base = v.as_mut_ptr() as usize;
        let a = (base + ODIRECT_ALIGN - 1) & !(ODIRECT_ALIGN - 1);
        // SAFETY: `a .. a + total` は `v` の中 (余白を足してある)。
        let buf = std::slice::from_raw_parts_mut(a as *mut u8, total);
        #[cfg(unix)]
        {
            if read_full(f, start, buf).is_err() {
                return false;
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (f, start, buf);
            return false;
        }
        // SAFETY: `delta + len <= total` (od_bounce_shape の契約)。dst は len 以上。
        std::ptr::copy_nonoverlapping(buf.as_ptr().add(delta), dst, len);
        true
    });
    let ns = t.elapsed().as_nanos() as u64;
    if ok {
        note_odb(len, 0, 0, ns);
    } else {
        note_odb(0, 0, 1, ns);
    }
    ok
}

/// `flags[i] == false` (= page cache に載っていない) を先に、`true` を後に
/// 並べた添字の列。どちらの側も元の順を保つ (安定)。
pub fn nc_first_order(flags: &[bool]) -> Vec<usize> {
    let mut out = Vec::with_capacity(flags.len());
    out.extend(flags.iter().enumerate().filter(|(_, &f)| !f).map(|(i, _)| i));
    out.extend(flags.iter().enumerate().filter(|(_, &f)| f).map(|(i, _)| i));
    out
}

/// `ptr` から `len` バイトの範囲のページが **全部 page cache に載っているか**。
/// `Some(false)` = 1 ページでも載っていない (読むとディスクへ行く)。
/// `None` = 判定できない (非 unix / `mincore(2)` が失敗)。
///
/// # Safety
/// `ptr` は `len` バイト以上 mapped な領域の先頭であること (mmap の一部でよい。
/// ページ境界へ切り下げて問い合わせる)。
pub unsafe fn range_resident(ptr: usize, len: usize) -> Option<bool> {
    if len == 0 {
        return Some(true);
    }
    #[cfg(unix)]
    {
        const PAGE: usize = 4096;
        let start = ptr & !(PAGE - 1);
        let end = (ptr + len + PAGE - 1) & !(PAGE - 1);
        let n = end - start;
        let pages = n / PAGE;
        let mut vec = vec![0u8; pages];
        #[link(name = "c")]
        extern "C" {
            fn mincore(addr: *mut std::ffi::c_void, length: usize, vec: *mut u8) -> i32;
        }
        if mincore(start as *mut std::ffi::c_void, n, vec.as_mut_ptr()) != 0 {
            return None;
        }
        Some(vec.iter().all(|&b| b & 1 != 0))
    }
    #[cfg(not(unix))]
    {
        let _ = (ptr, len);
        None
    }
}

static NC_JUDGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static NC_MISS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static NC_MISS_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static NC_UNKNOWN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static NC_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GRP_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GRP_MISS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GRP_MISS_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GRP_HIT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static OD_WIN_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static OD_WIN_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static OD_OK_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static OD_FAIL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static NC_ORD_GRPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static NC_ORD_MOVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
// task 538: ディスク読みの**同時本数** (バリアの中で何本飛んでいるか)。
// 写しの壁がディスク律速なら、これは「1 グループ (= 1 回の写し) に
// 何本入っているか」で決まる。増やす手 (チャンクを広げる / 本数を増やす /
// 2 グループを重ねる) の効果を、緑ではなくこの数字で数える。
static RD_LIVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static RD_MAX: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static RD_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static RD_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// 常駐の予測を 1 グループぶん積む。`ns` は判定にかかった時間。
pub fn note_range_residency(judged: usize, miss: usize, miss_bytes: usize, unknown: usize, ns: u64) {
    let o = std::sync::atomic::Ordering::Relaxed;
    NC_JUDGED.fetch_add(judged as u64, o);
    NC_MISS.fetch_add(miss as u64, o);
    NC_MISS_BYTES.fetch_add(miss_bytes as u64, o);
    NC_UNKNOWN.fetch_add(unknown as u64, o);
    NC_NS.fetch_add(ns, o);
}

/// 1 グループ (1 回の `pf_copy_into_pin`) の時間を、ディスク読みを含むかで分ける。
pub fn note_staging_group(miss_bytes: usize, ns: u64) {
    let o = std::sync::atomic::Ordering::Relaxed;
    GRP_N.fetch_add(1, o);
    if miss_bytes > 0 {
        GRP_MISS.fetch_add(1, o);
        GRP_MISS_NS.fetch_add(ns, o);
    } else {
        GRP_HIT_NS.fetch_add(ns, o);
    }
}

/// 並べ替えが何本動かしたか (ゲートが発火した証拠)。
pub fn note_nc_order(moved: usize) {
    let o = std::sync::atomic::Ordering::Relaxed;
    NC_ORD_GRPS.fetch_add(1, o);
    NC_ORD_MOVED.fetch_add(moved as u64, o);
}

/// task 538: ディスク読み (pread) を 1 本始める。同時本数の最大を更新する。
pub fn note_rd_enter(len: usize) {
    let o = std::sync::atomic::Ordering::Relaxed;
    let n = RD_LIVE.fetch_add(1, o) + 1;
    RD_MAX.fetch_max(n, o);
    RD_N.fetch_add(1, o);
    RD_BYTES.fetch_add(len as u64, o);
}

/// task 538: ディスク読みを 1 本終える。
pub fn note_rd_leave() {
    RD_LIVE.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
}

/// task 538: 同時本数の台帳 (診断用)。`[exp-pf-stream]` の末尾に足す。
pub fn rd_stats() -> String {
    let o = std::sync::atomic::Ordering::Relaxed;
    if RD_N.load(o) == 0 {
        return String::new();
    }
    format!(
        " rd_n={} rd_MB={:.1} rd_max={}",
        RD_N.load(o),
        RD_BYTES.load(o) as f64 / 1e6,
        RD_MAX.load(o),
    )
}

/// task 538: 同時本数の台帳を 0 に戻す。
pub fn rd_stats_reset() {
    let o = std::sync::atomic::Ordering::Relaxed;
    for c in [&RD_LIVE, &RD_MAX, &RD_N, &RD_BYTES] {
        c.store(0, o);
    }
}

/// O_DIRECT の窓がどれだけ取れたか / 実際に読めたか。
pub fn note_odirect(win_bytes: usize, win_calls: usize, ok_bytes: usize, fail: usize) {
    let o = std::sync::atomic::Ordering::Relaxed;
    OD_WIN_BYTES.fetch_add(win_bytes as u64, o);
    OD_WIN_CALLS.fetch_add(win_calls as u64, o);
    OD_OK_BYTES.fetch_add(ok_bytes as u64, o);
    OD_FAIL.fetch_add(fail as u64, o);
}

/// `[exp-pf-stream]` の末尾へ足す、写しの切り分けの台帳。
pub fn staging_stats() -> String {
    let o = std::sync::atomic::Ordering::Relaxed;
    let judged = NC_JUDGED.load(o);
    let grp = GRP_N.load(o);
    if judged == 0 && grp == 0 {
        return String::new();
    }
    let miss_mb = NC_MISS_BYTES.load(o) as f64 / 1e6;
    let od_win = OD_WIN_BYTES.load(o) as f64 / 1e6;
    format!(
        " nc_judged={judged} nc_miss={} nc_miss_MB={miss_mb:.1} nc_unknown={} nc_ms={:.1} \
         grp={grp} grp_miss={} grp_miss_s={:.2} grp_hit_s={:.2} \
         nc_ord_grps={} nc_ord_moved={} \
         od_win_MB={od_win:.1} od_win_calls={} od_ok_MB={:.1} od_fail={}",
        NC_MISS.load(o),
        NC_UNKNOWN.load(o),
        NC_NS.load(o) as f64 / 1e6,
        GRP_MISS.load(o),
        GRP_MISS_NS.load(o) as f64 / 1e9,
        GRP_HIT_NS.load(o) as f64 / 1e9,
        NC_ORD_GRPS.load(o),
        NC_ORD_MOVED.load(o),
        OD_WIN_CALLS.load(o),
        OD_OK_BYTES.load(o) as f64 / 1e6,
        OD_FAIL.load(o),
    )
}

/// 写しの切り分けの台帳を 0 に戻す。
pub fn staging_stats_reset() {
    let o = std::sync::atomic::Ordering::Relaxed;
    for c in [
        &NC_JUDGED,
        &NC_MISS,
        &NC_MISS_BYTES,
        &NC_UNKNOWN,
        &NC_NS,
        &GRP_N,
        &GRP_MISS,
        &GRP_MISS_NS,
        &GRP_HIT_NS,
        &OD_WIN_BYTES,
        &OD_WIN_CALLS,
        &OD_OK_BYTES,
        &OD_FAIL,
        &NC_ORD_GRPS,
        &NC_ORD_MOVED,
    ] {
        c.store(0, o);
    }
}

// ---------------------------------------------------------------------------
// task 522: 読みの「形」の台帳 (区間の数 / 隙間の分布 / 覆う範囲)
// ---------------------------------------------------------------------------

static RANGE_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static RANGE_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static RANGE_SPAN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GAP_EQ0: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GAP_LE64K: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GAP_LE256K: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GAP_LE1M: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GAP_GT1M: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// 隣り合う区間の隙間 (バイト) を 5 つの階級へ振る (純関数、0 = 隙間なし)。
pub fn gap_bucket(gap: u64) -> usize {
    match gap {
        0 => 0,
        g if g <= 64 << 10 => 1,
        g if g <= 256 << 10 => 2,
        g if g <= 1 << 20 => 3,
        _ => 4,
    }
}

/// `DENNO_PF_RANGE_LEDGER=0`: 読み区間の形の台帳 (task 522) を止める。
///
/// 既定 on。1 グループあたり数十個の区間を並べ替えて隙間を数えるだけで、
/// 読みの計画には触らない (診断専用)。オフにすると `rn=` の欄が消える。
pub const RANGE_LEDGER_ENV: &str = "DENNO_PF_RANGE_LEDGER";

/// [`RANGE_LEDGER_ENV`] の既定値 (on)。
pub const DEFAULT_RANGE_LEDGER: bool = true;

/// [`RANGE_LEDGER_ENV`] の解釈 (純関数)。未設定は既定 (on)、`0` 系だけが偽。
pub fn range_ledger_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        None | Some("") => DEFAULT_RANGE_LEDGER,
        Some(s) => match s.to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" => false,
            "1" | "on" | "true" | "yes" => true,
            _ => DEFAULT_RANGE_LEDGER,
        },
    }
}

/// 読み区間の台帳を積むか (プロセスで 1 回だけ env を読む)。
pub fn range_ledger_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| range_ledger_from_value(std::env::var(RANGE_LEDGER_ENV).ok().as_deref()))
}

/// `DENNO_PF_PREAD_MERGE=1`: 隣り合う読み区間を 1 本の pread へ畳む (task 522)。
///
/// 畳む条件は **pinned 側もファイル側も連続**していること:
/// `dst_a + len_a == dst_b` かつ `part_a == part_b` かつ `off_a + len_a == off_b`。
/// どちらかが途切れていれば畳まない (読むバイトも書く位置も 1 バイトも変わらない)。
/// 要求が大きくなるので、ディスクが 1 MB より大きい塊で速いときに効く。
///
/// task 550: ミス側が O_DIRECT (既定 on) になった後の UD-Q4_K_XL で
/// **再挑戦して棄却** (lab t550a。t522 の +48% は buffered 固有の
/// 「大きい pread がカーネル内で直列化する」せいだという仮説を潰す試験)。
/// 併合 + `DENNO_PF_PREAD_KB=4096` は 1 本の平均 0.79 → **2.24 MB**、
/// pread 26,792 → 7,970 本になったが、3,826 cold は base 10.51 / 8.56 に対し
/// **12.41 / 11.09 s**、14k は 13.77 → **16.41 s** (2 ラウンド同じ向き)。
/// 併合だけ (`PREAD_KB=1024`) は 9.93 / 9.19 と base 同等。page cache を
/// 汚さない O_DIRECT でも大きい読みは負ける = 律速は読みの形ではなく
/// 同時発行数 (t522 §6(a) の側)。
pub const PREAD_MERGE_ENV: &str = "DENNO_PF_PREAD_MERGE";

/// [`PREAD_MERGE_ENV`] の既定値 (off)。
pub const DEFAULT_PREAD_MERGE: bool = false;

/// [`PREAD_MERGE_ENV`] の解釈 (純関数)。未設定は既定 (off)、`1` 系だけが真。
pub fn pread_merge_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        None | Some("") => DEFAULT_PREAD_MERGE,
        Some(s) => matches!(
            s.to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        ),
    }
}

/// 隣接区間の併合を行うか (プロセスで 1 回だけ env を読む)。
pub fn pread_merge_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| pread_merge_from_value(std::env::var(PREAD_MERGE_ENV).ok().as_deref()))
}

/// `(pinned オフセット, パート, 絶対オフセット, 長さ, mmap のポインタ)` の列を、
/// **両側が連続**する隣どうしで 1 本に畳む (純関数)。戻り値は畳んだ回数。
///
/// 読むバイト列と書く位置は 1 バイトも変えない (1 本の `pread` が 2 本の
/// `pread` と同じ範囲を同じ場所へ書くだけ)。読めなかったときの memcpy の
/// 転送元 (`ptr`) は先頭の区間のものを残す。
pub fn merge_adjacent_runs(runs: &mut Vec<(usize, u32, u64, usize, usize)>) -> usize {
    if runs.len() < 2 {
        return 0;
    }
    let mut merged = 0usize;
    let mut w = 0usize;
    for r in 1..runs.len() {
        let (d0, p0, o0, l0, ptr0) = runs[w];
        let (d1, p1, o1, l1, _) = runs[r];
        if p0 == p1 && d0 + l0 == d1 && o0 + (l0 as u64) == o1 {
            runs[w] = (d0, p0, o0, l0 + l1, ptr0);
            merged += 1;
        } else {
            w += 1;
            runs[w] = runs[r];
        }
    }
    runs.truncate(w + 1);
    merged
}

/// `DENNO_PF_PIN_FILE_ORDER=1`: pinned の置き場所を**ファイルのオフセット順**に
/// 並べる (task 522、既定 off)。
///
/// 既定は「expert の順 x gate/up/down」で、隣り合う区間がファイル上でも隣とは
/// 限らない (gate の次は同じ expert の up だが、ファイルでは gate テンソルの
/// 次の expert が続く)。ファイル順に詰めると、同じテンソルの中で expert が
/// 連続している区間が pinned 側でも連続になり、[`merge_adjacent_runs`] で
/// 1 本の pread に畳める (要求が大きいほどディスクが速い)。
///
/// デバイスへ渡るバイト列は同じで、置き場所の順序だけが変わる。
pub const PIN_FILE_ORDER_ENV: &str = "DENNO_PF_PIN_FILE_ORDER";

/// [`PIN_FILE_ORDER_ENV`] の既定値 (off)。
pub const DEFAULT_PIN_FILE_ORDER: bool = false;

/// [`PIN_FILE_ORDER_ENV`] の解釈 (純関数)。未設定は既定 (off)、`1` 系だけが真。
pub fn pin_file_order_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        None | Some("") => DEFAULT_PIN_FILE_ORDER,
        Some(s) => matches!(
            s.to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        ),
    }
}

/// 置き場所をファイル順に詰めるか (プロセスで 1 回だけ env を読む)。
pub fn pin_file_order_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| pin_file_order_from_value(std::env::var(PIN_FILE_ORDER_ENV).ok().as_deref()))
}

/// `(expert, tensor)` の並べ方を返す (純関数)。
///
/// `src` は expert ごとの 3 テンソルの (パート, 絶対オフセット)。ファイル位置を
/// 持つもの (= mmap/pread 経路) を **(パート, オフセット) 昇順**で先に置き、
/// ファイル位置を持たないもの (RAM tier) は元の順のまま後ろへ回す。
pub fn pin_order(src: &[Option<[(u32, u64); 3]>]) -> Vec<(usize, usize)> {
    let mut ord: Vec<(usize, usize)> = (0..src.len())
        .flat_map(|i| (0..3).map(move |m| (i, m)))
        .collect();
    ord.sort_by_key(|&(i, m)| match src.get(i).copied().flatten() {
        Some(s) => (0u8, s[m].0, s[m].1),
        None => (1u8, 0, 0),
    });
    ord
}

/// 1 グループぶんの読み区間 `(パート, 絶対オフセット, 長さ)` を台帳へ積む。
///
/// 区間は**同じグループ (= 1 回の MoE 呼び出し)** の中で並べ替えて、隣との
/// 隙間を数える。「隙間が小さい = まとめて読める」の証拠になる。
/// 入力はそのまま (順序を変えない) — 呼び出し側は読みの計画に使っている。
pub fn note_read_ranges(ranges: &[(u32, u64, usize)]) {
    if ranges.is_empty() {
        return;
    }
    let mut v: Vec<(u32, u64, u64)> = ranges.iter().map(|&(p, o, l)| (p, o, l as u64)).collect();
    v.sort_unstable();
    let mut bytes = 0u64;
    let mut i = 0usize;
    while i < v.len() {
        let part = v[i].0;
        let start = v[i].1;
        let mut end = v[i].1.saturating_add(v[i].2);
        bytes = bytes.saturating_add(v[i].2);
        let mut j = i + 1;
        while j < v.len() && v[j].0 == part {
            let (o, l) = (v[j].1, v[j].2);
            bytes = bytes.saturating_add(l);
            if o > end {
                let b = &[
                    &GAP_EQ0,
                    &GAP_LE64K,
                    &GAP_LE256K,
                    &GAP_LE1M,
                    &GAP_GT1M,
                ][gap_bucket(o - end)];
                b.fetch_add(1, Ordering::Relaxed);
            } else if o == end {
                GAP_EQ0.fetch_add(1, Ordering::Relaxed);
            }
            end = end.max(o.saturating_add(l));
            j += 1;
        }
        RANGE_SPAN.fetch_add(end.saturating_sub(start), Ordering::Relaxed);
        i = j;
    }
    RANGE_N.fetch_add(ranges.len() as u64, Ordering::Relaxed);
    RANGE_BYTES.fetch_add(bytes, Ordering::Relaxed);
}

/// `[exp-pf-stream]` の末尾へ足す、読み区間の形の台帳。
///
/// `n` = 区間の数 (≒ pread の回数)、`MB` = 要求バイト、`span_MB` = 区間が
/// 覆う範囲 (隙間込み)、`gap0/64k/256k/1m/gt` = 隣接区間の隙間の階級別の数。
pub fn range_stats() -> String {
    let n = RANGE_N.load(Ordering::Relaxed);
    if n == 0 {
        return String::new();
    }
    let mb = RANGE_BYTES.load(Ordering::Relaxed) as f64 / 1e6;
    let span = RANGE_SPAN.load(Ordering::Relaxed) as f64 / 1e6;
    format!(
        " rn={n} rMB={mb:.1} rspan_MB={span:.1} gap0={} gap64k={} gap256k={} gap1m={} gapgt={}",
        GAP_EQ0.load(Ordering::Relaxed),
        GAP_LE64K.load(Ordering::Relaxed),
        GAP_LE256K.load(Ordering::Relaxed),
        GAP_LE1M.load(Ordering::Relaxed),
        GAP_GT1M.load(Ordering::Relaxed),
    )
}

/// 読み区間の台帳を 0 に戻す。
pub fn range_stats_reset() {
    for c in [
        &RANGE_N,
        &RANGE_BYTES,
        &RANGE_SPAN,
        &GAP_EQ0,
        &GAP_LE64K,
        &GAP_LE256K,
        &GAP_LE1M,
        &GAP_GT1M,
    ] {
        c.store(0, Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------
// task 522: ディスクの素の速さを測る (`DENNO_DISK_PROBE=1`、既定 off)
// ---------------------------------------------------------------------------

/// `DENNO_DISK_PROBE=1`: モデル読み込みの直後に、GGUF のパートを
/// 「ブロック長 x 同時本数 x 順序 x (buffered / O_DIRECT)」で読んで GB/s を出す。
///
/// expert の読みは 1 本あたり 0.9-1.2 MB のランダムな pread なので、
/// **同じ形 (scatter) と素直な順序 (seq) の両方**を測る。ページキャッシュの
/// 影響を避けるため、条件ごとに**別の窓**を読む。
///
/// 出力は `[disk-probe] ...` の 1 行/条件 + 最後に `best=`。
pub const DISK_PROBE_ENV: &str = "DENNO_DISK_PROBE";

/// [`DISK_PROBE_ENV`] の解釈 (純関数)。既定 off、`1` 系だけが真。
pub fn disk_probe_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        None | Some("") => false,
        Some(s) => matches!(
            s.to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        ),
    }
}

/// プローブを走らせるか (プロセスで 1 回だけ env を読む)。
pub fn disk_probe_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| disk_probe_from_value(std::env::var(DISK_PROBE_ENV).ok().as_deref()))
}

/// 読み方 (バッファ経由 / ページキャッシュを迂回)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiskMode {
    Buffered,
    Direct,
}

impl DiskMode {
    pub fn name(self) -> &'static str {
        match self {
            DiskMode::Buffered => "buf",
            DiskMode::Direct => "odirect",
        }
    }
}

/// プローブの 1 条件。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiskProbeCfg {
    pub mode: DiskMode,
    pub blk: usize,
    pub threads: usize,
    /// true = expert のように飛び飛びに読む、false = 昇順。
    pub scatter: bool,
}

impl DiskProbeCfg {
    pub fn label(&self) -> String {
        format!(
            "{} blk_KB={} threads={} order={}",
            self.mode.name(),
            self.blk >> 10,
            self.threads,
            if self.scatter { "scatter" } else { "seq" }
        )
    }
}

/// 条件の表 (純関数)。expert の実形 (1 MB 前後) と、より大きい塊を比べる。
pub fn disk_probe_plan() -> Vec<DiskProbeCfg> {
    const M: usize = 1 << 20;
    let mut v = Vec::new();
    for mode in [DiskMode::Buffered, DiskMode::Direct] {
        for &blk in &[M, 2 * M, 4 * M, 16 * M] {
            for &threads in &[1usize, 8, 32] {
                v.push(DiskProbeCfg {
                    mode,
                    blk,
                    threads,
                    scatter: threads > 1,
                });
            }
        }
    }
    v
}

/// 条件 `idx` が読む窓の開始位置 (純関数)。条件ごとに別の 1 GiB 窓。
///
/// 窓は 1 GiB + 256 MiB の間隔で並べ、ファイルの終端を超えるなら `None`。
pub fn disk_probe_window(idx: usize, window: usize, file_len: u64) -> Option<u64> {
    let stride = (window + (256 << 20)) as u64;
    let base = (idx as u64 + 1).saturating_mul(stride);
    if base.saturating_add(window as u64) <= file_len {
        Some(base)
    } else {
        None
    }
}

/// 4096 バイト境界に揃えた作業バッファ (O_DIRECT 用)。
struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
}

impl AlignedBuf {
    fn new(len: usize) -> Option<Self> {
        if len == 0 {
            return None;
        }
        let layout = std::alloc::Layout::from_size_align(len, 4096).ok()?;
        // SAFETY: 長さ > 0、align は 2 の冪。
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            None
        } else {
            Some(AlignedBuf { ptr, len })
        }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `new` で len バイト確保済み。
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if let Ok(layout) = std::alloc::Layout::from_size_align(self.len, 4096) {
            // SAFETY: `new` と同じ layout で確保した領域。
            unsafe { std::alloc::dealloc(self.ptr, layout) };
        }
    }
}

/// O_DIRECT で開く (Linux のみ。失敗したら `None` = 呼び出し側が buffered へ落とす)。
#[cfg(target_os = "linux")]
fn open_direct(path: &std::path::Path) -> Option<std::fs::File> {
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::io::FromRawFd;
    const O_RDONLY: i32 = 0;
    const O_DIRECT: i32 = 0o40000;
    extern "C" {
        fn open(path: *const std::os::raw::c_char, flags: i32, ...) -> i32;
    }
    let c = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    // SAFETY: NUL 終端のパスを渡すだけ。O_CREAT は付けないので第 3 引数は渡さない。
    let fd = unsafe { open(c.as_ptr(), O_RDONLY | O_DIRECT) };
    if fd < 0 {
        return None;
    }
    // SAFETY: `open` が返した fd の所有権を受け取る。
    Some(unsafe { std::fs::File::from_raw_fd(fd) })
}

#[cfg(not(target_os = "linux"))]
fn open_direct(_path: &std::path::Path) -> Option<std::fs::File> {
    None
}

/// ブロック `i` の順序を散らす (純関数)。`n` は 2 の冪。
///
/// 線形合同法 (`a ≡ 1 mod 4`, `c` 奇数) は `n` が 2 の冪なら全周期なので、
/// 0..n の置換になる (重複なし)。expert の選択のように飛び飛びの順序を作る。
pub fn scatter_perm(i: usize, n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    let mut x = i as u64;
    x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    (x as usize) % n
}

/// 1 条件を測る。戻り値 = (バイト, 秒)。
fn disk_probe_measure(
    file: &std::fs::File,
    base: u64,
    window: usize,
    cfg: DiskProbeCfg,
) -> std::io::Result<(usize, f64)> {
    use std::os::unix::fs::FileExt;
    let blk = cfg.blk;
    let nblk = (window / blk).max(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let err: Mutex<Option<std::io::Error>> = Mutex::new(None);
    let t0 = std::time::Instant::now();
    std::thread::scope(|s| {
        for _ in 0..cfg.threads.max(1) {
            s.spawn(|| {
                let mut buf = match AlignedBuf::new(blk) {
                    Some(b) => b,
                    None => return,
                };
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= nblk {
                        return;
                    }
                    let j = if cfg.scatter { scatter_perm(i, nblk) } else { i };
                    let off = base + (j as u64) * (blk as u64);
                    if let Err(e) = file.read_exact_at(buf.as_mut_slice(), off) {
                        let mut g = err.lock().unwrap();
                        if g.is_none() {
                            *g = Some(e);
                        }
                        return;
                    }
                }
            });
        }
    });
    let dt = t0.elapsed().as_secs_f64();
    if let Some(e) = err.lock().unwrap().take() {
        return Err(e);
    }
    Ok((nblk * blk, dt))
}

/// プローブ本体。最大のパート 1 本について条件表を回し、1 行/条件を出す。
///
/// 失敗しても**モデルの読み込みは続ける** (診断専用)。
pub fn run_disk_probe(paths: &[Option<std::path::PathBuf>]) {
    use std::os::unix::fs::FileExt;
    let mut best: Option<(String, f64)> = None;
    for (pi, p) in paths.iter().enumerate() {
        let Some(p) = p.as_ref() else { continue };
        let Ok(f) = std::fs::File::open(p) else { continue };
        let Ok(md) = f.metadata() else { continue };
        let len = md.len();
        if len < (3u64 << 30) {
            continue;
        }
        eprintln!(
            "[disk-probe] part={pi} path={} size_GB={:.1}",
            p.display(),
            len as f64 / 1e9
        );
        let plan = disk_probe_plan();
        let window = 512usize << 20;
        for (idx, cfg) in plan.iter().enumerate() {
            let Some(base) = disk_probe_window(idx, window, len) else {
                continue;
            };
            let file = match cfg.mode {
                DiskMode::Buffered => Some(std::fs::File::open(p)),
                DiskMode::Direct => open_direct(p).map(Ok),
            };
            let Some(Ok(file)) = file else {
                eprintln!("[disk-probe] {} -> open 失敗 (skip)", cfg.label());
                continue;
            };
            match disk_probe_measure(&file, base, window, *cfg) {
                Ok((bytes, s)) if s > 0.0 => {
                    let gbs = bytes as f64 / 1e9 / s;
                    eprintln!(
                        "[disk-probe] {} MB={:.0} s={s:.3} GB/s={gbs:.2}",
                        cfg.label(),
                        bytes as f64 / 1e6
                    );
                    if best.as_ref().map(|(_, b)| gbs > *b).unwrap_or(true) {
                        best = Some((cfg.label(), gbs));
                    }
                }
                Ok((_, s)) => eprintln!("[disk-probe] {} -> s={s} (skip)", cfg.label()),
                Err(e) => eprintln!("[disk-probe] {} -> {e} (skip)", cfg.label()),
            }
        }
        // 最後に 1 回だけ、読み終わった窓の先頭 1 MiB を読み直して
        // 「ページキャッシュに載っている速さ」も出す (buffered のみ)。
        let w = 1usize << 20;
        if let Some(base) = disk_probe_window(0, w, len) {
            let mut buf = vec![0u8; w];
            let t0 = std::time::Instant::now();
            if f.read_exact_at(&mut buf, base).is_ok() {
                let s = t0.elapsed().as_secs_f64();
                if s > 0.0 {
                    eprintln!(
                        "[disk-probe] warm(buf, 1 MiB) s={s:.4} GB/s={:.1}",
                        w as f64 / 1e9 / s
                    );
                }
            }
        }
        break;
    }
    match best {
        Some((l, g)) => eprintln!("[disk-probe] best=\" {l} \" GB/s={g:.2}"),
        None => eprintln!("[disk-probe] 測定できた条件なし"),
    }
}

/// 先読みの台帳 (グループ数 / madvise したバイト / その時間)。
static RA_JOBS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static RA_GROUP_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static RA_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// 先読み 1 グループぶんを積む (診断用)。
pub fn note_ra_job(bytes: usize, ns: u64) {
    RA_JOBS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    RA_GROUP_BYTES.fetch_add(bytes as u64, std::sync::atomic::Ordering::Relaxed);
    RA_NS.fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
}

/// `[exp-pf-stream]` の末尾へ足す先読みの台帳 (発火していなければ空)。
///
/// task 325 の `DENNO_PF_RA_GROUPS` (ページキャッシュへ投げるだけ) 用。
/// task 474 の RAM の置き場は [`rc_stats`] が別に出す。
pub fn ra_head_stats() -> String {
    let jobs = RA_JOBS.load(std::sync::atomic::Ordering::Relaxed);
    if jobs == 0 {
        return String::new();
    }
    let mb = RA_GROUP_BYTES.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
    let s = RA_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9;
    format!(" ra_groups={jobs} ra_MB={mb:.1} ra_s={s:.2}")
}

/// 先読みの台帳を 0 に戻す。
pub fn ra_head_stats_reset() {
    for c in [&RA_JOBS, &RA_GROUP_BYTES, &RA_NS] {
        c.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}


/// `DENNO_PF_DMA_PROBE` の解釈 (純関数)。**明示的な真値だけ on**。
pub fn dma_probe_from_value(v: Option<&str>) -> bool { denno_telemetry::env_parse::bool_or(v, false) }

/// 素の H2D を測るか (プロセスで 1 回だけ env を読む)。
pub fn dma_probe_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| dma_probe_from_value(std::env::var(DMA_PROBE_ENV).ok().as_deref()))
}

/// 型 → カーネルのスロット (decode の `kernels_exp_iq` と同じ順)。
pub fn slot(ty: GgmlType) -> Option<usize> {
    if let Some(s) = crate::model::exp_iq::slot(ty) {
        return Some(s);
    }
    // task 309: K 系 (prefill のバッチ用。`DENNO_PF_EXP_K` で有効になる)。
    Some(match ty {
        GgmlType::Q4K => K_SLOT0,
        GgmlType::Q5K => K_SLOT0 + 1,
        GgmlType::Q6K => K_SLOT0 + 2,
        GgmlType::Q5_1 => K_SLOT0 + 3,
        GgmlType::Q8_0 => K_SLOT0 + 4,
        _ => return None,
    })
}

/// この型を m 行カーネルで読めるか。
pub fn supported(ty: GgmlType) -> bool {
    slot(ty).is_some()
}

/// 1 行あたりのバイト数。ブロックサイズで割り切れない k は `None`。
///
/// decode の [`crate::model::exp_iq::row_bytes`] と同じ式 (型の許可制は持たない)。
pub fn row_bytes(ty: GgmlType, k: usize) -> Option<usize> {
    let bs = ty.blck_size();
    let ts = ty.type_size();
    if bs == 0 || ts == 0 || k == 0 || !k.is_multiple_of(bs) {
        return None;
    }
    // task 4009: `(k/bs)*ts` は usize で溢れうる (F32 の k=usize::MAX など)。
    // 溢れは None。
    (k / bs).checked_mul(ts)
}

/// カーネル名 (`kernels_exp_iq_pf.cu` の `.visible .entry`)。
pub fn kernel_name(slot: usize) -> Option<&'static str> {
    Some(match slot {
        0 => "dno_exp_pf_iq2s",
        1 => "dno_exp_pf_iq3xxs",
        2 => "dno_exp_pf_iq3s",
        3 => "dno_exp_pf_iq4xs",
        4 => "dno_exp_pf_iq4nl",
        5 => "dno_exp_pf_q2_0",
        // task 309: K 系 (`kernels_exp_k_pf.cu`)。PTX は別モジュール。
        6 => "dno_exp_k_pf_q4k",
        7 => "dno_exp_k_pf_q5k",
        8 => "dno_exp_k_pf_q6k",
        9 => "dno_exp_k_pf_q5_1",
        10 => "dno_exp_k_pf_q8_0",
        _ => return None,
    })
}

/// silu カーネルの名前 (このモジュール専用。decode の silu とは別モジュール)。
pub const SILU_KERNEL: &str = "dno_exp_pf_silu_mul";

/// ヒット行の加重和カーネルの名前 (`od[t*e+i] = sum_j w[t*k+j] * h[row_j*e+i]`)。
///
/// これを GPU で回すことで、1 層あたりホストへ戻す量が「全行 × e」から
/// 「nt × e」になる (42 MB → 5.2 MB)。
pub const ACCUM_KERNEL: &str = "dno_exp_pf_accum";

/// 起動形。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PfLaunch {
    pub grid: (u32, u32, u32),
    pub block: (u32, u32, u32),
}

/// 層一括 m 行 GEMV の起動形 (純関数)。`None` = この形では起動しない。
///
/// block = 128 (4 warp)。1 block が受ける出力行数は型で違う ([`tile_of`])。
/// `n_out` がタイルで割り切れない形は起動しない (端数の行は CPU で計算する。
/// 実形は 640 と 2,560 でどちらも割り切れる)。grid.y = segment 数 (上限 65535)。
pub fn launch_plan(slot: usize, nseg: usize, n_out: usize) -> Option<PfLaunch> {
    if nseg == 0 || n_out == 0 || nseg > 65535 {
        return None;
    }
    let tile = tile_of(slot);
    if tile == 0 || !n_out.is_multiple_of(tile) {
        return None;
    }
    let tiles = n_out / tile;
    if tiles > 65535 {
        return None;
    }
    Some(PfLaunch {
        grid: (tiles as u32, nseg as u32, 1),
        block: ((32 * WARPS) as u32, 1, 1),
    })
}

// ---------------------------------------------------------------------------
// 層 1 回ぶんの segment 表 (GPU 無しで検証できる部分)
// ---------------------------------------------------------------------------

/// 1 層 1 チャンクぶんの segment 表。
///
/// `seg` は 4 語 × ヒット expert 数、`rows` は行数ぶんのトークン番号。
/// 行は expert index 昇順、expert の中はトークン昇順 (`by_expert` の順)。
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PfPlan {
    /// segment 表 (4 語 × nseg)
    pub seg: Vec<u32>,
    /// 行 → トークン番号
    pub rows: Vec<u32>,
    /// ヒットした expert の番号 (昇順)
    pub experts: Vec<usize>,
    /// 行の総数
    pub total_rows: usize,
}

impl PfPlan {
    /// segment 数。
    pub fn nseg(&self) -> usize {
        self.experts.len()
    }

    /// 1 行ぶんのトークン番号。
    pub fn token_of(&self, row: usize) -> u32 {
        self.rows[row]
    }
}

/// ヒットした expert だけの segment 表を作る (`pick[ei]` が true の expert)。
///
/// 行の並びは `by_expert` のまま (トークン昇順)。出力も同じ順に詰めるので、
/// `rows` の添字がそのまま出力行になる。
pub fn build_plan(by_expert: &[Vec<(usize, usize)>], pick: &[bool]) -> PfPlan {
    let mut plan = PfPlan::default();
    let mut off = 0usize;
    for (ei, picks) in by_expert.iter().enumerate() {
        if picks.is_empty() || !pick.get(ei).copied().unwrap_or(false) {
            continue;
        }
        plan.seg.push(picks.len() as u32);
        plan.seg.push(off as u32);
        plan.seg.push(0);
        plan.seg.push(0);
        plan.experts.push(ei);
        for &(t, _) in picks {
            plan.rows.push(t as u32);
        }
        off += picks.len();
    }
    plan.total_rows = off;
    plan
}

/// down 行列用の行表 (`act` は行が詰まっているので 0,1,2,...)。
pub fn identity_rows(n: usize) -> Vec<u32> {
    (0..n as u32).collect()
}

/// task 162: 行の加重和カーネルへ渡す行表 `prow[t * k + j]` = `h` の行番号。
///
/// `plan` は [`build_plan`] の結果。`pick` が false の expert は CPU に残るので、
/// その (t, j) は `u32::MAX` のまま返す。呼び出し側は重みを 0 にして
/// (`row_table_zero_slots`) 足し込みから外す。範囲外・重複があれば `None`。
pub fn row_table_partial(
    by_expert: &[Vec<(usize, usize)>],
    plan: &PfPlan,
    k: usize,
    nt: usize,
) -> Option<Vec<u32>> {
    if k == 0 || nt == 0 || plan.seg.len() != plan.experts.len() * 4 {
        return None;
    }
    let mut prow = vec![u32::MAX; nt * k];
    let mut seg = 0usize;
    for (ei, picks) in by_expert.iter().enumerate() {
        if picks.is_empty() {
            continue;
        }
        // plan は expert 昇順。i 番目の非空 expert が plan に無ければ CPU 側。
        if plan.experts.get(seg).copied() != Some(ei) {
            continue;
        }
        let off = plan.seg[seg * 4 + 1] as usize;
        for (idx, &(t, j)) in picks.iter().enumerate() {
            if t >= nt || j >= k {
                return None;
            }
            let wi = t * k + j;
            if prow[wi] != u32::MAX {
                return None;
            }
            prow[wi] = (off + idx) as u32;
        }
        seg += 1;
    }
    if seg != plan.experts.len() {
        return None;
    }
    Some(prow)
}

/// [`row_table_partial`] の**全行が載っている**版 (穴が 1 つでもあれば `None`)。
pub fn row_table_full(
    by_expert: &[Vec<(usize, usize)>],
    plan: &PfPlan,
    k: usize,
    nt: usize,
) -> Option<Vec<u32>> {
    let prow = row_table_partial(by_expert, plan, k, nt)?;
    if prow.contains(&u32::MAX) {
        return None;
    }
    Some(prow)
}

/// task 233: 行の加重和の表に「共有 expert の行」を 1 列足す (純関数)。
///
/// `prow` / `wrow` は `ntok * k` (行は expert 昇順、加重和の項の順そのもの)。
/// 戻り値は `ntok * (k + 1)` で、各トークンの**最後の 1 項**が共有 expert の
/// 行 (`shared_row0 + t`) と係数 `sh_w[t]` になる。共有 expert の出力を MoE の
/// 作業域の末尾の行へ書いておけば、加重和のカーネル 1 回で routed と共有が
/// 同じ出力に載る (ホストへ戻さない)。
pub fn row_table_with_shared(
    prow: &[u32],
    wrow: &[f32],
    ntok: usize,
    k: usize,
    shared_row0: usize,
    sh_w: &[f32],
) -> Option<(Vec<u32>, Vec<f32>)> {
    if k == 0 || ntok == 0 || prow.len() != ntok * k || wrow.len() < ntok * k {
        return None;
    }
    if sh_w.len() < ntok || shared_row0 > u32::MAX as usize {
        return None;
    }
    let kk = k + 1;
    let mut pr = vec![0u32; ntok * kk];
    let mut wr = vec![0f32; ntok * kk];
    for t in 0..ntok {
        pr[t * kk..t * kk + k].copy_from_slice(&prow[t * k..(t + 1) * k]);
        wr[t * kk..t * kk + k].copy_from_slice(&wrow[t * k..(t + 1) * k]);
        pr[t * kk + k] = (shared_row0 + t) as u32;
        wr[t * kk + k] = sh_w[t];
    }
    Some((pr, wr))
}

/// task 162: 載っていない (t, j) を「重み 0・行 0」にして和から外す。
///
/// `prow` の穴を 0 で埋め、`weights` の同じ位置を 0.0 にする。0 × 有限値 = 0
/// なので和は変わらない (CPU 側の寄与は呼び出し側が足す)。戻り値は穴の数。
pub fn row_table_zero_slots(prow: &mut [u32], weights: &mut [f32]) -> usize {
    let mut n = 0usize;
    for (wi, p) in prow.iter_mut().enumerate() {
        if *p == u32::MAX {
            *p = 0;
            weights[wi] = 0.0;
            n += 1;
        }
    }
    n
}

/// task 162: ステージングへ 1 回に上げる範囲 (plan 添字の `[start, end)`) を切る。
///
/// `needs[i]` は plan 順の expert の必要バイト数 (常駐は 0)。1 範囲の合計が
/// `cap` を超えず、本数が `max_group` を超えないように前から詰める。
/// 1 本だけで `cap` を超える expert があれば `None` (この層はストリーミング
/// しない = 呼び出し側が従来経路へ落ちる)。
pub fn group_bounds(needs: &[usize], cap: usize, max_group: usize) -> Option<Vec<(usize, usize)>> {
    if needs.is_empty() || cap == 0 {
        return None;
    }
    let max_group = max_group.max(1);
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    let mut sum = 0usize;
    for (i, &need) in needs.iter().enumerate() {
        if need > cap {
            return None;
        }
        if i > start && (sum + need > cap || i - start >= max_group) {
            out.push((start, i));
            start = i;
            sum = 0;
        }
        sum += need;
    }
    if start < needs.len() {
        out.push((start, needs.len()));
    }
    Some(out)
}

/// task 324: 層の**先頭グループだけ** `first` 本に絞って切る。
///
/// 層の入口では、前の層の MoE が終わってからでないと次の層の計画 (router) が
/// 立たないので、**最初のグループの転送がまるごと露出する** (lab t324b の
/// `[q4ledger-pf] experts` の exposed 849 ms のうち、g64 で 1 層 6 ms 級 x 48 層
/// = 約 290 ms が段差)。先頭だけ小さく切ると段差がその比で縮む。
///
/// `first == 0` か 1 グループしか作れないときは [`group_bounds`] と同じ結果になる
/// (既定 off で従来と 1 バイトも変わらない)。担当は重複なし・取りこぼしなし。
pub fn group_bounds_first(
    needs: &[usize],
    cap: usize,
    max_group: usize,
    first: usize,
) -> Option<Vec<(usize, usize)>> {
    let max_group = max_group.max(1);
    let first = first.clamp(0, max_group);
    if first == 0 || needs.len() <= 1 {
        return group_bounds(needs, cap, max_group);
    }
    if needs.is_empty() || cap == 0 || needs.iter().any(|&n| n > cap) {
        // 既存の判定 (None / 空) に任せる。
        return group_bounds(needs, cap, max_group);
    }
    let n = needs.len().min(first);
    let mut sum = 0usize;
    let mut end = 0usize;
    for (i, &need) in needs.iter().enumerate().take(n) {
        if i > 0 && sum + need > cap {
            break;
        }
        sum += need;
        end = i + 1;
    }
    if end == 0 {
        return group_bounds(needs, cap, max_group);
    }
    let mut out: Vec<(usize, usize)> = vec![(0usize, end)];
    if end < needs.len() {
        let rest = group_bounds(&needs[end..], cap, max_group)?;
        out.extend(rest.into_iter().map(|(a, b)| (a + end, b + end)));
    }
    Some(out)
}

/// task 242: グループ局所の g/u/act に要る行数 (グループの最大行数)。
///
/// `seg` は 4 語 × segment (`[行数, 行の先頭, 0, 0]`)、`bounds` は
/// [`group_bounds`] の結果 (segment の index 範囲)。層優先 prefill は
/// カーネルの出力ポインタを `先頭 - グループ先頭行 * n_out * 4` で渡すので、
/// g/u/act は**この行数**だけ持てばよい (14k で 0.86 GB → 0.11 GB)。
///
/// 範囲外・空なら `None` (呼び出し側は従来の全体サイズへ落ちる)。
pub fn max_group_rows(seg: &[u32], bounds: &[(usize, usize)]) -> Option<usize> {
    if seg.len() % 4 != 0 || bounds.is_empty() {
        return None;
    }
    let nseg = seg.len() / 4;
    let mut mx = 0usize;
    for &(a, b) in bounds {
        if a >= b || b > nseg {
            return None;
        }
        let last = b - 1;
        let start = seg[a * 4 + 1] as usize;
        let end = (seg[last * 4 + 1] as usize).checked_add(seg[last * 4] as usize)?;
        if end < start {
            return None;
        }
        mx = mx.max(end - start);
    }
    if mx == 0 {
        return None;
    }
    Some(mx)
}

/// task 242: グループ局所用に、各 segment の行の先頭を**グループの先頭から**の
/// 相対番号へ直した `seg` を返す (`[行数, 行の先頭, 0, 0]` × segment)。
///
/// カーネルは出力を `obase + (s.ro + r)*n_out` に書き、入力を
/// `rows[s.ro + r]` から読む。グループ局所では `obase` をグループのバッファの
/// 先頭にしたいので `s.ro` を 0 起点にし、行表 (`rows_gu` / `rows_id`) の
/// ポインタをグループ先頭行だけ足して渡す (呼び出し側)。
///
/// 行の先頭がグループの先頭より小さければ `None` (plan の並びが壊れている)。
pub fn seg_group_local(seg: &[u32], bounds: &[(usize, usize)]) -> Option<Vec<u32>> {
    if seg.len() % 4 != 0 || bounds.is_empty() {
        return None;
    }
    let nseg = seg.len() / 4;
    let mut out = seg.to_vec();
    for &(a, b) in bounds {
        if a >= b || b > nseg {
            return None;
        }
        let base = seg[a * 4 + 1];
        for i in a..b {
            let off = out[i * 4 + 1];
            out[i * 4 + 1] = off.checked_sub(base)?;
        }
    }
    Some(out)
}

/// task 242: グループ局所の g/u/act を使うか (`DENNO_PF_LM_GL`)。
/// **既定 off**。`1` / `on` / `true` で有効。
///
/// 効くのは層優先 prefill の**デバイス出力**のときだけ (チャンク経路の
/// ホスト出力は従来どおり全体サイズ)。
///
/// lab t242b の実測では狙いどおり作業域が 2,870 → 2,100 MiB、追い出しが
/// 2,371 → 1,603 MiB、14k のストリーミングが 46.1 → 35.0 GB になった。
/// しかし lab t242c (GL のみ) の壁時計は 3,826 tok -1% / 14,018 tok **+17%** で、
/// GL を切った t242b の lmno (+7.6%) より悪い (別 run なので断定はできない)。
/// 採否 no なので既定 off。
pub fn lm_group_local() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("DENNO_PF_LM_GL").ok() {
        Some(s) => matches!(s.trim(), "1" | "on" | "true"),
        None => false,
    })
}

/// task 242: 層優先 prefill が追い出した expert を終端で戻すか
/// (`DENNO_PF_LM_RELOAD`)。**既定 off**。`1` / `on` / `true` で有効。
///
/// lab t242b の実測: 戻すのに 809 本 / 1,603 MiB で +0.8-1.5 秒かかり、
/// しかも 14k 後の decode のヒット率は 0.837 のまま (base は 0.973) だった。
/// 理由は prefill の途中で 1,505 MiB の `h` を確保できず、`DevBuffer` の
/// 追い出し階段が expert の LRU を全部捨てるため (戻した分も一緒に消える)。
/// つまり戻す相手が残っていない。ゲートは残すが既定 off。
pub fn lm_reload_evicted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("DENNO_PF_LM_RELOAD").ok() {
        Some(s) => matches!(s.trim(), "1" | "on" | "true"),
        None => false,
    })
}

/// task 394: 層優先 prefill の終端で戻す expert の転送を**複数スレッド**で行う
/// (`DENNO_PF_RESTORE_MT`)。**既定 on** (lab t394a / t394c で採った)。
///
/// # なぜ要るか (lab t390b / REPORT_P390 §1 の実測)
///
/// UD-Q4_K_XL の 14k cold では、prefill の終端で 1,057 本 (3,310 MiB) を LRU へ
/// 戻すのに `other` 段の未分類ぶんを使っていた。戻しの 1 本は「gate/up/down を
/// 3 回の同期 H2D」で、待ちが直列に並ぶ。ページは page cache に載っているので
/// (P390 §1 の先読みは 3.3 GB を 2 ms で触った)、律速は I/O ではなく
/// **同期転送 3 回 + 確保** の側にある。
///
/// ここでは [`crate::model::expert_vram::acquire_deferred`] (転送を LRU のロックの
/// 外で行う版。task 214 が背景の上げ直しで使っている) を N 本のスレッドで回し、
/// 同期の待ちを重ねる。VRAM へ渡るバイト列・LRU の内容は 1 本ずつの経路と同一で、
/// 変わるのは**順序と重なり**だけ。
///
/// # 実測 (lab t394a / t394c、`[pf-restore]` の ms)
///
/// | 条件 | 戻す本数 | mt=0 | mt=1 (8 本) | mt=1 (16 本) |
/// | --- | ---: | ---: | ---: | ---: |
/// | UD 3,826 (2 ラウンド) | 289 | 70 / 72 | **55 / 53** | 59 / 57 |
/// | UD 14k | 1,057 | 549 | **213** | 177 |
/// | 既定モデル 14k | 827 | 121 | **71** | — |
///
/// 壁時計への寄与は小さい (戻しは 14k の壁の 2%) が、段は 2 ラウンドとも
/// 2 割以上速く、decode・md5・既定モデルの数字はどれも変わらなかった
/// (t394c の既定モデルは 4 COND 全リクエストで md5 SAME)。
pub const PF_RESTORE_MT_ENV: &str = "DENNO_PF_RESTORE_MT";

/// [`PF_RESTORE_MT_ENV`] の既定 (on)。
pub const DEFAULT_PF_RESTORE_MT: bool = true;

/// [`PF_RESTORE_MT_ENV`] の解釈 (純関数)。未設定は既定 (on)、
/// **明示的な偽値だけ off** (`pf_pool_big_from_value` と同じ規約)。
pub fn pf_restore_mt_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        None | Some("") => DEFAULT_PF_RESTORE_MT,
        Some(s) => !matches!(
            s.to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        ),
    }
}

/// 戻しを複数スレッドで行うか (プロセスで 1 回だけ env を読む)。
pub fn pf_restore_mt() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| pf_restore_mt_from_value(std::env::var(PF_RESTORE_MT_ENV).ok().as_deref()))
}

/// `DENNO_PF_RESTORE_THREADS`: 戻しを回すスレッド数 (既定 8)。
///
/// 1 本あたり 3.1 MB のホスト写し (DDR) と DMA (PCIe) なので、本数を増やしても
/// 帯域で頭打ちになる。8 は DDR の 21 GB/s と PCIe の 52 GB/s に対して
/// 「1 本 0.2 ms」近くまで詰められる見込みの値 (推定)。
pub const PF_RESTORE_THREADS_ENV: &str = "DENNO_PF_RESTORE_THREADS";

/// [`PF_RESTORE_THREADS_ENV`] の既定値。
pub const DEFAULT_PF_RESTORE_THREADS: usize = 8;

/// [`PF_RESTORE_THREADS_ENV`] の解釈 (純関数)。1..=32 に丸める。0 も 1 にする。
pub fn pf_restore_threads_from_value(v: Option<&str>) -> usize {
    let Some(s) = v.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_PF_RESTORE_THREADS;
    };
    match s.parse::<usize>() {
        Ok(n) => n.clamp(1, 32),
        Err(_) => DEFAULT_PF_RESTORE_THREADS,
    }
}

/// 戻しのスレッド数 (プロセスで 1 回だけ env を読む)。
pub fn pf_restore_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        pf_restore_threads_from_value(std::env::var(PF_RESTORE_THREADS_ENV).ok().as_deref())
    })
}

/// task 565: `DENNO_PF_RESTORE_NOSYNC` — 戻しの H2D を 1 本ごとに待たず、
/// 戻しの終端で 1 回だけ待つ。
///
/// # なぜ要るか (2026-11-21 の既定モデル 14k cold の台帳)
///
/// `sub other pf_teardown=210.5 ms` のうち **208 ms が expert の戻し**
/// (1,003 本 / 1,975 MiB)。戻しの 1 本は 3 回の「pinned へ写す → 非同期 H2D →
/// イベント待ち」で、**イベント待ちが 1 本 3 回**入る。1 本 2 MB の DMA は
/// 40 us で終わるのに、待ちの固定費が 8 スレッドでも 1 本 1.6 ms ある
/// (= 9.5 GB/s。ホスト写し + DMA の帯域なら 3 倍は出る)。
///
/// 戻した重みを読むのは次の decode の MoE カーネルで、戻しの中では誰も読まない。
/// よって待ちは**戻しの終端に 1 回**でよい。pinned バウンスは枠を 4 本の
/// リングにして、**使い回す枠の DMA だけ**待つ (他の枠の DMA は走らせたまま)。
///
/// デバイスへ渡るバイト列は 1 本ずつの経路と同一 (順序と待ち方だけが変わる)。
/// 既定 off (測ってから決める)。
pub const PF_RESTORE_NOSYNC_ENV: &str = "DENNO_PF_RESTORE_NOSYNC";

/// [`PF_RESTORE_NOSYNC_ENV`] の既定 (off)。
pub const DEFAULT_PF_RESTORE_NOSYNC: bool = false;

/// [`PF_RESTORE_NOSYNC_ENV`] の解釈 (純関数)。未設定・空は既定 (off)、
/// 真値だけ on。
pub fn pf_restore_nosync_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        None | Some("") => DEFAULT_PF_RESTORE_NOSYNC,
        Some(s) => matches!(
            s.to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        ),
    }
}

/// 戻しの H2D を終端まで待たないか (プロセスで 1 回だけ env を読む)。
pub fn pf_restore_nosync() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        pf_restore_nosync_from_value(std::env::var(PF_RESTORE_NOSYNC_ENV).ok().as_deref())
    })
}

/// task 565: `DENNO_PF_RES_PIN` — 残差 (`res`) の往復だけを pinned バウンスに
/// 通す (共有バウンスの全体ゲート `DENNO_PF_PIN_STAGE` とは別)。
///
/// # なぜ要るか (2026-11-21 の既定モデル 14k cold の台帳)
///
/// `sub other res_up=158.6 ms [h=574.2M/7 d=71.1M/1]` = 645 MB が 4.0 GB/s。
/// 上げはチャンク 84 MB の pageable H2D、下げは最終チャンク 71 MB の
/// pageable D2H で、このホストの pageable D2H は 1 GB/s しか出ない (P309)。
/// 全体ゲート (`DENNO_PF_PIN_STAGE`) は P358 が旧既定モデルで「`other` が
/// 動かない」として棄却しているが、**残差の往復だけ**を狙えば他へ影響しない。
/// # 採否 (lab t565a / t565b)
///
/// `res_up` が 14k cold で **99.4 / 98.2 -> 90.1 / 88.8 / 89.6 ms** (-9.4 / -9.6 /
/// -8.8%、2 ラウンド 3 サンプル) と再現した。`iter_res` も 79.6 -> 67.8。
/// 他の段・decode・md5 は不変 (全 COND 全 6 文脈 SAME)。壁は 5.13-5.26 s で
/// COND の位置に 3% 動くため読めず、**タスクの壁 2.5% は満たしていない**。
/// オペレーター規則 (段で 2 ラウンド 2% 以上 + 他が 1% 超悪化しない + 本文健全)
/// を満たすので**既定 on**。切り戻しは `DENNO_PF_RES_PIN=0`。
pub const PF_RES_PIN_ENV: &str = "DENNO_PF_RES_PIN";

/// [`PF_RES_PIN_ENV`] の既定 (lab t565b で採ったので on)。
pub const DEFAULT_PF_RES_PIN: bool = true;

/// [`PF_RES_PIN_ENV`] の解釈 (純関数)。未設定・空は既定 (on)、
/// **明示的な偽値だけ off** (`pf_restore_mt_from_value` と同じ規約)。
pub fn pf_res_pin_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        None | Some("") => DEFAULT_PF_RES_PIN,
        Some(s) => !matches!(
            s.to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        ),
    }
}

/// 残差の往復を pinned バウンスに通すか (プロセスで 1 回だけ env を読む)。
pub fn pf_res_pin() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| pf_res_pin_from_value(std::env::var(PF_RES_PIN_ENV).ok().as_deref()))
}

/// task 581: `DENNO_PF_RES_MT` — 残差 (`res`) の往復の**ホスト側の写し**を
/// rayon で分ける (pinned バウンスへの pageable → pinned の memcpy)。
///
/// # なぜ要るか (P565 / P577 の台帳、既定モデル 14k cold)
///
/// `sub other res_up=89.3 ms [h=574.2M/7 d=71.1M/1]` = 645 MB。`DENNO_PF_RES_PIN`
/// (P565) で pinned バウンスへは通っているが、**それでも 7.2 GB/s** しか出ない。
/// 84 MB の 1 本は「pageable の memcpy (1 スレッド) → `cuMemcpyHtoD`」の直列で、
/// この memcpy が 16 コアのうち 1 本しか使っていない。DMA (pinned 52 GB/s =
/// 1.6 ms/84 MB) より写しが大きい、というのが本タスクの読み。
///
/// 値を変えない (バイト列の写しだけ) ので決定性も md5 も動かない。
///
/// # 採否 (lab t581a、既定モデル、depth8k、2 ラウンド交互)
///
/// `res_up` が 3,826 で **48.6 / 46.9 (b) -> 36.9 / 39.4 (m)**、b2 の 47.0 / 47.0
/// と並べると **-19%** (2 ラウンド)。14k は 1 サンプルずつで 84.5 -> 72.0 (-15%)。
/// `other` 段の和も 125.3 -> 107.0 / 113.7。gpu_busy (1,201.7 -> 1,203.0) と
/// decode (10.4 ms/tok) は不変、md5 は全 COND・全 6 文脈で SAME。
/// 内訳 (`DENNO_PF_RES_XPROF=1`、14k): 574 MB の上げが
/// **写し 49.1 + DMA 19.8 -> 写し 37.9 + DMA 22.0 ms**、下げ (71 MB) が
/// **DMA 6.9 + 写し 41.7 -> 6.9 + 5.3 ms** (下げは宛先 Vec の初回タッチが
/// 並列化で消えるため)。写しは 1 スレッド 11.7 -> 8 スレッド 15.1 GB/s で、
/// このホストの memcpy 天井 (574 MB の 1 スレッドが 19.9 GB/s、8 スレッドで
/// 18.8 GB/s) にほぼ達している — **これ以上は並列度では伸びない**。
/// 既定 on (lab t581a で採った)。切り戻しは `DENNO_PF_RES_MT=0`。
pub const PF_RES_MT_ENV: &str = "DENNO_PF_RES_MT";

/// [`PF_RES_MT_ENV`] の既定 (lab t581a で採ったので on)。
pub const DEFAULT_PF_RES_MT: bool = true;

/// [`PF_RES_MT_ENV`] の解釈 (純関数)。未設定・空は既定 (on)、**明示的な偽値だけ off**。
pub fn pf_res_mt_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        None | Some("") => DEFAULT_PF_RES_MT,
        Some(s) => !matches!(
            s.to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        ),
    }
}

/// 残差の写しを rayon で分けるか (プロセスで 1 回だけ env を読む)。
pub fn pf_res_mt() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| pf_res_mt_from_value(std::env::var(PF_RES_MT_ENV).ok().as_deref()))
}

/// task 581: `DENNO_PF_RES_XPROF` — 残差の往復を **ホスト側の写し** と
/// **DMA** に分けて台帳 (`[q4ledger-pf] resx`) に出す (診断。既定 off)。
///
/// `res_up` の 89 ms がどちらで決まっているかを 1 run で読むための計器。
/// 分岐は `Instant::now()` 2 回だけで、経路は変えない。
pub const PF_RES_XPROF_ENV: &str = "DENNO_PF_RES_XPROF";

/// [`PF_RES_XPROF_ENV`] の既定 (off)。
pub const DEFAULT_PF_RES_XPROF: bool = false;

/// [`PF_RES_XPROF_ENV`] の解釈 (純関数)。**明示的な真値だけ on**。
pub fn pf_res_xprof_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        None | Some("") => DEFAULT_PF_RES_XPROF,
        Some(s) => matches!(s.to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"),
    }
}

/// 残差の往復の内訳を出すか (プロセスで 1 回だけ env を読む)。
pub fn pf_res_xprof() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| pf_res_xprof_from_value(std::env::var(PF_RES_XPROF_ENV).ok().as_deref()))
}

/// task 4616: `DENNO_PF_D2D_FUSE` — 層優先 prefill の残差を、退避域の
/// **そのチャンクの区画に直接**置く (D2D の save/load を丸ごと消す)。
///
/// # 何を消すか
///
/// 従来は `PF_DEV.res` が 1 枚しかないので、層ループの各チャンクは
/// `res -> park[ci]` (save) と `park[ci] -> res` (load) を層 × チャンクごとに
/// 4 回往復していた (14k / 48 層で約 113 GB の D2D)。park の区画は**既に
/// 全チャンクぶん確保済み**なので、`res` の読み書きを park[ci] へ向ければ
/// 往復そのものが不要になる (追加 VRAM 0)。
///
/// 値は同じ (同じカーネルに同じバイト列が入る。変わるのはアドレスだけ)。
///
/// # 採択 (task 4706、lab t4706a / t4706b)
///
/// - 14k の作業域が **3,478 → 3,398 MiB (-80 MiB)** (4/4 の 14k run で同値)。
///   `pf_begin` が確保しない 1 チャンクぶん (チャンク 2,047 / hc 4 / e 2,560 =
///   83,845,120 B) がそのままプールから消える。
/// - fuse on の 14k は 5/5 完走 (OOM 0)。fuse off は t4706a の base で 14k の
///   最中に `cuMemAlloc 3 MiB` が空き 3 MiB で失敗し、空応答になった
///   (REPORT_P4616 4.3 が予告した縁)。
/// - 14k の出力はビット一致 (md5 37078bf1、完走した 8 run すべて)。
/// - decode ms/tok と c2000 の prefill に 1% 以上の回帰なし。
/// - 14k の壁そのものは 1 COND 1 サンプルで 3.2-48.9 s と振れ、判定に使えない
///   (主張しない)。
/// - 既定 on の最終確認 (lab t4706c、sha b5d2c7e6): env を付けない COND は
///   14k の作業域 3,398 MiB で完走 (md5 37078bf1、2/2)。`DENNO_PF_D2D_FUSE=0`
///   の COND は 3,478 MiB で、14k の最中に `cuMemAlloc 3 MiB` が
///   空き 3 MiB・released 0 で失敗し空応答になった。
pub const PF_D2D_FUSE_ENV: &str = "DENNO_PF_D2D_FUSE";

/// [`PF_D2D_FUSE_ENV`] の既定 (on。lab t4706a/t4706b で採択)。
pub const DEFAULT_PF_D2D_FUSE: bool = true;

/// [`PF_D2D_FUSE_ENV`] の解釈 (純関数)。**明示的な真値だけ on**。
pub fn pf_d2d_fuse_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        None | Some("") => DEFAULT_PF_D2D_FUSE,
        Some(s) => matches!(s.to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"),
    }
}

/// 残差を退避域の区画へ直接置くか (プロセスで 1 回だけ env を読む)。
pub fn pf_d2d_fuse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| pf_d2d_fuse_from_value(std::env::var(PF_D2D_FUSE_ENV).ok().as_deref()))
}

/// task 394: 層優先 prefill で、**次の層の expert 重み全体**をページキャッシュへ
/// 先読みする (`DENNO_PF_LAYER_PRE`)。**既定 off** (測ってから決める)。
///
/// # なぜ要るか (lab t394a の実測)
///
/// 3,826 cold の壁 9.43-9.66 s に対し、`[exp-pf-stream] copy_s` は 7.11-8.22 s
/// (warm な回は 7.11 s = 6.24 GB/s で、P325 が測ったこのデバイスの上限 6.2 GB/s
/// と一致する)。つまり **壁はディスクで決まっていて、それ以上は読めない**。
/// ところが層ループは「attention (phase 1) → MoE (phase 2)」の順で、expert の
/// 読みは phase 2 の routing が決まってからしか始まらない。phase 1 のあいだ
/// ディスクは遊んでいる (3,826 で 1.2 s / 14k で 4.5 s、14k の `copy_s` は
/// 12.2-12.6 s で壁 25.3 s の 49%)。
///
/// ここでは routing ではなく「**その層の expert は全部要る**」という前提で
/// 1 層先を読む。読むのはページキャッシュへで、Linux の `readahead(2)` を使う
/// (ユーザー側の写しを伴わない)。
///
/// # 結果: **効かなかったので既定 off** (lab t394b、`ADOPT: no`)
///
/// 前提が外れていた。3,826 の `[exp-pf-stream] experts=14192 / 48 層 = 296 本`
/// に対し、層の全数は **512 本** (`lpre_MB` 77,018 MB / 48 層 / 3.13 MB = 512)。
/// つまり routing は 58% しか使わない。全数を読むと 44.4 GB の 1.73 倍 =
/// 77 GB を投げることになり、ディスクの空き (3,826 の `copy_s` は壁の 75-78%)
/// を無駄読みが食う。t394b の round 2 は b1 copy_s 7.36 / lp 7.25 / b2 7.20 で
/// **区別できない** (round 1 の -8% は b2 の位置効果)。
///
/// 予測で絞る道は task 337 が否定済み。この枝は閉じる。
pub const LAYER_PRE_ENV: &str = "DENNO_PF_LAYER_PRE";

/// [`LAYER_PRE_ENV`] の既定 (off)。
pub const DEFAULT_LAYER_PRE: bool = false;

/// [`LAYER_PRE_ENV`] の解釈 (純関数)。**明示的な真値だけ on**。
pub fn layer_pre_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        None | Some("") => DEFAULT_LAYER_PRE,
        Some(s) => matches!(s.to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"),
    }
}

/// 次の層を先読みするか (プロセスで 1 回だけ env を読む)。
pub fn layer_pre() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| layer_pre_from_value(std::env::var(LAYER_PRE_ENV).ok().as_deref()))
}

/// 先読みの台帳 (層数 / バイト / 呼び出し回数)。
static LAYER_PRE_LAYERS: AtomicU64 = AtomicU64::new(0);
static LAYER_PRE_BYTES: AtomicU64 = AtomicU64::new(0);
static LAYER_PRE_CALLS: AtomicU64 = AtomicU64::new(0);

/// 1 層ぶんの先読みを積んだ (診断用)。`bytes` は投げたバイト数。
pub fn note_layer_pre(bytes: usize, calls: usize) {
    LAYER_PRE_LAYERS.fetch_add(1, Ordering::Relaxed);
    LAYER_PRE_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
    LAYER_PRE_CALLS.fetch_add(calls as u64, Ordering::Relaxed);
}

/// `[exp-pf-stream]` の末尾へ足す先読みの台帳 (発火していなければ空)。
pub fn layer_pre_stats() -> String {
    let n = LAYER_PRE_LAYERS.load(Ordering::Relaxed);
    if n == 0 {
        return String::new();
    }
    let mb = LAYER_PRE_BYTES.load(Ordering::Relaxed) as f64 / 1e6;
    format!(
        " lpre_layers={n} lpre_MB={mb:.1} lpre_calls={}",
        LAYER_PRE_CALLS.load(Ordering::Relaxed)
    )
}

/// 先読みの台帳を 0 に戻す。
pub fn layer_pre_stats_reset() {
    for c in [&LAYER_PRE_LAYERS, &LAYER_PRE_BYTES, &LAYER_PRE_CALLS] {
        c.store(0, Ordering::Relaxed);
    }
}

// ====================================================================// task 470: 1 チャンク目の routing を解いてから先読みする (`DENNO_PF_EARLY_ROUTE`)
// ===========================================================================
//
// task 394 の `DENNO_PF_LAYER_PRE` は「その層の expert は全部要る」という前提で
// 1 層先を `readahead(2)` したが、実測は層に **512 本** あるのに routing は
// **296 本 (58%)** しか使わず、77 GB を投げて 44.4 GB を読む 1.73 倍の無駄読みに
// なって負けた (t394b)。無駄読みはディスクの遊びをそのまま食うので、58% では
// 差が出ない。
//
// ここでは予測ではなく**事実**を使う。層優先 prefill は 1 チャンク目の
// attention が終わった時点で、そのチャンクのトークンの MoE 入力がデバイスに
// 確定しているので、**そのチャンクの routing を実際に解いて**選ばれた expert
// だけを先に読む。チャンク 0 の expert 集合は層全体の集合の**部分集合**なので
// (トークンが増えて減ることはない)、無駄読みは 0。残りのチャンクの attention が
// 走っているあいだディスクが遊ぶぶん (3,826 で 1 層 9.5 ms / 14k で 46 ms) を
// そのまま取り返す。
//
// 値は 1 バイトも変えない (router の結果は先読みにしか使わず、MoE は従来どおり
// 全トークンで routing を解き直す)。ゲート off では分岐 1 回だけ。

/// `DENNO_PF_EARLY_ROUTE`: 1 チャンク目の routing で選ばれた expert を先読みし、
/// **RAM の置き場**へ置く (MoE の写しがそこから memcpy する)。**既定 on**
/// (task 474 の lab t474b で採用)。
///
/// - `0` / `off` — 従来 (先読みしない)
/// - `1` / `on` — 置き場へ読む (残りの窓が 4 チャンク以上ある層だけ)
/// - `2` / `pread` — `1` と同じ (task 470 の pread 版の名前。互換のため残す)
///
/// task 470 の `readahead(2)` / 「pread して捨てる」はページキャッシュに残らず
/// `copy_s` が投げたぶんの 11-28% しか縮まなかったので、task 474 で置き場を
/// プロセスが持つ形に変えた (lab t474b: 14k cold で -25%、3,826 はゲート on でも
/// 1 命令も変わらない = 残り 1 チャンクの窓には収まらないので先読みしない)。
pub const EARLY_ROUTE_ENV: &str = "DENNO_PF_EARLY_ROUTE";

/// [`EARLY_ROUTE_ENV`] の既定 (task 474 で on)。
pub const DEFAULT_EARLY_ROUTE: bool = true;

/// ゲートの解釈 (純関数)。未設定は既定 (on)、`0` 系だけが偽。
pub fn early_route_mode_from_value(v: Option<&str>) -> u8 {
    match v.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("2") | Some("pread") => 2,
        Some("1") | Some("on") | Some("true") | Some("yes") => 1,
        Some("0") | Some("off") | Some("false") | Some("no") => 0,
        // 未設定 / 空 / 解析不能は既定。
        _ => u8::from(DEFAULT_EARLY_ROUTE),
    }
}

/// ゲートの解釈 (真偽だけ)。明示的な真値で on。
pub fn early_route_from_value(v: Option<&str>) -> bool {
    early_route_mode_from_value(v) != 0
}

/// 先読みのやり方 (プロセスで 1 回だけ env を読む)。0 = off。
pub fn early_route_mode() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| early_route_mode_from_value(std::env::var(EARLY_ROUTE_ENV).ok().as_deref()))
}

/// 1 チャンク目の routing で先読みするか (プロセスで 1 回だけ env を読む)。
pub fn early_route_on() -> bool {
    early_route_mode() != 0
}

/// `DENNO_PF_EARLY_ROUTE_MB`: 1 層で先読みする上限 (MiB)。**0 = 自動**
/// ([`early_route_budget`])。
pub const EARLY_ROUTE_MB_ENV: &str = "DENNO_PF_EARLY_ROUTE_MB";

/// `DENNO_PF_EARLY_ROUTE_KB`: 自動のときの「残りのトークン 1 個あたり何 KiB 投げるか」。
///
/// 実測の比 (UD-Q4_K_XL、t470a の b1): attention は 3,826 で 0.240 ms/tok、
/// 14,018 で 0.254 ms/tok でほぼ同じ、ディスクは 5.9 GB/s。1 チャンク目を除いた
/// 残りトークンが遊ぶディスクは 0.25 ms × 5.9 GB/s = 1.45 MB/tok ではなく、
/// **残りチャンクの GPU 時間**ぶんなので、14k (残り 12,000 tok、1 層 46 ms) で
/// 271 MB = 23 KiB/tok、3,826 (残り 1,913 tok、1 層 9.5 ms) で 45 MB = 24 KiB/tok。
/// 既定はその中央の 24 KiB。
pub const EARLY_ROUTE_KB_ENV: &str = "DENNO_PF_EARLY_ROUTE_KB";

/// [`EARLY_ROUTE_KB_ENV`] の既定 (KiB/token)。
pub const DEFAULT_EARLY_ROUTE_KB: usize = 24;

/// 自動の上限の下限 / 上限 (バイト)。1 本の expert は約 3 MB なので、
/// 下限でも 1 本は投げられる。
pub const EARLY_ROUTE_MIN_BYTES: usize = 8 << 20;
/// 自動の上限の上限 (バイト)。ページキャッシュを 1 層ぶん以上汚さない。
pub const EARLY_ROUTE_MAX_BYTES: usize = 768 << 20;

/// [`EARLY_ROUTE_MB_ENV`] の解釈 (純関数)。数値だけを受け付け、0 は自動。
pub fn early_route_mb_from_value(v: Option<&str>) -> usize {
    match v.map(str::trim) {
        Some(s) => s.parse::<usize>().unwrap_or(0),
        None => 0,
    }
}

/// 1 層で先読みする上限 (MiB、0 = 自動)。
pub fn early_route_mb() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| early_route_mb_from_value(std::env::var(EARLY_ROUTE_MB_ENV).ok().as_deref()))
}

/// [`EARLY_ROUTE_KB_ENV`] の解釈 (純関数)。数値だけ、0 も許す。
pub fn early_route_kb_from_value(v: Option<&str>) -> usize {
    match v.map(str::trim) {
        Some(s) => s.parse::<usize>().unwrap_or(DEFAULT_EARLY_ROUTE_KB),
        None => DEFAULT_EARLY_ROUTE_KB,
    }
}

/// 自動のときの KiB/token。
pub fn early_route_kb() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        early_route_kb_from_value(std::env::var(EARLY_ROUTE_KB_ENV).ok().as_deref())
    })
}

/// 1 層ぶんの先読み上限 (バイト) を決める (純関数)。
///
/// - `mb > 0` ならその MiB (env の明示指定が最優先)。
/// - `mb == 0` なら `残りトークン数 × kb KiB` を
///   [`EARLY_ROUTE_MIN_BYTES`]..=[`EARLY_ROUTE_MAX_BYTES`] に丸める。
pub fn early_route_budget(mb: usize, kb: usize, rest_tok: usize) -> usize {
    if mb > 0 {
        return mb.saturating_mul(1 << 20);
    }
    let want = rest_tok.saturating_mul(kb).saturating_mul(1 << 10);
    want.clamp(EARLY_ROUTE_MIN_BYTES, EARLY_ROUTE_MAX_BYTES)
}

// ---- task 490: 窓の広い層 (14k) の予算を別に持つ --------------------------
//
// task 474 の予算は「残りトークン × 24 KiB」1 本で、窓の判定 (4 チャンク以上
// = `wide`、1〜3 チャンク = `narrow`) が違っても同じ値を使っていた。
// 14k の窓は**残り 6 チャンクの attention** (1 層 69 ms) で、lab t490a の
// 実測は 1 層 288 MB の予算に対し、置き場へ入ったのは 259 MB (87%) だった
// (`er_MB=14166.6` 対 `ra_MB=12378.4`)。つまり予算の側が先に尽きていて、
// 窓はまだ余っている。3,826 (`narrow`) は窓が 8.4 ms しかなく、予算を増やすと
// 窓を越えて MoE の写しと帯域を奪い合う (task 486 の 24 本がその実例) ので、
// **広い窓のときだけ**別の値を使えるようにする。

/// `DENNO_PF_ER_KB_WIDE`: 窓の広い層 (`wide` = 残り 4 チャンク以上) の
/// 先読み予算 (残りトークン 1 個あたり KiB)。**0 / 未設定 = 従来と同じ**
/// ([`EARLY_ROUTE_KB_ENV`] の値 = 24)。
///
/// lab t490b (UD-Q4_K_XL、depth8k、14k cold、1 ラウンド) は 24 / 32 / 40 を
/// 同じ run で並べた:
///
/// | COND | `er_MB` | 置き場へ入った `ra_MB` | experts 段 (ms) | 壁 (s) |
/// | --- | ---: | ---: | ---: | ---: |
/// | b (24) | 14,166.6 | 12,700.8 | 16,529.6 | 20.00 |
/// | **k32** | **18,880.6** | **14,026.8** | **15,887.7** | **19.33** |
/// | k40 | 23,590.6 | 14,099.0 | 16,035.1 | 19.51 |
/// | b2 (24) | 14,166.6 | 13,004.9 | 16,111.4 | 19.46 |
///
/// 予算を増やすと**計画**は増えるが、置き場へ入るのは窓 (残り 6 チャンクの
/// attention、1 層 69 ms) が許す 14.0 GB で頭打ちになる。experts 段は
/// baseline 2 本の中央値 16,320.5 に対し k32 が -2.6%、壁は -2.0%。
/// 40 KiB は 32 より計画が多いだけで置き場へ入る量は同じなので、**32 を既定**
/// にする (`DENNO_PF_ER_KB_WIDE=0` で task 474/486 の 24 に戻る)。
/// 既定モデル (t490c) は 14k の壁 5.10 対 baseline 5.21/5.01 = ±0.2%、
/// md5 は全 COND SAME で、効かない側に費用が出ないことを確認した。
pub const ER_KB_WIDE_ENV: &str = "DENNO_PF_ER_KB_WIDE";

/// [`ER_KB_WIDE_ENV`] の既定 (0 = 従来どおり [`DEFAULT_EARLY_ROUTE_KB`])。
/// lab t490b の A/B で 32 が勝ったので 32。0 で切り戻せる。
pub const DEFAULT_ER_KB_WIDE: usize = 32;

/// 予算の KiB/token の上限 (置き場 512 MiB ÷ 12,000 トークン ≈ 43 KiB。
/// 明示指定の暴走だけを止める)。
pub const ER_KB_WIDE_MAX: usize = 64;

/// [`ER_KB_WIDE_ENV`] の解釈 (純関数)。数値だけ、0 は「未指定」。
pub fn er_kb_wide_from_value(v: Option<&str>) -> usize {
    match v.map(str::trim) {
        Some(s) => s
            .parse::<usize>()
            .map(|n| n.min(ER_KB_WIDE_MAX))
            .unwrap_or(DEFAULT_ER_KB_WIDE),
        None => DEFAULT_ER_KB_WIDE,
    }
}

/// 窓の広い層の予算の KiB/token (プロセスで 1 回だけ env を読む)。0 = 未指定。
pub fn er_kb_wide() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| er_kb_wide_from_value(std::env::var(ER_KB_WIDE_ENV).ok().as_deref()))
}

/// 層に使う予算の KiB/token を選ぶ (純関数)。
///
/// `wide` のときだけ [`er_kb_wide`] を見る。0 なら従来の `base`。
/// `narrow` (1〜3 チャンク) は常に `base` (窓が短いので増やすと損)。
pub fn er_route_kb(wide: bool, base: usize, wide_kb: usize) -> usize {
    if wide && wide_kb > 0 {
        wide_kb
    } else {
        base
    }
}

/// 先読みの窓として要る「残りチャンク数」の下限。
///
/// lab t474a: 3,826 (残り 1 チャンク) では 1 層 42 MB の先読みが窓 (9.5 ms) に
/// 収まらず (11.3 ms)、壁は ±0 だった。14k (残り 6 チャンク) は収まって -13.6%。
pub const EARLY_ROUTE_MIN_REST_CHUNKS: usize = 4;

/// 先読みの窓が十分か (純関数)。
///
/// 「残りのチャンクが [`EARLY_ROUTE_MIN_REST_CHUNKS`] 本以上」= 窓が
/// `4 × nt0` トークン以上あること。1 チャンクで終わる層 (窓なし) も false。
///
/// task 482: この判定は [`crate::model::qwen4exp`] の
/// `pf_early_route_prefetch` の**先頭**でも使う ([`er_early_exit_on`])。
/// 以前は routing (GPU の router GEMV + D2H) と VRAM 参照の後ろにあり、
/// 窓が足りない 3,826 でも 48 層ぶんそれを払っていた (lab t482a の
/// `sub other pf_er=72.6/90.1 ms`)。
pub fn early_route_window_ok(nt0: usize, nt_all: usize) -> bool {
    if nt0 == 0 || nt_all <= nt0 {
        return false;
    }
    nt_all - nt0 >= nt0.saturating_mul(EARLY_ROUTE_MIN_REST_CHUNKS)
}

/// task 482: 窓の判定を `pf_early_route_prefetch` の**先頭**へ移すか
/// (`DENNO_PF_ER_EARLY_EXIT`)。**既定 on**、明示的な偽値だけ切る。
///
/// on では、窓が足りない層 (3,826 の 2 チャンクなど) で router GEMV + D2H +
/// VRAM 参照 + 置き場の計画を**まるごと飛ばす**。窓が足りない層はこの先の
/// 経路が `None` を返して何もしないので、**値も読みも 1 バイトも変わらない**
/// (捨てる計算を先に捨てるだけ)。off は task 474 と同じ順序。
pub const ER_EARLY_EXIT_ENV: &str = "DENNO_PF_ER_EARLY_EXIT";

/// [`ER_EARLY_EXIT_ENV`] の解釈 (純関数)。既定 on、明示的な偽値だけ off。
pub fn er_early_exit_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        Some(s) => match s.to_ascii_lowercase().as_str() {
            "1" | "on" | "true" | "yes" => true,
            "0" | "off" | "false" | "no" => false,
            _ => true,
        },
        None => true,
    }
}

/// [`ER_EARLY_EXIT_ENV`] をプロセスで 1 回だけ読む。
pub fn er_early_exit_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        er_early_exit_from_value(std::env::var(ER_EARLY_EXIT_ENV).ok().as_deref())
    })
}

// ---- task 486: 2〜3 チャンクの層にも先読みの窓を使う -------------------------
//
// task 474 は「残りの窓が 4 チャンク以上」のときだけ先読みした (3,826 の
// 残り 1 チャンク = 窓 9.5 ms に 42 MB の先読みが収まらず **±0** だった)。
// そのときの先読みは **8 本**で読んでおり、42 MB に 11.3 ms かかっていた
// (3.7 GB/s)。
//
// task 486 の lab (t486a、UD-Q4_K_XL、depth8k、PROFILE=1) は 2x2 で測った:
//
// | COND | 先読みの門 | スレッド | 3,826 copy_s r1/r2 | 3,826 壁 r1/r2 |
// | --- | --- | --- | --- | --- |
// | b / b2 | off | 8 | 8.50 / 6.98 | 10.07 / 8.11 |
// | t | off | 24 | 7.33 / 6.89 | 8.49 / 8.05 |
// | s8 | **on** | 8 | **6.93 / 6.61** | 8.09 / **7.77** |
// | s | on | 24 | 7.40 / 7.37 | 9.76 / 8.70 |
//
// 門は 3,826 で **発火した** (`er_layers=47 er_experts=740 er_MB=2313`)。
// 窓 (8.4 ms/層) に収まる範囲だけ読み、`copy_s` が 2 ラウンドとも最小、
// 壁は round 2 で -4.2%。**24 本にすると悪化した** (先読みが窓を越えて
// MoE の写しと帯域を奪い合う) ので、スレッドは 8 のまま (既定を触らない)。
//
// ただし窓の小さい層では router の同期 (GPU の router GEMV + D2H。3,826 で
// 48 層 62-70 ms、D2H 205 MB) が窓を食うので、**ディスクから読んでいる層だけ**
// 通す。既定モデルは expert が page cache / RAM tier から来るので、先読みは
// 1 バイトも得をしない (捨てる計算を増やすだけ)。判定はストリームの実測
// (`STREAM_BYTES / STREAM_COPY_NS`) をそのまま使う。

/// task 486: 窓の小さい層でも先読みする (`DENNO_PF_ER_SMALL`)。**既定 on**。
pub const ER_SMALL_ENV: &str = "DENNO_PF_ER_SMALL";

/// [`ER_SMALL_ENV`] の解釈 (純関数)。既定 on、明示的な偽値だけ off。
pub fn er_small_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim) {
        Some(s) => match s.to_ascii_lowercase().as_str() {
            "1" | "on" | "true" | "yes" => true,
            "0" | "off" | "false" | "no" => false,
            _ => true,
        },
        None => true,
    }
}

/// [`ER_SMALL_ENV`] をプロセスで 1 回だけ読む。
pub fn er_small_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| er_small_from_value(std::env::var(ER_SMALL_ENV).ok().as_deref()))
}

/// 窓の小さい経路が要る「残りチャンク数」の下限 (task 486)。
///
/// 1 = 先読みするトークンの後ろに 1 チャンクでも attention があれば試す。
pub const EARLY_ROUTE_SMALL_MIN_REST_CHUNKS: usize = 1;

/// 窓の小さい経路の判定 (純関数)。
///
/// [`early_route_window_ok`] の下限を 1 チャンクへ緩めただけ。1 チャンクで
/// 終わる層 (窓なし) と `nt0 == 0` は false のまま。
pub fn early_route_small_ok(nt0: usize, nt_all: usize) -> bool {
    if nt0 == 0 || nt_all <= nt0 {
        return false;
    }
    nt_all - nt0 >= nt0.saturating_mul(EARLY_ROUTE_SMALL_MIN_REST_CHUNKS)
}

/// ディスク判定に要る最小の実測バイト数 (これ未満は「まだ分からない」= false)。
pub const ER_SMALL_MIN_BYTES: usize = 256 << 20;

/// ディスク判定の上限 (GB/s)。これより速い = page cache / RAM tier から来ている。
///
/// 実測 (lab t482b、UD-Q4_K_XL): 3,826 cold 43.5 GB / 7.32 s = **5.9 GB/s**、
/// 14k cold 52.3 GB / 7.37 s = **7.1 GB/s**。既定モデル (UD-IQ3_XXS) は
/// 3,826 の prefill が 2.1 s で、同じ 40 GB 前後を page cache から引くので
/// 20 GB/s 前後になる。12 GB/s はその間に置いた。
pub const ER_SMALL_MAX_GBS: f64 = 12.0;

/// 先読みを「ディスクから読んでいる層」に限る判定 (純関数)。
///
/// `bytes` / `copy_ns` はストリームが積んだ実測 ([`stream_copy_rate`])。
/// bytes/ns はそのまま GB/s。実測がまだ薄い (`ER_SMALL_MIN_BYTES` 未満) か
/// `copy_ns == 0` なら false (先読みしない)。
pub fn er_small_disk_bound(bytes: u64, copy_ns: u64) -> bool {
    if copy_ns == 0 || bytes < ER_SMALL_MIN_BYTES as u64 {
        return false;
    }
    let gbs = bytes as f64 / copy_ns as f64;
    gbs <= ER_SMALL_MAX_GBS
}

/// このリクエストでストリームが積んだ (バイト, 写しの ns)。
///
/// 窓の小さい経路のディスク判定に使う (読み取り専用。数値経路には触れない)。
pub fn stream_copy_rate() -> (u64, u64) {
    (
        STREAM_BYTES.load(Ordering::Relaxed),
        STREAM_COPY_NS.load(Ordering::Relaxed),
    )
}

// ---------------------------------------------------------------------------
// task 609: 窓が**広い**層の先読みも、ストリームが page cache 速度なら止める
// (`DENNO_PF_ER_PAGE_HIT`)
// ---------------------------------------------------------------------------
//
// # なぜ (lab t609a の 14k、`model=flash-next-UD-IQ3_XXS`)
//
// 既定モデルの 14k cold は expert の 28,015 MB のうち **18,328 MB を `pread`** で
// 読んでいた (`[exp-pf-stream] pread_MB=18328.5 ra_ms=1110.0`)。しかし同じ行の
// `io_read_MB=782` が示すとおり、その 18.3 GB は **page cache から来ている**
// (`ER_SMALL_MAX_GBS` = 12 GB/s の判定は 16.5 GB/s で「ディスクではない」)。
// それでも窓の広い層は先読みしていた (窓の判定 `early_route_window_ok` に
// レートの条件が無い) ため、次の 5 往復を払っていた:
//
// 1. page cache → `rc_plan` (pread の読み)
// 2. `rc_plan` のページを書く
// 3. `rc_plan` → pinned のバウンス (MoE の写し)
// 4. バウンスを書く
// 5. DMA がバウンスを読み直す (VRAM へ)
//
// 先読みをしないときは 3 往復 (page cache → バウンス、バウンス → VRAM) で済む。
// 増える 2 往復 = 36.6 GB は、14k の壁 5.5 s のうち DDR で 0.5-0.6 s に相当する
// (**推定**。DDR 62 GB/s)。さらに先読み自身のホスト時間 (`sub other pf_er`) が
// 14k で 242 ms あった。
//
// # 何をしないか
//
// - ディスクから読んでいる層 (UD-Q4_K_XL の 5.9-7.1 GB/s) は**従来どおり先読み**
//   する。判定は実測が `ER_SMALL_MIN_BYTES` 以上たまってから (`er_stream_page_hit`)。
// - 値は 1 バイトも変えない (先読みを飛ばすだけで、MoE は同じバイト列を
//   mmap から写す)。md5 は全 COND で SAME が期待値。
pub const ER_PAGE_HIT_ENV: &str = "DENNO_PF_ER_PAGE_HIT";

/// [`ER_PAGE_HIT_ENV`] の既定 (**lab t609c で採ったので on**)。切り戻しは `=0`。
///
/// 14k cold の壁が baseline の中央値 5,277 ms (5,277 / 5,453 / 5,196 の 3 本) から
/// **5,053 ms** (5,148 / 4,959 の 2 本) へ **-4.2%** (中央値。平均は -4.8%)。
/// `gpu_busy` は 4,159/4,143/4,171 対 4,143/4,144 で**不変** (±0.3%) なので、
/// 差は露出ホスト時間 (`other` の `pf_er` + readahead の join) から出ている。
/// 3,826 cold は 2.18/2.19/2.14 → 2.18/2.13 ms (中央値 -1.1%、悪化ではない)、
/// decode 12.1-12.3 ms/tok と短い decode 9.8-9.9 は不変、md5 は全 COND 全 6 文脈
/// SAME、errors 0。発火の証拠: `er_ph_layers=47`、`pread_MB` 18,465 -> 333、
/// `ra_ms` 1,068.7 -> 40.2。
pub const DEFAULT_ER_PAGE_HIT: bool = true;

/// [`ER_PAGE_HIT_ENV`] の解釈 (純関数)。未設定・空は既定、明示的な真値だけ on。
pub fn er_page_hit_from_value(v: Option<&str>) -> bool {
    match v.map(str::trim).map(|s| s.to_ascii_lowercase()).as_deref() {
        Some(s) if matches!(s, "1" | "on" | "true" | "yes") => true,
        Some(s) if matches!(s, "0" | "off" | "false" | "no") => false,
        _ => DEFAULT_ER_PAGE_HIT,
    }
}

#[cfg(test)]
static ER_PAGE_HIT_FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(test)]
pub fn set_er_page_hit_for_test(v: Option<bool>) {
    ER_PAGE_HIT_FORCE.store(
        match v {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Relaxed,
    );
}

/// 窓の広い層の先読みを page cache 速度で止めるか (プロセスで 1 回だけ env を読む)。
pub fn er_page_hit_on() -> bool {
    #[cfg(test)]
    {
        match ER_PAGE_HIT_FORCE.load(Ordering::Relaxed) {
            1 => return false,
            2 => return true,
            _ => {}
        }
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        er_page_hit_from_value(std::env::var(ER_PAGE_HIT_ENV).ok().as_deref())
    })
}

/// task 4906: `DENNO_PF_HOST_PREP_OPT` — 層優先 prefill の 1 チャンク目の
/// router top-k を**層ごとに 1 回だけ**解き、`pf_early_route_prefetch` と
/// `pf_preup_layer` (task 4306) で同じ結果を使い回す。**既定 on** (lab t4906b)。
///
/// # lab t4906b の実測 (depth8kaux、14k cold、DROP_CACHE、4 COND b/r/r2/b2)
///
/// `sub other pf_er` は base 160.9 / 159.2 ms に対し rev 115.4 / 111.8 ms で
/// **-29% (-47 ms)**。発火は `[pf-lm-dbg] router_reuse=48` (base は 0)。
/// 14k の壁は 5,331.2 (base2) 対 5,239.6 / 5,336.8 ms (-1.7% / +0.1%)、
/// `gpu_busy` 2,086.6 対 2,110.2 / 2,134.5 (+1.1 / +2.3%、同じコードの COND 間の
/// ばらつき 2.3% の内側)、decode 11.6 対 11.5 / 11.0 ms/tok、`up_MB` 20,017 対
/// 19,763 / 20,105、errors 0、md5 は安定な文脈で SAME、VRAM 差 0。
/// base の 14k 1 本は既知の cuMemAlloc 失敗 (3 層 CPU) で壊れたので捨てた。
/// 壁は動かない (gpu_busy が 40%) が、削ったのは同じ入力の router をもう 1 回
/// 解く仕事だけで、値は 1 バイトも変わらない。切り戻しは `=0`。
///
/// # 何を直すか (P4841 の台帳、既定モデル 14k cold)
///
/// `sub other pf_er=102.2 ms` は層 1 回 x 48 層。この区間には 2 つの関数が
/// 入っていて、**どちらも同じ入力 (`pf_lm_mixed_ptr(0)`) で
/// `pf_router_dev_topk` を解き直す** (router GEMV + 同期 D2H を 2 回)。
/// 入力も重みも同じなので結果は決定論的に同じで、2 回目は捨てられる。
///
/// さらに、ストリームの実測が page cache 速度のとき (`er_stream_page_hit`、
/// task 609 と同じ判定) は `pf_preup_layer` の前倒しごと降りる。page cache から
/// 来る重みを arena へ写しても 1 バイトも得をせず、router の GPU 仕事と同期
/// (層あたり 2 ms 級 x 48 層) だけを払うため。
///
/// 値は 1 バイトも変えない (MoE 本体は従来どおり全トークンで routing を
/// 解き直す。使い回すのは先読みの expert 選択だけ)。
pub const HOST_PREP_OPT_ENV: &str = "DENNO_PF_HOST_PREP_OPT";

/// テスト用の上書き (0 = env を見る / 1 = 強制 off / 2 = 強制 on)。
#[cfg(test)]
static HOST_PREP_FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// テストから [`host_prep_opt`] を固定する (`None` で env の解釈に戻る)。
#[cfg(test)]
pub fn set_host_prep_opt_for_test(v: Option<bool>) {
    HOST_PREP_FORCE.store(
        match v {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        },
        Ordering::Relaxed,
    );
}

/// [`HOST_PREP_OPT_ENV`] が有効か (プロセスで 1 回だけ env を読む)。
///
/// リテラル既定は読み取りサイトに 1 行で置く (既定台帳の走査のため)。
pub fn host_prep_opt() -> bool {
    #[cfg(test)]
    {
        match HOST_PREP_FORCE.load(Ordering::Relaxed) {
            1 => return false,
            2 => return true,
            _ => {}
        }
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        denno_telemetry::env_parse::bool_or(std::env::var("DENNO_PF_HOST_PREP_OPT").ok().as_deref(), true)
    })
}

/// ストリームの実測が「ディスクではない」と言っているか (純関数)。
///
/// [`er_small_disk_bound`] の裏返しだが、**実測が薄いあいだは false**
/// (まだ分からない = 先読みする側に倒す)。bytes/ns はそのまま GB/s。
pub fn er_stream_page_hit(bytes: u64, copy_ns: u64) -> bool {
    if copy_ns == 0 || bytes < ER_SMALL_MIN_BYTES as u64 {
        return false;
    }
    let gbs = bytes as f64 / copy_ns as f64;
    gbs > ER_SMALL_MAX_GBS
}

/// task 609: 先読みを page cache 速度で止めた層の数 (発火の証拠)。
static ER_PH_LAYERS: AtomicU64 = AtomicU64::new(0);

/// 1 層ぶん止めた (診断用)。
pub fn note_er_page_hit() {
    ER_PH_LAYERS.fetch_add(1, Ordering::Relaxed);
}

/// [`ER_PH_LAYERS`] を読む (テストと `[exp-pf-stream]` 用)。
pub fn er_page_hit_layers() -> u64 {
    ER_PH_LAYERS.load(Ordering::Relaxed)
}

/// 止めた層の数を 0 に戻す。
pub fn er_page_hit_reset() {
    ER_PH_LAYERS.store(0, Ordering::Relaxed);
}

/// 窓の小さい経路を通すか (純関数)。分岐の条件は全部ここに集める。
///
/// - `wide` = task 474 の規則 (残り 4 チャンク以上)。広い窓が立っていれば
///   狭い窓の判定は要らない (二重に先読みしない)。
/// - `small_on` = `DENNO_PF_ER_SMALL`。
/// - `nt0` / `nt_all` / `bytes` / `copy_ns` は [`early_route_small_ok`] と
///   [`er_small_disk_bound`] へそのまま渡す。
///
/// lab t486a で勝ったので `small_on` の既定は on (`DENNO_PF_ER_SMALL=0` で切る)。
pub fn er_small_pass(
    wide: bool,
    small_on: bool,
    nt0: usize,
    nt_all: usize,
    bytes: u64,
    copy_ns: u64,
) -> bool {
    !wide
        && small_on
        && early_route_small_ok(nt0, nt_all)
        && er_small_disk_bound(bytes, copy_ns)
}

/// 先読みの台帳 (層数 / expert 本数 / バイト / 呼び出し回数)。
///
/// task 474: 実行役の join と読み終えるまでの時間は置き場の側
/// ([`rc_join`] / [`note_rc_read_ns`]) が持つ。ここは「何層ぶん投げたか」だけ。
static ER_LAYERS: AtomicU64 = AtomicU64::new(0);
static ER_EXPERTS: AtomicU64 = AtomicU64::new(0);
static ER_BYTES: AtomicU64 = AtomicU64::new(0);
static ER_CALLS: AtomicU64 = AtomicU64::new(0);

/// 1 層ぶんの先読みを積んだ (診断用)。
pub fn note_early_route(experts: usize, bytes: usize, calls: usize) {
    ER_LAYERS.fetch_add(1, Ordering::Relaxed);
    ER_EXPERTS.fetch_add(experts as u64, Ordering::Relaxed);
    ER_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
    ER_CALLS.fetch_add(calls as u64, Ordering::Relaxed);
}

/// `[exp-pf-stream]` の末尾へ足す台帳 (発火していなければ空)。
pub fn early_route_stats() -> String {
    let n = ER_LAYERS.load(Ordering::Relaxed);
    // task 609: page cache 速度で先読みを止めた層の数 (発火の証拠)。
    let ph = er_page_hit_layers();
    let ph_txt = if ph > 0 {
        format!(" er_ph_layers={ph}")
    } else {
        String::new()
    };
    if n == 0 {
        return ph_txt;
    }
    let mb = ER_BYTES.load(Ordering::Relaxed) as f64 / 1e6;
    format!(
        " er_layers={n} er_experts={} er_MB={mb:.1} er_calls={}{ph_txt}",
        ER_EXPERTS.load(Ordering::Relaxed),
        ER_CALLS.load(Ordering::Relaxed)
    )
}

/// 先読みの台帳を 0 に戻す。
pub fn early_route_stats_reset() {
    for c in [&ER_LAYERS, &ER_EXPERTS, &ER_BYTES, &ER_CALLS] {
        c.store(0, Ordering::Relaxed);
    }
}


/// `part` の `off..off+len` をページキャッシュへ先に読む (Linux の `readahead(2)`)。
///
/// - ユーザー側のバッファを持たない (カーネルがページキャッシュを埋めるだけ)。
/// - 戻り値は**投げたバイト数** (0 = パートが開けていない / Linux 以外)。
/// - 呼び出しは待たない (カーネルが非同期に読む)。読み終わっていないページを
///   触ると、あとからの `pread` はそのページの完了を待つだけ (二重読みはしない)。
pub fn readahead_part(part: u32, off: u64, len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    let Some(Some(f)) = PARTS.get().and_then(|v| v.get(part as usize)) else {
        return 0;
    };
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn readahead(fd: i32, offset: i64, count: usize) -> isize;
        }
        const PER_CALL: usize = 1 << 30; // 1 GiB ずつ投げる (巨大範囲を分割)
        let fd = f.as_raw_fd();
        let mut done = 0usize;
        while done < len {
            let n = (len - done).min(PER_CALL);
            let r = unsafe { readahead(fd, (off + done as u64) as i64, n) };
            if r < 0 {
                break;
            }
            done += n;
        }
        done
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (f, off);
        0
    }
}

// ---------------------------------------------------------------------------
// task 474: 先読みを「捨てる」のをやめて RAM に置き、MoE の写しがそこから取る
// ---------------------------------------------------------------------------
//
// task 470 の実測: 1 チャンク目の routing を解いて **残りチャンクの attention の
// あいだ** に expert を読む窓は実在する (3,826 で 1 層 9.5 ms、14k で 62 ms) が、
// (a) `readahead(2)` はほぼ無効、(b) 背景 pread で捨ててもページキャッシュに
// 残らず、`copy_s` が縮んだのは投げたバイトの 11-28% だけだった。
//
// そこで **読んだバイトをプロセスの RAM に置く**。MoE の写し
// (`pf_copy_into_pin`) は、同じ (パート, 絶対オフセット, 長さ) が置き場にあれば
// ディスクを読まずに memcpy する。値はバイト単位で同じなので**数値は 1 bit も
// 変わらない** (読む場所が変わるだけ)。
//
// 置き場は 1 層ぶんを使い回す。1 本の expert は約 3 MB、窓の中で読める量は
// `DENNO_PF_EARLY_ROUTE` の予算 (既定: 残りトークン × 24 KiB) で決まる。

/// `DENNO_PF_RA_CACHE_MB`: 先読みの置き場 (MiB)。**既定 512**。
///
/// 1 層ぶんしか使わない。14k の予算は 287 MB (24 KiB × 11,970 tok) なので
/// 512 MiB あれば足りる。0 にすると置き場を作らない (先読みもしない)。
pub const RC_CACHE_MB_ENV: &str = "DENNO_PF_RA_CACHE_MB";

/// [`RC_CACHE_MB_ENV`] の既定 (MiB)。
pub const DEFAULT_RC_CACHE_MB: usize = 512;

/// `DENNO_PF_RA_THREADS`: 先読みの並列度。**既定 32** (task 602 で 8 -> 32)。
///
/// 窓のあいだディスクを回す本数。コピー側は 16 本 (`DENNO_PF_PREAD_THREADS`、task 606) だが、
/// t470d の実測 (14 本で 3.2-5.5 GB/s) を見て task 474 は 8 本にしていた。
///
/// # なぜ 32 か (lab t602b、UD-Q4_K_XL、depth8k、8 本の既定 CONDs と対)
///
/// 8 本では先読みが **時間で切られて** 置き場へ入るバイトが予算の 6 割しか無かった
/// (`ra_MB` 11,339 / 11,284 対 `er_MB` 18,880)。16/32 本にすると `ra_MB` は
/// 16,776 / 17,679 (+48/+56%) になり、**ディスクから読むバイトが 7 GB 減る**
/// (`nc_miss_MB`=O_DIRECT 23,134 / 19,510 -> 16,042 / 15,743)。
/// 14k cold の壁は 11,598.5 / 10,532.5 -> **9,550.4 / 9,503.2 ms**
/// (対 b -17.7/-18.1%、対 b2 -9.3/-9.8%)、`ready_s` 7.06 / 6.27 -> 5.54 / 5.41、
/// `copy_s` 19.17 / 16.83 -> 14.53 / 14.15。3,826 は柵の内側 (-3.7 .. +1.1%)、
/// decode 12.0-12.2 ms/tok で不変、md5 は cold 2 文脈が全 COND SAME。
pub const RC_THREADS_ENV: &str = "DENNO_PF_RA_THREADS";

/// [`RC_THREADS_ENV`] の既定 (task 602 で 8 -> 32。切り戻しは `=8`)。
///
/// task 486 は「24 本にすると窓を越えて MoE の写しと帯域を奪い合う」として 8 のまま
/// にしたが、そのときの MoE の写しは**1 本の pread プールを共有**していた。
/// task 558/570 で上げスレッドごとのプール (32 本 x 3) と O_DIRECT バウンスが
/// 既定になってからは、先読みを太くしても写しを止めない (t602b の `ready_s` が
/// 両方の 8 本 CONDs より短い)。上限 32 は [`rc_threads_from_value`] の丸めのまま。
pub const DEFAULT_RC_THREADS: usize = 32;

/// [`RC_CACHE_MB_ENV`] の解釈 (純関数)。0 は「置き場なし」、それ以外は
/// 32..=2048 MiB に丸める。
pub fn rc_cache_mb_from_value(v: Option<&str>) -> usize {
    match v.map(str::trim) {
        Some("") | None => DEFAULT_RC_CACHE_MB,
        Some(s) => match s.parse::<usize>() {
            Ok(0) => 0,
            Ok(n) => n.clamp(32, 2048),
            Err(_) => DEFAULT_RC_CACHE_MB,
        },
    }
}

/// 置き場のバイト数。
///
/// task 814: `DENNO_PF_RC_CACHE_MB` が未設定ならメモリ空きに応じた配分
/// ([`super::pf_budget`]) を使う (空きが十分なら [`DEFAULT_RC_CACHE_MB`])。
pub fn rc_cache_bytes() -> usize {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    match *V.get_or_init(|| {
        std::env::var(RC_CACHE_MB_ENV)
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(|s| rc_cache_mb_from_value(Some(&s)))
    }) {
        Some(mb) => mb << 20,
        None => super::pf_budget::tuning().rc_cache_mb << 20,
    }
}

/// [`RC_THREADS_ENV`] の解釈 (純関数)。1..=32。
pub fn rc_threads_from_value(v: Option<&str>) -> usize {
    match v.map(str::trim) {
        Some("") | None => DEFAULT_RC_THREADS,
        Some(s) => match s.parse::<usize>() {
            Ok(0) => DEFAULT_RC_THREADS,
            Ok(n) => n.clamp(1, 32),
            Err(_) => DEFAULT_RC_THREADS,
        },
    }
}

/// 先読みの並列度。
///
/// task 814: `DENNO_PF_RA_THREADS` が未設定ならメモリ空きに応じた配分
/// ([`super::pf_budget`]) を使う (空きが十分なら [`DEFAULT_RC_THREADS`])。
pub fn rc_threads() -> usize {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    match *V.get_or_init(|| {
        std::env::var(RC_THREADS_ENV)
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(|s| rc_threads_from_value(Some(&s)))
    }) {
        Some(n) => n,
        None => super::pf_budget::tuning().ra_threads,
    }
}

/// 置き場の 1 エントリ。`base` は [`RcBuf`] の先頭からのオフセット。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RcEnt {
    pub file: u32,
    pub off: u64,
    pub len: u32,
    pub base: u32,
}

/// `(file, off, len)` = ディスク上の範囲を、置き場のどの位置へ読むか。
///
/// [`rc_layout`] の戻り値の 1 本。`base` は置き場の先頭からのバイト。
pub type RcJob = (u32, u32, u64, u32);

/// 先読みの範囲を置き場のオフセットへ割り当てる (純関数)。
///
/// `runs` は **(パート, 絶対オフセット, 長さ)** を MoE が読む順に並べたもの。
/// 先頭から `cap` バイトに収まる手前までを割り当てる (expert 昇順の先頭 =
/// MoE が最初に読むぶん)。戻り値は (割り当て, 合計バイト)。1 本も入らなければ
/// `None`。
pub fn rc_layout(runs: &[(u32, u64, usize)], cap: usize) -> Option<(Vec<RcJob>, usize)> {
    let mut jobs: Vec<RcJob> = Vec::with_capacity(runs.len());
    let mut at = 0usize;
    for &(file, off, len) in runs {
        if len == 0 {
            continue;
        }
        if at.saturating_add(len) > cap {
            break;
        }
        jobs.push((at as u32, file, off, len as u32));
        at += len;
    }
    if jobs.is_empty() {
        return None;
    }
    Some((jobs, at))
}

/// 置き場そのもの (プロセスで 1 回だけ確保し、層ごとに使い回す)。
///
/// 中身は先読みスレッドが**互いに重ならない範囲**へ書き、書き終えた範囲だけを
/// 索引へ入れる (読みかけのバイトを MoE が掴まない)。
pub struct RcBuf {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: 確保した領域は解放しない (プロセスの終わりまで有効)。書き込みは
// `rc_layout` が割り当てた重ならない範囲だけで、索引への登録は `rc_commit_one`
// (Mutex) を通す。読み出しは登録済みの範囲だけ。
unsafe impl Send for RcBuf {}
unsafe impl Sync for RcBuf {}

impl RcBuf {
    /// 置き場の先頭。
    pub fn ptr(&self) -> *mut u8 {
        self.ptr
    }
    /// 置き場のバイト数。
    pub fn len(&self) -> usize {
        self.len
    }
    /// 空か。
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

static RC_BUF: std::sync::OnceLock<Option<std::sync::Arc<RcBuf>>> = std::sync::OnceLock::new();

/// 置き場を用意する (初回だけ確保する)。0 バイト設定なら `None`。
fn rc_buf() -> Option<std::sync::Arc<RcBuf>> {
    RC_BUF
        .get_or_init(|| {
            let n = rc_cache_bytes();
            if n == 0 {
                return None;
            }
            let mut v = vec![0u8; n].into_boxed_slice();
            let ptr = v.as_mut_ptr();
            std::mem::forget(v);
            Some(std::sync::Arc::new(RcBuf { ptr, len: n }))
        })
        .clone()
}

struct RcIdx {
    ents: Vec<RcEnt>,
}

static RC_IDX: std::sync::Mutex<RcIdx> = std::sync::Mutex::new(RcIdx { ents: Vec::new() });

/// 先読みを止めるか (MoE が始まったら窓は終わり)。
static RC_STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// 先読みの実行役 (高々 1 本)。
static RC_WORKER: std::sync::Mutex<Option<std::thread::JoinHandle<()>>> =
    std::sync::Mutex::new(None);

/// 置き場に載ったバイト / MoE が置き場から取ったバイト / その本数 / 外れた本数。
static RC_BYTES: AtomicU64 = AtomicU64::new(0);
static RC_HIT_BYTES: AtomicU64 = AtomicU64::new(0);
static RC_HIT_CALLS: AtomicU64 = AtomicU64::new(0);
static RC_MISS_CALLS: AtomicU64 = AtomicU64::new(0);
/// 先読みが読み終えるまでの時間 (層ごとの最大を積む)。
static RC_READ_NS: AtomicU64 = AtomicU64::new(0);

/// 前の層の実行役を回収する (まだ走っていれば止めてから待つ)。
pub fn rc_join() {
    RC_STOP.store(true, Ordering::Relaxed);
    let Ok(mut g) = RC_WORKER.lock() else {
        return;
    };
    if let Some(h) = g.take() {
        let _ = h.join();
    }
}

/// 窓の終わりを知らせる (実行役は次の範囲の手前で止まる)。
pub fn rc_stop() {
    RC_STOP.store(true, Ordering::Relaxed);
}

/// 先読みが止められたか (実行役が範囲ごとに見る)。
pub fn rc_stopped() -> bool {
    RC_STOP.load(Ordering::Relaxed)
}

/// 索引の本数 (ロックを取らずに「載っていない」を判定するため)。
static RC_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// 索引を空にする (置き場のバイトは消さない)。
pub fn rc_clear() {
    if let Ok(mut g) = RC_IDX.lock() {
        g.ents.clear();
    }
    RC_N.store(0, Ordering::Relaxed);
}

/// 1 層ぶんの先読みを始める。
///
/// 前の層の実行役を回収し、索引を空にし、`runs` を置き場へ割り当てて返す
/// (読み込みは呼び出し側が別スレッドで行い、[`rc_commit_one`] で索引へ入れる)。
pub fn rc_plan(runs: &[(u32, u64, usize)]) -> Option<(std::sync::Arc<RcBuf>, Vec<RcJob>)> {
    rc_join();
    rc_clear();
    let buf = rc_buf()?;
    let (jobs, _total) = rc_layout(runs, buf.len())?;
    RC_STOP.store(false, Ordering::Relaxed);
    Some((buf, jobs))
}

/// 実行役を登録する (次の層の [`rc_plan`] が回収する)。
pub fn rc_worker_set(h: std::thread::JoinHandle<()>) {
    if let Ok(mut g) = RC_WORKER.lock() {
        if let Some(old) = g.replace(h) {
            let _ = old.join();
        }
    }
}

/// 1 範囲を読み終えたので索引へ入れる (読みかけを見せない)。
pub fn rc_commit_one(file: u32, off: u64, len: usize, base: u32) {
    if len == 0 || len > u32::MAX as usize {
        return;
    }
    if let Ok(mut g) = RC_IDX.lock() {
        g.ents.push(RcEnt {
            file,
            off,
            len: len as u32,
            base,
        });
        RC_N.store(g.ents.len(), Ordering::Relaxed);
        RC_BYTES.fetch_add(len as u64, Ordering::Relaxed);
    }
}

/// 置き場に `(file, off, len)` がちょうど載っているか。
pub fn rc_has(file: u32, off: u64, len: usize) -> bool {
    if RC_N.load(Ordering::Relaxed) == 0 {
        return false;
    }
    let Ok(g) = RC_IDX.lock() else {
        return false;
    };
    g.ents
        .iter()
        .any(|e| e.file == file && e.off == off && e.len as usize == len)
}

/// 置き場から `dst` へ写す。載っていなければ false (呼び出し側がディスクへ落ちる)。
///
/// # Safety
///
/// `dst` は `len` バイト以上書ける領域を指すこと。
pub unsafe fn rc_copy_into(file: u32, off: u64, len: usize, dst: *mut u8) -> bool {
    if len == 0 || dst.is_null() {
        return false;
    }
    if RC_N.load(Ordering::Relaxed) == 0 {
        return false;
    }
    let Ok(g) = RC_IDX.lock() else {
        return false;
    };
    let Some(e) = g
        .ents
        .iter()
        .find(|e| e.file == file && e.off == off && e.len as usize == len)
    else {
        RC_MISS_CALLS.fetch_add(1, Ordering::Relaxed);
        return false;
    };
    let src = unsafe { rc_buf_ptr().add(e.base as usize) };
    unsafe {
        std::ptr::copy_nonoverlapping(src, dst, len);
    }
    RC_HIT_BYTES.fetch_add(len as u64, Ordering::Relaxed);
    RC_HIT_CALLS.fetch_add(1, Ordering::Relaxed);
    true
}

/// 置き場の先頭 (索引が空でないときだけ呼ばれる)。
fn rc_buf_ptr() -> *const u8 {
    match RC_BUF.get().and_then(|b| b.as_ref()) {
        Some(b) => b.ptr as *const u8,
        None => std::ptr::null(),
    }
}

/// 先読み専用の rayon プール (プロセスで 1 個)。
///
/// 層ループの rayon を奪わないよう、置き場を埋めるスレッドは専用にする。
pub fn rc_pool(nt: usize) -> Option<&'static rayon::ThreadPool> {
    use std::sync::OnceLock;
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(nt.max(1))
            .thread_name(|i| format!("pf-ra-{i}"))
            .build()
            .ok()
    })
    .as_ref()
}

/// 先読みが 1 層ぶん読み終えるまでの時間を積む (診断)。
pub fn note_rc_read_ns(ns: u64) {
    RC_READ_NS.fetch_add(ns, Ordering::Relaxed);
}

/// 置き場の台帳 (`[exp-pf-stream]` の末尾へ足す。載っていなければ空)。
pub fn rc_stats() -> String {
    let bytes = RC_BYTES.load(Ordering::Relaxed);
    let hit = RC_HIT_BYTES.load(Ordering::Relaxed);
    let miss = RC_MISS_CALLS.load(Ordering::Relaxed);
    if bytes == 0 && hit == 0 && miss == 0 {
        return String::new();
    }
    let ms = RC_READ_NS.load(Ordering::Relaxed) as f64 / 1e6;
    let hit_mb = hit as f64 / 1e6;
    let put_mb = bytes as f64 / 1e6;
    let pct = if bytes > 0 {
        hit as f64 * 100.0 / bytes as f64
    } else {
        0.0
    };
    format!(
        " ra_MB={put_mb:.1} ra_hit_MB={hit_mb:.1} ra_hit={} ra_miss={miss} ra_ms={ms:.1} ra_pct={pct:.0}",
        RC_HIT_CALLS.load(Ordering::Relaxed)
    )
}

/// 置き場の台帳を 0 に戻す。
pub fn rc_stats_reset() {
    for c in [&RC_BYTES, &RC_HIT_BYTES, &RC_HIT_CALLS, &RC_MISS_CALLS] {
        c.store(0, Ordering::Relaxed);
    }
    RC_READ_NS.store(0, Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// 1 リクエストぶんの観測 (REPORT 用)
// ---------------------------------------------------------------------------

static LOOKUPS: AtomicU64 = AtomicU64::new(0);
static HITS: AtomicU64 = AtomicU64::new(0);
static LAYERS: AtomicU64 = AtomicU64::new(0);
static EXPERTS: AtomicU64 = AtomicU64::new(0);
static ROWS: AtomicU64 = AtomicU64::new(0);
static GPU_NS: AtomicU64 = AtomicU64::new(0);
static KERNEL_NS: AtomicU64 = AtomicU64::new(0);
static D2H_NS: AtomicU64 = AtomicU64::new(0);
static ADD_NS: AtomicU64 = AtomicU64::new(0);
static UPLOADS: AtomicU64 = AtomicU64::new(0);
static UPLOAD_NS: AtomicU64 = AtomicU64::new(0);
static SKIP_LAYERS: AtomicU64 = AtomicU64::new(0);
/// task 162: ストリーミングで GPU に載せた層の数。
static STREAM_LAYERS: AtomicU64 = AtomicU64::new(0);
/// task 333: 上げスレッドを使わない写しでやり直した回数 (`DENNO_PF_STREAM_RETRY`)。
static STREAM_RETRY: AtomicU64 = AtomicU64::new(0);
/// task 379: `DENNO_PF_GDN_WB_LAST` で飛ばした GDN 状態の書き戻し回数
/// (1 回 = conv + ssm の 2 本)。ゲートが効いた証拠として `[exp-pf-stream]` に出す。
static GDN_WB_SKIPS: AtomicU64 = AtomicU64::new(0);
/// task 261: 旧 4 型 (Q8_0 / Q5_1 / Q4_K / Q5_K) の prefill GPU 経路。
/// `QUANT_PF_LAYERS` = GPU で回し切った層、`QUANT_PF_SKIPS` = 途中で諦めた層。
static QUANT_PF_LAYERS: AtomicU64 = AtomicU64::new(0);
static QUANT_PF_ROWS: AtomicU64 = AtomicU64::new(0);
static QUANT_PF_HITS: AtomicU64 = AtomicU64::new(0);
static QUANT_PF_SKIPS: AtomicU64 = AtomicU64::new(0);
static QUANT_PF_NS: AtomicU64 = AtomicU64::new(0);
/// task 162: ステージングへ上げた expert 本数 (層またぎの再送を含む)。
static STREAM_EXPERTS: AtomicU64 = AtomicU64::new(0);
/// task 162: ステージングへ上げたバイト数。
static STREAM_BYTES: AtomicU64 = AtomicU64::new(0);
/// task 510: 層の選択 expert のうち **VRAM 常駐から回せた** 本数とバイト数。
///
/// `experts` / `up_MB` はステージングへ上げたぶんだけを数えるので、常駐が
/// 実際に効いているかはこの 2 本と並べないと読めない (`req_MB` は層の
/// 選択 expert 全体のバイト数 = 常駐 + ミス)。
static STREAM_RES_EXPERTS: AtomicU64 = AtomicU64::new(0);
static STREAM_RES_BYTES: AtomicU64 = AtomicU64::new(0);
static STREAM_ALL_EXPERTS: AtomicU64 = AtomicU64::new(0);
static STREAM_ALL_BYTES: AtomicU64 = AtomicU64::new(0);
/// task 162: H2D の完了待ちで止まった時間 (重なりの指標)。
static STREAM_WAIT_NS: AtomicU64 = AtomicU64::new(0);
/// task 162: ホストのバウンスバッファへの写しの所要。
static STREAM_COPY_NS: AtomicU64 = AtomicU64::new(0);
/// task 165: H2D の積み込み (cuMemcpyHtoDAsync + イベント記録) の所要。
static STREAM_ENQ_NS: AtomicU64 = AtomicU64::new(0);
/// task 165: 上げ専用スレッドの順番待ち (計算スレッドが ready を待った時間)。
static STREAM_READY_NS: AtomicU64 = AtomicU64::new(0);
/// task 165: ステージングの再利用待ち (前のグループの計算完了待ち)。
static STREAM_SLOT_NS: AtomicU64 = AtomicU64::new(0);
/// task 233: スロット再利用前の「計算完了イベント」待ち (診断。今まで台帳に出ていなかった)。
static STREAM_USE_NS: AtomicU64 = AtomicU64::new(0);
/// task 324: H2D の完了を**計算ストリーム**に待たせたグループ数 (ゲートの発火の証拠)。
static STREAM_GPUWAIT: AtomicU64 = AtomicU64::new(0);
/// task 324: 層の終端で同期を省いた回数 (ゲートの発火の証拠)。
static STREAM_NOSYNC: AtomicU64 = AtomicU64::new(0);
/// task 162: ステージングへ載せた expert の行数 (1 本あたりの行数を出すため)。
static STREAM_ROWS: AtomicU64 = AtomicU64::new(0);
/// task 162: 上げの回数 (グループ数)。
static STREAM_GROUPS: AtomicU64 = AtomicU64::new(0);
/// task 162: ステージングに載らず CPU に残した expert 本数。
static STREAM_SPILL: AtomicU64 = AtomicU64::new(0);
/// task 162: CPU に残したミスの計算に要した時間。
static STREAM_CPU_MISS_NS: AtomicU64 = AtomicU64::new(0);
/// task 162: 最初のグループで測った実 H2D 速度 (GB/s × 1000、0 = 未測)。
static STREAM_PROBE_MBPS: AtomicU64 = AtomicU64::new(0);
/// task 227: `cuMemHostRegister` を試したバイト数 / 通ったバイト数 / 回数 / 時間。
static REG_BYTES: AtomicU64 = AtomicU64::new(0);
static REG_OK_BYTES: AtomicU64 = AtomicU64::new(0);
static REG_CALLS: AtomicU64 = AtomicU64::new(0);
static REG_NS: AtomicU64 = AtomicU64::new(0);
/// task 227: 通ったフラグ (u32::MAX = まだ通っていない)。
static REG_FLAGS: AtomicU64 = AtomicU64::new(u32::MAX as u64);

/// task 227: `cuMemHostRegister` の 1 回ぶんを積む。
pub fn note_reg(bytes: usize, ok: bool, ns: u64, flags: u32) {
    REG_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
    REG_CALLS.fetch_add(1, Ordering::Relaxed);
    REG_NS.fetch_add(ns, Ordering::Relaxed);
    if ok {
        REG_OK_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
        REG_FLAGS.store(flags as u64, Ordering::Relaxed);
    }
}

/// 1 層ぶんの参照を積む (`lookups` = 選択 expert 数、`hits` = 載っていた数)。
pub fn note_lookup(lookups: u32, hits: u32) {
    LOOKUPS.fetch_add(lookups as u64, Ordering::Relaxed);
    HITS.fetch_add(hits as u64, Ordering::Relaxed);
}

/// 1 層ぶんの GPU 実行を積む (`rows` = GPU に載った行数、`experts` = 本数)。
pub fn note_layer(rows: u32, experts: u32, gpu_ns: u64) {
    LAYERS.fetch_add(1, Ordering::Relaxed);
    ROWS.fetch_add(rows as u64, Ordering::Relaxed);
    EXPERTS.fetch_add(experts as u64, Ordering::Relaxed);
    GPU_NS.fetch_add(gpu_ns, Ordering::Relaxed);
}

/// 1 層ぶんの発行〜同期 (カーネル本体) の時間を積む。
pub fn note_kernel_ns(ns: u64) {
    KERNEL_NS.fetch_add(ns, Ordering::Relaxed);
}

/// 1 層ぶんの D2H (加重和の nt×e) の時間を積む。
pub fn note_d2h_ns(ns: u64) {
    D2H_NS.fetch_add(ns, Ordering::Relaxed);
}

/// ヒット寄与の足し込み (ホスト側) の時間を積む。
pub fn note_add_ns(ns: u64) {
    ADD_NS.fetch_add(ns, Ordering::Relaxed);
}

/// ヒットが少なくて GPU を呼ばなかった層を積む。
pub fn note_skip_layer() {
    SKIP_LAYERS.fetch_add(1, Ordering::Relaxed);
}

/// 上げ直し 1 本と、そのホスト時間。
pub fn note_upload_ns(ns: u64) {
    UPLOADS.fetch_add(1, Ordering::Relaxed);
    UPLOAD_NS.fetch_add(ns, Ordering::Relaxed);
}

/// task 510: 1 層ぶんの「選択 expert 全体」と「VRAM 常駐から回せたぶん」を積む。
///
/// ステージングへ上げた量 (`note_stream_group`) だけでは、常駐が効いて
/// **読まなかった** バイトが分からない。ここに全体を並べて置くことで、
/// `req_MB - res_MB` が層でディスク/置き場から読んだ量になる。
pub fn note_stream_residency(res_experts: usize, res_bytes: usize, all_experts: usize, all_bytes: usize) {
    STREAM_RES_EXPERTS.fetch_add(res_experts as u64, Ordering::Relaxed);
    STREAM_RES_BYTES.fetch_add(res_bytes as u64, Ordering::Relaxed);
    STREAM_ALL_EXPERTS.fetch_add(all_experts as u64, Ordering::Relaxed);
    STREAM_ALL_BYTES.fetch_add(all_bytes as u64, Ordering::Relaxed);
}

/// task 510: `[exp-pf-stream]` の `res_*` / `req_*` の生値 (本数, バイト, 本数, バイト)。
pub fn stream_residency() -> (u64, u64, u64, u64) {
    (
        STREAM_RES_EXPERTS.load(Ordering::Relaxed),
        STREAM_RES_BYTES.load(Ordering::Relaxed),
        STREAM_ALL_EXPERTS.load(Ordering::Relaxed),
        STREAM_ALL_BYTES.load(Ordering::Relaxed),
    )
}

/// task 162: ステージングへ 1 グループ上げた。
///
/// `bytes` / `rows` / `experts` はこのグループの合計、`copy_ns` はホスト側の
/// 写しの時間、`wait_ns` は H2D の完了待ちで止まった時間 (0 に近いほど重なっている)。
///
/// task 165: 上げ専用スレッドの内訳も同じ行に積む。
/// `enq_ns` は積み込み (非同期コピー + イベント記録)、`ready_ns` は計算スレッドが
/// ワーカーの順番待ちで止まった時間、`slot_ns` はワーカーがステージングの
/// 再利用 (前のグループの計算完了) を待った時間。
#[allow(clippy::too_many_arguments)]
pub fn note_stream_group(
    bytes: usize,
    rows: usize,
    experts: usize,
    copy_ns: u64,
    enq_ns: u64,
    ready_ns: u64,
    wait_ns: u64,
    slot_ns: u64,
) {
    STREAM_GROUPS.fetch_add(1, Ordering::Relaxed);
    STREAM_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
    STREAM_ROWS.fetch_add(rows as u64, Ordering::Relaxed);
    STREAM_EXPERTS.fetch_add(experts as u64, Ordering::Relaxed);
    STREAM_COPY_NS.fetch_add(copy_ns, Ordering::Relaxed);
    STREAM_ENQ_NS.fetch_add(enq_ns, Ordering::Relaxed);
    STREAM_READY_NS.fetch_add(ready_ns, Ordering::Relaxed);
    STREAM_WAIT_NS.fetch_add(wait_ns, Ordering::Relaxed);
    STREAM_SLOT_NS.fetch_add(slot_ns, Ordering::Relaxed);
}

/// task 233: スロット再利用前の計算完了待ちの時間を積む (診断)。
pub fn note_stream_use_ns(ns: u64) {
    STREAM_USE_NS.fetch_add(ns, Ordering::Relaxed);
}

/// task 324: H2D の完了を計算ストリーム (`cuStreamWaitEvent`) に待たせた。
pub fn note_stream_gpuwait() {
    STREAM_GPUWAIT.fetch_add(1, Ordering::Relaxed);
}

/// task 324: 層の終端で同期を省いた (デバイス出力のまま次へ渡した)。
pub fn note_stream_nosync() {
    STREAM_NOSYNC.fetch_add(1, Ordering::Relaxed);
}

/// task 162: ストリーミングで 1 層を GPU に載せた。
pub fn note_stream_layer() {
    STREAM_LAYERS.fetch_add(1, Ordering::Relaxed);
}

/// task 333: 上げスレッドを使わない写しで 1 回やり直した。
pub fn note_stream_retry() {
    STREAM_RETRY.fetch_add(1, Ordering::Relaxed);
}

/// task 379: GDN 状態の書き戻しを 1 回飛ばした (conv + ssm の 2 本)。
pub fn note_gdn_wb_skip() {
    GDN_WB_SKIPS.fetch_add(1, Ordering::Relaxed);
}

/// task 379: 飛ばした書き戻しの回数 (累積)。
pub fn gdn_wb_skips() -> u64 {
    GDN_WB_SKIPS.load(Ordering::Relaxed)
}

/// task 162: CPU に残したミスの計算時間。
pub fn note_stream_cpu_miss_ns(ns: u64) {
    STREAM_CPU_MISS_NS.fetch_add(ns, Ordering::Relaxed);
}

/// task 162: 最初のグループで測った実 H2D 速度 (bytes / ns)。
pub fn note_stream_probe(bytes: usize, ns: u64) {
    if bytes == 0 || ns == 0 {
        return;
    }
    // MB/s を 1000 倍して整数で持つ (AtomicF64 を使わない)。
    let mbps = (bytes as f64 / 1e6) / (ns as f64 / 1e9);
    let _ = STREAM_PROBE_MBPS.compare_exchange(
        0,
        (mbps * 1000.0) as u64,
        Ordering::Relaxed,
        Ordering::Relaxed,
    );
}

/// task 162: ストリーミングの累計 (バイト, 本数, 行数, 待ち秒)。REPORT 用。
pub fn stream_totals() -> (u64, u64, u64, f64) {
    (
        STREAM_BYTES.load(Ordering::Relaxed),
        STREAM_EXPERTS.load(Ordering::Relaxed),
        STREAM_ROWS.load(Ordering::Relaxed),
        STREAM_WAIT_NS.load(Ordering::Relaxed) as f64 / 1e9,
    )
}

/// 1 リクエストぶんの 1 行。ゲート off / GPU 層 0 なら `None`。
/// task 261: 旧 4 型の prefill 経路で 1 層を GPU で回し切った。
pub fn note_quant_pf_layer(rows: u32, hits: u32) {
    QUANT_PF_LAYERS.fetch_add(1, Ordering::Relaxed);
    QUANT_PF_ROWS.fetch_add(rows as u64, Ordering::Relaxed);
    QUANT_PF_HITS.fetch_add(hits as u64, Ordering::Relaxed);
}

/// task 261: 旧 4 型の prefill 経路が GPU を諦めた (CPU 経路へ)。
pub fn note_quant_pf_skip() {
    QUANT_PF_SKIPS.fetch_add(1, Ordering::Relaxed);
}

/// task 261: 旧 4 型 prefill の GPU 時間 (ns)。
pub fn note_quant_pf_ns(ns: u64) {
    QUANT_PF_NS.fetch_add(ns, Ordering::Relaxed);
}

/// task 261: 旧 4 型 prefill の 1 行 (1 層も回っていなければ `None`)。
pub fn quant_pf_line() -> Option<String> {
    let layers = QUANT_PF_LAYERS.load(Ordering::Relaxed);
    let skips = QUANT_PF_SKIPS.load(Ordering::Relaxed);
    if layers == 0 && skips == 0 {
        return None;
    }
    let rows = QUANT_PF_ROWS.load(Ordering::Relaxed);
    let hits = QUANT_PF_HITS.load(Ordering::Relaxed);
    let ns = QUANT_PF_NS.load(Ordering::Relaxed);
    Some(format!(
        "[exp-quant-pf] layers={layers} skips={skips} rows={rows} hits={hits} gpu_ms={:.1} rows/layer={:.1}",
        ns as f64 / 1e6,
        if layers > 0 {
            rows as f64 / layers as f64
        } else {
            0.0
        }
    ))
}

/// task 261: 旧 4 型 prefill の積算を 0 に戻す。
pub fn quant_pf_reset() {
    for c in [
        &QUANT_PF_LAYERS,
        &QUANT_PF_ROWS,
        &QUANT_PF_HITS,
        &QUANT_PF_SKIPS,
        &QUANT_PF_NS,
    ] {
        c.store(0, Ordering::Relaxed);
    }
}

pub fn stats_line() -> Option<String> {
    if !pf_enabled() {
        return None;
    }
    let layers = LAYERS.load(Ordering::Relaxed);
    if layers == 0
        && SKIP_LAYERS.load(Ordering::Relaxed) == 0
        && STREAM_LAYERS.load(Ordering::Relaxed) == 0
    {
        return None;
    }
    let vram = match crate::model::expert_vram::budget_usage() {
        Some((used, pinned, cap)) => format!(
            "vram={}MiB/{}MiB pin={}MiB",
            used >> 20,
            cap >> 20,
            pinned >> 20
        ),
        None => "vram=-".to_string(),
    };
    let lk = LOOKUPS.load(Ordering::Relaxed);
    let hr = if lk > 0 {
        HITS.load(Ordering::Relaxed) as f64 / lk as f64
    } else {
        0.0
    };
    // 診断 (`DENNO_EXPERT_GPU_CHECK=1`) を回したときだけ、末尾に併記する。
    let chk = match take_check() {
        Some(c) => format!(
            " check_rows={} check_argmax={} check_max_abs={:.3e} check_max_rel={:.3e}",
            c.rows, c.argmax, c.max_abs, c.max_rel
        ),
        None => String::new(),
    };
    let mut out = format!(
        "[exp-pf] lookups={lk} hit_rate={hr:.3} gpu_layers={layers} skip_layers={} experts={} \
         rows={} gpu_ms={:.1} kern_ms={:.1} d2h_ms={:.1} add_ms={:.1} uploads={} up_ms={:.1} {vram}{chk}",
        SKIP_LAYERS.load(Ordering::Relaxed),
        EXPERTS.load(Ordering::Relaxed),
        ROWS.load(Ordering::Relaxed),
        GPU_NS.load(Ordering::Relaxed) as f64 / 1e6,
        KERNEL_NS.load(Ordering::Relaxed) as f64 / 1e6,
        D2H_NS.load(Ordering::Relaxed) as f64 / 1e6,
        ADD_NS.load(Ordering::Relaxed) as f64 / 1e6,
        UPLOADS.load(Ordering::Relaxed),
        UPLOAD_NS.load(Ordering::Relaxed) as f64 / 1e6,
    );
    // task 162: ストリーミングの内訳 (task 7 の台帳)。
    // 「1 本あたり何行を載せたか」「上げたバイトと実 H2D 速度」「CPU に残した
    // ミスの ms」を 1 行で読めるようにする。
    let sl = STREAM_LAYERS.load(Ordering::Relaxed);
    if sl > 0 || STREAM_GROUPS.load(Ordering::Relaxed) > 0 {
        let bytes = STREAM_BYTES.load(Ordering::Relaxed);
        let wait = STREAM_WAIT_NS.load(Ordering::Relaxed) as f64 / 1e9;
        let copy = STREAM_COPY_NS.load(Ordering::Relaxed) as f64 / 1e9;
        let enq = STREAM_ENQ_NS.load(Ordering::Relaxed) as f64 / 1e9;
        let ready = STREAM_READY_NS.load(Ordering::Relaxed) as f64 / 1e9;
        let slotw = STREAM_SLOT_NS.load(Ordering::Relaxed) as f64 / 1e9;
        let use_s = STREAM_USE_NS.load(Ordering::Relaxed) as f64 / 1e9;
        let exps = STREAM_EXPERTS.load(Ordering::Relaxed);
        let rows = STREAM_ROWS.load(Ordering::Relaxed);
        // 1000 倍して持っている MB/s を GB/s へ。
        let probe = STREAM_PROBE_MBPS.load(Ordering::Relaxed) as f64 / 1e6;
        out.push_str(&format!(
            "\n[exp-pf-stream] layers={sl} groups={} experts={exps} rows={rows} \
             rows_per_expert={:.1} up_MB={:.1} copy_s={copy:.2} enq_s={enq:.2} \
             ready_s={ready:.2} wait_s={wait:.2} slotwait_s={slotw:.2} use_s={use_s:.2} \
             probe_GBs={probe:.1} spill={} cpu_miss_ms={:.1} pin={} wc={} spread={} ut={} dec={} gpuw={} nsync={} group={} min_tok={} \
             chunk_kb={} src={} reg_MB={:.1} reg_ok_MB={:.1} reg_calls={} reg_s={:.2} reg_flags={:#x} retry={} wbl={} wbskip={} usplit={} usplit_kb={} usplit_wide={} usplit_wide_kb={} up_ring={} bw_s={:.2}",
            STREAM_GROUPS.load(Ordering::Relaxed),
            if exps > 0 {
                rows as f64 / exps as f64
            } else {
                0.0
            },
            bytes as f64 / 1e6,
            STREAM_SPILL.load(Ordering::Relaxed),
            STREAM_CPU_MISS_NS.load(Ordering::Relaxed) as f64 / 1e6,
            stream_pin(),
            u8::from(stream_wc()),
            u8::from(stream_pread()),
            u8::from(stream_ut()),
            u8::from(up_decouple_on()),
            STREAM_GPUWAIT.load(Ordering::Relaxed),
            STREAM_NOSYNC.load(Ordering::Relaxed),
            stream_group(),
            stream_min_tok(),
            stream_chunk_bytes() >> 10,
            stream_src(),
            REG_BYTES.load(Ordering::Relaxed) as f64 / 1e6,
            REG_OK_BYTES.load(Ordering::Relaxed) as f64 / 1e6,
            REG_CALLS.load(Ordering::Relaxed),
            REG_NS.load(Ordering::Relaxed) as f64 / 1e9,
            REG_FLAGS.load(Ordering::Relaxed) as u32,
            STREAM_RETRY.load(Ordering::Relaxed),
            u8::from(gdn_wb_last_on()),
            GDN_WB_SKIPS.load(Ordering::Relaxed),
            UP_SPLIT_CHUNKS.load(Ordering::Relaxed),
            up_split_bytes() >> 10,
            UP_SPLIT_WIDE_CHUNKS.load(Ordering::Relaxed),
            split_wide_bytes() >> 10,
            up_ring_depth(),
            UP_BOUNCE_WAIT_NS.load(Ordering::Relaxed) as f64 / 1e9,
        ));
        // task 5096: 非 pread の依頼をワーカー 0 以外へ回した回数 (発火の証拠)。
        let mw = up_multiw_calls();
        if mw > 0 {
            out.push_str(&format!(" up_mw={mw}"));
        }
        // task 254: 表の非同期 H2D が発火したか (gate on の証拠)。
        #[cfg(feature = "cuda")]
        {
            let (calls, oks) = crate::cuda::pf_tab_counts();
            if calls > 0 {
                out.push_str(&format!(" tab_async_calls={calls} tab_async_ok={oks}"));
            }
        }
        // task 510: 常駐 (VRAM) から回せたぶんと、層の選択 expert 全体。
        out.push_str(&format!(
            " res_exp={} res_MB={:.1} req_exp={} req_MB={:.1}",
            STREAM_RES_EXPERTS.load(Ordering::Relaxed),
            STREAM_RES_BYTES.load(Ordering::Relaxed) as f64 / 1e6,
            STREAM_ALL_EXPERTS.load(Ordering::Relaxed),
            STREAM_ALL_BYTES.load(Ordering::Relaxed) as f64 / 1e6,
        ));
        // task 325: 1 回目の読みの経路 (pread / 先読み) が発火したかの台帳。
        out.push_str(&pread_stats());
        // task 522: 読み区間の形 (数 / 隙間の分布 / 覆う範囲)。
        out.push_str(&range_stats());
        // task 530: 写しの切り分け (常駐の予測 / グループの内訳 / O_DIRECT の窓)。
        out.push_str(&staging_stats());
        // task 538: ディスク読みの同時本数 (バリアの中で何本飛んだか)。
        out.push_str(&rd_stats());
        // task 546: O_DIRECT + バウンスで読んだ量 (発火の証拠。0 ならゲートは効いていない)。
        out.push_str(&odb_stats());
        out.push_str(&rc_stats());
        // task 394: 次の層の先読みが発火したかの台帳。
        out.push_str(&layer_pre_stats());
        // task 470: 1 チャンク目の routing による先読みの台帳。
        out.push_str(&early_route_stats());
        // task 4446: ブロック並列 + `read(2)` の写しが通った量 (発火の証拠)。
        out.push_str(&copymt_stats());
    }
    Some(out)
}

/// 積算を 0 に戻す (リクエスト終端)。
pub fn stats_reset() {
    for c in [
        &LOOKUPS,
        &HITS,
        &LAYERS,
        &EXPERTS,
        &ROWS,
        &GPU_NS,
        &KERNEL_NS,
        &D2H_NS,
        &ADD_NS,
        &UPLOADS,
        &UPLOAD_NS,
        &SKIP_LAYERS,
        &STREAM_LAYERS,
        &STREAM_RETRY,
        &GDN_WB_SKIPS,
        &STREAM_EXPERTS,
        &STREAM_BYTES,
        &STREAM_RES_EXPERTS,
        &STREAM_RES_BYTES,
        &STREAM_ALL_EXPERTS,
        &STREAM_ALL_BYTES,
        &STREAM_WAIT_NS,
        &STREAM_COPY_NS,
        &STREAM_ENQ_NS,
        &STREAM_READY_NS,
        &STREAM_SLOT_NS,
        &STREAM_GPUWAIT,
        &STREAM_NOSYNC,
        &STREAM_ROWS,
        &STREAM_GROUPS,
        &STREAM_SPILL,
        &STREAM_CPU_MISS_NS,
        &STREAM_PROBE_MBPS,
        &REG_BYTES,
        &REG_OK_BYTES,
        &REG_CALLS,
        &REG_NS,
        &UP_SPLIT_CHUNKS,
        &UP_SPLIT_WIDE_CHUNKS,
        &UP_BOUNCE_WAIT_NS,
        &UP_MULTIW,
    ] {
        c.store(0, Ordering::Relaxed);
    }
    // task 470: 1 チャンク目の routing による先読みの台帳も戻す。
    early_route_stats_reset();
    // task 474: 先読みの置き場 (RAM) の台帳も戻す。
    rc_stats_reset();
    // task 530: 写しの切り分けの台帳も戻す。
    staging_stats_reset();
    // task 538: ディスク読みの同時本数の台帳も戻す。
    rd_stats_reset();
    // task 546: バウンス経路の台帳も戻す。
    odb_stats_reset();
    CHECK_LAYERS.store(0, Ordering::Relaxed);
    if let Ok(mut g) = CHECK.lock() {
        *g = None;
    }
    // task 254: 表の非同期 H2D の累計もリクエスト単位にする。
    #[cfg(feature = "cuda")]
    crate::cuda::pf_tab_counts_reset();
    // task 325: 1 回目の読みの台帳もリクエスト単位にする。
    pread_stats_reset();
    // task 522: 読み区間の形の台帳もリクエスト単位にする。
    range_stats_reset();
    rc_stats_reset();
    // task 394: 次の層の先読みの台帳もリクエスト単位にする。
    layer_pre_stats_reset();
}

// ---------------------------------------------------------------------------
// 診断: prefill の GPU 行と CPU 行の突き合わせ (`DENNO_EXPERT_GPU_CHECK=1`)
// ---------------------------------------------------------------------------

/// `DENNO_EXPERT_PF_CHECK_LAYERS`: 1 リクエストで突き合わせる層数 (既定 3)。
pub const PF_CHECK_LAYERS_ENV: &str = "DENNO_EXPERT_PF_CHECK_LAYERS";

/// `DENNO_EXPERT_PF_CHECK_ROWS`: 1 層で突き合わせる行数 (先頭から、既定 8)。
pub const PF_CHECK_ROWS_ENV: &str = "DENNO_EXPERT_PF_CHECK_ROWS";

/// [`PF_CHECK_LAYERS_ENV`] の既定値。
pub const DEFAULT_CHECK_LAYERS: usize = 3;

/// [`PF_CHECK_ROWS_ENV`] の既定値。
pub const DEFAULT_CHECK_ROWS: usize = 8;

/// 突き合わせの結果 (1 リクエストぶん)。`max_abs` は全要素の最大絶対差、
/// `max_rel` は `|gpu-cpu| / max(|cpu|, 1e-6)` の最大、`argmax` は行ごとの
/// argmax が一致した数。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PfCheck {
    pub layers: u64,
    pub rows: u64,
    pub argmax: u64,
    pub max_abs: f32,
    pub max_rel: f32,
}

static CHECK: Mutex<Option<PfCheck>> = Mutex::new(None);
static CHECK_LAYERS: AtomicU64 = AtomicU64::new(0);

/// 突き合わせる層数 (`DENNO_EXPERT_PF_CHECK_LAYERS`、既定 3)。
pub fn check_layers() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_usize(PF_CHECK_LAYERS_ENV, DEFAULT_CHECK_LAYERS))
}

/// 1 層で突き合わせる行数 (segment あたり、既定 4)。
pub fn check_rows() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_usize(PF_CHECK_ROWS_ENV, DEFAULT_CHECK_ROWS))
}

/// この層を突き合わせるか (1 リクエストで先頭 [`check_layers`] 層だけ)。
pub fn claim_check_layer() -> bool {
    let n = check_layers();
    CHECK_LAYERS.fetch_add(1, Ordering::Relaxed) < n as u64
}

/// 1 層ぶんの結果を併合する。
pub fn note_check(c: PfCheck) {
    let mut g = match CHECK.lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    };
    let a = g.get_or_insert_with(PfCheck::default);
    a.layers += c.layers;
    a.rows += c.rows;
    a.argmax += c.argmax;
    if c.max_abs > a.max_abs {
        a.max_abs = c.max_abs;
    }
    if c.max_rel > a.max_rel {
        a.max_rel = c.max_rel;
    }
}

/// 溜めた結果を取り出す (リクエスト終端の 1 行で使う)。
pub fn take_check() -> Option<PfCheck> {
    CHECK.lock().ok()?.take()
}

/// 1 チャンクぶんの上げ直し予算 (本数)。層 0 で戻す。
///
/// `DENNO_EXPERT_IQ_PF_UPLOAD_MB` を 1 本 2.05 MB で割った本数を上限にする。
pub fn upload_budget_experts() -> usize {
    let mb = upload_mb();
    if mb == 0 {
        return 0;
    }
    (mb << 20) / (2_048_000usize.max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// task 394: 戻しの並列化のゲートは既定 on (lab t394a / t394c で採った)。
    /// 明示的な偽値だけ off。スレッド数は 1..=32 に丸める。
    #[test]
    fn restore_mt_gate_truth_table() {
        assert!(DEFAULT_PF_RESTORE_MT, "lab で採ったのに既定 off に戻っている");
        assert!(pf_restore_mt_from_value(None), "未設定は既定 (on)");
        assert!(pf_restore_mt_from_value(Some("")), "空も既定 (on)");
        assert!(!pf_restore_mt_from_value(Some("0")));
        assert!(!pf_restore_mt_from_value(Some("off")));
        assert!(!pf_restore_mt_from_value(Some("false")));
        assert!(!pf_restore_mt_from_value(Some("no")));
        assert!(!pf_restore_mt_from_value(Some(" OFF ")));
        assert!(pf_restore_mt_from_value(Some("1")));
        assert!(pf_restore_mt_from_value(Some("on")));
        assert!(pf_restore_mt_from_value(Some(" true ")));
        assert!(pf_restore_mt_from_value(Some("YES")));
        // スレッド数: 未設定は既定 8、0 も 1 (0 本のプールは作れない)、上限 32。
        assert_eq!(DEFAULT_PF_RESTORE_THREADS, 8);
        assert_eq!(pf_restore_threads_from_value(None), 8);
        assert_eq!(pf_restore_threads_from_value(Some("")), 8);
        assert_eq!(pf_restore_threads_from_value(Some("0")), 1);
        assert_eq!(pf_restore_threads_from_value(Some("1")), 1);
        assert_eq!(pf_restore_threads_from_value(Some(" 12 ")), 12);
        assert_eq!(pf_restore_threads_from_value(Some("999")), 32);
        assert_eq!(pf_restore_threads_from_value(Some("x")), 8);
    }

    /// task 565: 戻しの「1 本ごとに待たない」ゲートは既定 off、明示の真値だけ on。
    ///
    /// 戻しは 14k cold の `pf_teardown` のほぼ全部 (208 / 210.5 ms) で、
    /// 1 本ごとのイベント待ち (1 本 3 回) が固定費になっている。採るかどうかは
    /// lab で測ってから既定を決めるので、ここでは真理値表だけを固定する。
    #[test]
    fn task565_restore_nosync_gate_truth_table() {
        assert!(!DEFAULT_PF_RESTORE_NOSYNC, "既定が on になっている");
        assert!(!pf_restore_nosync_from_value(None), "未設定は既定 (off)");
        assert!(!pf_restore_nosync_from_value(Some("")), "空も既定 (off)");
        assert!(!pf_restore_nosync_from_value(Some("0")));
        assert!(!pf_restore_nosync_from_value(Some("off")));
        assert!(!pf_restore_nosync_from_value(Some("false")));
        assert!(!pf_restore_nosync_from_value(Some("no")));
        assert!(pf_restore_nosync_from_value(Some("1")));
        assert!(pf_restore_nosync_from_value(Some("on")));
        assert!(pf_restore_nosync_from_value(Some(" TRUE ")));
        assert!(pf_restore_nosync_from_value(Some("Yes")));
    }

    /// task 565: 残差の往復だけを pinned へ通すゲートは**既定 on**
    /// (lab t565b で採否 OK)、明示的な偽値だけ off。
    #[test]
    fn task565_res_pin_gate_truth_table() {
        assert!(DEFAULT_PF_RES_PIN, "既定 off に戻っている");
        assert!(pf_res_pin_from_value(None), "未設定は既定 (on)");
        assert!(pf_res_pin_from_value(Some("")), "空も既定 (on)");
        assert!(!pf_res_pin_from_value(Some("0")));
        assert!(!pf_res_pin_from_value(Some("off")));
        assert!(!pf_res_pin_from_value(Some("FALSE")));
        assert!(!pf_res_pin_from_value(Some(" no ")));
        assert!(pf_res_pin_from_value(Some("1")));
        assert!(pf_res_pin_from_value(Some("on")));
    }

    /// task 581: 残差の写しの並列化は**既定 on** (lab t581a で採否 OK)。
    /// 内訳の計器は既定 off。明示的な偽値だけ off。
    #[test]
    fn task581_res_mt_and_xprof_gate_truth_table() {
        assert!(DEFAULT_PF_RES_MT, "既定 off に戻っている");
        assert!(pf_res_mt_from_value(None), "未設定は既定 (on)");
        assert!(pf_res_mt_from_value(Some("")), "空も既定 (on)");
        assert!(!pf_res_mt_from_value(Some("0")));
        assert!(!pf_res_mt_from_value(Some("off")));
        assert!(!pf_res_mt_from_value(Some("FALSE")));
        assert!(!pf_res_mt_from_value(Some(" no ")));
        assert!(pf_res_mt_from_value(Some("1")));
        assert!(pf_res_mt_from_value(Some("on")));

        assert!(!DEFAULT_PF_RES_XPROF, "既定が on になっている");
        assert!(!pf_res_xprof_from_value(None), "未設定は既定 (off)");
        assert!(!pf_res_xprof_from_value(Some("")), "空も既定 (off)");
        assert!(!pf_res_xprof_from_value(Some("0")));
        assert!(!pf_res_xprof_from_value(Some("off")));
        assert!(!pf_res_xprof_from_value(Some("no")));
        assert!(pf_res_xprof_from_value(Some("1")));
        assert!(pf_res_xprof_from_value(Some("ON")));
        assert_ne!(PF_RES_MT_ENV, PF_RES_XPROF_ENV, "2 本は独立に切れること");
        assert_ne!(PF_RES_MT_ENV, PF_RES_PIN_ENV, "pin とは別のゲート");
    }

    /// task 4616/4706: 残差を退避域の区画へ直接置くゲートは**既定 on**
    /// (lab t4706a/t4706b で採択: 14k の作業域 -80 MiB、OOM 0、出力ビット一致)。
    /// 明示的な偽値だけ off。
    #[test]
    fn task4616_d2d_fuse_gate_truth_table() {
        assert!(DEFAULT_PF_D2D_FUSE, "既定が off に戻っている");
        assert!(pf_d2d_fuse_from_value(None), "未設定は既定 (on)");
        assert!(pf_d2d_fuse_from_value(Some("")), "空も既定 (on)");
        assert!(!pf_d2d_fuse_from_value(Some("0")));
        assert!(!pf_d2d_fuse_from_value(Some("off")));
        assert!(!pf_d2d_fuse_from_value(Some("FALSE")));
        assert!(!pf_d2d_fuse_from_value(Some(" no ")));
        assert!(pf_d2d_fuse_from_value(Some("1")));
        assert!(pf_d2d_fuse_from_value(Some("on")));
        assert!(pf_d2d_fuse_from_value(Some("TRUE")));
        assert_ne!(PF_D2D_FUSE_ENV, PF_RES_PIN_ENV, "pin とは別のゲート");
    }

    /// task 394: 次の層の先読みのゲートは既定 off、明示の真値だけ on。
    #[test]
    fn layer_pre_gate_truth_table() {
        assert!(!DEFAULT_LAYER_PRE, "既定が on になっている");
        assert!(!layer_pre_from_value(None), "未設定は既定 (off)");
        assert!(!layer_pre_from_value(Some("")), "空も既定 (off)");
        assert!(!layer_pre_from_value(Some("0")));
        assert!(!layer_pre_from_value(Some("off")));
        assert!(!layer_pre_from_value(Some("false")));
        assert!(!layer_pre_from_value(Some("no")));
        assert!(layer_pre_from_value(Some("1")));
        assert!(layer_pre_from_value(Some("on")));
        assert!(layer_pre_from_value(Some(" TRUE ")));
        assert!(layer_pre_from_value(Some("yes")));
        // 台帳は積んだぶんだけ増え、0 に戻せる。
        layer_pre_stats_reset();
        assert_eq!(layer_pre_stats(), "", "発火していないのに台帳が出る");
        note_layer_pre(1000, 3);
        note_layer_pre(2000, 3);
        let s = layer_pre_stats();
        assert!(s.contains("lpre_layers=2"), "{s}");
        assert!(s.contains("lpre_calls=6"), "{s}");
        assert!(s.contains("lpre_MB=0.0"), "{s}");
        layer_pre_stats_reset();
        assert_eq!(layer_pre_stats(), "");
    }

    /// task 470 / 474: 1 チャンク目の routing による先読みのゲートは**既定 on**、
    /// `0` 系だけが偽。上限は「明示 MiB > 自動 (残りトークン × KiB)」で、
    /// 自動は下限 / 上限に丸める。
    #[test]
    fn early_route_gate_and_budget() {
        assert!(DEFAULT_EARLY_ROUTE, "task 474 で既定 on にした");
        assert!(early_route_from_value(None), "未設定は既定 (on)");
        assert!(early_route_from_value(Some("")), "空も既定 (on)");
        assert!(!early_route_from_value(Some("0")));
        assert!(!early_route_from_value(Some("off")));
        assert!(!early_route_from_value(Some("no")));
        assert!(!early_route_from_value(Some("false")));
        assert!(early_route_from_value(Some("1")));
        assert!(early_route_from_value(Some("on")));
        assert!(early_route_from_value(Some(" TRUE ")));
        assert!(early_route_from_value(Some("yes")));
        // `2` は task 470 の pread 版の名前 (置き場を使うので 1 と同じ)。
        assert_eq!(early_route_mode_from_value(None), 1);
        assert_eq!(early_route_mode_from_value(Some("")), 1);
        assert_eq!(early_route_mode_from_value(Some("0")), 0);
        assert_eq!(early_route_mode_from_value(Some("1")), 1);
        assert_eq!(early_route_mode_from_value(Some("on")), 1);
        assert_eq!(early_route_mode_from_value(Some("2")), 2);
        assert_eq!(early_route_mode_from_value(Some(" PREAD ")), 2);
        assert_eq!(early_route_mode_from_value(Some("x")), 1, "解析不能は既定");
        assert!(early_route_from_value(Some("2")), "pread も on");
        // 明示 MiB はそのまま (0 は自動)。
        assert_eq!(early_route_mb_from_value(None), 0);
        assert_eq!(early_route_mb_from_value(Some("0")), 0);
        assert_eq!(early_route_mb_from_value(Some("128")), 128);
        assert_eq!(early_route_mb_from_value(Some("x")), 0);
        // KiB/token は数値だけ (解析不能は既定)。
        assert_eq!(early_route_kb_from_value(None), DEFAULT_EARLY_ROUTE_KB);
        assert_eq!(early_route_kb_from_value(Some("0")), 0);
        assert_eq!(early_route_kb_from_value(Some(" 48 ")), 48);
        assert_eq!(early_route_kb_from_value(Some("x")), DEFAULT_EARLY_ROUTE_KB);
        // 自動の上限: 3,826 の 1 チャンク (残り 1,913 tok) と 14k の 6 チャンク。
        assert_eq!(
            early_route_budget(0, 24, 1_913),
            1_913 * 24 * 1024,
            "3,826 の残り 1 チャンク"
        );
        assert_eq!(
            early_route_budget(0, 24, 12_000),
            294_912_000,
            "14k の残り 6 チャンク (288 MiB)"
        );
        assert_eq!(
            early_route_budget(0, 24, 64_000),
            EARLY_ROUTE_MAX_BYTES,
            "長すぎるときは上限 (768 MiB) に当たる"
        );
        assert_eq!(
            early_route_budget(0, 24, 1),
            EARLY_ROUTE_MIN_BYTES,
            "小さすぎるときは下限"
        );
        // 明示 MiB は自動より優先。
        assert_eq!(early_route_budget(200, 24, 1_913), 200 << 20);
        assert_eq!(early_route_budget(0, 0, 12_000), EARLY_ROUTE_MIN_BYTES);
        // 台帳は積んだぶんだけ出て、0 に戻せる。
        early_route_stats_reset();
        assert_eq!(early_route_stats(), "", "発火していないのに台帳が出る");
        note_early_route(40, 128 << 20, 120);
        note_early_route(40, 128 << 20, 120);
        let s = early_route_stats();
        assert!(s.contains("er_layers=2"), "{s}");
        assert!(s.contains("er_experts=80"), "{s}");
        assert!(s.contains("er_calls=240"), "{s}");
        assert!(s.contains("er_MB=268.4"), "{s}");
        early_route_stats_reset();
        assert_eq!(early_route_stats(), "");
    }

    /// task 609: 窓の広い層の先読みを page cache 速度で止める判定。
    ///
    /// - env の真理値表 (未設定は既定 = off)。
    /// - 実測が薄いあいだ (256 MiB 未満) と copy_ns = 0 は**先読みする側** (false)。
    /// - 12 GB/s を超えたら止める (page cache)。UD の 5.9-7.1 GB/s は止めない。
    /// - 台帳 (`er_ph_layers`) が `[exp-pf-stream]` の末尾に出る (発火の証拠)。
    #[test]
    fn er_page_hit_gate_and_stats() {
        // 既定は lab t609c で採ったあと **on** (未設定 / 空は既定)。
        assert_eq!(
            er_page_hit_from_value(None),
            DEFAULT_ER_PAGE_HIT,
            "未設定は既定に従う"
        );
        assert!(er_page_hit_from_value(None), "t609c で既定 on にした");
        assert!(er_page_hit_from_value(Some(" ")), "空文字は既定");
        for on in ["1", "on", "true", "yes", "ON"] {
            assert!(er_page_hit_from_value(Some(on)), "{on}");
        }
        for off in ["0", "off", "false", "no"] {
            assert!(!er_page_hit_from_value(Some(off)), "{off}");
        }

        // 1 GB を 0.024 s = 41.7 GB/s (既定モデルの 14k の実測 42 GB/s)。
        assert!(er_stream_page_hit(1 << 30, 24_000_000), "page cache 速度なら止める");
        // 同じ 1 GB を 0.169 s = 5.9 GB/s (UD の実測) は止めない。
        assert!(!er_stream_page_hit(1 << 30, 169_000_000), "ディスクは先読みする");
        // 14k の pread 実測 16.5 GB/s も止める側。
        assert!(er_stream_page_hit(18_328_500_000, 1_110_000_000));
        // 実測が薄い / 時間が 0 なら「まだ分からない」= 先読みする。
        assert!(!er_stream_page_hit(ER_SMALL_MIN_BYTES as u64 - 1, 1));
        assert!(!er_stream_page_hit(1 << 30, 0));

        // 台帳: 積んだ層数だけ出る (先読みの台帳が空でも出る)。
        er_page_hit_reset();
        early_route_stats_reset();
        assert_eq!(er_page_hit_layers(), 0);
        note_er_page_hit();
        note_er_page_hit();
        assert_eq!(er_page_hit_layers(), 2);
        let s = early_route_stats();
        assert!(s.contains("er_ph_layers=2"), "{s}");
        assert!(!s.contains("er_layers="), "先読みしていないのに er_layers が出た: {s}");
        note_early_route(10, 1 << 20, 3);
        let s = early_route_stats();
        assert!(s.contains("er_layers=1") && s.contains("er_ph_layers=2"), "{s}");
        er_page_hit_reset();
        early_route_stats_reset();
        assert_eq!(early_route_stats(), "");

        // ゲートはテスト上書きで切り替わる (env を読む前に固定できる)。
        set_er_page_hit_for_test(Some(false));
        assert!(!er_page_hit_on());
        set_er_page_hit_for_test(Some(true));
        assert!(er_page_hit_on());
        set_er_page_hit_for_test(None);
    }

    /// task 474: 先読みの置き場 (RAM) の割り当てと索引。
    ///
    /// `rc_layout` は「MoE が読む順の先頭から、置き場に収まる手前まで」を
    /// 割り当てる (expert 昇順の先頭 = 一番早く要るぶん)。索引は
    /// **(パート, 絶対オフセット, 長さ) の完全一致**だけで当たる
    /// (1 バイトでも違えばディスクへ落ちる = 値は絶対に変わらない)。
    #[test]
    fn ra_cache_layout_and_index() {
        // 1 本 100 バイト × 3 本。200 バイトの置き場には 2 本しか入らない。
        let runs = [(0u32, 1_000u64, 100usize), (0, 2_000, 100), (1, 3_000, 100)];
        let (jobs, total) = rc_layout(&runs, 200).expect("2 本は入る");
        assert_eq!(total, 200);
        assert_eq!(jobs.len(), 2);
        assert_eq!(jobs[0], (0u32, 0u32, 1_000u64, 100u32), "先頭は置き場の 0");
        assert_eq!(jobs[1], (100, 0, 2_000, 100), "次は前の直後");
        // ぴったり 300 バイトなら 3 本。
        assert_eq!(rc_layout(&runs, 300).map(|(j, t)| (j.len(), t)), Some((3, 300)));
        // 1 本も入らない / 空。
        assert!(rc_layout(&runs, 99).is_none());
        assert!(rc_layout(&runs, 0).is_none());
        assert!(rc_layout(&[], 1 << 20).is_none());
        // 長さ 0 の範囲は飛ばす (置き場を無駄にしない)。
        let z = [(0u32, 10u64, 0usize), (0, 20, 8)];
        let (j, t) = rc_layout(&z, 64).expect("1 本");
        assert_eq!((j.len(), t), (1, 8));
        assert_eq!(j[0].0, 0, "長さ 0 は場所を食わない");

        // 索引: 完全一致だけが当たる。
        rc_clear();
        assert!(!rc_has(0, 1_000, 100), "空なら当たらない");
        rc_commit_one(0, 1_000, 100, 0);
        rc_commit_one(1, 3_000, 100, 100);
        assert!(rc_has(0, 1_000, 100));
        assert!(rc_has(1, 3_000, 100));
        assert!(!rc_has(0, 1_000, 99), "長さが違えば当たらない");
        assert!(!rc_has(0, 1_001, 100), "位置が違えば当たらない");
        assert!(!rc_has(2, 1_000, 100), "パートが違えば当たらない");
        // 台帳 (載ったバイト) が積まれる。
        let s = rc_stats();
        assert!(s.contains("ra_MB=0.0"), "{s}");
        assert!(s.contains("ra_hit=0"), "{s}");
        rc_stats_reset();
        rc_clear();
        assert_eq!(rc_stats(), "", "空に戻したら台帳も空");
        assert!(!rc_has(0, 1_000, 100), "clear で消える");
    }

    /// task 474: 置き場の大きさと並列度の env 解釈。
    #[test]
    fn ra_cache_env_truth_table() {
        assert_eq!(rc_cache_mb_from_value(None), DEFAULT_RC_CACHE_MB);
        assert_eq!(rc_cache_mb_from_value(Some("")), DEFAULT_RC_CACHE_MB);
        assert_eq!(rc_cache_mb_from_value(Some("0")), 0, "0 は置き場なし");
        assert_eq!(rc_cache_mb_from_value(Some("256")), 256);
        assert_eq!(rc_cache_mb_from_value(Some(" 64 ")), 64);
        assert_eq!(rc_cache_mb_from_value(Some("1")), 32, "下限 32 MiB");
        assert_eq!(rc_cache_mb_from_value(Some("99999")), 2048, "上限 2048 MiB");
        assert_eq!(rc_cache_mb_from_value(Some("x")), DEFAULT_RC_CACHE_MB);
        assert_eq!(rc_threads_from_value(None), DEFAULT_RC_THREADS);
        assert_eq!(rc_threads_from_value(Some("0")), DEFAULT_RC_THREADS);
        assert_eq!(rc_threads_from_value(Some("4")), 4);
        assert_eq!(rc_threads_from_value(Some("999")), 32, "上限 32");
        assert_eq!(rc_threads_from_value(Some("x")), DEFAULT_RC_THREADS);
        // task 602: 既定を 8 -> 32 にした (lab t602b、14k cold -9.3/-9.8%)。
        // 切り戻しは `DENNO_PF_RA_THREADS=8` (この値がそのまま通ること)。
        assert_eq!(DEFAULT_RC_THREADS, 32, "t602b で 8 -> 32");
        assert_eq!(rc_threads_from_value(Some("8")), 8, "切り戻しの値が通る");
    }

    /// task 474: 窓の下限 (残りチャンク 4 本)。
    ///
    /// 3,826 (1,913 トークンのチャンク 2 本 = 残り 1 本) は窓が短すぎて
    /// 先読みがはみ出す (t474a で ±0)。14k (2,003 × 7) は残り 6 本で収まる。
    #[test]
    fn early_route_window_gate() {
        assert!(!early_route_window_ok(1_913, 3_826), "3,826 は残り 1 チャンク");
        assert!(early_route_window_ok(2_003, 14_018), "14k は残り 6 チャンク");
        assert!(!early_route_window_ok(0, 14_018), "チャンク 0 は窓なし");
        assert!(!early_route_window_ok(2_048, 2_048), "1 チャンクは窓なし");
        assert!(early_route_window_ok(2_048, 10_240), "残り 4 本ちょうどは可");
        assert!(!early_route_window_ok(2_048, 10_239), "残り 4 本未満は不可");
    }

    /// task 325: `DENNO_PF_RA_GROUPS` の真理値表 (未設定は off)。
    #[test]
    fn ra_groups_gate_truth_table() {
        assert_eq!(ra_groups_from_value(None), 0);
        assert_eq!(ra_groups_from_value(Some("0")), 0);
        assert_eq!(ra_groups_from_value(Some("1")), 1);
        assert_eq!(ra_groups_from_value(Some(" 3 ")), 3);
        assert_eq!(ra_groups_from_value(Some("999")), 64, "上限 64");
        assert_eq!(ra_groups_from_value(Some("x")), 0, "解析不能は既定");
    }

    /// task 333: `DENNO_PF_STREAM_RETRY` は既定 on、`0` 系だけが偽。
    #[test]
    fn stream_retry_gate_truth_table() {
        assert!(stream_retry_from_value(None), "未設定は既定 (on)");
        assert!(stream_retry_from_value(Some("")), "空も既定 (on)");
        assert!(!stream_retry_from_value(Some("0")));
        assert!(!stream_retry_from_value(Some("off")));
        assert!(!stream_retry_from_value(Some("false")));
        assert!(!stream_retry_from_value(Some("no")));
        assert!(stream_retry_from_value(Some("1")));
        assert!(stream_retry_from_value(Some(" on ")));
        assert!(stream_retry_from_value(Some("x")), "解析不能は既定 (on)");
    }

    /// task 333: 再試行して意味がある門だけ true (転送の担い手を替えて直るもの)。
    #[test]
    fn retry_pays_only_for_the_transfer_guards() {
        assert!(stream_retry_pays("no_upload"), "上げスレッドが居ない");
        assert!(stream_retry_pays("ptr_table"), "ポインタ表の不整合");
        // 1 グループでも計算した後は `out` を触っているので再試行しない
        // (呼び出し側の従来経路と二重加算になる)。
        assert!(!stream_retry_pays("no_upload_late"));
        assert!(!stream_retry_pays("ptr_table_late"));
        for why in [
            "stage",
            "no_miss",
            "dead",
            "type",
            "slot",
            "ctx",
            "kernels",
            "accum",
            "current",
            "row_bytes",
            "shape",
            "bounds",
            "group_rows",
            "seg_local",
            "args",
            "entries",
            "plan",
            "row_table",
            "shared_table",
            "host_missing",
            "no_bytes",
            "",
        ] {
            assert!(!stream_retry_pays(why), "{why} は再試行しない");
        }
    }

    /// task 420: `DENNO_PF_POOL_K_PLAN` は既定 on、**明示的な偽値だけ** off
    /// (lab t420b で採用。task 265 の 3 本と同じ規約)。
    #[test]
    fn pool_k_plan_gate_truth_table() {
        assert!(pool_k_plan_from_value(None), "未設定は既定 (on)");
        assert!(pool_k_plan_from_value(Some("")), "空も既定 (on)");
        assert!(!pool_k_plan_from_value(Some("0")));
        assert!(!pool_k_plan_from_value(Some("off")));
        assert!(!pool_k_plan_from_value(Some("FALSE")));
        assert!(!pool_k_plan_from_value(Some("no")));
        assert!(pool_k_plan_from_value(Some("x")), "解析不能は既定 (on)");
        assert!(pool_k_plan_from_value(Some("1")));
        assert!(pool_k_plan_from_value(Some("on")));
        assert!(pool_k_plan_from_value(Some("YES")));
        assert!(pool_k_plan_from_value(Some(" 1 ")), "前後の空白は無視する");
        assert!(DEFAULT_POOL_K_PLAN, "既定は on (lab t420b)");
    }

    /// task 325: `DENNO_PF_PREAD` は既定 on、`0` 系だけが偽。
    #[test]
    fn pread_gate_truth_table() {
        assert!(pread_from_value(None), "未設定は既定 (on)");
        assert!(pread_from_value(Some("")), "空も既定 (on)");
        assert!(!pread_from_value(Some("0")));
        assert!(!pread_from_value(Some("off")));
        assert!(!pread_from_value(Some("false")));
        assert!(!pread_from_value(Some("no")));
        assert!(pread_from_value(Some("1")));
        assert!(pread_from_value(Some("on")));
        assert!(pread_from_value(Some("ON")));
        assert!(pread_from_value(Some("x")), "解析不能は既定 (on)");
    }

    /// task 325: `DENNO_PF_PREAD_KB` の丸めと既定。
    #[test]
    fn pread_kb_rounds_and_defaults() {
        // task 530: 実区間 0.93 MB を切る 384 KiB が既定 (4 MiB では 1 本になる)。
        assert_eq!(DEFAULT_PREAD_KB, 384);
        assert_eq!(pread_kb_from_value(None), DEFAULT_PREAD_KB);
        assert_eq!(pread_kb_from_value(Some("")), DEFAULT_PREAD_KB);
        assert_eq!(pread_kb_from_value(Some("0")), DEFAULT_PREAD_KB);
        assert_eq!(pread_kb_from_value(Some("1")), 64, "下限 64 KiB");
        assert_eq!(pread_kb_from_value(Some("1024")), 1024);
        assert_eq!(pread_kb_from_value(Some("999999")), 65536, "上限 64 MiB");
        assert_eq!(pread_kb_from_value(Some("x")), DEFAULT_PREAD_KB);
    }

    /// task 349: `DENNO_PF_STREAM_PREAD` は既定 off、`1` 系だけが真。
    #[test]
    fn stream_pread_gate_truth_table() {
        assert!(!stream_pread_from_value(None), "未設定は既定 (off)");
        assert!(!stream_pread_from_value(Some("")), "空も既定 (off)");
        assert!(!stream_pread_from_value(Some("0")));
        assert!(!stream_pread_from_value(Some("off")));
        assert!(!stream_pread_from_value(Some("x")), "解析不能は既定 (off)");
        assert!(stream_pread_from_value(Some("1")));
        assert!(stream_pread_from_value(Some("on")));
        assert!(stream_pread_from_value(Some("TRUE")));
        assert!(stream_pread_from_value(Some(" yes ")));
    }

    /// task 415: `DENNO_PF_EMBED_PAR` の丸めと既定 (16 本。lab t415b で採用)。
    #[test]
    fn task415_embed_par_rounds_and_defaults() {
        assert_eq!(embed_par_from_value(None), 16, "未設定は既定 16");
        assert_eq!(embed_par_from_value(Some("")), 16);
        assert_eq!(embed_par_from_value(Some("x")), 16, "解析不能は既定");
        assert_eq!(embed_par_from_value(Some("0")), 0, "0 は直列 (切り戻し)");
        assert_eq!(embed_par_from_value(Some("1")), 1, "1 も直列 (プールを作らない)");
        assert_eq!(embed_par_from_value(Some(" 32 ")), 32);
        assert_eq!(embed_par_from_value(Some("999")), 64, "上限 64");
        assert_eq!(EMBED_PAR_ENV, "DENNO_PF_EMBED_PAR");
        assert_eq!(DEFAULT_EMBED_PAR, 16);
    }

    /// task 415: `DENNO_PF_EMBED_OVL` は既定 on (lab t415b で採用)、0 系だけが偽。
    #[test]
    fn task415_embed_ovl_gate_truth_table() {
        assert!(embed_ovl_from_value(None), "未設定は既定 (on)");
        assert!(embed_ovl_from_value(Some("")), "空も既定 (on)");
        assert!(embed_ovl_from_value(Some("x")), "解析不能は既定 (on)");
        assert!(!embed_ovl_from_value(Some("0")));
        assert!(!embed_ovl_from_value(Some("off")));
        assert!(embed_ovl_from_value(Some("1")));
        assert!(embed_ovl_from_value(Some(" TRUE ")));
        assert_eq!(EMBED_OVL_ENV, "DENNO_PF_EMBED_OVL");
        assert!(DEFAULT_EMBED_OVL);
    }

    /// task 423: `DENNO_PF_PLE_LJOIN` は既定 on (t423a/t423b で採用)、`0` 系だけが偽。
    #[test]
    fn task423_ple_ljoin_gate_truth_table() {
        assert!(ple_ljoin_from_value(None), "未設定は既定 (on)");
        assert!(ple_ljoin_from_value(Some("")), "空も既定 (on)");
        assert!(ple_ljoin_from_value(Some("x")), "解析不能は既定 (on)");
        assert!(!ple_ljoin_from_value(Some("0")));
        assert!(!ple_ljoin_from_value(Some("off")));
        assert!(!ple_ljoin_from_value(Some(" FALSE ")));
        assert!(!ple_ljoin_from_value(Some("no")));
        assert!(ple_ljoin_from_value(Some("1")));
        assert!(ple_ljoin_from_value(Some("on")));
        assert_eq!(PLE_LJOIN_ENV, "DENNO_PF_PLE_LJOIN");
        assert!(DEFAULT_PLE_LJOIN, "lab t423a/t423b で採ったので既定 on");
    }

    /// task 349 / 353: `DENNO_PF_PLE_PIPE` は既定 on (t353a で採用)、`0` 系だけが偽。
    #[test]
    fn ple_pipe_gate_truth_table() {
        assert!(ple_pipe_from_value(None), "未設定は既定 (on)");
        assert!(ple_pipe_from_value(Some("")), "空も既定 (on)");
        assert!(!ple_pipe_from_value(Some("0")));
        assert!(!ple_pipe_from_value(Some("off")));
        assert!(!ple_pipe_from_value(Some("x")), "解析不能は偽 (明示の真値だけ on)");
        assert!(ple_pipe_from_value(Some("1")));
        assert!(ple_pipe_from_value(Some("on")));
        assert!(ple_pipe_from_value(Some("TRUE")));
        assert!(ple_pipe_from_value(Some(" yes ")));
        assert_eq!(PLE_PIPE_ENV, "DENNO_PF_PLE_PIPE");
        assert!(DEFAULT_PLE_PIPE);
    }

    /// task 357 / 419: `DENNO_PF_PLE_THREADS` の丸めと既定 (128 本)。
    #[test]
    fn ple_threads_rounds_and_defaults() {
        assert_eq!(ple_threads_from_value(None), 128, "未設定は既定 128");
        assert_eq!(ple_threads_from_value(Some("")), 128);
        assert_eq!(ple_threads_from_value(Some("x")), 128, "解析不能は既定");
        assert_eq!(ple_threads_from_value(Some("0")), 128, "0 は既定へ");
        assert_eq!(ple_threads_from_value(Some("64")), 64);
        assert_eq!(ple_threads_from_value(Some(" 32 ")), 32, "切り戻しは 32");
        assert_eq!(ple_threads_from_value(Some("999")), 128, "上限 128");
        assert_eq!(PLE_THREADS_ENV, "DENNO_PF_PLE_THREADS");
        assert_eq!(DEFAULT_PLE_THREADS, 128, "task 419 で 128 にした");
    }

    /// task 325 / 358 / 606: `DENNO_PF_PREAD_THREADS` の丸めと既定 (16 本)。
    ///
    /// task 358 で 0 (共有プール 14 本) から 32 本へ変え (lab t358b)、task 606 で
    /// 16 本へ戻した (lab t606b: 上げ 3 本 x 32 = 96 本は濃すぎる。14k cold
    /// -6.6 .. -11.8%、3,826 は柵の内側)。**`0` は明示的な切り戻し**として 0 を
    /// 返す (未設定・空・解析不能だけが新しい既定へ行く)。
    #[test]
    fn pread_threads_rounds_and_defaults() {
        assert_eq!(pread_threads_from_value(None), 16, "未設定は新しい既定 16");
        assert_eq!(pread_threads_from_value(Some("")), 16);
        assert_eq!(pread_threads_from_value(Some("0")), 0, "0 = 共有プールへ戻す");
        assert_eq!(
            pread_threads_from_value(Some("32")),
            32,
            "task 606 の切り戻しは =32"
        );
        assert_eq!(pread_threads_from_value(Some(" 16 ")), 16);
        assert_eq!(pread_threads_from_value(Some("999")), 64, "上限 64");
        assert_eq!(pread_threads_from_value(Some("x")), 16);
        assert_eq!(PREAD_THREADS_ENV, "DENNO_PF_PREAD_THREADS");
        assert_eq!(DEFAULT_PREAD_THREADS, 16);
    }

    /// task 325: 塊に切っても合計は元の長さで、隙間も重なりも無い。
    #[test]
    fn pread_blocks_cover_exactly() {
        for (len, blk) in [(0usize, 64usize), (1, 64), (63, 64), (64, 64), (65, 64), (1000, 300)] {
            let v = pread_blocks(len, blk);
            let total: usize = v.iter().map(|&(_, n)| n).sum();
            assert_eq!(total, len, "len={len} blk={blk}");
            let mut at = 0usize;
            for (off, n) in v {
                assert_eq!(off, at, "隙間か重なりがある (len={len} blk={blk})");
                assert!(n > 0 && n <= blk.max(1));
                at += n;
            }
            assert_eq!(at, len);
        }
        // 0 バイトは 0 個 (空の区間を作らない)。
        assert!(pread_blocks(0, 4096).is_empty());
    }

    fn by_expert_fixture() -> Vec<Vec<(usize, usize)>> {
        // expert 0: 3 行、1: 0 行、2: 5 行、3: 1 行、4: 2 行
        let mut v: Vec<Vec<(usize, usize)>> = vec![Vec::new(); 5];
        v[0] = vec![(0, 0), (2, 1), (9, 2)];
        v[2] = vec![(0, 1), (1, 0), (3, 3), (4, 1), (9, 0)];
        v[3] = vec![(7, 0)];
        v[4] = vec![(5, 2), (6, 1)];
        v
    }

    /// 選んだ expert の行だけが 1 回ずつ入り、`seg` の row_off が詰まっていること。
    #[test]
    fn plan_keeps_expert_order_and_offsets() {
        let be = by_expert_fixture();
        let pick = [true, true, false, true, true];
        let plan = build_plan(&be, &pick);
        assert_eq!(plan.nseg(), 3, "空の expert 1 と未選択の expert 2 は入らない");
        assert_eq!(plan.experts, vec![0, 3, 4]);
        assert_eq!(plan.total_rows, 3 + 1 + 2);
        assert_eq!(plan.seg.len(), 3 * 4);
        assert_eq!(&plan.seg[0..4], &[3, 0, 0, 0]);
        assert_eq!(&plan.seg[4..8], &[1, 3, 0, 0]);
        assert_eq!(&plan.seg[8..12], &[2, 4, 0, 0]);
        assert_eq!(plan.rows, vec![0, 2, 9, 7, 5, 6]);
        // 各行はちょうど 1 回、(expert, token) の対応が保たれている
        let mut seen: Vec<(usize, usize)> = Vec::new();
        for (s, &ei) in plan.experts.iter().enumerate() {
            let m = plan.seg[s * 4] as usize;
            let off = plan.seg[s * 4 + 1] as usize;
            for r in 0..m {
                let t = plan.rows[off + r] as usize;
                seen.push((ei, t));
            }
        }
        let mut want: Vec<(usize, usize)> = be
            .iter()
            .enumerate()
            .filter(|(i, _)| pick[*i])
            .flat_map(|(i, v)| v.iter().map(move |&(t, _)| (i, t)))
            .collect();
        seen.sort_unstable();
        want.sort_unstable();
        assert_eq!(seen, want, "行の取りこぼし・重複がある");
    }

    /// task 242: グループ局所の g/u/act に要る行数は「グループの最大行数」。
    ///
    /// カーネルは行の添字が絶対なので、呼び出し側は
    /// `ポインタ - グループ先頭行 * n_out * 4` で渡す。この行数だけ持てば、
    /// どのグループも自分の範囲しか触らない。
    #[test]
    fn max_group_rows_is_the_largest_group_span() {
        // 6 expert / 行数 3,1,2,4,1,2 (合計 13)。
        let seg: Vec<u32> = vec![
            3, 0, 0, 0, // rows 0..3
            1, 3, 0, 0, // rows 3..4
            2, 4, 0, 0, // rows 4..6
            4, 6, 0, 0, // rows 6..10
            1, 10, 0, 0, // rows 10..11
            2, 11, 0, 0, // rows 11..13
        ];
        // 2 グループ: 0..6 は 6 行、6..13 は 7 行。
        assert_eq!(max_group_rows(&seg, &[(0, 3), (3, 6)]), Some(7));
        // 1 グループなら全体 (13 行)。
        assert_eq!(max_group_rows(&seg, &[(0, 6)]), Some(13));
        // 3 グループ: 6 / 4 / 2 行。
        assert_eq!(max_group_rows(&seg, &[(0, 3), (3, 4), (4, 6)]), Some(6));
        // 壊れた入力は None (呼び出し側は従来の全体サイズへ落ちる)。
        assert_eq!(max_group_rows(&seg, &[]), None);
        assert_eq!(max_group_rows(&seg[..11], &[(0, 3)]), None);
        assert_eq!(max_group_rows(&seg, &[(0, 9)]), None);
        assert_eq!(max_group_rows(&seg, &[(2, 2)]), None);
        // group_bounds の結果と組み合わせても一致する。
        let needs = vec![100usize, 100, 100, 100, 100, 100];
        let bounds = group_bounds(&needs, 350, 64).expect("3 本ずつ 2 グループ");
        assert_eq!(bounds, vec![(0, 3), (3, 6)]);
        assert_eq!(max_group_rows(&seg, &bounds), Some(7));
    }

    /// task 242: グループ局所の `seg` は各行の先頭がグループ先頭から 0 起点に
    /// なり、行表をグループ先頭行だけ足して渡せば元の行に対応する。
    #[test]
    fn seg_group_local_rebases_each_group_to_zero() {
        let seg: Vec<u32> = vec![
            3, 0, 0, 0, // rows 0..3
            1, 3, 0, 0, // rows 3..4
            2, 4, 0, 0, // rows 4..6
            4, 6, 0, 0, // rows 6..10
            1, 10, 0, 0, // rows 10..11
            2, 11, 0, 0, // rows 11..13
        ];
        let bounds = vec![(0usize, 3usize), (3, 6)];
        let gl = seg_group_local(&seg, &bounds).expect("直せる");
        assert_eq!(gl.len(), seg.len());
        // 行数は変えない。
        for i in 0..6 {
            assert_eq!(gl[i * 4], seg[i * 4], "segment {i} の行数が変わった");
        }
        // グループ 0 は元のまま (先頭が 0)、グループ 1 は 6 を引く。
        assert_eq!(&gl[0..12], &seg[0..12]);
        assert_eq!(&gl[12..24], &[4, 0, 0, 0, 1, 4, 0, 0, 2, 5, 0, 0]);
        // 相対化しても「グループの最大行数」は同じ。
        assert_eq!(max_group_rows(&gl, &bounds), max_group_rows(&seg, &bounds));
        // 1 グループなら全体が 0 起点 (先頭は元から 0 なので不変)。
        assert_eq!(seg_group_local(&seg, &[(0, 6)]).as_deref(), Some(&seg[..]));
        // 壊れた入力は None。
        assert_eq!(seg_group_local(&seg, &[]), None);
        assert_eq!(seg_group_local(&seg[..11], &[(0, 3)]), None);
        assert_eq!(seg_group_local(&seg, &[(0, 9)]), None);
        // 先頭より小さい行番号が来たら None (plan の並びが壊れている)。
        // segment 4 はグループ 1 (先頭 6) の中なので、0 は先頭より小さい。
        let mut bad = seg.clone();
        bad[4 * 4 + 1] = 0;
        assert_eq!(seg_group_local(&bad, &[(0, 3), (3, 6)]), None);
    }

    /// task 242: グループ局所の添字をカーネルと同じ式で辿り、どの領域も
    /// はみ出さないこと (lab t242a は down の行表を足して error 700 になった)。
    ///
    /// - gate/up: 出力 = `(rel + r) * ff + row0` → `rows_cap * ff` 未満
    /// - gate/up: 入力 = `x[rows_gu[abs_start + rel + r]]` → `ntok` 未満
    /// - down: 入力 = `act[rows_id[rel + r]]` = `act[rel + r]` → グループ局所
    ///   (`abs_start` を足したら act の範囲外になる)
    #[test]
    fn group_local_indices_stay_inside_the_group_scratch() {
        // 5 expert / 行数 40,10,80,25,5 (= 160 行) / トークンは 7 個を巡回。
        let rows_per = [40usize, 10, 80, 25, 5];
        let ntok = 7usize;
        let (ff, e) = (4usize, 3usize);
        let mut by_expert: Vec<Vec<(usize, usize)>> = Vec::new();
        let mut t = 0usize;
        for &m in rows_per.iter() {
            let mut v = Vec::new();
            for _ in 0..m {
                v.push((t % ntok, 0));
                t += 1;
            }
            by_expert.push(v);
        }
        let pick = vec![true; 5];
        let plan = build_plan(&by_expert, &pick);
        let total_rows = plan.total_rows;
        assert_eq!(total_rows, 160);
        let needs = vec![100usize; 5];
        let bounds = group_bounds(&needs, 250, 64).expect("2 本ずつ + 端数");
        let gl = seg_group_local(&plan.seg, &bounds).expect("直せる");
        let cap = max_group_rows(&plan.seg, &bounds).expect("行数");
        let mut seen = 0usize;
        for &(a, b) in &bounds {
            let abs_start = plan.seg[a * 4 + 1] as usize;
            for i in a..b {
                let m = gl[i * 4] as usize;
                let rel0 = gl[i * 4 + 1] as usize;
                for r in 0..m {
                    let rel = rel0 + r;
                    // gate/up の出力はグループの作業域に収まる。
                    assert!(rel < cap, "g/u の行 {rel} が cap {cap} を超えた");
                    assert!(rel * ff < cap * ff);
                    // gate/up の入力は絶対の行表 (abs_start を足したもの) で引く。
                    let abs_row = abs_start + rel;
                    assert_eq!(
                        plan.rows[abs_row], plan.rows[abs_start + rel0 + r],
                        "行表の対応がずれた"
                    );
                    assert!((plan.rows[abs_row] as usize) < ntok);
                    // down の入力はグループ局所の act (identity のまま)。
                    assert_eq!(rel, abs_row - abs_start);
                    assert!(rel * e < cap * e, "act の行 {rel} が範囲外");
                    // down の出力は全体の h (絶対)。
                    assert!((abs_row) * e < (total_rows + ntok) * e);
                    seen += 1;
                }
            }
        }
        assert_eq!(seen, total_rows, "全ての行を 1 回ずつ辿る");
    }

    /// task 233: 行の加重和の表に共有 expert を 1 列足す。行は
    /// 「routed (expert 昇順) のあと、各トークンの共有行」で、係数は sh_w。
    #[test]
    fn row_table_with_shared_appends_one_term_per_token() {
        let (ntok, k) = (3usize, 2usize);
        let prow: Vec<u32> = vec![0, 5, 1, 6, 2, 7];
        let wrow: Vec<f32> = vec![0.5, 0.5, 0.25, 0.75, 1.0, 0.0];
        let sh: Vec<f32> = vec![0.9, 0.8, 0.7];
        let (pr, wr) = row_table_with_shared(&prow, &wrow, ntok, k, 6, &sh).expect("足せる");
        assert_eq!(pr.len(), ntok * (k + 1));
        assert_eq!(wr.len(), ntok * (k + 1));
        for t in 0..ntok {
            assert_eq!(
                &pr[t * 3..t * 3 + 2],
                &prow[t * 2..(t + 1) * 2],
                "routed の行が動いた"
            );
            assert_eq!(wr[t * 3], wrow[t * 2], "routed の重みが動いた");
            assert_eq!(wr[t * 3 + 1], wrow[t * 2 + 1]);
            assert_eq!(pr[t * 3 + 2], (6 + t) as u32, "共有の行は h の末尾");
            assert_eq!(wr[t * 3 + 2], sh[t], "共有の係数");
        }
        // 形が合わないときは None (黙って詰めない)。
        assert!(row_table_with_shared(&prow, &wrow, ntok, k, 6, &sh[..2]).is_none());
        assert!(row_table_with_shared(&prow[..5], &wrow, ntok, k, 6, &sh).is_none());
        assert!(row_table_with_shared(&prow, &wrow, ntok, 0, 6, &sh).is_none());
    }

    /// 全部ヒットなら行数は選択数 (nt x k) と一致する。
    #[test]
    fn plan_all_hits_covers_every_pair() {
        let mut be: Vec<Vec<(usize, usize)>> = vec![Vec::new(); 4];
        for t in 0..32usize {
            for j in 0..3usize {
                be[(t * 3 + j) % 4].push((t, j));
            }
        }
        let pick = [true; 4];
        let plan = build_plan(&be, &pick);
        assert_eq!(plan.total_rows, 96);
        assert_eq!(plan.nseg(), 4);
        assert_eq!(identity_rows(4), vec![0, 1, 2, 3]);
    }

    /// 起動形: 256 ブロック型は 8 行 / block、レーンブロック型は 4 行 / block。
    #[test]
    fn launch_plan_shapes() {
        let p = launch_plan(2, 200, 640).expect("plan");
        assert_eq!(p.grid, (80, 200, 1));
        assert_eq!(p.block, (128, 1, 1));
        let q = launch_plan(2, 200, 2560).expect("plan");
        assert_eq!(q.grid, (320, 200, 1));
        // down は IQ4_NL / Q2_0 (スロット 4/5) = 4 行 / block
        let r = launch_plan(4, 200, 2560).expect("plan");
        assert_eq!(r.grid, (640, 200, 1));
        assert_eq!(tile_of(0), 8);
        assert_eq!(tile_of(5), 4);
        assert!(launch_plan(0, 0, 640).is_none());
        assert!(launch_plan(0, 1, 0).is_none());
        assert!(launch_plan(0, 65536, 640).is_none());
        // タイルで割り切れない形は起動しない (端数は CPU で計算する)
        assert!(launch_plan(0, 1, 641).is_none());
        assert!(launch_plan(4, 1, 642).is_none());
    }

    /// task 309: K 系のスロット・カーネル名・起動形 (UD-Q4_K_XL の実形)。
    #[test]
    fn k_slots_names_and_plans() {
        use crate::kquant::GgmlType as T;
        assert_eq!(slot(T::Q4K), Some(K_SLOT0));
        assert_eq!(slot(T::Q5K), Some(K_SLOT0 + 1));
        assert_eq!(slot(T::Q6K), Some(K_SLOT0 + 2));
        assert_eq!(slot(T::Q5_1), Some(K_SLOT0 + 3));
        assert_eq!(slot(T::Q8_0), Some(K_SLOT0 + 4));
        // IQ 系のスロットは動かない (既存のカーネル名と一致)。
        assert_eq!(slot(T::IQ3S), Some(2));
        assert_eq!(kernel_name(2), Some("dno_exp_pf_iq3s"));
        assert_eq!(kernel_name(5), Some("dno_exp_pf_q2_0"));
        assert_eq!(kernel_name(6), Some("dno_exp_k_pf_q4k"));
        assert_eq!(kernel_name(7), Some("dno_exp_k_pf_q5k"));
        assert_eq!(kernel_name(8), Some("dno_exp_k_pf_q6k"));
        assert_eq!(kernel_name(9), Some("dno_exp_k_pf_q5_1"));
        assert_eq!(kernel_name(10), Some("dno_exp_k_pf_q8_0"));
        assert_eq!(kernel_name(SLOTS), None, "スロットの外は名前を持たない");
        assert!(is_k_slot(K_SLOT0) && is_k_slot(SLOTS - 1) && !is_k_slot(IQ_SLOTS - 1));
        // 256 要素ブロックの型は 8 行 / block、32 要素ブロックの型は 4 行 / block。
        assert_eq!(tile_of(K_SLOT0), 8, "Q4_K");
        assert_eq!(tile_of(K_SLOT0 + 2), 8, "Q6_K");
        assert_eq!(tile_of(K_SLOT0 + 3), 4, "Q5_1");
        assert_eq!(tile_of(K_SLOT0 + 4), 4, "Q8_0");
        // UD-Q4_K_XL の形: gate/up は k=2560 → n=640、down は k=640 → n=2560。
        let g = launch_plan(slot(T::Q4K).unwrap(), 200, 640).expect("gate の形");
        assert_eq!(g.grid, (80, 200, 1));
        assert_eq!(g.block, (128, 1, 1));
        let d = launch_plan(slot(T::Q5_1).unwrap(), 200, 2560).expect("down の形");
        assert_eq!(d.grid, (640, 200, 1));
        // k の割り切り: Q4_K は 256 の倍数だけ、Q5_1 は 32 の倍数だけ。
        assert!(row_bytes(T::Q4K, 2560).is_some());
        assert!(row_bytes(T::Q4K, 640).is_none(), "down を Q4_K で読んではいけない");
        assert_eq!(row_bytes(T::Q5_1, 640), Some(480));
        assert_eq!(row_bytes(T::Q8_0, 2560), Some(2720));
        assert_eq!(row_bytes(T::Q6K, 2560), Some(2100));
    }

    /// task 419: IQ 系の行数の床は既定 0 (床なし)。値はそのまま読む。
    #[test]
    fn iq_min_rows_truth_table() {
        assert_eq!(iq_min_rows_from_value(None), 0, "未設定は床なし");
        assert_eq!(iq_min_rows_from_value(Some("")), 0);
        assert_eq!(iq_min_rows_from_value(Some("x")), 0, "解析不能は床なし");
        assert_eq!(iq_min_rows_from_value(Some("0")), 0, "0 は床なし");
        assert_eq!(iq_min_rows_from_value(Some("16")), 16);
        assert_eq!(iq_min_rows_from_value(Some(" 32 ")), 32, "空白は落とす");
        assert_eq!(DEFAULT_IQ_MIN_ROWS, 0, "既定が動いている");
        assert_eq!(IQ_MIN_ROWS_ENV, "DENNO_PF_EXP_IQ_MIN_ROWS");
        // 床の判定は K 系と同じ関数 (行 0 は回さない)。
        assert!(!k_expert_pays(15, 16));
        assert!(k_expert_pays(16, 16));
        assert!(k_expert_pays(1, 0), "床 0 は全部 GPU");
    }

    /// task 309: K 系のゲートは IQ ゲートの内側・既定 off・明示の真値だけ on。
    #[test]
    fn k_gate_truth_table() {
        assert!(!k_from_value(false, Some("1")), "IQ ゲート off なら動かない");
        assert!(!k_from_value(false, None));
        assert_eq!(k_from_value(true, None), DEFAULT_K_ON);
        assert_eq!(k_from_value(true, Some("")), DEFAULT_K_ON);
        assert!(k_from_value(true, Some("1")));
        assert!(k_from_value(true, Some("on")));
        assert!(!k_from_value(true, Some("0")));
        assert!(!k_from_value(true, Some("off")));
        assert!(!k_from_value(true, Some("false")));
        // task 309: lab t309b で採用して既定 on (IQ ゲートが前提なので、
        // env 未設定でも `DENNO_EXPERT_IQ_GPU=1` が無ければ k_enabled() は false)。
        assert!(DEFAULT_K_ON, "既定 off に戻っている");
        assert!(k_from_value(true, None), "未設定は既定 (on) でない");
        // write-combined の既定は型で変わる (K 系は通常 pinned)。
        assert!(!stream_wc_for_from(None, true, true), "K 系の既定が WC");
        assert!(stream_wc_for_from(None, true, false), "IQ 系の既定が WC でない");
        assert!(stream_wc_for_from(Some("1"), true, true), "明示値は型より優先");
        assert!(!stream_wc_for_from(Some("0"), true, false), "明示値は型より優先");
        assert!(!stream_wc_for_from(None, false, false), "ストリーミング off");
        // 行数の床 (純関数)。
        assert_eq!(k_min_rows_from_value(None), DEFAULT_K_MIN_ROWS);
        assert_eq!(k_min_rows_from_value(Some("")), DEFAULT_K_MIN_ROWS);
        assert_eq!(k_min_rows_from_value(Some("16")), 16);
        assert_eq!(k_min_rows_from_value(Some("0")), 0);
        assert_eq!(k_min_rows_from_value(Some("x")), DEFAULT_K_MIN_ROWS);
        assert_eq!(DEFAULT_K_MIN_ROWS, 8);
        assert!(!k_expert_pays(7, 8), "床未満は CPU");
        assert!(k_expert_pays(8, 8));
        assert!(!k_expert_pays(0, 0), "行の無い expert は回さない");
        assert!(k_expert_pays(3, 0), "床 0 は全部 GPU");
    }

    /// task 334: 段の終端の待ちを外す 3 本のゲート (lab t334 で採って**既定 on**)と、
    /// 測り直し待ちの 1 本 (既定 off)。
    ///
    /// どれも待つ位置を消すだけで、起動するカーネルも引数もバイト列も変えない
    /// (lab t334 の 8 run で md5 一致)。0 / off / false / no で切り戻せる。
    #[test]
    fn stage_nosync_gate_truth_table() {
        assert!(DEFAULT_STAGE_NOSYNC, "lab t334 で採った既定 on が戻っている");
        assert!(stage_nosync_from_value(None), "未設定は既定 (on)");
        assert!(stage_nosync_from_value(Some("")), "空も既定 (on)");
        assert!(!stage_nosync_from_value(Some("0")));
        assert!(!stage_nosync_from_value(Some("off")));
        assert!(!stage_nosync_from_value(Some("false")));
        assert!(!stage_nosync_from_value(Some("no")));
        assert!(stage_nosync_from_value(Some("1")));
        assert!(stage_nosync_from_value(Some("on")));
        assert!(stage_nosync_from_value(Some(" on ")), "前後の空白は許す");
        assert!(stage_nosync_from_value(Some("true")));
        assert!(stage_nosync_from_value(Some("yes")));
        assert_eq!(STAGE_NOSYNC_ENV, "DENNO_PF_STAGE_NOSYNC");
        // attention 連鎖のほうも同じ規約 (別のゲート名)。
        assert!(DEFAULT_ATTN_NOSYNC);
        assert!(attn_nosync_from_value(None), "未設定は既定 (on)");
        assert!(attn_nosync_from_value(Some("")));
        assert!(!attn_nosync_from_value(Some("0")));
        assert!(!attn_nosync_from_value(Some("off")));
        assert!(attn_nosync_from_value(Some("1")));
        assert!(attn_nosync_from_value(Some("on")));
        assert_eq!(ATTN_NOSYNC_ENV, "DENNO_PF_ATTN_NOSYNC");
        assert_ne!(STAGE_NOSYNC_ENV, ATTN_NOSYNC_ENV, "2 本は独立に切れること");
        // norm (gamma) の常駐。
        assert!(DEFAULT_MIX_GAMMA_CACHE);
        assert!(mix_gamma_cache_from_value(None), "未設定は既定 (on)");
        assert!(mix_gamma_cache_from_value(Some("")));
        assert!(!mix_gamma_cache_from_value(Some("0")));
        assert!(!mix_gamma_cache_from_value(Some("off")));
        assert!(mix_gamma_cache_from_value(Some("1")));
        assert!(mix_gamma_cache_from_value(Some("on")));
        assert_eq!(MIX_GAMMA_CACHE_ENV, "DENNO_PF_MIX_GAMMA_CACHE");
        // GDN の状態の書き戻し (直接 D2H) は 1 サンプルだけなので既定 off。
        assert!(!DEFAULT_GDN_WB_DIRECT);
        assert!(!gdn_wb_direct_from_value(None), "未設定は既定 off");
        assert!(!gdn_wb_direct_from_value(Some("0")));
        assert!(gdn_wb_direct_from_value(Some("1")));
        assert_eq!(GDN_WB_DIRECT_ENV, "DENNO_PF_GDN_WB_DIRECT");
    }

    /// ゲートは `DENNO_EXPERT_IQ_GPU=1` の内側だけ。既定は [`DEFAULT_ON`]。
    #[test]
    fn gate_needs_iq_and_parses_values() {
        assert!(!pf_from_value(false, Some("1")), "IQ ゲート off なら動かない");
        assert!(!pf_from_value(false, None));
        assert_eq!(pf_from_value(true, None), DEFAULT_ON);
        assert_eq!(pf_from_value(true, Some("")), DEFAULT_ON);
        assert!(pf_from_value(true, Some("1")));
        assert!(pf_from_value(true, Some("on")));
        assert!(!pf_from_value(true, Some("0")));
        assert!(!pf_from_value(true, Some("off")));
        assert!(!pf_from_value(true, Some("false")));
        // task 151: lab t151c で採用。未設定でも `DENNO_EXPERT_IQ_GPU=1` なら on。
        assert!(DEFAULT_ON, "既定 off に戻っている");
        assert!(pf_from_value(true, None), "未設定は既定 (on) でない");
        assert_eq!(DEFAULT_UPLOAD_MB, 0, "既定で prefill が LRU に積んでいる");
        assert_eq!(upload_mb(), 0, "既定の上げ直しが 0 でない");
    }

    /// 上げ直しの予算は MB から本数へ (1 本 2.05 MB)。
    #[test]
    fn upload_budget_is_bytes_over_expert_size() {
        assert_eq!(upload_budget_experts(), (upload_mb() << 20) / 2_048_000);
    }

    /// task 2490: `DENNO_CUDA_PF_CHUNK_AUTO` の解釈と、プールの大きい形を
    /// 採ってよいかの判定。
    #[test]
    fn chunk_auto_gate_truth_table() {
        assert!(!DEFAULT_CHUNK_AUTO, "task 2490 の採否前は既定 off");
        assert_eq!(CHUNK_AUTO_ENV, "DENNO_CUDA_PF_CHUNK_AUTO");
        // 明示的な真値だけ on (空・解析不能・偽値は off)。
        for v in [
            None,
            Some(""),
            Some("  "),
            Some("0"),
            Some("off"),
            Some("x"),
        ] {
            assert!(!chunk_auto_from_value(v), "{v:?} は off");
        }
        for v in [Some("1"), Some("on"), Some("true"), Some(" yes ")] {
            assert!(chunk_auto_from_value(v), "{v:?} は on");
        }
        // auto off は従来どおり (dev MoE が落ちていても大きい形を試す)。
        assert!(pf_pool_big_allowed(false, true));
        assert!(pf_pool_big_allowed(false, false));
        // auto on は dev MoE が回るときだけ大きい形を採る。
        assert!(pf_pool_big_allowed(true, true));
        assert!(
            !pf_pool_big_allowed(true, false),
            "CPU expert 経路でタイルを上げてしまう"
        );
    }

    /// task 239: 均等割りの**発火**条件。
    ///
    /// lab t239c では `chunk_override().is_some()` で判定していたため、
    /// 未設定でも `Some(既定)` が返ってゲートが一度も発火せず、up_MB が
    /// バイト一致のままだった。ここで 4 条件の全組み合わせを固定する。
    #[test]
    fn chunk_for_prefill_fires_only_on_all_three_conditions() {
        let (n, base, cap) = (3222usize, DEFAULT_PF_CHUNK_STREAM, CHUNK_BALANCE_CAP);
        // 3 条件が揃ったときだけ均等割り (3,222 → 1,611 × 2 枚)。
        assert_eq!(chunk_for_prefill(n, base, cap, true, false, true, false), 1611);
        // ゲート off。
        assert_eq!(chunk_for_prefill(n, base, cap, false, false, true, false), base);
        // ストリーミング off (従来経路)。
        assert_eq!(chunk_for_prefill(n, base, cap, true, false, false, false), base);
        // `DENNO_PF_CHUNK` の明示指定がある。
        assert_eq!(chunk_for_prefill(n, base, cap, true, false, true, true), base);
        // 1 枚で収まる長さはゲート on でもそのまま。
        assert_eq!(chunk_for_prefill(1000, base, cap, true, false, true, false), 1000);
        // 2 枚を超える長さ (14k) は long ゲート off なら触らない (task 197 の実測領域)。
        assert_eq!(
            chunk_for_prefill(14018, base, cap, true, false, true, false),
            base,
            "長いプロンプトのチャンクを変えてしまった"
        );
        assert_eq!(chunk_for_prefill(4095, base, cap, true, false, true, false), base);
        // 2 枚ちょうどまでは均等割り。
        assert_eq!(chunk_for_prefill(4094, base, cap, true, false, true, false), 2047);
    }

    /// task 246: 長いプロンプトの均等割りは専用ゲート (`BALANCE_LONG`) の内側だけ。
    ///
    /// 14,018 は固定 1,536 で 10 枚 (9 × 1,536 + 194)、均等割りで 2,003 × 7 枚。
    /// 枚数が 3 割減るので、ミス expert の上げ直しもそのぶん減る (推定)。
    #[test]
    fn chunk_balance_long_extends_to_long_prompts() {
        let (base, cap) = (DEFAULT_PF_CHUNK_STREAM, CHUNK_BALANCE_CAP);
        assert!(!chunk_balance_long_from_value(None), "既定は off");
        assert!(!chunk_balance_long_from_value(Some("0")));
        assert!(chunk_balance_long_from_value(Some("1")));
        assert!(chunk_balance_long_from_value(Some(" on ")));
        // long off: 14k は従来の 1,536 のまま (10 枚)。
        assert_eq!(
            chunk_for_prefill(14018, base, cap, true, false, true, false),
            base
        );
        // long on: 2,003 × 7 枚。
        let c = chunk_for_prefill(14018, base, cap, true, true, true, false);
        assert_eq!(c, 2003);
        assert_eq!(14018usize.div_ceil(c), 7);
        // 上限は GDN 連鎖の境界 (2,048) の手前を守る。
        assert!(c <= cap && c < 2048);
        // 短いプロンプトの答えは long の有無で変わらない。
        for n in [1000usize, 3222, 3826, 4094] {
            assert_eq!(
                chunk_for_prefill(n, base, cap, true, true, true, false),
                chunk_for_prefill(n, base, cap, true, false, true, false),
                "n={n} で long が短い側の答えを変えた"
            );
        }
    }

    /// task 915: 16K-32K のチャンク編成の不変条件 (固定 / 均等割りの両方)。
    ///
    /// 長文で守るべきは 3 つ:
    /// (1) 1 枚が GDN 前処理の連鎖の境界 `GDN_CHUNK_MIN_TOKENS` (2,048) を踏まない
    ///     (踏むと ssm がデバイス連鎖の外へ落ちる。task 197 の 3.96 -> 24.7 s)。
    /// (2) チャンクの覆いに隙間も重なりも無い (最後の 1 枚だけ短い)。
    /// (3) 均等割りは枚数を増やさない (ミス expert の上げ直しを増やさない)。
    #[test]
    fn chunk_schedule_at_16k_and_32k() {
        let (base, cap) = (DEFAULT_PF_CHUNK_STREAM, CHUNK_BALANCE_CAP);
        for n in [16_375usize, 16_384, 20_000, 24_576, 30_000, 32_768] {
            // 固定 (既定): 1 枚は base、枚数は ceil(n/base)。
            let fixed = chunk_for_prefill(n, base, cap, false, false, true, false);
            assert_eq!(fixed, base, "balance off は固定 {base}");
            assert_eq!(n.div_ceil(fixed), n.div_ceil(base));
            // 均等割り (long on): 上限以下・境界未満・枚数は固定以下。
            let bal = chunk_for_prefill(n, base, cap, true, true, true, false);
            assert!(bal >= 1 && bal <= cap, "n={n} chunk={bal}");
            // 上限は GDN 連鎖の境界 2,048 の手前 (cap + 1 がその境界)。
            assert!(bal < cap + 1, "GDN 連鎖の境界を踏んだ: n={n} chunk={bal}");
            let nch = n.div_ceil(bal);
            assert!(nch <= n.div_ceil(base), "n={n}: 枚数が増えた {nch}");
            // 覆いは厳密で、空のチャンクを作らない。
            let mut cov = 0usize;
            let mut last = 0usize;
            for i in 0..nch {
                let a = i * bal;
                let b = ((i + 1) * bal).min(n);
                assert!(b > a, "n={n}: 空のチャンク {i}");
                cov += b - a;
                last = b - a;
            }
            assert_eq!(cov, n, "n={n}: 覆いが合わない (chunk={bal} nch={nch})");
            // 端数の小さい最後の 1 枚を作らない (半分以上)。
            assert!(
                2 * last >= bal.min(n),
                "n={n}: 端数 {last} が chunk {bal} の半分未満"
            );
        }
        // 32,768 の固定編成は末尾がちょうど 512 で、ストリーミング経路の
        // 下限 (`DEFAULT_STREAM_MIN_TOK`) に載る (下回ると末尾だけ従来経路)。
        let tail = 32_768 - (32_768usize.div_ceil(base) - 1) * base;
        assert_eq!(tail, 512);
        assert!(tail >= DEFAULT_STREAM_MIN_TOK, "末尾が従来経路へ落ちる");
    }

    /// task 915: 均等割りは **どの枝でも** 上限を超えない。
    ///
    /// 旧実装は `n <= base` の枝だけ `cap` を見ておらず、`base > cap` のとき
    /// 上限 (GDN 連鎖の境界の手前) を超える値を返せた。
    #[test]
    fn balanced_chunk_never_exceeds_the_cap() {
        for n in [0usize, 1, 512, 1024, 1536, 2047, 2048, 4094, 4095, 16_384, 32_768] {
            for base in [1024usize, 1536, 2047, 4096] {
                for cap in [1024usize, 2047] {
                    let c = balanced_chunk(n, base, cap);
                    assert!(c >= 1 && c <= cap, "n={n} base={base} cap={cap} -> {c}");
                    // 覆いは c で厳密 (n = 0 はこの検査の外)。
                    if n > 0 {
                        let nch = n.div_ceil(c);
                        assert!(nch * c >= n);
                        assert!((nch - 1) * c < n, "n={n} c={c}: 最後の 1 枚が空");
                    }
                }
            }
        }
        // base > cap でも cap で切る (旧実装は 3000 を返した)。
        assert_eq!(balanced_chunk(3000, 4096, 2047), 2047);
        assert_eq!(balanced_chunk(100, 4096, 2047), 100);
        // cap を割る枚数は「cap で割ったときの枚数」を超えない。
        for n in [4094usize, 4095, 16_384, 32_768] {
            let c = balanced_chunk(n, 1536, 2047);
            assert!(n.div_ceil(c) <= n.div_ceil(2047), "n={n} c={c}");
        }
    }

    /// task 246: 寄せ直しのゲート解釈とトークン数の丸め。
    #[test]
    fn dec_reseed_parses_values() {
        assert!(!DEFAULT_DEC_RESEED, "既定 off でない");
        assert!(!dec_reseed_from_value(None));
        assert!(!dec_reseed_from_value(Some("0")));
        assert!(!dec_reseed_from_value(Some("off")));
        assert!(dec_reseed_from_value(Some("1")));
        assert!(dec_reseed_from_value(Some("on")));
        assert!(dec_reseed_from_value(Some(" true ")));
        // 既定は 256 (従来経路に落ちていた末尾チャンクの 150 / 194 を覆う)。
        assert_eq!(DEFAULT_DEC_RESEED_TOK, 256);
        assert_eq!(dec_reseed_tok_from_value(None), DEFAULT_DEC_RESEED_TOK);
        assert_eq!(dec_reseed_tok_from_value(Some("0")), DEFAULT_DEC_RESEED_TOK);
        assert_eq!(dec_reseed_tok_from_value(Some("x")), DEFAULT_DEC_RESEED_TOK);
        assert_eq!(dec_reseed_tok_from_value(Some("64")), 64);
        assert_eq!(
            dec_reseed_tok_from_value(Some("999999")),
            DEC_RESEED_TOK_MAX,
            "上限で丸めていない"
        );
    }

    /// task 246: 控えるのは**最後のチャンクの末尾トークン**だけで、
    /// 触る順は「トークン昇順 → 層昇順 → j 昇順」(従来経路と同じ)。
    #[test]
    fn dec_hot_keeps_only_the_tail_in_token_major_order() {
        let (nt, k, tok) = (4usize, 2usize, 2usize);
        let mut h = DecHot::default();
        // 1 枚目のチャンク (層 0..1)。トークン t の選択は (10*t + layer) 系。
        for layer in 0..2usize {
            let sels: Vec<usize> = (0..nt * k)
                .map(|i| 100 + layer * 10 + (i / k) * 2 + (i % k))
                .collect();
            note_tail_into(&mut h, layer, nt, k, &sels, tok);
        }
        // 2 枚目のチャンク (同じ長さ) は前のチャンクを捨てる。
        for layer in 0..2usize {
            let sels: Vec<usize> = (0..nt * k)
                .map(|i| layer * 10 + (i / k) * 2 + (i % k))
                .collect();
            note_tail_into(&mut h, layer, nt, k, &sels, tok);
        }
        let (keys, ntok) = take_dec_hot_from(&mut h, tok);
        assert_eq!(ntok, 2, "末尾 2 トークンだけのはず");
        // t=2: 層 0 の j=0,1 → 4,5 / 層 1 の j=0,1 → 14,15
        // t=3: 層 0 → 6,7 / 層 1 → 16,17
        assert_eq!(
            keys,
            vec![(0, 4), (0, 5), (1, 14), (1, 15), (0, 6), (0, 7), (1, 16), (1, 17)],
            "トークン昇順 → 層昇順 → j 昇順になっていない"
        );
        // 取り出したら空 (次の prefill のぶんと混ざらない)。
        let (again, _) = take_dec_hot_from(&mut h, tok);
        assert!(again.is_empty(), "取り出し後に残っている");
    }

    /// task 246: `tok` がチャンク長以上なら全トークン、0 相当なら空。
    #[test]
    fn dec_hot_tail_window_is_clamped() {
        let (nt, k) = (3usize, 1usize);
        let mut h = DecHot::default();
        for layer in 0..2usize {
            let sels: Vec<usize> = (0..nt).map(|t| layer * 10 + t).collect();
            note_tail_into(&mut h, layer, nt, k, &sels, nt * 4);
        }
        let (keys, ntok) = take_dec_hot_from(&mut h, nt * 4);
        assert_eq!(ntok, nt);
        assert_eq!(keys.len(), 2 * nt);
        // 先頭のトークンから順に出る。
        assert_eq!(keys[0], (0, 0));
        assert_eq!(keys[1], (1, 10));
    }

    /// task 246: 形が合わない入力は控えない (壊れた配列で層を跨がない)。
    #[test]
    fn dec_hot_ignores_malformed_selection() {
        let mut h = DecHot::default();
        note_tail_into(&mut h, 0, 4, 2, &[1, 2, 3], 2); // 長さ不足
        assert!(take_dec_hot_from(&mut h, 2).0.is_empty());
        note_tail_into(&mut h, 0, 0, 2, &[], 2);
        assert!(take_dec_hot_from(&mut h, 2).0.is_empty());
    }

    /// task 239: 均等割りは「上限の下でチャンク数を最小にする」長さを返す。
    ///
    /// 実際のプロンプト長 (lab t239a/t239b の c2000=3,826 / c8869=3,222) で、
    /// 固定 1536 の 3 枚が 2 枚になること (転送量が 1/3 減る) を固定する。
    #[test]
    fn balanced_chunk_minimizes_chunk_count_under_cap() {
        let (base, cap) = (DEFAULT_PF_CHUNK_STREAM, CHUNK_BALANCE_CAP);
        // 1 枚で収まる長さはそのまま。
        assert_eq!(balanced_chunk(150, base, cap), 150);
        assert_eq!(balanced_chunk(1536, base, cap), 1536);
        // 3,222 → 1,611 × 2 枚 (固定 1536 なら 1,536 + 1,536 + 150 の 3 枚)。
        let c = balanced_chunk(3222, base, cap);
        assert_eq!(c, 1611, "c8869 が 2 枚にならない");
        assert_eq!(3222usize.div_ceil(c), 2);
        // 3,826 → 1,913 × 2 枚。
        let c = balanced_chunk(3826, base, cap);
        assert_eq!(3826usize.div_ceil(c), 2, "c2000 が 2 枚にならない");
        // 14,018 → 7 枚 (固定 1536 なら 10 枚)。
        let c = balanced_chunk(14018, base, cap);
        assert_eq!(14018usize.div_ceil(c), 7);
        // どの長さでも 1 枚は上限を超えない (GDN 連鎖の境界を踏まない)。
        for n in [1usize, 512, 1536, 2000, 3222, 3826, 14018, 65536] {
            let c = balanced_chunk(n, base, cap);
            assert!(c > 0 && c <= cap.max(base), "n={n} のチャンク {c} が上限外");
            assert!(n.div_ceil(c) >= 1);
        }
    }

    /// task 162: 行表は「トークン × j」→ GPU の行番号。載っていない expert の
    /// 位置は穴 (`u32::MAX`) のまま残り、`row_table_zero_slots` で 0 重みになる。
    #[test]
    fn stream_row_table_maps_and_zeroes_holes() {
        let be = by_expert_fixture();
        // expert 0,2,4 は GPU、1,3 は CPU (1 は空なので穴にならない)。
        let pick = [true, true, true, false, true];
        let plan = build_plan(&be, &pick);
        assert_eq!(plan.experts, vec![0, 2, 4]);
        assert_eq!(plan.seg[0..4], [3, 0, 0, 0]);
        assert_eq!(plan.seg[4..8], [5, 3, 0, 0]);
        assert_eq!(plan.seg[8..12], [2, 8, 0, 0]);
        // k = 4、トークンは 0..=9 (fixture のトークン番号) → nt = 10。
        let k = 4;
        let nt = 10;
        let mut prow = row_table_partial(&be, &plan, k, nt).expect("行表");
        // expert 0 (先頭 0): トークン 2 の j=1 → 行 1。
        assert_eq!(prow[2 * k + 1], 1);
        // expert 2 (先頭 3): トークン 3 の j=3 は 3 番目の行 → 3 + 2 = 5。
        assert_eq!(prow[3 * k + 3], 5);
        // expert 4 (先頭 8): トークン 6 の j=1 は 2 番目の行 → 9。
        assert_eq!(prow[6 * k + 1], 9);
        // expert 3 (CPU) の (7,0) は穴。
        assert_eq!(prow[7 * k], u32::MAX);
        let mut w = vec![1.0f32; nt * k];
        let holes = row_table_zero_slots(&mut prow, &mut w);
        assert!(holes >= 1);
        assert_eq!(prow[7 * k], 0);
        assert_eq!(w[7 * k], 0.0);
        assert!(
            row_table_full(&be, &plan, k, nt).is_none(),
            "穴があるのに full"
        );
        // 全部 GPU で全 (t, j) が埋まる表なら strict も通る。
        let mut v: Vec<Vec<(usize, usize)>> = vec![Vec::new(); 2];
        for t in 0..nt {
            for j in 0..k {
                v[(t + j) % 2].push((t, j));
            }
        }
        let plan = build_plan(&v, &[true, true]);
        assert!(row_table_full(&v, &plan, k, nt).is_some(), "全行が載っている");
        assert!(row_table_partial(&be, &plan, 0, nt).is_none(), "k = 0 は表を作らない");
    }

    /// task 162: 上げのグループ分けは「容量」と「本数」の両方で切る。
    /// 1 本だけで容量を超えるなら、その層はストリーミングしない (`None`)。
    #[test]
    fn stream_groups_respect_capacity_and_count() {
        // 常駐 0 (10) と ミス 100 が交互。
        let needs = [0usize, 100, 0, 100, 0, 100, 0, 100, 0, 100];
        let g = group_bounds(&needs, 250, 3).expect("分けられる");
        // 本数の上限 3 が先に効き、どの範囲もミス 2 本 (200 バイト) に収まる。
        assert_eq!(g, vec![(0, 3), (3, 6), (6, 9), (9, 10)]);
        for &(a, b) in &g {
            let sum: usize = needs[a..b].iter().sum();
            assert!(sum <= 250, "容量超過 {sum}");
            assert!(b - a <= 3, "本数超過");
        }
        // 本数の上限だけで切る形。
        let needs = [10usize; 7];
        assert_eq!(
            group_bounds(&needs, 1000, 3).expect("分けられる"),
            vec![(0, 3), (3, 6), (6, 7)]
        );
        // 1 本で容量を超える → この層は上げない。
        assert!(group_bounds(&[500, 10], 400, 8).is_none());
        assert!(group_bounds(&[], 400, 8).is_none());
        assert!(group_bounds(&[10], 0, 8).is_none());
    }

    /// task 324: 先頭だけ小さいグループに切る。担当は重複なし・取りこぼしなしで、
    /// `first == 0` なら従来とまったく同じ。
    #[test]
    fn first_group_is_short_and_covers_everything() {
        let needs = [100usize; 10];
        // 絞らないときは従来と一致する。
        assert_eq!(
            group_bounds_first(&needs, 1000, 4, 0),
            group_bounds(&needs, 1000, 4)
        );
        // 先頭は 1 本、残りは従来の切り方。
        let g = group_bounds_first(&needs, 1000, 4, 1).expect("分けられる");
        assert_eq!(g, vec![(0, 1), (1, 5), (5, 9), (9, 10)]);
        // 先頭 2 本。
        let g = group_bounds_first(&needs, 1000, 4, 2).expect("分けられる");
        assert_eq!(g[0], (0, 2));
        // 容量でも先頭は切られる。
        let needs = [90usize, 90, 90, 90];
        let g = group_bounds_first(&needs, 100, 4, 4).expect("1 本ずつ");
        assert_eq!(g, vec![(0, 1), (1, 2), (2, 3), (3, 4)]);
        // 先頭の指定が上限 (max_group) を超えても本数上限は守る。
        let g = group_bounds_first(&needs, 1000, 2, 9).expect("分けられる");
        assert_eq!(Some(g), group_bounds(&needs, 1000, 2));
        // 全範囲が被覆され、重複が無い。
        let needs = [3usize, 1, 4, 1, 5, 9, 2, 6];
        let g = group_bounds_first(&needs, 1000, 3, 2).expect("分けられる");
        let mut seen = vec![0usize; needs.len()];
        for &(a, b) in &g {
            assert!(a < b && b <= needs.len());
            for s in seen.iter_mut().take(b).skip(a) {
                *s += 1;
            }
        }
        assert!(seen.iter().all(|&c| c == 1), "重複か穴がある: {g:?}");
        // 1 本で容量を超えるものは従来どおり `None`。
        assert!(group_bounds_first(&[500, 10], 400, 8, 1).is_none());
        assert!(group_bounds_first(&[], 400, 8, 1).is_none());
        assert!(group_bounds_first(&[10], 0, 8, 1).is_none());
    }

    /// task 162: ストリーミングのゲートは prefill ゲートの内側だけ。
    /// 床 (min_tok) は 19 トークンの next turn prefill を巻き込まない。
    #[test]
    fn stream_gate_parses_values() {
        assert!(!stream_from_value(false, Some("1")), "pf off なら動かない");
        assert!(!stream_from_value(false, None));
        assert_eq!(stream_from_value(true, None), DEFAULT_STREAM_ON);
        assert_eq!(stream_from_value(true, Some("")), DEFAULT_STREAM_ON);
        assert!(stream_from_value(true, Some("1")));
        assert!(stream_from_value(true, Some("on")));
        assert!(!stream_from_value(true, Some("0")));
        assert!(!stream_from_value(true, Some("off")));
        assert!(!stream_from_value(true, Some("false")));
        assert!(stream_min_tok() > 19, "next turn prefill を巻き込む");
        assert!(stream_bytes() >= 64 << 20, "ステージングが小さすぎる");
        assert!(stream_group() >= 1);
        assert!(stream_pin() <= 1);
        // task 165: 上げ専用スレッドのゲート (ストリーミングの内側)。
        assert!(!stream_ut_from_value(false, Some("1")), "stream off なら動かない");
        assert_eq!(stream_ut_from_value(true, None), DEFAULT_STREAM_UT);
        assert_eq!(stream_ut_from_value(true, Some("")), DEFAULT_STREAM_UT);
        assert!(stream_ut_from_value(true, Some("1")));
        assert!(!stream_ut_from_value(true, Some("0")));
        assert!(!stream_ut_from_value(true, Some("off")));
        // task 320: 依頼の先読み数 (1..=2 に丸める。既定 1 = 従来)。
        assert_eq!(stream_lookahead_from_value(None), DEFAULT_STREAM_LOOKAHEAD);
        assert_eq!(stream_lookahead_from_value(Some("")), DEFAULT_STREAM_LOOKAHEAD);
        assert_eq!(stream_lookahead_from_value(Some("1")), 1);
        assert_eq!(stream_lookahead_from_value(Some("2")), 2);
        assert_eq!(stream_lookahead_from_value(Some("0")), 1, "0 は下限へ");
        assert_eq!(stream_lookahead_from_value(Some("9")), 2, "上限は 2 (3 枚)");
        assert_eq!(stream_lookahead_from_value(Some("x")), DEFAULT_STREAM_LOOKAHEAD);
        assert_eq!(stream_lookahead_from_value(Some(" 2 ")), 2);
        // task 320: 分離モードは明示的な真値だけ on。
        assert!(!up_decouple_from_value(None));
        assert!(!up_decouple_from_value(Some("0")));
        assert!(!up_decouple_from_value(Some("")));
        assert!(up_decouple_from_value(Some("1")));
        assert!(up_decouple_from_value(Some("yes")));
        // task 379: GDN 状態の書き戻しを最終チャンクだけにするゲート
        // (lab t379a / t379b で採ったので既定 on)。
        assert!(gdn_wb_last_from_value(None), "既定 on");
        assert!(gdn_wb_last_from_value(Some("")), "未設定と同じ");
        assert!(!gdn_wb_last_from_value(Some("0")), "明示的な 0 で切り戻せる");
        assert!(!gdn_wb_last_from_value(Some("off")));
        assert!(!gdn_wb_last_from_value(Some("no")));
        assert!(gdn_wb_last_from_value(Some("1")));
        assert!(gdn_wb_last_from_value(Some("on")));
        assert!(gdn_wb_last_from_value(Some("true")));
        assert!(gdn_wb_last_from_value(Some("yes")));
        assert!(gdn_wb_last_from_value(Some(" 1 ")), "前後の空白は無視する");
        assert!(DEFAULT_GDN_WB_LAST, "lab で採ったので既定 on");
        // task 324: H2D の完了を計算ストリームに待たせるゲート (lab t324b で採った)。
        assert_eq!(up_gpuwait_from_value(None), DEFAULT_UP_GPUWAIT);
        assert_eq!(up_gpuwait_from_value(Some("")), DEFAULT_UP_GPUWAIT);
        assert!(DEFAULT_UP_GPUWAIT, "採ったので既定 on");
        assert!(!up_gpuwait_from_value(Some("0")), "明示的な 0 で切り戻せる");
        assert!(!up_gpuwait_from_value(Some("off")));
        assert!(up_gpuwait_from_value(Some("1")));
        assert!(up_gpuwait_from_value(Some(" on ")), "前後の空白は無視する");
        assert!(up_gpuwait_from_value(Some("yes")));
        // task 324: 層の終端の同期を省くゲート (同じく既定 on、0 で切り戻す)。
        assert_eq!(stream_nosync_from_value(None), DEFAULT_STREAM_NOSYNC);
        assert_eq!(stream_nosync_from_value(Some("")), DEFAULT_STREAM_NOSYNC);
        assert!(DEFAULT_STREAM_NOSYNC);
        assert!(!stream_nosync_from_value(Some("0")));
        assert!(!stream_nosync_from_value(Some("false")));
        assert!(stream_nosync_from_value(Some("1")));
        assert!(stream_nosync_from_value(Some(" true ")));
        // グループ 1 個の本数は 32 (task 324 で 64 から)。切り戻しは env で。
        assert_eq!(DEFAULT_STREAM_GROUP, 32);
        // task 324: 先頭グループの本数 (0 = 絞らない。読めない値は 0)。
        assert_eq!(stream_first_group_from_value(None), 0);
        assert_eq!(stream_first_group_from_value(Some("")), 0);
        assert_eq!(stream_first_group_from_value(Some("0")), 0);
        assert_eq!(stream_first_group_from_value(Some("16")), 16);
        assert_eq!(stream_first_group_from_value(Some(" 8 ")), 8);
        assert_eq!(stream_first_group_from_value(Some("x")), 0);
        assert_eq!(stream_first_group_from_value(Some("999")), 256, "上限 256");
        // task 165: write-combined のバウンスは明示的な真値だけ on。
        assert!(!stream_wc_from_value(false, Some("1")), "stream off なら動かない");
        assert_eq!(stream_wc_from_value(true, None), DEFAULT_STREAM_WC);
        assert_eq!(stream_wc_from_value(true, Some("")), DEFAULT_STREAM_WC);
        assert!(stream_wc_from_value(true, Some("1")));
        assert!(!stream_wc_from_value(true, Some("0")));
        assert_eq!(
            stream_wc_from_value(true, Some(" ")),
            DEFAULT_STREAM_WC,
            "空白だけは既定"
        );
        assert!(stream_wc_from_value(true, Some(" on ")), "前後の空白は無視する");
        assert!(!stream_wc_from_value(true, Some("no")));
        // task 227: 転送元の選択 (既定は pin = バウンス) と、素の H2D の探針。
        assert_eq!(stream_src_from_value(None), DEFAULT_STREAM_SRC);
        assert_eq!(stream_src_from_value(Some("")), DEFAULT_STREAM_SRC);
        assert_eq!(stream_src_from_value(Some("pin")), 0);
        assert_eq!(stream_src_from_value(Some("page")), 1);
        assert_eq!(stream_src_from_value(Some("reg")), 2);
        assert_eq!(stream_src_from_value(Some(" reg ")), 2, "前後の空白は無視する");
        assert_eq!(stream_src_from_value(Some("bogus")), DEFAULT_STREAM_SRC);
        assert_eq!(DEFAULT_STREAM_SRC, 0, "既定は従来のバウンス");
        assert_eq!(DEFAULT_STREAM_CHUNK_KB, 0, "既定は従来の直列");
        // task 227: 探針は明示的な真値だけ on。
        assert!(!dma_probe_from_value(None));
        assert!(!dma_probe_from_value(Some("")));
        assert!(!dma_probe_from_value(Some("0")));
        assert!(!dma_probe_from_value(Some("off")));
        assert!(dma_probe_from_value(Some("1")));
        assert!(dma_probe_from_value(Some(" on ")));
        // task 265: 層優先 prefill は既定 on、明示的な偽値だけ off。
        assert!(lm_layer_from_value(None));
        assert!(lm_layer_from_value(Some("")));
        assert!(!lm_layer_from_value(Some("0")));
        assert!(!lm_layer_from_value(Some("off")));
        assert!(lm_layer_from_value(Some("1")));
        assert!(lm_layer_from_value(Some(" yes ")));
        assert_eq!(DEFAULT_PREFILL_CHUNK_STREAM, 1024, "lab t162c の最良");
        // task 197: チャンク上書きは「明示した正の数だけ」効く。
        assert_eq!(chunk_override_from_value(None), None);
        assert_eq!(chunk_override_from_value(Some("")), None, "空は上書きしない");
        assert_eq!(chunk_override_from_value(Some("   ")), None);
        assert_eq!(chunk_override_from_value(Some("0")), None, "0 は無効");
        assert_eq!(chunk_override_from_value(Some("off")), None);
        assert_eq!(chunk_override_from_value(Some("false")), None);
        assert_eq!(chunk_override_from_value(Some("abc")), None);
        assert_eq!(chunk_override_from_value(Some("1024")), Some(1024));
        assert_eq!(chunk_override_from_value(Some(" 1536 ")), Some(1536));
        assert_eq!(chunk_override_from_value(Some("999999")), Some(65536), "上限で切る");
        assert_eq!(chunk_override_from_value(Some("1")), Some(1));
        // task 197: 既定 1536 は ssm のデバイス連鎖の形の境界 (< 2048) の内側にある。
        assert_eq!(DEFAULT_PF_CHUNK_STREAM, 1536, "lab t197a の最良");
        #[cfg(feature = "cuda")]
        assert!(
            DEFAULT_PF_CHUNK_STREAM < crate::cuda::GDN_CHUNK_MIN_TOKENS,
            "既定チャンクが GDN 連鎖の境界 (2048) に触ると ssm がホスト経路へ落ちる"
        );
        // task 165 で決めた既定 (lab t165b/t165c の最良)。
        assert!(DEFAULT_STREAM_ON, "lab t165c で採用して既定 on");
        assert!(DEFAULT_STREAM_WC, "write-combined のバウンスが効いた");
        // task 324: 32 (gpuwait の既定化で、残る露出は層の入口の段差 = グループの
        // バイト数に比例するようになった。lab t324b で g64 2,605 → g32 2,532)。
        assert_eq!(stream_group(), 32, "グループ 32 が最良");
        // task 239: 分割は既定 1 (従来の 1 回写し + 1 回 DMA)。
        assert_eq!(
            stream_split_from_value(None),
            DEFAULT_STREAM_SPLIT,
            "未設定は既定 (1 = 従来)"
        );
        assert_eq!(stream_split_from_value(Some("")), 1);
        assert_eq!(stream_split_from_value(Some("0")), 1, "0 は既定へ");
        assert_eq!(stream_split_from_value(Some("x")), 1, "解析不能は既定へ");
        assert_eq!(stream_split_from_value(Some("4")), 4);
        assert_eq!(stream_split_from_value(Some("64")), 16, "上限 16");
        // task 481: 上げスレッドの分割 DMA は既定 8 MiB (lab t481b で採用)。
        assert_eq!(up_split_kb_from_value(None), 8192, "未設定は既定 (on)");
        assert_eq!(up_split_kb_from_value(Some("")), 8192);
        assert_eq!(up_split_kb_from_value(Some("0")), 0, "明示的な 0 は従来");
        assert_eq!(up_split_kb_from_value(Some("off")), 0);
        assert_eq!(up_split_kb_from_value(Some("false")), 0);
        assert_eq!(up_split_kb_from_value(Some("x")), 8192, "解析不能は既定へ");
        assert_eq!(up_split_kb_from_value(Some("16")), 64, "下限 64 KiB");
        assert_eq!(up_split_kb_from_value(Some("4096")), 4096);
        assert_eq!(up_split_kb_from_value(Some(" 8192 ")), 8192, "空白は無視");
        assert_eq!(up_split_kb_from_value(Some("200000")), 65536, "上限 64 MiB");
        // task 239: 均等割りのゲートと上限。
        assert!(
            !chunk_balance_from_value(None),
            "既定 off (従来の固定チャンク)"
        );
        assert!(!chunk_balance_from_value(Some("0")));
        assert!(chunk_balance_from_value(Some("1")));
        assert!(chunk_balance_from_value(Some(" on ")));
        #[cfg(feature = "cuda")]
        assert_eq!(
            CHUNK_BALANCE_CAP + 1,
            crate::cuda::GDN_CHUNK_MIN_TOKENS,
            "上限は GDN 連鎖の境界の手前 (2048 を踏むと ssm がホスト経路へ落ちる)"
        );
        // 分け合った 1 枚 (cuda 側は 3 枚) に、既定のグループ (64 本、
        // 平均 2.05 MB/本) が載ること。
        assert!(
            (stream_bytes() / 3) / stream_group() >= 2_500_000,
            "1 枚に既定のグループが載らない"
        );
        // task 300: pinned バウンスの余裕つき確保は**既定 on** (task 296 の
        // lab t296c で 3,826 cold -5.3%、14k と decode は無傷)。
        assert!(pin_grow(), "既定は余裕つき確保 (task 300)");
        assert!(pin_grow_from_value(None));
        assert!(pin_grow_from_value(Some("")));
        assert!(!pin_grow_from_value(Some("0")));
        assert!(!pin_grow_from_value(Some("off")));
        assert!(!pin_grow_from_value(Some("False")));
        assert!(pin_grow_from_value(Some("1")));
        assert!(pin_grow_from_value(Some(" on ")));
        assert!(pin_grow_from_value(Some("yes")));
        // 余裕は +25% (最低 16 MiB) を 8 MiB へ切り上げ、ステージング 1 枚で頭打ち。
        assert_eq!(pin_grow_target(0, 1 << 30), 0);
        assert_eq!(pin_grow_target(64 << 20, 1 << 30), 80 << 20);
        assert_eq!(pin_grow_target(8 << 20, 1 << 30), 24 << 20, "最低 16 MiB の余裕");
        assert_eq!(pin_grow_target(160 << 20, 170 << 20), 170 << 20, "上限で切る");
        assert_eq!(pin_grow_target(200 << 20, 170 << 20), 200 << 20, "上限が足りない");
        // 余裕の目的: 64 MiB を頼んだあと 72 MiB を頼んでも確保し直さない。
        let t = pin_grow_target(64 << 20, 1 << 30);
        assert!(t >= 72 << 20, "±数 MB の揺れを吸収しない: {t}");
    }

    /// ホストが読む名前が .cu のカーネル名と一致する (実機でしか分からない
    /// 名前の食い違いをソースで突き合わせる)。
    #[test]
    fn kernel_names_exist_in_cu_source() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
        let cu = std::fs::read_to_string(dir.join("kernels_exp_iq_pf.cu")).expect(".cu が読めない");
        // task 309: K 系は別ファイル (別モジュール)。
        let kcu = std::fs::read_to_string(dir.join("kernels_exp_k_pf.cu"))
            .expect("kernels_exp_k_pf.cu が読めない");
        for i in 0..SLOTS {
            let name = kernel_name(i).expect("slot");
            let src = if is_k_slot(i) { &kcu } else { &cu };
            let file = if is_k_slot(i) {
                "kernels_exp_k_pf.cu"
            } else {
                "kernels_exp_iq_pf.cu"
            };
            // 256 要素ブロックの型はマクロで生成するので、どちらの書き方でも受ける。
            assert!(
                src.contains(&format!("__global__ void {name}("))
                    || src.contains(&format!("PF_KERNEL_256({name},"))
                    || src.contains(&format!("KPF_KERNEL_256({name},")),
                "{name} が {file} に無い"
            );
        }
        assert!(
            cu.contains(&format!("__global__ void {SILU_KERNEL}(")),
            "{SILU_KERNEL} が kernels_exp_iq_pf.cu に無い"
        );
        assert!(
            cu.contains(&format!("__global__ void {ACCUM_KERNEL}(")),
            "{ACCUM_KERNEL} が kernels_exp_iq_pf.cu に無い"
        );
        // 起動形の定数が .cu と揃っていること (片方だけ変えると行が落ちる)。
        assert!(cu.contains("#define PF_MR 16"), "PF_MR が 16 でない");
        assert!(cu.contains("#define PF_OUTS 2"), "PF_OUTS が 2 でない");
        assert!(cu.contains("#define PF_WARPS 4"), "PF_WARPS が 4 でない");
        assert_eq!(ROWS_PER_LAUNCH, 16);
        assert!(kcu.contains("#define PF_MR 16"), "K 系の PF_MR が 16 でない");
        assert!(kcu.contains("#define PF_OUTS 2"), "K 系の PF_OUTS が 2 でない");
        assert!(kcu.contains("#define PF_WARPS 4"), "K 系の PF_WARPS が 4 でない");
        // 生成規則 (build_ptx.sh の exp_iq_pf) と cuda.rs が読む名前が同じこと。
        let sh = std::fs::read_to_string(dir.join("build_ptx.sh")).expect("build_ptx.sh");
        assert!(
            sh.contains("exp_iq_pf)") && sh.contains("kernels_exp_iq_pf.cu|fmad"),
            "build_ptx.sh に exp_iq_pf の規則が無い"
        );
        assert!(
            sh.contains("targets_all=(") && sh.contains(" exp_iq_pf"),
            "build_ptx.sh の targets_all に exp_iq_pf が無い"
        );
        // task 309: K 系も同じ規則で生成する。
        assert!(
            sh.contains("exp_k_pf)") && sh.contains("kernels_exp_k_pf.cu|fmad"),
            "build_ptx.sh に exp_k_pf の規則が無い"
        );
        assert!(
            sh.contains(" exp_k_pf)"),
            "build_ptx.sh の targets_all に exp_k_pf が無い"
        );
    }

    /// コミット済みの PTX が .cu と同じ引数の数を持つ (ABI の取り違えは実機で
    /// しか分からないので、PTX の `.param` 行を数えて固定する)。
    #[test]
    fn committed_ptx_has_expected_params() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
        let count = |ptx: &str, name: &str| -> Option<usize> {
            let head = format!(".visible .entry {name}(");
            let i = ptx.find(&head)?;
            let rest = &ptx[i + head.len()..];
            let end = rest.find(')').unwrap_or(rest.len());
            Some(rest[..end].matches(".param").count())
        };
        let Ok(ptx) = std::fs::read_to_string(dir.join("kernels_exp_iq_pf.ptx")) else {
            // PTX 未生成のツリーでは何も言えない (カーネル無し = CPU へ落ちるだけ)。
            return;
        };
        for i in 0..IQ_SLOTS {
            let name = kernel_name(i).expect("slot");
            assert_eq!(count(&ptx, name), Some(9), "{name} の引数の数が .cu と違う");
        }
        assert_eq!(count(&ptx, SILU_KERNEL), Some(4), "{SILU_KERNEL} の引数の数");
        // accum は task 151 でホスト側の足し込みに戻したので**現状未使用**。
        // PTX には残っていて、ABI (引数の数) だけを固定する。
        assert_eq!(count(&ptx, ACCUM_KERNEL), Some(7), "{ACCUM_KERNEL} の引数の数");
        // task 309: K 系の PTX (未生成なら省略)。
        let Ok(kptx) = std::fs::read_to_string(dir.join("kernels_exp_k_pf.ptx")) else {
            return;
        };
        for i in K_SLOT0..SLOTS {
            let name = kernel_name(i).expect("slot");
            assert_eq!(count(&kptx, name), Some(9), "{name} の引数の数が .cu と違う");
        }
    }

    /// task 151: 診断の併合と取り出し (`DENNO_EXPERT_GPU_CHECK=1` の prefill 版)。
    /// env を触らない部分だけ固定する。
    #[test]
    fn check_accumulates_and_takes() {
        let _ = take_check();
        note_check(PfCheck {
            layers: 1,
            rows: 8,
            argmax: 8,
            max_abs: 1.0e-6,
            max_rel: 2.0e-6,
        });
        note_check(PfCheck {
            layers: 1,
            rows: 4,
            argmax: 3,
            max_abs: 5.0e-6,
            max_rel: 1.0e-6,
        });
        let c = take_check().expect("溜まっている");
        assert_eq!(c.layers, 2);
        assert_eq!(c.rows, 12);
        assert_eq!(c.argmax, 11);
        assert_eq!(c.max_abs, 5.0e-6);
        assert_eq!(c.max_rel, 2.0e-6);
        assert!(take_check().is_none(), "取り出したら空になる");
    }

    /// task 522: 読み区間の形の台帳 (隙間の階級) と、プローブの窓・順序の純関数。
    #[test]
    fn task522_gap_bucket_and_probe_plan_truth_table() {
        // 隙間の階級: 0 / 64 KiB 以下 / 256 KiB 以下 / 1 MiB 以下 / それ以上。
        assert_eq!(gap_bucket(0), 0);
        assert_eq!(gap_bucket(1), 1);
        assert_eq!(gap_bucket(64 << 10), 1);
        assert_eq!(gap_bucket((64 << 10) + 1), 2);
        assert_eq!(gap_bucket(256 << 10), 2);
        assert_eq!(gap_bucket((256 << 10) + 1), 3);
        assert_eq!(gap_bucket(1 << 20), 3);
        assert_eq!(gap_bucket((1 << 20) + 1), 4);

        // ゲートの解釈: 未設定は off、`0` 系も off、`1` 系だけ on。
        assert!(!disk_probe_from_value(None));
        assert!(!disk_probe_from_value(Some("")));
        assert!(!disk_probe_from_value(Some("0")));
        assert!(!disk_probe_from_value(Some("off")));
        assert!(disk_probe_from_value(Some("1")));
        assert!(disk_probe_from_value(Some("YES")));

        // 区間の台帳のゲートは**既定 on** (計器なので)。`0` 系でだけ止まる。
        assert!(range_ledger_from_value(None));
        assert!(range_ledger_from_value(Some("")));
        assert!(!range_ledger_from_value(Some("0")));
        assert!(range_ledger_from_value(Some("1")));

        // 条件表は 2 モード x 4 ブロック長 x 3 本数の 24 条件で、重複が無い。
        let plan = disk_probe_plan();
        assert_eq!(plan.len(), 24);
        let mut uniq = std::collections::HashSet::new();
        for c in &plan {
            assert!(uniq.insert(c.label()), "重複: {}", c.label());
            assert!(c.blk.is_power_of_two() && c.blk >= 1 << 20);
        }
        // 1 本の条件は scatter しない (順序の効果を分けて見る)。
        assert!(plan.iter().filter(|c| c.threads == 1).all(|c| !c.scatter));

        // 窓は条件ごとに重ならない。
        let len = 32u64 << 30;
        let w = 512usize << 20;
        let mut spans = Vec::new();
        for i in 0..plan.len() {
            if let Some(b) = disk_probe_window(i, w, len) {
                spans.push((b, b + w as u64));
            }
        }
        assert_eq!(spans.len(), plan.len(), "32 GiB なら全条件が入る");
        for k in 1..spans.len() {
            assert!(spans[k].0 >= spans[k - 1].1, "窓が重なった: {:?}", &spans[k - 1..=k]);
        }
        // ファイルが小さいときは窓が取れない (読みに行かない)。
        assert!(disk_probe_window(3, w, 2u64 << 30).is_none());

        // scatter の順序は 0..n の置換 (n は 2 の冪)。
        let n = 64usize;
        let mut seen = std::collections::HashSet::new();
        for i in 0..n {
            seen.insert(scatter_perm(i, n));
        }
        assert_eq!(seen.len(), n, "scatter が置換になっていない");
        assert!(seen.iter().all(|&x| x < n));
    }

    /// task 522: 区間の併合は「pinned 側もファイル側も連続」のときだけ。
    #[test]
    fn task522_merge_adjacent_runs_truth_table() {
        // (dst, part, off, len, ptr)
        let mut v = vec![
            (0usize, 0u32, 1000u64, 900usize, 11usize), // 次と両側連続 -> 畳む
            (900, 0, 1900, 900, 22),                     // 次はファイル側が飛ぶ -> 畳まない
            (1800, 0, 5000, 900, 33),                    // 次は pinned 側が飛ぶ -> 畳まない
            (2800, 0, 5900, 900, 44),                    // 次はパートが違う -> 畳まない
            (3700, 1, 10, 900, 55),
        ];
        let n = merge_adjacent_runs(&mut v);
        assert_eq!(n, 1);
        assert_eq!(
            v,
            vec![
                (0, 0, 1000, 1800, 11),
                (1800, 0, 5000, 900, 33),
                (2800, 0, 5900, 900, 44),
                (3700, 1, 10, 900, 55),
            ]
        );
        // 連続 3 本は 1 本へ (長さの合計は不変)。
        let mut v = vec![
            (0usize, 0u32, 0u64, 100usize, 1usize),
            (100, 0, 100, 200, 2),
            (300, 0, 300, 50, 3),
        ];
        assert_eq!(merge_adjacent_runs(&mut v), 2);
        assert_eq!(v, vec![(0, 0, 0, 350, 1)]);
        // 0 本 / 1 本はそのまま。合計バイトは畳んでも変わらない。
        let mut one = vec![(0usize, 0u32, 0u64, 7usize, 0usize)];
        assert_eq!(merge_adjacent_runs(&mut one), 0);
        let mut none: Vec<(usize, u32, u64, usize, usize)> = Vec::new();
        assert_eq!(merge_adjacent_runs(&mut none), 0);

        // ゲート: 既定 off、`1` 系だけ on。
        assert!(!pread_merge_from_value(None));
        assert!(!pread_merge_from_value(Some("0")));
        assert!(pread_merge_from_value(Some("1")));
        assert!(pread_merge_from_value(Some("true")));
    }

    /// task 522: 置き場所の並べ方 (ファイル順) と、その不変条件。
    #[test]
    fn task522_pin_order_file_order_truth_table() {
        // expert 0: gate(part 0, off 3000) up(0, 1000) down(0, 5000)
        // expert 1: gate(0, 4000) up(0, 2000) down(1, 10)
        // expert 2: RAM tier (ファイル位置なし)
        let src = vec![
            Some([(0u32, 3000u64), (0, 1000), (0, 5000)]),
            Some([(0, 4000), (0, 2000), (1, 10)]),
            None,
        ];
        let ord = pin_order(&src);
        // 全 9 個が 1 回ずつ出る (置き忘れ・重複が無い)。
        assert_eq!(ord.len(), 9);
        let mut seen = std::collections::HashSet::new();
        for &(i, m) in &ord {
            assert!(i < 3 && m < 3);
            assert!(seen.insert((i, m)), "重複 {:?}", (i, m));
        }
        // ファイル位置を持つものが (part, off) 昇順で先頭。
        let with_src: Vec<(u32, u64)> = ord
            .iter()
            .filter_map(|&(i, m)| src[i].map(|s| s[m]))
            .collect();
        let mut sorted = with_src.clone();
        sorted.sort_unstable();
        assert_eq!(with_src, sorted, "ファイル順になっていない: {with_src:?}");
        // ファイル位置を持たないものは後ろ 3 個 (元の順)。
        assert_eq!(&ord[6..], &[(2, 0), (2, 1), (2, 2)]);
        // ゲート: 既定 off、`1` 系だけ on。
        assert!(!pin_file_order_from_value(None));
        assert!(!pin_file_order_from_value(Some("0")));
        assert!(pin_file_order_from_value(Some("1")));
        assert!(pin_file_order_from_value(Some("on")));
    }

    /// task 522: 区間の台帳は「同じパートの中で隣り合う区間の隙間」だけを数える。
    #[test]
    fn task522_range_ledger_counts_gaps() {
        // 台帳はプロセス全体の静的カウンタなので、このテスト専用に戻してから使う。
        range_stats_reset();
        // パート 0: [1000, 2000) と [2000, 3000) = 隙間 0、[4000, 5000) = 隙間 1000。
        // パート 1: [10, 20) は別パートなので、パート 0 との間に隙間を数えない。
        let v = [(0u32, 1000u64, 1000usize), (0, 2000, 1000), (0, 4000, 1000), (1, 10, 10)];
        note_read_ranges(&v);
        let s = range_stats();
        assert!(s.contains("rn=4"), "{s}");
        assert!(s.contains("rMB=0.0"), "{s}");
        assert!(s.contains("gap0=1"), "隣接 1 つ: {s}");
        assert!(s.contains("gap64k=1"), "1000 B の隙間: {s}");
        assert!(s.contains("gapgt=0"), "{s}");
        // 覆う範囲 = (5000-1000) + (20-10) = 4010 B。
        assert!(s.contains("rspan_MB=0.0"), "{s}");
        range_stats_reset();
    }

    /// task 530: O_DIRECT の窓 (bounce 無し) の真理値表。
    #[test]
    fn task530_odirect_window_truth_table() {
        let a = ODIRECT_ALIGN;
        // 両側そろって整列: 区間全体が対象。
        assert_eq!(odirect_window(0x1000, 0x2000, 3 * a, a), Some((0, 3 * a)));
        // 位相が同じで 0 でない → 内側を切り出す。
        assert_eq!(
            odirect_window(0x1000 + 100, 0x2000 + 100, 3 * a, a),
            Some((a - 100, 2 * a))
        );
        // 整列の位相が違う (同時にそろえられない) → 1 バイトも対象にならない。
        assert_eq!(odirect_window(0x1000 + 100, 0x2000 + 200, 3 * a, a), None);
        // 端数だけ (整列した本体が取れない) → None。
        assert_eq!(odirect_window(0x1000 + 1, 0x2000 + 1, a - 1, a), None);
        // 0 長 / 整列が 2 の冪でない / 0。
        assert_eq!(odirect_window(0x1000, 0x2000, 0, a), None);
        assert_eq!(odirect_window(0x1000, 0x2000, 3 * a, 3000), None);
        assert_eq!(odirect_window(0x1000, 0x2000, 3 * a, 0), None);
        // 実区間 (0.93 MB) でも、位相が合えば内側が取れる。
        let len = 930_000usize;
        let w = odirect_window(0x7f00_0000_0000, 0x7f00_0000_0000, len, a);
        let (d, n) = w.expect("整列が同じなら取れる");
        assert_eq!(d, 0);
        assert_eq!(n, len / a * a);
    }

    /// task 546: バウンスの形は 4096 に整列し、元の区間を必ず含む。
    #[test]
    fn task546_od_bounce_shape_covers_and_aligns() {
        assert_eq!(ODB_ENV, "DENNO_PF_PREAD_ODIRECT_BOUNCE");
        assert!(DEFAULT_ODB, "task 546 の lab (t546b) で採った = 既定 on");
        for &(off, len) in &[
            (0u64, 1usize),
            (0, 4096),
            (1, 4095),
            (12345, 950_000),
            (0x7f00_0000_1234, 1_048_576),
            (4095, 4097),
        ] {
            let (start, total, delta) = od_bounce_shape(off, len, ODIRECT_ALIGN).expect("取れる");
            assert_eq!(start % ODIRECT_ALIGN as u64, 0, "start が整列");
            assert_eq!(total % ODIRECT_ALIGN, 0, "total が整列");
            assert!(total >= delta + len, "バウンスが区間を含む");
            assert_eq!(start, off - delta as u64);
            assert!(delta < ODIRECT_ALIGN);
            assert!(start + total as u64 >= off + len as u64);
        }
        assert_eq!(od_bounce_shape(0, 0, ODIRECT_ALIGN), None);
        assert_eq!(od_bounce_shape(0, 16, 3), None, "2 の冪でない");
    }

    /// task 546: ゲートの解釈 (明示的な真値だけ on) と台帳の書式。
    #[test]
    fn task546_odb_gate_truth_table() {
        assert!(odb_from_value(None), "既定 on (task 546 の lab で採った)");
        assert!(odb_from_value(Some("")), "空は既定 (on)");
        assert!(!odb_from_value(Some("0")));
        assert!(!odb_from_value(Some("off")));
        assert!(odb_from_value(Some("1")));
        assert!(odb_from_value(Some("on")));
        assert!(odb_from_value(Some(" TRUE ")));
        odb_stats_reset();
        assert!(odb_stats().is_empty(), "発火が無ければ行ごと出ない");
        note_odb(1 << 20, 2 << 20, 0, 5_000_000);
        let s = odb_stats();
        assert!(s.contains("odb_MB=1.0"), "{s}");
        assert!(s.contains("odb_skip_MB=2.1"), "{s}");
        assert!(s.contains("odb_n=1"), "{s}");
        odb_stats_reset();
        assert!(odb_stats().is_empty());
    }

    /// task 530: ミスを先に並べる順序は安定で、全体を 1 回ずつ含む。
    #[test]
    fn task530_nc_first_order_is_a_stable_partition() {
        let flags = [true, false, true, false, false];
        assert_eq!(nc_first_order(&flags), vec![1, 3, 4, 0, 2]);
        assert_eq!(nc_first_order(&[]), Vec::<usize>::new());
        assert_eq!(nc_first_order(&[true, true]), vec![0, 1]);
        assert_eq!(nc_first_order(&[false, false]), vec![0, 1]);
    }

    /// task 530: ゲートの解釈 (未設定の既定) と、計器の書式。
    #[test]
    fn task530_gates_and_staging_stats() {
        // 新しいゲートは既定 off。
        assert!(!nc_first_from_value(None));
        assert!(!nc_first_from_value(Some("")));
        assert!(!nc_first_from_value(Some("0")));
        assert!(nc_first_from_value(Some("1")));
        assert!(nc_first_from_value(Some("ON")));
        assert!(!odirect_from_value(None));
        assert!(!odirect_from_value(Some("off")));
        assert!(odirect_from_value(Some("yes")));
        assert_eq!(NC_FIRST_ENV, "DENNO_PF_PREAD_NC_FIRST");
        assert_eq!(ODIRECT_ENV, "DENNO_PF_PREAD_ODIRECT");
        // 計器 (mincore) は既定 on、`0` 系でだけ止まる。
        assert!(!nc_from_value(None), "計器は採否の判断後に既定 off");
        assert!(!nc_from_value(Some("")));
        assert!(nc_from_value(Some("1")));
        assert!(!nc_from_value(Some("0")));
        assert!(!nc_from_value(Some("false")));

        // 台帳の書式と、戻すと 0 になること。
        staging_stats_reset();
        note_range_residency(10, 4, 4 << 20, 1, 2_000_000);
        note_staging_group(4 << 20, 1_000_000_000);
        note_staging_group(0, 500_000_000);
        note_odirect(8 << 20, 2, 4 << 20, 1);
        note_nc_order(7);
        let s = staging_stats();
        assert!(s.contains("nc_judged=10"), "{s}");
        assert!(s.contains("nc_miss=4"), "{s}");
        assert!(s.contains("nc_miss_MB=4.2"), "{s}");
        assert!(s.contains("nc_unknown=1"), "{s}");
        assert!(s.contains("grp=2"), "{s}");
        assert!(s.contains("grp_miss=1"), "{s}");
        assert!(s.contains("grp_miss_s=1.00"), "{s}");
        assert!(s.contains("grp_hit_s=0.50"), "{s}");
        assert!(s.contains("od_win_MB=8.4"), "{s}");
        assert!(s.contains("od_win_calls=2"), "{s}");
        assert!(s.contains("od_ok_MB=4.2"), "{s}");
        assert!(s.contains("od_fail=1"), "{s}");
        assert!(s.contains("nc_ord_grps=1"), "{s}");
        assert!(s.contains("nc_ord_moved=7"), "{s}");
        staging_stats_reset();
        assert!(staging_stats().is_empty(), "戻したら空");
    }

    /// task 538: 広い塊と pread の塊は組で既定を決める (明示値が優先)。
    #[test]
    fn task538_pread_kb_default_follows_wide() {
        assert_eq!(pread_kb_default(true), 1024, "広い塊のときは 1 MiB");
        assert_eq!(pread_kb_default(false), DEFAULT_PREAD_KB, "従来は 384");
        assert_eq!(DEFAULT_PREAD_KB, 384);
        // 明示値は広い塊の有無に関係なくそのまま効く。
        assert_eq!(pread_kb_from_value(Some("384")), 384);
        assert_eq!(pread_kb_from_value(Some("1024")), 1024);
    }

    /// task 538: 広い塊のゲート (`DENNO_PF_SPLIT_WIDE_KB`) と、グループごとの
    /// 塊の選び方 (`src` を持つグループだけ広げる)。
    ///
    /// task 637: 既定を 32 MiB -> 16 MiB にした (上げスレッドが 2 -> 3 本になり、
    /// 32 MiB x 3 = 96 MiB が L3 と同じ大きさになったため。lab t637c)。
    #[test]
    fn task538_split_wide_gate_truth_table() {
        assert_eq!(SPLIT_WIDE_KB_ENV, "DENNO_PF_SPLIT_WIDE_KB");
        assert_eq!(DEFAULT_SPLIT_WIDE_KB, 16384, "task 637 で 16 MiB にした");
        assert_eq!(split_wide_kb_from_value(None), 16384, "既定 on");
        assert_eq!(split_wide_kb_from_value(Some("")), 16384);
        assert_eq!(split_wide_kb_from_value(Some("0")), 0, "0 で従来へ戻る");
        assert_eq!(split_wide_kb_from_value(Some("off")), 0);
        assert_eq!(
            split_wide_kb_from_value(Some("x")),
            16384,
            "解析不能は既定 (on)"
        );
        assert_eq!(split_wide_kb_from_value(Some("32768")), 32768);
        assert_eq!(split_wide_kb_from_value(Some(" 65536 ")), 65536);
        assert_eq!(split_wide_kb_from_value(Some("1")), 64, "下限 64 KiB");
        assert_eq!(split_wide_kb_from_value(Some("999999")), 262144, "上限");
        // グループごとの選択: src を持つ (ファイルから読む) グループだけ広げる。
        assert_eq!(split_chunk_for(8192, 0, true), 8192, "ゲート off は従来");
        assert_eq!(split_chunk_for(8192, 0, false), 8192);
        assert_eq!(split_chunk_for(8192, 32768, true), 32768);
        assert_eq!(
            split_chunk_for(8192, 32768, false),
            8192,
            "page cache / RAM のグループは L3 の利得を残す"
        );
        assert_eq!(
            split_chunk_for(32768, 8192, true),
            32768,
            "広い塊が細かいときは base"
        );
        assert_eq!(split_chunk_for(0, 32768, true), 0, "分割 off は off のまま");
    }

    /// task 538: ディスク読みの同時本数の台帳 (最大値と本数とバイト、戻すと空)。
    #[test]
    fn task538_rd_inflight_ledger() {
        rd_stats_reset();
        assert!(rd_stats().is_empty(), "戻したら空");
        note_rd_enter(1000);
        note_rd_enter(2000);
        assert!(rd_stats().contains("rd_max=2"), "{}", rd_stats());
        note_rd_leave();
        // 減らしても最大は戻らない (同時本数のピークを残す)。
        assert!(rd_stats().contains("rd_max=2"), "{}", rd_stats());
        note_rd_enter(3000);
        note_rd_leave();
        note_rd_leave();
        let s = rd_stats();
        assert!(s.contains("rd_n=3"), "{s}");
        assert!(s.contains("rd_MB=0.0"), "{s}");
        assert!(s.contains("rd_max=2"), "ピークは 2 のまま: {s}");
        rd_stats_reset();
        assert!(rd_stats().is_empty(), "また戻せる");
    }

    /// task 530: `mincore(2)` は「触った直後の自分のメモリ」を常駐と答える。
    #[test]
    fn task530_range_resident_sees_touched_memory() {
        let mut v = vec![7u8; 64 << 10];
        for b in v.iter_mut() {
            *b = b.wrapping_add(1);
        }
        // SAFETY: 確保した Vec の先頭と長さ。
        let r = unsafe { range_resident(v.as_ptr() as usize, v.len()) };
        assert_eq!(r, Some(true), "触ったページが常駐と出ない: {r:?}");
        // 0 長は常駐扱い (問い合わせない)。
        let r0 = unsafe { range_resident(v.as_ptr() as usize, 0) };
        assert_eq!(r0, Some(true));
    }

    /// task 510: 常駐で回せたぶんと層の選択全体を別々に積む
    /// (どちらも `stats_reset` で 0 に戻る)。
    #[test]
    fn stream_residency_counts_resident_and_all_separately() {
        stats_reset();
        assert_eq!(stream_residency(), (0, 0, 0, 0), "戻した直後は 0");
        note_stream_residency(2, 100, 5, 250);
        note_stream_residency(0, 0, 3, 150);
        assert_eq!(stream_residency(), (2, 100, 8, 400));
        stats_reset();
        assert_eq!(stream_residency(), (0, 0, 0, 0), "リクエスト終端で戻る");
    }

    /// task 1607: `DENNO_PF_ONEPASS` の真理値表 (既定 off・明示的な真値だけ on)。
    #[test]
    fn onepass_gate_is_strictly_opt_in() {
        assert!(!onepass_from_value(None), "既定 off");
        assert!(!onepass_from_value(Some("")));
        assert!(!onepass_from_value(Some("0")));
        assert!(!onepass_from_value(Some("off")));
        assert!(!onepass_from_value(Some(" false ")));
        assert!(!onepass_from_value(Some("x")));
        assert!(onepass_from_value(Some("1")));
        assert!(onepass_from_value(Some("on")));
        assert!(onepass_from_value(Some("TRUE")));
        assert!(onepass_from_value(Some(" yes ")));
    }

    /// task 3612: `DENNO_PF_STAGE_WAIT` / `DENNO_PF_STAGE_WAIT_MS` の解釈。
    /// 既定は on (lab t3612a: 強制フォールバックの 3,826 が 24.9 → 8.8 s、
    /// 14k が 57.0 → 10.7 s、md5 は base と同一)。偽値は 0/off/false/no だけ。
    #[test]
    fn stage_wait_gate_truth_table() {
        assert!(DEFAULT_STAGE_WAIT, "lab t3612a で採った既定 on が戻っている");
        assert_eq!(STAGE_WAIT_ENV, "DENNO_PF_STAGE_WAIT");
        assert_eq!(STAGE_WAIT_MS_ENV, "DENNO_PF_STAGE_WAIT_MS");
        assert_eq!(stage_wait_from_value(None), DEFAULT_STAGE_WAIT);
        assert_eq!(stage_wait_from_value(Some("")), DEFAULT_STAGE_WAIT);
        for v in ["0", "off", "false", "no", " OFF ", "False"] {
            assert!(!stage_wait_from_value(Some(v)), "{v} が on になった");
        }
        for v in ["1", "on", "true", "yes", "x"] {
            assert!(stage_wait_from_value(Some(v)), "{v} が off になった");
        }
        assert_eq!(stage_wait_ms_from_value(None), DEFAULT_STAGE_WAIT_MS);
        assert_eq!(stage_wait_ms_from_value(Some("")), DEFAULT_STAGE_WAIT_MS);
        assert_eq!(stage_wait_ms_from_value(Some(" 250 ")), 250);
        assert_eq!(stage_wait_ms_from_value(Some("0")), 0);
        assert_eq!(stage_wait_ms_from_value(Some("999999")), 10_000, "上限");
        assert_eq!(
            stage_wait_ms_from_value(Some("abc")),
            DEFAULT_STAGE_WAIT_MS,
            "解析不能は既定"
        );
    }

    /// task 3941: `DENNO_PF_UP_RING` の解釈。既定は 3 (lab t3941a / t3941b で
    /// 採った)、2..=4 に丸める。`0` / `off` は 2 枚 = task 481 の形へ切り戻す。
    #[test]
    fn task3941_up_ring_gate_truth_table() {
        assert_eq!(UP_RING_ENV, "DENNO_PF_UP_RING");
        assert_eq!(DEFAULT_UP_RING, 3, "既定は 3 枚 (lab で採った)");
        assert_eq!(MAX_UP_RING, 4, "上限は 4 枚");
        assert_eq!(up_ring_from_value(None), 3);
        assert_eq!(up_ring_from_value(Some("")), 3);
        assert_eq!(up_ring_from_value(Some("   ")), 3);
        assert_eq!(up_ring_from_value(Some("0")), 2, "0 は切り戻し (2 枚)");
        assert_eq!(up_ring_from_value(Some("off")), 2, "off も切り戻し");
        assert_eq!(up_ring_from_value(Some("no")), 2);
        assert_eq!(up_ring_from_value(Some("1")), 3, "1 は真偽の on = 既定");
        assert_eq!(up_ring_from_value(Some("on")), 3);
        assert_eq!(up_ring_from_value(Some("true")), 3);
        assert_eq!(up_ring_from_value(Some("2")), 2, "2 は明示の切り戻し");
        assert_eq!(up_ring_from_value(Some(" 3 ")), 3);
        assert_eq!(up_ring_from_value(Some("4")), 4);
        assert_eq!(up_ring_from_value(Some("99")), 4, "上限で切る");
        assert_eq!(up_ring_from_value(Some("x")), 3, "解析不能は既定");
        // 深さが 2 より大きいか (= ゲート on)。
        assert!(up_ring_on_from_value(None), "未設定は既定 on");
        assert!(up_ring_on_from_value(Some("")));
        assert!(!up_ring_on_from_value(Some("0")), "0 で切り戻せる");
        assert!(!up_ring_on_from_value(Some("2")));
        assert!(!up_ring_on_from_value(Some("off")));
        assert!(up_ring_on_from_value(Some("3")));
        assert!(up_ring_on_from_value(Some("4")));
        assert!(up_ring_on_from_value(Some("on")));
    }

    /// task 3941: バウンスの添字は依頼をまたいで 0,1,..,depth-1,0,.. と巡る
    /// (隣り合う 2 個が同じにならない = 上書き中のバウンスを読まない)。
    #[test]
    fn task3941_ring_index_walks_in_order() {
        assert_eq!(ring_index(0, 0), 0, "深さ 0 でも 0 割りしない");
        for depth in [2usize, 3, 4] {
            let seq: Vec<usize> = (0..(depth * 3)).map(|i| ring_index(i, depth)).collect();
            for (i, &b) in seq.iter().enumerate() {
                assert_eq!(b, i % depth, "depth={depth} i={i}");
                if i > 0 {
                    assert_ne!(seq[i - 1], b, "隣り合うバウンスが同じ (depth={depth})");
                }
            }
            // 1 周で全部のバウンスを 1 回ずつ使う。
            let mut seen = seq[..depth].to_vec();
            seen.sort_unstable();
            assert_eq!(seen, (0..depth).collect::<Vec<_>>(), "depth={depth}");
        }
    }

    /// task 3941: 輪のバイト数は 64 MiB で頭打ち。既定 (深さ 2 / 16 MiB) は
    /// 32 MiB で、task 637 が確かめた 48-64 MiB の範囲に収まる。
    #[test]
    fn task3941_ring_bytes_bounded() {
        let wide = 16 << 20;
        assert_eq!(ring_chunk(2, wide), wide, "切り戻しの塊は変えない");
        assert_eq!(up_ring_bytes(2, wide), 32 << 20);
        // 既定 (3 枚) は 48 MiB で、task 637 の 48-64 MiB の下端。
        assert_eq!(ring_chunk(DEFAULT_UP_RING, wide), wide);
        assert_eq!(up_ring_bytes(DEFAULT_UP_RING, wide), 48 << 20);
        for depth in 2..=MAX_UP_RING {
            let c = ring_chunk(depth, wide);
            let b = up_ring_bytes(depth, c);
            assert!(
                b <= UP_RING_BUDGET,
                "depth={depth} の輪が予算 {} MiB を超えた: {} MiB",
                UP_RING_BUDGET >> 20,
                b >> 20
            );
            assert!(b >= (16 << 20), "depth={depth} で 1 枚が小さすぎる");
        }
        // 上限を超える塊は縮める (64 MiB / 4 枚 = 16 MiB)。
        assert_eq!(ring_chunk(4, 64 << 20), 16 << 20);
        assert_eq!(ring_chunk(3, 64 << 20), (64 << 20) / 3, "64 MiB / 3 の切り捨て");
        // 予算は task 637 の実測範囲の上端。
        assert_eq!(UP_RING_BUDGET, 64 << 20);
    }
}


/// task 4106 / task 4221: tc8q2 のゲートは既定 on (lab t4221a/b で採択)。
/// `2` だけが「gu の 3 ブロック版」を意味する特別値で、それ以外は通常の
/// 真偽値として読む。
#[cfg(test)]
mod tc8q2_tests {
    use super::*;

    #[test]
    fn task4106_tc8q2_gate_truth_table() {
        assert!(DEFAULT_TC8Q2_ON, "lab t4221a/b で採った既定 on が戻っている");
        assert!(tc8q2_from_value(None), "未設定は既定 (on)");
        assert!(tc8q2_from_value(Some("")), "空も既定 (on)");
        for v in ["0", "off", "false", "no", " OFF "] {
            assert!(!tc8q2_from_value(Some(v)), "{v} が off でない");
        }
        for v in ["1", "on", "true", "yes", " ON "] {
            assert!(tc8q2_from_value(Some(v)), "{v} が on でない");
        }
        // 2 = gu の register 上限 3 ブロック版。真として扱い、
        // 未知の数値 (3 など) は既定 (on) へ落ちる。
        assert!(tc8q2_from_value(Some("2")));
        assert!(tc8q2_from_value(Some(" 2 ")));
        assert!(tc8q2_from_value(Some("3")));
    }

    /// ゲートの env 名は 1 本だけ (PTX の差し替えは cuda 側の別名)。
    #[test]
    fn task4106_tc8q2_env_names() {
        assert_eq!(TC8Q2_ENV, "DENNO_PF_TC8Q2");
    }
}

/// task 4261: tc8q v3 (cp.async で重みを先読みする gu) のゲート。
#[cfg(test)]
mod tc8q3_tests {
    use super::*;

    #[test]
    fn task4261_tc8q3_gate_truth_table() {
        assert!(
            DEFAULT_TC8Q3_ON,
            "task 4292 で既定 on (lab で採択済み)"
        );
        assert!(tc8q3_from_value(None), "未設定は既定 (on)");
        assert!(tc8q3_from_value(Some("")), "空も既定 (on)");
        for v in ["0", "off", "false", "no", " OFF "] {
            assert!(!tc8q3_from_value(Some(v)), "{v} が off でない");
        }
        for v in ["1", "on", "true", "yes", " ON "] {
            assert!(tc8q3_from_value(Some(v)), "{v} が on でない");
        }
    }

    /// task 4416: `DENNO_PF_EXP_BM256` の真理値表 (既定 off)。
    #[test]
    fn task4416_bm256_gate_truth_table() {
        use super::{pf_exp_bm256_from_value, DEFAULT_PF_EXP_BM256, PF_EXP_BM256_ENV};
        assert_eq!(PF_EXP_BM256_ENV, "DENNO_PF_EXP_BM256");
        assert!(!DEFAULT_PF_EXP_BM256, "既定は off");
        assert!(!pf_exp_bm256_from_value(None), "未設定は off");
        assert!(!pf_exp_bm256_from_value(Some("")), "空も off");
        for v in ["0", "off", "false", "no", " OFF "] {
            assert!(!pf_exp_bm256_from_value(Some(v)), "{v} が off でない");
        }
        for v in ["1", "on", "true", "yes", " TRUE "] {
            assert!(pf_exp_bm256_from_value(Some(v)), "{v} が on でない");
        }
    }

    /// task 4906: `DENNO_PF_HOST_PREP_OPT` は既定 on (lab t4906b)。
    /// テストの上書き (`set_host_prep_opt_for_test`) も効く。
    #[test]
    fn task4906_host_prep_opt_gate_truth_table() {
        use super::{
            host_prep_opt, set_host_prep_opt_for_test, HOST_PREP_OPT_ENV,
        };
        assert_eq!(HOST_PREP_OPT_ENV, "DENNO_PF_HOST_PREP_OPT");
        assert!(
            denno_telemetry::env_parse::bool_or(None, true),
            "既定 on の読みが崩れている"
        );
        assert_eq!(
            crate::env_gates::KNOWN_ENV_DEFAULTS
                .iter()
                .find(|(k, _)| *k == HOST_PREP_OPT_ENV)
                .map(|(_, v)| *v),
            Some("on"),
            "既定台帳が on でない"
        );
        set_host_prep_opt_for_test(Some(true));
        assert!(host_prep_opt());
        set_host_prep_opt_for_test(Some(false));
        assert!(!host_prep_opt());
        set_host_prep_opt_for_test(None);
    }

    /// task 4661: `DENNO_PF_EXP_GU_OPT` の真理値表 (既定 off)。
    #[test]
    fn task4661_gu_opt_gate_truth_table() {
        use super::{pf_exp_gu_opt_from_value, DEFAULT_PF_EXP_GU_OPT, PF_EXP_GU_OPT_ENV};
        assert_eq!(PF_EXP_GU_OPT_ENV, "DENNO_PF_EXP_GU_OPT");
        assert!(DEFAULT_PF_EXP_GU_OPT, "lab t4661a で採った既定 on が戻っている");
        assert!(pf_exp_gu_opt_from_value(None), "未設定は既定 (on)");
        assert!(pf_exp_gu_opt_from_value(Some("")), "空も既定 (on)");
        for v in ["0", "off", "false", "no", " OFF "] {
            assert!(!pf_exp_gu_opt_from_value(Some(v)), "{v} が off でない");
        }
        for v in ["1", "on", "true", "yes", " TRUE "] {
            assert!(pf_exp_gu_opt_from_value(Some(v)), "{v} が on でない");
        }
    }

    #[test]
    fn task4261_tc8q3_env_names() {
        assert_eq!(TC8Q3_ENV, "DENNO_PF_TC8Q_V3");
    }
}

/// task 4446: `DENNO_PF_EXP_COPYMT` / `_THREADS` と、ブロック割りの純関数。
#[cfg(test)]
mod copymt_tests {
    use super::*;

    #[test]
    fn task4446_copymt_gate_truth_table() {
        assert_eq!(EXP_COPYMT_ENV, "DENNO_PF_EXP_COPYMT");
        assert!(!DEFAULT_EXP_COPYMT, "既定は off");
        assert!(!exp_copymt_from_value(None), "未設定は off");
        assert!(!exp_copymt_from_value(Some("")), "空も off");
        for v in ["0", "off", "false", "no", " OFF "] {
            assert!(!exp_copymt_from_value(Some(v)), "{v} が off でない");
        }
        for v in ["1", "on", "true", "yes", " TRUE "] {
            assert!(exp_copymt_from_value(Some(v)), "{v} が on でない");
        }
    }

    #[test]
    fn task4446_copymt_threads_rounds() {
        assert_eq!(EXP_COPYMT_THREADS_ENV, "DENNO_PF_EXP_COPYMT_THREADS");
        assert_eq!(exp_copymt_threads_from_value(None), 0, "未設定は共有プール");
        assert_eq!(exp_copymt_threads_from_value(Some("")), 0);
        assert_eq!(exp_copymt_threads_from_value(Some("0")), 0, "0 = 共有プール");
        assert_eq!(exp_copymt_threads_from_value(Some("4")), 4);
        assert_eq!(exp_copymt_threads_from_value(Some(" 8 ")), 8);
        assert_eq!(exp_copymt_threads_from_value(Some("999")), 32, "上限 32");
        assert_eq!(exp_copymt_threads_from_value(Some("x")), 0, "解析不能は既定");
    }

    /// task 5096: OPT2 の解釈と、輪の予算をワーカー数で割る契約。
    #[test]
    fn task5096_exp_copy_opt2_and_ring_budget() {
        assert_eq!(EXP_COPY_OPT2_ENV, "DENNO_PF_EXP_COPY_OPT2");
        assert!(!DEFAULT_EXP_COPY_OPT2, "既定は off");
        assert!(!exp_copy_opt2_from_value(None));
        assert!(!exp_copy_opt2_from_value(Some("")));
        assert!(!exp_copy_opt2_from_value(Some("x")), "明示の真値だけ on");
        assert!(exp_copy_opt2_from_value(Some("1")));
        assert!(exp_copy_opt2_from_value(Some("on")));
        // 予算はワーカー数で割る (合計が UP_RING_BUDGET を超えない)。
        assert_eq!(up_ring_budget_for(1), UP_RING_BUDGET);
        assert_eq!(up_ring_budget_for(2), UP_RING_BUDGET / 2);
        assert_eq!(up_ring_budget_for(3), UP_RING_BUDGET / 3);
        assert_eq!(up_ring_budget_for(0), UP_RING_BUDGET, "0 本でも割らない");
        // 1 本なら従来の ring_chunk と同じ (既定の経路は不変)。
        assert_eq!(ring_chunk_in(3, 16 << 20, UP_RING_BUDGET), ring_chunk(3, 16 << 20));
        // 3 本なら 1 枚は 64/3/3 MiB に縮む (16 MiB のままにはならない)。
        let b3 = up_ring_budget_for(3);
        assert_eq!(ring_chunk_in(3, 16 << 20, b3), b3 / 3);
        assert!(ring_chunk_in(3, 16 << 20, b3) < (16 << 20));
        // 発火の計器は積める (リクエスト境界で stats_reset が 0 に戻す)。
        let before = up_multiw_calls();
        note_up_multiw();
        note_up_multiw();
        assert_eq!(up_multiw_calls(), before + 2);
    }

    /// ブロック割りは隙間も重なりも無く、合計が元の長さに戻ること。
    #[test]
    fn task4446_copymt_blocks_cover_exactly() {
        for len in [0usize, 1, EXP_COPYMT_BLK - 1, EXP_COPYMT_BLK, EXP_COPYMT_BLK + 1, 5_000_003] {
            let v = exp_copymt_blocks(len);
            let total: usize = v.iter().map(|&(_, n)| n).sum();
            assert_eq!(total, len, "len={len}");
            let mut at = 0usize;
            for &(off, n) in &v {
                assert_eq!(off, at, "開始がずれた (len={len})");
                assert!(n > 0 && n <= EXP_COPYMT_BLK);
                at += n;
            }
        }
        assert!(exp_copymt_blocks(0).is_empty());
        assert_eq!(exp_copymt_blocks(EXP_COPYMT_BLK + 1).len(), 2);
    }
}
