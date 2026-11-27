//! task 2197: MTP (nextn) drafter の CPU 状態管理の契約テスト。
//!
//! 対象は `denno_engine::model::mtp` の公開 API だけ
//! (`MtpModel::open_with_config` / `MtpModel::draft` / `MtpDraft` /
//! `MtpKvCache` / `KvPolicy` / `path_from_env` / env 名の定数)。
//! 実ファイル (約 5.2 GB) は使わず、31 テンソルと同じ構成の小さな
//! safetensors を一時ディレクトリに書く。CPU-only・決定的・高速。
//!
//! 固定する不変条件:
//!
//! 1. 貪欲検証の等価性: k トークン先読みした draft 列は、同じ状態から
//!    1 ステップずつ回した参照 decode のトークン列と一致する。先頭 j 個を
//!    受理して KV を j へ巻き戻したあとの継続も、参照の j 以降とビット一致
//!    する (受理数 0 / 部分 / 全部のすべてで)。
//! 2. 巻き戻しの厳密さ: `resync(j)` の直後は
//!    `pos_end == len == j`、`k.len() == v.len() == j * stride`、`evicted == 0`。
//!    受理済み prefix の k/v はビット不変。
//! 3. 隠れ状態の捕捉: 各ステップの `hidden_next` / `hidden_head` は後続の
//!    draft や巻き戻しで書き換わらない。参照 decode の同じ位置の値とビット一致。
//! 4. 却下時の状態復元: lm_head が失敗したステップは KV を 1 行も残さず、
//!    位置も進めない。再試行は参照とビット一致。
//! 5. env ゲートは既定 off: `DENNO_MTP_PATH` 未設定なら MTP はロードされず、
//!    `DENNO_MTP_KV_MAX_POS` / `DENNO_MTP_KV_MB` 未設定なら KV の位置上限は
//!    無効 (`KvPolicy::off`)。上限に余裕がある範囲では数値が変わらない。
//!
//! MTP の層は 1 段で、保持する状態は KV だけ (SSM 状態は持たない)。
//! したがって「KV/SSM の長さ」の検査は k/v の要素数と絶対位置で行う。

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use anyhow::Result;
use denno_engine::model::mtp::{
    expected_tensor_shapes, path_from_env, KvPolicy, MtpConfig, MtpDraft, MtpKvCache, MtpModel,
    MTP_KV_MAX_POS_ENV, MTP_KV_MB_ENV, MTP_PATH_ENV,
};

static SEQ: AtomicU64 = AtomicU64::new(0);

/// env を触るテストは 1 本だけだが、将来の追加に備えて直列化する。
static ENV_LOCK: Mutex<()> = Mutex::new(());

// ---------------------------------------------------------------------------
// 一時ディレクトリ (外部クレートを足さない)
// ---------------------------------------------------------------------------

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!(
            "denno_mtp_cpu_contract_2197_{tag}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("一時ディレクトリを作れない");
        TempDir(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// ---------------------------------------------------------------------------
// 小さな config と合成 safetensors (mtp_edge_1684 と同じ形)
// ---------------------------------------------------------------------------

fn tiny_cfg() -> MtpConfig {
    MtpConfig {
        n_embd: 8,
        hc: 2,
        low_rank: 4,
        n_layer: 1,
        n_head: 2,
        n_head_kv: 1,
        head_dim: 4,
        n_rot: 2,
        rope_theta: 10000.0,
        rms_eps: 1e-6,
        n_expert: 4,
        n_expert_used: 2,
        n_ff_exp: 3,
        n_ff_shexp: 3,
        indexer_n_head: 2,
        indexer_head_dim: 2,
        indexer_top_k: 32,
    }
}

fn val(name: &str, i: usize) -> f32 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in name.as_bytes() {
        h = h.wrapping_mul(0x100000001b3) ^ (*b as u64);
    }
    (h.wrapping_add(i as u64).wrapping_mul(2654435761) % 1000) as f32 / 500.0 - 1.0
}

fn write_st(path: &Path, shapes: &[(String, Vec<usize>)]) {
    let mut header = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    for (name, shape) in shapes {
        let n: usize = shape.iter().product();
        let start = data.len();
        for i in 0..n {
            data.extend_from_slice(&val(name, i).to_le_bytes());
        }
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, data.len()],
            }),
        );
    }
    let hb =
        serde_json::to_vec(&serde_json::Value::Object(header)).expect("header を JSON にできない");
    let mut out = Vec::with_capacity(8 + hb.len() + data.len());
    out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    out.extend_from_slice(&hb);
    out.extend_from_slice(&data);
    fs::write(path, &out).expect("safetensors を書けない");
}

fn tiny_model(tag: &str) -> (TempDir, MtpConfig, MtpModel) {
    let dir = TempDir::new(tag);
    let cfg = tiny_cfg();
    let p = dir.path().join("mtp.safetensors");
    write_st(&p, &expected_tensor_shapes(&cfg));
    let m = MtpModel::open_with_config(&p, cfg.clone()).expect("小さなモデルを開けない");
    (dir, cfg, m)
}

// ---------------------------------------------------------------------------
// drafter の参照 decode と先読み
// ---------------------------------------------------------------------------

/// 語彙長 (テスト用 lm_head の出力数)。トークンは 0..VOCAB。
const VOCAB: usize = 5;
/// 参照 decode の長さ。
const N_STEPS: usize = 6;
/// 1 回の先読みで作る draft 数。
const DRAFT_K: usize = 3;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// テスト用 lm_head: 固定の 5x n_embd 線形写像。位置ごとに隠れ状態が動くので
/// argmax が 1 つに張り付かない (検証等価性のテストが空振りしない)。
fn lm_head(v: &[f32]) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; VOCAB];
    for (r, o) in out.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for (d, &x) in v.iter().enumerate() {
            acc += x * (((r * 13 + d * 7) % 11) as f32 * 0.21 - 1.0);
        }
        *o = acc;
    }
    Ok(out)
}

/// 先頭の隠れ状態 (trunk から来る想定の固定入力)。
fn seed_hidden(cfg: &MtpConfig) -> Vec<f32> {
    (0..cfg.hc * cfg.n_embd)
        .map(|i| (i as f32 * 0.11).sin() * 0.5)
        .collect()
}

/// プロンプト末尾トークンの埋め込み (固定入力)。
fn seed_emb(cfg: &MtpConfig) -> Vec<f32> {
    (0..cfg.n_embd)
        .map(|i| (i as f32 * 0.21).cos() * 0.5)
        .collect()
}

/// トークン id から決まる埋め込み。受理したトークンを次の draft に食わせる
/// 本番の形 (draft → 受理 → その埋め込みで次を draft) を再現する。
fn emb_of(cfg: &MtpConfig, token: u32) -> Vec<f32> {
    let t = token as usize;
    (0..cfg.n_embd)
        .map(|i| (((t * 7 + i * 3) % 11) as f32 * 0.13) - 0.6)
        .collect()
}

/// 1 ステップ分の観測値。`hidden_*` は捕捉したまま保持し、後で書き換わって
/// いないことを検査する。
struct Step {
    pos: usize,
    token: u32,
    hidden_next: Vec<f32>,
    hidden_head: Vec<f32>,
}

fn take(d: MtpDraft) -> Step {
    Step {
        pos: d.pos,
        token: d.argmax(),
        hidden_next: d.hidden_next,
        hidden_head: d.hidden_head,
    }
}

fn new_kv(cfg: &MtpConfig) -> MtpKvCache {
    MtpKvCache::new(cfg.n_head_kv, cfg.head_dim)
}

/// 1 ステップ draft して観測値を返す。
fn draft_step(
    m: &MtpModel,
    kv: &mut MtpKvCache,
    h: &[f32],
    e: &[f32],
    lm: &mut dyn FnMut(&[f32]) -> Result<Vec<f32>>,
) -> Result<Step> {
    m.draft(h, e, kv, lm).map(take)
}

/// 参照 decode: 空の KV から n ステップ、draft の argmax を次へ食わせる。
fn reference_decode(m: &MtpModel, cfg: &MtpConfig, n: usize) -> Vec<Step> {
    let mut lm = lm_head;
    let mut kv = new_kv(cfg);
    let mut h = seed_hidden(cfg);
    let mut e = seed_emb(cfg);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let s = draft_step(m, &mut kv, &h, &e, &mut lm).expect("参照 decode の draft が失敗");
        h = s.hidden_next.clone();
        e = emb_of(cfg, s.token);
        out.push(s);
    }
    out
}

/// 先読み: 同じ規則で k トークン先まで draft する (検証前の投機列)。
fn draft_ahead(m: &MtpModel, cfg: &MtpConfig, kv: &mut MtpKvCache, k: usize) -> Vec<Step> {
    let mut lm = lm_head;
    let mut h = seed_hidden(cfg);
    let mut e = seed_emb(cfg);
    let mut out = Vec::with_capacity(k);
    for _ in 0..k {
        let s = draft_step(m, kv, &h, &e, &mut lm).expect("先読みの draft が失敗");
        h = s.hidden_next.clone();
        e = emb_of(cfg, s.token);
        out.push(s);
    }
    out
}

/// 受理済み prefix の後ろを n まで伸ばす。
fn continue_decode(
    m: &MtpModel,
    cfg: &MtpConfig,
    kv: &mut MtpKvCache,
    h: Vec<f32>,
    e: Vec<f32>,
    n: usize,
) -> Vec<Step> {
    let mut lm = lm_head;
    let mut h = h;
    let mut e = e;
    let mut out = Vec::new();
    while kv.pos_end() < n {
        let s = draft_step(m, kv, &h, &e, &mut lm).expect("継続 draft が失敗");
        h = s.hidden_next.clone();
        e = emb_of(cfg, s.token);
        out.push(s);
    }
    out
}

fn assert_same_step(got: &Step, want: &Step, ctx: &str) {
    assert_eq!(got.pos, want.pos, "{ctx}: 位置が違う");
    assert_eq!(got.token, want.token, "{ctx}: トークンが違う");
    assert_eq!(
        bits(&got.hidden_next),
        bits(&want.hidden_next),
        "{ctx}: hidden_next のビットが違う"
    );
    assert_eq!(
        bits(&got.hidden_head),
        bits(&want.hidden_head),
        "{ctx}: hidden_head のビットが違う"
    );
}

fn assert_kv_len_exact(kv: &MtpKvCache, pos: usize, ctx: &str) {
    let stride = kv.stride();
    assert_eq!(kv.pos_end(), pos, "{ctx}: pos_end が違う");
    assert_eq!(kv.len(), pos, "{ctx}: 行数が違う");
    assert_eq!(kv.k.len(), pos * stride, "{ctx}: k の要素数が違う");
    assert_eq!(kv.v.len(), pos * stride, "{ctx}: v の要素数が違う");
    assert_eq!(kv.evicted(), 0, "{ctx}: 既定で eviction が起きた");
}

// ---------------------------------------------------------------------------
// 1. 貪欲検証の等価性 + 受理数ごとの巻き戻し
// ---------------------------------------------------------------------------

#[test]
fn greedy_speculative_matches_reference_for_every_accept_count() {
    let (_dir, cfg, m) = tiny_model("accept");
    let reference = reference_decode(&m, &cfg, N_STEPS);
    assert_eq!(reference.len(), N_STEPS);
    assert_eq!(
        reference.iter().map(|s| s.pos).collect::<Vec<_>>(),
        (0..N_STEPS).collect::<Vec<_>>()
    );
    // 定数関数でないこと (トークンが動く) を確認してから等価性を語る。
    assert!(
        reference.windows(2).any(|w| w[0].token != w[1].token),
        "参照 decode のトークンが一定: テストが弱い"
    );
    assert!(reference.iter().all(|s| (s.token as usize) < VOCAB));

    for accept in [0usize, 1, 2, DRAFT_K] {
        let ctx = format!("accept={accept}");
        let mut kv = new_kv(&cfg);
        let ahead = draft_ahead(&m, &cfg, &mut kv, DRAFT_K);
        assert_eq!(ahead.len(), DRAFT_K);

        // 貪欲検証: 先読み列は参照の同位置と一致する (受理判定の前提)。
        for (p, s) in ahead.iter().enumerate() {
            assert_same_step(s, &reference[p], &format!("{ctx}: 先読み p={p}"));
        }

        // 先頭 accept 個を受理し、残りを却下して KV を巻き戻す。
        kv.resync(accept).expect("受理数への巻き戻しが失敗");
        assert_kv_len_exact(&kv, accept, &ctx);
        let stride = kv.stride();
        assert_eq!(stride, cfg.n_head_kv * cfg.head_dim);

        // 受理済み prefix から続ける。隠れ状態は捕捉済みの値を使う。
        let (h, e) = if accept == 0 {
            (seed_hidden(&cfg), seed_emb(&cfg))
        } else {
            (
                ahead[accept - 1].hidden_next.clone(),
                emb_of(&cfg, ahead[accept - 1].token),
            )
        };
        let rest = continue_decode(&m, &cfg, &mut kv, h.clone(), e.clone(), N_STEPS);
        assert_eq!(rest.len(), N_STEPS - accept, "{ctx}: 継続の長さが違う");
        for (i, s) in rest.iter().enumerate() {
            assert_same_step(
                s,
                &reference[accept + i],
                &format!("{ctx}: 継続 p={}", accept + i),
            );
        }
        assert_kv_len_exact(&kv, N_STEPS, &ctx);
        assert_eq!(
            bits(&kv.k),
            bits(&reference_k(&m, &cfg)),
            "{ctx}: 最終 k が参照と違う"
        );
        assert_eq!(
            bits(&kv.v),
            bits(&reference_v(&m, &cfg)),
            "{ctx}: 最終 v が参照と違う"
        );

        // 巻き戻し後の状態は「参照 prefix だけを持つ新しい KV」と等価。
        let mut fresh = new_kv(&cfg);
        let mut lm = lm_head;
        let mut fh = seed_hidden(&cfg);
        let mut fe = seed_emb(&cfg);
        for _p in 0..accept {
            let s = draft_step(&m, &mut fresh, &fh, &fe, &mut lm).unwrap();
            fh = s.hidden_next.clone();
            fe = emb_of(&cfg, s.token);
        }
        assert_kv_len_exact(&fresh, accept, &format!("{ctx}: fresh"));
        assert_eq!(
            bits(&fresh.k),
            bits(&kv.k[..accept * stride]),
            "{ctx}: fresh と prefix が違う"
        );
        let rest_fresh = continue_decode(&m, &cfg, &mut fresh, h, e, N_STEPS);
        for (i, s) in rest_fresh.iter().enumerate() {
            assert_same_step(s, &rest[i], &format!("{ctx}: fresh 継続 p={}", accept + i));
        }
    }
}

/// 参照 decode の最終 KV (k) を作り直す。比較用。
fn reference_k(m: &MtpModel, cfg: &MtpConfig) -> Vec<f32> {
    let mut lm = lm_head;
    let mut kv = new_kv(cfg);
    let mut h = seed_hidden(cfg);
    let mut e = seed_emb(cfg);
    for _ in 0..N_STEPS {
        let s = draft_step(m, &mut kv, &h, &e, &mut lm).unwrap();
        h = s.hidden_next;
        e = emb_of(cfg, s.token);
    }
    kv.k
}

fn reference_v(m: &MtpModel, cfg: &MtpConfig) -> Vec<f32> {
    let mut lm = lm_head;
    let mut kv = new_kv(cfg);
    let mut h = seed_hidden(cfg);
    let mut e = seed_emb(cfg);
    for _ in 0..N_STEPS {
        let s = draft_step(m, &mut kv, &h, &e, &mut lm).unwrap();
        h = s.hidden_next;
        e = emb_of(cfg, s.token);
    }
    kv.v
}

// ---------------------------------------------------------------------------
// 2. 全部受理したあとの bonus トークン
// ---------------------------------------------------------------------------

#[test]
fn bonus_token_after_full_accept_is_the_next_reference_step() {
    let (_dir, cfg, m) = tiny_model("bonus");
    let reference = reference_decode(&m, &cfg, DRAFT_K + 2);

    let mut kv = new_kv(&cfg);
    let ahead = draft_ahead(&m, &cfg, &mut kv, DRAFT_K);
    for (p, s) in ahead.iter().enumerate() {
        assert_same_step(s, &reference[p], &format!("先読み p={p}"));
    }
    // 全部受理 → 巻き戻し不要 (位置は DRAFT_K のまま)。
    assert_kv_len_exact(&kv, DRAFT_K, "full accept");
    let bonus_h = ahead[DRAFT_K - 1].hidden_next.clone();
    let bonus_e = emb_of(&cfg, ahead[DRAFT_K - 1].token);
    let bonus = continue_decode(&m, &cfg, &mut kv, bonus_h, bonus_e, DRAFT_K + 1);
    assert_eq!(bonus.len(), 1);
    assert_eq!(bonus[0].pos, DRAFT_K, "bonus の位置が 1 つずれた");
    assert_same_step(&bonus[0], &reference[DRAFT_K], "bonus");
    assert_kv_len_exact(&kv, DRAFT_K + 1, "bonus 後");
}

// ---------------------------------------------------------------------------
// 3. 隠れ状態の捕捉が後続ステップ・巻き戻しで変わらない
// ---------------------------------------------------------------------------

#[test]
fn captured_hidden_state_is_stable_across_rollback_and_replay() {
    let (_dir, cfg, m) = tiny_model("capture");
    let reference = reference_decode(&m, &cfg, N_STEPS);

    let mut kv = new_kv(&cfg);
    let ahead = draft_ahead(&m, &cfg, &mut kv, DRAFT_K);
    let snapshot: Vec<(Vec<f32>, Vec<f32>)> = ahead
        .iter()
        .map(|s| (s.hidden_next.clone(), s.hidden_head.clone()))
        .collect();

    // 入力スライスを draft が書き換えない (借用上できないが、契約として固定)。
    let h0 = seed_hidden(&cfg);
    let e0 = seed_emb(&cfg);
    let h0_copy = h0.clone();
    let e0_copy = e0.clone();
    let mut kv_extra = new_kv(&cfg);
    let mut lm = lm_head;
    let _ = m.draft(&h0, &e0, &mut kv_extra, &mut lm).unwrap();
    assert_eq!(h0, h0_copy, "draft が h を書き換えた");
    assert_eq!(e0, e0_copy, "draft が e を書き換えた");

    // 先読みのあとで巻き戻して継続しても、捕捉済みの値は変わらない。
    kv.resync(1).unwrap();
    let rest = continue_decode(
        &m,
        &cfg,
        &mut kv,
        snapshot[0].0.clone(),
        emb_of(&cfg, ahead[0].token),
        N_STEPS,
    );
    assert_eq!(rest.len(), N_STEPS - 1);
    for (i, (hn, hh)) in snapshot.iter().enumerate() {
        assert_eq!(&ahead[i].hidden_next, hn, "hidden_next[{i}] が書き換わった");
        assert_eq!(&ahead[i].hidden_head, hh, "hidden_head[{i}] が書き換わった");
    }
    // 捕捉値は参照の同位置とビット一致する。
    for (i, s) in ahead.iter().enumerate() {
        assert_eq!(
            bits(&s.hidden_next),
            bits(&reference[i].hidden_next),
            "hidden_next[{i}]"
        );
        assert_eq!(
            bits(&s.hidden_head),
            bits(&reference[i].hidden_head),
            "hidden_head[{i}]"
        );
    }
}

// ---------------------------------------------------------------------------
// 4. 却下 (lm_head 失敗) は状態を 1 行も残さない
// ---------------------------------------------------------------------------

#[test]
fn failed_draft_leaves_kv_state_bit_identical() {
    let (_dir, cfg, m) = tiny_model("reject");
    let reference = reference_decode(&m, &cfg, N_STEPS);

    // 2 ステップ受理済みの状態を作る。
    let mut kv = new_kv(&cfg);
    let mut lm = lm_head;
    let mut h = seed_hidden(&cfg);
    let mut e = seed_emb(&cfg);
    for p in 0..2 {
        let s = draft_step(&m, &mut kv, &h, &e, &mut lm).unwrap();
        assert_same_step(&s, &reference[p], &format!("受理 p={p}"));
        h = s.hidden_next.clone();
        e = emb_of(&cfg, s.token);
    }
    assert_kv_len_exact(&kv, 2, "失敗前");
    let k_before = kv.k.clone();
    let v_before = kv.v.clone();

    let mut boom = |_: &[f32]| -> Result<Vec<f32>> { anyhow::bail!("boom") };
    let err = m.draft(&h, &e, &mut kv, &mut boom).unwrap_err().to_string();
    assert!(err.contains("boom"), "err={err}");
    // 却下された step は位置も行も動かさない。
    assert_kv_len_exact(&kv, 2, "却下後");
    assert_eq!(bits(&kv.k), bits(&k_before), "却下で k が変わった");
    assert_eq!(bits(&kv.v), bits(&v_before), "却下で v が変わった");

    // 再試行は参照の同位置とビット一致し、位置も 1 つだけ進む。
    let retry = draft_step(&m, &mut kv, &h, &e, &mut lm).unwrap();
    assert_eq!(retry.pos, 2, "却下後の再試行で位置がずれた");
    assert_same_step(&retry, &reference[2], "再試行");
    assert_kv_len_exact(&kv, 3, "再試行後");

    // 空の KV での却下も位置 0 のまま。
    let mut empty = new_kv(&cfg);
    assert!(m.draft(&h, &e, &mut empty, &mut boom).is_err());
    assert_kv_len_exact(&empty, 0, "空 KV で却下");
}

// ---------------------------------------------------------------------------
// 5. env ゲートは既定 off
// ---------------------------------------------------------------------------

/// env を保存して Drop で戻す。
struct EnvGuard(Vec<(&'static str, Option<OsString>)>);

impl EnvGuard {
    fn capture(keys: &[&'static str]) -> Self {
        EnvGuard(keys.iter().map(|k| (*k, std::env::var_os(k))).collect())
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (k, v) in &self.0 {
            match v {
                Some(v) => std::env::set_var(k, v),
                None => std::env::remove_var(k),
            }
        }
    }
}

#[test]
fn env_gates_default_off_and_can_be_turned_on() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(MTP_PATH_ENV, "DENNO_MTP_PATH");
    assert_eq!(MTP_KV_MAX_POS_ENV, "DENNO_MTP_KV_MAX_POS");
    assert_eq!(MTP_KV_MB_ENV, "DENNO_MTP_KV_MB");

    let _guard = EnvGuard::capture(&[MTP_PATH_ENV, MTP_KV_MAX_POS_ENV, MTP_KV_MB_ENV]);
    for k in [MTP_PATH_ENV, MTP_KV_MAX_POS_ENV, MTP_KV_MB_ENV] {
        std::env::remove_var(k);
    }

    // 既定: MTP はロードされず、KV の位置上限も無効。
    assert!(path_from_env().is_none(), "未設定なのに MTP のパスが返った");
    let cfg = tiny_cfg();
    let row_bytes = cfg.n_head_kv * cfg.head_dim * 4 * 2;
    assert_eq!(KvPolicy::from_env(row_bytes), KvPolicy::off());
    assert_eq!(new_kv(&cfg).max_pos(), None);

    // 既定のまま長い列を回しても eviction は起きない。
    let (_dir, _cfg, m) = tiny_model("env_default");
    let reference = reference_decode(&m, &cfg, N_STEPS);
    assert_eq!(reference.len(), N_STEPS);

    // ゲートは env で入れられる (既定 off の検査が空振りでないことの確認)。
    std::env::set_var(MTP_KV_MAX_POS_ENV, "3");
    assert_eq!(KvPolicy::from_env(row_bytes).max_pos, Some(3));
    std::env::set_var(MTP_KV_MB_ENV, "1");
    // max_pos が優先される。
    assert_eq!(KvPolicy::from_env(row_bytes).max_pos, Some(3));
    std::env::remove_var(MTP_KV_MAX_POS_ENV);
    let from_mb = KvPolicy::from_env(row_bytes)
        .max_pos
        .expect("mb から換算されない");
    assert_eq!(from_mb, 1024 * 1024 / row_bytes);
    std::env::remove_var(MTP_KV_MB_ENV);
    assert_eq!(KvPolicy::from_env(row_bytes), KvPolicy::off());

    let fake = std::env::temp_dir().join("denno_mtp_cpu_contract_2197_path");
    std::env::set_var(MTP_PATH_ENV, &fake);
    assert_eq!(path_from_env().as_deref(), Some(fake.as_path()));
    std::env::remove_var(MTP_PATH_ENV);
    assert!(path_from_env().is_none());
}

// ---------------------------------------------------------------------------
// 6. 位置上限に余裕がある範囲では数値が変わらない
// ---------------------------------------------------------------------------

#[test]
fn kv_gate_with_headroom_is_bit_identical_and_never_evicts() {
    let (_dir, cfg, m) = tiny_model("headroom");
    let reference = reference_decode(&m, &cfg, N_STEPS);

    let mut plain = new_kv(&cfg);
    let mut gated = MtpKvCache::with_policy(
        cfg.n_head_kv,
        cfg.head_dim,
        KvPolicy {
            max_pos: Some(N_STEPS),
        },
    );
    let mut lm = lm_head;
    let mut hp = seed_hidden(&cfg);
    let mut ep = seed_emb(&cfg);
    let mut hg = hp.clone();
    let mut eg = ep.clone();
    for p in 0..N_STEPS {
        let a = draft_step(&m, &mut plain, &hp, &ep, &mut lm).unwrap();
        let b = draft_step(&m, &mut gated, &hg, &eg, &mut lm).unwrap();
        assert_same_step(&b, &a, &format!("headroom p={p}"));
        assert_same_step(&b, &reference[p], &format!("headroom 参照 p={p}"));
        hp = a.hidden_next.clone();
        ep = emb_of(&cfg, a.token);
        hg = b.hidden_next;
        eg = emb_of(&cfg, b.token);
    }
    assert_eq!(gated.evicted(), 0, "余裕があるのに eviction が起きた");
    assert_eq!(bits(&gated.k), bits(&plain.k));
    assert_eq!(bits(&gated.v), bits(&plain.v));

    // 上限を 1 つ下回ると eviction が発火する (ゲートが効いている証拠)。
    let mut tight = MtpKvCache::with_policy(
        cfg.n_head_kv,
        cfg.head_dim,
        KvPolicy {
            max_pos: Some(N_STEPS - 1),
        },
    );
    let mut h = seed_hidden(&cfg);
    let mut e = seed_emb(&cfg);
    for p in 0..N_STEPS {
        let s = draft_step(&m, &mut tight, &h, &e, &mut lm).unwrap();
        assert_eq!(s.pos, p, "位置は進み続ける");
        h = s.hidden_next;
        e = emb_of(&cfg, s.token);
    }
    assert_eq!(tight.evicted(), 1);
    assert_eq!(tight.len(), N_STEPS - 1);
    assert_eq!(tight.pos_end(), N_STEPS);
}
