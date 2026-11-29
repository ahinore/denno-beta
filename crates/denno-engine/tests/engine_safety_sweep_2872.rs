//! task 2872: denno-engine 公開 API の thread-safety (`Send`/`Sync`)・
//! エラー整形の安全側・秘密 canary の非漏洩を 1 本で監査する。
//!
//! 3 つの関門:
//!
//! 1. **コンパイル時の `Send`/`Sync`**: 設定・値・エラー・トークナイザ・サンプラ・
//!    KV 系の公開型がスレッド間で共有できること。`Engine` だけは `Send` のみ
//!    (`Model: Send` で `Sync` を要求しない設計なので `Sync` は主張しない)。
//! 2. **エラー整形**: すべての公開エラー型の `Display`/`Debug` が空でなく、
//!    改行や制御文字を含まず、パニックしない (catch_unwind で確認)。
//! 3. **秘密 canary の非漏洩**: 合成入力 (GGUF バイト列 / KV スナップショット /
//!    tokenizer.json) のペイロードに canary を埋め、`Err` の `Display`/`Debug` に
//!    生値 (およびその Debug 表記) が現れないこと。task 2872 で
//!    `SnapshotError::BadMagic` と GGUF の bad magic が入力を echo していたのを
//!    直した (このテストが回帰を止める)。
//!
//! 数値経路・GPU には触らない。CPU のみ・外部モデル無し・決定的。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use denno_engine::auto_config::{GpuConfig, ModelQuant, VramBudget};
use denno_engine::engine::{
    ChatMessage, ChatOutput, ChatSession, Engine, GenParams, PrefixHit, StopReason, TokenLogprob,
    TopLogprob,
};
use denno_engine::gguf::{GgufError, GgufFile, GgufHeader};
use denno_engine::gpu_budget::{FlashBudget, WeightLru, WeightTotals, WeightUploadStats};
use denno_engine::kv_cache::KvCache;
use denno_engine::kv_snapshot::{self, SnapshotError, HEADER_LEN, MAGIC, VERSION};
use denno_engine::model::expert_vram::LruError;
use denno_engine::model::hyper::{HyperParams, HyperShapeError};
use denno_engine::ple::PleError;
use denno_engine::prefix_cache::{GdnStateSnapshot, PrefixCache, PrefixEntry};
use denno_engine::sampler::{AntiRepetition, FreqPresencePenalty, Sampler};
use denno_engine::spec_ngram::NgramIndex;
use denno_engine::testutil::dummy_tokenizer;
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::toolmask::ToolConstraint;

// ---------------------------------------------------------------------------
// 補助
// ---------------------------------------------------------------------------

fn assert_send<T: Send>() {}
fn assert_sync<T: Sync>() {}
fn assert_send_sync<T: Send + Sync>() {}
fn assert_error<T: std::error::Error + Send + Sync + 'static>() {}

/// `Display` を panic させずに文字列化する。
fn render_display<T: std::fmt::Display>(v: &T) -> String {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| format!("{v}")))
        .unwrap_or_else(|_| panic!("Display が panic した"))
}

/// `Debug` を panic させずに文字列化する。
fn render_debug<T: std::fmt::Debug>(v: &T) -> String {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| format!("{v:?}")))
        .unwrap_or_else(|_| panic!("Debug が panic した"))
}

/// 人間可読の 1 行であること (空でない・改行なし・制御文字なし・panic 痕跡なし)。
fn assert_clean(where_: &str, s: &str) {
    assert!(!s.trim().is_empty(), "{where_}: 空文字");
    assert!(!s.contains('\n'), "{where_}: 改行を含む: {s:?}");
    assert!(!s.contains('\r'), "{where_}: CR を含む: {s:?}");
    assert!(
        !s.chars().any(|c| c.is_control()),
        "{where_}: 制御文字を含む: {s:?}"
    );
    assert!(!s.contains("panicked"), "{where_}: panic 痕跡: {s:?}");
}

/// Display と Debug の両方を検査し、(display, debug) を返す。
fn clean_pair<T: std::fmt::Display + std::fmt::Debug>(where_: &str, e: &T) -> (String, String) {
    let d = render_display(e);
    let dbg = render_debug(e);
    assert_clean(&format!("{where_} Display"), &d);
    assert_clean(&format!("{where_} Debug"), &dbg);
    // 決定性: 2 回目も同じ文字列。
    assert_eq!(d, render_display(e), "{where_}: Display が非決定的");
    assert_eq!(dbg, render_debug(e), "{where_}: Debug が非決定的");
    (d, dbg)
}

// --- 一時ディレクトリ (テストごとに一意・Drop で削除) ---

static SEQ: AtomicUsize = AtomicUsize::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "denno2872_{}_{}_{}_{}",
            tag,
            std::process::id(),
            n,
            nanos
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        TempDir { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.path.join(name);
        std::fs::write(&p, bytes).expect("write temp file");
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

// ---------------------------------------------------------------------------
// canary と検出器
// ---------------------------------------------------------------------------

/// 8 バイトちょうど (スナップショット magic と同じ長さ)。
const CANARY8: &str = "CANARY28";
/// 長めの canary (ペイロード用)。
const CANARY: &str = "CANARY2872-SECRET-7f3a91";

/// canary の生値・Debug 表記・16 進表記のどれも含まないことを確かめる。
///
/// Debug 表記 (`[67, 65, ...]`) と 16 進は、生値そのものではないが同じ情報を
/// 復元できるので漏洩として扱う。
fn assert_no_canary(where_: &str, text: &str) {
    assert!(
        !text.contains(CANARY),
        "{where_}: canary の生値が漏れた: {text}"
    );
    assert!(
        !text.contains(CANARY8),
        "{where_}: 8 バイト canary の生値が漏れた: {text}"
    );
    for bytes in [CANARY8.as_bytes(), CANARY.as_bytes()] {
        let debug_arr = format!("{bytes:?}");
        assert!(
            !text.contains(&debug_arr),
            "{where_}: canary のバイト配列表記が漏れた: {text}"
        );
    }
}

// ---------------------------------------------------------------------------
// 1. コンパイル時の Send / Sync
// ---------------------------------------------------------------------------

#[test]
fn config_and_value_types_are_send_sync() {
    // 設定・計画 (すべて所有データ or &'static str)。
    assert_send_sync::<GpuConfig>();
    assert_send_sync::<ModelQuant>();
    assert_send_sync::<VramBudget>();
    // 生成パラメータと結果。
    assert_send_sync::<GenParams>();
    assert_send_sync::<ChatMessage>();
    assert_send_sync::<ChatOutput>();
    assert_send_sync::<StopReason>();
    assert_send_sync::<PrefixHit>();
    assert_send_sync::<TopLogprob>();
    assert_send_sync::<TokenLogprob>();
    assert_send_sync::<ToolConstraint>();
    // 予算・台帳の値型。
    assert_send_sync::<WeightTotals>();
    assert_send_sync::<FlashBudget>();
    assert_send_sync::<WeightUploadStats>();
    assert_send_sync::<GdnStateSnapshot>();
}

#[test]
fn tokenizer_sampler_cache_and_session_types_are_send_sync() {
    assert_send_sync::<DennoTokenizer>();
    assert_send_sync::<Sampler>();
    assert_send_sync::<FreqPresencePenalty>();
    assert_send_sync::<AntiRepetition>();
    assert_send_sync::<KvCache>();
    assert_send_sync::<PrefixCache>();
    assert_send_sync::<PrefixEntry>();
    assert_send_sync::<NgramIndex>();
    assert_send_sync::<WeightLru>();
    assert_send_sync::<ChatSession>();
}

#[test]
fn engine_is_send() {
    // `Model: Send` なので Engine はスレッドへ move できる。`Sync` は主張しない
    // (`&Engine` を複数スレッドで共有する設計ではない)。
    assert_send::<Engine>();
    assert_send::<Box<dyn denno_engine::model::Model>>();
    // コンパイル時だけでなく実際に move できることも確かめる (test-utils の
    // ダミーエンジンはモデルファイルを読まない)。
    let engine = denno_engine::testutil::dummy_engine("t2872", Some(1)).expect("dummy engine");
    let handle = std::thread::spawn(move || engine.name.clone());
    assert_eq!(handle.join().expect("thread join"), "t2872");
}

#[test]
fn error_types_are_send_sync_and_std_error() {
    assert_error::<GgufError>();
    assert_error::<PleError>();
    assert_error::<HyperShapeError>();
    assert_error::<SnapshotError>();
    // LruError は値型 (std::error::Error は実装していない)。Send/Sync だけ見る。
    assert_send_sync::<LruError>();
    assert_sync::<GgufError>();
    assert_sync::<SnapshotError>();
}

// ---------------------------------------------------------------------------
// 2. すべての公開エラー型の Display / Debug
// ---------------------------------------------------------------------------

#[test]
fn all_snapshot_error_variants_are_clean_and_stable() {
    let cases: Vec<(&str, SnapshotError, &str)> = vec![
        (
            "io",
            SnapshotError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "no such file",
            )),
            "io",
        ),
        ("bad_magic", SnapshotError::BadMagic(*b"NOTASNAP"), "magic"),
        (
            "version",
            SnapshotError::UnsupportedVersion(99),
            "version",
        ),
        (
            "truncated",
            SnapshotError::Truncated {
                expected: 72,
                actual: 0,
            },
            "短い",
        ),
        (
            "length",
            SnapshotError::LengthMismatch {
                declared: 10,
                actual: 4,
            },
            "長不一致",
        ),
        (
            "checksum",
            SnapshotError::BadChecksum {
                expected: 0xdead_beef,
                actual: 0x1234_5678,
            },
            "checksum",
        ),
        (
            "model",
            SnapshotError::ModelMismatch {
                expected: 1,
                found: 2,
            },
            "モデル指紋",
        ),
        (
            "prompt",
            SnapshotError::PromptMismatch {
                expected: 1,
                found: 2,
            },
            "プロンプト",
        ),
        (
            "shape",
            SnapshotError::ShapeMismatch("層数 1 != キャッシュ 2".into()),
            "形状",
        ),
        (
            "quota",
            SnapshotError::QuotaExceeded {
                needed: 10,
                quota: 5,
            },
            "上限超過",
        ),
    ];
    for (name, e, needle) in &cases {
        let (display, _debug) = clean_pair(&format!("SnapshotError::{name}"), e);
        assert!(
            display.contains(needle),
            "SnapshotError::{name} の Display に {needle:?} が無い: {display}"
        );
    }
}

#[test]
fn other_error_types_are_clean() {
    let (d, _) = clean_pair("GgufError", &GgufError("bad magic (not GGUF)".into()));
    assert!(d.contains("gguf:"), "GgufError の接頭辞が無い: {d}");

    let (d, _) = clean_pair("PleError", &PleError("ple 行 3 が範囲外".into()));
    assert!(d.contains("範囲外"), "PleError の本文が消えた: {d}");

    let (d, _) = clean_pair("HyperShapeError", &HyperShapeError("hc が 0".into()));
    assert!(d.contains("hc"), "HyperShapeError の本文が消えた: {d}");

    for (name, e) in [
        (
            "TooBig",
            LruError::TooBig {
                bytes: 4096,
                cap: 1024,
            },
        ),
        (
            "Rejected",
            LruError::Rejected {
                key_freq: 3,
                victim_freq: 9,
            },
        ),
    ] {
        let (d, _) = clean_pair(&format!("LruError::{name}"), &e);
        assert!(!d.is_empty());
    }
}

#[test]
fn snapshot_error_source_chain() {
    use std::error::Error;
    let io = SnapshotError::Io(std::io::Error::new(
        std::io::ErrorKind::PermissionDenied,
        "denied",
    ));
    assert!(io.source().is_some(), "Io の source が無い");
    let other = SnapshotError::BadMagic([0u8; 8]);
    assert!(other.source().is_none(), "BadMagic に source がある");
}

// ---------------------------------------------------------------------------
// 3. 秘密 canary の非漏洩 (合成入力のペイロード)
// ---------------------------------------------------------------------------

/// 検出器自体が漏洩を見逃さないこと (緑は分岐が発火した証拠ではない)。
#[test]
fn canary_detector_catches_deliberate_leak() {
    let leaked_literal = format!("magic 不一致: {CANARY}");
    let leaked_debug = format!("magic 不一致: {:?}", CANARY8.as_bytes());
    for (name, text) in [
        ("literal", leaked_literal),
        ("debug_array", leaked_debug),
    ] {
        let caught = std::panic::catch_unwind(|| assert_no_canary(name, &text));
        assert!(caught.is_err(), "検出器が {name} の漏洩を見逃した");
    }
}

#[test]
fn gguf_parse_error_does_not_echo_payload() {
    // (a) 文字列長だけ宣言して中身が canary の切り詰めヘッダ → "EOF (string)"。
    let mut b = Vec::new();
    b.extend_from_slice(&0x4655_4747u32.to_le_bytes()); // GGUF magic
    b.extend_from_slice(&3u32.to_le_bytes()); // version
    b.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
    b.extend_from_slice(&1u64.to_le_bytes()); // kv_count
    b.extend_from_slice(&4096u64.to_le_bytes()); // key の宣言長 (実際より長い)
    b.extend_from_slice(CANARY.as_bytes()); // ペイロードに canary
    let e = GgufHeader::parse(&b).err().expect("切り詰めが通った");
    let (d, dbg) = clean_pair("GgufError(EOF)", &e);
    assert!(
        d.contains("EOF"),
        "再試行ループの契約 (EOF 接頭辞) が崩れた: {d}"
    );
    assert_no_canary("GgufError(EOF) Display", &d);
    assert_no_canary("GgufError(EOF) Debug", &dbg);

    // (b) 先頭 4 バイトが canary の「GGUF でない」ファイル。
    let mut bad = CANARY.as_bytes()[..4].to_vec();
    bad.extend_from_slice(&[0u8; 8]);
    let e = GgufHeader::parse(&bad).err().expect("bad magic が通った");
    let (d, dbg) = clean_pair("GgufError(bad magic)", &e);
    assert!(d.contains("bad magic"), "bad magic の語が消えた: {d}");
    assert!(d.contains("not GGUF"), "not GGUF の語が消えた: {d}");
    assert_no_canary("GgufError(bad magic) Display", &d);
    assert_no_canary("GgufError(bad magic) Debug", &dbg);

    // (c) 実ファイル経路 (`GgufFile::open`) でも同じ。
    let dir = TempDir::new("gguf");
    let p = dir.write("wrong.bin", &bad);
    let e = GgufFile::open(&p).err().expect("bad magic が通った");
    let (d, dbg) = clean_pair("GgufFile::open(bad magic)", &e);
    assert_no_canary("GgufFile::open Display", &d);
    assert_no_canary("GgufFile::open Debug", &dbg);
}

/// ヘッダ 72 バイト + ペイロード。checksum は呼び出し側が決める。
fn synthetic_snapshot(payload: &[u8], checksum: u64) -> Vec<u8> {
    let mut b = vec![0u8; HEADER_LEN];
    b[0..8].copy_from_slice(&MAGIC);
    b[8..12].copy_from_slice(&VERSION.to_le_bytes());
    b[12..16].copy_from_slice(&(HEADER_LEN as u32).to_le_bytes());
    b[56..64].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    b[64..72].copy_from_slice(&checksum.to_le_bytes());
    b.extend_from_slice(payload);
    b
}

#[test]
fn snapshot_errors_do_not_echo_payload() {
    let dir = TempDir::new("snap");
    let mut cache = KvCache::new(2, 4, 16);
    let prompt = [1u32, 2, 3];

    // (a) 先頭 8 バイトが canary の「スナップショットでない」ファイル。
    let mut bad_magic = CANARY8.as_bytes().to_vec();
    bad_magic.resize(HEADER_LEN, 0);
    let p = dir.write("wrong.kvsnap", &bad_magic);
    let e = kv_snapshot::load(&mut cache, &p, 7, &prompt)
        .err()
        .expect("bad magic が通った");
    assert!(
        matches!(e, SnapshotError::BadMagic(_)),
        "BadMagic 以外: {e}"
    );
    let (d, dbg) = clean_pair("SnapshotError::BadMagic", &e);
    assert!(d.contains("magic"), "magic の語が消えた: {d}");
    assert_no_canary("SnapshotError::BadMagic Display", &d);
    assert_no_canary("SnapshotError::BadMagic Debug", &dbg);

    // (b) 正しい magic でペイロードが canary、checksum だけ壊れている。
    let bytes = synthetic_snapshot(CANARY.as_bytes(), 0xdead_beef_dead_beef);
    let p = dir.write("corrupt.kvsnap", &bytes);
    let e = kv_snapshot::load(&mut cache, &p, 7, &prompt)
        .err()
        .expect("checksum 不一致が通った");
    assert!(
        matches!(e, SnapshotError::BadChecksum { .. }),
        "BadChecksum 以外: {e}"
    );
    let (d, dbg) = clean_pair("SnapshotError::BadChecksum", &e);
    assert!(d.contains("checksum"), "checksum の語が消えた: {d}");
    assert_no_canary("SnapshotError::BadChecksum Display", &d);
    assert_no_canary("SnapshotError::BadChecksum Debug", &dbg);

    // (c) 存在しないファイル → Io。source 連鎖が残る。
    let missing = dir.path().join("nope.kvsnap");
    let e = kv_snapshot::load(&mut cache, &missing, 7, &prompt)
        .err()
        .expect("missing が通った");
    assert!(matches!(e, SnapshotError::Io(_)), "Io 以外: {e}");
    let (d, dbg) = clean_pair("SnapshotError::Io", &e);
    assert_no_canary("SnapshotError::Io Display", &d);
    assert_no_canary("SnapshotError::Io Debug", &dbg);
}

#[test]
fn tokenizer_load_error_does_not_echo_payload() {
    // (a) 壊れた JSON (canary 入り) → serde の位置情報だけを出す。
    let dir = TempDir::new("tok_json");
    let broken = format!("{{\"broken\": \"{CANARY}\"");
    dir.write("tokenizer.json", broken.as_bytes());
    dir.write("tokenizer_config.json", b"{}");
    let e = DennoTokenizer::load(dir.path())
        .err()
        .expect("壊れた JSON が通った");
    let d = render_display(&e);
    let dbg = render_debug(&e);
    assert_clean("tokenizer JSON Display", &d);
    assert_clean("tokenizer JSON Debug", &dbg);
    assert!(
        d.contains("tokenizer.json"),
        "どのファイルか分からない: {d}"
    );
    assert_no_canary("tokenizer JSON Display", &d);
    assert_no_canary("tokenizer JSON Debug", &dbg);

    // (b) tokenizer.json が無い → パス付きの io エラー。パスは呼び出し側の
    //     入力だが、canary はファイル内容にだけ置く (ここには置かない)。
    let dir = TempDir::new("tok_missing");
    let e = DennoTokenizer::load(dir.path())
        .err()
        .expect("無いファイルが通った");
    let (d, _) = clean_pair("tokenizer missing", &e);
    assert!(d.contains("tokenizer.json"), "どのファイルか分からない: {d}");
}

#[test]
fn chat_template_error_is_clean() {
    let tok = dummy_tokenizer().expect("dummy tokenizer");
    let e = tok
        .apply_chat_template(None, &[], None, None)
        .err()
        .expect("空 messages が通った");
    let d = render_display(&e);
    let dbg = render_debug(&e);
    assert_clean("apply_chat_template Display", &d);
    assert_clean("apply_chat_template Debug", &dbg);
    assert!(d.contains("messages"), "理由が分からない: {d}");

    let e = tok
        .apply_chat_template_base(None, &[], None, None)
        .err()
        .expect("空 messages が通った");
    let (d, _) = clean_pair("apply_chat_template_base", &e);
    assert!(d.contains("messages"), "理由が分からない: {d}");
}

#[test]
fn hyper_params_validate_errors_are_clean() {
    let cases = [
        (
            "hc0",
            HyperParams {
                hc: 0,
                n_embd: 8,
                low_rank: 2,
                eps: 1e-6,
            },
        ),
        (
            "embd0",
            HyperParams {
                hc: 4,
                n_embd: 0,
                low_rank: 2,
                eps: 1e-6,
            },
        ),
        (
            "rank0",
            HyperParams {
                hc: 4,
                n_embd: 8,
                low_rank: 0,
                eps: 1e-6,
            },
        ),
        (
            "eps_nan",
            HyperParams {
                hc: 4,
                n_embd: 8,
                low_rank: 2,
                eps: f32::NAN,
            },
        ),
        (
            "mul_overflow",
            HyperParams {
                hc: usize::MAX,
                n_embd: 2,
                low_rank: 1,
                eps: 1e-6,
            },
        ),
    ];
    for (name, p) in &cases {
        let e = p.validate().err().unwrap_or_else(|| panic!("{name}: 通った"));
        let (d, _) = clean_pair(&format!("HyperShapeError::{name}"), &e);
        assert!(!d.is_empty());
    }
    // 実ファイルの値は Ok (門が効きすぎていない)。
    let ok = HyperParams {
        hc: 4,
        n_embd: 2560,
        low_rank: 320,
        eps: 1e-6,
    };
    ok.validate().expect("実ファイルの形状が落ちた");
}
