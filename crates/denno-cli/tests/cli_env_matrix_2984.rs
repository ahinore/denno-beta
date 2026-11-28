//! task 2984: denno-cli の env 変数解釈マトリクス試験。
//!
//! GPU を使わないサブコマンド (`doctor` / `info` / `tokenize` / `--help`) に、
//! 真偽値・数値・パスとして解釈されうる極端な env 値を与え、**パニックしない**
//! ことと、**決定的な成功 / きれいな非 0 終了** を実バイナリ
//! (`CARGO_BIN_EXE_denno`) で固定する。
//!
//! 値のマトリクス (12 種): `"0"` `"1"` `"true"` `"false"` `"on"` `"off"` `""`
//! `"  "` `"-1"` `"99999999999999999999"` `"NaN"` `"inf"`。
//!
//! 確かめること:
//! 1. `--help` は env に一切左右されない (どの変数・値でも stdout が完全一致)。
//! 2. `doctor --json` は `DENNO_*` を**文字列のまま**監査に載せる。数値 / 真偽値
//!    への変換をしないので、桁あふれや `NaN` / `inf` でも値が化けない。秘密名は
//!    値の形に関係なく `<redacted>`。
//! 3. `info` のパス解決 (`HOME` / `USERPROFILE`) が極端な値でもパニックせず、
//!    「not cached」の非 0 終了になる。
//! 4. `tokenize` はディレクトリ欠けを常に終了コード 3 で返す (env の値に依存しない)。
//! 5. `tokenize` が実際に読む真偽値ゲート `DENNO_GGUF_VALIDATE_LAYOUT` の真偽表:
//!    `"0"` だけが off、それ以外 (未設定を除く) は on。レイアウト不正な GGUF は
//!    on のときだけ終了コード 3、正しい GGUF は常に 0。
//! 6. `tokenize` の出力は、無関係な数値 / パス env (`DENNO_FLASH_PORT` など) や
//!    `DENNO_GGUF_MADV_HINT` (`tokenize` は助言を呼ばない) では変わらない。
//!
//! 一時ディレクトリはテストごとに一意で作り、Drop で消す。`env_clear` で親の
//! `DENNO_*` を落とし、ホスト環境に左右されないようにする。GPU もネットワークも
//! 使わない。

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

/// 極端 / 不正とみなす env 値。真偽値・数値・パスのどれとしても解釈されうる。
const VALUES: [&str; 12] = [
    "0",
    "1",
    "true",
    "false",
    "on",
    "off",
    "",
    "  ",
    "-1",
    "99999999999999999999",
    "NaN",
    "inf",
];

/// 代表的な env 名。真偽値 / 数値 / パス / ログフィルタを 1 つ以上含める。
const VARS: [&str; 9] = [
    // 真偽値 (tokenize が実際に読む唯一のゲート)
    "DENNO_GGUF_VALIDATE_LAYOUT",
    // 真偽値 (serve-flash 専用 = この 4 コマンドでは無視される)
    "DENNO_TELEMETRY",
    // 数値
    "DENNO_FLASH_PORT",
    "DENNO_KV_SLOTS",
    "DENNO_CHAT_MAX_LINE_BYTES",
    // パス
    "DENNO_FLASH_DIR",
    "DENNO_STEER_RECIPE",
    // パス (info のキャッシュ根が読む)
    "HOME",
    // 起動時のログフィルタ (非 serve の全サブコマンドが試しに解析する)
    "RUST_LOG",
];

/// `DENNO_*` だけ (doctor の監査に載る)。
fn denno_vars() -> impl Iterator<Item = &'static str> {
    VARS.iter().copied().filter(|v| v.starts_with("DENNO_"))
}

// ---------------------------------------------------------------------------
// 補助
// ---------------------------------------------------------------------------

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
            "denno2984_{}_{}_{}_{}",
            tag,
            std::process::id(),
            n,
            nanos
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        TempDir { path }
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.path.join(name);
        std::fs::write(&p, bytes).expect("write file");
        p
    }

    fn as_path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// `denno` を最小 env で起動する。`env_clear` で親の `DENNO_*` を落とし、
/// `HOME` は存在しない一時パスに固定する (呼び出し側の envs が後勝ち)。
fn denno(envs: &[(&str, &str)], args: &[&str]) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_denno"));
    c.env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("HOME", "/nonexistent-denno2984-home");
    for (k, v) in envs {
        c.env(k, v);
    }
    c.args(args);
    c.output().expect("run denno")
}

fn stdout_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr_of(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// パニックの痕跡が無いこと。Rust の通常ビルドではパニック終了コードは 101。
fn assert_no_panic(out: &Output, ctx: &str) {
    let err = stderr_of(out);
    assert!(
        !err.contains("panicked at"),
        "{ctx}: stderr に panic がある:\n{err}"
    );
    assert!(
        !err.contains("note: run with `RUST_BACKTRACE=1`"),
        "{ctx}: stderr に panic のヒントがある:\n{err}"
    );
    assert_ne!(
        out.status.code(),
        Some(101),
        "{ctx}: 終了コード 101 (Rust パニック)。stderr:\n{err}"
    );
}

// ---------------------------------------------------------------------------
// 合成 GGUF (トークナイザ・メタデータだけ)
// ---------------------------------------------------------------------------

enum Kv<'a> {
    Str(&'a str),
    U32(u32),
    StrArr(&'a [String]),
    U32Arr(&'a [u32]),
}

fn w_str(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

const GT_U32: u32 = 4;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;
const T_F32: u32 = 0;

/// `(名前, 次元, 型 id, データ部オフセット)`
type TensorSpec = (&'static str, Vec<u64>, u32, u64);

fn gguf_bytes(kvs: &[(&str, Kv)], tensors: &[TensorSpec], data_len: u64) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend(0x4655_4747u32.to_le_bytes()); // "GGUF"
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend((kvs.len() as u64).to_le_bytes());

    for (k, v) in kvs {
        w_str(&mut b, k);
        match v {
            Kv::Str(s) => {
                b.extend(GT_STRING.to_le_bytes());
                w_str(&mut b, s);
            }
            Kv::U32(x) => {
                b.extend(GT_U32.to_le_bytes());
                b.extend(x.to_le_bytes());
            }
            Kv::StrArr(items) => {
                b.extend(GT_ARRAY.to_le_bytes());
                b.extend(GT_STRING.to_le_bytes());
                b.extend((items.len() as u64).to_le_bytes());
                for it in items.iter() {
                    w_str(&mut b, it);
                }
            }
            Kv::U32Arr(items) => {
                b.extend(GT_ARRAY.to_le_bytes());
                b.extend(GT_U32.to_le_bytes());
                b.extend((items.len() as u64).to_le_bytes());
                for it in items.iter() {
                    b.extend(it.to_le_bytes());
                }
            }
        }
    }

    for (name, dims, ty, off) in tensors {
        w_str(&mut b, name);
        b.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            b.extend(d.to_le_bytes());
        }
        b.extend(ty.to_le_bytes());
        b.extend(off.to_le_bytes());
    }

    let data_start = b.len().div_ceil(32) * 32;
    b.resize(data_start + data_len as usize, 0);
    b
}

/// GPT-2 / llama.cpp の byte → unicode 写像 (全 256 バイト)。
fn byte_level_map() -> Vec<char> {
    let mut bs: Vec<u32> = Vec::new();
    bs.extend(0x21u32..=0x7E);
    bs.extend(0xA1u32..=0xAD);
    bs.extend(0xAEu32..=0xFF);
    let mut cs: Vec<u32> = bs.clone();
    let mut n = 0u32;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = vec![' '; 256];
    for i in 0..bs.len() {
        map[bs[i] as usize] = char::from_u32(cs[i]).expect("mapped char");
    }
    map
}

fn bl(s: &str, map: &[char]) -> String {
    s.as_bytes().iter().map(|&b| map[b as usize]).collect()
}

/// `hi` を 1 バイト 1 トークンで表すトークナイザ GGUF。
/// `data_len` はテンソル `token_embd.weight` (8x4 F32 = 128 バイト) の実データ量。
/// 0 なら「テンソルを宣言するがデータを置かない」= レイアウト不正。
fn tokenizer_gguf(data_len: u64) -> Vec<u8> {
    let map = byte_level_map();
    let tokens = vec!["<|im_end|>".to_string(), bl("h", &map), bl("i", &map)];
    let types = vec![3u32, 1, 1];
    let merges: Vec<String> = Vec::new();
    let kvs: Vec<(&str, Kv)> = vec![
        ("general.architecture", Kv::Str("qwen4exp")),
        ("tokenizer.ggml.model", Kv::Str("gpt2")),
        ("tokenizer.ggml.pre", Kv::Str("qwen35")),
        ("tokenizer.ggml.tokens", Kv::StrArr(&tokens)),
        ("tokenizer.ggml.merges", Kv::StrArr(&merges)),
        ("tokenizer.ggml.token_type", Kv::U32Arr(&types)),
        ("tokenizer.ggml.bos_token_id", Kv::U32(0)),
        ("tokenizer.ggml.eos_token_id", Kv::U32(1)),
    ];
    let tensors: Vec<TensorSpec> = vec![("token_embd.weight", vec![8, 4], T_F32, 0)];
    gguf_bytes(&kvs, &tensors, data_len)
}

fn tokenize_args(dir: &Path) -> Vec<String> {
    vec![
        "tokenize".to_string(),
        "--dir".to_string(),
        dir.display().to_string(),
        "--text".to_string(),
        "hi".to_string(),
        "--json".to_string(),
    ]
}

// ---------------------------------------------------------------------------
// 1. --help は env 不変
// ---------------------------------------------------------------------------

#[test]
fn help_is_env_invariant() {
    let base = denno(&[], &["--help"]);
    assert_no_panic(&base, "--help baseline");
    assert!(base.status.success(), "--help baseline failed");
    let want = stdout_of(&base);
    assert!(!want.is_empty(), "--help baseline is empty");

    for var in VARS {
        for val in VALUES {
            let ctx = format!("--help {var}={val:?}");
            let out = denno(&[(var, val)], &["--help"]);
            assert_no_panic(&out, &ctx);
            assert_eq!(out.status.code(), Some(0), "{ctx}: exit code");
            assert_eq!(stdout_of(&out), want, "{ctx}: stdout が baseline と違う");
            assert!(
                stderr_of(&out).is_empty(),
                "{ctx}: stderr が空でない: {}",
                stderr_of(&out)
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 2. doctor は DENNO_* を文字列のまま監査に載せる
// ---------------------------------------------------------------------------

fn doctor_json(envs: &[(&str, &str)], ctx: &str) -> serde_json::Value {
    let out = denno(envs, &["doctor", "--json"]);
    assert_no_panic(&out, ctx);
    assert_eq!(
        out.status.code(),
        Some(0),
        "{ctx}: doctor が失敗: {}",
        stderr_of(&out)
    );
    serde_json::from_str(&stdout_of(&out)).expect("doctor --json は JSON 1 個")
}

#[test]
fn doctor_echoes_extreme_values_verbatim() {
    for var in denno_vars() {
        for val in VALUES {
            let ctx = format!("doctor {var}={val:?}");
            let v = doctor_json(&[(var, val)], &ctx);
            let entries = v["env"]["entries"].as_array().expect("env.entries 配列");
            let hit = entries
                .iter()
                .find(|e| e["key"] == var)
                .unwrap_or_else(|| panic!("{ctx}: env.entries に {var} が無い"));
            // 真偽値 / 数値に変換しないので、極端な値も 1 バイトも変わらず載る。
            assert_eq!(hit["value"], val, "{ctx}: 値が化けた");
            assert_eq!(hit["redacted"], false, "{ctx}: 秘密でないのに伏せた");
        }
    }
}

#[test]
fn doctor_redacts_secret_env_for_every_value_shape() {
    for val in VALUES {
        let ctx = format!("doctor DENNO_API_KEY={val:?}");
        let v = doctor_json(&[("DENNO_API_KEY", val)], &ctx);
        let entries = v["env"]["entries"].as_array().expect("env.entries 配列");
        let hit = entries
            .iter()
            .find(|e| e["key"] == "DENNO_API_KEY")
            .unwrap_or_else(|| panic!("{ctx}: env.entries に DENNO_API_KEY が無い"));
        assert_eq!(hit["value"], "<redacted>", "{ctx}: 秘密値が漏れた");
        assert_eq!(hit["redacted"], true, "{ctx}: redacted フラグが false");
        let text = serde_json::to_string(&v).expect("serialize");
        assert!(
            !text.contains(&format!("\"value\":{val:?}")),
            "{ctx}: 生値が JSON のどこかに出た"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. info のパス解決は極端な値でもパニックしない
// ---------------------------------------------------------------------------

#[test]
fn info_path_env_fails_cleanly() {
    let repo = "definitely-not-cached-2984";
    for var in [
        "HOME",
        "USERPROFILE",
        "DENNO_FLASH_DIR",
        "DENNO_STEER_RECIPE",
    ] {
        for val in VALUES {
            let ctx = format!("info {var}={val:?}");
            let out = denno(&[(var, val)], &["info", repo]);
            assert_no_panic(&out, &ctx);
            // 解決できない repo は anyhow の Err = 終了コード 1。
            assert_eq!(out.status.code(), Some(1), "{ctx}: exit code");
            let err = stderr_of(&out);
            assert!(
                err.contains("not cached"),
                "{ctx}: 理由が「not cached」でない: {err}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 4. tokenize のディレクトリ欠けは env に依存せず終了コード 3
// ---------------------------------------------------------------------------

#[test]
fn tokenize_missing_dir_is_exit_3_for_every_env() {
    for var in VARS {
        for val in VALUES {
            let ctx = format!("tokenize {var}={val:?}");
            let out = denno(
                &[(var, val)],
                &[
                    "tokenize",
                    "--dir",
                    "/nonexistent-denno2984",
                    "--text",
                    "hi",
                ],
            );
            assert_no_panic(&out, &ctx);
            assert_eq!(out.status.code(), Some(3), "{ctx}: exit code");
            let err = stderr_of(&out);
            assert!(
                err.starts_with("denno tokenize: "),
                "{ctx}: stderr の形が違う: {err}"
            );
            assert_eq!(out.stdout.len(), 0, "{ctx}: 失敗なのに stdout がある");
        }
    }
}

// ---------------------------------------------------------------------------
// 5. DENNO_GGUF_VALIDATE_LAYOUT の真偽表
// ---------------------------------------------------------------------------

#[test]
fn tokenize_layout_gate_truth_table() {
    let bad = TempDir::new("bad");
    bad.write("m.gguf", &tokenizer_gguf(0));
    let good = TempDir::new("good");
    good.write("m.gguf", &tokenizer_gguf(128));

    // 未設定は off = レイアウト不正でも開ける。
    let args = tokenize_args(bad.as_path());
    let argv: Vec<&str> = args.iter().map(String::as_str).collect();
    let out = denno(&[], &argv);
    assert_no_panic(&out, "tokenize unset");
    assert_eq!(
        out.status.code(),
        Some(0),
        "unset: 既定 off のはず: {}",
        stderr_of(&out)
    );

    for val in VALUES {
        // 不正レイアウト: "0" のときだけ off で成功、それ以外は on で終了コード 3。
        let ctx = format!("bad layout DENNO_GGUF_VALIDATE_LAYOUT={val:?}");
        let out = denno(&[("DENNO_GGUF_VALIDATE_LAYOUT", val)], &argv);
        assert_no_panic(&out, &ctx);
        if val == "0" {
            assert_eq!(out.status.code(), Some(0), "{ctx}: \"0\" は off のはず");
        } else {
            assert_eq!(out.status.code(), Some(3), "{ctx}: on なら終了コード 3");
            let err = stderr_of(&out);
            assert!(
                err.starts_with("denno tokenize: GGUF を開けない: ")
                    && err.contains("データがファイル終端を超過"),
                "{ctx}: レイアウト検査のエラーでない: {err}"
            );
        }

        // 正しいレイアウト: on でも off でも成功し、出力は同じ。
        let gargs = tokenize_args(good.as_path());
        let gargv: Vec<&str> = gargs.iter().map(String::as_str).collect();
        let ctx = format!("good layout DENNO_GGUF_VALIDATE_LAYOUT={val:?}");
        let out = denno(&[("DENNO_GGUF_VALIDATE_LAYOUT", val)], &gargv);
        assert_no_panic(&out, &ctx);
        assert_eq!(
            out.status.code(),
            Some(0),
            "{ctx}: 正しい GGUF は常に成功: {}",
            stderr_of(&out)
        );
        let v: serde_json::Value =
            serde_json::from_str(&stdout_of(&out)).expect("tokenize --json は JSON 1 個");
        assert_eq!(v["token_count"], 2, "{ctx}: hi は 2 トークン");
    }
}

// ---------------------------------------------------------------------------
// 6. 無関係な env は tokenize の出力を変えない
// ---------------------------------------------------------------------------

#[test]
fn tokenize_output_ignores_unrelated_env() {
    let td = TempDir::new("ignore");
    td.write("m.gguf", &tokenizer_gguf(128));
    let args = tokenize_args(td.as_path());
    let argv: Vec<&str> = args.iter().map(String::as_str).collect();

    let base = denno(&[], &argv);
    assert_no_panic(&base, "tokenize baseline");
    assert_eq!(
        base.status.code(),
        Some(0),
        "baseline: {}",
        stderr_of(&base)
    );
    let want = stdout_of(&base);

    for var in [
        "DENNO_TELEMETRY",
        "DENNO_FLASH_PORT",
        "DENNO_KV_SLOTS",
        "DENNO_CHAT_MAX_LINE_BYTES",
        "DENNO_FLASH_DIR",
        "DENNO_STEER_RECIPE",
        "DENNO_GGUF_MADV_HINT",
        "RUST_LOG",
        "HOME",
    ] {
        for val in VALUES {
            let ctx = format!("tokenize {var}={val:?}");
            let out = denno(&[(var, val)], &argv);
            assert_no_panic(&out, &ctx);
            assert_eq!(out.status.code(), Some(0), "{ctx}: {}", stderr_of(&out));
            assert_eq!(stdout_of(&out), want, "{ctx}: 出力が baseline と違う");
        }
    }
}
