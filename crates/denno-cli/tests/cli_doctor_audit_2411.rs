//! task 2411: `denno doctor` の診断精度・env 伏せ字・非 TTY/JSON 契約の監査。
//!
//! 実バイナリ (`CARGO_BIN_EXE_denno`) を最小 env で起動し、GPU もネットワークも
//! 使わずに次を確かめる:
//!
//! 1. `doctor --json` は単一の妥当な JSON で、トップレベルのキー順と全階層の
//!    キー列が 2 回実行で一致する (決定的)。env entry は key 昇順。
//! 2. テキスト出力と JSON が同じ事実を出す: セクション見出し、CPU/メモリ/
//!    ディスク/fd/モデルの値、env の伏せ字、推奨の本数。
//! 3. 秘密名は接尾辞付き (`*_KEY_FILE` など) とハイフン入り (`X-API-KEY`) も
//!    伏せ、非秘密の許可名 (`DENNO_FLASH_MAX_TOKENS` 等) は値を出す。
//!    生値は stdout / stderr / テキストのどこにも現れない。
//! 4. 制御文字を含む env **key** でもテキストが 1 変数 1 行を保つ (JSON は生の
//!    まま)。値の改行だけを潰して key を素通しすると行が割れる。
//! 5. `nvidia-smi` / `ldconfig` などの外部ツールが PATH に無い (または偽物だけ
//!    ある) 環境でも panic せず、外部ツールを起動しない。GPU 検出値は
//!    「実在するパス」か null のどちらかで、捏造しない。
//!
//! GPU の有無はホスト依存なので、値の有無ではなく JSON とテキストの一致、
//! および型・実在性だけを見る。

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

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
            "denno2411_{}_{}_{}_{}",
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

    fn as_str(&self) -> &str {
        self.path.to_str().expect("temp dir path is UTF-8")
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn os(v: &str) -> OsString {
    OsString::from(v)
}

/// `denno` を `dir` で最小 env 起動する。`env_clear` でホストの `DENNO_*` と
/// `LD_LIBRARY_PATH` を落とし、出力が親プロセスの env に左右されないようにする。
fn denno_in(dir: &Path, envs: &[(&str, OsString)], args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.current_dir(dir);
    cmd.env_clear();
    cmd.env("PATH", "/usr/bin:/bin");
    for (k, v) in envs {
        cmd.env(k, v);
    }
    cmd.args(args);
    cmd.output().expect("spawn denno")
}

fn denno(envs: &[(&str, OsString)], args: &[&str]) -> Output {
    let td = TempDir::new("cwd");
    denno_in(td.as_path(), envs, args)
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).to_string()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

fn parse_json(o: &Output) -> serde_json::Value {
    let s = stdout(o);
    serde_json::from_str(&s).unwrap_or_else(|e| {
        panic!(
            "stdout is not a single JSON document: {e}\n--- stdout ---\n{s}\n--- stderr ---\n{}",
            stderr(o)
        )
    })
}

fn assert_clean_success(o: &Output) {
    let err = stderr(o);
    assert_eq!(o.status.code(), Some(0), "stderr:\n{err}");
    assert!(!err.contains("panicked at"), "denno panicked:\n{err}");
    assert!(err.is_empty(), "unexpected stderr:\n{err}");
}

fn assert_text_is_plain(t: &str) {
    assert!(!t.contains('\r'), "CR in non-TTY text output:\n{t}");
    assert!(!t.contains("\u{1b}["), "ANSI escape in text output:\n{t}");
    assert!(t.ends_with('\n'), "text output does not end with a newline");
}

/// `"key":` の出現順を出力テキストから取り出す。文字列値の中は見ない。
/// キーは `[A-Za-z0-9_]+` だけを想定する (doctor の JSON はすべて該当)。
fn key_order(raw: &str) -> Vec<String> {
    let b = raw.as_bytes();
    let mut out: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < b.len() {
        if b[i] != b'"' {
            i += 1;
            continue;
        }
        // 文字列を 1 本読み、直後の非空白が ':' ならキーとみなす。
        let start = i + 1;
        let mut j = start;
        let mut esc = false;
        while j < b.len() {
            let c = b[j];
            if esc {
                esc = false;
            } else if c == b'\\' {
                esc = true;
            } else if c == b'"' {
                break;
            }
            j += 1;
        }
        let token = &raw[start..j.min(raw.len())];
        let mut k = j + 1;
        while k < b.len() && (b[k] as char).is_ascii_whitespace() {
            k += 1;
        }
        if k < b.len() && b[k] == b':' && !token.is_empty() {
            out.push(token.to_string());
        }
        i = j + 1;
    }
    out
}

/// ルート直下 (depth 1) のキーだけを出現順に返す。
fn top_level_key_order(raw: &str) -> Vec<String> {
    let b = raw.as_bytes();
    let mut out: Vec<String> = Vec::new();
    let mut depth = 0i32;
    let mut i = 0usize;
    while i < b.len() {
        match b[i] {
            b'"' => {
                let start = i + 1;
                let mut j = start;
                let mut esc = false;
                while j < b.len() {
                    let c = b[j];
                    if esc {
                        esc = false;
                    } else if c == b'\\' {
                        esc = true;
                    } else if c == b'"' {
                        break;
                    }
                    j += 1;
                }
                let mut k = j + 1;
                while k < b.len() && (b[k] as char).is_ascii_whitespace() {
                    k += 1;
                }
                if depth == 1 && k < b.len() && b[k] == b':' {
                    out.push(raw[start..j.min(raw.len())].to_string());
                }
                i = j + 1;
            }
            b'{' | b'[' => {
                depth += 1;
                i += 1;
            }
            b'}' | b']' => {
                depth -= 1;
                i += 1;
            }
            _ => i += 1,
        }
    }
    out
}

/// env 一覧を key → (value, redacted) にする。
fn env_entries(v: &serde_json::Value) -> BTreeMap<String, (String, bool)> {
    let mut out = BTreeMap::new();
    for e in v["env"]["entries"]
        .as_array()
        .unwrap_or_else(|| panic!("env.entries not array: {}", v["env"]))
    {
        let key = e["key"].as_str().expect("key string").to_string();
        let value = e["value"].as_str().expect("value string").to_string();
        let redacted = e["redacted"].as_bool().expect("redacted bool");
        assert!(
            out.insert(key.clone(), (value, redacted)).is_none(),
            "duplicate env key {key}"
        );
    }
    out
}

fn redacted_keys(v: &serde_json::Value) -> Vec<String> {
    v["env"]["redacted_keys"]
        .as_array()
        .expect("redacted_keys array")
        .iter()
        .map(|x| x.as_str().expect("redacted key string").to_string())
        .collect()
}

/// テキスト出力の env 行 (`  KEY=VALUE...`) を key → 行本文にする。
/// 制御文字を含む key が行を割っていないかを見るため、行頭の `  ` だけを剥がす。
fn text_env_lines(t: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for line in t.lines() {
        let Some(rest) = line.strip_prefix("  DENNO_") else {
            continue;
        };
        let Some((key, value)) = rest.split_once('=') else {
            continue;
        };
        out.insert(format!("DENNO_{key}"), value.to_string());
    }
    out
}

fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

/// `DENNO_FLASH_MAX_TOKENS` は `*TOKEN*` 規約の例外 (公開してよい数値)。
const VISIBLE_ENVS: [(&str, &str); 4] = [
    ("DENNO_FLASH_MAX_TOKENS", "512"),
    ("DENNO_MAX_TOKENS", "256"),
    ("DENNO_KEYRING_DIR", "/var/lib/denno-keys"),
    ("DENNO_MONKEY_PATH", "/opt/monkey"),
];

/// 秘密名 + 一意な sentinel。接尾辞付きとハイフン入りを含む。
/// sentinel 同士が部分文字列にならないよう、短い別名にしてある。
const SECRET_ENVS: [(&str, &str); 12] = [
    ("DENNO_API_KEY", "s2411-tok-api"),
    ("DENNO_API_KEYS", "s2411-akeys-a,s2411-akeys-b"),
    ("DENNO_HF_TOKEN", "s2411-htok"),
    ("DENNO_DB_PASSWORD", "s2411-dbpw"),
    ("DENNO_CLIENT_SECRET", "s2411-csec"),
    ("DENNO_WEBHOOK_KEY", "s2411-whk"),
    ("DENNO_WEBHOOK_KEY_FILE", "s2411-whkf"),
    ("DENNO_CUSTOM_SUFFIX_KEY", "s2411-csk"),
    ("DENNO_API-KEY", "s2411-hyapi"),
    ("DENNO_X-API-KEY", "s2411-hyxapi"),
    ("DENNO_DB-PASSWORD", "s2411-hydb"),
    ("DENNO_X-SECRET-TOKEN", "s2411-hysec"),
];

fn synthetic_env() -> Vec<(&'static str, OsString)> {
    let mut v: Vec<(&'static str, OsString)> =
        SECRET_ENVS.iter().map(|(k, val)| (*k, os(val))).collect();
    v.extend(VISIBLE_ENVS.iter().map(|(k, val)| (*k, os(val))));
    v.push(("DENNO_FLASH_PORT", os("18098")));
    v
}

// ---------------------------------------------------------------------------
// 1. JSON 契約と決定性
// ---------------------------------------------------------------------------

#[test]
fn json_contract_is_valid_and_deterministic() {
    let envs = synthetic_env();
    let td = TempDir::new("json");
    let first = denno_in(td.as_path(), &envs, &["doctor", "--json"]);
    let second = denno_in(td.as_path(), &envs, &["doctor", "--json"]);
    assert_clean_success(&first);
    assert_clean_success(&second);

    let v = parse_json(&first);
    let w = parse_json(&second);

    // トップレベルのキー順は構造体の定義順で固定 (並べ替えは自動化側の破壊)。
    let want_top = [
        "cpu",
        "memory",
        "gpu",
        "model",
        "disk",
        "fd_limits",
        "env",
        "recommendations",
    ];
    let raw1 = stdout(&first);
    let raw2 = stdout(&second);
    assert_eq!(
        top_level_key_order(&raw1),
        want_top.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        "top-level key order changed:\n{raw1}"
    );
    let order1 = key_order(&raw1);
    let order2 = key_order(&raw2);
    assert_eq!(order1, order2, "key order is not deterministic");

    // 2 回の実行でキー集合が完全一致する。
    let keys = |x: &serde_json::Value| -> BTreeMap<String, ()> {
        let mut m = BTreeMap::new();
        collect_keys(x, "", &mut m);
        m
    };
    assert_eq!(keys(&v), keys(&w), "key sets differ between runs");

    // env は key 昇順で、合成 env の全キーが 1 回ずつ載る。
    let entry_keys: Vec<String> = v["env"]["entries"]
        .as_array()
        .expect("entries")
        .iter()
        .map(|e| e["key"].as_str().expect("key").to_string())
        .collect();
    let mut sorted = entry_keys.clone();
    sorted.sort();
    assert_eq!(entry_keys, sorted, "env entries are not sorted");
    assert_eq!(entry_keys.len(), synthetic_env().len(), "{entry_keys:?}");

    // JSON は単一ドキュメント + 末尾改行 1 個。CR は入らない。
    assert!(raw1.ends_with("}\n"), "missing trailing newline");
    assert!(!raw1.contains('\r'), "CR in JSON output");
}

/// 再帰的にキーのパスを集める (値は見ない)。
fn collect_keys(v: &serde_json::Value, prefix: &str, out: &mut BTreeMap<String, ()>) {
    match v {
        serde_json::Value::Object(m) => {
            for (k, x) in m {
                let p = format!("{prefix}/{k}");
                out.insert(p.clone(), ());
                collect_keys(x, &p, out);
            }
        }
        serde_json::Value::Array(a) => {
            // 配列要素の構造は先頭だけで代表させる (空配列もある)。
            if let Some(first) = a.first() {
                collect_keys(first, &format!("{prefix}[]"), out);
            }
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// 2. テキストと JSON の一致
// ---------------------------------------------------------------------------

#[test]
fn text_matches_json_for_every_section() {
    let model = TempDir::new("model");
    model.write("m-00001-of-00002.gguf", b"abc");
    model.write("m-00002-of-00002.gguf", b"de");
    let envs = synthetic_env();
    let args_json = ["doctor", "--json", "--dir", model.as_str()];
    let args_text = ["doctor", "--dir", model.as_str()];

    let oj = denno(&envs, &args_json);
    let ot = denno(&envs, &args_text);
    assert_clean_success(&oj);
    assert_clean_success(&ot);
    let v = parse_json(&oj);
    let t = stdout(&ot);
    assert_text_is_plain(&t);

    // セクション見出しの並びは固定。
    let headers: Vec<&str> = t
        .lines()
        .filter(|l| l.starts_with('[') && l.ends_with(']'))
        .collect();
    assert_eq!(
        headers,
        vec![
            "[CPU]",
            "[メモリ]",
            "[ディスク]",
            "[ファイル記述子]",
            "[GPU]",
            "[モデル]",
            "[環境変数 (DENNO_*)]",
            "[推奨]",
        ],
        "text sections changed:\n{t}"
    );

    // CPU
    assert_eq!(
        v["cpu"]["arch"].as_str().expect("arch"),
        std::env::consts::ARCH
    );
    assert!(t.contains(&format!(
        "arch            {}",
        v["cpu"]["arch"].as_str().unwrap()
    )));
    let cores = v["cpu"]["logical_cores"].as_u64().expect("cores");
    assert!(
        t.contains(&format!("論理コア        {cores}")),
        "logical cores mismatch:\n{t}"
    );

    // メモリ: JSON のバイト数とテキストの GiB 表記が同じ値から作られる。
    // `total_bytes` は 2 回の起動で変わらないので厳密に一致させる。
    // `available_bytes` は起動のたびに取り直す値なので、テキストと JSON を
    // 別プロセスで走らせるこのテストでは、負荷時に 2 回の観測の間で動く
    // (テキスト側は 0.1 GiB 丸め)。形が同じであること + 丸め幅に観測ずれを
    // 足した範囲で照合する。
    match v["memory"]["total_bytes"].as_u64() {
        Some(b) => assert!(
            t.contains(&format!("搭載            {}", gib(b))),
            "memory.total_bytes mismatch ({}):\n{t}",
            gib(b)
        ),
        None => assert!(t.contains("(不明)"), "{t}"),
    }
    match v["memory"]["available_bytes"].as_u64() {
        Some(b) => {
            let prefix = "空き (available) ";
            let line = t
                .lines()
                .map(|l| l.trim_start())
                .find(|l| l.starts_with(prefix))
                .unwrap_or_else(|| panic!("memory.available_bytes の行が無い:\n{t}"));
            let shown: f64 = line[prefix.len()..]
                .trim_end_matches(" GiB")
                .parse()
                .unwrap_or_else(|_| panic!("memory.available_bytes の書式が違う: {line:?}"));
            let want = b as f64 / (1024.0 * 1024.0 * 1024.0);
            assert!(
                (shown - want).abs() <= 1.0,
                "memory.available_bytes mismatch (json {want:.1} GiB, text {shown:.1} GiB):\n{t}"
            );
        }
        None => assert!(t.contains("(不明)"), "{t}"),
    }

    // ディスク
    assert_eq!(v["disk"]["path"].as_str().expect("path"), model.as_str());
    assert!(t.contains(&format!("path            {}", model.as_str())));
    if let Some(b) = v["disk"]["total_bytes"].as_u64() {
        assert!(t.contains(&format!("合計            {}", gib(b))), "{t}");
    }
    if let Some(b) = v["disk"]["available_bytes"].as_u64() {
        assert!(t.contains(&format!("空き            {}", gib(b))), "{t}");
    }

    // fd 上限: 数値 / 無制限 / 不明 を JSON のフラグどおりに出す。
    let fd_line = |soft: bool| -> String {
        let (num, unl) = if soft {
            ("soft", "soft_unlimited")
        } else {
            ("hard", "hard_unlimited")
        };
        match v["fd_limits"][num].as_u64() {
            Some(n) => n.to_string(),
            None if v["fd_limits"][unl].as_bool().expect("unlimited bool") => {
                "(無制限)".to_string()
            }
            None => "(不明)".to_string(),
        }
    };
    assert!(
        t.contains(&format!("上限 (soft)     {}", fd_line(true))),
        "fd soft mismatch:\n{t}"
    );
    assert!(
        t.contains(&format!("上限 (hard)     {}", fd_line(false))),
        "fd hard mismatch:\n{t}"
    );

    // GPU: JSON がパスを持つならテキストにも同じパス、null なら (無し)。
    for (key, label) in [
        ("cuda_driver", "CUDA driver     "),
        ("nvidia_kernel_driver", "NVIDIA kernel   "),
        ("level_zero_loader", "Level Zero      "),
    ] {
        match v["gpu"][key].as_str() {
            Some(s) => assert!(
                t.contains(&format!("{label}{s}")),
                "gpu.{key} missing from text:\n{t}"
            ),
            None => assert!(
                t.contains(&format!("{label}(無し)")),
                "gpu.{key}=null but text does not say (無し):\n{t}"
            ),
        }
    }
    if let Some(s) = v["gpu"]["level_zero_intel_driver"].as_str() {
        assert!(t.contains(s), "intel L0 driver missing from text:\n{t}");
    }

    // モデル: 2/2 揃いなので OK。合計サイズは JSON の total_bytes から。
    assert_eq!(v["model"]["dir"].as_str().expect("dir"), model.as_str());
    assert_eq!(v["model"]["ok"], true, "{}", v["model"]);
    assert!(t.contains(&format!("シャード        {}/2 本", 2)), "{t}");
    assert!(
        t.contains(&format!(
            "合計サイズ      {}",
            gib(v["model"]["total_bytes"].as_u64().expect("model bytes"))
        )),
        "model size mismatch:\n{t}"
    );
    assert!(t.contains("状態            OK"), "{t}");

    // 推奨: JSON の本数とテキストの `  - ` 行が一致する。
    let recs = v["recommendations"].as_array().expect("recs");
    let bullets = t.lines().filter(|l| l.starts_with("  - ")).count();
    assert_eq!(bullets, recs.len(), "recommendation count mismatch:\n{t}");
    for r in recs {
        let line = r.as_str().expect("rec string");
        assert!(t.contains(line), "recommendation missing from text: {line}");
    }
}

// ---------------------------------------------------------------------------
// 3. 伏せ字 (接尾辞・ハイフン) と非秘密の可視性
// ---------------------------------------------------------------------------

#[test]
fn secrets_with_suffixes_and_hyphens_are_redacted() {
    let envs = synthetic_env();
    let oj = denno(&envs, &["doctor", "--json"]);
    let ot = denno(&envs, &["doctor"]);
    assert_clean_success(&oj);
    assert_clean_success(&ot);

    let raw_out = stdout(&oj);
    let raw_err = stderr(&oj);
    let t = stdout(&ot);
    for (name, sentinel) in SECRET_ENVS {
        assert!(
            !raw_out.contains(sentinel),
            "{name} leaked to stdout:\n{raw_out}"
        );
        assert!(!raw_err.contains(sentinel), "{name} leaked to stderr");
        assert!(!t.contains(sentinel), "{name} leaked to text:\n{t}");
    }

    let v = parse_json(&oj);
    let entries = env_entries(&v);
    for (name, _) in SECRET_ENVS {
        let (value, redacted) = entries
            .get(name)
            .unwrap_or_else(|| panic!("{name} missing from env list: {entries:?}"));
        assert_eq!(value, "<redacted>", "{name} value not redacted");
        assert!(*redacted, "{name} redacted=false");
    }

    // redacted_keys は entries の redacted=true と完全一致 (昇順)。
    let mut want: Vec<String> = entries
        .iter()
        .filter(|(_, (_, r))| *r)
        .map(|(k, _)| k.clone())
        .collect();
    want.sort();
    assert_eq!(redacted_keys(&v), want, "redacted_keys mismatch");

    // テキスト側: 各行が <redacted> + 注記になっている。
    let lines = text_env_lines(&t);
    for (name, _) in SECRET_ENVS {
        let line = lines
            .get(name)
            .unwrap_or_else(|| panic!("{name} missing from text env lines:\n{t}"));
        assert!(
            line.starts_with("<redacted>") && line.contains("(値は非表示)"),
            "{name} text line: {line}"
        );
    }
    let marked = t.matches("(値は非表示)").count();
    assert_eq!(marked, SECRET_ENVS.len(), "redaction marks:\n{t}");
}

#[test]
fn non_secret_names_keep_their_values() {
    let envs = synthetic_env();
    let oj = denno(&envs, &["doctor", "--json"]);
    let ot = denno(&envs, &["doctor"]);
    assert_clean_success(&oj);
    assert_clean_success(&ot);
    let v = parse_json(&oj);
    let entries = env_entries(&v);
    let t = stdout(&ot);
    let lines = text_env_lines(&t);

    for (name, want) in VISIBLE_ENVS {
        let (value, redacted) = entries
            .get(name)
            .unwrap_or_else(|| panic!("{name} missing: {entries:?}"));
        assert_eq!(value, want, "{name} value");
        assert!(!redacted, "{name} was redacted");
        let line = lines
            .get(name)
            .unwrap_or_else(|| panic!("{name} missing from text:\n{t}"));
        assert!(
            line.starts_with(want) && !line.contains("(値は非表示)"),
            "{name} text line: {line}"
        );
    }
    assert_eq!(
        entries.get("DENNO_FLASH_PORT").map(|(v, _)| v.as_str()),
        Some("18098"),
        "port entry"
    );
}

// ---------------------------------------------------------------------------
// 4. 制御文字を含む env key でもテキストが割れない
// ---------------------------------------------------------------------------

#[test]
fn control_chars_in_env_key_do_not_break_text_lines() {
    let envs: Vec<(&str, OsString)> = vec![
        ("DENNO_A\nINJECT", os("v1")),
        ("DENNO_B\tTAB", os("v2")),
        ("DENNO_OK", os("v3")),
    ];
    let oj = denno(&envs, &["doctor", "--json"]);
    let ot = denno(&envs, &["doctor"]);
    assert_clean_success(&oj);
    assert_clean_success(&ot);
    let v = parse_json(&oj);
    // JSON 側の key は生のまま (加工は表示だけ)。
    let keys: Vec<String> = v["env"]["entries"]
        .as_array()
        .expect("entries")
        .iter()
        .map(|e| e["key"].as_str().expect("key").to_string())
        .collect();
    assert_eq!(keys, vec!["DENNO_A\nINJECT", "DENNO_B\tTAB", "DENNO_OK"]);

    let t = stdout(&ot);
    assert_text_is_plain(&t);
    let env_lines: Vec<&str> = t
        .lines()
        .filter(|l| l.trim_start().starts_with("DENNO_"))
        .collect();
    assert_eq!(
        env_lines.len(),
        3,
        "control chars in a key split text lines:\n{t}"
    );
    let lines = text_env_lines(&t);
    assert_eq!(
        lines.get("DENNO_A INJECT").map(String::as_str),
        Some("v1"),
        "key newline not sanitized:\n{t}"
    );
    assert_eq!(
        lines.get("DENNO_B TAB").map(String::as_str),
        Some("v2"),
        "key tab not sanitized:\n{t}"
    );
    assert_eq!(lines.get("DENNO_OK").map(String::as_str), Some("v3"));
    assert!(
        !t.lines().any(|l| l == "INJECT=v1"),
        "value/key forged a line:\n{t}"
    );
}

// ---------------------------------------------------------------------------
// 5. 外部ツール / GPU が無い環境
// ---------------------------------------------------------------------------

#[cfg(unix)]
#[test]
fn no_optional_tools_are_invoked_and_gpu_values_are_real() {
    use std::os::unix::fs::PermissionsExt;

    let td = TempDir::new("notools");
    let bin = td.as_path().join("bin");
    std::fs::create_dir_all(&bin).expect("bin dir");
    let marker = td.as_path().join("invoked.txt");
    // doctor が起動してはいけない外部コマンドの偽物。実行されたら marker を書く。
    for tool in ["nvidia-smi", "ldconfig", "lspci", "nvcc", "ptxas", "lsmod"] {
        let p = bin.join(tool);
        std::fs::write(
            &p,
            format!(
                "#!/bin/sh\necho {} >> {}\nexit 0\n",
                tool,
                marker.to_str().expect("marker path")
            ),
        )
        .expect("write fake tool");
        let mut perm = std::fs::metadata(&p).expect("stat").permissions();
        perm.set_mode(0o755);
        std::fs::set_permissions(&p, perm).expect("chmod");
    }

    // PATH には偽物だけ。LD_LIBRARY_PATH は存在しないディレクトリ。
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_denno"));
    cmd.current_dir(td.as_path());
    cmd.env_clear();
    cmd.env("PATH", &bin);
    cmd.env("LD_LIBRARY_PATH", "/nonexistent-denno2411-lib");
    cmd.args(["doctor", "--json"]);
    let o = cmd.output().expect("spawn denno");
    assert_clean_success(&o);

    let v = parse_json(&o);
    // GPU のパスは「実在するファイル」か null。捏造した文字列は入れない。
    for key in [
        "cuda_driver",
        "level_zero_loader",
        "level_zero_intel_driver",
    ] {
        match v["gpu"][key].as_str() {
            Some(p) => assert!(
                Path::new(p).is_file(),
                "gpu.{key} points to a non-existent path: {p}"
            ),
            None => {}
        }
    }
    assert!(v["gpu"]["gpu_devices"].is_array());
    assert!(
        v["gpu"]["nvidia_kernel_driver"].is_string() || v["gpu"]["nvidia_kernel_driver"].is_null()
    );

    // 外部ツールは 1 回も起動していない (診断は /proc とライブラリ探索だけ)。
    assert!(
        !marker.exists(),
        "doctor invoked an external tool:\n{}",
        std::fs::read_to_string(&marker).unwrap_or_default()
    );
}

#[test]
fn empty_env_reports_no_denno_vars() {
    let oj = denno(&[], &["doctor", "--json"]);
    let ot = denno(&[], &["doctor"]);
    assert_clean_success(&oj);
    assert_clean_success(&ot);
    let v = parse_json(&oj);
    assert_eq!(v["env"]["entries"].as_array().map(Vec::len), Some(0));
    assert_eq!(v["env"]["redacted_keys"].as_array().map(Vec::len), Some(0));
    let t = stdout(&ot);
    assert_text_is_plain(&t);
    assert!(
        t.contains("(DENNO_* は未設定)"),
        "empty env not reported:\n{t}"
    );
}
