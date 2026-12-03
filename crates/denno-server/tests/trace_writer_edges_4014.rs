//! task 4014: 推論イベントの JSONL トレースライタの境界不変条件。
//!
//! 対象: `denno_server::trace::TraceWriter` (serve 中にイベントを 1 行 1 JSON で
//! 追記するライタ)。実モデル / GPU / ネットワークは使わない。
//!
//! 固定する契約:
//! 1. 改行・NUL・引用符・バックスラッシュ・CJK・絵文字を含む文字列を書いても、
//!    各行は単一の有効な JSON オブジェクトで、フィールドが完全に往復する。
//! 2. 複数スレッドから同時に書いても、N 行が壊れず・混ざらず・全て有効。
//! 3. 親ディレクトリ無し / 親がファイル / 公開先がディレクトリ / 権限無し の
//!    パスは panic せず `Err` を返す。
//! 4. 設定された API キー・Bearer ヘッダ・資格情報形式の文字列は、出力ファイルに
//!    一切現れない (JSON は壊れない)。

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;

use denno_server::trace::TraceWriter;
use serde_json::{json, Value};

/// テスト用の一時ディレクトリ。Drop で中身ごと消す。
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "denno_trace_4014_{}_{}_{}",
            std::process::id(),
            tag,
            n
        ));
        fs::create_dir_all(&path).expect("temp dir");
        Self { path }
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        // 権限を戻してから消す (読み取り専用ディレクトリのテスト対策)。
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if let Ok(meta) = fs::metadata(&self.path) {
                let mut p = meta.permissions();
                p.set_mode(0o755);
                let _ = fs::set_permissions(&self.path, p);
            }
        }
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn read_lines(path: &Path) -> (String, Vec<String>) {
    let raw = fs::read(path).expect("trace file");
    let text = String::from_utf8(raw.clone()).expect("trace file is UTF-8");
    let lines: Vec<String> = text.lines().map(str::to_string).collect();
    (text, lines)
}

// ---------- 1. エスケープと往復 ----------

#[test]
fn hostile_strings_round_trip_as_single_line_json() {
    let td = TempDir::new("escape");
    let path = td.join("trace.jsonl");
    let writer = TraceWriter::open(&path).expect("open");

    let tricky = "a\nb\u{0}c\"d\\e 日本語 😀🚀";
    let event = json!({
        "kind": "token",
        "text": tricky,
        "nul": "\u{0}",
        "quote": "\"",
        "backslash": "\\",
        "cjk": "推論トレース",
        "emoji": "🧪🔬",
        "token": 12345u64,
        "n": 42,
    });
    writer.write_event(&event).expect("write");
    drop(writer);

    let raw = fs::read(&path).expect("read");
    assert!(
        !raw.contains(&0u8),
        "生の NUL バイトがファイルに残ってはいけない"
    );
    let (text, lines) = read_lines(&path);
    assert_eq!(lines.len(), 1, "1 イベントは 1 行: {text:?}");
    assert_eq!(text.matches('\n').count(), 1, "末尾の改行だけ");
    let parsed: Value = serde_json::from_str(&lines[0]).expect("valid JSON line");
    assert_eq!(parsed["text"], tricky);
    assert_eq!(parsed["nul"], "\u{0}");
    assert_eq!(parsed["quote"], "\"");
    assert_eq!(parsed["backslash"], "\\");
    assert_eq!(parsed["cjk"], "推論トレース");
    assert_eq!(parsed["emoji"], "🧪🔬");
    // 数値の `token` (トークン ID) は秘匿対象ではない。
    assert_eq!(parsed["token"], 12345u64);
    assert_eq!(parsed["n"], 42);
}

// ---------- 2. 並行書き込みの行混在無し ----------

#[test]
fn concurrent_writers_produce_intact_non_interleaved_lines() {
    let td = TempDir::new("concurrent");
    let path = td.join("trace.jsonl");
    let writer = Arc::new(TraceWriter::open(&path).expect("open"));

    const THREADS: u64 = 8;
    const PER_THREAD: u64 = 50;
    let mut handles = Vec::new();
    for t in 0..THREADS {
        let writer = Arc::clone(&writer);
        handles.push(thread::spawn(move || {
            for i in 0..PER_THREAD {
                let seq = t * PER_THREAD + i;
                writer
                    .write_event(&json!({
                        "seq": seq,
                        "thread": t,
                        "payload": format!("payload-{t}-{i}-日本語"),
                    }))
                    .expect("write");
            }
        }));
    }
    for h in handles {
        h.join().expect("thread");
    }
    drop(writer);

    let (text, lines) = read_lines(&path);
    let expected = (THREADS * PER_THREAD) as usize;
    assert_eq!(lines.len(), expected, "行数が一致しない: {text:?}");
    assert_eq!(text.matches('\n').count(), expected, "行ごとに改行 1 個");

    let mut seen = HashSet::new();
    for line in &lines {
        let v: Value = serde_json::from_str(line)
            .unwrap_or_else(|e| panic!("壊れた行 (インターリーブ): {e}: {line:?}"));
        let seq = v["seq"].as_u64().expect("seq");
        let t = v["thread"].as_u64().expect("thread");
        assert_eq!(seq / PER_THREAD, t, "seq と thread が食い違う: {line:?}");
        assert_eq!(
            v["payload"],
            format!("payload-{t}-{}-日本語", seq % PER_THREAD)
        );
        assert!(seen.insert(seq), "重複した seq: {seq}");
    }
    assert_eq!(seen.len(), expected);
}

// ---------- 3. 不正パスの graceful failure ----------

#[test]
fn unwritable_or_missing_paths_fail_without_panicking() {
    let td = TempDir::new("paths");

    // 親ディレクトリが存在しない (作らない契約)。
    let missing = td.join("no_such_parent/deeper/trace.jsonl");
    assert!(TraceWriter::open(&missing).is_err(), "親が無ければ Err");

    // 親が通常ファイル。
    let blocker = td.join("blocker");
    fs::write(&blocker, b"x").expect("write blocker");
    assert!(
        TraceWriter::open(blocker.join("trace.jsonl")).is_err(),
        "親がファイルなら Err"
    );

    // 公開先がディレクトリ。
    let as_dir = td.join("as_dir.jsonl");
    fs::create_dir(&as_dir).expect("mkdir");
    assert!(
        TraceWriter::open(&as_dir).is_err(),
        "公開先がディレクトリなら Err"
    );

    // 空パス。
    assert!(TraceWriter::open("").is_err(), "空パスは Err");

    // 書き込み権限の無いディレクトリ (Unix のみ意味を持つ)。
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let ro = td.join("readonly");
        fs::create_dir(&ro).expect("mkdir ro");
        fs::set_permissions(&ro, fs::Permissions::from_mode(0o555)).expect("chmod ro");
        let res = TraceWriter::open(ro.join("trace.jsonl"));
        fs::set_permissions(&ro, fs::Permissions::from_mode(0o755)).expect("restore ro");
        assert!(res.is_err(), "権限が無ければ Err");
    }
}

// ---------- 4. 資格情報の非漏洩 ----------

#[test]
fn configured_keys_and_bearer_tokens_never_reach_trace_file() {
    let td = TempDir::new("secrets");
    let path = td.join("trace.jsonl");

    let canary = "CANARY-4014-9f3b7d2e";
    let second = "CANARY-4014-second-key";
    let keys = format!("{canary}, {second}");
    let writer = TraceWriter::open_with_api_keys(&path, Some(&keys)).expect("open with api keys");

    writer
        .write_event(&json!({
            "kind": "step",
            "message": format!("prompt body contained {canary} verbatim"),
        }))
        .expect("write 1");
    writer
        .write_event(&json!({
            "kind": "http",
            "headers": {
                "authorization": format!("Bearer {canary}"),
                "x-api-key": second,
                "accept": "application/json",
            },
        }))
        .expect("write 2");
    writer
        .write_event(&json!({
            "kind": "nested",
            "items": [
                {"api_key": canary},
                {"note": format!("pre-{second}-post")},
            ],
        }))
        .expect("write 3");
    writer
        .write_event(&json!({
            "kind": "bearer_only",
            "message": "Authorization: Bearer sk-live-OTHER-CANARY-9999",
        }))
        .expect("write 4");
    drop(writer);

    let (text, lines) = read_lines(&path);
    assert!(!text.contains(canary), "設定キーが漏れた: {text}");
    assert!(!text.contains(second), "2 本目の設定キーが漏れた: {text}");
    assert!(
        !text.contains("sk-live-OTHER-CANARY-9999"),
        "Bearer の資格情報が漏れた: {text}"
    );
    assert!(text.contains("REDACTED"), "秘匿マーカーが無い: {text}");
    assert_eq!(lines.len(), 4);
    for line in &lines {
        let v: Value = serde_json::from_str(line).expect("valid JSON");
        assert!(v.get("kind").is_some());
    }
    // 非機密の値は残る (過剰な秘匿をしない)。
    assert!(text.contains("application/json"));
    assert!(text.contains("pre-REDACTED-post"));
}
