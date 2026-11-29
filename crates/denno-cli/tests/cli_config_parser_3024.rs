//! task 3024: `src/config.rs` の設定ファイル解析 (字句) の境界監査。
//!
//! 対象は `parse_str` / `load` だけで、解決順 (cli > env > config > default) は
//! 既存の `config_precedence_*` / `cli_config_precedence_2754.rs` が見ている。
//! ここで固定するのは次の 7 点:
//!
//! 1. 行内コメント (`#`) が整数・文字列の後ろで切られること。引用符の中の `#` は
//!    コメントにならないこと。
//! 2. エスケープされた引用符 (`\"`) が閉じ扱いにならないこと。行末で切れた
//!    エスケープ・未対応のエスケープがエラーになること。
//! 3. 重複キーが「2 回目の行番号 + 1 回目の行番号」付きで弾かれること。
//! 4. 値の後ろの余分な文字 (trailing garbage) が弾かれ、空白 + コメントだけは
//!    許されること。
//! 5. CRLF / LF 混在でも行番号と値が LF のみの場合と一致すること。
//! 6. 先頭 BOM (U+FEFF) が読み飛ばされ、キーを汚さないこと。
//! 7. 巨大な 1 行 (数 MB) が panic せず、エラー文も切り詰められること。
//!
//! denno-cli は bin クレートなので、既存の `config_edge_1284.rs` と同じく
//! `#[path]` で `src/config.rs` をそのまま読み込む。

#[path = "../src/config.rs"]
mod config;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use config::{load, parse_str, resolve, Value};

static SEQ: AtomicUsize = AtomicUsize::new(0);

/// テストごとの一時ディレクトリ (並列実行でも衝突しない名前)。
fn tmpdir(tag: &str) -> PathBuf {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("denno3024_{}_{}_{}", std::process::id(), n, tag));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

// ------------------------------------------------------- 1. 行内コメント

#[test]
fn inline_comment_is_stripped_after_integers() {
    let f = parse_str(
        "port = 9001 # 手元のポート\nmax_ctx = 8192# 空白なしでも切れる\n",
        "t.toml",
    )
    .unwrap();
    assert_eq!(f.get("port"), Some(&Value::Int(9001)));
    assert_eq!(f.get("max_ctx"), Some(&Value::Int(8192)));
}

#[test]
fn inline_comment_is_allowed_after_double_and_single_quoted_values() {
    let f = parse_str(
        "host = \"127.0.0.1\" # ループバック\nname = 'a # b' # 引用符の中の # は値\n",
        "t.toml",
    )
    .unwrap();
    assert_eq!(f.get("host"), Some(&Value::Str("127.0.0.1".into())));
    // 単一引用符の中の `#` はコメントにならない。
    assert_eq!(f.get("name"), Some(&Value::Str("a # b".into())));
}

#[test]
fn hash_inside_double_quotes_is_not_a_comment() {
    let f = parse_str("name = \"a # b\"\nhost = \"# not a comment\"\n", "t.toml").unwrap();
    assert_eq!(f.get("name"), Some(&Value::Str("a # b".into())));
    assert_eq!(f.get("host"), Some(&Value::Str("# not a comment".into())));
}

#[test]
fn comment_only_value_is_an_error_not_silently_empty() {
    // `port = # コメント` は値を書いていないのでエラー (既定値に落とさない)。
    let e = parse_str("port = # あとで書く\n", "t.toml").unwrap_err();
    assert!(e.contains("t.toml:1"), "{e}");
    assert!(e.contains("未対応"), "{e}");
}

#[test]
fn full_line_comments_and_blank_lines_between_entries_are_skipped() {
    let f = parse_str(
        "# 先頭コメント\n\n  # インデントされたコメント\nport = 9002\n\n",
        "t.toml",
    )
    .unwrap();
    assert_eq!(f.get("port"), Some(&Value::Int(9002)));
    assert_eq!(f.entries.len(), 1);
}

// ------------------------------------------------------------- 2. エスケープ

#[test]
fn escaped_quote_does_not_close_the_string() {
    let f = parse_str(
        "name = \"a\\\"b\"\nhost = \"\\\"quoted\\\"\"\ndir = \"C:\\\\tmp\"\n",
        "t.toml",
    )
    .unwrap();
    assert_eq!(f.get("name"), Some(&Value::Str("a\"b".into())));
    assert_eq!(f.get("host"), Some(&Value::Str("\"quoted\"".into())));
    assert_eq!(f.get("dir"), Some(&Value::Str("C:\\tmp".into())));
}

#[test]
fn escaped_quote_followed_by_comment_still_closes_once() {
    let f = parse_str("name = \"a\\\"b\" # 閉じは最後の 1 個だけ\n", "t.toml").unwrap();
    assert_eq!(f.get("name"), Some(&Value::Str("a\"b".into())));
}

#[test]
fn dangling_escape_at_end_of_line_is_rejected() {
    let e = parse_str("name = \"abc\\\n", "t.toml").unwrap_err();
    assert!(e.contains("t.toml:1"), "{e}");
    assert!(e.contains("エスケープ"), "{e}");
}

#[test]
fn unsupported_escape_is_rejected_with_the_escape_shown() {
    let e = parse_str("name = \"a\\qb\"\n", "t.toml").unwrap_err();
    assert!(e.contains("t.toml:1"), "{e}");
    assert!(e.contains("未対応のエスケープ"), "{e}");
    assert!(e.contains("\\q"), "{e}");
}

#[test]
fn unterminated_double_quote_is_rejected() {
    let e = parse_str("name = \"no closing quote\n", "t.toml").unwrap_err();
    assert!(e.contains("t.toml:1"), "{e}");
    assert!(e.contains("閉じ"), "{e}");
}

// --------------------------------------------------------------- 3. 重複キー

#[test]
fn duplicate_key_reports_both_line_numbers() {
    let e = parse_str("port = 9001\nhost = \"h\"\nport = 9002\n", "t.toml").unwrap_err();
    assert!(e.contains("t.toml:3"), "{e}");
    assert!(e.contains("重複"), "{e}");
    assert!(e.contains("1 行目で既に定義"), "{e}");
}

#[test]
fn duplicate_key_after_comments_uses_physical_line_numbers() {
    // コメント行・空行も行番号に数える (2 回目は 5 行目、1 回目は 3 行目)。
    let e = parse_str("# c\n\nport = 1\n\nport = 2\n", "t.toml").unwrap_err();
    assert!(e.contains("t.toml:5"), "{e}");
    assert!(e.contains("3 行目で既に定義"), "{e}");
}

#[test]
fn duplicate_string_key_with_same_value_is_still_an_error() {
    // 同じ値でも「2 回書いた」こと自体を弾く (どちらが勝つか曖昧にしない)。
    let e = parse_str("name = \"x\"\nname = \"x\"\n", "t.toml").unwrap_err();
    assert!(e.contains("重複"), "{e}");
}

#[test]
fn duplicate_does_not_leave_a_partial_entry() {
    // エラーなので FileConfig は返らない。同じキーを別名で 1 回だけ書けば通る。
    assert!(parse_str("port = 1\nport = 2\n", "t.toml").is_err());
    let f = parse_str("port = 1\nmax_ctx = 2\n", "t.toml").unwrap();
    assert_eq!(f.get("port"), Some(&Value::Int(1)));
    assert_eq!(f.get("max_ctx"), Some(&Value::Int(2)));
}

// ---------------------------------------------------- 4. 値の後ろの余分な文字

#[test]
fn trailing_garbage_after_a_string_is_rejected() {
    let e = parse_str("host = \"h\" xyz\n", "t.toml").unwrap_err();
    assert!(e.contains("t.toml:1"), "{e}");
    assert!(e.contains("値の後ろに余分な文字"), "{e}");
}

#[test]
fn trailing_garbage_after_a_single_quoted_string_is_rejected() {
    let e = parse_str("host = 'h' xyz\n", "t.toml").unwrap_err();
    assert!(e.contains("値の後ろに余分な文字"), "{e}");
}

#[test]
fn second_equals_sign_after_a_value_is_trailing_garbage() {
    let e = parse_str("host = \"h\" = \"i\"\n", "t.toml").unwrap_err();
    assert!(e.contains("値の後ろに余分な文字"), "{e}");
}

#[test]
fn trailing_garbage_after_an_integer_is_rejected() {
    // `9001x` は数字の後に文字が続くので整数として読まない。
    let e = parse_str("port = 9001x\n", "t.toml").unwrap_err();
    assert!(e.contains("t.toml:1"), "{e}");
    assert!(e.contains("未対応"), "{e}");
}

#[test]
fn two_integers_on_one_line_are_rejected() {
    let e = parse_str("port = 9001 9002\n", "t.toml").unwrap_err();
    assert!(e.contains("未対応"), "{e}");
}

#[test]
fn whitespace_and_comment_after_a_value_are_allowed() {
    let f = parse_str("port = 9001   \t # 末尾の空白とコメント\n", "t.toml").unwrap();
    assert_eq!(f.get("port"), Some(&Value::Int(9001)));
}

// ---------------------------------------------------------- 5. CRLF / LF 混在

#[test]
fn mixed_crlf_and_lf_lines_match_pure_lf() {
    let mixed = "port = 9001\r\nhost = \"h\"\nname = 'x'\r\nmax_ctx = 2048\n";
    let lf = mixed.replace("\r\n", "\n");
    let a = parse_str(mixed, "mixed.toml").unwrap();
    let b = parse_str(&lf, "lf.toml").unwrap();
    assert_eq!(a.entries, b.entries);
    assert_eq!(a.get("port"), Some(&Value::Int(9001)));
    assert_eq!(a.get("name"), Some(&Value::Str("x".into())));
}

#[test]
fn crlf_duplicate_key_line_numbers_are_physical_lines() {
    let e = parse_str("port = 1\r\nhost = \"h\"\r\nport = 2\r\n", "t.toml").unwrap_err();
    assert!(e.contains("t.toml:3"), "{e}");
    assert!(e.contains("1 行目で既に定義"), "{e}");
}

#[test]
fn crlf_with_inline_comment_keeps_the_value_clean() {
    let f = parse_str(
        "port = 9100 # コメント\r\nhost = \"h\" # コメント\r\n",
        "t.toml",
    )
    .unwrap();
    assert_eq!(f.get("port"), Some(&Value::Int(9100)));
    assert_eq!(f.get("host"), Some(&Value::Str("h".into())));
    assert!(f.get("host\r").is_none());
}

// ----------------------------------------------------------------- 6. BOM

#[test]
fn leading_bom_is_ignored_for_the_first_key() {
    let f = parse_str("\u{feff}port = 9001\nhost = \"h\"\n", "bom.toml").unwrap();
    assert_eq!(f.get("port"), Some(&Value::Int(9001)));
    assert_eq!(f.get("host"), Some(&Value::Str("h".into())));
    // BOM がキーに残っていないこと。
    assert!(f.entries.keys().all(|k| !k.starts_with('\u{feff}')));
}

#[test]
fn leading_bom_with_crlf_and_comment_is_ignored() {
    let f = parse_str("\u{feff}# コメント\r\nport = 9003\r\n", "bom.toml").unwrap();
    assert_eq!(f.get("port"), Some(&Value::Int(9003)));
}

#[test]
fn loading_a_bom_prefixed_file_succeeds() {
    let dir = tmpdir("bom");
    let path = dir.join("bom.toml");
    let mut bytes = Vec::new();
    bytes.extend_from_slice("\u{feff}".as_bytes());
    bytes.extend_from_slice(b"port = 9101\nname = \"n\"\n");
    std::fs::write(&path, &bytes).unwrap();
    let f = load(&path).expect("BOM 付きの設定ファイルは読めるはず");
    assert_eq!(f.get("port"), Some(&Value::Int(9101)));
    assert_eq!(f.get("name"), Some(&Value::Str("n".into())));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn bom_after_the_first_line_is_not_special() {
    // BOM は先頭 1 個だけ。2 行目の先頭に混ざったらキーの不正文字として弾く。
    let e = parse_str("port = 9001\n\u{feff}host = \"h\"\n", "t.toml").unwrap_err();
    assert!(e.contains("t.toml:2"), "{e}");
    assert!(e.contains("キー"), "{e}");
}

// ------------------------------------------------------------- 7. 巨大な行

#[test]
fn huge_quoted_value_parses_without_truncation() {
    let big = "x".repeat(1 << 20); // 1 MiB
    let text = format!("dir = \"{big}\"\n");
    let f = parse_str(&text, "big.toml").unwrap();
    match f.get("dir") {
        Some(Value::Str(s)) => assert_eq!(s.len(), 1 << 20),
        other => panic!("dir が文字列でない: {other:?}"),
    }
}

#[test]
fn huge_escaped_value_keeps_every_escape() {
    // 64 KiB 個の `\n` が 1 行に並んでも読み切れること。
    let body = "\\n".repeat(64 * 1024);
    let f = parse_str(&format!("name = \"{body}\"\n"), "big.toml").unwrap();
    match f.get("name") {
        Some(Value::Str(s)) => assert_eq!(s.matches('\n').count(), 64 * 1024),
        other => panic!("name が文字列でない: {other:?}"),
    }
}

#[test]
fn huge_line_without_equals_errors_with_a_bounded_message() {
    let line = "a".repeat(2 << 20); // 2 MiB の `=` なし行
    let e = parse_str(&format!("{line}\n"), "big.toml").unwrap_err();
    assert!(e.contains("big.toml:1"), "{e}");
    assert!(e.contains("`key = value` の形になっていない"), "{e}");
    // 行全体をエラー文に載せない (端末・ログを埋めない)。
    assert!(
        e.chars().count() < 512,
        "エラー文が長すぎる: {} 文字",
        e.chars().count()
    );
    assert!(e.contains("..."), "{e}");
}

#[test]
fn huge_unquoted_value_errors_with_a_bounded_message() {
    let value = "z".repeat(2 << 20);
    let e = parse_str(&format!("port = {value}\n"), "big.toml").unwrap_err();
    assert!(e.contains("未対応"), "{e}");
    assert!(
        e.chars().count() < 512,
        "エラー文が長すぎる: {} 文字",
        e.chars().count()
    );
}

#[test]
fn huge_integer_overflow_is_an_error_not_a_panic() {
    let digits = "9".repeat(4096);
    let e = parse_str(&format!("port = {digits}\n"), "t.toml").unwrap_err();
    assert!(e.contains("t.toml:1"), "{e}");
    assert!(e.contains("整数として読めない"), "{e}");
}

#[test]
fn huge_line_does_not_break_following_lines() {
    let big = "y".repeat(256 * 1024);
    let f = parse_str(&format!("dir = \"{big}\"\nport = 9004\n"), "t.toml").unwrap();
    assert_eq!(f.get("port"), Some(&Value::Int(9004)));
}

// ------------------------------------------------------- 解決との接続 (回帰)

#[test]
fn parsed_values_resolve_with_config_source() {
    let f = parse_str(
        "\u{feff}port = 9005 # コメント\r\nhost = \"cfg-host\"\n",
        "cfg.toml",
    )
    .unwrap();
    let r = resolve(&[], &BTreeMap::new(), Some(&f)).unwrap();
    assert_eq!(r.string("port").as_deref(), Some("9005"));
    assert_eq!(r.string("host").as_deref(), Some("cfg-host"));
    assert_eq!(r.slot("port").unwrap().detail, "cfg.toml");
}
