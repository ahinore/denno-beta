//! task 4409: `.gguf` 拡張子判定を 1 箇所に集約する。
//!
//! 以前は `main.rs::find_gguf` だけが ASCII 大小無視で、`doctor` /
//! `serve_flash` / `tokenize` は小文字 `"gguf"` の完全一致だった。`.GGUF`
//! を置くと `info` だけがモデルを認識し、`doctor` は 0 シャード、`serve-flash`
//! / `tokenize` は見つけられない、という食い違いになる。判定はここを通す。

use std::path::Path;

/// `p` の拡張子が `.gguf` / `.GGUF` / `.Gguf` など (ASCII 大小無視) なら true。
pub(crate) fn is_gguf(p: &Path) -> bool {
    p.extension()
        .and_then(|x| x.to_str())
        .is_some_and(|x| x.eq_ignore_ascii_case("gguf"))
}

/// ファイル名が `.gguf` (ASCII 大小無視) で終わるとき、その手前までを返す。
/// バイト列で判定するので、末尾 5 バイトが ASCII でない場合は `None`。
pub(crate) fn strip_gguf_suffix(name: &str) -> Option<&str> {
    let b = name.as_bytes();
    if b.len() >= 5 && b[b.len() - 5..].eq_ignore_ascii_case(b".gguf") {
        // 末尾 5 バイトが ASCII ".gguf" と一致するので、この境界は文字境界。
        Some(&name[..b.len() - 5])
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_gguf_is_ascii_case_insensitive() {
        for name in ["m.gguf", "m.GGUF", "m.Gguf", "m.gGuF"] {
            assert!(is_gguf(Path::new(name)), "{name}");
        }
        for name in ["m.gguf.bak", "m.json", "m.bin", "gguf", "m.ggufx", ""] {
            assert!(!is_gguf(Path::new(name)), "{name}");
        }
    }

    #[test]
    fn strip_suffix_is_ascii_case_insensitive() {
        assert_eq!(
            strip_gguf_suffix("m-00001-of-00002.gguf"),
            Some("m-00001-of-00002")
        );
        assert_eq!(
            strip_gguf_suffix("m-00001-of-00002.GGUF"),
            Some("m-00001-of-00002")
        );
        assert_eq!(strip_gguf_suffix("m.Gguf"), Some("m"));
        assert_eq!(strip_gguf_suffix("m.gguf.bak"), None);
        assert_eq!(strip_gguf_suffix(".gguf"), Some(""));
        assert_eq!(strip_gguf_suffix("gguf"), None);
        // 非 ASCII の後ろに付く場合も、末尾 5 バイトだけ見て安全に切る。
        assert_eq!(strip_gguf_suffix("モデル.GGUF"), Some("モデル"));
    }
}
