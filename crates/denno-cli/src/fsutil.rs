//! task 5054: テキスト入力を「通常ファイル + 上限付き」で読む。
//!
//! `std::fs::read_to_string` はサイズの上限が無いので、`/dev/zero` のような
//! 無限に読めるパスや、途中で成長し続けるファイルを渡されると OOM / ハングする。
//! FIFO / ソケット / デバイスは `open` の時点でブロックすることもあるため、
//! `open` の前に `metadata` で「通常ファイルか」を確かめる (fail-closed)。
//!
//! プロンプト集 / `--messages-json` / bench の JSON レポートは、いずれも
//! 人が書く設定ファイルなので 64 MiB で十分。超えたら黙って切り捨てずに
//! `Err` にする。

use std::io::Read;
use std::path::Path;

/// 入力テキストファイルの上限 (64 MiB)。
pub(crate) const MAX_TEXT_BYTES: u64 = 64 << 20;

/// `path` を上限付きで UTF-8 テキストとして読む。
///
/// 失敗条件: 存在しない / 通常ファイルでない (ディレクトリ・FIFO・デバイス等) /
/// 64 MiB を超える / UTF-8 でない。
pub(crate) fn read_text_bounded(path: &Path) -> std::io::Result<String> {
    let meta = std::fs::metadata(path)?;
    if !meta.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "通常ファイルでない (ディレクトリ / FIFO / デバイスは読まない)",
        ));
    }
    if meta.len() > MAX_TEXT_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("大きすぎる ({} bytes, 上限 {MAX_TEXT_BYTES})", meta.len()),
        ));
    }
    // metadata の後で伸びる競合に備え、読み取り側でも上限 + 1 で頭打ちにする。
    let mut buf = Vec::new();
    std::fs::File::open(path)?
        .take(MAX_TEXT_BYTES + 1)
        .read_to_end(&mut buf)?;
    if buf.len() as u64 > MAX_TEXT_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("大きすぎる (上限 {MAX_TEXT_BYTES} bytes を超えた)"),
        ));
    }
    String::from_utf8(buf).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "UTF-8 として読めない (テキストファイルを指定する)",
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_path_is_error() {
        let p = std::env::temp_dir().join("denno5054_definitely_missing_file");
        assert!(read_text_bounded(&p).is_err());
    }

    #[test]
    fn directory_is_rejected() {
        let p = std::env::temp_dir();
        let e = read_text_bounded(&p).unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::InvalidInput);
    }

    #[test]
    fn non_utf8_is_rejected() {
        let p = std::env::temp_dir().join(format!("denno5054_nonutf8_{}", std::process::id()));
        std::fs::write(&p, [0xff, 0xfe, 0x00]).expect("write");
        let e = read_text_bounded(&p).unwrap_err();
        let _ = std::fs::remove_file(&p);
        assert_eq!(e.kind(), std::io::ErrorKind::InvalidData);
    }
}
