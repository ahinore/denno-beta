//! task 3009: stdout への書き出しを 1 箇所にまとめる。
//!
//! `println!` / `print!` は書き込み失敗で panic する (exit 101)。`denno ... |
//! head` のように読み手が先に閉じた場合の `BrokenPipe` は異常ではないので、
//! panic させずに静かに終了する。chat の REPL (`chat::run`) と同じ扱いに揃える。

use anyhow::{Context, Result};
use std::io::Write;

/// `text` を stdout へ書く。`BrokenPipe` は成功として扱う (読み手が閉じた)。
/// それ以外の I/O エラーは `Err` にする。
pub fn write_stdout(text: &str) -> Result<()> {
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    match out.write_all(text.as_bytes()).and_then(|()| out.flush()) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
        Err(e) => Err(anyhow::Error::new(e)).context("write stdout"),
    }
}
