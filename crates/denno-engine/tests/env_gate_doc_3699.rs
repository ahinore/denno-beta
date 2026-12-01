//! task 3699: `docs/ENV_GATES.md` が生成物であることを固定するテスト。
//!
//! このページは `crates/denno-engine/src/bin/gen-env-gates.rs` が木を走査して
//! 書き出す派生データ。名前を足す/消すときに `Total:` 行や `## PREFIX (N)` の
//! 数字を手で直す必要は無く、直してもいけない。ここでは生成結果とコミット済みの
//! ページを 1 バイトまで比べ、ずれたら再生成コマンドを添えて落ちる。
//!
//! マージで衝突したときは、どちらかの側をそのまま取ってから
//!
//! ```text
//! cargo run -q -p denno-engine --bin gen-env-gates
//! ```
//!
//! を実行し、生成されたページをコミットする。

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// 再生成コマンド。失敗メッセージと `docs/ENV_GATES.md` の冒頭コメントで同じ綴り。
const REGENERATE: &str = "cargo run -q -p denno-engine --bin gen-env-gates";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root が解決できない")
}

/// 最初にずれた行の番号 (1 起点) と、その前後の行。
fn first_difference(committed: &str, generated: &str) -> String {
    let a: Vec<&str> = committed.split('\n').collect();
    let b: Vec<&str> = generated.split('\n').collect();
    let at = a
        .iter()
        .zip(b.iter())
        .position(|(x, y)| x != y)
        .unwrap_or(a.len().min(b.len()));
    let mut out = format!(
        "  最初のずれ: {} 行目 (コミット済み {} 行 / 生成 {} 行)\n",
        at + 1,
        a.len(),
        b.len()
    );
    for (label, side) in [("committed", &a), ("generated", &b)] {
        for i in at.saturating_sub(1)..(at + 2).min(side.len()) {
            out.push_str(&format!("  {label} {}: {:?}\n", i + 1, side[i]));
        }
    }
    out
}

#[test]
fn docs_env_gates_md_matches_the_generator() {
    let out = Command::new(env!("CARGO_BIN_EXE_gen-env-gates"))
        .arg("--stdout")
        .arg(root())
        .output()
        .expect("gen-env-gates を起動できない");
    assert!(
        out.status.success(),
        "gen-env-gates が失敗した (status {:?}):\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    let generated = String::from_utf8(out.stdout).expect("生成結果が UTF-8 でない");

    let path = root().join("docs/ENV_GATES.md");
    let committed = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));

    assert!(
        generated.starts_with("<!-- regenerate: "),
        "生成結果の冒頭に再生成コマンドのコメントが無い"
    );
    assert!(
        committed == generated,
        "docs/ENV_GATES.md が生成結果と一致しない。手で直さず、次を実行して再生成する:\n  {REGENERATE}\n{}",
        first_difference(&committed, &generated)
    );
}
