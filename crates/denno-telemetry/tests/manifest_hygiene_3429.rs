//! task 3429: denno-telemetry は「依存ゼロ (std のみ)」を意図した設計。
//! エンジン・サーバー・ビューアが同じフレーム形式を共有するため、ここに
//! 依存が紛れ込むと全クレートのビルド時間と wasm 互換性に波及する。
//! Cargo.toml を直接読み、[dependencies] / [build-dependencies] に実体のある
//! 依存が 1 つも無いことを固定する (dev-dependencies はテスト専用なので対象外)。

use std::path::PathBuf;

fn manifest() -> String {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
}

/// 指定セクション内の「コメントでも空行でもない行」を返す。
fn section_entries(manifest: &str, section: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut inside = false;
    for raw in manifest.lines() {
        let line = raw.trim();
        if line.starts_with('[') {
            inside = line == section;
            continue;
        }
        if !inside || line.is_empty() || line.starts_with('#') {
            continue;
        }
        out.push(line.to_string());
    }
    out
}

#[test]
fn telemetry_has_no_runtime_dependencies() {
    let m = manifest();
    for section in ["[dependencies]", "[build-dependencies]"] {
        let entries = section_entries(&m, section);
        assert!(
            entries.is_empty(),
            "{section} に依存が入っている (依存ゼロの設計を壊している): {entries:?}"
        );
    }
}

#[test]
fn telemetry_package_name_is_stable() {
    let m = manifest();
    assert!(
        m.contains("name = \"denno-telemetry\""),
        "package 名が変わっている (ワークスペースの path 依存が壊れる)"
    );
}
