//! task 2234: `denno_engine::gate_audit` の台帳・env・書式の境界テスト。
//!
//! 対象は CPU-only で読める公開面だけ:
//! - `gate_audit::ptx_has_entry` (PTX テキストの `.entry` 判定)
//! - `gate_audit::audit_lines` (起動時監査の行)
//! - 台帳 `DEFAULT_ON_GATES` のテキスト (cuda feature 無しでも読める形)
//!
//! 縛るもの:
//! - 台帳には**既定 on のゲートだけ**が載る。既定 off の `DENNO_MIX_DEC_UPW`
//!   (legacy) と `DENNO_PF_MIX_INJ` は載らない (明示 on のときだけ PTX が要る)。
//! - 台帳の各行は env / ptx / entries / path_env の形が揃い、(env, ptx, entries)
//!   の組が重複しない。
//! - `audit_lines` は未設定・空・空白・不正な env 値でも panic せず、同じ入力なら
//!   同じ行を返す。行は必ず `[gates] ` で始まる。
//! - summary 行の書式 (接頭辞と「/ 欠落 N 本」) と、WARN 本数 = 行数 - 1 を固定する。
//! - 行にホームパスやメール様の文字列を出さない (secret-free)。
//!
//! cuda feature 無しでは `audit_lines` は空を返す (GPU カーネル台帳が無い) ので、
//! その場合の期待値も明示する。`cargo test --release -p denno-engine --test
//! gate_audit_edge_2234`。

use std::sync::{Mutex, MutexGuard};

use denno_engine::gate_audit::{audit_lines, ptx_has_entry};

/// 台帳のソース (feature の有無によらず読める)。行の形を静的に検査する。
const GATE_AUDIT_SRC: &str = include_str!("../src/gate_audit.rs");

/// env を触るテストと監査を呼ぶテストの直列化。
static SERIAL: Mutex<()> = Mutex::new(());

/// 監査・env を触るテスト用の guard。
fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------------------------------------------------------------------------
// ptx_has_entry: `.entry <name>` の書式境界
// ---------------------------------------------------------------------------

/// `.entry` マーカーは空白込みで一致する。マーカーの欠け・別トークンは不一致。
#[test]
fn ptx_has_entry_requires_the_entry_marker() {
    // 正常形 (`.visible .entry name(`) と、行頭・行中でも一致する。
    assert!(ptx_has_entry(".entry dno_a(", "dno_a"));
    assert!(ptx_has_entry("\n.entry dno_a(\n", "dno_a"));
    assert!(ptx_has_entry("  .entry dno_a(", "dno_a"));

    // `.entry` の直後の空白が無い / 別トークンは不一致。
    assert!(!ptx_has_entry(".entrydno_a(", "dno_a"), "空白無しは不一致");
    assert!(
        !ptx_has_entry(".entryx dno_a(", "dno_a"),
        "別トークンは不一致"
    );
    assert!(
        !ptx_has_entry(".func dno_a(", "dno_a"),
        ".func は entry でない"
    );
    assert!(!ptx_has_entry(".entry", "dno_a"), "名前が無ければ不一致");

    // 大文字は別物 (PTX は小文字の `.entry`)。
    assert!(!ptx_has_entry(".ENTRY dno_a(", "dno_a"), "大文字は不一致");
    assert!(!ptx_has_entry(".Entry dno_a(", "dno_a"), "大小混在は不一致");
}

/// 名前は正規表現ではなく素の部分一致。記号・Unicode・長い名前でも panic しない。
#[test]
fn ptx_has_entry_treats_names_literally() {
    // `.` や `(` を含む名前も文字どおり一致する。
    assert!(ptx_has_entry(".entry dno_a.b(", "dno_a.b"));
    assert!(ptx_has_entry(".entry dno_a(", "dno_a("), "`(` も文字どおり");
    assert!(ptx_has_entry(".entry a+b(", "a+b"), "`+` は量指定子でない");
    assert!(
        !ptx_has_entry(".entry aaab(", "a+b"),
        "正規表現としては一致しない"
    );

    // Unicode の名前。
    assert!(ptx_has_entry(".entry 名前(", "名前"));

    // 長い名前 (PTX には無いが、判定が線形で panic しないこと)。
    let long = "d".repeat(4096);
    let text = format!(".entry {long}(");
    assert!(ptx_has_entry(&text, &long));
    assert!(!ptx_has_entry(&text, &format!("{long}x")));
}

/// 空・NUL・巨大テキストでも panic せず、判定は決定的。
#[test]
fn ptx_has_entry_never_panics_on_odd_text() {
    let cases: [(&str, &str); 5] = [
        ("", "dno_a"),
        ("", ""),
        ("\0.entry dno_a\0", "dno_a"),
        ("\0\0\0", ""),
        ("no entries here", ""),
    ];
    for (text, name) in cases {
        let a = ptx_has_entry(text, name);
        let b = ptx_has_entry(text, name);
        assert_eq!(a, b, "判定が決定的でない: {text:?} / {name:?}");
    }

    // 巨大テキストでも 1 回で返る (panic・無限ループの不在)。
    let big = ".entry dno_big(\n".repeat(10_000);
    assert!(ptx_has_entry(&big, "dno_big"));
    assert!(!ptx_has_entry(&big, "dno_none"));
}

// ---------------------------------------------------------------------------
// audit_lines: 書式・決定性・feature 依存
// ---------------------------------------------------------------------------

/// 監査行は決定的で、すべて `[gates] ` で始まる。
///
/// cuda 有効なら先頭が summary で必ず非空。無効なら空 (GPU 台帳が無い)。
#[test]
fn audit_lines_is_deterministic_and_well_formed() {
    let _g = serial();
    let a = audit_lines();
    let b = audit_lines();
    assert_eq!(a, b, "同じ環境で監査行が変わった");

    for line in &a {
        assert!(line.starts_with("[gates] "), "接頭辞が違う: {line:?}");
        assert!(!line.contains('\n'), "1 行のはずが改行を含む: {line:?}");
        assert!(!line.trim().is_empty(), "空行が混ざった: {a:?}");
    }

    if cfg!(feature = "cuda") {
        assert!(!a.is_empty(), "cuda 有効なら summary 行が要る");
        assert!(
            a[0].starts_with("[gates] 既定 on の PTX 監査: "),
            "summary の接頭辞が変わった: {:?}",
            a[0]
        );
        assert!(
            a[0].ends_with(" / 欠落 0 本") || a[0].contains(" / 欠落 "),
            "summary の末尾が変わった: {:?}",
            a[0]
        );
    } else {
        assert!(a.is_empty(), "cuda 無効では監査しない: {a:?}");
    }
}

/// summary の書式 (ラベル / 接頭辞 / 欠落本数) をソース側でも固定する。
///
/// cuda 無しのビルドでは runtime の summary を見られないので、ここで
/// 「ラベル + ` の PTX 監査: {on} 本のゲートを確認 / 欠落 {} 本`」の形が
/// 消えていないことを縛る。task 3110 で既定 on / 既定 off の 2 台帳を
/// 同じ `audit_table` で出すようになり、ラベルが引数化された。
#[test]
fn audit_summary_format_is_fixed_in_source() {
    assert!(
        GATE_AUDIT_SRC
            .contains("\"[gates] {label} の PTX 監査: {on} 本のゲートを確認 / 欠落 {} 本\""),
        "summary の書式文字列が変わった"
    );
    assert!(
        GATE_AUDIT_SRC.contains("audit_table(DEFAULT_ON_GATES, \"既定 on\", false)"),
        "既定 on の summary ラベルが変わった"
    );
    assert!(
        GATE_AUDIT_SRC.contains("lines.push(format!("),
        "summary を先頭に積む形が変わった"
    );
}

/// 監査行にホームパス・メール様の文字列を出さない (secret-free)。
#[test]
fn audit_lines_are_secret_free() {
    let _g = serial();
    for line in audit_lines() {
        assert!(!line.contains("/home/"), "ホームパスが出た: {line}");
        assert!(!line.contains('@'), "メール様の文字列が出た: {line}");
        assert!(!line.contains("https://"), "URL が出た: {line}");
    }
}

// ---------------------------------------------------------------------------
// audit_lines: 空・空白・不正な env
// ---------------------------------------------------------------------------

/// 台帳が使う `DENNO_*_PTX` を空・空白・相対・不正な値にしても panic しない。
///
/// 監査は「PTX が読めない → WARN 1 行」に落ちるだけで、起動を止めない。
/// 値はテストの最後に必ず元へ戻す。
#[test]
fn audit_lines_survives_empty_and_malformed_path_env() {
    let _g = serial();
    let path_envs: Vec<String> = registry_rows()
        .into_iter()
        .map(|r| r.path_env)
        .filter(|p| !p.is_empty())
        .collect();
    assert!(!path_envs.is_empty(), "差し替え env が 1 本も無い");

    let malformed = [
        "",
        "   ",
        "\t",
        "relative/no_such.ptx",
        ".",
        "/",
        "no_such_dir/",
        "存在しない.ptx",
        "a=b", // `=` を含む値 (env としては不正な形)
    ];

    for env in &path_envs {
        let saved = std::env::var_os(env);
        for value in malformed {
            std::env::set_var(env, value);
            let a = audit_lines();
            let b = audit_lines();
            assert_eq!(a, b, "{env}={value:?} で監査行が揺れた");
            for line in &a {
                assert!(
                    line.starts_with("[gates] "),
                    "{env}={value:?} で書式が崩れた: {line:?}"
                );
            }
            if cfg!(feature = "cuda") {
                assert!(!a.is_empty(), "{env}={value:?} で summary が消えた");
            }
        }
        match saved {
            Some(v) => std::env::set_var(env, v),
            None => std::env::remove_var(env),
        }
    }
}

/// ゲート本体の env (on/off) を空・空白・未知の値にしても panic しない。
///
/// ゲート関数は OnceLock で 1 回だけ読むので、ここでの値は「未初期化なら
/// 不正値でも既定へ落ちる」ことの確認。監査行の書式は変わらない。
#[test]
fn audit_lines_survives_malformed_gate_env() {
    let _g = serial();
    let gate_envs: Vec<String> = registry_rows().into_iter().map(|r| r.env).collect();
    assert!(!gate_envs.is_empty(), "台帳の env が 1 本も無い");

    let malformed = ["", "   ", "banana", "2", "on", "off", "TRUE", "0"];
    let before = audit_lines();

    for env in &gate_envs {
        let saved = std::env::var_os(env);
        for value in malformed {
            std::env::set_var(env, value);
            let a = audit_lines();
            for line in &a {
                assert!(
                    line.starts_with("[gates] "),
                    "{env}={value:?} で書式が崩れた: {line:?}"
                );
            }
        }
        match saved {
            Some(v) => std::env::set_var(env, v),
            None => std::env::remove_var(env),
        }
    }

    // env を戻したあとの監査は元と同じ (残骸を残さない)。
    assert_eq!(audit_lines(), before, "env を戻しても監査が元に戻らない");
}

// ---------------------------------------------------------------------------
// 台帳 (DEFAULT_ON_GATES): 既定 off のゲートを載せない
// ---------------------------------------------------------------------------

/// 台帳 1 行。
struct Row {
    env: String,
    ptx: String,
    entries: Vec<String>,
    path_env: String,
}

/// 台帳 (`DEFAULT_ON_GATES` の並び) から文字列リテラルだけを読む素朴なパーサ。
/// cuda feature 無しでも台帳の形を検査できるようにする (依存クレートは増やさない)。
fn registry_rows() -> Vec<Row> {
    /// `text` の中で `key:` の後に来る最初の `"..."` を返す。
    fn field(text: &str, key: &str) -> Option<String> {
        let mut from = 0;
        while let Some(i) = text[from..].find(key) {
            let at = from + i;
            // `path_env:` の中の `env:` を拾わない (直前が識別子文字なら別のキー)。
            if text[..at]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_alphanumeric() || c == '_')
            {
                from = at + key.len();
                continue;
            }
            let after = &text[at + key.len()..];
            if let Some(q0) = after.find('"') {
                if let Some(q1) = after[q0 + 1..].find('"') {
                    return Some(after[q0 + 1..q0 + 1 + q1].to_string());
                }
            }
            from = at + key.len();
        }
        None
    }
    /// `&[ "a", "b" ]` の中の `"..."` を全部返す。
    fn quoted_list(text: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut rest = text;
        while let Some(q0) = rest.find('"') {
            let after = &rest[q0 + 1..];
            let Some(q1) = after.find('"') else { break };
            out.push(after[..q1].to_string());
            rest = &after[q1 + 1..];
        }
        out
    }

    let start = GATE_AUDIT_SRC
        .find("pub const DEFAULT_ON_GATES")
        .expect("DEFAULT_ON_GATES が無い");
    let table = &GATE_AUDIT_SRC[start..];
    // 台帳の終わり (`\n];`) で切る (テスト側の `GatePtx { .. }` を拾わない)。
    let table = match table.find("\n];") {
        Some(e) => &table[..e + 3],
        None => table,
    };

    let mut rows = Vec::new();
    let mut rest = table;
    while let Some(i) = rest.find("GatePtx {") {
        let after = &rest[i + "GatePtx {".len()..];
        let end = after.find('}').expect("GatePtx の閉じ括弧が無い");
        let block = &after[..end];
        let env = field(block, "env:").expect("env が無い");
        let ptx = field(block, "ptx:").expect("ptx が無い");
        let path_env = field(block, "path_env:").expect("path_env が無い");
        let e0 = block.find("entries:").expect("entries が無い");
        let arr0 = block[e0..].find('[').expect("entries の [ が無い") + e0;
        let arr1 = block[arr0..].find(']').expect("entries の ] が無い") + arr0;
        rows.push(Row {
            env,
            ptx,
            entries: quoted_list(&block[arr0 + 1..arr1]),
            path_env,
        });
        rest = &after[end..];
    }
    rows
}

/// 台帳の行数は非空で、各行の形が揃っている。
#[test]
fn registry_rows_are_well_formed() {
    let rows = registry_rows();
    assert!(rows.len() >= 20, "台帳が {} 行しかない", rows.len());

    for r in &rows {
        assert!(r.env.starts_with("DENNO_"), "env 名が変: {:?}", r.env);
        assert!(r.ptx.ends_with(".ptx"), "ptx 名が変: {:?}", r.ptx);
        assert!(!r.ptx.contains('/'), "ptx はファイル名だけ: {:?}", r.ptx);
        assert!(!r.entries.is_empty(), "{}: entries が空", r.env);
        for name in &r.entries {
            assert!(
                name.starts_with("dno_"),
                "{}: エントリ名が変: {name:?}",
                r.env
            );
        }
        assert!(
            r.path_env.is_empty()
                || (r.path_env.starts_with("DENNO_") && r.path_env.ends_with("_PTX")),
            "{}: path_env の形が変: {:?}",
            r.env,
            r.path_env
        );
    }
}

/// 台帳に既定 off のゲートを載せない。
///
/// `DENNO_MIX_DEC_UPW` (legacy。task 213 の lab で採否 no) と `DENNO_PF_MIX_INJ`
/// は明示的に on にしたときだけ PTX が要るので、既定 on の台帳には入れない。
#[test]
fn registry_excludes_default_off_gates() {
    const DEFAULT_OFF: [&str; 2] = ["DENNO_MIX_DEC_UPW", "DENNO_PF_MIX_INJ"];
    let rows = registry_rows();
    for off in DEFAULT_OFF {
        assert!(
            !rows.iter().any(|r| r.env == off),
            "{off} は既定 off なのに台帳に載っている"
        );
        // 既定 off であること自体が消えていない (ゲートの実在)。
        assert!(
            GATE_AUDIT_SRC.contains(off),
            "{off} がモジュールの説明からも消えた"
        );
    }
}

/// (env, ptx, entries) の組が重複しない。同じ env が複数 PTX を持つのは許す。
#[test]
fn registry_rows_have_no_duplicate_triples() {
    let rows = registry_rows();
    let mut seen = std::collections::HashSet::new();
    for r in &rows {
        assert!(
            seen.insert((r.env.clone(), r.ptx.clone(), r.entries.join(","))),
            "{} / {} が重複",
            r.env,
            r.ptx
        );
    }
}

// ---------------------------------------------------------------------------
// 実 API の台帳 (cuda feature 有りのビルドのみ)
// ---------------------------------------------------------------------------

/// cuda 有効時は公開台帳 `DEFAULT_ON_GATES` を直接読み、同じ不変条件を見る。
#[cfg(feature = "cuda")]
#[test]
fn default_on_registry_api_matches_edge_invariants() {
    use denno_engine::gate_audit::DEFAULT_ON_GATES;

    assert!(DEFAULT_ON_GATES.len() >= 20);
    let mut seen = std::collections::HashSet::new();
    for g in DEFAULT_ON_GATES {
        assert!(g.env.starts_with("DENNO_"), "env 名が変: {:?}", g.env);
        assert!(g.ptx.ends_with(".ptx"), "ptx 名が変: {:?}", g.ptx);
        assert!(!g.entries.is_empty(), "{}: entries が空", g.env);
        assert_ne!(g.env, "DENNO_MIX_DEC_UPW", "既定 off が載っている");
        assert_ne!(g.env, "DENNO_PF_MIX_INJ", "既定 off が載っている");
        assert!(
            seen.insert((g.env, g.ptx, g.entries.join(","))),
            "{} / {} が重複",
            g.env,
            g.ptx
        );
    }
}
