//! task 2052: `denno_engine::gate_audit` の台帳完全性・既定 off の不変条件・
//! env パーサの非 panic を監査する CPU-only 統合テスト。
//!
//! 対象は cuda feature の有無によらず読める面だけ:
//! - 台帳 `DEFAULT_ON_GATES` のソーステキスト (行の env / ptx / entries / path_env / on)
//! - `gate_audit::ptx_has_entry` (`.entry` の完全一致判定)
//! - 公開されている純関数パーサ (`quant` / `sampler` / `model::exp_pf` / `prof`)
//!
//! 縛るもの:
//! - 台帳の env / path_env は、gate_audit.rs 以外の実ソースで実際に読まれている
//!   (台帳だけに存在する幽霊エントリを作らない)。
//! - 台帳の `on:` が指すゲート関数は実ソースに `fn <name>` として存在する。
//! - 台帳の PTX はツリーに実在し、entries は接頭辞ではなく完全な名前で載っている。
//! - 既定 off のゲート (legacy / 診断用) は台帳に載らない。
//! - 既定 off の実験ノブは未設定・空・空白・不正値・極端な数値で false のまま
//!   (パニックしない)。
//! - 既定 on のノブは未設定で true、明示的な false 値で false、タイポは既定のまま。
//! - `DENNO_PROFILE_SAMPLE` は不正値で既定 1 に落ち、上限へ飽和する。
//!
//! ネットワーク・GPU・実モデルは使わない。`cargo test --release -p denno-engine
//! --test gate_prof_audit_2052`。

use std::path::{Path, PathBuf};

use denno_engine::gate_audit::ptx_has_entry;
use denno_engine::model::exp_pf;
use denno_engine::prof::{parse_sample_every, SAMPLE_EVERY_DEFAULT, SAMPLE_EVERY_MAX};
use denno_engine::quant;
use denno_engine::sampler;

/// 台帳のソース (feature の有無によらず読める)。
const GATE_AUDIT_SRC: &str = include_str!("../src/gate_audit.rs");

/// クレートの `src/` 配下の `.rs` を全部読む (gate_audit.rs 以外を見るため)。
fn source_files() -> Vec<(PathBuf, String)> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.extension().is_some_and(|x| x == "rs") {
                out.push(p);
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut paths = Vec::new();
    walk(&root, &mut paths);
    paths.sort();
    paths
        .into_iter()
        .map(|p| {
            let text = std::fs::read_to_string(&p)
                .unwrap_or_else(|e| panic!("{} が読めない: {e}", p.display()));
            (p, text)
        })
        .collect()
}

/// gate_audit.rs 以外のソース本文 (台帳の env が実在するかを見る)。
fn other_sources() -> Vec<(PathBuf, String)> {
    source_files()
        .into_iter()
        .filter(|(p, _)| p.file_name().is_some_and(|n| n != "gate_audit.rs"))
        .collect()
}

// ---------------------------------------------------------------------------
// 台帳 (DEFAULT_ON_GATES) の素朴なパーサ
// ---------------------------------------------------------------------------

/// 台帳 1 行。
#[derive(Debug)]
struct Row {
    env: String,
    ptx: String,
    entries: Vec<String>,
    path_env: String,
    on: String,
}

/// `text` の中で `key:` の後に来る最初の `"..."` を返す。
fn field(text: &str, key: &str) -> Option<String> {
    let mut from = 0;
    while let Some(i) = text[from..].find(key) {
        let at = from + i;
        // `path_env:` の中の `env:` を拾わない。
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

/// `on:` の式 (クォートされない関数パス) を行末まで取る。
fn on_field(text: &str) -> Option<String> {
    let at = text.find("on:")?;
    let after = &text[at + "on:".len()..];
    let end = after.find(|c| c == ',' || c == '\n').unwrap_or(after.len());
    let v = after[..end].trim();
    if v.is_empty() {
        None
    } else {
        Some(v.to_string())
    }
}

/// `"a", "b"` の並びから文字列を全部取る。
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

/// `DEFAULT_ON_GATES` の行を読む。
fn registry_rows() -> Vec<Row> {
    rows_after("pub const DEFAULT_ON_GATES")
}

/// task 3110: `OPT_IN_PTX_GATES` (既定 off のうち PTX を読むゲート) の行を読む。
fn opt_in_rows() -> Vec<Row> {
    rows_after("pub const OPT_IN_PTX_GATES")
}

/// `const_name` で始まる台帳の `GatePtx { .. }` 行を、出現順に読む。
fn rows_after(const_name: &str) -> Vec<Row> {
    let start = GATE_AUDIT_SRC
        .find(const_name)
        .unwrap_or_else(|| panic!("{const_name} が無い"));
    let table = &GATE_AUDIT_SRC[start..];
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
        let on = on_field(block).expect("on が無い");
        let e0 = block.find("entries:").expect("entries が無い");
        let arr0 = block[e0..].find('[').expect("entries の [ が無い") + e0;
        let arr1 = block[arr0..].find(']').expect("entries の ] が無い") + arr0;
        rows.push(Row {
            env,
            ptx,
            entries: quoted_list(&block[arr0 + 1..arr1]),
            path_env,
            on,
        });
        rest = &after[end..];
    }
    rows
}

// ---------------------------------------------------------------------------
// 台帳の完全性 (env / path_env / on が実ソースに存在する)
// ---------------------------------------------------------------------------

/// 台帳は非空で、各行の形が揃っている。
#[test]
fn registry_rows_are_well_formed() {
    let rows = registry_rows();
    assert!(rows.len() >= 30, "台帳が {} 行しかない", rows.len());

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
        assert!(
            r.on.trim_start_matches("||").trim().starts_with("crate::"),
            "{}: on が crate:: でない: {:?}",
            r.env,
            r.on
        );
    }
}

/// 台帳の env と `DENNO_*_PTX` は、gate_audit.rs 以外の実ソースで読まれている。
///
/// 台帳だけに名前があって実装が無い (改名漏れ・削除漏れ) を落とす。
#[test]
fn registry_envs_are_read_by_real_source() {
    let src = other_sources();
    assert!(!src.is_empty(), "src が読めない");

    for r in registry_rows() {
        let mut names = vec![r.env.clone()];
        if !r.path_env.is_empty() {
            names.push(r.path_env.clone());
        }
        for name in names {
            let needle = format!("\"{name}\"");
            assert!(
                src.iter().any(|(_, t)| t.contains(&needle)),
                "{name} は台帳にだけあり、実ソースで読まれていない"
            );
        }
    }
}

/// 台帳の `on:` が指すゲート関数は実ソースに `fn <name>` として存在する。
#[test]
fn registry_gate_functions_exist_in_source() {
    let src = other_sources();

    for r in registry_rows() {
        let path = r.on.trim_end_matches("()").trim();
        let func = path.rsplit("::").next().expect("on が空").trim();
        assert!(
            !func.is_empty(),
            "{}: on から関数名が取れない: {:?}",
            r.env,
            r.on
        );
        let needle = format!("fn {func}(");
        assert!(
            src.iter().any(|(_, t)| t.contains(&needle)),
            "{}: ゲート関数 {func} が実ソースに無い (on: {})",
            r.env,
            r.on
        );
    }
}

/// 台帳の PTX はツリーに実在し、entries は完全な名前で載っている。
#[test]
fn registry_ptx_entries_exist_with_exact_names() {
    let kernels = Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");

    for r in registry_rows() {
        let path = kernels.join(&r.ptx);
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("{} が読めない: {e}", path.display()));
        for name in &r.entries {
            assert!(
                ptx_has_entry(&text, name),
                "{}: {} に {name} が完全な名前で無い",
                r.env,
                r.ptx
            );
        }
    }
}

// ---------------------------------------------------------------------------
// ptx_has_entry: 接頭辞の取り違えをしない
// ---------------------------------------------------------------------------

/// 名前の直後が識別子文字なら別エントリ。接頭辞の一致で通さない。
#[test]
fn ptx_has_entry_rejects_prefix_collisions() {
    // 実在する組: `dno_mix_norm` は `dno_mix_norm_inj` の接頭辞。
    let text = ".visible .entry dno_mix_norm_inj(\n";
    assert!(
        !ptx_has_entry(text, "dno_mix_norm"),
        "接頭辞一致で通った (台帳の検査が嘘になる)"
    );
    assert!(ptx_has_entry(text, "dno_mix_norm_inj"));

    // 短い名前が単独でも居れば一致する。
    let both = ".entry dno_mix_norm(\n.entry dno_mix_norm_inj(\n";
    assert!(ptx_has_entry(both, "dno_mix_norm"));
    assert!(ptx_has_entry(both, "dno_mix_norm_inj"));

    // `$` も識別子文字として扱う (PTX の名前は `$` を含める)。
    assert!(!ptx_has_entry(".entry dno_a$b(", "dno_a"));

    // 区切り (空白・`(`・行末) は一致。
    assert!(ptx_has_entry(".entry dno_a (", "dno_a"));
    assert!(ptx_has_entry(".entry dno_a(", "dno_a"));
    assert!(ptx_has_entry(".entry dno_a", "dno_a"));

    // 空の名前は常に不一致 (`.entry ` が任意の行に当たるため)。
    assert!(!ptx_has_entry(".entry dno_a(", ""));
    assert!(!ptx_has_entry("", ""));

    // 既存の契約: 名前自体が `(` や `.` を含んでも文字どおり。
    assert!(ptx_has_entry(".entry dno_a(", "dno_a("));
    assert!(ptx_has_entry(".entry dno_a.b(", "dno_a.b"));

    // 実ファイルでも接頭辞の組が両方見つかる (境界判定で落ちない)。
    // `dno_mix_norm` は kernels_mix_dev.ptx、`dno_mix_norm_inj` は dev2 側。
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let dev = std::fs::read_to_string(dir.join("kernels_mix_dev.ptx"))
        .expect("kernels_mix_dev.ptx が読めない");
    let dev2 = std::fs::read_to_string(dir.join("kernels_mix_dev2.ptx"))
        .expect("kernels_mix_dev2.ptx が読めない");
    assert!(ptx_has_entry(&dev, "dno_mix_norm"));
    assert!(ptx_has_entry(&dev2, "dno_mix_norm_inj"));
    // 接頭辞の短い方は、長い方のファイルでは一致しない。
    assert!(!ptx_has_entry(&dev2, "dno_mix_norm"));
}

// ---------------------------------------------------------------------------
// 既定 off のゲートは台帳に載らない
// ---------------------------------------------------------------------------

/// 既定 off のゲート (legacy / 診断用) を台帳に載せない。
#[test]
fn default_off_gates_stay_out_of_registry() {
    const DEFAULT_OFF: [&str; 4] = [
        "DENNO_MIX_DEC_UPW",    // legacy。task 213 の lab で採否 no
        "DENNO_PF_MIX_INJ",     // 明示 on のときだけ PTX が要る
        "DENNO_GDN_GPU_CHECK",  // 診断専用 (CPU と GPU の突き合わせ)
        "DENNO_PF_QKV_PIN_DBG", // 診断用の 1 行
    ];
    let rows = registry_rows();
    for off in DEFAULT_OFF {
        assert!(
            !rows.iter().any(|r| r.env == off),
            "{off} は既定 off なのに台帳に載っている"
        );
        // ゲート自体が消えていないことも見る。
        assert!(
            GATE_AUDIT_SRC.contains(off) || other_sources().iter().any(|(_, t)| t.contains(off)),
            "{off} がソースからも消えた"
        );
    }
}

// ---------------------------------------------------------------------------
// 既定 off の公開パーサ: 未設定・不正値で false のまま
// ---------------------------------------------------------------------------

type BoolParse = fn(Option<&str>) -> bool;

/// 既定 off の実験ノブ (公開されている純関数)。
fn default_off_parsers() -> Vec<(&'static str, BoolParse)> {
    vec![
        (
            "quant::mmap_weights_from_value",
            quant::mmap_weights_from_value,
        ),
        (
            "quant::gguf_passthrough_from_value",
            quant::gguf_passthrough_from_value,
        ),
        (
            "exp_pf::chunk_balance_from_value",
            exp_pf::chunk_balance_from_value,
        ),
        (
            "exp_pf::chunk_balance_long_from_value",
            exp_pf::chunk_balance_long_from_value,
        ),
        (
            "exp_pf::dec_reseed_from_value",
            exp_pf::dec_reseed_from_value,
        ),
        (
            "exp_pf::gdn_wb_direct_from_value",
            exp_pf::gdn_wb_direct_from_value,
        ),
        (
            "exp_pf::gdn_wb_async_from_value",
            exp_pf::gdn_wb_async_from_value,
        ),
    ]
}

/// 不正値・空・空白・極端な数値で既定 off のまま (パニックしない)。
#[test]
fn default_off_parsers_reject_garbage() {
    let long = "x".repeat(4096);
    let garbage: [&str; 20] = [
        "",
        " ",
        "\t",
        "\n",
        "   \t ",
        "0",
        "00",
        "false",
        "off",
        "no",
        "banana",
        "2",
        "1e9",
        "NaN",
        "inf",
        "-1",
        "18446744073709551616",
        "999999999999999999999999999999",
        "\0",
        "オン",
    ];
    for (name, f) in default_off_parsers() {
        assert!(!f(None), "{name}: 未設定で false でない");
        for v in garbage {
            assert!(!f(Some(v)), "{name}: 不正値 {v:?} で true になった");
        }
        // 長い文字列でも panic しない。
        assert!(!f(Some(&long)), "{name}: 長い値で true になった");
        // 真値は受理する。
        for v in ["1", "true", "on", "yes"] {
            assert!(f(Some(v)), "{name}: 真値 {v:?} を受理しない");
        }
        // 決定的。
        assert_eq!(f(Some("TRUE")), f(Some("TRUE")), "{name}: 判定が揺れた");
    }
}

/// 既定 on のノブは未設定で true、明示的な false 値で false、タイポは既定のまま。
#[test]
fn default_on_parsers_keep_default_and_accept_explicit_off() {
    // (1) 行チャンク量子化と embed オンデマンド: 未設定・空・空白は true。
    for (name, f) in [
        (
            "quant::gguf_chunked_from_value",
            quant::gguf_chunked_from_value as BoolParse,
        ),
        (
            "quant::embed_ondemand_from_value",
            quant::embed_ondemand_from_value as BoolParse,
        ),
    ] {
        for v in [None, Some(""), Some(" "), Some("\t\n")] {
            assert!(f(v), "{name}: {v:?} で既定 on でない");
        }
        for v in ["0", "false", "no", "off", "OFF", "False", " 0 "] {
            assert!(!f(Some(v)), "{name}: 明示 off {v:?} を無視した");
        }
        // タイポは既定のまま (静かに経路を変えない)。
        assert!(f(Some("banana")), "{name}: タイポで off になった");
    }

    // (2) argmax fast: 既定 on。大小文字を無視して off を受ける。
    let argmax = sampler::argmax_fast_from_value;
    assert!(argmax(None), "argmax: 未設定で on でない");
    for v in ["0", "off", "OFF", "false", "no"] {
        assert!(!argmax(Some(v)), "argmax: off {v:?} を無視した");
    }
    for v in ["1", "TRUE", " On "] {
        assert!(argmax(Some(v)), "argmax: on {v:?} を無視した");
    }
    assert!(argmax(Some("banana")), "argmax: タイポで off になった");

    // (3) exp_pf の既定 on ノブ: 未設定・空は true、`0` で false。
    for (name, f) in [
        (
            "exp_pf::stream_nosync_from_value",
            exp_pf::stream_nosync_from_value as BoolParse,
        ),
        (
            "exp_pf::gdn_wb_last_from_value",
            exp_pf::gdn_wb_last_from_value as BoolParse,
        ),
        (
            "exp_pf::mix_gamma_cache_from_value",
            exp_pf::mix_gamma_cache_from_value as BoolParse,
        ),
    ] {
        assert!(f(None), "{name}: 未設定で on でない");
        assert!(f(Some("")), "{name}: 空で on でない");
        assert!(!f(Some("0")), "{name}: `0` で off にならない");
    }
}

// ---------------------------------------------------------------------------
// DENNO_PROFILE_SAMPLE のパーサ (prof)
// ---------------------------------------------------------------------------

/// 不正値は既定 1 へ、正の整数は受理、上限へ飽和、u64 溢れは既定へ。
#[test]
fn prof_sample_parser_is_total_and_saturating() {
    for v in [
        None,
        Some(""),
        Some(" "),
        Some("\t"),
        Some("0"),
        Some("banana"),
        Some("-1"),
        Some("1.5"),
        Some("18446744073709551616"), // u64 溢れ
        Some("999999999999999999999999999999"),
    ] {
        assert_eq!(
            parse_sample_every(v),
            SAMPLE_EVERY_DEFAULT,
            "{v:?} が既定 {SAMPLE_EVERY_DEFAULT} に落ちない"
        );
    }
    assert_eq!(parse_sample_every(Some("1")), 1);
    assert_eq!(parse_sample_every(Some("16")), 16);
    assert_eq!(parse_sample_every(Some(" 16 ")), 16);
    assert_eq!(parse_sample_every(Some("1000000")), SAMPLE_EVERY_MAX);
    assert_eq!(parse_sample_every(Some("999999999")), SAMPLE_EVERY_MAX);
    // 決定的。
    assert_eq!(
        parse_sample_every(Some(" 42 ")),
        parse_sample_every(Some(" 42 "))
    );
}

// ---------------------------------------------------------------------------
// task 3110: 既定 off のうち PTX を読む opt-in ゲートの台帳 (OPT_IN_PTX_GATES)
//
// 既定 on の台帳は起動時に監査されるが、opt-in ゲートは on にしたときだけ
// PTX を読むので、台帳が無いと「on にしたのに静かに従来経路へ落ちる」を
// 起動ログで見つけられない。ここは cuda feature 無しでも読める形で固定する。
// ---------------------------------------------------------------------------

/// `DEFAULT_OFF_GATES` のテーブル本文。
fn default_off_table_text() -> &'static str {
    let start = GATE_AUDIT_SRC
        .find("pub const DEFAULT_OFF_GATES")
        .expect("DEFAULT_OFF_GATES が無い");
    let table = &GATE_AUDIT_SRC[start..];
    match table.find("\n];") {
        Some(e) => &table[..e + 3],
        None => table,
    }
}

/// 台帳は非空で、各行の形が既定 on の台帳と同じ。
#[test]
fn task3110_opt_in_rows_are_well_formed() {
    let rows = opt_in_rows();
    assert!(rows.len() >= 7, "opt-in 台帳が {} 行しかない", rows.len());
    for r in &rows {
        assert!(r.env.starts_with("DENNO_"), "env 名が変: {:?}", r.env);
        assert!(r.ptx.ends_with(".ptx"), "ptx 名が変: {:?}", r.ptx);
        assert!(!r.ptx.contains('/'), "ptx はファイル名だけ: {:?}", r.ptx);
        assert!(!r.entries.is_empty(), "{}: entries が空", r.env);
        for name in &r.entries {
            assert!(name.starts_with("dno_"), "{}: {name:?}", r.env);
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

/// opt-in 台帳の env はすべて既定 off の台帳に載っている (分類漏れを落とす)。
/// 既定 on の台帳とは交差しない。
#[test]
fn task3110_opt_in_envs_are_default_off() {
    let off = default_off_table_text();
    let on_rows = registry_rows();
    for r in opt_in_rows() {
        let needle = format!("\"{}\"", r.env);
        assert!(
            off.contains(&needle),
            "{} が既定 off の台帳に無い (opt-in の分類漏れ)",
            r.env
        );
        assert!(
            !on_rows.iter().any(|o| o.env == r.env),
            "{} が既定 on の台帳にも載っている",
            r.env
        );
    }
}

/// env と `DENNO_*_PTX` は gate_audit.rs 以外の実ソースで読まれている。
#[test]
fn task3110_opt_in_envs_are_read_by_real_source() {
    let src = other_sources();
    for r in opt_in_rows() {
        let mut names = vec![r.env.clone()];
        if !r.path_env.is_empty() {
            names.push(r.path_env.clone());
        }
        for name in names {
            let needle = format!("\"{name}\"");
            assert!(
                src.iter().any(|(_, t)| t.contains(&needle)),
                "{name} は台帳にだけあり、実ソースで読まれていない"
            );
        }
    }
}

/// PTX はツリーに実在し、entries は完全な名前で載っている。
#[test]
fn task3110_opt_in_ptx_entries_exist_with_exact_names() {
    let kernels = Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    for r in opt_in_rows() {
        let path = kernels.join(&r.ptx);
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("{} が読めない: {e}", path.display()));
        for name in &r.entries {
            assert!(
                ptx_has_entry(&text, name),
                "{}: {} に {name} が完全な名前で無い",
                r.env,
                r.ptx
            );
        }
    }
}
