//! task 2212: `crates/denno-engine/src/cuda/` の `DENNO_*` env パーサ安全監査。
//!
//! 目的は 3 つ。どれも CPU だけで読める (GPU もドライバも要らない)。
//!
//! 1. **形の統一**: cuda の env パーサ (`*_from_value` / `parse_*`) はすべて
//!    第 1 引数が `Option<&str>`。env が無いときは `None` が渡るので、
//!    「未設定」と「空文字」と「不正値」を同じ純関数で扱える。
//! 2. **panic しない**: パーサ本体に `unwrap` / `expect` / `panic!` /
//!    `unreachable!` / `assert!` / 添字が無いことをソースで縛る。env は
//!    ユーザー入力なので、どんな文字列でも既定へ落ちるだけで落ちてはいけない。
//! 3. **既定の固定**: 既定 off の実験フラグは未設定・空・不正値で off、
//!    既定 on の採用済みゲートは明示的な偽値だけ off。さらに数値パーサは
//!    範囲外・桁あふれを既定へ丸める。
//!
//! cuda feature 無しでは公開パーサがコンパイルされないため、その場合は
//! ソースの静的検査だけを走らせる (`cargo test --release -p denno-engine
//! --test cuda_env_gates_audit_2212`)。パーサの実挙動は
//! `--features cuda` を付けたときに検証する (GPU は使わない)。
//!
//! 監査で見つけた実バグは 1 件: `q4_attn_mirror_limit_from` の MiB → バイト
//! 変換が `* 1024 * 1024` で、`DENNO_Q4_ATTN_MIRROR_MB` に巨大な値を入れると
//! 桁あふれした (release では黙って巻き戻り、debug では panic)。飽和乗算へ
//! 直したので、ここで `usize::MAX` が上限として残ることを縛る。

use std::collections::BTreeSet;

/// 監査対象の cuda ソース (feature の有無によらず読める)。
const SOURCES: &[(&str, &str)] = &[
    ("attn.rs", include_str!("../src/cuda/attn.rs")),
    ("ctx.rs", include_str!("../src/cuda/ctx.rs")),
    ("gdn.rs", include_str!("../src/cuda/gdn.rs")),
    ("gemm.rs", include_str!("../src/cuda/gemm.rs")),
    ("l2.rs", include_str!("../src/cuda/l2.rs")),
    ("mix.rs", include_str!("../src/cuda/mix.rs")),
    ("mod.rs", include_str!("../src/cuda/mod.rs")),
    ("moe_dec.rs", include_str!("../src/cuda/moe_dec.rs")),
    ("moe_pf.rs", include_str!("../src/cuda/moe_pf.rs")),
    ("pdl.rs", include_str!("../src/cuda/pdl.rs")),
    ("pf_chain.rs", include_str!("../src/cuda/pf_chain.rs")),
    ("qkv_post.rs", include_str!("../src/cuda/qkv_post.rs")),
];

/// ソースから取り出した env パーサ 1 本。
struct Parser {
    file: &'static str,
    name: String,
    sig: String,
    body: String,
}

/// `text` の `open` (バイト位置) から対応する `}` までを返す。`open` は `{`。
///
/// ブレースは ASCII なのでバイト走査で安全 (UTF-8 の継続バイトは 0x80 以上)。
fn braced(text: &str, open: usize) -> &str {
    let bytes = text.as_bytes();
    let mut depth = 0usize;
    for (i, b) in bytes.iter().enumerate().skip(open) {
        match b {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return &text[open..=i];
                }
            }
            _ => {}
        }
    }
    &text[open..]
}

/// `at` の `fn` がテスト関数 (`#[test]` / `#[tokio::test]` / `#[cfg(test)]`) か。
///
/// task 3644: テスト関数 `gdn_dec_v2_from_value_truth_table` が名前の形
/// (`*from_value*`) だけで env パーサとして抽出され、監査が落ちていた。
/// 本番の env パーサはテスト属性を持たない純関数なので、属性で除外する。
fn is_test_function(src: &str, at: usize) -> bool {
    let before = src[..at].trim_end();
    if !before.ends_with(']') {
        return false;
    }
    let Some(start) = before.rfind("#[") else {
        return false;
    };
    before[start..].contains("test")
}

/// `src` から env パーサ (`*_from_value` / `parse_*`) を全部取り出す。
///
/// 署名は 1 行 (このモジュールの規約) とし、`{` までを署名として扱う。
fn parsers_in(file: &'static str, src: &'static str) -> Vec<Parser> {
    let mut out = Vec::new();
    let mut from = 0usize;
    while let Some(rel) = src[from..].find("fn ") {
        let at = from + rel;
        // 直前が識別子文字なら別の識別子の一部 (`myfn ` 等) なので飛ばす。
        let prev = src[..at].chars().next_back();
        if prev.is_some_and(|c| c.is_alphanumeric() || c == '_') {
            from = at + 3;
            continue;
        }
        if is_test_function(src, at) {
            from = at + 3;
            continue;
        }
        let after = &src[at + 3..];
        let Some(paren) = after.find('(') else {
            from = at + 3;
            continue;
        };
        let name = after[..paren].trim().to_string();
        if !(name.contains("from_value") || name.starts_with("parse_")) {
            from = at + 3;
            continue;
        }
        let Some(brace) = after[paren..].find('{') else {
            from = at + 3;
            continue;
        };
        let sig = after[..paren + brace].to_string();
        let open = at + 3 + paren + brace;
        let body = braced(src, open).to_string();
        from = open + body.len();
        out.push(Parser {
            file,
            name,
            sig,
            body,
        });
    }
    out
}

fn all_parsers() -> Vec<Parser> {
    let mut out = Vec::new();
    for (file, src) in SOURCES {
        out.extend(parsers_in(file, src));
    }
    out
}

/// ソース中の `"DENNO_..."` リテラルから env 名を集める。
///
/// `"DENNO_X=..."` のような診断メッセージは env 名ではないので、`=` や `{`
/// が続くものは識別子部分だけを検査して名前としては採らない。
fn env_names(src: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut from = 0usize;
    while let Some(rel) = src[from..].find("\"DENNO_") {
        let start = from + rel + 1;
        let rest = &src[start..];
        let Some(end) = rest.find('"') else { break };
        let literal = &rest[..end];
        let ident_len = literal
            .char_indices()
            .find(|(_, c)| !(c.is_ascii_alphanumeric() || *c == '_' || *c == '-'))
            .map(|(i, _)| i)
            .unwrap_or(literal.len());
        let ident = &literal[..ident_len];
        assert!(
            ident
                .chars()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'),
            "env 名の識別子部分に使えない文字がある: {ident:?} (literal {literal:?})"
        );
        if ident_len == literal.len() {
            out.insert(ident.to_string());
        }
        from = start + end;
    }
    out
}

/// `src` から `fn <name>` の本体を取り出す (パーサ抽出の対象外の関数用)。
fn fn_body<'a>(src: &'a str, name: &str) -> Option<&'a str> {
    let needle = format!("fn {name}");
    let at = src.find(&needle)?;
    let rest = &src[at..];
    let brace = rest.find('{')?;
    Some(braced(src, at + brace))
}

// ---------------------------------------------------------------------------
// 静的検査 (cuda feature 無しでも走る)
// ---------------------------------------------------------------------------

/// パーサは 120 本以上あり、全部 `Option<&str>` を第 1 引数に取る。
///
/// `Option<&str>` 固定なので「未設定」を `None` 1 本で表せ、`&str` を直接
/// 受けて添字する形 (panic の温床) が混ざらない。
#[test]
fn every_parser_takes_option_str_first() {
    let parsers = all_parsers();
    assert!(
        parsers.len() >= 120,
        "env パーサが {} 本しか見つからない (抽出が壊れた?)",
        parsers.len()
    );
    for p in &parsers {
        assert!(
            p.sig.contains("Option<&str>"),
            "{}::{} の第 1 引数が Option<&str> でない: {}",
            p.file,
            p.name,
            p.sig
        );
        assert!(
            !p.sig.contains('\n'),
            "{}::{} の署名が複数行 (抽出の前提が崩れた): {}",
            p.file,
            p.name,
            p.sig
        );
    }
}

/// パーサ本体に panic しうる構文を置かない。
///
/// env は外部入力なので、どんな文字列でも既定へ落ちるだけでなければならない。
/// 添字 (`[0]` / `[1]` / `[i]`) も長さ 0 の入力で panic するので禁止する。
#[test]
fn parser_bodies_have_no_panic_constructs() {
    const BANNED: &[&str] = &[
        "unwrap(",
        ".expect(",
        "panic!",
        "unreachable!",
        "assert!",
        "[0]",
        "[1]",
        "[i]",
        "[idx]",
    ];
    for p in all_parsers() {
        for bad in BANNED {
            assert!(
                !p.body.contains(bad),
                "{}::{} の本体に `{}` がある (env 不正値で panic しうる)",
                p.file,
                p.name,
                bad
            );
        }
    }
}

/// パーサ本体は純関数 (env を直接読まない) で、大きさも妥当。
///
/// env を読むのは `*_on()` / `*_enabled()` の側 1 箇所だけ、という規約。
/// パーサが env を読むと、テストで入力を作れず既定を固定できない。
#[test]
fn parser_bodies_are_pure_and_bounded() {
    for p in all_parsers() {
        assert!(
            !p.body.contains("env::var"),
            "{}::{} が本体で env を読んでいる (純関数でない)",
            p.file,
            p.name
        );
        assert!(
            !p.body.trim().is_empty(),
            "{}::{} の本体が空",
            p.file,
            p.name
        );
        assert!(
            p.body.len() < 4000,
            "{}::{} の本体が {} B と大きすぎる (抽出が暴走した?)",
            p.file,
            p.name,
            p.body.len()
        );
    }
}

/// 既定 off の実験フラグは、未設定 (`None`) を明示的に false へ落とす。
///
/// ここに載せるのは「既定 off」が仕様のフラグだけ。既定 on に採用済みの
/// ゲート (`seg_*` など) はここに入れない。判定は 2 つの形だけを許す:
/// - `None => false` を持つ (偽値リスト方式)
/// - `!matches!` を使わない `matches!(...)` (真値リスト方式)
#[test]
fn default_off_parsers_return_false_when_unset() {
    const DEFAULT_OFF: &[&str] = &[
        "mix_pf_fast_from_value",
        "mix_inj_from_value",
        "mix_stage_from_value",
        "pf_ssm_gemm_gpu_from_value",
        "gdn_pf_wy7_from_value",
        "gdn_pf_wy6_from_value",
        "gdn_pf_wy_from_value",
        "parse_kv_bf16",
        "parse_attn_fdec_khx",
        "mma_i8_from_value",
        "pf_pin_stage_from_value",
        "parse_gdn_submit_sync",
        "parse_gdn_submit_dump",
        "parse_gemv_fp16",
        "parse_enabled",
        "chain_big_from_value",
        "seg_gu8_from_value",
        "moe_grouped_gpu_from_value",
    ];
    let parsers = all_parsers();
    for name in DEFAULT_OFF {
        let hits: Vec<&Parser> = parsers.iter().filter(|p| p.name == *name).collect();
        assert!(!hits.is_empty(), "既定 off の {name} が見つからない");
        for p in hits {
            let explicit_false = p.body.contains("None => false");
            let truthy_list = p.body.contains("matches!") && !p.body.contains("!matches!");
            assert!(
                explicit_false || truthy_list,
                "{}::{} が既定 off の形でない: {}",
                p.file,
                p.name,
                p.body
            );
        }
    }
}

/// env 名の規約: `DENNO_` + 大文字英数と `_` だけ、48 文字以内。
///
/// 小文字や `-` が混ざると別の env を指してしまう (シェルでは大文字小文字が
/// 別物)。また `/home` やメール様の文字列を env 名にしない (secret-free)。
#[test]
fn env_names_are_uppercase_and_bounded() {
    let mut all = BTreeSet::new();
    for (file, src) in SOURCES {
        let names = env_names(src);
        for n in &names {
            assert!(
                n.starts_with("DENNO_"),
                "{file}: {n} が DENNO_ で始まらない"
            );
            assert!(
                n.chars()
                    .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'),
                "{file}: env 名 {n} に使えない文字がある"
            );
            assert!(n.len() <= 48, "{file}: env 名 {n} が長すぎる");
        }
        all.extend(names);
    }
    assert!(
        all.len() >= 200,
        "cuda の env 名が {} 本しかない (抽出が壊れた?)",
        all.len()
    );
}

/// MiB → バイト変換は飽和乗算であること (桁あふれの再発防止)。
///
/// 値はユーザー入力なので `usize::MAX` 付近で `* 1024 * 1024` が巻き戻ると
/// 上限が 0 や極小になり、ミラーが黙って消える (debug では panic)。
#[test]
fn mirror_limit_conversion_is_saturating_in_source() {
    let body = SOURCES
        .iter()
        .find_map(|(_, src)| fn_body(src, "q4_attn_mirror_limit_from"))
        .expect("q4_attn_mirror_limit_from が無い");
    assert!(
        body.contains("saturating_mul"),
        "MiB → バイト変換が飽和乗算でない: {body}"
    );
    assert!(
        !body.contains("* 1024"),
        "飽和しない `* 1024` が残っている: {body}"
    );
}

// ---------------------------------------------------------------------------
// 実挙動 (cuda feature 有り。純関数なので GPU は要らない)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
mod runtime {
    use denno_engine::cuda::*;

    /// 不正値のコーパス。空・空白・非数・負・小数・16 進・桁あふれ・NUL・
    /// 置換文字・巨大文字列を 1 巡する。
    fn malformed() -> Vec<String> {
        let mut v: Vec<String> = [
            "",
            " ",
            "\t",
            "\n",
            "banana",
            "2",
            "-1",
            "1.5",
            "0x10",
            "TRUE ",
            "on ",
            "off ",
            "18446744073709551616",
            "99999999999999999999999999999999999999",
            "\0",
            "\u{FFFD}",
            "=1",
            "1 2",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        v.push("x".repeat(4096));
        v
    }

    /// 同じ入力で 2 回呼んで同じ値になる (決定性) ことだけを確かめるマクロ。
    macro_rules! deterministic {
        ($p:path) => {{
            for s in malformed() {
                let a = $p(Some(s.as_str()));
                let b = $p(Some(s.as_str()));
                assert_eq!(a, b, concat!(stringify!($p), " が入力 {:?} で揺れた"), s);
            }
        }};
    }

    /// 既定 off の実験フラグ: 未設定・空・空白・不正値はすべて off。
    ///
    /// 明示的な真値 (`1` / `on` / `true`、`yes` を受けるものは `yes`) だけ on。
    #[test]
    fn default_off_flags_fall_back_to_off() {
        for bad in ["", " ", "\t", "banana", "2", "-1", "1.5", "0x10", "\0"] {
            assert!(!chain_big_from_value(Some(bad)), "chain_big: {bad:?}");
            assert!(
                !moe_grouped_gpu_from_value(Some(bad)),
                "moe_grouped_gpu: {bad:?}"
            );
            assert!(!seg_gu8_from_value(Some(bad)), "seg_gu8: {bad:?}");
            assert!(
                !dec_sync_stream_from_value(Some(bad)),
                "dec_sync_stream: {bad:?}"
            );
        }
        assert!(!chain_big_from_value(None));
        assert!(!moe_grouped_gpu_from_value(None));
        assert!(!seg_gu8_from_value(None));
        assert!(!dec_sync_stream_from_value(None));

        for on in ["1", "on", "true", "yes", "ON", " on "] {
            assert!(chain_big_from_value(Some(on)), "chain_big: {on:?}");
            assert!(seg_gu8_from_value(Some(on)), "seg_gu8: {on:?}");
            assert!(
                dec_sync_stream_from_value(Some(on)),
                "dec_sync_stream: {on:?}"
            );
        }
        for on in ["1", "on", "true"] {
            assert!(moe_grouped_gpu_from_value(Some(on)), "moe_grouped: {on:?}");
        }
        // moe_grouped は大文字と `yes` を受けない (大小・語彙の規約が違う)。
        assert!(!moe_grouped_gpu_from_value(Some("ON")));
        assert!(!moe_grouped_gpu_from_value(Some("yes")));
    }

    /// 既定 off で「明示的な偽値リストだけ off」の型: 未知の値は on に倒れる。
    ///
    /// これは意図した規約 (切り戻しは 4 語 + 空だけ)。既定 (None) は off のまま。
    #[test]
    fn pf_pin_stage_is_off_by_default_but_unknown_means_on() {
        assert!(!pf_pin_stage_from_value(None));
        for off in ["", " ", "0", "off", "false", "no", "OFF", " No "] {
            assert!(!pf_pin_stage_from_value(Some(off)), "{off:?}");
        }
        for on in ["1", "on", "true", "yes", "banana", "2"] {
            assert!(pf_pin_stage_from_value(Some(on)), "{on:?}");
        }
    }

    /// 既定 on の採用済みゲート: 未設定・空は on、明示的な偽値だけ off。
    #[test]
    fn default_on_gates_keep_their_disable_tokens() {
        let gates: [(&str, fn(Option<&str>) -> bool); 7] = [
            ("seg_gu_fuse", seg_gu_fuse_from_value),
            ("seg_gu16", seg_gu16_from_value),
            ("seg_dn8", seg_dn8_from_value),
            ("seg_k", seg_k_from_value),
            ("head_fast", head_fast_from_value),
            ("dec_pin_small", dec_pin_small_from_value),
            ("dec_pro_async", dec_pro_async_from_value),
        ];
        for (name, f) in gates {
            assert!(f(None), "{name}: 未設定が off になった");
            for on in ["", " ", "1", "on", "true", "yes", "banana"] {
                assert!(f(Some(on)), "{name}: {on:?} が off になった");
            }
            for off in ["0", "off", "false", "no"] {
                assert!(!f(Some(off)), "{name}: {off:?} が on のまま");
            }
        }
        // `dec_overlap` は 3 語 (`0` / `off` / `false`) だけを偽値にし、`no` と
        // 空は on のまま (task 155 の規約。他ゲートと語彙が違う)。
        assert!(dec_overlap_from_value(None));
        for on in ["", "no", "NO", "banana"] {
            assert!(dec_overlap_from_value(Some(on)), "dec_overlap: {on:?}");
        }
        for off in ["0", "off", "false"] {
            assert!(!dec_overlap_from_value(Some(off)), "dec_overlap: {off:?}");
        }
    }

    /// `0` だけを off にする型 (`DENNO_GPU_Q4_CHAIN`) と、3 語を off にする型
    /// (`DENNO_PF_OVERLAP` / `DENNO_PF_QK_OVERLAP`) を分けて固定する。
    ///
    /// q4_chain は「タイポで静かに経路が変わるのを避ける」ため `"0"` 以外を
    /// すべて on に倒す。pf_overlap 系は `0` / `false` / `off` の 3 語。
    #[test]
    fn zero_or_three_words_disable_the_chain_and_pf_overlap() {
        assert!(parse_q4_chain(None));
        assert!(!parse_q4_chain(Some("0")));
        for on in ["", "off", "false", "no", "banana"] {
            assert!(parse_q4_chain(Some(on)), "q4_chain: {on:?} が off になった");
        }

        for f in [
            parse_pf_overlap as fn(Option<&str>) -> bool,
            parse_pf_qk_overlap,
        ] {
            assert!(f(None));
            for on in ["", "no", "banana"] {
                assert!(f(Some(on)), "{on:?} が off になった");
            }
            for off in ["0", "false", "off"] {
                assert!(!f(Some(off)), "{off:?} が on のまま");
            }
        }
    }

    /// GDN の beta/alpha ゲートは既定 on、空だけ off (`no` も on に倒れる)。
    #[test]
    fn gdn_ba_gates_are_on_by_default() {
        assert!(parse_gdn_ba_gpu(None));
        assert!(parse_gdn_ba_order_fix(None));
        for off in ["0", "off", "false", "no", ""] {
            assert!(!parse_gdn_ba_gpu(Some(off)), "{off:?}");
            assert!(!parse_gdn_ba_order_fix(Some(off)), "{off:?}");
        }
        assert!(parse_gdn_ba_gpu(Some("banana")));
        assert!(parse_gdn_ba_order_fix(Some("banana")));
    }

    /// 数値パーサ: 既定値・範囲外・非数は既定へ、範囲内はその値へ。
    #[test]
    fn numeric_parsers_clamp_or_fall_back() {
        // dn8 rows: 既定 8。r2/r6/r8/r12/r16 を受ける。
        assert_eq!(gdn_dn8_rows_from_value(None), 8);
        assert_eq!(gdn_dn8_rows_from_value(Some("")), 8);
        assert_eq!(gdn_dn8_rows_from_value(Some("banana")), 8);
        for (s, want) in [
            ("dn8r2", 2),
            ("d8r6", 6),
            ("dn8ar8", 8),
            ("dn8r12", 12),
            ("d8ar16", 16),
        ] {
            assert_eq!(gdn_dn8_rows_from_value(Some(s)), want, "{s}");
        }

        // dn6 rows (GDN / mix) は既定 2。r1/r4/r6/(mix は r8) を受ける。
        assert_eq!(gdn_dn6_rows_from_value(None), 2);
        assert_eq!(gdn_dn6_rows_from_value(Some("banana")), 2);
        assert_eq!(gdn_dn6_rows_from_value(Some("dn6r1")), 1);
        assert_eq!(gdn_dn6_rows_from_value(Some("dn6r4")), 4);
        assert_eq!(gdn_dn6_rows_from_value(Some("dn6r6")), 6);
        assert_eq!(mix_dn6_rows_from_value(None), 2);
        assert_eq!(mix_dn6_rows_from_value(Some("dn6r8")), 8);
        assert_eq!(mix_dn6_rows_from_value(Some("dn6")), 2);

        // head の dn6 rows: 既定 4、v5 系と偽値は 0 (= v5 へ戻す)。
        assert_eq!(head_dn6_rows_from_value(None), 4);
        assert_eq!(head_dn6_rows_from_value(Some("banana")), 4);
        for off in ["v5", "1", "on", "true", "0", "off", "false", "no"] {
            assert_eq!(head_dn6_rows_from_value(Some(off)), 0, "{off:?}");
        }

        // v3 rows: 既定 8、8/16/32/64 だけ受ける。
        assert_eq!(parse_v3_rows(None), 8);
        assert_eq!(parse_v3_rows(Some("7")), 8);
        assert_eq!(parse_v3_rows(Some("64")), 64);

        // hcblk: 32..=1024 の 32 の倍数だけ。範囲外・非倍数は既定 32。
        assert_eq!(parse_dec_mix_hcblk(None), 32);
        assert_eq!(parse_dec_mix_hcblk(Some("64")), 64);
        assert_eq!(parse_dec_mix_hcblk(Some("1000")), 32);
        assert_eq!(parse_dec_mix_hcblk(Some("2048")), 32);
        assert_eq!(parse_dec_mix_hcblk(Some("banana")), 32);
        assert_eq!(parse_dec_mix_hcblk(Some("-32")), 32);

        // upq8: 既定 4。0/空は 0、u4 は 3。
        assert_eq!(mix_upq8_from_value(None), 4);
        assert_eq!(mix_upq8_from_value(Some("")), 0);
        assert_eq!(mix_upq8_from_value(Some("0")), 0);
        assert_eq!(mix_upq8_from_value(Some("u4")), 3);
        assert_eq!(mix_upq8_from_value(Some("banana")), 4);
    }

    /// 複合値を返すパーサの既定と切り替え。
    #[test]
    fn tuple_parsers_have_stable_defaults() {
        // mix_qk の既定は (Dn7, V5)。
        assert_eq!(mix_qk_from_value(None), (MixGemv::Dn7, MixGemv::V5));
        assert_eq!(mix_qk_from_value(Some("")), (MixGemv::Dn7, MixGemv::V5));
        assert_eq!(
            mix_qk_from_value(Some("banana")),
            (MixGemv::Dn7, MixGemv::V5)
        );
        assert_eq!(mix_qk_from_value(Some("0")), (MixGemv::Old, MixGemv::Old));
        assert_eq!(mix_qk_from_value(Some("v5")), (MixGemv::V5, MixGemv::V5));

        // mix_zc は既定 (false, false)。
        assert_eq!(mix_zc_from_value(None), (false, false));
        assert_eq!(mix_zc_from_value(Some("")), (false, false));
        assert_eq!(mix_zc_from_value(Some("banana")), (false, false));
        assert_eq!(mix_zc_from_value(Some("x")), (true, false));
        assert_eq!(mix_zc_from_value(Some("out")), (false, true));
        assert_eq!(mix_zc_from_value(Some("1")), (true, true));
        assert_eq!(mix_zc_from_value(Some("os")), (false, true));

        // zc の H2D 別ストリームは既定 off。
        assert!(!mix_zc_h2d_stream_from_value(None));
        assert!(!mix_zc_h2d_stream_from_value(Some("banana")));
        assert!(mix_zc_h2d_stream_from_value(Some("stream")));
        assert!(mix_zc_h2d_stream_from_value(Some("os")));
        assert!(!mix_zc_h2d_stream_from_value(Some("x")));
    }

    /// dn8 の「全形」と out の dn7 選択。
    #[test]
    fn dn8_and_out_dn7_selection_is_token_based() {
        assert!(gdn_dn8_all_from_value(None));
        assert!(!gdn_dn8_all_from_value(Some("")));
        assert!(!gdn_dn8_all_from_value(Some("dn8")));
        assert!(!gdn_dn8_all_from_value(Some("banana")));
        assert!(gdn_dn8_all_from_value(Some("dn8a")));
        assert!(gdn_dn8_all_from_value(Some("dn8ax")));
        assert!(gdn_dn8_all_from_value(Some("dn8o7")));

        assert!(gdn_out_dn7_from_value(None));
        assert!(gdn_out_dn7_from_value(Some("dn8o7")));
        assert!(!gdn_out_dn7_from_value(Some("dn8ar4")));
        assert!(!gdn_out_dn7_from_value(Some("")));
        assert!(!gdn_out_dn7_from_value(Some("banana")));
    }

    /// `parse_keep_experts` は既定を引数で受ける (呼び出し側の既定を尊重する)。
    ///
    /// 明示的な真値・偽値だけが既定を上書きし、未知の値は呼び出し側の既定へ
    /// 落ちる (ここが「既定 off のフラグに不正値を入れても on にならない」根拠)。
    #[test]
    fn keep_experts_respects_the_caller_default() {
        assert!(parse_keep_experts(None, true));
        assert!(!parse_keep_experts(None, false));
        for on in ["1", "on", "true", "yes", "ON"] {
            assert!(parse_keep_experts(Some(on), false), "{on:?}");
        }
        for off in ["0", "off", "false", "no"] {
            assert!(!parse_keep_experts(Some(off), true), "{off:?}");
        }
        for garbage in ["", " ", "banana", "2", "-1", "\0"] {
            assert_eq!(parse_keep_experts(Some(garbage), true), true, "{garbage:?}");
            assert_eq!(
                parse_keep_experts(Some(garbage), false),
                false,
                "{garbage:?}"
            );
        }
        // alloc_force_chunk は既定 on の固定。
        assert!(alloc_force_chunk_from_value(None));
        assert!(!alloc_force_chunk_from_value(Some("0")));
        assert!(alloc_force_chunk_from_value(Some("banana")));
    }

    /// ミラー上限: 既定 3584 MiB、0 は 0、巨大値は飽和して巻き戻らない。
    #[test]
    fn mirror_limit_saturates_instead_of_wrapping() {
        const MIB: usize = 1024 * 1024;
        assert_eq!(q4_attn_mirror_limit_from(None), 3584 * MIB);
        assert_eq!(q4_attn_mirror_limit_from(Some(16)), 16 * MIB);
        assert_eq!(q4_attn_mirror_limit_from(Some(0)), 0);
        assert_eq!(q4_attn_mirror_limit_from(Some(usize::MAX)), usize::MAX);
        assert_eq!(
            q4_attn_mirror_limit_from(Some(usize::MAX / MIB + 1)),
            usize::MAX
        );
        // 巻き戻ると 0 になる値 (2^44 MiB = 2^64 B) でも 0 にしない。
        if usize::BITS == 64 {
            assert_eq!(q4_attn_mirror_limit_from(Some(1 << 44)), usize::MAX);
        }
    }

    /// 不正値コーパスでどのパーサも panic せず、2 回呼んで同じ値になる。
    #[test]
    fn all_public_parsers_are_panic_free_and_deterministic() {
        deterministic!(chain_big_from_value);
        deterministic!(moe_grouped_gpu_from_value);
        deterministic!(seg_gu_fuse_from_value);
        deterministic!(seg_gu8_from_value);
        deterministic!(seg_gu16_from_value);
        deterministic!(seg_dn8_from_value);
        deterministic!(seg_k_from_value);
        deterministic!(dec_sync_stream_from_value);
        deterministic!(dec_pin_small_from_value);
        deterministic!(dec_overlap_from_value);
        deterministic!(dec_pro_async_from_value);
        deterministic!(head_fast_from_value);
        deterministic!(head_dn7_from_value);
        deterministic!(head_dn6_rows_from_value);
        deterministic!(parse_q4_chain);
        deterministic!(parse_pf_overlap);
        deterministic!(parse_pf_qk_overlap);
        deterministic!(parse_gdn_ba_gpu);
        deterministic!(parse_gdn_ba_order_fix);
        deterministic!(gdn_dn8_rows_from_value);
        deterministic!(gdn_dn8_all_from_value);
        deterministic!(gdn_dn6_rows_from_value);
        deterministic!(gdn_out_dn7_from_value);
        deterministic!(mix_dn6_rows_from_value);
        deterministic!(mix_upq8_from_value);
        deterministic!(mix_qk_from_value);
        deterministic!(mix_zc_from_value);
        deterministic!(mix_zc_h2d_stream_from_value);
        deterministic!(parse_v3_rows);
        deterministic!(parse_dec_mix_hcblk);
        deterministic!(alloc_force_chunk_from_value);
        deterministic!(router_fused_from_value);
        deterministic!(pf_pin_stage_from_value);

        // 2 引数のものは既定を両方試す。
        for s in malformed() {
            let a = parse_keep_experts(Some(s.as_str()), true);
            let b = parse_keep_experts(Some(s.as_str()), true);
            assert_eq!(a, b, "parse_keep_experts が {s:?} で揺れた");
        }
    }

    /// `None` はすべての公開パーサで panic しない (未設定の経路)。
    #[test]
    fn all_public_parsers_accept_unset() {
        assert!(!chain_big_from_value(None));
        assert!(!moe_grouped_gpu_from_value(None));
        assert!(seg_gu_fuse_from_value(None));
        assert!(!seg_gu8_from_value(None));
        assert!(seg_gu16_from_value(None));
        assert!(seg_dn8_from_value(None));
        assert!(seg_k_from_value(None));
        assert!(!dec_sync_stream_from_value(None));
        assert!(dec_pin_small_from_value(None));
        assert!(dec_overlap_from_value(None));
        assert!(dec_pro_async_from_value(None));
        assert!(head_fast_from_value(None));
        assert!(head_dn7_from_value(None));
        assert_eq!(head_dn6_rows_from_value(None), 4);
        assert!(parse_q4_chain(None));
        assert!(parse_pf_overlap(None));
        assert!(parse_pf_qk_overlap(None));
        assert!(parse_gdn_ba_gpu(None));
        assert!(parse_gdn_ba_order_fix(None));
        assert_eq!(gdn_dn8_rows_from_value(None), 8);
        assert!(gdn_dn8_all_from_value(None));
        assert_eq!(gdn_dn6_rows_from_value(None), 2);
        assert!(gdn_out_dn7_from_value(None));
        assert_eq!(mix_dn6_rows_from_value(None), 2);
        assert_eq!(mix_upq8_from_value(None), 4);
        assert_eq!(mix_qk_from_value(None), (MixGemv::Dn7, MixGemv::V5));
        assert_eq!(mix_zc_from_value(None), (false, false));
        assert!(!mix_zc_h2d_stream_from_value(None));
        assert_eq!(parse_v3_rows(None), 8);
        assert_eq!(parse_dec_mix_hcblk(None), 32);
        assert!(alloc_force_chunk_from_value(None));
        assert!(router_fused_from_value(None));
        assert!(!pf_pin_stage_from_value(None));
        assert_eq!(q4_attn_mirror_limit_from(None), 3584 * 1024 * 1024);
    }
}
