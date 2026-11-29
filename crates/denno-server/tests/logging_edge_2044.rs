//! Task 2044: `denno_server::logging` の制御文字エスケープ・秘匿・非有限 latency。
//!
//! `logging_edge_1019.rs` (パススルー / キュー / 並行) と
//! `access_log_corr_1696.rs` (相関 / ミドルウェア経路) を補完し、
//! `access_log_line` / `redact_query` / `redact_path_and_query` の
//! 次の契約を固定する:
//!
//!   1. 制御文字 (`\r` `\n` `\t` NUL および全 C0) を含む入力でも出力は
//!      1 行の妥当な JSON で、生の制御バイトを含まず、往復で元の値に戻る
//!   2. 引用符・バックスラッシュは必ずエスケープされ、往復で一致する
//!   3. 非 ASCII UTF-8 (日本語・アクセント・結合文字・ギリシャ文字) は
//!      文字単位で往復し、有効な UTF-8 のまま出力される
//!   4. NaN / ±Inf / 負値は `latency_ms` と `duration_ms` の両方で 0.0 に
//!      丸められ、有限値 (極値・非正規化数・-0.0) は値が変わらない
//!   5. 秘匿はクエリの「名前が完全一致する」パラメータの値だけに働き、
//!      大文字小文字を無視し、名前・順序・区切りを保ち、冪等である
//!   6. ヘッダ値は独立フィールドとして現れず、秘密は path の値の中だけに
//!      閉じ込められる
//!
//! CPU のみ・固定入力のみ (時刻以外に非決定な要素は使わない)。

use denno_server::{access_log_line, is_sensitive_query_name, redact_path_and_query, redact_query};
use serde_json::Value;

// ---------- 共通ヘルパ ----------

/// 出力が「1 行の妥当な JSON」であることを検査してパース結果を返す。
/// 生の制御バイト (0x00-0x1F) が 1 個でも残っていれば失敗。
fn parse_single_line(line: &str) -> Value {
    assert!(!line.contains('\n'), "生の LF が残っている: {line:?}");
    assert!(!line.contains('\r'), "生の CR が残っている: {line:?}");
    for (i, b) in line.bytes().enumerate() {
        assert!(
            b >= 0x20,
            "生の制御バイト 0x{b:02x} が offset {i} に残っている: {line:?}"
        );
    }
    // String なので UTF-8 妥当性は型で保証済み。strict な JSON として読めること。
    serde_json::from_str(line).unwrap_or_else(|e| panic!("JSON として読めない ({e}): {line:?}"))
}

fn line_for(path: &str, request_id: &str, latency: f64) -> String {
    access_log_line("GET", path, 200, latency, request_id)
}

// ---------- 1. 制御文字 (NUL を含む) ----------

/// `\r` `\n` `\t` NUL を含む path / request_id でも 1 行 JSON になり、
/// 生の制御バイトを残さず、往復で完全一致する。
#[test]
fn nul_cr_lf_tab_in_path_and_request_id_round_trip() {
    let path = "/v1/x?a=\r\n\tb&nul=\u{0}end";
    let request_id = "rid-\u{0}\r\n\t\"q\"\\z";
    let line = line_for(path, request_id, 3.25);

    let v = parse_single_line(&line);
    assert_eq!(v["path"], path, "path が往復で一致しない");
    assert_eq!(v["request_id"], request_id, "request_id が往復で一致しない");
    // NUL は \u0000、CR/LF/TAB は短縮エスケープで出る (生バイトではない)。
    assert!(
        line.contains("\\u0000"),
        "NUL が \\u0000 にエスケープされていない: {line}"
    );
    assert!(line.contains("\\r"), "CR がエスケープされていない: {line}");
    assert!(line.contains("\\n"), "LF がエスケープされていない: {line}");
    assert!(line.contains("\\t"), "TAB がエスケープされていない: {line}");
    assert!(!line.as_bytes().contains(&0), "生の NUL が出力に残っている");
}

/// 全 C0 制御文字 (0x00-0x1F) を並べても、出力は 1 行の妥当な JSON で
/// 往復一致する (エスケープ漏れの文字が無いこと)。
#[test]
fn all_c0_controls_are_escaped_and_round_trip() {
    let controls: String = (0u8..=0x1f).map(char::from).collect();
    let path = format!("/v1/all?c={controls}&after=ok");
    let request_id = format!("rid-{controls}");
    let line = line_for(&path, &request_id, 1.0);

    let v = parse_single_line(&line);
    assert_eq!(v["path"], path, "C0 制御文字が往復で一致しない");
    assert_eq!(
        v["request_id"], request_id,
        "request_id の C0 が往復で一致しない"
    );
    // 0x00 から 0x1F のどれも生では出ていない (上の parse_single_line が担保)。
    // 念のため 0x1B (ESC) と 0x07 (BEL) のエスケープ形も確認する。
    assert!(
        line.contains("\\u001b"),
        "ESC がエスケープされていない: {line}"
    );
    assert!(
        line.contains("\\u0007"),
        "BEL がエスケープされていない: {line}"
    );
}

// ---------- 2. 引用符・バックスラッシュ ----------

/// 引用符とバックスラッシュが混在しても、各文字が 1 回ずつ正しく
/// エスケープされ、往復で元の値に戻る。
#[test]
fn quotes_and_backslashes_escape_exactly_once() {
    let path = r#"/v1/q?x="a\"b"&y=\\&z="""#;
    let request_id = r#"rid-"-\\-"#;
    let line = line_for(path, request_id, 2.5);

    let v = parse_single_line(&line);
    assert_eq!(
        v["path"], path,
        "path の引用符/バックスラッシュが往復で一致しない"
    );
    assert_eq!(
        v["request_id"], request_id,
        "request_id の引用符が往復で一致しない"
    );

    // path の `"` 3 個 + request_id の `"` 2 個 + キー側の引用符は数えない。
    // 生の `"` はキー/区切りの構造だけなので、値の中の `"` は必ず `\"`。
    assert!(
        line.contains("\\\""),
        "引用符がエスケープされていない: {line}"
    );
    assert!(
        line.contains("\\\\"),
        "バックスラッシュがエスケープされていない: {line}"
    );
    // 二重エスケープ (`\\\\\\\"`) のような過剰エスケープが無いこと。
    assert!(!line.contains("\\\\\\\\\\\""), "過剰なエスケープ: {line}");
}

// ---------- 3. 非 ASCII UTF-8 ----------

/// 日本語・アクセント・結合文字・ギリシャ文字を含むパスが、文字単位で
/// 往復し、`\uXXXX` 化されず有効な UTF-8 のまま 1 行に出る。
#[test]
fn non_ascii_utf8_paths_round_trip_unescaped() {
    let path = "/v1/日本語/é/é/e\u{301}/αβγ?q=値&タグ=二";
    let request_id = "rid-日本語-é-αβγ";
    let line = line_for(path, request_id, 4.0);

    let v = parse_single_line(&line);
    assert_eq!(v["path"], path, "非 ASCII パスが往復で一致しない");
    assert_eq!(
        v["request_id"], request_id,
        "非 ASCII request_id が往復で一致しない"
    );
    assert!(
        line.contains("日本語"),
        "日本語が生の UTF-8 で出ていない: {line}"
    );
    assert!(
        line.contains("αβγ"),
        "ギリシャ文字が生の UTF-8 で出ていない: {line}"
    );
    assert!(
        !line.contains("\\u65e5"),
        "日本語が \\u エスケープされた: {line}"
    );
    // バイト長 > 文字長 (マルチバイトが潰れていないことの傍証)。
    assert!(
        path.len() > path.chars().count(),
        "入力がマルチバイトでない"
    );
}

// ---------- 4. 非有限 latency ----------

/// NaN (符号・payload 違い) / ±Inf / 負値は両方の latency フィールドで
/// 0.0 になり、`null` にはならない。呼び出し間で状態を持ち越さない。
#[test]
fn non_finite_latencies_clamp_to_zero_in_both_fields() {
    let bad = [
        f64::NAN,
        f64::from_bits(0x7ff8_0000_0000_0001), // payload 付き quiet NaN
        f64::from_bits(0xfff0_0000_0000_0001), // 符号付き NaN
        f64::INFINITY,
        f64::NEG_INFINITY,
        -1.0,
        -f64::MIN_POSITIVE,
        -1.0e300,
    ];
    for input in bad {
        let line = line_for("/health", "rid-2044-nonfinite", input);
        let v = parse_single_line(&line);
        for key in ["latency_ms", "duration_ms"] {
            let got = v[key]
                .as_f64()
                .unwrap_or_else(|| panic!("{key} が null/非数値 (入力 {input}): {v}"));
            assert_eq!(
                got, 0.0,
                "{key} が 0.0 に丸められていない (入力 {input}): {v}"
            );
            assert!(got.is_finite(), "{key} が非有限 (入力 {input}): {v}");
        }
    }
    // 直前の非有限入力が後続の有限値に影響しない (stateless)。
    let v = parse_single_line(&line_for("/health", "rid-2044-after", 7.5));
    assert_eq!(v["latency_ms"].as_f64(), Some(7.5));
    assert_eq!(v["duration_ms"].as_f64(), Some(7.5));
}

/// 有限値は 1 bit も変えない: f64::MAX・最小正規化数・非正規化数・-0.0。
/// (-0.0 は `>= 0.0` なので丸め対象外。符号はそのまま残る)
#[test]
fn finite_latency_extremes_are_preserved() {
    let cases = [
        f64::MAX,
        f64::MIN_POSITIVE,
        f64::from_bits(1), // 最小の正の非正規化数 (5e-324)
        0.0,
        1.0e-300,
    ];
    for input in cases {
        let v = parse_single_line(&line_for("/health", "rid-2044-finite", input));
        for key in ["latency_ms", "duration_ms"] {
            let got = v[key]
                .as_f64()
                .unwrap_or_else(|| panic!("{key} が数値でない: {v}"));
            assert_eq!(
                got.to_bits(),
                input.to_bits(),
                "{key} の値が変わった (入力 {input}): {v}"
            );
        }
    }

    // -0.0: 数値としては 0.0、符号ビットは保持される。
    let v = parse_single_line(&line_for("/health", "rid-2044-negzero", -0.0));
    let lat = v["latency_ms"].as_f64().expect("latency_ms が数値でない");
    assert_eq!(lat, 0.0);
    assert!(lat.is_sign_negative(), "-0.0 の符号が失われた: {v}");
    assert_eq!(v["latency_ms"].as_f64(), v["duration_ms"].as_f64());
}

// ---------- 5. クエリ秘匿の不変条件 ----------

/// 秘匿対象名の一覧は大文字小文字を無視して一致し、部分一致の紛らわしい
/// 名前 (`monkey` / `keyboard` / `tokenizer`) は秘匿しない。
#[test]
fn sensitive_name_matching_is_exact_and_case_insensitive() {
    for name in [
        "api_key",
        "API_KEY",
        "Api-Key",
        "apikey",
        "key",
        "KEY",
        "token",
        "Token",
        "access_token",
        "refresh_token",
        "secret",
        "client_secret",
        "authorization",
        "auth",
        "password",
    ] {
        assert!(is_sensitive_query_name(name), "{name} が秘匿対象でない");
    }
    for name in [
        "",
        "keys",
        "monkey",
        "keyboard",
        "tokenizer",
        "tokens",
        "my_token",
        "secretary",
        "author",
        "passwords",
        "api_keys",
        " api_key",
        "api_key ",
    ] {
        assert!(
            !is_sensitive_query_name(name),
            "{name} を秘匿対象にしてしまった"
        );
    }
}

/// 秘匿は名前が完全一致したパラメータの「値」だけを置換し、名前・順序・
/// 区切り・非対象パラメータを保つ。値に `=` が含まれても値全体を伏せる。
#[test]
fn redact_query_preserves_shape_and_hides_only_sensitive_values() {
    let cases = [
        // (入力, 期待)
        ("api_key=sk-1&limit=2", "api_key=REDACTED&limit=2"),
        (
            "limit=2&api_key=sk-1&page=3",
            "limit=2&api_key=REDACTED&page=3",
        ),
        ("API_KEY=sk-1", "API_KEY=REDACTED"),
        ("Token=abc&token=def", "Token=REDACTED&token=REDACTED"),
        ("secret=a=b=c", "secret=REDACTED"),
        ("api_key=", "api_key=REDACTED"),
        ("flag&api_key=sk-1", "flag&api_key=REDACTED"),
        ("monkey=1&keyboard=2&limit=3", "monkey=1&keyboard=2&limit=3"),
        ("", ""),
        ("no-equals", "no-equals"),
        ("a=1&b=2", "a=1&b=2"),
        // 最初の `=` だけで分割する (`a=b=c` の b は名前ではなく値の一部)
        ("a=b=c", "a=b=c"),
        ("=leading", "=leading"),
        ("api_key=REDACTED", "api_key=REDACTED"),
    ];
    for (input, expected) in cases {
        assert_eq!(redact_query(input), expected, "入力 {input:?}");
    }
}

/// `redact_path_and_query` は最初の `?` だけを境界にし、クエリが無ければ
/// 入力をそのまま返し、冪等である。パス部分 (クエリより前) は変更しない。
#[test]
fn redact_path_and_query_is_idempotent_and_keeps_path_segment() {
    let cases = [
        ("/v1/models", "/v1/models"),
        ("/v1/models?", "/v1/models?"),
        ("/v1/models?api_key=sk-1", "/v1/models?api_key=REDACTED"),
        ("/a?x=1?y=api_key=sk", "/a?x=1?y=api_key=sk"),
        ("/p/api_key=sk", "/p/api_key=sk"),
        (
            "/p?q=1&authorization=Bearer+tok",
            "/p?q=1&authorization=REDACTED",
        ),
        ("/p?q=%E6%97%A5", "/p?q=%E6%97%A5"),
        ("/p?token=\u{0}\r\n", "/p?token=REDACTED"),
    ];
    for (input, expected) in cases {
        let once = redact_path_and_query(input);
        assert_eq!(once, expected, "入力 {input:?}");
        assert_eq!(redact_path_and_query(&once), once, "冪等でない: {input:?}");
    }
}

/// `access_log_line` はクエリを秘匿した上で JSON 化する: 秘密の値は行の
/// どこにも現れず、`path` は `redact_path_and_query` の結果と一致する。
#[test]
fn access_log_line_redacts_before_serializing() {
    const SECRET: &str = "sk-live-2044-\\\"q\\\"\u{0}\r\n";
    let path = format!("/v1/messages?api_key={SECRET}&model=denno&token={SECRET}");
    let line = line_for(&path, "rid-2044-redact", 9.0);

    let v = parse_single_line(&line);
    let expected_path = "/v1/messages?api_key=REDACTED&model=denno&token=REDACTED";
    assert_eq!(v["path"], expected_path, "秘匿後の path が一致しない");
    assert_eq!(v["path"], redact_path_and_query(&path));
    assert!(
        !line.contains("sk-live-2044"),
        "秘密の値がログ行に漏れた: {line}"
    );
    assert!(!line.contains(SECRET), "秘密の生文字列が漏れた: {line}");
    assert_eq!(
        line.matches("REDACTED").count(),
        2,
        "秘匿対象 2 個が REDACTED になっていない: {line}"
    );
}

// ---------- 6. ヘッダ値の非漏えい ----------

/// ヘッダ風の秘密を path と request_id に混ぜても、独立フィールドとしては
/// 現れない (フィールド集合は 7 個ちょうど)。path 内の資格情報の形は
/// [`denno_server::redact_credential_tokens`] が伏せ、他のフィールドにも漏れない。
#[test]
fn header_like_secrets_stay_confined_to_value_fields() {
    const BEARER: &str = "Bearer sk-header-2044";
    let path = format!("/v1/models?x={BEARER}");
    let request_id = "rid-2044-header";
    let line = access_log_line("POST", &path, 401, 0.0, request_id);
    let v = parse_single_line(&line);

    let obj = v.as_object().expect("JSON オブジェクトでない");
    let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        [
            "duration_ms",
            "latency_ms",
            "method",
            "path",
            "request_id",
            "status",
            "ts_ms"
        ],
        "フィールド集合が変わった (ヘッダ漏えいの余地): {keys:?}"
    );
    for forbidden in [
        "authorization",
        "x-api-key",
        "headers",
        "cookie",
        "remote_addr",
        "user_agent",
        "body",
    ] {
        assert!(
            !obj.contains_key(forbidden),
            "禁止フィールド {forbidden} が存在する: {v}"
        );
    }
    // task 3111: path に紛れ込んだ資格情報の形 (`sk-...`) は
    // `redact_credential_tokens` が `<redacted>` に伏せる。生の秘密は 0 回。
    assert!(
        !line.contains("sk-header-2044"),
        "秘密の生文字列がログに残った: {line}"
    );
    assert!(
        line.contains("Bearer <redacted>"),
        "path の資格情報が伏せられていない: {line}"
    );
    for (k, val) in obj {
        if k == "path" {
            continue;
        }
        if let Some(s) = val.as_str() {
            assert!(
                !s.contains("sk-header-2044"),
                "秘密がフィールド {k} に漏れた: {s:?}"
            );
        }
    }
}
