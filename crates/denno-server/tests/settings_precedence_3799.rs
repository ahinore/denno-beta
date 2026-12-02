//! task 3799: 設定の解決順 (CLI 引数 > `DENNO_*` 環境変数 > 既定値) を
//! denno-server の各解決関数で固定する。
//!
//! 対象は「2 つ以上の出所から来る」設定だけ:
//!
//! - `--max-queue-depth` / `DENNO_MAX_QUEUE_DEPTH` / 既存フィールド / 既定 32
//! - `--request-timeout-secs` / `DENNO_REQUEST_TIMEOUT_SECS` / 既定 0 (無効)
//! - `--max-body-mb` / `DENNO_MAX_BODY_MB` / 既定 16 MiB
//! - `--cors-origin` / `DENNO_CORS_ORIGIN` / ループバック既定
//! - `--api-key` / `--api-keys` / `DENNO_API_KEYS` (これは**和**。意図的な差)
//! - `DENNO_RATE_LIMIT_RPM` / `DENNO_RATE_LIMIT_BURST` / 既定 (無効)
//! - `DENNO_DRAIN_TIMEOUT_SECS` > `DENNO_DRAIN_TIMEOUT_MS` > 既定 10 s
//!
//! 期待値は「勝った値」と「起動サマリに出る実効値」の両方。読めない値は
//! 黙って無視せず、tree 共通の `env_parse` 規則 (env 名付きの警告 + 既定) に
//! 従う。ここではその結果 (既定に落ちる) を固定する。
//!
//! env はプロセス全体に効くので、このファイルの env を触るテストは
//! [`ENV_LOCK`] で直列化する。

use std::sync::Mutex;
use std::time::Duration;

use denno_server::ratelimit::{RateLimitConfig, RATE_LIMIT_BURST_ENV, RATE_LIMIT_RPM_ENV};
use denno_server::{
    format_startup_summary, parse_api_keys, resolve_api_keys, resolve_cors_origin,
    resolve_drain_timeout, resolve_max_body_mb, resolve_max_queue_depth,
    resolve_request_timeout_secs, summarize_auth, AuthState, CorsSummary, RateLimitSummary,
    StartupSummary, DEFAULT_DRAIN_TIMEOUT_SECS, DEFAULT_MAX_BODY_MB, DEFAULT_MAX_QUEUE_DEPTH,
    DRAIN_TIMEOUT_MS_ENV, DRAIN_TIMEOUT_SECS_ENV, MAX_BODY_MB_ENV, MAX_BODY_MB_LIMIT,
    MAX_DRAIN_TIMEOUT_SECS, MAX_QUEUE_DEPTH_ENV, MAX_QUEUE_DEPTH_LIMIT, MAX_REQUEST_TIMEOUT_SECS,
    REQUEST_TIMEOUT_SECS_ENV,
};

/// env を触るテストを直列化する (このファイル内だけで十分)。
static ENV_LOCK: Mutex<()> = Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// `vars` を設定して `f` を実行し、必ず元に戻す (元が無ければ削除)。
fn with_env<T>(vars: &[(&str, &str)], f: impl FnOnce() -> T) -> T {
    let saved: Vec<(String, Option<String>)> = vars
        .iter()
        .map(|(k, _)| ((*k).to_string(), std::env::var(k).ok()))
        .collect();
    for (k, v) in vars {
        std::env::set_var(k, v);
    }
    let out = f();
    for (k, old) in saved {
        match old {
            Some(v) => std::env::set_var(&k, v),
            None => std::env::remove_var(&k),
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 1. 待ち行列上限: CLI > env > 既存フィールド > 既定 32
// ---------------------------------------------------------------------------

#[test]
fn queue_depth_cli_beats_env_beats_fallback() {
    let _g = lock();
    with_env(&[(MAX_QUEUE_DEPTH_ENV, "64")], || {
        assert_eq!(
            resolve_max_queue_depth(Some(8), 32),
            8,
            "CLI が env に勝つべき"
        );
        assert_eq!(
            resolve_max_queue_depth(None, 32),
            64,
            "env が既存フィールド / 既定に勝つべき"
        );
    });
    // env 無し: 既存フィールド、それも無ければ既定。
    assert_eq!(resolve_max_queue_depth(None, 7), 7);
    assert_eq!(resolve_max_queue_depth(None, 0), 1, "0 は 1 に切り上げ");
    assert_eq!(
        resolve_max_queue_depth(Some(0), 32),
        1,
        "CLI の 0 も 1 に切り上げ (クランプは出所に依らない)"
    );
    assert_eq!(
        resolve_max_queue_depth(None, 32),
        DEFAULT_MAX_QUEUE_DEPTH,
        "env 無しの既定は 32"
    );
    assert_eq!(
        resolve_max_queue_depth(Some(MAX_QUEUE_DEPTH_LIMIT + 1), 32),
        MAX_QUEUE_DEPTH_LIMIT,
        "上限で頭打ち"
    );
}

// ---------------------------------------------------------------------------
// 2. リクエスト期限: CLI > env > 既定 0
// ---------------------------------------------------------------------------

#[test]
fn request_timeout_cli_beats_env_beats_default() {
    let _g = lock();
    with_env(&[(REQUEST_TIMEOUT_SECS_ENV, "60")], || {
        assert_eq!(resolve_request_timeout_secs(Some(5)), 5, "CLI が勝つべき");
        assert_eq!(resolve_request_timeout_secs(None), 60, "env が勝つべき");
    });
    assert_eq!(resolve_request_timeout_secs(None), 0, "既定は無効 (0)");
    assert_eq!(
        resolve_request_timeout_secs(Some(MAX_REQUEST_TIMEOUT_SECS + 1)),
        MAX_REQUEST_TIMEOUT_SECS,
        "上限で頭打ち"
    );
    // 読めない env は「未設定」と同じ扱い (既定 0)。警告は env_parse が出す。
    with_env(&[(REQUEST_TIMEOUT_SECS_ENV, "10s")], || {
        assert_eq!(resolve_request_timeout_secs(None), 0);
    });
}

// ---------------------------------------------------------------------------
// 3. ボディ上限: CLI > env > 既定 16 MiB
// ---------------------------------------------------------------------------

#[test]
fn max_body_cli_beats_env_beats_default() {
    let _g = lock();
    with_env(&[(MAX_BODY_MB_ENV, "2")], || {
        assert_eq!(resolve_max_body_mb(Some(7)), 7, "CLI が勝つべき");
        assert_eq!(resolve_max_body_mb(None), 2, "env が勝つべき");
    });
    assert_eq!(resolve_max_body_mb(None), DEFAULT_MAX_BODY_MB);
    assert_eq!(resolve_max_body_mb(Some(MAX_BODY_MB_LIMIT + 1)), MAX_BODY_MB_LIMIT);
    with_env(&[(MAX_BODY_MB_ENV, "0")], || {
        assert_eq!(resolve_max_body_mb(None), 1, "env の 0 は 1 MiB に丸める");
    });
    with_env(&[(MAX_BODY_MB_ENV, "abc")], || {
        assert_eq!(
            resolve_max_body_mb(None),
            DEFAULT_MAX_BODY_MB,
            "読めない env は既定 (黙って 0 にしない)"
        );
    });
}

// ---------------------------------------------------------------------------
// 4. CORS: CLI > env > ループバック既定
// ---------------------------------------------------------------------------

#[test]
fn cors_cli_beats_env_beats_default() {
    let _g = lock();
    with_env(&[("DENNO_CORS_ORIGIN", "https://env.example")], || {
        let any = resolve_cors_origin(Some("*"));
        assert!(any.allow_any, "CLI の * が env に勝つべき");
        assert!(any.origins.is_empty(), "env の一覧は残らない: {any:?}");

        let env_only = resolve_cors_origin(None);
        assert_eq!(env_only.origins, vec!["https://env.example".to_string()]);
        assert!(!env_only.allow_loopback, "明示一覧はループバック既定を消す");
    });
    // 両方無し: ループバック既定。
    let dflt = resolve_cors_origin(None);
    assert!(dflt.allow_loopback);
    assert!(dflt.origins.is_empty());
    assert!(!dflt.allow_any);
    // 空の env は「未設定」と同じ (既定に戻る)。
    with_env(&[("DENNO_CORS_ORIGIN", "   ")], || {
        let c = resolve_cors_origin(None);
        assert!(c.allow_loopback && c.origins.is_empty(), "{c:?}");
    });
}

// ---------------------------------------------------------------------------
// 5. API キー: 和 (意図的な差)。優先順ではなく合流。
// ---------------------------------------------------------------------------

#[test]
fn api_keys_are_merged_not_ordered() {
    let _g = lock();
    let merged = resolve_api_keys(&[Some("cli-a"), Some("cli-b"), Some("env-c")]).unwrap();
    assert_eq!(
        parse_api_keys(&merged),
        vec!["cli-a", "cli-b", "env-c"],
        "全出所の和 (重複除去) が実効値"
    );
    assert_eq!(
        summarize_auth(Some(&merged)),
        AuthState::Enabled { key_count: 3 }
    );
    // 空白 / 重複は数えない。
    let raw = " a , b ,a, ";
    assert_eq!(parse_api_keys(raw), vec!["a", "b"]);
    assert_eq!(summarize_auth(Some(raw)), AuthState::Enabled { key_count: 2 });
    assert_eq!(resolve_api_keys(&[None, None, None]), None);
}

// ---------------------------------------------------------------------------
// 6. レート制限: env > 既定 (無効)。読めない値は無効 + 警告。
// ---------------------------------------------------------------------------

#[test]
fn rate_limit_env_wins_and_invalid_disables() {
    assert_eq!(
        RateLimitConfig::parse(Some("120"), Some("5")),
        RateLimitConfig::new(120, Some(5))
    );
    // burst 未指定: 既定 = max(1, rpm / 60)。
    assert_eq!(RateLimitConfig::parse(Some("120"), None).burst, 2);
    // 0 / 未設定 / 読めない値は無効。読めない値は env_parse が env 名付きで
    // 1 回だけ警告する (黙って無効化しない)。
    for bad in [None, Some("0"), Some(""), Some("abc"), Some("-1")] {
        assert_eq!(
            RateLimitConfig::parse(bad, None),
            RateLimitConfig::DISABLED,
            "rpm = {bad:?} は無効"
        );
    }
    // burst だけ読めない場合は既定の burst に落ちる。
    assert_eq!(RateLimitConfig::parse(Some("60"), Some("x")).burst, 1);
    // env 名の綴りは公開定数と一致していること (警告文の出所表示に使う)。
    assert_eq!(RATE_LIMIT_RPM_ENV, "DENNO_RATE_LIMIT_RPM");
    assert_eq!(RATE_LIMIT_BURST_ENV, "DENNO_RATE_LIMIT_BURST");
}

// ---------------------------------------------------------------------------
// 7. drain 上限: SECS > MS > 既定 10 s
// ---------------------------------------------------------------------------

#[test]
fn drain_secs_beats_ms_beats_default() {
    assert_eq!(
        resolve_drain_timeout(Some("30"), Some("9000")),
        Duration::from_secs(30),
        "SECS が MS に勝つべき"
    );
    assert_eq!(
        resolve_drain_timeout(None, Some("1500")),
        Duration::from_millis(1500)
    );
    assert_eq!(
        resolve_drain_timeout(None, None),
        Duration::from_secs(DEFAULT_DRAIN_TIMEOUT_SECS)
    );
    // 読めない SECS は MS へ落ちる (SECS 自体は「未設定」扱い)。
    assert_eq!(
        resolve_drain_timeout(Some("abc"), Some("2000")),
        Duration::from_millis(2000)
    );
    // 両方読めなければ既定。
    assert_eq!(
        resolve_drain_timeout(Some("-1"), Some("1.5")),
        Duration::from_secs(DEFAULT_DRAIN_TIMEOUT_SECS)
    );
    // 0 は明示的な「待たない」。
    assert_eq!(resolve_drain_timeout(Some("0"), None), Duration::ZERO);
    // 上限クランプ。
    assert_eq!(
        resolve_drain_timeout(Some("99999"), None),
        Duration::from_secs(MAX_DRAIN_TIMEOUT_SECS)
    );
    assert_eq!(
        resolve_drain_timeout(None, Some("999999999")),
        Duration::from_millis(MAX_DRAIN_TIMEOUT_SECS * 1_000)
    );
}

// ---------------------------------------------------------------------------
// 8. 実効値は起動サマリに出る (env で決めた値がそのまま見える)
// ---------------------------------------------------------------------------

#[test]
fn resolved_values_are_reported_in_the_startup_summary() {
    let _g = lock();
    let (queue, timeout, body) = with_env(
        &[
            (MAX_QUEUE_DEPTH_ENV, "48"),
            (REQUEST_TIMEOUT_SECS_ENV, "45"),
            (MAX_BODY_MB_ENV, "3"),
        ],
        || {
            (
                resolve_max_queue_depth(None, 32),
                resolve_request_timeout_secs(None),
                resolve_max_body_mb(None),
            )
        },
    );
    let drain = resolve_drain_timeout(Some("12"), None);
    let cors = resolve_cors_origin(Some("https://app.example"));
    let rate = RateLimitConfig::parse(Some("600"), Some("60"));
    let keys = resolve_api_keys(&[Some("k1"), Some("k2")]);

    let text = format_startup_summary(&StartupSummary {
        host: "127.0.0.1",
        port: 8080,
        model_id: "org/model",
        model_name: "model",
        context_tokens: 4096,
        kv_slots: 2,
        quant: "int8",
        layers: 28,
        auth: summarize_auth(keys.as_deref()),
        metrics_enabled: true,
        queue_depth: queue,
        request_timeout_secs: timeout,
        drain_timeout: drain,
        cors: CorsSummary::from_config(&cors),
        max_body_bytes: (body as usize) * 1024 * 1024,
        rate_limit: RateLimitSummary::from_config(&rate),
    });

    // 勝った値がそのまま読める。
    assert!(text.contains("depth=48, request timeout=45s"), "{text}");
    assert!(text.contains("drain:       12s"), "{text}");
    assert!(text.contains("body limit:  3 MiB (3145728 bytes)"), "{text}");
    assert!(
        text.contains("cors:        allowlist [\"https://app.example\"]"),
        "{text}"
    );
    assert!(text.contains("rate limit:  600 req/min, burst 60"), "{text}");
    assert!(text.contains("auth:        enabled (2 key(s), values hidden)"), "{text}");
    // 秘密は出ない。
    assert!(!text.contains("k1") && !text.contains("k2"), "{text}");
}

/// drain の表示は秒で割り切れないときだけ ms になる。
#[test]
fn drain_label_keeps_sub_second_values() {
    let mk = |d: Duration| {
        format_startup_summary(&StartupSummary {
            host: "127.0.0.1",
            port: 8080,
            model_id: "org/model",
            model_name: "model",
            context_tokens: 1,
            kv_slots: 1,
            quant: "fp32",
            layers: 1,
            auth: AuthState::Disabled,
            metrics_enabled: false,
            queue_depth: 1,
            request_timeout_secs: 0,
            drain_timeout: d,
            cors: CorsSummary::LoopbackOnly,
            max_body_bytes: 1024 * 1024,
            rate_limit: RateLimitSummary::Disabled,
        })
    };
    assert!(mk(Duration::from_millis(1500)).contains("drain:       1500ms"));
    assert!(mk(Duration::ZERO).contains("drain:       off"));
    // env 名の綴り (ドキュメントと警告文の出所) を固定する。
    assert_eq!(DRAIN_TIMEOUT_SECS_ENV, "DENNO_DRAIN_TIMEOUT_SECS");
    assert_eq!(DRAIN_TIMEOUT_MS_ENV, "DENNO_DRAIN_TIMEOUT_MS");
}
