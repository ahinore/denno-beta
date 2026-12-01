//! task 2806: `serve_flash` が読む `DENNO_FLASH_*` の純粋な解釈関数。
//!
//! もとは `serve_flash.rs` の中に散らばっていた小さな関数を、副作用なしの
//! 形のままここへ集めた。理由は 2 つ。
//!
//! - denno-cli は bin クレートなので、`tests/` から crate 内部を触れない。
//!   `serve_flash.rs` は engine / telemetry に依存していて `#[path]` で
//!   取り込めないが、このファイルは std だけで閉じているので取り込める
//!   (`tests/serve_flash_startup_audit_2806.rs` が実物を直接叩く)。
//! - 解釈の規約 (既定へ落とす条件) を 1 か所にまとめ、env の値の揺れ
//!   (空 / 空白 / 負 / 0 / 桁あふれ / 大文字小文字) を同じ表で固定する。
//!
//! 数値経路 (decode / prefill) の計算には触れない。ここは「env の文字列を
//! どう読むか」だけを決める。

/// `DENNO_FLASH_AUX_CTX` — 脇の文脈 (aux) 経路を使うか。
///
/// 既定は `true`。`0` / `false` / `no` / `off` のときだけ `false`。未設定・
/// 空・空白のみ・その他の値は既定に従う (typo で黙って経路が変わるより、
/// 既定の速い経路に落とす)。前後の空白は無視し、大文字小文字は区別しない
/// (task 3754: `env_parse::bool_or` に集約)。
pub(crate) fn aux_ctx_enabled(v: Option<&str>) -> bool { denno_telemetry::env_parse::bool_or(v, true) }

/// `DENNO_FLASH_MODEL_REUSE` — no-reuse 経路でモデルを使い回すか。
///
/// 規約は [`aux_ctx_enabled`] と同じ (既定 `true`、`0` / `false` / `no` だけ
/// `false`)。
pub(crate) fn model_reuse_enabled(v: Option<&str>) -> bool { denno_telemetry::env_parse::bool_or(v, true) }

/// `DENNO_FLASH_PREFIX_SPLICE` — 前置きが 1 トークンずれたとき splice するか。
///
/// 規約は [`aux_ctx_enabled`] と同じ (既定 `true`、`0` / `false` / `no` だけ
/// `false`)。
pub(crate) fn prefix_splice_enabled(v: Option<&str>) -> bool { denno_telemetry::env_parse::bool_or(v, true) }

/// `DENNO_FLASH_AUX_TOK` — 脇の文脈が持てるトークン数の上限 (既定 2048)。
///
/// 読めた値は 8 未満を 8 に丸める。空 / 空白のみ / 負 / 非数 / 桁あふれ
/// (`usize::MAX` 超え) は既定 2048。前後の空白と先頭の `+` は許す
/// (`"+64"` → 64)。
pub(crate) fn aux_ctx_max_tok(v: Option<&str>) -> usize {
    denno_telemetry::env_parse::parse_usize("DENNO_FLASH_AUX_TOK", v, 2048).max(8)
}

/// `DENNO_FLASH_AUX_RATIO` — 主の 1/N 以下の長さなら脇の文脈へ (既定 4)。
///
/// `0` は「長さでは脇へ回さない」なのでそのまま 0 を返す。負 / 非数 /
/// 桁あふれ / 空は既定 4。
pub(crate) fn aux_ctx_ratio(v: Option<&str>) -> usize {
    denno_telemetry::env_parse::parse_usize("DENNO_FLASH_AUX_RATIO", v, 4)
}

/// P812: 文脈スロットの上限 (これ以上は端数を切る)。
pub(crate) const KV_SLOTS_MAX: usize = 8;

/// P812: `--kv-slots` / `DENNO_KV_SLOTS` の値からスロット数を決める。
///
/// 既定は 2 (従来の main + aux と同じ)。`1` で単一スロット、`3..=8` で
/// N スロット LRU。0・負・非数・桁あふれ・上限超えは既定 2 に落とす
/// (黙ってメモリを食わないため)。
pub(crate) fn kv_slots_from(v: Option<&str>) -> usize {
    match denno_telemetry::env_parse::parse_usize("DENNO_KV_SLOTS", v, 2) {
        n if (1..=KV_SLOTS_MAX).contains(&n) => n,
        _ => 2,
    }
}

/// P812: N スロット経路で 1 スロットが持てるトークン数の上限
/// (`DENNO_KV_SLOT_TOK`。0 / 未設定 / 負 / 非数 / 8 未満は「コンテキスト長まで」)。
///
/// 読めた値は `max_ctx` で頭打ちにする (モデルの文脈より長い窓は作らない)。
pub(crate) fn kv_slot_max_tok(v: Option<&str>, max_ctx: usize) -> usize {
    match denno_telemetry::env_parse::parse_usize("DENNO_KV_SLOT_TOK", v, 0) {
        n if n >= 8 => n.min(max_ctx),
        _ => max_ctx,
    }
}
