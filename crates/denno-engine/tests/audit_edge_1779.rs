//! task 1779: `gate_audit` / `mem_audit` の公開 API 境界テスト。
//!
//! 対象は公開 API のみ:
//! - `gate_audit::ptx_has_entry` / `gate_audit::audit_lines`
//! - `mem_audit` の台帳 (`note_alloc` / `note_free` / `live_bytes` /
//!   `experts_live_bytes` / `ledger_rows` / `note_module` / `module_stats`)
//!   と純関数 (`table_lines` / `print_decision` / `card_expert_cap*` /
//!   `parse_fill_free` / `parse_card_budget`)。
//!
//! 観点:
//! - 空・1 件・境界値 (0 / 1 / `usize::MAX`)。合計は飽和し、引きすぎても
//!   ラップしないことを固定する。
//! - 合計と内訳の会計不変条件 (合計 = 成分の和、expert 分は expert タグだけ)。
//! - 表・summary の書式が決定的で、NaN/Inf 表記を出さないこと。
//!
//! CPU-only・GPU 不要・外部モデル不要。台帳はプロセス全体の static なので、
//! このファイル内では [`serial`] で直列化し、各テストの先頭で 0 に戻す。

use std::sync::{Mutex, MutexGuard};

use denno_engine::gate_audit::{audit_lines, ptx_has_entry};
use denno_engine::mem_audit::{
    audit_on, card_expert_cap, card_expert_cap_from_free, card_expert_cap_from_free_with,
    experts_live_bytes, ledger_rows, live_bytes, module_stats, note_alloc, note_free, note_module,
    parse_card_budget, parse_fill_free, print_decision, table_lines, CTX_STAGE_1, CTX_STAGE_2,
    TAG_ARENA, TAG_EXPERTS, TAG_KV_MIRROR, TAG_MIX_F32, TAG_OTHER, TAG_WEIGHTS,
};

/// 台帳 static を触るテストの直列化。
static SERIAL: Mutex<()> = Mutex::new(());

/// 台帳の合計を 0 に戻す (このテストバイナリ内で足した分だけを消す)。
fn reset_totals() {
    note_free(TAG_OTHER, live_bytes());
    note_free(TAG_EXPERTS, experts_live_bytes());
}

/// 台帳 static を触るテスト用の guard。取った時点で合計を 0 に揃える。
fn serial() -> MutexGuard<'static, ()> {
    let g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    reset_totals();
    g
}

// ---------------------------------------------------------------------------
// gate_audit
// ---------------------------------------------------------------------------

/// `ptx_has_entry` は `.entry <name>` の完全一致で判定する。
///
/// 空文字・接頭辞衝突・空白差・コメント中の文字列という境界を、
/// task 2052 以降の意味論で固定する (素の contains ではない)。
#[test]
fn ptx_has_entry_edge_cases() {
    // 空の PTX テキストには何も無い。
    assert!(!ptx_has_entry("", "dno_x"));
    // task 2052: 空の名前は常に不一致 (`.entry ` が任意の行に当たるため)。
    assert!(!ptx_has_entry("", ""), "空テキストは空名でも false");

    // 通常の `.visible .entry name(` の形。
    let ptx = ".visible .entry dno_a(\n)";
    assert!(ptx_has_entry(ptx, "dno_a"));
    assert!(!ptx_has_entry(ptx, "dno_b"));

    // 接頭辞衝突: `.entry dno_ab(` は別のエントリ。名前の直後が識別子文字なら
    // 不一致にする (task 2052 で contains から完全一致へ変更)。
    assert!(
        !ptx_has_entry(".entry dno_ab(", "dno_a"),
        "接頭辞は不一致 (task 2052 の完全一致)"
    );
    assert!(
        ptx_has_entry(".entry dno_ab(", "dno_ab"),
        "完全一致は一致扱い"
    );

    // 空白が 1 個違うだけで一致しない (書式依存)。
    assert!(
        !ptx_has_entry(".entry  dno_a(", "dno_a"),
        "二重空白は不一致"
    );
    assert!(!ptx_has_entry(".entry\tdno_a(", "dno_a"), "タブは不一致");

    // コメント中の文字列でも一致する (テキスト検索であることの固定)。
    assert!(ptx_has_entry("// .entry dno_a はコメント", "dno_a"));

    // task 2052: 空の名前は常に不一致 (マーカーだけでは一致にしない)。
    assert!(!ptx_has_entry(".entry dno_a(", ""));
    assert!(!ptx_has_entry("no entries here", ""));

    // 同じ入力に対して決定的。
    for name in ["dno_a", "dno_b", ""] {
        assert_eq!(
            ptx_has_entry(ptx, name),
            ptx_has_entry(ptx, name),
            "判定が決定的でない: {name:?}"
        );
    }
}

/// cuda feature 無しでは `audit_lines` は空 (GPU カーネル台帳が無い)。
/// 有りのビルドでも先頭が summary で、呼び出しは決定的。
#[test]
fn audit_lines_matches_feature_and_is_deterministic() {
    let a = audit_lines();
    let b = audit_lines();
    assert_eq!(a, b, "監査行が決定的でない");

    if cfg!(feature = "cuda") {
        assert!(!a.is_empty(), "cuda 有効なら summary 行が要る");
        assert!(
            a[0].starts_with("[gates] "),
            "summary の接頭辞が変わった: {:?}",
            a[0]
        );
    } else {
        assert!(a.is_empty(), "cuda 無効では監査しない: {a:?}");
    }
}

// ---------------------------------------------------------------------------
// mem_audit: 会計 (合計 / expert / ラップ無し)
// ---------------------------------------------------------------------------

/// 0 バイトの記帳は合計を動かさない。1 バイトはそのまま数える。
#[test]
fn zero_and_one_byte_accounting() {
    let _g = serial();
    assert_eq!(live_bytes(), 0);

    note_alloc(TAG_WEIGHTS, 0);
    assert_eq!(live_bytes(), 0, "0 バイトで合計が動いた");
    assert_eq!(experts_live_bytes(), 0);

    note_alloc(TAG_WEIGHTS, 1);
    assert_eq!(live_bytes(), 1, "1 バイトが数えられていない");
    note_free(TAG_WEIGHTS, 1);
    assert_eq!(live_bytes(), 0);
}

/// 引きすぎても 0 で止まり、ラップ (巨大値への回り込み) しない。
#[test]
fn over_free_clamps_at_zero_without_wrap() {
    let _g = serial();

    // 何も無い状態で解放しても 0 のまま。
    note_free(TAG_WEIGHTS, 99);
    assert_eq!(live_bytes(), 0, "空台帳の解放で回り込んだ");
    assert_eq!(experts_live_bytes(), 0);

    note_alloc(TAG_KV_MIRROR, 10);
    note_free(TAG_KV_MIRROR, 99);
    assert_eq!(live_bytes(), 0, "引きすぎで 0 を割った");
}

/// `usize::MAX` を 1 本ぶん記帳しても溢れず、解放で 0 に戻る。
#[test]
fn max_bytes_does_not_overflow_panic() {
    let _g = serial();

    note_alloc(TAG_ARENA, usize::MAX);
    assert_eq!(live_bytes(), usize::MAX, "MAX の記帳が飽和していない");

    // 同じ MAX を解放すると 0 (min(現在値) でクランプ)。
    note_free(TAG_ARENA, usize::MAX);
    assert_eq!(live_bytes(), 0, "MAX の解放で 0 に戻らない");
}

/// expert 分は `TAG_EXPERTS` の増減だけを追い、他タグの解放では動かない。
#[test]
fn expert_counter_tracks_only_expert_tag() {
    let _g = serial();

    note_alloc(TAG_WEIGHTS, 100);
    note_alloc(TAG_EXPERTS, 400);
    assert_eq!(live_bytes(), 500);
    assert_eq!(experts_live_bytes(), 400);

    // expert 以外を解放しても expert 分は変わらない。
    note_free(TAG_WEIGHTS, 100);
    assert_eq!(live_bytes(), 400);
    assert_eq!(
        experts_live_bytes(),
        400,
        "非 expert の解放で expert が動いた"
    );

    // expert を引きすぎても 0 で止まる。
    note_free(TAG_EXPERTS, 1000);
    assert_eq!(live_bytes(), 0);
    assert_eq!(experts_live_bytes(), 0);
}

/// 合計は常に「確保 - 解放」の和に一致し、複数タグでも保存される。
#[test]
fn total_equals_sum_of_components() {
    let _g = serial();

    let parts = [
        (TAG_WEIGHTS, 300usize),
        (TAG_MIX_F32, 500),
        (TAG_EXPERTS, 700),
        (TAG_ARENA, 1),
    ];
    for (tag, bytes) in parts {
        note_alloc(tag, bytes);
    }
    let expected: usize = parts.iter().map(|(_, b)| *b).sum();
    assert_eq!(live_bytes(), expected, "合計 != 成分の和");
    assert_eq!(experts_live_bytes(), 700, "expert 分が一致しない");

    // 1 本ずつ解放して、残りが常に和であることを確認する。
    let mut remaining = expected;
    for (tag, bytes) in parts {
        note_free(tag, bytes);
        remaining -= bytes;
        assert_eq!(live_bytes(), remaining, "解放途中の合計が合わない");
    }
    assert_eq!(live_bytes(), 0);
    assert_eq!(experts_live_bytes(), 0);
}

/// 計測 OFF ではタグ別の内訳を作らず、合計だけを数える。
/// (このバイナリは `DENNO_Q4_PROFILE` を設定しない。環境で ON の場合は
/// 内訳が返るので、OFF のときだけ空を要求する。)
#[test]
fn rows_are_empty_when_audit_is_off() {
    let _g = serial();
    if audit_on() {
        // 計測 ON の環境では、この検証は意味を持たないので飛ばす。
        return;
    }
    note_alloc(TAG_WEIGHTS, 128);
    assert!(ledger_rows().is_empty(), "OFF なのに内訳が出た");
    assert_eq!(live_bytes(), 128, "OFF でも合計は数える");
    note_free(TAG_WEIGHTS, 128);
}

/// `note_module` は OFF では何も記帳せず、`module_stats` の整合を保つ。
#[test]
fn module_stats_consistent_and_no_op_when_off() {
    let _g = serial();
    let (n0, b0) = module_stats();
    if n0 == 0 {
        assert_eq!(b0, 0, "0 本なのにバイト数が非 0");
    }

    if !audit_on() {
        note_module("edge_1779_mod", 4096);
        let (n1, b1) = module_stats();
        assert_eq!((n1, b1), (n0, b0), "OFF なのにモジュールを記帳した");
    }
}

// ---------------------------------------------------------------------------
// mem_audit: table_lines (純関数・書式・決定性)
// ---------------------------------------------------------------------------

/// 空の台帳 + デバイス 0 でも summary と sum 行の 2 行を返す。
#[test]
fn table_lines_empty_rows() {
    let lines = table_lines("empty", Some((0, 0)), &[]);
    assert_eq!(lines.len(), 2, "summary + sum の 2 行: {lines:?}");
    assert!(lines[0].starts_with("[mem-audit] empty:"), "{lines:?}");
    assert!(lines[0].contains("dev used 0 MiB"), "{lines:?}");
    assert!(lines[0].contains("ledger 0 MiB (0 本)"), "{lines:?}");
    assert!(lines[0].contains("residual 0 MiB"), "{lines:?}");
    assert!(lines[1].contains("sum"), "{lines:?}");
    assert!(lines[1].contains("0 本"), "{lines:?}");
    assert!(lines[1].contains("0 MiB"), "{lines:?}");
}

/// デバイス不明 (None) でも台帳は出る。free > total でも負に回り込まない。
#[test]
fn table_lines_without_device_and_inverted_free() {
    let rows = [(TAG_WEIGHTS, 1usize, 1usize << 20)];
    let none = table_lines("nodev", None, &rows);
    assert!(none[0].contains("dev 不明"), "{none:?}");
    assert!(none[0].contains("ledger 1 MiB"), "{none:?}");

    // free が total を超える異常値: used は 0 に飽和する。
    let inv = table_lines("inv", Some((500, 100)), &rows);
    assert!(inv[0].contains("dev used 0 MiB"), "飽和していない: {inv:?}");
    assert!(inv[0].contains("residual 0 MiB"), "{inv:?}");
}

/// MiB は 1 バイトでも切り上げ、ちょうど 1 MiB はそのまま。
#[test]
fn table_lines_mib_rounds_up() {
    let rows = [
        (TAG_WEIGHTS, 1usize, 1usize),           // 1 B -> 1 MiB
        (TAG_MIX_F32, 2usize, 1usize << 20),     // ちょうど 1 MiB
        (TAG_ARENA, 1usize, (1usize << 20) + 1), // 1 MiB + 1 B -> 2 MiB
    ];
    let lines = table_lines("round", None, &rows);
    assert!(
        lines[1].contains("1 MiB"),
        "1 B が 1 MiB でない: {:?}",
        lines[1]
    );
    assert!(lines[2].contains("1 MiB"), "ちょうど 1 MiB: {:?}", lines[2]);
    assert!(
        lines[3].contains("2 MiB"),
        "切り上げが効いていない: {:?}",
        lines[3]
    );
    // sum は生バイトの合計 (2 MiB + 2 B) を最後に 1 回だけ切り上げて 3 MiB。
    assert!(lines[4].contains("3 MiB"), "sum の切り上げ: {:?}", lines[4]);
}

/// 行の順序は入力順を保ち (ソートは ledger_rows の責務)、
/// 同じ入力なら出力はバイト単位で同一。NaN/Inf 表記を出さない。
#[test]
fn table_lines_is_ordered_deterministic_and_finite() {
    let rows = [
        (TAG_WEIGHTS, 2usize, 10usize << 20),
        (TAG_MIX_F32, 1usize, 20usize << 20),
        (TAG_ARENA, 3usize, 30usize << 20),
    ];
    let a = table_lines("order", Some((64, 256)), &rows);
    let b = table_lines("order", Some((64, 256)), &rows);
    assert_eq!(a, b, "同じ入力で出力が変わった");

    // 入力順 (WEIGHTS -> MIX_F32 -> ARENA) がそのまま出る。
    let pos_w = a.iter().position(|l| l.contains(TAG_WEIGHTS)).unwrap();
    let pos_m = a.iter().position(|l| l.contains(TAG_MIX_F32)).unwrap();
    let pos_a = a.iter().position(|l| l.contains(TAG_ARENA)).unwrap();
    assert!(
        pos_w < pos_m && pos_m < pos_a,
        "入力順が保たれていない: {a:?}"
    );

    // 全体で 60 MiB。256 - 64 = 192 MiB used、residual 132 MiB。
    assert!(a[0].contains("ledger 60 MiB (6 本)"), "{:?}", a[0]);
    assert!(a[0].contains("residual 132 MiB"), "{:?}", a[0]);

    for line in &a {
        assert!(!line.contains("NaN"), "NaN 表記: {line}");
        assert!(!line.contains("inf"), "Inf 表記: {line}");
        assert!(!line.contains("Inf"), "Inf 表記: {line}");
    }
}

/// 巨大なバイト数でも MiB 変換が飽和し、負に回り込まない。
#[test]
fn table_lines_huge_values_saturate() {
    let rows = [(TAG_ARENA, 1usize, usize::MAX)];
    let lines = table_lines("huge", Some((0, 1)), &rows);
    // used = 1 MiB、residual = 0 (total の方が小さいので飽和)。
    assert!(lines[0].contains("residual 0 MiB"), "{lines:?}");
    // 行は入力順、最後が sum。MiB 変換は div_ceil で飽和せず巨大値になる。
    assert!(lines[1].contains(TAG_ARENA), "{lines:?}");
    assert!(lines[2].contains("sum"), "{lines:?}");
}

// ---------------------------------------------------------------------------
// mem_audit: print_decision (境界)
// ---------------------------------------------------------------------------

/// 1 本目は常に出す。2 本目以降は文脈長の段ごとに 1 回だけ。
#[test]
fn print_decision_first_request_always_prints() {
    assert_eq!(print_decision(1, 0, false, false), Some(false));
    assert_eq!(
        print_decision(1, usize::MAX, true, true),
        Some(false),
        "1 本目が最優先"
    );
    assert_eq!(print_decision(0, 0, false, false), None, "0 本目は出さない");
}

/// 段の境界は `>=`。1 token 手前では出ない。
#[test]
fn print_decision_stage_boundaries() {
    assert_eq!(CTX_STAGE_1, 3072);
    assert_eq!(CTX_STAGE_2, 12288);

    // 段 1 の 1 手前 / ちょうど。
    assert_eq!(print_decision(2, CTX_STAGE_1 - 1, false, false), None);
    assert_eq!(print_decision(2, CTX_STAGE_1, false, false), Some(false));
    // 段 1 は 1 回だけ。
    assert_eq!(print_decision(3, CTX_STAGE_1, true, false), None);

    // 段 2 の 1 手前は段 1 扱い、ちょうどは段 2。
    assert_eq!(
        print_decision(4, CTX_STAGE_2 - 1, false, false),
        Some(false)
    );
    assert_eq!(print_decision(5, CTX_STAGE_2, false, false), Some(true));
    // 段 2 は 1 回だけ。
    assert_eq!(print_decision(6, CTX_STAGE_2, true, true), None);

    // 段 2 に一気に飛んでも段 2 だけ 1 回。
    assert_eq!(print_decision(2, usize::MAX, false, false), Some(true));
    // 段 2 済み・段 1 未済みなら段 1 を出す。
    assert_eq!(print_decision(7, usize::MAX, false, true), Some(false));
}

// ---------------------------------------------------------------------------
// mem_audit: expert 予算の純関数
// ---------------------------------------------------------------------------

/// すべて 0 の入力、および余裕・他者が必要量を超える場合でも負にならない。
#[test]
fn card_expert_cap_zero_and_saturating() {
    assert_eq!(card_expert_cap(0, 0, 0, 0), 0);

    let total = 32_110usize << 20;
    let reserve = 1024usize << 20;

    // 余裕が総量を超える。
    assert_eq!(card_expert_cap(0, total, total * 2, 0), 0);
    // 他者が総量を超える。
    assert_eq!(card_expert_cap(0, total, reserve, total * 2), 0);
    // env 0 = カード上限。
    assert_eq!(card_expert_cap(0, total, reserve, 0), total - reserve);
}

/// env 予算とカード上限の小さい方を採る。単調性 (他者が増えると減る)。
#[test]
fn card_expert_cap_monotonic_and_min() {
    let total = 32_110usize << 20;
    let reserve = 1024usize << 20;
    let env = 22_000usize << 20;

    let c0 = card_expert_cap(env, total, reserve, 0);
    let c1 = card_expert_cap(env, total, reserve, 3 * 1024usize << 20);
    let c2 = card_expert_cap(env, total, reserve, 9 * 1024usize << 20);
    assert!(c0 >= c1 && c1 >= c2, "他者の増加で上限が増えた");
    assert_eq!(c0, env, "余裕内なら env がそのまま");
    assert_eq!(c2, total - reserve - (9 * 1024usize << 20));

    // usize::MAX でも溢れない。
    let m = card_expert_cap(usize::MAX, usize::MAX, 0, 0);
    assert_eq!(m, usize::MAX);
    assert_eq!(card_expert_cap(usize::MAX, 0, 0, 0), 0);
}

/// `card_expert_cap_from_free`: 空きが余裕を割っても live より下がらない。
#[test]
fn card_expert_cap_from_free_edges() {
    let reserve = 1024usize << 20;
    assert_eq!(card_expert_cap_from_free(0, 0, 0, 0), 0);
    // 空き 0 / 余裕 > 0 -> live のまま。
    assert_eq!(card_expert_cap_from_free(0, 10 << 30, 0, reserve), 10 << 30);
    // env 0 は無制限ではなくカード上限。
    assert_eq!(
        card_expert_cap_from_free(0, 0, reserve + (1 << 20), reserve),
        1 << 20
    );
    // usize::MAX でも溢れない。
    assert_eq!(
        card_expert_cap_from_free(usize::MAX, usize::MAX, usize::MAX, 0),
        usize::MAX
    );
}

/// fill on は env を「下限」として扱うと doc にあるが、実装は常にカード上限を
/// 返す (env がカード上限より大きくてもカード上限で切られる)。
/// 既存の意味論として固定する (挙動は変えない)。
#[test]
fn card_expert_cap_fill_free_returns_card_cap() {
    let reserve = 1024usize << 20;
    let gb = 1usize << 30;
    let live = 22 * gb;
    let free = reserve + gb / 8;
    let env = 22_000usize << 20;

    let off = card_expert_cap_from_free_with(env, live, free, reserve, false);
    let on = card_expert_cap_from_free_with(env, live, free, reserve, true);
    assert_eq!(off, env, "off は env が上限");
    assert_eq!(on, live + free - reserve, "on はカードの実情");
    assert!(on > off);

    // env がカード上限より大きい: fill でもカード上限 (env は床にならない)。
    let card = live + free - reserve;
    let env_big = card + (16 * gb);
    assert_eq!(
        card_expert_cap_from_free_with(env_big, live, free, reserve, true),
        card,
        "fill はカード上限を返す (env は下限として効かない)"
    );

    // 空き 0 でも live より下がらない。
    assert_eq!(
        card_expert_cap_from_free_with(env, live, 0, reserve, true),
        live
    );
    // すべて 0。
    assert_eq!(card_expert_cap_from_free_with(0, 0, 0, 0, true), 0);
    assert_eq!(card_expert_cap_from_free_with(0, 0, 0, 0, false), 0);
}

/// env 真偽値の解釈: 既知の表記は大小文字・前後空白を無視、未知は既定。
#[test]
fn env_bool_parsers_truth_table() {
    for parse in [parse_fill_free, parse_card_budget] {
        // 未設定・空・空白のみは既定。
        assert!(parse(None, true));
        assert!(!parse(None, false));
        assert!(parse(Some(""), true), "空文字は既定");
        assert!(!parse(Some("   "), false), "空白のみは既定");

        // on 側の表記 (大小文字・前後空白を許す)。
        for v in ["1", "on", "true", "yes", " ON ", "Yes"] {
            assert!(parse(Some(v), false), "on 表記を false にした: {v:?}");
        }
        // off 側の表記。
        for v in ["0", "off", "false", "no", " OFF ", "No"] {
            assert!(!parse(Some(v), true), "off 表記を true にした: {v:?}");
        }
        // 未知の値は既定に落ちる。
        for v in ["2", "yesplease", "なにか", "-1"] {
            assert!(parse(Some(v), true), "未知の値を false にした: {v:?}");
            assert!(!parse(Some(v), false), "未知の値を true にした: {v:?}");
        }
    }
}
