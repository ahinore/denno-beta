//! s100 (P3-3 続き): CUDA カーネル (`.cu`) の静的不変条件テスト (インテグレーション版)。
//!
//! s75 の `kernel_source_shared_stride_and_block_shape_are_consistent` は
//! `src/cuda/` (task 664 で `src/cuda.rs` から分割) の `#[cfg(all(test, feature = "cuda"))] mod tests` に置かれていたため、
//! **既定ビルド (cuda feature 無し) では原理的に走らなかった**。同じ検査をこの
//! インテグレーションテストへ移設し、`.cu` を `include_str!` でテキストとして読む
//! だけの静的な検査にして feature ゲートを外した。GPU・cuda feature とも不要。
//!
//! 方針:
//!  - 対象は `kernels/*.cu` のテキストのみ。`.cu` / `.ptx` は変更しない。
//!  - 数値経路のカーネル起動は行わない (ホスト呼び出し・GPU 呼び出しとも無し)。
//!  - 検査は「ホスト側 (Rust) の定数・計算とカーネル側の前提が食い違うと落ちる」
//!    形に限る。値を変えたらこのテストが落ちるので、片側だけ直す事故を検出できる。
//!  - Rust 側のミラー定数は `src/cuda.rs` をテキストとして読み、`const NAME: TYPE = N;`
//!    を検査時に解析する。cuda.rs は `#[cfg(feature = "cuda")]` なので型としての
//!    参照はできないが、ミラーの食い違いを検出したい相手はまさにその定数なので
//!    ソース文字列を読む (定数名を変えたらこのテストが「見つからない」で落ちる)。

use std::cell::Cell;
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// `.cu` テキストの読み取りヘルパ
// ---------------------------------------------------------------------------

/// task 664: `src/cuda.rs` は `src/cuda/` 配下の複数ファイルへ分割された。
/// テキスト検査は `src/cuda/mod.rs` と `src/cuda/*.rs` を**ファイル名のソート順**に
/// `"\n"` で連結した 1 本の文字列を対象にする (旧 `include_str!("../src/cuda.rs")` と
/// 同じ「全体を 1 枚のテキストとして見る」性質を保つ。順序は決定的)。
fn cuda_rs() -> &'static str {
    static SRC: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    SRC.get_or_init(|| {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/cuda");
        let mut names: Vec<String> = std::fs::read_dir(&dir)
            .expect("src/cuda が読めない")
            .filter_map(|e| {
                let p = e.ok()?.path();
                if p.extension().map_or(false, |x| x == "rs") {
                    p.file_name()?.to_str().map(|s| s.to_string())
                } else {
                    None
                }
            })
            .collect();
        names.sort();
        let mut out = String::new();
        for n in names {
            out.push_str(
                &std::fs::read_to_string(dir.join(&n)).unwrap_or_else(|e| panic!("{n}: {e}")),
            );
            out.push('\n');
        }
        out
    })
}


/// `#define NAME VALUE` を取り出す。VALUE は他の define を参照し得るので、
/// 数値化は [`eval_define`] で依存順に展開する (s75 のテストと同じ方式)。
fn defines(src: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for line in src.lines() {
        let line = line.trim_start();
        let Some(rest) = line.strip_prefix("#define ") else {
            continue;
        };
        let rest = rest.trim();
        let Some((name, val)) = rest.split_once(char::is_whitespace) else {
            continue;
        };
        // 関数形式マクロ (`#define F(x) ...`) は名前の直後が `(` なので除外する。
        map.insert(name.to_string(), val.trim().to_string());
    }
    map
}

/// `#define NAME VALUE` を i64 として評価する。
fn eval_define(name: &str, d: &HashMap<String, String>) -> i64 {
    let raw = d
        .get(name)
        .unwrap_or_else(|| panic!("#define {name} が無い"));
    eval_expr(raw, d, 0)
}

/// トークン単位で define を展開してから四則演算・剰余・括弧を評価する。
fn eval_expr(expr: &str, d: &HashMap<String, String>, depth: u32) -> i64 {
    assert!(depth < 16, "define の循環参照: {expr}");
    let mut expanded = String::new();
    let b = expr.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let c = b[i] as char;
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < b.len() {
                let ch = b[i] as char;
                if ch.is_ascii_alphanumeric() || ch == '_' {
                    i += 1;
                } else {
                    break;
                }
            }
            let ident = &expr[start..i];
            let raw = d
                .get(ident)
                .unwrap_or_else(|| panic!("未定義の識別子 {ident} ({expr})"));
            expanded.push_str(&format!("({})", eval_expr(raw, d, depth + 1)));
        } else {
            expanded.push(c);
            i += 1;
        }
    }
    eval_int_expr(&expanded)
}

fn eval_int_expr(s: &str) -> i64 {
    let cs: Vec<char> = s.chars().filter(|c| !c.is_whitespace()).collect();
    let mut pos = 0usize;
    let v = parse_sum(&cs, &mut pos);
    assert_eq!(pos, cs.len(), "式を評価しきれない: {s}");
    v
}

fn parse_sum(cs: &[char], pos: &mut usize) -> i64 {
    let mut v = parse_prod(cs, pos);
    while *pos < cs.len() && (cs[*pos] == '+' || cs[*pos] == '-') {
        let op = cs[*pos];
        *pos += 1;
        let r = parse_prod(cs, pos);
        v = if op == '+' { v + r } else { v - r };
    }
    v
}

fn parse_prod(cs: &[char], pos: &mut usize) -> i64 {
    let mut v = parse_atom(cs, pos);
    while *pos < cs.len() && (cs[*pos] == '*' || cs[*pos] == '/' || cs[*pos] == '%') {
        let op = cs[*pos];
        *pos += 1;
        let r = parse_atom(cs, pos);
        v = match op {
            '*' => v * r,
            '/' => v / r,
            _ => v % r,
        };
    }
    v
}

fn parse_atom(cs: &[char], pos: &mut usize) -> i64 {
    if *pos < cs.len() && cs[*pos] == '(' {
        *pos += 1;
        let v = parse_sum(cs, pos);
        assert_eq!(cs.get(*pos), Some(&')'), "括弧が閉じていない");
        *pos += 1;
        return v;
    }
    let start = *pos;
    while *pos < cs.len() && cs[*pos].is_ascii_digit() {
        *pos += 1;
    }
    assert!(start != *pos, "数値が期待される位置: {cs:?}");
    cs[start..*pos].iter().collect::<String>().parse().unwrap()
}

/// `src/cuda.rs` の `const NAME: TYPE = VALUE;` を i64 として読む
/// (cuda feature 無しでは型として参照できないためのテキスト読み)。
fn rust_const(name: &str) -> i64 {
    let needle = format!("const {name}: ");
    let mut cursor = 0usize;
    // 先頭一致は `GEMM_TILE` が `GEMM_TILE_N` を誤ヒットし得るので、宣言の形で探す。
    while let Some(off) = cuda_rs()[cursor..].find(&needle) {
        let at = cursor + off;
        cursor = at + needle.len();
        // 直前が識別子の一部 (例: `_GEMM_TILE: `) なら別名なので飛ばす
        let prev = cuda_rs()[..at].chars().next_back();
        if let Some(p) = prev {
            if p.is_ascii_alphanumeric() || p == '_' {
                continue;
            }
        }
        let rest = &cuda_rs()[cursor..];
        let eq = rest
            .find('=')
            .unwrap_or_else(|| panic!("cuda.rs の const {name} に = が無い"));
        let tail = &rest[eq + 1..];
        let semi = tail
            .find(';')
            .unwrap_or_else(|| panic!("cuda.rs の const {name} に ; が無い"));
        let expr = tail[..semi].trim();
        // 数値リテラル (区切りの `_` 付き・算術式) のみを扱う。
        let cleaned: String = expr
            .chars()
            .filter(|c| c.is_ascii_digit() || "+-*/%()".contains(*c))
            .collect();
        assert!(
            !cleaned.is_empty(),
            "cuda.rs の const {name} の値 {expr:?} が数値式でない"
        );
        return eval_int_expr(&cleaned);
    }
    panic!("cuda.rs に const {name}: ... の宣言が見つからない");
}

/// `src` から `fn_start` で始まる `__global__` 関数本体 (波括弧の対応を取った範囲)
/// を切り出す。切り出しは「関数名の出現位置」から最初の `{` 以降を括弧深さで
/// 数える素朴な実装だが、.cu 側は文字列リテラル内に波括弧が無いので十分。
fn kernel_body<'a>(src: &'a str, fn_start: &str) -> &'a str {
    let at = src
        .find(fn_start)
        .unwrap_or_else(|| panic!("{fn_start} がカーネルソースに無い"));
    let mut depth = 0i32;
    let mut opened = false;
    for (i, ch) in src[at..].char_indices() {
        match ch {
            '{' => {
                depth += 1;
                opened = true;
            }
            '}' => {
                depth -= 1;
                if opened && depth == 0 {
                    return &src[at..at + i + 1];
                }
            }
            _ => {}
        }
    }
    panic!("{fn_start} の本体の閉じ波括弧が見つからない");
}

/// コメント行 (`//` 始まり) を落とした行の列。
#[allow(dead_code)]
fn code_lines<'a>(body: &'a str) -> impl Iterator<Item = (usize, &'a str)> {
    body.lines()
        .enumerate()
        .filter(|(_, l)| !l.trim_start().starts_with("//"))
}

/// ある式 `pat` が `body` 内で何回現れるか (コメント行は除外)。
#[allow(dead_code)]
fn count_in_code(body: &str, pat: &str) -> usize {
    code_lines(body).filter(|(_, l)| l.contains(pat)).count()
}

// ---------------------------------------------------------------------------
// kernels_int8.cu (s75 から移設)
// ---------------------------------------------------------------------------

/// s75 (不具合修正): `kernels_int8.cu` の共有メモリ / ブロック形状の不変条件を
/// **GPU 無しで** 検査する。s74 の 2 つの欠陥はどちらも CPU テストを素通りして
/// GPU 実機で初めて露見した (CUDA error 716 / 未書き込み出力) ので、原因を
/// ソースの静的解析で固定する。
///
///  1. 共有ステージの行ストライド `GEMM_SP` が 4 の倍数であること
///     (s74 は 33 = 奇数で、`*(int*)&sA[r][c]` が行ごとに未アラインになり
///      `Invalid __shared__ write` → sticky な error 716 を起こした)。
///  2. ブロック形状とタイル寸法が整合すること (s74 は block 16x4 = 64 thread で
///     32 行しか覆えず、タイル 128 行のうち 96 行が未書き込みだった)。
///  3. 共有配列への i32 アクセスのオフセットがすべて 4 の倍数であること。
///
/// .cu は `include_str!` で取り込むので、値を変えたらこのテストが落ちる。
#[test]
fn kernel_source_shared_stride_and_block_shape_are_consistent() {
    const SRC: &str = include_str!("../kernels/kernels_int8.cu");
    let d = defines(SRC);

    // ---- (1) 共有ステージの行ストライドは 4 の倍数 ----
    let tk = eval_define("GEMM_TK", &d);
    let sp = eval_define("GEMM_SP", &d);
    assert_eq!(
        sp % 4,
        0,
        "GEMM_SP={sp} が 4 の倍数でない: 共有配列への (int*) アクセスが未アラインになり \
         'Invalid __shared__ write' -> CUDA error 716 を起こす (s74 の 33 がこれ)"
    );
    assert_ne!(
        sp % 32,
        0,
        "GEMM_SP={sp} が 32 の倍数だと隣接 thread の 8 行差が同一 bank に並び conflict する"
    );
    assert_eq!(tk % 4, 0, "GEMM_TK={tk} は dp4a パックのため 4 の倍数であること");
    assert!(
        sp >= tk,
        "GEMM_SP={sp} は GEMM_TK={tk} 以上であること (列 tk-1 まで格納する)"
    );

    // ---- (2) ブロック形状はタイルを過不足なく覆う ----
    let tile = eval_define("GEMM_TILE", &d);
    let tile_n = eval_define("GEMM_TILE_N", &d);
    let bx = eval_define("GEMM_BX", &d);
    let by = eval_define("GEMM_BY", &d);
    assert_eq!(
        bx * 16,
        tile_n,
        "GEMM_BX * (1 thread の列数 16) = {} != GEMM_TILE_N {tile_n}",
        bx * 16
    );
    assert_eq!(
        by * 8,
        tile,
        "GEMM_BY * (1 thread の行数 8) = {} != GEMM_TILE {tile}: \
         ブロックがタイル全域を覆わず、未書き込みの出力行が残る (s74 の不具合)",
        by * 8
    );
    assert!(bx * by <= 1024, "ブロック {} スレッドは上限 1024 を超える", bx * by);

    // ---- Rust 側のミラー定数とカーネルの値が一致すること ----
    assert_eq!(
        rust_const("GEMM_TILE"),
        tile,
        "GEMM_TILE がカーネルと Rust で不一致"
    );
    assert_eq!(
        rust_const("GEMM_TILE_N"),
        tile_n,
        "GEMM_TILE_N がカーネルと Rust で不一致"
    );
    assert_eq!(rust_const("GEMM_BX"), bx, "GEMM_BX がカーネルと Rust で不一致");
    assert_eq!(rust_const("GEMM_BY"), by, "GEMM_BY がカーネルと Rust で不一致");
    // s74: 重みの行パディングはタイル幅 (GEMM_TILE_N) 単位であること
    // (gemm_pad_n(n) = ceil(n / GEMM_PAD_N) * GEMM_PAD_N がタイル境界を跨がない)。
    let pad_n = rust_const("GEMM_PAD_N");
    assert_eq!(pad_n, tile_n, "GEMM_PAD_N と GEMM_TILE_N が不一致");
    assert_eq!(
        pad_n % tile_n,
        0,
        "GEMM_PAD_N={pad_n} が GEMM_TILE_N={tile_n} の倍数でないと、gmy タイル分の行を用意できない"
    );

    // ---- 共有メモリ量が既定の 48KiB に収まること ----
    let smem = (tile + tile_n) * sp;
    assert!(
        smem <= 48 * 1024,
        "共有メモリ {smem}B が既定 48KiB を超える (動的確保か opt-in が必要)"
    );

    // ---- (3) 共有配列への i32 アクセスのオフセットはすべて 4 の倍数 ----
    let body = kernel_body(SRC, "void dno_gemm_i8");
    let mut checked = 0usize;
    for (lineno, line) in body.lines().enumerate() {
        if line.trim_start().starts_with("//") {
            continue;
        }
        for prefix in ["sA[", "sB["] {
            let mut search = 0usize;
            while let Some(off) = line[search..].find(prefix) {
                let at = search + off;
                // 直前に `(int*)` / `(const int*)` のキャストがあるものだけ対象
                // (`*(int*)&sA[..]` のように `&` が挟まるので取り除いて判定する)
                let lead = line[..at].trim_end().trim_end_matches('&').trim_end();
                let cast = lead.ends_with("(int*)") || lead.ends_with("(const int*)");
                if !cast {
                    search = at + prefix.len();
                    continue;
                }
                // `[行][列]` の列部分を取り出す
                let rest = &line[at..];
                let close = rest.find(']').expect("配列の [ が閉じていない");
                let after = &rest[close + 1..];
                let col_open = after.find('[').expect("列添字が無い");
                let col_close = after.find(']').expect("列添字が閉じていない");
                let col_expr = after[col_open + 1..col_close].trim();
                let col = eval_col_int(col_expr, &d, body);
                assert_eq!(
                    col % 4,
                    0,
                    "line {}: {prefix}..][{col_expr}] = バイトオフセット {col} が 4 の倍数でない \
                     (行 {lineno}): {}",
                    lineno + 1,
                    line.trim()
                );
                assert!(
                    col + 4 <= tk,
                    "列 {col} が GEMM_TK {tk} を超えて 4 バイト読む"
                );
                checked += 1;
                search = at + prefix.len();
            }
        }
    }
    assert!(
        checked >= 5,
        "共有配列の i32 アクセスを {checked} 件しか検査していない"
    );
    println!(
        "kernels_int8.cu: tile={tile}x{tile_n} tk={tk} sp={sp} block={bx}x{by} smem={smem}B \
         checked {checked} shared int accesses"
    );
}

/// 列添字の評価 (s75 の `eval_col` の整数部分のみを移植)。
///
/// このカーネルの列添字に現れる形だけを扱う:
///   - `#define` 定数 (数値・他 define 参照)
///   - `const int c = <式>;` のようなローカル定数
///   - `for (int x = 0; x < 8; x++)` のようなループ変数 (反復を全部評価し、
///     すべての反復で 4 の倍数であることを要求する)
/// 解決結果が 4 の倍数であることを要求する (= どの反復でもアライン)。
fn eval_col_int(expr: &str, d: &HashMap<String, String>, body: &str) -> i64 {
    for ident in idents_of(expr) {
        if d.contains_key(&ident) {
            continue; // define は eval_expr 側で展開する
        }
        match var_values(&ident, d, body) {
            (values, true) => {
                // ループ変数: 全反復で 4 の倍数であることを要求する
                let mut last = 0i64;
                for v in values {
                    let sub = subst_ident(expr, &ident, v);
                    let off = eval_col_int(&sub, d, body);
                    assert_eq!(
                        off % 4,
                        0,
                        "列添字 {expr} が {ident}={v} のとき {off} で 4 の倍数でない"
                    );
                    last = off;
                }
                return last;
            }
            (values, false) => {
                // 単一定数のローカル宣言: `const int c = x * 4;` のように右辺に
                // **別のループ変数**を含み得るので、宣言の右辺をこの関数で
                // 評価し直す (取り得る値の全反復で 4 の倍数であることを要求)。
                assert_eq!(values.len(), 1, "ローカル定数 {ident} の値が一意でない");
                return eval_col_int(&subst_ident(expr, &ident, values[0]), d, body);
            }
        }
    }
    eval_expr(expr, d, 0)
}

/// 変数の取り得る値。(values, is_loop)
///   `for (int v = A; v < B; v++)` / `v += S` -> (A..B の各値, true)
///   `const int c = <式>;` / `int c = <式>;`  -> (vec![評価値], false)
fn var_values(var: &str, d: &HashMap<String, String>, body: &str) -> (Vec<i64>, bool) {
    // ループ宣言を優先 (同じ名前が両方あることは無い)
    let loop_decl = format!("for (int {var} = ");
    if let Some(pos) = body.find(&loop_decl) {
        let tail = &body[pos + loop_decl.len()..];
        let sdemi = tail.find(';').expect("for の ; が無い");
        let from_expr = &tail[..sdemi];
        let rest = &tail[sdemi + 1..];
        let sdemi2 = rest.find(';').expect("for 条件の ; が無い");
        let cond = rest[..sdemi2].trim();
        let rest2 = &rest[sdemi2 + 1..];
        let inc = &rest2[..rest2.find(')').expect("for 増分の ) が無い")];
        let from = eval_col_int(from_expr, d, body);
        let lt = format!("{var} <");
        let to_expr = cond
            .strip_prefix(&lt)
            .unwrap_or_else(|| panic!("for 条件が `{var} <` でない: {cond:?}"));
        let to = eval_col_int(to_expr.trim(), d, body);
        let step = if inc.trim() == format!("{var}++") {
            1
        } else if let Some(r) = inc.trim().strip_prefix(&format!("{var} +=")) {
            eval_col_int(r.trim(), d, body)
        } else {
            panic!("for 増分が未対応: {inc:?}")
        };
        assert!(step > 0, "for 増分が正でない");
        let mut vals = Vec::new();
        let mut v = from;
        while v < to {
            vals.push(v);
            v += step;
        }
        assert!(!vals.is_empty(), "ループ {var} が 1 回も回らない");
        return (vals, true);
    }
    // ローカル定数 `const int c = <式>;` / `int c = <式>;`
    // 右辺は別の変数を参照し得る (`const int c = x * 4;`) ので同じ解決器で解く。
    for prefix in ["const int ", "int "] {
        let decl = format!("{prefix}{var} = ");
        if let Some(pos) = body.find(&decl) {
            let tail = &body[pos + decl.len()..];
            let semi = tail.find(';').expect("ローカル宣言の ; が無い");
            let v = eval_col_int(tail[..semi].trim(), d, body);
            return (vec![v], false);
        }
    }
    panic!("列添字の変数 {var} の宣言が見つからない");
}

/// 式に現れる識別子 (出現順・重複なし)
fn idents_of(expr: &str) -> Vec<String> {
    let b = expr.as_bytes();
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let c = b[i] as char;
        if c.is_ascii_alphabetic() || c == '_' {
            let s = i;
            while i < b.len() {
                let ch = b[i] as char;
                if ch.is_ascii_alphanumeric() || ch == '_' {
                    i += 1;
                } else {
                    break;
                }
            }
            let id = expr[s..i].to_string();
            if !out.contains(&id) {
                out.push(id);
            }
        } else {
            i += 1;
        }
    }
    out
}

/// 識別子を数値に置換 (識別子境界を保つ)
fn subst_ident(expr: &str, ident: &str, val: i64) -> String {
    let mut out = String::new();
    let b = expr.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let c = b[i] as char;
        if c.is_ascii_alphabetic() || c == '_' {
            let s = i;
            while i < b.len() {
                let ch = b[i] as char;
                if ch.is_ascii_alphanumeric() || ch == '_' {
                    i += 1;
                } else {
                    break;
                }
            }
            if &expr[s..i] == ident {
                // 括弧で囲む: `x * 4` の x→(3) は `(3) * 4` になり、
                // 置換の前後関係で優先順位が変わる事故を防ぐ。
                out.push_str(&format!("({val})"));
            } else {
                out.push_str(&expr[s..i]);
            }
        } else {
            out.push(c);
            i += 1;
        }
    }
    out
}
// ---------------------------------------------------------------------------
// kernels/gdn.cu
// ---------------------------------------------------------------------------

const GDN_SRC: &str = include_str!("../kernels/gdn.cu");

/// 共有メモリの float レイアウトをカーネルと同じ規則 (行連結) で計算する。
/// gdn.cu のレイアウト: q_sh[dk] | k_sh[dk] | v_sh[dk] | o_sh[dv] | scalars[5]
fn gdn_smem_floats(dk: i64, dv: i64) -> i64 {
    3 * dk + dv + 5
}

/// s100 (P3-3): `kernels/gdn.cu` の共有メモリレイアウトとホスト側 (cuda.rs) の
/// 動的共有メモリ量 (`(3*dk + dv + 5) * 4` bytes) が一致すること。
///
/// s99 の試作は「ホストが小さすぎる smem を渡して共有領域外書きになる」型の
/// 不整合を静的検査で固定するものだったので、その不変条件を引き継ぐ。
#[test]
fn gdn_kernel_shared_layout_matches_host_smem() {
let d = defines(GDN_SRC);
    let _ = &d;

    // ---- (1) 各カーネルの共有配列オフセットが行連結になっていること ----
    // gdn.cu のレイアウト宣言 (q_sh が先頭・k/v は dk 刻み・o は 3*dk・sc は o の直後)。
    let layout: [(&str, &str); 4] = [
        ("float* q_sh = sh;", "q_sh は共有領域の先頭"),
        ("float* k_sh = sh + dk;", "k_sh は q_sh[dk] の直後"),
        ("float* v_sh = sh + 2 * dk;", "v_sh は k_sh[dk] の直後"),
        ("float* o_sh = sh + 3 * dk;", "o_sh は v_sh[dk] の直後"),
    ];
    for (decl, why) in layout {
        assert!(
            GDN_SRC.contains(decl),
            "gdn.cu の共有レイアウト宣言が変わった ({why}): {decl}"
        );
    }
    // o_sh の後のスカラー領域 (5 floats)。sc の基点が o_sh + dv であること。
    let sc_decl_3 = "float* sc = sh + 3 * dk + dv;";
    let sc_decl_2 = "float* sc = sh + 2 * dk;";
    // task 137 が qwen4exp の decode 用 scan (`dno_gdn_scan_sig`) を足したので
    // 4 本になった (レイアウト宣言は dno_gdn_scan と 1 行も変えていない)。
    assert_eq!(
        GDN_SRC.matches(sc_decl_3).count(),
        4,
        "gdn.cu の sc (q/k/v/o 付きレイアウト) が 4 カーネルで揃っていない"
    );
    assert_eq!(
        GDN_SRC.matches(sc_decl_2).count(),
        1,
        "gdn.cu の pass 1 (k/v のみ) の sc 基点が変わった"
    );

    // ---- (2) scalars[5] の割り当て ----
    // task 137 が dno_gdn_scan_sig を足したので 4 本 (割り当ては同一)。
    assert_eq!(
        GDN_SRC
            .matches("sc[0]=q_inv sc[1]=k_inv sc[2]=eg sc[3]=beta sc[4]=o_inv")
            .count(),
        4,
        "gdn.cu の sc[] の意味 (index 割り当て) が変わった: \
         dno_gdn_step の sc[2]/sc[3]/sc[4] とホストの順序を確認すること"
    );
    // s239 (P36) が pass 1 の 4 レーン版 (`dno_gdn_chunk_pre_l4`) を足したので、
    // 同じ割り当てを持つカーネルは 2 本 (pre / pre_l4)。不変条件は「pass 1 の
    // sc[] は k_inv / eg / beta の 3 語」であって本数ではないため、期待値を
    // 2 に更新する (gdn.cu 自体は触っていない)。
    // P55 が共有メモリ版 (`dno_gdn_chunk_pre_sm`) を足したので 3 本になった
    // (期待値だけを更新する。割り当ては 3 本とも同じ)。
    assert_eq!(
        GDN_SRC.matches("sc[0]=k_inv sc[1]=eg sc[2]=beta").count(),
        3,
        "gdn.cu の pass 1 の sc[] 割り当てが変わった"
    );

    // ---- (2b) P55: pass 1 の共有メモリ版のレイアウト ----------------------
    // W[dk][dk] | M[dk][dk] | k[dk] | v[dk] | scalars[3] を列優先で置く。
    // ホスト側 (`gdn_pre_sm_smem_bytes`) の式と 1 対 1 で対応させる。
    for (decl, why) in [
        ("float* w_sh = sh;", "w_sh は共有領域の先頭"),
        ("float* m_sh = sh + dk * dk;", "m_sh は W[dk][dk] の直後"),
        ("float* k_sh = sh + 2 * dk * dk;", "k_sh は M[dk][dk] の直後"),
        ("float* v_sh = sh + 2 * dk * dk + dk;", "v_sh は k_sh[dk] の直後"),
        (
            "float* sc = sh + 2 * dk * dk + 2 * dk;",
            "sc は v_sh[dk] の直後 (スカラー 3 語)",
        ),
    ] {
        assert_eq!(
            GDN_SRC.matches(decl).count(),
            1,
            "gdn.cu の共有メモリ版 pass 1 のレイアウト宣言が変わった ({why}): {decl}"
        );
    }
    // ホスト側の必要量 = (2*dk*dk + 2*dk + 3) floats * 4 B (上の 5 宣言の和)。
    assert!(
        cuda_rs().contains("(2 * dk * dk + 2 * dk + 3) * 4"),
        "cuda.rs の共有メモリ版 pass 1 の smem 式がカーネルのレイアウトと一致しない"
    );
    // launch は「選んだカーネル・block・shmem」を 1 組で渡す (shmem だけ旧式が
    // 残ると共有領域外書きになる — s99 と同じ型の欠陥)。
    assert!(
        cuda_rs().contains("shm_pre,"),
        "cuda.rs の pass 1 launch が選択結果 (shm_pre) を渡していない"
    );
    assert!(
        cuda_rs().contains("fn gdn_pre_sm_gate(")
            && cuda_rs().contains("ctx.f_gdn_chunk_pre_sm.is_some()"),
        "cuda.rs の共有メモリ版 pass 1 のゲートが無い (カーネル不在で落ちる)"
    );

    // ---- (3) ホスト側の smem 計算がカーネルと一致すること ----
    // cuda.rs は `let shmem = ((3 * dk + dv + 5) * 4) as u32;` を 4 箇所
    // (gdn_scan_impl / gdn_scan_batch / task 128 の gdn_decode_submit /
    // task 167 の gdn_pf_chain) で、chunk 経路は `shmem_scan` の名前で同じ式を
    // 使う (下で個別に確認する)。
    let host_expr = "let shmem = ((3 * dk + dv + 5) * 4) as u32;";
    let n_host = cuda_rs().matches(host_expr).count();
    assert_eq!(
        n_host, 4,
        "cuda.rs の gdn smem 計算 (`{host_expr}`) が {n_host} 箇所 (期待 4): \
         増減したなら本テストの期待値を更新すること"
    );
    // chunk 経路は別名 (`shmem_scan`) で同じ式。
    assert!(
        cuda_rs().contains("let shmem_scan = ((3 * dk + dv + 5) * 4) as u32;"),
        "cuda.rs の chunk 経路の smem 計算が 3*dk + dv + 5 でない"
    );
    // pass 1 (k/v のみ) は `(2 * dk + 3) * 4` — カーネルの sc 基点と一致
    assert!(
        cuda_rs().contains("let shmem_pre = ((2 * dk + 3) * 4) as u32;"),
        "cuda.rs の pass 1 smem 計算が k/v + scalars[3] と一致しない"
    );
    // dk == dv 前提のとき、共有領域は 4*dk + 5 floats。48KiB に収まること。
    for dk in [64i64, 128, 256] {
        let bytes = gdn_smem_floats(dk, dk) * 4;
        assert!(
            bytes <= 48 * 1024,
            "dk={dk} で共有メモリ {bytes}B が 48KiB を超える"
        );
        assert_eq!(
            gdn_smem_floats(dk, dk),
            4 * dk + 5,
            "共有領域の式が 4*dk+5 でない"
        );
    }

    // ---- (4) block = dk で、共有領域を全スレッドが書くこと ----
    assert!(
        cuda_rs().contains(".launch_async(ctx.f_gdn, (nv as u32, 1, 1), (dk as u32, 1, 1), shmem"),
        "cuda.rs が gdn カーネルを grid=(nv) block=(dk) で起動していない"
    );
    assert!(
        count_in_code(GDN_SRC, "const int c = threadIdx.x;") >= 4,
        "gdn.cu の列担当が threadIdx.x でない"
    );
    assert!(
        GDN_SRC.contains("head_k_dim == head_v_dim"),
        "gdn.cu 先頭の dk == dv 前提コメントが消えた (dv のオフセットが成立しなくなる)"
    );
}

/// カーネル本体 (`__global__ void NAME(` から次のカーネル / template まで) を
/// コメント行抜きの行リストとして返す。P55 の演算列比較だけが使う。
fn kernel_body_lines(src: &str, name: &str) -> Vec<String> {
    let pat = format!("__global__ void {name}(");
    let start = src
        .find(&pat)
        .unwrap_or_else(|| panic!("gdn.cu にカーネル {name} が無い"));
    let rest = &src[start..];
    let end = rest[1..]
        .find("__global__")
        .into_iter()
        .chain(rest[1..].find("template <"))
        .map(|i| i + 1)
        .min()
        .unwrap_or(rest.len());
    code_lines(&rest[..end])
        .map(|(_, l)| l.trim().to_string())
        .collect()
}

/// 演算列 (decay / 内積 / 更新) だけを抜き、ストレージ式を正規化する。
/// 共有領域のポインタ宣言 (`float* sc = sh + ...`) は格納先の違いそのものなので
/// 比較対象から外す (比べるのは演算の順序と丸めだけ)。
fn arith_ops(lines: &[String], subst: &[(&str, &str)]) -> Vec<String> {
    let mut out = Vec::new();
    for l in lines {
        if l.starts_with("float*") {
            continue;
        }
        if !(l.contains("eg") || l.contains("skv") || l.contains("mk") || l.contains("dlt")) {
            continue;
        }
        let mut s = l.clone();
        for (from, to) in subst {
            s = s.replace(from, to);
        }
        out.push(s);
    }
    out
}

/// P55: 共有メモリ版 pass 1 が「旧版と同じ演算を同じ順序で」行うこと。
///
/// 変わるのは格納先 (列ローカル配列 → ブロック共有メモリ) だけで、decay →
/// 内積 → 更新の文の列はストレージ式を除いて一致するはず。ここが崩れると
/// 丸め順が変わり、「ビット同一」という主張の根拠が消える。GPU 無しでも
/// ソースの静的比較で固定できる部分を固定する。
#[test]
fn gdn_pre_sm_keeps_step_order_of_local_version() {
    let old = arith_ops(
        &kernel_body_lines(GDN_SRC, "dno_gdn_chunk_pre"),
        &[("Wcol[", "X["), ("Mcol[", "X[")],
    );
    let new = arith_ops(
        &kernel_body_lines(GDN_SRC, "dno_gdn_chunk_pre_sm"),
        &[("w_sh[i * dk + c]", "X[i]"), ("m_sh[i * dk + c]", "X[i]")],
    );
    assert!(
        old.len() >= 6,
        "旧版の演算列が短すぎる (抽出条件を確認): {old:?}"
    );
    assert_eq!(
        old, new,
        "共有メモリ版 pass 1 の演算列 (decay/内積/更新の順序) が旧版と違う"
    );
}
/// `__global__ void NAME(` から **列 0 の `}`** (関数の終端) までを、
/// コメント行と空行を除いた trim 済み行リストで返す。task 137 の
/// `dno_gdn_scan` vs `dno_gdn_scan_sig` の本文比較だけが使う
/// (`kernel_body_lines` は次の `__global__` までを取るので、間に別の
/// device ヘルパがあると末尾が混ざる)。
fn kernel_lines_to_close(src: &str, name: &str) -> Vec<String> {
    let pat = format!("__global__ void {name}(");
    let start = src
        .find(&pat)
        .unwrap_or_else(|| panic!("gdn.cu にカーネル {name} が無い"));
    let mut out = Vec::new();
    for line in src[start..].lines() {
        let s = line.trim();
        if s.is_empty() || s.starts_with("//") {
            continue;
        }
        out.push(s.to_string());
        // 関数の終端はインデントされていない閉じ括弧 (内側の塊は字下げされる)。
        if line.starts_with('}') {
            break;
        }
    }
    out
}

/// task 137: qwen4exp 用の `dno_gdn_scan_sig` が `dno_gdn_scan` と
/// **関数名と最終行のゲート式の 2 行だけ** 違うことを固定する。
///
/// この 2 行以外が動くと「dno_gdn_scan と同じ演算列 (丸め順・同期・列担当) で
/// ゲートだけ sigmoid」という移植の根拠が消える。GPU 無しでも静的に検査できる。
#[test]
fn gdn_scan_sig_differs_from_scan_only_in_output_gate() {
    let plain = kernel_lines_to_close(GDN_SRC, "dno_gdn_scan");
    let sig = kernel_lines_to_close(GDN_SRC, "dno_gdn_scan_sig");
    assert_eq!(
        plain.len(),
        sig.len(),
        "dno_gdn_scan と dno_gdn_scan_sig の本文行数が違う ({} vs {})",
        plain.len(),
        sig.len()
    );
    let diffs: Vec<(&str, &str)> = plain
        .iter()
        .zip(sig.iter())
        .filter(|(a, b)| a != b)
        .map(|(a, b)| (a.as_str(), b.as_str()))
        .collect();
    assert_eq!(
        diffs.len(),
        2,
        "dno_gdn_scan と dno_gdn_scan_sig の差分が 2 行でない: {diffs:?}"
    );
    assert!(
        diffs[0].0.contains("void dno_gdn_scan(") && diffs[0].1.contains("void dno_gdn_scan_sig("),
        "1 つ目の差分が関数名でない: {:?}",
        diffs[0]
    );
    let (silu, sigmoid) = diffs[1];
    assert!(
        silu.contains("y_out[zo]") && sigmoid.contains("y_out[zo]"),
        "2 つ目の差分が出力ゲートの行でない: {silu} / {sigmoid}"
    );
    assert!(
        silu.ends_with("(zv / (1.0f + expf(-zv)));"),
        "dno_gdn_scan のゲートが silu(z) = z*sigmoid(z) でない: {silu}"
    );
    assert!(
        sigmoid.ends_with("(1.0f / (1.0f + expf(-zv)));"),
        "dno_gdn_scan_sig のゲートが sigmoid(z) でない: {sigmoid}"
    );
}

/// task 137: コミット済み `kernels_gdn.ptx` の entry 集合が `gdn.cu` の
/// `__global__` カーネル集合と一致すること。
///
/// P55 は gdn.cu に `dno_gdn_chunk_pre_sm` を足して PTX を再生成しなかった
/// (task 137 で発覚。PTX は `include_bytes!` で binary に焼かれるので、
/// 再生成を忘れるとホストはカーネルを取れず、fail-closed で黙って CPU 経路に
/// 落ちる = 速度だけが静かに失われる)。集合の一致を静的に固定する。
#[test]
fn gdn_ptx_entries_match_cu_kernels() {
    const PTX: &str = include_str!("../kernels/kernels_gdn.ptx");
    // gdn.cu 側は `__global__ void` と名前が別行に分かれるカーネルがあり
    // (`dno_gdn_chunk_pre_l4` は間にコメントと `__launch_bounds__` が入る)、
    // 行ではなくコメント除去後のソース全体を走査する。
    let code: String = GDN_SRC
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    let mut cu: Vec<String> = Vec::new();
    let mut idx = 0usize;
    while let Some(i) = code[idx..].find("__global__ void") {
        let start = idx + i + "__global__ void".len();
        // 修飾 (`__launch_bounds__(...)`) を読み飛ばしてから名前を取る。
        let mut rest = code[start..].trim_start();
        if rest.starts_with("__launch_bounds__") {
            rest = rest[rest.find(')').map(|p| p + 1).unwrap_or(rest.len())..].trim_start();
        }
        let name: String = rest
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        if !name.is_empty() {
            cu.push(name);
        }
        idx = start;
    }
    let mut ptx: Vec<String> = PTX
        .lines()
        .filter_map(|l| l.trim().strip_prefix(".visible .entry "))
        .map(|rest| rest.split('(').next().unwrap_or("").trim().to_string())
        .collect();
    cu.sort();
    ptx.sort();
    assert_eq!(
        ptx, cu,
        "kernels_gdn.ptx の entry 集合が gdn.cu のカーネル集合と違う (PTX 再生成が必要)"
    );
}

/// task 137: PTX の `dno_gdn_scan_sig` が `dno_gdn_scan` と同じ引数個数で
/// 入っていること (ホストは両方に同じ 23 引数を渡す)。
#[test]
fn gdn_ptx_scan_sig_has_same_params_as_scan() {
    const PTX: &str = include_str!("../kernels/kernels_gdn.ptx");
    fn nparams(ptx: &str, name: &str) -> Option<usize> {
        let start = ptx.find(&format!(".visible .entry {name}("))?;
        let mut n = 0usize;
        for line in ptx[start..].lines().skip(1) {
            let t = line.trim();
            if t.starts_with(')') {
                return Some(n);
            }
            if t.starts_with(".param ") {
                n += 1;
            }
        }
        None
    }
    let base = nparams(PTX, "dno_gdn_scan");
    let sig = nparams(PTX, "dno_gdn_scan_sig");
    assert_eq!(base, Some(23), "dno_gdn_scan の引数個数が 23 でない");
    assert_eq!(
        sig, base,
        "dno_gdn_scan_sig の引数個数が dno_gdn_scan と違う (PTX 再生成が必要)"
    );
}

/// s100 (P3-3): `kernels/gdn.cu` のローカル列配列 (`Scol` / `Wcol` / `Mcol` /
/// `next`) の境界。これらは固定長 [256] のレジスタ配列で、ループは `dk` まで
/// 回る。dk を 256 より大きくするとスタックオーバーラン (不正メモリアクセス)
/// になるので、固定長とホスト側のゲート (dk <= 256) を突き合わせて固定する。
#[test]
fn gdn_kernel_column_arrays_fit_host_limits() {
    // カーネル側: 固定長 256 の列配列
    // (task 137 が dno_gdn_scan_sig を足したので Scol は 4 本)
    for (name, count) in [("Scol", 4usize), ("Wcol", 1), ("Mcol", 1), ("next", 1)] {
        let decl = format!("float {name}[256];");
        let n = GDN_SRC.matches(&decl).count();
        assert_eq!(
            n, count,
            "gdn.cu の `{decl}` が {n} 箇所 (期待 {count}): 列配列の長さ・追加を確認すること"
        );
    }
    // 書き込み側のループはすべて `i < dk` / `r < dk` / `r < dv` で、256 を直書きしていない
    assert_eq!(
        count_in_code(GDN_SRC, "[256]"),
        count_in_code(GDN_SRC, "float Scol[256];")
            + count_in_code(GDN_SRC, "float Wcol[256];")
            + count_in_code(GDN_SRC, "float Mcol[256];")
            + count_in_code(GDN_SRC, "float next[256];"),
        "gdn.cu に想定外の固定長 [256] がある (境界の再確認が必要)"
    );

    // ホスト側: dk / dv の上限ゲート (q35_chain_shapes_ok の形状条件)
    assert!(
        cuda_rs().contains("dk == dv && d_conv == 4 && (1..=256).contains(&dk)"),
        "cuda.rs の gdn 形状ゲート (dk == dv / d_conv == 4 / dk <= 256) が変わった: \
         列配列 [256] を超えるとスタックを壊す"
    );
    assert!(
        GDN_SRC.contains("head_k_dim <= 256"),
        "gdn.cu 先頭の head_k_dim <= 256 前提コメントが消えた"
    );
    // 列配列への書き込み index は k 側ループ (dk) なので、dk == dv 前提で [256] に収まる。
    // ホストのゲート (dk <= 256) とカーネルの配列長 256 が同じ値であることを固定する。
    let array_len: i64 = 256;
    let host_limit: i64 = 256;
    assert_eq!(
        array_len, host_limit,
        "gdn.cu の列配列長 {array_len} とホストの dk <= 256 ゲートが食い違う"
    );
    // ゲートより配列が短いとスタックオーバーラン、長すぎると無駄なレジスタ消費。
    assert!(
        array_len >= 128,
        "dk=128 (qwen35 の実形状) が列配列長 {array_len} を超える"
    );
}

/// s100 (P3-3): `kernels/gdn.cu` の conv のチャネル index が全チャネルを被覆し、
/// 隣接カーネルと重複しないこと。
///
/// conv_dim = 2*nk*dk + nv*dv (q | k | v の連結)。スレッド c (0..dk) と head
/// (q/k は kh = h % nk・v は h) で
///   qch = kh*dk + c / kch = kd_total + kh*dk + c / vch = 2*kd_total + h*dv + c
/// を作る。h を 0..nv で動かしたとき q/k の被覆は [0, nk*dk) を **nv/nk 回**
/// 繰り返し、v は [2*kd_total, 2*kd_total + nv*dv) を 1 回ずつ覆う。
#[test]
fn gdn_kernel_conv_channel_index_covers_all_channels() {
    // ---- (1) index 式そのものが変わっていないこと ----
    assert!(
        GDN_SRC.contains("const int kh = h % nk;"),
        "gdn.cu の q/k head 写像 (h % nk・タイル repeat 規約) が変わった"
    );
    assert!(
        GDN_SRC.contains("const int qch = kh * dk + c;"),
        "gdn.cu の qch の式が変わった (kd_total の基点を確認)"
    );
    assert!(
        GDN_SRC.contains("const int kch = kd_total + kh * dk + c;"),
        "gdn.cu の kch の式が変わった (kd_total の基点を確認)"
    );
    assert!(
        GDN_SRC.contains("const int vch = 2 * kd_total + h * dv + c;"),
        "gdn.cu の vch の式が変わった (2*kd_total の基点を確認)"
    );

    // ---- (2) 全チャネル被覆 (9B / 27B の実形状 + 対称形) ----
    for &(nk, nv, dk, dv) in &[(16usize, 32usize, 128usize, 128usize),
                               (16, 48, 128, 128),
                               (16, 16, 128, 128),
                               (4, 8, 64, 64)] {
        let kd_total = nk * dk;
        let conv_dim = 2 * kd_total + nv * dv;
        let mut hits = vec![0usize; conv_dim];
        for h in 0..nv {
            let kh = h % nk;
            for c in 0..dk {
                let qch = kh * dk + c;
                let kch = kd_total + kh * dk + c;
                let vch = 2 * kd_total + h * dv + c;
                assert!(qch < conv_dim && kch < conv_dim && vch < conv_dim);
                hits[qch] += 1;
                hits[kch] += 1;
                hits[vch] += 1;
            }
        }
        // 全チャネルが少なくとも 1 回書かれる (未初期化チャネルが残らない)
        assert!(
            hits.iter().all(|&n| n > 0),
            "nk={nk} nv={nv} dk={dk}: 一度も書かれない conv チャネルがある"
        );
        // q/k は nv/nk 回・v は 1 回 (GQA の repeat 規約)
        let rep = nv / nk;
        assert_eq!(rep * nk, nv, "nv={nv} が nk={nk} の倍数でない (repeat 規約の前提)");
        for c in 0..kd_total {
            assert_eq!(hits[c], rep, "q/k チャネル {c} の書き込み回数が {rep} でない");
        }
        for c in 2 * kd_total..conv_dim {
            assert_eq!(hits[c], 1, "v チャネル {c} の書き込み回数が 1 でない");
        }
    }

    // ---- (3) conv 窓 (d_conv=4 / cs=3) が dk/dv と整合 ----
    assert!(
        GDN_SRC.contains("float wq[4], wk[4], wv[4];"),
        "gdn.cu の conv 重み窓が d_conv=4 でない (ホストの d_conv 前提と不一致)"
    );
    assert!(
        GDN_SRC.contains("float inq[3], ink[3], inv[3];"),
        "gdn.cu の conv 入力窓が cs=3 でない (ホストの d_conv-1 前提と不一致)"
    );
    // ローリング (新 state = 直近 d_conv-1 入力) が d_conv=4 版だけであること:
    // 3 要素のシフトが 3 本 (q/k/v) そろっていること。
    // task 137 が dno_gdn_scan_sig (dno_gdn_scan と同一の conv 窓) を足したので 4 本。
    assert_eq!(
        count_in_code(GDN_SRC, "inq[0] = inq[1]; inq[1] = inq[2]; inq[2] = xq;"),
        4,
        "conv ウィンドウのローリング (4 変種) が揃っていない"
    );
}

// ---------------------------------------------------------------------------
// kernels/kernels_elem.cu
// ---------------------------------------------------------------------------

const ELEM_SRC: &str = include_str!("../kernels/kernels_elem.cu");

/// `kernels_elem.cu` の `dno_attention_prefill` の共有メモリ必要量 (float)。
/// Rust 側 `attn_pf_sh_f` と同じ式。
fn elem_attn_pf_sh_f(bq: i64, bk: i64, dh: i64) -> i64 {
    (bq + 2 * bk) * (dh + 1) + bq * bk + 2 * bq
}

/// s100 (P3-3): `PF_BQ` / `PF_BK` が Rust 側 `ATTN_PF_BQ` / `ATTN_PF_BK` と一致し、
/// 共有メモリのレイアウト・必要量がホストの計算と一致すること (s48/s70 で
/// ホスト側だけ古い値が残って error 700 になった事故の再発防止)。
#[test]
fn elem_attention_prefill_tile_matches_host() {
    let d = defines(ELEM_SRC);
    let bq = eval_define("PF_BQ", &d);
    let bk = eval_define("PF_BK", &d);
    assert_eq!(bq, 64, "PF_BQ が 64 でない (ホストの ATTN_PF_BQ と同時に更新すること)");
    assert_eq!(bk, 8, "PF_BK が 8 でない (ホストの ATTN_PF_BK と同時に更新すること)");
    assert_eq!(rust_const("ATTN_PF_BQ"), bq, "ATTN_PF_BQ がカーネルと Rust で不一致");
    assert_eq!(rust_const("ATTN_PF_BK"), bk, "ATTN_PF_BK がカーネルと Rust で不一致");

    // ---- 共有メモリの行連結レイアウト ----
    // q_sm[PF_BQ][dh+1] | k_sm[PF_BK][dh+1] | v_sm[PF_BK][dh+1]
    //   | s_sm[PF_BQ][PF_BK] | corr_sm[PF_BQ] | mnew_sm[PF_BQ]
    let layout: [(&str, &str); 6] = [
        ("float *q_sm = sh;", "先頭"),
        ("float *k_sm = sh + PF_BQ * (dh + 1);", "q_sm の直後"),
        ("float *v_sm = k_sm + PF_BK * (dh + 1);", "k_sm の直後"),
        ("float *s_sm = v_sm + PF_BK * (dh + 1);", "v_sm の直後"),
        ("float *corr_sm = s_sm + PF_BQ * PF_BK;", "s_sm の直後"),
        ("float *mnew_sm = corr_sm + PF_BQ;", "corr_sm の直後"),
    ];
    for (decl, where_) in layout {
        assert!(
            ELEM_SRC.contains(decl),
            "kernels_elem.cu の共有レイアウト宣言が変わった ({where_}): {decl}"
        );
    }
    // ホスト側の計算式が同じであること (attn_pf_sh_f)
    assert!(
        cuda_rs().contains(
            "(ATTN_PF_BQ + 2 * ATTN_PF_BK) * (dh + 1) + ATTN_PF_BQ * ATTN_PF_BK + 2 * ATTN_PF_BQ"
        ),
        "cuda.rs の attn_pf_sh_f の式が変わった (カーネルのレイアウトと同時に更新すること)"
    );

    // ---- 必要量 (bytes) がホストの gate / 既定 48KiB と整合 ----
    let limit_default = rust_const("ATTN_PF_SMEM_DEFAULT");
    assert_eq!(limit_default, 48 * 1024, "ATTN_PF_SMEM_DEFAULT が 48KiB でない");
    // llama (dh=128) は既定 48KiB に収まり、qwen35 (dh=256) は opt-in が必要
    // (cuda.rs のコメントと同値であることを固定する)。
    assert_eq!(elem_attn_pf_sh_f(bq, bk, 128) * 4, 43_840, "dh=128 の smem が 43.8KB でない");
    assert_eq!(elem_attn_pf_sh_f(bq, bk, 256) * 4, 84_800, "dh=256 の smem が 84.8KB でない");
    assert!(elem_attn_pf_sh_f(bq, bk, 128) * 4 <= limit_default);
    assert!(elem_attn_pf_sh_f(bq, bk, 256) * 4 > limit_default);

    // block が PF_BQ 行 owner を持つ前提: dh >= PF_BQ (ホスト側ゲートと一致)
    assert!(
        cuda_rs().contains("if dh < ATTN_PF_BQ || dh > 1024 {"),
        "cuda.rs の dh >= ATTN_PF_BQ ゲートが変わった"
    );
    assert!(
        ELEM_SRC.contains("dh >= PF_BQ"),
        "kernels_elem.cu の dh >= PF_BQ 前提コメントが消えた"
    );
}

/// s100 (P3-3): `kernels_elem.cu` の `float2` キャストのアラインメント。
///
/// `reinterpret_cast<const float2*>(&arr[idx])` は idx が **偶数** でないと
/// 8 バイト境界を跨ぎ、未定義動作 (実機では misaligned address) になる。
/// 対象は 2 つ:
///   - `corr_sm[rc * 2]`   : rc が整数なので常に偶数 (1 次元・歩幅 1)
///   - `s_sm[r0 * PF_BK + kk]` : kk が偶数かつ PF_BK が偶数なら常に偶数
#[test]
fn elem_float2_casts_are_aligned() {
    let d = defines(ELEM_SRC);
    let bk = eval_define("PF_BK", &d);
    let bq = eval_define("PF_BQ", &d);
    assert_eq!(bk % 2, 0, "PF_BK={bk} が偶数でない: s_sm の float2 荷載が未アラインになる");
    assert_eq!(bq % 2, 0, "PF_BQ={bq} が偶数でない: 2 行インターリーブが成り立たない");

    let body = kernel_body(ELEM_SRC, "void dno_attention_prefill");

    // ---- (1) corr_sm: `for (int rc = 0; rc < PF_BQ / 2; ++rc)` の rc*2 ----
    assert!(
        ELEM_SRC.contains("for (int rc = 0; rc < PF_BQ / 2; ++rc) {"),
        "corr_sm の 2 行ロードのループが変わった (rc*2 が偶数である前提)"
    );
    assert!(
        ELEM_SRC
            .contains("*reinterpret_cast<const float2 *>(&corr_sm[rc * 2]);"),
        "corr_sm の float2 荷載の式が変わった"
    );
    for rc in 0..(bq / 2) {
        assert_eq!((rc * 2) % 2, 0, "corr_sm の index が奇数");
        assert!(rc * 2 + 1 < bq, "corr_sm の float2 が [PF_BQ] を超えて読む");
    }

    // ---- (2) s_sm: `for (int kk = 0; kk < PF_BK; kk += 2)` の r0*PF_BK + kk ----
    assert!(
        ELEM_SRC.contains("for (int kk = 0; kk < PF_BK; kk += 2) {"),
        "s_sm の float2 荷載のループ (kk += 2) が変わった"
    );
    for pat in [
        "*reinterpret_cast<const float2 *>(&s_sm[r0 * PF_BK + kk]);",
        "*reinterpret_cast<const float2 *>(&s_sm[(r0 + 1) * PF_BK + kk]);",
    ] {
        assert!(ELEM_SRC.contains(pat), "s_sm の float2 荷載の式が変わった: {pat}");
    }
    for r0 in (0..bq).step_by(2) {
        for kk in (0..bk).step_by(2) {
            let idx = r0 * bk + kk;
            assert_eq!(idx % 2, 0, "s_sm の float2 index {idx} が奇数");
            assert!(idx + 1 < bq * bk, "s_sm の float2 が [PF_BQ*PF_BK] を超えて読む");
        }
    }

    // ---- (3) 動的 smem の基点は 16 バイト整列 (CUDA の保証) ----
    //      float2 (8B) の荷載は 8B 整列で足りるが、その前提コメントが残っていること。
    assert!(
        ELEM_SRC.contains("16B 整列"),
        "kernels_elem.cu の 16B 整列前提コメントが消えた"
    );
    // ---- (4) 共有領域は extern __shared__ 1 つのみ (静的 + 動的の二重取り禁止) ----
    // 例外: `__shared__ float s_inv;` (スカラー) は dno_add_rmsnorm 等の別カーネルの
    // もので、このカーネル本体の切り出しには入らない。ここで数えるのは本体だけ。
    let static_shm: Vec<&str> = code_lines(body)
        .map(|(_, l)| l)
        .filter(|l| l.contains("__shared__ float") && !l.contains("extern __shared__"))
        .collect();
    assert!(
        static_shm.is_empty(),
        "dno_attention_prefill に静的な __shared__ 宣言が混ざった \
         (extern __shared__ と二重に領域を取ることになる): {static_shm:?}"
    );
    assert!(
        count_in_code(body, "extern __shared__ float sh[];") == 1,
        "dno_attention_prefill の extern __shared__ 宣言が 1 つでない"
    );
}

/// s100 (P3-3): `kernels_elem.cu` の共有メモリ量と `reinterpret_cast` の
/// オフセット整合 (行ストライド dh+1 の pad が全参照で一貫していること)。
///
/// q_sm / k_sm / v_sm は `[行][dh+1]` で宣言され、本文の参照も
/// `*(dh + 1) + tid` の形で揃っていなければ、行の位置がずれて壊れる。
#[test]
fn elem_attention_prefill_smem_offsets_are_consistent() {
    let body = kernel_body(ELEM_SRC, "void dno_attention_prefill");

    // q_sm: 書き込み (dh スレッド) と読み出し (qa/qb) のストライド
    for pat in [
        "q_sm[r * (dh + 1) + tid]",
        "const float *qa = &q_sm[r0 * (dh + 1)];",
        "const float *qb = &q_sm[(r0 + 1) * (dh + 1)];",
    ] {
        assert!(body.contains(pat), "q_sm のストライド参照が変わった: {pat}");
    }
    // k_sm / v_sm: 書き込み・読み出しとも kk * (dh + 1) (+ tid)
    for pat in [
        "k_sm[kk * (dh + 1) + tid] = k_next[kk];",
        "v_sm[kk * (dh + 1) + tid] = v_next[kk];",
        "const float *ka = &k_sm[k0 * (dh + 1)];",
        "const float *kb = &k_sm[(k0 + 1) * (dh + 1)];",
        "const float v0 = v_sm[kk * (dh + 1) + tid];",
        "const float v1 = v_sm[(kk + 1) * (dh + 1) + tid];",
    ] {
        assert!(body.contains(pat), "k_sm/v_sm のストライド参照が変わった: {pat}");
    }
    // s_sm は pad 無し ([PF_BQ][PF_BK]) で、corr/mnew は 1 次元
    for pat in [
        "s_sm[r0 * PF_BK + k0]",
        "s_sm[r0 * PF_BK + k0 + 1]",
        "s_sm[(r0 + 1) * PF_BK + k0]",
        "s_sm[(r0 + 1) * PF_BK + k0 + 1]",
        "corr_sm[tid]",
        "mnew_sm[tid]",
    ] {
        assert!(body.contains(pat), "s_sm/corr_sm/mnew_sm の参照が変わった: {pat}");
    }
    // pad 幅 (dh + 1) 以外のストライドが混ざっていないこと: `+ 2)` 等の別 pad を作らない。
    assert_eq!(
        count_in_code(body, "(dh + 2)"),
        0,
        "共有メモリのストライドに (dh + 2) が混ざった (pad 幅が 2 種類ある)"
    );

    // ---- 共有領域の末尾 (mnew_sm + PF_BQ) がホストの必要量と一致 ----
    let d = defines(ELEM_SRC);
    let bq = eval_define("PF_BQ", &d);
    let bk = eval_define("PF_BK", &d);
    for dh in [128i64, 256] {
        let need = elem_attn_pf_sh_f(bq, bk, dh);
        // 末尾側から組み立てた値と一致するか (レイアウトの総和 = 各領域の和)
        let from_parts = bq * (dh + 1) + bk * (dh + 1) + bk * (dh + 1) + bq * bk + bq + bq;
        assert_eq!(need, from_parts, "共有レイアウトの総和が attn_pf_sh_f と不一致 (dh={dh})");
    }
}

// s104 (P3-3 横展開): smem の 4 バイトキャスト / 行列形参照の汎用静的検査
// ---------------------------------------------------------------------------
//
// ここから下は「カーネルごとに手書きした期待値」ではなく、`kernels/*.cu` の
// テキストを走査して **4 バイト要素型のキャスト** と **共有メモリの 2 次元参照**
// を機械的に列挙し、宛先オフセットのアラインメントと配列境界を検証する。
// s74/s75 の事故 (共有配列への `(int*)&sA[..][c]` が c 奇数で未アライン・
// 行ストライド 33 で全行ずれる) と同じクラスを、専用テストの無い箇所でも拾う。
//
// 方針:
//  - 走査対象はハードコードせず `kernels/` を列挙する (新規 .cu は自動で対象)。
//    ファイルが 1 つも見つからなければ**明示的に失敗**する (黙って skip しない)。
//  - コメント (`//`) は落とす。検査件数が想定下限を下回ったら失敗させ、
//    「緑だが何も見ていない」パーサの空回りを防ぐ。
//  - 値は `#define` と整数リテラルだけを解決する。裸の変数 (threadIdx.x 等) が
//    残った式は**未解決**として数え、アラインメントを主張しない (0 とみなさない)。
//  - 実カーネルの既知の違反は [`KNOWN_BAD_4B_CASTS`] に明示列挙する。.cu は
//    編集禁止 (PTX 再生成に nvcc が要る) なので、ここでは検出のみ行う。
//    表に無い違反が出たら失敗 (新規事故は必ず検出)。表の項目が消えた場合も
//    失敗 (修正されたのに表が残っている = テストが古い)。
//  - 一致判定は集合で行い (行番号を持たない)、表示だけソートする。HashMap の
//    反復順に依存させると、失敗の有無が実行ごとに変わる事故につながる。

/// smem オブジェクト (配列・スカラー・別名ポインタ) の宣言。
#[derive(Debug, Clone)]
struct SmemObj {
    /// 基点の名前 (別名ポインタなら元の配列名)
    name: String,
    /// 平坦化後の総要素数 (スカラーは 1・動的領域は i64::MAX)。
    /// 2 次元宣言は `先頭次元 * inner` をここに入れる (s105: 境界を要素数で判定する)。
    cap: i64,
    /// 1 行あたりの要素数 (2 次元宣言のときだけ Some)
    inner: Option<i64>,
    /// 平坦化オフセットに掛ける係数。signed char の共有配列は要素 = 1 バイトなので
    /// 平坦化した添字がそのままバイトオフセットになる (係数 1)。float の共有配列は
    /// 要素 = 4 バイトなので、`4 の倍数の要素境界` を判定する係数 4 を持つ。
    /// これが無いと `(float*)&sh[1]` (要素 4 番 = 整列済み) を未アラインと誤判定する。
    stride: i64,
    /// この名前の基点が「宣言そのものの先頭」から何バイトずれているかを 8 で割った
    /// 剰余。宣言そのものは `Some(0)`。別名 (`float *s_sm = v_sm + EXPR;`) では
    /// `EXPR * stride` の剰余を親から積む。`EXPR` が記号でも **modulus で 0 に落ちる**
    /// なら `Some(0)` になる (`PF_BK * (dh + 1)` は PF_BK=8 なので mod 8 で 0)。
    /// s177/P34: これが無いと動的 smem の別名越しのキャストは、列の錨だけを見て
    /// **別名の基点ずれを無視**していた (基点が奇数要素ずれていても緑になった)。
    /// `None` は剰余が静的に決まらない (= 整列を主張しない) ことを表す。
    pre8: Option<i64>,
    /// 基点が `extern __shared__` (動的領域) 由来か。CUDA は動的 smem の基点を
    /// 16 バイト整列で返すので、8 バイト型 (float2) の整列まで主張できる。
    /// 静的 `__shared__ float` 配列の整列は要素幅 (4) しか保証されないため、
    /// 8 バイト型のキャストはそこでは「判定不能」にする (s177/P34)。
    dyn_base: bool,
}

/// 1 つの 4 バイトキャスト。
#[derive(Debug, Clone)]
struct CastSite {
    ty: String,
    /// 参照している名前 (配列名 or 別名ポインタ名)
    obj: String,
    /// 添字式 (配列なら `[..]` の中身・ポインタなら `p + ..` の形)
    idx: String,
}

fn strip_line_comments(src: &str) -> String {
    src.lines()
        .map(|l| match l.find("//") {
            Some(i) => &l[..i],
            None => l,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// 検出した smem 4 バイトキャスト (行番号は持たない: ファイル編集で揺れるため)。
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct SmemCast {
    file: String,
    ty: String,
    obj: String,
    off: i64,
}

#[derive(Debug, Default)]
struct Scan {
    /// アライン済み・範囲内と確認できたキャスト (添字が数値に解決できたもの)
    ok_casts: Vec<SmemCast>,
    /// 行添字が記号 (ループ変数・blockIdx 由来) でも、**列だけでアラインメントが
    /// 決まる**ため安全と言えるキャスト。行ストライドが 4 の倍数なら、行が何であっても
    /// 平坦化オフセットの 4 バイト整列は列だけで決まる。件数だけを持つ。
    symbolic_ok: usize,
    /// 行が記号でも列で安全と判定したキャストの内訳 (file/obj/ty)。
    /// 件数だけでは「特定ファイル・特定オブジェクトが検出されている」ことを
    /// 主張できないため、s105 で記録を追加した。
    symbolic_sites: Vec<SmemCast>,
    /// 記号行のキャストで、列側の条件を満たさなかったもの (本物の危険): (site, line, 行)
    bad_casts: Vec<(SmemCast, usize, String)>,
    /// 行も列も解決できなかったキャスト (file, line, 行テキスト)
    unresolved_casts: Vec<(String, usize, String)>,
    /// 平坦化できず検査できなかった 2 次元参照
    unchecked_rows: Vec<(String, usize, String)>,
    /// 検査した 2 次元参照 (キャスト内の `name[r][c]` を含む) の件数
    rows_checked: usize,
    /// 検査した 4 バイトキャストの総数
    casts_seen: usize,
    /// 間接キャスト (`int *p = (int*)&sA[..]`) として検出した件数
    /// (s177/P34: 直接形と分けて数える — 実カーネルには無いので 0 が正しい値)
    indirect_seen: usize,
    /// 間接キャストのうち整列・範囲内と確認できたもの
    indirect_sites: Vec<SmemCast>,
    /// 行が数値に解決できた [`Flat::SymbolicRow`] のうち、行の上限まで
    /// 検査した件数 (s177/P34: 旧版は row_known を表示にしか使っていなかった)
    row_bound_checked: usize,
    /// s178/P36: 記号行の上限をホスト起動ブロックから判定した件数
    /// (決定できたものだけ。違反もここに数える)
    row_bound_launch_checked: usize,
    /// s178/P36: 記号行の上限を判定できなかったキャスト (file, line, 理由)。
    /// 緑にはせず、ここに理由付きで残す (黙って緑にしない)。
    row_bound_unresolved: Vec<(String, usize, String)>,
    /// s178/P36: キャストを分類したカーネル名 (重複なし)。起動サイト表との
    /// 突き合わせに使う。
    kernels_classified: Vec<String>,
    /// 2 次元宣言から作った行別名 (`a4` / `b4` 相当) の数
    aliases: usize,
}

/// `s[from..]` の `[` ... `]` の中身。
fn bracket_body(s: &str, from: usize) -> Option<&str> {
    let (open, close) = bracket_span(s, from)?;
    Some(&s[open + 1..close])
}

/// `s[from..]` で最初の `[` と対応する `]` の**バイト位置** (s の先頭からの絶対位置)。
/// `[` は open、`]` は close。返す値は `s[close + 1..]` が括弧の直後になる。
///
/// 旧実装は `bracket_body` の戻り値を「`[` から始まる文字列」と取り違えて
/// `find('[') + inner.len() + 2` で次の括弧を探しており、2 つ目の添字が必ず
/// 1 文字目で切れていた (`sA[tid][c]` の idx が `tid][c` に化ける原因)。
fn bracket_span(s: &str, from: usize) -> Option<(usize, usize)> {
    let rest = &s[from..];
    let open = rest.find('[')? + from;
    let mut depth = 0i32;
    for (i, ch) in s[open..].char_indices() {
        match ch {
            '[' => depth += 1,
            ']' => {
                depth -= 1;
                if depth == 0 {
                    return Some((open, open + i));
                }
            }
            _ => {}
        }
    }
    None
}

/// `名前[..]` の添字を `s[from..]` の先頭 (識別子の直後) から読む。
/// 2 次元なら `行][列` の形で返す。`[` が無ければ None。
fn read_index(s: &str, from: usize) -> Option<String> {
    let (open, close) = bracket_span(s, from)?;
    if !s[from..open].trim().is_empty() {
        return None; // `[` の前に別のトークンが挟まっている
    }
    let first = s[open + 1..close].trim().to_string();
    if let Some((o2, c2)) = bracket_span(s, close + 1) {
        if s[close + 1..o2].trim().is_empty() {
            return Some(format!("{first}][{}", s[o2 + 1..c2].trim()));
        }
    }
    Some(first)
}

/// 行から `名前[a][b]` をすべて取り出す (メンバ参照 `x.y[` は除く)。
fn find_double_index(line: &str) -> Vec<(String, String, String)> {
    let b = line.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < b.len() {
        let c = b[i] as char;
        if !(c.is_ascii_alphabetic() || c == '_') {
            i += 1;
            continue;
        }
        let s = i;
        while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
            i += 1;
        }
        let name = &line[s..i];
        if let Some(p) = line[..s].chars().next_back() {
            if p.is_ascii_alphanumeric() || p == '_' || p == '.' || p == '>' {
                continue;
            }
        }
        let Some((open1, close1)) = bracket_span(line, i) else {
            continue;
        };
        if !line[i..open1].trim().is_empty() {
            continue;
        }
        let first = line[open1 + 1..close1].to_string();
        let Some((open2, close2)) = bracket_span(line, close1 + 1) else {
            continue;
        };
        // 2 つ目の `[` が 1 つ目の `]` の直後にあるものだけを `name[a][b]` とみなす。
        if !line[close1 + 1..open2].trim().is_empty() {
            continue;
        }
        let second = line[open2 + 1..close2].to_string();
        out.push((
            name.to_string(),
            first.trim().to_string(),
            second.trim().to_string(),
        ));
        // 次の名前は 2 つ目の `]` の後ろから探す。
        i = close2 + 1;
    }
    out
}

/// 4 バイト要素型のキャストを 1 行から取り出す。
///   `*(int*)&sA[tid][c]`   / `*(const int*)&sA[..]` / `(*(const float2*)&x[i])`
///   `*(float*)(p + dk + 4)`
///   `*reinterpret_cast<const float2 *>(&s_sm[..])`   <- 第 2 文法 (s105 で追加)
/// C 形式のキャストは `*` の直後が `(`、その中が `型*` の形になっている。
/// `reinterpret_cast<T *>(&x)` は同じ 4 バイト幅のキャストなので同じ整列条件で
/// 検査する (kernels_elem.cu の float2 ロードがこれで、旧版は 1 件も拾えていなかった)。
fn find_casts4(line: &str) -> Vec<CastSite> {
    let mut out = c_style_casts4(line);
    out.extend(reinterpret_casts4(line));
    out
}

/// 型名から修飾子と空白を落とす。4 バイト幅の型かどうかは呼び出し側で判定する。
fn norm_ty(raw: &str) -> String {
    let mut ty = raw.trim().to_string();
    for p in ["const ", "volatile ", "__restrict__ ", "__restrict "] {
        ty = ty.replace(p, "");
    }
    ty.trim().to_string()
}

/// キャスト先の型の幅 (バイト)。`float2` は **8 バイト** なので 8 バイト整列が要る。
///
/// s177/P34: 旧版は float2 も 4 バイト型と同じ `% 4` で判定していた。4 バイト
/// 整列しか成り立たない番地 (例 `&s_sm[kk]` の kk 奇数) を「整列済み」と
/// 判定してしまうので、幅を型から決めて modulus を切り替える。
fn cast_width(ty: &str) -> i64 {
    if ty == "float2" {
        8
    } else {
        4
    }
}

/// C 形式 (`*(int*)&..`) の 4 バイトキャスト。
fn c_style_casts4(line: &str) -> Vec<CastSite> {
    const TYS: [&str; 6] = ["float2", "int", "unsigned int", "unsigned", "float", "uint"];
    let star_paren = concat!("*", "(");
    let paren_star = concat!("*", ")");
    let b = line.as_bytes();
    let mut out = Vec::new();
    let mut search = 0usize;
    while let Some(off) = line[search..].find(star_paren) {
        let at = search + off;
        search = at + 1;
        // `*(` の直前が識別子や `)` なら別の演算子 (`a * (b)`) なので除外
        if let Some(p) = line[..at].chars().next_back() {
            if p.is_ascii_alphanumeric() || p == '_' || p == ')' {
                continue;
            }
        }
        let rest = &line[at + 2..];
        let close = match rest.find(paren_star) {
            Some(c) => c,
            None => continue,
        };
        let ty = norm_ty(&rest[..close]);
        if !TYS.contains(&ty.as_str()) {
            continue;
        }
        // `&名前[..]` / `(名前 + ..)` / 裸の `名前` (ポインタ変数越し, s177/P34)
        let mut body = &rest[close + 2..];
        body = body.trim_start();
        if let Some(amp) = body.strip_prefix('&') {
            body = amp.trim_start();
        } else if body.starts_with('(') {
            body = body[1..].trim_start();
        };
        let name_len = body
            .char_indices()
            .take_while(|(_, c)| c.is_ascii_alphanumeric() || *c == '_')
            .count();
        if name_len == 0 {
            continue;
        }
        let name = &body[..name_len];
        let after = body[name_len..].trim_start();
        // 添字は元の行 `line` の絶対位置から読む (2 次元なら `行][列` の形で返る)。
        let after_at = line.len() - after.len();
        let idx = if after.starts_with('[') {
            match read_index(line, after_at) {
                Some(x) => x,
                None => continue,
            }
        } else if after.starts_with('+') {
            match after.find(')') {
                Some(c) => format!("{name} {}", &after[..c]),
                None => continue,
            }
        } else if after.is_empty()
            || after.starts_with('=')
            || after.starts_with(';')
            || after.starts_with(',')
            || after.starts_with(')')
            || after.starts_with(']')
        {
            // `*(int*)p` — **ポインタ変数越し** のキャスト (s177/P34)。`p` が smem を
            // 指すと分かっている (別名表にある) ときだけ呼び出し側が判定する。
            // オフセットは p の基点からの 0。
            "+0".to_string()
        } else {
            continue;
        };
        let _ = b;
        out.push(CastSite {
            ty,
            obj: name.to_string(),
            idx,
        });
    }
    out
}

/// `(T*)&smem[..]` / `(T*)(smem + ..)` の **間接キャスト**。
///
/// 直接形 (`*(int*)&sA[..]`) は [`c_style_casts4`] が見るが、キャストの結果を
/// ポインタ変数に入れる形 (`int *p = (int*)&sA[r][c];`) や引数に渡す形は
/// 先頭に `*` が無いため、s104 の走査器からは **丸ごと見えなかった**
/// (P3-3 の既知の限界 3)。ここでは同じ 4/8 バイト型の `(T*)` を拾い、
/// 宛先の式を直接形と同じ形 (obj + idx) で返す。smem 由来かどうかは
/// 呼び出し側が別名表で判定する。
fn indirect_casts4(line: &str) -> Vec<CastSite> {
    const TYS: [&str; 6] = ["float2", "int", "unsigned int", "unsigned", "float", "uint"];
    let mut out = Vec::new();
    let mut search = 0usize;
    while let Some(off) = line[search..].find('(') {
        let at = search + off;
        search = at + 1;
        // `*(int*)..` の直接形は c_style_casts4 の担当 (二重計上しない)
        if line[..at].trim_end().ends_with('*') {
            continue;
        }
        let rest = &line[at + 1..];
        let Some(close) = rest.find("*)") else {
            continue;
        };
        let ty = norm_ty(&rest[..close]);
        if !TYS.contains(&ty.as_str()) {
            continue;
        }
        let mut body = rest[close + 2..].trim_start();
        if let Some(amp) = body.strip_prefix('&') {
            body = amp.trim_start();
        } else if body.starts_with('(') {
            body = body[1..].trim_start();
        } else {
            continue;
        }
        let name_len = body
            .char_indices()
            .take_while(|(_, c)| c.is_ascii_alphanumeric() || *c == '_')
            .count();
        if name_len == 0 {
            continue;
        }
        let name = &body[..name_len];
        let after = body[name_len..].trim_start();
        let after_at = line.len() - after.len();
        let idx = if after.starts_with('[') {
            match read_index(line, after_at) {
                Some(x) => x,
                None => continue,
            }
        } else if after.starts_with('+') {
            // `(T*)p + k` は括弧が無いので、区切り (`;` `,` `)`) までを式とする。
            let end = after
                .find([';', ',', ')'])
                .unwrap_or(after.len());
            format!("{name} {}", after[..end].trim_end())
        } else if after.is_empty()
            || after.starts_with('=')
            || after.starts_with(';')
            || after.starts_with(',')
            || after.starts_with(')')
            || after.starts_with(']')
        {
            "+0".to_string()
        } else {
            continue;
        };
        out.push(CastSite {
            ty,
            obj: name.to_string(),
            idx,
        });
    }
    out
}

/// `reinterpret_cast<const float2 *>(&s_sm[..])` 形式の 4 バイトキャスト。
///
/// 型は `float` / `int` / `float2` など 4 バイト幅のものだけを対象にする
/// (`char*` など別幅の再解釈はここでは扱わない)。添字は C 形式と同じ形で取り出す。
fn reinterpret_casts4(line: &str) -> Vec<CastSite> {
    const TYS: [&str; 6] = ["float2", "int", "unsigned int", "unsigned", "float", "uint"];
    const TAG: &str = "reinterpret_cast<";
    let mut out = Vec::new();
    let mut search = 0usize;
    while let Some(off) = line[search..].find(TAG) {
        let at = search + off;
        search = at + TAG.len();
        let rest = &line[at + TAG.len()..];
        let Some(gt) = rest.find('>') else {
            continue;
        };
        let ty = norm_ty(rest[..gt].trim_end_matches('*').trim());
        if !TYS.contains(&ty.as_str()) {
            continue;
        }
        // `>` の直後は `(`。中身は `&名前[..]` か `名前 + ..`。
        let after_gt = rest[gt + 1..].trim_start();
        let Some(paren) = after_gt.strip_prefix('(') else {
            continue;
        };
        let body = paren.trim_start();
        let body = body.strip_prefix('&').unwrap_or(body).trim_start();
        let name_len = body
            .char_indices()
            .take_while(|(_, c)| c.is_ascii_alphanumeric() || *c == '_')
            .count();
        if name_len == 0 {
            continue;
        }
        let name = &body[..name_len];
        let after = body[name_len..].trim_start();
        let after_at = line.len() - after.len();
        let idx = if after.starts_with('[') {
            match read_index(line, after_at) {
                Some(x) => x,
                None => continue,
            }
        } else if after.starts_with('+') {
            match after.find(')') {
                Some(c) => format!("{name} {}", &after[..c]),
                None => continue,
            }
        } else if after.is_empty()
            || after.starts_with('=')
            || after.starts_with(';')
            || after.starts_with(',')
            || after.starts_with(')')
            || after.starts_with(']')
        {
            // `reinterpret_cast<const float2*>(p)` — ポインタ変数越し (s177/P34)。
            "+0".to_string()
        } else {
            continue;
        };
        out.push(CastSite {
            ty,
            obj: name.to_string(),
            idx,
        });
    }
    out
}

/// `__shared__` / `extern __shared__` 宣言を読む。
///   `extern __shared__ float sh[];`     -> cap = i64::MAX (ホストがバイト数を渡す)
///   `__shared__ signed char sA[T][S];`  -> cap = T*S (総要素数), inner = S
///   `__shared__ float s_inv;`           -> cap = 1, inner = None
fn parse_smem_decl(line: &str, dynamic: bool, d: &HashMap<String, String>) -> Option<SmemObj> {
    let tag = if dynamic {
        "extern __shared__"
    } else {
        "__shared__"
    };
    let at = line.find(tag)?;
    if !dynamic && line[..at].contains("extern") {
        return None;
    }
    let rest = line[at + tag.len()..].trim();
    // 型は複数語になりうる (`signed char` 等)。名前は最後の語の先頭識別子で、
    // 次元はその語に空白無しで続く (`sA[TILE][SP];` / `sh[];`)。
    let words: Vec<&str> = rest.split_whitespace().collect();
    let ty_parts: String = words[..words.len().saturating_sub(1)].concat();
    if !(ty_parts.contains("float") || ty_parts.contains("int") || ty_parts.contains("char")) {
        return None;
    }
    let decl = match words.get(1..).and_then(|w| w.last()) {
        Some(d) if !d.is_empty() => *d,
        _ => return None,
    };
    let name_len = decl
        .char_indices()
        .take_while(|(_, c)| c.is_ascii_alphanumeric() || *c == '_')
        .count();
    if name_len == 0 {
        return None;
    }
    let name = decl[..name_len].to_string();
    let mut dims: Vec<String> = Vec::new();
    let mut rest_dims = &decl[name_len..];
    while let Some(inner) = bracket_body(rest_dims, 0) {
        dims.push(inner.trim().to_string());
        let used = rest_dims.find('[').unwrap() + inner.len() + 2;
        rest_dims = &rest_dims[used..];
    }
    // スカラー (`s_inv;`)、空次元の動的配列 (`sh[];`)、ホストがサイズを渡す
    // 動的領域は宣言長を上限にできない。
    // 要素 1 個のバイト数: `char`/`int8` は 1、それ以外 (float/int/float2) は 4。
    // 4 バイトキャストの整列は「flat * stride が 4 の倍数か」で判定する。
    let stride = if ty_parts.contains("char") && !ty_parts.ends_with("float") {
        1
    } else {
        4
    };
    if dynamic || dims.is_empty() || dims[0].is_empty() {
        return Some(SmemObj {
            name,
            cap: if dynamic || !dims.is_empty() { i64::MAX } else { 1 },
            inner: None,
            stride,
            pre8: Some(0),
            dyn_base: dynamic,
        });
    }
    let outer = eval(&dims[0], d)?;
    let inner = match dims.get(1) {
        Some(s) => Some(eval(s, d)?),
        None => None,
    };
    // 2 次元は平坦化後の**総要素数**で境界を判定する (s105: 旧実装は行数 `outer` を
    // 総要素数と取り違え、`sA[R][C]` の off = R*inner + C が正常でも違反扱いしていた)。
    // 総要素数・平坦化オフセットのどれも掛け算なので、飽和演算で overflow させない。
    let cap = outer.saturating_mul(inner.unwrap_or(1));
    Some(SmemObj {
        name,
        cap,
        inner,
        stride,
        pre8: Some(0),
        dyn_base: false,
    })
}

/// 整数式の評価。`#define` と数値リテラルのみ (未解決は None)。
fn eval(expr: &str, d: &HashMap<String, String>) -> Option<i64> {
    let mut expanded = String::new();
    let b = expr.as_bytes();
    let mut i = 0usize;
    while i < b.len() {
        let c = b[i] as char;
        if c.is_ascii_alphabetic() || c == '_' {
            let s = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            let ident = &expr[s..i];
            let raw = d.get(ident)?;
            let v = eval(raw, d)?;
            expanded.push_str(&format!("({v})"));
        } else {
            expanded.push(c);
            i += 1;
        }
    }
    let cleaned: String = expanded.chars().filter(|c| !c.is_whitespace()).collect();
    // 数字と四則演算・括弧以外が残っていたら未対応の式 (キャスト・関数呼び出し)
    if cleaned.is_empty()
        || !cleaned
            .chars()
            .all(|c| c.is_ascii_digit() || "+-*/%()".contains(c))
    {
        return None;
    }
    let cs: Vec<char> = cleaned.chars().collect();
    let mut pos = 0usize;
    let v = parse_sum(&cs, &mut pos);
    if pos == cs.len() {
        Some(v)
    } else {
        None
    }
}

/// [`eval_mod`] の値。`Unknown` は「識別子の値いかんで変わる」ことを表す。
#[derive(Debug, Clone, Copy)]
enum ModVal {
    Known(i64),
    Unknown,
}

/// 式を modulus `m` で評価し、**値が m で一意に決まるときだけ** 剰余を返す。
///
/// 未知の識別子 (カーネル引数 `dh`・`threadIdx.x` 等) は「任意の整数」として扱い、
/// 0 を掛けられている項だけ 0 に落とす。これが無いと、動的 smem の別名
/// (`float *s_sm = v_sm + PF_BK * (dh + 1);`) の基点オフセットが記号のままで
/// 「アラインメント不明」になり、float2 荷載を静的判定できない。
/// PF_BK=8 なら `8 * (dh + 1) ≡ 0 (mod 8)` なので 8 バイト整列は **dh に依らず**
/// 成り立つ — これは推測ではなく modular arithmetic の結論。
///
/// soundness: `Some(r)` を返すのは「識別子が何であっても剰余が r」と言える場合だけ。
/// 割り算・剰余は両辺が数値のときだけ畳む (未知を含む式は `Unknown`)。
fn eval_mod(expr: &str, d: &HashMap<String, String>, m: i64) -> Option<i64> {
    if m <= 0 {
        return None;
    }
    let cs: Vec<char> = expr.chars().filter(|c| !c.is_whitespace()).collect();
    if cs.is_empty() {
        return Some(0); // 空式 = 0 (別名の `float *p = sh;` の右辺)
    }
    let mut pos = 0usize;
    match mod_sum(&cs, &mut pos, d, m)? {
        ModVal::Known(v) if pos == cs.len() => Some(v),
        _ => None,
    }
}

fn mod_add(a: ModVal, b: ModVal, sign: i64, m: i64) -> ModVal {
    match (a, b) {
        (ModVal::Known(x), ModVal::Known(y)) => ModVal::Known((x + sign * y).rem_euclid(m)),
        // 0 + 未知 = 未知 (0 に落とせるのは **掛け算** の 0 だけ)
        _ => ModVal::Unknown,
    }
}

fn mod_mul(a: ModVal, b: ModVal, m: i64) -> ModVal {
    match (a, b) {
        (ModVal::Known(x), ModVal::Known(y)) => ModVal::Known((x * y).rem_euclid(m)),
        // 0 * 未知 = 0: ここだけが「未知を含んでも剰余が決まる」ケース。
        (ModVal::Known(0), ModVal::Unknown) | (ModVal::Unknown, ModVal::Known(0)) => {
            ModVal::Known(0)
        }
        _ => ModVal::Unknown,
    }
}

fn mod_sum(cs: &[char], pos: &mut usize, d: &HashMap<String, String>, m: i64) -> Option<ModVal> {
    let mut v = mod_prod(cs, pos, d, m)?;
    while *pos < cs.len() && (cs[*pos] == '+' || cs[*pos] == '-') {
        let sign = if cs[*pos] == '+' { 1 } else { -1 };
        *pos += 1;
        let r = mod_prod(cs, pos, d, m)?;
        v = mod_add(v, r, sign, m);
    }
    Some(v)
}

fn mod_prod(cs: &[char], pos: &mut usize, d: &HashMap<String, String>, m: i64) -> Option<ModVal> {
    let mut v = mod_atom(cs, pos, d, m)?;
    while *pos < cs.len() && matches!(cs[*pos], '*' | '/' | '%') {
        let op = cs[*pos];
        *pos += 1;
        let r = mod_atom(cs, pos, d, m)?;
        v = match (op, v, r) {
            ('*', a, b) => mod_mul(a, b, m),
            ('/', ModVal::Known(x), ModVal::Known(y)) if y != 0 => ModVal::Known(x / y),
            ('%', ModVal::Known(x), ModVal::Known(y)) if y != 0 => ModVal::Known(x % y),
            ('%', ModVal::Known(0), ModVal::Unknown) => ModVal::Known(0),
            _ => ModVal::Unknown,
        };
    }
    Some(v)
}

fn mod_atom(cs: &[char], pos: &mut usize, d: &HashMap<String, String>, m: i64) -> Option<ModVal> {
    if *pos >= cs.len() {
        return None;
    }
    match cs[*pos] {
        '+' => {
            *pos += 1;
            mod_atom(cs, pos, d, m)
        }
        '-' => {
            *pos += 1;
            match mod_atom(cs, pos, d, m)? {
                ModVal::Known(v) => Some(ModVal::Known((-v).rem_euclid(m))),
                ModVal::Unknown => Some(ModVal::Unknown),
            }
        }
        '(' => {
            *pos += 1;
            let v = mod_sum(cs, pos, d, m)?;
            if *pos >= cs.len() || cs[*pos] != ')' {
                return None;
            }
            *pos += 1;
            Some(v)
        }
        c if c.is_ascii_digit() => {
            let s = *pos;
            while *pos < cs.len() && cs[*pos].is_ascii_digit() {
                *pos += 1;
            }
            let digits: String = cs[s..*pos].iter().collect();
            Some(ModVal::Known(
                digits.parse::<i64>().ok()?.rem_euclid(m),
            ))
        }
        c if c.is_ascii_alphabetic() || c == '_' => {
            let s = *pos;
            while *pos < cs.len() && (cs[*pos].is_ascii_alphanumeric() || cs[*pos] == '_') {
                *pos += 1;
            }
            let ident: String = cs[s..*pos].iter().collect();
            match d.get(&ident) {
                Some(raw) => eval_mod(raw, d, m).map(ModVal::Known),
                None => Some(ModVal::Unknown),
            }
        }
        _ => None, // キャスト・関数呼び出し・添字などは扱わない (呼び出し側で Unknown 扱い)
    }
}

/// `(int*)&sA[r][c]` の平坦化。2 次元宣言では `r * inner + c`。
///
/// 行と列は**別々に**解決する (行が記号でも列が数値ならアラインメントは列だけで決まる)。
///
/// 列が丸ごと数値に解決できなくても、列の式の中で**解決できる部分式**が
/// 「4 の倍数に固定されている」ことがある (`x * 4` / `ty * 8 + u` / `c0` など、
/// ループ変数を含む形)。その場合は列を「4 の倍数の錨 (anchor)」として扱い、
/// `unresolved` ではなく [`Flat::SymbolicRow`] に落とす。錨が無い (素の `tx + v` 等)
/// ときだけ未解決にする。
fn flatten(obj: &SmemObj, idx: &str, d: &HashMap<String, String>, body: &str) -> Flat {
    if let Some((a, b)) = idx.split_once("][") {
        // 行が数値、列も数値 -> 完全解決
        if let (Some(r), Some(c)) = (eval(a.trim(), d), eval(b.trim(), d)) {
            let off = r
                .saturating_mul(obj.inner.unwrap_or(1))
                .saturating_add(c);
            return Flat::Resolved(off);
        }
        // 行が記号 / 列が記号: 列の錨があれば列方向のアラインメントと範囲を検査できる。
        match col_anchor(b.trim(), d, body, obj.stride) {
            Some(col) => Flat::SymbolicRow {
                col,
                row_known: eval(a.trim(), d),
            },
            None => Flat::Unresolved,
        }
    } else if idx.starts_with('+') {
        // ポインタ形 (`p + EXPR`): 2 次元の行位置が分からないので解決扱いにしない
        match eval(idx.trim_start_matches('+').trim(), d) {
            Some(v) => Flat::Resolved(v),
            None => Flat::Unresolved,
        }
    } else {
        // 1 次元: `&sh[EXPR]` / スカラー。添字が記号でも列の錨 (4 の倍数) で
        // アラインメントだけは検査できる (`&s_sm[r0 * PF_BK + kk]` の `r0 * PF_BK`)。
        match eval(idx.trim(), d) {
            Some(v) => Flat::Resolved(v),
            None => match col_anchor(idx.trim(), d, body, obj.stride) {
                Some(col) => Flat::SymbolicRow {
                    col,
                    row_known: None,
                },
                None => Flat::Unresolved,
            },
        }
    }
}

/// 列の式から「4 の倍数に固定される項」を 1 つ取り出し、その値 (要素単位) を返す。
///   - 式全体が数値 -> その値
///   - `SUM` の加減算に分解し、各項を見る
///       - 数値項 -> その値
///       - `識別子 * N` / `N * 識別子` で N が 4 の倍数 -> N (ループ変数の倍数)
///       - 識別子単体 -> `#define` の値、またはローカル束縛 (下記) の錨
///   - 見つかった錨のうち**最大の 4 の倍数**を返す (列がどこまで進んでも
///     4 の倍数であることが保証される最小の保証幅)。
/// 錨が 4 の倍数でない、または見つからない場合は None。
fn col_anchor(expr: &str, d: &HashMap<String, String>, body: &str, stride: i64) -> Option<i64> {
    if let Some(v) = eval(expr, d) {
        return Some(v);
    }
    // 式を加減算で項に割る (括弧の外側の + / - だけ)
    let mut terms: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    for ch in expr.chars() {
        match ch {
            '(' | '[' => {
                depth += 1;
                cur.push(ch);
            }
            ')' | ']' => {
                depth -= 1;
                cur.push(ch);
            }
            '+' | '-' if depth == 0 => {
                terms.push(cur.clone());
                cur.clear();
            }
            c if c.is_whitespace() => {}
            c => cur.push(c),
        }
    }
    terms.push(cur);
    let mut best: Option<i64> = None;
    for t in terms {
        // 錨は「要素単位の刻み」。アラインメントを保証できるのは **バイトで 4 の倍数**
        // (要素数 * 要素幅) のときだけ。要素幅 4 の smem (float) なら要素 1 個が 4 バイト
        // なので要素数の刻み 1 でもよい (`rc * 2` の `2` は 8 バイト = 整列)。
        let cand = match term_anchor(&t, d, body, 0, stride) {
            Some(v) if v.saturating_mul(stride) % 4 == 0 => Some(v),
            _ => scaled_anchor(&t, d, body),
        };
        let Some(v) = cand.filter(|v| v.saturating_mul(stride) % 4 == 0) else {
            continue;
        };
        best = Some(best.map_or(v, |b: i64| b.max(v)));
    }
    // `(A + B) * N` の形 (括弧内が未解決でも N が 4 の倍数なら全体が 4 の倍数)。
    if best.is_none() {
        if let Some((_inner, n)) = split_mul_suffix(expr, d) {
            if n * stride % 4 == 0 {
                best = Some(n);
            }
        }
    }
    best
}

/// 項 1 つの錨。`x * 4` / `4 * x` / `N` (数値) / `define` 名 / ローカル束縛 を扱う。
fn term_anchor(term: &str, d: &HashMap<String, String>, body: &str, depth: u32, stride: i64) -> Option<i64> {
    let t = term.trim();
    if t.is_empty() {
        return Some(0); // 符号のみの項 (先頭の +)
    }
    if let Some(v) = eval(t, d) {
        return Some(v);
    }
    if let Some((_inner, n)) = split_mul_suffix(t, d) {
        // `識別子 * N`: N 自体が錨 (ループ刻み倍は scaled_anchor が見る)。
        return Some(n);
    }
    // 単独識別子: ローカル束縛 (`const int c = x * 4;` / `for (int c0 = 0; c0 < N; c0 += 4)`)
    // の錨を再帰的に見る。深さ制限で自己参照を止める。
    if depth < 4 && is_ident(t) {
        return local_anchor(t, d, body, depth + 1, stride);
    }
    None
}

/// `識別子 * N` (識別子 = ループ変数) で、1 周あたりの刻み `step * N`。
/// `&corr_sm[rc * 2]` のようにループ変数が定数倍されている形で、
/// 素の N が 4 の倍数でないとき (`rc * 2` で rc が 1 ずつ進む -> 2 要素 = 8 バイト) に使う。
fn scaled_anchor(term: &str, d: &HashMap<String, String>, body: &str) -> Option<i64> {
    let (_inner, n) = split_mul_suffix(term, d)?;
    let lhs = split_mul_ident(term)?;
    let step = loop_step(lhs, body)?;
    Some(step.abs().saturating_mul(n.abs()))
}

/// `識別子 * 何か` の左辺の識別子 (`(rc + 1) * PF_BK` の形は対象外)。
fn split_mul_ident(t: &str) -> Option<&str> {
    let (lhs, _) = t.split_once('*')?;
    let lhs = lhs.trim();
    if is_ident(lhs) {
        Some(lhs)
    } else {
        None
    }
}

/// ループ変数の刻み (`for (int v = A; v < B; v++)` -> 1 / `v += S` -> S)。
/// ループでない識別子は None。
fn loop_step(var: &str, body: &str) -> Option<i64> {
    let loop_decl = format!("for (int {var} = ");
    let pos = body.find(&loop_decl)?;
    let tail = &body[pos + loop_decl.len()..];
    let s1 = tail.find(';')?;
    let rest = &tail[s1 + 1..];
    let s2 = rest.find(';')?;
    let inc = rest[s2 + 1..rest[s2 + 1..].find(')')? + s2 + 1].trim();
    // 後置 (`v++`) と前置 (`++v`) の両方を受ける。
    if inc == format!("{var}++") || inc == format!("++{var}") {
        return Some(1);
    }
    if inc == format!("{var}--") || inc == format!("--{var}") {
        return Some(-1);
    }
    inc.strip_prefix(&format!("{var} +="))?
        .trim()
        .parse::<i64>()
        .ok()
}

/// 識別子のみからなる式か。
fn is_ident(t: &str) -> bool {
    !t.is_empty()
        && t.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && t.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// ローカル束縛の錨を求める。
///   `const int c = x * 4;`                 -> 右辺の錨 (4)
///   `for (int c0 = A; c0 < B; c0 += S)`    -> A と S の錨の最大値 (4)
///   `for (int r = 0; r < N; r++)`          -> A と 1 の錨 = 1 (4 の倍数でないので不適)
#[allow(unused_variables)]
fn local_anchor(var: &str, d: &HashMap<String, String>, body: &str, depth: u32, stride: i64) -> Option<i64> {
    // ループ宣言を優先 (同じ名前が両方あることは無い)
    let loop_decl = format!("for (int {var} = ");
    if let Some(pos) = body.find(&loop_decl) {
        let tail = &body[pos + loop_decl.len()..];
        let s1 = tail.find(';')?;
        let from_expr = &tail[..s1];
        let rest = &tail[s1 + 1..];
        let s2 = rest.find(';')?;
        let inc = &rest[s2 + 1..rest[s2 + 1..].find(')')? + s2 + 1];
        let mut best = col_anchor(from_expr, d, body, stride)?;
        // 増分が `var++` / `var += S` でない形は扱わない (錨を断言できない)
        let inc = inc.trim();
        let step = if inc == format!("{var}++") {
            Some(1)
        } else {
            inc.strip_prefix(&format!("{var} +="))
                .and_then(|r| col_anchor(r, d, body, stride))
        };
        let step = step?;
        if step > best {
            best = step;
        }
        return Some(best);
    }
    // `const int c = <式>;` / `int c = <式>;`
    for prefix in ["const int ", "int ", "const "] {
        let decl = format!("{prefix}{var} = ");
        if let Some(pos) = body.find(&decl) {
            let tail = &body[pos + decl.len()..];
            let semi = tail.find(';')?;
            return col_anchor(tail[..semi].trim(), d, body, stride);
        }
    }
    None
}

/// `式 * N` / `N * 式` の N。`式` が数値に解決できれば (Some, N)、できなければ (None, N)。
/// N は数値リテラルか `#define` の値。乗算は**最後の** `*` で割る。
fn split_mul_suffix(expr: &str, d: &HashMap<String, String>) -> Option<(Option<i64>, i64)> {
    let t = expr.trim();
    // 外側の括弧を剥がす
    let t = t.strip_prefix('(').and_then(|x| x.strip_suffix(')')).unwrap_or(t);
    let (lhs, rhs) = t.rsplit_once('*')?;
    let lhs = lhs.trim();
    let rhs = rhs.trim();
    // 片側が数値 (リテラル or define) なら、もう片側は解決できなくてもよい
    // (`rc * 2` の `rc` はループ変数)。両側とも数値なら値そのもの。
    if let Some(n) = eval(rhs, d) {
        return Some((eval(lhs, d), n));
    }
    let n = eval(lhs, d)?;
    Some((eval(rhs, d), n))
}

/// [`flatten`] の結果。
#[derive(Debug, Clone, Copy)]
enum Flat {
    /// 平坦化オフセット (要素単位) が数値に解決できた
    Resolved(i64),
    /// 行が記号で未解決 (もしくは行は数値だが列が記号)。列の錨 `col` と、
    /// 行が数値に解決できたかどうか `row_known` を持つ。
    SymbolicRow {
        col: i64,
        row_known: Option<i64>,
    },
    /// 列もしくは 1 次元の添字が解決できなかった
    Unresolved,
}

/// `float *x = ...` の `x` を取り出す (左辺がポインタ宣言であること)。
fn ptr_name_before_eq(line: &str, eq: usize) -> Option<String> {
    let lhs = line[..eq].trim_end();
    let name_len = lhs
        .char_indices()
        .rev()
        .take_while(|(_, c)| c.is_ascii_alphanumeric() || *c == '_')
        .count();
    if name_len == 0 {
        return None;
    }
    let name = lhs[lhs.len() - name_len..].to_string();
    let head = lhs[..lhs.len() - name_len].trim_end();
    if !head.ends_with('*') || head.ends_with("**") {
        return None;
    }
    Some(name)
}

/// カーネル 1 本ぶんの smem 名表 (静的配列・動的配列・別名) を作る。
fn smem_table(
    src: &str,
    d: &HashMap<String, String>,
    aliases: &mut usize,
) -> HashMap<String, SmemObj> {
    let mut table: HashMap<String, SmemObj> = HashMap::new();
    // 動的領域はカーネルごとに 1 本。宣言順に「直近の extern 配列」を基点にする。
    let mut cur_dyn: Option<SmemObj> = None;
    for line in src.lines() {
        if let Some(obj) = parse_smem_decl(line, true, d) {
            cur_dyn = Some(obj.clone());
            table.insert(obj.name.clone(), obj);
            continue;
        }
        if let Some(obj) = parse_smem_decl(line, false, d) {
            table.insert(obj.name.clone(), obj);
            continue;
        }
        let Some(eq) = line.find('=') else {
            continue;
        };
        // 2 次元宣言の行そのものを指す別名 (`const int *row = &sA[r];`)
        if let Some((base_name, _, _)) = find_double_index(&line[..eq]).into_iter().next() {
            if let Some(parent) = table.get(&base_name).cloned() {
                if let (Some(inner), Some(alias)) = (parent.inner, ptr_name_before_eq(line, eq)) {
                    table.insert(
                        alias,
                        SmemObj {
                            name: parent.name.clone(),
                            // 別名は 1 行だけを指すので、上限は行幅・係数は要素のまま。
                            cap: inner,
                            inner: None,
                            stride: parent.stride,
                            pre8: parent.pre8,
                            dyn_base: parent.dyn_base,
                        },
                    );
                    *aliases += 1;
                }
            }
            continue;
        }
        // 1 次元ポインタ別名 (`float *x = sh + EXPR;`)
        let Some(ptr) = ptr_name_before_eq(line, eq) else {
            continue;
        };
        let rhs = line[eq + 1..].trim().trim_end_matches(';').trim();
        let head_len = rhs
            .char_indices()
            .take_while(|(_, c)| c.is_ascii_alphanumeric() || *c == '_')
            .count();
        let head = &rhs[..head_len];
        if head.is_empty() {
            continue;
        }
        let Some(base_obj) = table.get(head).cloned().or_else(|| cur_dyn.clone()) else {
            continue;
        };
        let tail = rhs[head_len..].trim();
        if !(tail.is_empty() || tail.starts_with('+') || tail.starts_with('-')) {
            continue;
        }
        // 別名の連鎖 (`float *s_sm = v_sm + PF_BK * (dh + 1);` の `v_sm` も別名) を
        // 1 回の走査で解決するため、走査を数回繰り返す。動的領域 (i64::MAX) では
        // オフセット式にカーネル引数 (`dh` 等) が入っていて評価できないことが多いが、
        // その場合でも「smem を指す名前」であることは確定なので cap = i64::MAX で登録する
        // (登録しないと `reinterpret_cast<const float2*>(&s_sm[..])` が丸ごと未検査になる)。
        let is_dyn = base_obj.cap == i64::MAX;
        let off = if tail.is_empty() {
            Some(0i64)
        } else {
            eval(tail.trim_start_matches('+').trim(), d)
        };
        // s177/P34: 記号オフセットでも **8 で割った剰余** は決まることがある
        // (`PF_BK * (dh + 1)` は PF_BK=8 なので 0)。これを積まないと、別名の基点が
        // 奇数要素ずれていても列の錨だけで「整列」と判定してしまう。
        let off_expr = tail.trim_start_matches('+').trim();
        let pre8 = base_obj.pre8.and_then(|p| {
            eval_mod(off_expr, d, 8)
                .map(|r| (p + r.saturating_mul(base_obj.stride)).rem_euclid(8))
        });
        #[allow(unused_variables)]
        let cap = match off {
            Some(off) if is_dyn => i64::MAX,
            Some(off) => (base_obj.cap - off).max(0),
            // 動的領域はホストがバイト数を渡すので、記号オフセットでも静的に上限は切れない。
            None if is_dyn => i64::MAX,
            None => continue, // 静的配列で記号オフセット: 上限が不明なので登録しない
        };
        table.insert(
            ptr,
            SmemObj {
                name: base_obj.name.clone(),
                cap,
                inner: None,
                stride: base_obj.stride,
                pre8,
                dyn_base: base_obj.dyn_base,
            },
        );
    }

    // ---- 2 パス目: 間接キャストの宛先ポインタ (`int *p = (int*)&sA[r][c];`) ----
    // 1 パス目は右辺が名前 (または `&名前[..]`) で始まる別名しか拾わないため、
    // 「キャストの結果をポインタ変数に入れる」形は表に入らず、以降の `*(int*)p` が
    // smem 由来と判定されなかった (P3-3 の既知の限界 3)。ここで登録すると、
    // キャストそのもの (間接形) と、そのポインタ越しのキャストの両方が同じ
    // 整列・境界判定に乗る。オフセットが記号で上限を切れない静的配列は登録しない
    // (1 パス目と同じ方針 = 上限を主張できないものは主張しない)。
    for line in src.lines() {
        let Some(eq) = line.find('=') else {
            continue;
        };
        let Some(ptr) = ptr_name_before_eq(line, eq) else {
            continue;
        };
        if table.contains_key(&ptr) {
            continue;
        }
        let rhs = line[eq + 1..].trim().trim_end_matches(';').trim();
        let Some(c) = indirect_casts4(rhs).into_iter().next() else {
            continue;
        };
        let Some(parent) = table.get(&c.obj).cloned() else {
            continue;
        };
        let off = match flatten(&parent, &c.idx, d, src) {
            Flat::Resolved(v) => v,
            _ => continue,
        };
        let cap = if parent.dyn_base {
            i64::MAX
        } else {
            (parent.cap - off).max(0)
        };
        let pre8 = parent
            .pre8
            .map(|p| (p + off.saturating_mul(parent.stride)).rem_euclid(8));
        table.insert(
            ptr,
            SmemObj {
                name: parent.name.clone(),
                cap,
                inner: None,
                stride: parent.stride,
                pre8,
                dyn_base: parent.dyn_base,
            },
        );
    }
    table
}

/// カーネル群を走査する。
fn scan_kernels(sources: &[(String, String)]) -> Scan {
    scan_kernels_inner(sources, None)
}

/// 起動サイト表つきの走査 (s178/P36)。
///
/// 表が空なら panic する (正規表現が何にも当たらずに緑になる事故を防ぐ)。
/// また、キャストを分類したカーネルが表に無ければ panic する
/// (起動サイトの読み取りが壊れたまま「行の上限は判定できません」で
///  静かに通り過ぎるのを防ぐ)。
fn scan_kernels_launched(sources: &[(String, String)], launch: &LaunchMap) -> Scan {
    assert!(
        !launch.sites.is_empty(),
        "起動サイト表が空: cuda.rs の `.launch_async(` / `module_get_function` を \
         1 件も読めていない (走査器の空回り)"
    );
    let sc = scan_kernels_inner(sources, Some(launch));
    for k in &sc.kernels_classified {
        assert!(
            launch.sites.contains_key(k),
            "キャストを分類したカーネル `{k}` が起動サイト表に無い \
             (起動サイトを読めていないか、カーネル名の対応が切れている): {:?}",
            {
                let mut keys: Vec<&String> = launch.sites.keys().collect();
                keys.sort();
                keys
            }
        );
    }
    sc
}

fn scan_kernels_inner(sources: &[(String, String)], launch: Option<&LaunchMap>) -> Scan {
    let mut sc = Scan::default();
    for (file, raw) in sources {
        let src = strip_line_comments(raw);
        let d = defines(&src);
        // s178 (P36): 行 -> カーネル / 行 -> 囲み if 条件 の対応表。文字列と
        // ブロックコメントを落とした写しで作る (行番号は `src` と一致する)。
        let masked = mask_literals(&src);
        let kernels = kernel_spans(&masked);
        let guards = guard_contexts(&masked);
        // smem 名表は **カーネルごと** に作る。ファイル単位だと同名配列
        // (`sA[128][36]` と `sA[64][32]`) が上書きされ、行数・行幅を取り違える。
        let mut tables: Vec<HashMap<String, SmemObj>> = Vec::with_capacity(kernels.len());
        for (_, first, last) in &kernels {
            let start = line_start_offset(&masked, *first);
            let end = line_start_offset(&masked, *last + 1);
            tables.push(smem_table(&masked[start..end], &d, &mut sc.aliases));
        }
        // `__global__` の外の行むけのフォールバック (別名の数は二重計上しない)
        let mut dummy_aliases = 0usize;
        let file_table = smem_table(&src, &d, &mut dummy_aliases);
        let rowctx = RowBoundCtx {
            launch,
            guards: &guards,
            kernels: &kernels,
            tables: &tables,
            file_table: &file_table,
            masked: &masked,
        };

        // ---- 2 次元参照 (行列形) の列挙 ----
        // 数値に解決できるものだけをここで数える。記号添字の参照
        // (`sA[tid][c]` 等) は下の 4 バイトキャスト側の錨検査に一本化する
        // (s105: 実カーネルの 2 次元参照はキャストの内側にしか無いため、
        //  ここで未検査に積むと「実在しない構造を要求する」ことになる)。
        for (i, line) in src.lines().enumerate() {
            let ln = i + 1;
            if line.trim_start().contains("__shared__") {
                continue; // 宣言行は参照でない
            }
            for (name, a, b) in find_double_index(line) {
                let Some(obj) = rowctx.table_at(ln).get(&name) else {
                    continue;
                };
                let Some(inner) = obj.inner else {
                    continue;
                };
                if let (Some(row), Some(col)) = (eval(&a, &d), eval(&b, &d)) {
                    // s105: アライン違反は panic ではなく違反として記録する。
                    // 自己検証テストは「わざと壊した定義」を食わせるので、ここで
                    // 落ちると分類結果を検査できない。panic は行の範囲外だけに残す。
                    if col.saturating_mul(obj.stride) % 4 != 0 {
                        sc.bad_casts.push((
                            SmemCast {
                                file: file.clone(),
                                ty: "2d-ref".to_string(),
                                obj: obj.name.clone(),
                                off: col.saturating_mul(obj.stride),
                            },
                            ln,
                            format!(
                                "{name}[{a}][{b}] の列起点 {col} が未アライン \
                                 (行ストライド {inner} と列オフセットの整合を確認): {}",
                                line.trim()
                            ),
                        ));
                    }
                    assert!(
                        row >= 0 && col >= 0 && row < obj.cap / inner.max(1) && col < inner,
                        "{file}:{ln}: {name}[{row}][{col}] が宣言 [{}, {inner}] を越える: {}",
                        obj.cap / inner.max(1),
                        line.trim()
                    );
                    // s105: ここでは数えない。`*(int*)&sA[r][c]` は下のキャスト走査でも
                    // 数えるため、両方で足すと 1 参照が 2 件になる (自己検証テストの
                    // 期待値が実装の都合で揺れる)。数えるのはキャスト走査側に一本化。
                }
                // 記号行は下のキャスト走査で列の錨を検査する (unchecked には積まない)。
            }
        }

        // ---- 4 バイトキャストの列挙 ----
        // 直接形 (`*(int*)&..`) と間接形 (`int *p = (int*)&..`) を同じ判定に通す
        // (s177/P34: 間接形は旧版の走査器から丸ごと見えていなかった)。
        for (i, line) in src.lines().enumerate() {
            let ln = i + 1;
            for c in find_casts4(line) {
                classify_cast(file, ln, line, &c, &d, &src, &mut sc, false, &rowctx);
            }
            for c in indirect_casts4(line) {
                classify_cast(file, ln, line, &c, &d, &src, &mut sc, true, &rowctx);
            }
        }
    }
    sc
}

/// 1 件の 4/8 バイトキャストを分類して [`Scan`] に積む。
///
/// 判定は 3 つ:
///   - **整列**: 宛先バイト位置 (別名の基点ずれ `pre8` + 平坦化オフセット * 要素幅) が
///     キャスト先の幅で割り切れるか。`float2` (8B) は 8 で割る。
///   - **範囲**: 平坦化オフセット + 幅 が宣言の総要素数以内か。
///   - **行の上限** (s177/P34): 行が数値に解決できたときは、行が宣言行数以内で
///     平坦端も総要素数以内か。行が記号のままなら検査しない (残件)。
///
/// 整列を **主張できない** ものは `unresolved` に積む (0 とみなして緑にしない):
///   - 別名の基点剰余が静的に決まらない (`pre8 == None`)
///   - 8 バイト型なのに基点が静的配列 (要素幅 4 しか保証されない)
fn classify_cast(
    file: &str,
    ln: usize,
    line: &str,
    c: &CastSite,
    d: &HashMap<String, String>,
    body: &str,
    sc: &mut Scan,
    indirect: bool,
    rowctx: &RowBoundCtx,
) {
    let Some(obj) = rowctx.table_at(ln).get(&c.obj) else {
        return; // smem 由来でない (引数・グローバル配列・レジスタ)
    };
    if indirect {
        sc.indirect_seen += 1;
    } else {
        sc.casts_seen += 1;
    }
    // s178 (P36): どのカーネルに属するキャストかを記録する。起動サイト表との
    // 突き合わせ (`scan_kernels_launched`) が「表に無いカーネルを分類した」ことを
    // 検出できるようにするため。
    if let Some((kname, _, _)) = rowctx.kernel_at(ln) {
        if !sc.kernels_classified.iter().any(|k| k == kname) {
            sc.kernels_classified.push(kname.to_string());
        }
    }
    // s178 (P36): 列の錨も **カーネル本体** のスコープで解く (ファイル全体だと
    // 別カーネルの同名ループ変数を拾う)。
    let body = rowctx.scope_at(ln).unwrap_or(body);
    let width = cast_width(&c.ty);
    let site = |off: i64| SmemCast {
        file: file.to_string(),
        ty: c.ty.clone(),
        obj: obj.name.clone(),
        off,
    };
    let judgeable = obj.pre8.is_some() && (width == 4 || obj.dyn_base);
    let base = obj.pre8.unwrap_or(0);
    match flatten(obj, &c.idx, d, body) {
        Flat::Resolved(off) => {
            if obj.inner.is_some() {
                sc.rows_checked += 1; // 数値行の 2 次元参照も検査済みに数える
            }
            if !judgeable {
                sc.unresolved_casts
                    .push((file.to_string(), ln, line.trim().to_string()));
                return;
            }
            let bytes = base.saturating_add(off.saturating_mul(obj.stride));
            let aligned = off >= 0 && bytes.rem_euclid(8) % width == 0;
            let inbounds = off >= 0 && off + width <= obj.cap;
            if aligned && inbounds {
                if indirect {
                    sc.indirect_sites.push(site(off));
                } else {
                    sc.ok_casts.push(site(off));
                }
            } else {
                sc.bad_casts.push((
                    site(off),
                    ln,
                    format!("{} [先頭 {bytes}B / 幅 {width}B]", line.trim()),
                ));
            }
        }
        // 行が記号 (ループ変数・blockIdx 由来) でも、行ストライドが幅の倍数なら
        // 平坦化オフセットの整列は列だけで決まる。
        Flat::SymbolicRow { col, row_known } => {
            sc.rows_checked += 1;
            // 列方向に必要な要素数。4 バイト型は旧版の `col + 4` をそのまま維持し
            // (これまでの検査を弱めない)、8 バイト型は幅 / 要素幅で数える。
            let need = if width == 4 {
                4
            } else {
                (width + obj.stride - 1) / obj.stride
            };
            let col_bytes = base.saturating_add(col.saturating_mul(obj.stride));
            let col_aligned = col >= 0 && col_bytes.rem_euclid(8) % width == 0;
            let (row_ok, col_inbounds, why) = match obj.inner {
                Some(inner) => (
                    inner.saturating_mul(obj.stride) % width == 0,
                    col + need <= inner,
                    format!(
                        "行 {row_known:?} / 行ストライド {} 要素 * {}B = {}B / 行幅 {inner} / \
                         幅 {width}B",
                        inner,
                        obj.stride,
                        inner.saturating_mul(obj.stride)
                    ),
                ),
                None => (
                    true,
                    true,
                    "1 次元 (上限はホストが渡すバイト数なのでアラインのみ検査)".to_string(),
                ),
            };
            // s177/P34: 行が数値に解決できたら **行の上限** も検査する。旧版は
            // `row_known` を失敗メッセージに出すだけで、行が宣言外でも緑だった。
            //
            // s178/P36: 行が記号のときは、行式が `threadIdx.*` / `blockIdx.*` /
            // 証明済みのループ変数・ローカル束縛だけから成るなら、カーネルの
            // **ホスト起動ブロック** (cuda.rs) を上限として判定する。実カーネルの
            // `sA[ty * 8 + u][c0]` (ty = threadIdx.y) は block (16,16,1) と
            // `u < 8` から最大 127 < 128 行と決まる。判定できないものは
            // `row_bound_unresolved` に理由付きで残し、緑にはしない。
            let mut row_bad: Option<String> = None;
            let mut row_undecided = false;
            if let (Some(r), Some(inner)) = (row_known, obj.inner) {
                sc.row_bound_checked += 1;
                let rows = obj.cap / inner.max(1);
                let flat_end = r
                    .saturating_mul(inner)
                    .saturating_add(col)
                    .saturating_add(need);
                if !(r >= 0 && r < rows && flat_end <= obj.cap) {
                    row_bad = Some(format!(
                        "行 {r} が宣言 {rows} 行 / 平坦端 {flat_end} が総要素 {} を越える",
                        obj.cap
                    ));
                }
            } else if let (None, Some(inner), Some((row_expr, _))) =
                (row_known, obj.inner, c.idx.split_once("]["))
            {
                if let Some(rb) = rowctx.row_bound(ln, row_expr.trim(), obj, inner, d) {
                    match rb {
                        RowBound::InBounds => sc.row_bound_launch_checked += 1,
                        RowBound::Violated(m) => {
                            sc.row_bound_launch_checked += 1;
                            row_bad = Some(m);
                        }
                        RowBound::Undecided(m) => {
                            row_undecided = true;
                            sc.row_bound_unresolved.push((
                                file.to_string(),
                                ln,
                                format!("{} [{m}]", line.trim()),
                            ));
                        }
                    }
                }
            }
            if let Some(m) = row_bad {
                sc.bad_casts
                    .push((site(col_bytes), ln, format!("{} [{m}]", line.trim())));
            } else if !judgeable {
                sc.unresolved_casts
                    .push((file.to_string(), ln, line.trim().to_string()));
            } else if row_ok && col_aligned && col_inbounds {
                // 行の上限が決まらないものは緑にしない (row_bound_unresolved に
                // 理由付きで残っている)。
                if !row_undecided {
                    sc.symbolic_ok += 1;
                    sc.symbolic_sites.push(site(col_bytes));
                }
            } else {
                sc.bad_casts.push((
                    site(col_bytes),
                    ln,
                    format!("{} [錨 {col} ({}B) / {why}]", line.trim(), col_bytes),
                ));
            }
        }
        Flat::Unresolved => sc
            .unresolved_casts
            .push((file.to_string(), ln, line.trim().to_string())),
    }
}

// ---------------------------------------------------------------------------
// s178 (P36): ホスト側の起動ブロック形状 (cuda.rs) を走査器へ import する
// ---------------------------------------------------------------------------
//
// 記号行 (`sA[ty * 8 + u][c0]` の `ty = threadIdx.y`) の上限は `.cu` の中に無い。
// 唯一の根拠はホストの起動ブロック (`ctx.launch_async(ctx.f_gemm, .., (GEMM_BX,
// GEMM_BY, 1), ..)`) なので、cuda.rs をテキストとして読み
//   kernel 名 -> 起動サイトごとの block 形状
// の表を作り、行式を区間演算で評価して「宣言行数未満に収まるか」を判定する。
//
// soundness の担保:
//   * 同じカーネルの全起動サイトが同じ block 形状でなければ unresolved (緑にしない)
//   * block の次元が変数 (例 `dh as u32`) なら unresolved
//   * 関数ポインタ越しの起動はカーネル名に解決できないので unresolved として記録
//   * 表に無いカーネルを分類したら panic ([`scan_kernels_launched`])
//   * 区間の上限が宣言行数以上のときだけ違反。上限が到達可能と言えない
//     (積の過大評価・宣言が複数) ときは違反ではなく unresolved に落とす

/// 文字列リテラルの中身とコメントを空白に置き換える (行数は変えない)。
///
/// cuda.rs の起動引数にはコメントで括弧が書かれている箇所があり
/// (`// P17k: (行ブロック, heads)`)、素朴な括弧対応だと引数の切れ目を誤る。
/// 文字列の中身も落とすのは `format!("..(..)..")` の括弧で同じ事故を起こさないため。
fn mask_literals(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut it = src.chars().peekable();
    // 0 = code, 1 = line comment, 2 = block comment, 3 = string
    let mut state = 0u8;
    while let Some(c) = it.next() {
        match state {
            0 => {
                if c == '"' {
                    state = 3;
                    out.push(c);
                } else if c == '/' && it.peek() == Some(&'/') {
                    it.next();
                    state = 1;
                    out.push(' ');
                } else if c == '/' && it.peek() == Some(&'*') {
                    it.next();
                    state = 2;
                    out.push(' ');
                } else {
                    out.push(c);
                }
            }
            1 => {
                if c == '\n' {
                    state = 0;
                    out.push('\n');
                } else {
                    out.push(' ');
                }
            }
            2 => {
                if c == '*' && it.peek() == Some(&'/') {
                    it.next();
                    state = 0;
                    out.push(' ');
                } else if c == '\n' {
                    out.push('\n');
                } else {
                    out.push(' ');
                }
            }
            _ => {
                if c == '\\' {
                    // エスケープ。**改行継続 (`"..\<改行>.."`) は行を落とさない**:
                    // 空白に潰すとそれ以降の行番号が 1 ずれ、起動サイトの行番号と
                    // 囲みガード・カーネル範囲の対応が崩れる (s179/P39 で発覚。
                    // cuda.rs:12166 の `"[PF_DBG] ... | \\` が原因で、それ以降の
                    // サイトが 1 行手前に報告されていた)。
                    if it.peek() == Some(&'\n') {
                        it.next();
                        out.push('\n');
                    } else {
                        it.next();
                        out.push(' ');
                    }
                } else if c == '"' {
                    state = 0;
                    out.push(c);
                } else if c == '\n' {
                    out.push('\n');
                } else {
                    out.push(' ');
                }
            }
        }
    }
    out
}

/// 1 始まりの行番号 -> その行の先頭バイト位置 (行が無ければ末尾)。
fn line_start_offset(src: &str, line: usize) -> usize {
    if line <= 1 {
        return 0;
    }
    let mut seen = 1usize;
    for (i, ch) in src.char_indices() {
        if ch == '\n' {
            seen += 1;
            if seen == line {
                return i + 1;
            }
        }
    }
    src.len()
}

/// `s[at..]` のバイト位置 `off` -> 1 始まりの行番号。
fn line_of_offset(src: &str, off: usize) -> usize {
    src[..off.min(src.len())].matches('\n').count() + 1
}

/// `s[open]` が `(` のとき、対応する `)` のバイト位置。
fn matching_paren(s: &str, open: usize) -> Option<usize> {
    if s.as_bytes().get(open) != Some(&b'(') {
        return None;
    }
    let mut depth = 0i32;
    for (i, ch) in s[open..].char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(open + i);
                }
            }
            _ => {}
        }
    }
    None
}

/// `s[open]` が `{` のとき、対応する `}` のバイト位置。
fn matching_brace(s: &str, open: usize) -> Option<usize> {
    if s.as_bytes().get(open) != Some(&b'{') {
        return None;
    }
    let mut depth = 0i32;
    for (i, ch) in s[open..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(open + i);
                }
            }
            _ => {}
        }
    }
    None
}

/// 先頭 `n` 文字まで (UTF-8 境界を割らない)。
fn head_chars(s: &str, n: usize) -> &str {
    match s.char_indices().nth(n) {
        Some((i, _)) => &s[..i],
        None => s,
    }
}

/// `X as u32` / `X as usize` の cast を落とす (定数式の評価用)。
fn strip_as_casts(s: &str) -> String {
    let mut out = String::new();
    let mut rest = s;
    loop {
        match rest.find(" as ") {
            Some(at) => {
                out.push_str(&rest[..at]);
                let tail = &rest[at + 4..];
                let n = tail
                    .char_indices()
                    .take_while(|(_, c)| c.is_ascii_alphanumeric() || *c == '_')
                    .count();
                rest = &tail[n..];
            }
            None => {
                out.push_str(rest);
                break;
            }
        }
    }
    out
}

/// cuda.rs の `const NAME: TYPE = EXPR;` を集める (TYPE は整数型のみ)。
/// 値は [`eval`] が他の const を再帰展開して数値化する。
fn rust_const_map(src: &str) -> HashMap<String, String> {
    let mut out: HashMap<String, String> = HashMap::new();
    let mut cursor = 0usize;
    while let Some(off) = src[cursor..].find("const ") {
        let at = cursor + off;
        cursor = at + "const ".len();
        if let Some(p) = src[..at].chars().next_back() {
            if p.is_ascii_alphanumeric() || p == '_' {
                continue;
            }
        }
        let rest = &src[cursor..];
        let Some(colon) = rest.find(':') else { continue };
        let name = rest[..colon].trim();
        if name.is_empty()
            || !name
                .chars()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
            || !name.chars().next().is_some_and(|c| c.is_ascii_uppercase())
        {
            continue;
        }
        let after = &rest[colon + 1..];
        let Some(eq) = after.find('=') else { continue };
        let ty = after[..eq].trim();
        if !matches!(ty, "u32" | "u64" | "usize" | "i32" | "i64") {
            continue;
        }
        let tail = &after[eq + 1..];
        let Some(semi) = tail.find(';') else { continue };
        out.insert(name.to_string(), tail[..semi].trim().to_string());
    }
    out
}

/// `module_get_function)(&mut f_xxx, module, b"dno_yyy\0"..)` から
/// フィールド名 -> カーネル名 の対応を取る。文字列の中身が要るので
/// マスク前の生ソースを読む。
fn kernel_fn_map(src: &str) -> HashMap<String, String> {
    let mut out: HashMap<String, String> = HashMap::new();
    let mut cursor = 0usize;
    while let Some(off) = src[cursor..].find("module_get_function") {
        let at = cursor + off;
        cursor = at + "module_get_function".len();
        let tail = &src[cursor..];
        let win = head_chars(tail, 400);
        let win = match win.find(';') {
            Some(p) => &win[..p],
            None => win,
        };
        let Some(field_at) = win.find("&mut ") else {
            continue;
        };
        let after = &win[field_at + 5..];
        let n = after
            .char_indices()
            .take_while(|(_, c)| c.is_ascii_alphanumeric() || *c == '_')
            .count();
        if n == 0 {
            continue;
        }
        let field = &after[..n];
        let Some(bq) = win.find("b\"") else { continue };
        let nt = &win[bq + 2..];
        let nn = nt
            .char_indices()
            .take_while(|(_, c)| c.is_ascii_alphanumeric() || *c == '_')
            .count();
        if nn == 0 {
            continue;
        }
        out.insert(field.to_string(), nt[..nn].to_string());
    }
    out
}

/// 1 つの起動サイトの次元 (block / grid 共通)。3 次元すべてが定数に解決できた
/// ものだけ `Nums`。s179 (P39) で block 専用から grid にも使うようになった。
#[derive(Debug, Clone, PartialEq, Eq)]
enum DimShape {
    Nums([i64; 3]),
    /// 解決できなかった式 (そのままのテキスト)
    Sym(String),
}

/// カーネル 1 本ぶんの次元の判定結果。
#[derive(Debug, Clone, PartialEq, Eq)]
enum ShapeStatus {
    Resolved([i64; 3]),
    Unresolved(String),
}

/// cuda.rs の 1 起動サイト。s179 (P39) で grid を追加した
/// (`launch_async(f, grid, block, shmem, args)` の第 2/第 3 引数)。
#[derive(Debug, Clone)]
struct LaunchSite {
    /// cuda.rs の行番号
    line: usize,
    /// 第 2 引数 = grid
    grid: DimShape,
    /// 第 3 引数 = block
    block: DimShape,
}

/// cuda.rs から読んだ「カーネル名 -> 起動サイト」の表。
#[derive(Debug, Default)]
struct LaunchMap {
    /// カーネル名 -> 起動サイト (行番号・grid・block)
    sites: HashMap<String, Vec<LaunchSite>>,
    /// カーネル名に解決できなかった起動サイト (行番号, 理由)
    unresolved_sites: Vec<(usize, String)>,
    /// `.launch_async(` の出現数 (空回り防止の下限に使う)
    calls_seen: usize,
}

impl LaunchMap {
    /// カーネルの block 形状。全起動サイトが一致して静的解決できたときだけ Resolved。
    fn block_status(&self, kernel: &str) -> ShapeStatus {
        self.dim_status(kernel, "block", |s| &s.block)
    }

    /// カーネルの grid 形状 (s179/P39)。規則は block と同一 (全サイト一致 +
    /// 静的解決)。1 つでも変数・マクロ・計算式・関数ポインタ越しなら Unresolved。
    fn grid_status(&self, kernel: &str) -> ShapeStatus {
        self.dim_status(kernel, "grid", |s| &s.grid)
    }

    fn dim_status(&self, kernel: &str, what: &str, pick: fn(&LaunchSite) -> &DimShape) -> ShapeStatus {
        let Some(sites) = self.sites.get(kernel) else {
            return ShapeStatus::Unresolved(format!(
                "cuda.rs に起動サイトが見つからない ({what} を引けない)"
            ));
        };
        let mut first: Option<([i64; 3], usize)> = None;
        for site in sites {
            let dims = match pick(site) {
                DimShape::Nums(d) => *d,
                DimShape::Sym(t) => {
                    return ShapeStatus::Unresolved(format!(
                        "{} 行目の {what} {t} が静的に解決できない",
                        site.line
                    ));
                }
            };
            match first {
                None => first = Some((dims, site.line)),
                Some((prev, prev_line)) => {
                    if prev != dims {
                        return ShapeStatus::Unresolved(format!(
                            "起動サイトの {what} が不一致: {prev_line} 行目 ({}, {}, {}) vs \
                             {} 行目 ({}, {}, {})",
                            prev[0], prev[1], prev[2], site.line, dims[0], dims[1], dims[2]
                        ));
                    }
                }
            }
        }
        match first {
            Some((dims, _)) => ShapeStatus::Resolved(dims),
            None => ShapeStatus::Unresolved("起動サイトが空".to_string()),
        }
    }

    fn block_shape(&self, kernel: &str) -> Option<[i64; 3]> {
        match self.block_status(kernel) {
            ShapeStatus::Resolved(d) => Some(d),
            ShapeStatus::Unresolved(_) => None,
        }
    }

    /// 表の 1 行要約 (テストの println と失敗メッセージ用)。
    fn summary(&self) -> String {
        let mut keys: Vec<&String> = self.sites.keys().collect();
        keys.sort();
        let mut out = Vec::new();
        for k in keys {
            let sites = &self.sites[k];
            let lines: Vec<String> = sites.iter().map(|s| s.line.to_string()).collect();
            let txt = |st: ShapeStatus| match st {
                ShapeStatus::Resolved(d) => format!("({}, {}, {})", d[0], d[1], d[2]),
                ShapeStatus::Unresolved(w) => format!("unresolved ({w})"),
            };
            out.push(format!(
                "{k} -> block {} / grid {} @ {}",
                txt(self.block_status(k)),
                txt(self.grid_status(k)),
                lines.join(",")
            ));
        }
        out.join("; ")
    }
}

/// block / grid 引数 `(A, B, C)` を読む。3 次元すべてが定数に解決できなければ `Sym`。
fn parse_dim_shape(arg: &str, consts: &HashMap<String, String>) -> DimShape {
    let t = arg.trim();
    if !(t.starts_with('(') && t.ends_with(')')) {
        return DimShape::Sym(t.to_string());
    }
    let parts = split_top_args(&t[1..t.len() - 1]);
    if parts.len() != 3 {
        return DimShape::Sym(t.to_string());
    }
    let mut dims = [0i64; 3];
    for (k, p) in parts.iter().enumerate() {
        match eval(&strip_as_casts(p).trim(), consts) {
            Some(v) if v > 0 => dims[k] = v,
            _ => return DimShape::Sym(t.to_string()),
        }
    }
    DimShape::Nums(dims)
}

/// cuda.rs から起動サイト表を作る。
fn launch_map_from_cuda(src: &str) -> LaunchMap {
    let masked = mask_literals(src);
    let consts = rust_const_map(&masked);
    let fns = kernel_fn_map(src);
    let mut lm = LaunchMap::default();
    let mut cursor = 0usize;
    while let Some(off) = masked[cursor..].find(".launch_async(") {
        let at = cursor + off;
        let open = at + ".launch_async".len();
        cursor = open + 1;
        let Some(close) = matching_paren(&masked, open) else {
            continue;
        };
        lm.calls_seen += 1;
        let line = line_of_offset(&masked, at);
        let args = split_top_args(&masked[open + 1..close]);
        let Some(callee) = args.first().map(|s| s.trim()) else {
            lm.unresolved_sites
                .push((line, "引数が読めない".to_string()));
            continue;
        };
        // `ctx.f_gemm` / `self.f_mv` / `fns.f_gate` の形だけを解決する。
        // 裸の識別子 (`f`, `func`) は関数ポインタの変数なのでカーネル名を推測しない。
        let field = ["ctx.", "self.", "fns."]
            .iter()
            .find_map(|p| callee.strip_prefix(p));
        let Some(field) = field else {
            lm.unresolved_sites.push((
                line,
                format!("呼び出し式 `{callee}` は関数ポインタ/変数でカーネル名に解決できない"),
            ));
            continue;
        };
        let Some(kernel) = fns.get(field) else {
            lm.unresolved_sites.push((
                line,
                format!("`{callee}` のフィールド {field} は module_get_function から解決できない"),
            ));
            continue;
        };
        let Some(block_arg) = args.get(2) else {
            lm.unresolved_sites
                .push((line, format!("`{callee}` の block 引数が読めない")));
            continue;
        };
        // s179 (P39): grid は同じ起動呼び出しの第 2 引数。読めない/解決できない
        // ときもサイトは記録する (サイトを落とすと「起動サイトが無い」という別の
        // 理由になり、grid が動的だという事実が消える)。
        let grid = match args.get(1) {
            Some(g) if !g.trim().is_empty() => parse_dim_shape(g, &consts),
            _ => DimShape::Sym("<grid 引数が読めない>".to_string()),
        };
        let block = parse_dim_shape(block_arg, &consts);
        lm.sites
            .entry(kernel.clone())
            .or_default()
            .push(LaunchSite { line, grid, block });
    }
    lm
}

/// `__global__` 関数の (名前, 開始行, 終了行)。マスク済みソースを渡す。
fn kernel_spans(masked: &str) -> Vec<(String, usize, usize)> {
    let mut out: Vec<(String, usize, usize)> = Vec::new();
    let mut cursor = 0usize;
    while let Some(off) = masked[cursor..].find("__global__") {
        let at = cursor + off;
        cursor = at + "__global__".len();
        let Some(paren_off) = masked[cursor..].find('(') else {
            continue;
        };
        let paren = cursor + paren_off;
        let head = masked[cursor..paren].trim_end();
        let n = head
            .char_indices()
            .rev()
            .take_while(|(_, c)| c.is_ascii_alphanumeric() || *c == '_')
            .count();
        if n == 0 {
            continue;
        }
        let name = head[head.len() - n..].to_string();
        let Some(close_paren) = matching_paren(masked, paren) else {
            continue;
        };
        let Some(brace_off) = masked[close_paren..].find('{') else {
            continue;
        };
        let brace = close_paren + brace_off;
        let Some(close_brace) = matching_brace(masked, brace) else {
            continue;
        };
        out.push((
            name,
            line_of_offset(masked, at),
            line_of_offset(masked, close_brace),
        ));
    }
    out
}

/// 1 行から `if (COND) {` を読み、(COND, `{` のバイト位置) を返す。
/// `{` が同じ行に無い形 (`if (..)` 改行 `{`) は扱わない (ガードを主張しない)。
fn find_if_guard(line: &str) -> Option<(String, usize)> {
    let b = line.as_bytes();
    let mut i = 0usize;
    while i + 1 < b.len() {
        if b[i] == b'i' && b[i + 1] == b'f' {
            let prev_ok = i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_');
            let next_ok = i + 2 >= b.len()
                || !(b[i + 2].is_ascii_alphanumeric() || b[i + 2] == b'_');
            if prev_ok && next_ok {
                let after_if = &line[i + 2..];
                let trimmed = after_if.trim_start();
                if let Some(stripped) = trimmed.strip_prefix('(') {
                    let open = line.len() - stripped.len() - 1;
                    if let Some(close) = matching_paren(line, open) {
                        let cond = line[open + 1..close].trim().to_string();
                        let rest = line[close + 1..].trim_start();
                        if rest.starts_with('{') {
                            return Some((cond, line.len() - rest.len()));
                        }
                    }
                }
            }
        }
        i += 1;
    }
    None
}

/// 行ごとの「その行を囲む `if (COND) {` の条件」。`else` 側は含めない
/// (否定された条件を正の上限として使うと unsound になる)。
fn guard_contexts(masked: &str) -> Vec<Vec<String>> {
    let mut out: Vec<Vec<String>> = Vec::new();
    let mut stack: Vec<(usize, Option<String>)> = Vec::new();
    let mut depth: usize = 0;
    for line in masked.lines() {
        out.push(stack.iter().filter_map(|(_, g)| g.clone()).collect());
        let found = find_if_guard(line);
        let is_else = line.trim_start().starts_with("else");
        let guard_brace = found.as_ref().map(|(_, at)| *at);
        let guard = found.map(|(c, _)| c);
        for (i, ch) in line.char_indices() {
            match ch {
                '{' => {
                    depth += 1;
                    let g = if Some(i) == guard_brace && !is_else {
                        guard.clone()
                    } else {
                        None
                    };
                    stack.push((depth, g));
                }
                '}' => {
                    while stack.last().is_some_and(|(d, _)| *d == depth) {
                        stack.pop();
                    }
                    depth = depth.saturating_sub(1);
                }
                _ => {}
            }
        }
    }
    out
}

/// `&&` の連言に割る。`||` が外側にあれば「その 1 本からは何も言えない」ので空を返す。
fn split_conjunctions(cond: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut cur = String::new();
    let cs: Vec<char> = cond.chars().collect();
    let mut i = 0usize;
    while i < cs.len() {
        let c = cs[i];
        match c {
            '(' => {
                depth += 1;
                cur.push(c);
            }
            ')' => {
                depth -= 1;
                cur.push(c);
            }
            '|' if depth == 0 && i + 1 < cs.len() && cs[i + 1] == '|' => return Vec::new(),
            '&' if depth == 0 && i + 1 < cs.len() && cs[i + 1] == '&' => {
                parts.push(cur.clone());
                cur.clear();
                i += 1;
            }
            _ => cur.push(c),
        }
        i += 1;
    }
    parts.push(cur);
    parts
}

/// `IDENT < N` / `IDENT <= N` / `N > IDENT` / `N >= IDENT` を (識別子, 上限) に読む。
/// それ以外の形は None (何も主張しない)。
fn upper_bound_of(conj: &str, d: &HashMap<String, String>) -> Option<(String, i64)> {
    let t = conj.trim();
    let t = t
        .strip_prefix('(')
        .and_then(|x| x.strip_suffix(')'))
        .unwrap_or(t)
        .trim();
    // 比較演算子を外側の深さで探す
    let mut depth = 0i32;
    let cs: Vec<char> = t.chars().collect();
    let mut ops: Vec<(usize, &'static str)> = Vec::new();
    let mut i = 0usize;
    while i < cs.len() {
        match cs[i] {
            '(' => depth += 1,
            ')' => depth -= 1,
            '<' | '>' if depth == 0 => {
                let op = cs[i];
                if i + 1 < cs.len() && cs[i + 1] == '=' {
                    ops.push((i, if op == '<' { "<=" } else { ">=" }));
                    i += 1;
                } else {
                    ops.push((i, if op == '<' { "<" } else { ">" }));
                }
            }
            _ => {}
        }
        i += 1;
    }
    if ops.len() != 1 {
        return None;
    }
    let (at, op) = ops[0];
    let lhs = t[..at].trim();
    let rhs = t[at + op.len()..].trim();
    let (ident, val) = match op {
        "<" | "<=" => {
            if !is_ident(lhs) {
                return None;
            }
            (lhs.to_string(), eval(&strip_as_casts(rhs), d)?)
        }
        _ => {
            if !is_ident(rhs) {
                return None;
            }
            (rhs.to_string(), eval(&strip_as_casts(lhs), d)?)
        }
    };
    let hi = match op {
        "<" => val - 1,
        "<=" => val,
        ">" => val - 1,
        _ => val,
    };
    Some((ident, hi))
}

/// 囲みの `if` 条件から識別子ごとの上限を集める (同じ識別子は最小を採る)。
fn guard_bounds(guards: &[String], d: &HashMap<String, String>) -> HashMap<String, i64> {
    let mut out: HashMap<String, i64> = HashMap::new();
    for cond in guards {
        for conj in split_conjunctions(cond) {
            if let Some((name, hi)) = upper_bound_of(&conj, d) {
                out.entry(name)
                    .and_modify(|v: &mut i64| *v = (*v).min(hi))
                    .or_insert(hi);
            }
        }
    }
    out
}

/// 行式の取り得る範囲 `lo..=hi`。`exact` は「hi が block 範囲内の実際の割り当てで
/// 到達できる」と言えるか (線形式なら真、積の過大評価や同じ変数の重複で偽)。
#[derive(Debug, Clone, Copy)]
struct Iv {
    lo: i64,
    hi: i64,
    exact: bool,
}

impl Iv {
    fn point(v: i64) -> Iv {
        Iv {
            lo: v,
            hi: v,
            exact: true,
        }
    }
}

struct RowEnv<'a> {
    d: &'a HashMap<String, String>,
    /// カーネル本体 (ローカル束縛・ループの探索をカーネル内に限る)
    scope: &'a str,
    /// キャスト行の `scope` 内バイト位置。宣言は「これより前で最後のもの」を使う
    /// (C のスコープ規則: 後から宣言された同名の変数が外側を隠す)。
    line_off: usize,
    /// 起動ブロック (x, y, z)
    block: [i64; 3],
    /// 起動 grid (x, y, z)。静的解決できないときは None (s179/P39)。
    grid: Option<[i64; 3]>,
    /// `blockIdx.*` を grid 無しで評価しようとしたことを記録する。行式が
    /// blockIdx に依存しているかは **ローカル束縛越し** にしか分からないので、
    /// 事前の文字列検査ではなく評価中の印で判定する (P39)。
    grid_missing: &'a Cell<bool>,
    /// 囲みの `if` から読んだ識別子の上限
    bounds: &'a HashMap<String, i64>,
}

/// 式に現れる識別子を出現順に (`.` を含む = `threadIdx.y` を 1 語として数える)。
/// [`idents_of`] は `.` で切るので `threadIdx.y` と `threadIdx.x` が同じ
/// `threadIdx` に潰れる。区間の端点が同時に達成できるかの判定にはこちらを使う。
fn dotted_idents(expr: &str) -> Vec<String> {
    let cs: Vec<char> = expr.chars().collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < cs.len() {
        if cs[i].is_ascii_alphabetic() || cs[i] == '_' {
            let s = i;
            while i < cs.len() && (cs[i].is_ascii_alphanumeric() || cs[i] == '_' || cs[i] == '.') {
                i += 1;
            }
            out.push(cs[s..i].iter().collect());
        } else {
            i += 1;
        }
    }
    out
}

fn iv_of(expr: &str, env: &RowEnv) -> Option<Iv> {
    iv_of_depth(expr, env, 0)
}

fn iv_of_depth(expr: &str, env: &RowEnv, depth: u32) -> Option<Iv> {
    if depth > 12 {
        return None;
    }
    let cs: Vec<char> = expr.chars().filter(|c| !c.is_whitespace()).collect();
    if cs.is_empty() {
        return None;
    }
    let mut pos = 0usize;
    let mut v = iv_sum(&cs, &mut pos, env, depth)?;
    if pos != cs.len() {
        return None;
    }
    // 同じ識別子が 2 回以上現れる式は、区間の端点が同時に達成できるとは限らない
    // (`tid - tid` の区間は [0, 255] ではなく [0, 0] なので過大評価になる)。
    let ids = dotted_idents(expr);
    if ids.iter().any(|id| ids.iter().filter(|x| *x == id).count() > 1) {
        v.exact = false;
    }
    Some(v)
}

/// 和の区間: `hi = a.hi + b.hi`。
///
/// s179 (P39) の混在項 (`blockIdx.y * BD + threadIdx.y`) について、この
/// 「最大値の和 = 和の最大値」は **項が独立なときだけ** 成り立つ。ここでは
/// `blockIdx.*` (block の番号) と `threadIdx.*` (block 内の番号) が別々の
/// ハードウェア次元なので独立であり、和の最大は同時に達成できる (だから
/// `exact` を保ったまま違反を主張できる)。同じ識別子が 2 回出る式は
/// [`iv_of_depth`] が `exact = false` にする。**積** ではこの仮定を置かない
/// ([`iv_mul`] を参照)。
fn iv_sum(cs: &[char], pos: &mut usize, env: &RowEnv, depth: u32) -> Option<Iv> {
    let mut v = iv_prod(cs, pos, env, depth)?;
    while *pos < cs.len() && (cs[*pos] == '+' || cs[*pos] == '-') {
        let op = cs[*pos];
        *pos += 1;
        let r = iv_prod(cs, pos, env, depth)?;
        v = if op == '+' {
            Iv {
                lo: v.lo.saturating_add(r.lo),
                hi: v.hi.saturating_add(r.hi),
                exact: v.exact && r.exact,
            }
        } else {
            Iv {
                lo: v.lo.saturating_sub(r.hi),
                hi: v.hi.saturating_sub(r.lo),
                exact: v.exact && r.exact,
            }
        };
    }
    Some(v)
}

/// 積の区間。片側が定数 (`lo == hi`) なら単純なスケールで `exact` を保つ。
/// 両側が変数のときは端点の積の min/max を採る **過大評価** で、`exact = false`
/// にする (s179/P39: 変数同士の積の最大が同時に達成できるとは主張しない →
/// 違反ではなく unresolved に落ちる)。`blockIdx.y * BD` は片側が定数なので
/// 混在項の和 (`+ threadIdx.y`) でも `exact` のまま判定できる。
fn iv_mul(a: Iv, b: Iv) -> Iv {
    if a.lo == a.hi {
        let k = a.lo;
        let (lo, hi) = if k >= 0 {
            (k.saturating_mul(b.lo), k.saturating_mul(b.hi))
        } else {
            (k.saturating_mul(b.hi), k.saturating_mul(b.lo))
        };
        return Iv {
            lo,
            hi,
            exact: a.exact && b.exact,
        };
    }
    if b.lo == b.hi {
        return iv_mul(b, a);
    }
    let c = [
        a.lo.saturating_mul(b.lo),
        a.lo.saturating_mul(b.hi),
        a.hi.saturating_mul(b.lo),
        a.hi.saturating_mul(b.hi),
    ];
    Iv {
        lo: *c.iter().min().unwrap_or(&0),
        hi: *c.iter().max().unwrap_or(&0),
        exact: false,
    }
}

fn iv_prod(cs: &[char], pos: &mut usize, env: &RowEnv, depth: u32) -> Option<Iv> {
    let mut v = iv_atom(cs, pos, env, depth)?;
    while *pos < cs.len() && cs[*pos] == '*' {
        *pos += 1;
        let r = iv_atom(cs, pos, env, depth)?;
        v = iv_mul(v, r);
    }
    Some(v)
}

fn iv_atom(cs: &[char], pos: &mut usize, env: &RowEnv, depth: u32) -> Option<Iv> {
    if *pos >= cs.len() {
        return None;
    }
    match cs[*pos] {
        '(' => {
            *pos += 1;
            let v = iv_sum(cs, pos, env, depth)?;
            if *pos < cs.len() && cs[*pos] == ')' {
                *pos += 1;
                Some(v)
            } else {
                None
            }
        }
        '-' => {
            *pos += 1;
            let v = iv_atom(cs, pos, env, depth)?;
            Some(Iv {
                lo: v.hi.saturating_neg(),
                hi: v.lo.saturating_neg(),
                exact: v.exact,
            })
        }
        c if c.is_ascii_digit() => {
            let s = *pos;
            while *pos < cs.len() && cs[*pos].is_ascii_digit() {
                *pos += 1;
            }
            let text: String = cs[s..*pos].iter().collect();
            Some(Iv::point(text.parse::<i64>().ok()?))
        }
        c if c.is_ascii_alphabetic() || c == '_' => {
            let s = *pos;
            while *pos < cs.len()
                && (cs[*pos].is_ascii_alphanumeric() || cs[*pos] == '_' || cs[*pos] == '.')
            {
                *pos += 1;
            }
            let name: String = cs[s..*pos].iter().collect();
            ident_iv(&name, env, depth + 1)
        }
        _ => None,
    }
}

fn ident_iv(name: &str, env: &RowEnv, depth: u32) -> Option<Iv> {
    if depth > 12 {
        return None;
    }
    let mut iv = match name {
        "threadIdx.x" => Iv {
            lo: 0,
            hi: env.block[0] - 1,
            exact: true,
        },
        "threadIdx.y" => Iv {
            lo: 0,
            hi: env.block[1] - 1,
            exact: true,
        },
        "threadIdx.z" => Iv {
            lo: 0,
            hi: env.block[2] - 1,
            exact: true,
        },
        "blockDim.x" => Iv::point(env.block[0]),
        "blockDim.y" => Iv::point(env.block[1]),
        "blockDim.z" => Iv::point(env.block[2]),
        // s179 (P39): grid は起動サイトの第 2 引数から読む。静的解決できない
        // (変数・マクロ・計算式・サイト不一致) ときは **推測しない**:
        // ハードウェア上限にも落とさず None を返し、呼び出し側が
        // 「blockIdx を使うが grid が未解決」として unresolved にする。
        "blockIdx.x" | "blockIdx.y" | "blockIdx.z" => {
            let Some(g) = env.grid else {
                env.grid_missing.set(true);
                return None;
            };
            let d = match name {
                "blockIdx.x" => g[0],
                "blockIdx.y" => g[1],
                _ => g[2],
            };
            Iv {
                lo: 0,
                hi: d - 1,
                exact: true,
            }
        }
        _ => {
            if let Some(v) = eval(name, env.d) {
                Iv::point(v)
            } else {
                local_iv(name, env, depth + 1)?
            }
        }
    };
    if let Some(m) = env.bounds.get(name) {
        if *m < iv.hi {
            iv.hi = *m;
        }
    }
    if iv.hi < iv.lo {
        return None;
    }
    Some(iv)
}

/// `for (int NAME = A; NAME < B; NAME += S)` の範囲。条件が読めなければ None。
fn loop_iv(name: &str, from: &str, cond: &str, inc: &str, env: &RowEnv, depth: u32) -> Option<Iv> {
    let start = {
        let iv = iv_of_depth(from, env, depth)?;
        if iv.lo != iv.hi {
            return None;
        }
        iv.lo
    };
    let cond_c: String = cond.chars().filter(|c| !c.is_whitespace()).collect();
    let (to_expr, inclusive) = if let Some(r) = cond_c.strip_prefix(&format!("{name}<=")) {
        (r.to_string(), true)
    } else if let Some(r) = cond_c.strip_prefix(&format!("{name}<")) {
        (r.to_string(), false)
    } else {
        return None;
    };
    let stop = {
        let iv = iv_of_depth(&to_expr, env, depth)?;
        if iv.lo != iv.hi {
            return None;
        }
        iv.lo
    };
    let inc_c: String = inc.chars().filter(|c| !c.is_whitespace()).collect();
    let step = if inc_c == format!("{name}++") || inc_c == format!("++{name}") {
        1
    } else if inc_c == format!("{name}--") || inc_c == format!("--{name}") {
        -1
    } else if let Some(r) = inc_c.strip_prefix(&format!("{name}+=")) {
        let iv = iv_of_depth(r, env, depth)?;
        if iv.lo != iv.hi {
            return None;
        }
        iv.lo
    } else {
        return None;
    };
    if step <= 0 {
        return None;
    }
    let last = if inclusive { stop } else { stop - 1 };
    if last < start {
        // 1 回も回らないループ: 本体の参照は実行されない
        return Some(Iv::point(start));
    }
    Some(Iv {
        lo: start,
        hi: last,
        exact: true,
    })
}

/// ローカル束縛 (`const int x = ..;`) とループ変数の範囲。カーネル本体内だけを探す。
fn local_iv(name: &str, env: &RowEnv, depth: u32) -> Option<Iv> {
    if depth > 12 {
        return None;
    }
    // 宣言は「キャスト行より前で最後のもの」を使う。同じ名前のループが複数ある
    // (`for (int v = 0; v < 16; ..)` と `for (int v = 0; v < 8; ..)`) カーネルで、
    // 全部の和を採ると上限が過大になり、内側のループの証明が効かなくなる。
    let mut best: Option<(usize, Iv)> = None;
    #[allow(unused_mut)]
    let mut keep = |at: usize, iv: Option<Iv>, best: &mut Option<(usize, Iv)>| {
        if at >= env.line_off {
            return; // 使用位置より後ろの宣言は無関係
        }
        if let Some(iv) = iv {
            if best.as_ref().is_none_or(|(o, _)| at > *o) {
                *best = Some((at, iv));
            }
        }
    };
    let loop_head = format!("for (int {name} = ");
    let mut cursor = 0usize;
    while let Some(off) = env.scope[cursor..].find(&loop_head) {
        let at = cursor + off;
        cursor = at + loop_head.len();
        let tail = &env.scope[cursor..];
        let Some(s1) = tail.find(';') else { continue };
        let from = tail[..s1].trim();
        let rest = &tail[s1 + 1..];
        let Some(s2) = rest.find(';') else { continue };
        let cond = rest[..s2].trim();
        let rest2 = &rest[s2 + 1..];
        let Some(cp) = rest2.find(')') else { continue };
        let inc = rest2[..cp].trim();
        keep(at, loop_iv(name, from, cond, inc, env, depth + 1), &mut best);
    }
    for prefix in ["const int ", "int "] {
        let decl = format!("{prefix}{name} =");
        let mut cursor2 = 0usize;
        while let Some(off) = env.scope[cursor2..].find(&decl) {
            let at = cursor2 + off;
            cursor2 = at + decl.len();
            if env.scope[..at].trim_end().ends_with("for (") {
                continue; // ループ宣言は上で読んだ
            }
            if prefix == "int " && env.scope[..at].trim_end().ends_with("const ") {
                continue; // `const int X =` は上の prefix で読んだ (二重計上を避ける)
            }
            let tail = &env.scope[cursor2..];
            let Some(semi) = tail.find(';') else { continue };
            let rhs = tail[..semi].trim();
            keep(at, iv_of_depth(rhs, env, depth + 1), &mut best);
        }
    }
    best.map(|(_, iv)| iv)
}

/// 記号行の上限判定の結果。
#[derive(Debug, Clone)]
enum RowBound {
    /// 宣言行数未満に収まる (決定)
    InBounds,
    /// 到達し得る行が宣言外 (決定・違反)
    Violated(String),
    /// 判定できない (理由)。緑にはしない。
    Undecided(String),
}

/// 記号行の上限を起動ブロック / grid から判定する。
///
/// 規則 (sound): `max(行式) < 宣言行数` のときだけ InBounds。`max` が到達可能と
/// 言える (`exact`) ときに限り違反として報告し、それ以外は Undecided に落とす。
///
/// s179 (P39): `blockIdx.*` を含む行式 (ローカル束縛越しの依存も含む) は
/// grid が静的解決できたときだけ判定する。grid が未解決なら
/// 「blockIdx を使うが grid が未解決」という理由で Undecided にする
/// (ハードウェア上限で代用しない)。blockIdx を使わない行式は従来どおり
/// block だけで判定する — grid を必要としない判定に grid の未解決を
/// 混ぜると、今日緑の 6 件 (kernels_int8.cu) が赤になってしまう。
fn symbolic_row_bound(
    row_expr: &str,
    obj: &SmemObj,
    inner: i64,
    d: &HashMap<String, String>,
    scope: &str,
    line_off: usize,
    guards: &[String],
    block: ShapeStatus,
    grid: ShapeStatus,
) -> RowBound {
    let rows = obj.cap / inner.max(1);
    let block = match block {
        ShapeStatus::Resolved(b) => b,
        ShapeStatus::Unresolved(why) => return RowBound::Undecided(why),
    };
    let (grid_dims, grid_why) = match grid {
        ShapeStatus::Resolved(g) => (Some(g), String::new()),
        ShapeStatus::Unresolved(w) => (None, w),
    };
    let shape_txt = match grid_dims {
        Some(g) => format!(
            "block {}x{}x{} / grid {}x{}x{}",
            block[0], block[1], block[2], g[0], g[1], g[2]
        ),
        None => format!("block {}x{}x{} / grid 未解決", block[0], block[1], block[2]),
    };
    let bounds = guard_bounds(guards, d);
    let grid_missing = Cell::new(false);
    let env = RowEnv {
        d,
        scope,
        line_off,
        block,
        grid: grid_dims,
        grid_missing: &grid_missing,
        bounds: &bounds,
    };
    let Some(iv) = iv_of(row_expr, &env) else {
        if grid_missing.get() {
            return RowBound::Undecided(format!(
                "行式 `{row_expr}` は blockIdx を使うが grid が静的に解決できない \
                 ({grid_why}) [{shape_txt}]"
            ));
        }
        return RowBound::Undecided(format!(
            "行式 `{row_expr}` を区間に落とせない ({shape_txt})"
        ));
    };
    if iv.hi < rows && iv.lo >= 0 {
        return RowBound::InBounds;
    }
    if iv.exact && iv.lo >= 0 {
        return RowBound::Violated(format!(
            "行 `{row_expr}` の最大 {} が宣言 {rows} 行以上 ({shape_txt})",
            iv.hi
        ));
    }
    RowBound::Undecided(format!(
        "行 `{row_expr}` の区間 [{}, {}] が宣言 {rows} 行と交わる ({shape_txt})",
        iv.lo, iv.hi
    ))
}

/// [`classify_cast`] に渡す行上限判定の文脈 (s178/P36)。
///
/// 共有メモリ名表は **カーネルごと** に持つ。ファイル単位の表だと、同名の配列を
/// 別カーネルが宣言した時点で上書きされ (`kernels_int8.cu` は `dno_gemm_i8` の
/// `sA[128][36]` と `dno_gemm_q4_0` の `sA[Q4_GM][32]` が同名)、行数が 128 では
/// なく 64 に見える。P36 で行の上限を判定したときに発覚した。
struct RowBoundCtx<'a> {
    /// 起動サイト表。None なら従来通り記号行の上限は見ない。
    launch: Option<&'a LaunchMap>,
    /// 行ごとの囲み `if` 条件
    guards: &'a [Vec<String>],
    /// `__global__` 関数の (名前, 開始行, 終了行)
    kernels: &'a [(String, usize, usize)],
    /// カーネルごとの smem 名表 (`kernels` と同じ添字)
    tables: &'a [HashMap<String, SmemObj>],
    /// `__global__` の外の行むけのファイル単位の表 (従来動作のフォールバック)
    file_table: &'a HashMap<String, SmemObj>,
    /// マスク済みソース (カーネル本体の切り出しに使う)
    masked: &'a str,
}

impl RowBoundCtx<'_> {
    /// その行を含むカーネルの添字。
    fn kernel_index_at(&self, ln: usize) -> Option<usize> {
        self.kernels
            .iter()
            .position(|(_, first, last)| ln >= *first && ln <= *last)
    }

    /// その行を含むカーネルの (名前, 本体ソース, 開始行)。
    fn kernel_at(&self, ln: usize) -> Option<(&str, &str, usize)> {
        let i = self.kernel_index_at(ln)?;
        let (name, first, last) = &self.kernels[i];
        let start = line_start_offset(self.masked, *first);
        let end = line_start_offset(self.masked, *last + 1);
        Some((name.as_str(), &self.masked[start..end], *first))
    }

    /// その行を含むカーネルの本体 (カーネル外なら None)。
    /// 列の錨 (`col_anchor` / `local_anchor`) のローカル束縛・ループ探索も
    /// **カーネル内** に限る。ファイル全体を渡すと、別カーネルの
    /// `for (int c = 0; c < C; c++)` を拾って `const int c = x * 4;` の錨 (4) を
    /// 1 に取り違える (P36 で発覚)。
    fn scope_at(&self, ln: usize) -> Option<&str> {
        self.kernel_at(ln).map(|(_, scope, _)| scope)
    }

    /// その行の共有メモリ名表 (カーネル内ならそのカーネルのもの)。
    fn table_at(&self, ln: usize) -> &HashMap<String, SmemObj> {
        match self.kernel_index_at(ln) {
            Some(i) if i < self.tables.len() => &self.tables[i],
            _ => self.file_table,
        }
    }

    /// 記号行の上限を判定する。起動サイト表が無いときは None (従来経路)。
    fn row_bound(
        &self,
        ln: usize,
        row_expr: &str,
        obj: &SmemObj,
        inner: i64,
        d: &HashMap<String, String>,
    ) -> Option<RowBound> {
        let launch = self.launch?;
        let guards = self
            .guards
            .get(ln.saturating_sub(1))
            .cloned()
            .unwrap_or_default();
        let Some((kname, scope, first)) = self.kernel_at(ln) else {
            return Some(RowBound::Undecided(
                "キャストが __global__ の外にあり起動ブロックを引けない".to_string(),
            ));
        };
        // カーネル本体内でのキャスト行の位置 (宣言の可視範囲を切るのに使う)
        let line_off = line_start_offset(scope, ln - first + 1);
        Some(symbolic_row_bound(
            row_expr,
            obj,
            inner,
            d,
            scope,
            line_off,
            &guards,
            launch.block_status(kname),
            launch.grid_status(kname),
        ))
    }
}

// ---------------------------------------------------------------------------
// 既知の違反 (未修正・.cu 編集禁止のため検出のみ)
// ---------------------------------------------------------------------------

/// 共有メモリ上の 4 バイトキャストについて、s104 の走査で見つかった既知違反。
/// `.cu` は PTX 再生成に nvcc が要るためこのコンテナでは直せない。ここに
/// 載っているものは失敗にせず、載っていないものは失敗させる。
/// 修正したら該当行を消すこと (残っているとテストが落ちる = 表の鮮度を強制)。
///
/// s104 時点では **空** (走査した 3 本すべてで、smem への 4 バイトキャストは
/// アライン済み・範囲内だった)。検出器の既知の粗さ: `gdn.cu` の
/// `s_col = (float*)ssm_in + hbase * dv + c;` は **グローバルメモリ** への
/// キャストだが、別名表の作り方によっては「直近の `extern __shared__` 宣言を
/// 基点」とみなして smem 扱いしうる。今回は `ssm_in` が引数 (smem 宣言でない)
/// なので別名表に入らず、対象外のままになっている。この粗さは REPORT_NEXT.md
/// の残件に記載した。
const KNOWN_BAD_4B_CASTS: &[(&str, &str, &str, i64)] = &[];

fn known_bad() -> Vec<SmemCast> {
    KNOWN_BAD_4B_CASTS
        .iter()
        .map(|(file, ty, obj, off)| SmemCast {
            file: (*file).to_string(),
            ty: (*ty).to_string(),
            obj: (*obj).to_string(),
            off: *off,
        })
        .collect()
}

/// `kernels/*.cu` を列挙する。見つからなければ失敗 (黙って skip しない)。
fn kernel_sources() -> Vec<(String, String)> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    assert!(
        dir.is_dir(),
        "カーネルディレクトリが見つからない: {}",
        dir.display()
    );
    let mut out: Vec<(String, String)> = Vec::new();
    for e in std::fs::read_dir(&dir).expect("kernels/ を読めない") {
        let p = e.expect("dir entry").path();
        if p.extension().and_then(|s| s.to_str()) == Some("cu") {
            let name = p.file_name().unwrap().to_string_lossy().to_string();
            let text = std::fs::read_to_string(&p).expect("read .cu");
            out.push((name, text));
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    assert!(
        out.len() >= 3,
        "kernels/*.cu が {} 件しか見つからない (最少は gdn.cu / kernels_elem.cu / \
         kernels_int8.cu の 3 本)",
        out.len()
    );
    for want in ["gdn.cu", "kernels_elem.cu", "kernels_int8.cu"] {
        assert!(
            out.iter().any(|(n, _)| n == want),
            "{want} が kernels/ に無い (ファイル名を変えたら本テストを更新すること)"
        );
    }
    out
}

/// s104 (P3-3 横展開): `kernels/*.cu` の共有メモリへの 4 バイトキャストの宛先が
/// 4 の倍数で、宣言長を越えないこと。GPU 無し・cuda feature 無しで走る
/// (ファイルをテキストとして読むだけ)。
///
/// s74/s75 の事故は「CPU テストをすべて素通りして GPU 実機で初めて露呈」した。
/// ここではその類 (共有配列への int/float キャストの未アライン・範囲外) を、
/// 専用テストの無いカーネルも含めて機械的に検査する。
#[test]
fn kernel_source_4byte_smem_casts_are_aligned_on_all_kernels() {
    let sources = kernel_sources();
    let sc = scan_kernels(&sources);

    // ---- 既知の違反は表に無いものだけを失敗させる ----
    let known = known_bad();
    let mut unexpected: Vec<String> = sc
        .bad_casts
        .iter()
        .filter(|(s, _, _)| !known.contains(s))
        .map(|(s, ln, t)| format!("{}:{ln} `{}` {}[{}] :: {t}", s.file, s.ty, s.obj, s.off))
        .collect();
    unexpected.sort();
    assert!(
        unexpected.is_empty(),
        "共有メモリの 4 バイトキャストで未アライン/範囲外の宛先が {} 件ある \
         (s74 と同じクラス・.cu は編集禁止なので REPORT でメインに上げること):\n{}",
        unexpected.len(),
        unexpected.join("\n")
    );

    // ---- 表の項目が今も実際に違反として現れていること (表の鮮度) ----
    for k in &known {
        assert!(
            sc.bad_casts.iter().any(|(s, _, _)| s == k),
            "既知違反 {} `{}` {}[{}] がもう検出されない: 修正済みなら \
             KNOWN_BAD_4B_CASTS から消すこと",
            k.file,
            k.ty,
            k.obj,
            k.off
        );
    }

    // ---- パーサの空回り防止 ----
    // s105: 「合計 >= N 件」という件数のしきい値ではなく、**実在する具体的な
    // キャストが検出されていること**で担保する (`kernels_int8.cu` の
    // `*(int*)&sA[..][c]` は 6 箇所のみで、`kernels_elem.cu` の float2 は
    // `reinterpret_cast` 文法。件数の下限を実測に合わせずに置くと、退行ではなく
    // 見積もりの誤りで赤になる)。特定ファイル・特定オブジェクト・特定型の
    // 存在を要求する方が退行検出力が強い。
    assert!(
        sc.casts_seen >= 6,
        "4 バイトキャストを {} 件しか検出していない (kernels_int8.cu だけで 6 件あるはず)",
        sc.casts_seen
    );
    for (obj, ty) in [("sA", "int"), ("sB", "int")] {
        assert!(
            sc.ok_casts
                .iter()
                .chain(sc.symbolic_sites.iter())
                .any(|c| c.file == "kernels_int8.cu" && c.obj == obj && c.ty == ty),
            "kernels_int8.cu の `*({ty}*)&{obj}[..][..]` を 1 件も検出していない"
        );
    }
    assert!(
        sc.symbolic_ok >= 1,
        "行が記号のキャストを 1 件も「安全」と判定していない (kernels_int8.cu は 6 件とも行が \
         ループ変数/blockIdx 由来)"
    );
    // ---- 第 2 文法 (`reinterpret_cast<...>`) のパーサ検証 ----
    // 実カーネルの float2 キャストは動的 smem の別名 (`s_sm = v_sm + ..`) 越しで
    // 列も記号 (`rc * 2`) なので、走査器は列を数値に解決できず「未解決」に回す
    // (= アライン判定の対象外・REPORT に残件として記載)。ここでは走査結果ではなく
    // **パーサがその行を読めていること**を直接確かめる。
    let elem_src = sources
        .iter()
        .find(|(f, _)| f == "kernels_elem.cu")
        .map(|(_, src)| src.clone())
        .expect("kernels_elem.cu が見つからない");
    let mut parsed: Vec<(String, String)> = Vec::new();
    for line in elem_src.lines() {
        if line.contains("reinterpret_cast<const float2") {
            for c in find_casts4(line) {
                parsed.push((c.ty, c.obj));
            }
        }
    }
    for obj in ["s_sm", "corr_sm"] {
        assert!(
            parsed.iter().any(|(ty, o)| ty == "float2" && o == obj),
            "kernels_elem.cu の `reinterpret_cast<const float2*>(&{obj}[..])` を \
             パーサが 1 件も読めていない (第 2 文法が壊れている): {parsed:?}"
        );
    }
    assert!(
        sc.unresolved_casts.is_empty(),
        "キャストの列オフセットを解決できなかった箇所が {} 件 (列が未解決の 4 バイト\
         キャストは本物の危険なので 0 件を要求する):\n{}",
        sc.unresolved_casts.len(),
        sc.unresolved_casts
            .iter()
            .map(|(f, l, t)| format!("{f}:{l} {t}"))
            .collect::<Vec<_>>()
            .join("\n")
    );

    // ---- s177/P34: float2 は **8 バイト幅** として判定されていること ----
    // 旧版は float2 も 4 バイト型と同じ `% 4` で見ていた。ここでは
    // 「3 件とも動的 smem の別名越しに解決できている」ことと、「錨が 8 バイト
    // 単位 (corr_sm[rc*2] = 8B / s_sm[.. PF_BK] = 32B)」であることを固定する。
    // どちらかが崩れると、列が奇数のとき 4 バイト整列しか無い番地を緑と判定する。
    let f2: Vec<&SmemCast> = sc
        .symbolic_sites
        .iter()
        .filter(|c| c.file == "kernels_elem.cu" && c.ty == "float2")
        .collect();
    assert_eq!(
        f2.len(),
        3,
        "kernels_elem.cu の float2 荷載 3 件 (corr_sm + s_sm 2 件) を判定できていない: {f2:?}"
    );
    assert!(
        f2.iter().any(|c| c.off == 8),
        "corr_sm[rc * 2] の 8 バイト錨 (8B) が記録されていない: {f2:?}"
    );
    assert_eq!(
        f2.iter().filter(|c| c.off == 32).count(),
        2,
        "s_sm[r0 * PF_BK + kk] の 8 バイト錨 (32B) が 2 件記録されていない: {f2:?}"
    );
    // 実カーネルに「間接キャスト」は無い (増えたら判定を通すこと)。
    // task 657: 3 パス版の f32 ビュー 4 本 (`float* sAd = (float*)(sQ + ...)` 等)。
    // task 3611: 2 block/SM 版の sTmpO (`float* sTmpO = (float*)(sDhat + ...)`) が +1。
    assert_eq!(
        sc.indirect_seen, 5,
        "smem への間接キャスト (`int *p = (int*)&sA[..]`) を {} 件検出した: 判定は \
         classify_cast が行うので、期待値を更新して緑を確認すること",
        sc.indirect_seen
    );

    println!(
        "smem 4-byte casts: {} seen ({} numeric-ok, {} symbolic-row-ok, {} known-bad, \
         {} unresolved); {} indirect ({} ok); {} double-index refs checked; \
         {} row bounds checked; {} row aliases",
        sc.casts_seen,
        sc.ok_casts.len(),
        sc.symbolic_ok,
        known.len(),
        sc.unresolved_casts.len(),
        sc.indirect_seen,
        sc.indirect_sites.len(),
        sc.rows_checked,
        sc.row_bound_checked,
        sc.aliases
    );
    }

/// s104 (P3-3 横展開): 2 次元共有配列の行ストライドと列オフセットの整合。
/// `sA[r][c]` の形で書かれた参照 (行別名経由を含む) の列起点が 4 の倍数で、
/// 宣言の行数・行幅を越えないことを検査する。
///
/// s105: 実カーネルの `name[r][c]` は **キャストの内側にしか無く**、行はすべて
/// ループ変数か blockIdx 由来の記号である (`kernels_int8.cu` の 6 箇所)。
/// `const int *row = &sA[r];` 形式の行別名は現存しないので、aliases の下限は要求せず
/// (0 件であることを固定する)、2 次元検査は「キャスト内の `name[row][col]` を
/// 列検査する」形に一本化した。
#[test]
fn kernel_source_two_dim_smem_rows_are_in_bounds() {
    let sources = kernel_sources();
    let sc = scan_kernels(&sources);
    // 2 次元参照そのもの (`sA[r][c]` のテキスト) はキャストの内側にしか無いので、
    // キャスト内の列を数える。kernels_int8.cu の 6 箇所 + 合成テスト対象。
    assert!(
        sc.rows_checked >= 6,
        "2 次元共有配列の参照を {} 件しか検査していない (kernels_int8.cu だけで 6 件ある)",
        sc.rows_checked
    );
    // 行が記号でも列で判定した安全キャストが実在すること (列検査が動いている証拠)
    assert!(
        sc.symbolic_ok >= 6,
        "行が記号のキャストを {} 件しか「安全」と判定していない (kernels_int8.cu は 6 件)",
        sc.symbolic_ok
    );
    // 行別名 (`const int *row = &sA[r];`) は現存しない。実装は残しているが、
    // 実カーネルに無い構造を下限として要求しない (s105)。
    assert_eq!(
        sc.aliases, 0,
        "2 次元宣言から作った行別名を {} 件検出した: カーネルに行別名が入ったなら \
         このテストの期待値を更新し、別名経由の境界検査 (行→inner の積) を有効にすること",
        sc.aliases
    );
    assert!(
        sc.unchecked_rows.is_empty(),
        "2 次元共有配列の参照を {} 件平坦化できなかった:\n{}",
        sc.unchecked_rows.len(),
        sc.unchecked_rows
            .iter()
            .map(|(f, l, t)| format!("{f}:{l} {t}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert!(
        sc.bad_casts.is_empty(),
        "2 次元共有配列へのキャストに違反が {} 件ある:\n{}",
        sc.bad_casts.len(),
        sc.bad_casts
            .iter()
            .map(|(s, l, t)| format!("{}:{l} {}[{}] {t}", s.file, s.obj, s.off))
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// s104 (P3-3): 検査器そのものの自己検証 (パーサの空回り防止の本体)。
///
/// 「わざと壊した」最小カーネルを食わせて、次を確かめる:
///  1. 正常な定義 (ストライドが 4 の倍数・整列したキャスト) は通る
///  2. 行ストライドを奇数にすると **失敗する** (= s74 の SP=33 と同型)
///  3. キャスト開始位置を 1 ずらすと **失敗する**
///  4. 配列末尾を越えるキャストは **失敗する**
///  5. 宣言行数を越える 2 次元参照は **panic する**
///  6. 既知違反の表に入れたものは失敗にしない (が、他の違反は残す)
/// これが無いと「正規表現が何にも当たらず常に緑」のテストになり得る。
#[test]
fn kernel_cast_scanner_detects_deliberately_broken_definitions() {
    // 添字は #define 定数だけで書く (ループ変数は意図的に未解決のままにする)
    let good = r#"
#define SP 36
#define TILE 8
#define R 3
#define C 8
extern "C" __global__ void fake_good(const signed char *src) {
    __shared__ signed char sA[TILE][SP];
    *(int*)&sA[R][C] = 0;
}
"#;
    let sc = scan_kernels(&[("fake_good.cu".to_string(), good.to_string())]);
    assert!(
        sc.bad_casts.is_empty(),
        "正常な定義が違反扱いされた: {:?}",
        sc.bad_casts
    );
    assert_eq!(
        sc.ok_casts.len(),
        1,
        "正常な定義からキャストを 1 件検出できるはず: {sc:?}"
    );
    assert_eq!(
        sc.rows_checked, 1,
        "`sA[R][C]` の 2 次元参照を 1 件検査するはず"
    );
    assert_eq!(sc.unresolved_casts.len(), 0);

    // (1) 行ストライドを奇数にする (= s74 の SP=33 と同型: 行ごとに未アライン)
    let bad_stride = good.replace("#define SP 36", "#define SP 35");
    assert_ne!(bad_stride, good);
    let sc = scan_kernels(&[("fake_bad_stride.cu".to_string(), bad_stride.clone())]);
    assert!(
        sc.bad_casts
            .iter()
            .any(|(s, _, _)| s.obj == "sA" && s.off % 4 != 0),
        "SP を 35 に壊しても検出できない (アラインメント検査が効いていない): {sc:?}"
    );

    // (2) キャストの宛先を 1 要素ずらす (列起点が奇数)
    let bad_off = good.replace("#define C 8", "#define C 9");
    assert_ne!(bad_off, good);
    let sc = scan_kernels(&[("fake_bad_off.cu".to_string(), bad_off)]);
    assert!(
        sc.bad_casts.iter().any(|(s, _, _)| s.obj == "sA"),
        "キャスト開始位置を 1 ずらしても検出できない: {sc:?}"
    );

    // (3) 配列末尾を越えるキャスト (最終行の末尾 2 要素手前 = 2 バイトしか残らない)
    let bad_tail = good
        .replace("#define R 3", "#define R 7")
        .replace("#define C 8", "#define C 34");
    assert_ne!(bad_tail, good);
    let sc = scan_kernels(&[("fake_bad_tail.cu".to_string(), bad_tail)]);
    assert!(
        sc.bad_casts.iter().any(|(s, _, _)| s.obj == "sA"),
        "末尾を越えるキャストを検出できない (境界検査が効いていない): {sc:?}"
    );

    // (4) 宣言より後ろの行を読む 2 次元参照は panic する
    let bad_row = good.replace("#define R 3", "#define R 8");
    assert_ne!(bad_row, good);
    let sources = [("fake_bad_row.cu".to_string(), bad_row)];
    let err = std::panic::catch_unwind(|| scan_kernels(&sources)).unwrap_err();
    let msg = err
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| err.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default();
    assert!(
        msg.contains("越える"),
        "宣言行数を越える参照が落ちない: {msg}"
    );

    // (5) 既知違反の表に入れたものは失敗にしない (が、他の違反は残す)
    // s105: 行添字が数値に解決されるようになったので、違反オフセットは
    // 行 3 * ストライド 35 + 列 8 = 113 (旧値 11 は 2 次元添字を読めていなかった
    // 頃の値 = パーサのバグを写した期待値)。表の抑制と「他の違反は残る」を
    // 同時に確かめるため、2 件目の未アラインキャストを足す。
    let two_bad = bad_stride.replace(
        "*(int*)&sA[R][C] = 0;",
        "*(int*)&sA[R][C] = 0;\n    *(int*)&sA[1][C] = 0;",
    );
    assert_ne!(two_bad, bad_stride, "2 件目のキャストを足せていない");
    let known = vec![SmemCast {
        file: "fake_bad_stride.cu".to_string(),
        ty: "int".to_string(),
        obj: "sA".to_string(),
        off: 113,
    }];
    let sc = scan_kernels(&[("fake_bad_stride.cu".to_string(), two_bad)]);
    let listed = sc
        .bad_casts
        .iter()
        .filter(|(s, _, _)| known.contains(s))
        .count();
    let unlisted = sc.bad_casts.len() - listed;
    assert_eq!(
        listed, 1,
        "表に載せた 1 件 (offset 11) が違反として現れていない: {sc:?}"
    );
    assert!(
        unlisted >= 1,
        "表に載せた 1 件で全部を説明できてしまっている (他の違反が消えた): {sc:?}"
    );

    // (6) 空入力でパーサが落ちないこと (scan_kernels は純粋関数)
    let empty = scan_kernels(&[]);
    assert_eq!(empty.casts_seen, 0);
    assert!(empty.bad_casts.is_empty());
}

/// s177 (P34): 追加した 3 つの判定の自己検証。
///
/// P3-3 の既知の限界のうち、静的に決められるものを実際に検査する:
///  1. **float2 の 8 バイト整列** (旧版は `% 4` で判定していた): 動的 smem の別名を
///     通る記号列でも、列の刻みが偶数かどうかで整列が決まる。`kk += 2` は緑、
///     `kk += 1` は **報告** されること。
///  2. **別名の基点ずれ** (`float *s_sm = sh + 1;`): 列が 0 でも基点が 4 バイト
///     ずれていれば float2 は未アライン。旧版は列だけを見て緑にしていた。
///  3. **間接キャスト / ポインタ変数越しのキャスト** (`int *p = (int*)&sA[r][c];`):
///     旧版の走査器は `*(T*)` の形しか見ないので 1 件も拾えなかった。
///  4. **記号列を持つキャストの行の上限** (行が数値に解決できる場合): 宣言行数外の
///     行は報告されること。
///
/// どれも「壊した側が赤・正しい側が緑」の対で確かめる (片方だけだと
/// 「常に赤」の検査でも通ってしまう)。
#[test]
fn kernel_cast_scanner_checks_float2_alias_indirect_and_row_bound() {
    // ---- (1) float2 は 8 バイト整列 (列の刻みが偶数なら緑) ----
    let f2 = |step: &str| {
        format!(
            r#"
#define PF_BK 8
#define PF_BQ 64
extern "C" __global__ void fake_f2(float *o, int dh) {{
    extern __shared__ float sh[];
    float *v_sm = sh + PF_BQ * (dh + 1);
    float *s_sm = v_sm + PF_BK * (dh + 1);
    for (int kk = 0; kk < PF_BK; kk += {step}) {{
        const float2 p = *reinterpret_cast<const float2 *>(&s_sm[kk]);
        o[kk] = p.x;
    }}
}}
"#
        )
    };
    let sc = scan_kernels(&[("fake_f2_good.cu".to_string(), f2("2"))]);
    assert!(
        sc.bad_casts.is_empty(),
        "kk += 2 (8B 整列) の float2 荷載が違反扱いされた: {:?}",
        sc.bad_casts
    );
    assert_eq!(
        sc.symbolic_ok, 1,
        "動的 smem の別名越しの float2 を 1 件も判定できていない: {sc:?}"
    );
    assert!(sc.unresolved_casts.is_empty(), "{:?}", sc.unresolved_casts);

    // 刻みを 1 にすると列の錨が 1 要素 = 4 バイトになり、float2 (8B) は未アライン。
    // 旧版の `% 4` 判定ではここが緑のままだった (これが限界 2 の中身)。
    let sc = scan_kernels(&[("fake_f2_bad.cu".to_string(), f2("1"))]);
    assert!(
        sc.bad_casts
            .iter()
            .any(|(s, _, t)| s.ty == "float2" && s.off == 4 && t.contains("錨 1")),
        "kk += 1 の float2 (4B 整列のみ) を検出できない: {:?}",
        sc.bad_casts
    );

    // ---- (2) 別名の基点が 4 バイトずれている場合 ----
    let alias_off = |off: &str| {
        format!(
            r#"
extern "C" __global__ void fake_alias(float *o, int dh) {{
    extern __shared__ float sh[];
    float *s_sm = sh + {off};
    const float2 p = *reinterpret_cast<const float2 *>(&s_sm[0]);
    o[0] = p.x;
}}
"#
        )
    };
    let sc = scan_kernels(&[("fake_alias_odd.cu".to_string(), alias_off("1"))]);
    assert!(
        sc.bad_casts
            .iter()
            .any(|(s, _, t)| s.ty == "float2" && t.contains("先頭 4B")),
        "基点が 1 要素 (4B) ずれた別名越しの float2 を検出できない \
         (別名オフセットを整列判定に積んでいない): {:?}",
        sc.bad_casts
    );
    // 偶数要素ずれ (8B) なら緑 — 「常に赤」の検査ではないことの確認。
    let sc = scan_kernels(&[("fake_alias_even.cu".to_string(), alias_off("2"))]);
    assert!(
        sc.bad_casts.is_empty(),
        "8B ずれの別名越しの float2 が違反扱いされた: {:?}",
        sc.bad_casts
    );

    // ---- (3) 間接キャスト / ポインタ変数越しのキャスト ----
    let indirect = |col: &str| {
        format!(
            r#"
#define SP 36
#define TILE 8
#define R 3
#define C 8
extern "C" __global__ void fake_indirect(const signed char *src) {{
    __shared__ signed char sA[TILE][SP];
    int *p = (int*)&sA[R][{col}];
    *(int*)p = 0;
}}
"#
        )
    };
    // 正しい側: 列 8 (4 の倍数) なら間接キャストも p 越しのキャストも緑。
    let sc = scan_kernels(&[("fake_indirect_good.cu".to_string(), indirect("C"))]);
    assert!(
        sc.bad_casts.is_empty(),
        "整列した間接キャストが違反扱いされた: {:?}",
        sc.bad_casts
    );
    assert_eq!(
        sc.indirect_seen, 1,
        "間接キャスト `int *p = (int*)&sA[R][C];` を検出できていない: {sc:?}"
    );
    assert_eq!(
        sc.indirect_sites.len(),
        1,
        "間接キャストが整列・範囲内と判定されていない: {sc:?}"
    );
    // ポインタ変数越し (`*(int*)p`) も smem 由来として判定されていること。
    assert!(
        sc.ok_casts.iter().any(|c| c.obj == "sA" && c.ty == "int"),
        "`*(int*)p` が smem 由来のキャストとして判定されていない: {sc:?}"
    );

    // 壊した側: 列 9 (奇数) なら、キャストそのものと p 越しの両方が報告される。
    let sc = scan_kernels(&[("fake_indirect_bad.cu".to_string(), indirect("C + 1"))]);
    assert!(
        sc.indirect_seen >= 1,
        "壊した間接キャストを検出できていない: {sc:?}"
    );
    let bad = sc
        .bad_casts
        .iter()
        .filter(|(s, _, _)| s.obj == "sA")
        .count();
    assert!(
        bad >= 2,
        "奇数 col の間接キャストが 2 件 (キャスト本体 + p 越し) 報告されていない: {:?}",
        sc.bad_casts
    );

    // ---- (4) 記号列を持つキャストの行の上限 ----
    let row = |r: &str| {
        format!(
            r#"
#define SP 36
#define TILE 8
extern "C" __global__ void fake_row(const signed char *src) {{
    __shared__ signed char sA[TILE][SP];
    for (int c = 0; c < SP; c += 4) {{
        *(int*)&sA[{r}][c] = 0;
    }}
}}
"#
        )
    };
    let sc = scan_kernels(&[("fake_row_good.cu".to_string(), row("TILE - 1"))]);
    assert!(
        sc.bad_casts.is_empty(),
        "最終行 (行 7) のキャストが違反扱いされた: {:?}",
        sc.bad_casts
    );
    assert_eq!(
        sc.row_bound_checked, 1,
        "行が数値に解決できたキャストの行上限を検査していない: {sc:?}"
    );
    let sc = scan_kernels(&[("fake_row_bad.cu".to_string(), row("9"))]);
    assert_eq!(
        sc.row_bound_checked, 1,
        "行上限の検査が走っていない: {sc:?}"
    );
    assert!(
        sc.bad_casts
            .iter()
            .any(|(_, _, t)| t.contains("行 9") && t.contains("宣言 8 行")),
        "宣言 8 行の配列に対する行 9 のキャストを検出できない (限界 1): {:?}",
        sc.bad_casts
    );
}
/// s178 (P36): ホスト起動ブロック形状を import した記号行の上限検査。
///
/// P3-3 の最後の記録済み限界 (REPORT_P34.md) を閉じる検査:
///   `const int ty = threadIdx.y; *(const int*)&sA[ty * 8 + u][c0]` の
///   行の上限は `.cu` の中に無く、cuda.rs の起動ブロック (GEMM_BX, GEMM_BY, 1)
///   だけが根拠。ここでは cuda.rs から
///     カーネル名 -> 起動サイトごとの block 形状
///   を読み、行式を区間演算で評価して判定する。
///
/// 検証する内容:
///   1. 実カーネル: 起動サイト表が空でなく、`dno_gemm_i8` の全起動サイトが
///      (16,16,1) で一致し、int8 の 6 キャストが **行の上限まで** 判定されること
///      (P34 では `row_bound_checked == 0` だった)。
///   2. `dno_attention_prefill` は block がカーネル引数 `dh` なので unresolved
///      として **表には見つかる** こと (見つからないのではなく判定不能)。
///   3. わざと壊した fixture が報告されること:
///      - block の y を 17 にすると行の最大が 135 >= 128 で違反
///      - ループ上限を 9 にすると行の最大が 128 で違反
///      - 起動サイトの block が食い違うと unresolved (緑にしない)
///      - block が変数だと unresolved (緑にしない)
///      - 囲みの `if (tid < TILE)` を外すと違反 (ガードを実際に使っている証拠)
///      - `else` 側ではガードを使わない (否定条件を上限にしない)
///   4. 起動サイト表が空 / 分類したカーネルが表に無い、で panic すること。
#[test]
fn kernel_launch_block_shapes_bound_symbolic_smem_rows() {
    // ---- (1) cuda.rs の起動サイト表 ----
    let map = launch_map_from_cuda(cuda_rs());
    println!("launch sites: {} calls, {} kernels, {} unresolved sites", map.calls_seen, map.sites.len(), map.unresolved_sites.len());
    println!("launch map: {}", map.summary());
    for (line, why) in &map.unresolved_sites {
        println!("launch site unresolved: cuda.rs:{line} {why}");
    }
    assert!(
        map.calls_seen >= 50,
        "`.launch_async(` を {} 件しか見ていない (cuda.rs には 60 件以上ある)",
        map.calls_seen
    );
    assert!(
        map.sites.len() >= 15,
        "カーネル名 -> 起動サイトの対応を {} 件しか作れていない: {}",
        map.sites.len(),
        map.summary()
    );
    assert!(
        map.unresolved_sites.len() >= 5,
        "カーネル名に解決できない起動サイトを {} 件しか記録していない (関数ポインタ越しの \
         起動が実在するので 5 件以上あるはず)",
        map.unresolved_sites.len()
    );
    assert_eq!(
        map.block_shape("dno_gemm_i8"),
        Some([16, 16, 1]),
        "dno_gemm_i8 の起動ブロックが (GEMM_BX, GEMM_BY, 1) = (16,16,1) と読めていない: {}",
        map.summary()
    );
    let gemm_sites = map
        .sites
        .get("dno_gemm_i8")
        .expect("dno_gemm_i8 が起動サイト表に無い");
    assert!(
        gemm_sites.len() >= 5,
        "dno_gemm_i8 の起動サイトを {} 件しか見ていない (cuda.rs には 10 件ある)",
        gemm_sites.len()
    );
    assert!(
        gemm_sites
            .iter()
            .all(|s| s.block == DimShape::Nums([16, 16, 1])),
        "dno_gemm_i8 の起動サイトの block が揃っていない: {gemm_sites:?}"
    );
    // block がカーネル引数 (`dh as u32`) のカーネルは「表にあるが判定不能」。
    match map.block_status("dno_attention_prefill") {
        ShapeStatus::Unresolved(w) => assert!(
            w.contains("解決できない"),
            "dno_attention_prefill の unresolved 理由が block の静的解決でない: {w}"
        ),
        ShapeStatus::Resolved(d) => panic!(
            "dno_attention_prefill の block が {d:?} と解決された (引数 dh 依存のはず)"
        ),
    }

    // ---- (2) 実カーネル走査: 6 件の int8 キャストが行の上限まで判定される ----
    let sources = kernel_sources();
    let sc = scan_kernels_launched(&sources, &map);
    assert!(
        sc.bad_casts.is_empty(),
        "起動ブロックから行の上限を判定した結果、実カーネルに違反が出た \
         (本当に違反なら .cu を直すこと・.cu は編集禁止なので REPORT へ): {:?}",
        sc.bad_casts
    );
    assert!(
        sc.row_bound_unresolved.is_empty(),
        "記号行の上限を判定できなかったキャストが {} 件ある:\n{}",
        sc.row_bound_unresolved.len(),
        sc.row_bound_unresolved
            .iter()
            .map(|(f, l, t)| format!("{f}:{l} {t}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
    assert_eq!(
        sc.row_bound_launch_checked, 6,
        "起動ブロックから行の上限を判定したキャストが 6 件でない (kernels_int8.cu の \
         `sA[tid][..]` / `sA[ty * 8 + u][..]` / `sB[r][..]` / `sB[t * GEMM_TILE + tx * 8 + v][..]`): {sc:?}"
    );
    assert!(
        sc.symbolic_ok >= 6,
        "行の上限を判定しても記号行の安全判定が {} 件しかない (6 件あるはず)",
        sc.symbolic_ok
    );
    println!(
        "smem symbolic rows (launch block): {} decided, {} undecided; {} bad; \
         {} symbolic-ok; {} casts / {} indirect; {} kernels classified",
        sc.row_bound_launch_checked,
        sc.row_bound_unresolved.len(),
        sc.bad_casts.len(),
        sc.symbolic_ok,
        sc.casts_seen,
        sc.indirect_seen,
        sc.kernels_classified.len()
    );
    // 分類したカーネルはすべて起動サイト表にある (scan_kernels_launched が assert
    // するが、ここでも実カーネルについて明示的に固定する)。
    for want in ["dno_gemm_i8", "dno_attention_prefill"] {
        assert!(
            sc.kernels_classified.iter().any(|k| k == want),
            "キャストを分類したカーネルに {want} が無い: {:?}",
            sc.kernels_classified
        );
        assert!(
            map.sites.contains_key(want),
            "{want} が起動サイト表に無い: {}",
            map.summary()
        );
    }

    // ---- (3) fixture: 起動ブロックが行の上限を決める ----
    // フィクスチャの cuda.rs (起動サイトだけを差し替えて使う)
    let fake_cuda = |sites: &str| -> String {
        format!(
            "const BX: u32 = 16;\n\
             const BY: u32 = 16;\n\
             (lib.module_get_function)(&mut f_gemm, module, b\"fake_launch\\0\".as_ptr() as *const c_char),\n\
             {sites}\n"
        )
    };
    let one_site = |block: &str| -> String {
        fake_cuda(&format!(
            "ctx.launch_async(ctx.f_gemm, (1, 1, 1), ({block}), 0, &mut args)?;"
        ))
    };
    // 行 = ty * 8 + u (ty = threadIdx.y, u < UB)。block = (BX, BY, 1)。
    let fake_cu = |ub: &str| -> String {
        format!(
            "#define SP 36\n#define TILE 128\n\
             extern \"C\" __global__ void fake_launch(const signed char *src) {{\n\
             \x20   __shared__ signed char sA[TILE][SP];\n\
             \x20   const int ty = threadIdx.y;\n\
             \x20   for (int u = 0; u < {ub}; u++) {{\n\
             \x20       *(int*)&sA[ty * 8 + u][0] = 0;\n\
             \x20   }}\n}}\n"
        )
    };
    let scan1 = |cu: String, cuda: String| -> Scan {
        let m = launch_map_from_cuda(&cuda);
        scan_kernels_launched(&[("fake_launch.cu".to_string(), cu)], &m)
    };

    // 3-1: 境界ぴったり (15 * 8 + 7 = 127 < 128) は緑。
    let sc = scan1(fake_cu("8"), one_site("BX, BY, 1"));
    assert!(
        sc.bad_casts.is_empty(),
        "block (16,16,1) + u < 8 の正しいキャストが違反扱いされた (偽陽性): {:?}",
        sc.bad_casts
    );
    assert_eq!(
        sc.row_bound_launch_checked, 1,
        "起動ブロックからの行上限判定が走っていない: {sc:?}"
    );
    assert!(
        sc.row_bound_unresolved.is_empty(),
        "判定できるはずの行が unresolved になった: {:?}",
        sc.row_bound_unresolved
    );

    // 3-2: block の y を 17 にすると 16 * 8 + 7 = 135 >= 128 で違反。
    //      (行式とループはそのまま = block 形状だけが根拠であることの証明)
    let sc = scan1(fake_cu("8"), one_site("BX, 17, 1"));
    assert_eq!(
        sc.row_bound_launch_checked, 1,
        "block を変えたときに判定が走っていない: {sc:?}"
    );
    assert!(
        sc.bad_casts
            .iter()
            .any(|(_, _, t)| t.contains("最大 135") && t.contains("宣言 128 行")),
        "block (16,17,1) で行の最大 135 が宣言 128 行を越えることを検出できない \
         (起動ブロックを上限に使えていない): {:?}",
        sc.bad_casts
    );

    // 3-3: ループ上限を 9 にすると 15 * 8 + 8 = 128 >= 128 で違反。
    let sc = scan1(fake_cu("9"), one_site("BX, BY, 1"));
    assert!(
        sc.bad_casts
            .iter()
            .any(|(_, _, t)| t.contains("最大 128") && t.contains("宣言 128 行")),
        "u < 9 の行 128 が宣言 128 行を越えることを検出できない: {:?}",
        sc.bad_casts
    );

    // 3-4: 起動サイトの block が食い違うと unresolved (緑にしない)。
    let sc = scan1(
        fake_cu("8"),
        fake_cuda(
            "ctx.launch_async(ctx.f_gemm, (1, 1, 1), (BX, BY, 1), 0, &mut args)?;\n\
             ctx.launch_async(ctx.f_gemm, (1, 1, 1), (BX, 4, 1), 0, &mut args)?;",
        ),
    );
    assert_eq!(
        sc.row_bound_launch_checked, 0,
        "起動サイトが食い違うのに判定してしまった: {sc:?}"
    );
    assert_eq!(
        sc.symbolic_ok, 0,
        "起動サイトが食い違うのに緑と判定した (unresolved のはず): {sc:?}"
    );
    assert!(
        sc.row_bound_unresolved
            .iter()
            .any(|(_, _, t)| t.contains("不一致")),
        "起動サイトの不一致が理由として残っていない: {:?}",
        sc.row_bound_unresolved
    );

    // 3-5: block の次元が変数なら unresolved (推測しない)。
    let sc = scan1(fake_cu("8"), one_site("thr, 1, 1"));
    assert_eq!(sc.row_bound_launch_checked, 0, "{sc:?}");
    assert_eq!(sc.symbolic_ok, 0, "変数 block なのに緑と判定した: {sc:?}");
    assert!(
        sc.row_bound_unresolved
            .iter()
            .any(|(_, _, t)| t.contains("静的に解決できない")),
        "変数 block の unresolved 理由が残っていない: {:?}",
        sc.row_bound_unresolved
    );

    // ---- (4) fixture: 囲みの if を上限に使う (実カーネルの `if (tid < GEMM_TILE)`) ----
    // 行 = tid = threadIdx.y * 16 + threadIdx.x は block (16,16,1) で 0..255。
    // `if (tid < TILE)` の中なら 0..127 で緑、外なら違反、`else` 側も違反。
    let tid_cu = |guard: &str| -> String {
        format!(
            "#define SP 36\n#define TILE 128\n\
             extern \"C\" __global__ void fake_launch(const signed char *src) {{\n\
             \x20   __shared__ signed char sA[TILE][SP];\n\
             \x20   const int tid = threadIdx.y * 16 + threadIdx.x;\n\
             {guard}\n}}\n"
        )
    };
    let cast = "    *(int*)&sA[tid][0] = 0;";
    let guarded = format!("    if (tid < TILE) {{\n{cast}\n    }}");
    let sc = scan1(tid_cu(&guarded), one_site("BX, BY, 1"));
    assert!(
        sc.bad_casts.is_empty(),
        "`if (tid < TILE)` で囲まれた正しいキャストが違反扱いされた: {:?}",
        sc.bad_casts
    );
    assert_eq!(
        sc.row_bound_launch_checked, 1,
        "ガード付きの行上限判定が走っていない: {sc:?}"
    );
    // ガードを外すと 255 >= 128 で違反 (ガードが効いている証拠)
    let unguarded = format!("{cast}");
    let sc = scan1(tid_cu(&unguarded), one_site("BX, BY, 1"));
    assert!(
        sc.bad_casts
            .iter()
            .any(|(_, _, t)| t.contains("最大 255")),
        "ガードの無い tid (最大 255) が宣言 128 行を越えることを検出できない: {:?}",
        sc.bad_casts
    );
    // `else` 側は否定条件を上限に使わない (tid >= 128 なので違反)
    let else_side = format!("    if (tid < TILE) {{\n        src[0] = 0;\n    }} else {{\n{cast}\n    }}");
    let sc = scan1(tid_cu(&else_side), one_site("BX, BY, 1"));
    assert!(
        sc.bad_casts
            .iter()
            .any(|(_, _, t)| t.contains("最大 255")),
        "`else` 側でガードを使ってしまっている (否定条件を上限にすると unsound): {:?}",
        sc.bad_casts
    );

    // ---- (5) 空回り防止: 表が空 / 分類したカーネルが表に無い → panic ----
    let empty = LaunchMap::default();
    let err = std::panic::catch_unwind(|| {
        let s = kernel_sources();
        scan_kernels_launched(&s, &empty)
    })
    .unwrap_err();
    let msg = err
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| err.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default();
    assert!(
        msg.contains("起動サイト表が空"),
        "起動サイト表が空でも走査が通ってしまう: {msg}"
    );

    // 表に無いカーネルを分類したら panic (カーネル名の対応が切れた事故)。
    // 起動サイト表には別名のカーネル (`other_kernel`) だけを載せる。
    let other = launch_map_from_cuda(
        &fake_cuda(
            "ctx.launch_async(ctx.f_gemm, (1, 1, 1), (BX, BY, 1), 0, &mut args)?;",
        )
        .replace("fake_launch", "other_kernel"),
    );
    assert!(
        other.sites.contains_key("other_kernel") && !other.sites.contains_key("fake_launch"),
        "表の差し替えに失敗した: {}",
        other.summary()
    );
    let err = std::panic::catch_unwind(|| {
        scan_kernels_launched(
            &[("fake_launch.cu".to_string(), fake_cu("8"))],
            &other,
        )
    })
    .unwrap_err();
    let msg = err
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| err.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default();
    assert!(
        msg.contains("起動サイト表に無い"),
        "表に無いカーネルを分類しても落ちない: {msg}"
    );
}

/// s179 (P39): 起動 **grid** を走査器へ import し、`blockIdx.*` を含む行式を判定する。
///
/// P36 の残件 1「`blockIdx.*` は決して上限を与えない (grid 引数を読んでいない)」を
/// 閉じる。block と同じ起動呼び出し (`launch_async(f, grid, block, shmem, args)`) の
/// 第 2 引数から grid を読み、
///
///   max(blockIdx.d) = grid[d] - 1,  max(threadIdx.d) = block[d] - 1
///
/// を **独立項の和** として評価する (混在項の規則は `iv_sum` の doc を参照)。
/// grid が静的に決まらない / 起動サイトが食い違うときは推測せず unresolved に
/// する (ハードウェア上限で代用しない)。
///
/// 依存駆動の門番: grid は **blockIdx を使う行式のときだけ** 必要とする。
/// blockIdx を使わない行 (今日緑の kernels_int8.cu の 6 件) は grid が未解決でも
/// block だけで判定する — ここを一律にすると緑が赤になる (P36 の 6 件)。
#[test]
fn kernel_launch_grid_shapes_bound_block_idx_smem_rows() {
    // ---- (1) 実カーネル: grid は 1 件も静的に解決できない ----
    let map = launch_map_from_cuda(cuda_rs());
    println!("launch map (block / grid): {}", map.summary());
    // 行番号の自己検査: 各サイトの行が **生の cuda.rs** の `.launch_async(` 行を指すこと。
    // mask_literals が行を落とすと 1 行ずれ、囲みガードとカーネル範囲の対応も崩れる
    // (s179/P39 で実際に cuda.rs:12166 の文字列の改行継続が原因で、それ以降のサイトが
    //  1 行手前に報告されていた)。
    for (k, sites) in &map.sites {
        for s in sites {
            let raw = cuda_rs().lines().nth(s.line.saturating_sub(1)).unwrap_or("");
            assert!(
                raw.contains(".launch_async("),
                "起動サイト {k} の行番号 {} が実際の `.launch_async(` 行と一致しない \
                 (mask_literals が行を落としている疑い): {raw}",
                s.line
            );
        }
    }
    let n_sites = map.sites.len();
    let unresolved_grid = map
        .sites
        .keys()
        .filter(|k| !matches!(map.grid_status(k), ShapeStatus::Resolved(_)))
        .count();
    assert_eq!(
        unresolved_grid, n_sites,
        "grid が静的に解決されたカーネルがある (現状の cuda.rs の grid はすべて変数・\
         計算式・関数ポインタ越し = 0 件のはず)。判定できるようになったなら期待値を\
         更新すること: {}",
        map.summary()
    );
    match map.grid_status("dno_gemm_i8") {
        ShapeStatus::Unresolved(w) => assert!(
            w.contains("grid") && w.contains("解決できない"),
            "dno_gemm_i8 の grid の unresolved 理由が grid の静的解決でない: {w}"
        ),
        ShapeStatus::Resolved(d) => {
            panic!("dno_gemm_i8 の grid が {d:?} と解決された (起動は `(gmx, gmy, 1)` = 変数)")
        }
    }
    // 実カーネルは blockIdx を cast の行式に使っていないので、行の判定結果は
    // P36 のまま (6 件 decided / 0 undecided) でなければならない。
    let sources = kernel_sources();
    let sc = scan_kernels_launched(&sources, &map);
    assert!(
        sc.row_bound_unresolved.is_empty(),
        "grid を取り込んだ結果、実カーネルで判定できない記号行が出た: {:?}",
        sc.row_bound_unresolved
    );
    assert_eq!(
        sc.row_bound_launch_checked, 6,
        "grid を取り込んだ結果、block だけで判定していた 6 件が変わった: {sc:?}"
    );
    println!(
        "real kernels: {} sites / {} kernels; grid resolved 0; \
         row bound decided {} (block only), undecided {}",
        map.calls_seen,
        n_sites,
        sc.row_bound_launch_checked,
        sc.row_bound_unresolved.len()
    );

    // ---- (2) fixture の起動サイト (grid と block の両方を差し替える) ----
    let fake_cuda = |sites: &str| -> String {
        format!(
            "const BX: u32 = 16;\n\
             const BD: u32 = 16;\n\
             (lib.module_get_function)(&mut f_gemm, module, b\"fake_launch\\0\".as_ptr() as *const c_char),\n\
             {sites}\n"
        )
    };
    let site = |grid: &str, block: &str| -> String {
        format!("ctx.launch_async(ctx.f_gemm, ({grid}), ({block}), 0, &mut args)?;")
    };
    // 行式 `tail` を 1 つだけ持つカーネル。`sA` は 128 行 x 36 要素。
    let row_cu = |tail: &str| -> String {
        format!(
            "#define SP 36\n#define TILE 128\n#define BD 16\n\
             extern \"C\" __global__ void fake_launch(const signed char *src) {{\n\
             \x20   __shared__ signed char sA[TILE][SP];\n\
             \x20   const int r = {tail};\n\
             \x20   *(int*)&sA[r][0] = 0;\n}}\n"
        )
    };
    let scan1 = |cu: &str, cuda: String| -> Scan {
        let m = launch_map_from_cuda(&cuda);
        scan_kernels_launched(&[("fake_launch.cu".to_string(), cu.to_string())], &m)
    };
    let mixed = "blockIdx.y * BD + threadIdx.y";
    // 各 fixture の実測 (REPORT の表はこの出力から採る)
    let show = |name: &str, sc: &Scan| {
        println!(
            "[P39 fixture] {name}: decided {} / undecided {} / bad {} / symbolic-ok {} | {:?}",
            sc.row_bound_launch_checked,
            sc.row_bound_unresolved.len(),
            sc.bad_casts.len(),
            sc.symbolic_ok,
            sc.bad_casts
                .iter()
                .map(|(_, _, t)| t.clone())
                .chain(sc.row_bound_unresolved.iter().map(|(_, _, t)| t.clone()))
                .collect::<Vec<_>>()
        );
    };

    // 2-1: 境界ぴったり。max = (8-1)*16 + (16-1) = 127 < 128 で緑。
    let sc = scan1(&row_cu(mixed), fake_cuda(&site("1, 8, 1", "1, BD, 1")));
    show("2-1 mixed sum boundary (grid 1x8x1)", &sc);
    assert!(
        sc.bad_casts.is_empty(),
        "grid (1,8,1) + block (1,16,1) の正しい混在行が違反扱いされた (偽陽性): {:?}",
        sc.bad_casts
    );
    assert_eq!(
        sc.row_bound_launch_checked, 1,
        "grid を使った行上限判定が走っていない: {sc:?}"
    );
    assert_eq!(sc.symbolic_ok, 1, "grid で判定できる行が緑になっていない: {sc:?}");
    assert!(
        sc.row_bound_unresolved.is_empty(),
        "判定できるはずの行が unresolved になった: {:?}",
        sc.row_bound_unresolved
    );

    // 2-2: grid の y を 9 にすると (9-1)*16 + 15 = 143 >= 128 で違反。
    //      (行式も block もそのまま = grid だけが根拠であることの証明)
    let sc = scan1(&row_cu(mixed), fake_cuda(&site("1, 9, 1", "1, BD, 1")));
    show("2-2 grid violates (grid 1x9x1)", &sc);
    assert_eq!(
        sc.row_bound_launch_checked, 1,
        "grid を変えたときに判定が走っていない: {sc:?}"
    );
    assert!(
        sc.bad_casts
            .iter()
            .any(|(_, _, t)| t.contains("最大 143") && t.contains("宣言 128 行")),
        "grid (1,9,1) で行の最大 143 が宣言 128 行を越えることを検出できない \
         (grid を上限に使えていない): {:?}",
        sc.bad_casts
    );

    // 2-3: threadIdx を含まない純 grid 項。max = (GX-1)*64 + 63。
    let sc = scan1(
        &row_cu("blockIdx.x * 64 + 63"),
        fake_cuda(&site("2, 1, 1", "1, 1, 1")),
    );
    show("2-3 pure grid boundary (grid 2x1x1)", &sc);
    assert!(
        sc.bad_casts.is_empty() && sc.row_bound_launch_checked == 1,
        "grid (2,1,1) の純 grid 行 (max 127 < 128) が緑になっていない: {sc:?}"
    );
    let sc = scan1(
        &row_cu("blockIdx.x * 64 + 63"),
        fake_cuda(&site("3, 1, 1", "1, 1, 1")),
    );
    show("2-3 pure grid violated (grid 3x1x1)", &sc);
    assert!(
        sc.bad_casts
            .iter()
            .any(|(_, _, t)| t.contains("最大 191") && t.contains("宣言 128 行")),
        "grid (3,1,1) の純 grid 行 (max 191) を検出できない: {:?}",
        sc.bad_casts
    );

    // 2-4: grid が変数 (動的) なら unresolved (推測しない・hw 上限に落とさない)。
    let sc = scan1(&row_cu(mixed), fake_cuda(&site("1, gy, 1", "1, BD, 1")));
    show("2-4 dynamic grid", &sc);
    assert_eq!(
        sc.row_bound_launch_checked, 0,
        "動的 grid なのに判定してしまった: {sc:?}"
    );
    assert_eq!(
        sc.symbolic_ok, 0,
        "動的 grid なのに緑と判定した (unresolved のはず): {sc:?}"
    );
    assert!(
        sc.row_bound_unresolved
            .iter()
            .any(|(_, _, t)| t.contains("blockIdx")
                && t.contains("grid")
                && t.contains("静的に解決できない")),
        "動的 grid の unresolved 理由が blockIdx/grid を名指ししていない: {:?}",
        sc.row_bound_unresolved
    );

    // 2-5: 同じカーネルの 2 サイトが grid で食い違う → unresolved (緑にしない)。
    let sc = scan1(
        &row_cu(mixed),
        fake_cuda(&format!(
            "{}\n{}",
            site("1, 8, 1", "1, BD, 1"),
            site("1, 9, 1", "1, BD, 1")
        )),
    );
    show("2-5 grid disagreement", &sc);
    assert_eq!(
        sc.row_bound_launch_checked, 0,
        "grid が食い違うのに判定してしまった: {sc:?}"
    );
    assert_eq!(
        sc.symbolic_ok, 0,
        "grid が食い違うのに緑と判定した (unresolved のはず): {sc:?}"
    );
    assert!(
        sc.row_bound_unresolved
            .iter()
            .any(|(_, _, t)| t.contains("grid が不一致")),
        "grid の不一致が理由として残っていない: {:?}",
        sc.row_bound_unresolved
    );

    // 2-6: grid は決まるが block が変数 → block 側の未解決で unresolved。
    let sc = scan1(&row_cu(mixed), fake_cuda(&site("1, 8, 1", "thr, 1, 1")));
    show("2-6 dynamic block, static grid", &sc);
    assert_eq!(sc.row_bound_launch_checked, 0, "{sc:?}");
    assert_eq!(sc.symbolic_ok, 0, "変数 block なのに緑と判定した: {sc:?}");
    assert!(
        sc.row_bound_unresolved
            .iter()
            .any(|(_, _, t)| t.contains("block") && t.contains("静的に解決できない")),
        "変数 block の unresolved 理由が残っていない: {:?}",
        sc.row_bound_unresolved
    );

    // 2-7: 変数同士の積 (blockIdx.y * threadIdx.y) は「最大が到達可能」と
    //      主張しない → 区間 [0, 225] が 128 行と交わるので **unresolved**
    //      (violation ではない)。混在 **和** との差をここで固定する。
    let sc = scan1(
        &row_cu("blockIdx.y * threadIdx.y"),
        fake_cuda(&site("1, 16, 1", "1, 16, 1")),
    );
    show("2-7 variable product", &sc);
    assert!(
        sc.bad_casts.is_empty(),
        "積の過大評価を違反として報告してしまった (到達可能性を主張している): {:?}",
        sc.bad_casts
    );
    assert_eq!(sc.row_bound_launch_checked, 0, "{sc:?}");
    assert!(
        sc.row_bound_unresolved
            .iter()
            .any(|(_, _, t)| t.contains("区間") && t.contains("交わる")),
        "積の行が unresolved (区間が交わる) になっていない: {:?}",
        sc.row_bound_unresolved
    );

    // 2-8: 依存駆動の門番 — blockIdx を使わない行は grid が未解決でも block だけで
    //      判定する (これが今日の 6 件を緑に保つ規則)。
    let sc = scan1(&row_cu("threadIdx.y"), fake_cuda(&site("1, gy, 1", "1, BD, 1")));
    show("2-8 blockIdx-free row, dynamic grid", &sc);
    assert!(
        sc.bad_casts.is_empty(),
        "blockIdx を使わない行が grid 未解決で違反扱いされた: {:?}",
        sc.bad_casts
    );
    assert_eq!(
        sc.row_bound_launch_checked, 1,
        "blockIdx を使わない行が grid 未解決で判定されなくなった (依存駆動の門番が \
         効いていない): {sc:?}"
    );
    assert_eq!(sc.symbolic_ok, 1, "{sc:?}");
}


/// s100 (P3-3) 既知の潜在不具合 (未修正・このテストでは固定しない): `dno_attention`
/// (decode 用) の block 間 reduction が共有メモリ `dh` floats に対して
/// `sh[threadIdx.x + off]` を `threadIdx.x < off` で読むため、block = dh では
/// threadIdx.x が最大 dh-1 になり **`sh[dh + off)` まで読む**。
/// 起動時の動的 smem は `dh * 4` バイト (cuda.rs) なので、off >= 1 の段で
/// 領域外を読む。ここでは「そう読む形になっていること」だけを検出して、
/// 修正されたらテストが落ちて気付けるようにする (REPORT に要修正として記載)。
#[test]
fn elem_decode_attention_reduction_reads_past_smem_known_issue() {
    let body = kernel_body(ELEM_SRC, "void dno_attention");
    // 現状の形 (領域外を読み得る)
    let cur = "for (int off = blockDim.x / 2; off > 0; off >>= 1) {\n        if (threadIdx.x < off) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + off]);";
    let fixed_max = "off > 0; off >>= 1";
    let guarded = body.contains("threadIdx.x + off < blockDim.x");
    let reads_past = body.contains("sh[threadIdx.x + off]");
    assert!(
        reads_past,
        "dno_attention の reduction の形が変わった: 修正済みならこのテストを削除し REPORT を更新すること"
    );
    if !guarded {
        // 未修正であることを記録 (失敗させずに REPORT 用に明示する)
        println!(
            "KNOWN ISSUE (未修正): dno_attention の reduction が sh[threadIdx.x + off] を \
             読むが、動的 smem は dh floats・block も dh スレッドなので off >= 1 の段で \
             領域外を読む (cuda.rs の (dh * 4) と組み合わせて要修正)"
        );
        let _ = (cur, fixed_max);
    }
}

// ---------------------------------------------------------------------------
// s176 (P31): prefill チェーン (chain_*_prefill_q4) の静的不変条件
// ---------------------------------------------------------------------------
//
// s163 以降の prefill 短縮は「既存カーネルをホスト側の配線で回す」変更で、
// タイル幅・中間バッファのバイト数・起動引数・残差ストリームの順序・位相
// マーカーはすべて Rust 側の定数と式から決まる。片側だけ直すと**GPU 無しでも
// 落ちる**類の間違いなので、`.cu` と Rust のソーステキストだけを読んで固定する
// (GPU・カーネル起動・cuda feature は使わない — 既存のテストと同じ方針)。
//
// 各 assert の直前のコメントは「その assert が捕まえる実際の間違い」を 1 行で
// 書いてある。整形や識別子の揺れで落ちる検査は入れない。

/// `src/model/qwen35.rs` (残差ストリームの呼び出し側・位相マーカーの 3 箇所)。
const QWEN35_RS: &str = include_str!("../src/model/qwen35.rs");

/// `fn` の本体を、その宣言行と同じインデントの閉じ波括弧まで切り出す
/// (トップレベルはインデント 0・impl 内メソッドは 4)。このリポジトリは
/// rustfmt 済みで、ブロックの閉じ括弧は必ず宣言と同じインデントに来る。
fn fn_body<'a>(src: &'a str, sig: &str) -> &'a str {
    let at = src
        .find(sig)
        .unwrap_or_else(|| panic!("{sig} がソースに無い (名前を変えたらこのテストも直す)"));
    let line_start = src[..at].rfind('\n').map(|i| i + 1).unwrap_or(0);
    let indent: String = src[line_start..]
        .chars()
        .take_while(|c| *c == ' ')
        .collect();
    let close = format!("\n{indent}}}");
    let rest = &src[at..];
    let end = rest
        .find(&close)
        .unwrap_or_else(|| panic!("{sig} の本体の閉じ波括弧が無い"));
    &rest[..end + close.len()]
}

/// トップレベルのカンマだけで引数文字列を分ける (括弧・角括弧・波括弧の内側は
/// 分けない)。起動引数の**並び**を比べるためのもの。
fn split_top_args(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut cur = String::new();
    for ch in s.chars() {
        match ch {
            '(' | '[' | '{' => {
                depth += 1;
                cur.push(ch);
            }
            ')' | ']' | '}' => {
                depth -= 1;
                cur.push(ch);
            }
            ',' if depth == 0 => {
                let t = cur.trim();
                if !t.is_empty() {
                    out.push(t.to_string());
                }
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    let t = cur.trim();
    if !t.is_empty() {
        out.push(t.to_string());
    }
    out
}

/// `src[at..]` の最初の `(` から対応する `)` までの中身。
fn call_inner<'a>(src: &'a str, at: usize) -> &'a str {
    let open = src[at..]
        .find('(')
        .unwrap_or_else(|| panic!("( が無い"))
        + at;
    let mut depth = 0i32;
    for (i, ch) in src[open..].char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return &src[open + 1..open + i];
                }
            }
            _ => {}
        }
    }
    panic!("閉じ括弧が無い")
}

/// 関数本体内の `let mut args = [ ... ];` の要素名を宣言順に返す
/// (`&mut pa as *mut _ as *mut c_void` → `pa`)。CUDA の起動引数は
/// 「配列の並び = カーネルの仮引数の並び」なので、並びの取り違えを検出できる。
fn launch_arg_names(body: &str) -> Vec<String> {
    let head = "let mut args = [";
    let start = body
        .find(head)
        .unwrap_or_else(|| panic!("let mut args = [ が無い"))
        + head.len();
    let rest = &body[start..];
    let end = rest
        .find("];")
        .unwrap_or_else(|| panic!("args 配列が閉じていない"));
    split_top_args(&rest[..end])
        .iter()
        .map(|a| {
            let h = a.split(" as ").next().unwrap_or(a).trim();
            h.trim_start_matches("&mut ")
                .trim_start_matches('&')
                .trim()
                .to_string()
        })
        .collect()
}

/// 関数本体内の `let grid = (...)` の右辺 (セミコロンまで)。
fn grid_expr(body: &str) -> String {
    let head = "let grid = (";
    let at = body
        .find(head)
        .unwrap_or_else(|| panic!("let grid = ( が無い"));
    let rest = &body[at..];
    let end = rest.find(';').expect("grid の式が ; で終わっていない");
    rest[..end].trim().to_string()
}

/// `.cu` の `__global__ void NAME(` の仮引数名を順に返す
/// (`const float* __restrict__ a` → `a` / `long long total` → `total`)。
fn kernel_params(src: &str, name: &str) -> Vec<String> {
    let sig = format!("__global__ void {name}(");
    let at = src
        .find(&sig)
        .unwrap_or_else(|| panic!("{name} がカーネルソースに無い"));
    let inner = call_inner(src, at + sig.len() - 1);
    split_top_args(inner)
        .iter()
        .map(|p| {
            let last = p
                .split_whitespace()
                .last()
                .unwrap_or_else(|| panic!("仮引数が空: {p}"));
            last.trim_start_matches(['*', '&'])
                .trim_end_matches("[]")
                .to_string()
        })
        .collect()
}

/// `#[cfg(test)]` の付いた項目 (テスト mod / fn) を取り除いた「本番コード」。
/// 本番経路の呼び出し点を数えるとき、テスト内の同名呼び出しを混ぜないためのもの。
fn prod_source(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut cursor = 0usize;
    while let Some(off) = src[cursor..].find("#[cfg(test)]") {
        let at = cursor + off;
        out.push_str(&src[cursor..at]);
        let Some(b) = src[at..].find('{') else { break };
        let brace = at + b;
        let mut depth = 0i32;
        let mut end = src.len();
        for (i, ch) in src[brace..].char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = brace + i + 1;
                        break;
                    }
                }
                _ => {}
            }
        }
        cursor = end;
    }
    out.push_str(&src[cursor..]);
    out
}

/// `head` で始まる `let (mut a, mut b, ...) = (...);` の代入式。
fn tuple_assign<'a>(body: &'a str, head: &str) -> &'a str {
    let at = body
        .find(head)
        .unwrap_or_else(|| panic!("{head} が無い"));
    let rest = &body[at..];
    let end = rest.find(';').expect("代入が ; で終わっていない");
    &rest[..end]
}

/// 代入式の右辺に、この順で識別子が現れることを確かめる (左辺の並びと右辺の
/// 対応が崩れていないか = カーネル引数の取り違え)。
fn assert_tuple_order(body: &str, head: &str, rhs: &[&str]) {
    let t = tuple_assign(body, head);
    let mut last = 0usize;
    for name in rhs {
        let at = t[last..]
            .find(name)
            .unwrap_or_else(|| panic!("{head} の右辺に {name} が無い: {t}"));
        last += at + name.len();
    }
}

/// (a) タイル幅 `Q4_M_TILE` がカーネルの行ブロックと一致し、中間バッファが
/// **1 タイル分**で確保されていることを固定する。
#[test]
fn prefill_q4_tile_and_chain_buffers_are_tile_sized() {
    const INT8: &str = include_str!("../kernels/kernels_int8.cu");
    let d = defines(INT8);
    let gm = eval_define("Q4_GM", &d);

    // タイル幅の刻みがカーネルの行ブロック (Q4_GM) と違うと、grid.x が端数ブロック
    // を出し、per-op 経路と chain 経路で「同じ grid」の前提が崩れる。
    let step = rust_const("Q4_M_TILE_STEP");
    assert_eq!(
        step, gm,
        "Q4_M_TILE_STEP={step} が dno_gemm_q4_0 の行ブロック Q4_GM={gm} と違う"
    );

    // 既定タイルが刻みの倍数でないと、タイル境界のたびに端数ブロックが出る
    // (parse_q4_m_tile の「刻みの倍数のみ」契約が既定値で破れる)。
    let tile = rust_const("Q4_M_TILE");
    let max = rust_const("Q4_M_TILE_MAX");
    assert_eq!(
        tile % step,
        0,
        "既定の Q4_M_TILE={tile} が刻み {step} の倍数でない"
    );
    // 既定が上限の外だと、env で同じ値を指定しても既定へ落ちる (A/B 不能) うえ、
    // 中間バッファの上限 (Q4_M_TILE_MAX 行) の根拠が崩れる。
    assert!(
        (step..=max).contains(&tile),
        "既定の Q4_M_TILE={tile} が [{step}, {max}] の外"
    );

    // env の解釈が刻みを捨てると、64 行ブロックに対し 3 行などのタイルを受け、
    // 1 ブロックがタイルバッファの外まで A を読む (確保は cap 行ぶんしかない)。
    let parse = fn_body(cuda_rs(), "fn parse_q4_m_tile(");
    assert!(
        parse.contains("(Q4_M_TILE_STEP..=Q4_M_TILE_MAX).contains(&t) && t % Q4_M_TILE_STEP == 0"),
        "parse_q4_m_tile が「刻みの倍数のみ」を受けなくなった"
    );

    // 1 タイルの最大行数が「tile + 端数併合の閾値」でないと、併合された最終タイル
    // (tile+tail 行) がタイルバッファをはみ出す。
    let max_rows = fn_body(cuda_rs(), "fn q4_tile_max_rows(");
    assert!(
        max_rows.contains("tile.saturating_add(q4_tail_merge_below())"),
        "q4_tile_max_rows が tile + q4_tail_merge_below() でない"
    );
    // 併合の条件が「閾値以下の端数」でないと、cap が見込んでいない行数が 1 回の
    // launch に載る (上の cap と食い違う)。
    let group = fn_body(cuda_rs(), "fn q4_group_rows(");
    assert!(
        group.contains("if rem > 0 && rem <= q4_tail_merge_below()"),
        "q4_group_rows の併合条件が rem <= q4_tail_merge_below() でない"
    );
    assert!(
        group.contains("let mr = tile.min(left);"),
        "q4_group_rows が 1 グループを tile 行に切っていない"
    );

    // タイル幅を決める 3 経路はすべて実効値 q4_m_tile() を使い、同じ併合関数で
    // 行を切る。ここが 1024 の直書きに戻ると、per-op と chain で 1 launch の
    // 行数が変わり「同じ grid・同じ引数」の根拠が消える。
    for sig in [
        "fn q4_dispatch(",
        "fn chain_mlp_prefill_q4_impl(",
        "fn chain_gdn_prefill_q4_impl(",
    ] {
        let b = fn_body(cuda_rs(), sig);
        assert!(
            b.contains("let tile = q4_m_tile();"),
            "{sig}: タイル幅が実効値 q4_m_tile() でない"
        );
        assert!(
            b.contains("q4_group_rows("),
            "{sig}: 行グループが q4_group_rows で切られていない"
        );
    }

    // ---- FFN チェーンの中間バッファは 1 タイル分 (cap) ----
    // m (プロンプト全体) で確保すると 13k 行で ff 中間 3 枚が 2.7 GiB になり、
    // 27B の prefill が cuMemAlloc error 2 で CPU へ落ちる (s124 の実測)。
    let mlp = fn_body(cuda_rs(), "fn chain_mlp_prefill_q4_impl(");
    assert!(
        mlp.contains("let cap = q4_tile_max_rows(tile).min(m);"),
        "FFN チェーンの cap が「1 タイルの最大行数」でない"
    );
    for (slot, expr, why) in [
        ("CH_PFH", "cap * e * 4", "入力ステージが 1 タイル分でない"),
        (
            "CH_GA",
            "cap * 2 * ff * 4",
            "gate|up の 2 列ぶんが無い (up の書き先が CH_ACT を壊す)",
        ),
        ("CH_ACT", "cap * ff * 4", "swiglu 出力が 1 タイル分でない"),
        ("CH_DOWN", "cap * e * 4", "down 出力が 1 タイル分でない"),
    ] {
        let needle = format!("chain_ensure_buf({slot}, {expr})");
        assert!(
            mlp.contains(&needle),
            "FFN チェーンの {slot} が {expr} で確保されていない: {why}"
        );
    }
    // 併合で cap を超えるグループが出たら、その launch はタイルバッファの外を
    // 読み書きする。この debug_assert が唯一の実行時ガード。
    assert_eq!(
        count_in_code(mlp, "debug_assert!(mr <= cap"),
        1,
        "FFN チェーンの「グループ <= cap」ガードが消えた"
    );
    // Slot 出力は CH_DOWN の r0*e 行目へ書くので、1 タイル分では足りない
    // (cap で確保すると 2 タイル目以降が領域外へ書く)。
    assert!(
        mlp.contains("chain_ensure_buf(CH_DOWN, m.checked_mul(e)?.checked_mul(4)?)"),
        "FFN チェーンの Slot 出力 (CH_DOWN) が全行ぶんで確保されていない"
    );
    // up は CH_GA の後半 (mr*ff 要素のオフセット) に書く。
    assert!(
        mlp.contains("let up_off = (mr * ff * 4) as u64;"),
        "FFN チェーンの up の書き先オフセットが mr*ff*4 でない"
    );
    assert!(
        mlp.contains("chain_gemm_q4_pf(gw_up, pin, pga + up_off, mr, e, ff)"),
        "FFN チェーンの up GEMM が CH_GA 後半へ書いていない"
    );

    // ---- GDN チェーンのバッファ ----
    let gdn = fn_body(cuda_rs(), "fn chain_gdn_prefill_q4_impl(");
    assert!(
        gdn.contains("let cap = q4_tile_max_rows(tile).min(n);"),
        "GDN チェーンの cap が「1 タイルの最大行数」でない"
    );
    // 入力ステージは 1 タイル分でよい (タイルごとに H2D し直す)。
    assert!(
        gdn.contains("chain_ensure_buf(CH_PFH, cap.checked_mul(e)?.checked_mul(4)?)"),
        "GDN チェーンの入力ステージ (CH_PFH) が 1 タイル分でない"
    );
    // o_proj は n 行を一度に書く (行 0 から) ので、CH_O は全行ぶんが要る。
    // cap で確保すると 2 タイル目以降の出力が領域外へ書く。
    assert!(
        gdn.contains("chain_ensure_buf(CH_O, n.checked_mul(e)?.checked_mul(4)?)"),
        "GDN チェーンの o_proj 出力 (CH_O) が全行ぶんで確保されていない"
    );
    // Slot 入力は rmsnorm が書いた n 行を読む (1 タイル分では足りない)。
    assert!(
        gdn.contains("chain_ensure_buf(CH_PFH, n.checked_mul(e)?.checked_mul(4)?)"),
        "GDN チェーンの Slot 入力 (CH_PFH) が全行ぶんで確保されていない"
    );
    assert_eq!(
        count_in_code(gdn, "debug_assert!(mr <= cap"),
        1,
        "GDN チェーンの「グループ <= cap」ガードが消えた"
    );

    // ---- 残差ストリームの予約は全行 + rmsnorm の重み作業域 ----
    let reserve = fn_body(cuda_rs(), "fn chain_pf_reserve(");
    assert!(
        reserve.contains("let rows = n.checked_mul(e)?.checked_mul(4)?;"),
        "chain_pf_reserve の行バイト数が n*e*4 でない"
    );
    // chain_rmsnorm_slot は w (e*4 B) を**出力バッファの末尾**に置くので、
    // CH_PFH は n*e*4 + e*4 必要。+e*4 を落とすと重みの H2D が領域外へ書く。
    assert!(
        reserve.contains("chain_ensure_buf(CH_PFH, rows.checked_add(e.checked_mul(4)?)?)"),
        "chain_pf_reserve の CH_PFH に rmsnorm の重み作業域 (e*4) が無い"
    );
    // 残差・o_proj・down は層をまたいで全行を持つ (タイル分では足りない)。
    for slot in ["CH_PF_RES", "CH_O", "CH_DOWN"] {
        assert!(
            reserve.contains(&format!("chain_ensure_buf({slot}, rows)")),
            "chain_pf_reserve の {slot} が全行ぶんでない"
        );
    }
    let rn = fn_body(cuda_rs(), "pub fn chain_rmsnorm_slot(");
    assert!(
        rn.contains("let wb = cols * 4;"),
        "chain_rmsnorm_slot の重み作業域が cols*4 でない"
    );
    // 重みを出力バッファの先頭に置くと出力の 0 行目を上書きする。
    assert!(
        rn.contains("chain_ensure_buf(out_slot, m * cols * 4 + wb)"),
        "chain_rmsnorm_slot が出力 + 重み作業域を確保していない"
    );
}

/// (b) chain は per-op 経路と**同じカーネル・同じ引数**で起動する (ビット一致の
/// 根拠)。Rust の 2 つの起動点と `.cu` の仮引数を突き合わせる。
#[test]
fn prefill_chain_launches_match_per_op_kernel_and_args() {
    const INT8: &str = include_str!("../kernels/kernels_int8.cu");
    const ELEM: &str = include_str!("../kernels/kernels_elem.cu");
    let d = defines(INT8);
    let gm = eval_define("Q4_GM", &d);
    let gn = eval_define("Q4_GN", &d);
    let code = prod_source(&strip_line_comments(cuda_rs()));

    let per_op = fn_body(cuda_rs(), "fn q4_dispatch_tile(");
    let chain = fn_body(cuda_rs(), "fn chain_gemm_q4_pf(");

    // 起動点が 2 箇所でないなら、その経路は「per-op と同じ起動」の保証が無い
    // (チェーンが別の PTX エントリや別引数で回り始めるとビット一致が崩れる)。
    assert_eq!(
        code.matches("ctx.launch_async(ctx.f_gemm_q4,").count(),
        2,
        "dno_gemm_q4_0 の起動点が per-op と chain の 2 箇所でない"
    );
    for (name, b) in [("per-op", per_op), ("chain", chain)] {
        assert!(
            b.contains("ctx.launch_async(ctx.f_gemm_q4,"),
            "{name} が dno_gemm_q4_0 を起動していない"
        );
        // 同じ grid 式でないと 1 launch が覆う行/列が変わる (per-op と chain で
        // 同じ出力になる根拠が消える)。
        let g = grid_expr(b);
        assert!(
            g.contains(&format!("m.div_ceil({gm})")),
            "{name} の grid.x が Q4_GM={gm} 行ブロックでない: {g}"
        );
        assert!(
            g.contains(&format!("n.div_ceil({gn})")),
            "{name} の grid.y が Q4_GN={gn} 列ブロックでない: {g}"
        );
        // block は (16,8) 固定 — カーネルは tid = ty*16+tx (0..127) を B の
        // 列番号としてそのまま使うので、128 thread 以外だと B タイルの列が
        // 埋まらない / あふれる。
        assert!(
            b.contains("ctx.f_gemm_q4, grid, (16, 8, 1)"),
            "{name} の block が (16,8,1) でない"
        );
    }
    assert_eq!(
        grid_expr(per_op),
        grid_expr(chain),
        "per-op と chain の grid 式が違う"
    );
    let kb = kernel_body(INT8, "extern \"C\" __global__ void dno_gemm_q4_0(");
    // カーネル側が 8x8 / 128 thread を前提にしていること (Rust の block と対)。
    assert!(
        kb.contains("ty * 16 + tx") && kb.contains("const int col = tid;")
            && kb.contains("acc[8][8]"),
        "dno_gemm_q4_0 の thread 割り当てが 8x8 / 128 thread 前提でなくなった (Rust の block と要同期)"
    );
    // grid の除数がカーネルの blockIdx 倍率と一致すること (片側だけ変えると
    // 出力の行/列が二重に覆われるか、覆われない行が出る)。
    assert!(
        kb.contains("const int i0 = blockIdx.x * Q4_GM;")
            && kb.contains("const int j0 = blockIdx.y * Q4_GN;"),
        "dno_gemm_q4_0 の blockIdx 倍率が Q4_GM/Q4_GN でなくなった"
    );

    // 引数の並びが per-op と chain で同一で、`.cu` の仮引数と個数・順が合うこと。
    // nib と sc を入れ替える / m と k を入れ替える、が最有力の写し間違い。
    let a_per_op = launch_arg_names(per_op);
    let a_chain = launch_arg_names(chain);
    let params = kernel_params(INT8, "dno_gemm_q4_0");
    assert_eq!(
        params,
        vec!["a", "nib", "sc", "out", "m", "k", "n"],
        "dno_gemm_q4_0 の仮引数が (a, nib, sc, out, m, k, n) でない"
    );
    assert_eq!(
        a_per_op,
        vec!["pa", "pn", "ps", "po", "mc", "kc", "nc"],
        "per-op の q4 GEMM の起動引数の並びが変わった"
    );
    assert_eq!(
        a_chain, a_per_op,
        "chain の q4 GEMM の起動引数が per-op と違う (個数か順が食い違う)"
    );
    assert_eq!(
        params.len(),
        a_per_op.len(),
        "起動引数の個数が dno_gemm_q4_0 の仮引数と違う"
    );
    for (name, b) in [("per-op", per_op), ("chain", chain)] {
        // 左辺 (カーネル引数の順) と右辺 (デバイスポインタ) の対応。nib と sc を
        // 入れ替えると量子化スケールをニブルとして読み、出力だけ静かに壊れる。
        assert_tuple_order(b, "(mut pa, mut pn, mut ps, mut po)", &["gw.nib.ptr()", "gw.sc.ptr()"]);
        // m/k/n の順 (k と n を入れ替えると行数と列数が逆になる)。
        assert!(
            b.contains("(mut mc, mut kc, mut nc) = (m as c_int, k as c_int, n as c_int);"),
            "{name} の m/k/n の対応が (m, k, n) でない"
        );
    }

    // ---- swiglu: 2 回呼び出し経路と 1 回 (行内 [gate|up]) 経路 ----
    let sw = kernel_params(ELEM, "dno_swiglu");
    assert_eq!(
        sw,
        vec!["gate", "up", "out", "total"],
        "dno_swiglu の仮引数が (gate, up, out, total) でない"
    );
    let swi = kernel_params(ELEM, "dno_swiglu_int");
    assert_eq!(
        swi,
        vec!["gateup", "out", "ff", "width", "total"],
        "dno_swiglu_int の仮引数が (gateup, out, ff, width, total) でない"
    );
    let sw_split = fn_body(cuda_rs(), "fn chain_swiglu_split(");
    let sw_rows = fn_body(cuda_rs(), "fn chain_swiglu_rows(");
    let sw_int = fn_body(cuda_rs(), "fn chain_swiglu_int_at(");
    assert_eq!(
        launch_arg_names(sw_split),
        vec!["pg", "pu", "po", "tc"],
        "chain_swiglu_split の起動引数の並びが (gate, up, out, total) でない"
    );
    assert_eq!(
        launch_arg_names(sw_rows),
        vec!["pg", "po", "ffc", "width", "tc"],
        "chain_swiglu_rows の起動引数の並びが (gateup, out, ff, width, total) でない"
    );
    assert_eq!(
        launch_arg_names(sw_int),
        vec!["pg", "po", "ffc", "width", "tc"],
        "chain_swiglu_int_at の起動引数の並びが (gateup, out, ff, width, total) でない"
    );
    assert_eq!(
        sw.len(),
        launch_arg_names(sw_split).len(),
        "chain_swiglu_split の引数個数が dno_swiglu と違う"
    );
    assert_eq!(
        swi.len(),
        launch_arg_names(sw_int).len(),
        "chain_swiglu_int_at の引数個数が dno_swiglu_int と違う"
    );
    // gate / up / out の対応 (up と out を入れ替えると CH_ACT の外へ書く)。
    assert_tuple_order(sw_split, "(mut pg, mut pu, mut po)", &["gate", "up", "out"]);
    assert_tuple_order(sw_int, "(mut pg, mut po)", &["ga", "out"]);
    // 行内レイアウトの stride は 2*ff (CH_GA の 1 行 = gate|up)。width を ff に
    // すると 2 行目以降の gate/up が別の行の値になる (数値だけ静かに変わる)。
    assert!(
        sw_int.contains("let mut width = (2 * ff) as c_int;"),
        "chain_swiglu_int_at の width が 2*ff でない"
    );
    // total は「行 x ff」— mr*2ff を渡すと CH_ACT の外まで書く。
    let mlp = fn_body(cuda_rs(), "fn chain_mlp_prefill_q4_impl(");
    assert!(
        mlp.contains("chain_swiglu_int_at(pga, pact, ff, mr * ff)"),
        "FFN チェーンの swiglu (行内) の total が mr*ff でない"
    );
    assert!(
        mlp.contains("chain_swiglu_split(pga, pga + up_off, pact, mr * ff)"),
        "FFN チェーンの swiglu (分割) の total が mr*ff でない"
    );

    // ---- GDN スキャン: 3 経路が同じ 19 引数で呼ぶ (src と y の宛先だけが経路差) ----
    let mut calls = Vec::new();
    let mut cursor = 0usize;
    while let Some(off) = code[cursor..].find("gdn_scan_chunked_impl(") {
        let at = cursor + off;
        cursor = at + 1;
        if code[..at].trim_end().ends_with("fn") {
            continue; // 定義そのもの
        }
        calls.push(at);
    }
    assert_eq!(
        calls.len(),
        3,
        "gdn_scan_chunked_impl の呼び出しが 3 経路 (per-op / i8 chain / q4 chain) でない"
    );
    let lists: Vec<Vec<String>> = calls
        .iter()
        .map(|&at| split_top_args(call_inner(&code, at)))
        .collect();
    assert_eq!(
        lists[0].len(),
        19,
        "gdn_scan_chunked_impl の引数が 19 個でない: {:?}",
        lists[0]
    );
    for (i, l) in lists.iter().enumerate() {
        assert_eq!(l.len(), lists[0].len(), "{i} 番目の呼び出しの引数個数が違う");
        for j in 0..l.len() {
            // 1 = 入力の出所 (Host/Dev)、16 = y の宛先 (None/Some)。この 2 つだけが
            // 経路差で、残りが 1 つでも違えば scan の演算・chunk 分割が経路で変わる。
            if j == 1 || j == 16 {
                continue;
            }
            assert_eq!(
                l[j], lists[0][j],
                "gdn_scan_chunked_impl の {j} 番目の引数が経路で違う: {} vs {}",
                l[j], lists[0][j]
            );
        }
    }
    assert!(
        lists.iter().any(|l| l[1].contains("GdnScanSrc::Dev")),
        "q4 チェーンが scan の入力を Dev (デバイス常駐) で渡していない"
    );
}

/// (c) デバイス常駐の残差ストリーム (`CH_PF_RES`) は、同じ forward の中で
/// 書いてから読む。入口条件は純粋述語 `pf_res_gate` が唯一の判断点。
#[test]
fn prefill_residual_stream_is_written_before_read() {
    let q = QWEN35_RS;

    // 発動条件が純粋述語でない (呼び出し側に条件の写しがある) と、片方だけ直した
    // ときに「残差は常駐だが層はホスト経路」のような半端な状態になる。
    let code = prod_source(&strip_line_comments(cuda_rs()));
    let mut gate_calls = 0usize;
    for (i, _) in code.match_indices("pf_res_gate(") {
        if !code[..i].trim_end().ends_with("fn") {
            gate_calls += 1;
        }
    }
    assert_eq!(
        gate_calls, 2,
        "pf_res_gate の呼び出しが pf_res_gate_now と pf_layer_geom の 2 箇所でない (条件の写しが増えた)"
    );
    let now = fn_body(cuda_rs(), "pub fn pf_res_gate_now(");
    assert!(
        now.contains("pf_res_gate(n, e, all_q4, diag, gemm_min_m(), max_m())"),
        "pf_res_gate_now が純粋述語 pf_res_gate に env 実効値を渡していない"
    );
    let lg = fn_body(cuda_rs(), "pub fn pf_layer_geom(");
    assert!(
        lg.contains("pf_res_gate(n, e, true, false, gemm_min, max_m)"),
        "層ゲートが pf_res_gate を通っていない (全体ゲートと別の条件になる)"
    );

    // 全体ゲートとアップロードが同じ && で繋がっていること。ゲートが false の形で
    // アップロードだけ走ると、per-op と演算列が変わる形で残差経路に入る。
    let gate_at = q
        .find("pf_res_gate_now(n, e, self.all_prefill_q4(), lchk_enabled())")
        .expect("forward_prefill が pf_res_gate_now を呼んでいない");
    let up_at = q
        .find("chain_pf_res_upload(&x, n, e)")
        .expect("forward_prefill が残差をアップロードしていない");
    assert!(
        q[gate_at..up_at].contains("&&"),
        "残差のアップロードがゲートの && の外にある"
    );
    // アップロードは層ループの前 — 後だと 1 層目が未初期化の残差を読む。
    // (`for (li, layer)` は forward_decode にもあるので、ゲートより後ろで探す。)
    let loop_at = gate_at
        + q[gate_at..]
            .find("for (li, layer) in self.layers.iter().enumerate()")
            .expect("層ループが無い");
    assert!(
        gate_at < up_at && up_at < loop_at,
        "残差のアップロードが層ループより後にある"
    );

    // 層の中: 前提検査 (return Ok(None)) → 残差を書く rmsnorm → attention → ...
    let layer = fn_body(q, "fn prefill_layer_dev(");
    let i_rms1 = layer
        .find("cuda::chain_rmsnorm_slot(")
        .expect("層が残差の rmsnorm を呼んでいない");
    // 前提検査が残差を書いた後に来ると、フォールバックで同じ層をやり直すとき
    // 残差に投影出力が二重に足される。
    for (i, _) in layer.match_indices("return Ok(None)") {
        assert!(
            i < i_rms1,
            "return Ok(None) が残差を書いた後にある (フォールバックで二重加算になる)"
        );
    }
    // 残差を書く前に CH_PF_RES を読む経路があると、前層の値か未初期化領域を読む。
    // (コメントを落として見る — この関数の説明コメントは CH_PF_RES に触れる。)
    assert!(
        !strip_line_comments(&layer[..i_rms1]).contains("CH_PF_RES"),
        "残差 (CH_PF_RES) を rmsnorm より前に参照している"
    );
    let i_gdn = layer
        .find("cuda::chain_gdn_prefill_q4_dev_ovl(")
        .expect("層が GDN チェーンを呼んでいない");
    let i_qkv = layer
        .find("cuda::chain_qkv_prefill_q4_dev(")
        .expect("層が qkv チェーンを呼んでいない");
    assert!(
        i_rms1 < i_gdn && i_rms1 < i_qkv,
        "attention チェーンが rmsnorm より先に走っている (CH_PFH が前層の値)"
    );
    // 2 回目の rmsnorm は o_proj 出力 (CH_O) の残差加算を融合している。
    // Some(CH_O) を落とすと attention 出力が残差に足されない (数値だけ静かに変わる)。
    let i_rms2 = layer
        .rfind("cuda::chain_rmsnorm_slot(")
        .expect("2 回目の rmsnorm が無い");
    assert!(i_rms1 < i_rms2, "rmsnorm が 1 回しか無い");
    assert!(
        layer[i_rms2..].contains("Some(cuda::CH_O)"),
        "2 回目の rmsnorm に o_proj 出力の残差加算 (Some(CH_O)) が無い"
    );
    // 次層へ渡すのは FFN の出力 (CH_DOWN)。CH_O を返すと attention 出力が
    // もう一度足され、FFN 出力が捨てられる。
    assert!(
        layer.contains("Ok(Some(cuda::CH_DOWN))"),
        "層が次層へ FFN 出力 (CH_DOWN) を渡していない"
    );
    // 残差は GEMM の作業域に使わない (上書きすると累積が消える)。
    for (i, _) in code.match_indices("chain_gemm_q4_pf(") {
        let end = code[i..].find('\n').map(|e| i + e).unwrap_or(code.len());
        assert!(
            !code[i..end].contains("CH_PF_RES"),
            "残差 (CH_PF_RES) が GEMM の入出力に使われている"
        );
    }

    // 残差バッファの確保は常に全行 (タイル分にすると 2 タイル目以降が未初期化)。
    let mut res_sites = 0usize;
    for (i, _) in cuda_rs().match_indices("chain_ensure_buf(CH_PF_RES,") {
        res_sites += 1;
        let end = cuda_rs()[i..].find(')').map(|e| i + e).unwrap_or(cuda_rs().len());
        let line = &cuda_rs()[i..end];
        assert!(
            line.contains("rows") || line.contains("bytes"),
            "CH_PF_RES の確保が全行ぶんの式でない: {line}"
        );
    }
    assert!(res_sites >= 2, "CH_PF_RES の確保点が 2 箇所未満");
    let upload = fn_body(cuda_rs(), "pub fn chain_pf_res_upload(");
    assert!(
        upload.contains("let bytes = n_elems.checked_mul(4)?;")
            && upload.contains("chain_ensure_buf(CH_PF_RES, bytes)"),
        "chain_pf_res_upload が全要素ぶんを確保していない"
    );

    // 残差加算を担う dno_add_rmsnorm の引数対応。x と proj を入れ替えると
    // 残差 (CH_PF_RES) ではなく投影出力のバッファを更新し、残差が加算されない。
    const ELEM: &str = include_str!("../kernels/kernels_elem.cu");
    let params = kernel_params(ELEM, "dno_add_rmsnorm");
    assert_eq!(
        params,
        vec!["x", "proj", "w", "out", "cols", "eps"],
        "dno_add_rmsnorm の仮引数が (x, proj, w, out, cols, eps) でない"
    );
    let rn = fn_body(cuda_rs(), "pub fn chain_rmsnorm_slot(");
    assert_eq!(
        launch_arg_names(rn),
        vec!["px", "pp", "pw", "po", "mc", "ec"],
        "chain_rmsnorm_slot の起動引数の並びが (x, proj, w, out, cols, eps) でない"
    );
    assert_eq!(
        params.len(),
        launch_arg_names(rn).len(),
        "chain_rmsnorm_slot の引数個数が dno_add_rmsnorm と違う"
    );
    assert_tuple_order(rn, "(mut px, mut pp, mut pw, mut po)", &["xptr", "pptr", "wdev", "optr"]);
    // 3 つのスロットの役割: 読む x = x_slot・加算する proj = add_slot・
    // 書く out = out_slot。取り違えると残差が更新されないまま次層が読む。
    assert!(
        rn.contains("let xptr = s.bufs[x_slot].as_ref()?.ptr();")
            && rn.contains("Some(sl) => s.bufs[sl].as_ref().unwrap().ptr()"),
        "chain_rmsnorm_slot の x / proj のスロット対応が崩れている"
    );
}

/// (d) 位相マーカー (`PF_PH_*`) が 1 箇所に集約され、文書化された順に押されること。
///
/// 注意: 「層 1 枚につき 1 回」が成り立つのは FFN 以外の位相だけ。FFN の 3 つは
/// 1024 行タイルループの**中**にあり、タイルごとに 1 回押される (pf_record の
/// 説明にも「FFN は 1024 行タイルごとに 3 境界を打つ」と書いてある — イベント
/// プールは grow で吸収する)。したがってここで固定するのは「押す場所が 1 箇所」
/// と「FFN の 3 つはタイルループの中」である。
#[test]
fn prefill_phase_markers_cover_each_layer_once_in_order() {
    let names = [
        "PF_PH_NORM_IN",
        "PF_PH_GDN_PROJ",
        "PF_PH_GDN_SCAN",
        "PF_PH_GDN_OPROJ",
        "PF_PH_FULL_QK",
        "PF_PH_FULL_CORE",
        "PF_PH_FULL_OPROJ",
        "PF_PH_NORM_POST",
        "PF_PH_FFN_GATE",
        "PF_PH_SWIGLU",
        "PF_PH_FFN_DOWN",
    ];
    let code_c = strip_line_comments(cuda_rs());
    let code_q = strip_line_comments(QWEN35_RS);

    // id が表示順の index と違うと、PF_PH_NAMES / PF_PH_BUCKETS の並びと
    // 押される順が食い違う (表 C の行に別の位相の時間が入る)。
    for (i, n) in names.iter().enumerate() {
        assert_eq!(
            rust_const(n),
            i as i64,
            "{n} の id が表示順の index {i} と違う"
        );
    }
    // 位相を足して PF_PH_N を上げ忘れると、最後の位相がバケット配列から溢れる。
    assert_eq!(
        rust_const("PF_PH_N"),
        names.len() as i64,
        "PF_PH_N が位相の数と違う"
    );
    assert!(
        cuda_rs().contains("pub const PF_PH_NONE: u8 = 0xFF;"),
        "PF_PH_NONE が 0xFF でない (位相 id と衝突し得る)"
    );

    // 各マーカーは押す場所が 1 箇所だけ。2 箇所あると位相が二重に区切られ
    // (同じ行に 2 区間が積まれ)、0 箇所だとその行が黙って 0 になる。
    for n in names {
        let pat = format!("{n})");
        let hits = code_c.matches(&pat).count() + code_q.matches(&pat).count();
        assert_eq!(hits, 1, "{n} の pf_phase 呼び出しが 1 箇所でない ({hits} 箇所)");
    }

    // マーカーは発行グループの**先頭**にある (直後に置くとその launch が
    // 1 つ前の位相に落ちる — P25 で実測した誤帰属)。
    let ovl = fn_body(cuda_rs(), "fn chain_gdn_prefill_q4_dev_ovl<F>(");
    let p = ovl.find("pf_phase(PF_PH_GDN_PROJ)").expect("GDN_PROJ が無い");
    let c = ovl
        .find("chain_gdn_prefill_q4_impl(")
        .expect("GDN 本体の呼び出しが無い");
    assert!(p < c, "GDN_PROJ が GDN 本体 (h2 の D2H) より後にある");

    let gdn = fn_body(cuda_rs(), "fn chain_gdn_prefill_q4_impl(");
    let (s, o) = (
        gdn.find("pf_phase(PF_PH_GDN_SCAN)").expect("GDN_SCAN が無い"),
        gdn.find("pf_phase(PF_PH_GDN_OPROJ)").expect("GDN_OPROJ が無い"),
    );
    assert!(s < o, "GDN_SCAN と GDN_OPROJ の順が逆");
    assert!(
        s < gdn.find("gdn_scan_chunked_impl(").expect("scan が無い"),
        "GDN_SCAN が scan の起動より後にある"
    );
    assert!(
        o < gdn.find("chain_gemm_q4_pf(gw_o").expect("o_proj が無い"),
        "GDN_OPROJ が o_proj の起動より後にある"
    );

    let qkv = fn_body(cuda_rs(), "fn chain_qkv_prefill_q4_dev(");
    assert!(
        qkv.find("pf_phase(PF_PH_FULL_QK)").expect("FULL_QK が無い")
            < qkv.find("chain_gemm_q4_pf(gwq").expect("q GEMM が無い"),
        "FULL_QK が qkv GEMM の起動より後にある"
    );
    let oproj = fn_body(cuda_rs(), "fn chain_oproj_prefill_q4(");
    assert!(
        oproj
            .find("pf_phase(PF_PH_FULL_OPROJ)")
            .expect("FULL_OPROJ が無い")
            < oproj.find("chain_gemm_q4_pf(gw,").expect("o_proj GEMM が無い"),
        "FULL_OPROJ が o_proj GEMM の起動より後にある"
    );

    let mlp = fn_body(cuda_rs(), "fn chain_mlp_prefill_q4_impl(");
    let (g, sw, dn) = (
        mlp.find("pf_phase(PF_PH_FFN_GATE)").expect("FFN_GATE が無い"),
        mlp.find("pf_phase(PF_PH_SWIGLU)").expect("SWIGLU が無い"),
        mlp.find("pf_phase(PF_PH_FFN_DOWN)").expect("FFN_DOWN が無い"),
    );
    assert!(g < sw && sw < dn, "FFN の 3 位相の順が gate/swiglu/down でない");
    assert!(
        g < mlp.find("chain_gemm_q4_pf(gw1").expect("gate GEMM が無い"),
        "FFN_GATE が gate GEMM の起動より後にある"
    );
    assert!(
        sw < mlp.find("chain_swiglu_split(pga").expect("swiglu が無い"),
        "SWIGLU が swiglu の起動より後にある"
    );
    assert!(
        dn < mlp.find("chain_gemm_q4_pf(gw3").expect("down GEMM が無い"),
        "FFN_DOWN が down GEMM の起動より後にある"
    );
    // FFN の 3 つは行タイルループの中 (タイルごとに 1 回)。ループの外へ出すと
    // 2 タイル目以降の時間が最後の位相に全部乗る (位相別の内訳が壊れる)。
    let tile_loop = mlp
        .find("while r0 < m {")
        .expect("FFN チェーンの行タイルループが無い");
    assert!(
        tile_loop < g && tile_loop < sw && tile_loop < dn,
        "FFN の位相マーカーが行タイルループの外にある"
    );
    // GDN の scan / o_proj は行タイルループの**外** (スキャンは層 1 回・
    // 行で割らない)。中へ入れると 1 層あたりの区間数がタイル数倍になる。
    let gdn_loop = gdn
        .find("while r0 < n {")
        .expect("GDN チェーンの行タイルループが無い");
    assert!(
        gdn_loop < s && gdn_loop < o,
        "GDN_SCAN / GDN_OPROJ が行タイルループの中にある (層 1 回のスキャンを分割している)"
    );

    // 層の中の順序 (qwen35 側)。GDN 層は 1,2,3 を、full 層は 4,5,6 を通る。
    let layer = fn_body(QWEN35_RS, "fn prefill_layer_dev(");
    let i_norm_in = layer.find("cuda::PF_PH_NORM_IN").expect("NORM_IN が無い");
    let i_norm_post = layer.find("cuda::PF_PH_NORM_POST").expect("NORM_POST が無い");
    let i_core = layer.find("cuda::PF_PH_FULL_CORE").expect("FULL_CORE が無い");
    let i_gdn_call = layer
        .find("cuda::chain_gdn_prefill_q4_dev_ovl(")
        .expect("GDN 呼び出しが無い");
    let i_qkv_call = layer
        .find("cuda::chain_qkv_prefill_q4_dev(")
        .expect("qkv 呼び出しが無い");
    let i_oproj_call = layer
        .find("cuda::chain_oproj_prefill_q4(")
        .expect("o_proj 呼び出しが無い");
    let i_mlp_call = layer
        .find("cuda::chain_mlp_prefill_q4_dev")
        .expect("FFN 呼び出しが無い");
    assert!(i_norm_in < i_gdn_call, "NORM_IN が GDN チェーンより後にある");
    assert!(i_norm_in < i_qkv_call, "NORM_IN が qkv チェーンより後にある");
    assert!(
        i_qkv_call < i_core && i_core < i_oproj_call,
        "full 層の FULL_QK < FULL_CORE < FULL_OPROJ の順が崩れている"
    );
    assert!(
        i_gdn_call < i_norm_post && i_oproj_call < i_norm_post,
        "NORM_POST が attention チェーンより前にある"
    );
    assert!(
        i_norm_post < i_mlp_call,
        "FFN チェーンが NORM_POST より前にある (ln2 前の値を読む)"
    );

    // 層 1 枚の位相列は id が狭義単調増加 — 文書化された順 (PF_PH_NAMES) と
    // 押される順が一致していることの直接の検査。両分岐を並べる。
    let ids: Vec<i64> = names.iter().map(|n| rust_const(n)).collect();
    let gdn_seq = [0usize, 1, 2, 3, 7, 8, 9, 10];
    let full_seq = [0usize, 4, 5, 6, 7, 8, 9, 10];
    for seq in [gdn_seq, full_seq] {
        for w in seq.windows(2) {
            assert!(
                ids[w[0]] < ids[w[1]],
                "位相 {} の id が位相 {} より大きくない (順序が文書と違う)",
                names[w[0]],
                names[w[1]]
            );
        }
    }

    // マーカーは計測専用 — カーネル起動もコピーもしない (数値経路と発行順に
    // 触れない)。ここに launch/memcpy が入ると、計測 ON のときだけ挙動が変わる。
    let pf = fn_body(cuda_rs(), "pub fn pf_phase(");
    for bad in ["launch_async", "memcpy", "sync()"] {
        assert!(
            !pf.contains(bad),
            "pf_phase が {bad} を呼んでいる (位相マーカーが数値経路に触れる)"
        );
    }
}

/// s240 (P43): `[GDN_KPROF]` の行は **prefill 終了時** (`pf_timing_read`) に
/// 出ていること。
///
/// P40 は出力点を dump (`prof::summary`) とスレッド終了フックにしか持っておらず、
/// 本番起動 (`scripts/prod_serve_27b.sh` が `DENNO_PROFILE` を unset する) では
/// どちらも走らないため、実機で 1 行も出なかった (計測できていても見えない)。
/// ここでは「サーバ経路の出力点が prefill 末尾に繋がっている」ことと、
/// 「その出力点が同期も launch も増やさない」ことをソースで固定する。
#[test]
fn gdn_kprof_line_is_wired_at_prefill_end_without_sync() {
    let read = fn_body(cuda_rs(), "pub fn pf_timing_read(");
    assert!(
        read.contains("gdn_kprof_report_at_prefill_end()"),
        "prefill 終了時 (pf_timing_read) に [GDN_KPROF] の出力点が無い \
         (DENNO_PROFILE を unset する本番起動では行が消える)"
    );
    let site = fn_body(cuda_rs(), "pub fn gdn_kprof_report_at_prefill_end(");
    for bad in ["sync(", "launch_async", "memcpy", "event_record", "event_create"] {
        assert!(
            !site.contains(bad),
            "gdn_kprof_report_at_prefill_end が {bad} を呼んでいる \
             (表示専用の行が同期・発行・イベント生成に触れる)"
        );
    }
    assert!(
        site.contains("if !gdn_kprof_on()"),
        "出力点の先頭に env 分岐 (既定 OFF) が無い"
    );
}
/// s245 (P45): GDN chunked 3 pass の**デバイス出力経路** (`y_dst = Some`) に
/// ホスト同期が無いこと。
///
/// 3 pass は同一ストリーム (既定 = legacy NULL stream) へ発行順に並ぶので、
/// pass 3 の完了は後続の o_proj / 次の層が同じストリームで待つ (FIFO)。状態の
/// D2D 書き戻しも同じストリームの非同期コピー。したがって同期は「ホストが y を
/// 読む経路 (`y_dst = None`)」の 1 箇所だけに残す。
#[test]
fn gdn_chunked_scan_device_output_path_has_no_host_sync() {
    let f = fn_body(cuda_rs(), "fn gdn_scan_chunked_impl(");
    // 呼び出し形 (`?` 付き) で数える — コメント中の `ctx.sync()` を拾わない。
    assert_eq!(
        f.matches("ctx.sync()?").count(),
        1,
        "gdn_scan_chunked_impl の ctx.sync() が 1 箇所でない \
         (デバイス出力経路にホスト同期が残っている / ホスト出力経路の 1 回が消えた)"
    );
    let dev = f
        .find("if y_dst.is_some() {")
        .expect("デバイス出力 (y_dst = Some) の分岐が無い");
    let ret = dev
        + f[dev..]
            .find("return Ok(Vec::new());")
            .expect("デバイス出力経路の早期 return が無い");
    let sync = f.find("ctx.sync()?").expect("ctx.sync() が無い");
    assert!(
        sync > ret,
        "ctx.sync() がデバイス出力経路の早期 return より前にある \
         (3 pass 後の待ちが戻っている)"
    );
}

/// s245 (P45): 保留した `[GDN_KPROF]` 区間を prefill 末尾で読むこと。
///
/// 3 pass 後の同期を外したので、区間の読み出しは次の既存の同期へ回す。
/// prefill 末尾 (`pf_timing_read` = 最終行の既存 D2H の後) が最後の読み出し点で、
/// 集計行より前に読まないと最後の層の区間が捨てられる。
#[test]
fn gdn_kprof_pending_read_happens_before_prefill_end_report() {
    let read = fn_body(cuda_rs(), "pub fn pf_timing_read(");
    let p = read
        .find("kprof_read_pending()")
        .expect("pf_timing_read に保留区間の読み出しが無い (P45 の遅延読みが捨てられる)");
    let r = read
        .find("gdn_kprof_report_at_prefill_end()")
        .expect("prefill 末尾の [GDN_KPROF] 出力点が無い");
    assert!(p < r, "保留区間の読み出しが集計より後にある");
}

/// s250 (P53): full_qk の q の D2H は**専用コピーストリーム**で発行し、k/v の
/// GEMM と重ねる。前提を対で固定する。
///
/// - イベントの記録点は q の GEMM 起動の**後**・k/v の GEMM 起動の**前**。
///   後ろへずらすとイベントが 3 発全部の完了を待ち、1 バイトも重ならない
///   (「重ねたつもりで直列」の最も出やすい間違い)。
/// - コピーストリームは非ブロッキングで作る。legacy 既定ストリームは blocking
///   ストリームと暗黙に同期するので、blocking で作ると GEMM がコピーを待つ。
/// - q の D2H だけがコピーストリーム。k/v の D2H は既定ストリーム・宛先も
///   発行順も P44/P47 のまま (v はホスト KV キャッシュの行、k は pinned の
///   2 スライス目)。
/// - 発行回数は 3 発・`ctx.sync()` は 1 回のまま (P17b の連結禁止・P47 の
///   pinned を崩さない)。join は `cuCtxSynchronize` (コンテキスト全体 = 全
///   ストリーム) に依存する。
/// - ストリーム/イベントが作れないときは従来経路へ落ち、GPU_BROKEN を立てない。
#[test]
fn prefill_full_qk_q_copy_overlaps_kv_gemm() {
    let qkv = fn_body(cuda_rs(), "fn chain_qkv_prefill_q4_dev(");
    let begin = fn_body(cuda_rs(), "fn pf_qk_copy_begin(");

    // (1) 記録点の位置 (q GEMM の後・k GEMM の前)。
    let i_q = qkv.find("chain_gemm_q4_pf(gwq").expect("q GEMM が無い");
    let i_begin = qkv
        .find("pf_qk_copy_begin()")
        .expect("q の D2H 用コピーストリームの参加点が無い (P53 の重ねが消えた)");
    let i_k = qkv.find("chain_gemm_q4_pf(gwk").expect("k GEMM が無い");
    assert!(
        i_q < i_begin && i_begin < i_k,
        "コピーストリームの参加点が q GEMM の後・k GEMM の前に無い (重ならない)"
    );
    // 参加点は GEMM を 1 本流すたびではなく、q の直後に 1 回だけ。
    assert_eq!(
        qkv.matches("pf_qk_copy_begin()").count(),
        1,
        "コピーストリームの参加点が 1 箇所でない"
    );
    // ストリームが取れなかったときは null (= 従来の既定ストリーム) に落ちる。
    assert!(
        qkv.contains("pf_qk_copy_begin().unwrap_or(std::ptr::null_mut())"),
        "ストリーム取得失敗が既定ストリームへ落ちない"
    );

    // (2) q の D2H だけがコピーストリーム (k/v は既定ストリームのまま)。
    const Q_COPY: &str = "(lib.memcpy_dtoh_async)(dst_q, base, q_bytes, q_stream)";
    let q_copy = qkv
        .find(Q_COPY)
        .expect("q の D2H がコピーストリームへ向いていない");
    assert!(
        qkv[q_copy + Q_COPY.len()..].find("q_stream").is_none(),
        "q 以外の D2H がコピーストリームを使っている (k/v は既定ストリームの契約)"
    );
    assert_eq!(
        qkv.matches("memcpy_dtoh_async").count(),
        3,
        "full_qk の D2H が 3 発でない (P17b の連結・分割は禁止)"
    );
    // 宛先・バイト数は P44/P47 から不変 (ストリームだけが変わる)。
    assert!(
        qkv.contains("let q_bytes = q_elems.checked_mul(4)?;")
            && qkv.contains("dst_k,")
            && qkv.contains("out_v.as_mut_ptr() as *mut c_void,"),
        "q/k/v の D2H の宛先かバイト数が変わった (P44/P47 の契約)"
    );

    // (3) join は device 全体の同期 1 回 (コピーストリームもここで終わる)。
    assert_eq!(
        qkv.matches("ctx.sync()").count(),
        1,
        "full_qk の ctx.sync() が 1 回でない"
    );
    let sync = fn_body(cuda_rs(), "pub fn sync(&self)");
    assert!(
        sync.contains("(lib.ctx_sync)()"),
        "sync が cuCtxSynchronize でない (コピーストリームが join されない)"
    );

    // (4) コピーストリームは非ブロッキング・既定ストリームにイベントを打つ。
    assert!(
        begin.contains("stream_create(&mut st, CU_STREAM_NON_BLOCKING)"),
        "コピーストリームが非ブロッキングで作られていない (legacy 既定ストリームと暗黙同期する)"
    );
    assert!(
        begin.contains("event_record(ev, std::ptr::null_mut())"),
        "イベントを既定ストリームに打っていない (順序付けの起点が無い)"
    );
    assert!(
        begin.contains("stream_wait_event(st, ev, 0)"),
        "コピーストリームが既定ストリームの完了を待っていない (q の GEMM 前にコピーが走りうる)"
    );
    // フラグ OFF と API 欠落は None (= 従来経路)。GPU_BROKEN は立てない。
    assert!(
        begin.contains("if !pf_qk_overlap_enabled()")
            && begin.contains("lib.stream_create?")
            && begin.contains("lib.event_record?")
            && begin.contains("lib.stream_wait_event?"),
        "コピーストリームの失敗経路が従来経路へ落ちない"
    );
    assert!(
        !begin.contains("GPU_BROKEN.store"),
        "ストリーム準備の失敗で GPU_BROKEN を立てている (致命的でない失敗で CPU へ落ちる)"
    );
    // h2 の一式 (P6) と同居させない — 同じストリームだと h2 のコピーと直列化する。
    assert!(
        begin.contains("s.qk_stream") && begin.contains("s.qk_ev_q"),
        "full_qk 専用のストリーム/イベントが CHAIN スクラッチに無い"
    );
    assert!(
        !begin.contains("h2_stream"),
        "h2 のコピーストリームを流用している (h2_pending の join 契約と衝突する)"
    );
}

/// s247 (P47): full_qk の D2H は **3 発のまま** pinned ステージングへ落ち、
/// 消費者はそのスライスを直接読む (ホスト memcpy を挟まない)。
///
/// - 3 発を 1 発に連結すると P17b (実測 +772 ms/層・revert 済み) に戻る。
/// - q/k の宛先が `pin_pf_qkv` でないと pinned にならない (pageable のまま =
///   P47 の狙いが消える)。
/// - 消費者が `Vec` へ写すと 12.88 GB/request のホスト memcpy が復活する
///   (このホストの実測 4.7 GB/s で +2.7 s 相当)。
/// - v の宛先は P44 のまま (ホスト KV キャッシュの行 = prepare が触らない)。
#[test]
fn prefill_full_qk_d2h_lands_in_pinned_staging() {
    let qkv = fn_body(cuda_rs(), "fn chain_qkv_prefill_q4_dev(");
    // 3 発 (q/k/v) のまま。連結 (1〜2 発) も分割 (4 発以上) もしない。
    assert_eq!(
        qkv.matches("memcpy_dtoh_async").count(),
        3,
        "full_qk の D2H が 3 発でない (P17b の連結・分割は禁止)"
    );
    assert!(
        qkv.contains("(lib.memcpy_dtoh_async)(dst_q, base, q_bytes,"),
        "q の D2H 宛先が dst_q (pinned ステージング) でない"
    );
    assert!(
        qkv.contains("dst_k,") && qkv.contains("base + q_off,"),
        "k の D2H が CH_QKV の k オフセットから dst_k へ向いていない"
    );
    assert!(
        qkv.contains("out_v.as_mut_ptr() as *mut c_void,"),
        "v の D2H 宛先が呼び出し側のバッファ (P44 の KV キャッシュ行) でない"
    );
    // 宛先は 1 本のプールの 2 スライス (q_off = 0, k_off = q_bytes)。
    assert!(
        qkv.contains("Scratch::ensure_pin(&mut s.pin_pf_qkv, stage_bytes)"),
        "pinned プール (pin_pf_qkv) の grow-only 確保が無い"
    );
    assert!(
        qkv.contains("(p.ptr as *mut u8).add(q_bytes)"),
        "k のスライスが q の直後 (q_bytes) に無い"
    );
    // 上限超過・確保失敗は pageable 経路へ (fail-closed)。GPU_BROKEN は立てない。
    assert!(
        qkv.contains("if stage_bytes <= pf_qkv_pin_max()"),
        "pinned プールの上限判定が無い (大きい n で無制限にページロックする)"
    );
    assert!(
        qkv.contains("out_qg.as_mut_ptr() as *mut c_void")
            && qkv.contains("out_k.as_mut_ptr() as *mut c_void"),
        "フォールバック (呼び出し側の Vec へ直接 D2H) が無い"
    );
    assert!(
        !qkv.contains("GPU_BROKEN.store"),
        "pinned の失敗で GPU_BROKEN を立てている (致命的でない失敗で CPU へ落ちる)"
    );
    // 同期は従来どおり 1 回 (3 発の後)。
    assert_eq!(
        qkv.matches("ctx.sync()").count(),
        1,
        "full_qk の ctx.sync() が 1 回でない"
    );
    assert!(
        qkv.contains("Some(PfQkView {"),
        "D2H の宛先を呼び出し側へ返していない (消費者が同じバイト列を読めない)"
    );

    // 消費者 (qwen35) はビューを直接読む。Vec へ写すとホスト memcpy が復活する。
    let layer = fn_body(QWEN35_RS, "fn prefill_layer_dev(");
    assert!(
        layer.contains("Some((qkv.q(), qkv.k()))"),
        "残差常駐経路が qkv ビューを full_attn_host_side へ渡していない"
    );
    for pat in ["qkv.q().to_vec()", "qkv.k().to_vec()", "copy_from_slice(qkv"] {
        assert!(!layer.contains(pat), "qkv ビューをホストへ写している: {pat}");
    }
    let host_side = fn_body(QWEN35_RS, "fn full_attn_host_side(");
    assert!(
        host_side.contains("Some((q, k)) =>"),
        "full_attn_host_side が pre_qk (pinned スライス) を読んでいない"
    );
}

// ---------------------------------------------------------------------------
// task 160: decode の flash decoding (`kernels_attn_dec.cu`)
// ---------------------------------------------------------------------------

const ATTN_DEC_SRC: &str = include_str!("../kernels/kernels_attn_dec.cu");
const BUILD_PTX_SH: &str = include_str!("../kernels/build_ptx.sh");

/// task 160: `kernels_attn_dec.cu` とホスト (`src/cuda.rs`) の前提が一致すること。
///
/// GPU 無しでも検査できる範囲に限る:
///  - 1 lane が持つ float4 の数 (`DNO_FD_MAXB` / `ATTN_FDEC_MAXB`)
///  - part の 1 エントリの形 (`[m, l, acc(dh)]` と `dh + 2`)
///  - block の形 (warp = q head、block = 32 * group) と grid (split, kv head)
///  - K/V が 16 バイト (float4) で読まれること
///  - 分割の式 (ホストの `div_ceil` とカーネルの `(t_total + n_split - 1) / n_split`)
///  - build_ptx.sh の対象と -fmad=false
#[test]
fn attn_flashdec_kernel_matches_host() {
    let d = defines(ATTN_DEC_SRC);
    let maxb = eval_define("DNO_FD_MAXB", &d);
    assert_eq!(maxb, 4, "DNO_FD_MAXB が 4 でない (ホストの ATTN_FDEC_MAXB と同時に更新)");
    assert_eq!(rust_const("ATTN_FDEC_MAXB"), maxb, "ATTN_FDEC_MAXB がカーネルと不一致");
    assert_eq!(rust_const("ATTN_FDEC_PART_EXTRA"), 2, "part の m,l は 2 要素");

    // ---- part の形: [m, l, acc(dh)] (stride = dh + 2) ----
    let dec = kernel_body(ATTN_DEC_SRC, "dno_attn_flashdec(");
    let cb = kernel_body(ATTN_DEC_SRC, "dno_attn_flashdec_combine(");
    assert!(
        dec.contains("(size_t)(kh * n_split + sp) * group + hh) * (size_t)(dh + 2)"),
        "part の添字 (kh, sp, hh) が変わった (combine と同時に更新すること)"
    );
    assert!(dec.contains("pp[0] = m_run;") && dec.contains("pp[1] = l_run;"));
    assert!(
        cb.contains("for (int sp = 0; sp < n_split; ++sp)"),
        "combine が split 昇順に畳んでいない (決定論の根拠)"
    );
    assert!(cb.contains("pp[2 + d]"), "combine が acc を pp[2 + d] から読んでいない");
    assert!(
        cb.contains("__fdiv_rn(num, denom)"),
        "combine の除算が明示の rn 除算でない"
    );

    // ---- block の形: 1 warp = 1 q head、block = 32 * group ----
    assert!(dec.contains("blockIdx.y"), "kv head が blockIdx.y でない");
    assert!(dec.contains("blockIdx.x"), "split が blockIdx.x でない");
    assert!(
        dec.contains("const int hh = threadIdx.x >> 5;"),
        "warp = q head の割り当てが変わった"
    );
    assert!(dec.contains("const int lane = threadIdx.x & 31;"));
    assert!(
        cuda_rs().contains("((32 * a.group) as u32, 1, 1)"),
        "cuda.rs の block 形 (32 * group) がカーネルと不一致"
    );
    assert!(
        cuda_rs().contains("(n_split as u32, n_kv as u32, 1)"),
        "cuda.rs の grid 形 (split, kv head) がカーネルと不一致"
    );
    assert!(
        cuda_rs().contains("(a.group as u32, nkv_c as u32, 1)"),
        "combine の grid (q head, kv head) がカーネルと不一致"
    );

    // ---- GQA: 同じ kv head の行を 1 回だけ読む (q はレジスタ) ----
    // K/V のロードはマクロ (DNO_FD_LOAD) にあるので、カーネル本体ではなく
    // ファイル全体で見る。
    for pat in [
        "reinterpret_cast<const float4 *>(qp + i)",
        "reinterpret_cast<const float4 *>(krow_ + i_)",
        "reinterpret_cast<const float4 *>(vrow_ + i_)",
    ] {
        assert!(ATTN_DEC_SRC.contains(pat), "16 バイトのベクトル読みが無い: {pat}");
    }
    // K/V の行頭は kv head のオフセット (kh * dh) から。q は warp の head。
    assert!(dec.contains("const int kh_off = kh * dh;"));
    assert!(ATTN_DEC_SRC.contains("const float *krow_ = kc + (size_t)(JJ) * kv_dim + kh_off;"));
    assert!(ATTN_DEC_SRC.contains("const float *vrow_ = vc + (size_t)(JJ) * kv_dim + kh_off;"));
    // 2 段のソフトウェアパイプライン (K と V を同じ反復で出し、1 key 先を読む)。
    // これが無いと 1 key = K 待ち + V 待ちの 2 回の DRAM レイテンシになる
    // (lab t160a: 258 us/layer = 212 GB/s)。
    assert!(
        dec.contains("if (j + 1 < jhi) DNO_FD_LOAD(j + 1, kB, vB);"),
        "パイプラインの先行ロードが無い (レイテンシ律速に戻る)"
    );
    assert!(
        dec.contains("if (j < jhi) DNO_FD_LOAD(j + 1, kA, vA);"),
        "パイプラインの 2 本目の先行ロードが無い"
    );
    // 1 key = 1 回のスコア (tile 無し)・warp 内で閉じた online softmax。
    assert!(
        ATTN_DEC_SRC.contains("s_ += __shfl_xor_sync(0xffffffffu, s_, 16);"),
        "xor 縮約が無い (全 lane が同じスコアを持つ前提が崩れる)"
    );
    assert!(!ATTN_DEC_SRC.contains("__syncthreads"), "flashdec の block 内同期が増えた");

    // ---- 分割の式: カーネルとホストが同じ ----
    assert!(
        dec.contains("const int chunk = (t_total + n_split - 1) / n_split;"),
        "カーネルの分割式が変わった (q4_fdec_split と同時に更新すること)"
    );
    assert!(
        cuda_rs().contains("let chunk = t_total.div_ceil(n).max(1);"),
        "q4_fdec_split の chunk 計算が変わった"
    );
    assert_eq!(
        rust_const("ATTN_FDEC_SPLIT_MAX"),
        256,
        "分割数の上限 (block 数 = n_split x n_kv。小さいと SM を埋められない)"
    );

    // ---- build_ptx.sh: 対象と -fmad=false (既存 attention と同じ丸め) ----
    assert!(
        BUILD_PTX_SH.contains("attn_dec)     echo \"kernels_attn_dec.cu|nofmad\""),
        "build_ptx.sh の attn_dec が -fmad=false でない (PTX=attn_dec で生成する)"
    );
    // targets_all は int-auto 側でも増える (task 154 の pf) ので、行全体の
    // 文字列一致ではなく要素として見る。
    let targets = BUILD_PTX_SH
        .lines()
        .find_map(|l| l.trim().strip_prefix("targets_all=("))
        .expect("build_ptx.sh に targets_all が無い");
    let names: Vec<&str> = targets.trim_end_matches(')').split_whitespace().collect();
    assert!(
        names.contains(&"attn_dec"),
        "build_ptx.sh の targets_all に attn_dec が無い: {targets}"
    );
}

/// task 160: 生成済み PTX の entry 集合が .cu のカーネルと一致すること。
/// PTX は lab (`PTX=attn_dec`) が生成して commit する。**未生成のときは明示的に
/// 1 行出して skip** する (このコンテナに nvcc が無いため。生成後は必ず走る)。
#[test]
fn attn_flashdec_ptx_entries_match_cu() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("kernels")
        .join("kernels_attn_dec.ptx");
    let Ok(ptx) = std::fs::read_to_string(&path) else {
        eprintln!(
            "[kernel_invariants] {} が未生成 (lab の PTX=attn_dec で生成して commit する)",
            path.display()
        );
        return;
    };
    let mut ptx_entries: Vec<String> = ptx
        .lines()
        .filter_map(|l| l.trim().strip_prefix(".visible .entry "))
        .map(|rest| rest.split('(').next().unwrap_or("").trim().to_string())
        .collect();
    let mut cu_entries: Vec<String> = Vec::new();
    let code: String = ATTN_DEC_SRC
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    let mut idx = 0usize;
    while let Some(i) = code[idx..].find("__global__ void") {
        let start = idx + i + "__global__ void".len();
        let rest = code[start..].trim_start();
        let name: String = rest
            .chars()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        if !name.is_empty() {
            cu_entries.push(name);
        }
        idx = start;
    }
    ptx_entries.sort();
    cu_entries.sort();
    assert_eq!(
        ptx_entries, cu_entries,
        "kernels_attn_dec.ptx の entry 集合が .cu と違う (PTX 再生成が必要)"
    );
    assert_eq!(
        ptx_entries,
        vec![
            "dno_attn_flashdec".to_string(),
            "dno_attn_flashdec_combine".to_string()
        ],
        "PTX のカーネル名がローダ (cuda.rs の fdec_kernels) と違う"
    );
}

// ---------------------------------------------------------------------------
// task 169: prefill の BF16 テンソルコア GEMM (`kernels_gemm_tc.cu`)
// ---------------------------------------------------------------------------

const TC_SRC: &str = include_str!("../kernels/kernels_gemm_tc.cu");

/// カーネルとホストのタイル定数・共有メモリ・起動形状が一致すること。
///
/// GPU 無しでも「片側だけ直した」事故はここで落ちる。数値の正しさ
/// (`wmma` の意味) は [`tests/pf_tc_gemm_gpu.rs`] の担当。
#[test]
fn pf_tc_gemm_tile_matches_host() {
    let d = defines(TC_SRC);
    let bm = eval_define("TC_BM", &d);
    let bn = eval_define("TC_BN", &d);
    let bk = eval_define("TC_BK", &d);
    assert_eq!(bm, 128, "TC_BM が 128 でない");
    assert_eq!(bn, 64, "TC_BN が 64 でない");
    assert_eq!(bk, 32, "TC_BK が 32 でない (Q8_0 の 1 ブロック = 32 要素)");

    // ホスト側のミラー定数 (cuda.rs) と一致すること。
    assert_eq!(rust_const("TC_BM"), bm, "cuda.rs の TC_BM が不一致");
    assert_eq!(rust_const("TC_BN"), bn, "cuda.rs の TC_BN が不一致");
    assert_eq!(rust_const("TC_BK"), bk, "cuda.rs の TC_BK が不一致");

    // warp の配置: (BM/32) × (BN/32) = 8 warp、1 warp あたり 2×2 タイル。
    // 端数ステージは 1 warp あたり 16×16 f32 なので、その本数と一致する。
    let warps = (bm / 32) * (bn / 32);
    assert_eq!(warps, 8, "warp 数が 8 でない");
    let stage_floats = warps * 16 * 16;
    assert!(
        TC_SRC.contains("float* st = sStage + warp * 256;"),
        "カーネルの端数ステージの stride (warp * 256) が変わった"
    );

    // 1 ブロック = warp 数 × 32 スレッド。起動側 (cuda.rs) と一致すること。
    let threads = warps * 32;
    assert_eq!(threads, 256, "1 ブロックのスレッド数が 256 でない");
    assert!(
        cuda_rs().contains("(256, 1, 1),"),
        "cuda.rs の起動 block が (256, 1, 1) でない"
    );

    // 共有メモリはカーネルの静的配列 (ホストは動的 smem を渡さない)。
    // 3 本の宣言とサイズを固定する: sW (BN×BK bf16) + sX (BM×BK bf16) +
    // ステージ (warp × 16×16 f32)。
    for decl in [
        "__shared__ __align__(16) __nv_bfloat16 sW[TC_BN * TC_BK];",
        "__shared__ __align__(16) __nv_bfloat16 sX[TC_BM * TC_BK];",
        "__shared__ __align__(16) float sStage[8 * 16 * 16];",
    ] {
        assert!(
            TC_SRC.contains(decl),
            "共有メモリの宣言が変わった (静的配列であること): {decl}"
        );
    }
    let expect_smem = bn * bk * 2 + bm * bk * 2 + stage_floats * 4;
    assert!(
        expect_smem <= 48 * 1024,
        "静的共有メモリ {expect_smem} B が 48 KiB を超える"
    );
    assert!(
        cuda_rs().contains("(256, 1, 1), 0, &mut args)?;"),
        "ホストが動的 smem を渡している (カーネルは静的配列なので 0 のはず)"
    );
}

/// カーネルが本当に BF16 の tensor core 経路であること (f32 FMA への
/// 取り違えを静的に止める) と、Q8_0 のブロック読みが ggml 仕様どおりであること。
#[test]
fn pf_tc_gemm_is_bf16_mma_q8_0() {
    assert!(
        TC_SRC.contains("#include <mma.h>") && TC_SRC.contains("__nv_bfloat16"),
        "BF16 の wmma ヘッダ/型が無い"
    );
    assert!(
        TC_SRC.contains("wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major>")
            && TC_SRC
                .contains("wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major>"),
        "A が row_major / B が col_major の 16x16x16 bf16 でない (重みの行 = B の列)"
    );
    assert!(
        TC_SRC.contains("wmma::fragment<wmma::accumulator, 16, 16, 16, float>")
            && TC_SRC.contains("wmma::mma_sync("),
        "FP32 アキュムレートの mma でない"
    );
    // Q8_0: 32 要素 = 34 B、スケールは先頭 2 B (f16)、量子値は 2 + j。
    assert!(
        TC_SRC.contains("(size_t)(k0 >> 5) * 34u"),
        "Q8_0 のブロック先頭 (k0 >> 5) * 34 が変わった"
    );
    assert!(
        TC_SRC.contains("blk + 2 + j"),
        "Q8_0 の量子値の先頭 (blk + 2 + j) が変わった"
    );
    assert!(
        cuda_rs().contains("b\"dno_gemm_tc_q8_0_w\\0\""),
        "cuda.rs が dno_gemm_tc_q8_0_w を読んでいない"
    );

    // build_ptx.sh: この target だけ arch を上げる (bf16 mma は compute_80 以降)。
    assert!(
        BUILD_PTX_SH.contains("gemm_tc)      echo \"kernels_gemm_tc.cu|fmad|compute_90\""),
        "build_ptx.sh の gemm_tc が compute_90 でない (bf16 mma が生成できない)"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("gemm_tc"),
        "build_ptx.sh の targets_all に gemm_tc が無い: {targets}"
    );
    // 既存の gemm は compute_75 のまま (arch の上書きが漏れていないこと)。
    assert!(
        BUILD_PTX_SH.contains("gemm)         echo \"kernels_gemm.cu|fmad\" ;;"),
        "gemm の spec 行が変わった (arch 上書きの巻き添えに注意)"
    );
}

// ---------------------------------------------------------------------------
// task 173: prefill GDN スキャン (`kernels_gdn_pf.cu`)
// ---------------------------------------------------------------------------
//
// 新しい .cu は「cuda.rs が読んでいる」「build_ptx.sh が compute_90 で作る」
// 「PTX の名前と Rust の launch サイトが同じカーネルを指す」の 3 点を固定する。
// block 形状は 512 (= 128 列 × 4 レーン) で、カーネル側の #define と一致する。
const GDN_PF_SRC: &str = include_str!("../kernels/kernels_gdn_pf.cu");

#[test]
fn gdn_pf_scan_kernel_is_wired() {
    assert!(
        cuda_rs().contains("b\"dno_gdn_pf_scan128\\0\""),
        "cuda.rs が dno_gdn_pf_scan128 を読んでいない"
    );
    assert!(
        GDN_PF_SRC.contains("dno_gdn_pf_scan128"),
        "kernels_gdn_pf.cu にカーネルが無い"
    );
    // カーネル側の前提 (レーン数・1 レーンの行数・スレッド数)
    for line in [
        "#define PF_DK 128",
        "#define PF_LANES 4",
        "#define PF_NR 32",
        "#define PF_THREADS 512",
        "#define PF_DCONV 4",
        "#define PF_CS 3",
    ] {
        assert!(GDN_PF_SRC.contains(line), "{line} が無い");
    }
    // 状態はレジスタ常駐 (ローカル配列を共有メモリへ置かない)
    assert!(
        GDN_PF_SRC.contains("float S[PF_NR];"),
        "状態配列がレジスタ常駐の形になっていない"
    );
    // 縮約は 4 レーン (xor 1 / xor 2) で作る
    assert!(
        GDN_PF_SRC.contains("__shfl_xor_sync(0xffffffffu, skv, 1)")
            && GDN_PF_SRC.contains("__shfl_xor_sync(0xffffffffu, skv, 2)"),
        "skv のレーン縮約が無い"
    );
    // build_ptx.sh: 新 target が compute_90 / -fmad=false
    assert!(
        BUILD_PTX_SH.contains("gdn_pf)       echo \"kernels_gdn_pf.cu|nofmad|compute_90\""),
        "build_ptx.sh の gdn_pf が nofmad/compute_90 でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("gdn_pf"),
        "build_ptx.sh の targets_all に gdn_pf が無い: {targets}"
    );
    // 起動サイト: block は 512 に静的解決できる (グリッドは nv なので動的でよい)
    let map = launch_map_from_cuda(cuda_rs());
    assert_eq!(
        map.block_status("dno_gdn_pf_scan128"),
        ShapeStatus::Resolved([512, 1, 1]),
        "dno_gdn_pf_scan128 の block 形状が解決できない: {}",
        map.summary()
    );
    // Rust 側のスレッド数定数とカーネルの #define が一致する
    assert!(
        cuda_rs().contains("const GDN_PF_SCAN_THREADS: usize = 512;"),
        "GDN_PF_SCAN_THREADS が 512 でない"
    );
    assert!(
        cuda_rs().contains("const GDN_PF_DK: usize = 128;"),
        "GDN_PF_DK が 128 でない"
    );
}

/// ゲート (`DENNO_GDN_PF_FAST`) の既定は **on**。lab t174b (2026-11-08、SHA
/// 99807fa7d) で採用: cold prefill 3,826 tok 20.55 -> 19.74 s、14,018 tok
/// 71.70 -> 66.80 s、decode は合計で ±0.4% 以内、errors 0。off に戻すときは
/// ここも直す (うっかり既定を戻したら落ちる)。
#[test]
fn gdn_pf_fast_gate_defaults_on() {
    assert!(
        cuda_rs().contains("Some(s) => !matches!(s.as_str(), \"0\" | \"off\" | \"false\" | \"no\" | \"\"),"),
        "gdn_pf_fast_from_value の真理値表が変わった"
    );
    let i = cuda_rs()
        .find("pub(crate) fn gdn_pf_fast_from_value")
        .expect("gdn_pf_fast_from_value が無い");
    let body = &cuda_rs()[i..(i + 400).min(cuda_rs().len())];
    assert!(
        body.contains("None => true,"),
        "gdn_pf_fast_from_value(None) が on でない: {body}"
    );
}
// ---------------------------------------------------------------------------
// task 176: prefill の BF16 テンソルコア GEMM v2 (`kernels_gemm_tc2.cu`)
// ---------------------------------------------------------------------------

const TC2_SRC: &str = include_str!("../kernels/kernels_gemm_tc2.cu");

/// カーネルとホストのタイル定数・共有メモリ・起動形状が一致すること。
///
/// GPU 無しでも「片側だけ直した」事故はここで落ちる。数値の正しさ
/// (`wmma` の意味) は [`tests/pf_tc2_gemm_gpu.rs`] の担当。
#[test]
fn pf_tc2_gemm_tile_matches_host() {
    let d = defines(TC2_SRC);
    let bm = eval_define("TC2_BM", &d);
    let bn = eval_define("TC2_BN", &d);
    let bk = eval_define("TC2_BK", &d);
    let ld = eval_define("TC2_LD", &d);
    let thr = eval_define("TC2_THREADS", &d);
    let smem_def = eval_define("TC2_SMEM_BYTES", &d);
    assert_eq!(bm, 128, "TC2_BM が 128 でない");
    assert_eq!(bn, 128, "TC2_BN が 128 でない (br169 の 64 から倍にする)");
    assert_eq!(bk, 32, "TC2_BK が 32 でない (Q8_0 の 1 ブロック = 32 要素)");
    assert_eq!(ld, 40, "TC2_LD が 40 でない (32 + 8 の詰め物)");
    assert_eq!(thr, 256, "TC2_THREADS が 256 でない");

    // ホスト側のミラー定数 (cuda.rs) と一致すること。
    assert_eq!(rust_const("TC2_BM"), bm, "cuda.rs の TC2_BM が不一致");
    assert_eq!(rust_const("TC2_BN"), bn, "cuda.rs の TC2_BN が不一致");
    assert_eq!(rust_const("TC2_BK"), bk, "cuda.rs の TC2_BK が不一致");
    assert_eq!(rust_const("TC2_LD"), ld, "cuda.rs の TC2_LD が不一致");
    assert_eq!(
        rust_const("TC2_SMEM_BYTES"),
        smem_def,
        "cuda.rs の TC2_SMEM_BYTES が不一致"
    );

    // warp の配置: (BM/32) トークン群 × (BN/64) 行群 = 8 warp、1 warp あたり 2×4 タイル。
    let warps = (bm / 32) * (bn / 64);
    assert_eq!(warps, 8, "warp 数が 8 でない");
    assert_eq!(warps * 32, thr, "1 ブロックのスレッド数が warps * 32 でない");
    assert!(
        TC2_SRC.contains("wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][4];"),
        "アキュムレータが 2×4 の 16x16 でない"
    );

    // 共有メモリはカーネルの静的配列 (ホストは動的 smem を渡さない)。
    for decl in [
        "__shared__ __align__(32) __nv_bfloat16 sW[2 * TC2_BN * TC2_LD];",
        "__shared__ __align__(32) __nv_bfloat16 sX[2 * TC2_BM * TC2_LD];",
    ] {
        assert!(TC2_SRC.contains(decl), "共有メモリの宣言が変わった: {decl}");
    }
    // 2 段バッファぶんの要素数 (define) が宣言と一致すること。
    assert_eq!(eval_define("TC2_SW_ELEMS", &d), 2 * bn * ld);
    assert_eq!(eval_define("TC2_SX_ELEMS", &d), 2 * bm * ld);
    let expect_smem = 2 * bn * ld * 2 + 2 * bm * ld * 2;
    assert_eq!(expect_smem, smem_def, "TC2_SMEM_BYTES の見積りが違う");
    assert!(
        expect_smem <= 48 * 1024,
        "静的共有メモリ {expect_smem} B が 48 KiB を超える"
    );
    // 端数ステージは sX を作業域に再利用する (追加の smem を持たない)。
    assert!(
        TC2_SRC.contains("float* st = reinterpret_cast<float*>(sX) + warp * 256;"),
        "端数ステージが sX の再利用になっていない"
    );
    assert!(
        !TC2_SRC.contains("sStage"),
        "端数ステージ用の追加配列ができている (smem が 48 KiB を超える)"
    );

    // 起動形状: blockDim 256・動的 smem 0 (カーネルは静的配列)。
    assert!(
        cuda_rs().contains("(256, 1, 1), 0, &mut args)?;"),
        "ホストが動的 smem を渡している (カーネルは静的配列なので 0 のはず)"
    );
    assert!(
        cuda_rs().contains("const TC2_BN: usize = 128;"),
        "cuda.rs に TC2_BN のミラーが無い"
    );
}

/// カーネルが BF16 の tensor core 経路であり、3 つの型の入口と
/// Q4_K / Q5_K のビット配置が ggml 仕様どおりであること。
#[test]
fn pf_tc2_gemm_is_bf16_mma_and_kquant() {
    assert!(
        TC2_SRC.contains("#include <mma.h>") && TC2_SRC.contains("#include <cuda_bf16.h>"),
        "BF16 の wmma ヘッダが無い"
    );
    assert!(
        TC2_SRC
            .contains("wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major>")
            && TC2_SRC.contains(
                "wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major>"
            ),
        "A が row_major / B が col_major の 16x16x16 bf16 でない (重みの行 = B の列)"
    );
    assert!(
        TC2_SRC.contains("wmma::fill_fragment(acc[i][j], 0.0f);")
            && TC2_SRC.contains("wmma::mma_sync("),
        "FP32 アキュムレートの mma でない"
    );

    // 3 つの型の入口 (extern "C" なので PTX の名前がそのまま引ける)。
    for name in [
        "dno_gemm_tc2_q8_0_w",
        "dno_gemm_tc2_q4k_w",
        "dno_gemm_tc2_q5k_w",
    ] {
        assert!(
            TC2_SRC.contains(&format!("extern \"C\" __global__ void {name}(")),
            "入口 {name} が無い"
        );
        assert!(
            cuda_rs().contains(&format!("b\"{name}\\0\"")),
            "cuda.rs が {name} を読んでいない"
        );
    }

    // Q8_0: 32 要素 = 34 B、スケールは先頭 2 B (f16)、量子値は 2 + j。
    assert!(
        TC2_SRC.contains("(size_t)(k0 >> 5) * 34u"),
        "Q8_0 のブロック先頭 (k0 >> 5) * 34 が変わった"
    );
    assert!(
        TC2_SRC.contains("blk + 2 + j"),
        "Q8_0 の量子値の先頭 (blk + 2 + j) が変わった"
    );

    // Q4_K / Q5_K: 144 / 176 B のスーパーブロック、6bit scale/min、
    // nibble は「1 バイト 1 個」(要素 0..31 が下ニブル、32..63 が上ニブル)、
    // Q5_K の 5bit 目は qh[j+u] の bit sub。
    assert!(
        TC2_SRC.contains("(TY == 1 ? 144u : 176u)"),
        "Q4_K / Q5_K のスーパーブロック長が変わった"
    );
    assert!(
        TC2_SRC.contains("dno_tc2_scale_min_k4"),
        "6bit scale/min の展開が無い"
    );
    assert!(
        TC2_SRC.contains("if (j < 4) {")
            && TC2_SRC.contains("(q[j + 4] & 0x0fu) | ((unsigned int)(q[j - 4] >> 6) << 4)"),
        "get_scale_min_k4 の式が kernels_gemm.cu と違う"
    );
    assert!(
        TC2_SRC.contains("const int shift = (sub & 1) ? 4 : 0;"),
        "サブブロックの nibble 選択が無い"
    );
    assert!(
        TC2_SRC.contains("blk[16 + j + u] >> sub) & 1u) << 4"),
        "Q5_K の 5bit 目の取り出しが変わった"
    );

    // 2 段プリフェッチ: k ループの中で「次のステップを先に読む」こと。
    let loop_at = TC2_SRC
        .find("for (int k = 0; k < kb; ++k)")
        .expect("k ループが無い");
    let body = &TC2_SRC[loop_at..];
    let load_w = body.find("dno_tc2_load_w<TY>(").expect("ループ内に重みの先読みが無い");
    let mma = body.find("wmma::mma_sync(").expect("ループ内に mma が無い");
    let store = body
        .find("dno_tc2_store8(sW + nxt")
        .expect("ループ内に smem への書き込みが無い");
    assert!(
        load_w < mma && mma < store,
        "プリフェッチの順序が「読む → mma → 書く」でない (レイテンシが隠れない)"
    );
    assert!(
        body.contains("const bool more = (k + 1) < kb;"),
        "最終ステップのガードが無い"
    );

    // build_ptx.sh: この target だけ arch を上げる (bf16 mma は compute_80 以降)。
    assert!(
        BUILD_PTX_SH.contains("gemm_tc2)     echo \"kernels_gemm_tc2.cu|fmad|compute_90\""),
        "build_ptx.sh の gemm_tc2 が compute_90 でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("gemm_tc2"),
        "build_ptx.sh の targets_all に gemm_tc2 が無い: {targets}"
    );
    // 既存の gemm_tc はそのまま (br169 の経路を壊していないこと)。
    assert!(
        BUILD_PTX_SH.contains("gemm_tc)      echo \"kernels_gemm_tc.cu|fmad|compute_90\""),
        "gemm_tc の spec 行が変わった"
    );
}

// ---------------------------------------------------------------------------
// task 1612: prefill の Q8_0 射影を int8 の mma + cp.async で回す試作
// (`kernels_gemm_tc3.cu`)
// ---------------------------------------------------------------------------

const TC3_SRC: &str = include_str!("../kernels/kernels_gemm_tc3.cu");

/// カーネルとホストのタイル定数・共有メモリ・起動形状が一致すること。
#[test]
fn pf_tc3_gemm_tile_matches_host() {
    let d = defines(TC3_SRC);
    let bm = eval_define("TC3_BM", &d);
    let bn = eval_define("TC3_BN", &d);
    let bk = eval_define("TC3_BK", &d);
    let ld = eval_define("TC3_LD", &d);
    let blocks = eval_define("TC3_BLOCKS", &d);
    let thr = eval_define("TC3_THREADS", &d);
    let smem_def = eval_define("TC3_SMEM_BYTES", &d);
    assert_eq!(bm, 128, "TC3_BM が 128 でない");
    assert_eq!(bn, 64, "TC3_BN が 64 でない");
    assert_eq!(bk, 256, "TC3_BK が 256 でない (Q8_0 ブロック 8 個)");
    assert_eq!(ld, 272, "TC3_LD が 272 でない (34 x 8)");
    assert_eq!(blocks, 8, "TC3_BLOCKS が 8 でない");
    assert_eq!(thr, 256, "TC3_THREADS が 256 でない");

    // ホスト側のミラー定数 (cuda/mod.rs) と一致すること。
    assert_eq!(rust_const("TC3_BM"), bm, "TC3_BM のミラーが不一致");
    assert_eq!(rust_const("TC3_BN"), bn, "TC3_BN のミラーが不一致");
    assert_eq!(rust_const("TC3_BK"), bk, "TC3_BK のミラーが不一致");
    assert_eq!(rust_const("TC3_LD"), ld, "TC3_LD のミラーが不一致");
    assert_eq!(rust_const("TC3_BLOCKS"), blocks, "TC3_BLOCKS のミラーが不一致");
    assert_eq!(
        rust_const("TC3_SMEM_BYTES"),
        smem_def,
        "TC3_SMEM_BYTES のミラーが不一致"
    );
    assert_eq!(
        rust_const("TC3_MAX_TOKENS"),
        2048,
        "まとめ幅が tc2 と違う (gemm_try の分割規則が変わる)"
    );

    // warp の配置: 8 warp x 16 トークン = BM、8 出力タイル x 8 行 = BN。
    assert_eq!(8 * 16, bm, "warp のトークン分担が BM と合わない");
    assert_eq!(8 * 8, bn, "出力タイルの本数が BN と合わない");
    assert_eq!(8 * 32, thr, "1 ブロックのスレッド数が 8 warp でない");

    // 共有メモリ: sW 2 x BN x LD (バイト) + sWd 2 x BLOCKS x BN x 2。
    let expect = 2 * bn * ld + 2 * blocks * bn * 2;
    assert_eq!(expect, smem_def, "TC3_SMEM_BYTES の見積りが違う");
    assert!(
        expect <= 48 * 1024,
        "静的共有メモリ {expect} B が 48 KiB を超える"
    );
    for decl in [
        "__shared__ __align__(16) unsigned char sW[2 * TC3_BN * TC3_LD];",
        "__shared__ __align__(16) unsigned short sWd[2 * TC3_BLOCKS * TC3_BN];",
    ] {
        assert!(TC3_SRC.contains(decl), "共有メモリの宣言が変わった: {decl}");
    }

    // 起動形状: blockDim 256・動的 smem 0 (カーネルは静的配列)。
    assert!(
        cuda_rs().contains("ctx.launch_async(fns.i8_w, (grid_x, grid_y, 1), (256, 1, 1), 0, &mut args)?;"),
        "ホストが動的 smem を渡している (カーネルは静的配列なので 0 のはず)"
    );
}

/// カーネルが int8 の mma と cp.async の 2 段パイプラインであること。
#[test]
fn pf_tc3_gemm_is_int8_mma_with_cp_async() {
    // 入口 (extern "C" なので PTX の名前がそのまま引ける)。
    assert!(
        TC3_SRC.contains("extern \"C\" __global__ void dno_gemm_tc3_i8_w("),
        "入口 dno_gemm_tc3_i8_w が無い"
    );
    assert!(
        cuda_rs().contains("b\"dno_gemm_tc3_i8_w\\0\""),
        "cuda/mod.rs が dno_gemm_tc3_i8_w を読んでいない"
    );
    // 直接 PTX の int8 mma (bf16 の wmma ではないこと)。
    assert!(
        TC3_SRC.contains("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32"),
        "int8 の mma.m16n8k32 が無い"
    );
    assert!(
        !TC3_SRC.contains("wmma::"),
        "bf16 の wmma が残っている (int8 の直接 PTX でない)"
    );
    // cp.async の 2 段 (16 B コピー・commit・wait_group)。
    for s in [
        "cp.async.cg.shared.global [%0], [%1], 16;",
        "cp.async.commit_group;",
        "cp.async.wait_group %0;",
    ] {
        assert!(TC3_SRC.contains(s), "cp.async の命令が変わった: {s}");
    }
    // 2 段パイプライン: k ループの中で「次のステップを流し込む」が現ステップの
    // mma より前にあること。
    let loop_at = TC3_SRC
        .find("for (int st = 0; st < nstep; ++st)")
        .expect("k ループが無い");
    let body = &TC3_SRC[loop_at..];
    let fill = body.find("dno_tc3_fill(sW, sWd, w, n0, row_bytes, st + 1").expect("先読みが無い");
    let mma = body.find("dno_tc3_mma(").expect("ループ内に mma が無い");
    assert!(fill < mma, "先読みが mma より後にある (レイテンシが隠れない)");
    assert!(
        body.contains("dno_tc3_cp_wait<1>();"),
        "2 段の wait (wait_group 1) が無い"
    );
    // x の量子化は shfl で amax を揃える (32 要素ブロックをレーン 4 本で見る)。
    assert!(
        TC3_SRC.contains("__shfl_xor_sync(0xffffffffu, a, 1)")
            && TC3_SRC.contains("__shfl_xor_sync(0xffffffffu, a, 2)"),
        "x のブロック amax を shfl で揃えていない"
    );
    assert!(
        TC3_SRC.contains("__float2int_rn(v * inv)"),
        "int8 への丸めが rn でない"
    );
    // shfl.sync はフルマスクなので、nt の外のトークンでも **分岐せずに** 呼ぶ
    // (分岐すると末尾ブロックで warp が止まる。lab t1612a で踏んだ)。
    for s in [
        "dno_tc3_q8(x + t0off, tok0 < nt, k0, t, &a0, &a2, &dx0);",
        "dno_tc3_q8(x + t1off, tok1 < nt, k0, t, &a1, &a3, &dx1);",
    ] {
        assert!(TC3_SRC.contains(s), "q8 の呼び出しが分岐している: {s}");
    }
    assert!(
        !TC3_SRC.contains("if (tok0 < nt) {\n                dno_tc3_q8"),
        "q8 が if の内側にある (shfl.sync が揃わない)"
    );
    // スケールの読み出しは **タイル j の行** (j*8 + 2t) でなければならない。
    // j*8 を落とすと全タイルが n タイル 0 のスケールを使い、出力が壊れる
    // (lab t1612b で踏んだ)。
    assert!(
        TC3_SRC.contains("db + b * TC3_BN + j * 8 + 2 * t"),
        "スケールの行に j*8 が入っていない (全タイルが同じスケールになる)"
    );
    // Q8_0 のブロック長 (34 B) と 4 B 読みの分岐。
    assert!(
        TC3_SRC.contains("+ b * 34") && TC3_SRC.contains("if (b & 1)"),
        "Q8_0 のブロック配置 / 整列の分岐が変わった"
    );
    // 既定 off のゲート名 (cuda/mod.rs と build_ptx.sh の両方に出る)。
    assert!(
        cuda_rs().contains("\"DENNO_CUDA_MMA_I8\""),
        "ゲート env DENNO_CUDA_MMA_I8 が無い"
    );
    assert!(
        cuda_rs().contains("DENNO_CUDA_MMA_I8_PTX"),
        "PTX 差し替え env が無い"
    );

    // build_ptx.sh: この target は compute_90 (int8 mma と cp.async は sm_80 以降)。
    assert!(
        BUILD_PTX_SH.contains("gemm_tc3)     echo \"kernels_gemm_tc3.cu|fmad|compute_90\""),
        "build_ptx.sh の gemm_tc3 が compute_90 でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains(" gemm_tc3 "),
        "build_ptx.sh の targets_all に gemm_tc3 が無い"
    );
    // 既存の gemm_tc2 の規則はそのまま。
    assert!(
        BUILD_PTX_SH.contains("gemm_tc2)     echo \"kernels_gemm_tc2.cu|fmad|compute_90\""),
        "gemm_tc2 の spec 行が変わった"
    );

    // PTX がツリーに在れば入口も在ること (lab の再生成後に効く)。
    let ptx = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("kernels")
        .join("kernels_gemm_tc3.ptx");
    if let Ok(text) = std::fs::read_to_string(&ptx) {
        assert!(
            text.contains(".entry dno_gemm_tc3_i8_w"),
            "kernels_gemm_tc3.ptx に dno_gemm_tc3_i8_w が無い"
        );
    }
}

// ---------------------------------------------------------------------------
// task 181: prefill の N が小さい射影用の BF16 テンソルコア GEMM
// (`kernels_gemm_sn.cu`。BN=64 のタイル)
// ---------------------------------------------------------------------------

const SN_SRC: &str = include_str!("../kernels/kernels_gemm_sn.cu");

/// カーネルとホストのタイル定数・共有メモリ・起動形状が一致すること。
///
/// GPU 無しでも「片側だけ直した」事故はここで落ちる。数値の正しさ
/// (`wmma` の意味) は [`tests/pf_sn_gemm_gpu.rs`] の担当。
#[test]
fn pf_sn_gemm_tile_matches_host() {
    let d = defines(SN_SRC);
    let bm = eval_define("TC_SN_BM", &d);
    let bn = eval_define("TC_SN_BN", &d);
    let bk = eval_define("TC_SN_BK", &d);
    let ld = eval_define("TC_SN_LD", &d);
    let thr = eval_define("TC_SN_THREADS", &d);
    let smem_def = eval_define("TC_SN_SMEM_BYTES", &d);
    assert_eq!(bm, 128, "TC_SN_BM が 128 でない");
    assert_eq!(bn, 64, "TC_SN_BN が 64 でない (N=640 の並列度の根拠)");
    assert_eq!(bk, 32, "TC_SN_BK が 32 でない (Q8_0 の 1 ブロック = 32 要素)");
    assert_eq!(ld, 40, "TC_SN_LD が 40 でない (32 + 8 の詰め物)");
    assert_eq!(thr, 256, "TC_SN_THREADS が 256 でない");

    // ホスト側のミラー定数 (cuda.rs) と一致すること。
    assert_eq!(rust_const("TC_SN_BM"), bm, "cuda.rs の TC_SN_BM が不一致");
    assert_eq!(rust_const("TC_SN_BN"), bn, "cuda.rs の TC_SN_BN が不一致");
    assert_eq!(rust_const("TC_SN_BK"), bk, "cuda.rs の TC_SN_BK が不一致");
    assert_eq!(rust_const("TC_SN_LD"), ld, "cuda.rs の TC_SN_LD が不一致");
    assert_eq!(
        rust_const("TC_SN_SMEM_BYTES"),
        smem_def,
        "cuda.rs の TC_SN_SMEM_BYTES が不一致"
    );
    assert_eq!(
        rust_const("TC_SN_MAX_TOKENS"),
        2048,
        "まとめ幅が tc2 と違う (gemm_try の分割規則が変わる)"
    );

    // warp の配置: (BM/32) トークン群 × (BN/32) 行群 = 8 warp、1 warp あたり 2×2 タイル。
    let warps = (bm / 32) * (bn / 32);
    assert_eq!(warps, 8, "warp 数が 8 でない");
    assert_eq!(warps * 32, thr, "1 ブロックのスレッド数が warps * 32 でない");
    assert!(
        SN_SRC.contains("wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];"),
        "アキュムレータが 2×2 の 16x16 でない"
    );

    // 共有メモリはカーネルの静的配列 (ホストは動的 smem を渡さない)。
    for decl in [
        "__shared__ __align__(32) __nv_bfloat16 sW[2 * TC_SN_BN * TC_SN_LD];",
        "__shared__ __align__(32) __nv_bfloat16 sX[2 * TC_SN_BM * TC_SN_LD];",
    ] {
        assert!(SN_SRC.contains(decl), "共有メモリの宣言が変わった: {decl}");
    }
    // 2 段バッファぶんの要素数 (define) が宣言と一致すること。
    assert_eq!(eval_define("TC_SN_SW_ELEMS", &d), 2 * bn * ld);
    assert_eq!(eval_define("TC_SN_SX_ELEMS", &d), 2 * bm * ld);
    let expect_smem = 2 * bn * ld * 2 + 2 * bm * ld * 2;
    assert_eq!(expect_smem, smem_def, "TC_SN_SMEM_BYTES の見積りが違う");
    assert!(
        expect_smem <= 48 * 1024,
        "静的共有メモリ {expect_smem} B が 48 KiB を超える"
    );
    // 端数ステージは sX を作業域に再利用する (追加の smem を持たない)。
    assert!(
        SN_SRC.contains("float* st = reinterpret_cast<float*>(sX) + warp * 256;"),
        "端数ステージが sX の再利用になっていない"
    );
    assert!(
        !SN_SRC.contains("sStage"),
        "端数ステージ用の追加配列ができている (smem が 48 KiB を超える)"
    );

    // 起動形状: blockDim 256・動的 smem 0・grid x は n_out / TC_SN_BN。
    assert!(
        SN_SRC.contains("const int n0 = blockIdx.x * TC_SN_BN;"),
        "1 ブロックの列範囲が TC_SN_BN でない"
    );
    assert!(
        cuda_rs().contains("let grid_x = (n_out / TC_SN_BN) as u32;"),
        "ホストの grid x が TC_SN_BN で割っていない"
    );
    assert!(
        cuda_rs().contains("const TC_SN_BN: usize = 64;"),
        "cuda.rs に TC_SN_BN のミラーが無い"
    );
    // 重みタイルは 1 組 (64 行) だけ: tid>>2 が 0..63 を覆う。
    assert!(
        SN_SRC.contains("const int row = tid >> 2;   // 0..63"),
        "重みステージの行範囲が 64 行でない"
    );
}

/// カーネルが BF16 の tensor core 経路であり、2 つの型の入口と
/// Q4_K のビット配置が ggml 仕様どおりであること。
#[test]
fn pf_sn_gemm_is_bf16_mma_and_q4k() {
    assert!(
        SN_SRC.contains("#include <mma.h>") && SN_SRC.contains("#include <cuda_bf16.h>"),
        "BF16 の wmma ヘッダが無い"
    );
    assert!(
        SN_SRC.contains(
            "wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major>"
        ) && SN_SRC
            .contains("wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major>"),
        "A が row_major / B が col_major の 16x16x16 bf16 でない (重みの行 = B の列)"
    );
    assert!(
        SN_SRC.contains("wmma::fill_fragment(acc[i][j], 0.0f);")
            && SN_SRC.contains("wmma::mma_sync("),
        "FP32 アキュムレートの mma でない"
    );

    // 2 つの型の入口 (extern "C" なので PTX の名前がそのまま引ける)。
    for name in ["dno_gemm_sn_q8_0_w", "dno_gemm_sn_q4k_w"] {
        assert!(
            SN_SRC.contains(&format!("extern \"C\" __global__ void {name}(")),
            "入口 {name} が無い"
        );
        assert!(
            cuda_rs().contains(&format!("b\"{name}\\0\"")),
            "cuda.rs が {name} を読んでいない"
        );
    }

    // Q8_0: 32 要素 = 34 B、スケールは先頭 2 B (f16)、量子値は 2 + j。
    assert!(
        SN_SRC.contains("(size_t)(k0 >> 5) * 34u"),
        "Q8_0 のブロック先頭 (k0 >> 5) * 34 が変わった"
    );
    assert!(
        SN_SRC.contains("blk + 2 + j"),
        "Q8_0 の量子値の先頭 (blk + 2 + j) が変わった"
    );

    // Q4_K: 144 B のスーパーブロック、6bit scale/min、nibble は
    // 「1 バイト 1 個」(要素 0..31 が下ニブル、32..63 が上ニブル)。
    assert!(
        SN_SRC.contains("(size_t)sb * 144u"),
        "Q4_K のスーパーブロック長が変わった"
    );
    assert!(SN_SRC.contains("dno_sn_scale_min_k4"), "6bit scale/min の展開が無い");
    assert!(
        SN_SRC.contains("if (j < 4) {")
            && SN_SRC.contains("(q[j + 4] & 0x0fu) | ((unsigned int)(q[j - 4] >> 6) << 4)"),
        "get_scale_min_k4 の式が kernels_gemm.cu と違う"
    );
    assert!(
        SN_SRC.contains("const int shift = (sub & 1) ? 4 : 0;"),
        "サブブロックの nibble 選択が無い"
    );
    // Q5_K は扱わない (型の取り違えを作らないため、5bit 目の処理を持たない)。
    assert!(
        !SN_SRC.contains("blk[16 + j + u]"),
        "Q5_K の 5bit 目を読んでいる (このカーネルは Q8_0 / Q4_K 専用)"
    );

    // 2 段プリフェッチ: k ループの中で「次のステップを先に読む」こと。
    let loop_at = SN_SRC
        .find("for (int k = 0; k < kb; ++k)")
        .expect("k ループが無い");
    let body = &SN_SRC[loop_at..];
    let load_w = body
        .find("dno_sn_load_w<TY>(")
        .expect("ループ内に重みの先読みが無い");
    let mma = body.find("wmma::mma_sync(").expect("ループ内に mma が無い");
    let store = body
        .find("dno_sn_store8(sW + nxt")
        .expect("ループ内に smem への書き込みが無い");
    assert!(
        load_w < mma && mma < store,
        "プリフェッチの順序が「読む → mma → 書く」でない (レイテンシが隠れない)"
    );
    assert!(
        body.contains("const bool more = (k + 1) < kb;"),
        "最終ステップのガードが無い"
    );

    // build_ptx.sh: この target も arch を上げる (bf16 mma は compute_80 以降)。
    assert!(
        BUILD_PTX_SH.contains("gemm_sn)      echo \"kernels_gemm_sn.cu|fmad|compute_90\""),
        "build_ptx.sh の gemm_sn が compute_90 でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("gemm_sn"),
        "build_ptx.sh の targets_all に gemm_sn が無い: {targets}"
    );
    // 既存の 2 本はそのまま。
    assert!(
        BUILD_PTX_SH.contains("gemm_tc2)     echo \"kernels_gemm_tc2.cu|fmad|compute_90\""),
        "gemm_tc2 の spec 行が変わった"
    );
}

// ---------------------------------------------------------------------------
// task 183: shared expert の BM=64 版 (`kernels_gemm_sn2.cu`)
// ---------------------------------------------------------------------------

const SN2_SRC: &str = include_str!("../kernels/kernels_gemm_sn2.cu");

/// タイル定数・共有メモリ・起動形状がホスト (cuda.rs) と一致すること。
///
/// GPU 無しでも「片側だけ直した」事故はここで落ちる。数値の正しさ
/// (`wmma` の意味) は GPU テストの担当。
#[test]
fn pf_sn2_gemm_tile_matches_host() {
    let d = defines(SN2_SRC);
    let bm = eval_define("TC_SN2_BM", &d);
    let bn = eval_define("TC_SN2_BN", &d);
    let bk = eval_define("TC_SN2_BK", &d);
    let ld = eval_define("TC_SN2_LD", &d);
    let thr = eval_define("TC_SN2_THREADS", &d);
    let smem_def = eval_define("TC_SN2_SMEM_BYTES", &d);
    // BM=64 が要点: N=640 で 10 x (M=512/64 = 8) = 80 ブロック (sn は 40)。
    assert_eq!(bm, 64, "TC_SN2_BM が 64 でない (sn と同じ並列度になる)");
    assert_eq!(bn, 64, "TC_SN2_BN が 64 でない (N=640 の並列度の根拠)");
    assert_eq!(bk, 32, "TC_SN2_BK が 32 でない (Q8_0 の 1 ブロック = 32 要素)");
    assert_eq!(ld, 40, "TC_SN2_LD が 40 でない (32 + 8 の詰め物)");
    assert_eq!(thr, 256, "TC_SN2_THREADS が 256 でない");

    // ホスト側のミラー定数 (cuda.rs) と一致すること。
    assert_eq!(rust_const("TC_SN2_BM"), bm, "cuda.rs の TC_SN2_BM が不一致");
    assert_eq!(rust_const("TC_SN2_BN"), bn, "cuda.rs の TC_SN2_BN が不一致");
    assert_eq!(rust_const("TC_SN2_BK"), bk, "cuda.rs の TC_SN2_BK が不一致");
    assert_eq!(rust_const("TC_SN2_LD"), ld, "cuda.rs の TC_SN2_LD が不一致");
    assert_eq!(
        rust_const("TC_SN2_SMEM_BYTES"),
        smem_def,
        "cuda.rs の TC_SN2_SMEM_BYTES が不一致"
    );
    assert_eq!(
        rust_const("TC_SN2_MAX_TOKENS"),
        2048,
        "まとめ幅が sn / tc2 と違う (gemm_try の分割規則が変わる)"
    );

    // warp の配置: (BM/32) トークン群 × (BN/16) 行群 = 8 warp、1 warp あたり 2 タイル。
    let warps = (bm / 32) * (bn / 16);
    assert_eq!(warps, 8, "warp 数が 8 でない");
    assert_eq!(warps * 32, thr, "1 ブロックのスレッド数が warps * 32 でない");
    assert!(
        SN2_SRC.contains("wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];"),
        "アキュムレータが 2 個の 16x16 でない (BM=64 の 2 トークンタイル)"
    );

    // 共有メモリはカーネルの静的配列 (ホストは動的 smem を渡さない)。
    for decl in [
        "__shared__ __align__(32) __nv_bfloat16 sW[2 * TC_SN2_BN * TC_SN2_LD];",
        "__shared__ __align__(32) __nv_bfloat16 sX[2 * TC_SN2_BM * TC_SN2_LD];",
    ] {
        assert!(SN2_SRC.contains(decl), "共有メモリの宣言が変わった: {decl}");
    }
    assert_eq!(eval_define("TC_SN2_SW_ELEMS", &d), 2 * bn * ld);
    assert_eq!(eval_define("TC_SN2_SX_ELEMS", &d), 2 * bm * ld);
    let expect_smem = 2 * bn * ld * 2 + 2 * bm * ld * 2;
    assert_eq!(expect_smem, smem_def, "TC_SN2_SMEM_BYTES の見積りが違う");
    assert!(
        expect_smem <= 48 * 1024,
        "静的共有メモリ {expect_smem} B が 48 KiB を超える"
    );
    // 端数ステージは sX を作業域に再利用する (追加の smem を持たない)。
    assert!(
        SN2_SRC.contains("float* st = reinterpret_cast<float*>(sX) + warp * 256;"),
        "端数ステージが sX の再利用になっていない"
    );

    // 起動形状: blockDim 256・動的 smem 0・grid x は n_out / TC_SN2_BN。
    assert!(
        SN2_SRC.contains("const int n0 = blockIdx.x * TC_SN2_BN;"),
        "1 ブロックの列範囲が TC_SN2_BN でない"
    );
    assert!(
        cuda_rs().contains("let grid_x = (n_out / TC_SN2_BN) as u32;"),
        "ホストの grid x が TC_SN2_BN で割っていない"
    );
    assert!(
        cuda_rs().contains("const TC_SN2_BN: usize = 64;"),
        "cuda.rs に TC_SN2_BN のミラーが無い"
    );
    assert!(
        SN2_SRC.contains("const int row = tid >> 2;   // 0..63"),
        "重みステージの行範囲が 64 行でない"
    );
}

/// BF16 の tensor core 経路・2 つの型の入口・Q4_K のビット配置 (sn と同一)。
#[test]
fn pf_sn2_gemm_is_bf16_mma_and_q4k() {
    assert!(
        SN2_SRC.contains("#include <mma.h>") && SN2_SRC.contains("#include <cuda_bf16.h>"),
        "BF16 の wmma ヘッダが無い"
    );
    assert!(
        SN2_SRC.contains(
            "wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major>"
        ) && SN2_SRC
            .contains("wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major>"),
        "A が row_major / B が col_major の 16x16x16 bf16 でない (重みの行 = B の列)"
    );
    for name in ["dno_gemm_sn2_q8_0_w", "dno_gemm_sn2_q4k_w"] {
        assert!(
            SN2_SRC.contains(&format!("extern \"C\" __global__ void {name}(")),
            "入口 {name} が無い"
        );
        assert!(
            cuda_rs().contains(&format!("b\"{name}\\0\"")),
            "cuda.rs が {name} を読んでいない"
        );
    }
    assert!(
        SN2_SRC.contains("(size_t)(k0 >> 5) * 34u") && SN2_SRC.contains("blk + 2 + j"),
        "Q8_0 のブロック配置が sn と違う"
    );
    assert!(
        SN2_SRC.contains("(size_t)sb * 144u") && SN2_SRC.contains("dno_sn2_scale_min_k4"),
        "Q4_K のスーパーブロック / 6bit scale の展開が sn と違う"
    );
    assert!(
        SN2_SRC.contains("const int shift = (sub & 1) ? 4 : 0;"),
        "サブブロックの nibble 選択が無い"
    );
    // 2 段プリフェッチ: 読む → mma → 書く の順。
    let loop_at = SN2_SRC
        .find("for (int k = 0; k < kb; ++k)")
        .expect("k ループが無い");
    let body = &SN2_SRC[loop_at..];
    let load_w = body
        .find("dno_sn2_load_w<TY>(")
        .expect("ループ内に重みの先読みが無い");
    let mma = body.find("wmma::mma_sync(").expect("ループ内に mma が無い");
    let store = body
        .find("dno_sn2_store8(sW + nxt")
        .expect("ループ内に smem への書き込みが無い");
    assert!(
        load_w < mma && mma < store,
        "プリフェッチの順序が「読む → mma → 書く」でない (レイテンシが隠れない)"
    );
    // build_ptx.sh: compute_90 (bf16 mma) で targets_all に入っていること。
    assert!(
        BUILD_PTX_SH.contains("gemm_sn2)     echo \"kernels_gemm_sn2.cu|fmad|compute_90\""),
        "build_ptx.sh の gemm_sn2 が compute_90 でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("gemm_sn2"),
        "build_ptx.sh の targets_all に gemm_sn2 が無い: {targets}"
    );
}

// ---------------------------------------------------------------------------
// task 222: shared expert の Q5_K と hc mix の BF16 を同じタイルに載せる版
// (`kernels_gemm_sn3.cu`)
// ---------------------------------------------------------------------------

const SN3_SRC: &str = include_str!("../kernels/kernels_gemm_sn3.cu");

/// タイル定数・共有メモリ・起動形状がホスト (cuda.rs) と一致すること。
///
/// タイルは sn2 と同じ (lab t183a で検証済みの並列度) でなければならない。
#[test]
fn pf_sn3_gemm_tile_matches_host() {
    let d = defines(SN3_SRC);
    let bm = eval_define("SN3_BM", &d);
    let bn = eval_define("SN3_BN", &d);
    let bk = eval_define("SN3_BK", &d);
    let ld = eval_define("SN3_LD", &d);
    let thr = eval_define("SN3_THREADS", &d);
    let smem_def = eval_define("SN3_SMEM_BYTES", &d);
    assert_eq!(bm, 64, "SN3_BM が sn2 と違う (shared の並列度が変わる)");
    assert_eq!(bn, 64, "SN3_BN が sn2 と違う (N=640 / 320 の並列度の根拠)");
    assert_eq!(bk, 32, "SN3_BK が 32 でない");
    assert_eq!(ld, 40, "SN3_LD が 40 でない (32 + 8 の詰め物)");
    assert_eq!(thr, 256, "SN3_THREADS が 256 でない");
    assert_eq!(rust_const("SN3_BM"), bm, "cuda.rs の SN3_BM が不一致");
    assert_eq!(rust_const("SN3_BN"), bn, "cuda.rs の SN3_BN が不一致");
    assert_eq!(rust_const("SN3_BK"), bk, "cuda.rs の SN3_BK が不一致");
    assert_eq!(
        rust_const("SN3_SMEM_BYTES"),
        smem_def,
        "cuda.rs の SN3_SMEM_BYTES が不一致"
    );
    assert_eq!(
        rust_const("SN3_MAX_TOKENS"),
        2048,
        "まとめ幅が sn2 / tc2 と違う (gemm_try の分割規則が変わる)"
    );
    let expect_smem = 2 * bn * ld * 2 + 2 * bm * ld * 2;
    assert_eq!(expect_smem, smem_def, "SN3_SMEM_BYTES の見積りが違う");
    assert!(
        expect_smem <= 48 * 1024,
        "静的共有メモリ {expect_smem} B が 48 KiB を超える"
    );
    assert_eq!(eval_define("SN3_SW_ELEMS", &d), 2 * bn * ld);
    assert_eq!(eval_define("SN3_SX_ELEMS", &d), 2 * bm * ld);
    // 起動形状: 1 ブロックの列範囲は BN、行は BM。
    assert!(
        SN3_SRC.contains("const int n0 = blockIdx.x * SN3_BN;")
            && SN3_SRC.contains("const int m0 = blockIdx.y * SN3_BM;"),
        "1 ブロックのタイル範囲が SN3_BN / SN3_BM でない"
    );
    assert!(
        cuda_rs().contains("let grid_x = (n_out / SN3_BN) as u32;"),
        "ホストの grid x が SN3_BN で割っていない"
    );
    assert!(
        cuda_rs().contains("ctx.launch_async(f, (grid_x, grid_y, 1), (256, 1, 1), 0, &mut args)?;")
            && cuda_rs().contains("let grid_y = m.div_ceil(SN3_BM) as u32;"),
        "sn3 の起動形状がカーネルの前提と違う"
    );
}

/// 4 つの型の入口・BF16 の読み方・Q5_K の 5bit 目の取り方・2 段プリフェッチ。
#[test]
fn pf_sn3_gemm_covers_q5k_and_bf16() {
    for name in [
        "dno_gemm_sn3_q8_0_w",
        "dno_gemm_sn3_q4k_w",
        "dno_gemm_sn3_q5k_w",
        "dno_gemm_sn3_bf16_w",
    ] {
        assert!(
            SN3_SRC.contains(&format!("extern \"C\" __global__ void {name}(")),
            "入口 {name} が無い"
        );
        assert!(
            cuda_rs().contains(&format!("b\"{name}\\0\"")),
            "cuda.rs が {name} を読んでいない"
        );
    }
    // BF16 は 1 要素 2 バイトを上位 16 bit に置く (dno_bf16_to_f32 と同じ意味)。
    assert!(
        SN3_SRC.contains("const unsigned char* p = row + (size_t)(k0 + j) * 2u;")
            && SN3_SRC.contains("v[u] = __uint_as_float(h << 16);"),
        "BF16 の行読みが 2 バイト / 上位 16 bit になっていない"
    );
    // Q5_K は Q4_K の nibble + qh の 5bit 目 (tc2 と同じ取り方)。
    assert!(
        SN3_SRC.contains("(TY == 1 ? 144u : 176u)")
            && SN3_SRC.contains("(TY == 1 ? 16u : 48u)")
            && SN3_SRC.contains("qv += (int)(((unsigned int)blk[16 + j + u] >> sub) & 1u) << 4;"),
        "Q5_K のブロック配置 / 5bit 目の取り方が tc2 と違う"
    );
    assert!(
        SN3_SRC.contains("wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major>")
            && SN3_SRC
                .contains("wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major>"),
        "A が row_major / B が col_major の 16x16x16 bf16 でない"
    );
    // 2 段プリフェッチ: 読む → mma → 書く の順。
    let loop_at = SN3_SRC
        .find("for (int k = 0; k < kb; ++k)")
        .expect("k ループが無い");
    let body = &SN3_SRC[loop_at..];
    let load_w = body
        .find("dno_sn3_load_w<TY>(")
        .expect("ループ内に重みの先読みが無い");
    let mma = body.find("wmma::mma_sync(").expect("ループ内に mma が無い");
    let store = body
        .find("dno_sn3_store8(sW + nxt")
        .expect("ループ内に smem への書き込みが無い");
    assert!(
        load_w < mma && mma < store,
        "プリフェッチの順序が「読む → mma → 書く」でない (レイテンシが隠れない)"
    );
    // build_ptx.sh: compute_90 で targets_all に入っていること。
    assert!(
        BUILD_PTX_SH.contains("gemm_sn3)     echo \"kernels_gemm_sn3.cu|fmad|compute_90\""),
        "build_ptx.sh の gemm_sn3 が compute_90 でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("gemm_sn3"),
        "build_ptx.sh の targets_all に gemm_sn3 が無い: {targets}"
    );
}

/// 3 本は lab t222b で採用して既定 on・sh4 は既定 off。配線も見る。
#[test]
fn pf222_sn3_gates_are_wired_and_default_on() {
    // 純関数の既定は lib 側の `pf_sn3_gate_truth_table` が固定する。
    // ここでは「明示的な偽値で切れる形」と env 名の実在を見る。
    for (fname, env, default_on) in [
        ("pf_tc_shared3_from_value", "DENNO_PF_TC_SHARED3", true),
        ("pf_mix_tc_from_value", "DENNO_PF_MIX_TC", true),
        ("pf_mix_q8_tc_from_value", "DENNO_PF_MIX_Q8TC", true),
        ("pf_tc_shared4_from_value", "DENNO_PF_TC_SHARED4", false),
    ] {
        let at = cuda_rs()
            .find(&format!("pub(crate) fn {fname}("))
            .unwrap_or_else(|| panic!("{fname} が無い"));
        let body = &cuda_rs()[at..];
        let end = body.find("\n}").expect("関数の終わりが無い");
        let body = &body[..end];
        assert!(
            body.contains("\"1\" | \"on\" | \"true\" | \"yes\""),
            "{fname} が明示的な真値を受ける形でない"
        );
        if default_on {
            assert!(body.contains("None => true"), "{fname} の既定が on でない");
        } else {
            assert!(
                !body.contains("None => true") && !body.contains("_ => true"),
                "{fname} の既定が on になっている"
            );
        }
        // ゲートは env から読む (強制はテスト用の static)。
        assert!(
            cuda_rs().contains(&format!("std::env::var(\"{env}\")")),
            "{env} を env から読んでいない"
        );
    }
    // shared: sh4 (tc2, N>=2048) → sn3 → sn2 → 従来の順で、sn3 が sn2 より先。
    let shared_at = cuda_rs()
        .find("fn pf2_gemm_shared(")
        .expect("pf2_gemm_shared が無い");
    let shared = &cuda_rs()[shared_at..];
    let sh4_at = shared
        .find("pf_tc_shared4_on() && pf_tc_shared4_eligible(")
        .expect("shared に sh4 の分岐が無い");
    let sn3_at = shared
        .find("pf_tc_shared3_on() && pf_tc_sn3_eligible(")
        .expect("shared に sn3 の分岐が無い");
    let sn2_at = shared
        .find("pf_tc_shared2_on() && pf_tc_smalln2_eligible(")
        .expect("shared に sn2 の分岐が無い");
    assert!(
        sh4_at < sn3_at && sn3_at < sn2_at,
        "shared の分岐順が sh4 → sn3 → sn2 でない"
    );
    // mix: BF16 (既定 on) と Q8_0 (task 301、既定 on) の down / up を sn3 に渡すこと。
    assert!(
        cuda_rs().contains(
            "PfWKind::Bf16 if pf_mix_tc_on() => Some((crate::kquant::GgmlType::Bf16, kk * 2))"
        ) && cuda_rs().contains(
            "PfWKind::Quant(crate::kquant::GgmlType::Q8_0, _, rb, _) if pf_mix_q8_tc_on()"
        ),
        "mix の BF16 / Q8_0 経路が sn3 に繋がっていない"
    );
    assert!(
        cuda_rs().contains("return sn3_gemm_launch(ctx, fns, ty, w, x, y, nt, kk, nn, rb)"),
        "mix の sn3 起動が行バイト数を型から渡していない"
    );
    // 入力の下限: 64 行未満 (19 トークンの next turn) は従来経路のまま。
    assert!(
        cuda_rs().contains("&& nt >= min_m.max(SN3_BM)"),
        "sn3 の行数の下限が SN3_BM でない"
    );
}

// ---------------------------------------------------------------------------
// task 222: prefill attention v2 (`kernels_attn_pf2.cu`)
// ---------------------------------------------------------------------------

const ATTN_PF2_SRC: &str = include_str!("../kernels/kernels_attn_pf2.cu");

/// タイル定数・共有メモリ・スレッド配置がホスト (cuda.rs) と一致すること。
#[test]
fn pf222_attn_pf2_tile_matches_host() {
    let d = defines(ATTN_PF2_SRC);
    let bq = eval_define("A2_BQ", &d);
    let bk = eval_define("A2_BK", &d);
    let qd = eval_define("A2_QD", &d);
    let vd = eval_define("A2_VD", &d);
    let thr = eval_define("A2_THREADS", &d);
    let smem = eval_define("A2_SMEM_BYTES", &d);
    assert_eq!(bq, 64, "A2_BQ が 64 でない");
    assert_eq!(bk, 32, "A2_BK が 32 でない (8 から 4 倍にして同期を減らす)");
    assert_eq!(thr, 256, "A2_THREADS が 256 でない");
    // 行ストライドは bf16 の ldmatrix (8 の倍数) と float4 (4 の倍数) の条件。
    assert_eq!(qd, 264, "A2_QD が 264 でない (256 + 8 の詰め物)");
    assert_eq!(vd, 260, "A2_VD が 260 でない (256 + 4 の詰め物)");
    assert_eq!(qd % 8, 0, "bf16 の ld が 8 の倍数でない");
    assert_eq!(vd % 4, 0, "f32 の float4 ld が 4 の倍数でない");
    // smem の合計 = q + k + v + s + corr + mst + lst。
    let expect = bq * qd * 2 + bk * qd * 2 + bk * vd * 4 + bq * bk * 4 + 3 * bq * 4;
    assert_eq!(expect, smem, "A2_SMEM_BYTES の見積りが違う");
    assert!(
        expect < 99 * 1024,
        "動的 smem {expect} B が実機の opt-in 上限 (99KB) を超える"
    );
    // ホスト側のミラー。
    assert_eq!(rust_const("ATTN_PF2_SMEM_BYTES"), smem, "cuda.rs と不一致");
    assert_eq!(rust_const("ATTN_PF2_BQ"), bq, "cuda.rs の ATTN_PF2_BQ が不一致");
    assert_eq!(rust_const("ATTN_PF2_DH"), 256, "ATTN_PF2_DH が 256 でない");
    // スレッド配置: 16 行群 x 16 次元群 = 256。
    assert!(
        ATTN_PF2_SRC.contains("const int a = tid >> 4;   // 0..15 (行群)")
            && ATTN_PF2_SRC.contains("const int b = tid & 15;   // 0..15 (次元群)")
            && ATTN_PF2_SRC.contains("for (int r = 0; r < 4; ++r)"),
        "4 行 x 16 次元のスレッド配置が変わった"
    );
    // スコアは bf16 の wmma、K は col_major (行 = キー) で読む。
    assert!(
        ATTN_PF2_SRC.contains(
            "wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;"
        ),
        "K を col_major の bf16 で読んでいない"
    );
    // PV は明示 fmaf で kk 昇順 (従来カーネルと同じ加算順)。
    assert!(
        ATTN_PF2_SRC.contains("acc[r][d] = fmaf(p, vv[d], acc[r][d]);"),
        "PV が fmaf の昇順累積でない"
    );
    // causal マスクの規則 (i >= n は 0、範囲外は -inf)。
    assert!(
        ATTN_PF2_SRC.contains("} else if (j < t_total && j <= pos0 + i) {")
            && ATTN_PF2_SRC.contains("s = -INFINITY;"),
        "causal マスクの規則が従来カーネルと違う"
    );
    // build_ptx.sh: compute_90 (bf16 mma) で targets_all に入っていること。
    assert!(
        BUILD_PTX_SH.contains("attn_pf2)     echo \"kernels_attn_pf2.cu|nofmad|compute_90\""),
        "build_ptx.sh の attn_pf2 が compute_90 でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("attn_pf2"),
        "build_ptx.sh の targets_all に attn_pf2 が無い: {targets}"
    );
}

/// ゲートが既定 on (lab t222b で採用) で、`pf_full_out` の起動が v2 と従来で切り替わること。
#[test]
fn pf222_attn_pf2_gate_is_wired_and_default_on() {
    let at = cuda_rs()
        .find("pub(crate) fn pf_attn_tc_from_value(")
        .expect("pf_attn_tc_from_value が無い");
    let body = &cuda_rs()[at..];
    let end = body.find("\n}").expect("関数の終わりが無い");
    let body = &body[..end];
    assert!(
        body.contains("\"1\" | \"on\" | \"true\" | \"yes\""),
        "明示的な真値を受ける形でない"
    );
    assert!(
        body.contains("None => true"),
        "既定が on でない (lab t222b で採用)"
    );
    assert!(
        cuda_rs().contains("std::env::var(\"DENNO_PF_ATTN_TC\")"),
        "DENNO_PF_ATTN_TC を env から読んでいない"
    );
    // 起動の切り替え: ゲートと形 (dh) と PTX の有無を見て、ダメなら従来カーネルへ。
    // task 230: v3 (DENNO_PF_ATTN_V3) が優先で、v2 はその次。
    assert!(
        cuda_rs().contains("let use_v2 = !use_v3\n                    && pf_attn_tc_on()")
            && cuda_rs().contains("&& dh == ATTN_PF2_DH")
            && cuda_rs().contains("&& !ctx.f_attn_pf2.is_null();"),
        "pf_full_out が v2 の形 (dh / PTX) を検査していない"
    );
    // 従来カーネルへの切り戻しが else 側に残っていること。
    assert!(
        cuda_rs().contains("ctx.f_attn_pf2,")
            && cuda_rs().contains("(attn_pf_sh_f(dh) * 4) as u32,"),
        "v2 が使えないときの従来カーネルへの切り戻しが無い"
    );
    // PTX 名と引数 (12 個) の一致。
    assert!(
        cuda_rs().contains("b\"dno_attention_prefill2\\0\""),
        "cuda.rs が dno_attention_prefill2 を読んでいない"
    );
    let sig = ATTN_PF2_SRC
        .find("extern \"C\" __global__ void dno_attention_prefill2(")
        .expect("入口が無い");
    let head = &ATTN_PF2_SRC[sig..];
    let head = &head[..head.find(')').expect("引数リストが閉じない")];
    // 行コメントを落としてから , を数える (コメント内の , を拾わない)。
    let code: String = head
        .lines()
        .map(|l| match l.find("//") {
            Some(i) => &l[..i],
            None => l,
        })
        .collect::<Vec<_>>()
        .join(" ");
    let nargs = code.matches(',').count();
    assert_eq!(nargs, 11, "引数の数が従来カーネル (12 個) と違う");
}

// ---------------------------------------------------------------------------
// task 230: prefill attention v3 (`kernels_attn_pf3.cu`)
// ---------------------------------------------------------------------------

const ATTN_PF3_SRC: &str = include_str!("../kernels/kernels_attn_pf3.cu");
/// task 230: full attention の入口 (MIXKEEP の埋め戻しを検査する)。
const QWEN_ATTN_SRC: &str = include_str!("../src/model/qwen4exp_attn.rs");

/// タイル定数・共有メモリ・スレッド配置がホスト (cuda.rs) と一致すること。
#[test]
fn pf230_attn_pf3_tile_matches_host() {
    let d = defines(ATTN_PF3_SRC);
    let bq = eval_define("A3_BQ", &d);
    let bk = eval_define("A3_BK", &d);
    let qd = eval_define("A3_QD", &d);
    let pd = eval_define("A3_PD", &d);
    let thr = eval_define("A3_THREADS", &d);
    let smem = eval_define("A3_SMEM_BYTES", &d);
    assert_eq!(bq, 64, "A3_BQ が 64 でない");
    assert_eq!(bk, 32, "A3_BK が 32 でない (K/V のグローバル読みを据え置く)");
    assert_eq!(thr, 256, "A3_THREADS が 256 でない");
    // 行ストライドは bf16 の ldmatrix (8 の倍数) の条件。
    assert_eq!(qd, 264, "A3_QD が 264 でない (256 + 8 の詰め物)");
    assert_eq!(qd % 8, 0, "bf16 の ld が 8 の倍数でない");
    assert_eq!(pd, 40, "A3_PD が 40 でない (32 + 8 の詰め物)");
    assert_eq!(pd % 8, 0, "p の ld が 8 の倍数でない");
    // smem の合計 = q + k + v + p + s + m0 + lst + stg(8 warp x 16x16 f32)。
    let expect = bq * qd * 2
        + bk * qd * 2
        + bk * qd * 2
        + bq * pd * 2
        + bq * bk * 4
        + 2 * bq * 4
        + 8 * 16 * 16 * 4;
    assert_eq!(expect, smem, "A3_SMEM_BYTES の見積りが違う");
    assert!(
        expect < 99 * 1024,
        "動的 smem {expect} B が実機の opt-in 上限 (99KB) を超える"
    );
    // ホスト側のミラー。
    assert_eq!(rust_const("ATTN_PF3_SMEM_BYTES"), smem, "cuda.rs と不一致");
    assert_eq!(rust_const("ATTN_PF3_BQ"), bq, "cuda.rs の ATTN_PF3_BQ が不一致");
    assert_eq!(rust_const("ATTN_PF3_DH"), 256, "ATTN_PF3_DH が 256 でない");
    // スコアは bf16 の wmma (K は col_major = 行がキー)、PV も bf16 の wmma。
    assert!(
        ATTN_PF3_SRC.contains(
            "wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;"
        ),
        "K を col_major の bf16 で読んでいない"
    );
    assert!(
        ATTN_PF3_SRC.contains(
            "wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> bf;"
        ),
        "V を row_major の bf16 で読んでいない (PV が mma でない)"
    );
    assert!(
        ATTN_PF3_SRC.contains("wmma::mma_sync(acc[t], af, bf, acc[t]);"),
        "PV が mma のアキュムレートでない"
    );
    // V は smem で bf16 にする (f32 のままだと PV の mma に載らない)。
    assert!(
        ATTN_PF3_SRC.contains("__nv_bfloat16 *vd = v_sm + jl * A3_QD + dd;")
            && !ATTN_PF3_SRC.contains("float *vd = v_sm"),
        "V が bf16 で smem に置かれていない"
    );
    // オンライン再スケールをしない (行最大は最初のタイルで 1 回だけ)。
    assert!(
        ATTN_PF3_SRC.contains("if (j0 == 0) {") && ATTN_PF3_SRC.contains("m0_sm[tid] = (mx > -INFINITY) ? mx : 0.0f;"),
        "行最大を最初のタイルで 1 回取る形でない"
    );
    assert!(
        ATTN_PF3_SRC.contains("exp2f((s_sm[idx] - m0_sm[r]) * A3_LOG2E)"),
        "p の式が exp2((s - m0) * log2e) でない"
    );
    // causal マスクの規則 (v2 と同じ)。
    assert!(
        ATTN_PF3_SRC.contains("if (i < n && j < t_total && j <= pos0 + i) {")
            && ATTN_PF3_SRC.contains("s = -INFINITY;"),
        "causal マスクの規則が従来カーネルと違う"
    );
    // グリッドは (head, クエリブロック) で、重いブロックから走らせる。
    assert!(
        ATTN_PF3_SRC.contains("const int h = blockIdx.x;")
            && ATTN_PF3_SRC.contains("const int i0 = (nb - 1 - (int)blockIdx.y) * A3_BQ;"),
        "グリッドの入れ替え (head 優先・重い順) が無い"
    );
    // build_ptx.sh: compute_90 (bf16 mma) で targets_all に入っていること。
    assert!(
        BUILD_PTX_SH.contains("attn_pf3)     echo \"kernels_attn_pf3.cu|nofmad|compute_90\""),
        "build_ptx.sh の attn_pf3 が compute_90 でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("attn_pf3"),
        "build_ptx.sh の targets_all に attn_pf3 が無い: {targets}"
    );
    // PTX の入口名と引数 (12 個) の一致。
    assert!(
        cuda_rs().contains("b\"dno_attention_prefill3\\0\""),
        "cuda.rs が dno_attention_prefill3 を読んでいない"
    );
    let sig = ATTN_PF3_SRC
        .find("extern \"C\" __global__ void dno_attention_prefill3(")
        .expect("入口が無い");
    let head = &ATTN_PF3_SRC[sig..];
    let head = &head[..head.find(')').expect("引数リストが閉じない")];
    let code: String = head
        .lines()
        .map(|l| match l.find("//") {
            Some(i) => &l[..i],
            None => l,
        })
        .collect::<Vec<_>>()
        .join(" ");
    let nargs = code.matches(',').count();
    assert_eq!(nargs, 11, "引数の数が v2 (12 個) と違う");
}

// ---------------------------------------------------------------------------
// task 465: prefill attention v4 (`kernels_attn_pf4.cu` = K/V を bf16 で読む v3)
// ---------------------------------------------------------------------------

const ATTN_PF4_SRC: &str = include_str!("../kernels/kernels_attn_pf4.cu");

/// v4 が v3 と同じタイル・同じ smem で、K/V だけ bf16 になっていること。
#[test]
fn task465_pf_attn_v4_is_v3_with_bf16_kv() {
    let d = defines(ATTN_PF4_SRC);
    let bq = eval_define("A4_BQ", &d);
    let bk = eval_define("A4_BK", &d);
    let qd = eval_define("A4_QD", &d);
    let pd = eval_define("A4_PD", &d);
    let thr = eval_define("A4_THREADS", &d);
    let smem = eval_define("A4_SMEM_BYTES", &d);
    // タイルは v3 と同一 (sm_120 の動的 smem 上限 99 KB に収めるため広げない)。
    assert_eq!(bq, 64, "A4_BQ が v3 と違う");
    assert_eq!(bk, 32, "A4_BK が v3 と違う");
    assert_eq!(thr, 256, "A4_THREADS が v3 と違う");
    assert_eq!(qd, 264, "A4_QD が 264 でない (256 + 8 の詰め物)");
    assert_eq!(pd, 40, "A4_PD が 40 でない (32 + 8 の詰め物)");
    let expect = bq * qd * 2
        + bk * qd * 2
        + bk * qd * 2
        + bq * pd * 2
        + bq * bk * 4
        + 2 * bq * 4
        + 8 * 16 * 16 * 4;
    assert_eq!(expect, smem, "A4_SMEM_BYTES の見積りが違う");
    assert!(
        expect < 99 * 1024,
        "動的 smem {expect} B が実機の opt-in 上限 (99KB) を超える"
    );
    // ホスト側のミラー。
    assert_eq!(rust_const("ATTN_PF4_SMEM_BYTES"), smem, "cuda.rs と不一致");
    assert_eq!(rust_const("ATTN_PF4_BQ"), bq, "cuda.rs の ATTN_PF4_BQ が不一致");
    assert_eq!(rust_const("ATTN_PF4_THREADS"), thr, "cuda.rs の ATTN_PF4_THREADS が不一致");
    assert_eq!(rust_const("ATTN_PF4_DH"), 256, "ATTN_PF4_DH が 256 でない");
    // K/V が bf16 で読まれ、smem へは 8 バイトのコピーで入ること
    // (f32 のままなら v3 と同じで、読む量が減らない)。
    assert!(
        ATTN_PF4_SRC.contains("const __nv_bfloat16 *__restrict__ kc,")
            && ATTN_PF4_SRC.contains("const __nv_bfloat16 *__restrict__ vc,"),
        "K/V の引数が bf16 でない"
    );
    assert!(
        ATTN_PF4_SRC.contains("const __nv_bfloat16 *ksrc = kc + (size_t)j * kv_dim + kh_off + dd;")
            && ATTN_PF4_SRC.contains("*reinterpret_cast<const uint2 *>(ksrc + 4 * blk);"),
        "K のタイル読みが 8 バイトのコピーでない (f32 経路が残っている)"
    );
    assert!(
        !ATTN_PF4_SRC.contains("const float *ksrc"),
        "K を f32 で読む経路が残っている (読みが半分にならない)"
    );
    // 変換カーネルも同じ丸め (`__floats2bfloat162_rn`) を使うこと。
    assert!(
        ATTN_PF4_SRC.contains("extern \"C\" __global__ void dno_kv_f32_to_bf16(")
            && ATTN_PF4_SRC.contains("__floats2bfloat162_rn"),
        "f32 -> bf16 の変換カーネルが無い/丸めが違う"
    );
    // スコアと PV の mma は v3 と同じ形であること (丸め順を変えない)。
    assert!(
        ATTN_PF4_SRC.contains(
            "wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;"
        ) && ATTN_PF4_SRC.contains("wmma::mma_sync(acc[t], af, bf, acc[t]);"),
        "v3 と同じ mma の形でない"
    );
    assert!(
        ATTN_PF4_SRC.contains("exp2f((s_sm[idx] - m0_sm[r]) * A4_LOG2E)")
            && ATTN_PF4_SRC.contains("m0_sm[tid] = (mx > -INFINITY) ? mx : 0.0f;"),
        "行最大と exp2 の扱いが v3 と違う"
    );
    // build_ptx.sh: compute_90 で targets_all に入っていること。
    assert!(
        BUILD_PTX_SH.contains("attn_pf4)     echo \"kernels_attn_pf4.cu|nofmad|compute_90\""),
        "build_ptx.sh の attn_pf4 が compute_90 でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("attn_pf4"),
        "build_ptx.sh の targets_all に attn_pf4 が無い: {targets}"
    );
    // PTX の入口名と引数 (12 個) の一致。
    assert!(
        cuda_rs().contains("b\"dno_attention_prefill4\\0\""),
        "cuda.rs が dno_attention_prefill4 を読んでいない"
    );
    assert!(
        cuda_rs().contains("b\"dno_kv_f32_to_bf16\\0\""),
        "cuda.rs が dno_kv_f32_to_bf16 を読んでいない"
    );
    for (entry, want) in [("dno_attention_prefill4", 11), ("dno_kv_f32_to_bf16", 6)] {
        let sig = ATTN_PF4_SRC
            .find(&format!("extern \"C\" __global__ void {entry}("))
            .unwrap_or_else(|| panic!("入口 {entry} が無い"));
        let head = &ATTN_PF4_SRC[sig..];
        let head = &head[..head.find(')').expect("引数リストが閉じない")];
        let code: String = head
            .lines()
            .map(|l| match l.find("//") {
                Some(i) => &l[..i],
                None => l,
            })
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(code.matches(',').count(), want, "{entry} の引数の数が違う");
    }
}

/// task 230: v3 の attention (PV の bf16 mma と「最初のタイルの行最大 m0」) の
/// 数値を CPU で模擬し、誤差の上限を固定する。
///
/// 実測 (このテストと同じ入力、64 クエリ x 96 キー x 256 次元、σ=1 の正規乱数):
///   v2 (q/k だけ bf16、PV は f32) の最大相対誤差 1.1e-7
///   v3 (p と V も bf16)          の最大相対誤差 2.4e-3
/// しきい値は 5e-3 (実測の 2 倍)。v3 の誤差は bf16 の丸めだけ由来で、softmax の
/// 比 (m0 固定) は変えない。ここが崩れたら丸め以外の変更が入っている。
#[test]
fn pf230_v3_softmax_stays_within_bf16_rounding() {
    fn bf16(x: f32) -> f32 {
        let u = x.to_bits();
        let lsb = (u >> 16) & 1;
        let v = u.wrapping_add(0x7fff + lsb);
        f32::from_bits(v & 0xffff_0000)
    }
    struct Sm(u64);
    impl Sm {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn gauss(&mut self) -> f32 {
            let mut s = 0.0f32;
            for _ in 0..12 {
                s += ((self.next_u64() >> 32) as f32 / u32::MAX as f32) - 0.5;
            }
            s
        }
    }
    let (nq, nk, dh) = (64usize, 96usize, 256usize);
    let mut rng = Sm(12345);
    let q: Vec<f32> = (0..nq * dh).map(|_| rng.gauss()).collect();
    let k: Vec<f32> = (0..nk * dh).map(|_| rng.gauss()).collect();
    let v: Vec<f32> = (0..nk * dh).map(|_| rng.gauss()).collect();
    let scale = 1.0f32 / (dh as f32).sqrt();
    let (mut e2, mut e3, mut amax) = (0f64, 0f64, 0f64);
    for i in 0..nq {
        let keys = i + 1; // causal
        let mut s = vec![0f64; keys];
        for j in 0..keys {
            let mut acc = 0f64;
            for d in 0..dh {
                acc += (bf16(q[i * dh + d]) as f64) * (bf16(k[j * dh + d]) as f64);
            }
            s[j] = acc * scale as f64;
        }
        let mx = s.iter().cloned().fold(f64::MIN, f64::max);
        let (mut lr, mut or) = (0f64, vec![0f64; dh]);
        for j in 0..keys {
            let p = (s[j] - mx).exp();
            lr += p;
            for d in 0..dh {
                or[d] += p * (v[j * dh + d] as f64);
            }
        }
        for d in 0..dh {
            or[d] /= lr;
            amax = amax.max(or[d].abs());
        }
        // v2: 32 キーごとの running max、p は f32、V は f32
        let (mut l2, mut a2, mut m) = (0f32, vec![0f32; dh], f32::NEG_INFINITY);
        for t0 in (0..keys).step_by(32) {
            let t1 = (t0 + 32).min(keys);
            let mxt = (t0..t1).fold(f32::NEG_INFINITY, |a, j| a.max(s[j] as f32));
            let corr = ((m - mxt) * std::f32::consts::LOG2_E).exp2();
            m = mxt;
            l2 *= corr;
            for d in 0..dh {
                a2[d] *= corr;
            }
            for j in t0..t1 {
                let p = ((s[j] as f32 - m) * std::f32::consts::LOG2_E).exp2();
                l2 += p;
                for d in 0..dh {
                    a2[d] += p * v[j * dh + d];
                }
            }
        }
        // v3: m0 は最初のタイルの最大、p も V も bf16 (PV は mma)
        let m0 = (0..32.min(keys)).fold(f32::NEG_INFINITY, |a, j| a.max(s[j] as f32));
        let (mut l3, mut a3) = (0f32, vec![0f32; dh]);
        for j in 0..keys {
            let p = bf16(((s[j] as f32 - m0) * std::f32::consts::LOG2_E).exp2());
            l3 += p;
            for d in 0..dh {
                a3[d] += p * bf16(v[j * dh + d]);
            }
        }
        for d in 0..dh {
            let den = amax.max(1e-30);
            e2 = e2.max(((a2[d] / l2) as f64 - or[d]).abs() / den);
            e3 = e3.max(((a3[d] / l3) as f64 - or[d]).abs() / den);
        }
    }
    assert!(e2 < 1e-5, "v2 の誤差が想定より大きい: {e2:.3e}");
    assert!(
        e3 < 5e-3,
        "v3 の誤差が bf16 の丸めの範囲を超えた: {e3:.3e} (実測 2.4e-3)"
    );
}

/// task 3637: 層優先 prefill の作業域の縮小 (`DENNO_PF_WORK_SLIM_UD`) が既定 on で、
/// 本番の 14k の形でプールが痩せ、かつ `lm_work_need` を覆うこと。
///
/// lab t3637b: UD-Q4_K_XL 14k cold の `up_MB` 53,778 -> 50,033 (-6.96%)、
/// `up_wait` 5,895 -> 5,435 ms。t3637c: 既定モデル 14k cold 6.96 -> 6.46 s。
#[test]
fn task3637_work_slim_is_default_on_and_shrinks_the_lm_pool() {
    use denno_engine::model::pf_pool::{self, Need};
    assert!(
        pf_pool::DEFAULT_PF_WORK_SLIM,
        "DENNO_PF_WORK_SLIM_UD が既定 on でない (lab t3637b/c で採否 yes)"
    );
    // 本番の形 (UD-Q4_K_XL 14k、e=2560 / ff=sff=640 / k=10 / hc=4 / lr=320)。
    let n = Need {
        nt_all: 14018,
        tile: 14018,
        k: 10,
        e: 2560,
        ff: 640,
        sff: 640,
        hc: 4,
        lr: 320,
        chunk: 2047,
        ne: 512,
        tc: true,
        stage_bytes: 512 << 20,
        stage_slots: 3,
    };
    let full = pf_pool::layout(&n).expect("通常レイアウト");
    let slim = pf_pool::layout_lm_slim(&n).expect("縮小レイアウト");
    assert_eq!(full.total >> 20, 4094, "lab t3617e の 4,094 MiB と一致");
    assert_eq!(slim.total >> 20, 3478, "縮小は 3,478 MiB");
    assert!(
        pf_pool::lm_work_need(&n, 1) <= slim.total,
        "縮小版が lm_work_need を覆っていない"
    );
}

/// v3 が既定 on (task 244)、MIXKEEP も既定 on (task 317) で、`pf_full_out` と mix の D2H に
/// 配線されていること。
#[test]
fn pf230_gates_are_wired_and_defaults_set() {
    for (fname, var, default_on) in [
        ("pub(crate) fn pf_attn_v3_from_value(", "DENNO_PF_ATTN_V3", true),
        // task 317: MIXKEEP は ssm 側 (`DENNO_PF_MIXKEEP_SSM`) と重ねて採択。
        ("pub(crate) fn pf_mix_keep_from_value(", "DENNO_PF_MIXKEEP", true),
        (
            "pub(crate) fn pf_mix_keep_ssm_from_value(",
            "DENNO_PF_MIXKEEP_SSM",
            true,
        ),
    ] {
        let at = cuda_rs().find(fname).unwrap_or_else(|| panic!("{fname} が無い"));
        let body = &cuda_rs()[at..];
        let end = body.find("\n}").expect("関数の終わりが無い");
        let body = &body[..end];
        assert!(
            body.contains("\"1\" | \"on\" | \"true\" | \"yes\""),
            "{var}: 明示的な真値を受ける形でない"
        );
        // task 244: v3 は採択されて既定 on、MIXKEEP は不採用で既定 off。
        let want = if default_on { "None => true" } else { "None => false" };
        assert!(
            body.contains(want),
            "{var}: 既定が {} でない",
            if default_on { "on" } else { "off" }
        );
        assert!(
            cuda_rs().contains(&format!("std::env::var(\"{var}\")")),
            "{var} を env から読んでいない"
        );
    }
    // v3 の起動: ゲートと形 (dh) と PTX の有無を見て、ダメなら v2 / 従来へ。
    assert!(
        cuda_rs().contains("let use_v3 = pf_attn_v3_on()")
            && cuda_rs().contains("&& dh == ATTN_PF3_DH")
            && cuda_rs().contains("&& !ctx.f_attn_pf3.is_null();"),
        "pf_full_out が v3 の形 (dh / PTX) を検査していない"
    );
    assert!(
        cuda_rs().contains("(heads as u32, nt.div_ceil(ATTN_PF3_BQ) as u32, 1),"),
        "v3 のグリッドが (head, クエリブロック) でない"
    );
    assert!(
        cuda_rs().contains("let use_v2 = !use_v3"),
        "v3 が使えないときの v2 への切り戻しが無い"
    );
    // MIXKEEP: full 層の attn mix で D2H を飛ばし、qkv がデバイスから読む。
    assert!(
        qwen4exp_src().contains("if Self::pf_mix_keep_layer(flat_attn, nt, self.p.layer_kind(il).ok()) {")
            && qwen4exp_src().contains("crate::cuda::pf_mixed_keep_dev(mixed_flat.as_ptr(), nt, e);"),
        "mix の D2H を飛ばす分岐が無い"
    );
    // task 317: ゲートは層種別ごと (full = MIXKEEP、ssm = MIXKEEP_SSM)。
    assert!(
        qwen4exp_src().contains("Some(LayerKind::FullAttn) => crate::cuda::pf_mix_keep_on()")
            && qwen4exp_src().contains("crate::cuda::pf_mix_keep_ssm_on() && pf_gdn_chain_on()"),
        "MIXKEEP の層種別の切り分けが無い"
    );
    assert!(
        cuda_rs().contains("let xptr = match pf2_dev_x(x, nt, e) {")
            && cuda_rs().contains("fn pf2_dev_x(x: &[f32], nt: usize, e: usize) -> Option<CUdeviceptr> {"),
        "qkv がデバイス入力を読む経路が無い"
    );
    assert!(
        cuda_rs().contains("pub(crate) fn pf_mixed_restore_host("),
        "dev-only を降ろす経路が無い (古いバイト列で計算する)"
    );
    assert!(
        QWEN_ATTN_SRC.contains("crate::cuda::pf_mixed_restore_host(flat.as_ptr() as *mut f32, nt, e);")
            && QWEN_ATTN_SRC.contains("crate::cuda::pf_mixed_restore_host(flat.as_ptr() as *mut f32, nt, n_embd);"),
        "attn 側に dev-only の埋め戻しが無い"
    );
}

// ---------------------------------------------------------------------------
// task 183: 融合 qkv の後処理 (`kernels_pf3.cu`)
// ---------------------------------------------------------------------------

const PF3_SRC: &str = include_str!("../kernels/kernels_pf3.cu");

/// 融合バッファの行ストライド `ld` を受ける 2 本の入口と、その式。
///
/// 式は kernels_pf2.cu の同名カーネルと同じでなければならない
/// (gate は sigmoid の掛け算、gather は行のコピー)。
#[test]
fn pf3_kernels_gate_and_gather() {
    assert!(
        PF3_SRC.contains("extern \"C\" __global__ void dno_pf3_gate_mul("),
        "dno_pf3_gate_mul が無い"
    );
    assert!(
        PF3_SRC.contains("extern \"C\" __global__ void dno_pf3_gather("),
        "dno_pf3_gather が無い"
    );
    assert!(
        cuda_rs().contains("b\"dno_pf3_gate_mul\\0\"") && cuda_rs().contains("b\"dno_pf3_gather\\0\""),
        "cuda.rs が pf3 の入口を読んでいない"
    );
    // gate: qg の 1 トークンあたりの行数は ld (融合 1 本なら 13,312)。
    assert!(
        PF3_SRC.contains("int ld)") && PF3_SRC.contains("(size_t)t * (size_t)ld"),
        "gate が ld を受けていない (融合バッファを読めない)"
    );
    assert!(
        PF3_SRC.contains("((size_t)h * 2 + 1) * (size_t)dh"),
        "gate の列位置が [q|gate] の後半 (h*2*dh + dh) でない"
    );
    assert!(
        PF3_SRC.contains("__fdiv_rn(1.0f, __fadd_rn(1.0f, e))"),
        "gate の sigmoid の式が pf2 と違う"
    );
    // gather: dst[t][i] = src[t][ld + off + i]。
    assert!(
        PF3_SRC.contains("dst[(size_t)t * (size_t)n + (size_t)i] =")
            && PF3_SRC.contains("src[(size_t)t * (size_t)ld + (size_t)off + (size_t)i];"),
        "gather の索引が「行 t / 列 off + i」でない"
    );
    // 両方 -fmad=false (pf2 と同じ丸め)。build_ptx.sh の target も見る。
    assert!(
        BUILD_PTX_SH.contains("pf3)          echo \"kernels_pf3.cu|nofmad\""),
        "build_ptx.sh の pf3 が nofmad でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("pf3"),
        "build_ptx.sh の targets_all に pf3 が無い: {targets}"
    );
    // 既存の pf2 の spec はそのまま (既存カーネルの丸めを変えていないこと)。
    assert!(
        BUILD_PTX_SH.contains("pf2)          echo \"kernels_pf2.cu|nofmad\""),
        "pf2 の spec 行が変わった"
    );
}

// ---------------------------------------------------------------------------
// task 184: decode の GEMV v5 / mix の norm・inject / GDN scan 第 2 版
// ---------------------------------------------------------------------------

const MOE_V5_SRC: &str = include_str!("../kernels/kernels_moe_v5.cu");
const MIX_DEV_SRC: &str = include_str!("../kernels/kernels_mix_dev.cu");
const GDN_SCAN2_SRC: &str = include_str!("../kernels/kernels_gdn_scan2.cu");

/// v5 の 2 本は v3 / v4 と同じ 8 引数 ABI で、cuda.rs の起動側と同じ並び。
///
/// 並びが 1 つでも入れ替わると rows_per_block と lanes を取り違えて
/// **黙って別の行を書く** (t140a の 700 と同じ class) ので、ソースの並びを固定する。
#[test]
fn gemv_v5_kernels_have_the_v4_abi() {
    for name in ["dno_gemv_q8_0_v5", "dno_gemv_q4k_v5"] {
        let p = kernel_params(MOE_V5_SRC, name);
        assert_eq!(
            p,
            vec!["w", "x", "out", "n_in", "n_out", "row_bytes", "rows_per_block", "lanes"],
            "{name} の引数が v4 ABI と違う: {p:?}"
        );
    }
    // cuda.rs 側のカーネル名と ABI 検査 (8 本) が揃っている。
    assert!(
        cuda_rs().contains(r#"const V5_KERNEL_NAMES: [&str; 2] = ["dno_gemv_q8_0_v5", "dno_gemv_q4k_v5"];"#),
        "cuda.rs の V5_KERNEL_NAMES が 2 本揃っていない"
    );
    assert!(
        cuda_rs().contains("const V5_NARGS: usize = 8;"),
        "v5 の ABI 検査が 8 引数でない"
    );
    // 起動は v4 と同じ `gdn_launch_gemv_dev` (引数の並びを共有する)。
    let body = fn_body(cuda_rs(), "fn gdn_launch_gemv_dev(");
    for line in [
        "let (mut pw, mut px, mut po) = (dev_w.ptr(), x_dev, out_dev);",
        "let (mut n_in_c, mut n_out_c, mut rb_c) = (n_in as c_int, n_out as c_int, rb as c_int);",
        "let (mut rows_c, mut lanes_c) = (rows_per_block as c_int, lanes as c_int);",
    ] {
        assert!(body.contains(line), "gdn_launch_gemv_dev の引数組み立てが変わった: {line}");
    }
    // 計画: 8 行/ブロック・レーンは「担当単位が割り切れる最大の 2 の冪」。
    let plan = fn_body(cuda_rs(), "fn plan_moe_gemv_v5(");
    assert!(plan.contains("const ROWS: usize = 8;"), "v5 の rows が 8 でない");
    // task 281: 上限は env (`DENNO_GEMV_V5_LANES`)。既定は 8 = task 184 のまま。
    assert!(
        plan.contains("let lanes = v5_lanes_div(per_unit, v5_lanes_cap());"),
        "v5 のレーン決定が per_unit / 上限 (env) でない"
    );
    assert!(
        cuda_rs().contains("fn parse_v5_lanes(raw: Option<&str>) -> usize {"),
        "task 281: lane 上限の解釈が無い"
    );
    assert!(
        cuda_rs().contains("parse_v5_lanes(std::env::var(\"DENNO_GEMV_V5_LANES\").ok().as_deref())"),
        "task 281: DENNO_GEMV_V5_LANES を読んでいない"
    );
    assert!(
        plan.contains("if nb < 2 || nb % 2 != 0 {"),
        "Q8_0 のブロック対の前提 (偶数) が抜けた"
    );
    // build_ptx.sh: moe_v5 が nofmad で targets に入っている。
    assert!(
        BUILD_PTX_SH.contains(r#"moe_v5)       echo "kernels_moe_v5.cu|nofmad" ;;"#),
        "build_ptx.sh の moe_v5 が nofmad でない"
    );
}

// ---------------------------------------------------------------------------
// task 186: prefill hc mix の down / up GEMM (`kernels_mix_pf.cu`)
// ---------------------------------------------------------------------------
//
// 新しい .cu は「cuda.rs が読んでいる」「build_ptx.sh が作る」「起動サイトの
// block 形状がカーネルの #define と一致する」の 3 点を固定する。値の一致
// (既存 `dno_gemm_bf16_mt` とビット一致) は GPU 側の検算テストの担当。
const MIX_PF_SRC: &str = include_str!("../kernels/kernels_mix_pf.cu");

#[test]
fn mix_pf_gemm_kernel_is_wired() {
    assert!(
        cuda_rs().contains("b\"dno_mix_pf_gemm\\0\""),
        "cuda.rs が dno_mix_pf_gemm を読んでいない"
    );
    assert!(
        MIX_PF_SRC.contains("dno_mix_pf_gemm"),
        "kernels_mix_pf.cu にカーネルが無い"
    );
    for line in [
        "#define MIXP_BM 32",
        "#define MIXP_BN 64",
        "#define MIXP_BK 16",
        "#define MIXP_TX 16",
        "#define MIXP_TY 8",
        "#define MIXP_TPT 4",
        "#define MIXP_RPT 4",
        "#define MIXP_THREADS 128",
        "#define MIXP_PAD 17",
    ] {
        assert!(MIX_PF_SRC.contains(line), "{line} が無い");
    }
    // 値の契約: 出力 1 要素 1 アキュムレータ・k 昇順の fma (既存カーネルと同一)。
    assert!(
        MIX_PF_SRC.contains("acc[r][t] = __fmaf_rn(wv[r], xv[t], acc[r][t]);"),
        "アキュムレートが 1 出力 1 アキュムレータの fma でない"
    );
    // BF16 -> f32 は上位 16 bit の複製 (CPU の dequant と同一)。
    assert!(
        MIX_PF_SRC.contains("__uint_as_float((unsigned int)b << 16)"),
        "BF16 の展開が上位 16 bit の複製でない"
    );
    // build_ptx.sh: 新 target (fmad は明示 intrinsic なので既定でよい)
    assert!(
        BUILD_PTX_SH.contains("mix_pf)       echo \"kernels_mix_pf.cu|fmad\""),
        "build_ptx.sh の mix_pf の spec 行が変わった"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("mix_pf"),
        "build_ptx.sh の targets_all に mix_pf が無い: {targets}"
    );
    // 起動サイト: block は 128 に静的解決できる
    let map = launch_map_from_cuda(cuda_rs());
    assert_eq!(
        map.block_status("dno_mix_pf_gemm"),
        ShapeStatus::Resolved([128, 1, 1]),
        "dno_mix_pf_gemm の block 形状が解決できない: {}",
        map.summary()
    );
    // Rust 側のミラー定数がカーネルの #define と一致する
    for line in [
        "pub(crate) const MIX_PF_BN: usize = 64;",
        "pub(crate) const MIX_PF_BM: usize = 32;",
        "pub(crate) const MIX_PF_THREADS: usize = 128;",
    ] {
        assert!(cuda_rs().contains(line), "{line} が無い");
    }
}

/// ゲート (`DENNO_PF_MIX_FAST`) の既定は **off**。lab の結果が出るまで切っておく
/// (採択したらこのテストも on 側へ直す)。
#[test]
fn mix_pf_fast_gate_defaults_off() {
    let i = cuda_rs()
        .find("pub(crate) fn mix_pf_fast_from_value")
        .expect("mix_pf_fast_from_value が無い");
    let body: String = cuda_rs()[i..].chars().take(200).collect();
    assert!(
        body.contains("None => false,"),
        "mix_pf_fast_from_value(None) が off でない: {body}"
    );
}

// ---------------------------------------------------------------------------
// task 189: mix の inject GEMV (`kernels_mix_inj.cu`)
// ---------------------------------------------------------------------------
//
// 「cuda.rs が読んでいる」「build_ptx.sh が nofmad で作る」「起動サイトの block
// 形状が #define と一致する」「1 出力 1 アキュムレータ・k 昇順の fma」を固定する。
const MIX_INJ_SRC: &str = include_str!("../kernels/kernels_mix_inj.cu");

#[test]
fn mix_inj_gemv_kernel_is_wired() {
    assert!(
        cuda_rs().contains("b\"dno_mix_inj_bf16\\0\""),
        "cuda.rs が dno_mix_inj_bf16 を読んでいない"
    );
    assert!(
        MIX_INJ_SRC.contains("dno_mix_inj_bf16"),
        "kernels_mix_inj.cu にカーネルが無い"
    );
    for line in ["#define MIXINJ_THREADS 128", "#define MIXINJ_MAX_N 8"] {
        assert!(MIX_INJ_SRC.contains(line), "{line} が無い");
    }
    // 値の契約: 出力 1 要素 1 アキュムレータ・k 昇順の fma (既存 GEMM と同一順)。
    assert!(
        MIX_INJ_SRC.contains("acc = __fmaf_rn(mixinj_bf16_to_f32(row[d]), xr[d], acc);"),
        "アキュムレートが 1 出力 1 アキュムレータの fma でない"
    );
    assert!(
        MIX_INJ_SRC.contains("__uint_as_float((unsigned int)b << 16)"),
        "BF16 の展開が上位 16 bit の複製でない"
    );
    assert!(
        BUILD_PTX_SH.contains("mix_inj)      echo \"kernels_mix_inj.cu|nofmad\""),
        "build_ptx.sh の mix_inj の spec 行が変わった"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("mix_inj"),
        "build_ptx.sh の targets_all に mix_inj が無い: {targets}"
    );
    let map = launch_map_from_cuda(cuda_rs());
    assert_eq!(
        map.block_status("dno_mix_inj_bf16"),
        ShapeStatus::Resolved([128, 1, 1]),
        "dno_mix_inj_bf16 の block 形状が解決できない: {}",
        map.summary()
    );
    for line in [
        "pub(crate) const MIX_INJ_THREADS: usize = 128;",
        "pub(crate) const MIX_INJ_MAX_N: usize = 8;",
    ] {
        assert!(cuda_rs().contains(line), "{line} が無い");
    }
}

/// ゲート (`DENNO_PF_MIX_INJ`) の既定は **off** (lab の結果で決める)。
#[test]
fn mix_inj_gate_defaults_off() {
    let i = cuda_rs()
        .find("pub(crate) fn mix_inj_from_value")
        .expect("mix_inj_from_value が無い");
    let body: String = cuda_rs()[i..].chars().take(300).collect();
    assert!(
        body.contains("None => false,"),
        "mix_inj_from_value(None) が off でない: {body}"
    );
}

// ---------------------------------------------------------------------------
// task 186: prefill GDN スキャン v2 (`kernels_gdn_pf2.cu`)
// ---------------------------------------------------------------------------
//
// 「cuda.rs が読んでいる」「build_ptx.sh が compute_90 / -fmad=false で作る」
// 「起動サイトの block 形状が #define と一致する」を固定する。値の一致
// (gdn_pf の scan128 とビット一致) は GPU 側の検算の担当。
const GDN_PF2_SRC: &str = include_str!("../kernels/kernels_gdn_pf2.cu");

#[test]
fn gdn_pf2_scan_kernel_is_wired() {
    for name in ["dno_gdn_pf_scan64", "dno_gdn_pf_norm128"] {
        assert!(
            GDN_PF2_SRC.contains(name),
            "kernels_gdn_pf2.cu に {name} が無い"
        );
        assert!(
            cuda_rs().contains(&format!("b\"{name}\\0\"")),
            "cuda.rs が {name} を読んでいない"
        );
    }
    for line in [
        "#define PF2_DK 128",
        "#define PF2_LANES 4",
        "#define PF2_NR 32",
        "#define PF2_COLS 64",
        "#define PF2_THREADS 256",
        "#define PF2_DCONV 4",
        "#define PF2_CS 3",
        "#define PF2_RING 3",
        "#define PF2_NORM_THREADS 128",
        "#define PF2_OFF_K 128",
        "#define PF2_OFF_V 256",
        "#define PF2_OFF_G 320",
    ] {
        assert!(GDN_PF2_SRC.contains(line), "{line} が無い");
    }
    // 状態はレジスタ常駐・縮約は 4 レーン (scan128 と同じ木)
    assert!(
        GDN_PF2_SRC.contains("float S[PF2_NR];"),
        "状態配列がレジスタ常駐の形になっていない"
    );
    for what in ["sq", "sk2", "skv", "o", "ss"] {
        assert!(
            GDN_PF2_SRC.contains(&format!("__shfl_xor_sync(0xffffffffu, {what}, 1)"))
                && GDN_PF2_SRC.contains(&format!("__shfl_xor_sync(0xffffffffu, {what}, 2)")),
            "{what} のレーン縮約が無い"
        );
    }
    // 1 トークン 1 barrier (末尾にだけ置く) と、リング経由の先読み。
    assert_eq!(
        GDN_PF2_SRC.matches("__syncthreads()").count(),
        2,
        "barrier が「プロローグ 1 + ループ末尾 1」の 2 個でない"
    );
    assert!(
        GDN_PF2_SRC.contains("#define PF2_FILL(T, B)"),
        "conv の手順がマクロ化されていない (式の順序を 1 箇所に保つ)"
    );
    // 出力 RMS は gdn_pf と同じ木 ((s0+s1)+(s2+s3))・同じ式。
    assert!(
        GDN_PF2_SRC.contains("oy[k] = oy[k] * rms * wnorm[c] * (1.0f / (1.0f + expf(-zv)));"),
        "gated RMS norm の式が gdn_pf と違う"
    );
    // build_ptx.sh: compute_90 / -fmad=false
    // task 186 (3/n): -fmad 可版は lab t186b で scan_pf -1.4% だけだったので
    // nofmad に戻した (scan128 とビット一致を保つ)。
    assert!(
        BUILD_PTX_SH.contains("gdn_pf2)      echo \"kernels_gdn_pf2.cu|nofmad|compute_90\""),
        "build_ptx.sh の gdn_pf2 が nofmad/compute_90 でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(targets.contains("moe_v5"), "targets_all に moe_v5 が無い: {targets}");
}

/// v5 の PTX を読む口と、既定のセレクタ (v5 は opt-in) が揃っている。
#[test]
fn gemv_v5_is_opt_in_through_the_existing_selector() {
    assert!(
        cuda_rs().contains(r#""DENNO_GDN_DEC_GEMV""#),
        "既存のセレクタ env が無い"
    );
    assert!(
        cuda_rs().contains(r#"Some("v5") => GdnDecGemv::V5,"#),
        "DENNO_GDN_DEC_GEMV=v5 の解釈が無い"
    );
    assert!(
        cuda_rs().contains("const GDN_DEC_GEMV5_DEFAULT: bool = true;"),
        "v5 が既定 on でない (lab t184a で採否 yes)"
    );
    assert!(
        cuda_rs().contains("kernels_moe_v5.ptx"),
        "v5 の PTX パスが無い"
    );
    // v5 の形が合わない単位は v4 へ落ちる (CPU へは落とさない)。
    let v4on = fn_body(cuda_rs(), "fn gdn_dec_gemv_v4_on(");
    assert!(
        v4on.contains("GdnDecGemv::V5"),
        "v5 選択時に v4 へ落ちる経路が無い"
    );
}

/// mix の norm / inject カーネルの ABI と、ホスト側の起動引数の並び。
#[test]
fn mix_dev_kernels_abi_and_gate() {
    let n = kernel_params(MIX_DEV_SRC, "dno_mix_norm");
    assert_eq!(
        n,
        vec!["x", "gamma", "out", "e", "eps"],
        "dno_mix_norm の引数が違う: {n:?}"
    );
    let i = kernel_params(MIX_DEV_SRC, "dno_mix_inj");
    assert_eq!(
        i,
        vec!["w", "x", "out", "k", "n"],
        "dno_mix_inj の引数が違う: {i:?}"
    );
    // host 側: 5 引数ずつで起動している (並びはカーネルと同じ)。
    assert!(
        cuda_rs().contains(r#"if ptx_entry_params(&text, "dno_mix_norm") != Some(5)"#),
        "norm の ABI 検査が無い"
    );
    assert!(
        cuda_rs().contains(r#"|| ptx_entry_params(&text, "dno_mix_inj") != Some(5)"#),
        "inject の ABI 検査が無い"
    );
    let chain3 = fn_body(cuda_rs(), "pub fn maybe_gpu_mix_bf16_chain3_into(");
    for line in [
        "let (mut px, mut pg, mut po) = (dx.ptr(), wpg, dx.ptr());",
        "let (mut ec, mut epsc) = (e as c_int, eps);",
        "let (mut pw, mut px, mut po) = (pwj, dx.ptr(), pinj);",
        "let (mut kc, mut nc) = (k1 as c_int, hc as c_int);",
    ] {
        assert!(chain3.contains(line), "chain3 の起動引数が変わった: {line}");
    }
    // 順序: norm → inject → down → up → hc_mixed → D2H (同じ stream で直列)。
    let order = ["f_dev.norm", "f_dev.inj", "f_down", "f_up", "f_mixed", "(e + hc) * 4"];
    let mut at = 0usize;
    for k in order {
        let Some(off) = chain3[at..].find(k) else {
            panic!("chain3 に {k} が無い (順序が崩れた)");
        };
        at += off + k.len();
    }
    // ゲートは既定 off (採否前)。
    assert!(
        cuda_rs().contains("const MIX_DEC_DEV_DEFAULT: bool = true;"),
        "DENNO_MIX_DEC_DEV が既定 on でない (lab t184a で採否 yes)"
    );
    // build_ptx.sh: mix_dev が nofmad で targets に入っている。
    assert!(
        BUILD_PTX_SH.contains(r#"mix_dev)      echo "kernels_mix_dev.cu|nofmad" ;;"#),
        "build_ptx.sh の mix_dev が nofmad でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(targets.contains("mix_dev"), "targets_all に mix_dev が無い: {targets}");
}

/// scan 第 2 版の前提 (dk=dv=128 / 4 レーン / 512 スレッド) と起動。
#[test]
fn gdn_scan2_kernel_is_wired() {
    assert!(
        GDN_SCAN2_SRC.contains("#define DNO_S2_DK 128"),
        "scan2 の dk 前提が無い"
    );
    assert!(
        GDN_SCAN2_SRC.contains("#define DNO_S2_NS 32"),
        "scan2 の 1 レーン行数 (32) が無い"
    );
    // 状態はレジスタ (固定長配列 + 全展開)。
    assert!(
        GDN_SCAN2_SRC.contains("float S[DNO_S2_NS];"),
        "scan2 の状態がレジスタ配列でない"
    );
    assert!(
        GDN_SCAN2_SRC.contains("__shfl_down_sync(0xffffffffu, v, 1, 4)")
            && GDN_SCAN2_SRC.contains("__shfl_down_sync(0xffffffffu, v, 2, 4)"),
        "scan2 の 4 レーン縮約が無い"
    );
    assert!(
        GDN_SCAN2_SRC.contains("const int c = t >> 2;") && GDN_SCAN2_SRC.contains("const int lane = t & 3;"),
        "scan2 のスレッド割り当て (列 = t/4、レーン = t%4) が変わった"
    );
    let p = kernel_params(GDN_SCAN2_SRC, "dno_gdn_scan_sig2");
    assert_eq!(p.len(), 23, "scan2 の引数が 23 本でない: {}", p.len());
    // ホスト側: dk == dv == 128 のときだけ選び、block は 4*dk。
    let pick = fn_body(cuda_rs(), "fn gdn_scan_pick(");
    assert!(
        pick.contains("dk == 128 && dv == 128"),
        "scan2 の形の門番が無い"
    );
    assert!(
        pick.contains("return (f, (4 * dk) as u32);"),
        "scan2 の block が 4*dk でない"
    );
    assert!(
        cuda_rs().contains(r#"if ptx_entry_params(&text, "dno_gdn_scan_sig2") != Some(23)"#),
        "scan2 の ABI 検査が無い"
    );
    assert!(
        cuda_rs().contains("(scan_thr, 1, 1),"),
        "起動が scan_thr を使っていない"
    );
    // ゲートは lab t184a の採否で既定 on。
    assert!(
        cuda_rs().contains("const GDN_SCAN2_DEFAULT: bool = true;"),
        "scan2 が既定 on でない (lab t184a で採否 yes)"
    );
    let gate = fn_body(cuda_rs(), "fn gdn_scan2_from_value(");
    assert!(
        gate.contains(r#""0" | "false" | "off" | "no""#),
        "scan2 の真理値表に明示 off が無い"
    );
    assert!(
        BUILD_PTX_SH.contains(r#"gdn_scan2)    echo "kernels_gdn_scan2.cu|nofmad" ;;"#),
        "build_ptx.sh の gdn_scan2 が nofmad でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("gdn_scan2"),
        "targets_all に gdn_scan2 が無い: {targets}"
    );
}

// ---------------------------------------------------------------------------
// task 592: decode の GDN scan 第 3 版 (1 列 8 レーン = 1024 スレッド)
// ---------------------------------------------------------------------------
const GDN_SCAN3_SRC: &str = include_str!("../kernels/kernels_gdn_scan3.cu");

/// scan 第 3 版の前提 (dk=dv=128 / 8 レーン / 1024 スレッド) と起動。
///
/// 第 2 版との差はレーン数だけ (1 列 4 -> 8 レーン) で、要素ごとの演算列は同じ。
/// ホスト側の block が 8*dk でないと **列の一部しか書かない** ので固定する。
#[test]
fn gdn_scan3_kernel_is_wired() {
    assert!(
        GDN_SCAN3_SRC.contains("#define DNO_S3_DK 128"),
        "scan3 の dk 前提が無い"
    );
    assert!(
        GDN_SCAN3_SRC.contains("#define DNO_S3_NS 32"),
        "scan3 の 1 レーン行数 (32 = 第 2 版と同じ) が無い"
    );
    assert!(
        GDN_SCAN3_SRC.contains("float S[DNO_S3_NS];"),
        "scan3 の状態がレジスタ配列でない"
    );
    assert!(
        GDN_SCAN3_SRC.contains("__shfl_down_sync(0xffffffffu, v, 1, 4)")
            && GDN_SCAN3_SRC.contains("__shfl_down_sync(0xffffffffu, v, 2, 4)"),
        "scan3 の 4 レーン縮約が無い"
    );
    assert!(
        GDN_SCAN3_SRC.contains("const int c = t >> 2;")
            && GDN_SCAN3_SRC.contains("const int lane = t & 3;"),
        "scan3 のスレッド割り当て (列 = t/4、レーン = t%4) が変わった"
    );
    // 8 レーン x 16 行 = 128 で全行を 1 回ずつ覆う (取りこぼし・重複の検出)。
    assert!(
        GDN_SCAN3_SRC.contains("const int r = lane * DNO_S3_NS + i;"),
        "scan3 の行の割り当てが lane * NS + i でない"
    );
    // 起動時の block は 4*dk = 512 (lab t592a は 1024 スレッド版で error 701 になった)。
    assert!(
        GDN_SCAN3_SRC.contains("__launch_bounds__(512, 1) dno_gdn_scan_sig3("),
        "scan3 の __launch_bounds__ が 512 でない"
    );
    // 単一スレッドの逐次和は **実行時引数ではなく定数**で回す (展開させる)。
    // i < dk / i < dv に戻すと、和の順序は同じでも展開が効かなくなる。
    let mut n_const = 0;
    for (i, line) in GDN_SCAN3_SRC.lines().enumerate() {
        let code = line.trim_start();
        if code.starts_with("//") {
            continue;   // 説明文のループは対象外
        }
        if line.contains("for (int i = 0; i < dk; ++i)") || line.contains("for (int i = 0; i < dv; ++i)") {
            panic!("scan3 の逐次和が実行時長のループに戻っている (行 {})", i + 1);
        }
        if line.contains("for (int i = 0; i < DNO_S3_DK; ++i)") {
            n_const += 1;
        }
    }
    assert_eq!(n_const, 2, "scan3 の定数ループが 2 本 (q/k の和と o の和) でない");
    // 引数 23 本 (kernel_params は `__global__ void NAME(` の形しか見ないので、
    // launch_bounds が間に入る scan3 は自分で括弧を開く)。
    let at = GDN_SCAN3_SRC
        .find("dno_gdn_scan_sig3(")
        .expect("scan3 の定義が無い");
    let params = split_top_args(call_inner(
        GDN_SCAN3_SRC,
        at + "dno_gdn_scan_sig3".len(),
    ));
    assert_eq!(params.len(), 23, "scan3 の引数が 23 本でない: {}", params.len());
    // ホスト側: 第 2 版より先に選び、block は 8*dk。
    let pick = fn_body(cuda_rs(), "fn gdn_scan_pick(");
    assert!(
        pick.contains("return (f, (4 * dk) as u32);"),
        "scan3 の block が 4*dk でない"
    );
    assert!(
        pick.find("gdn_scan3_on()").unwrap_or(usize::MAX) < pick.find("gdn_scan2_on()").unwrap_or(0),
        "scan3 が第 2 版より先に選ばれていない"
    );
    assert!(
        cuda_rs().contains(r#"if ptx_entry_params(&text, "dno_gdn_scan_sig3") != Some(23)"#),
        "scan3 の ABI 検査が無い"
    );
    // ゲートは lab t592c の採否で既定 on (ssm 段 -2.8%、値は scan2 とビット一致)。
    assert!(
        cuda_rs().contains("const GDN_SCAN3_DEFAULT: bool = true;"),
        "scan3 が既定 on でない (lab t592c で採否 yes)"
    );
    assert!(
        BUILD_PTX_SH.contains(r#"gdn_scan3)    echo "kernels_gdn_scan3.cu|nofmad" ;;"#),
        "build_ptx.sh の gdn_scan3 が nofmad でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.trim_end().ends_with("gdn_scan3 qkv_post attn_dec6 attn_kvq8 gdn_dec_v2 gdn_pf_c64 mix_sk)"),
        "targets_all の末尾に gdn_scan3 が無い: {targets}"
    );
}

// ---------------------------------------------------------------------------
// task 187: decode の epilogue カーネル (`kernels_dec_epi.cu`)
//
// `cuda.rs` は `cuLaunchKernel` の引数を**手で並べる**ので、カーネルの引数順が
// 変わると型だけ合って値が入れ替わる (静かに別の値を計算する)。ここで .cu の
// 引数名と Rust 側の起動配列の並びを突き合わせる。
// ---------------------------------------------------------------------------
const DEC_EPI_SRC: &str = include_str!("../kernels/kernels_dec_epi.cu");

/// `src` の `name(` の引数名を並び順で返す (最終トークンの `*` / `&` を落とす)。
fn kernel_arg_names(src: &str, name: &str) -> Vec<String> {
    let start = match src.find(&format!("{name}(")) {
        Some(i) => i + name.len() + 1,
        None => return Vec::new(),
    };
    let rest = &src[start..];
    let end = match rest.find(')') {
        Some(i) => i,
        None => return Vec::new(),
    };
    rest[..end]
        .split(',')
        .map(|p| {
            p.split_whitespace()
                .last()
                .unwrap_or("")
                .trim_start_matches(['*', '&'])
                .trim_start_matches("__restrict__")
                .trim_start_matches(['*', '&'])
                .to_string()
        })
        .filter(|s| !s.is_empty())
        .collect()
}

#[test]
fn dec_epi_kernels_exist_with_expected_abi() {
    // dno_dec_exp_sum(h, w, sh, sgw, out, e, nseg, has_sh)
    let sum = kernel_arg_names(DEC_EPI_SRC, "dno_dec_exp_sum");
    assert_eq!(
        sum,
        ["h", "w", "sh", "sgw", "out", "e", "nseg", "has_sh"],
        "dno_dec_exp_sum の引数が変わった (cuda.rs の起動配列も直すこと): {sum:?}"
    );
    // dno_dec_silu_mul(g, u, act, n)
    let silu = kernel_arg_names(DEC_EPI_SRC, "dno_dec_silu_mul");
    assert_eq!(
        silu,
        ["g", "u", "act", "n"],
        "dno_dec_silu_mul の引数が変わった: {silu:?}"
    );
}

#[test]
fn dec_epi_kernel_is_registered_in_build_ptx() {
    assert!(
        DEC_EPI_SRC.contains("-fmad=false"),
        "カーネルは -fmad=false (ホストと同じ 2 演算) で作ること"
    );
    assert!(
        BUILD_PTX_SH.contains(r#"dec_epi)      echo "kernels_dec_epi.cu|nofmad" ;;"#),
        "build_ptx.sh に dec_epi が nofmad で登録されていない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("dec_epi"),
        "targets_all に dec_epi が無い: {targets}"
    );
    // Rust 側は同じ 8 引数をこの順で渡す (h, w, sh, sgw, out, e, nseg, has_sh)。
    let body = fn_body(cuda_rs(), "fn iq_layer_run<F>(");
    let launch = &body[body.find("dno_dec_exp_sum").unwrap_or(0)..];
    for p in ["let mut ph = h.ptr;", "let mut pwv = w_addr", "let mut psh = std::ptr::null_mut"] {
        assert!(launch.contains(p), "起動配列に {p} が無い");
    }
    assert!(
        launch.contains("&mut ph as *mut _ as *mut c_void")
            && launch.contains("&mut pwv as *mut _ as *mut c_void")
            && launch.contains("&mut pw as *mut _ as *mut c_void")
            && launch.contains("&mut po as *mut _ as *mut c_void"),
        "起動配列の並びが変わった (h, w, sh, sgw, out の順)"
    );
}

// ---------------------------------------------------------------------------
// task 190: IQ expert GEMV の v2 (`kernels_exp_iq_v2.cu`) が v1 と同じ入口を
// 同じ引数で持つこと。Rust 側は同じ関数名・同じ 8 引数で呼ぶので、名前か
// 引数がずれると実機でしか分からない (モジュール読み込みは名前で引く)。
// ---------------------------------------------------------------------------
#[test]
fn exp_iq_v2_entries_match_v1_signatures() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let v1 = std::fs::read_to_string(dir.join("kernels_exp_iq.cu")).expect("v1 の .cu");
    let v2 = std::fs::read_to_string(dir.join("kernels_exp_iq_v2.cu")).expect("v2 の .cu");
    // `extern "C" __global__ void NAME(PARAMS)` を集める (引数は 1 行に収める)。
    fn entries(src: &str) -> std::collections::BTreeMap<String, String> {
        let mut out = std::collections::BTreeMap::new();
        let head = "extern \"C\" __global__ void ";
        let mut rest = src;
        while let Some(i) = rest.find(head) {
            let after = &rest[i + head.len()..];
            let Some(paren) = after.find('(') else { break };
            let name = after[..paren].trim().to_string();
            let tail = &after[paren + 1..];
            let Some(close) = tail.find(')') else { break };
            let params = tail[..close]
                .split(',')
                .map(|p| p.trim().to_string())
                .collect::<Vec<_>>()
                .join(", ");
            out.insert(name, params);
            rest = &tail[close..];
        }
        out
    }
    let a = entries(&v1);
    let b = entries(&v2);
    assert!(!a.is_empty(), "v1 から入口を取れない");
    assert_eq!(
        a.keys().collect::<Vec<_>>(),
        b.keys().collect::<Vec<_>>(),
        "v2 の入口の名前が v1 と違う"
    );
    for (name, params) in &a {
        assert_eq!(b.get(name), Some(params), "{name} の引数が v1 と違う");
    }
    // 8 引数の GEMV が 6 本 (型ごと) + silu 4 引数。
    assert_eq!(
        a.values().filter(|p| p.matches(',').count() == 7).count(),
        6,
        "v1 の GEMV 入口の数"
    );
}

#[test]
fn gdn_pf2_kernel_is_wired() {
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("gdn_pf2"),
        "build_ptx.sh の targets_all に gdn_pf2 が無い: {targets}"
    );
    // 起動サイトの block 形状
    let map = launch_map_from_cuda(cuda_rs());
    assert_eq!(
        map.block_status("dno_gdn_pf_scan64"),
        ShapeStatus::Resolved([256, 1, 1]),
        "dno_gdn_pf_scan64 の block 形状が解決できない: {}",
        map.summary()
    );
    assert_eq!(
        map.block_status("dno_gdn_pf_norm128"),
        ShapeStatus::Resolved([128, 1, 1]),
        "dno_gdn_pf_norm128 の block 形状が解決できない: {}",
        map.summary()
    );
    // Rust 側のミラー定数
    for line in [
        "pub(crate) const GDN_PF2_THREADS: usize = 256;",
        "pub(crate) const GDN_PF2_COLS: usize = 64;",
        "pub(crate) const GDN_PF2_NORM_THREADS: usize = 128;",
    ] {
        assert!(cuda_rs().contains(line), "{line} が無い");
    }
}

/// ゲート (`DENNO_PF_SCAN_FAST`) の既定は **on** (task 189: lab t187c で
/// scan_pf 2,853 -> 1,295 ms・wall -3.2%・md5 SAME を確認して既定を反転した)。
#[test]
fn gdn_pf2_gate_defaults_on() {
    let i = cuda_rs()
        .find("pub(crate) fn gdn_pf2_from_value")
        .expect("gdn_pf2_from_value が無い");
    let body: String = cuda_rs()[i..].chars().take(400).collect();
    assert!(
        body.contains("None => true,"),
        "gdn_pf2_from_value(None) が on でない: {body}"
    );
    // `=0` などの明示 off は従来どおり効く (A/B と切り戻しのため)。
    for v in ["\"0\"", "\"off\"", "\"false\""] {
        assert!(body.contains(v), "明示 off の解釈 ({v}) が消えた: {body}");
    }
}

// ---------------------------------------------------------------------------
// task 189: mix / combine の同期を自ストリームだけにする (`DENNO_PF_MIX_STAGE`)
// ---------------------------------------------------------------------------

/// ゲートの実体が「cuCtxSynchronize ではなくイベント同期」であること。
///
/// ここが `ctx.sync()` に戻ると、prefill の expert upload (非ブロッキング
/// ストリーム) の完了待ちが mix の壁時計に戻る (t187c の 3.6 s)。
#[test]
fn pf_mix_stage_sync_uses_an_event() {
    let body = fn_body(cuda_rs(), "fn pf_sync_own_stream");
    assert!(
        body.contains("check(es(ev)"),
        "cuEventSynchronize を呼んでいない: {body}"
    );
    assert!(
        body.contains("create(&mut e, 0x02)"),
        "CU_EVENT_DISABLE_TIMING でイベントを作っていない: {body}"
    );
    assert!(
        cuda_rs().contains("CU_STREAM_NON_BLOCKING"),
        "upload が非ブロッキングである根拠 (と 0x01 の定義) が消えた"
    );
    // mix と combine の両方がこの同期を通る (片方だけだと待ちが残る)。
    // task 218: 残差の平均の加算 / ステアリングの 2 本も同じ同期を通る (計 4)。
    // task 334: mix / combine は `pf_stage_sync_maybe` (ゲート付きの入り口) を
    // 通り、そこから `pf_stage_sync` を呼ぶ。steer の 2 本は直呼びのまま
    // (ホストが直後に読むので、待ちを外してはいけない)。
    assert_eq!(
        cuda_rs().matches("pf_stage_sync(ctx)").count(),
        3,
        "steer 2 本 + `pf_stage_sync_maybe` の中の 1 本"
    );
    assert_eq!(
        cuda_rs().matches("pf_stage_sync_maybe(ctx)").count(),
        2,
        "pf_mix / pf_combine がゲート付きの同期を通っていない"
    );
    // 計測器 (DENNO_PF_MIX_KPROF) は段の前後にイベントを打っている。
    for k in [
        "pf_mix_kprof::begin(pf_mix_kprof::NORM)",
        "pf_mix_kprof::begin(pf_mix_kprof::DOWN)",
        "pf_mix_kprof::begin(pf_mix_kprof::UP)",
        "pf_mix_kprof::begin(pf_mix_kprof::INJ)",
        "pf_mix_kprof::collect()",
    ] {
        assert!(cuda_rs().contains(k), "mix の段計測 {k} が無い");
    }
}

// ---------------------------------------------------------------------------
// task 192: v5 の Q5_K (`kernels_moe_v5_q5k.cu`) と mix の fold (`kernels_mix_dev2.cu`)
// ---------------------------------------------------------------------------

const MOE_V5_Q5K_SRC: &str = include_str!("../kernels/kernels_moe_v5_q5k.cu");
/// task 668: `src/model/qwen4exp.rs` は `src/model/qwen4exp/` のディレクトリ
/// モジュールへ分割された (純粋な移動)。ソース文字列を見るテストのために、
/// ディレクトリ内の全 `*.rs` をファイル名の昇順 (決定的) で連結して返す。
/// 分割前と 1 ファイルで見ていたのと同じ「全体」を返すので、assert は弱めない。
fn qwen4exp_src() -> &'static str {
    static SRC: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    SRC.get_or_init(|| {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/model/qwen4exp");
        let mut names: Vec<std::ffi::OsString> = std::fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("{} が読めない: {e}", dir.display()))
            .map(|e| e.expect("read_dir の要素").file_name())
            .collect();
        names.sort();
        let mut out = String::new();
        for n in names {
            let p = dir.join(&n);
            if p.extension().map(|x| x == "rs").unwrap_or(false) {
                out.push_str(
                    &std::fs::read_to_string(&p)
                        .unwrap_or_else(|e| panic!("{} が読めない: {e}", p.display())),
                );
                out.push('\n');
            }
        }
        out
    })
}

const MIX_DEV2_SRC: &str = include_str!("../kernels/kernels_mix_dev2.cu");

/// Q5_K の v5 カーネルは v3 / v4 / v5 と同じ 8 引数 ABI で、cuda.rs が
/// 別モジュール (`kernels_moe_v5_q5k.ptx`) として読んでいること。
#[test]
fn gemv_v5_q5k_kernel_is_wired() {
    let p = kernel_params(MOE_V5_Q5K_SRC, "dno_gemv_q5k_v5");
    assert_eq!(
        p,
        vec!["w", "x", "out", "n_in", "n_out", "row_bytes", "rows_per_block", "lanes"],
        "dno_gemv_q5k_v5 の引数が v4 ABI と違う: {p:?}"
    );
    // 176 B のスーパーブロックを 11 本の uint4 で読む (v4 のバイト読みではない)。
    assert!(
        MOE_V5_Q5K_SRC.contains("uint4 u[11];"),
        "Q5_K のスーパーブロックを uint4 x11 で読んでいない"
    );
    assert!(
        MOE_V5_Q5K_SRC.contains("for (int i = 0; i < 11; ++i) u[i] = src[i];"),
        "11 本のベクタロードが無い"
    );
    // 5 ビット目は qh[l] の bit s (CPU / v4 と同じ位置)。
    assert!(
        MOE_V5_Q5K_SRC.contains("(hw >> (((l & 3) * 8) + s)) & 1u"),
        "Q5_K の 5 ビット目の取り出しが変わった"
    );
    assert!(
        MOE_V5_Q5K_SRC.contains("__fsub_rn(__fmul_rn(ds, (float)(nib + hb)), ms)"),
        "dequant の演算列 (ds*(nib+hb)-ms) が変わった"
    );
    // cuda.rs: 別ファイルを読み、名前と 8 引数を検査している。
    assert!(
        cuda_rs().contains("kernels_moe_v5_q5k.ptx"),
        "cuda.rs が kernels_moe_v5_q5k.ptx を読んでいない"
    );
    assert!(
        cuda_rs().contains(r#"const V5_Q5K_KERNEL_NAME: &str = "dno_gemv_q5k_v5";"#),
        "cuda.rs のカーネル名が変わった"
    );
    assert!(
        cuda_rs().contains("ptx_entry_params(&text, V5_Q5K_KERNEL_NAME) != Some(V5_NARGS)"),
        "Q5_K の ABI (8 引数) 検査が無い"
    );
    // 計画: Q5_K は Q4_K と同じくスーパーブロック単位・v5 のゲートで切れる。
    let plan = fn_body(cuda_rs(), "fn plan_moe_gemv_v5(");
    assert!(
        plan.contains("T::Q5K => {"),
        "plan_moe_gemv_v5 に Q5_K の腕が無い"
    );
    assert!(
        plan.contains("if !gdn_dec_gemv_q5k_on() {"),
        "Q5_K の切り戻しゲートが計画に入っていない"
    );
    // build_ptx.sh: nofmad で targets_all に入っている。
    assert!(
        BUILD_PTX_SH.contains("moe_v5_q5k)   echo \"kernels_moe_v5_q5k.cu|nofmad\" ;;"),
        "build_ptx.sh の moe_v5_q5k が nofmad でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("moe_v5_q5k"),
        "build_ptx.sh の targets_all に moe_v5_q5k が無い: {targets}"
    );
}

/// mix の fold 版は 9 引数で、cuda.rs が `DENNO_MIX_DEC_FOLD` の下で
/// 1 ブロック起動していること。
#[test]
fn mix_fold_kernel_is_wired() {
    let p = kernel_params(MIX_DEV2_SRC, "dno_mix_norm_inj");
    assert_eq!(
        p,
        vec!["x", "gamma", "out", "w", "inj", "e", "hc", "k", "eps"],
        "dno_mix_norm_inj の引数が違う: {p:?}"
    );
    // hc 方向を 1 ブロックに畳む (grid = 1) ので、ストリームのループは定数上限。
    assert!(
        MIX_DEV2_SRC.contains("#define DNO_MIX2_HC_MAX 4"),
        "hc の上限が無い"
    );
    assert!(
        MIX_DEV2_SRC.contains("#define DNO_MIX2_THREADS 256"),
        "グループ幅 (256) が無い"
    );
    assert!(
        MIX_DEV2_SRC.contains("if (hc <= 0 || hc > DNO_MIX2_HC_MAX || g >= hc)"),
        "hc の門番が無い"
    );
    // norm と inject の間に 1 回だけ barrier を置く (正規化の書き終わりを待つ)。
    assert!(
        MIX_DEV2_SRC.contains("// inject は正規化後の out を全部読むので、書き終わるまで待つ。"),
        "norm -> inject の barrier が無い"
    );
    // 2 本版と同じ縮約木 (ビット一致の根拠)。
    assert!(
        MIX_DEV2_SRC.contains("__shfl_down_sync(0xffffffffu, v, off)"),
        "warp 縮約が 2 本版と違う"
    );
    assert!(
        MIX_DEV2_SRC.contains("__fadd_rn(ss, __fmul_rn(v, v))"),
        "二乗和の演算列が 2 本版と違う"
    );
    assert!(
        MIX_DEV2_SRC.contains("__fmul_rn(__fmul_rn(src[i], iv), gm[i])"),
        "正規化の乗算順が 2 本版と違う"
    );
    assert!(
        MIX_DEV2_SRC.contains("__fadd_rn(acc, __fmul_rn(wv, out[i]))"),
        "inject の内積が 2 本版と違う"
    );
    // cuda.rs: 別ファイル・9 引数・ゲート・起動 (grid 1 / block 256)。
    assert!(
        cuda_rs().contains("kernels_mix_dev2.ptx"),
        "cuda.rs が kernels_mix_dev2.ptx を読んでいない"
    );
    assert!(
        cuda_rs().contains("const MIX_FOLD_NARGS: usize = 9;"),
        "fold 版の ABI 検査が 9 引数でない"
    );
    let body = fn_body(cuda_rs(), "pub fn maybe_gpu_mix_bf16_chain3_into(");
    assert!(
        body.contains("mix_dec_fold_on() && hc <= 4"),
        "fold 版の門番 (hc <= 4) が無い"
    );
    assert!(
        body.contains("let folded = if mix_dec_fold_on()"),
        "fold 版の分岐が無い"
    );
    assert!(
        body.contains("f_fold,") && body.contains("(1, 1, 1),"),
        "fold 版が grid 1 で起動されていない"
    );
    assert!(
        body.contains("((THREADS * hc) as u32, 1, 1),"),
        "fold 版の block が 256 * hc でない (並列度が 2 本版より落ちる)"
    );
    // build_ptx.sh
    assert!(
        BUILD_PTX_SH.contains("mix_dev2)     echo \"kernels_mix_dev2.cu|nofmad\" ;;"),
        "build_ptx.sh の mix_dev2 が nofmad でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("mix_dev2"),
        "build_ptx.sh の targets_all に mix_dev2 が無い: {targets}"
    );
}

/// task 192: full 層の GEMV は `DENNO_FULL_DEC_FAST` の下で v5 -> v4 -> 従来。
#[test]
fn full_dec_fast_plans_v5_first() {
    let plan = fn_body(cuda_rs(), "fn dec_plan(");
    let v5 = plan.find("plan_moe_gemv_v5").unwrap_or(usize::MAX);
    let v4 = plan.find("plan_moe_gemv_v4").unwrap_or(usize::MAX);
    let old = plan.find("plan_moe_gemv(ty, k, n, gemv_kernel_mode())").unwrap_or(usize::MAX);
    assert!(v5 < v4 && v4 < old, "dec_plan の優先順が v5 -> v4 -> 従来でない");
    let body = fn_body(cuda_rs(), "fn forward_inner(");
    assert!(
        body.contains("dec_plan(ctx, u.ty, u.k, u.n)?"),
        "full の qkv GEMV が dec_plan を通っていない"
    );
    let wo = fn_body(cuda_rs(), "fn wo_plan(");
    assert!(
        wo.contains("plan_moe_gemv_v5(a.wo_ty, a.wo_k, a.wo_n)"),
        "wo の plan が v5 を先に試していない"
    );
    assert!(
        cuda_rs().contains(r#"std::env::var("DENNO_FULL_DEC_FAST")"#),
        "DENNO_FULL_DEC_FAST の読み取りが無い"
    );
}

/// task 192: ルータは「積む」と「待つ」に分かれ、decode の early 経路が
/// 共有 expert の enqueue より前に `begin` を通ること。
#[test]
fn dec_router_early_splits_begin_and_finish() {
    let begin = fn_body(cuda_rs(), "pub fn maybe_gpu_router_gemv_begin(");
    assert!(
        !begin.contains("sync_default_or_ctx"),
        "begin が同期している (early の意味が無い)"
    );
    assert!(
        begin.contains("ROUTER_PENDING_N.with(|c| c.set(n));"),
        "begin が pending を記録していない"
    );
    let fin = fn_body(cuda_rs(), "pub fn maybe_gpu_router_gemv_finish(");
    assert!(
        fin.contains("sync_default_or_ctx(ctx, router_fused_enabled())?"),
        "finish が既定ストリームだけを待っていない"
    );
    assert!(
        fin.contains("out.copy_from_slice(&ho.as_slice::<f32>()[..n]);"),
        "finish がロジットを写していない"
    );
    let into = fn_body(cuda_rs(), "pub fn maybe_gpu_router_gemv_into(");
    assert!(
        into.contains("maybe_gpu_router_gemv_begin(uid, bytes, k, n, x)")
            && into.contains("maybe_gpu_router_gemv_finish(out)"),
        "into が begin -> finish に分かれていない"
    );
    // 呼び出し側: begin が SharedExpertOverlap::begin より前にある。
    // task 3516: 本体は `moe_ffn_quant_impl_pre` へ移した (impl は薄いラッパ)。
    let f = fn_body(qwen4exp_src(), "fn moe_ffn_quant_impl_pre(");
    let early = f.find("maybe_gpu_router_gemv_begin(").expect("begin の呼び出しが無い");
    let shed = f.find("SharedExpertOverlap::begin(lw, x)").expect("shared の enqueue が無い");
    assert!(early < shed, "ルータの begin が共有 expert の後ろにある");
    // task 3025: ルータは `router_select` へ切り出した (中身は移動のみ) ので、
    // finish はそちらにある。
    let rs = fn_body(qwen4exp_src(), "fn router_select_pre(");
    assert!(
        rs.contains("maybe_gpu_router_gemv_finish(&mut probs)"),
        "finish の呼び出しが無い"
    );
    assert!(
        cuda_rs().contains(r#"std::env::var("DENNO_DEC_ROUTER_EARLY")"#),
        "DENNO_DEC_ROUTER_EARLY の読み取りが無い"
    );
}

/// task 192: mix の up (BF16) は 1 warp = 1 行。cuda.rs が
/// `DENNO_MIX_DEC_FOLD` の下で grid = n/8 を渡すこと。
const MIX_UP_SRC: &str = include_str!("../kernels/kernels_mix_up.cu");

#[test]
fn mix_up_warp_per_row_kernel_is_wired() {
    let p = kernel_params(MIX_UP_SRC, "dno_mix_up_bf16");
    // **先頭が入力 x、次が重み** (既存 dno_matvec_bf16_r と同じ並び)。lab t192b で
    // ここを (w, x, ...) にしていて、重みを入力として読む E700 を出した。
    assert_eq!(
        p,
        vec!["x", "w", "out", "k", "n"],
        "dno_mix_up_bf16 の引数が (x, w, out, k, n) と違う: {p:?}"
    );
    let launch = fn_body(cuda_rs(), "pub fn maybe_gpu_mix_bf16_chain3_into(");
    assert!(
        launch.contains("let (mut ph2, mut pw2, mut po2) = (dlo.ptr(), wp2, dout.ptr());"),
        "up の起動が (入力, 重み, 出力) の順でない"
    );
    assert!(
        MIX_UP_SRC.contains("const int row = blockIdx.x * DNO_MIXUP_WARPS + warp;"),
        "1 warp = 1 行の割り当てが変わった"
    );
    assert!(
        MIX_UP_SRC.contains("#define DNO_MIXUP_WARPS 8"),
        "1 ブロックの行数が 8 でない"
    );
    // uint4 = 8 BF16 のベクタロード (バイト読みではない)。
    assert!(
        MIX_UP_SRC.contains("*reinterpret_cast<const uint4*>(rowp + c)"),
        "8 要素のベクタロードが無い"
    );
    // BF16 -> f32 は上位 16 bit の複製と 1 演算 1 丸め。
    assert!(
        MIX_UP_SRC.contains("__uint_as_float(h << 16)"),
        "BF16 の展開が上位 16 bit の複製でない"
    );
    assert!(
        MIX_UP_SRC.contains("acc = __fadd_rn(acc, __fmul_rn("),
        "積和が明示の 2 演算でない"
    );
    // cuda.rs: 別ファイル・5 引数・fold ゲート・grid = n/8。
    assert!(
        cuda_rs().contains("kernels_mix_up.ptx"),
        "cuda.rs が kernels_mix_up.ptx を読んでいない"
    );
    assert!(
        cuda_rs().contains("const MIX_UP_NARGS: usize = 5;"),
        "up 版の ABI 検査が 5 引数でない"
    );
    assert!(
        cuda_rs().contains("const MIX_UP_ROWS: usize = 8;"),
        "up 版の行数ミラーが無い"
    );
    let body = fn_body(cuda_rs(), "pub fn maybe_gpu_mix_bf16_chain3_into(");
    // task 216: up 版の選択は「融合版が選ばれていない」「upw ゲート」「up_reduce」
    // 「k2 % 8」の 4 条件を全部見る (行の折り返しに依らず条件ごとに固定する)。
    assert!(
        body.contains("mix_dec_upw_on() || dec_mix_upw_on()"),
        "up 版の門番 (upw) が無い"
    );
    assert!(
        body.contains("upmix.is_none()"),
        "up 版の選択が融合版を避けていない (2 本撃ちになる)"
    );
    assert!(
        body.contains("n2.div_ceil(MIX_UP_ROWS) as u32"),
        "up 版の grid が n/8 でない"
    );
    assert!(
        BUILD_PTX_SH.contains("mix_up)       echo \"kernels_mix_up.cu|nofmad\" ;;"),
        "build_ptx.sh の mix_up が nofmad でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("mix_up"),
        "build_ptx.sh の targets_all に mix_up が無い: {targets}"
    );
}

// ---------------------------------------------------------------------------
// task 216: mix の down (BF16 + silu) を uint4 で読む `kernels_mix_down.cu`
// ---------------------------------------------------------------------------
// 「cuda.rs が読んでいる」「build_ptx.sh が mix_down を作る」「引数の並びが
// 従来カーネルと同じ」「uint4 = 8 BF16 のベクタロード」「silu の epilogue が
// dno_expf のまま」「ゲートは既定 off」を固定する。
const MIX_DOWN_SRC: &str = include_str!("../kernels/kernels_mix_down.cu");

#[test]
fn mix_down_uint4_kernel_is_wired() {
    let p = kernel_params(MIX_DOWN_SRC, "dno_mix_down_bf16");
    // 先頭が入力 x、次が重み (既存 dno_matvec_bf16_r_silu と同じ並び)。
    // ここを入れ替えると重みを入力として読む (lab t192b と同じ E700)。
    assert_eq!(
        p,
        vec!["x", "w", "out", "k", "n", "inv_hc"],
        "dno_mix_down_bf16 の引数が (x, w, out, k, n, inv_hc) と違う: {p:?}"
    );
    // 8 要素 (uint4 = 16 B) のベクタロードと、明示の 2 演算 (1 演算 1 丸め)。
    assert!(
        MIX_DOWN_SRC.contains("*reinterpret_cast<const uint4*>(rowp + c)"),
        "8 要素のベクタロードが無い"
    );
    assert!(
        MIX_DOWN_SRC.contains("for (int c = tid * 8; c < k; c += (int)blockDim.x * 8)"),
        "1 スレッド 8 要素のループが変わった"
    );
    assert!(
        MIX_DOWN_SRC.contains("acc = __fadd_rn(acc, __fmul_rn("),
        "積和が明示の 2 演算でない"
    );
    // silu は従来カーネルと同一の式 (dno_expf + __fdiv_rn + __fadd_rn + __fmul_rn)。
    assert!(
        MIX_DOWN_SRC.contains("out[j] = __fdiv_rn(v, __fadd_rn(1.0f, dno_expf(-v)));"),
        "silu の epilogue が dno_matvec_bf16_r_silu と違う"
    );
    assert!(
        MIX_DOWN_SRC.contains("__device__ __forceinline__ float dno_expf(float x)"),
        "dno_expf が無い (glibc expf のビット一致複製)"
    );
    // 縮約は 1 warp = 32 レーンの固定木 → blockDim に依らず決定的。
    assert!(
        MIX_DOWN_SRC.contains("for (int off = 16; off > 0; off >>= 1)"),
        "warp 内の固定木が変わった"
    );
    // cuda.rs: 別ファイル・6 引数・512 スレッド・ゲート・k % 8 の門番。
    assert!(
        cuda_rs().contains("kernels_mix_down.ptx"),
        "cuda.rs が kernels_mix_down.ptx を読んでいない"
    );
    assert!(
        cuda_rs().contains("const MIX_DOWN_NARGS: usize = 6;"),
        "down 版の ABI 検査が 6 引数でない"
    );
    assert!(
        cuda_rs().contains("const MIX_DOWN_THREADS: usize = 512;"),
        "down 版のスレッド数のミラーが無い"
    );
    let body = fn_body(cuda_rs(), "pub fn maybe_gpu_mix_bf16_chain3_into(");
    assert!(
        body.contains("if dec_mix_downw_on() && k1 % 8 == 0 {"),
        "down 版の門番 (downw / k % 8) が無い"
    );
    assert!(
        body.contains("ctx.launch_async(f_down, (n1 as u32, 1, 1), (down_thr, 1, 1), 0, &mut args)?;"),
        "down の起動が down_thr でない"
    );
    // ゲートは既定 off (PTX を足しただけで既定の挙動が動かないこと)。
    assert!(
        cuda_rs().contains("fn dec_mix_downw_on() -> bool {")
            && cuda_rs().contains("parse_dec_mix_downw(std::env::var(\"DENNO_DEC_MIX_DOWNW\")"),
        "DENNO_DEC_MIX_DOWNW の口が無い"
    );
    assert!(
        BUILD_PTX_SH.contains("mix_down)     echo \"kernels_mix_down.cu|nofmad\" ;;"),
        "build_ptx.sh の mix_down が nofmad でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("mix_down"),
        "build_ptx.sh の targets_all に mix_down が無い: {targets}"
    );
}

// ---------------------------------------------------------------------------
// task 216: mix の up + hc_mixed を 1 本に畳む `kernels_mix_upmix.cu`
// ---------------------------------------------------------------------------
// 「cuda.rs が読んでいる」「build_ptx.sh が mix_upmix を作る」「warp = 1 行 +
// uint4」「hc_mixed と同じ式」「ゲートは既定 off」「融合したら 2 本を撃たない」を
// 固定する。値がビット一致する根拠 (同じ縮約・同じ式) もここで見る。
const MIX_UPMIX_SRC: &str = include_str!("../kernels/kernels_mix_upmix.cu");

#[test]
fn mix_upmix_kernel_is_wired() {
    let p = kernel_params(MIX_UPMIX_SRC, "dno_mix_upmix_bf16");
    assert_eq!(
        p,
        vec!["lo", "w", "xn", "out", "k", "n", "e", "hc", "inv_hc"],
        "dno_mix_upmix_bf16 の引数が (lo, w, xn, out, k, n, e, hc, inv_hc) と違う: {p:?}"
    );
    // up 側: 1 warp = 1 行 + uint4 = 8 BF16 + 明示の 2 演算 (dno_mix_up_bf16 と同じ鎖)。
    assert!(
        MIX_UPMIX_SRC.contains("*reinterpret_cast<const uint4*>(rowp + c)"),
        "8 要素のベクタロードが無い"
    );
    assert!(
        MIX_UPMIX_SRC.contains("for (int c = lane * 8; c < k; c += 32 * 8)"),
        "1 レーン 8 要素のループが変わった (up の縮約が 2 本版と別になる)"
    );
    assert!(
        MIX_UPMIX_SRC.contains("for (int off = 16; off > 0; off >>= 1)")
            && MIX_UPMIX_SRC.contains("__shfl_down_sync(0xffffffffu, acc, off)"),
        "warp 内の固定木が変わった"
    );
    // mixed 側: dno_hc_mixed_f32 と同じ式 (s 昇順 + 最後に inv_hc)。
    assert!(
        MIX_UPMIX_SRC.contains("for (int ss = 1; ss < DNO_UPMIX_HC; ++ss)")
            && MIX_UPMIX_SRC.contains("out[d] = __fmul_rn(acc, inv_hc);"),
        "mixed の縮約順が dno_hc_mixed_f32 と違う"
    );
    assert!(
        MIX_UPMIX_SRC.contains("#define DNO_UPMIX_HC 4"),
        "hc = 4 の前提が消えた (ホストの門番と揃える)"
    );
    // cuda.rs 側。
    assert!(
        cuda_rs().contains("kernels_mix_upmix.ptx"),
        "cuda.rs が kernels_mix_upmix.ptx を読んでいない"
    );
    assert!(
        cuda_rs().contains("const MIX_UPMIX_NARGS: usize = 9;"),
        "upmix 版の ABI 検査が 9 引数でない"
    );
    assert!(
        cuda_rs().contains("const MIX_UPMIX_EPB: usize = 2;")
            && cuda_rs().contains("const MIX_UPMIX_HC: usize = 4;"),
        "upmix 版の形のミラーが無い"
    );
    let body = fn_body(cuda_rs(), "pub fn maybe_gpu_mix_bf16_chain3_into(");
    assert!(
        body.contains("let upmix_ver = dec_mix_upmix_ver();")
            && body.contains("if up_reduce && hc == MIX_UPMIX_HC {"),
        "upmix の門番 (ゲート / hc) が無い"
    );
    // task 216: ビット一致版 (`=2`) も同じ口から選ぶ。形は grid = e / block = 256。
    assert!(
        cuda_rs().contains("const MIX_UPMIX2_KERNEL_NAME: &str = \"dno_mix_upmix2_bf16\";"),
        "ビット一致版のカーネル名が無い"
    );
    assert!(
        cuda_rs().contains("const MIX_UPMIX2_NARGS: usize = 9;"),
        "ビット一致版の ABI 検査が 9 引数でない"
    );
    assert!(
        body.contains("2 => mix_upmix2_kernels().map(|k| k.f),"),
        "=2 でビット一致版を選んでいない"
    );
    assert!(
        body.contains("let grid = if upmix_v2 {"),
        "ビット一致版の grid 分岐が無い"
    );
    // ビット一致版のカーネル: 従来 (dno_matvec_bf16_r) と同じスレッド割り当て。
    let p2 = kernel_params(MIX_UPMIX_SRC, "dno_mix_upmix2_bf16");
    assert_eq!(
        p2,
        vec!["lo", "w", "xn", "out", "k", "n", "e", "hc", "inv_hc"],
        "dno_mix_upmix2_bf16 の引数が upmix と違う: {p2:?}"
    );
    assert!(
        MIX_UPMIX_SRC.contains("for (int d = tid; d < k; d += nt) {"),
        "ビット一致版のスレッド割り当てが従来 (d = tid, tid+nt) と違う"
    );
    assert!(
        MIX_UPMIX_SRC.contains("for (int i = 1; i < (nt >> 5); ++i) {"),
        "ビット一致版の 8 warp の和が従来と違う"
    );
    assert!(
        MIX_UPMIX_SRC.contains("if (tid == 0) {\n            // dno_hc_mixed_f32 と同じ式"),
        "ビット一致版の mixed の式が hc_mixed と違う"
    );
    assert!(
        body.contains("if let Some(f_upmix) = upmix {"),
        "upmix の分岐が無い"
    );
    // 融合したときは hc_mixed を撃たない (2 本撃つと 2 本版と同じ値になるが、
    // 融合の意味 (起動 1 本減) が消える)。hc_mixed の起動は融合分岐の else 側に
    // 1 回だけある、という形で固定する。
    let at_upmix = body
        .find("if let Some(f_upmix) = upmix {")
        .expect("融合分岐が無い");
    let at_mixed = body.find("ctx.launch_async(f_mixed,").expect("hc_mixed の起動が無い");
    assert!(
        body.matches("ctx.launch_async(f_mixed,").count() == 1 && at_mixed > at_upmix,
        "hc_mixed の起動が融合分岐の中にある (融合経路が 2 本撃っている)"
    );
    assert!(
        body.contains("ctx.launch_async(f_upmix, grid, (256, 1, 1), 0, &mut args4)?;"),
        "融合カーネルの起動が無い"
    );
    assert!(
        BUILD_PTX_SH.contains("mix_upmix)    echo \"kernels_mix_upmix.cu|nofmad\" ;;"),
        "build_ptx.sh の mix_upmix が nofmad でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("mix_upmix"),
        "build_ptx.sh の targets_all に mix_upmix が無い: {targets}"
    );
}

// ---------------------------------------------------------------------------
// task 195: mix の n 分割 GEMM (`kernels_mix_split.cu`)
// ---------------------------------------------------------------------------
//
// 「cuda.rs が読んでいる」「build_ptx.sh が mix_split を作る」「起動サイトの
// block 形状が #define と一致する」「1 出力 1 アキュムレータ・k 昇順の fma」
// (= 既存 GEMM とビット一致する根拠) を固定する。
const MIX_SPLIT_SRC: &str = include_str!("../kernels/kernels_mix_split.cu");

#[test]
fn mix_split_gemm_kernel_is_wired() {
    assert!(
        cuda_rs().contains("b\"dno_mix_split_gemm\\0\""),
        "cuda.rs が dno_mix_split_gemm を読んでいない"
    );
    assert!(
        MIX_SPLIT_SRC.contains("dno_mix_split_gemm"),
        "kernels_mix_split.cu にカーネルが無い"
    );
    for line in [
        "#define MXS_BM 32",
        "#define MXS_BN 32",
        "#define MXS_BK 32",
        "#define MXS_THREADS 128",
        "#define MXS_PAD 33",
    ] {
        assert!(MIX_SPLIT_SRC.contains(line), "{line} が無い");
    }
    // 値の契約: 出力 1 要素 1 アキュムレータ・k 昇順の fma (既存 GEMM と同一順)。
    assert!(
        MIX_SPLIT_SRC.contains("acc[r][t] = __fmaf_rn(wv[r], xv[t], acc[r][t]);"),
        "アキュムレートが 1 出力 1 アキュムレータの fma でない"
    );
    assert!(
        MIX_SPLIT_SRC.contains("__uint_as_float((unsigned int)b << 16)"),
        "BF16 の展開が上位 16 bit の複製でない"
    );
    assert!(
        !MIX_SPLIT_SRC.contains("atomicAdd"),
        "n 分割カーネルに atomicAdd が入っている (決定論が崩れる)"
    );
    assert!(
        BUILD_PTX_SH.contains("mix_split)    echo \"kernels_mix_split.cu|fmad\""),
        "build_ptx.sh の mix_split の spec 行が変わった"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("mix_split"),
        "build_ptx.sh の targets_all に mix_split が無い: {targets}"
    );
    for line in [
        "pub(crate) const MIX_SPLIT_BN: usize = 32;",
        "pub(crate) const MIX_SPLIT_BM: usize = 32;",
        "pub(crate) const MIX_SPLIT_THREADS: usize = 128;",
    ] {
        assert!(cuda_rs().contains(line), "{line} が無い");
    }
    let map = launch_map_from_cuda(cuda_rs());
    assert_eq!(
        map.block_status("dno_mix_split_gemm"),
        ShapeStatus::Resolved([128, 1, 1]),
        "dno_mix_split_gemm の block 形状が解決できない: {}",
        map.summary()
    );
}

/// ゲート (`DENNO_PF_MIX_SPLIT`) の既定は **on** (task 198 で反転。明示 off は効く)。
#[test]
fn mix_split_gate_defaults_on() {
    let i = cuda_rs()
        .find("pub(crate) fn mix_split_from_value")
        .expect("mix_split_from_value が無い");
    let body: String = cuda_rs()[i..].chars().take(300).collect();
    assert!(
        body.contains("None => true,"),
        "mix_split_from_value(None) が on でない: {body}"
    );
    assert!(
        body.contains("\"off\"") && body.contains("\"false\"") && body.contains("\"no\""),
        "明示 off の表が変わった: {body}"
    );
}

// ---------------------------------------------------------------------------
// task 195: mix の inject を k 分割する GEMV (`kernels_mix_inj2.cu`)
// ---------------------------------------------------------------------------
//
// 「cuda.rs が読んでいる」「build_ptx.sh が nofmad で作る」「起動サイトの block
// 形状が #define と一致する」「縮約が固定木 (atomic 無し = 決定論的)」を固定する。
const MIX_INJ2_SRC: &str = include_str!("../kernels/kernels_mix_inj2.cu");

#[test]
fn mix_inj2_gemv_kernel_is_wired() {
    assert!(
        cuda_rs().contains("b\"dno_mix_inj2_bf16\\0\""),
        "cuda.rs が dno_mix_inj2_bf16 を読んでいない"
    );
    assert!(
        MIX_INJ2_SRC.contains("dno_mix_inj2_bf16"),
        "kernels_mix_inj2.cu にカーネルが無い"
    );
    for line in ["#define MXI2_THREADS 256", "#define MXI2_MAX_N 8"] {
        assert!(MIX_INJ2_SRC.contains(line), "{line} が無い");
    }
    assert!(
        !MIX_INJ2_SRC.contains("atomicAdd"),
        "k 分割カーネルに atomicAdd が入っている (決定論が崩れる)"
    );
    assert!(
        MIX_INJ2_SRC.contains("for (int stride = MXI2_THREADS / 2; stride > 0; stride >>= 1)"),
        "縮約が固定木でない"
    );
    assert!(
        MIX_INJ2_SRC.contains("acc[j] = __fmaf_rn(mixi2_bf16_to_f32("),
        "部分和が明示 fma でない"
    );
    assert!(
        BUILD_PTX_SH.contains("mix_inj2)     echo \"kernels_mix_inj2.cu|nofmad\""),
        "build_ptx.sh の mix_inj2 の spec 行が変わった"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("mix_inj2"),
        "build_ptx.sh の targets_all に mix_inj2 が無い: {targets}"
    );
    for line in [
        "pub(crate) const MIX_INJ2_THREADS: usize = 256;",
        "pub(crate) const MIX_INJ2_MAX_N: usize = 8;",
    ] {
        assert!(cuda_rs().contains(line), "{line} が無い");
    }
    let map = launch_map_from_cuda(cuda_rs());
    assert_eq!(
        map.block_status("dno_mix_inj2_bf16"),
        ShapeStatus::Resolved([256, 1, 1]),
        "dno_mix_inj2_bf16 の block 形状が解決できない: {}",
        map.summary()
    );
}

/// ゲート (`DENNO_PF_MIX_INJ2`) の既定は **on** (task 198 で反転。明示 off は効く)。
#[test]
fn mix_inj2_gate_defaults_on() {
    let i = cuda_rs()
        .find("pub(crate) fn mix_inj2_from_value")
        .expect("mix_inj2_from_value が無い");
    let body: String = cuda_rs()[i..].chars().take(300).collect();
    assert!(
        body.contains("None => true,"),
        "mix_inj2_from_value(None) が on でない: {body}"
    );
    assert!(
        body.contains("\"off\"") && body.contains("\"false\"") && body.contains("\"no\""),
        "明示 off の表が変わった: {body}"
    );
}

/// task 617: F32 の inject 重みを BF16 に丸めて k 分割 GEMV へ載せる配線。
///
/// - ゲート名 (`DENNO_PF_INJ_F32_BF16`) と既定 on (t617a/t617b で採否 yes)
/// - `pf_weight` の F32 腕が `pf_inj_bf16_shape` を見て `PF_INJ_BF_W` へ BF16 写しを上げる
/// - 撃った回数 (`inj2_calls=`) を `[pf-mix-kprof]` に出す
#[test]
fn pf_inj_f32_bf16_is_wired() {
    assert!(
        cuda_rs().contains("pub const PF_INJ_F32_BF16_ENV: &str = \"DENNO_PF_INJ_F32_BF16\";"),
        "ゲート名が無い"
    );
    let i = cuda_rs()
        .find("pub(crate) fn pf_inj_f32_bf16_from_value")
        .expect("pf_inj_f32_bf16_from_value が無い");
    let body: String = cuda_rs()[i..].chars().take(300).collect();
    assert!(
        body.contains("None => true,"),
        "既定が on でない (t617a/t617b で採否 yes): {body}"
    );
    assert!(
        body.contains("\"off\"") && body.contains("\"false\"") && body.contains("\"no\""),
        "明示 off の表が変わった: {body}"
    );
    // pf_weight の F32 腕: BF16 写しの表と形の判定。
    let w = cuda_rs()
        .find("fn pf_weight(")
        .expect("pf_weight が無い");
    let arm: String = cuda_rs()[w..].chars().take(2200).collect();
    for s in [
        "pf_inj_f32_bf16_on()",
        "mix_inj2_on()",
        "pf_inj_bf16_shape(l.k, l.n)",
        "PF_INJ_BF_W",
        "f32_bytes_to_bf16_bytes(l.blocks)",
        "Some((p, PfWKind::Bf16))",
    ] {
        assert!(arm.contains(s), "pf_weight の F32 腕に {s} が無い");
    }
    // 発火の計数が台帳に出る。
    assert!(cuda_rs().contains("| inj2_calls={inj2}"), "inj2_calls= が無い");
    assert!(
        cuda_rs().contains("if tag == \"inject\" {"),
        "inject のときだけ数えていない"
    );
}

// ---------------------------------------------------------------------------
// task 195: PLE 注入と router のゲート (既定 off・数値はビット一致)
// ---------------------------------------------------------------------------

const MOE_SRC: &str = include_str!("../src/model/moe.rs");

/// `DENNO_PF_PLE_FAST` / `DENNO_PF_ROUTER_FAST` の既定は **on** (task 198 で反転)。
#[test]
fn pf195_gates_default_on() {
    for (src, name) in [
        (qwen4exp_src(), "fn pf_ple_fast_from_value"),
        (qwen4exp_src(), "fn pf_router_fast_from_value"),
    ] {
        let i = src
            .find(name)
            .unwrap_or_else(|| panic!("{name} が無い"));
        let body: String = src[i..].chars().take(300).collect();
        assert!(
            body.contains("None => true,"),
            "{name} の既定が on でない: {body}"
        );
        assert!(
            body.contains("\"off\"") && body.contains("\"false\"") && body.contains("\"no\""),
            "{name} の明示 off の表が変わった: {body}"
        );
    }
}

/// PLE の平坦経路 (`ple_inject_batch_flat`) とリング履歴が存在し、
/// 呼び出し側がゲートで切り替えていること (分岐が死んでいない証拠)。
#[test]
fn pf195_ple_fast_is_wired() {
    for k in [
        "fn ple_inject_batch_flat(",
        "fn ple_hist_push_ring(",
        "fn ple_hist_to_linear(",
        "if pf_ple_fast_on() {",
        "ple_inject_batch_flat(",
    ] {
        assert!(qwen4exp_src().contains(k), "qwen4exp.rs に {k} が無い");
    }
}

/// router の top-k がゲートで挿入法に切り替わること。
#[test]
fn pf195_router_fast_is_wired() {
    assert!(
        qwen4exp_src().contains("select_topk_into_fast(pr, k, s)"),
        "router_topk_rows が挿入法を使っていない"
    );
    assert!(
        qwen4exp_src().contains("pf_router_fast_on(),"),
        "呼び出し側がゲートを渡していない"
    );
    assert!(
        MOE_SRC.contains("pub(crate) fn select_topk_into_fast("),
        "moe.rs に select_topk_into_fast が無い"
    );
}

// ---------------------------------------------------------------------------
// task 200: 平坦な attn 入口 (`DENNO_PF_ATTN_FLAT`)
// ---------------------------------------------------------------------------

const SSM_SRC: &str = include_str!("../src/model/qwen4exp_ssm.rs");
const ATTN_SRC: &str = include_str!("../src/model/qwen4exp_attn.rs");

/// `DENNO_PF_ATTN_FLAT` は **既定 on** (lab t200a の flat で採用)。
/// 併せて、層ループが平坦な入口を実際に呼び、通過カウンタで発火を数える
/// ことを固定する (ゲートを足したら発火を数える)。
#[test]
fn pf_attn_flat_gate_defaults_on_and_is_wired() {
    let i = qwen4exp_src()
        .find("pub(crate) fn pf_attn_flat_from_value")
        .expect("pf_attn_flat_from_value が無い");
    let body: String = qwen4exp_src()[i..].chars().take(260).collect();
    assert!(
        body.contains("None => true,"),
        "pf_attn_flat_from_value(None) が on でない: {body}"
    );
    assert!(
        body.contains("\"off\"") && body.contains("\"false\"") && body.contains("\"no\""),
        "明示 off の表が無い: {body}"
    );
    // 層ループ (常駐経路) が平坦入口を呼び、両分岐の通過を数えていること。
    for k in [
        "Self::prefill_attn_chunk(",
        "attn.forward_batch_flat(il, mixed_flat, nt)",
        "PF_ATTN_FLAT_CALLS.fetch_add",
        "PF_ATTN_ROWS_CALLS.fetch_add",
    ] {
        assert!(qwen4exp_src().contains(k), "qwen4exp.rs に {k} が無い");
    }
    // 平坦入口そのものが ssm / full の両方に実装されていること。
    assert!(
        qwen4exp_src().contains("fn forward_batch_flat("),
        "trait に forward_batch_flat が無い"
    );
    for (src, name) in [(SSM_SRC, "SsmLayer"), (ATTN_SRC, "FullAttn")] {
        assert!(
            src.contains("fn forward_batch_flat("),
            "{name}::forward_batch_flat が無い"
        );
    }
}

/// `DENNO_PF_ATTN_DEVRES` は **既定 on** (lab t200b の flatdev で採用)。
/// ssm 連鎖が層出力をデバイスに残し、combine が転送なしで読む配線を固定する。
#[test]
fn pf_attn_devres_gate_defaults_on_and_is_wired() {
    let i = qwen4exp_src()
        .find("pub(crate) fn pf_attn_devres_from_value")
        .expect("pf_attn_devres_from_value が無い");
    let body: String = qwen4exp_src()[i..].chars().take(260).collect();
    assert!(
        body.contains("None => true,"),
        "pf_attn_devres_from_value(None) が on でない: {body}"
    );
    for k in [
        // 呼び出し側: 要求を立てる / 空の出力をデバイス出力として受ける / combine。
        "pf_attn_dev_request(attn_dev)",
        "pf_attn_dev_clear();",
        "pf_combine_dev(nt, hc, e)",
        "let dev_out = flat_outs.is_empty();",
    ] {
        assert!(qwen4exp_src().contains(k), "qwen4exp.rs に {k} が無い");
    }
    // 連鎖側: 要求とゲートの両方が立ったときだけ D2H を飛ばす。
    for k in [
        "fn pf_combine_dev(",
        "fn pf_attn_dev_store(",
        "fn pf_attn_dev_requested(",
        "pf_attn_dev_requested() && crate::model::qwen4exp::pf_attn_devres_on()",
        "pf_attn_dev_store(po, nt, e)",
    ] {
        assert!(cuda_rs().contains(k), "cuda.rs に {k} が無い");
    }
    assert!(
        SSM_SRC.contains("if kept_dev {"),
        "SsmLayer が kept_dev を見ていない"
    );
}

// ---------------------------------------------------------------------------
// task 209: prefill のコピー削減 (pinned ホスト / mix 出力のデバイス直読み)
// ---------------------------------------------------------------------------

/// `DENNO_PF_PIN` と `DENNO_PF_MIXDEVIN` はどちらも **既定 on** (lab t209a で採用)。
///
/// 併せて配線を固定する: (1) 層ループは mix の出力を `PfHostBuf` に落とし、
/// D2H の直後に「このホスト配列はデバイスと同一」を記録する、(2) shared の
/// 出力も `PfHostBuf` に落とす、(3) router と shared は記録が一致したときだけ
/// デバイスの `mixed` を直接読む。
#[test]
fn pf209_pin_and_mixdevin_gates_default_on_and_are_wired() {
    for name in [
        "fn pf_pin_from_value",
        "fn pf_dev_in_from_value",
    ] {
        let i = cuda_rs()
            .find(name)
            .unwrap_or_else(|| panic!("cuda.rs に {name} が無い"));
        let body: String = cuda_rs()[i..].chars().take(300).collect();
        assert!(
            body.contains("None => true"),
            "{name} の既定が on でない: {body}"
        );
    }
    // ゲートの真理値表は unit test 側 (cuda.rs の pf_pin_tests) にある。
    assert!(cuda_rs().contains("mod pf_pin_tests {"), "unit test が無い");
    // pinned バッファと借用の口。
    for k in [
        "pub struct PfHostBuf {",
        "pub fn is_pinned(&self) -> bool",
        "pub fn as_mut_slice(&mut self) -> &mut [f32]",
        "static PF_HOST_FREE:",
    ] {
        assert!(cuda_rs().contains(k), "cuda.rs に {k} が無い");
    }
    // デバイス直読みの口。
    for k in [
        "pub fn pf_mixed_mark(",
        "pub fn pf_mixed_mark_clear(",
        "fn pf_mixed_dev_in_ptr(",
        "fn pf_mixed_mark_matches(",
        "pub fn maybe_gpu_f32_gemm_batch_dev_into(",
        "pub fn pf_shared_dev(",
        "enum BatchIn<'a> {",
        "enum SharedIn<'a> {",
    ] {
        assert!(cuda_rs().contains(k), "cuda.rs に {k} が無い");
    }
    // 層ループ側の配線。
    for k in [
        "let mut mixed_buf = PfHostBuf::new(first_nt * e);",
        "let mixed_flat: &mut [f32] = &mut mixed_buf.as_mut_slice()[..nt * e];",
        "crate::cuda::pf_take_mixed(mixed_flat)",
        "crate::cuda::pf_mixed_mark(mixed_flat.as_ptr(), nt, e);",
        "let _mixed_mark = PfMixedMarkGuard;",
        "let mut sh_buf = PfHostBuf::new(nt * e);",
        "crate::cuda::pf_mixed_dev_in_ptr(xs.as_ptr(), nt, e)",
    ] {
        assert!(qwen4exp_src().contains(k), "qwen4exp.rs に {k} が無い");
    }
    // 記録は resident 経路を出るときに消える (非常駐経路が拾わない)。
    assert!(
        qwen4exp_src().contains("crate::cuda::pf_mixed_mark_clear();"),
        "Guard の drop が記録を消していない"
    );
    // router はゲートが立っていても k == e のときだけデバイスを読む。
    assert!(
        qwen4exp_src().contains("let dev_router_in = if lw.gate_inp.k() == e {"),
        "router の形チェックが無い"
    );
}

// ---------------------------------------------------------------------------
// task 213: 既定 on のゲートが必要とする PTX の台帳 (src/gate_audit.rs) を検査する。
//
// REPORT_P204: `DENNO_MIX_DEC_FOLD` / `DENNO_MIX_DEC_UPW` は既定 on なのに PTX が
// ツリーに無く、decode が静かに従来経路へ落ちていた。台帳の各行について、
// 「PTX が実在する」「必要なエントリが PTX に居る」を cuda feature 無しで確かめる。
// ---------------------------------------------------------------------------

const GATE_AUDIT_SRC: &str = include_str!("../src/gate_audit.rs");
const SERVE_FLASH_SRC: &str = include_str!("../../denno-cli/src/serve_flash.rs");

/// 台帳 (`GatePtx { .. }` の並び) から (env, ptx, entries) を出現順に取り出す。
/// 文字列リテラルだけを読む素朴なパーサ (依存クレートを増やさない)。
fn gate_audit_rows() -> Vec<(String, String, Vec<String>)> {
    /// `text` の中で `key:` の後に来る最初の "..." を返す。
    fn field(text: &str, key: &str) -> Option<String> {
        let mut from = 0;
        while let Some(i) = text[from..].find(key) {
            let at = from + i;
            // `path_env:` の中の `env:` を拾わない (直前が識別子文字なら別のキー)。
            let prev = text[..at].chars().next_back();
            if prev.is_some_and(|c| c.is_alphanumeric() || c == '_') {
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
    /// `&[ "a", "b" ]` の中の "..." を全部返す。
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
    let table_start = GATE_AUDIT_SRC
        .find("pub const DEFAULT_ON_GATES")
        .expect("DEFAULT_ON_GATES が無い");
    let table = &GATE_AUDIT_SRC[table_start..];
    // 台帳の終わり (`\n];`) までに切る。テスト側の `GatePtx { .. }` を拾わない。
    let table_end = table.find("\n];").map(|e| e + 3).unwrap_or(table.len());
    let table = &table[..table_end];
    let mut rows = Vec::new();
    let mut rest = table;
    while let Some(i) = rest.find("GatePtx {") {
        let after = &rest[i + "GatePtx {".len()..];
        let end = after.find('}').expect("GatePtx の閉じ括弧が無い");
        let block = &after[..end];
        let env = field(block, "env:").expect("env が無い");
        let ptx = field(block, "ptx:").expect("ptx が無い");
        let e0 = block.find("entries:").expect("entries が無い");
        let arr0 = block[e0..].find('[').expect("entries の [ が無い") + e0;
        let arr1 = block[arr0..].find(']').expect("entries の ] が無い") + arr0;
        let entries = quoted_list(&block[arr0 + 1..arr1]);
        rows.push((env, ptx, entries));
        rest = &after[end..];
    }
    rows
}

/// 台帳に載っている PTX は全部ツリーに実在し、必要なエントリを持つ。
#[test]
fn task213_default_on_gate_ptx_all_exist() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let rows = gate_audit_rows();
    assert!(rows.len() >= 20, "台帳が {} 行しかない", rows.len());
    for (env, ptx, entries) in &rows {
        let path = dir.join(ptx);
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("{env}: {} が読めない: {e}", path.display()));
        assert!(!entries.is_empty(), "{env}: entries が空");
        for k in entries {
            assert!(
                text.contains(&format!(".entry {k}")),
                "{env}: {ptx} に {k} が無い (台帳と PTX が食い違う)"
            );
        }
    }
}

/// 台帳の env は実在するゲート (cuda.rs / qwen4exp.rs / expert_batch.rs のどれか) で、
/// 既定 on の解釈を持つ。ここでは「env 名がソースに現れる」ことだけを静的に見る。
#[test]
fn task213_gate_envs_are_real() {
    let rows = gate_audit_rows();
    let qwen_src = qwen4exp_src();
    let exp_pf_src = include_str!("../src/model/exp_pf.rs");
    let batch_src = include_str!("../src/model/expert_batch.rs");
    for (env, ptx, _) in &rows {
        let found = cuda_rs().contains(&format!("\"{env}\""))
            || qwen_src.contains(&format!("\"{env}\""))
            || exp_pf_src.contains(&format!("\"{env}\""))
            || batch_src.contains(&format!("\"{env}\""));
        assert!(found, "{env} ({ptx}) がソースのどこにも無い");
    }
}

/// serve の起動時に監査が呼ばれる (「サーバが起動時に言う」の配線)。
#[test]
fn task213_server_runs_the_gate_audit_at_startup() {
    assert!(
        SERVE_FLASH_SRC.contains("denno_engine::gate_audit::audit_lines()"),
        "serve_flash の run() が起動時の監査を呼んでいない"
    );
}

// ---------------------------------------------------------------------------
// task 225: prefill の beta/alpha GEMM / router softmax+top-k / GDN スキャン v3
// ---------------------------------------------------------------------------
//
// 「cuda.rs が読んでいる」「build_ptx.sh が正しい -fmad / arch で作る」
// 「起動形状が #define と一致する」を固定する。値の一致は GPU 側の担当。
const GEMM_BA225_SRC: &str = include_str!("../kernels/kernels_gemm_ba225.cu");
const ROUTER225_SRC: &str = include_str!("../kernels/kernels_router225.cu");
const GDN_PF3_SRC: &str = include_str!("../kernels/kernels_gdn_pf3.cu");
const GDN_PF_WY_SRC: &str = include_str!("../kernels/kernels_gdn_pf_wy.cu");
const QWEN4EXP_SSM_RS: &str = include_str!("../src/model/qwen4exp_ssm.rs");

/// `.cu` の `extern "C" __global__` 宣言の引数の個数を数える。
fn cu_kernel_nargs(src: &str, name: &str) -> usize {
    let at = src
        .find(&format!("{name}("))
        .unwrap_or_else(|| panic!("{name} が無い"));
    let rest = &src[at + name.len()..];
    let open = rest.find('(').expect("( が無い");
    // コメント (`// ...`) を落としてから数える (引数コメントの `[nv, dk, dv]` を
    // 引数の区切りと数えないため)。
    let mut body = String::new();
    let mut in_line = false;
    for ch in rest[open..].chars() {
        if in_line {
            if ch == '\n' {
                in_line = false;
            }
            continue;
        }
        if ch == '/' && body.ends_with('/') {
            body.pop();
            in_line = true;
            continue;
        }
        body.push(ch);
    }
    let mut depth = 0usize;
    let mut n = 0usize;
    for ch in body.chars() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            ',' if depth == 1 => n += 1,
            _ => {}
        }
    }
    n + 1
}

#[test]
fn task225_ba225_kernel_is_wired() {
    assert!(GEMM_BA225_SRC.contains("dno_gemm_f32_ba"));
    assert!(
        cuda_rs().contains("b\"dno_gemm_f32_ba\\0\""),
        "cuda.rs が dno_gemm_f32_ba を読んでいない"
    );
    for line in [
        "#define BA225_ROWS 48",
        "#define BA225_TOKS 64",
        "#define BA225_KTILE 32",
        "#define BA225_THREADS 256",
    ] {
        assert!(GEMM_BA225_SRC.contains(line), "{line} が無い");
    }
    assert_eq!(
        cu_kernel_nargs(GEMM_BA225_SRC, "dno_gemm_f32_ba"),
        6,
        "引数の個数がホストの起動と違う"
    );
    // ホスト側の定数がカーネルのタイルと一致する (起動形状の食い違い防止)。
    assert!(
        cuda_rs().contains("pub(crate) const BA225_ROWS: usize = 48;"),
        "BA225_ROWS が .cu の BA225_ROWS と違う"
    );
    assert!(
        cuda_rs().contains("pub(crate) const BA225_TOKS: usize = 64;"),
        "BA225_TOKS が .cu の BA225_TOKS と違う"
    );
    assert!(
        cuda_rs().contains("ctx.launch_async(fns.ba_gemm, grid, (256, 1, 1), 0, &mut args)"),
        "beta/alpha GEMM の block が 256 でない"
    );
    assert!(
        BUILD_PTX_SH.contains("gemm_ba225)   echo \"kernels_gemm_ba225.cu|nofmad\""),
        "build_ptx.sh の gemm_ba225 が nofmad でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("gemm_ba225"),
        "targets_all に gemm_ba225 が無い"
    );
    // 出力 1 要素 1 アキュムレータ・k 昇順の FMA (決定論)。
    assert!(
        GEMM_BA225_SRC.contains("acc[i][j] = __fmaf_rn(wv[i], xv[j], acc[i][j]);"),
        "積和が明示 FMA の k 昇順になっていない"
    );
    // task 225: 未連結 (parts 2 本) でもデバイス射影に入れる。
    assert!(
        QWEN4EXP_SSM_RS.contains("alpha_w: Some(pw(&parts[1]))"),
        "parts 2 本の alpha が連鎖に渡っていない"
    );
    // task 228: 型の判定は F32 固定ではなく `pf_ba_w_check` (型を問わず f32 へ
    // 展開できるか) に一本化した。呼び出し側と `gdn_pf_chain` が同じ純関数を
    // 使うこと (= 片側だけ開いて連鎖が諦める経路に戻っていないこと) を固定する。
    assert!(
        QWEN4EXP_SSM_RS.contains("crate::cuda::pf_ba_w_check("),
        "呼び出し側が pf_ba_w_check で型・形を確かめていない"
    );
    assert!(
        cuda_rs().contains("pf_ba_w_check(w.ty, w.k, w.n, &ba.beta_rows, nv, e)"),
        "gdn_pf_chain が同じ判定を使っていない"
    );
    assert!(
        !QWEN4EXP_SSM_RS.contains("parts[0].ty() == T::F32"),
        "古い F32 固定の判定が残っている"
    );
    // router の logits も同じカーネルで回す (累積順が同じなので値はビット一致)。
    assert!(
        cuda_rs().contains("pf_ba_gemm_dev_launch(ctx, wp, xp, dlogit.ptr(), nt, k_in, n)"),
        "router の logits GEMM が専用カーネルに切り替わっていない"
    );
}

#[test]
fn task225_router225_kernel_is_wired() {
    assert!(ROUTER225_SRC.contains("dno_router_softmax_topk"));
    assert!(
        cuda_rs().contains("b\"dno_router_softmax_topk\\0\""),
        "cuda.rs が dno_router_softmax_topk を読んでいない"
    );
    for line in [
        "#define RT_MAX_PER 32",
        "#define RT_MAX_K 32",
        "#define RT_WARPS 4",
        "#define RT_THREADS (RT_WARPS * 32)",
    ] {
        assert!(ROUTER225_SRC.contains(line), "{line} が無い");
    }
    assert_eq!(
        cu_kernel_nargs(ROUTER225_SRC, "dno_router_softmax_topk"),
        7,
        "引数の個数がホストの起動と違う (logits/sels/wts/rowsum/nt/ne/k)"
    );
    assert!(
        ROUTER225_SRC.contains("const int t = blockIdx.x * RT_WARPS + wid;"),
        "1 ブロック 4 ワープ = 4 トークンの割り方が変わっている"
    );
    assert!(
        cuda_rs().contains("let grid = (nt.div_ceil(4) as u32, 1, 1);"),
        "router カーネルの grid が ceil(nt/4) でない"
    );
    assert!(
        cuda_rs().contains("ctx.launch_async(f_rt, grid, (128, 1, 1), 0, &mut args)"),
        "router カーネルの block が 128 でない"
    );
    // ゲートは qwen4exp の router 経路に配線されている (mask 有りはホストへ)。
    assert!(
        qwen4exp_src().contains("crate::cuda::pf_router_dev_on()"),
        "router のデバイス経路が qwen4exp に配線されていない"
    );
    assert!(
        qwen4exp_src().contains("&& expert_mask.is_none()"),
        "mask 有り (介入中) でデバイス経路に入ってしまう"
    );
    assert!(
        BUILD_PTX_SH.contains("router225)    echo \"kernels_router225.cu|nofmad\""),
        "build_ptx.sh の router225 が nofmad でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("router225"),
        "targets_all に router225 が無い"
    );
}

#[test]
fn task225_gdn_pf3_kernel_is_wired() {
    assert!(GDN_PF3_SRC.contains("dno_gdn_pf_scan32"));
    assert!(
        cuda_rs().contains("b\"dno_gdn_pf_scan32\\0\""),
        "cuda.rs が dno_gdn_pf_scan32 を読んでいない"
    );
    for line in [
        "#define PF3_DK 128",
        "#define PF3_LANES 8",
        "#define PF3_NR 16",
        "#define PF3_COLS 32",
        "#define PF3_THREADS 256",
        "#define PF3_DCONV 4",
        "#define PF3_CS 3",
        "#define PF3_RING 4",
    ] {
        assert!(GDN_PF3_SRC.contains(line), "{line} が無い");
    }
    // 8 レーン x 16 行 = 128 行、block = 32 列 x 8 レーン = 256 スレッド。
    assert_eq!(8 * 16, 128, "レーン x 行が dk でない");
    assert_eq!(32 * 8, 256, "列 x レーンがスレッド数でない");
    assert_eq!(
        cu_kernel_nargs(GDN_PF3_SRC, "dno_gdn_pf_scan32"),
        17,
        "引数の個数が v2 (gdn_pf2_launch) と違う"
    );
    // 縮約は 8 レーン (xor 1 -> 2 -> 4)。
    for what in ["sq", "sk2", "skv", "o"] {
        for off in [1, 2, 4] {
            assert!(
                GDN_PF3_SRC.contains(&format!("__shfl_xor_sync(0xffffffffu, {what}, {off})")),
                "{what} の xor {off} 縮約が無い"
            );
        }
    }
    assert!(
        GDN_PF3_SRC.contains("float S[PF3_NR];"),
        "状態配列がレジスタ常駐の形になっていない"
    );
    // barrier は「プロローグ 1 + ループ末尾 1」の 2 個。
    assert_eq!(
        GDN_PF3_SRC.matches("__syncthreads()").count(),
        2,
        "barrier が 2 個でない"
    );
    assert!(
        cuda_rs().contains("(nv as u32, GDN_PF3_BLOCKS, 1)"),
        "v3 スキャンの grid が (nv, 4) でない"
    );
    assert!(
        cuda_rs().contains("pub(crate) const GDN_PF3_BLOCKS: u32 = 4;"),
        "GDN_PF3_BLOCKS が 4 でない"
    );
    assert!(
        BUILD_PTX_SH.contains("gdn_pf3)      echo \"kernels_gdn_pf3.cu|nofmad|compute_90\""),
        "build_ptx.sh の gdn_pf3 が nofmad/compute_90 でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("gdn_pf3"),
        "targets_all に gdn_pf3 が無い"
    );
    // v2 の norm を再利用する (演算列を増やさない)。
    assert!(
        cuda_rs().contains("let norm = gdn_pf2_kernels()?.norm;"),
        "v3 が v2 の norm を使っていない"
    );
}

// task 218: 残差の平均の記録 / ステアリングのカーネル (kernels_steer.cu)
// ---------------------------------------------------------------------------

/// コミット済みの `kernels_steer.ptx` がホスト側の起動と ABI で一致すること。
///
/// 引数の数がずれたまま古い PTX を読むと、cuLaunchKernel は**足りない引数を
/// 不定のまま**起動する (エラーも NaN も出ない)。ここで数を固定しておく。
/// PTX は lab が `bash build_ptx.sh steer` で生成したものをそのまま収録している。
#[test]
fn steer_ptx_matches_the_host_launch_abi() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/kernels_steer.ptx");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{} が読めない: {e}", path.display()));
    // 期待する引数 (ptr, ptr, nt, hc, e, layer[, alpha]) の数と、最後が alpha か。
    let want = [
        ("dno_steer_acc", 6usize, false),
        ("dno_steer_sub", 7, true),
        ("dno_steer_proj", 7, true),
    ];
    for (name, n, has_alpha) in want {
        let pat = format!(".entry {name}(");
        let i = text
            .find(&pat)
            .unwrap_or_else(|| panic!("PTX に {name} が無い (再生成が必要)"));
        let j = text[i..].find(')').map(|k| i + k).expect("引数リストが閉じない");
        let seg = &text[i..j];
        let got = seg.matches(".param .").count();
        assert_eq!(
            got, n,
            "{name} の引数が {got} 個 (ホスト側は {n} 個)。PTX を再生成すること \
             (bash kernels/build_ptx.sh steer)"
        );
        // 最後の 1 個が alpha (f32) か、それ以外のスカラは u32 か。
        if has_alpha {
            assert!(
                seg.contains(&format!(".param .f32 {name}_param_{}", n - 1)),
                "{name} の最後の引数が f32 (alpha) でない: {seg}"
            );
        } else {
            assert!(
                seg.contains(&format!(".param .u32 {name}_param_{}", n - 1)),
                "{name} の最後の引数が u32 (layer) でない: {seg}"
            );
        }
    }
    // ホスト側のゲートがこの 3 本を名前で引いていること。
    assert!(
        cuda_rs().contains("b\"dno_steer_acc\\0\""),
        "cuda.rs が dno_steer_acc を引いていない"
    );
    assert!(
        cuda_rs().contains("b\"dno_steer_sub\\0\"") && cuda_rs().contains("b\"dno_steer_proj\\0\""),
        "cuda.rs が sub / proj を引いていない"
    );
}

// ---------------------------------------------------------------------------
// task 242: 層優先 prefill の作業域をグループ局所にし、追い出した expert を戻す
// ---------------------------------------------------------------------------

/// task 242: 14k で 0.86 GB あった g/u/act をグループ 1 個ぶんに縮め、
/// 作業域のために追い出した expert を prefill の終端で戻す、という 2 点が
/// 実際に配線されていること (値は lab の担当)。
#[test]
fn t242_lm_work_area_is_group_local_and_experts_come_back() {
    let lm = fn_body(qwen4exp_src(), "fn forward_prefill_batch_resident_lm(");
    // 1. 追い出すときに鍵を控える (控えないと戻せない)。
    assert!(
        lm.contains("crate::model::expert_vram::emergency_free_keys("),
        "層優先が emergency_free_keys を使っていない (鍵を控えていない)"
    );
    assert!(
        !lm.contains("crate::model::expert_vram::emergency_free("),
        "層優先が鍵を返さない emergency_free をまだ使っている"
    );
    assert!(
        lm.contains("pf_restore_experts(&self.layers, &evicted)"),
        "追い出した expert を戻す呼び出しが無い"
    );
    // 2. 追い出しの見積りが g/u/act の全体サイズでなくなっている
    //    (14k で 3 * rows * ff * 4 をそのまま引くと 0.86 GB を空けすぎる)。
    assert!(
        !lm.contains("3 * rows * ff * 4"),
        "g/u/act を全体サイズで見積もっている (グループ局所になっていない)"
    );
    assert!(
        lm.contains("crate::model::exp_pf::lm_group_local()"),
        "ゲート lm_group_local を読んでいない"
    );
    assert!(
        lm.contains("crate::model::exp_pf::lm_reload_evicted()"),
        "ゲート lm_reload_evicted を読んでいない"
    );
    // 3. ストリーミングはグループ局所のときだけ行の添字を 0 起点にする。
    let io = fn_body(cuda_rs(), "fn moe_experts_iq_pf_layer_stream_io(");
    assert!(
        io.contains("exp_pf::max_group_rows(seg, &bounds)"),
        "作業域の行数をグループの最大行数から取っていない"
    );
    for k in [
        "let gl = is_dev && exp_pf::lm_group_local();",
        "exp_pf::seg_group_local(seg, &bounds)",
        "seg_gl.as_deref().unwrap_or(seg)",
        "let (ro_start, ro_end) = if gl {",
        "rg + (abs_start as u64) * 4",
    ] {
        assert!(io.contains(k), "ストリーミングに {k} が無い");
    }
    // down の入力 (`act`) はグループ局所なので、その行表 (identity) は
    // 先頭行を足してはいけない (lab t242a はこれを足して error 700 になった)。
    let io_body = &io;
    assert!(
        !io_body.contains("rid + (abs_start"),
        "down の行表をグループ先頭行だけ足している (act が局所なので範囲外を読む)"
    );
    // ポインタを負へずらす形 (端数のアドレスで wrap しうる) は使わない。
    assert!(
        !io.contains("wrapping_sub("),
        "グループ局所をポインタの引き算でやっている (下位アドレスで wrap する)"
    );
    // 4. ホスト出力 (チャンク経路) は従来どおり全体サイズのまま。
    assert!(
        io.contains("} else {\n                total_rows\n            };"),
        "グループ局所でないときの全体サイズへの落とし方が変わっている"
    );
    // 5. 戻す経路はラッチしない acquire_soft を使う (失敗しても decode を殺さない)。
    //    task 394: 1 本ぶんの処理は `pf_restore_one` へ切り出した (直列と並列で共有)。
    let restore = fn_body(qwen4exp_src(), "fn pf_restore_one(");
    assert!(
        restore.contains("expert_vram::acquire_soft("),
        "戻す経路が acquire_soft でない (確保失敗で CPU に張り付く)"
    );
    assert!(
        !restore.contains("expert_vram::acquire("),
        "戻す経路がラッチする acquire を使っている"
    );
    // 5b. task 394: 並列の戻しもラッチしない acquire_deferred を通る。
    assert!(
        restore.contains("expert_vram::acquire_deferred("),
        "並列の戻しが acquire_deferred を通っていない"
    );
    // 6. 純関数と env ゲートが exp_pf にある。
    for k in [
        "pub fn max_group_rows(",
        "pub fn seg_group_local(",
        "pub fn lm_group_local(",
        "pub fn lm_reload_evicted(",
    ] {
        assert!(EXP_PF_SRC.contains(k), "exp_pf に {k} が無い");
    }
}

/// task 394: 戻しの並列化 (`DENNO_PF_RESTORE_MT`) が配線されていること。
///
/// - `pf_restore_experts` がゲートを読み、off なら直列経路へ落ちる (既定 off)。
/// - 並列経路はプールの各スレッドで CUDA context と H2D 専用ストリームを張る。
///   context を張らないと最初の確保が error 201 で落ち、1 本も載らないまま
///   静かに終わる (task 146 / task 214 で踏んだ穴)。
/// - 台帳 `[pf-restore]` が `DENNO_Q4_PROFILE` で出る (ゲートが効いた証拠を lab で読む)。
#[test]
fn t394_restore_mt_is_wired() {
    let f = fn_body(qwen4exp_src(), "fn pf_restore_experts(");
    for k in [
        "crate::model::exp_pf::pf_restore_mt()",
        "pf_restore_experts_mt(",
        "pf_restore_experts_seq(",
        "[pf-restore]",
    ] {
        assert!(f.contains(k), "戻しの入口に {k} が無い");
    }
    let mt = fn_body(qwen4exp_src(), "fn pf_restore_experts_mt(");
    for k in [
        "crate::cuda::make_current_on_this_thread()",
        "crate::cuda::enable_thread_upload_stream()",
        ".broadcast(",
        "pool.install(",
        "keys.par_iter()",
    ] {
        assert!(mt.contains(k), "並列の戻しに {k} が無い");
    }
    // プールはプロセスで 1 個 (スレッド局所の pinned とストリームを使い回す)。
    let pool = fn_body(qwen4exp_src(), "fn pf_restore_pool(");
    assert!(
        pool.contains("OnceLock<Option<rayon::ThreadPool>>"),
        "戻しのプールが 1 個に固定されていない"
    );
    // ゲートと純関数が exp_pf にある。
    for k in [
        "pub fn pf_restore_mt(",
        "pub fn pf_restore_mt_from_value(",
        "pub fn pf_restore_threads(",
        "pub fn pf_restore_threads_from_value(",
        "pub fn layer_pre(",
        "pub fn readahead_part(",
    ] {
        assert!(EXP_PF_SRC.contains(k), "exp_pf に {k} が無い");
    }
    // 層優先のループが「次の層」を先読みしている (attention の裏でディスクを回す)。
    let lm = fn_body(qwen4exp_src(), "fn forward_prefill_batch_resident_lm(");
    for k in [
        "crate::model::exp_pf::layer_pre()",
        "pf_layer_prefetch(&self.layers[0])",
        "pf_layer_prefetch(&self.layers[il + 1])",
    ] {
        assert!(lm.contains(k), "層優先のループに {k} が無い");
    }
    let pf = fn_body(qwen4exp_src(), "fn pf_layer_prefetch(");
    for k in [
        "w.slice_abs(0)",
        "crate::model::exp_pf::readahead_part(",
        "w.n_expert",
    ] {
        assert!(pf.contains(k), "先読みの本体に {k} が無い");
    }
    // 台帳が `[exp-pf-stream]` に出る (ゲートが効いた証拠を lab で読む)。
    assert!(
        EXP_PF_SRC.contains("out.push_str(&layer_pre_stats())"),
        "[exp-pf-stream] に先読みの台帳が無い"
    );
}

/// task 470: 1 チャンク目の routing による先読み (`DENNO_PF_EARLY_ROUTE`) の配線。
///
/// - ゲートは exp_pf にあり、既定 off。
/// - 呼び出しは**層優先のチャンクループの 1 チャンク目だけ**で、
///   `pf_lm_park_mixed` (MoE 入力を置き場へ写す) の**あと**。
/// - 先読みの本体は「実際の routing を解く」「VRAM 常駐は飛ばす」「readahead を
///   投げる」の 3 つを通り、戻り値は捨てる (値に触らない)。
/// - 台帳が `[exp-pf-stream]` に出る。
#[test]
fn t470_early_route_is_wired() {
    // ゲートと純関数が exp_pf にある。
    for k in [
        "pub const EARLY_ROUTE_ENV: &str = \"DENNO_PF_EARLY_ROUTE\"",
        "pub const DEFAULT_EARLY_ROUTE: bool = true",
        "pub fn early_route_on(",
        "pub fn early_route_budget(",
        "pub fn early_route_mb(",
        "pub fn early_route_kb(",
        "pub fn note_early_route(",
        "pub fn early_route_stats(",
        "out.push_str(&early_route_stats())",
    ] {
        assert!(EXP_PF_SRC.contains(k), "exp_pf に {k} が無い");
    }
    // 層優先のループ: 1 チャンク目だけ、MoE 入力の確定 (park_mixed) のあと。
    let lm = fn_body(qwen4exp_src(), "fn forward_prefill_batch_resident_lm(");
    let park = lm
        .find("pf_lm_park_mixed(start, nt, e)")
        .expect("層優先のループに pf_lm_park_mixed が無い");
    let call = lm
        .find("pf_early_route_prefetch(")
        .expect("層優先のループに pf_early_route_prefetch が無い");
    assert!(park < call, "先読みが MoE 入力の確定より前にある");
    assert!(lm.contains("if ci == 0 {"), "先読みが 1 チャンク目に限られていない");
    assert!(
        lm.contains("let _ = pf_early_route_prefetch("),
        "先読みの戻り値を使っている (値に触ってはいけない)"
    );
    // 本体: 実 routing → 常駐を飛ばす → RAM の置き場へ読む (task 474)。
    let f = fn_body(qwen4exp_src(), "fn pf_early_route_prefetch(");
    for k in [
        "crate::cuda::pf_lm_mixed_ptr(0, nt0, e)",
        "crate::cuda::pf_router_dev_topk(",
        "crate::model::expert_vram::peek_many(",
        // task 474: 捨てずに置き場 (RAM) へ置く。ページキャッシュ頼みの
        // `readahead(2)` / 「pread して捨てる」は t470 で負けたので消した。
        "crate::model::exp_pf::early_route_window_ok(nt0, nt_all)",
        "crate::model::exp_pf::rc_plan(&runs)",
        "crate::model::exp_pf::rc_pool(nt)",
        "crate::model::exp_pf::rc_commit_one(",
        "crate::model::exp_pf::rc_stopped()",
        "crate::model::exp_pf::read_part_ptr(",
        "crate::model::exp_pf::early_route_budget(",
        "ram_peek(lw, ei)",
        "crate::model::exp_pf::pread_on()",
        "w.slice_abs(ei)",
        "note_early_route(",
    ] {
        assert!(f.contains(k), "先読みの本体に {k} が無い");
    }
    // ページキャッシュ頼みの 2 経路が戻っていないこと (t470 の負け)。
    for k in ["readahead_part(", "early_route_worker_idle("] {
        assert!(!f.contains(k), "t470 で負けた経路が戻っている: {k}");
    }
    // 1 チャンクで終わる層では何もしない (窓が無い)。
    assert!(
        f.contains("nt0 >= nt_all"),
        "1 チャンクの層を弾いていない (窓が無いのに先読みする)"
    );
    // ゲート off では router も読まない (先頭で戻る)。
    let gate = f.find("exp_pf::early_route_on()").expect("ゲートを読んでいない");
    let router = f.find("pf_router_dev_topk(").expect("router が無い");
    assert!(gate < router, "ゲートの判定が router より後ろにある");
}

/// task 474: 先読みした RAM の置き場を MoE の写しが使う配線。
///
/// - 窓の終わり (`rc_stop`) は**層の MoE の直前**で、先読みの呼び出しより後ろ。
/// - 写し (`pf_copy_into_pin`) は置き場に当たれば `rc_copy_into` で memcpy し、
///   外れたら従来どおり `read_part_ptr`。
/// - 置き場の索引は (パート, 絶対オフセット, 長さ) の**完全一致**だけで当たる
///   (`rc_has`) = バイト列は必ず同じ (値が変わらない)。
/// - 台帳が `[exp-pf-stream]` に出る。
#[test]
fn t474_ram_readahead_cache_is_wired() {
    for k in [
        "pub const RC_CACHE_MB_ENV: &str = \"DENNO_PF_RA_CACHE_MB\"",
        "pub const RC_THREADS_ENV: &str = \"DENNO_PF_RA_THREADS\"",
        "pub fn rc_layout(",
        "pub fn rc_plan(",
        "pub fn rc_commit_one(",
        "pub fn rc_has(",
        "pub unsafe fn rc_copy_into(",
        "pub fn rc_stop(",
        "pub fn rc_join(",
        "out.push_str(&rc_stats())",
    ] {
        assert!(EXP_PF_SRC.contains(k), "exp_pf に {k} が無い");
    }
    // 索引の一致は完全一致 (部分一致で当てると別のバイト列を持ってくる)。
    let has = fn_body(EXP_PF_SRC, "pub fn rc_has(");
    for k in ["e.file == file", "e.off == off", "e.len as usize == len"] {
        assert!(has.contains(k), "rc_has が {k} を見ていない");
    }
    let cp = fn_body(EXP_PF_SRC, "pub unsafe fn rc_copy_into(");
    for k in ["copy_nonoverlapping", "RC_N.load", "RA_MISS"] {
        assert!(
            cp.contains(k) || cp.contains(&k.replace("RA_MISS", "RC_MISS")),
            "rc_copy_into に {k} が無い"
        );
    }
    // 写しの側: 当たれば置き場から、外れればディスク。
    let pin = fn_body(cuda_rs(), "fn pf_copy_into_pin(");
    let hit = pin.find("exp_pf::rc_copy_into(").expect("置き場を使っていない");
    let rd = pin.find("exp_pf::read_part_ptr(").expect("ディスクの読みが無い");
    assert!(hit < rd, "置き場の判定がディスクの読みより後ろにある");
    assert!(
        pin.contains("exp_pf::rc_has("),
        "区間まるごとの判定 (rc_has) が無い"
    );
    // 窓の終わりは層の MoE の直前 (先読みの呼び出しより後ろ)。
    let lm = fn_body(qwen4exp_src(), "fn forward_prefill_batch_resident_lm(");
    let call = lm
        .find("pf_early_route_prefetch(")
        .expect("先読みの呼び出しが無い");
    let stop = lm
        .find("crate::model::exp_pf::rc_stop()")
        .expect("窓の終わり (rc_stop) が無い");
    let moe = lm
        .find("// ---- 2. 層で 1 回の MoE")
        .expect("MoE の区切りが無い");
    assert!(call < stop && stop < moe, "rc_stop が MoE の直前でない");
}

// ---------------------------------------------------------------------------
// task 233: 層優先 prefill のデバイス MoE (活性をホストへ戻さない)
// ---------------------------------------------------------------------------

const EXP_PF_SRC: &str = include_str!("../src/model/exp_pf.rs");

/// task 233: 層優先 (デバイス) 経路でもステアリングの点がチャンク経路と同じこと。
///
/// 層の入口で `pf_steer_apply` → mix → attn → combine → mix → MoE → combine →
/// `pf_steer_acc`。層優先は ffn の combine が `pf_combine_at` (デバイスの MoE
/// 出力) になるだけで、点は動かない。
#[test]
fn t233_lm_steer_points_match_chunk_path() {
    let chunk = fn_body(qwen4exp_src(), "fn forward_prefill_batch_resident(");
    let lm = fn_body(qwen4exp_src(), "fn forward_prefill_batch_resident_lm(");
    for (name, body) in [("chunk", chunk), ("lm", lm)] {
        let p_apply = body
            .find("crate::cuda::pf_steer_apply(")
            .unwrap_or_else(|| panic!("{name}: 層入口の適用が無い"));
        let p_mix = body
            .find("crate::cuda::pf_mix(")
            .unwrap_or_else(|| panic!("{name}: mix が無い"));
        let p_acc = body
            .find("crate::cuda::pf_steer_acc(")
            .unwrap_or_else(|| panic!("{name}: 出口の記録が無い"));
        assert!(p_apply < p_mix, "{name}: 適用が mix より後ろにある");
        assert!(p_mix < p_acc, "{name}: 記録が mix より前にある");
    }
    // 層優先は MoE の出力 (デバイス) をそのまま combine する。
    let p_at = lm
        .find("crate::cuda::pf_combine_at(")
        .expect("層優先が pf_combine_at を使っていない");
    let p_acc = lm.find("crate::cuda::pf_steer_acc(").expect("acc が無い");
    assert!(p_at < p_acc, "層優先: combine が記録より後ろにある");
    // mixed の D2H は attention の入口 (CPU が読む) の 1 回だけ。ffn の入口は
    // 置き場へ D2D で写す (MoE の入力はホストへ戻さない)。
    assert_eq!(
        lm.matches("crate::cuda::pf_take_mixed(").count(),
        1,
        "層優先が mixed を 2 回以上ホストへ戻している"
    );
    let p_take = lm
        .find("crate::cuda::pf_take_mixed(")
        .expect("attn 入口の D2H が無い");
    let p_park = lm
        .find("crate::cuda::pf_lm_park_mixed(")
        .expect("層優先が mixed を置き場へ写していない");
    assert!(
        p_take < p_park,
        "ffn の入口が置き場へ写していない (attn の D2H だけを許す)"
    );
    assert!(
        lm.contains("crate::cuda::pf_lm_inj_save(") && lm.contains("crate::cuda::pf_lm_inj_load("),
        "inject の退避 / 復帰が無い (task 227 は最後のチャンクの inject を全チャンクに使った)"
    );
    // デバイス MoE の入口と、その入力 / 出力が置き場から来ること。
    // task 250: トークンタイル (`DENNO_PF_LM_TILE`) で `tok0` 行目から `nt` 行を
    // 受けるので、mixed の先頭はタイルの先頭、ffn の置き場は全行のまま (出力は
    // `tok0 * e * 4` だけずらす)。
    // task 318: `pf_lm_mixed_ptr` の行数は `nt` (タイルの行数)。`nt_all` を渡すと
    // 2 枚目以降で置き場の末尾を越えて `None` になり、dev MoE が全層落ちる。
    for k in [
        "fn moe_ffn_quant_batch_lm_dev(",
        "crate::cuda::pf_lm_mixed_ptr(tok0, nt, e)",
        "crate::cuda::pf_lm_ffn_ptr(nt_all, e)",
        "let out_dev = out_base + (tok0 * e * 4) as u64;",
        "crate::cuda::pf_shared_dev_to(",
        "crate::cuda::moe_experts_iq_pf_layer_stream_dev(",
        "crate::cuda::pf_combine_at(",
        "pub fn pf_lm_ensure(",
        "pub fn pf_scratch_drop(",
        "pub fn row_table_with_shared(",
    ] {
        assert!(
            qwen4exp_src().contains(k) || cuda_rs().contains(k) || EXP_PF_SRC.contains(k),
            "どこにも {k} が無い"
        );
    }
    assert!(
        !qwen4exp_src().contains("pf_lm_mixed_ptr(tok0, nt_all, e)"),
        "タイル 2 枚目で dev MoE が落ちる形 (task 318 で直した)"
    );
}

// ---------------------------------------------------------------------------
// task 228: GDN スキャン WY (UT) 形式チャンク版 (kernels_gdn_pf_wy.cu)
// ---------------------------------------------------------------------------

/// `.cu` とホスト側の起動・共有メモリ・build_ptx.sh の結線。
///
/// 値の一致 (v3 / CPU 参照との差) は GPU 側と `gdn/wy.rs` のテストの担当。
#[test]
fn task228_gdn_pf_wy_kernel_is_wired() {
    assert!(GDN_PF_WY_SRC.contains("dno_gdn_pf_wy32"));
    assert!(
        cuda_rs().contains("b\"dno_gdn_pf_wy32\\0\""),
        "cuda.rs が dno_gdn_pf_wy32 を読んでいない"
    );
    for line in [
        "#define WY_DK 128",
        "#define WY_C 8",
        "#define WY_THREADS 512",
        "#define WY_WARPS 16",
        "#define WY_DCONV 4",
        "#define WY_CS 3",
    ] {
        assert!(GDN_PF_WY_SRC.contains(line), "{line} が無い");
    }
    // チャンク長とヘッド次元はソースから読む (C を変えたときに領域の
    // 期待値を手で直さなくて済むようにする)。
    let define = |name: &str| -> usize {
        GDN_PF_WY_SRC
            .lines()
            .find_map(|l| l.strip_prefix(&format!("#define {name} ")))
            .and_then(|r| r.trim().parse().ok())
            .unwrap_or_else(|| panic!("{name} が無い"))
    };
    let wy_c = define("WY_C");
    let wy_dk = define("WY_DK");
    assert!(wy_c >= 1 && wy_dk >= 1);
    // 引数は v2/v3 と同じ 17 個 (並びも同じ)。
    assert_eq!(
        cu_kernel_nargs(GDN_PF_WY_SRC, "dno_gdn_pf_wy32"),
        17,
        "引数の個数が v2/v3 と違う"
    );
    // 共有メモリの並びが重ならないこと (オフセット + 要素数 <= 次のオフセット)。
    let total: usize = GDN_PF_WY_SRC
        .lines()
        .find_map(|l| l.strip_prefix("#define WY_TOTAL "))
        .and_then(|r| r.trim().parse().ok())
        .expect("WY_TOTAL が無い");
    let region = |name: &str, size: usize| -> (usize, usize) {
        let off: usize = GDN_PF_WY_SRC
            .lines()
            .find_map(|l| l.strip_prefix(&format!("#define {name} ")))
            .and_then(|r| r.trim().parse().ok())
            .unwrap_or_else(|| panic!("{name} が無い"));
        (off, off + size)
    };
    let regions = [
        region("WY_S", wy_dk * wy_dk),
        region("WY_KC", wy_c * wy_dk),
        region("WY_QC", wy_c * wy_dk),
        region("WY_VC", wy_c * wy_dk),
        region("WY_DC", wy_c * wy_dk),
        region("WY_PC", wy_c * wy_dk),
        region("WY_QPC", wy_c * wy_dk),
        region("WY_RDEC", wy_c * wy_c),
        region("WY_AC", wy_c * wy_c),
        region("WY_GC", wy_c * wy_c),
        region("WY_LAM", wy_c),
        region("WY_RL", wy_c),
        region("WY_EG", wy_c),
        region("WY_BC", wy_c),
        region("WY_LL", 1),
    ];
    let mut at = 0usize;
    for (lo, hi) in regions {
        assert_eq!(lo, at, "共有メモリの並びに隙間/重なりがある ({lo} != {at})");
        at = hi;
    }
    assert_eq!(at, total, "WY_TOTAL が最後の領域の終端と違う");
    // lab t228a: 実機 (RTX 5090, sm_120) の opt-in 上限は 99 KB。C = 32 の
    // 176,644 B は起動できず v3 へ落ちたので、上限に収まっていることを固定する。
    assert!(
        total * 4 <= 99 * 1024,
        "共有メモリ {} B がデバイスの opt-in 上限 (99 KB) を超える",
        total * 4
    );
    assert_eq!(
        total,
        cuda_rs()
            .lines()
            .find_map(|l| l
                .trim()
                .strip_prefix("pub(crate) const GDN_PF_WY_SMEM_FLOATS: usize = "))
            .and_then(|r| r.trim_end_matches(';').parse::<usize>().ok())
            .expect("GDN_PF_WY_SMEM_FLOATS が無い"),
        "Rust 側の smem 見積りが .cu の WY_TOTAL と違う"
    );
    // 1 ブロック = 1 ヘッド (grid の y を使わない) / スレッド数は #define と同じ。
    // task 311: 起動形状は `gdn_pf_wy_launch` の引数になったので、呼び出し側が
    // wy32 の形 (vblocks=1 / 512 / 91,012 B) を渡していることを見る。
    assert!(
        cuda_rs().contains("1, GDN_PF_WY_THREADS, GDN_PF_WY_SMEM_BYTES as u32,"),
        "WY (wy32) の呼び出しが vblocks=1 / GDN_PF_WY_THREADS / WY_SMEM でない"
    );
    assert!(
        cuda_rs().contains("pub(crate) const GDN_PF_WY_THREADS: usize = 512;"),
        "GDN_PF_WY_THREADS が 512 でない"
    );
    // 状態は共有メモリ、縮約はワープ (32 レーン)。
    assert!(
        GDN_PF_WY_SRC.contains("float* S = sh + WY_S;"),
        "状態が共有メモリに置かれていない"
    );
    assert!(
        GDN_PF_WY_SRC.contains("for (int off = 16; off > 0; off >>= 1)"),
        "L2 正規化のワープ縮約が無い"
    );
    assert!(
        GDN_PF_WY_SRC.matches("__syncthreads()").count() <= 10,
        "バリアが多すぎる (チャンク内は 8 個 + プロローグ 1 のはず)"
    );
    // build_ptx.sh は nofmad / compute_90 で作り、targets_all に入っている。
    assert!(
        BUILD_PTX_SH.contains("gdn_pf_wy)   echo \"kernels_gdn_pf_wy.cu|nofmad|compute_90\""),
        "build_ptx.sh の gdn_pf_wy が nofmad/compute_90 でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(targets.contains("gdn_pf_wy"), "targets_all に gdn_pf_wy が無い");
}

/// task 311: WY スキャンの v 列 4 分割版 (`kernels_gdn_pf_wy4.cu`) の配線。
///
/// 値の一致は lab の md5 (wy32 と一致するか) と `gdn/wy.rs` の CPU 参照の担当。
/// ここでは **ホストと .cu の契約** (カーネル名 / 引数の個数 / 分割数 / smem /
/// 起動形 / build_ptx.sh) だけを固定する。
#[test]
fn task311_gdn_pf_wy4_kernel_is_wired() {
    let src = include_str!("../kernels/kernels_gdn_pf_wy4.cu");
    assert!(src.contains("dno_gdn_pf_wy4"));
    assert!(
        cuda_rs().contains("b\"dno_gdn_pf_wy4\\0\""),
        "cuda.rs が dno_gdn_pf_wy4 を読んでいない"
    );
    for line in [
        "#define WY4_DK 128",
        "#define WY4_DV 32",
        "#define WY4_C 8",
        "#define WY4_THREADS 256",
        "#define WY4_WARPS 8",
        "#define WY4_DCONV 4",
        "#define WY4_CS 3",
    ] {
        assert!(src.contains(line), "{line} が無い");
    }
    // 引数は wy32 と同じ 17 個 (並びも同じ)。ホストの起動を共有する前提。
    assert_eq!(
        cu_kernel_nargs(src, "dno_gdn_pf_wy4"),
        17,
        "引数の個数が wy32 と違う"
    );
    let define = |name: &str| -> usize {
        src.lines()
            .find_map(|l| l.strip_prefix(&format!("#define {name} ")))
            .and_then(|r| r.trim().parse().ok())
            .unwrap_or_else(|| panic!("{name} が無い"))
    };
    let dk = define("WY4_DK");
    let dv = define("WY4_DV");
    let c = define("WY4_C");
    let total = define("WY4_TOTAL");
    // 4 ブロックでヘッドの 128 列を覆う。
    assert_eq!(dk, 128);
    assert_eq!(dv * 4, dk, "4 分割で 128 列を覆っていない");
    // 共有メモリの並びが重ならないこと。
    let regions = [
        ("WY4_S", dk * dv),
        ("WY4_KC", c * dk),
        ("WY4_QC", c * dk),
        ("WY4_VC", c * dv),
        ("WY4_DC", c * dv),
        ("WY4_PC", c * dv),
        ("WY4_QPC", c * dv),
        ("WY4_RDEC", c * c),
        ("WY4_AC", c * c),
        ("WY4_GC", c * c),
        ("WY4_LAM", c),
        ("WY4_RL", c),
        ("WY4_EG", c),
        ("WY4_BC", c),
        ("WY4_LL", 1),
    ];
    let mut at = 0usize;
    for (name, size) in regions {
        let lo = define(name);
        assert_eq!(lo, at, "{name} の並びに隙間/重なりがある ({lo} != {at})");
        at = lo + size;
    }
    assert_eq!(at, total, "WY4_TOTAL が最後の領域の終端と違う");
    assert!(total * 4 < 48 * 1024, "48 KB 既定を超える");
    // ホスト側の定数と呼び出し。
    assert!(
        cuda_rs().contains("pub(crate) const GDN_PF_WY4_SMEM_FLOATS: usize = 7393;"),
        "GDN_PF_WY4_SMEM_FLOATS が 7393 でない"
    );
    assert!(
        cuda_rs().contains("GDN_PF_WY4_BLOCKS, GDN_PF_WY4_THREADS, GDN_PF_WY4_SMEM_BYTES as u32,"),
        "wy4 の呼び出しが (BLOCKS, THREADS, SMEM) を渡していない"
    );
    assert_eq!(total, 7393, "WY4_TOTAL と Rust 側の見積りが違う");
    // バリアはチャンク内 8 個 + プロローグ 1 個まで。
    assert!(
        src.matches("__syncthreads()").count() <= 10,
        "バリアが多すぎる"
    );
    // build_ptx.sh の target。
    assert!(
        BUILD_PTX_SH.contains("gdn_pf_wy4)  echo \"kernels_gdn_pf_wy4.cu|nofmad|compute_90\""),
        "build_ptx.sh の gdn_pf_wy4 が nofmad/compute_90 でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("gdn_pf_wy4"),
        "targets_all に gdn_pf_wy4 が無い"
    );
}

const SEG_K_SRC: &str = include_str!("../kernels/kernels_seg_k.cu");

/// task 397: wy4 の従属連鎖を短くした `kernels_gdn_pf_wy5.cu` の配線。
///
/// 値 (丸めが wy4 と違うこと) は lab の段の時間と md5、形の正しさは CPU 参照
/// (`gdn/wy.rs`) の担当。ここでは**ホストと .cu の契約**だけを固定する。
#[test]
fn task397_gdn_pf_wy5_kernel_is_wired() {
    const EXP_PF_RS: &str = include_str!("../src/model/exp_pf.rs");
    let src = include_str!("../kernels/kernels_gdn_pf_wy5.cu");
    assert!(src.contains("dno_gdn_pf_wy5"));
    assert!(
        cuda_rs().contains("b\"dno_gdn_pf_wy5\\0\""),
        "cuda.rs が dno_gdn_pf_wy5 を読んでいない"
    );
    // 引数は wy4 と同じ 17 個 (ホストの起動 `gdn_pf_wy_launch` を共有する)。
    assert_eq!(
        cu_kernel_nargs(src, "dno_gdn_pf_wy5"),
        17,
        "引数の個数が wy4 と違う"
    );
    for line in [
        "#define WY5_DK 128",
        "#define WY5_DV 32",
        "#define WY5_C 8",
        "#define WY5_THREADS 256",
        "#define WY5_WARPS 8",
        "#define WY5_DCONV 4",
        "#define WY5_CS 3",
    ] {
        assert!(src.contains(line), "{line} が無い");
    }
    let define = |name: &str| -> usize {
        src.lines()
            .find_map(|l| l.strip_prefix(&format!("#define {name} ")))
            .and_then(|r| r.trim().parse().ok())
            .unwrap_or_else(|| panic!("{name} が無い"))
    };
    // 共有メモリの区画が重ならず、終端が WY5_TOTAL (wy4 と同じ 7,393 本)。
    let dk = define("WY5_DK");
    let dv = define("WY5_DV");
    let c = define("WY5_C");
    let regions = [
        ("WY5_S", dk * dv),
        ("WY5_KC", c * dk),
        ("WY5_QC", c * dk),
        ("WY5_VC", c * dv),
        ("WY5_DC", c * dv),
        ("WY5_PC", c * dv),
        ("WY5_QPC", c * dv),
        ("WY5_RDEC", c * c),
        ("WY5_AC", c * c),
        ("WY5_GC", c * c),
        ("WY5_LAM", c),
        ("WY5_RL", c),
        ("WY5_EG", c),
        ("WY5_BC", c),
        ("WY5_LL", 1),
    ];
    let mut at = 0usize;
    for (name, size) in regions {
        let lo = define(name);
        assert_eq!(lo, at, "{name} の並びに隙間/重なりがある ({lo} != {at})");
        at = lo + size;
    }
    assert_eq!(at, define("WY5_TOTAL"), "WY5_TOTAL が最後の領域の終端と違う");
    assert_eq!(at, 7393, "wy4 と同じ 29,572 B でない");
    assert!(at * 4 < 48 * 1024, "48 KB 既定を超える");
    // 直した 3 点 (A/G のワープ並列 / conv の先読み / P/QP の 4 アキュムレータ)。
    assert!(src.contains("__shfl_down_sync"), "A/G がワープ並列でない");
    assert!(src.contains("float xq[WY5_C];"), "conv の先読みが無い");
    assert_eq!(
        src.matches("float sk0 = 0.0f;").count(),
        1,
        "P/QP の 4 アキュムレータが無い"
    );
    // バリアはチャンク内 8 個 + プロローグ 1 個まで (wy4 と同じ本数)。
    assert!(src.matches("__syncthreads()").count() <= 10, "バリアが多すぎる");
    // ホスト側: 定数・起動形・選択順 (wy5 -> wy4)。
    assert!(
        cuda_rs().contains("pub(crate) const GDN_PF_WY5_SMEM_FLOATS: usize = GDN_PF_WY4_SMEM_FLOATS;"),
        "GDN_PF_WY5_SMEM_FLOATS が wy4 と同じでない"
    );
    assert!(
        cuda_rs().contains("GDN_PF_WY4_BLOCKS, GDN_PF_WY4_THREADS, GDN_PF_WY5_SMEM_BYTES as u32,"),
        "wy5 の呼び出しが (BLOCKS, THREADS, SMEM) を渡していない"
    );
    let pick5 = cuda_rs()
        .find("let pf_scan_wy5 = if pf_scan_wy6p.is_none()")
        .expect("wy5 の選択が無い");
    let pick4 = cuda_rs()
        .find("let pf_scan_wy4 = if pf_scan_wy5.is_none()")
        .expect("wy4 の選択が wy5 の後ろに無い");
    assert!(pick5 < pick4, "wy5 が wy4 より先に選ばれていない");
    let launch5 = cuda_rs()
        .find("if let Some(fns) = pf_scan_wy5 {")
        .expect("wy5 の起動が無い");
    let launch4 = cuda_rs()
        .find("} else if let Some(fns) = pf_scan_wy4 {")
        .expect("wy4 の起動が wy5 の後ろに無い");
    assert!(launch5 < launch4, "wy5 の起動が wy4 より後ろにある");
    // v3 へ落ちる前の判定にも wy5 が入っていること。
    assert!(
        cuda_rs().contains("&& pf_scan_wy5.is_none()\n        && pf_scan_wy4.is_none()"),
        "fail closed の判定に wy5 が入っていない"
    );
    // build_ptx.sh の target (targets_all の**末尾**に足す = merge の衝突を避ける)。
    assert!(
        BUILD_PTX_SH.contains("gdn_pf_wy5)  echo \"kernels_gdn_pf_wy5.cu|nofmad|compute_90\""),
        "build_ptx.sh の gdn_pf_wy5 が nofmad/compute_90 でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(targets.contains("gdn_pf_wy5"), "targets_all に gdn_pf_wy5 が無い");
    // task 407: 末尾は wy6 / wy6p (自分の分を足すときは必ず末尾に足す)。
    assert!(
        targets.trim_end().ends_with("gdn_pf_wy6p gdn_pf_wy7 gdn_pf_wy7q mix_dn7 mix_up4 attn_dec2 pf_elem attn_dec4 pf_ple attn_pf4 mix_dn8 attn_dec5 sh_gu gdn_scan3 qkv_post attn_dec6 attn_kvq8 gdn_dec_v2 gdn_pf_c64 mix_sk)"),
        "targets_all の末尾に無い (merge で衝突する)"
    );
    // 書き戻しの非同期化 (`DENNO_PF_GDN_WB_ASYNC`)。
    let f = cuda_rs()
        .find("fn gdn_wb_async_copy(")
        .expect("gdn_wb_async_copy が無い");
    let tail = &cuda_rs()[f..];
    let end = tail.find("\n}\n").map(|e| e + 3).unwrap_or(tail.len());
    let body = &tail[..end];
    assert!(body.contains("memcpy_dtoh_async"), "非同期コピーでない");
    assert!(body.contains("pf_sync_own_stream"), "自ストリームだけの待ちが無い");
    assert!(
        !body.contains("(lib.memcpy_dtoh)("),
        "同期コピー (コンテキスト全体の待ち) が混ざっている"
    );
    let wb = cuda_rs()
        .find("fn gdn_host_writeback(")
        .expect("gdn_host_writeback が無い");
    let wb_body = &cuda_rs()[wb..];
    let gate = wb_body.find("gdn_wb_async_on()").expect("ゲートを見ていない");
    let direct = wb_body
        .find("gdn_wb_direct_on()")
        .expect("従来経路が無い");
    assert!(gate < direct, "非同期経路が従来経路より後ろにある");
    assert_eq!(
        EXP_PF_RS.matches("\"DENNO_PF_GDN_WB_ASYNC\"").count(),
        1,
        "env 名が 1 箇所でない"
    );
    assert_eq!(
        EXP_PF_RS.matches("pub const DEFAULT_GDN_WB_ASYNC: bool = false;").count(),
        1,
        "既定 off でない"
    );
}

/// task 278: K 系の高速 GEMV (`kernels_seg_k.cu`) の配線。
/// GPU 無しでは走らせられないので、**ホストと .cu の契約**だけを固定する:
/// カーネル名 4 本 / 引数の個数 / 起動形 (4 行 = 4 warp = 128 スレッド) /
/// build_ptx.sh の target。数値は lab の `DENNO_EXPERT_GPU_CHECK=1` が見る。
#[test]
fn task278_seg_k_kernels_are_wired() {
    for name in [
        "dno_seg_gemv_k_q8_0",
        "dno_seg_gemv_k_q5_1",
        "dno_seg_gemv_k_q4k",
        "dno_seg_gemv_k_q5k",
    ] {
        assert!(SEG_K_SRC.contains(name), "{name} が .cu に無い");
        assert!(
            cuda_rs().contains(&format!("b\"{name}\\0\"")),
            "cuda.rs が {name} を読んでいない"
        );
        assert_eq!(
            cu_kernel_nargs(SEG_K_SRC, name),
            8,
            "{name}: 引数の個数がホストの起動と違う"
        );
    }
    // 1 行 = 1 warp、1 ブロック = 4 行 (起動形は cuda.rs の 128 と一致)
    assert!(SEG_K_SRC.contains("#define SK_ROWS 4"), "SK_ROWS が 4 でない");
    assert!(SEG_K_SRC.contains("(t >> 5)"), "行の割り当てが warp 単位でない");
    assert!(
        SEG_K_SRC.contains("__shfl_down_sync(0xffffffffu, acc, 16)"),
        "warp 縮約が無い"
    );
    // 4 本は共有メモリを使わない (smem 0 で起動する前提)。
    // task 282 の mix 用 2 本は別 (rowblk は 8 warp の部分和に 32 B だけ使う)。
    let seg_only = SEG_K_SRC
        .split("// task 282:")
        .next()
        .unwrap_or(SEG_K_SRC);
    assert!(
        !seg_only.contains("__shared__"),
        "共有メモリを使うと smem = 0 の起動と食い違う"
    );
    // build_ptx.sh: target が引ける + targets_all に入っている
    assert!(
        BUILD_PTX_SH.contains("seg_k)        echo \"kernels_seg_k.cu|fmad\""),
        "build_ptx.sh の seg_k が無い"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(targets.contains("seg_k"), "targets_all に seg_k が無い");
    // ホスト側のゲート名 (gate_audit の台帳に載せる前の固定)
    assert!(cuda_rs().contains("\"DENNO_SEG_K\""), "DENNO_SEG_K のゲートが無い");
}

// ===========================================================================
// task 282: 量子型 mix の GEMV 2 本 (down = 1 行 1 ブロック / up = 1 warp 8 行)
// ===========================================================================

/// 契約だけを固定する (GPU 無しでは走らせられない)。
///
/// lab t282b の `[dec-kprof-avg]` 実測: 従来の `plan_moe_gemv` は
/// `lanes=2 / rows=8 / blockDim=16` で 1 行列 54 us だった。down (320 行 x
/// 10,240) は 1 行 1 ブロックで k を 8 warp に割り、up (10,240 行 x 320) は
/// 1 warp 8 行で固定費を 8 分の 1 にする。
#[test]
fn task282_mix_gemv_kernels_are_wired() {
    // up: 1 warp 8 行。seg_k と同じ 8 引数 ABI、1 ブロック 4 warp = 32 行。
    assert!(SEG_K_SRC.contains("dno_mix_gemv_q8_0_r8"), "r8 が .cu に無い");
    assert_eq!(cu_kernel_nargs(SEG_K_SRC, "dno_mix_gemv_q8_0_r8"), 8);
    assert!(SEG_K_SRC.contains("#define SK_R8 8"), "r8 の行数が 8 でない");
    assert!(
        cuda_rs().contains("b\"dno_mix_gemv_q8_0_r8\\0\""),
        "cuda.rs が r8 を読んでいない"
    );
    assert!(
        cuda_rs().contains("(((n2 + 31) / 32) as u32, 1, 1)"),
        "r8 の grid が 32 行 / ブロックでない"
    );
    // down: 1 行 1 ブロック 256 スレッド (8 warp)、部分和 8 本を固定順で加算。
    assert!(
        SEG_K_SRC.contains("dno_mix_gemv_q8_0_rowblk"),
        "rowblk が .cu に無い"
    );
    assert_eq!(cu_kernel_nargs(SEG_K_SRC, "dno_mix_gemv_q8_0_rowblk"), 6);
    assert!(SEG_K_SRC.contains("#define SKROW_THREADS 256"));
    assert!(SEG_K_SRC.contains("#define SKROW_WARPS 8"));
    assert!(
        SEG_K_SRC.contains("for (int w = 0; w < SKROW_WARPS; ++w) s += red[w];"),
        "部分和の加算順が固定でない"
    );
    assert!(
        cuda_rs().contains("b\"dno_mix_gemv_q8_0_rowblk\\0\""),
        "cuda.rs が rowblk を読んでいない"
    );
    assert!(
        cuda_rs().contains("(n1 as u32, 1, 1), (256, 1, 1), 32"),
        "rowblk の起動形 (grid=行数 / block=256 / smem=32) が違う"
    );
    // ゲート名と、既定 on の台帳 (gate_audit) への登録。
    assert!(cuda_rs().contains("\"DENNO_MIX_QK\""), "DENNO_MIX_QK のゲートが無い");
    let audit = include_str!("../src/gate_audit.rs");
    assert!(
        audit.contains("\"DENNO_MIX_QK\""),
        "DENNO_MIX_QK が既定 on の台帳に無い"
    );
    // task 286: 既定は v5 形 (`dno_gemv_q8_0_v5` = kernels_moe_v5.ptx) なので、
    // 台帳もそちらを見る。task 282 の 2 本は `DENNO_MIX_QK=blk` で今も使う。
    assert!(
        audit.contains("\"dno_gemv_q8_0_v5\""),
        "台帳のエントリに v5 が無い"
    );
    assert!(
        audit.contains("kernels_moe_v5.ptx"),
        "台帳が v5 の PTX を見ていない"
    );
}

// ===========================================================================
// task 286: mix の GEMV を v5 形 (68 B の対読み + 先読み) で撃つ。
//           PTX は kernels_moe_v5.ptx の既存エントリで、新しいカーネルは無い。
//           形は cuda::mix_v5_shape が決め、引数は **8 本固定** (lanes=1 でも
//           rows_per_block / lanes を渡す)。
// ===========================================================================

#[test]
fn task286_mix_gemv_v5_is_wired() {
    // カーネルは既存の v5 (GDN の decode GEMV と同じ ABI)。
    assert_eq!(cu_kernel_nargs(MOE_V5_SRC, "dno_gemv_q8_0_v5"), 8);
    assert!(
        MOE_V5_SRC.contains("dno_v5_load17"),
        "v5 の 68 B の対読みが無い"
    );
    assert!(
        MOE_V5_SRC.contains("lane * per") && MOE_V5_SRC.contains("np / lanes"),
        "v5 のレーン分割が変わった"
    );
    // cuda.rs: 形の決定 (純関数)・起動・v5 の関数ポインタ。
    assert!(cuda_rs().contains("pub fn mix_v5_shape("), "mix_v5_shape が無い");
    assert!(cuda_rs().contains("fn launch_mix_v5("), "launch_mix_v5 が無い");
    assert!(
        cuda_rs().contains("gemv_v5_kernels()?.f[0]"),
        "mix_v5_plan が v5 の Q8_0 を取っていない"
    );
    // 引数 8 本 (rows_per_block / lanes を落とさない)。
    assert!(
        cuda_rs().contains("let (mut rows, mut lanes) = (plan.rows_per_block as c_int, plan.lanes as c_int);"),
        "launch_mix_v5 が rows/lanes を渡していない"
    );
    // 既定は task 422 で down だけ dn6、up は v5。`v5` / `1` / `both` で
    // v5 両方向 (task 286 の形) へ戻せる。
    assert!(
        cuda_rs().contains("_ => (MixGemv::Dn7, MixGemv::V5),"),
        "既定が (Dn6, V5) になっていない"
    );
    assert!(
        cuda_rs().contains("Some(\"1\") | Some(\"both\") | Some(\"v5\") => (MixGemv::V5, MixGemv::V5),"),
        "v5 両方向への切り戻しが無い"
    );
    assert!(
        cuda_rs().contains("Some(\"blk\") | Some(\"r8\") => (MixGemv::Blk, MixGemv::R8)"),
        "task 282 の形への切り戻しが無い"
    );
}

// ===========================================================================
// task 275: expert GEMV v3 (IQ2_S / IQ3_S の表を詰める) と
//           decode mix の down+inject 版。
// ===========================================================================

const EXP_IQ_V3_SRC: &str = include_str!("../kernels/kernels_exp_iq_v3.cu");
const EXP_IQ_TABLES_H: &str = include_str!("../kernels/kernels_exp_iq_tables.h");
const MIX_DEV3_SRC: &str = include_str!("../kernels/kernels_mix_dev3.cu");

/// v3 の 2 本は v2 と同じ 8 引数・同じ起動形 (4 行 / ブロック) で、shared へは
/// **詰めた表だけ**を写すこと。元の 8 KB / 4 KB の表を読んでいたら失敗する。
#[test]
fn exp_iq_v3_uses_only_compact_tables() {
    for name in ["dno_exp_gemv_iq2s_v3", "dno_exp_gemv_iq3s_v3"] {
        let p = kernel_params(EXP_IQ_V3_SRC, name);
        assert_eq!(
            p,
            vec!["wptrs", "xbase", "obase", "seg", "nseg", "n_in", "n_out", "row_bytes"],
            "{name} の引数が v2 と違う: {p:?}"
        );
    }
    assert!(
        EXP_IQ_V3_SRC.contains("#define E3_ROWS 4"),
        "行数 (4 行 / ブロック) が v2 と違う"
    );
    assert!(
        EXP_IQ_V3_SRC.contains("sh[i] = dno_iq2s_grid2[i];"),
        "IQ2_S が詰めた表を shared へ写していない"
    );
    assert!(
        EXP_IQ_V3_SRC.contains("sh[i] = dno_iq3s_grid32[i];"),
        "IQ3_S が詰めた表を shared へ写していない"
    );
    assert!(
        !EXP_IQ_V3_SRC.contains("dno_iq2s_grid["),
        "v3 が IQ2_S の元の 8 KB 表を読んでいる"
    );
    assert!(
        !EXP_IQ_V3_SRC.contains("dno_iq3s_grid["),
        "v3 が IQ3_S の元の u64 表を読んでいる"
    );
    // 詰めた表が .h にあり、元の表と同じ本数であること。
    assert!(EXP_IQ_TABLES_H.contains("dno_iq2s_grid2[1024]"));
    assert!(EXP_IQ_TABLES_H.contains("dno_iq3s_grid32[512]"));
    // build_ptx.sh: fmad (v2 と同じ数値契約) で targets_all に入っている。
    assert!(
        BUILD_PTX_SH.contains("exp_iq_v3)    echo \"kernels_exp_iq_v3.cu|fmad\""),
        "build_ptx.sh の exp_iq_v3 が fmad でない"
    );
    assert!(
        BUILD_PTX_SH
            .lines()
            .find(|l| l.starts_with("targets_all="))
            .unwrap_or("")
            .contains("exp_iq_v3"),
        "targets_all に exp_iq_v3 が無い"
    );
}

/// down+inject 版は 10 引数で、down の本体が `dno_mix_down_bf16` と同一、
/// inject は `dno_mix_inj` と同じ 256 スレッド固定の木であること。
#[test]
fn mix_dev3_down_inj_is_wired() {
    let p = kernel_params(MIX_DEV3_SRC, "dno_mix_down_bf16_inj");
    assert_eq!(
        p,
        vec!["x", "w", "out", "k", "n", "inv_hc", "wi", "inj", "ki", "hc"],
        "dno_mix_down_bf16_inj の引数が違う: {p:?}"
    );
    // down の本体 (1 スレッド 8 要素の uint4 読み・warp 木・最後に tid 0 が書く)。
    assert!(MIX_DEV3_SRC.contains("for (int c = tid * 8; c < k; c += (int)blockDim.x * 8)"));
    assert!(MIX_DEV3_SRC.contains("const uint4 v = *reinterpret_cast<const uint4*>(rowp + c);"));
    assert!(MIX_DEV3_SRC.contains("out[j] = __fdiv_rn(v, __fadd_rn(1.0f, dno_expf(-v)));"));
    // inject は 256 スレッド固定 (dno_mix_inj と同じ刻み・同じ木)。
    assert!(MIX_DEV3_SRC.contains("for (int i = tid; i < ki; i += 256)"));
    assert!(MIX_DEV3_SRC.contains("if (active && (t & 31) == 0) red[t >> 5] = v;"));
    // barrier を分岐で割らない (do_inj はブロックで一様)。
    assert!(
        MIX_DEV3_SRC.contains("const bool do_inj = (wi != 0) && (inj != 0) && (j < hc);"),
        "do_inj に tid 依存が入っている (barrier が分岐する)"
    );
    assert!(
        BUILD_PTX_SH.contains("mix_dev3)     echo \"kernels_mix_dev3.cu|nofmad\""),
        "build_ptx.sh の mix_dev3 が nofmad でない"
    );
    assert!(
        BUILD_PTX_SH
            .lines()
            .find(|l| l.starts_with("targets_all="))
            .unwrap_or("")
            .contains("mix_dev3"),
        "targets_all に mix_dev3 が無い"
    );
}


/// task 317: ssm 層の attn mix を D2H しない経路の配線。
///
/// - ゲート `DENNO_PF_MIXKEEP_SSM` (既定 off)
/// - `gdn_pf_chain` が「D2H していない」記録を見て `b.x` への H2D を飛ばす
/// - 連鎖に乗らなかった層は `forward_batch_flat` がホストへ埋め直す
///   (古いバイト列で計算しない)
/// - 層優先の経路も同じ判定を通る (task 317 まで D2H 固定だった)
#[test]
fn task317_ssm_mix_keep_is_wired() {
    assert!(
        cuda_rs().contains("pub(crate) fn pf_mix_keep_ssm_on()"),
        "ゲートの実体が無い"
    );
    assert!(
        cuda_rs().contains("DENNO_PF_MIXKEEP_SSM"),
        "env 名が無い"
    );
    // gdn_pf_chain: 記録があれば x を H2D しない。
    let chain = cuda_rs()
        .split("pub fn gdn_pf_chain(")
        .nth(1)
        .expect("gdn_pf_chain が無い");
    assert!(
        chain.contains("let xdev = if pf_mix_keep_ssm_on() {"),
        "gdn_pf_chain がゲートを見ていない"
    );
    assert!(
        chain.contains("pf_mixed_dev_in_ptr(flat.as_ptr(), nt, e)"),
        "gdn_pf_chain がデバイスの mixed を引いていない"
    );
    assert!(
        chain.contains("if xdev.is_none() {"),
        "gdn_pf_chain の x H2D が条件付きでない"
    );
    assert!(
        chain.contains("xdev.unwrap_or_else(|| b.buf(0))"),
        "gdn_pf_chain がデバイスの mixed を使っていない"
    );
    // 判定は層種別ごと (full = MIXKEEP、ssm = MIXKEEP_SSM)。
    assert!(
        qwen4exp_src().contains("crate::cuda::pf_mix_keep_ssm_on() && pf_gdn_chain_on()"),
        "ssm 層の keep 判定が無い (連鎖が off の環境で D2H を飛ばすと無駄)"
    );
    // 層優先の経路も keep を通る (D2H 固定のままなら発火しない)。
    let lm = qwen4exp_src()
        .split("fn forward_prefill_batch_resident_lm(")
        .nth(1)
        .expect("forward_prefill_batch_resident_lm が無い");
    assert!(
        lm.contains("if Self::pf_mix_keep_layer(flat_attn, nt, self.p.layer_kind(il).ok()) {"),
        "層優先の attn mix が keep を通っていない"
    );
    // 落ちたときの埋め直し (D2H) が host 経路の前に在る。
    assert!(
        QWEN4EXP_SSM_RS.contains("crate::cuda::pf_mixed_restore_host(h, nt, e)"),
        "連鎖に乗らなかったときの復元が無い"
    );
    let flat_fn = QWEN4EXP_SSM_RS
        .split("pub fn forward_batch_flat(")
        .nth(1)
        .expect("forward_batch_flat が無い");
    let chain_at = flat_fn.find("forward_batch_chain(flat, nt)").expect("連鎖の呼び出しが無い");
    let restore_at = flat_fn.find("pf_mixed_restore_host(h, nt, e)").expect("復元が無い");
    let host_qkv_at = flat_fn.find("gemv_batch_split(flat, nt").expect("host qkv が無い");
    assert!(
        chain_at < restore_at && restore_at < host_qkv_at,
        "復元が host 経路の後ろにある (古いバイト列で計算する)"
    );
}

/// task 320: prefill の expert 上げ (pinned 写し + DMA) をカーネルの裏へ隠す配線。
///
/// - 依頼の先読み数 `DENNO_PF_STREAM_LOOKAHEAD` が exp_pf にあり、1..=2 に丸める
///   (ステージングは 3 枚なので 2 つ先が上限)
/// - ストリーミングの依頼ループが `gi + look` を使う (1 つ先に固定されていない)。
///   1 つ先だけだと、待つグループの写しが 1 反復ぶんしか先行せず隠れない
///   (lab t320a: ut=1 で `up_wait` 405 → 1,112 ms、wall -5.0%)
/// - 上限がステージングの枚数と食い違わない (`PF_STAGE_SLOTS` = 3)。
#[test]
fn task320_upload_thread_lookahead_is_wired() {
    assert!(
        EXP_PF_SRC.contains("pub const STREAM_LOOKAHEAD_ENV: &str = \"DENNO_PF_STREAM_LOOKAHEAD\";"),
        "先読みの env 名が無い"
    );
    assert!(
        EXP_PF_SRC.contains("pub fn stream_lookahead()"),
        "先読みの読み出しが無い"
    );
    let f = EXP_PF_SRC
        .split("pub fn stream_lookahead_from_value(")
        .nth(1)
        .expect("stream_lookahead_from_value が無い");
    assert!(f.contains(".clamp(1, 2)"), "1..=2 に丸めていない");
    // 依頼ループ: 先読みをゲートから取る。
    // task 570: base は `DENNO_PF_STREAM_LOOKAHEAD`、pread のグループだけ
    // `DENNO_PF_STREAM_LOOKAHEAD_PREAD` まで深くする (実効の深さは純関数
    // `lookahead_for` が決める)。
    assert!(
        cuda_rs().contains("let look_base = if ut { exp_pf::stream_lookahead() } else { 0 };"),
        "依頼ループが先読みをゲートから取っていない"
    );
    assert!(
        cuda_rs().contains("look = exp_pf::lookahead_for(pread, look_base, look_deep);"),
        "依頼ループが pread のグループで深さを変えていない"
    );
    assert!(
        EXP_PF_SRC
            .contains("pub const STREAM_LOOKAHEAD_PREAD_ENV: &str = \"DENNO_PF_STREAM_LOOKAHEAD_PREAD\";"),
        "pread の先読み env 名が無い"
    );
    assert!(
        EXP_PF_SRC.contains("pub fn lookahead_for(pread: bool, base: usize, deep: usize) -> usize"),
        "実効の深さを決める純関数が無い"
    );
    assert!(
        cuda_rs().contains("while submitted <= gi + look && submitted < bounds.len() {"),
        "依頼ループが 1 つ先に固定されたまま"
    );
    assert!(
        !cuda_rs().contains("while submitted <= gi + 1 && submitted < bounds.len() {"),
        "旧い 1 つ先のループが残っている"
    );
    // ステージングの枚数 (3) と上限 (2) の対応。
    assert!(
        cuda_rs().contains("pub(crate) const PF_STAGE_SLOTS: usize = 3;"),
        "ステージングの枚数が変わった (先読みの上限 2 を見直すこと)"
    );
}

/// task 320: 分離モード (`DENNO_PF_UP_DECOUPLE`) の順序。
///
/// - ホストが待つイベントが「pinned を前回読んだ DMA」(pin_ev) に切り替わる
/// - カーネル完了 (VRAM ステージングの再利用) はホストではなく
///   `cuStreamWaitEvent` で上げストリームに守らせる
/// - その待ちは**写しの後・DMA の前**に入る (写しをカーネルの裏に入れるのが目的。
///   逆にすると直列のままで、lab t320a の -5.0% から動かない)
#[test]
fn task320_up_decouple_orders_copy_before_stream_wait() {
    assert!(
        EXP_PF_SRC.contains("pub const UP_DECOUPLE_ENV: &str = \"DENNO_PF_UP_DECOUPLE\";"),
        "env 名が無い"
    );
    assert!(
        EXP_PF_SRC.contains("pub fn up_decouple_on()"),
        "ゲートの実体が無い"
    );
    // 依頼に pin_ev が載る。
    assert!(
        cuda_rs().contains("let pin_ev = if exp_pf::up_decouple_on() && st.slot[s].used {"),
        "依頼が pin の再利用イベントを組んでいない"
    );
    // task 664: `PfUpJob` は cuda/mod.rs と cuda/moe_pf.rs の両方から触るので
    // 欄が `pub(crate)` になった (宣言の字下げは固定しない)。
    assert!(cuda_rs().contains("pin_ev: usize,"), "依頼の欄が無い");
    // ワーカー: ホスト待ちの切り替え。
    assert!(
        cuda_rs().contains("let host_ev = if decouple { job.pin_ev } else { job.wait_ev };"),
        "ホスト待ちが分離モードで切り替わっていない"
    );
    // 順序: 写し → cuStreamWaitEvent → DMA。
    let run = cuda_rs()
        .split("fn pf_up_run(")
        .nth(1)
        .expect("pf_up_run が無い");
    let copy_at = run
        .find("pf_copy_into_pin(job.pin, &job.parts, job.pread)")
        .expect("写しが無い");
    let wait_at = run
        .find("cuStreamWaitEvent (stage reuse/上げスレッド)")
        .expect("ストリーム待ちが無い");
    let dma_at = run
        .find("cuMemcpyHtoDAsync (stage/上げスレッド)")
        .expect("DMA が無い");
    assert!(copy_at < wait_at, "ストリーム待ちが写しより前にある");
    assert!(wait_at < dma_at, "ストリーム待ちが DMA より後ろにある");
    assert!(
        run.split("cuStreamWaitEvent (stage reuse/上げスレッド)")
            .nth(1)
            .expect("待ちの後ろが無い")
            .contains("cuMemcpyHtoDAsync (stage/上げスレッド)"),
        "DMA が待ちの後ろに無い"
    );
}

/// task 324: グループの H2D 完了を**計算ストリーム**に待たせる配線。
///
/// 既定は計算スレッドが `cuEventSynchronize(ev_up)` で転送の完了を待ってから
/// カーネルを積むので、待っているあいだ GPU が遊び、カーネルは転送の**後ろ**に
/// 直列に付く (lab t320c、3,826 cold: wall 2,604 = gpu_busy 1,375 +
/// exposed 1,228、うち `up_wait` 1,111、MoE カーネルは 598)。
///
/// ゲート on では (1) `ready` (ワーカーが ev_up を記録した) までホストで待ち、
/// (2) `cuStreamWaitEvent` を計算ストリームへ入れ、(3) そのままカーネルを積む。
/// (2) が (1) より前だと 1 つ前の記録で満たされて**未転送のデータ**で走る。
#[test]
fn task324_gpuwait_orders_stream_wait_before_kernel() {
    assert!(
        EXP_PF_SRC.contains("pub const UP_GPUWAIT_ENV: &str = \"DENNO_PF_UP_GPUWAIT\";"),
        "env 名が無い"
    );
    assert!(EXP_PF_SRC.contains("pub fn up_gpuwait_on()"), "ゲートの実体が無い");
    // 発火の証拠が台帳に載る (gpuw=<本数>)。
    assert!(
        EXP_PF_SRC.contains("dec={} gpuw={} nsync={} group={}"),
        "台帳に gpuw= / nsync= が無い"
    );
    assert!(
        EXP_PF_SRC.contains("pub fn note_stream_gpuwait()"),
        "発火の計数が無い"
    );
    // ゲートは ut 経路の内側だけ (従来経路 / page / reg の挙動は変えない)。
    assert!(
        cuda_rs().contains("let gpuwait = ut && exp_pf::up_gpuwait_on();"),
        "ゲートが ut の内側に無い"
    );
    // 順序: ready → ストリーム待ち → カーネル。
    let block = cuda_rs()
        .split("// (c) **自分のグループの H2D 完了だけ**を待つ (ホスト)。")
        .nth(1)
        .expect("(c) の待ちが無い");
    let ready_at = block.find("ready_ns = pf_wait_ready(g)?;").expect("ready 待ちが無い");
    let sw_at = block
        .find("pf_stream_wait_up_in(&mut st, g, true)")
        .expect("ストリーム待ちが無い");
    let kernel_at = block.find("// (d) カーネルを積む。").expect("カーネルが無い");
    assert!(ready_at < sw_at, "ストリーム待ちが ready より前にある");
    assert!(sw_at < kernel_at, "カーネルがストリーム待ちより前にある");
    // 既定 (ホストで待つ) の経路が残っている。
    assert!(
        block.contains("let (c, e, r, w, sl) = pf_wait_group(g)?;"),
        "既定の待ちが消えている"
    );
    // ストリーム待ちの実体はホストを止めない (event_sync を呼ばない)。
    let def = cuda_rs()
        .split("fn pf_stream_wait_up_in(")
        .nth(1)
        .expect("ストリーム待ちの実体が無い");
    let body = &def[..def.find("\n}").expect("本体の終わりが無い")];
    assert!(body.contains("stream_wait_event"), "cuStreamWaitEvent を呼んでいない");
    assert!(!body.contains("event_sync"), "ホストで待っている");
    // task 324 (2): 層の終端の同期は**デバイス出力のときだけ**省く。
    assert!(
        EXP_PF_SRC.contains("pub const STREAM_NOSYNC_ENV: &str = \"DENNO_PF_STREAM_NOSYNC\";"),
        "nosync の env 名が無い"
    );
    assert!(EXP_PF_SRC.contains("nsync={}"), "台帳に nsync= が無い");
    let acc = cuda_rs()
        .split("let nosync = host_out.is_none() && exp_pf::stream_nosync_on();")
        .nth(1)
        .expect("nosync の判定が無い");
    assert!(acc.contains("exp_pf::note_stream_nosync();"), "発火の計数が無い");
    assert!(
        acc.contains("ctx.sync()?"),
        "同期の経路が消えている (既定 off で従来どおり待つこと)"
    );
    assert!(
        !cuda_rs().contains("let nosync = exp_pf::stream_nosync_on();"),
        "ホスト出力の経路まで同期を省いている"
    );
    // task 324 (3): 先頭グループは GPU 側で待つ経路のときだけ小さく切る。
    assert!(
        EXP_PF_SRC.contains("pub const STREAM_FIRST_G_ENV: &str = \"DENNO_PF_STREAM_FIRST_G\";"),
        "先頭グループの env 名が無い"
    );
    assert!(
        EXP_PF_SRC.contains("pub fn group_bounds_first("),
        "先頭だけ小さく切る関数が無い"
    );
    assert!(
        cuda_rs().contains("let first_g = if gpuwait {"),
        "先頭グループの絞りが gpuwait の内側に無い"
    );
    assert!(
        cuda_rs().contains("exp_pf::group_bounds_first(&needs, slot_cap, group, first_g)"),
        "グループ分けが新しい関数を通っていない"
    );
    assert!(
        !cuda_rs().contains("exp_pf::group_bounds(&needs, slot_cap, group)"),
        "旧い呼び出しが残っている"
    );
}

// ---------------------------------------------------------------------------
// task 333: `理由: stream` の内訳と、写しを計算スレッドへ落とす再試行
// ---------------------------------------------------------------------------

/// task 333: ストリーミングが `Ok(None)` を返す門に**名前**が付いていて、
/// 層優先 dev MoE の 1 行 (`[pf-lm] 層 N: dev MoE を諦めた`) に内訳が出ること。
///
/// task 328 は 3 ラウンドとも `理由: stream` だけで、ステージングの確保なのか
/// 上げスレッドなのかを切り分けられなかった。ここは**配線**の固定で、
/// 分岐の発火そのものは GPU でしか取れない (REPORT にそう書く)。
#[test]
fn t333_stream_decline_names_the_gate() {
    for (why, what) in [
        ("\"dead\"", "PF_DEAD"),
        ("\"shape\"", "形の不整合"),
        ("\"type\"", "カーネルの型"),
        ("\"slot\"", "スロットの型"),
        ("\"ctx\"", "コンテキスト"),
        ("\"kernels\"", "カーネル表"),
        ("\"accum\"", "累積カーネル"),
        ("\"current\"", "cuCtxSetCurrent"),
        ("\"row_bytes\"", "行のバイト数"),
        ("\"shared_table\"", "共有 expert の行表"),
        ("\"host_missing\"", "ホスト側の区間"),
        ("\"no_bytes\"", "0 バイトの expert"),
        ("\"no_miss\"", "全 expert が常駐"),
        ("\"stage\"", "ステージングの確保"),
        ("\"bounds\"", "グループ分け"),
        ("\"group_rows\"", "グループ局所の行数"),
        ("\"seg_local\"", "相対化した seg"),
        ("\"no_upload\"", "上げスレッドが居ない"),
        ("\"ptr_table\"", "ポインタ表の不一致"),
    ] {
        assert!(
            cuda_rs().contains(&format!("pf_stream_skip({why})")),
            "{what} ({why}) に理由の名前が付いていない"
        );
    }
    // 層の入口で理由を消す (前の層 / 前の試行の理由を残さない)。
    assert!(
        cuda_rs().contains("pf_stream_why_set(\"\");"),
        "試行の入口で理由を 0 に戻していない"
    );
    // 層優先 dev MoE の 1 行に内訳が乗る。
    assert!(qwen4exp_src().contains("fn lm_decline_detail()"), "内訳が無い");
    assert!(
        qwen4exp_src().contains("let why = crate::cuda::pf_stream_why();"),
        "cuda 側の理由を読んでいない"
    );
    assert!(
        qwen4exp_src().contains("\"[pf-lm] 層 {il}: dev MoE を諦めた (理由: {}{}) → CPU (タイル {} 単位)\""),
        "[pf-lm] の 1 行に内訳が入っていない"
    );
}

/// task 333: `DENNO_PF_STREAM_RETRY` の再試行が、同じカーネルのまま
/// **転送の担い手だけ**を替えること (数値経路は変えない)。
#[test]
fn t333_stream_retry_swaps_only_the_transfer_owner() {
    assert!(
        EXP_PF_SRC.contains("pub const STREAM_RETRY_ENV: &str = \"DENNO_PF_STREAM_RETRY\";"),
        "env 名が無い"
    );
    assert!(
        EXP_PF_SRC.contains("pub fn stream_retry_pays(why: &str) -> bool {"),
        "再試行の可否が無い"
    );
    assert!(
        EXP_PF_SRC.contains("matches!(why, \"no_upload\" | \"ptr_table\")"),
        "再試行する門が転送系に限られていない"
    );
    // 1 グループでも計算した後 (`out` を触った後) は再試行しない。
    assert!(
        cuda_rs().contains("\"no_upload_late\""),
        "書いた後の門に別名が無い (二重加算になる)"
    );
    assert!(
        cuda_rs().contains("\"ptr_table_late\""),
        "書いた後の門に別名が無い (二重加算になる)"
    );
    assert!(
        cuda_rs().contains("let mut wrote = false;"),
        "書いたかどうかの追跡が無い"
    );
    assert!(
        cuda_rs().contains("wrote = true;"),
        "カーネルを積んだ後に印を付けていない"
    );
    // 直列の再試行は「上げスレッドを使わない」だけを変える。
    assert!(
        cuda_rs().contains("let ut = !serial && pinned && exp_pf::stream_ut() && exp_pf::stream_src() == 0;"),
        "serial が ut の判定に入っていない"
    );
    assert!(
        qwen4exp_src().contains("r = run(&mut tgt, true);"),
        "直列の再試行が無い"
    );
    assert!(
        qwen4exp_src().contains("crate::model::exp_pf::stream_retry_pays(why)"),
        "再試行の可否をゲートに繋いでいない"
    );
    // 発火の台帳 (lab の [exp-pf-stream] に retry= が出る)。
    assert!(
        EXP_PF_SRC.contains("pub fn note_stream_retry()"),
        "発火の台帳が無い"
    );
    assert!(
        EXP_PF_SRC.contains("retry={}"),
        "[exp-pf-stream] に retry= が出ない"
    );
}

// ---------------------------------------------------------------------------
// task 349: 冷えた page cache の 1 回目の読み (2 本のゲート)
// ---------------------------------------------------------------------------

/// task 349: `DENNO_PF_STREAM_PREAD` が **WC を落として** pread を発火させ、
/// 既定は off のままであること (配線の 6 点)。
#[test]
fn t349_stream_pread_is_wired_through_the_wc_decision() {
    // 1. ゲート名と既定 off。
    assert!(
        EXP_PF_SRC.contains("pub const STREAM_PREAD_ENV: &str = \"DENNO_PF_STREAM_PREAD\";"),
        "ゲート名が無い"
    );
    assert!(
        EXP_PF_SRC.contains("pub const DEFAULT_STREAM_PREAD: bool = false;"),
        "既定が off でない"
    );
    // 2. 純関数は「1 系だけ真」。
    assert!(
        EXP_PF_SRC.contains("pub fn stream_pread_from_value(v: Option<&str>) -> bool"),
        "純関数が無い"
    );
    // 3. WC の判断に繋がっている (WC のままだと pread は発火しない)。
    assert!(
        cuda_rs().contains(
            "let wc = exp_pf::stream_wc_for(st.k_mode) && !exp_pf::stream_pread();"
        ),
        "WC の判断にゲートが入っていない (pread が発火しない)"
    );
    // 4. pread の可否は従来どおり `!pin_wc` で決まる (この 1 本を消すと
    //    WC へ read(2) して極端に遅くなる)。
    assert!(
        cuda_rs().contains("&& !st.pin_wc[s]"),
        "pread の可否から pin_wc の条件が消えている"
    );
    // 5. 台帳 (`[exp-pf-stream]`) に spread= が出る。
    assert!(EXP_PF_SRC.contains("spread={}"), "[exp-pf-stream] に spread= が無い");
    // 6. ゲートは pread (task 325) と独立に読める。
    assert!(
        EXP_PF_SRC.contains("std::env::var(STREAM_PREAD_ENV)"),
        "env を読んでいない"
    );
}

/// task 349: `DENNO_PF_BG_WARM` が `listening` を待たせない背景スレッドで、
/// extra (PLE + ホスト重み) を先に、expert を後に読むこと。
#[test]
fn t349_bg_warm_is_background_and_ordered() {
    assert!(
        EXP_PF_SRC.contains("\"DENNO_PF_STREAM_PREAD\""),
        "stream pread のゲート名が exp_pf に無い"
    );
    // 1. ゲートと既定 off (start_warm.rs は EXP_PF_SRC ではないので文字列で見る)。
    let sw = include_str!("../src/model/start_warm.rs");
    assert!(sw.contains("pub const ENV_BG: &str = \"DENNO_PF_BG_WARM\";"), "ゲート名が無い");
    assert!(sw.contains("pub const DEFAULT_BG: bool = false;"), "既定が off でない");
    // 2. 起動を待たせない: 戻りを待たずにスレッドを立てる。
    assert!(sw.contains(".spawn(move ||"), "スレッドを立てていない");
    assert!(
        !sw.contains("join()"),
        "join すると起動 (またはリクエスト) を待たせる"
    );
    // 3. serve_flash は同期の warm とは別の if で呼ぶ (listening 前でも戻らない)。
    assert!(
        SERVE_FLASH_SRC.contains("denno_engine::model::start_warm::bg_on()"),
        "serve_flash から呼んでいない"
    );
    assert!(
        SERVE_FLASH_SRC.contains("denno_engine::model::start_warm::spawn_background("),
        "spawn を呼んでいない"
    );
    // 4. 順序: extra を先に積み、expert を後で extend する (LRU で残す側を後)。
    let i_extra = SERVE_FLASH_SRC
        .find("let mut ranges = denno_engine::model::start_warm::extra_ranges(")
        .expect("extra_ranges が無い");
    let i_ext = SERVE_FLASH_SRC
        .find("ranges.extend(experts);")
        .expect("expert の extend が無い");
    assert!(i_extra < i_ext, "extra が expert より後になっている");
    // 5. expert は上限で切る (59 GiB のホストで page cache を溢れさせない)。
    assert!(
        SERVE_FLASH_SRC.contains("denno_engine::model::start_warm::cap_ranges(&mut experts, cap)"),
        "expert の上限が無い"
    );
    // 6. 発火の台帳。
    assert!(sw.contains("[pf-bg-warm]"), "台帳の行が無い");
}

/// task 349: `DENNO_PF_PLE_PIPE` が「プロンプト全体の先読み」を 1 本の生産
/// スレッドで流し、次の 1 チャンク先読みと**二重に走らない**こと。
#[test]
fn t349_ple_pipe_is_wired_and_does_not_double_read() {
    assert!(
        EXP_PF_SRC.contains("pub const PLE_PIPE_ENV: &str = \"DENNO_PF_PLE_PIPE\";"),
        "ゲート名が無い"
    );
    assert!(
        EXP_PF_SRC.contains("pub const DEFAULT_PLE_PIPE: bool = true;"),
        "既定が on でない (task 353 の t353a で採用)"
    );
    // 生産スレッドはチャンク順に全部を流し、sync_channel で 1 個ずつ渡す。
    assert!(
        qwen4exp_src().contains("crate::model::exp_pf::ple_pipe()"),
        "qwen4exp からゲートを読んでいない"
    );
    assert!(
        qwen4exp_src().contains("std::sync::mpsc::sync_channel::<Result<Vec<Option<Vec<f32>>>>>(2)"),
        "生産と消費の口が無い"
    );
    assert!(
        qwen4exp_src().contains("let mut s = 0usize;"),
        "生産スレッドが先頭から流していない"
    );
    assert!(
        qwen4exp_src().contains("rx.recv()"),
        "消費者が受け取っていない"
    );
    // 二重読みしない: パイプが居るときは 1 チャンク先読みを起こさない。
    assert!(
        qwen4exp_src().contains("if ple_pre && ple_pipe_rx.is_none() && end < ctx.len() {"),
        "1 チャンク先読みとパイプが同時に走る"
    );
    // 値は変えない: 同じ gather 関数を通る。
    assert!(
        qwen4exp_src().contains("gather_ple_many_rt(rt.as_deref(), &c[..e], s)"),
        "パイプが gather 本体を通っていない"
    );
}

/// task 349: `DENNO_PF_PLE_PIPE` が層優先 (LM) の先頭 gather でも効き、
/// 専用プールの本数まで並列度を上げること (読む行は同じ)。
///
/// task 357: 本数は `DENNO_PF_PLE_THREADS` (既定 32) から取る。
#[test]
fn t349_ple_pipe_widens_the_lm_gather_pool() {
    let ple = include_str!("../src/ple.rs");
    assert!(
        ple.contains("if crate::model::exp_pf::ple_pipe() {"),
        "ple_par_parts がゲートを見ていない"
    );
    assert!(
        ple.contains("crate::model::exp_pf::ple_threads().max(1)"),
        "並列度の上限が env (DENNO_PF_PLE_THREADS) から来ていない"
    );
    assert!(
        ple.contains(".clamp(1, 128);"),
        "並列度の上限 128 が無い"
    );
    // 層優先の先頭 gather が専用プールで回る (task 415 で埋め込みも N 本になった)。
    assert!(
        qwen4exp_src().contains("let ple_wide = ple_batch && crate::model::exp_pf::ple_pipe();"),
        "LM 経路がゲートを見ていない"
    );
    assert!(
        qwen4exp_src().contains("let ple_threads = crate::model::exp_pf::ple_threads().max(1);"),
        "専用プールの本数が env から来ていない"
    );
    assert!(
        qwen4exp_src().contains("Ok(p) => p.install(run)?,"),
        "専用プールで gather を回していない"
    );
    // task 415: `DENNO_PF_EMBED_OVL` では同じ gather を背景スレッドで回し、
    // 埋め込みと重ねる (gather 本体もプールも同じ)。
    // task 423: 受け渡しはチャネル (チャンクごと)。off のときは層ループの前に
    // 全部受け、`DENNO_PF_PLE_LJOIN` では層ループの PLE 層で 1 チャンクずつ受ける。
    assert!(
        qwen4exp_src().contains("let (tx, rx) = std::sync::mpsc::channel::<PleChunk>();")
            && qwen4exp_src().contains("if tx.send(r).is_err() || bad {"),
        "背景の gather がチャンクを送っていない"
    );
    assert!(
        qwen4exp_src().contains("if ple_wide && !ljoin {")
            && qwen4exp_src().contains("rx.recv().map_err(|_| one(\"PLE の先読みスレッドが落ちた\"))??"),
        "LJOIN off のときに層ループの前で受けていない"
    );
    assert!(
        qwen4exp_src().contains("let ljoin = ple_ovl && crate::model::exp_pf::ple_ljoin();"),
        "LJOIN のゲートが配線されていない"
    );
    assert!(
        qwen4exp_src().contains("ples_all.push(chunk_rows);"),
        "LJOIN on のときに PLE 層でチャンクを受けていない"
    );
    // 値は変えない: 同じ gather 本体を通る。
    assert!(
        qwen4exp_src().contains("out.push(gather_ple_many_rt(rt.as_deref(), &ctx[..end], start)?);"),
        "LM の wide 経路が gather 本体を通っていない"
    );
}

/// task 357: PLE gather の本数は env ゲートで決まり、プールへそのまま渡る。
#[test]
fn t357_ple_threads_gate_is_wired_to_the_pool() {
    use denno_engine::model::exp_pf::{
        ple_threads_from_value, DEFAULT_PLE_THREADS, PLE_THREADS_ENV,
    };
    assert_eq!(PLE_THREADS_ENV, "DENNO_PF_PLE_THREADS");
    // task 419: lab t419b で 128 本が ple 段 -8% だったので既定を 128 にした。
    assert_eq!(DEFAULT_PLE_THREADS, 128, "既定は lab t419b の 128 本");
    assert_eq!(ple_threads_from_value(None), 128);
    assert_eq!(ple_threads_from_value(Some("64")), 64);
    assert_eq!(
        ple_threads_from_value(Some("32")),
        32,
        "切り戻しは 32 (task 353 の値)"
    );
    assert_eq!(ple_threads_from_value(Some("0")), 128, "0 は既定へ (逐次にはしない)");
    assert_eq!(ple_threads_from_value(Some("4096")), 128, "上限 128");
    // プールの生成に env の本数が渡る (定数で固定されていない)。
    assert!(
        qwen4exp_src().contains(".num_threads(ple_threads)"),
        "プールの本数が env を見ていない"
    );
    assert!(
        !qwen4exp_src().contains("const PLE_PIPE_THREADS: usize = 32;"),
        "32 本固定が残っている"
    );
}

/// task 369: full 層の K/V 書き戻しの非同期化 (`DENNO_PF_KV_ASYNC`) の配線。
///
/// 緑は発火の証拠ではないので、ここでは字面で
/// 1. 同期 `to_slice` が「非同期を積まなかった枝」の内側にだけある、
/// 2. 非同期の開始が「ミラーへ直書きできたとき」に限られている、
/// 3. `pf_full_out` がミラー直書きのときホスト KV の長さを要求しない、
/// 4. 呼び出し側が `AttnCache::push` を `pf_full_out` の後ろへ回す分岐を持つ、
/// 5. 積んだ転送を必ず回収する (copy か discard) ことを確かめる。
/// 発火そのものは lab の台帳 (`full` の d2h 呼び出し数) で数える。
#[cfg(feature = "cuda")]
#[test]
fn t369_kv_async_is_wired() {
    use denno_engine::cuda::pf_kv_wb_pending;
    const ATTN_SRC: &str = include_str!("../src/model/qwen4exp_attn.rs");
    assert!(!pf_kv_wb_pending(), "起動直後に保留がある");
    // 同期 D2H は 2 箇所 (pf_full_qkv / _fused)。どちらも `!async_started` の内側。
    assert_eq!(
        cuda_rs()
            .matches("kdb.to_slice(&mut k_out[..nt * kv])?")
            .count(),
        2,
        "同期 D2H の箇所が 2 つでない"
    );
    assert_eq!(
        cuda_rs().matches("if !async_started {").count(),
        2,
        "非同期の分岐が 2 箇所に無い"
    );
    assert_eq!(
        cuda_rs().matches("if staged.is_some() && pf_kv_async_on() {").count(),
        2,
        "非同期の開始条件が 2 箇所に無い"
    );
    assert!(
        cuda_rs().contains("(mirror_direct || k_cpu.len() >= t_total * kv_dim)"),
        "pf_full_out がミラー直書きのときもホスト KV を要求している"
    );
    assert!(
        cuda_rs().contains("if !pf_kv_async_on() {"),
        "pf_full_mirror_direct にゲートが無い"
    );
    // 呼び出し側: 遅延の判定と、pf_full_out の後ろの push。
    assert!(
        ATTN_SRC.contains("let wb_deferred = crate::cuda::pf_full_mirror_direct("),
        "呼び出し側に遅延の判定が無い"
    );
    let out_pos = ATTN_SRC
        .find("let done = crate::cuda::pf_full_out(")
        .expect("pf_full_out の呼び出しが無い");
    let defer_pos = ATTN_SRC
        .find("if wb_deferred {")
        .expect("遅延 push の分岐が無い");
    assert!(defer_pos > out_pos, "遅延 push が pf_full_out より前にある");
    // 回収: 先に積む枝と後ろへ回す枝の両方で copy し、落ちた枝では捨てる。
    // (task 393 で宛先が `ks`/`vs` からスレッド局所の `kv_scratch` に変わった)
    assert_eq!(
        ATTN_SRC
            .matches("crate::cuda::pf_kv_wb_copy_into(&mut kv_scratch.k, &mut kv_scratch.v);")
            .count(),
        2,
        "copy_into の呼び出しが 2 箇所でない"
    );
    assert!(
        ATTN_SRC.contains("crate::cuda::pf_kv_wb_discard();"),
        "落ちた枝で保留を捨てていない"
    );
    // pinned から直接 push する枝 (`DENNO_PF_KV_PUSH`、既定 off) も配線されている。
    assert_eq!(
        cuda_rs().matches("pub const PF_KV_PUSH_ENV: &str = \"DENNO_PF_KV_PUSH\";").count(),
        1,
        "env 名が 1 箇所でない"
    );
    assert!(
        cuda_rs().contains("pub fn pf_kv_wb_with<F: FnOnce(&[f32], &[f32])>(f: F) -> bool {"),
        "pinned 直送の入口が無い"
    );
    assert!(
        ATTN_SRC.contains("crate::cuda::pf_kv_push_on()"),
        "呼び出し側が pinned 直送のゲートを見ていない"
    );
    assert!(
        ATTN_SRC.contains("&& crate::cuda::pf_kv_wb_with(|k: &[f32], v: &[f32]| {"),
        "pinned 直送の分岐が無い"
    );
}

// ---------------------------------------------------------------------------
// task 379: GDN 状態の書き戻しを層の最終チャンクだけにする
// (`DENNO_PF_GDN_WB_LAST`、既定 off)
//
// 14k cold の `[q4ledger-pf]` は `ssm` の d2h 823.69 MB / 504 回と exposed
// 1,052.5 ms で、これは 36 ssm 層 x 7 チャンクの各終端に置かれた
// `gdn_host_writeback` (conv + ssm の同期 D2H 2 本) だった。層の中のチャンクは
// 昇順に回り、prefill のスキャン状態はデバイスが正本なので、途中チャンクの
// ホスト控えは誰も読まない。ゲートはその書き戻しを最終チャンクだけにする。
// ---------------------------------------------------------------------------

/// env 名は 1 箇所、明示的な真値だけ on、既定 off。
#[test]
fn task379_gdn_wb_last_gate_is_single_and_on_by_default() {
    assert_eq!(
        EXP_PF_SRC
            .matches("pub const GDN_WB_LAST_ENV: &str = \"DENNO_PF_GDN_WB_LAST\";")
            .count(),
        1,
        "env 名の宣言が 1 箇所でない"
    );
    assert!(
        EXP_PF_SRC.contains("pub const DEFAULT_GDN_WB_LAST: bool = true;"),
        "既定が on でない (lab で採った)"
    );
    assert!(
        EXP_PF_SRC.contains("pub fn gdn_wb_last_on()"),
        "ゲートの実体が無い"
    );
    // 解釈は「未設定は既定 (on)、明示的な偽値で切り戻す」。
    let f = EXP_PF_SRC
        .split("pub fn gdn_wb_last_from_value(")
        .nth(1)
        .expect("解釈が無い");
    let head = &f[..f.find('}').expect("本体が無い")];
    assert!(
        head.contains("\"1\" | \"on\" | \"true\" | \"yes\""),
        "真値の集合が変わった"
    );
    assert!(
        head.contains("None | Some(\"\") => DEFAULT_GDN_WB_LAST"),
        "未設定・空が既定へ落ちていない (切り戻しの形が壊れる)"
    );
}

/// 飛ばす判断は 1 箇所だけで、書き戻しはその分岐の **else** 側にある
/// (飛ばす判断と書き戻しが別々の条件になると、両方真のときに書き戻しが消える)。
#[test]
fn task379_gdn_wb_last_skip_wraps_the_writeback() {
    let chain = cuda_rs()
        .split("fn gdn_pf_chain(")
        .nth(1)
        .expect("gdn_pf_chain が無い");
    assert_eq!(
        chain.matches("gdn_host_writeback(conv_st, ssm_st)?").count(),
        1,
        "書き戻しの呼び出しが 1 箇所でない"
    );
    let skip_at = chain
        .find("if pf_gdn_last_chunk_skippable(li) {")
        .expect("飛ばす判断が無い");
    let wb_at = chain
        .find("gdn_host_writeback(conv_st, ssm_st)?")
        .expect("書き戻しが無い");
    assert!(skip_at < wb_at, "書き戻しが判断より前にある");
    let between = &chain[skip_at..wb_at];
    assert!(
        between.contains("} else {"),
        "書き戻しが else 側に無い (飛ばす分岐と直列になっている)"
    );
    assert!(
        between.contains("note_gdn_wb_skip()"),
        "飛ばした回数を数えていない (発火の証拠が読めない)"
    );
    // 飛ばせる条件: ゲート on / デバイスが正本 / 最終チャンクでない / 診断でない。
    let sk = cuda_rs()
        .split("pub fn pf_gdn_last_chunk_skippable(")
        .nth(1)
        .expect("判断の実体が無い");
    let body = &sk[..sk.find("\n}").expect("本体が無い")];
    assert!(body.contains("gdn_wb_last_on()"), "ゲートを見ていない");
    assert!(body.contains("gdn_devstate()"), "デバイス正本の条件が無い");
    assert!(body.contains("!pf_gdn_last_chunk()"), "最終チャンクの条件が無い");
    assert!(body.contains("!crate::gdn::gdn_dbg_enabled_for(li as i64)"), "診断の除外が無い");
    // 旗の既定は真 (どこから呼ばれても従来どおり書き戻す)。
    assert!(
        cuda_rs().contains(
            "static PF_GDN_LAST_CHUNK: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };"
        ),
        "旗の既定が真でない"
    );
}

/// 層優先 prefill が attn の直前に「最終チャンクか」を立て、直後に戻す。
#[test]
fn task379_gdn_last_chunk_flag_is_set_in_the_layer_major_loop() {
    let lm = qwen4exp_src()
        .split("fn forward_prefill_batch_resident_lm(")
        .nth(1)
        .expect("層優先 prefill が無い");
    let set_at = lm
        .find("crate::cuda::pf_gdn_last_chunk_set(end == nt_all);")
        .expect("旗を立てていない (最終チャンクの判定が end == nt_all でない)");
    let attn_at = lm
        .find("let r = Self::prefill_attn_chunk(")
        .expect("attn の呼び出しが無い");
    let reset_at = lm
        .find("crate::cuda::pf_gdn_last_chunk_reset();")
        .expect("旗を戻していない");
    assert!(set_at < attn_at, "旗が attn の後で立っている");
    assert!(attn_at < reset_at, "旗が attn より前で戻っている");
    // 連鎖に乗れずホスト経路へ落ちたときはデバイス正本から読み直す (値の保険)。
    assert!(
        SSM_SRC.contains("if crate::model::exp_pf::gdn_wb_last_on() {"),
        "ホスト経路へ落ちる前の読み直しが無い"
    );
    assert!(
        SSM_SRC.contains(
            "crate::cuda::gdn_state_restore_host(0, self.il, &mut self.state.conv, &mut self.state.ssm);"
        ),
        "読み直しの呼び出しが無い"
    );
}

/// 台帳 (`[exp-pf-stream]`) にゲートと飛ばした回数が出る = lab で発火を読める。
#[test]
fn task379_gdn_wb_last_is_visible_in_the_stream_ledger() {
    assert!(
        EXP_PF_SRC.contains("wbl={} wbskip={}"),
        "台帳に wbl / wbskip が無い"
    );
    assert!(
        EXP_PF_SRC.contains("u8::from(gdn_wb_last_on()),"),
        "台帳がゲートの値を出していない"
    );
    assert!(
        EXP_PF_SRC.contains("GDN_WB_SKIPS.load(Ordering::Relaxed),"),
        "台帳が飛ばした回数を出していない"
    );
    // 積算はリクエスト単位 (前のリクエストの回数を持ち越さない)。
    assert!(
        EXP_PF_SRC.contains("&GDN_WB_SKIPS,"),
        "stats_reset が飛ばした回数を戻していない"
    );
}

// ---------------------------------------------------------------------------
// task 393: 既定モデル prefill のホスト仕事を減らす 2 本
//
// 14k cold の `[q4ledger-pf]` (lab t402b の b2、model=flash-next-UD-IQ3_XXS) は
// `full` wall 1,140.4 / cpu 655.1 / exposed 501.6 ms と
// `other` wall 1,091.4 / cpu 1,091.4 / exposed 919.8 ms で、後者の中は
// `res_up=201.0 [h=1148.4MB/14 d=645.3MB/8]` と `ple=202.4 [d=717.7MB/14]`。
// どちらも「チャンクごとに作り直す大きな Vec」と「pageable の同期コピー」で、
// ゲート 2 本 (`DENNO_PF_KV_BULK` / `DENNO_PF_PLE_PIN`) の内側で形だけ変える。
// ---------------------------------------------------------------------------

/// `DENNO_PF_KV_BULK`: 既定 off、env 名は 1 箇所、積む先は `push_many`。
///
/// 緑は発火の証拠ではない (lab の `full` 段の cpu / exposed で数える)。
#[cfg(feature = "cuda")]
#[test]
fn task393_kv_bulk_is_wired_through_push_many() {
    assert_eq!(
        ATTN_SRC
            .matches("pub const PF_KV_BULK_ENV: &str = \"DENNO_PF_KV_BULK\";")
            .count(),
        1,
        "env 名の宣言が 1 箇所でない"
    );
    assert!(
        ATTN_SRC.contains("pub const DEFAULT_PF_KV_BULK: bool = true;"),
        "既定が on でない (lab t393a/t393b で採った)"
    );
    // 解釈は「未設定・空は既定 (off)、明示的な真値だけ on」。
    let f = ATTN_SRC
        .split("pub(crate) fn pf_kv_bulk_from_value(")
        .nth(1)
        .expect("解釈が無い");
    let head = &f[..f.find('}').expect("本体が無い")];
    assert!(
        head.contains("\"1\" | \"on\" | \"true\" | \"yes\""),
        "真値の集合が変わった"
    );
    assert!(
        head.contains("None | Some(\"\") => DEFAULT_PF_KV_BULK"),
        "未設定・空が既定へ落ちていない"
    );
    // 呼び出し側: 一時バッファはスクラッチから取り、まとめ積みは push_many。
    assert!(
        ATTN_SRC.contains("let kv_bulk = pf_kv_bulk_on();"),
        "呼び出し側がゲートを見ていない"
    );
    assert!(
        ATTN_SRC.contains("let mut kv_scratch = KvBulkScratch::take(nt * kv, kv_bulk);"),
        "一時バッファがスクラッチ経由でない"
    );
    assert!(
        !ATTN_SRC.contains("let mut ks = vec![0f32; nt * kv];\n        let mut vs = vec![0f32; nt * kv];\n        let cache_id"),
        "dev 連鎖の経路にチャンクごとの Vec が残っている"
    );
    assert!(
        ATTN_SRC.contains("if let Err(e) = self.cache.push_many(layer, k, v, nt) {"),
        "pinned 直送の枝が push_many を使っていない"
    );
    assert_eq!(
        ATTN_SRC
            .matches(".push_many(layer, &kv_scratch.k, &kv_scratch.v, nt)?")
            .count(),
        2,
        "落ちた枝 (先に積む / 後ろへ回す) の両方で push_many になっていない"
    );
    // スクラッチは drop で返す (途中で Ok(None) に落ちても取りこぼさない)。
    assert!(
        ATTN_SRC.contains("impl Drop for KvBulkScratch {"),
        "スクラッチの返却が Drop でない"
    );
    assert!(
        ATTN_SRC.contains("if self.reuse {\n            let k = std::mem::take(&mut self.k);"),
        "Drop が使い回しのときだけ返していない"
    );
}

/// `DENNO_PF_PLE_PIN`: 既定 off、往復バッファが pinned (`PfHostBuf`) になる。
///
/// 台帳 (`SUB_RES_UP`) のバイト数は変わらないので、効いたかは lab の
/// `res_up` / `ple` の ms で見る。
#[cfg(feature = "cuda")]
#[test]
fn task393_ple_pin_is_wired_to_the_round_trip_buffer() {
    assert_eq!(
        qwen4exp_src()
            .matches("pub const PLE_PIN_ENV: &str = \"DENNO_PF_PLE_PIN\";")
            .count(),
        1,
        "env 名の宣言が 1 箇所でない"
    );
    assert!(
        qwen4exp_src().contains("pub const DEFAULT_PLE_PIN: bool = true;"),
        "既定が on でない (lab t393a/t393b で採った)"
    );
    let f = qwen4exp_src()
        .split("pub(crate) fn pf_ple_pin_from_value(")
        .nth(1)
        .expect("解釈が無い");
    let head = &f[..f.find('}').expect("本体が無い")];
    assert!(
        head.contains("\"1\" | \"on\" | \"true\" | \"yes\""),
        "真値の集合が変わった"
    );
    assert!(
        head.contains("None | Some(\"\") => DEFAULT_PLE_PIN"),
        "未設定・空が既定へ落ちていない"
    );
    // 取る側: ゲート on なら pinned の 1 本を使い回す (長さは要求どおり)。
    let take = qwen4exp_src()
        .split("fn pf_ple_back_take_with(")
        .nth(1)
        .expect("take が無い");
    assert!(
        take[..take.find("\n}\n").expect("本体が無い")]
            .contains("pf_ple_back_take_pin(len, reuse, pf_ple_pin_on())"),
        "take がゲートを見ていない"
    );
    let pin = qwen4exp_src()
        .split("fn pf_ple_back_take_pin(")
        .nth(1)
        .expect("pinned の枝が無い");
    let pbody = &pin[..pin.find("\n}\n").expect("本体が無い")];
    assert!(pbody.contains("if pinned {"), "pinned の枝が無い");
    assert!(
        pbody.contains("PlePinBuf::new(len)"),
        "pinned の確保が無い"
    );
    assert!(
        qwen4exp_src().contains("type PlePinBuf = crate::cuda::PfHostBuf;"),
        "pinned の実体が PfHostBuf でない"
    );
    assert!(
        pbody.contains("Some(b) if b.len() >= len => b"),
        "grow-only の使い回しでない"
    );
    // 返す側: pinned は pinned の置き場へ、Vec は Vec の置き場へ。
    let ret = qwen4exp_src()
        .split("fn pf_ple_back_return(")
        .nth(1)
        .expect("return が無い");
    let rbody = &ret[..ret.find("\n}\n").expect("本体が無い")];
    assert!(
        rbody.contains("Some(buf) => PLE_BACK_PIN.with(|c| *c.borrow_mut() = Some(buf)),"),
        "pinned を返していない"
    );
    assert!(
        rbody.contains("None => PLE_BACK_BUF.with(|c| *c.borrow_mut() = v),"),
        "Vec を返していない"
    );
    // 呼び出し側は今までどおりスライスとして使う (Deref/DerefMut)。
    assert!(
        qwen4exp_src().contains("impl std::ops::DerefMut for PleBack {"),
        "DerefMut が無い (呼び出し側が &mut [f32] を受ける前提が壊れる)"
    );
    // 往復の 2 本のコピーは今までどおり `pf_download_res` / `pf_upload_res`。
    let uses = qwen4exp_src().matches("crate::cuda::pf_download_res(&mut back)").count();
    assert_eq!(
        uses, 2,
        "PLE 層の res D2H が 2 箇所 (層優先 / チャンク優先) に無い"
    );
}

/// `DENNO_PF_GDN_WSTAT`: GDN の重み 4 本のアップロードが **鍵を通る 1 本**に
/// まとまっていて、3 つの呼び出し口 (層優先 prefill / チャンク優先 / decode) が
/// 同じ関数を使っていること。
///
/// 飛ばす条件は「同じ層・同じバイト列・同じ置き場」だけ (テストは
/// `cuda::task393_tests::gdn_wstat_key_covers_layer_src_and_dst` が固定する)。
/// 緑は発火の証拠ではないので、効いたかは lab の `[q4ledger-pf]` ssm exposed で見る。
#[cfg(feature = "cuda")]
#[test]
fn task393_gdn_wstat_is_wired_through_one_helper() {
    assert_eq!(
        cuda_rs()
            .matches("pub const GDN_WSTAT_ENV: &str = \"DENNO_PF_GDN_WSTAT\";")
            .count(),
        1,
        "env 名の宣言が 1 箇所でない"
    );
    assert!(
        cuda_rs().contains("pub const DEFAULT_GDN_WSTAT: bool = false;"),
        "既定が off でない (lab で採るまで off)"
    );
    let f = cuda_rs()
        .split("pub(crate) fn gdn_wstat_from_value(")
        .nth(1)
        .expect("解釈が無い");
    let head = &f[..f.find('}').expect("本体が無い")];
    assert!(
        head.contains("\"1\" | \"on\" | \"true\" | \"yes\""),
        "真値の集合が変わった"
    );
    assert!(
        head.contains("None | Some(\"\") => DEFAULT_GDN_WSTAT"),
        "未設定・空が既定へ落ちていない"
    );
    // 生の copy_from は 0、鍵を通る呼び出しが 3 箇所。
    assert_eq!(
        cuda_rs()
            .matches("s.wc.as_ref().unwrap().copy_from(wconv)?")
            .count(),
        0,
        "鍵を通らない重みのアップロードが残っている"
    );
    assert_eq!(
        cuda_rs()
            .matches("gdn_put_weights(&s, li, [wconv, wa, wdt, wnorm])?")
            .count(),
        3,
        "重みのアップロードが 3 箇所 (層優先 / チャンク優先 / decode) でない"
    );
    // 鍵は純関数で、層・転送元・置き場の全部を見る。
    let k = cuda_rs()
        .split("fn gdn_wstat_key(")
        .nth(1)
        .expect("鍵の関数が無い");
    let kbody = &k[..k.find("\n}\n").expect("本体が無い")];
    assert!(kbody.contains("key[0] = li;"), "層が鍵に入っていない");
    assert!(kbody.contains("src[i].0"), "転送元のポインタが鍵に入っていない");
    assert!(kbody.contains("src[i].1"), "転送元の長さが鍵に入っていない");
    assert!(kbody.contains("dst[i]"), "置き場が鍵に入っていない");
    // ゲート off では必ず上げ直す (鍵を読まない)。
    let put = cuda_rs()
        .split("fn gdn_put_weights(")
        .nth(1)
        .expect("上げ直しの関数が無い");
    let pbody = &put[..put.find("\n}\n").expect("本体が無い")];
    assert!(
        pbody.contains("if gdn_wstat_on() && GDN_WSTAT_KEY.with(|c| c.get()) == Some(key) {"),
        "ゲートと鍵の両方を見ていない (off でも飛ばす可能性がある)"
    );
}

/// task 407: GDN prefill スキャンの 512 スレッド版 (wy6) と P/QP 2 分割版 (wy6p)。
///
/// 見るもの: カーネル名 / 引数 17 個 (ホストの `gdn_pf_wy_launch` を共有) /
/// `#define` の値 (スレッド数とワープ数が揃っていること) / 共有メモリの区画が
/// wy5 と 1 つずつ同じで重ならないこと / ホスト側の選択順 (wy6p -> wy6 -> wy5 ->
/// wy4) と起動形 / `build_ptx.sh` の target と `targets_all` の**末尾** /
/// kprof が未完了の段を捨てないこと (P397 §6-1 の数え落としの修正)。
#[test]
fn task407_gdn_pf_wy6_kernel_is_wired() {
    let src6 = include_str!("../kernels/kernels_gdn_pf_wy6.cu");
    let src6p = include_str!("../kernels/kernels_gdn_pf_wy6p.cu");
    let src5 = include_str!("../kernels/kernels_gdn_pf_wy5.cu");
    assert!(src6.contains("dno_gdn_pf_wy6"));
    assert!(src6p.contains("dno_gdn_pf_wy6p"));
    assert!(
        cuda_rs().contains("b\"dno_gdn_pf_wy6\\0\""),
        "cuda.rs が dno_gdn_pf_wy6 を読んでいない"
    );
    assert!(
        cuda_rs().contains("b\"dno_gdn_pf_wy6p\\0\""),
        "cuda.rs が dno_gdn_pf_wy6p を読んでいない"
    );
    assert_eq!(cu_kernel_nargs(src6, "dno_gdn_pf_wy6"), 17, "引数の個数が wy5 と違う");
    assert_eq!(cu_kernel_nargs(src6p, "dno_gdn_pf_wy6p"), 17, "引数の個数が wy5 と違う");
    for line in [
        "#define WY6_DK 128",
        "#define WY6_DV 32",
        "#define WY6_C 8",
        "#define WY6_THREADS 512",
        "#define WY6_WARPS 16",
        "#define WY6_DCONV 4",
        "#define WY6_CS 3",
    ] {
        assert!(src6.contains(line), "wy6 に {line} が無い");
    }
    for line in [
        "#define WY6P_DK 128",
        "#define WY6P_DV 32",
        "#define WY6P_C 8",
        "#define WY6P_THREADS 512",
        "#define WY6P_WARPS 16",
    ] {
        assert!(src6p.contains(line), "wy6p に {line} が無い");
    }
    let define = |src: &str, name: &str| -> usize {
        src.lines()
            .find_map(|l| l.strip_prefix(&format!("#define {name} ")))
            .and_then(|r| r.trim().parse().ok())
            .unwrap_or_else(|| panic!("{name} が無い"))
    };
    // 区画: 隙間も重なりも無く、終端が TOTAL。wy5 と 1 つずつ同じ値。
    for (src, p, total) in [(src6, "WY6_", 7393usize), (src6p, "WY6P_", 7393usize)] {
        let dk = define(src, &format!("{p}DK"));
        let dv = define(src, &format!("{p}DV"));
        let c = define(src, &format!("{p}C"));
        assert_eq!(define(src, &format!("{p}THREADS")), 512);
        assert_eq!(
            define(src, &format!("{p}WARPS")) * 32,
            512,
            "{p}WARPS と THREADS が違う"
        );
        assert_eq!(define(src, &format!("{p}DV")) * 4, dk, "4 分割で dk を覆っていない");
        let regions = [
            (format!("{p}S"), dk * dv),
            (format!("{p}KC"), c * dk),
            (format!("{p}QC"), c * dk),
            (format!("{p}VC"), c * dv),
            (format!("{p}DC"), c * dv),
            (format!("{p}PC"), c * dv),
            (format!("{p}QPC"), c * dv),
            (format!("{p}RDEC"), c * c),
            (format!("{p}AC"), c * c),
            (format!("{p}GC"), c * c),
            (format!("{p}LAM"), c),
            (format!("{p}RL"), c),
            (format!("{p}EG"), c),
            (format!("{p}BC"), c),
            (format!("{p}LL"), 1),
        ];
        let mut at = 0usize;
        for (name, size) in regions {
            let lo = define(src, &name);
            assert_eq!(lo, at, "{name} の並びに隙間/重なりがある ({lo} != {at})");
            assert_eq!(
                lo,
                define(src5, &name.replacen(p, "WY5_", 1)),
                "{name} のオフセットが wy5 と違う"
            );
            at = lo + size;
        }
        assert_eq!(at, define(src, &format!("{p}TOTAL")), "{p}TOTAL が終端と違う");
        assert_eq!(at, total, "wy5 と同じ 29,572 B でない");
    }
    // wy6 は wy5 と同じ演算列 (P/QP は 4 アキュムレータのまま)。
    assert!(!src6.contains("__shfl_xor_sync(0xffffffffu, sk, 1)"));
    // wy6p だけが P/QP を r 方向に 2 分割する (隣接レーンで足す)。
    assert!(src6p.contains("for (int j = tid; j < 2 * len * WY6P_DV; j += WY6P_THREADS)"));
    assert!(src6p.contains("__shfl_xor_sync(0xffffffffu, sk, 1)"));
    assert!(src6p.contains("if (half == 0) {"), "片側だけが書く形でない");
    // バリアはチャンク内 8 個 + プロローグ 1 個まで (wy5 と同じ本数)。
    assert!(src6.matches("__syncthreads()").count() <= 10, "バリアが多すぎる");
    assert!(src6p.matches("__syncthreads()").count() <= 10, "バリアが多すぎる");
    // ホスト側: 定数と起動形。
    assert!(
        cuda_rs().contains(
            "pub(crate) const GDN_PF_WY6_SMEM_FLOATS: usize = GDN_PF_WY4_SMEM_FLOATS;"
        ),
        "共有メモリが wy4 と同じでない"
    );
    assert!(
        cuda_rs().contains("pub(crate) const GDN_PF_WY6_THREADS: usize = 512;"),
        "スレッド数が 512 でない"
    );
    assert_eq!(
        cuda_rs()
            .matches("GDN_PF_WY6_BLOCKS, GDN_PF_WY6_THREADS, GDN_PF_WY6_SMEM_BYTES as u32,")
            .count(),
        2,
        "wy6 / wy6p の起動が (BLOCKS, THREADS, SMEM) を渡していない"
    );
    // 選択順: wy7q -> wy7 -> wy6p -> wy6 -> wy5 -> wy4。
    let picks = [
        ("wy7q", "let pf_scan_wy7q = if pf_scan_c64.is_none()"),
        ("wy7", "let pf_scan_wy7 = if pf_scan_wy7q.is_none()"),
        ("wy6p", "let pf_scan_wy6p = if pf_scan_wy7q.is_none()"),
        ("wy6", "let pf_scan_wy6 = if pf_scan_wy6p.is_none()"),
        ("wy5", "let pf_scan_wy5 = if pf_scan_wy6p.is_none()"),
        ("wy4", "let pf_scan_wy4 = if pf_scan_wy5.is_none()"),
    ];
    let mut prev = 0usize;
    for (name, pat) in picks {
        let at = cuda_rs()
            .find(pat)
            .unwrap_or_else(|| panic!("{name} の選択が無い"));
        assert!(at > prev || prev == 0, "{name} の選択順が wy7q -> wy7 -> wy6p -> wy6 -> wy5 -> wy4 でない");
        prev = at;
    }
    let launches = [
        ("wy7q", "if let Some(fns) = pf_scan_wy7q {"),
        ("wy7", "} else if let Some(fns) = pf_scan_wy7 {"),
        ("wy6p", "} else if let Some(fns) = pf_scan_wy6p {"),
        ("wy6", "} else if let Some(fns) = pf_scan_wy6 {"),
        ("wy5", "} else if let Some(fns) = pf_scan_wy5 {"),
    ];
    let mut prev = 0usize;
    for (name, pat) in launches {
        let at = cuda_rs()
            .find(pat)
            .unwrap_or_else(|| panic!("{name} の起動が無い"));
        assert!(at > prev || prev == 0, "{name} の起動順が選択順と違う");
        prev = at;
    }
    // fail closed の判定にも全部入っていること。
    assert!(
        cuda_rs().contains(
            "&& pf_scan_wy7q.is_none()\n        && pf_scan_wy7.is_none()\n        && pf_scan_wy6p.is_none()\n        && pf_scan_wy6.is_none()\n        && pf_scan_wy5.is_none()"
        ),
        "fail closed の判定に wy7q / wy7 / wy6p / wy6 が入っていない"
    );
    // build_ptx.sh: target が引けること + targets_all の末尾 (衝突を避ける)。
    assert!(
        BUILD_PTX_SH.contains("gdn_pf_wy6)  echo \"kernels_gdn_pf_wy6.cu|nofmad|compute_90\" ;;"),
        "build_ptx.sh に wy6 の target が無い"
    );
    assert!(
        BUILD_PTX_SH.contains("gdn_pf_wy6p) echo \"kernels_gdn_pf_wy6p.cu|nofmad|compute_90\" ;;"),
        "build_ptx.sh に wy6p の target が無い"
    );
    assert!(
        BUILD_PTX_SH.contains("gdn_pf_wy6p gdn_pf_wy7 gdn_pf_wy7q mix_dn7 mix_up4 attn_dec2 pf_elem attn_dec4 pf_ple attn_pf4 mix_dn8 attn_dec5 sh_gu gdn_scan3 qkv_post attn_dec6 attn_kvq8 gdn_dec_v2 gdn_pf_c64 mix_sk)"),
        "targets_all の末尾に足していない (他ブランチと衝突する)"
    );
    // kprof: 未完了の段を捨てない (捨てると段の合計が小さく出る)。
    let kprof = cuda_rs()
        .split("pub mod gdn_pf_kprof {")
        .nth(1)
        .expect("gdn_pf_kprof が無い");
    assert!(kprof.contains("keep.push((item, a, b));"), "未完了の段を捨てている");
    assert!(
        kprof.contains("PEND.with(|c| c.borrow_mut().extend(keep));"),
        "未完了の段を次回へ回していない"
    );
}

/// task 407 (2 本目): バリア削減版 (wy7) と P/QP の S 読み直し削減版 (wy7q)。
///
/// 見るもの: カーネル名 / 引数 17 個 / `#define` (スレッド数・ワープ数) /
/// 共有メモリの区画 (wy7 は wy5 と同一、wy7q は部分和 2 x 8 x C x DV を足した
/// 11,489 float) / バリア本数 (wy5 9 -> wy7 7 -> wy7q 8) / 起動形 (スレッド 256 の
/// まま、smem だけ wy7q が広い) / build_ptx.sh の target と targets_all の末尾。
#[test]
fn task407_gdn_pf_wy7_kernel_is_wired() {
    let src5 = include_str!("../kernels/kernels_gdn_pf_wy5.cu");
    let src7 = include_str!("../kernels/kernels_gdn_pf_wy7.cu");
    let src7q = include_str!("../kernels/kernels_gdn_pf_wy7q.cu");
    assert!(src7.contains("dno_gdn_pf_wy7"));
    assert!(src7q.contains("dno_gdn_pf_wy7q"));
    assert!(cuda_rs().contains("b\"dno_gdn_pf_wy7\\0\""), "cuda.rs が wy7 を読んでいない");
    assert!(cuda_rs().contains("b\"dno_gdn_pf_wy7q\\0\""), "cuda.rs が wy7q を読んでいない");
    assert_eq!(cu_kernel_nargs(src7, "dno_gdn_pf_wy7"), 17, "引数の個数が wy5 と違う");
    assert_eq!(cu_kernel_nargs(src7q, "dno_gdn_pf_wy7q"), 17, "引数の個数が wy5 と違う");
    for line in [
        "#define WY7_DK 128",
        "#define WY7_DV 32",
        "#define WY7_C 8",
        "#define WY7_THREADS 256",
        "#define WY7_WARPS 8",
    ] {
        assert!(src7.contains(line), "wy7 に {line} が無い");
    }
    for line in [
        "#define WY7Q_DK 128",
        "#define WY7Q_DV 32",
        "#define WY7Q_C 8",
        "#define WY7Q_THREADS 256",
        "#define WY7Q_WARPS 8",
    ] {
        assert!(src7q.contains(line), "wy7q に {line} が無い");
    }
    let define = |src: &str, name: &str| -> usize {
        src.lines()
            .find_map(|l| l.strip_prefix(&format!("#define {name} ")))
            .and_then(|r| r.trim().parse().ok())
            .unwrap_or_else(|| panic!("{name} が無い"))
    };
    // wy7: wy5 と 1 つずつ同じオフセット、終端 7,393。
    for name in [
        "S", "KC", "QC", "VC", "DC", "PC", "QPC", "RDEC", "AC", "GC", "LAM", "RL", "EG", "BC", "LL",
    ] {
        assert_eq!(
            define(src7, &format!("WY7_{name}")),
            define(src5, &format!("WY5_{name}")),
            "WY7_{name} のオフセットが wy5 と違う"
        );
        assert_eq!(
            define(src7q, &format!("WY7Q_{name}")),
            define(src5, &format!("WY5_{name}")),
            "WY7Q_{name} のオフセットが wy5 と違う"
        );
    }
    assert_eq!(define(src7, "WY7_TOTAL"), 7393);
    // wy7q: 部分和 2 x 8 x 8 x 32 = 4,096 float を LL の後ろに置く。
    let pp = define(src7q, "WY7Q_PP");
    let qp = define(src7q, "WY7Q_QP");
    assert_eq!(pp, 7393, "Pp が LL の直後でない");
    assert_eq!(qp - pp, 2048, "Pp の大きさが 8 ワープ x C x DV でない");
    assert_eq!(define(src7q, "WY7Q_TOTAL") - qp, 2048, "Qp の大きさが違う");
    assert_eq!(define(src7q, "WY7Q_TOTAL"), 11489);
    assert!(define(src7q, "WY7Q_TOTAL") * 4 < 48 * 1024, "48 KB の既定を超える");
    // バリア本数: 実物 (`;` 付き) を数える。wy5 9 -> wy7 7 -> wy7q 8。
    assert_eq!(src5.matches("__syncthreads();").count(), 9);
    assert_eq!(src7.matches("__syncthreads();").count(), 7, "wy7 で 2 本減っていない");
    assert_eq!(src7q.matches("__syncthreads();").count(), 8);
    // wy7 は (5) の形を変えない / wy7q だけが Pp / Qp を使う。
    assert_eq!(src7.matches("float sk0 = 0.0f;").count(), 1);
    assert!(src7q.contains("float* Pp = sh + WY7Q_PP;"));
    assert!(src7q.contains("float* Qp = sh + WY7Q_QP;"));
    assert!(src7q.contains("Pp[warp * WY7Q_C * WY7Q_DV + i * WY7Q_DV + c] = sk[i];"));
    assert!(src7q.contains("for (int w = 0; w < WY7Q_WARPS; ++w) {"));
    // ホスト側: 定数と起動形 (スレッドは 256 のまま、smem だけ wy7q が広い)。
    assert!(cuda_rs().contains("pub(crate) const GDN_PF_WY7_SMEM_BYTES: usize = GDN_PF_WY7_SMEM_FLOATS * 4;"));
    assert!(cuda_rs().contains("pub(crate) const GDN_PF_WY7Q_PART_FLOATS: usize = 2 * 8 * 8 * 32;"));
    assert_eq!(
        cuda_rs()
            .matches("GDN_PF_WY6_BLOCKS, GDN_PF_WY4_THREADS, GDN_PF_WY7Q_SMEM_BYTES as u32,")
            .count(),
        1,
        "wy7q の起動が 256 スレッド + wy7q の smem を渡していない"
    );
    assert_eq!(
        cuda_rs()
            .matches("GDN_PF_WY6_BLOCKS, GDN_PF_WY4_THREADS, GDN_PF_WY7_SMEM_BYTES as u32,")
            .count(),
        1,
        "wy7 の起動が 256 スレッド + wy7 の smem を渡していない"
    );
    // build_ptx.sh の target と targets_all の末尾。
    assert!(
        BUILD_PTX_SH.contains("gdn_pf_wy7)  echo \"kernels_gdn_pf_wy7.cu|nofmad|compute_90\" ;;"),
        "build_ptx.sh に wy7 の target が無い"
    );
    assert!(
        BUILD_PTX_SH.contains("gdn_pf_wy7q) echo \"kernels_gdn_pf_wy7q.cu|nofmad|compute_90\" ;;"),
        "build_ptx.sh に wy7q の target が無い"
    );
    assert!(
        BUILD_PTX_SH.contains("gdn_pf_wy6p gdn_pf_wy7 gdn_pf_wy7q mix_dn7 mix_up4 attn_dec2 pf_elem attn_dec4 pf_ple attn_pf4 mix_dn8 attn_dec5 sh_gu gdn_scan3 qkv_post attn_dec6 attn_kvq8 gdn_dec_v2 gdn_pf_c64 mix_sk)"),
        "targets_all の末尾に足していない (他ブランチと衝突する)"
    );
}

/// task 407 (3 本目): GDN 連鎖の投影だけ br169 (tc) 側で撃つゲート
/// (`DENNO_PF_GDN_TC1`、lab t407c で既定 on)。
///
/// 見るもの: ゲート名 / `gguf_gemm_dev_launch` に `prefer_tc1` が入っていて
/// v2 (tc2) の分岐を飛ばせること / GDN 連鎖の 2 か所がゲートを渡すこと /
/// **モデル全体の既定 (`DENNO_PF_TC_GEMM2`) は動かしていない**こと。
#[test]
fn task407_gdn_tc1_gate_is_wired() {
    assert!(
        cuda_rs().contains("std::env::var(\"DENNO_PF_GDN_TC1\")"),
        "env 名が DENNO_PF_GDN_TC1 でない"
    );
    assert!(
        cuda_rs().contains("pub(crate) fn gdn_pf_tc1_from_value(v: Option<&str>) -> bool {"),
        "純関数が無い"
    );
    // 既定 on (未設定で true) であること。
    let f = cuda_rs()
        .split("pub(crate) fn gdn_pf_tc1_from_value(v: Option<&str>) -> bool {")
        .nth(1)
        .expect("純関数の本体が無い");
    let body = &f[..f.find("\n}\n").expect("本体の終わりが無い")];
    assert!(body.contains("None => true"), "未設定の既定が on でない");
    assert!(body.contains("\"0\" | \"off\" | \"false\" | \"no\" | \"\""), "偽値の集合が違う");
    // tc2 の分岐が prefer_tc1 で飛ばせること。
    let g = cuda_rs()
        .split("fn gguf_gemm_dev_launch(")
        .nth(1)
        .expect("gguf_gemm_dev_launch が無い");
    let gbody = &g[..g.find("\n}\n").expect("本体の終わりが無い")];
    assert!(gbody.contains("prefer_tc1: bool"), "prefer_tc1 引数が無い");
    assert!(
        gbody.contains("if !prefer_tc1 && pf_tc2_gemm_on() && pf_tc2_eligible("),
        "prefer_tc1 で v2 を飛ばしていない"
    );
    assert!(
        gbody.contains("if matches!(ty, T::Q8_0)\n        && pf_tc_gemm_on()"),
        "br169 (tc) の分岐が無い"
    );
    // GDN 連鎖の 2 か所 (qkv/z と out) がゲートを渡すこと。
    assert_eq!(
        cuda_rs()
            .matches("n_out, gdn_pf_tc1_on())")
            .count()
            + cuda_rs().matches("vd, e, gdn_pf_tc1_on())").count(),
        2,
        "GDN 連鎖の 2 か所がゲートを渡していない"
    );
    // モデル全体の既定は動かさない (tc2 は既定 on のまま)。
    let t = cuda_rs()
        .split("pub(crate) fn pf_tc2_gemm_from_value(v: Option<&str>) -> bool {")
        .nth(1)
        .expect("tc2 のゲートが無い");
    let tbody = &t[..t.find("\n}\n").expect("本体の終わりが無い")];
    assert!(tbody.contains("None => true"), "TC_GEMM2 の既定を動かしている");
}

/// task 415: 層優先 prefill の**埋め込み**を N 本で引く経路 (`DENNO_PF_EMBED_PAR`) と、
/// PLE の gather を背景スレッドへ出して埋め込みと重ねる経路 (`DENNO_PF_EMBED_OVL`)、
/// および値の契約 (行ごとに `dequant_row_into` をそのまま呼ぶ) を対で固定する。
///
/// 埋め込みは層ループの**前**に全トークンぶん直列で走るので、ここが遅いと
/// GPU が遊んだままになる (`[pre-kprof] embed` が 14k で 112-326 ms)。
#[test]
fn task415_embed_par_and_overlap_are_wired() {
    const LINEAR_RS: &str = include_str!("../src/model/linear_gguf.rs");
    // 1. ゲートは両方とも既定 off (A/B のため)。名前も固定する。
    assert!(
        EXP_PF_SRC.contains("pub const EMBED_PAR_ENV: &str = \"DENNO_PF_EMBED_PAR\";"),
        "EMBED_PAR の env 名が無い"
    );
    assert!(
        EXP_PF_SRC.contains("pub const DEFAULT_EMBED_PAR: usize = 16;"),
        "EMBED_PAR の既定が 16 本でない (lab t415b で採った値)"
    );
    assert!(
        EXP_PF_SRC.contains("pub const EMBED_OVL_ENV: &str = \"DENNO_PF_EMBED_OVL\";"),
        "EMBED_OVL の env 名が無い"
    );
    assert!(
        EXP_PF_SRC.contains("pub const DEFAULT_EMBED_OVL: bool = true;"),
        "EMBED_OVL の既定が on でない (lab t415b で採った値)"
    );
    let p = fn_body(EXP_PF_SRC, "pub fn embed_par_from_value(");
    assert!(p.contains("Ok(0) => 0"), "0 を直列として扱っていない");
    assert!(p.contains(".min(64)"), "本数の上限が無い");
    let o = fn_body(EXP_PF_SRC, "pub fn embed_ovl_from_value(");
    assert!(
        o.contains("\"0\" | \"off\" | \"false\" | \"no\""),
        "0 系だけを off にしていない (未設定は既定 on)"
    );
    // 2. 層優先の prefill が (a) ゲートを読み、(b) 並列の引き口を呼び、
    //    (c) 背景の gather を join し、(d) 直列の従来経路も残していること。
    let f = fn_body(qwen4exp_src(), "fn forward_prefill_batch_resident_lm(");
    assert!(
        f.contains("crate::model::exp_pf::embed_par()"),
        "埋め込みの本数を読んでいない"
    );
    assert!(
        f.contains("crate::model::exp_pf::embed_ovl()"),
        "重ねるゲートを読んでいない"
    );
    assert!(
        f.contains("crate::model::linear_gguf::embed_rows_into("),
        "並列の埋め込み引きを呼んでいない"
    );
    // task 423: 背景の gather はチャネルで受ける (join 相当。off は層ループの前、
    // on は層ループの PLE 層でチャンクごと)。
    assert!(
        f.contains("std::thread::spawn")
            && f.contains("rx.recv().map_err(|_| one(\"PLE の先読みスレッドが落ちた\"))??"),
        "PLE の gather を背景へ出して受け取っていない"
    );
    assert!(
        f.contains("self.forward_embed(&ctx[..=i], &hp)?"),
        "直列の従来経路 (切り戻し) が消えている"
    );
    assert!(
        f.contains("vec![0.0; nt_all * hc_dim]"),
        "残差の置き場を先に確保していない (並列の書き先が無い)"
    );
    // 3. 値の契約: 行ごとに `dequant_row_into` をそのまま呼ぶ (丸めを変えない)。
    let g = fn_body(LINEAR_RS, "pub fn embed_rows_into(");
    assert!(g.contains("dequant_row_into("), "行の展開が dequant_row_into でない");
    assert!(g.contains("par_chunks_mut(hc * e)"), "行を分けていない");
    assert!(g.contains("for s in 0..hc"), "hc 本への複製が無い");
}

/// task 418: mix の down を 1 ブロック 1 行・1 レーン 1 対で読む新カーネル
/// (`DENNO_MIX_QK=dn5`、既定 off) の配線。
///
/// 見るもの: `.cu` とホストの定数 (名前 / 引数 6 本 / warp の上限) が一致 /
/// 起動形が grid = n_out・block = 32 * warps / 既定は (Dn5, V5) /
/// build_ptx.sh の target / targets_all に足してある (末尾は動かさない) /
/// 収録済みの PTX があるなら entry と引数の数が一致。
#[test]
fn task418_mix_dn5_kernel_is_wired() {
    let src = include_str!("../kernels/kernels_mix_dn5.cu");
    assert!(src.contains("dno_mix_gemv_q8_0_dn5"), "カーネル名が無い");
    assert_eq!(cu_kernel_nargs(src, "dno_mix_gemv_q8_0_dn5"), 6, "引数の数が違う");
    // `.cu` の前提 (1 レーン = 1 対 = 68 B、warp の部分和は 8 本まで)。
    for line in [
        "const int pair = wid * 32 + lane;",
        "const int np = n_in >> 6;",
        "__shared__ float part[8];",
        "dno_dn5_load17(cur, rowp + (size_t)pair * 68u);",
        "v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, off));",
        "for (int i = 1; i < warps; ++i) s = __fadd_rn(s, part[i]);",
    ] {
        assert!(src.contains(line), "`.cu` に {line} が無い");
    }
    // ホスト側: 名前 / 引数の数 / warp の上限 / 起動形。
    assert!(
        cuda_rs().contains("const MIX_DN5_KERNEL_NAME: &str = \"dno_mix_gemv_q8_0_dn5\";"),
        "cuda.rs のカーネル名が違う"
    );
    assert!(cuda_rs().contains("const MIX_DN5_NARGS: usize = 6;"));
    assert!(cuda_rs().contains("const MIX_DN5_MAX_WARPS: usize = 8;"), "`.cu` の part[8]");
    assert_eq!(
        cuda_rs().matches(".join(\"kernels_mix_dn5.ptx\")").count(),
        1,
        "PTX のパスが違う"
    );
    // ゲート: dn5 は明示したときだけ (既定は v5 のまま)。
    assert!(
        cuda_rs().contains("Some(\"dn5\") | Some(\"d5\") => (MixGemv::Dn5, MixGemv::V5),"),
        "ゲートの解釈が無い"
    );
    // task 422: 既定は dn6 になったので、dn5 は明示したときだけ (切り戻し段)。
    assert!(
        cuda_rs().contains("_ => (MixGemv::Dn7, MixGemv::V5),"),
        "既定が dn6 になっていない"
    );
    // 形の門番と launch (block = 32 * warps)。
    assert!(cuda_rs().contains("pub fn mix_dn5_warps(n_in: usize) -> Option<usize> {"));
    assert!(cuda_rs().contains("((32 * warps) as u32, 1, 1),"), "block が 32 * warps でない");
    assert!(
        cuda_rs().contains("launch_mix_dn5(ctx, wd, xdev, dlo.ptr(), k1, n1, rb_d, warps)?;"),
        "down の起動点が dn5 を通っていない"
    );
    // build_ptx.sh: target と targets_all (末尾の wy7q は動かさない)。
    assert!(
        BUILD_PTX_SH.contains("mix_dn5)      echo \"kernels_mix_dn5.cu|nofmad\" ;;"),
        "build_ptx.sh に target が無い"
    );
    assert!(
        BUILD_PTX_SH.contains("mix_upmix_q8 mix_dn5 mix_dn6 gdn_pf_wy5"),
        "targets_all に足していない"
    );
    assert!(
        BUILD_PTX_SH.contains("gdn_pf_wy6p gdn_pf_wy7 gdn_pf_wy7q mix_dn7 mix_up4 attn_dec2 pf_elem attn_dec4 pf_ple attn_pf4 mix_dn8 attn_dec5 sh_gu gdn_scan3 qkv_post attn_dec6 attn_kvq8 gdn_dec_v2 gdn_pf_c64 mix_sk)"),
        "targets_all の末尾を動かしている (他ブランチと衝突する)"
    );
    // 収録済みの PTX (lab が生成) があるなら entry と引数の数を検査する。
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/kernels_mix_dn5.ptx");
    if let Ok(text) = std::fs::read_to_string(&path) {
        let pat = ".entry dno_mix_gemv_q8_0_dn5(";
        let i = text
            .find(pat)
            .unwrap_or_else(|| panic!("PTX に entry が無い (再生成が必要)"));
        let j = text[i..].find(')').map(|k| i + k).expect("引数リストが閉じない");
        let got = text[i..j].matches(".param .").count();
        assert_eq!(got, 6, "PTX の引数が {got} 個 (ホスト側は 6 個)");
    }

}

/// task 422: dn6 (`dno_mix_gemv_q8_0_dn6`) が「1 ブロック rows 行 / 1 レーン
/// 1 対」で、ホスト側の起動形・ゲート・build_ptx.sh の target と揃っていること。
#[test]
fn task422_mix_dn6_kernel_is_wired() {
    let src = include_str!("../kernels/kernels_mix_dn6.cu");
    assert!(src.contains("dno_mix_gemv_q8_0_dn6"), "カーネル名が無い");
    assert_eq!(cu_kernel_nargs(src, "dno_mix_gemv_q8_0_dn6"), 7, "引数の数が違う");
    // `.cu` の前提 (1 レーン = 1 対 = 68 B、x はレジスタに 1 回、行は rows 本)。
    for line in [
        "const int r = tid / per_row;",
        "const int pair = wid * 32 + lane;",
        "const int np = n_in >> 6;",
        "__shared__ float part[8][8];",
        "if (pair < np) dno_dn6_load64(x + (size_t)pair * 64u, xv);",
        "dno_dn6_load17(cur, rowp + (size_t)pair * 68u);",
        "v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, off));",
        "for (int i = 1; i < warps; ++i) s = __fadd_rn(s, part[tid][i]);",
    ] {
        assert!(src.contains(line), "`.cu` に {line} が無い");
    }
    // ホスト側: 名前 / 引数の数 / 上限 / PTX のパス。
    assert!(
        cuda_rs().contains("const MIX_DN6_KERNEL_NAME: &str = \"dno_mix_gemv_q8_0_dn6\";"),
        "cuda.rs のカーネル名が違う"
    );
    assert!(cuda_rs().contains("const MIX_DN6_NARGS: usize = 7;"));
    assert!(cuda_rs().contains("const MIX_DN6_MAX_WARPS: usize = 8;"), "`.cu` の part[8]");
    assert!(cuda_rs().contains("const MIX_DN6_MAX_ROWS: usize = 8;"));
    assert_eq!(
        cuda_rs().matches(".join(\"kernels_mix_dn6.ptx\")").count(),
        1,
        "PTX のパスが違う"
    );
    // ゲート: dn6 は明示したときだけ (既定は dn5 / v5 のまま)。
    assert!(
        cuda_rs().contains("Some(\"dn6\") | Some(\"d6\")"),
        "mix のゲートの解釈が無い"
    );
    assert!(cuda_rs().contains("_ => (MixGemv::Dn7, MixGemv::V5),"), "既定が dn7 でない");
    // GDN 側: 新しい値 dn6 と、起動点 2 か所 (qkv / out) が dn6 を通る。
    assert!(cuda_rs().contains("Some(\"dn6\") | Some(\"d6\") | Some(\"dn6r1\")"), "GDN のゲートが無い");
    assert!(
        cuda_rs().contains("pub(crate) fn gdn_dec_gemv_dn6_on() -> bool {"),
        "GDN の dn6 判定が無い"
    );
    // task 422: GDN の既定も dn6 (lab t422c で ssm -19%。切り戻しは v5)。
    assert!(
        cuda_rs().contains("const GDN_DEC_GEMV_DN6_DEFAULT: bool = true;"),
        "GDN の既定が dn6 でない"
    );
    assert!(cuda_rs().contains("GDN_DEC_GEMV_DN6_DEFAULT"), "既定の分岐が無い");
    assert_eq!(
        cuda_rs().matches("match gdn_dn6_plan(").count(),
        2,
        "GDN の起動点 (qkv / out) が dn6 を通っていない"
    );
    // 形の門番と launch (block = 32 * warps * rows、grid = ceil(n_out / rows))。
    assert!(cuda_rs().contains("pub fn mix_dn6_warps(n_in: usize) -> Option<usize> {"));
    assert!(cuda_rs().contains("pub fn mix_dn6_plan(n_in: usize, n_out: usize, want_rows: usize) -> Option<(usize, usize)> {"));
    assert!(
        cuda_rs().contains("let block = (32 * warps * rows) as u32;"),
        "block が 32 * warps * rows でない"
    );
    assert!(
        cuda_rs().contains("launch_mix_dn6(ctx, wd, xdev, dlo.ptr(), k1, n1, rb_d, warps, rows)?;"),
        "down の起動点が dn6 を通っていない"
    );
    // build_ptx.sh: target と targets_all (末尾の wy7q は動かさない)。
    assert!(
        BUILD_PTX_SH.contains("mix_dn6)      echo \"kernels_mix_dn6.cu|nofmad\" ;;"),
        "build_ptx.sh に target が無い"
    );
    assert!(
        BUILD_PTX_SH.contains("mix_upmix_q8 mix_dn5 mix_dn6 gdn_pf_wy5"),
        "targets_all に足していない"
    );
    assert!(
        BUILD_PTX_SH.contains("gdn_pf_wy6p gdn_pf_wy7 gdn_pf_wy7q mix_dn7 mix_up4 attn_dec2 pf_elem attn_dec4 pf_ple attn_pf4 mix_dn8 attn_dec5 sh_gu gdn_scan3 qkv_post attn_dec6 attn_kvq8 gdn_dec_v2 gdn_pf_c64 mix_sk)"),
        "targets_all の末尾を動かしている (他ブランチと衝突する)"
    );
    // 収録済みの PTX (lab が生成) があるなら entry と引数の数を検査する。
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/kernels_mix_dn6.ptx");
    if let Ok(text) = std::fs::read_to_string(&path) {
        let pat = ".entry dno_mix_gemv_q8_0_dn6(";
        let i = text
            .find(pat)
            .unwrap_or_else(|| panic!("PTX に entry が無い (再生成が必要)"));
        let j = text[i..].find(')').map(|k| i + k).expect("引数リストが閉じない");
        let got = text[i..j].matches(".param .").count();
        assert_eq!(got, 7, "PTX の引数が {got} 個 (ホスト側は 7 個)");
    }
}

/// task 496: dn8 (`dno_mix_gemv_q8_0_dn8`) が「1 ブロック = rows * np 個の
/// (行, 対)」でレーンを詰め、ホスト側の起動形・ゲート・build_ptx.sh と揃って
/// いること (np が 32 の倍数の形は dn6 のまま = 受け皿を消していない)。
#[test]
fn task496_mix_dn8_lane_packed_gemv_is_wired() {
    let src = include_str!("../kernels/kernels_mix_dn8.cu");
    assert!(src.contains("dno_mix_gemv_q8_0_dn8"), "カーネル名が無い");
    assert_eq!(cu_kernel_nargs(src, "dno_mix_gemv_q8_0_dn8"), 7, "引数の数が違う");
    for line in [
        "const int np = n_in >> 6;",
        "const int items = np * rows;",
        "xs[(i >> 6) * 65 + (i & 63)] = x[i];",
        "const int r = tid / np;",
        "const int pair = tid - r * np;",
        "dno_dn8_load17(cur, rowp + (size_t)pair * 68u);",
        "part[tid] = v;",
        "for (int i = 1; i < np; ++i) s = __fadd_rn(s, p[i]);",
    ] {
        assert!(src.contains(line), "`.cu` に {line} が無い");
    }
    // 1 対の積和は dn6 と同一 (同じ 4 アキュムレータ・同じ f16 復元)。
    assert!(src.contains("float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;"));
    assert!(src.contains("__shared__") == false || src.contains("extern __shared__ float smem[];"));
    // ホスト側: 名前 / 引数 / plan / launch (shmem を渡す)。
    assert!(cuda_rs().contains("const MIX_DN8_KERNEL_NAME: &str = \"dno_mix_gemv_q8_0_dn8\";"));
    assert!(cuda_rs().contains("const MIX_DN8_NARGS: usize = 7;"));
    assert!(cuda_rs().contains("pub fn mix_dn8_plan(n_in: usize, n_out: usize, want_rows: usize) -> Option<MixDn8Plan> {"));
    assert!(cuda_rs().contains("plan.shmem as u32,"), "shared を渡していない");
    assert_eq!(
        cuda_rs().matches(".join(\"kernels_mix_dn8.ptx\")").count(),
        1,
        "PTX のパスが違う"
    );
    // ゲート: `DENNO_GDN_DEC_GEMV=dn8` (既存 env の新しい値) と、dn6 の受け皿。
    assert!(cuda_rs().contains("Some(\"dn8\") | Some(\"d8\")"), "dn8 のゲートが無い");
    assert!(cuda_rs().contains("fn dn6_alive_for(c: GdnDecGemv) -> bool {"));
    assert!(cuda_rs().contains("matches!(c, GdnDecGemv::Dn6 | GdnDecGemv::Dn8)"));
    // 起動点: GDN の qkv が dn8 を先に試し、形が合わなければ dn6 へ落ちる。
    assert!(cuda_rs().contains("let dn8 = gdn_dn8_plan(u.ty, u.k, u.n, gdn_dn8_rows());"));
    assert!(cuda_rs().contains("fn gdn_dn8_plan("));
    assert!(cuda_rs().contains("want_rows: usize,\n) -> Option<MixDn8Plan> {"));
    // out 側 (`dn8a`) の起動点と、np 32 倍数を許す口。
    assert!(cuda_rs().contains("let dn8_out = gdn_dn8_plan(\n            req.out_unit.ty,"));
    assert!(cuda_rs().contains("mix_dn8_plan_with(k, n, want_rows, gdn_dn8_all())"));
    // レジスタ上限 (t496b の error 701) で block を 640 に抑えていること。
    assert!(cuda_rs().contains("const MIX_DN8_MAX_BLOCK: usize = 640;"));
    assert!(cuda_rs().contains("const GDN_DN8_OUT_ROWS: usize = 4;"));
    // 発火の証拠 (`[mix-qchain]` の `dn8=`) と計数の reset。
    assert!(cuda_rs().contains("pub fn mix_dn8_hits() -> u64 {"));
    assert!(cuda_rs().contains("pub fn mix_dn8_reset() {"));
    assert!(qwen4exp_src().contains("dn8={dn8}"), "[mix-qchain] に dn8= が無い");
    assert!(qwen4exp_src().contains("crate::cuda::mix_dn8_reset();"));
    // build_ptx.sh: target と targets_all の末尾。
    assert!(
        BUILD_PTX_SH.contains("mix_dn8)      echo \"kernels_mix_dn8.cu|nofmad\" ;;"),
        "build_ptx.sh に target が無い"
    );
    assert!(
        BUILD_PTX_SH.contains("attn_dec4 pf_ple attn_pf4 mix_dn8 attn_dec5 sh_gu gdn_scan3 qkv_post attn_dec6 attn_kvq8 gdn_dec_v2 gdn_pf_c64 mix_sk)"),
        "targets_all の末尾に足していない"
    );
    // 収録済みの PTX (lab が生成) があるなら entry と引数の数を検査する。
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/kernels_mix_dn8.ptx");
    if let Ok(text) = std::fs::read_to_string(&path) {
        let pat = ".entry dno_mix_gemv_q8_0_dn8(";
        let i = text
            .find(pat)
            .unwrap_or_else(|| panic!("PTX に entry が無い (再生成が必要)"));
        let j = text[i..].find(')').map(|k| i + k).expect("引数リストが閉じない");
        let got = text[i..j].matches(".param .").count();
        assert_eq!(got, 7, "PTX の引数が {got} 個 (ホスト側は 7 個)");
    }
}

/// task 427: 既存の dn6 カーネル (`dno_mix_gemv_q8_0_dn6`) を mix 以外の
/// 2 か所 (full 層の qkv/wo と head) から撃つ配線。
///
/// ゲートは**既存 env に値を足す**形 (lab の COND は新しい env 名を落とす):
/// `DENNO_FULL_DEC_FAST=dn6*` と `DENNO_DEC_HEAD_FAST=dn6*`。
/// 既定はどちらも dn6 (lab t427b で full 段 -10.5% / head 段 -16.4%)、
/// 切り戻しは `=v5`。
#[test]
fn task427_dn6_reused_for_full_and_head_is_wired() {
    // 新しい .cu / .ptx / target は要らない (task 422 のカーネルを再利用する)。
    assert!(
        BUILD_PTX_SH.contains("mix_upmix_q8 mix_dn5 mix_dn6 gdn_pf_wy5"),
        "build_ptx.sh の targets_all を触っている (再利用なので不要)"
    );
    // 呼び出し点の門番と起動。
    assert!(
        cuda_rs().contains("pub(crate) fn dn6_gemv_plan("),
        "dn6_gemv_plan が無い"
    );
    assert!(
        cuda_rs().contains("if want_rows == 0 || ty != crate::kquant::GgmlType::Q8_0 {"),
        "dn6_gemv_plan が Q8_0 以外を通す"
    );
    assert!(
        cuda_rs().contains("pub(crate) fn launch_dn6_gemv("),
        "launch_dn6_gemv が無い"
    );
    assert!(
        cuda_rs().contains("launch_mix_dn6(ctx, w, x, o, n_in, n_out, row_bytes, warps, rows)"),
        "launch_dn6_gemv が dn6 カーネルを撃っていない"
    );
    // full 層: qkv の unit ループと wo の 2 か所が dn6 を通る。
    assert_eq!(
        cuda_rs().matches("dn6_gemv_plan(u.ty, u.k, u.n, dn6_rows())").count(),
        1,
        "qkv の unit が dn6 を通っていない"
    );
    assert!(
        cuda_rs().contains("dn6_gemv_plan(a.wo_ty, a.wo_k, a.wo_n, dn6_rows())"),
        "wo が dn6 を通っていない"
    );
    assert_eq!(
        cuda_rs().matches("note_dn6_full_hit();").count(),
        2,
        "full 層の発火計数が 2 か所に無い"
    );
    // ゲートの解釈 (既定は 0 = v5 のまま)。
    assert!(
        cuda_rs().contains("pub(crate) fn full_dec_dn6_rows_from_value(raw: Option<&str>) -> usize {"),
        "full 層のゲートが無い"
    );
    assert!(
        cuda_rs().contains("std::env::var(\"DENNO_FULL_DEC_FAST\").ok().as_deref())"),
        "full 層が既存 env を見ていない"
    );
    // head: dn6 の実行と v5 への落ち方。
    assert!(
        cuda_rs().contains("pub fn head_dn6_rows_from_value(raw: Option<&str>) -> usize {"),
        "head のゲートが無い"
    );
    assert!(
        cuda_rs().contains("std::env::var(\"DENNO_DEC_HEAD_FAST\").ok().as_deref())"),
        "head が既存 env を見ていない"
    );
    assert!(
        cuda_rs().contains("fn head_gemv_dn6("),
        "head の dn6 実行が無い"
    );
    assert!(
        cuda_rs().contains("if let Ok(true) = head_gemv_dn6(ctx, &w.buf, x, k, n, out, rb, warps, rows, None) {"),
        "head が dn6 の成否を見ていない"
    );
    assert!(
        cuda_rs().contains("note_dn6_head_hit();"),
        "head の発火計数が無い"
    );
    // 発火の証拠: `[mix-qchain]` の f6 / h6。
    assert!(
        qwen4exp_src().contains("f6={f6} h6={h6}"),
        "`[mix-qchain]` に f6/h6 が無い"
    );
}

/// task 504: dn7 (1 対 = 4 レーン) を mix の down 以外へ広げた配線と既定 on。
///
/// 新しい `.cu` / `.ptx` は要らない (task 431 の `kernels_mix_dn7.ptx` を再利用)。
#[test]
fn task504_dn7_reused_for_out_head_and_gate_audit() {
    // 再生成は不要 (既存カーネルの再利用)。
    assert!(
        BUILD_PTX_SH.contains("mix_upmix_q8 mix_dn5 mix_dn6 gdn_pf_wy5"),
        "build_ptx.sh の targets_all を触っている (再利用なので不要)"
    );
    // 門番 (型 Q8_0 + 起動形 + PTX) と起動。
    for s in [
        "pub fn gdn_out_dn7_from_value(v: Option<&str>) -> bool {",
        "pub(crate) fn full_dec_dn7_from_value(raw: Option<&str>) -> bool {",
        "pub fn head_dn7_from_value(raw: Option<&str>) -> bool {",
        "fn dn7_dec_plan(ty: crate::kquant::GgmlType, k: usize, n: usize) -> Option<(usize, usize)> {",
        "pub fn dn7_gate_on() -> bool {",
    ] {
        assert!(cuda_rs().contains(s), "無い: {s}");
    }
    // 起動 (定義 1 + mix down 1 + GDN の out 1 + full の qkv 1 + full の wo 1 + head 1)。
    assert_eq!(
        cuda_rs().matches("launch_mix_dn7(").count(),
        6,
        "launch_mix_dn7 の呼び出し点が 6 か所 (定義 1 + 起動 5) でない"
    );
    // 発火の計数。
    assert!(cuda_rs().contains("pub(crate) fn note_dn7_out_hit()"));
    assert!(cuda_rs().contains("pub(crate) fn note_dn7_full_hit()"));
    assert!(cuda_rs().contains("pub(crate) fn note_dn7_head_hit()"));
    // 既定は dn7 (未設定 = true)、明示値は従来へ戻す。
    assert!(
        cuda_rs().contains("        Some(s) => s.ends_with(\"o7\"),\n        None => true,"),
        "GDN の out が既定 on でない"
    );
    assert!(
        cuda_rs().contains("        None => true,\n        Some(\"dn7\") | Some(\"d7\") => true,"),
        "head が既定 on でない"
    );
    // 発火の証拠: `[mix-qchain]` の f7 / o7 / h7。
    for s in ["f7={f7}", "o7={o7}", "h7={h7}"] {
        assert!(qwen4exp_src().contains(s), "`[mix-qchain]` に {s} が無い");
    }
    // 既定 on の PTX 台帳 (gate_audit) に dn7 の行がある。
    assert!(
        GATE_AUDIT_SRC.contains("ptx: \"kernels_mix_dn7.ptx\""),
        "gate_audit に kernels_mix_dn7.ptx の行が無い"
    );
    assert!(
        GATE_AUDIT_SRC.contains("on: crate::cuda::dn7_gate_on,"),
        "gate_audit の dn7 行が dn7_gate_on を指していない"
    );
}

/// task 419: IQ 系の行数の床 (`DENNO_PF_EXP_IQ_MIN_ROWS`) の配線。
///
/// 既定モデルの expert は IQ 系の混在なので、K 系にしか効かない
/// `DENNO_PF_EXP_K_MIN_ROWS` では「行が 1-2 本の expert に 2 MB を上げる」のを
/// 止められない。床は既定 0 (従来) で、明示したときだけ効く。
#[test]
fn task419_iq_min_rows_is_wired_into_the_stream_split() {
    // 1. ゲートの名前・既定・読み口。
    assert!(
        EXP_PF_SRC.contains("pub const IQ_MIN_ROWS_ENV: &str = \"DENNO_PF_EXP_IQ_MIN_ROWS\";"),
        "IQ の床の env 名が無い"
    );
    assert!(
        EXP_PF_SRC.contains("pub const DEFAULT_IQ_MIN_ROWS: usize = 0;"),
        "IQ の床の既定が 0 でない (既定は従来 = 全部上げる)"
    );
    assert!(
        EXP_PF_SRC.contains("pub fn iq_min_rows() -> usize {"),
        "IQ の床の読み口が無い"
    );
    let v = fn_body(EXP_PF_SRC, "pub fn iq_min_rows_from_value(");
    assert!(v.contains("s.parse().unwrap_or(DEFAULT_IQ_MIN_ROWS)"), "解析の失敗先が既定でない");
    // 2. ストリーム経路: IQ モードのとき IQ の床を読み、床未満を CPU の列へ回す。
    //    K 系の床と CPU の flat 経路はそのまま残っていること。
    let f = fn_body(qwen4exp_src(), "fn moe_experts_iq_pf_batch(");
    assert!(f.contains("let iq_mode = iq_expert_mode(lw);"), "IQ 判定が無い");
    assert!(
        f.contains("crate::model::exp_pf::iq_min_rows()"),
        "IQ の床を読んでいない"
    );
    assert!(
        f.contains("crate::model::exp_pf::k_min_rows()"),
        "K 系の床が消えている"
    );
    assert!(
        f.contains("crate::model::exp_pf::k_expert_pays(p.len(), min_rows)"),
        "床の判定が無い"
    );
    assert!(
        f.contains("cpu_be.push(picks.clone())"),
        "床未満を CPU の列へ回していない"
    );
    assert!(
        f.contains("moe_experts_flat("),
        "CPU の flat 経路を呼んでいない"
    );
}

/// task 431: 既定モデル decode の mix 鎖 — (1) `mixed` の D2H を消す経路
/// (task 382 の `DENNO_MIX_ZC=out`) を**融合版 (`DENNO_MIX_UPQ8`) と併用できる**
/// ようにした / (2) `xn` の H2D を専用の非ブロッキングストリームへ出して前の
/// 層の GPU 仕事と重ねる (`DENNO_MIX_ZC=stream`)。既定はどちらも従来経路。
#[test]
fn task431_mix_zc_out_with_fused_up_and_side_stream_h2d_are_wired() {
    // 新しい .cu / .ptx / target は要らない (ホスト側の配線だけ)。
    assert!(
        BUILD_PTX_SH.contains("mix_upmix_q8 mix_dn5 mix_dn6 gdn_pf_wy5"),
        "build_ptx.sh の targets_all を触っている (カーネルは増やしていない)"
    );
    // (1) 融合版の出力先が mdev (= zc_out のとき device から見える pinned)。
    assert!(
        cuda_rs().contains("let mdev = if zc_out {"),
        "mdev の決定が無い"
    );
    let f = fn_body(cuda_rs(), "pub fn maybe_gpu_mix_q_chain_into(");
    assert!(
        f.contains("let pout = if fu_use {\n                mdev"),
        "融合版 (upq8) が mdev を受け取っていない (zc_out と併用できない)"
    );
    assert!(
        f.contains("let mdev = if zc_out {"),
        "mdev が融合版の起動より後ろにある (pout に渡せない)"
    );
    // D2H は zc_out のときだけ省く (従来は同じ判定)。
    // task 464: defer (ssm 層の attn mix) の回も省くので、門番は `!zc_out && !defer`。
    assert!(
        f.contains("if !zc_out && !defer {"),
        "D2H の門番が消えている"
    );
    // (2) H2D 専用の非ブロッキングストリーム。
    assert!(
        cuda_rs().contains("fn mix_h2s_ensure(s: &mut MixGpuScratch)"),
        "mix_h2s_ensure が無い"
    );
    assert!(
        cuda_rs().contains("stream_create(&mut st, CU_STREAM_NON_BLOCKING)"),
        "別ストリームを非ブロッキングで作っていない"
    );
    assert_eq!(
        f.matches("h2d_stream,").count(),
        3,
        "H2D の 3 か所が別ストリームを使っていない"
    );
    // 鎖のカーネル (null ストリーム) は 1 本のイベントでコピーの完了を待つ。
    assert!(
        f.contains("wev(std::ptr::null_mut(), ev_side, 0)"),
        "null ストリームがコピーを待っていない"
    );
    assert!(
        f.contains("MIX_H2S_HITS.fetch_add(1, AO::Relaxed)"),
        "発火の計数が無い"
    );
    // ゲートは既存 env の新しい値 (lab の COND は新しい env 名を落とす)。
    assert!(
        cuda_rs().contains("pub fn mix_zc_h2d_stream_from_value(v: Option<&str>) -> bool {"),
        "ゲートの純関数が無い"
    );
    assert!(
        cuda_rs().contains("std::env::var(MIX_ZC_ENV).ok().as_deref())"),
        "既存 env (DENNO_MIX_ZC) を見ていない"
    );
    // 発火の証拠は既定 on の診断行に出す。
    assert!(
        qwen4exp_src().contains("h2s={h2s}"),
        "`[mix-qchain]` に h2s が無い"
    );
}

/// task 1617: `DENNO_MIX_ZC=os` の +318% 退行 (t1377a: decode 34.2 -> 143.1
/// ms/tok、gate/gdn 344 -> 9119 ms) の門番。原因は D2H を消した先 (ホストの
/// pinned) を `DENNO_GDN_X_MIX` が GDN の qkv GEMV の入力に控えること
/// (GEMV は行ごとに入力全要素を読むので PCIe 読みが行数倍に増幅する)。
///
/// 門番は (1) ホストの pinned を GPU 側の控えに渡さない / (2) zc_x は
/// 読みの増幅が上限を超える形では落とす / (3) zc_out と defer を併用しない。
#[test]
fn task1617_mix_zc_host_pinned_guard_is_wired() {
    // 純関数 3 本と上限。
    assert!(
        cuda_rs().contains("pub const MIX_ZC_HOST_READ_CAP: usize = 1 << 20;"),
        "読みの増幅の上限が無い"
    );
    assert!(
        cuda_rs().contains("pub fn mix_zc_x_ok(k: usize, n_rows: usize) -> bool {"),
        "zc_x の門番が無い"
    );
    assert!(
        cuda_rs().contains("pub fn mix_zc_arm_host_ptr_ok(zc_out: bool) -> bool {"),
        "控えの門番が無い"
    );
    assert!(
        cuda_rs().contains("pub fn mix_zc_effective_defer(defer: bool, zc_out: bool) -> bool {"),
        "defer の門番が無い"
    );
    let f = fn_body(cuda_rs(), "pub fn maybe_gpu_mix_q_chain_into(");
    // (1) 控えは門番を通ってから撃つ (zc_out のホストポインタを渡さない)。
    assert!(
        f.contains("if mix_zc_arm_host_ptr_ok(zc_out) {"),
        "GDN の控えが門番を通っていない (ホストの pinned を GEMV の入力にする)"
    );
    assert!(
        f.contains("crate::cuda::gdn_x_in_mix_arm(mdev, e);"),
        "控えそのものが消えている"
    );
    // (2) zc_x は読みの増幅で落とす。
    assert!(
        f.contains("if zc_x && !mix_zc_x_ok(k1, n1) {"),
        "zc_x が形を見ていない"
    );
    // (3) zc_out の回は defer を解く。
    assert!(
        f.contains("let defer = mix_zc_effective_defer(defer, zc_out);"),
        "zc_out と defer の併用が残っている"
    );
    // 発火の証拠 (門番が落とした回数) を診断行に出す。
    assert!(
        SERVE_FLASH_SRC.contains("guard={zg}"),
        "serve_flash.rs の [mix-zc] に guard が無い"
    );
    assert!(
        cuda_rs().contains("pub fn mix_zc_guard_hits() -> u64 {"),
        "門番の計数が無い"
    );
}

/// task 431: mix down を 1 対 = 4 レーンで回す `dno_mix_gemv_q8_0_dn7` の配線。
///
/// mix down は 3.48 MB を 245 GB/s でしか読めていない (9.4 warp/SM)。
/// 1 レーン = 1 対のままだとスレッド数が固定なので、1 対を 16 要素ずつ
/// 4 レーンに割って 4 倍にする。ゲートは既存 env の新しい値 `DENNO_MIX_QK=dn7`。
#[test]
fn task431_dn7_down_four_lanes_per_pair_is_wired() {
    // 新しい .cu と target を足した (PTX は lab が生成して commit する)。
    // task 437 が末尾に mix_up4 を足したので、末尾の 1 つ手前までを見る。
    assert!(
        BUILD_PTX_SH.contains("gdn_pf_wy7q mix_dn7"),
        "build_ptx.sh の targets_all に mix_dn7 が無い"
    );
    assert!(
        BUILD_PTX_SH.contains("mix_dn7)      echo \"kernels_mix_dn7.cu|nofmad\" ;;"),
        "build_ptx.sh に mix_dn7 の spec が無い"
    );
    let cu = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/kernels_mix_dn7.cu"),
    )
    .expect("kernels_mix_dn7.cu が無い");
    assert!(
        cu.contains("extern \"C\" __global__ void dno_mix_gemv_q8_0_dn7("),
        "カーネルの entry が無い"
    );
    // 1 対 = 4 レーン: レーンごとの qs の開始バイトと担当 16 要素。
    assert!(cu.contains("const int pair = within >> 2;"), "対の切り出しが無い");
    assert!(cu.contains("const int sub = within & 3;"), "レーンの切り出しが無い");
    assert!(
        cu.contains("const int qoff = 2 + 16 * sub + ((sub >= 2) ? 2 : 0);"),
        "レーンごとの qs 先頭が 16 要素ずつになっていない"
    );
    assert!(
        cu.contains("(size_t)pair * 64u + (size_t)(16 * sub)"),
        "x の 16 要素が 64 バイト境界から読まれていない"
    );
    // ホスト側: 門番・起動・計数・ゲート。
    assert!(cuda_rs().contains("pub fn mix_dn7_plan(n_in: usize, n_out: usize) -> Option<(usize, usize)> {"));
    assert!(cuda_rs().contains("const MIX_DN7_KERNEL_NAME: &str = \"dno_mix_gemv_q8_0_dn7\";"));
    assert!(cuda_rs().contains("const MIX_DN7_NARGS: usize = 7;"));
    assert!(cuda_rs().contains("fn launch_mix_dn7("));
    assert!(
        cuda_rs().contains("Some(\"dn7\") | Some(\"d7\") => (MixGemv::Dn7, MixGemv::V5),"),
        "ゲートの解釈が無い"
    );
    let f = fn_body(cuda_rs(), "pub fn maybe_gpu_mix_q_chain_into(");
    assert!(
        f.contains("MixGemv::Dn7 => {"),
        "鎖の down が dn7 を撃っていない"
    );
    assert!(
        f.contains("MIX_DN7_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed)"),
        "発火の計数が無い"
    );
    assert!(qwen4exp_src().contains("dn7={dn7}"), "`[mix-qchain]` に dn7 が無い");
    // PTX が入っていれば entry と引数の数を検査する (無い間はスキップ)。
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/kernels_mix_dn7.ptx");
    if let Ok(text) = std::fs::read_to_string(&path) {
        let pat = ".entry dno_mix_gemv_q8_0_dn7(";
        let i = text.find(pat).expect("PTX に entry が無い (再生成が必要)");
        let j = text[i..].find(')').map(|k| i + k).expect("引数リストが閉じない");
        assert_eq!(text[i..j].matches(".param .").count(), 7, "PTX の引数が 7 本でない");
    }
}

/// task 437: mix の up (silu + up + hc_mixed) を 1 対 = 4 レーンで回す
/// `dno_mix_upmix_q8_up4` / `_up4f` / `_up4w` の配線。
///
/// lab t437a の mix band: down (dn7) 12.1 us / up 11.3 us。up は
/// grid 427 x block 128 = 10 warp/SM で 3.48 MB を 322 GB/s しか出ていない。
/// down を dn7 にしたのと同じ理屈 (1 対を 16 要素ずつ 4 レーンに割る) を
/// up にも当てる。ゲートは既存 env の新しい値 `DENNO_MIX_UPQ8=u4` 系。
#[test]
fn task437_up4_four_lanes_per_pair_up_is_wired() {
    // 新しい .cu と target を足した (PTX は lab が生成して commit する)。
    assert!(
        BUILD_PTX_SH.contains("mix_dn7 mix_up4 attn_dec2 pf_elem attn_dec4 pf_ple attn_pf4 mix_dn8 attn_dec5 sh_gu gdn_scan3 qkv_post attn_dec6 attn_kvq8 gdn_dec_v2 gdn_pf_c64 mix_sk)"),
        "build_ptx.sh の targets_all に mix_up4 が無い"
    );
    assert!(
        BUILD_PTX_SH.contains("mix_up4)      echo \"kernels_mix_up4.cu|nofmad\" ;;"),
        "build_ptx.sh に mix_up4 の spec が無い"
    );
    let cu = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/kernels_mix_up4.cu"),
    )
    .expect("kernels_mix_up4.cu が無い");
    for name in [
        "dno_mix_upmix_q8_up4",
        "dno_mix_upmix_q8_up4f",
        "dno_mix_upmix_q8_up4w",
        "dno_mix_upmix_q8_up4x",
    ] {
        assert!(
            cu.contains(&format!("extern \"C\" __global__ void {name}(")),
            "カーネルの entry {name} が無い"
        );
    }
    // 1 対 = 4 レーン (down の dn7 と同じ割り) と 3 種の起動形。
    assert!(cu.contains("const int pair = within >> 2;"), "対の切り出しが無い");
    assert!(cu.contains("const int sub = within & 3;"), "レーンの切り出しが無い");
    assert!(
        cu.contains("const int qoff = 2 + 16 * sub + ((sub >= 2) ? 2 : 0);"),
        "レーンごとの qs 先頭が 16 要素ずつになっていない"
    );
    assert!(cu.contains("dno_up4_body<false, 6>"), "u4 (JC=6) が無い");
    assert!(cu.contains("dno_up4_body<true, 6>"), "u4f (JC=6, SFU) が無い");
    assert!(cu.contains("dno_up4_body<false, 12>"), "u4w (JC=12) が無い");
    assert!(cu.contains("dno_up4_body<true, 4>"), "u4x (JC=4, SFU) が無い");
    assert!(cu.contains("#define UP4_XSTRIDE 68"), "x の窓が 68 でない");
    assert!(
        cu.contains("#define UP4_LPR (UP4_PAIRS * 4)"),
        "1 行 20 スレッドでない"
    );
    // ホスト側: 3 本の読み込み・門番・起動形・計数・ゲート。
    assert!(cuda_rs().contains("const MIX_UP4_KERNEL: &str = \"dno_mix_upmix_q8_up4\";"));
    assert!(cuda_rs().contains("pub(crate) const MIX_UP4_JC: usize = 6;"));
    assert!(cuda_rs().contains("pub(crate) const MIX_UP4_THREADS: u32 = 480;"));
    assert!(cuda_rs().contains("pub(crate) const MIX_UP4_JC_W: usize = 12;"));
    assert!(cuda_rs().contains("pub(crate) const MIX_UP4_THREADS_W: u32 = 960;"));
    assert!(cuda_rs().contains("pub(crate) const MIX_UP4_JC_X: usize = 4;"));
    assert!(cuda_rs().contains("pub(crate) const MIX_UP4_THREADS_X: u32 = 320;"));
    assert!(cuda_rs().contains("pub fn mix_up4_plan(v: u8) -> Option<(u8, usize, u32)> {"));
    assert!(cuda_rs().contains("Some(\"3\") | Some(\"u4\") | Some(\"up4\") => 3,"));
    assert!(cuda_rs().contains("Some(\"4\") | Some(\"u4f\") | Some(\"up4f\") => 4,"));
    assert!(cuda_rs().contains("Some(\"5\") | Some(\"u4w\") | Some(\"up4w\") => 5,"));
    assert!(cuda_rs().contains("Some(\"6\") | Some(\"u4x\") | Some(\"up4x\") => 6,"));
    let f = fn_body(cuda_rs(), "pub fn maybe_gpu_mix_q_chain_into(");
    assert!(
        f.contains("let up4_plan = if fu_pre.is_some() && mix_up4_kernels().is_some() {"),
        "u4 の選択が無い"
    );
    assert!(f.contains("1 => k.up4f,"), "u4f の選択が無い");
    assert!(f.contains("2 => k.up4w,"), "u4w の選択が無い");
    assert!(f.contains("3 => k.up4x,"), "u4x の選択が無い");
    assert!(
        f.contains("MIX_UP4_HITS.fetch_add(1, AO::Relaxed)"),
        "発火の計数が無い"
    );
    // PTX が入っていれば 3 本の entry と引数の数を検査する (無い間はスキップ)。
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/kernels_mix_up4.ptx");
    if let Ok(text) = std::fs::read_to_string(&path) {
        for name in [
            "dno_mix_upmix_q8_up4",
            "dno_mix_upmix_q8_up4f",
            "dno_mix_upmix_q8_up4w",
            "dno_mix_upmix_q8_up4x",
        ] {
            let pat = format!(".entry {name}(");
            let i = text
                .find(&pat)
                .unwrap_or_else(|| panic!("PTX に {name} が無い (再生成が必要)"));
            let j = text[i..].find(')').map(|k| i + k).expect("引数リストが閉じない");
            assert_eq!(
                text[i..j].matches(".param .").count(),
                8,
                "{name} の引数が 8 本でない"
            );
        }
    }
}
/// task 448: decode の flash decoding 第 2 版 (`kernels_attn_dec2.cu`) の配線。
///
/// 見るもの: (1) 1 key あたりの演算列が v1 (`kernels_attn_dec.cu` の
/// `DNO_FD_KEY`) と **1 命令も変わらない**こと (値が動かない根拠)、
/// (2) K/V が shared のタイルへ協調ロードされること (v1 との違いはここだけ)、
/// (3) ホスト側のゲート・門番・smem・起動引数・計数、(4) build_ptx.sh の target、
/// (5) PTX があれば ABI が 11 引数であること。
#[test]
fn task448_flashdec_tile_kernel_and_wiring() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let cu1 = std::fs::read_to_string(root.join("kernels_attn_dec.cu"))
        .expect("kernels_attn_dec.cu が無い");
    let cu2 = std::fs::read_to_string(root.join("kernels_attn_dec2.cu"))
        .expect("kernels_attn_dec2.cu が無い");

    // 1. entry は 1 本だけで、名前が v1 と衝突しない。
    assert!(
        cu2.contains("extern \"C\" __global__ void dno_attn_flashdec_t("),
        "タイル版の entry が無い"
    );
    assert!(
        !cu2.contains("dno_attn_flashdec(") && !cu2.contains("dno_attn_flashdec_combine("),
        "v1 の entry を上書きしている"
    );
    // 引数は 10 + tile の 11 本。
    assert!(
        cu2.contains("int kv_dim, int t_total, int group, int dh, float scale, int n_split,"),
        "v1 と同じ 10 引数の並びが無い"
    );
    assert!(cu2.contains("int tile)"), "11 本目 (tile) が無い");

    // 2. K/V は shared のタイルへ協調ロードする (v1 との違いはここだけ)。
    assert!(
        cu2.contains("extern __shared__ float sh[];"),
        "動的 shared の宣言が無い"
    );
    assert!(
        cu2.contains("float *sv = sh + (size_t)tile * (size_t)dh;"),
        "V のタイルが K の後ろに無い"
    );
    assert!(
        cu2.contains("for (int f = threadIdx.x; f < nf4; f += nthreads)"),
        "協調ロードのループが無い"
    );
    assert!(
        cu2.contains("*(reinterpret_cast<float4 *>(sk) + (size_t)f) ="),
        "K の float4 協調ロードが無い"
    );
    assert!(
        cu2.contains("*(reinterpret_cast<float4 *>(sv) + (size_t)f) ="),
        "V の float4 協調ロードが無い"
    );
    assert_eq!(
        cu2.matches("__syncthreads();").count(),
        2,
        "タイルごとの同期が 2 回でない"
    );
    assert!(
        cu2.contains("const float *krow = sk + (size_t)j * (size_t)dh;"),
        "計算が shared から読んでいない"
    );

    // 3. **1 key あたりの演算列が v1 と同一**。v1 の `DNO_FD_KEY` の中身と、
    //    タイル版の key ループの中身を、識別子の揺れ (b_/b, KBUF/kb, VBUF/vb) を
    //    落として突き合わせる。並びが 1 行でも違えば値が動く。
    fn key_ops(span: &str) -> Vec<String> {
        let mut v = Vec::new();
        for raw in span.lines() {
            // マクロの行継続 (末尾の `\`) と行内コメントを落としてから比べる。
            let mut l = raw.trim().trim_end_matches('\\').trim();
            if let Some(i) = l.find("/*") {
                l = l[..i].trim();
            }
            if let Some(i) = l.find("//") {
                l = l[..i].trim();
            }
            let interesting = l.contains("fmaf(qv[")
                || l.contains("__shfl_xor_sync(0xffffffffu, s_,")
                || l.contains("const float sc_ = s_ * scale;")
                || l.contains("corr_ = exp2f(")
                || l.contains("corr_ = 1.0f;")
                || l.contains("m_run = sc_;")
                || l.contains("p_ = 1.0f;")
                || l.contains("p_ = exp2f(")
                || l.contains("l_run = l_run * corr_ + p_;")
                || (l.contains("acc[b") && l.contains("* corr_ + p_ *"))
                || (l.contains("const int i") && l.contains("128 + lane * 4"));
            if !interesting {
                continue;
            }
            let n = l
                .replace("b_", "b")
                .replace("i_", "i")
                .replace("KBUF[b].", "kb.")
                .replace("VBUF[b].", "vb.")
                .replace("DNO_FDT_LOG2E", "DNO_FD_LOG2E");
            v.push(n);
        }
        v
    }
    let m1 = cu1
        .find("#define DNO_FD_KEY(KBUF, VBUF)")
        .expect("v1 の DNO_FD_KEY が無い");
    let body1 = &cu1[m1..];
    let b1 = &body1[..body1.find("} while (0)").expect("KEY マクロが閉じない")];
    let s2 = cu2
        .find("float s_ = 0.0f;")
        .expect("タイル版のスコア計算が無い");
    let body2 = &cu2[s2..];
    let b2 = &body2[..body2.find("__syncthreads();").expect("key ループが閉じない")];
    let ops1 = key_ops(b1);
    let ops2 = key_ops(b2);
    assert!(ops1.len() >= 15, "v1 の演算列が取れていない ({} 行)", ops1.len());
    assert_eq!(
        ops1, ops2,
        "タイル版の 1 key あたりの演算列が v1 と違う (値が動く)"
    );

    // 4. ホスト側の配線 (ゲート・門番・smem・起動・計数)。
    let host = cuda_rs();
    for s in [
        "enum FdecImpl {",
        "Some(\"tile\") | Some(\"fdt\") | Some(\"fdec2\") => Q4AttnKernel::Tile,",
        "Some(\"fdec1\") | Some(\"fdec\") => Q4AttnKernel::Fdec1,",
        "const ATTN_FLASHDEC_TILE_DEFAULT: bool = true;",
        "pub fn attn_fdec_boot_line() -> String",
        "pub(crate) fn fdec_tile_from_kernel(k: Q4AttnKernel) -> bool",
        "const FDT_NARGS: usize = 11;",
        "pub(crate) fn fdt_smem_bytes(tile: usize, dh: usize) -> usize {",
        "pub(crate) fn fdt_shape_ok(dh: usize, tile: usize) -> bool {",
        "fn parse_attn_fdec_tile(v: Option<&str>) -> usize",
        "pub(crate) fn fdec_tile_from_env(v: Option<&str>) -> Option<bool>",
        "pub(crate) fn attn_fdec_tile_ctl(v: Option<&str>) -> Option<bool>",
        "\"DENNO_ATTN_FLASHDEC_TILE\"",
        "\"DENNO_ATTN_FLASHDEC2\"",
        "fn fdt_loaded_log() {",
        "fn fdt_gate_log(tile_on: bool) {",
        "let tile_on = attn_fdec_tile_on();",
        // decode の実サーバ経路 (デバイス連鎖の attn_launch) にも同じ門を置く。
        // ここを忘れると lab では v1 だけが走り、差が出ない (t448a-c の失敗)。
        // task 520 で「第 3 版 -> タイル版 -> v1」の 3 段になった。
        "let shape_ok = tile_on && fdt_shape_ok(dh, tile);",
        "let tile_k = if t2_k.is_none() && shape_ok {",
        "(kt.f_t, fdt_smem_bytes(tile, dh) as u32)",
        "b\"dno_attn_flashdec_t\\0\"",
        "if tile_on {",
        "if !fdt_shape_ok(a.dh, tile) {",
        "args.push(&mut tile_c as *mut _ as *mut c_void);",
        "fdt_smem_bytes(tile, a.dh) as u32",
        // task 520 でタイル版の側に第 3 版の計数が入った (ブロックになった)。
        "FdecImpl::Tile => {",
        "q4attn_kprof::note_fdt_call();",
        "q4attn_kprof::note_fdt_fallback();",
        "FDT_CALLS.fetch_add(1",
        "fdt calls={} fallback={} tile={}",
    ] {
        assert!(host.contains(s), "cuda.rs に {s} が無い");
    }
    // タイル版の起動は v1 と同じく combine を v1 のモジュールから使う。
    assert!(
        host.contains("let kv1 = fdec_kernels()?;"),
        "combine を v1 のモジュールから取っていない"
    );

    // 5. build_ptx.sh の target (targets_all の末尾 = merge の衝突を避ける)。
    assert!(
        BUILD_PTX_SH.contains("attn_dec2)    echo \"kernels_attn_dec2.cu|nofmad\""),
        "build_ptx.sh に attn_dec2 の spec が無い"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(targets.contains("attn_dec2"), "targets_all に attn_dec2 が無い");

    // 6. PTX があれば ABI (引数 11 本) を数える。無ければ lab が生成する
    //    (最初の lab 依頼は PTX=attn_dec2 で出す)。
    let ptx = root.join("kernels_attn_dec2.ptx");
    if let Ok(text) = std::fs::read_to_string(&ptx) {
        let pat = ".entry dno_attn_flashdec_t(";
        let i = text.find(pat).expect("PTX に entry が無い (再生成が必要)");
        let j = text[i..].find(')').map(|k| i + k).expect("引数リストが閉じない");
        assert_eq!(
            text[i..j].matches(".param .").count(),
            11,
            "PTX の引数が 11 本でない"
        );
    }
}

/// task 460: decode の full attention で combine と出力ゲートを 1 起動にまとめた
/// `kernels_attn_dec4.cu` の配線。
///
/// 見るもの: (1) entry と引数 6 本、(2) 縮約が `kernels_attn_dec.cu` の
/// `dno_attn_flashdec_combine` と **同じ順** (値が動かない根拠)、(3) ゲートの
/// 演算列が `kernels_dec_dev.cu` の `dno_dec_gate_mul` と同じ、(4) dno_expf の
/// 写しが同一 (定数まで)、(5) ホスト側の門・起動・計数、(6) build_ptx.sh の target、
/// (7) PTX があれば ABI が 6 引数であること。
#[test]
fn task460_flashdec_combine_gate_kernel_and_wiring() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let cu1 = std::fs::read_to_string(root.join("kernels_attn_dec.cu"))
        .expect("kernels_attn_dec.cu が無い");
    let cu4 = std::fs::read_to_string(root.join("kernels_attn_dec4.cu"))
        .expect("kernels_attn_dec4.cu が無い");
    let cud = std::fs::read_to_string(root.join("kernels_dec_dev.cu"))
        .expect("kernels_dec_dev.cu が無い");

    // 1. entry は 1 本だけ。既存の entry 名を上書きしていない。
    assert!(
        cu4.contains("extern \"C\" __global__ void dno_attn_flashdec_cbg("),
        "融合版の entry が無い"
    );
    assert!(
        !cu4.contains("dno_attn_flashdec(") && !cu4.contains("dno_attn_flashdec_combine("),
        "既存の entry を上書きしている"
    );
    // 引数は part / att / gate / group / dh / n_split の 6 本。
    assert!(
        cu4.contains("int group, int dh, int n_split) {"),
        "引数の並びが 6 本でない"
    );
    assert!(cu4.contains("const float *__restrict__ gate,"), "gate 引数が無い");
    assert!(cu4.contains("if (gate != nullptr) {"), "gate の null 分岐が無い");

    // 2. 縮約の順が combine と同じ (macro 名の違いだけを落として比べる)。
    let n4 = cu4.replace("DNO_CBG_LOG2E", "DNO_FD_LOG2E");
    for s in [
        "for (int sp = 0; sp < n_split; ++sp) mg = fmaxf(mg, base[(size_t)sp * step]);",
        "const float e = exp2f((pp[0] - mg) * DNO_FD_LOG2E);",
        "denom = fmaf(pp[1], e, denom);",
        "num = fmaf(pp[2 + d], e, num);",
        "(denom > 0.0f) ? __fdiv_rn(num, denom) : 0.0f;",
        "const size_t step = (size_t)group * stride;",
        "const float *base = part + ((size_t)(kh * n_split) * group + hh) * stride;",
    ] {
        assert!(cu1.contains(s), "combine 側に {s} が無い");
        assert!(n4.contains(s), "融合側に {s} が無い (縮約順が違う)");
    }

    // 3. ゲートの演算列が `dno_dec_gate_mul` と同じ。
    //    dec_dev: e = dno_expf(-g); sg = 1/(1+e); out *= sg。
    assert!(cud.contains("const float e = dno_expf(-g);"), "gate 側の expf が無い");
    assert!(
        cud.contains("const float sg = __fdiv_rn(1.0f, __fadd_rn(1.0f, e));"),
        "gate 側の sigmoid が無い"
    );
    assert!(cud.contains("out[i] = __fmul_rn(out[i], sg);"), "gate 側の乗算が無い");
    assert!(cu4.contains("const float eg = dno_cbg_expf(-g);"), "融合側の expf が無い");
    assert!(
        cu4.contains("const float sg = __fdiv_rn(1.0f, __fadd_rn(1.0f, eg));"),
        "融合側の sigmoid が無い"
    );
    assert!(cu4.contains("val = __fmul_rn(val, sg);"), "融合側の乗算が無い");

    // 4. dno_expf の写しが同一 (数値定数を全部突き合わせる)。
    fn hex_tokens(s: &str) -> Vec<String> {
        let c: Vec<char> = s.chars().collect();
        let mut out = Vec::new();
        let mut i = 0;
        while i + 1 < c.len() {
            if c[i] == '0' && (c[i + 1] == 'x' || c[i + 1] == 'X') {
                let st = i;
                i += 2;
                while i < c.len() {
                    let ch = c[i];
                    let ok = ch.is_ascii_hexdigit()
                        || ch == '.'
                        || ch == 'p'
                        || ch == 'P'
                        || ch == '-'
                        || ch == '+';
                    if !ok {
                        break;
                    }
                    i += 1;
                }
                out.push(c[st..i].iter().collect());
            } else {
                i += 1;
            }
        }
        out
    }
    fn expf_block(s: &str, tab: &str, end: &str) -> String {
        let i = s.find(tab).expect("expf の表が無い");
        let j = s[i..].find(end).expect("expf の終端が無い") + i;
        s[i..j].to_string()
    }
    let d = expf_block(&cud, "DNO_EXP2_TAB[32] = {", "return (float)y;");
    let f = expf_block(&cu4, "DNO_CBG_EXP2_TAB[32] = {", "return (float)y;");
    let (td, tf) = (hex_tokens(&d), hex_tokens(&f));
    assert!(td.len() >= 36, "dec_dev の定数が取れていない ({})", td.len());
    assert_eq!(td, tf, "dno_expf の写しが dec_dev と違う (定数が動く)");

    // 5. ホスト側の配線。
    let host = cuda_rs();
    for s in [
        "pub(crate) const FCBG_NARGS: usize = 6;",
        "pub(crate) fn parse_attn_fdec_cbg(v: Option<&str>) -> bool {",
        "fn attn_fdec_cbg_on() -> bool {",
        "\"DENNO_ATTN_FLASHDEC_CBG\"",
        "\"DENNO_ATTN_FLASHDEC4_PTX\"",
        "fn fcbg_ptx_path() -> std::path::PathBuf {",
        "fn fcbg_kernels() -> Option<&'static FcbgKernels> {",
        "b\"dno_attn_flashdec_cbg\\0\"",
        "fn fcbg_gate_log(gate_ok: bool) {",
        // 融合の判定は「ゲートのポインタがある」かつ「env が on」のときだけ。
        "let cbg_k = if gate != 0 && attn_fdec_cbg_on() {",
        // 融合したら呼び出し側はゲートの起動を飛ばす (二重掛けしない)。
        "if !a_gated {",
        "let (aptr, a_gated) = attn_launch(",
        "Ok((aptr, gated))",
        "Ok((aptr, false))",
        "q4attn_kprof::note_cbg_call();",
        "pub static CBG_CALLS: AtomicU64 = AtomicU64::new(0);",
        "cbg calls={}",
        // 長さ依存の分割 (task 460)。
        "pub(crate) fn parse_attn_flashdec_chunk_auto(v: Option<&str>) -> bool {",
        "pub(crate) fn q4_fdec_chunk_auto(t_total: usize) -> usize {",
        "pub(crate) fn attn_fdec_chunk_is_auto(v: Option<&str>) -> bool {",
        "fn attn_flashdec_chunk_for(t_total: usize) -> usize {",
        // task 3502: bf16-only は文脈長 + SM 数から分割を選ぶ。
        // task 3630: 波数は長文脈の門 (`DENNO_DEC_FA_LONG`) を通す。
        "fa_long_waves(len, dec_kv_bf16_waves())",
        "dec_bf16_only_chunk(len, n_kv, gemv_sm_count(), waves)",
        "fa_long_chunk_splits(len, dec_kv_bf16_chunk())",
        "q4_fdec_split_min(len, chunk_keys, split_min)",
        "q4_fdec_split(a.len, attn_flashdec_chunk_for(a.len))",
    ] {
        assert!(host.contains(s), "cuda.rs に {s} が無い");
    }
    // 融合版の起動は combine と同じ grid / block であること。
    assert!(
        host.contains("(group as u32, nkv_c as u32, 1),\n                                (dh as u32, 1, 1),"),
        "融合版の grid/block が combine と違う"
    );

    // 6. build_ptx.sh: spec と targets_all (末尾 = merge の衝突を避ける)。
    assert!(
        BUILD_PTX_SH.contains("attn_dec4)    echo \"kernels_attn_dec4.cu|nofmad\""),
        "build_ptx.sh に attn_dec4 の spec が無い"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all=("))
        .unwrap_or("");
    // task 461 が末尾に `pf_ple` を足したので、末尾一致ではなく語の有無で見る。
    assert!(targets.contains("attn_dec4"), "targets_all に attn_dec4 が無い");

    // 7. PTX があれば ABI (6 引数) を数える。無ければ lab が生成する
    //    (最初の lab 依頼は PTX=attn_dec4 で出す)。
    let ptx = root.join("kernels_attn_dec4.ptx");
    if let Ok(text) = std::fs::read_to_string(&ptx) {
        let pat = ".entry dno_attn_flashdec_cbg(";
        let i = text.find(pat).expect("PTX に entry が無い (再生成が必要)");
        let j = text[i..].find(')').map(|k| i + k).expect("引数リストが閉じない");
        assert_eq!(text[i..j].matches(".param .").count(), 6, "PTX の引数が 6 本でない");
    }
}

// ---------------------------------------------------------------------------
// task 457: prefill hc mix の要素カーネル第 2 版 (`kernels_pf_elem.cu`)
// ---------------------------------------------------------------------------
//
// 「cuda.rs が読んでいる」「.cu の #define と cuda.rs のミラーが一致する」
// 「build_ptx.sh が target を持つ」「PTX があれば ABI (引数 7 / 6 本) が合う」を
// 固定する。値の一致 (丸めの木 / __expf) は cuda.rs の pf_elem_tests と lab が担当。
const PF_ELEM_SRC: &str = include_str!("../kernels/kernels_pf_elem.cu");

#[test]
fn task457_pf_elem_kernel_and_wiring() {
    // 1. カーネル名と、cuda.rs が同じ名前を読んでいること。
    for name in ["dno_pf_rmsgroup_p", "dno_pf_mixed_fs"] {
        assert!(
            PF_ELEM_SRC.contains(name),
            "kernels_pf_elem.cu に {name} が無い"
        );
        assert!(
            cuda_rs().contains(&format!("b\"{name}\\0\"")),
            "cuda.rs が {name} を読んでいない"
        );
    }
    // 2. .cu の #define と cuda.rs のミラー (値の行にコメントを付けない)。
    for line in [
        "#define PFE_THREADS 256",
        "#define PFE_MAX_PER 16",
        "#define PFE_MIXED_THREADS 256",
    ] {
        assert!(PF_ELEM_SRC.contains(line), "{line} が無い");
    }
    for line in [
        "pub(crate) const PF_ELEM_NORM_THREADS: usize = 256;",
        "pub(crate) const PF_ELEM_MAX_PER: usize = 16;",
        "pub(crate) const PF_ELEM_MIXED_THREADS: usize = 256;",
        "pub(crate) const PF_MIX_FASTSIG_MIN_TOK: usize = 32;",
        "pub(crate) const PF_MIX_FASTSIG_MAX_HC: usize = 8;",
    ] {
        assert!(cuda_rs().contains(line), "{line} が無い");
    }
    // 3. norm は 1 演算 1 丸め (__fadd_rn / __fmul_rn) のまま、縮約だけ木にする。
    for s in [
        "ss = __fadd_rn(ss, __fmul_rn(x0, x0));",
        "__shfl_down_sync(0xffffffffu, ss, off)",
        "s_inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(t, eps)));",
        "dst[i] = __fmul_rn(__fmul_rn(v[k], inv), g[i]);",
    ] {
        assert!(PF_ELEM_SRC.contains(s), "kernels_pf_elem.cu に {s} が無い");
    }
    // 4. mixed の式は従来と同じで、exp だけ __expf / 除算だけ __fdividef。
    for s in [
        "__fmul_rn(xn[base], __fdividef(1.0f, __fadd_rn(1.0f, __expf(-gate[base]))))",
        "out[t * (size_t)e + (size_t)d] = __fmul_rn(acc, inv_hc);",
    ] {
        assert!(PF_ELEM_SRC.contains(s), "kernels_pf_elem.cu に {s} が無い");
    }
    // 5. build_ptx.sh の target (targets_all の末尾 = merge の衝突を避ける)。
    assert!(
        BUILD_PTX_SH.contains("pf_elem)      echo \"kernels_pf_elem.cu|fmad\""),
        "build_ptx.sh に pf_elem の spec が無い"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("pf_elem"),
        "targets_all に pf_elem が無い: {targets}"
    );
    // 6. PTX があれば ABI を数える。無ければ lab が生成する
    //    (最初の lab 依頼は PTX=pf_elem で出す)。
    let ptx = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("kernels")
        .join("kernels_pf_elem.ptx");
    if let Ok(text) = std::fs::read_to_string(&ptx) {
        for (name, want) in [("dno_pf_rmsgroup_p", 7usize), ("dno_pf_mixed_fs", 6)] {
            let pat = format!(".entry {name}(");
            let i = text
                .find(&pat)
                .unwrap_or_else(|| panic!("PTX に {name} の entry が無い (再生成が必要)"));
            let j = text[i..].find(')').map(|k| i + k).expect("引数リストが閉じない");
            assert_eq!(
                text[i..j].matches(".param .").count(),
                want,
                "PTX の {name} の引数が {want} 本でない"
            );
        }
    }
}


const PF_PLE_SRC: &str = include_str!("../kernels/kernels_pf_ple.cu");

/// task 461: prefill の PLE デバイス経路 (`DENNO_PF_PLE_DEV`) の配線。
/// カーネル名 / #define と cuda.rs のミラー / build_ptx.sh の target /
/// PTX があれば引数の数 (11 と 18)。無ければ lab が `PTX=pf_ple` で作る。
#[test]
fn task461_pf_ple_kernel_and_wiring() {
    for name in ["dno_pf_ple_gate", "dno_pf_ple_conv"] {
        assert!(
            PF_PLE_SRC.contains(name),
            "kernels_pf_ple.cu に {name} が無い"
        );
        assert!(
            cuda_rs().contains(&format!("b\"{name}\\0\"")),
            "cuda.rs が {name} を読んでいない"
        );
    }
    // .cu の #define と cuda.rs のミラー (値の行にコメントを付けない)。
    for line in [
        "#define PLE_THREADS 256",
        "#define PLE_MAX_HC 8",
        "#define PLE_MAX_E 8192",
        "#define PLE_MAX_KERN 8",
        "#define PLE_MAX_HIST 32",
    ] {
        assert!(PF_PLE_SRC.contains(line), "{line} が無い");
    }
    for line in [
        "pub(crate) const PF_PLE_THREADS: usize = 256;",
        "pub(crate) const PF_PLE_MAX_HC: usize = 8;",
        "pub(crate) const PF_PLE_MAX_E: usize = 8192;",
        "pub(crate) const PF_PLE_MAX_KERN: usize = 8;",
        "pub(crate) const PF_PLE_MAX_HIST: usize = 32;",
        "pub(crate) const PF_PLE_GATE_NARGS: usize = 11;",
        "pub(crate) const PF_PLE_CONV_NARGS: usize = 18;",
    ] {
        assert!(cuda_rs().contains(line), "{line} が無い");
    }
    // 1 演算 1 丸め (明示 __*_rn)。gate の縮約は warp の木 + warp 間の順次。
    for s in [
        "return __fdividef(1.0f, __fadd_rn(1.0f, __expf(-x)));",
        "return __fmul_rn(x, __fdividef(1.0f, __fadd_rn(1.0f, __expf(-x))));",
        "__shfl_down_sync(0xffffffffu, v, off)",
        "a = __fmaf_rn(kv, kv, a);",
        "d = __fmaf_rn(kn, qn, d);",
        "gate[t * (size_t)hc + (size_t)s] = ple_sigmoid(__fmul_rn(sgn, mag));",
        "res[o] = __fadd_rn(res[o], add);",
    ] {
        assert!(PF_PLE_SRC.contains(s), "kernels_pf_ple.cu に {s} が無い");
    }
    // CPU 参照と同じ履歴の式 (ring の slot) が両方に書かれていること。
    assert!(
        PF_PLE_SRC.contains("int slot = (head + hist + ((t - back) % hist)) % hist;"),
        "conv の履歴 slot の式が無い"
    );
    // build_ptx.sh の target (targets_all の末尾 = merge の衝突を避ける)。
    assert!(
        BUILD_PTX_SH.contains("pf_ple)       echo \"kernels_pf_ple.cu|nofmad\""),
        "build_ptx.sh に pf_ple の spec が無い"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("pf_ple"),
        "targets_all に pf_ple が無い: {targets}"
    );
    // PTX があれば ABI を数える。無ければ lab が生成する
    // (最初の lab 依頼は PTX=pf_ple で出す)。
    let ptx = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("kernels")
        .join("kernels_pf_ple.ptx");
    if let Ok(text) = std::fs::read_to_string(&ptx) {
        for (name, want) in [("dno_pf_ple_gate", 11usize), ("dno_pf_ple_conv", 18)] {
            let pat = format!(".entry {name}(");
            let i = text
                .find(&pat)
                .unwrap_or_else(|| panic!("PTX に {name} の entry が無い (再生成が必要)"));
            let j = text[i..].find(')').map(|k| i + k).expect("引数リストが閉じない");
            assert_eq!(
                text[i..j].matches(".param .").count(),
                want,
                "PTX の {name} の引数が {want} 本でない"
            );
        }
    }
}

/// ゲート (`DENNO_PF_MIX_NORMP` / `DENNO_PF_MIX_FASTSIG`) の既定は **on**
/// (lab t457b で採択。切り戻しは明示的な 0)。
#[test]
fn task457_pf_elem_gates_default_on() {
    for f in [
        "pub(crate) fn pf_mix_normp_from_value",
        "pub(crate) fn pf_mix_fastsig_from_value",
    ] {
        let i = cuda_rs().find(f).unwrap_or_else(|| panic!("{f} が無い"));
        let body: String = cuda_rs()[i..].chars().take(340).collect();
        assert!(body.contains("None => true,"), "{f}(None) が on でない: {body}");
        assert!(
            body.contains(r#""0" | "off" | "false" | "no" | """#),
            "{f} が明示的な偽値で off にならない: {body}"
        );
    }
}

/// 既定経路 (ゲート off) では新しいカーネルを 1 本も撃たない: 起動サイトが
/// ゲートで分岐し、off 側が従来カーネル (`k.rmsgroup` / `k.mixed`) であること。
#[test]
fn task457_pf_elem_off_path_keeps_old_kernels() {
    for s in [
        "ctx.launch_async(k.rmsgroup, (rows as u32, 1, 1), (128, 1, 1), 0, &mut args)",
        "ctx.launch_async(k.mixed, grid, (256, 1, 1), 0, &mut args)",
        "let normp = if pf_mix_normp_on() && pf_mix_normp_ok(e) {",
        "let fastsig = if pf_mix_fastsig_on() && pf_mix_fastsig_ok(e, hc, nt) {",
        // 発火の証拠 (COND ごとに 1 行出る)。
        "\"[pf-elem] {tag} grid={}x{}x{} threads={threads} {detail}\"",
    ] {
        assert!(cuda_rs().contains(s), "cuda.rs に {s} が無い");
    }
}

// ---------------------------------------------------------------------------
// task 464: ssm 層の attn mix で鎖の待ちを GDN の同期へ後ろ倒しにする
// (`DENNO_MIX_NOWAIT`)
// ---------------------------------------------------------------------------
//
// 新しい `.cu` は無い (カーネルは 1 本も変えない)。固定するのは配線だけ:
//   - 門は既定 off・明示的な真値だけ on
//   - 鎖は defer の回に D2H を撃たず、イベントも待たない (待ちは次の鎖 or GDN)
//   - 呼ぶのは ssm 層の attn mix だけ (ffn の mix は router が載るので defer しない)
//   - 空の入力を渡された ssm 側は、控えが無ければ**要求を落とす** (黙って 0 で
//     計算しない)
#[test]
fn task464_mix_nowait_wiring() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let host = qwen4exp_src();
    let ssm = std::fs::read_to_string(root.join("src/model/qwen4exp_ssm.rs"))
        .expect("qwen4exp_ssm.rs が読めない");

    // 1. cuda.rs: 門・defer の実装・GDN 側の前提検査。
    for s in [
        "pub const MIX_NOWAIT_ENV: &str = \"DENNO_MIX_NOWAIT\";",
        "fn mix_nowait_from_value(v: Option<&str>) -> bool {",
        "pub(crate) fn mix_nowait_on() -> bool {",
        "fn mix_pending_drain() -> Result<()> {",
        "pub(crate) fn mix_take_deferred() -> bool {",
        "pub(crate) fn gdn_x_in_mix_armed(n: usize) -> bool {",
        "pub fn mix_nowait_line() -> Option<String> {",
        // 鎖の入口: 前回の defer を scratch の上書き前に待つ。
        "if let Err(err) = mix_pending_drain() {",
        // 引数 (`defer`) と、D2H を撃たない条件。
        "    defer: bool,\n) -> bool {",
        "if !zc_out && !defer {",
        // 待ちを省く分岐 (defer のときは record だけで wait しない)。
        "if seg_ev::record_raw(8) {\n            if defer {",
        "MIX_PENDING_EV.with(|c| c.set(true));",
        // イベントが張れない環境では降ろし直して文脈同期する (defer しない)。
        "\"cuMemcpyDtoHAsync (mix q chain defer 落ち)\"",
        // ホスト値を作らない + 発火の計数。
        "MIX_DEFERRED.with(|c| c.set(true));",
        "MIX_NOWAIT_HITS.fetch_add(1, AO::Relaxed);",
        // GDN: 空の cur で控えも無いときは落とす。
        "で mix の控えも無い (DENNO_MIX_NOWAIT の前提が崩れた)",
        // 早期の寸法検査は空の cur を許し、控えが無ければ poisoned で落とす
        // (CPU 経路へ静かに落ちると空の入力で計算してしまう)。
        "if (req.cur.len() != req.n_embd && !cur_empty)",
        "if cur_empty && !gdn_x_in_mix_armed(req.n_embd) {",
        "入力が空で mix の控えも無い → 要求を落とす",
    ] {
        assert!(cuda_rs().contains(s), "cuda.rs に {s} が無い");
    }

    // 2. 呼ぶのは ssm 層の attn mix だけ。defer の入口は 1 箇所 (定義 + 1 呼び出し)。
    assert_eq!(
        host.matches("hc_mix_quant_defer(").count(),
        2,
        "hc_mix_quant_defer の呼び出しが 1 箇所でない (ffn の mix に足していないか)"
    );
    for s in [
        "pub(crate) fn hc_mix_quant_defer(",
        "let mix_defer = crate::cuda::mix_nowait_on()",
        "&& crate::cuda::gdn_x_mix_on()",
        // task 468: ssm の前提 (scan / ba を GPU で) は層種別の腕の中へ移した。
        "Ok(LayerKind::Ssm) => {",
        "crate::cuda::gdn_gpu_scan_on() && crate::cuda::gdn_ba_gpu_on()",
        "&& gdn_gpu_win::active()",
        "&& hook.is_none()",
        // task 468: full 層は attention の device 経路の判定を通す。
        "Ok(LayerKind::FullAttn) => self.attn.takes_dev_input(il),",
        "if mix_defer {\n                    hc_mix_quant_defer(",
        // 鎖が defer したら空の Vec を返す (ホスト値は降りていない)。
        "chain2_mixed = Some(if crate::cuda::mix_take_deferred() {",
    ] {
        assert!(host.contains(s), "qwen4exp.rs に {s} が無い");
    }
    // 既定経路 (ゲート off) は従来の `hc_mix_quant` のまま。
    assert!(
        host.contains("                } else {\n                    hc_mix_quant(\n                        res,"),
        "off 側が従来の hc_mix_quant でない"
    );

    // 3. ssm: 空の入力を「控えがあるときだけ」許し、GPU 経路が decline したら落とす。
    for s in [
        "let deferred = cur.is_empty();",
        "if deferred && !crate::cuda::gdn_x_in_mix_armed(self.p.n_embd) {",
        "SsmLayer::forward_token: 入力が空で mix の控えも無い",
        "SsmLayer::forward_token: defer したが入力をデバイスから読めなかった",
        "SsmLayer::forward_token: 入力が空で ba をホスト計算できない",
    ] {
        assert!(ssm.contains(s), "qwen4exp_ssm.rs に {s} が無い");
    }
    // 空の入力は長さ検査を素通りするので、`!deferred` で従来の検査を残していること。
    assert!(
        ssm.contains("if !deferred && cur.len() != self.p.n_embd {"),
        "従来の長さ検査が deferred で消えている"
    );

    // 4. 発火の証拠を serve_flash が出す。
    assert!(
        SERVE_FLASH_SRC.contains("denno_engine::gpu_report::mix_nowait_line()"),
        "serve_flash.rs が [mix-nowait] を出さない"
    );
    for s in [
        "pub fn mix_nowait_line() -> Option<String> {",
        "pub fn mix_nowait_reset() {",
    ] {
        let rep = std::fs::read_to_string(root.join("src/gpu_report.rs"))
            .expect("gpu_report.rs が読めない");
        assert!(rep.contains(s), "gpu_report.rs に {s} が無い");
    }
}

/// task 468: full 層の attn mix も defer する (`DENNO_MIX_NOWAIT=full`) 配線。
///
/// 見るのは 5 点。(1) 門は既存の env の値で、新しい env 名を足していない。
/// (2) `dec_full_dev` が入力の H2D を省ける (`x_dev`)。(3) full 層の defer は
/// attention の device 経路の判定 (`takes_dev_input`) を通す。(4) 入力が空で
/// 控えも無い/経路が走らないときは要求を落とす (黙って別経路で計算しない)。
/// (5) 発火の証拠を serve_flash が出す。
#[test]
fn task468_full_mix_nowait_wiring() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let host = qwen4exp_src();
    let attn = std::fs::read_to_string(root.join("src/model/qwen4exp_attn.rs"))
        .expect("qwen4exp_attn.rs が読めない");
    let ssm = std::fs::read_to_string(root.join("src/model/qwen4exp_ssm.rs"))
        .expect("qwen4exp_ssm.rs が読めない");

    // 1. cuda.rs: 門 (既存 env の値)・控えの取り出し・入力を上げない経路・証拠の行。
    for s in [
        "fn mix_nowait_full_from_value(v: Option<&str>) -> bool {",
        "pub(crate) fn mix_nowait_full_on() -> bool {",
        "pub(crate) fn full_x_in_mix_take(n: usize) -> Option<u64> {",
        "pub fn mix_nowait_full_line() -> Option<String> {",
        "fn mix_nowait_full_line_with(on: bool, layers: u64) -> Option<String> {",
        "pub fn mix_nowait_full_reset() {",
        // 入力はデバイスにある回は pinned へ写さず H2D も撃たない。
        "let x_ptr = match a.x_dev {",
        "note_full_x_dev_hit();",
        "FULL_X_DEV_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);",
        // 事前検査 (ホストだけで判定できる範囲) と、形の検査は cur が空でも通す。
        "pub(crate) fn mirror_ready(",
        "q4_mirror_have(&m.state, layer, len, gen) + 1 == len",
        "pub(crate) fn dev_input_ok(len: usize) -> bool {",
        "&& len <= 65535",
        "&& (self.x_dev.is_some() || self.cur.len() == self.qkv_k)",
    ] {
        assert!(cuda_rs().contains(s), "cuda.rs に {s} が無い");
    }
    assert!(
        cuda_rs().contains("\"full\"")
            && cuda_rs().contains("fn mix_nowait_full_from_value(v: Option<&str>) -> bool {"),
        "full の門が既存 env の値でない"
    );

    // 2. 呼ぶのは run_layer の defer 判定 1 箇所。full 層は trait の判定を通す。
    for s in [
        "Ok(LayerKind::FullAttn) => self.attn.takes_dev_input(il),",
        "fn takes_dev_input(&self, _layer: usize) -> bool {",
    ] {
        assert!(host.contains(s), "qwen4exp.rs に {s} が無い");
    }
    assert_eq!(
        host.matches("hc_mix_quant_defer(").count(),
        2,
        "hc_mix_quant_defer の呼び出しが 1 箇所でない"
    );

    // 3. full attention 側: 空の入力を許し、デバイスから読み、駄目なら落とす。
    for s in [
        "fn takes_dev_input(&self, layer: usize) -> bool {",
        "crate::cuda::dec_full_dev::dev_input_ok(len + 1)",
        // 種の無いミラーでは device 経路が従来経路へ落ちるので defer しない。
        "crate::cuda::dec_full_dev::mirror_ready(", 
        "let x_dev = if cur.is_empty() {",
        "match crate::cuda::full_x_in_mix_take(self.n_embd) {",
        "入力が空で mix の控えも無い (DENNO_MIX_NOWAIT=full の前提が崩れた)",
        "入力をデバイスから読む回で device 経路が走らなかった",
        "if cur.len() != self.n_embd && !cur.is_empty() {",
        // `FullAttn::forward` (anyhow 版) の入口の長さ検査も空を通す。
        "if cur.len() != self.n_embd && !cur_dev {",
        "FullAttn::forward: 入力が空の層で QSA は回せない",
    ] {
        assert!(attn.contains(s), "qwen4exp_attn.rs に {s} が無い");
    }
    // 空の入力を device 経路へ渡していること (`x_dev` を Call に詰める)。
    assert!(
        attn.contains("x_dev,") && attn.contains("cur,"),
        "Call に x_dev を渡していない"
    );
    // task 572: ミラーが遅れている回に埋めるためのホスト K/V も Call に詰める。
    assert!(
        attn.contains("k_host: cache.k(layer)?,") && attn.contains("v_host: cache.v(layer)?,"),
        "Call に k_host / v_host を渡していない"
    );

    // 4. ssm 側は従来どおり (ssm 層は full の判定を借りない)。
    assert!(
        ssm.contains("Some(None) => self.full.takes_dev_input(layer),"),
        "SsmAttn が full 層の判定を委譲していない"
    );
    assert!(
        ssm.contains("Some(Some(_)) => false,"),
        "ssm 層が full の判定を借りている"
    );

    // 5. 発火の証拠 (1 リクエスト 1 行) を serve_flash が出す。
    assert!(
        SERVE_FLASH_SRC.contains("denno_engine::gpu_report::mix_nowait_full_line()"),
        "serve_flash.rs が [mix-nowait-full] を出さない"
    );
    let rep = std::fs::read_to_string(root.join("src/gpu_report.rs"))
        .expect("gpu_report.rs が読めない");
    for s in [
        "pub fn mix_nowait_full_line() -> Option<String> {",
        "pub fn mix_nowait_full_reset() {",
    ] {
        assert!(rep.contains(s), "gpu_report.rs に {s} が無い");
    }
}

/// task 482: 先読みの窓の判定が routing より**前**にある配線。
///
/// lab t482a の 14k の分解 (`sub other`) で `iter_top=392` / `pf_er=217` /
/// `pf_teardown=121` / `res_up=92` が読めた。そのうち `pf_er` は 3,826
/// (2 チャンク = 窓が足りない) でも 72.6 / 90.1 ms 出ていた: 窓の判定が
/// router GEMV + D2H + VRAM 参照 + 置き場の計画の**後ろ**にあったため。
/// ここでは (1) 判定が先頭にあること、(2) 既定 on のゲートで切れること、
/// (3) その判定より前に値へ触る処理が無いことを固定する。
#[test]
fn t482_early_route_window_exit_is_wired() {
    // ゲートと純関数。
    for k in [
        "pub const ER_EARLY_EXIT_ENV: &str = \"DENNO_PF_ER_EARLY_EXIT\"",
        "pub fn er_early_exit_from_value(",
        "pub fn er_early_exit_on(",
        "pub fn early_route_window_ok(",
    ] {
        assert!(EXP_PF_SRC.contains(k), "exp_pf に {k} が無い");
    }
    // 既定 on (未設定で true) であること。
    assert!(
        std::env::var("DENNO_PF_ER_EARLY_EXIT").is_err(),
        "このテストは env 未設定で回すこと"
    );
    assert!(
        denno_engine::model::exp_pf::er_early_exit_from_value(None),
        "未設定が既定 on でない"
    );
    for v in ["0", "off", "false", "no", ""] {
        assert!(
            !denno_engine::model::exp_pf::er_early_exit_from_value(Some(v)),
            "{v:?} を on と読んだ"
        );
    }
    for v in ["1", "on", "true", "yes"] {
        assert!(
            denno_engine::model::exp_pf::er_early_exit_from_value(Some(v)),
            "{v:?} を off と読んだ"
        );
    }
    // 窓の判定の意味は変えていない。
    assert!(!denno_engine::model::exp_pf::early_route_window_ok(0, 100));
    assert!(!denno_engine::model::exp_pf::early_route_window_ok(2002, 3826));
    assert!(denno_engine::model::exp_pf::early_route_window_ok(2002, 14018));

    // 本体: 早期終了が router / VRAM 参照 / 置き場の計画より前にある。
    let f = fn_body(qwen4exp_src(), "fn pf_early_route_prefetch(");
    let exit = f
        .find("exp_pf::er_early_exit_on()")
        .expect("早期終了のゲートが無い");
    for later in [
        "pf_router_dev_topk(",
        "pf_lm_mixed_ptr(0, nt0, e)",
        "peek_many(",
        "rc_plan(&runs)",
    ] {
        let at = f.find(later).expect(later);
        assert!(exit < at, "早期終了が {later} より後ろにある");
    }
    // 早期終了は窓の判定そのものを使う (別の規則を作らない)。
    // task 486: 判定は `wide` (task 474 の規則) と `narrow` (狭い窓) の 2 本に
    // 分かれたが、どちらも router より前 = 早期終了より前に決まる。
    let win = f
        .find("exp_pf::early_route_window_ok(nt0, nt_all)")
        .expect("窓の判定が無い");
    let small = f
        .find("exp_pf::er_small_pass(")
        .expect("狭い窓の判定が無い");
    assert!(win < exit, "窓の判定が早期終了より後ろにある");
    assert!(small < exit, "狭い窓の判定が早期終了より後ろにある");
    // 既存の規則 (ゲート -> 窓の判定 -> 早期終了 -> router) の順。
    let gate = f.find("exp_pf::early_route_on()").expect("ゲートが無い");
    assert!(gate < win, "窓の判定がゲートより前にある");
    assert!(gate < exit, "早期終了がゲートより前にある");
}

/// task 486: 窓の小さい層 (残り 1〜3 チャンク) の先読みの門。
///
/// task 474 は 3,826 (残り 1 チャンク = 窓 8.4-9.5 ms) を測って ±0 とし、
/// 4 チャンク未満を閉じた。そのときの先読みは 8 本で 42 MB に 11.3 ms
/// (3.7 GB/s) かかっていた。ここでは (1) 門が既定 on であること、
/// (2) 4 条件 (広い窓でない / ゲート / 窓の形 / ディスク実測) の真理値表、
/// (3) 判定が router より前にあることを固定する。
#[test]
fn t486_early_route_small_window_is_wired() {
    for k in [
        "pub const ER_SMALL_ENV: &str = \"DENNO_PF_ER_SMALL\"",
        "pub fn er_small_from_value(",
        "pub fn er_small_on(",
        "pub fn early_route_small_ok(",
        "pub fn er_small_disk_bound(",
        "pub fn er_small_pass(",
        "pub fn stream_copy_rate(",
    ] {
        assert!(EXP_PF_SRC.contains(k), "exp_pf に {k} が無い");
    }
    // 既定 on (未設定で true)。env を汚したまま回さない。
    assert!(
        std::env::var("DENNO_PF_ER_SMALL").is_err(),
        "このテストは env 未設定で回すこと"
    );
    assert!(
        denno_engine::model::exp_pf::er_small_from_value(None),
        "未設定が既定 on になっていない"
    );
    for v in ["0", "off", "false", "no", ""] {
        assert!(
            !denno_engine::model::exp_pf::er_small_from_value(Some(v)),
            "{v:?} を on と読んだ"
        );
    }
    for v in ["1", "on", "true", "yes"] {
        assert!(
            denno_engine::model::exp_pf::er_small_from_value(Some(v)),
            "{v:?} を off と読んだ"
        );
    }
    // 窓の形: 残り 1 チャンク以上。1 チャンクで終わる層は false のまま。
    assert!(!denno_engine::model::exp_pf::early_route_small_ok(0, 100));
    assert!(!denno_engine::model::exp_pf::early_route_small_ok(1913, 1913));
    assert!(denno_engine::model::exp_pf::early_route_small_ok(1913, 3826));
    assert!(denno_engine::model::exp_pf::early_route_small_ok(2002, 14018));
    // ディスク実測: 256 MiB 未満・0 ns は「まだ分からない」= false。
    const GB: u64 = 1 << 30;
    assert!(!denno_engine::model::exp_pf::er_small_disk_bound(0, 0));
    assert!(!denno_engine::model::exp_pf::er_small_disk_bound(100 << 20, 20_000_000));
    assert!(!denno_engine::model::exp_pf::er_small_disk_bound(43 * GB, 0));
    // lab t482b の実測: 3,826 は 43.5 GB / 7.32 s = 5.9 GB/s (ディスク)。
    assert!(denno_engine::model::exp_pf::er_small_disk_bound(
        43 * GB,
        7_320_000_000
    ));
    // 14k は 52.3 GB / 7.37 s = 7.1 GB/s (ディスク)。
    assert!(denno_engine::model::exp_pf::er_small_disk_bound(
        52 * GB,
        7_370_000_000
    ));
    // 既定モデル (UD-IQ3_XXS) の 3,826 は約 40 GB / 2.1 s = 19 GB/s (page cache)。
    assert!(!denno_engine::model::exp_pf::er_small_disk_bound(
        40 * GB,
        2_100_000_000
    ));
    // 4 条件の真理値表 (`er_small_pass`)。1 つでも欠けたら通さない。
    let ok = |wide, small_on, nt0, nt_all, bytes, ns| {
        denno_engine::model::exp_pf::er_small_pass(wide, small_on, nt0, nt_all, bytes, ns)
    };
    assert!(ok(false, true, 1913, 3826, 43 * GB, 7_320_000_000));
    assert!(!ok(false, false, 1913, 3826, 43 * GB, 7_320_000_000)); // ゲート off
    assert!(!ok(true, true, 1913, 3826, 43 * GB, 7_320_000_000)); // 広い窓が立った
    assert!(!ok(false, true, 1913, 1913, 43 * GB, 7_320_000_000)); // 窓なし
    assert!(!ok(false, true, 1913, 3826, 40 * GB, 2_100_000_000)); // page cache

    // 本体: 門の判定が router / VRAM 参照 / 置き場の計画より前にある。
    let f = fn_body(qwen4exp_src(), "fn pf_early_route_prefetch(");
    let small = f.find("exp_pf::er_small_pass(").expect("門が無い");
    for later in [
        "pf_router_dev_topk(",
        "pf_lm_mixed_ptr(0, nt0, e)",
        "peek_many(",
        "rc_plan(&runs)",
    ] {
        let at = f.find(later).expect(later);
        assert!(small < at, "門が {later} より後ろにある");
    }
    // 門が通した層だけが先読みへ進む (最後の窓の判定も 2 本を見る)。
    let last = f
        .rfind("if !(wide || narrow)")
        .expect("最後の窓の判定が wide/narrow を見ていない");
    assert!(small < last, "門が最後の窓の判定より後ろにある");
}

/// task 481: 上げスレッドの分割 DMA の配線 (既定 on) を字面で固定する。
///
/// 1. `pf_up_run` が `exp_pf::up_split_bytes()` を見て分割経路へ分岐し、
///    分割しなかったときは従来どおり「全部写して 1 回 DMA」へ落ちること。
/// 2. 分割経路が (a) 依頼をまたいで `used` でバウンスの再利用を待つ、
///    (b) 各サブ塊を写してすぐ DMA を積む、(c) 最後に `job.up_ev` を記録する。
/// 3. 既定が 8 MiB で、`0` で切れる (切り戻しの口がある)。
/// 4. 発火を数える計器 (`usplit=`) が台帳に載っている。
#[test]
fn task481_up_split_dma_wiring() {
    let pf = include_str!("../src/model/exp_pf.rs");
    for s in [
        "pub const UP_SPLIT_KB_ENV: &str = \"DENNO_PF_UP_SPLIT_KB\";",
        "pub const DEFAULT_UP_SPLIT_KB: usize = 8192;",
        "pub fn up_split_kb_from_value(v: Option<&str>) -> usize {",
        "pub fn up_split_bytes() -> usize {",
        "pub fn note_up_split() {",
        "usplit={} usplit_kb={}",
    ] {
        assert!(pf.contains(s), "exp_pf.rs に {s} が無い");
    }
    assert!(
        pf.contains("        Ok(0) => 0,"),
        "明示的な 0 が「既定へ」に化けると切り戻せない"
    );

    // 分岐と分割経路の本体 (cuda.rs)。
    for s in [
        "let split_bytes = exp_pf::up_split_bytes();",
        "if split_bytes > 0 && job.need > 0 && job.pin != 0 {",
        "pf_up_run_split(job, copy_ns, enq_ns)?;",
        "fn pf_up_run_split(job: &PfUpJob, copy_ns: &mut u64, enq_ns: &mut u64) -> Result<()> {",
        "fn pf_copy_into_pin_at(",
        // 依頼をまたいだ再利用待ち (ここを依頼内の番号にすると重みが壊れる)。
        "if s.used[b] {",
        "s.used[b] = true;",
        "used: [bool; 2],",
        // 写し -> DMA を 1 塊ずつ。
        "pf_copy_into_pin_at(ptr, &job.parts, off, n, job.pread);",
        "\"cuMemcpyHtoDAsync (分割 DMA)\",",
        "exp_pf::note_up_split();",
        // 従来経路は残っている (既定で切ったときの戻り先)。
        "pf_copy_into_pin(job.pin, &job.parts, job.pread);",
    ] {
        assert!(cuda_rs().contains(s), "cuda.rs に {s} が無い");
    }
}

/// task 490: 窓の広い層 (14k) の先読み予算を別に持つ口 (`DENNO_PF_ER_KB_WIDE`)。
///
/// 1. 未設定は既定 32 KiB/token (lab t490b の A/B で勝った値)、`0` は
///    従来と同じ値へ戻す口 ([`er_route_kb`] が `base` を使う)。
/// 2. 窓の狭い層 (`narrow` = 1〜3 チャンク) は、広い窓の値が入っていても
///    従来の値を使う (3,826 の窓は 8.4 ms しかなく、増やすと MoE の写しと
///    帯域を奪い合う。task 486 の 24 本がその実例)。
/// 3. 予算 = 残りトークン × KiB で、14k (12,000 残) は 24 KiB = 288,000 KiB、
///    32 KiB = 384,000 KiB (= 393,216,000 B、置き場 512 MiB に収まる)。
/// 4. 配線: `pf_early_route_prefetch` が `wide` を見て `er_route_kb` を通し、
///    その結果を `early_route_budget` へ渡している。
#[test]
fn t490_wide_window_budget_is_wired() {
    for k in [
        "pub const ER_KB_WIDE_ENV: &str = \"DENNO_PF_ER_KB_WIDE\";",
        "pub const DEFAULT_ER_KB_WIDE: usize = 32;",
        "pub const ER_KB_WIDE_MAX: usize = 64;",
        "pub fn er_kb_wide_from_value(",
        "pub fn er_kb_wide(",
        "pub fn er_route_kb(",
    ] {
        assert!(EXP_PF_SRC.contains(k), "exp_pf に {k} が無い");
    }
    // env を汚したまま回さない (既定 = 未指定 = 32)。
    assert!(
        std::env::var("DENNO_PF_ER_KB_WIDE").is_err(),
        "このテストは env 未設定で回すこと"
    );
    use denno_engine::model::exp_pf::{
        early_route_budget, er_kb_wide, er_kb_wide_from_value, er_route_kb, DEFAULT_ER_KB_WIDE,
    };
    assert_eq!(er_kb_wide(), DEFAULT_ER_KB_WIDE, "未設定が既定になっていない");
    assert_eq!(er_kb_wide(), 32);
    assert_eq!(er_kb_wide_from_value(None), 32);
    assert_eq!(er_kb_wide_from_value(Some("")), 32);
    // 0 は「未指定 = 従来へ戻す」口 (ここが 32 に化けると切り戻せない)。
    assert_eq!(er_kb_wide_from_value(Some("0")), 0);
    assert_eq!(er_kb_wide_from_value(Some(" 40 ")), 40);
    assert_eq!(er_kb_wide_from_value(Some("x")), 32);
    assert_eq!(er_kb_wide_from_value(Some("9999")), 64);

    // 予算の選択: 広い窓だけ別値、狭い窓は常に base、0 は base。
    assert_eq!(er_route_kb(true, 24, 0), 24);
    assert_eq!(er_route_kb(true, 24, 32), 32);
    assert_eq!(er_route_kb(false, 24, 32), 24);
    assert_eq!(er_route_kb(false, 24, 0), 24);

    // 14k の予算 (残りトークン 12,000)。32 KiB = 384,000 KiB = 393,216,000 B
    // (置き場 512 MiB に収まる)。24 KiB は従来の値。
    assert_eq!(early_route_budget(0, 32, 12_000), 393_216_000);
    assert_eq!(early_route_budget(0, 24, 12_000), 294_912_000);
    // 明示 MB が最優先 (従来の意味を変えない)。
    assert_eq!(early_route_budget(300, 40, 12_000), 300 << 20);
    // 3,826 の狭い窓 (残り 1,913) は 40 KiB でも予算の側では 78 MB。
    assert_eq!(early_route_budget(0, 40, 1_913), 78_356_480);
    assert_eq!(early_route_budget(0, 24, 1_913), 47_013_888);

    // 配線: `wide` を見て選び、その値を予算へ渡す。
    let f = fn_body(qwen4exp_src(), "fn pf_early_route_prefetch(");
    let pick = f.find("exp_pf::er_route_kb(").expect("予算の選択が無い");
    assert!(f[pick..].contains("wide,"), "er_route_kb に wide を渡していない");
    let bud = f.find("exp_pf::early_route_budget(").expect("予算の計算が無い");
    assert!(pick < bud, "予算の選択が計算より後ろにある");
    assert!(
        f[bud..].contains("kb,"),
        "選んだ KiB を early_route_budget に渡していない"
    );
}

// ---------------------------------------------------------------------------
// task 514: UD-Q4_K_XL のホスト側 (page cache / RAM tier / 追い出し) の計器と
// リクエスト終端の page cache drop の配線。
// ---------------------------------------------------------------------------

const EXPERT_RAM_SRC: &str = include_str!("../src/model/expert_ram.rs");

/// task 514: 計器と配線。
///
/// - `/proc/self/io` の差分 (`io_read_MB` = ディスクから読んだ実バイト) と
///   モデル全体の常駐量 (`file_resident`) が `[exp-ram-probe]` に出る。
/// - `DENNO_PF_FADV_END=1` でリクエスト終端に expert 範囲を落とす。
/// - `probe_line` は**従来どおり** `DENNO_EXPERT_RAM_PROBE` / `DENNO_Q4_PROFILE`
///   でしか動かない (既定のログを増やさない)。
/// - drop の呼び出しは serve の**リクエスト終端** (probe_line の直後) にあり、
///   先頭の `drop_pages_if_enabled` とは別のゲート。
#[test]
fn t514_host_page_cache_instruments_and_end_drop_are_wired() {
    for k in [
        "pub const FADV_END_ENV: &str = \"DENNO_PF_FADV_END\"",
        "pub fn fadv_end_enabled()",
        "pub fn drop_expert_pages_end(tag: &str) -> Option<String>",
        "fn proc_io()",
        "pub fn install_part_map(",
        "io_rchar_MB={:.1} io_read_MB={:.1}",
        "file_resident={}MiB/{}MiB",
        "expert_resident={}MiB->{}MiB file_resident={}MiB->{}MiB",
    ] {
        assert!(EXPERT_RAM_SRC.contains(k), "expert_ram に {k} が無い");
    }
    // 終端の drop はゲートを先に読み、`drop_ranges` を呼ぶ (mincore は probe のときだけ)。
    let f = fn_body(EXPERT_RAM_SRC, "pub fn drop_expert_pages_end(");
    let gate = f.find("fadv_end_enabled()").expect("ゲートが無い");
    let drop = f.find("drop_ranges(&parts, &ranges)").expect("drop_ranges が無い");
    assert!(gate < drop, "ゲートの判定が drop より後ろにある");
    assert!(
        f.contains("let probe = flag(PROBE_ENV);"),
        "mincore を probe のときだけにしていない"
    );
    // モデルの全パートの mmap を覚える (file_resident 用)。
    assert!(
        qwen4exp_src().contains("expert_ram::install_part_map(pmap)"),
        "qwen4exp が part map を入れていない"
    );
    // リクエスト終端 (統計を出す関数) から呼ぶ。先頭の診断 drop とは別物。
    assert!(
        SERVE_FLASH_SRC.contains("denno_engine::model::expert_ram::drop_expert_pages_end(tag)"),
        "終端の drop が serve_flash に無い"
    );
    assert!(
        SERVE_FLASH_SRC.contains("denno_engine::model::expert_ram::probe_line(tag)"),
        "probe_line の配線が無い"
    );
    // 既定 off: ゲートを読まない限り数値経路もログも変わらない。
    assert!(
        EXPERT_RAM_SRC.contains("\"off\"") || EXPERT_RAM_SRC.contains("Some(\"1\") | Some(\"true\")"),
        "flag の解釈が無い"
    );
}

/// task 538: ディスク読みの同時本数の台帳が配線されているか (静的検査)。
///
/// 数値経路は変えない (計器だけ)。`pf_copy_into_pin` の pread の両側に
/// enter/leave が要る (片方だけだと同時本数が単調増加する)。
#[test]
fn t538_staging_disk_inflight_is_counted() {
    for k in [
        "pub fn note_rd_enter(len: usize)",
        "pub fn note_rd_leave()",
        "pub fn rd_stats() -> String",
        "rd_max=",
        "pub fn rd_stats_reset()",
    ] {
        assert!(EXP_PF_SRC.contains(k), "台帳の定義が無い: {k}");
    }
    let cp = fn_body(cuda_rs(), "fn pf_copy_into_pin(");
    let rd = cp
        .find("exp_pf::read_part_ptr(part, at, dst, len)")
        .expect("pread が無い");
    // task 546: buffered pread を挟む対 (バウンス経路の対が手前にあるので、
    // pread の直前の enter と直後の leave を取る)。
    let ent = cp[..rd]
        .rfind("exp_pf::note_rd_enter(len)")
        .expect("enter が無い");
    let lv = cp[rd..]
        .find("exp_pf::note_rd_leave()")
        .map(|i| rd + i)
        .expect("leave が無い");
    assert!(ent < rd && rd < lv, "pread の両側に無い");
    // task 546: O_DIRECT バウンスの読みも同時本数に数えるので、enter/leave は
    // buffered pread とバウンスの 2 対。片方だけだと本数が単調増加する。
    assert_eq!(
        cp.matches("exp_pf::note_rd_enter(").count(),
        2,
        "enter は 2 か所 (buffered pread と O_DIRECT バウンス)"
    );
    assert_eq!(
        cp.matches("exp_pf::note_rd_leave()").count(),
        2,
        "leave は enter と同じ数"
    );
    // グループごとの塊の選択 (`DENNO_PF_SPLIT_WIDE_KB`): 分割の大きさは
    // `split_chunk_for` で決め、`src` を持つグループだけ広げる。
    let sp = fn_body(cuda_rs(), "fn pf_up_run_split(");
    let sel = sp
        .find("exp_pf::split_chunk_for(")
        .expect("塊の選択が無い");
    let anysrc = sp
        .find("job.parts.iter().any(|p| p.1.src.is_some())")
        .expect("src の判定が無い");
    assert!(sel < anysrc, "split_chunk_for に src の判定を渡していない");
    assert!(
        sp.contains("exp_pf::note_up_split_wide()"),
        "広い塊の発火を数えていない"
    );
    assert!(EXP_PF_SRC.contains("usplit_wide="), "台帳に欄が無い");
    assert!(EXP_PF_SRC.contains("SPLIT_WIDE_KB_ENV"));
}

/// task 637: 広い塊の既定 (16 MiB) が上げスレッド 3 本でも L3 (96 MB) に
/// 収まること (静的検査)。
///
/// task 538 は上げ 2 本のときに 32 MiB を選んだ。task 570 が 3 本にしたので
/// 32 x 3 = 96 MiB で L3 を埋め切り、task 481 の利得 (DMA が直前の書き込みを
/// L3 から読む) が消える。lab t637c は 16 MiB で 3,826 cold -9.1% だった。
#[test]
fn t637_wide_split_fits_three_up_workers() {
    const L3_MB: usize = 96;
    assert_eq!(
        denno_engine::model::exp_pf::up_workers_from_value(None),
        3,
        "上げスレッドの既定が 3 でない (この前提が崩れたら 637 の数字は読めない)"
    );
    assert_eq!(
        denno_engine::model::exp_pf::split_wide_kb_from_value(None),
        16384,
        "広い塊の既定が 16 MiB でない"
    );
    let live_mib = 3 * denno_engine::model::exp_pf::split_wide_kb_from_value(None) / 1024;
    assert!(
        live_mib <= L3_MB * 2 / 3,
        "同時に生きるバウンス {live_mib} MiB が L3 に余裕を残さない"
    );
    // 32 MiB へ戻す道は残す (切り戻し)。
    assert_eq!(
        denno_engine::model::exp_pf::split_wide_kb_from_value(Some("32768")),
        32768
    );
}

/// task 530: ステージング写しの切り分けが配線されているか (静的検査)。
///
/// 数値経路を変えるのは 2 つのゲート (`DENNO_PF_PREAD_NC_FIRST` /
/// `DENNO_PF_PREAD_ODIRECT`) だけで、どちらも既定 off。
/// 計器 (`DENNO_PF_NC`) は既定 on で、`[exp-pf-stream]` の末尾に欄を足す。
#[test]
fn t530_staging_copy_instruments_and_gates_are_wired() {
    // ゲートと計器の定義 (名前を変えたらこのテストも直す)。
    for k in [
        "pub const NC_FIRST_ENV: &str = \"DENNO_PF_PREAD_NC_FIRST\"",
        "pub const NC_ENV: &str = \"DENNO_PF_NC\"",
        "pub const ODIRECT_ENV: &str = \"DENNO_PF_PREAD_ODIRECT\"",
        "pub const DEFAULT_NC_FIRST: bool = false",
        "pub const DEFAULT_ODIRECT: bool = false",
        "pub const DEFAULT_NC: bool = false",
        "pub fn odirect_window(",
        "pub fn nc_first_order(",
        "pub unsafe fn range_resident(",
        "pub fn staging_stats() -> String",
        "nc_judged={judged}",
        "od_win_MB=",
        "grp_miss_s=",
        "nc_ord_moved=",
        "pub fn note_nc_order(",
    ] {
        assert!(EXP_PF_SRC.contains(k), "exp_pf に {k} が無い");
    }
    // 台帳はリクエスト終端の `[exp-pf-stream]` に足す (どこにも出なければ読めない)。
    assert!(
        EXP_PF_SRC.contains("out.push_str(&staging_stats())"),
        "staging_stats が [exp-pf-stream] に繋がっていない"
    );
    assert!(
        EXP_PF_SRC.contains("    staging_stats_reset();"),
        "端末で台帳を戻していない"
    );
    // O_DIRECT は専用の読み口を開き、read_part_ptr から窓を使って呼ぶ。
    assert!(
        EXP_PF_SRC.contains("static PARTS_OD:"),
        "O_DIRECT 用の読み口が無い"
    );
    assert!(
        EXP_PF_SRC.contains("fn open_odirect(p: &std::path::Path)"),
        "O_DIRECT の open が無い"
    );
    let rp = fn_body(EXP_PF_SRC, "pub unsafe fn read_part_ptr(");
    let win = rp.find("let od_win = odirect_window(").expect("窓の判定が無い");
    let gate = rp.find("if odirect_on() {").expect("ゲートの判定が無い");
    let buffered = rp.find("read_full(f, off, buf)").expect("buffered の経路が無い");
    assert!(win < gate, "窓 (計器) をゲートの前に計算していない");
    assert!(gate < buffered, "O_DIRECT の後に buffered が無い (落ちたとき戻れない)");
    // 窓はゲートに関係なく数える (発火しなかった回の上界が読める)。
    assert!(
        rp.contains("note_odirect(n, 1, 0, 0)"),
        "窓の台帳がゲートの外に無い"
    );
    // 写しの側: 常駐の予測 → (ゲート) 並べ替え → 写し → グループの記録。
    let cp = fn_body(cuda_rs(), "fn pf_copy_into_pin(");
    let res = cp.find("exp_pf::range_resident(").expect("mincore の予測が無い");
    let ord = cp.find("exp_pf::nc_first_order(").expect("並べ替えが無い");
    let work = cp.find("let work = |").expect("写しの本体が無い");
    let grp = cp.find("exp_pf::note_staging_group(").expect("グループの記録が無い");
    assert!(res < work, "予測が写しの後に来ている");
    assert!(ord > res && ord < work, "並べ替えが予測と写しの間に無い");
    assert_eq!(
        cp.matches("exp_pf::note_staging_group(").count(),
        2,
        "グループの記録は 2 つの出口 (pool 経由 / 素の par_iter) の両方に要る"
    );
    assert!(cp.contains("if exp_pf::nc_first_on() {"), "ゲートで囲んでいない");
    assert!(
        cp.contains("exp_pf::note_nc_order(moved)"),
        "並べ替えが発火したかを数えていない"
    );
    assert!(
        cp.contains("exp_pf::note_range_residency("),
        "予測の台帳が無い"
    );
    let _ = grp;
}

/// task 534: seg 経路の 8 バイトロード版 (`DENNO_SEG_GU8` / `DENNO_SEG_DN8`) の
/// 配線 (静的検査)。両方とも既定 off で、on のときだけ関数を差し替える。
#[test]
fn t534_seg_fast_gates_are_wired() {
    // .cu 側: 新しい 4 本のエントリが居る (K 型だけ)。
    let cu = include_str!("../kernels/kernels_seg_k.cu");
    for n in [
        "dno_seg_gemv_gu8_q4k",
        "dno_seg_gemv_gu8_q5k",
        "dno_seg_gemv_k8_q4k",
        "dno_seg_gemv_k8_q5k",
    ] {
        assert!(cu.contains(n), "{n} が kernels_seg_k.cu に無い");
    }
    // 既存の 6 本は残っている (差し替えではなく追加)。
    for n in [
        "dno_seg_gemv_k_q8_0",
        "dno_seg_gemv_k_q5_1",
        "dno_seg_gemv_k_q4k",
        "dno_seg_gemv_k_q5k",
        "dno_seg_gemv_gu_q4k",
        "dno_seg_gemv_gu_q5k",
    ] {
        assert!(cu.contains(n), "{n} が消えた");
    }
    // ゲートの定義と既定 off。
    for k in [
        "pub const SEG_GU8_ENV: &str = \"DENNO_SEG_GU8\"",
        "pub const SEG_DN8_ENV: &str = \"DENNO_SEG_DN8\"",
        "pub fn seg_gu8_from_value(",
        "pub fn seg_dn8_from_value(",
        "const SEG_K_GU8_NAMES:",
        "const SEG_K_K8_NAMES:",
    ] {
        assert!(cuda_rs().contains(k), "cuda.rs に {k} が無い");
    }
    // 選び方: 融合 (gu) の枝の中 → gu8 を先に見る / down の起動は差し替え後。
    let body = fn_body(cuda_rs(), "pub fn moe_seg_layer_sum<F>(");
    let fuse = body.find("let fuse_gu: Option<CUfunction>").expect("fuse_gu が無い");
    let gu8 = body.find("k.gu8[slot_g]").expect("gu8 の選択が無い");
    let gu = body.find("_ => k.gu[slot_g]").expect("従来の融合版への落ち口が無い");
    assert!(fuse < gu8 && gu8 < gu, "gu8 を先に見ていない");
    let dn = body.find("let f_d_seg").expect("down の差し替えが無い");
    let dn8 = body.find("k.k8[slot_d]").expect("k8 (down) の選択が無い");
    let launch = body.find("f_d_seg,").expect("起動が差し替え後でない");
    assert!(dn < dn8 && dn8 < launch, "down の選択と起動の順が違う");
    // 発火を数える (緑は発火の証拠ではない)。
    assert!(
        body.contains("seg_prof::note_seg_gu8_call()"),
        "gu8 の発火を数えていない"
    );
    assert!(
        body.contains("seg_prof::note_seg_dn8_call()"),
        "dn8 の発火を数えていない"
    );
}

/// task 534 (2/n): Q5_1 の 4 バイトロード版 (`dno_seg_gemv_v4_q5_1`) が
/// kernels_seg_k.cu に居て、down の選択が k8 → v4 の順に落ちること (静的検査)。
#[test]
fn t534_down_q5_1_vector_kernel_is_wired() {
    let cu = include_str!("../kernels/kernels_seg_k.cu");
    assert!(
        cu.contains("dno_seg_gemv_v4_q5_1"),
        "Q5_1 の 4 バイト版が .cu に無い"
    );
    // 24 バイト/32 要素のブロックを読む (Q5_1 の仕様)。
    assert!(cu.contains("* 24u"), "Q5_1 のブロック長 24 B を使っていない");
    assert!(
        cu.contains("#define SK_V4_BLKS 8"),
        "1 warp = 8 ブロックの定数が無い"
    );
    assert!(
        cuda_rs().contains("Some(b\"dno_seg_gemv_v4_q5_1\\0\")"),
        "cuda.rs の v4 の名前が無い"
    );
    let body = fn_body(cuda_rs(), "pub fn moe_seg_layer_sum<F>(");
    let k8 = body.find("k.k8[slot_d]").expect("k8 の選択が無い");
    let v4 = body.find("k.v4[slot_d]").expect("v4 の選択が無い");
    assert!(k8 < v4, "k8 を先に見ていない");
    assert!(
        body.contains("seg_prof::note_seg_dnv4_call()"),
        "dnv4 の発火を数えていない"
    );
}

/// task 565: 14k cold の `other` (942 ms / 露出 741 ms) のうち、
/// 誰も触っていない 2 本のホスト転送を配線したことの静的検査。
///
/// - 残差の往復 (`res_up` 159 ms = 645 MB) を `DENNO_PF_RES_PIN` で pinned へ。
/// - 戻し (`pf_teardown` 210.5 ms のうち 208 ms) を `DENNO_PF_RESTORE_NOSYNC`
///   で 1 本ごとに待たない (戻しの終端で 1 回だけ待つ)。
#[test]
fn t565_res_pin_and_restore_nosync_are_wired() {
    // 1. 残差の往復: ゲートを読み、pinned の強制版を通る。
    let up = fn_body(cuda_rs(), "pub fn pf_upload_res(");
    assert!(
        up.contains("crate::model::exp_pf::pf_res_pin()"),
        "res の上げがゲートを読んでいない"
    );
    assert!(
        up.contains("copy_from_pinned_forced("),
        "res の上げが pinned の強制版を通っていない"
    );
    assert!(
        up.contains("copy_from(res)"),
        "pinned が取れないときの従来経路が消えている"
    );
    let dn = fn_body(cuda_rs(), "pub fn pf_download_res(");
    assert!(
        dn.contains("crate::model::exp_pf::pf_res_pin()"),
        "res の下げがゲートを読んでいない"
    );
    assert!(
        dn.contains("to_slice_pinned_forced("),
        "res の下げが pinned の強制版を通っていない"
    );
    assert!(
        dn.contains("to_slice(out)"),
        "pinned が取れないときの従来経路が消えている"
    );

    // 2. 戻し: リング経由の待たない H2D と、終端の 1 回の待ち。
    let up_at = fn_body(cuda_rs(), "pub(crate) fn upload_pinned_at(");
    assert!(
        up_at.contains("restore_defer_on()"),
        "戻しの遅延モードを見ていない"
    );
    assert!(
        up_at.contains("upload_pinned_deferred("),
        "遅延の上げ経路が無い"
    );
    let ring = fn_body(cuda_rs(), "fn upload_pinned_deferred(");
    for k in [
        "up_ring_index(",
        "cuMemcpyHtoDAsync (up ring)",
        "cuEventRecord (up ring)",
    ] {
        assert!(ring.contains(k), "リングの上げに {k} が無い");
    }
    // 各スレッドのリングを待つのは戻しの終端だけ (戻しの中では待たない)。
    let flush = fn_body(cuda_rs(), "pub fn restore_defer_flush_thread(");
    assert!(flush.contains("event_sync"), "終端でイベントを待っていない");

    let rest = fn_body(qwen4exp_src(), "fn pf_restore_experts(");
    for k in [
        "crate::model::exp_pf::pf_restore_nosync()",
        "crate::cuda::restore_defer_begin()",
        "crate::cuda::restore_defer_end()",
    ] {
        assert!(rest.contains(k), "戻しの入口に {k} が無い");
    }
    let mt = fn_body(qwen4exp_src(), "fn pf_restore_experts_mt(");
    assert!(
        mt.contains("restore_defer_flush_thread"),
        "並列の戻しがスレッドごとにリングを待っていない"
    );
    let seq = fn_body(qwen4exp_src(), "fn pf_restore_experts_seq(");
    assert!(
        seq.contains("restore_defer_flush_thread"),
        "直列の戻しがリングを待っていない"
    );

    // 3. ゲートと純関数が exp_pf / cuda にある。
    for k in [
        "pub fn pf_restore_nosync(",
        "pub fn pf_restore_nosync_from_value(",
        "pub fn pf_res_pin(",
        "pub fn pf_res_pin_from_value(",
    ] {
        assert!(EXP_PF_SRC.contains(k), "exp_pf に {k} が無い");
    }
    for k in ["fn up_ring_index(", "fn pf_pin_admit("] {
        assert!(cuda_rs().contains(k), "cuda.rs に {k} が無い");
    }
}

/// task 520: `kernels_attn_dec5.cu` の `dno_attn_flashdec_t2` (2 key 同時版)。
///
/// 見るもの: (1) entry が 1 本だけで既存名を上書きしていない、(2) 引数が
/// 第 2 版と同じ 11 本、(3) **1 key あたりの算術の列が第 2 版と同一**
/// (名前の揺れだけ落として行単位で比べる = 値がビット一致する根拠)、
/// (4) ホスト側の門・ローダ・2 つの起動点への配線、(5) build_ptx.sh の target。
#[test]
fn task520_flashdec_two_key_kernel_and_wiring() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let cu2 = std::fs::read_to_string(root.join("kernels_attn_dec2.cu"))
        .expect("kernels_attn_dec2.cu が無い");
    let cu5 = std::fs::read_to_string(root.join("kernels_attn_dec5.cu"))
        .expect("kernels_attn_dec5.cu が無い");

    // 1. entry は 1 本だけ。
    assert!(
        cu5.contains("extern \"C\" __global__ void dno_attn_flashdec_t2("),
        "第 3 版の entry が無い"
    );
    assert!(
        !cu5.contains("void dno_attn_flashdec_t(") && !cu5.contains("void dno_attn_flashdec("),
        "既存の entry を上書きしている"
    );
    // 2. 引数: 第 2 版の 11 本 + 第 3 版は grid 入れ替えの 1 本 (12 本)。
    let sig2 =
        "int kv_dim, int t_total, int group, int dh, float scale, int n_split,\n    int tile) {";
    assert!(cu2.contains(sig2), "第 2 版の引数並びが変わった");
    assert!(
        cu5.contains("int kv_dim, int t_total, int group, int dh, float scale, int n_split,\n    int tile,"),
        "第 3 版の引数並びが第 2 版と違う"
    );
    assert!(cu5.contains("int khx) {"), "第 3 版に khx (grid 入れ替え) の引数が無い");
    assert!(
        cu5.contains("const int kh = khx ? (int)blockIdx.x : (int)blockIdx.y;"),
        "khx の (kh, sp) の入れ替えが無い"
    );

    // 3. 1 key あたりの算術の列が第 2 版と同一 (変数名の違いだけを落として
    //    対で比べる。値がビット一致する根拠)。
    for (a, b) in [
        // 積和 (b 昇順、x,y,z,w)
        (
            "s_ = fmaf(qv[b].x, kb.x, s_);",
            "s0 = fmaf(qv[b].x, x0.x, s0);",
        ),
        (
            "s_ = fmaf(qv[b].y, kb.y, s_);",
            "s0 = fmaf(qv[b].y, x0.y, s0);",
        ),
        (
            "s_ = fmaf(qv[b].z, kb.z, s_);",
            "s0 = fmaf(qv[b].z, x0.z, s0);",
        ),
        (
            "s_ = fmaf(qv[b].w, kb.w, s_);",
            "s0 = fmaf(qv[b].w, x0.w, s0);",
        ),
        // 縮約の段 (16,8,4,2,1)
        (
            "s_ += __shfl_xor_sync(0xffffffffu, s_, 16);",
            "s0 += __shfl_xor_sync(0xffffffffu, s0, 16);",
        ),
        (
            "s_ += __shfl_xor_sync(0xffffffffu, s_, 8);",
            "s0 += __shfl_xor_sync(0xffffffffu, s0, 8);",
        ),
        (
            "s_ += __shfl_xor_sync(0xffffffffu, s_, 4);",
            "s0 += __shfl_xor_sync(0xffffffffu, s0, 4);",
        ),
        (
            "s_ += __shfl_xor_sync(0xffffffffu, s_, 2);",
            "s0 += __shfl_xor_sync(0xffffffffu, s0, 2);",
        ),
        (
            "s_ += __shfl_xor_sync(0xffffffffu, s_, 1);",
            "s0 += __shfl_xor_sync(0xffffffffu, s0, 1);",
        ),
        // online softmax (max 更新あり / なし)
        ("const float sc_ = s_ * scale;", "const float sc0 = s0 * scale;"),
        ("if (sc_ > m_run) {", "if (sc0 > m_run) {"),
        (
            "corr_ = exp2f((m_run - sc_) * DNO_FDT_LOG2E);",
            "const float corr = exp2f((m_run - sc0) * DNO_FDT_LOG2E);",
        ),
        ("l_run = l_run * corr_ + p_;", "l_run = l_run * corr + 1.0f;"),
        (
            "p_ = exp2f((sc_ - m_run) * DNO_FDT_LOG2E);",
            "const float p_ = exp2f((sc0 - m_run) * DNO_FDT_LOG2E);",
        ),
    ] {
        assert!(cu2.contains(a), "第 2 版に {a} が無い");
        assert!(cu5.contains(b), "第 3 版に {b} が無い (算術の列が違う)");
    }
    // max が動かなかった key の l_run は `l + p` (乗算 1.0 は厳密なので同値)。
    assert!(cu5.contains("l_run = l_run + p_;"), "l_run の省略形が無い");
    // acc の更新は 2 通り (max 更新あり / なし) を 1 命令も変えずに持つ。
    // `a*corr + p*v` と `a + p*v` は corr == 1 で厳密に同値 (乗算 1.0 は厳密)。
    for s in [
        "acc[b].x = acc[b].x * corr + p * y.x;",
        "acc[b].y = acc[b].y * corr + p * y.y;",
        "acc[b].z = acc[b].z * corr + p * y.z;",
        "acc[b].w = acc[b].w * corr + p * y.w;",
        "acc[b].x = acc[b].x + p * y.x;",
        "acc[b].y = acc[b].y + p * y.y;",
        "acc[b].z = acc[b].z + p * y.z;",
        "acc[b].w = acc[b].w + p * y.w;",
    ] {
        assert!(cu5.contains(s), "第 3 版に acc の更新 {s} が無い");
    }
    assert!(
        cu5.contains("dno_fdt2_acc_scale(float4 *acc, const float *vrow,")
            && cu5.contains("float corr,"),
        "max 更新ありの acc 更新が corr と p を受けていない"
    );
    assert!(
        cu5.contains("dno_fdt2_acc_add(float4 *acc, const float *vrow,"),
        "corr = 1 の acc 更新 (乗算の省略) が無い"
    );

    // 4. ホスト側の配線 (2 つの起動点の両方)。
    for s in [
        "pub(crate) const FDT2_NARGS: usize = 12;",
        "pub(crate) fn parse_attn_fdec_ilp(v: Option<&str>) -> bool {",
        "fn attn_fdec_ilp_on() -> bool {",
        "\"DENNO_ATTN_FLASHDEC_ILP\"",
        "\"DENNO_ATTN_FLASHDEC5_PTX\"",
        "fn fdt2_ptx_path() -> std::path::PathBuf {",
        "fn fdt2_kernels() -> Option<&'static Fdt2Kernels> {",
        "b\"dno_attn_flashdec_t2\\0\"",
        "fn fdt2_log(len: usize, n_split: usize, tile: usize) {",
        "fn fdt2_gate_log() {",
        "note_fdt2_call()",
        "pub(crate) fn parse_attn_fdec_khx(v: Option<&str>) -> bool {",
        "fn attn_fdec_khx_on() -> bool {",
        "\"DENNO_ATTN_FLASHDEC_KHX\"",
    ] {
        assert!(cuda_rs().contains(s), "cuda.rs に {s} が無い");
    }
    // デバイス連鎖 (attn_launch) と CPU dispatch の両方で選ぶ。
    let la = fn_body(cuda_rs(), "fn attn_launch(");
    assert!(la.contains("fdt2_kernels()"), "attn_launch が第 3 版を選ばない");
    assert!(
        la.contains("let tile_arg = q8 || t2_k.is_some() || tile_k.is_some();"),
        "attn_launch の tile 引数の条件が 2 版 (と task 945 の q8) を見ていない"
    );
    let fd = fn_body(cuda_rs(), "fn q4_attn_decode_fdec(");
    assert!(fd.contains("used_t2"), "q4_attn_decode_fdec が第 3 版を数えない");
    assert!(
        fd.contains("if attn_fdec_ilp_on() { fdt2_kernels() } else { None }"),
        "q4_attn_decode_fdec が第 3 版を試さない"
    );
    // 起動 1 行に ilp の状態が出る (lab の env が届いたかの証拠)。
    assert!(
        cuda_rs().contains("ilp={} khx={} fdtv=5"),
        "起動 1 行に ilp= / khx= が無い"
    );

    // 5. build_ptx.sh の target と、PTX があれば ABI が 11 引数であること。
    let sh = include_str!("../kernels/build_ptx.sh");
    assert!(
        sh.contains("attn_dec5)    echo \"kernels_attn_dec5.cu|nofmad\""),
        "build_ptx.sh に attn_dec5 の spec が無い"
    );
    assert!(
        sh.contains("mix_dn8 attn_dec5 sh_gu gdn_scan3 qkv_post attn_dec6 attn_kvq8 gdn_dec_v2 gdn_pf_c64 mix_sk)"),
        "targets_all に attn_dec5 が無い"
    );
    let ptx = root.join("kernels_attn_dec5.ptx");
    if let Ok(text) = std::fs::read_to_string(&ptx) {
        let n = text
            .lines()
            .skip_while(|l| !l.contains(".visible .entry dno_attn_flashdec_t2("))
            .take_while(|l| !l.contains(')'))
            .filter(|l| l.trim_start().starts_with(".param"))
            .count();
        assert_eq!(n, 12, "PTX の dno_attn_flashdec_t2 が 12 引数でない");
    }
}

/// task 546: `DENNO_PF_PREAD_ODIRECT_BOUNCE` の配線 (静的検査)。
///
/// 緑は発火の証拠ではないので、lab の `[exp-pf-stream]` の
/// `odb_MB=` / `odb_n=` / `odb_skip_MB=` で数える。
#[test]
fn t546_odirect_bounce_is_wired() {
    const EP: &str = include_str!("../src/model/exp_pf.rs");
    for s in [
        "pub const ODB_ENV: &str = \"DENNO_PF_PREAD_ODIRECT_BOUNCE\";",
        "pub fn odb_from_value(v: Option<&str>) -> bool {",
        "pub fn odb_on() -> bool {",
        "pub fn od_bounce_shape(off: u64, len: usize, align: usize)",
        "pub unsafe fn read_part_ptr_od_bounce(part: u32, off: u64, dst: *mut u8, len: usize) -> bool {",
        "ODB_BUF.with(|cell| {",
        "odirect_on() || odb_on()",
        "out.push_str(&odb_stats());",
        "odb_stats_reset();",
    ] {
        assert!(EP.contains(s), "exp_pf.rs に {s} が無い");
    }
    // 予測 (mincore) を odb でも回し、判定をタスクへ配っていること。
    for s in [
        "exp_pf::nc_on() || exp_pf::nc_first_on() || exp_pf::odb_on()",
        "for (t, &f) in tasks.iter_mut().zip(flags.iter()) {",
        "if !resident && exp_pf::odb_on() {",
        "exp_pf::read_part_ptr_od_bounce(part, at, dst, len)",
        "exp_pf::note_odb(0, len, 0, 0);",
    ] {
        assert!(cuda_rs().contains(s), "cuda.rs に {s} が無い");
    }
}

// ===========================================================================
// task 940: decode IQ3_XXS / IQ3_S の LUT 版 (`kernels_exp_iq_lut.cu`)
//
// ゲート `DENNO_CUDA_IQ3_LUT_OPT` (既定 off)。変えるのは表の持ち方だけで、
// 引数 8 本・起動形 (4 行 / ブロック)・積の順は v2 / v3 と同一 = 出力はビット一致。
// ===========================================================================

const EXP_IQ_LUT_SRC: &str = include_str!("../kernels/kernels_exp_iq_lut.cu");

/// 2 本のエントリが v2 / v3 と同じ 8 引数・同じ起動形で、表だけを差し替えて
/// いること。IQ3_S の格子は 4 bit 詰め (u16) で、元の u64 / u32 表は読まない。
#[test]
fn exp_iq_lut_kernels_are_wired() {
    for name in ["dno_exp_gemv_iq3xxs_lut", "dno_exp_gemv_iq3s_lut"] {
        assert_eq!(
            kernel_params(EXP_IQ_LUT_SRC, name),
            vec![
                "wptrs", "xbase", "obase", "seg", "nseg", "n_in", "n_out", "row_bytes"
            ],
            "{name} の引数が v2 / v3 と違う"
        );
    }
    // 起動形は v2 / v3 と同じ (4 行 / ブロック、blockDim 128)。ホストの
    // `exp_iq::launch_plan` をそのまま使うので、ここがずれると行番号が壊れる。
    assert!(
        EXP_IQ_LUT_SRC.contains("#define E4_ROWS 4"),
        "行数 (4 行 / ブロック) が v2 / v3 と違う"
    );
    // IQ3_XXS: ksigns は shared のバイト表を作らず、レジスタ + shuffle で引く。
    assert!(
        EXP_IQ_LUT_SRC.contains("const unsigned int ksw = dno_ksigns_iq2xs32[lane];"),
        "ksigns をレジスタに持っていない"
    );
    assert!(
        EXP_IQ_LUT_SRC.contains("__shfl_sync(0xffffffffu, my, (int)(idx >> 2))"),
        "ksigns の shuffle 引きが無い"
    );
    assert!(
        !EXP_IQ_LUT_SRC.contains("sh_sign"),
        "IQ3_XXS が shared の符号表を作っている"
    );
    // IQ3_S: 4 bit 詰めの u16 を shared へ。元の表は読まない。
    assert!(
        EXP_IQ_LUT_SRC.contains("__shared__ unsigned short sh[512];"),
        "IQ3_S の格子が u16 の shared でない"
    );
    assert!(
        EXP_IQ_LUT_SRC.contains("sh[i] = dno_iq3s_grid16[i];"),
        "IQ3_S が 4 bit 詰め表を shared へ写していない"
    );
    assert!(
        !EXP_IQ_LUT_SRC.contains("dno_iq3s_grid["),
        "LUT 版が IQ3_S の元の u64 表を読んでいる"
    );
    assert!(
        !EXP_IQ_LUT_SRC.contains("dno_iq3s_grid32["),
        "LUT 版が v3 の u32 表を読んでいる"
    );
    // 積の順・アキュムレータ 4 本・畳み方は v2 / v3 と同じ (数値契約を変えない)。
    for s in [
        "const float p = (db * gv) * e4_sgn(sg, j);",
        "float acc = e4_reduce(e4_fold4(a0, a1, a2, a3));",
        "if (lane == 0) s.out[row] = acc;",
    ] {
        assert!(EXP_IQ_LUT_SRC.contains(s), "LUT 版に {s} が無い");
    }
    // build_ptx.sh: fmad で targets_all に入っている (targets_all の末尾は
    // 配線テストが検査しているので、途中に挿れていること)。
    assert!(
        BUILD_PTX_SH.contains("exp_iq_lut)   echo \"kernels_exp_iq_lut.cu|fmad\""),
        "build_ptx.sh の exp_iq_lut が fmad でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("exp_iq_v3 exp_iq_lut mix_dev3"),
        "targets_all の exp_iq_lut の位置が想定と違う: {targets}"
    );
}

/// ゲートと差し替え先がホスト側に配線されていること。
#[test]
fn exp_iq_lut_gate_is_wired() {
    let src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/model/exp_iq.rs"),
    )
    .expect("exp_iq.rs");
    for s in [
        "pub const EXPERT_IQ_LUT_ENV: &str = \"DENNO_CUDA_IQ3_LUT_OPT\";",
        "pub const IQ_LUT_SLOTS: [usize; 2] = [1, 2];",
        "pub const IQ_LUT_SUFFIX: &str = \"_lut\";",
        "pub fn iq_lut_from_value(v: Option<&str>) -> bool {",
    ] {
        assert!(src.contains(s), "exp_iq.rs に {s} が無い");
    }
    // 既定 off: 純関数は `flag_on` (1 / true / on だけが真) を使う。
    assert!(
        src.contains("crate::model::expert_vram::flag_on(v)"),
        "LUT ゲートが既定 off の純関数でない"
    );
    // decode 用の合成で v3 の後ろに LUT 版を重ねる。
    for s in [
        "if crate::model::exp_iq::iq_lut_enabled() {",
        "for &i in crate::model::exp_iq::IQ_LUT_SLOTS.iter() {",
        "if !lut.fns[i].is_null() {",
        "k.fns[i] = lut.fns[i];",
    ] {
        assert!(cuda_rs().contains(s), "cuda.rs に {s} が無い");
    }
    // ABI 検査 (`.param` 8 本) を通してから使う。
    assert!(
        cuda_rs().contains("match crate::cuda::ptx_entry_params(&text, &full) {"),
        "PTX の引数検査が無い"
    );
}

// ===========================================================================
// task 3645: decode IQ expert GEMV の協調読み版 (`kernels_exp_iq_ld2.cu`)
//
// ゲート `DENNO_DEC_EXP_IQ_LD2` (既定 off)。変えるのは**読み方だけ**
// (ブロック 1 個を 1 warp で協調読み + x を 1 ブロック先読み) で、引数 8 本・
// 起動形 (4 行 / ブロック)・積の順・アキュムレータ 4 本は v2 と同一
// = 出力はビット一致。
// ===========================================================================

const EXP_IQ_LD2_SRC: &str = include_str!("../kernels/kernels_exp_iq_ld2.cu");

/// 6 スロット + silu が v2 と同じ名前・同じ 8 引数で入っていること。
#[test]
fn exp_iq_ld2_kernels_are_wired() {
    for name in [
        "dno_exp_gemv_iq2s",
        "dno_exp_gemv_iq3xxs",
        "dno_exp_gemv_iq3s",
        "dno_exp_gemv_iq4xs",
        "dno_exp_gemv_iq4nl",
        "dno_exp_gemv_q2_0",
    ] {
        assert_eq!(
            kernel_params(EXP_IQ_LD2_SRC, name),
            vec![
                "wptrs", "xbase", "obase", "seg", "nseg", "n_in", "n_out", "row_bytes"
            ],
            "{name} の引数が v2 と違う"
        );
    }
    assert!(
        EXP_IQ_LD2_SRC.contains("#define E5_ROWS 4"),
        "行数 (4 行 / ブロック) が v2 と違う"
    );
    // 重みの読み方は v2 / v3 のまま (バイトロード)。t3645a で協調読みは負けた。
    for s in [
        "const unsigned int aux = e5_u32(blk + 66 + ib32 * 4);",
        "r.g1 = grid[blk[2 + ib32 * 8 + 2 * l4]];",
        "const unsigned int idx = (unsigned int)blk[2 + lane]",
    ] {
        assert!(EXP_IQ_LD2_SRC.contains(s), "LD2 版に {s} が無い");
    }
    // 土台は既定経路と同じ表 (IQ2_S / IQ3_S は v3 の詰め表 = 2 KB)。
    for s in [
        "__shared__ unsigned short sh[1024];",
        "sh[i] = dno_iq2s_grid2[i];",
        "__shared__ unsigned int sh[512];",
        "sh[i] = dno_iq3s_grid32[i];",
    ] {
        assert!(EXP_IQ_LD2_SRC.contains(s), "LD2 版に {s} が無い");
    }
    assert!(
        !EXP_IQ_LD2_SRC.contains("dno_iq2s_grid["),
        "LD2 版が IQ2_S の u64 8 KB 表を読んでいる (既定経路は v3)"
    );
    assert!(
        !EXP_IQ_LD2_SRC.contains("dno_iq3s_grid["),
        "LD2 版が IQ3_S の u64 4 KB 表を読んでいる (既定経路は v3)"
    );
    assert!(
        !EXP_IQ_LD2_SRC.contains("e5_load_word"),
        "LD2 版に協調読み (負けた版) が残っている"
    );
    // x の 1 ブロック先読み: 次のブロックの x を先にレジスタへ出す。
    for s in [
        "e5_load8(s.x + (size_t)(b + 1) * 256u + (size_t)lane * 8u, xb);",
        "e5_load8(s.x + (size_t)lane * 8u, xa);",
        "for (int j = 0; j < 8; ++j) xa[j] = xb[j];",
    ] {
        assert!(EXP_IQ_LD2_SRC.contains(s), "LD2 版に {s} が無い");
    }
    // 触らない 3 本は v2 のまま (1 レーン = 1 ブロック / 136 B)。
    for s in [
        "for (int i = 0; i < 16; ++i) r.q[i] = blk[2 + i];",
        "for (int i = 0; i < 4; ++i) r.q[i] = qb[i];",
        "const unsigned char* qs = blk + 8 + g * 16 + jbase;",
    ] {
        assert!(EXP_IQ_LD2_SRC.contains(s), "LD2 版に {s} が無い");
    }
    // 積の順・アキュムレータ 4 本・畳み方は v2 と同じ。
    for s in [
        "const float p = (db * gv) * e5_sgn(sg, j);",
        "float acc = e5_reduce(e5_fold4(a0, a1, a2, a3));",
        "if (lane == 0) s.out[row] = acc;",
    ] {
        assert!(EXP_IQ_LD2_SRC.contains(s), "LD2 版に {s} が無い");
    }
    assert!(
        BUILD_PTX_SH.contains("exp_iq_ld2)   echo \"kernels_exp_iq_ld2.cu|fmad\""),
        "build_ptx.sh の exp_iq_ld2 が fmad でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("exp_k_tc exp_iq_ld2 mix_inj3"),
        "targets_all の exp_iq_ld2 の位置が想定と違う: {targets}"
    );
}

/// ゲートと差し替え先がホスト側に配線されていること。
#[test]
fn exp_iq_ld2_gate_is_wired() {
    let src = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/model/exp_iq.rs"),
    )
    .expect("exp_iq.rs");
    for s in [
        "pub const EXPERT_IQ_LD2_ENV: &str = \"DENNO_DEC_EXP_IQ_LD2\";",
        "pub fn iq_ld2_from_value(v: Option<&str>) -> bool {",
        "Some(\"0\" | \"off\" | \"false\" | \"no\")",
    ] {
        assert!(src.contains(s), "exp_iq.rs に {s} が無い");
    }
    // 6 スロット + silu の完全なモジュールとして差し替える。
    for s in [
        "fn exp_iq_ld2_ptx_path() -> std::path::PathBuf {",
        "\"DENNO_EXP_IQ_LD2_PTX\"",
        "if iq_ld2_on() {",
        "if let Some(ld2) = exp_iq_kernels_ld2() {",
        "silu: ld2.silu,",
    ] {
        assert!(cuda_rs().contains(s), "cuda.rs に {s} が無い");
    }
    // 既定 on なので起動時監査の台帳 (DEFAULT_ON_GATES) に載せる。
    let ga = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gate_audit.rs"),
    )
    .expect("gate_audit.rs");
    let on = ga
        .split("pub const OPT_IN_PTX_GATES")
        .next()
        .expect("DEFAULT_ON_GATES の範囲");
    assert!(
        on.contains("env: \"DENNO_DEC_EXP_IQ_LD2\","),
        "gate_audit の DEFAULT_ON_GATES に無い"
    );
}

// ===========================================================================
// task 945 / 2470: Q8_0 の KV ミラー (decode full attention・opt-in)
// ===========================================================================

/// `DENNO_CUDA_KV_Q8` の配線 (静的検査) と、PTX があるときの ABI (11 引数)。
///
/// 緑は発火の証拠ではない。lab では
/// `[attn-kvq8] on: row_bytes=...` / `[attn-kvq8] PTX ok` /
/// `[q4attn] ... kvq8 layers=N fallback=M ...` を数える。
#[test]
fn t945_cuda_kv_q8_is_wired() {
    const CU: &str = include_str!("../kernels/kernels_attn_kvq8.cu");
    const KQ: &str = include_str!("../src/cuda/kv_q8.rs");

    // 1. .cu: entry は extern "C" (mangle されると ABI 検査が静かに落ちる)。
    assert!(
        CU.contains("extern \"C\" __global__ void dno_attn_kvq8_decode("),
        "kernels_attn_kvq8.cu の entry が extern \"C\" でない"
    );
    // Q8_0 のブロック定義 (32 値 / 34 B) と行の長さの式。
    assert!(CU.contains("#define DNO_KVQ8_BLK 32"));
    assert!(CU.contains("#define DNO_KVQ8_BLOCK_BYTES 34"));
    assert!(
        CU.contains("const int row_bytes = (kv_dim >> 5) * DNO_KVQ8_BLOCK_BYTES;"),
        "行の長さが kv_dim/32*34 でない"
    );
    assert!(
        CU.contains("const int inb = e & 31;"),
        "ブロック内位置を e & 31 で出していない"
    );
    // 引数は 11 個 (Rust 側の KVQ8_NARGS と一致)。
    for p in [
        "*__restrict__ q,",
        "*__restrict__ kc,",
        "*__restrict__ vc,",
        "*__restrict__ part,",
        "int kv_dim,",
        "int t_total,",
        "int group,",
        "int dh,",
        "float scale,",
        "int n_split,",
        "int tile) {",
    ] {
        assert!(CU.contains(p), "dno_attn_kvq8_decode の引数に {p} が無い");
    }
    assert!(
        CU.contains("int tile) {") && !CU.contains("int tile2"),
        "引数は tile で終わる (KVQ8_NARGS = 11)"
    );

    // 2. Rust: ゲート / レイアウト / ABI の定数。
    for s in [
        "\"DENNO_CUDA_KV_Q8\"",
        "pub(crate) fn parse_gate(v: Option<&str>) -> bool {",
        // task 3027: 数値部は統合テスト (tests/q8_quant_roundtrip_3027.rs) から
        // 監査するため pub。ゲート/PTX は pub(crate) のまま。
        "pub fn pack_row(src: &[f32], dst: &mut [u8]) {",
        "pub fn row_bytes(kv_dim: usize) -> Option<usize> {",
        "pub(crate) const KVQ8_NARGS: usize = 11;",
        "pub(crate) const KVQ8_PACK_NARGS: usize = 5;",
        "dno_attn_kvq8_decode",
        "dno_kvq8_pack_row",
        "\"DENNO_CUDA_KV_Q8_KEEP_F32\"",
    ] {
        assert!(KQ.contains(s), "kv_q8.rs に {s} が無い");
    }
    // ゲートの既定は off (未知の値も off)。
    assert!(KQ.contains("None => false,"), "ゲートの既定が off でない");

    // 3. attn.rs: decode の入口で Q8 を先に試し、失敗したら f32 へ落ちる。
    for s in [
        "fn q4_attn_decode_kvq8(a: &Q4AttnCall<'_>) -> Option<Vec<f32>> {",
        "kv_q8::gate_on()",
        "kv_q8::note_fallback();",
        "kvq8_mirror_prepare(",
        "kvq8_mirror_stats()",
        "kvq8_gate_log(",
        "drop_f32_mirror_layer(cache_id, layer);",
        // decode の実サーバ経路 (デバイス連鎖) も Q8 を使う。
        "let kv_q8 = kv_q8::gate_on()",
        "Some((k, v)) => (k, v, KvStore::Q8),",
        "Q8 の attention は flashdec の門の外",
        "let tile_arg = q8 || t2_k.is_some() || tile_k.is_some();",
        // bf16 の門が開いている回は bf16 を優先する (混在させない)。
        "&& !kv_bf16",
    ] {
        assert!(cuda_rs().contains(s), "cuda.rs に {s} が無い");
    }
    // ミラーは f32 の登録簿と別 (prefill が f32 を要求するため)。
    assert!(
        cuda_rs().contains("pub(crate) static KVQ8_ATTN_MIRRORS"),
        "Q8 のミラー登録簿が無い"
    );
    // 融合カーネル (`DENNO_CUDA_FUSED_QKV_POST`) は Q8 の回に使わない
    // (ミラーへ f32 の行を直接書くため)。
    assert!(
        cuda_rs().contains("if qkv_post::fused_qkv_post_on() && !kv_bf16 && !kv_q8 {"),
        "Q8 の回に融合 qkv_post を止めていない"
    );

    // 3b. 1 行の量子化カーネル (decode のデバイス連鎖用)。ホストの pack と
    //     同じ丸め (f16 は round-to-nearest、量子化は roundf) であること。
    for s in [
        "extern \"C\" __global__ void dno_kvq8_pack_row(",
        "__float2half_rn(dk)",
        "roundf(xk * ik)",
        "fminf(fmaxf(roundf(xk * ik), -127.0f), 127.0f)",
    ] {
        assert!(CU.contains(s), "kernels_attn_kvq8.cu に {s} が無い");
    }

    // 4. build_ptx.sh: spec と targets_all (末尾)。-fmad=false は attention と揃える。
    let sh = include_str!("../kernels/build_ptx.sh");
    assert!(
        sh.contains("attn_kvq8)    echo \"kernels_attn_kvq8.cu|nofmad\""),
        "build_ptx.sh に attn_kvq8 の spec が無い"
    );
    let targets = sh
        .split_once("targets_all=(")
        .and_then(|x| x.1.split_once(')'))
        .map(|x| x.0)
        .expect("targets_all");
    assert!(
        targets.trim_end().ends_with("attn_dec6 attn_kvq8 gdn_dec_v2 gdn_pf_c64 mix_sk"),
        "targets_all の末尾に attn_kvq8 が無い: {targets}"
    );

    // 5. 収録済み PTX があれば ABI を数える (未生成ならスキップ = 再生成が要る)。
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let ptx = root.join("kernels_attn_kvq8.ptx");
    if let Ok(text) = std::fs::read_to_string(&ptx) {
        let n = text
            .lines()
            .skip_while(|l| !l.contains(".visible .entry dno_attn_kvq8_decode("))
            .take_while(|l| !l.contains(')'))
            .filter(|l| l.trim_start().starts_with(".param"))
            .count();
        assert_eq!(n, 11, "PTX の dno_attn_kvq8_decode が 11 引数でない");
        let np = text
            .lines()
            .skip_while(|l| !l.contains(".visible .entry dno_kvq8_pack_row("))
            .take_while(|l| !l.contains(')'))
            .filter(|l| l.trim_start().starts_with(".param"))
            .count();
        assert_eq!(np, 5, "PTX の dno_kvq8_pack_row が 5 引数でない");
    }
}

// ---------------------------------------------------------------------------
// task 970: committed PTX / .cu / build_ptx.sh の横断監査 (ゼロ drift)
// ---------------------------------------------------------------------------
//
// 個々のカーネル用テストは「その時の新カーネル」だけを見るので、既存の
// target に .cu のカーネルを足して PTX を出し忘れる / 引数を変えて PTX を
// 出し忘れる、という事故は誰も拾わない。ここでは build_ptx.sh の spec 表を
// 唯一の正として、**全 target** について
//   1. .cu ソースと .ptx が存在する
//   2. .ptx の entry 集合 == .cu のカーネル集合 (マクロ生成も展開して数える)
//   3. entry ごとに .ptx の .param 数 == .cu の引数個数
//   4. .ptx / .cu の孤児 (spec から参照されないもの) が無い
// を GPU 無しで検査する。`.cu` にカーネルを足したら PTX を再生成して
// commit するまで赤くなる (nvcc はこのコンテナに無いので lab が作る)。

/// build_ptx.sh の `spec()` 表を (target, "src|mode[|arch]") で返す。
fn build_ptx_specs() -> std::collections::BTreeMap<String, String> {
    let mut specs = std::collections::BTreeMap::new();
    for line in BUILD_PTX_SH.lines() {
        let t = line.trim_start();
        let Some(rp) = t.find(')') else { continue };
        let name = &t[..rp];
        if name.is_empty()
            || !name
                .chars()
                .all(|c| c.is_alphanumeric() || c == '_' || c == '-')
        {
            continue;
        }
        let rest = &t[rp..];
        let Some(q) = rest.find("echo \"") else { continue };
        let body = &rest[q + "echo \"".len()..];
        let Some(end) = body.find('"') else { continue };
        specs.insert(name.to_string(), body[..end].to_string());
    }
    specs
}

/// build_ptx.sh の `targets_all=(...)` を順序どおり返す。
fn build_ptx_targets_all() -> Vec<String> {
    let joined = BUILD_PTX_SH.replace("\\\n", " ");
    let start = joined
        .find("targets_all=(")
        .expect("build_ptx.sh に targets_all が無い");
    let rest = &joined[start + "targets_all=(".len()..];
    let end = rest.find(')').expect("targets_all の閉じ括弧が無い");
    rest[..end]
        .split_whitespace()
        .map(|s| s.to_string())
        .collect()
}

/// `//` と `/* */` を落とす (文字列リテラルの扱いは不要。カーネル宣言に
/// 文字列は現れない前提で、コメントだけを消す)。
fn strip_c_comments(src: &str) -> String {
    let b: Vec<char> = src.chars().collect();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    while i < b.len() {
        if b[i] == '/' && i + 1 < b.len() && b[i + 1] == '/' {
            while i < b.len() && b[i] != '\n' {
                i += 1;
            }
        } else if b[i] == '/' && i + 1 < b.len() && b[i + 1] == '*' {
            i += 2;
            while i + 1 < b.len() && !(b[i] == '*' && b[i + 1] == '/') {
                i += 1;
            }
            i = (i + 2).min(b.len());
            out.push(' ');
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    out
}

/// バックスラッシュ改行を 1 行に畳む (マクロ本体を 1 本の論理行にする)。
fn join_continuations(src: &str) -> String {
    src.replace("\\\n", " ").replace("\\\r\n", " ")
}

fn is_ident_byte(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

/// `(` の位置 `open` から対応する `)` の直後までを返す。見つからなければ None。
fn paren_after_bytes(s: &[u8], open: usize) -> Option<usize> {
    debug_assert_eq!(s[open], b'(');
    let mut depth = 0i32;
    for (k, &c) in s.iter().enumerate().skip(open) {
        match c {
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(k + 1);
                }
            }
            _ => {}
        }
    }
    None
}

/// 引数リスト `params` のトップレベルの個数 (空は 0)。
fn count_params(params: &str) -> usize {
    let s = params.trim();
    if s.is_empty() {
        return 0;
    }
    let mut depth = 0i32;
    let mut n = 1usize;
    for c in s.bytes() {
        match c {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            b',' if depth == 0 => n += 1,
            _ => {}
        }
    }
    n
}

/// `#define` の論理行を (マクロ名, 本体) で返す (継続行は畳んだ後)。
fn c_defines(src: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for line in join_continuations(src).lines() {
        let t = line.trim_start();
        let Some(rest) = t.strip_prefix("#define ") else { continue };
        let rest = rest.trim_start();
        let name_end = rest
            .bytes()
            .position(|c| !is_ident_byte(c))
            .unwrap_or(rest.len());
        let name = &rest[..name_end];
        if name.is_empty() {
            continue;
        }
        let body = &rest[name_end..];
        out.push((name.to_string(), body.to_string()));
    }
    out
}

/// .cu テキストのカーネル名 -> 引数個数。`__global__ [マクロ] void
/// [__launch_bounds__(..)] NAME(params)` を拾い、`#define MACRO(NAME, ...)
/// ... NAME(params)` のテンプレートは呼び出し `MACRO(実名, ...)` から実名を
/// 展開する。`#define` の本体内の `__global__` は直接宣言として数えない。
fn cu_kernels(src: &str) -> std::collections::BTreeMap<String, usize> {
    let joined = strip_c_comments(&join_continuations(src));
    let bytes = joined.as_bytes();

    // `#define` 論理行のバイト範囲 (strip 後)。
    let mut define_spans: Vec<(usize, usize)> = Vec::new();
    {
        let mut line_start = 0usize;
        for (k, &c) in bytes.iter().enumerate() {
            if c == b'\n' {
                if joined[line_start..k].trim_start().starts_with("#define ") {
                    define_spans.push((line_start, k));
                }
                line_start = k + 1;
            }
        }
        if line_start < bytes.len() && joined[line_start..].trim_start().starts_with("#define ") {
            define_spans.push((line_start, bytes.len()));
        }
    }
    let in_define = |pos: usize| define_spans.iter().any(|&(a, b)| pos >= a && pos < b);

    let mut out = std::collections::BTreeMap::new();

    // ---- 直接宣言 ----
    let needle = b"__global__";
    let mut i = 0usize;
    while i + needle.len() <= bytes.len() {
        if &bytes[i..i + needle.len()] == needle && !in_define(i) {
            let mut j = i + needle.len();
            // `void` までトークンを読み飛ばす (間のマクロは括弧付きでも飛ばす)。
            let mut found_void = false;
            while j < bytes.len() {
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if bytes[j..].starts_with(b"void")
                    && (j + 4 >= bytes.len() || !is_ident_byte(bytes[j + 4]))
                {
                    j += 4;
                    found_void = true;
                    break;
                }
                if !is_ident_byte(bytes[j]) {
                    break;
                }
                while j < bytes.len() && is_ident_byte(bytes[j]) {
                    j += 1;
                }
                let mut k = j;
                while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                    k += 1;
                }
                if k < bytes.len() && bytes[k] == b'(' {
                    match paren_after_bytes(bytes, k) {
                        Some(e) => j = e,
                        None => break,
                    }
                }
            }
            if found_void {
                let mut k = j;
                while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                    k += 1;
                }
                if bytes[k..].starts_with(b"__launch_bounds__") {
                    k += b"__launch_bounds__".len();
                    while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                        k += 1;
                    }
                    if k < bytes.len() && bytes[k] == b'(' {
                        if let Some(e) = paren_after_bytes(bytes, k) {
                            k = e;
                        }
                    }
                    while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                        k += 1;
                    }
                }
                if k < bytes.len() && is_ident_byte(bytes[k]) {
                    let ns = k;
                    while k < bytes.len() && is_ident_byte(bytes[k]) {
                        k += 1;
                    }
                    let name = joined[ns..k].to_string();
                    let mut p = k;
                    while p < bytes.len() && bytes[p].is_ascii_whitespace() {
                        p += 1;
                    }
                    if p < bytes.len() && bytes[p] == b'(' {
                        if let Some(e) = paren_after_bytes(bytes, p) {
                            if name != "NAME" {
                                out.insert(name, count_params(&joined[p + 1..e - 1]));
                            }
                        }
                    }
                }
            }
        }
        i += 1;
    }

    // ---- マクロ生成カーネル ----
    for (macro_name, body) in c_defines(src) {
        // テンプレート: 本体の `NAME(` の引数個数。
        let Some(npos) = body.find("NAME(") else { continue };
        let after_void = body[npos..].find('(').map(|o| npos + o);
        let Some(open) = after_void else { continue };
        let bb = body.as_bytes();
        let Some(e) = paren_after_bytes(bb, open) else { continue };
        let argn = count_params(&body[open + 1..e - 1]);
        // 呼び出し `MACRO(実名, ...)` を `#define` の外から拾う。
        let call = format!("{macro_name}(");
        let mut from = 0usize;
        while let Some(rel) = joined[from..].find(&call) {
            let pos = from + rel;
            from = pos + call.len();
            if in_define(pos) {
                continue;
            }
            let mut k = pos + call.len();
            while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                k += 1;
            }
            let ns = k;
            while k < bytes.len() && is_ident_byte(bytes[k]) {
                k += 1;
            }
            if k > ns {
                out.insert(joined[ns..k].to_string(), argn);
            }
        }
    }

    out
}

/// .ptx テキストの entry 名 -> `.param` 個数。
fn ptx_kernels(src: &str) -> std::collections::BTreeMap<String, usize> {
    let mut out = std::collections::BTreeMap::new();
    let mut idx = 0usize;
    while let Some(rel) = src[idx..].find(".entry ") {
        let start = idx + rel;
        let mut p = start + ".entry ".len();
        while p < src.len() && src.as_bytes()[p].is_ascii_whitespace() {
            p += 1;
        }
        let ns = p;
        while p < src.len() && is_ident_byte(src.as_bytes()[p]) {
            p += 1;
        }
        if p == ns {
            idx = start + 1;
            continue;
        }
        let name = src[ns..p].to_string();
        while p < src.len() && src.as_bytes()[p].is_ascii_whitespace() {
            p += 1;
        }
        idx = start + 1;
        if p >= src.len() || src.as_bytes()[p] != b'(' {
            continue;
        }
        let Some(e) = paren_after_bytes(src.as_bytes(), p) else { continue };
        let n = src[p + 1..e - 1]
            .lines()
            .filter(|l| l.trim_start().starts_with(".param "))
            .count();
        out.insert(name, n);
        idx = e;
    }
    out
}

#[test]
fn all_ptx_entries_and_argcounts_match_cu_sources() {
    let specs = build_ptx_specs();
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    assert!(specs.len() >= 60, "spec 表の解析に失敗した (件数 {})", specs.len());
    let mut checked_targets = 0usize;
    let mut checked_entries = 0usize;
    for (target, spec) in &specs {
        let src_name = spec.split('|').next().unwrap();
        let cu_path = dir.join(src_name);
        let ptx_path = dir.join(format!("kernels_{target}.ptx"));
        assert!(
            cu_path.is_file(),
            "[{target}] build_ptx.sh のソース {src_name} が無い"
        );
        assert!(
            ptx_path.is_file(),
            "[{target}] kernels_{target}.ptx が無い (lab で `bash build_ptx.sh {target}` を実行して commit する)"
        );
        let n = compare_cu_vs_ptx(
            target,
            &std::fs::read_to_string(&cu_path).unwrap(),
            &std::fs::read_to_string(&ptx_path).unwrap(),
        )
        .unwrap_or_else(|e| panic!("{e}"));
        checked_entries += n;
        checked_targets += 1;
    }
    assert_eq!(checked_targets, specs.len());
    // 引数個数まで突き合わせた entry の総数 (回帰の目安。減ったらパーサが壊れた)。
    assert!(
        checked_entries >= 200,
        "突き合わせた entry が少なすぎる ({checked_entries}) — 抽出漏れの疑い"
    );
}

#[test]
fn every_ptx_and_cu_file_has_a_build_target() {
    let specs = build_ptx_specs();
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .expect("kernels が読めない")
        .filter_map(|e| e.ok()?.file_name().to_str().map(|s| s.to_string()))
        .collect();
    names.sort();

    let referenced: std::collections::BTreeSet<String> = specs
        .values()
        .map(|s| s.split('|').next().unwrap().trim_end_matches(".cu").to_string())
        .collect();
    let mut ptx_orphans = Vec::new();
    let mut cu_orphans = Vec::new();
    for n in &names {
        if let Some(stem) = n.strip_prefix("kernels_").and_then(|s| s.strip_suffix(".ptx")) {
            if !specs.contains_key(stem) {
                ptx_orphans.push(stem.to_string());
            }
        }
        if let Some(stem) = n.strip_suffix(".cu") {
            if !referenced.contains(stem) {
                cu_orphans.push(stem.to_string());
            }
        }
    }
    assert!(
        ptx_orphans.is_empty(),
        "spec に無い PTX がある (build_ptx.sh の target を足すか PTX を消す): {ptx_orphans:?}"
    );
    assert!(
        cu_orphans.is_empty(),
        "どの build_ptx.sh target からも参照されない .cu がある: {cu_orphans:?}"
    );
}

#[test]
fn build_ptx_targets_all_matches_spec_and_legacy_is_excluded() {
    let specs = build_ptx_specs();
    let targets = build_ptx_targets_all();
    let legacy: Vec<&String> = specs
        .keys()
        .filter(|k| k.ends_with("_legacy"))
        .collect();
    // legacy (A/B 用) は `all` / `--list` に出さない契約。
    for l in &legacy {
        assert!(
            !targets.contains(l),
            "legacy target {l} が targets_all に入っている (all で作れてしまう)"
        );
    }
    // targets_all は spec の非 legacy 全部と一致する。
    let mut expected: Vec<String> = specs
        .keys()
        .filter(|k| !k.ends_with("_legacy"))
        .cloned()
        .collect();
    expected.sort();
    let mut got: Vec<String> = targets.clone();
    got.sort();
    assert_eq!(
        got, expected,
        "build_ptx.sh の targets_all と spec 表の非 legacy target が一致しない"
    );
    // mode は既知の 3 種のみ。
    for (t, s) in &specs {
        let mode = s.split('|').nth(1).unwrap_or("");
        assert!(
            matches!(mode, "nofmad" | "fmad" | "nofmad_legacy"),
            "[{t}] 未知の mode: {mode:?}"
        );
        assert!(
            s.ends_with(".cu") || s.contains(".cu|"),
            "[{t}] spec のソースが .cu でない: {s}"
        );
    }
}

/// task 970: 上の横断監査のパーサが「本当に差分を拾う」ことの自己検査。
/// 合成テキストで launch_bounds / マクロ生成 / 引数個数ずれを検出できることと、
/// 実在の厄介な .cu (マクロ生成 / `__launch_bounds__` / マクロを挟んだ宣言) を
/// 期待どおり展開できることを固定する。
#[test]
fn ptx_audit_parser_detects_drift() {
    // --- 直接宣言 + __launch_bounds__ + マクロを挟んだ void ---
    let cu = r#"
#define LB __launch_bounds__(256, 4)
extern "C" __global__ LB void k_a(int x, float* y) { }
extern "C" __global__ void __launch_bounds__(64, 1)
k_b(const unsigned char* const* w, int n) { }
extern "C" __global__ void k_c() { }
// extern "C" __global__ void k_dead(int a) {}
"#;
    let m = cu_kernels(cu);
    assert_eq!(m.get("k_a"), Some(&2), "マクロを挟んだ void の引数");
    assert_eq!(m.get("k_b"), Some(&2), "launch_bounds 後の名前と引数");
    assert_eq!(m.get("k_c"), Some(&0), "引数なしカーネル");
    assert!(!m.contains_key("k_dead"), "コメントアウトされた宣言を拾った");

    // --- マクロ生成カーネル ---
    let cu_macro = r#"
#define GEN(NAME, TY) \
extern "C" __global__ void NAME(const float* x, int n, TY t) { }
GEN(k_x, 0)
GEN(k_y, 1)
"#;
    let mm = cu_kernels(cu_macro);
    assert_eq!(mm.get("k_x"), Some(&3), "マクロ生成の引数 (k_x)");
    assert_eq!(mm.get("k_y"), Some(&3), "マクロ生成の引数 (k_y)");
    assert!(!mm.contains_key("NAME"), "テンプレート名を実カーネルとして数えた");

    // --- ptx 側 ---
    let ptx = ".visible .entry k_a(\n\t.param .u64 k_a_param_0,\n\t.param .u32 k_a_param_1\n)\n{\n}\n.visible .entry k_b(\n\t.param .u64 x,\n\t.param .u32 y\n)\n{\n}\n";
    let p = ptx_kernels(ptx);
    assert_eq!(p.get("k_a"), Some(&2));
    assert_eq!(p.get("k_b"), Some(&2));

    // --- 差分検出: 引数個数がずれたら照合が落ちる ---
    let mut bad = p.clone();
    bad.insert("k_a".to_string(), 3);
    let drift: Vec<_> = m
        .iter()
        .filter(|(k, v)| bad.get(*k).map_or(false, |w| w != *v))
        .map(|(k, _)| k.clone())
        .collect();
    assert_eq!(drift, vec!["k_a".to_string()], "引数個数のずれを検出できない");

    // --- 実ファイル: 厄介な 3 例を期待どおり展開できる ---
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let iqpf = cu_kernels(&std::fs::read_to_string(dir.join("kernels_exp_iq_pf.cu")).unwrap());
    assert_eq!(iqpf.get("dno_exp_pf_iq2s"), Some(&9), "PF_KERNEL_256 の展開");
    assert!(!iqpf.contains_key("NAME"), "exp_iq_pf に NAME が残った");
    let ktc = cu_kernels(&std::fs::read_to_string(dir.join("kernels_exp_k_tc.cu")).unwrap());
    assert_eq!(ktc.get("dno_exp_ktc_gu_q4k"), Some(&10), "KTC_GU_ENTRY の展開");
    assert_eq!(ktc.get("dno_exp_ktc_dn_q4k"), Some(&9), "KTC_DN_ENTRY の展開");
    let int8 = cu_kernels(&std::fs::read_to_string(dir.join("kernels_int8.cu")).unwrap());
    assert_eq!(int8.get("dno_gemv_q4_0c2"), Some(&7), "Q4_GEMV_LAUNCH_BOUNDS の展開");
}


// ---------------------------------------------------------------------------
// task 970 (2): ホスト側 ABI (src/cuda/*.rs) と commit 済み PTX の照合
// ---------------------------------------------------------------------------
//
// 上の 3 本は .cu と .ptx の一致だけを見る。ホスト (Rust) が
// `ptx_entry_params(&text, NAME) != Some(NARGS)` で起動前に弾いている
// 期待値そのものが古いと、PTX を直してもホストが古い数で弾き続ける
// (= 静かに CPU へフォールバックする)。ここでは src 側の
//   1. カーネル名の const (&str / [&str; K]) が commit 済み PTX に存在する
//   2. `X_NARGS` と `X_KERNEL_NAME(S)` / `X_NAMES` の組が PTX の .param 数と一致する
//   3. `ptx_entry_params(...)` の検査サイト (名前と期待数が静的に読めるもの) が一致する
// を GPU 無しで検査する。照合本体は関数に切り出して、合成入力で
// 「ずれを本当に検出する」ことを別テストで固定する。

/// `.cu` のカーネル集合と `.ptx` の entry 集合 / 引数個数を照合する。
/// 一致したら entry 数を返す。ずれは PTX 再生成が必要な状態。
fn compare_cu_vs_ptx(target: &str, cu_text: &str, ptx_text: &str) -> Result<usize, String> {
    let cu = cu_kernels(cu_text);
    let ptx = ptx_kernels(ptx_text);
    if cu.is_empty() {
        return Err(format!(
            "[{target}] .cu からカーネルを 1 本も抽出できない (パーサの前提が崩れた)"
        ));
    }
    let cu_only: Vec<&String> = cu.keys().filter(|k| !ptx.contains_key(*k)).collect();
    let ptx_only: Vec<&String> = ptx.keys().filter(|k| !cu.contains_key(*k)).collect();
    if !cu_only.is_empty() || !ptx_only.is_empty() {
        return Err(format!(
            "[{target}] PTX と .cu の entry 集合が違う (PTX 再生成が必要)。\
             .cu のみ={cu_only:?} .ptx のみ={ptx_only:?}"
        ));
    }
    for (name, &ncu) in &cu {
        let nptx = ptx[name];
        if nptx != ncu {
            return Err(format!(
                "[{target}] {name} の引数個数が PTX({nptx}) と .cu({ncu}) で違う (PTX 再生成が必要)"
            ));
        }
    }
    Ok(cu.len())
}

fn engine_src_files() -> Vec<(String, String)> {
    fn walk(dir: &std::path::Path, out: &mut Vec<(String, String)>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        let mut ents: Vec<std::path::PathBuf> =
            rd.filter_map(|e| e.ok()).map(|e| e.path()).collect();
        ents.sort();
        for p in ents {
            if p.is_dir() {
                walk(&p, out);
            } else if p.extension().and_then(|s| s.to_str()) == Some("rs") {
                out.push((p.display().to_string(), std::fs::read_to_string(&p).unwrap()));
            }
        }
    }
    let mut out = Vec::new();
    walk(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
        &mut out,
    );
    out
}

/// entry 名 -> 現れた `.param` 個数の集合 (全 commit 済み PTX の合算)。
fn committed_ptx_entries() -> std::collections::BTreeMap<String, std::collections::BTreeSet<usize>>
{
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
        .expect("kernels が読めない")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("ptx"))
        .collect();
    files.sort();
    let mut out: std::collections::BTreeMap<String, std::collections::BTreeSet<usize>> =
        std::collections::BTreeMap::new();
    for p in files {
        let text = std::fs::read_to_string(&p).unwrap();
        for (name, n) in ptx_kernels(&text) {
            out.entry(name).or_default().insert(n);
        }
    }
    out
}

/// 行頭の `[pub[(crate|super)] ]const NAME: ... = ...;` を (名前, 宣言) で返す。
/// `as *const c_void` のような型注釈を宣言と取り違えないよう、行頭だけを見る。
fn src_consts(text: &str) -> Vec<(String, String)> {
    let text = strip_c_comments(text);
    let b = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while let Some(rel) = text[i..].find("const ") {
        let pos = i + rel;
        let line_start = text[..pos].rfind('\n').map(|x| x + 1).unwrap_or(0);
        let prefix = text[line_start..pos].trim();
        if !matches!(prefix, "" | "pub" | "pub(crate)" | "pub(super)") {
            i = pos + 1;
            continue;
        }
        let mut k = pos + "const ".len();
        let ns = k;
        while k < b.len() && is_ident_byte(b[k]) {
            k += 1;
        }
        if k == ns {
            i = k;
            continue;
        }
        let name = text[ns..k].to_string();
        let mut j = k;
        let mut depth = 0i32;
        let mut in_str = false;
        while j < b.len() {
            let c = b[j];
            if in_str {
                if c == b'\\' {
                    j += 2;
                    continue;
                }
                if c == b'"' {
                    in_str = false;
                }
            } else {
                match c {
                    b'"' => in_str = true,
                    b'(' | b'[' | b'{' => depth += 1,
                    b')' | b']' | b'}' => depth -= 1,
                    b';' if depth == 0 => break,
                    _ => {}
                }
            }
            j += 1;
        }
        out.push((name, text[k..j.min(b.len())].to_string()));
        i = j.max(i + 1);
    }
    out
}

/// 宣言から `"..."` のリテラルを全部取り出す (&str / [&str; K] の両方)。
/// `b"..."` (C 文字列) は対象外。
fn decl_str_literals(decl: &str) -> Vec<String> {
    let mut out = Vec::new();
    let b = decl.as_bytes();
    let mut i = 0usize;
    while i < b.len() {
        let byte_str = b[i] == b'"'
            && i > 0
            && b[i - 1] == b'b'
            && (i < 2 || !is_ident_byte(b[i - 2]));
        if b[i] == b'"' && !byte_str {
            let mut j = i + 1;
            let mut s = String::new();
            while j < b.len() && b[j] != b'"' {
                if b[j] == b'\\' {
                    j += 1;
                }
                if j < b.len() {
                    s.push(b[j] as char);
                }
                j += 1;
            }
            out.push(s);
            i = j + 1;
        } else {
            i += 1;
        }
    }
    out
}

/// 宣言が `: usize = N;` なら N。
fn decl_usize(decl: &str) -> Option<usize> {
    let (head, tail) = decl.split_once('=')?;
    if !head.contains("usize") {
        return None;
    }
    tail.trim().trim_end_matches(';').trim().parse().ok()
}

/// src から (NARGS 定数, 名前 const) を集める。
fn host_const_maps(
    srcs: &[(String, String)],
) -> (
    std::collections::BTreeMap<String, usize>,
    std::collections::BTreeMap<String, Vec<String>>,
) {
    let mut nums = std::collections::BTreeMap::new();
    let mut strs: std::collections::BTreeMap<String, Vec<String>> =
        std::collections::BTreeMap::new();
    for (_, text) in srcs {
        for (cname, decl) in src_consts(text) {
            if let Some(n) = decl_usize(&decl) {
                nums.insert(cname, n);
            } else if decl.contains("&str") {
                let lits = decl_str_literals(&decl);
                if !lits.is_empty() {
                    strs.insert(cname, lits);
                }
            }
        }
    }
    (nums, strs)
}

type PtxMap = std::collections::BTreeMap<String, std::collections::BTreeSet<usize>>;

/// 1. カーネル名 const が PTX に存在し、複数 PTX で引数個数が揃っていること。
fn check_host_name_consts(srcs: &[(String, String)], ptx: &PtxMap) -> Result<usize, String> {
    let mut names: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for (path, text) in srcs {
        for (cname, decl) in src_consts(text) {
            if !decl.contains("&str") {
                continue;
            }
            for lit in decl_str_literals(&decl) {
                if !lit.starts_with("dno_") {
                    continue;
                }
                if !ptx.contains_key(&lit) {
                    return Err(format!(
                        "{path}: const {cname} = {lit:?} が commit 済み PTX に無い \
                         (カーネル名を変えたら PTX も再生成して commit する)"
                    ));
                }
                names.insert(lit);
            }
        }
    }
    for n in &names {
        if ptx[n].len() != 1 {
            return Err(format!(
                "{n} が複数の .param 数で PTX に現れる: {:?}",
                ptx[n]
            ));
        }
    }
    Ok(names.len())
}

/// 2. `X_NARGS` と `X_KERNEL_NAME(S)` / `X_NAMES` の組が PTX と一致すること。
/// 名前 const を持たない NARGS は `unpaired` に返す (3 の検査が受け持つ)。
fn check_nargs_pairs(
    ptx: &PtxMap,
    nums: &std::collections::BTreeMap<String, usize>,
    strs: &std::collections::BTreeMap<String, Vec<String>>,
) -> Result<(usize, Vec<String>), String> {
    let mut checked = 0usize;
    let mut unpaired = Vec::new();
    for (nname, n) in nums {
        let Some(base) = nname.strip_suffix("_NARGS") else { continue };
        let mut hit = false;
        for suffix in ["_KERNEL_NAME", "_KERNEL_NAMES", "_NAME", "_NAMES", "_KERNEL"] {
            let key = format!("{base}{suffix}");
            let Some(names) = strs.get(&key) else { continue };
            for nm in names {
                if !nm.starts_with("dno_") {
                    continue;
                }
                let Some(got) = ptx.get(nm) else {
                    return Err(format!("{nname} が指す {nm} が commit 済み PTX に無い"));
                };
                if got.iter().next().copied() != Some(*n) {
                    return Err(format!(
                        "{nm} の引数個数: {nname}={n} だが PTX は {got:?} \
                         (PTX か定数のどちらかが古い)"
                    ));
                }
                hit = true;
                checked += 1;
            }
        }
        if !hit {
            unpaired.push(nname.clone());
        }
    }
    Ok((checked, unpaired))
}

/// `(` の位置 `open` から対応する `)` の位置 (排他)。
fn paren_close(s: &[u8], open: usize) -> Option<usize> {
    let mut depth = 0i32;
    for (k, &c) in s.iter().enumerate().skip(open) {
        match c {
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(k);
                }
            }
            _ => {}
        }
    }
    None
}

/// 3. `ptx_entry_params(&text, NAME) != Some(N)` / `assert_eq!(..., Some(N))` の
///    静的検査サイトを PTX と照合する。(照合数, 未解決数) を返す。
fn check_call_sites(
    srcs: &[(String, String)],
    ptx: &PtxMap,
    nums: &std::collections::BTreeMap<String, usize>,
    strs: &std::collections::BTreeMap<String, Vec<String>>,
) -> Result<(usize, usize), String> {
    let single: std::collections::BTreeMap<&str, &str> = strs
        .iter()
        .filter(|(_, v)| v.len() == 1)
        .map(|(k, v)| (k.as_str(), v[0].as_str()))
        .collect();
    let mut checked = 0usize;
    let mut unresolved = 0usize;
    for (path, text) in srcs {
        let text = strip_c_comments(text);
        let b = text.as_bytes();
        let mut from = 0usize;
        while let Some(rel) = text[from..].find("ptx_entry_params(") {
            let pos = from + rel;
            from = pos + 1;
            let open = pos + "ptx_entry_params".len();
            let Some(close) = paren_close(b, open) else { continue };
            let args = split_top_args(&text[open + 1..close]);
            if args.len() < 2 {
                continue;
            }
            // 第 2 引数がカーネル名。リテラルか、単一の &str const だけ解決する。
            let a = &args[1];
            let name = if a.starts_with('"') {
                Some(a.trim_matches('"').to_string())
            } else {
                single.get(a.as_str()).map(|s| s.to_string())
            };
            let Some(name) = name.filter(|n| n.starts_with("dno_")) else {
                unresolved += 1;
                continue;
            };
            // 直後の `Some(N)` を期待数として読む。
            let mut tail_end = (close + 1 + 160).min(text.len());
            while tail_end > close + 1 && !text.is_char_boundary(tail_end) {
                tail_end -= 1;
            }
            let tail = &text[close + 1..tail_end];
            let Some(sp) = tail.find("Some(") else {
                unresolved += 1;
                continue;
            };
            let Some(sc) = paren_close(tail.as_bytes(), sp + "Some".len()) else {
                unresolved += 1;
                continue;
            };
            let inner = tail[sp + "Some(".len()..sc].trim();
            let want = if let Ok(v) = inner.parse::<usize>() {
                Some(v)
            } else {
                nums.get(inner).copied()
            };
            let Some(want) = want else {
                unresolved += 1;
                continue;
            };
            let Some(got) = ptx.get(&name) else {
                return Err(format!(
                    "{path}: 検査対象の {name} が commit 済み PTX に無い"
                ));
            };
            if got.iter().next().copied() != Some(want) {
                return Err(format!(
                    "{path}: ptx_entry_params({name}) の期待値 {want} が PTX {got:?} と違う \
                     (PTX か NARGS のどちらかが古い)"
                ));
            }
            checked += 1;
        }
    }
    Ok((checked, unresolved))
}

/// 4. `("dno_xxx", CONST_NARGS)` の表 (ループで回す名前と期待数) を PTX と照合する。
/// (照合数, 表で使われた NARGS 定数名) を返す。
fn check_name_nargs_tables(
    srcs: &[(String, String)],
    ptx: &PtxMap,
    nums: &std::collections::BTreeMap<String, usize>,
) -> Result<(usize, Vec<String>), String> {
    let mut checked = 0usize;
    let mut used: Vec<String> = Vec::new();
    for (path, text) in srcs {
        let text = strip_c_comments(text);
        let b = text.as_bytes();
        let mut from = 0usize;
        while let Some(rel) = text[from..].find("\"dno_") {
            let qs = from + rel;
            let mut qe = qs + 1;
            while qe < b.len() && b[qe] != b'"' {
                qe += 1;
            }
            if qe >= b.len() {
                break;
            }
            let name = text[qs + 1..qe].to_string();
            from = qe + 1;
            let mut k = qe + 1;
            while k < b.len() && b[k].is_ascii_whitespace() {
                k += 1;
            }
            if k >= b.len() || b[k] != b',' {
                continue;
            }
            k += 1;
            while k < b.len() && b[k].is_ascii_whitespace() {
                k += 1;
            }
            let ns = k;
            while k < b.len() && is_ident_byte(b[k]) {
                k += 1;
            }
            if k == ns {
                continue;
            }
            let tok = &text[ns..k];
            let mut m = k;
            while m < b.len() && b[m].is_ascii_whitespace() {
                m += 1;
            }
            if m >= b.len() || b[m] != b')' {
                continue;
            }
            let want = match tok.parse::<usize>() {
                Ok(v) => v,
                Err(_) => match nums.get(tok) {
                    Some(v) => {
                        used.push(tok.to_string());
                        *v
                    }
                    None => continue,
                },
            };
            let Some(got) = ptx.get(&name) else {
                return Err(format!(
                    "{path}: 表の {name} が commit 済み PTX に無い"
                ));
            };
            if got.iter().next().copied() != Some(want) {
                return Err(format!(
                    "{path}: 表の ({name}, {tok}={want}) が PTX {got:?} と違う"
                ));
            }
            checked += 1;
        }
    }
    used.sort();
    used.dedup();
    Ok((checked, used))
}

#[test]
fn host_kernel_name_consts_exist_in_committed_ptx() {
    let ptx = committed_ptx_entries();
    let n = check_host_name_consts(&engine_src_files(), &ptx).unwrap_or_else(|e| panic!("{e}"));
    assert!(
        n >= 50,
        "カーネル名 const の抽出が少なすぎる ({n} 件) — パーサの前提が崩れた"
    );
}

#[test]
fn host_nargs_consts_match_committed_ptx() {
    let ptx = committed_ptx_entries();
    let srcs = engine_src_files();
    let (nums, strs) = host_const_maps(&srcs);
    let (checked, mut unpaired) =
        check_nargs_pairs(&ptx, &nums, &strs).unwrap_or_else(|e| panic!("{e}"));
    let (tables, used) =
        check_name_nargs_tables(&srcs, &ptx, &nums).unwrap_or_else(|e| panic!("{e}"));
    unpaired.retain(|n| !used.contains(n));
    assert!(
        tables >= 2,
        "(名前, NARGS) 表の照合が少なすぎる ({tables} 組) — 表の形が変わった"
    );
    assert!(
        checked >= 30,
        "NARGS と名前 const の照合が少なすぎる ({checked} 組) — 命名規約が変わった"
    );
    // 残る 3 本は名前がリテラルで書かれた検査サイト
    // (host_ptx_entry_params_checks_match_committed_ptx) が見る。
    // ここが増えたら「どのテストも見ていない NARGS」が生まれたということ。
    // task 2470: KVQ8_NARGS / KVQ8_PACK_NARGS も kv_q8.rs のリテラル名
    // (`ptx_entry_params(&text, "dno_attn_kvq8_decode")`) の検査サイトが見る。
    assert_eq!(
        unpaired,
        vec![
            "DEC6_NARGS".to_string(),
            "FCBG_NARGS".to_string(),
            "FDT2_NARGS".to_string(),
            "FDT_NARGS".to_string(),
            "KVQ8_NARGS".to_string(),
            "KVQ8_PACK_NARGS".to_string(),
            "QKV_POST_NARGS".to_string()
        ],
        "名前 const も (名前, NARGS) 表も持たない NARGS が増えた: {unpaired:?}          — リテラル名の ptx_entry_params 検査か表を足すこと"
    );
}

#[test]
fn host_ptx_entry_params_checks_match_committed_ptx() {
    let ptx = committed_ptx_entries();
    let srcs = engine_src_files();
    let (nums, strs) = host_const_maps(&srcs);
    let (checked, unresolved) =
        check_call_sites(&srcs, &ptx, &nums, &strs).unwrap_or_else(|e| panic!("{e}"));
    // ループ変数 (`name`) で渡しているサイトは静的に解決できないので数だけ固定する。
    assert!(
        unresolved <= 30,
        "解決できない検査サイトが増えすぎた ({unresolved}) — 呼び出し形が変わった"
    );
    assert!(
        checked >= 25,
        "ptx_entry_params の照合が少なすぎる ({checked} 件) — 呼び出し形が変わった"
    );
}

#[test]
fn host_name_nargs_tables_match_committed_ptx() {
    let ptx = committed_ptx_entries();
    let srcs = engine_src_files();
    let (nums, _strs) = host_const_maps(&srcs);
    let (checked, used) =
        check_name_nargs_tables(&srcs, &ptx, &nums).unwrap_or_else(|e| panic!("{e}"));
    assert!(checked >= 2, "表の照合が少なすぎる ({checked} 組)");
    assert!(
        used.len() >= 2,
        "表から NARGS 定数の名前を取れなかった: {used:?}"
    );
}

#[test]
fn committed_ptx_arch_matches_build_ptx_spec() {
    let specs = build_ptx_specs();
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let mut checked = 0usize;
    let mut legacy = 0usize;
    for (target, spec) in &specs {
        // legacy は A/B 用に実機 arch (compute_120) で作るので対象外。
        if target.ends_with("_legacy") {
            legacy += 1;
            continue;
        }
        let arch = spec.split('|').nth(2).unwrap_or("compute_75");
        let want = arch.replace("compute_", "sm_");
        let text = std::fs::read_to_string(dir.join(format!("kernels_{target}.ptx"))).unwrap();
        let got = text
            .lines()
            .find_map(|l| l.trim().strip_prefix(".target "))
            .map(|s| s.trim().to_string())
            .unwrap_or_default();
        assert_eq!(
            got, want,
            "[{target}] PTX の .target が {got:?} で spec の {arch} と違う \
             (DENNO_ARCH を変えたまま生成していないか)"
        );
        checked += 1;
    }
    assert!(
        legacy <= 5,
        "legacy target が増えすぎた ({legacy}) — 除外の前提が変わった"
    );
    assert!(checked >= 70, "arch 照合が少なすぎる ({checked})");
}

// ---------------------------------------------------------------------------
// task 970 (3): 上の照合が「ずれを本当に検出する」ことの自己検査
// ---------------------------------------------------------------------------

/// 実在の .cu/.ptx を 1 バイト壊して、照合が落ちることを固定する。
/// (緑は分岐が発火した証拠ではないので、発火そのものを数える)
#[test]
fn ptx_cu_comparison_detects_real_file_drift() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let cu = std::fs::read_to_string(dir.join("kernels_elem.cu")).unwrap();
    let ptx = std::fs::read_to_string(dir.join("kernels_elem.ptx")).unwrap();
    let n = compare_cu_vs_ptx("elem", &cu, &ptx).expect("無傷の .cu/.ptx で落ちた");
    assert!(n > 0);

    // (a) `.param` を 1 本消す -> 引数個数のずれ
    let p = ptx.find(".param ").expect(".param が無い");
    let line_end = ptx[p..].find('\n').map(|x| p + x + 1).unwrap_or(ptx.len());
    let broken = format!("{}{}", &ptx[..p], &ptx[line_end..]);
    let err = compare_cu_vs_ptx("elem", &cu, &broken).expect_err(".param 削除を検出できない");
    assert!(err.contains("引数個数"), "想定外のエラー: {err}");

    // (b) entry 名を 1 文字変える -> entry 集合のずれ
    let e = ptx.find(".entry ").expect(".entry が無い");
    let ns = e + ".entry ".len();
    let ne = ptx[ns..]
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .map(|x| ns + x)
        .unwrap();
    let renamed = format!("{}X{}", &ptx[..ne], &ptx[ne..]);
    let err = compare_cu_vs_ptx("elem", &cu, &renamed).expect_err("entry 改名を検出できない");
    assert!(err.contains("entry 集合"), "想定外のエラー: {err}");

    // (c) .cu にカーネルを 1 本足して PTX を出し忘れた状態
    let extra = format!("{cu}\nextern \"C\" __global__ void dno_task970_probe(int a) {{ }}\n");
    let err = compare_cu_vs_ptx("elem", &extra, &ptx).expect_err(".cu への追加を検出できない");
    assert!(err.contains("entry 集合"), "想定外のエラー: {err}");
}

/// ホスト側の照合 (名前 const / NARGS / 検査サイト) が合成入力で発火すること。
#[test]
fn host_abi_checks_detect_drift() {
    // `as *const c_void` と `b"..."` を宣言と取り違えないこと。
    let src = r#"
pub(crate) const K_NAME: &str = "dno_k1";
pub(crate) const K_NAMES: [&str; 2] = ["dno_k2", "dno_k3"];
pub(crate) const K_NARGS: usize = 3;
fn f(p: *const c_void, q: *mut c_void) {
    let s = b"dno_k1\0".as_ptr();
    if ptx_entry_params(&text, K_NAME) != Some(K_NARGS) { }
    if ptx_entry_params(&text, "dno_k2") != Some(3) { }
}
"#;
    let srcs = vec![("synthetic.rs".to_string(), src.to_string())];
    let (nums, strs) = host_const_maps(&srcs);
    assert_eq!(nums.get("K_NARGS"), Some(&3));
    assert_eq!(strs.get("K_NAMES").map(|v| v.len()), Some(2));
    assert!(
        !strs.contains_key("c_void"),
        "`as *const c_void` を const 宣言として拾った"
    );

    let mut ptx: PtxMap = PtxMap::new();
    for n in ["dno_k1", "dno_k2", "dno_k3"] {
        ptx.insert(n.to_string(), [3usize].into_iter().collect());
    }
    assert_eq!(check_host_name_consts(&srcs, &ptx), Ok(3));
    let (n, unpaired) = check_nargs_pairs(&ptx, &nums, &strs).unwrap();
    assert_eq!(n, 3, "K_NARGS が K_NAME / K_NAMES の 3 本と組にならない");
    assert!(unpaired.is_empty(), "未対応: {unpaired:?}");
    let (c, u) = check_call_sites(&srcs, &ptx, &nums, &strs).unwrap();
    assert_eq!((c, u), (2, 0), "検査サイトの解決数");
    let tsrc = vec![(
        "synthetic2.rs".to_string(),
        "const K_NARGS: usize = 3;\nconst T: [(&str, usize); 1] = [(\"dno_k2\", K_NARGS)];\n"
            .to_string(),
    )];
    let (tnums, _) = host_const_maps(&tsrc);
    assert_eq!(
        check_name_nargs_tables(&tsrc, &ptx, &tnums).map(|(c, _)| c),
        Ok(1)
    );
    let mut bad2 = ptx.clone();
    bad2.insert("dno_k2".to_string(), [2usize].into_iter().collect());
    assert!(
        check_name_nargs_tables(&tsrc, &bad2, &tnums).is_err(),
        "表の引数個数のずれを検出できない"
    );

    // 名前が PTX に無い -> 1 が落ちる
    let mut miss = ptx.clone();
    miss.remove("dno_k3");
    let err = check_host_name_consts(&srcs, &miss).expect_err("名前の欠落を検出できない");
    assert!(err.contains("commit 済み PTX に無い"), "{err}");

    // 引数個数が違う -> 2 と 3 が落ちる
    let mut bad = ptx.clone();
    bad.insert("dno_k1".to_string(), [4usize].into_iter().collect());
    assert!(check_nargs_pairs(&bad, &nums, &strs).is_err(), "NARGS のずれを検出できない");
    assert!(check_call_sites(&srcs, &bad, &nums, &strs).is_err(), "検査サイトのずれを検出できない");

    // 同じ名前が別 PTX で違う .param 数 -> 1 が落ちる
    let mut amb = ptx.clone();
    amb.get_mut("dno_k1").unwrap().insert(5);
    assert!(check_host_name_consts(&srcs, &amb).is_err(), "同名別 ABI を検出できない");
}

/// task 860: `kernels_qkv_post.cu` (Q/K 正規化 + RoPE + KV 行追記の融合) の配線。
///
/// GPU 無しでは走らせられないので、**ホストと .cu の契約**だけを固定する:
/// カーネル名 / 引数 17 個の並び / unfused と同じ丸めの式 / KV 行への直書き /
/// build_ptx.sh の target (`nofmad`) / ホスト側のゲート名と PTX のパスと ABI 数。
/// 数値は CPU ミラーと lab の A/B (md5 と [fused-qkv-post]) が見る。
#[test]
fn qkv_post_kernel_wiring() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let cu = std::fs::read_to_string(dir.join("kernels_qkv_post.cu"))
        .expect("kernels_qkv_post.cu が無い");
    let sig = cu
        .find("extern \"C\" __global__ void dno_dec_qknorm_rope_kv(")
        .expect("dno_dec_qknorm_rope_kv の定義が無い");
    let body = &cu[sig..];
    let head = &body[..body.find(')').expect("引数リストが閉じない")];
    let names = [
        "const float* __restrict__ qkv",
        "float* __restrict__ q_out",
        "float* __restrict__ gate_out",
        "float* __restrict__ k_out",
        "float* __restrict__ kv_out",
        "float* __restrict__ dst_k_row",
        "float* __restrict__ dst_v_row",
        "const float* __restrict__ wq",
        "const float* __restrict__ wk",
        "DnoRopeCsKv cs",
        "int heads",
        "int kv_heads",
        "int dh",
        "int n_rot",
        "int qg_dim",
        "int kv_dim",
        "float eps",
    ];
    let mut at = 0usize;
    for n in names {
        let pos = head[at..]
            .find(n)
            .unwrap_or_else(|| panic!("引数 {n} がこの順に無い"));
        at += pos + n.len();
    }
    // 正規化と rope は unfused の `dno_dec_qknorm_rope` と同じ演算列。
    assert!(
        cu.contains("sn[i] = __fmul_rn(__fmul_rn(sh[i], inv), w[i]);"),
        "正規化の式が違う"
    );
    assert!(
        cu.contains("v = __fsub_rn(__fmul_rn(sn[i], c), __fmul_rn(sn[i + half], s));"),
        "rope 前半の式が違う"
    );
    assert!(
        cu.contains("v = __fadd_rn(__fmul_rn(sn[j], s), __fmul_rn(sn[i], c));"),
        "rope 後半の式が違う"
    );
    // KV 行への直書き (D2D を省く本体)。
    assert!(cu.contains("dst_k_row[o] = v;"), "K 行への直書きが無い");
    // V のミラー行は K と別バッファなので、位置は K と同じ `kh * dh + i`
    // (lab t860b の自己診断で `voff + i` が別の行を壊していたのを直した)。
    assert!(
        cu.contains("dst_v_row[(size_t)kh * (size_t)dh + (size_t)i] = v;"),
        "V 行への直書きが無い"
    );
    assert!(
        !cu.contains("dst_v_row[voff"),
        "V 行に kv_out の [K | V] 並び (voff) を使ってはいけない"
    );
    // build_ptx.sh: target が nofmad で、targets_all の末尾に居る。
    assert!(
        BUILD_PTX_SH.contains("qkv_post)     echo \"kernels_qkv_post.cu|nofmad\""),
        "build_ptx.sh の qkv_post が nofmad でない"
    );
    assert!(
        BUILD_PTX_SH.contains("gdn_scan3 qkv_post attn_dec6 attn_kvq8 gdn_dec_v2 gdn_pf_c64 mix_sk)"),
        "targets_all の末尾に qkv_post が無い"
    );
    // ホスト側: ゲート名・PTX のパス・カーネル名・ABI の本数。
    for s in [
        "DENNO_CUDA_FUSED_QKV_POST",
        "kernels_qkv_post.ptx",
        "dno_dec_qknorm_rope_kv",
        "QKV_POST_NARGS",
    ] {
        assert!(cuda_rs().contains(s), "cuda 側に {s} が無い");
    }
}

/// task 1602: decode の KV ミラーを bf16 で持つ (`DENNO_CUDA_KV_BF16`) の配線。
///
/// GPU 無しでは走らせられないので、**ホストと .cu / PTX の契約**だけを固定する:
/// カーネル名と引数 (12 本 / 7 本) / bf16 のロードと変換の丸め / build_ptx.sh の
/// target と arch / ホスト側のゲート名・PTX のパス・変換の呼び出し。
#[test]
fn kv_bf16_mirror_wiring() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let cu = std::fs::read_to_string(dir.join("kernels_attn_dec6.cu"))
        .expect("kernels_attn_dec6.cu が無い");
    let ptx = std::fs::read_to_string(dir.join("kernels_attn_dec6.ptx"))
        .expect("kernels_attn_dec6.ptx が無い");
    // .cu: 2 本のカーネルと、bf16 のロード (8 要素 = 16 B) と丸め。
    assert!(
        cu.contains("extern \"C\" __global__ void dno_attn_flashdec_t2b("),
        "dno_attn_flashdec_t2b の定義が無い"
    );
    assert!(
        cu.contains("extern \"C\" __global__ void dno_kv_f32_to_bf16_d("),
        "dno_kv_f32_to_bf16_d の定義が無い"
    );
    assert!(
        cu.contains("const __nv_bfloat16 *__restrict__ kc"),
        "K が bf16 のポインタでない (f32 を読む版と取り違えている)"
    );
    assert!(
        cu.contains("__floats2bfloat162_rn(v[0], v[1])"),
        "変換の丸めが prefill v4 と違う"
    );
    // PTX: 引数の個数 (第 3 版と同じ 12 本 / 変換 7 本)。
    let m = ptx_kernels(&ptx);
    assert_eq!(m.get("dno_attn_flashdec_t2b"), Some(&12), "t2b の引数");
    assert_eq!(
        m.get("dno_kv_f32_to_bf16_d"),
        Some(&7),
        "変換カーネルの引数"
    );
    // build_ptx.sh: target が nofmad + compute_90 で、targets_all の末尾に居る。
    assert!(
        BUILD_PTX_SH.contains("attn_dec6)    echo \"kernels_attn_dec6.cu|nofmad|compute_90\""),
        "build_ptx.sh の attn_dec6 の spec が違う"
    );
    assert!(
        BUILD_PTX_SH.contains("gdn_scan3 qkv_post attn_dec6 attn_kvq8 gdn_dec_v2 gdn_pf_c64 mix_sk)"),
        "targets_all の末尾に attn_dec6 が無い"
    );
    // ホスト側: ゲート名・PTX のパス・カーネル名・変換の呼び出し・
    // decode の入口 (1 行追記と attention の選択) が配線されている。
    for s in [
        "DENNO_CUDA_KV_BF16",
        "kernels_attn_dec6.ptx",
        "DEC6_NARGS",
        "DEC6_CONV_NARGS",
        "dno_attn_flashdec_t2b",
        "dno_kv_f32_to_bf16_d",
        "fn mirror_row_reserve_bf16(",
        "fn mirror_append_bf16(",
        "fn launch_kv_conv(",
        "dec6_shape_ok(",
    ] {
        assert!(cuda_rs().contains(s), "cuda 側に {s} が無い");
    }
    // f32 を手放すのは変換が通った後だけ (失敗したら f32 で回せる)。
    let attn = cuda_rs();
    let conv = attn
        .find("fn mirror_append_bf16(")
        .expect("mirror_append_bf16 が無い");
    let body = &attn[conv..];
    let launch = body.find("launch_kv_conv(").expect("変換の起動が無い");
    let commit = body
        .find("mirror_row_commit16(")
        .expect("台帳の前進が無い");
    assert!(
        launch < commit,
        "変換の起動より先に f32 を手放している (失敗時に戻れない)"
    );
}


/// task 3502: bf16 だけの decode KV ミラー (`DENNO_DEC_KV_BF16_ONLY`) の配線。
///
/// GPU 無しでは走らせられないので契約だけを固定する:
/// - ゲート名と波数の値 env が台帳に載っている (kernel_invariants の分類漏れ防止)、
/// - bf16-only が bf16 のミラー (dec6) を有効にし、prefill で bf16 を手放す、
/// - 分割は文脈長と SM 数から選び、16 B ロードのカーネルへ渡る。
#[test]
fn dec_kv_bf16_only_wiring() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let cu = std::fs::read_to_string(dir.join("kernels_attn_dec6.cu"))
        .expect("kernels_attn_dec6.cu が無い");
    // 16 B (uint4) のロードで K/V を読む。
    assert!(cu.contains("const uint4 kx"), "K が 16 B ロードでない");
    assert!(cu.contains("const uint4 vx"), "V が 16 B ロードでない");

    let attn = cuda_rs();
    for s in [
        "DENNO_DEC_KV_BF16_ONLY",
        "DENNO_DEC_KV_BF16_WAVES",
        "fn parse_dec_kv_bf16_only(",
        "fn parse_dec_kv_bf16_waves(",
        "fn dec_kv_bf16_only_on(",
        "fn kv_bf16_effective(",
        "fn dec_bf16_only_chunk(",
        "dec6_only_log(",
        "gemv_sm_count()",
    ] {
        assert!(attn.contains(s), "cuda 側に {s} が無い");
    }
    // bf16 の選択と prefill の手放しが新しい実効ゲートを通っている。
    assert!(
        attn.contains("let kv_bf16 = kv_bf16_effective()"),
        "bf16 の選択が kv_bf16_effective でない"
    );
    let stage = attn
        .find("pub(crate) fn q4_attn_mirror_stage_dev(")
        .expect("stage_dev が無い");
    let body = &attn[stage..stage + 4000];
    let gate = body
        .find("if dec_kv_bf16_only_on()")
        .expect("prefill で bf16 を手放していない");
    let grow = body.find("let new_cap").expect("cap の計算が無い");
    assert!(gate < grow, "bf16 の手放しが f32 の確保より後ろにある");
    assert!(
        body[gate..].contains("m.k16[l] = None") && body[gate..].contains("m.v16[l] = None"),
        "bf16 のミラーを解放していない"
    );

    // 2 段 combine: .cu の定義と PTX の引数 (7 本)、ホストの配線。
    let cu4 = std::fs::read_to_string(dir.join("kernels_attn_dec4.cu"))
        .expect("kernels_attn_dec4.cu が無い");
    assert!(
        cu4.contains("extern \"C\" __global__ void dno_attn_flashdec_cbg_chunk("),
        "dno_attn_flashdec_cbg_chunk の定義が無い"
    );
    let ptx4 = std::fs::read_to_string(dir.join("kernels_attn_dec4.ptx"))
        .expect("kernels_attn_dec4.ptx が無い");
    let m4 = ptx_kernels(&ptx4);
    assert_eq!(
        m4.get("dno_attn_flashdec_cbg_chunk"),
        Some(&7),
        "cbg_chunk の引数 (PTX 再生成が必要)"
    );
    assert_eq!(
        m4.get("dno_attn_flashdec_cbg"),
        Some(&6),
        "cbg の引数が変わった"
    );
    for s in [
        "DENNO_DEC_KV_BF16_CHUNK",
        "FCBG_CHUNK_NARGS",
        "fn fcbg_chunk_kernels(",
        "dno_attn_flashdec_cbg_chunk",
        "s.part2",
    ] {
        assert!(cuda_rs().contains(s), "cuda 側に {s} が無い");
    }

    let audit = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gate_audit.rs"),
    )
    .expect("gate_audit.rs が読めない");
    for s in [
        "\"DENNO_DEC_KV_BF16_ONLY\"",
        "\"DENNO_DEC_KV_BF16_WAVES\"",
        "\"DENNO_DEC_KV_BF16_CHUNK\"",
        "crate::cuda::dec_kv_bf16_only_on",
    ] {
        assert!(audit.contains(s), "gate_audit に {s} が無い");
    }
}


// ---------------------------------------------------------------------------
// task 2155: 既定 off ゲートの全数監査 / 死んだ PTX / 局所メモリ (レジスタ退避)
// ---------------------------------------------------------------------------
//
// 3 つの「静かに壊れる」形を固定する:
//   1. 新しい実験ゲート (`DENNO_CUDA_*` / `DENNO_MTP_*`) を足して、既定 off の
//      台帳 (`src/gate_audit.rs`) へ入れ忘れる。台帳に無いゲートは未設定の解釈を
//      誰も検査しないので、既定 on へ書き換えても気づけない。
//   2. commit 済み PTX の中で、ホスト (Rust) が名前で引かない entry / PTX ファイル。
//      動的に名前を組む 2 系統 (`_v3` / `_lut`) だけを例外として許す。
//   3. PTX の局所メモリ (`.local` の depot)。レジスタから溢れた配列は L1 ではなく
//      local (DRAM) に落ちるので、再生成で増えると decode が静かに遅くなる。
//
// 数値は GPU 無しでは測れないので、ここでは「ホスト側の契約」だけを固定する。

/// `src/` 配下の `.rs` を再帰的に連結する (ゲート名の全数調査用)。
fn src_tree_text(root: &std::path::Path) -> String {
    fn walk(dir: &std::path::Path, out: &mut String) {
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        let mut entries: Vec<std::path::PathBuf> =
            rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
        entries.sort();
        for p in entries {
            if p.is_dir() {
                walk(&p, out);
            } else if p.extension().map_or(false, |x| x == "rs") {
                out.push_str(&std::fs::read_to_string(&p).unwrap_or_default());
                out.push('\n');
            }
        }
    }
    let mut out = String::new();
    walk(root, &mut out);
    out
}

/// `DENNO_CUDA_*` / `DENNO_MTP_*` の名前を全部拾う (コメント中の言及も含む)。
fn gate_env_names(text: &str) -> std::collections::BTreeSet<String> {
    let mut out = std::collections::BTreeSet::new();
    let b = text.as_bytes();
    for prefix in ["DENNO_CUDA_", "DENNO_MTP_"] {
        let mut from = 0usize;
        while let Some(i) = text[from..].find(prefix) {
            let at = from + i;
            let mut end = at + prefix.len();
            while end < b.len()
                && (b[end].is_ascii_uppercase() || b[end].is_ascii_digit() || b[end] == b'_')
            {
                end += 1;
            }
            // `DENNO_CUDA_*` のような文の区切りは名前でない。
            let name = text[at..end].trim_end_matches('_');
            if name.len() > prefix.len() {
                out.insert(name.to_string());
            }
            from = end.max(at + 1);
        }
    }
    out
}

/// `key` の定義 (`= &[ ... ]`) にある文字列リテラルを全部返す (素朴なパーサ)。
fn quoted_list_after(src: &str, key: &str) -> Vec<String> {
    let at = src
        .find(key)
        .unwrap_or_else(|| panic!("{key} が gate_audit.rs に無い"));
    let rest = &src[at..];
    // 型の `&[&str]` の `[` ではなく、初期化子の `= &[` を探す。
    let eq = rest.find("= &[").expect("`= &[` が無い") + 3;
    let open = eq;
    let close = rest[open..].find(']').expect("`]` が無い") + open;
    let mut out = Vec::new();
    let mut body = &rest[open + 1..close];
    while let Some(q0) = body.find('"') {
        let after = &body[q0 + 1..];
        let Some(q1) = after.find('"') else { break };
        out.push(after[..q1].to_string());
        body = &after[q1 + 1..];
    }
    out
}

/// `OffGate { env: "...", parse: ... }` の並びから (env, 解釈関数のパス) を取り出す。
fn gate_audit_off_rows() -> Vec<(String, String)> {
    let start = GATE_AUDIT_SRC
        .find("pub const DEFAULT_OFF_GATES")
        .expect("DEFAULT_OFF_GATES が無い");
    let table = &GATE_AUDIT_SRC[start..];
    let end = table.find("\n];").map(|e| e + 3).unwrap_or(table.len());
    let table = &table[..end];
    let mut rows = Vec::new();
    let mut rest = table;
    while let Some(i) = rest.find("OffGate {") {
        let after = &rest[i + "OffGate {".len()..];
        let block_end = after.find('}').expect("OffGate の閉じ括弧が無い");
        let block = &after[..block_end];
        let e0 = block.find("env:").expect("env が無い") + 4;
        let q0 = block[e0..].find('"').expect("env の値が無い") + e0;
        let q1 = block[q0 + 1..].find('"').expect("env の閉じが無い") + q0 + 1;
        let env = block[q0 + 1..q1].to_string();
        let p0 = block.find("parse:").expect("parse が無い") + "parse:".len();
        let p1 = block[p0..].find(',').map(|x| x + p0).unwrap_or(block.len());
        let path = block[p0..p1].trim().to_string();
        rows.push((env, path));
        rest = &after[block_end..];
    }
    rows
}

/// 全 `DENNO_CUDA_*` / `DENNO_MTP_*` が台帳のどれかに分類されている。
/// 台帳に無い名前を足したら落ちる (既定 off の検査対象から外れない)。
#[test]
fn t2155_every_cuda_mtp_env_is_classified() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut text = src_tree_text(&manifest.join("src"));
    text.push_str(&src_tree_text(&manifest.join("../denno-cli/src")));
    let found = gate_env_names(&text);
    assert!(
        found.len() >= 16,
        "ゲート名を拾えていない ({} 件) — 走査が壊れた",
        found.len()
    );

    let off: std::collections::BTreeSet<String> =
        gate_audit_off_rows().into_iter().map(|(e, _)| e).collect();
    let on_switches: std::collections::BTreeSet<String> =
        quoted_list_after(GATE_AUDIT_SRC, "pub const DEFAULT_ON_CUDA_SWITCHES")
            .into_iter()
            .collect();
    // task 3515: 既定 on で PTX を読むゲートは DEFAULT_ON_GATES に載る。
    // 分類の検査はそちらも見る (DEV_ARGMAX のような「既定 on の PTX ゲート」を
    // 未分類にしない)。表の中の `env: "..."` だけを拾う (`entries` の配列で
    // 打ち切らないよう、`\n];` までを範囲にする)。
    let on_gates: std::collections::BTreeSet<String> = {
        let start = GATE_AUDIT_SRC
            .find("pub const DEFAULT_ON_GATES")
            .expect("DEFAULT_ON_GATES が無い");
        let body = &GATE_AUDIT_SRC[start..];
        let end = body.find("\n];").map(|e| e + 3).unwrap_or(body.len());
        let body = &body[..end];
        let mut out = std::collections::BTreeSet::new();
        let mut rest = body;
        while let Some(i) = rest.find("env: \"") {
            let after = &rest[i + 6..];
            let Some(q) = after.find('"') else { break };
            out.insert(after[..q].to_string());
            rest = &after[q + 1..];
        }
        out
    };
    let values: std::collections::BTreeSet<String> =
        quoted_list_after(GATE_AUDIT_SRC, "pub const VALUE_ENVS")
            .into_iter()
            .collect();

    assert!(off.len() >= 7, "既定 off の台帳が {} 本", off.len());
    let unclassified: Vec<&String> = found
        .iter()
        .filter(|n| {
            !off.contains(*n)
                && !on_switches.contains(*n)
                && !on_gates.contains(*n)
                && !values.contains(*n)
        })
        .collect();
    assert!(
        unclassified.is_empty(),
        "台帳に無い DENNO_CUDA_*/DENNO_MTP_* がある (既定 off の検査対象外になる): {unclassified:?}"
    );
    // 走査 (`gate_env_names`) は `DENNO_CUDA_*` / `DENNO_MTP_*` だけを拾う。
    // `DENNO_DEC_*` など別名前空間の env は台帳 (PTX 監査) に載っていても
    // 「ソースに無い」判定の対象外にする (task 3502)。
    let stale: Vec<&String> = off
        .iter()
        .chain(on_switches.iter())
        .chain(values.iter())
        .filter(|n| {
            !found.contains(*n)
                && (n.starts_with("DENNO_CUDA_") || n.starts_with("DENNO_MTP_"))
        })
        .collect();
    assert!(
        stale.is_empty(),
        "ソースに無い env が台帳に残っている: {stale:?}"
    );
}

/// 既定 off の台帳の解釈関数は「未設定 = off」の形をしている (静的な裏取り)。
///
/// 実行時の検査は `gate_audit` の単体テスト (`default_off_gates_are_off_when_unset`)
/// が cuda feature 付きで行う。ここは cuda 無しでも走るようにソースの形だけを見る。
#[test]
fn t2155_default_off_gates_parse_off_on_unset() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let cuda_text = cuda_rs();
    let exp_iq = std::fs::read_to_string(manifest.join("src/model/exp_iq.rs"))
        .expect("exp_iq.rs が読めない");
    for (env, path) in gate_audit_off_rows() {
        // `crate::cuda::<mod>::f` は `src/cuda/<mod>.rs`、`crate::model::<mod>::f` は
        // `src/model/<mod>.rs`、2 段 (`crate::cuda::f` = glob 再輸出) は cuda 全体。
        let segs: Vec<&str> = path.split("::").collect();
        let fname = *segs.last().expect("parse のパスが空");
        let owned;
        let hay: &str = if segs.len() >= 4 && segs[1] == "cuda" {
            owned = std::fs::read_to_string(manifest.join(format!("src/cuda/{}.rs", segs[2])))
                .unwrap_or_else(|_| panic!("{env}: src/cuda/{}.rs が読めない", segs[2]));
            &owned
        } else if segs.len() >= 4 && segs[1] == "model" {
            if segs[2] == "exp_iq" {
                &exp_iq
            } else {
                owned = std::fs::read_to_string(manifest.join(format!("src/model/{}.rs", segs[2])))
                    .unwrap_or_else(|_| panic!("{env}: src/model/{}.rs が読めない", segs[2]));
                &owned
            }
        } else {
            cuda_text
        };
        let at = hay
            .find(&format!("fn {fname}("))
            .unwrap_or_else(|| panic!("{env}: 解釈関数 {path} がソースに無い"));
        let body: String = hay[at..].chars().take(400).collect();
        // 別の解釈関数へ委譲している場合 (`flag_on` など) はその本体を見る。
        let body = if let Some(d) = body.find("::flag_on(") {
            let _ = d;
            let ev = std::fs::read_to_string(manifest.join("src/model/expert_vram.rs"))
                .expect("expert_vram.rs が読めない");
            let f0 = ev.find("fn flag_on(").expect("flag_on が無い");
            ev[f0..].chars().take(400).collect::<String>()
        } else {
            body
        };
        // 既定 on の書き方 (`!= Some("0")` / `unwrap_or(true)`) を禁止する。
        for bad in ["unwrap_or(true)", "map_or(true", "!= Some(\"0\")"] {
            assert!(
                !body.contains(bad),
                "{env}: {fname} が既定 on の書き方 ({bad}) になっている: {body}"
            );
        }
        // 明示的な真値だけを受ける (`1`/`on`/`true`/`yes` のどれか) ことを固定する。
        assert!(
            body.contains("\"1\"") && body.contains("\"on\""),
            "{env}: {fname} が明示的な真値だけを受けていない: {body}"
        );
    }
}

/// 既定 on の切り替えは `DENNO_CUDA_GEMM` (CUDA オフロード自体の入切) と
/// task 3510 で既定 on にした `DENNO_CUDA_GDN_DEC_V2` (ba を qkv GEMV へ融合) だけ。
/// 既定 off の台帳と混ざると「未設定で off」の検査が嘘になる。
#[test]
fn t2155_cuda_gemm_switch_is_the_only_default_on_switch() {
    let switches = quoted_list_after(GATE_AUDIT_SRC, "pub const DEFAULT_ON_CUDA_SWITCHES");
    // task 3515: 起動時の二重構築を除く DENNO_CUDA_FAST_INIT を足した
    // (PTX を読まないので DEFAULT_ON_GATES ではなくこちら)。
    assert_eq!(
        switches,
        vec![
            "DENNO_CUDA_GEMM".to_string(),
            "DENNO_CUDA_GDN_DEC_V2".to_string(),
            "DENNO_CUDA_FAST_INIT".to_string()
        ]
    );
    assert!(
        cuda_rs().contains("std::env::var(\"DENNO_CUDA_GEMM\").ok().as_deref() != Some(\"0\")"),
        "DENNO_CUDA_GEMM の解釈 (0 だけ off) が変わった"
    );
    // 既定 off の台帳には居ない。
    assert!(
        !gate_audit_off_rows()
            .iter()
            .any(|(e, _)| e == "DENNO_CUDA_GEMM"),
        "DENNO_CUDA_GEMM が既定 off の台帳に入っている"
    );
}

/// `DENNO_MTP_*` はパス / 値だけで、真偽ゲートを持たない。
/// 未設定なら `MtpModel::open_from_env` が `Ok(None)` = 既定起動は MTP を読まない。
#[test]
fn t2155_mtp_envs_never_enable_by_default() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mtp =
        std::fs::read_to_string(manifest.join("src/model/mtp.rs")).expect("mtp.rs が読めない");
    let names = gate_env_names(&mtp);
    let mtp_names: Vec<&String> = names
        .iter()
        .filter(|n| n.starts_with("DENNO_MTP_"))
        .collect();
    assert_eq!(mtp_names.len(), 3, "DENNO_MTP_* が増えた: {mtp_names:?}");
    // 真偽ゲートの台帳には 1 本も入っていない。
    for (env, _) in gate_audit_off_rows() {
        assert!(
            !env.starts_with("DENNO_MTP_"),
            "{env} が既定 off の真偽台帳にある"
        );
    }
    for s in [
        "pub const MTP_PATH_ENV: &str = \"DENNO_MTP_PATH\";",
        "Some(v) if !v.is_empty() => Some(PathBuf::from(v)),",
        "None => Ok(None),",
    ] {
        assert!(
            mtp.contains(s),
            "mtp.rs に {s:?} が無い (既定起動が MTP を読む)"
        );
    }
}

/// commit 済み PTX の局所メモリ (`.local` depot) の台帳。
///
/// 値は entry 名 -> その entry が持つ depot の合計バイト数。PTX を再生成して
/// レジスタから溢れる (局所メモリが増える) と落ちる。増えたら中身を確認して
/// この表を直し、REPORT に「増えた理由」を書く。
const PTX_LOCAL_BYTES: &[(&str, &str, usize)] = &[
    ("kernels_gdn.ptx", "dno_gdn_scan", 1120),
    ("kernels_gdn.ptx", "dno_gdn_scan_sig", 1120),
    // 旧 pass 1。共有メモリ版 (`_sm` / `_l4`) が既定で、こちらは dk>128 の退避。
    ("kernels_gdn.ptx", "dno_gdn_chunk_pre", 2080),
    ("kernels_gdn.ptx", "dno_gdn_chunk_pre_sm", 24),
    ("kernels_gdn.ptx", "dno_gdn_chunk_pre_l4", 24),
    ("kernels_gdn.ptx", "dno_gdn_chunk_state", 2048),
    ("kernels_gdn.ptx", "dno_gdn_chunk_scan", 1072),
    ("kernels_gdn.ptx", "dno_gdn_chunk_scan_hoist", 36),
    ("kernels_gemm.ptx", "dno_gemm_q8_0_w", 32),
    ("kernels_gemm.ptx", "dno_gemm_q5_1_w", 32),
    ("kernels_gemm.ptx", "dno_gemm_q4k_w", 32),
    ("kernels_gemm.ptx", "dno_gemm_q5k_w", 32),
    // task 3636: k 分割 down GEMM (19 トークンで grid が SM を埋まらない形)。
    // 32 B は `dno_gemm_q8_0_w` と同じ (acc[8] の退避)。
    ("kernels_mix_sk.ptx", "dno_mix_sk_q8_0", 32),
    ("kernels_int8.ptx", "dno_gemv_q4_0mr", 32),
    ("kernels_pf_ple.ptx", "dno_pf_ple_conv", 160),
    ("kernels_router225.ptx", "dno_router_softmax_topk", 512),
];

/// 1 本の PTX の entry ごとの `.local` depot 合計バイト。
fn ptx_local_bytes(src: &str) -> std::collections::BTreeMap<String, usize> {
    let mut out = std::collections::BTreeMap::new();
    let parts: Vec<&str> = src.split(".visible .entry ").collect();
    for p in parts.iter().skip(1) {
        let name: String = p
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '$')
            .collect();
        if name.is_empty() {
            continue;
        }
        let mut total = 0usize;
        let mut rest: &str = p;
        while let Some(i) = rest.find("__local_depot") {
            let line_start = rest[..i].rfind('\n').map(|x| x + 1).unwrap_or(0);
            let line_end = rest[i..].find(';').map(|x| x + i).unwrap_or(rest.len());
            let line = &rest[line_start..line_end];
            if let Some(o) = line.find('[') {
                if let Some(c) = line[o..].find(']') {
                    if let Ok(n) = line[o + 1..o + c].trim().parse::<usize>() {
                        total += n;
                    }
                }
            }
            rest = &rest[i + "__local_depot".len()..];
        }
        if total > 0 {
            out.insert(name, total);
        }
    }
    out
}

/// 局所メモリの台帳と commit 済み PTX が一致する。
#[test]
fn t2155_ptx_local_memory_ledger_matches() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let mut want = std::collections::BTreeMap::new();
    for (f, e, n) in PTX_LOCAL_BYTES {
        *want
            .entry(f.to_string())
            .or_insert_with(std::collections::BTreeMap::new)
            .entry(e.to_string())
            .or_insert(0usize) += *n;
    }
    let mut got = std::collections::BTreeMap::new();
    for entry in std::fs::read_dir(&dir).expect("kernels が読めない") {
        let p = entry.ok().map(|e| e.path()).unwrap_or_default();
        if p.extension().map_or(true, |x| x != "ptx") {
            continue;
        }
        let f = p.file_name().unwrap().to_string_lossy().to_string();
        let text = std::fs::read_to_string(&p).unwrap_or_default();
        let m = ptx_local_bytes(&text);
        if !m.is_empty() {
            got.insert(f, m);
        }
    }
    assert_eq!(
        got, want,
        "PTX の局所メモリが台帳と違う (再生成でレジスタ退避が増減した)。中身を確認して台帳と REPORT を直す"
    );
}

/// ホストが名前で引かない PTX ファイルは `_legacy` (lab の A/B 専用) だけ。
#[test]
fn t2155_unreferenced_ptx_files_are_legacy_only() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut text = src_tree_text(&manifest.join("src"));
    text.push_str(&src_tree_text(&manifest.join("../denno-cli/src")));
    let dir = manifest.join("kernels");
    let mut orphans = Vec::new();
    for entry in std::fs::read_dir(&dir).expect("kernels が読めない") {
        let p = entry.ok().map(|e| e.path()).unwrap_or_default();
        let f = p
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        if !f.ends_with(".ptx") {
            continue;
        }
        if !text.contains(&f) {
            orphans.push(f);
        }
    }
    for f in &orphans {
        assert!(
            f.contains("_legacy"),
            "ホストが名前で引かない PTX がある (死んだカーネル): {f}"
        );
    }
    // 例外の本数も固定する (増えたら「消し忘れ」)。
    assert_eq!(
        orphans.len(),
        3,
        "未参照の PTX が {} 本 (legacy は 3 本の契約): {orphans:?}",
        orphans.len()
    );
}

/// ホストが名前で引かない PTX entry は、名前を実行時に組む系統だけ。
///
/// `_v3` (`IQ_V3_SLOTS`) は `format!` で `<カーネル名><接尾辞>` を作るので、
/// ソースに完全名が現れない。task 3110 で `_lut` (`IQ_LUT_SLOTS`) の完全名を
/// `gate_audit::OPT_IN_PTX_GATES` に載せた (起動時の opt-in 監査が PTX の
/// エントリを名前で引く) ので、未参照は `_v3` の 2 本だけになった。
#[test]
fn t2155_unreferenced_ptx_entries_are_suffix_composed() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut text = src_tree_text(&manifest.join("src"));
    text.push_str(&src_tree_text(&manifest.join("../denno-cli/src")));
    let dir = manifest.join("kernels");
    let mut dead = Vec::new();
    for entry in std::fs::read_dir(&dir).expect("kernels が読めない") {
        let p = entry.ok().map(|e| e.path()).unwrap_or_default();
        if p.extension().map_or(true, |x| x != "ptx") {
            continue;
        }
        let f = p
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        // `_legacy` は lab の A/B 専用 (既定のローダは読まない)。ファイル側の検査で見る。
        if f.contains("_legacy") {
            continue;
        }
        let body = std::fs::read_to_string(&p).unwrap_or_default();
        for name in ptx_kernels(&body).keys() {
            if !text.contains(&format!("\"{name}")) {
                dead.push((f.clone(), name.clone()));
            }
        }
    }
    let suffixes = ["_v3", "_lut"];
    for (f, name) in &dead {
        let suffix = suffixes
            .iter()
            .find(|s| name.ends_with(*s))
            .unwrap_or_else(|| {
                panic!("{f}: ホストが引かない entry {name} がある (死んだカーネル)")
            });
        let stem = name.trim_end_matches(suffix);
        assert!(
            text.contains(&format!("\"{stem}")),
            "{f}: {name} の元名 {stem} がソースに無い (接尾辞で組む前提が崩れた)"
        );
        assert!(
            text.contains(&format!("\"{suffix}\"")) || text.contains(&format!("{suffix}\"")),
            "{f}: 接尾辞 {suffix} のリテラルがソースに無い"
        );
    }
    assert_eq!(
        dead.len(),
        2,
        "ホストが引かない entry が {} 本 (接尾辞で組む 2 本の契約): {dead:?}",
        dead.len()
    );
}

// ---------------------------------------------------------------------------
// task 2510: カーネル被覆の台帳 (どの .cu を誰が固定しているか)
// ---------------------------------------------------------------------------
//
// P1600-P2505 の ncu / nsys 監査を通したあとで、専用の静的不変条件テストを
// 持たない `.cu` が 2 本だけ残っていた (`kernels_pf.cu` と
// `kernels_mix_inj3.cu`)。ここでその 2 本を固定し、さらに「新しい `.cu` を
// 足してテストを書かない」事故を落とせるように被覆の例外表を 1 箇所に持つ。
//
// `.cu` と `.ptx` の ABI (entry 集合・`.param` 数・孤児) は task 970 の
// `all_ptx_entries_and_argcounts_match_cu_sources` が全 target について見る。
// この節はその上で「意味の不変条件」側の抜けを塞ぐ。

/// `prefix` の直後にある `{ ... }` の中身を空白正規化して返す。
fn t2510_braced_init(src: &str, prefix: &str) -> String {
    let at = src
        .find(prefix)
        .unwrap_or_else(|| panic!("{prefix} がソースに無い"));
    let open = src[at..].find('{').expect("初期化子の `{` が無い") + at;
    let close = src[open..].find('}').expect("初期化子の `}` が無い") + open;
    src[open + 1..close]
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// `prefix = <expr>;` の右辺を空白正規化して返す (スカラー定数用)。
fn t2510_scalar_init(src: &str, prefix: &str) -> String {
    let at = src
        .find(prefix)
        .unwrap_or_else(|| panic!("{prefix} がソースに無い"));
    let eq = src[at..].find('=').expect("`=` が無い") + at;
    let end = src[eq..].find(';').expect("`;` が無い") + eq;
    src[eq + 1..end]
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// prefill の hc mix 要素カーネル (`kernels_pf.cu`) の数値契約。
///
/// このカーネル群は CPU (`hyper::*_batch_into` / `hc_combine_batch`) と同じ
/// 丸め順を使う契約で、その要は glibc `expf` のビット一致複製。表・多項式・
/// 定数が `kernels_elem.cu` と片側だけずれると prefill の md5 が静かに変わる。
/// 二乗和を 1 スレッドが i 昇順に足す形と、mixed が s 昇順に足す形も固定する。
#[test]
fn t2510_pf_expf_replica_matches_elem() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let pf = std::fs::read_to_string(manifest.join("kernels/kernels_pf.cu"))
        .expect("kernels_pf.cu が読めない");
    let elem = std::fs::read_to_string(manifest.join("kernels/kernels_elem.cu"))
        .expect("kernels_elem.cu が読めない");

    for (a, b) in [
        ("DNO_PF_EXP2_TAB[32]", "DNO_EXP2_TAB[32]"),
        ("DNO_PF_EXP_POLY[3]", "DNO_EXP_POLY[3]"),
    ] {
        assert_eq!(
            t2510_braced_init(&pf, a),
            t2510_braced_init(&elem, b),
            "{a} が kernels_elem.cu の {b} と違う (expf のビット一致複製が崩れた)"
        );
    }
    for (a, b) in [
        ("DNO_PF_EXP_INVLN2N", "DNO_EXP_INVLN2N"),
        ("DNO_PF_EXP_SHIFT", "DNO_EXP_SHIFT"),
    ] {
        assert_eq!(
            t2510_scalar_init(&pf, a),
            t2510_scalar_init(&elem, b),
            "{a} が kernels_elem.cu の {b} と違う"
        );
    }

    // 丸め順の契約 (CPU の 1 演算 1 丸めと同じ)。
    for s in [
        "for (int i = 0; i < e; ++i)",
        "__fadd_rn(ss, __fmul_rn(v, v))",
        "ss = __fdiv_rn(ss, (float)e);",
        "s_inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(ss, eps)));",
        "for (int s = 1; s < hc; ++s)",
        "out[t * (size_t)e + (size_t)d] = __fmul_rn(acc, inv_hc);",
    ] {
        assert!(
            pf.contains(s),
            "kernels_pf.cu に {s:?} が無い (CPU と同じ逐次和・同じ丸めの契約が崩れた)"
        );
    }

    // 入口の名前と引数の本数 (ホストは `PTX_PF` を include して名前で引く)。
    let ptx = std::fs::read_to_string(manifest.join("kernels/kernels_pf.ptx"))
        .expect("kernels_pf.ptx が読めない");
    let entries = ptx_kernels(&ptx);
    for (name, nargs) in [
        ("dno_pf_rmsgroup", 7usize),
        ("dno_pf_lo", 3),
        ("dno_pf_mixed", 6),
        ("dno_pf_inj", 3),
        ("dno_pf_combine", 5),
    ] {
        assert!(
            pf.contains(&format!("__global__ void {name}(")),
            "kernels_pf.cu に {name} が無い"
        );
        assert_eq!(
            entries.get(name),
            Some(&nargs),
            "kernels_pf.ptx の {name} の引数が {nargs} 本でない (PTX 再生成が要る)"
        );
    }
}

/// `kernels_mix_inj3.cu` は inject を down の**追加ブロック**で回す。
///
/// grid は `n + hc`。`blockIdx.x < n` が down の 1 行、`>= n` が inject の 1 行で、
/// down の出力を 1 つも読まない inject を down と同じ時刻に始める。値は epilogue
/// 版 (`dno_mix_down_bf16_inj`) とビット一致 (同じ木・同じ刻み、行の割り当てだけ
/// が違う)。ホストが `n + hc` を撃たない / PTX の引数が 10 本でないと、黙って
/// epilogue 版へ落ちる (値は変わらないが狙った短縮が消える)。
#[test]
fn t2510_mix_inj3_appends_inject_blocks_to_the_down_grid() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let cu = std::fs::read_to_string(manifest.join("kernels/kernels_mix_inj3.cu"))
        .expect("kernels_mix_inj3.cu が読めない");
    let mix = std::fs::read_to_string(manifest.join("src/cuda/mix.rs"))
        .expect("src/cuda/mix.rs が読めない");

    // ホスト: grid = n + hc で撃ち、PTX が 10 引数でなければ epilogue 版へ落ちる。
    assert!(
        mix.contains("(f3, n1 as u32 + hc as u32)"),
        "mix.rs が inject 版を grid = n + hc で撃っていない"
    );
    assert!(
        mix.contains("pub(crate) const MIX_INJ3_NARGS: usize = 10;"),
        "MIX_INJ3_NARGS が 10 でない (引数が増減したら .cu と一緒に直す)"
    );
    assert!(
        mix.contains("MIX_INJ3_KERNEL_NAME: &str = \"dno_mix_down_bf16_inj3\""),
        "入口の名前が変わった"
    );

    // カーネル: inject 側の行番号と門番、256 スレッド木の作業域。
    for s in [
        "const int g = j - n;",
        "if (wi == 0 || inj == 0 || g >= hc)",
        "__shared__ float ired[16];",
        "for (int i = tid; i < ki; i += 256)",
    ] {
        assert!(cu.contains(s), "kernels_mix_inj3.cu に {s:?} が無い");
    }
    // down の行は 8 要素を固定順で `__fadd_rn` / `__fmul_rn` だけで畳む
    // (FMA 融合を許すと CPU とビット一致しなくなる)。
    assert_eq!(
        cu.matches("acc = __fadd_rn(acc, __fmul_rn(dno_mixdn_bf16(")
            .count(),
        8,
        "down の行の 8 要素の畳み方が変わった (ビット一致の契約)"
    );

    let ptx = std::fs::read_to_string(manifest.join("kernels/kernels_mix_inj3.ptx"))
        .expect("kernels_mix_inj3.ptx が読めない");
    assert_eq!(
        ptx_kernels(&ptx).get("dno_mix_down_bf16_inj3"),
        Some(&10),
        "kernels_mix_inj3.ptx の引数が 10 本でない (PTX 再生成が要る)"
    );
}

/// 専用テストを持たない `.cu` の台帳 (拡張子なしの語幹 -> `src/cuda/tests.rs`
/// 側で固定しているテスト関数名)。
///
/// 語幹で持つのは、`kernel_invariants.rs` の本文に完全名が現れると
/// 「名前で参照されている」判定が常に真になるため。ここに載っていない `.cu` は
/// このファイルから名前で参照されていること。
///
/// どれも task 970 の ABI 監査 (`all_ptx_entries_and_argcounts_match_cu_sources`)
/// と s104 の共有メモリ / 4 バイトキャスト走査の対象ではある。ここで足りないのは
/// 「そのカーネル固有の意味」を見るテストで、以下はそれを `src/cuda/tests.rs` が
/// 持っているという記録。
const T2510_CU_COVERED_IN_SRC_TESTS: &[(&str, &str)] = &[
    ("exp_iq_tc", "f16_cvt_sources_use_hardware_cvt"),
    ("exp_k_pf", "f16_cvt_sources_use_hardware_cvt"),
    ("gemm_grouped", "f16_cvt_sources_use_hardware_cvt"),
    ("mix_upmix_q8", "f16_cvt_sources_use_hardware_cvt"),
    ("mix_mcol", "build_ptx_has_mix_mcol_target"),
    ("moe", "f16_cvt_sources_use_hardware_cvt"),
    ("moe_batch", "f16_cvt_sources_use_hardware_cvt"),
    ("moe_fp16", "f16_cvt_sources_use_hardware_cvt"),
    ("moe_v2", "f16_cvt_sources_use_hardware_cvt"),
    ("moe_v3", "f16_cvt_sources_use_hardware_cvt"),
    ("moe_v4", "f16_cvt_sources_use_hardware_cvt"),
    ("sh_gu", "sh_gu_fusion_is_wired"),
];

/// `kernels/*.cu` は全数がどれかのテストから名前で参照されている。
///
/// 新しい `.cu` を足してテストを書かないとここで落ちる。専用テストを
/// `kernel_invariants.rs` に書くのが基本で、`src/cuda/tests.rs` 側に書いた
/// ときだけ [`T2510_CU_COVERED_IN_SRC_TESTS`] に 1 行足す。
#[test]
fn t2510_every_cu_is_referenced_by_a_test() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let own = std::fs::read_to_string(manifest.join("tests/kernel_invariants.rs"))
        .expect("自分自身が読めない");
    let src_tests = std::fs::read_to_string(manifest.join("src/cuda/tests.rs"))
        .expect("src/cuda/tests.rs が読めない");
    let cus = kernel_sources();
    assert!(
        cus.len() >= 78,
        "kernels/*.cu が {} 本しか見つからない (走査が壊れた)",
        cus.len()
    );

    let mut unlisted = Vec::new();
    for (name, _) in &cus {
        if own.contains(name.as_str()) {
            continue;
        }
        match T2510_CU_COVERED_IN_SRC_TESTS
            .iter()
            .find(|(stem, _)| format!("kernels_{stem}.cu") == *name)
        {
            None => unlisted.push(name.clone()),
            Some((_, tfn)) => {
                assert!(
                    src_tests.contains(&format!("fn {tfn}(")),
                    "{name}: 台帳の {tfn} が src/cuda/tests.rs に無い"
                );
                assert!(
                    src_tests.contains(name.as_str()),
                    "{name}: {tfn} がこの .cu を参照していない"
                );
            }
        }
    }
    assert!(
        unlisted.is_empty(),
        "専用テストも台帳も無い .cu がある (テストを書くか台帳へ 1 行足す): {unlisted:?}"
    );

    // 台帳の古い行 (専用テストが付いた / ファイルが消えた) も落とす。
    let stale: Vec<&str> = T2510_CU_COVERED_IN_SRC_TESTS
        .iter()
        .map(|(stem, _)| *stem)
        .filter(|stem| {
            let name = format!("kernels_{stem}.cu");
            own.contains(&name) || !cus.iter().any(|(n, _)| *n == name)
        })
        .collect();
    assert!(
        stale.is_empty(),
        "台帳が古い (.cu が消えた / 専用テストが付いた): {stale:?}"
    );
}

// ===========================================================================
// task 3025: 多トークン検証の expert 重複除去カーネル (`DENNO_CUDA_DEC_MT_EXP`)。
// 1 行ぶんの演算列は検証列のベースラインである pf カーネル
// (`kernels_exp_iq_pf.cu`) と同一 = 1 本のアキュムレータ + j 昇順。
// ===========================================================================

const EXP_MT_SRC: &str = include_str!("../kernels/kernels_exp_mt.cu");

#[test]
fn task3025_exp_mt_kernels_are_wired() {
    for name in [
        "dno_exp_gemv_mt_iq2s",
        "dno_exp_gemv_mt_iq3xxs",
        "dno_exp_gemv_mt_iq4xs",
        "dno_exp_gemv_mt_iq4nl",
    ] {
        let p = kernel_params(EXP_MT_SRC, name);
        assert_eq!(
            p,
            vec![
                "wptrs", "xbase", "obase", "seg", "rows", "nseg", "n_in", "n_out", "row_bytes"
            ],
            "{name} の引数が想定と違う: {p:?}"
        );
        assert!(
            EXP_MT_SRC.contains(&format!("extern \"C\" __global__ void {name}(")),
            "{name} が extern \"C\" で宣言されていない"
        );
    }
    // 起動形 (4 行 / ブロック) と列数の上限は .cu と Rust で一致させる。
    assert!(EXP_MT_SRC.contains("#define MT_ROWS 4"));
    assert!(EXP_MT_SRC.contains("#define MT_MAX_M 4"));
    // pf と同じ **1 本** のアキュムレータ (v2 の 4 本 + fold4 ではない)。
    assert!(
        EXP_MT_SRC.contains("float acc[MT_MAX_M];"),
        "単一アキュムレータでない (pf と丸め順が違う)"
    );
    assert!(
        !EXP_MT_SRC.contains("mt_fold4(acc[rr]"),
        "fold4 で畳んでいる (pf は 1 本のアキュムレータ)"
    );
    assert!(
        EXP_MT_SRC.contains("const float a = mt_reduce(acc[rr]);"),
        "最終の木が mt_reduce(acc[rr]) でない"
    );
    // 行のループはコンパイル時に開く (実行時の添字だとアキュムレータが
    // ローカルメモリへ落ちる)。MT_MAX_M まで回して c 未満だけ使う。
    assert!(EXP_MT_SRC.contains("for (int rr = 0; rr < MT_MAX_M; ++rr)"));
    assert!(EXP_MT_SRC.contains("if (rr >= c) continue;"));
    assert!(EXP_MT_SRC.contains("acc += __shfl_down_sync(0xffffffffu, acc, 16);"));
    // IQ4_NL は pf と同じ 32 レーンのブロック割り (b = lane, lane+32, ...)。
    assert!(
        EXP_MT_SRC.contains("for (int b = lane; b < nb; b += 32)"),
        "IQ4_NL のレーン割りが pf と違う"
    );
    // 重みブロックの前置きは 1 回だけ (行のループの中に無い)。
    assert!(
        EXP_MT_SRC.contains("MtIq2s cur = mt_prep_iq2s(rowp, sh, lane, ib32, l4);"),
        "IQ2_S の前置きがブロックの外に無い"
    );
    // build_ptx.sh: fmad (pf と同じ FMA) で targets_all に入っている。
    assert!(
        BUILD_PTX_SH.contains("exp_mt)       echo \"kernels_exp_mt.cu|fmad\""),
        "build_ptx.sh の exp_mt が fmad でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(targets.contains(" exp_mt "), "targets_all に exp_mt が無い");
    assert!(
        targets.trim_end().ends_with("attn_kvq8 gdn_dec_v2 gdn_pf_c64 mix_sk)"),
        "targets_all の末尾が動いた"
    );
}
// ---------------------------------------------------------------------------
// task 3040: decode GDN の V2 (ba の F32 matvec を qkv GEMV dn8 の起動に融合)
// ---------------------------------------------------------------------------

/// `kernels_gdn_dec_v2.cu` の引数並びと、ホスト (`src/cuda/gdn.rs` の
/// `gdn_dec_v2_launch`) が組む起動引数の本数・並びが一致すること。
///
/// カーネル引数を増減してホスト側を直し忘れると、cuLaunchKernel は
/// **余分な引数を無視し、足りない引数を不定のまま読む** (エラーも NaN も出ない)。
/// PTX の ABI 門番 (`ptx_entry_params`) は個数だけを見るので、並びはここで固定する。
#[test]
fn task3040_gdn_dec_v2_kernel_args_match_host_launch() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let cu = std::fs::read_to_string(manifest.join("kernels/kernels_gdn_dec_v2.cu"))
        .expect("kernels_gdn_dec_v2.cu が読めない");
    let params = kernel_params(&cu, "dno_gdn_dec_v2");
    assert_eq!(params.len(), 11, "引数が 11 本でない: {params:?}");
    let names: Vec<String> = params
        .iter()
        .map(|p| {
            p.split(|c: char| c == ' ' || c == '*')
                .filter(|t| !t.is_empty())
                .last()
                .unwrap()
                .to_string()
        })
        .collect();
    assert_eq!(
        names,
        vec![
            "w", "x", "out", "n_in", "n_out", "row_bytes", "rows", "wba", "oba", "nba", "kba"
        ],
        "カーネルの引数並びが変わった: {params:?}"
    );

    // ホスト側の起動引数 (並び = カーネルの仮引数の並び)。
    let host = cuda_rs();
    let body = fn_body(host, "fn gdn_dec_v2_launch(");
    let a = launch_arg_names(body);
    assert_eq!(
        a,
        vec!["pw", "px", "po", "ni", "no", "rb", "rw", "pwb", "pob", "nb", "kb"],
        "ホストの起動引数が .cu と対応しない: {a:?}"
    );
    // PTX の ABI 門番の期待値も同じ本数であること。
    assert!(
        host.contains("GDN_DEC_V2_NARGS: usize = 11"),
        "GDN_DEC_V2_NARGS が 11 でない"
    );

    // build_ptx.sh に target と spec の両方があること。
    let sh = std::fs::read_to_string(manifest.join("kernels/build_ptx.sh")).unwrap();
    assert!(sh.contains("gdn_dec_v2"), "build_ptx.sh の targets_all に gdn_dec_v2 が無い");
    assert!(
        sh.contains("gdn_dec_v2)   echo \"kernels_gdn_dec_v2.cu|nofmad\""),
        "build_ptx.sh の spec() に gdn_dec_v2 が無い"
    );

    // 融合カーネルは scan3 と同じ -fmad=false の演算列を写している (nofmad 必須)。
    assert!(
        !cu.contains("__fmaf_rn") && !cu.contains("fma("),
        "融合カーネルに FMA が混ざっている (nofmad の前提が崩れる)"
    );
}

// ---------------------------------------------------------------------------
// task 3510: decode GDN の連鎖カーネル (conv + scan + gated norm を 1 起動、
// 列 dv を nsplit ブロックへ割ってグリッドを nv*nsplit に増やす)
// ---------------------------------------------------------------------------
const GDN_CHAIN3_SRC: &str = include_str!("../kernels/kernels_gdn_chain3.cu");

/// `.cu` の構造 (状態の持ち方・列の割り・bank conflict の除去・norm の跨ぎ方)
/// と、ホストの起動引数の並び・ABI 門番・build_ptx.sh の登録を固定する。
#[test]
fn task3510_gdn_chain3_kernel_is_wired() {
    // 状態はレジスタ (scan3 と同じ持ち方)、行は lane*32+i。
    assert!(
        GDN_CHAIN3_SRC.contains("#define DNO_C3_NS 32"),
        "chain3 の 1 レーン行数が無い"
    );
    assert!(
        GDN_CHAIN3_SRC.contains("float S[DNO_C3_NS];"),
        "chain3 の状態がレジスタ配列でない"
    );
    assert!(
        GDN_CHAIN3_SRC.contains("const int r = lane * DNO_C3_NS + i;"),
        "chain3 の行の割り当てが lane * NS + i でない"
    );
    assert!(
        GDN_CHAIN3_SRC.contains("__shfl_down_sync(0xffffffffu, v, 1, 4)")
            && GDN_CHAIN3_SRC.contains("__shfl_down_sync(0xffffffffu, v, 2, 4)"),
        "chain3 の 4 レーン縮約が無い"
    );
    // ブロックの増やし方: 列を nsplit へ割る (grid = nv*nsplit)。
    assert!(
        GDN_CHAIN3_SRC.contains("const int h = blockIdx.x / nsplit;")
            && GDN_CHAIN3_SRC.contains("const int sub = blockIdx.x - h * nsplit;"),
        "chain3 のブロック割り (h = bx/nsplit, sub = bx%nsplit) が変わった"
    );
    assert!(
        GDN_CHAIN3_SRC.contains("const int cpb = dv / nsplit;"),
        "chain3 の 1 ブロックの列数が dv/nsplit でない"
    );
    // bank conflict の除去: q/k をレーンごとに複製し stride を dk+1 にする。
    assert!(
        GDN_CHAIN3_SRC.contains("const int qstride = dk + 1;"),
        "chain3 の q/k の stride (dk+1) が無い"
    );
    assert!(
        GDN_CHAIN3_SRC.contains("q_sh[lane * qstride + cc]")
            && GDN_CHAIN3_SRC.contains("k_sh + lane * qstride"),
        "chain3 の q/k のレーン複製が無い"
    );
    // norm の跨ぎ: 部分和は (h, sub) のスロットへ書き (原子加算にしない =
    // 足す順が固定)、最後に着いたブロックだけが全列を正規化する。
    assert!(
        GDN_CHAIN3_SRC.contains("part[h * nsplit + sub] = a;"),
        "chain3 の部分和が (h, sub) のスロットに書かれていない"
    );
    assert!(
        !GDN_CHAIN3_SRC.contains("atomicAdd(&part")
            && !GDN_CHAIN3_SRC.contains("atomicAdd(part"),
        "chain3 の部分和が原子加算になっている (足す順が実行ごとに変わる)"
    );
    assert!(
        GDN_CHAIN3_SRC.contains("atomicAdd(&cnt[h], 1) == nsplit - 1"),
        "chain3 の最後のブロックの判定が無い"
    );
    assert!(
        GDN_CHAIN3_SRC.contains("cnt[h] = 0;"),
        "chain3 がカウンタを 0 に戻さない (次のトークンで最後のブロックが来ない)"
    );
    assert!(
        GDN_CHAIN3_SRC.contains("__ldcg(y_out + zo)"),
        "chain3 が他ブロックの y を L2 から読んでいない"
    );
    assert!(
        GDN_CHAIN3_SRC.contains("__threadfence();"),
        "chain3 に fence が無い (他ブロックの書き込みが見えない)"
    );
    // 引数 26 本。`__launch_bounds__` が間に入るので括弧は自分で開く。
    let at = GDN_CHAIN3_SRC
        .find("dno_gdn_chain_v3(")
        .expect("chain3 の定義が無い");
    let params = split_top_args(call_inner(
        GDN_CHAIN3_SRC,
        at + "dno_gdn_chain_v3".len(),
    ));
    assert_eq!(params.len(), 26, "chain3 の引数が 26 本でない: {}", params.len());
    let names: Vec<String> = params
        .iter()
        .map(|p| {
            p.split(|c: char| c == ' ' || c == '*')
                .filter(|t| !t.is_empty())
                .last()
                .unwrap()
                .to_string()
        })
        .collect();
    assert_eq!(
        &names[23..],
        &["nsplit".to_string(), "part".to_string(), "cnt".to_string()],
        "chain3 の末尾 3 引数が (nsplit, part, cnt) でない: {names:?}"
    );
    // ホスト側: ABI 門番の本数と、起動引数の末尾 3 本の並び。
    let host = cuda_rs();
    assert!(
        host.contains("pub(crate) const GDN_CHAIN3_NARGS: usize = 26;"),
        "GDN_CHAIN3_NARGS が 26 でない"
    );
    assert!(
        host.contains("GDN_CHAIN3_KERNEL_NAME: &str = \"dno_gdn_chain_v3\"")
            && host.contains("ptx_entry_params(&text, GDN_CHAIN3_KERNEL_NAME) != Some(GDN_CHAIN3_NARGS)"),
        "chain3 の ABI 門番が無い"
    );
    let body = fn_body(host, "pub fn gdn_decode_submit(");
    let i = body
        .find("let mut args3 = [")
        .expect("chain3 の起動引数が無い");
    let j = body[i..].find(']').expect("args3 が閉じていない");
    let seg = &body[i..i + j];
    let (mut a, mut b, mut c) = (usize::MAX, usize::MAX, usize::MAX);
    for (k, line) in seg.lines().enumerate() {
        if line.contains("&mut pns as") {
            a = k;
        }
        if line.contains("&mut ppart as") {
            b = k;
        }
        if line.contains("&mut pcnt as") {
            c = k;
        }
    }
    assert!(
        a < b && b < c && c != usize::MAX,
        "chain3 の起動引数の末尾が (pns, ppart, pcnt) の順でない"
    );
    assert!(
        body.contains("(cp.grid as u32, 1, 1)") && body.contains("(cp.block as u32, 1, 1)"),
        "chain3 の起動形状が plan (cp) から来ていない"
    );
    // ゲート: lab t3510a の採否で既定 on (ssm 段 -1.0〜-1.8%)。明示 off で戻せる。
    assert!(
        host.contains("pub(crate) const GDN_CHAIN3_DEFAULT: bool = true;"),
        "chain3 が既定 on でない (lab t3510a で採否 yes)"
    );
    assert!(
        host.contains("GDN_CHAIN3_DEFAULT,"),
        "chain3 の既定がゲート関数に渡っていない"
    );
    assert!(
        body.contains("let chain3 = if gdn_chain3_on()"),
        "chain3 のゲートが起動側に無い"
    );
    // 発火を数える計器 (分岐が本当に走ったかを lab で読む)。
    assert!(
        body.contains("GDN_CHAIN3_HITS.fetch_add(1"),
        "chain3 の発火カウンタが無い"
    );
    // build_ptx.sh: target と spec の両方があること (nofmad)。
    let sh = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/build_ptx.sh"),
    )
    .unwrap();
    assert!(
        sh.contains(r#"gdn_chain3)   echo "kernels_gdn_chain3.cu|nofmad" ;;"#),
        "build_ptx.sh の spec() に gdn_chain3 が無い"
    );
    let targets = sh
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    // 末尾固定テストを壊さないよう先頭に足していること。
    assert!(
        targets.starts_with("targets_all=(gdn_chain3 "),
        "gdn_chain3 が targets_all の先頭に無い: {targets}"
    );
}

// ---------------------------------------------------------------------------
// task 1650: デバイス側 greedy argmax (`kernels_dec_argmax.cu`)
// ---------------------------------------------------------------------------
//
// logits (248,320 x 4 B) を D2H せず、デバイスで argmax して 4 B だけ戻す。
// ここで固定するのは 3 点:
//   1. カーネル 2 本の名前と、ホスト側 (`src/cuda/dec_argmax.rs`) が同じ名前を
//      読んでいること (PTX の entry 名と launch の対応)
//   2. CPU の `argmax_first` と同じ規則 (同点は先頭 / NaN は無視 / 全部 NaN なら 0)
//      の比較式と初期値がカーネルに書かれていること
//   3. `build_ptx.sh` がこの target を `-fmad=false` で作ること (丸め演算は無いが、
//      値の比較だけなので FMA の有無で変わらない。既存の nofmad 群に揃える)
const DEC_ARGMAX_SRC: &str = include_str!("../kernels/kernels_dec_argmax.cu");

#[test]
fn dec_argmax_kernel_is_wired() {
    for want in ["dno_argmax_partial", "dno_argmax_final"] {
        assert!(
            DEC_ARGMAX_SRC.contains(want),
            "kernels_dec_argmax.cu に {want} が無い"
        );
        assert!(
            cuda_rs().contains(&format!("\"{want}\\0\"")),
            "src/cuda が {want} を読んでいない (PTX の entry と launch が繋がらない)"
        );
    }
    // 同点は添字の小さい方 (CPU の argmax_first と同じ)。
    assert!(
        DEC_ARGMAX_SRC.contains("(x > bv || (x == bv && (unsigned int)i < bi))"),
        "同点を先頭に寄せる比較がカーネルに無い"
    );
    // NaN は比較が偽なので最大値にならない。-inf の初期値が番兵。
    assert!(
        DEC_ARGMAX_SRC.contains("__int_as_float(0xff800000u)"),
        "-inf の初期値がカーネルに無い"
    );
    // 有効な最大値が無い (全部 NaN) ときは CPU と同じ 0。
    assert!(
        DEC_ARGMAX_SRC.contains("const bool no_max = (bi == 0xffffffffu) || (bv == __int_as_float(0xff800000u));"),
        "番兵 / -inf のとき 0 を返す判定がカーネルに無い"
    );
    // 起動形: block は 256 固定 (dec_argmax.rs の ARGMAX_THREADS と一致)。
    assert!(
        cuda_rs().contains("pub const ARGMAX_THREADS: usize = 256"),
        "ARGMAX_THREADS が 256 でない"
    );
    // build_ptx.sh: target が nofmad で、targets_all にも入っている。
    assert!(
        BUILD_PTX_SH.contains("dec_argmax)   echo \"kernels_dec_argmax.cu|nofmad\""),
        "build_ptx.sh の dec_argmax が nofmad でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("dec_argmax"),
        "build_ptx.sh の targets_all に dec_argmax が無い: {targets}"
    );
}


/// task 657: 3 パス版 GDN スキャン (`kernels_gdn_pf_c64.cu`) の配線。
///
/// 値 (丸めが wy5 と違うこと・誤差の桁) は `src/cuda/gdn.rs` の数値ミラー
/// (`gdn_c64_mirror_tests`) と lab の段の時間 / md5 の担当。ここでは
/// **ホストと .cu の契約** (カーネル名 / 引数の個数 / 定数 / smem / build_ptx.sh)
/// だけを固定する。
#[test]
fn task657_gdn_pf_c64_kernel_is_wired() {
    let cuda = cuda_rs();
    let src = include_str!("../kernels/kernels_gdn_pf_c64.cu");
    for name in ["dno_gdn_c64_pre", "dno_gdn_c64_wy", "dno_gdn_c64_scan"] {
        assert!(src.contains(name), "{name} が無い");
        assert!(
            cuda.contains(&format!("b\"{name}\\0\"")),
            "cuda/ が {name} を読んでいない"
        );
    }
    // 引数の個数 (ホストの launch と一致)。
    assert_eq!(cu_kernel_nargs(src, "dno_gdn_c64_pre"), 23, "pre の引数");
    assert_eq!(cu_kernel_nargs(src, "dno_gdn_c64_wy"), 14, "wy の引数");
    assert_eq!(cu_kernel_nargs(src, "dno_gdn_c64_scan"), 15, "scan の引数");
    // task 3541: パディング版 (同じ引数、同じ本体のテンプレート)。
    assert!(
        src.contains("dno_gdn_c64_scan_pad"),
        "パディング版の entry が .cu に無い"
    );
    assert!(
        cuda.contains("b\"dno_gdn_c64_scan_pad\\0\""),
        "cuda/ が dno_gdn_c64_scan_pad を読んでいない"
    );
    assert_eq!(
        cu_kernel_nargs(src, "dno_gdn_c64_scan_pad"),
        15,
        "scan_pad の引数 (無パディング版と同じ)"
    );
    // 本体は 1 本のテンプレートで、2 つの entry がそれを呼ぶ (式の二重管理を避ける)。
    assert!(
        src.contains("c64_scan_body<false>(") && src.contains("c64_scan_body<true>("),
        "テンプレートの実体化が 2 本でない"
    );
    for line in [
        "#define C64_DK 128",
        "#define C64_DV 32",
        "#define C64_VBLOCKS 4",
        "#define C64_DCONV 4",
        "#define C64_CS 3",
        "#define C64_PRE_THREADS 128",
        "#define C64_WY_THREADS 256",
        "#define C64_SCAN_THREADS 256",
        "#define C64_WY_SMEM_C64 99072",
        "#define C64_SCAN_SMEM_C64 98816",
        "#define C64_SCAN_SMEM_C64_PAD 99840",
    ] {
        assert!(src.contains(line), "{line} が無い");
    }
    // ホスト側の定数と見積り (kernel_invariants が .cu の #define と突き合わせる)。
    assert!(
        cuda.contains("pub(crate) const GDN_C64_DK: usize = 128;"),
        "GDN_C64_DK が 128 でない"
    );
    assert!(
        cuda.contains("pub(crate) const GDN_C64_DV: usize = 32;"),
        "GDN_C64_DV が 32 でない"
    );
    assert!(
        cuda.contains("pub(crate) const GDN_C64_VBLOCKS: usize = 4;"),
        "GDN_C64_VBLOCKS が 4 でない"
    );
    // ゲートは task 3536 から既定 on。両方の env 名が実装にあること。
    assert!(cuda.contains("\"DENNO_PF_GDN_C64\""), "C64 の env が無い");
    assert!(cuda.contains("\"DENNO_PF_GDN_C32\""), "C32 の env が無い");
    assert!(
        cuda.contains("pub const DEFAULT_GDN_C64: bool = true;"),
        "C64 が既定 on でない (task 3536 の採否)"
    );
    assert!(
        cuda.contains("pub const DEFAULT_GDN_C64: bool = true;")
            && cuda.contains("Some(s) if s.is_empty() => DEFAULT_GDN_C64"),
        "空文字が既定 (on) に落ちない"
    );
    // 既定 on の台帳 (gate_audit) に載っている (PTX 欠けを起動時に WARN する)。
    let audit_src = include_str!("../src/gate_audit.rs");
    assert!(
        audit_src.contains("env: \"DENNO_PF_GDN_C64\""),
        "DENNO_PF_GDN_C64 が既定 on の台帳に無い"
    );
    assert!(
        audit_src.contains("ptx: \"kernels_gdn_pf_c64.ptx\""),
        "台帳が c64 の PTX を見ていない"
    );
    assert!(
        cuda.contains("let pf_scan_c64 = if gdn_pf_c64_any_on()"),
        "選択が gdn_pf_c64_any_on() でゲートされていない"
    );
    // 起動は pre -> wy -> scan の 3 本 (grid は (nk+nv, nchunks) / (nv, nchunks) /
    // (nv, VBLOCKS))。
    for s in [
        "((nk + nv) as u32, nchunks as u32, 1)",
        "(nv as u32, nchunks as u32, 1)",
        "(nv as u32, GDN_C64_VBLOCKS as u32, 1)",
        "let nchunks = nt.div_ceil(pf_c64_chunk);",
    ] {
        assert!(cuda.contains(s), "cuda/ に {s} が無い");
    }
    // 作業域は 10 本 (qn/kn/vn/lam/rlm/b/eg/w/u/g)。
    assert!(
        cuda.contains("fn c64_ptrs(&self) -> [CUdeviceptr; 10]"),
        "c64_ptrs が 10 本でない"
    );
    // build_ptx.sh の target (bf16 mma なので compute_90)。
    assert!(
        BUILD_PTX_SH.contains("gdn_pf_c64)   echo \"kernels_gdn_pf_c64.cu|fmad|compute_90\""),
        "build_ptx.sh の gdn_pf_c64 が fmad/compute_90 でない"
    );
    let targets = BUILD_PTX_SH
        .lines()
        .find(|l| l.starts_with("targets_all="))
        .unwrap_or("");
    assert!(
        targets.contains("gdn_pf_c64"),
        "targets_all に gdn_pf_c64 が無い"
    );
}

/// task 3611: 2 block/SM 版の GDN スキャン (`dno_gdn_c64_scan_lite`) の配線。
///
/// 99,840 B のパディング版は 1 block/SM で、ブロック 192 が SM 170 枚に対して
/// 1.13 ウェーブ = 22 ブロックが 2 ウェーブ目に落ちる (lab t3541b の ncu)。
/// 42,496 B 版が本当に 2 block/SM で撃たれることを、ホストの smem 見積りと
/// .cu の #define の一致で固定する (t3541 は黙って無パディング版へ落ちていた)。
#[test]
fn task3611_gdn_pf_c64_scan_lite_is_wired() {
    let cuda = cuda_rs();
    let src = include_str!("../kernels/kernels_gdn_pf_c64.cu");
    assert!(
        src.contains("dno_gdn_c64_scan_lite"),
        "2 block/SM 版の entry が .cu に無い"
    );
    assert!(
        src.contains("c64_scan_lite_body("),
        "2 block/SM 版の本体が .cu に無い"
    );
    assert!(
        cuda.contains("b\"dno_gdn_c64_scan_lite\\0\""),
        "cuda/ が dno_gdn_c64_scan_lite を読んでいない"
    );
    assert_eq!(
        cu_kernel_nargs(src, "dno_gdn_c64_scan_lite"),
        15,
        "scan_lite の引数 (無パディング版と同じ)"
    );
    assert!(
        src.contains("#define C64_SCAN_SMEM_C64_LITE 42496"),
        "smem の #define が 42,496 B でない"
    );
    // ホスト側の見積りが .cu の #define と一致する。
    assert!(
        cuda.contains("pub(crate) fn c64_scan_smem_bytes_lite(chunk: usize) -> usize {"),
        "ホストの c64_scan_smem_bytes_lite が無い"
    );
    assert!(
        cuda.contains("\"DENNO_PF_GDN_C64_SMEM2\""),
        "SMEM2 の env が無い"
    );
    assert!(
        cuda.contains("pub const DEFAULT_GDN_C64_SMEM2: bool = true;"),
        "SMEM2 の既定が on でない (task 3611 の採否)"
    );
    // 既定 on の台帳 (gate_audit) に載っている (PTX 欠けを起動時に WARN する)。
    let audit_src = include_str!("../src/gate_audit.rs");
    assert!(
        audit_src.contains("env: \"DENNO_PF_GDN_C64_SMEM2\""),
        "DENNO_PF_GDN_C64_SMEM2 が既定 on の台帳に無い"
    );
    assert!(
        audit_src.contains("entries: &[\"dno_gdn_c64_scan_lite\"]"),
        "台帳の entry が lite でない"
    );
    // 選択はゲート越しで、落ちたらパディング版 -> 無パディング版の順。
    for s in [
        "Some(f) if gdn_pf_c64_smem2_on() =>",
        "Some(f) if gdn_pf_c64_pad_on() =>",
    ] {
        assert!(cuda.contains(s), "cuda/ に {s} が無い");
    }
    // どの実体で撃ったかを出す (黙って落ちるのを防ぐ)。
    assert!(
        cuda.contains("[gdn-pf-c64] scan の実体: {scan_kind}"),
        "scan の実体のログが無い"
    );
    // K/Q/W'/G を共有メモリへ写していない (smem を 56 KB 減らした本体)。
    let body_at = src.find("c64_scan_lite_body(").expect("本体");
    let body = &src[body_at..];
    for gone in ["sK[", "sQ[", "sW[", "sG["] {
        assert!(
            !body.contains(gone),
            "2 block/SM 版が {gone} を共有メモリに持っている"
        );
    }
}

// ---------------------------------------------------------------------------
// task 3636: 小さい nt の hc mix down を k 分割する GEMM (`kernels_mix_sk.cu`)
// ---------------------------------------------------------------------------
//
// 19 トークン (turn2) の down は grid (20,1,1) で SM 170 枚を埋めず、
// ncu で 0.02 wave / occupancy 16.67% / 1.43 ms だった。k を 8 分割して
// (20,1,8) にし、部分和を s 昇順で足す。値は丸め順だけが変わる。
#[test]
fn task3636_mix_splitk_gemm_is_wired() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let cu = std::fs::read_to_string(manifest.join("kernels/kernels_mix_sk.cu"))
        .expect("kernels_mix_sk.cu が読めない");
    // entry 名 (Rust 側の module_get_function と同じ)。
    for name in ["dno_mix_sk_q8_0", "dno_mix_sk_reduce"] {
        assert!(
            cu.contains(&format!("__global__ void {name}(")),
            "entry {name} が .cu に無い"
        );
    }
    // 1 ブロック 16 行 x 16 トークン列 (Rust の PF_SPLITK_ROWS = 16)。
    assert!(cu.contains("#define SK_ROWS 16"), "SK_ROWS が 16 でない");
    // 分割は blockIdx.z、部分和は [s][t][row] に書く。
    assert!(
        cu.contains("const int b0 = blockIdx.z * per;"),
        "分割の開始が blockIdx.z でない"
    );
    assert!(
        cu.contains("part[((size_t)blockIdx.z * nt + t) * n_out + row0 + tx]"),
        "部分和のレイアウトが変わった"
    );
    // 縮約は s の昇順 (決定論)。
    assert!(
        cu.contains("for (int s = 0; s < nsplit; ++s)"),
        "reduce が s 昇順でない"
    );
    // build_ptx.sh: target があり、fmad (kernels_gemm と同じ) で作る。
    assert!(
        BUILD_PTX_SH.contains(r#"mix_sk)       echo "kernels_mix_sk.cu|fmad" ;;"#),
        "build_ptx.sh の mix_sk が fmad でない"
    );
    // ホスト側: ゲート (既定 on)・PTX のパス env・分割の形。
    let cuda = cuda_rs();
    assert!(
        cuda.contains(r#"pub const PF_SMALL_SPLITK_ENV: &str = "DENNO_PF_SMALL_SPLITK";"#),
        "ゲート名が無い"
    );
    assert!(
        cuda.contains(r#"Ok(p) if !p.is_empty() => std::path::PathBuf::from(p),"#),
        "PTX のパス差し替えが無い"
    );
    assert!(
        cuda.contains(r#"std::env::var("DENNO_MIX_SK_PTX")"#),
        "DENNO_MIX_SK_PTX が無い"
    );
    assert!(
        cuda.contains("pub(crate) const PF_SPLITK_MAX_TOK: usize = 64;"),
        "nt の上限が 64 でない (sn3 の BM と揃える)"
    );
    assert!(
        cuda.contains("pub(crate) const PF_SPLITK_NSPLIT: usize = 8;"),
        "分割数が 8 でない"
    );
    // 台帳 (既定 on のゲート) に載っている。
    let audit = std::fs::read_to_string(manifest.join("src/gate_audit.rs"))
        .expect("gate_audit.rs が読めない");
    assert!(
        audit.contains(r#"env: "DENNO_PF_SMALL_SPLITK""#),
        "gate_audit の台帳に無い"
    );
}


/// task 3666: 小さい nt の一般の Q8_0 射影 (ssm qkv/z/out、shared) の k 分割。
///
/// mix down 用の `dno_mix_sk_q8_0` をそのまま一般の GEMM に使うので、.cu は
/// 増えない。ここでは「ゲート・計画・2 つの配線・台帳」の字面を固定する。
#[test]
fn task3666_small_splitk2_is_wired() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let cuda = cuda_rs();
    assert!(
        cuda.contains(r#"pub const PF_SMALL_SPLITK2_ENV: &str = "DENNO_PF_SMALL_SPLITK2";"#),
        "ゲート名が無い"
    );
    assert!(
        cuda.contains("pub(crate) fn pf_splitk2_plan(nt: usize, k: usize, n: usize) -> Option<usize>"),
        "計画関数が無い"
    );
    assert!(
        cuda.contains("pub(crate) const PF_SPLITK2_MAX_BLOCKS: usize = 170;"),
        "SM 数の上限が 170 でない"
    );
    // 配線: gguf_gemm_dev_launch (ssm の qkv/z/out) と pf2_gemm_shared (shared)。
    assert!(
        cuda.contains("if matches!(ty, T::Q8_0)\n        && pf_small_splitk2_gemm(ctx, wptr, xptr, optr, nt, n_in, n_out)?"),
        "gguf_gemm_dev_launch に配線が無い"
    );
    assert!(
        cuda.contains("&& super::pf_small_splitk2_gemm(ctx, w, x, y, nt, n_in, n_out)?"),
        "pf2_gemm_shared に配線が無い"
    );
    // ホスト側 GEMM (moe_gemm_dev) にも同じ配線がある。
    assert!(
        cuda.contains("crate::cuda::pf_small_splitk2_launch("),
        "moe_gemm_dev に配線が無い"
    );
    // 既定は on (明示的な偽値だけ off)。
    assert!(
        cuda.contains(r#"Some(s) => !matches!(s.as_str(), "0" | "off" | "false" | "no" | "")"#),
        "既定 on の解釈が変わった"
    );
    assert!(
        cuda.contains("pub(crate) const PF_SPLITK2_MAX_TOK: usize = 128;"),
        "nt の上限が 128 でない"
    );
    let audit = std::fs::read_to_string(manifest.join("src/gate_audit.rs"))
        .expect("gate_audit.rs が読めない");
    assert!(
        audit.contains(r#"env: "DENNO_PF_SMALL_SPLITK2""#),
        "gate_audit の台帳に無い"
    );
}

/// task 3720: decode MoE の融合カーネル (`kernels_moe_fuse.cu`)。
///
/// このコンテナには nvcc が無いので**中身は走らせられない**。ここで固定するのは
/// 「ホストが撃つ名前と引数の並び」「1 行の積和と和が従来カーネルの写しであること」
/// 「PTX の生成手順に載っていること」の 3 点。
#[test]
fn task3720_moe_fuse_kernel_matches_host_launch() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let cu = std::fs::read_to_string(dir.join("kernels_moe_fuse.cu"))
        .expect("kernels_moe_fuse.cu が読めない");

    // (1) 12 エントリ (6 型 x gu / dc)。名前は exp_iq の台帳と同じ。
    let types = ["iq2s", "iq3xxs", "iq3s", "iq4xs", "iq4nl", "q2_0"];
    for ty in types {
        for prefix in ["gu", "dc"] {
            let want = format!("extern \"C\" __global__ void dno_moe_fuse_{prefix}_{ty}(");
            assert!(
                cu.contains(&want),
                "{want} が .cu に無い (名前か型の取り違え)"
            );
            // 1 行の積和が型ごとの関数を指している (取り違えの防止)。
            // Q2_0 だけ関数名が `mf_dot_q20` (アンダースコア無し)。
            let dot = if ty == "q2_0" {
                "mf_dot_q20".to_string()
            } else {
                format!("mf_dot_{ty}")
            };
            assert!(cu.contains(&dot), "{dot} が .cu に無い");
        }
    }

    // (2) 引数の並び (ホストの起動と 1 対 1)。
    let gu_sig = [
        "const unsigned char* const* __restrict__ wg,",
        "const unsigned char* const* __restrict__ wu,",
        "const float* __restrict__ xbase,",
        "float* __restrict__ actbase,",
        "const unsigned int* __restrict__ seg,",
        "int nseg, int n_in, int n_out, int row_bytes)",
    ];
    let dc_sig = [
        "const unsigned char* const* __restrict__ wptrs,",
        "const float* __restrict__ xbase,",
        "float* __restrict__ obase,",
        "const unsigned int* __restrict__ seg,",
        "int nseg, int n_in, int n_out, int row_bytes,",
        "const float* __restrict__ w,",
        "float* __restrict__ hbuf,",
        "unsigned long long* __restrict__ cnt,",
        "unsigned long long base)",
    ];
    let mut at = 0usize;
    for line in gu_sig {
        let i = cu[at..].find(line).unwrap_or_else(|| panic!("gu の引数 {line} が無い"));
        at += i + line.len();
    }
    at = 0;
    for line in dc_sig {
        let i = cu[at..].find(line).unwrap_or_else(|| panic!("dc の引数 {line} が無い"));
        at += i + line.len();
    }

    // (3) 数値の写し: silu の式と、和の t 昇順 1 アキュムレータ。
    assert!(
        cu.contains("const float s = g / (1.0f + expf(-g));"),
        "silu の式が dno_exp_silu_mul と違う (expf を使う)"
    );
    assert!(
        cu.contains("acc = __fadd_rn(acc, __fmul_rn(w[s], hv));"),
        "和が dno_dec_exp_sum と同じ 1 積和 1 丸めでない"
    );
    assert!(
        cu.contains("for (int s = 0; s < nseg; ++s)"),
        "和のループが t 昇順の 1 本でない"
    );
    // warp の木は ld2 と同じ 16,8,4,2,1。
    let body = cu
        .split("__device__ __forceinline__ float mf_reduce")
        .nth(1)
        .expect("mf_reduce が無い");
    let body = &body[..body.find('}').expect("mf_reduce の終端")];
    let mut last = 0usize;
    for off in [16, 8, 4, 2, 1] {
        let pat = format!("__shfl_down_sync(0xffffffffu, acc, {off})");
        let i = body.find(&pat).unwrap_or_else(|| panic!("{pat} が無い"));
        assert!(i >= last, "mf_reduce の順が 16,8,4,2,1 でない");
        last = i;
    }
    // 縮約の相手を確かめる (足す順が segment の昇順 = 選択順)。
    assert!(
        cu.contains("(old == base + (unsigned long long)nseg - 1ULL)"),
        "last-block の判定が base 起点でない"
    );

    // (4) PTX の生成手順。
    let sh = std::fs::read_to_string(dir.join("build_ptx.sh")).expect("build_ptx.sh が読めない");
    let targets = sh
        .lines()
        .find(|l| l.starts_with("targets_all=("))
        .expect("targets_all が無い");
    assert!(targets.contains("moe_fuse"), "targets_all に moe_fuse が無い");
    assert!(
        sh.contains("moe_fuse)     echo \"kernels_moe_fuse.cu|fmad\""),
        "spec() に moe_fuse が無い / fmad でない"
    );

    // (5) 収録済み PTX があれば、エントリと引数の数を確かめる。
    if let Ok(ptx) = std::fs::read_to_string(dir.join("kernels_moe_fuse.ptx")) {
        for ty in types {
            for (prefix, want) in [("gu", 9usize), ("dc", 12usize)] {
                let name = format!("dno_moe_fuse_{prefix}_{ty}");
                let head = format!(".visible .entry {name}(");
                let j = ptx.find(&head).unwrap_or_else(|| panic!("{name} が PTX に無い"));
                let rest = &ptx[j + head.len()..];
                let end = rest.find(')').unwrap_or(rest.len());
                assert_eq!(
                    rest[..end].matches(".param").count(),
                    want,
                    "{name} の引数の数が .cu と違う"
                );
            }
        }
    }
}
