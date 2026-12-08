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
//!  - カーネル / ゲートの**配線**検査は `tests/kernel_wiring/` に 1 本 1 ファイルで置く
//!    (このファイルの末尾へは追記しない)。新しいカーネルを足すときの手順は
//!    `tests/kernel_wiring/mod.rs` の先頭に書いてある。

use std::cell::Cell;
use std::collections::HashMap;

// カーネル配線テスト (1 カーネル = 1 ファイル、mod 一覧はソート済み)。
mod kernel_wiring;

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
        let files: Vec<(String, String)> = names
            .into_iter()
            .map(|n| {
                let body = std::fs::read_to_string(dir.join(&n))
                    .unwrap_or_else(|e| panic!("{n}: {e}"));
                (n, body)
            })
            .collect();
        let refs: Vec<(&str, &str)> = files.iter().map(|(n, b)| (n.as_str(), b.as_str())).collect();
        concat_cuda_files(&refs)
    })
}

/// task 4314: `cuda_rs()` の連結にファイル境界の目印を入れる。
///
/// `launch_map_from_cuda` は `fns.X` のフィールド -> カーネル名の対応を
/// 「その起動サイトと同じファイル」で解決する。目印が無い合成ソース
/// (テストの fixture) は 1 ファイル扱いで、従来どおり大域表を使う。
const CUDA_FILE_MARK: &str = "// @@cuda-file: ";

fn concat_cuda_files(files: &[(&str, &str)]) -> String {
    let mut out = String::new();
    for (name, body) in files {
        out.push_str(CUDA_FILE_MARK);
        out.push_str(name);
        out.push_str(" @@\n");
        out.push_str(body);
        if !body.ends_with('\n') {
            out.push('\n');
        }
    }
    out
}

/// 連結済みソースを (元ソース内の開始バイト位置, 本文) に分ける。
/// 目印が無ければ全体を 1 ファイルとして返す。
fn split_cuda_files(src: &str) -> Vec<(usize, &str)> {
    let mut marks = Vec::new();
    let mut pos = 0usize;
    while let Some(off) = src[pos..].find(CUDA_FILE_MARK) {
        let at = pos + off;
        let at_line_start = at == 0 || src.as_bytes().get(at - 1) == Some(&b'\n');
        if at_line_start {
            marks.push(at);
        }
        pos = at + CUDA_FILE_MARK.len();
    }
    if marks.is_empty() {
        return vec![(0, src)];
    }
    let mut out = Vec::with_capacity(marks.len());
    for (i, &m) in marks.iter().enumerate() {
        let start = src[m..]
            .find('\n')
            .map(|p| m + p + 1)
            .unwrap_or(src.len());
        let end = marks.get(i + 1).copied().unwrap_or(src.len());
        out.push((start, &src[start..end]));
    }
    out
}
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
/// (フィールド名, カーネル名) を出現順に取る。文字列の中身が要るので
/// マスク前の生ソースを読む。
///
/// task 4314: フィールド名は構造体ごとに独立なので、ここで大域の
/// 後勝ち表に畳まない。呼び出し側がファイル単位で束ねて解決する。
fn kernel_fn_pairs(src: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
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
        out.push((field.to_string(), nt[..nn].to_string()));
    }
    out
}

/// (フィールド名, カーネル名) の列を「後勝ち」の表に畳む。
fn last_wins(pairs: &[(String, String)]) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for (field, kernel) in pairs {
        out.insert(field.clone(), kernel.clone());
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
///
/// task 4314: `fns.X` のフィールド -> カーネル名は**同じファイル内**の
/// `module_get_function` だけで解決する。`ctx.X` / `self.X` は共有の
/// `CudaCtx` (ctx.rs) のフィールドなので従来どおり大域表を使う。
/// `fns.X` が自分のファイルに無いときは、大域で一意なときだけ採用し、
/// 複数のカーネル名に割れていたら推測しない (曖昧として unresolved)。
fn launch_map_from_cuda(src: &str) -> LaunchMap {
    let masked = mask_literals(src);
    let consts = rust_const_map(&masked);
    let global_fns = last_wins(&kernel_fn_pairs(src));
    let mut distinct: HashMap<String, std::collections::HashSet<String>> = HashMap::new();
    for (field, kernel) in kernel_fn_pairs(src) {
        distinct.entry(field).or_default().insert(kernel);
    }
    let mut lm = LaunchMap::default();
    for (base, seg) in split_cuda_files(src) {
        let seg_masked = mask_literals(seg);
        let seg_fns = last_wins(&kernel_fn_pairs(seg));
        let base_line = line_of_offset(src, base);
        let mut cursor = 0usize;
        while let Some(off) = seg_masked[cursor..].find(".launch_async(") {
            let at = cursor + off;
            let open = at + ".launch_async".len();
            cursor = open + 1;
            let Some(close) = matching_paren(&seg_masked, open) else {
                continue;
            };
            lm.calls_seen += 1;
            let line = base_line + line_of_offset(&seg_masked, at) - 1;
            let args = split_top_args(&seg_masked[open + 1..close]);
            let Some(callee) = args.first().map(|s| s.trim()) else {
                lm.unresolved_sites
                    .push((line, "引数が読めない".to_string()));
                continue;
            };
            // `ctx.f_gemm` / `self.f_mv` / `fns.f_gate` の形だけを解決する。
            // 裸の識別子 (`f`, `func`) は関数ポインタの変数なのでカーネル名を推測しない。
            let (prefix, field) = if let Some(f) = callee.strip_prefix("ctx.") {
                ("ctx", f)
            } else if let Some(f) = callee.strip_prefix("self.") {
                ("self", f)
            } else if let Some(f) = callee.strip_prefix("fns.") {
                ("fns", f)
            } else {
                lm.unresolved_sites.push((
                    line,
                    format!("呼び出し式 `{callee}` は関数ポインタ/変数でカーネル名に解決できない"),
                ));
                continue;
            };
            let kernel = if prefix == "fns" {
                if let Some(k) = seg_fns.get(field) {
                    Some(k.clone())
                } else {
                    match distinct.get(field) {
                        Some(set) if set.len() == 1 => set.iter().next().cloned(),
                        Some(set) => {
                            let mut names: Vec<&str> = set.iter().map(|s| s.as_str()).collect();
                            names.sort_unstable();
                            lm.unresolved_sites.push((
                                line,
                                format!(
                                    "`{callee}` のフィールド {field} は宣言元のファイルが複数あり曖昧 \
                                     ({})",
                                    names.join(", ")
                                ),
                            ));
                            continue;
                        }
                        None => None,
                    }
                }
            } else {
                global_fns.get(field).cloned()
            };
            let Some(kernel) = kernel else {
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
    // task 4387: v 列 1/8 版の sTmpO (`float* sTmpO = (float*)(sDhat + ...)`) が +1
    // (基点 8,704 B / 4 の倍数)。
    assert_eq!(
        sc.indirect_seen, 6,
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

/// task 3704: `targets_all=( ... )` を空白区切りの 1 本の文字列にする。
/// スクリプトは 1 target 1 行に整形済みなので、行単位ではなく括弧の中身を
/// まとめて読む (`.contains("<target>")` の意味は従来の 1 行版と同じ)。
fn build_ptx_targets_all_text() -> String {
    let start = BUILD_PTX_SH
        .find("targets_all=(")
        .expect("build_ptx.sh に targets_all が無い");
    let rest = &BUILD_PTX_SH[start + "targets_all=(".len()..];
    let end = rest.find(')').expect("targets_all の閉じ括弧が無い");
    rest[..end].split_whitespace().collect::<Vec<_>>().join(" ")
}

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
    let targets = build_ptx_targets_all_text();
    let names: Vec<&str> = targets.split_whitespace().collect();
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
    let targets = build_ptx_targets_all_text();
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
    let targets = build_ptx_targets_all_text();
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
    let targets = build_ptx_targets_all_text();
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
    let targets = build_ptx_targets_all_text();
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
    let targets = build_ptx_targets_all_text();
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
    let targets = build_ptx_targets_all_text();
    assert!(
        targets.contains("gemm_sn3"),
        "build_ptx.sh の targets_all に gemm_sn3 が無い: {targets}"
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
    let targets = build_ptx_targets_all_text();
    assert!(
        targets.contains("attn_pf2"),
        "build_ptx.sh の targets_all に attn_pf2 が無い: {targets}"
    );
}


// ---------------------------------------------------------------------------
// task 230: prefill attention v3 (`kernels_attn_pf3.cu`)
// ---------------------------------------------------------------------------

const ATTN_PF3_SRC: &str = include_str!("../kernels/kernels_attn_pf3.cu");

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
    let targets = build_ptx_targets_all_text();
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
    let targets = build_ptx_targets_all_text();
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
    let targets = build_ptx_targets_all_text();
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
    let targets = build_ptx_targets_all_text();
    assert!(targets.contains("mix_dev"), "targets_all に mix_dev が無い: {targets}");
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
    let targets = build_ptx_targets_all_text();
    assert!(
        targets.contains("dec_epi"),
        "targets_all に dec_epi が無い: {targets}"
    );
    // Rust 側は同じ 8 引数をこの順で渡す (h, w, sh, sgw, out, e, nseg, has_sh)。
    let body = fn_body(cuda_rs(), "fn iq_layer_run<F>(");
    let launch = &body[body.find("dno_dec_exp_sum").unwrap_or(0)..];
    // task 4300: `psh` / `pw` は合成 (DENNO_DEC_EXP_COMB_DEV) の有無で中身が
    // 変わるが、**並び** (h, w, sh, sgw, out, e, nseg, has_sh) は変えない。
    for p in [
        "let mut ph = h.ptr;",
        "let mut pwv = w_addr",
        "let mut psh = comb_ptr as *mut c_void",
        "let mut pw = comb_w;",
    ] {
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
    // task 4996: pf_mix の中に融合 up+mixed の早期 return 経路が 1 本増えた
    // (そちらも同じ `pf_stage_sync_maybe` を通る)。
    assert_eq!(
        cuda_rs().matches("pf_stage_sync_maybe(ctx)").count(),
        4,
        "pf_mix / pf_mix の融合経路 / pf_combine / pf_mix_fuse (task 3811) が\
         ゲート付きの同期を通っていない"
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


// ---------------------------------------------------------------------------
// task 195: PLE 注入と router のゲート (既定 off・数値はビット一致)
// ---------------------------------------------------------------------------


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
            body.contains("None => true,") || body.contains("bool_or(v, true)"),
            "{name} の既定が on でない: {body}"
        );
        assert!(
            body.contains("bool_or(v, true)")
                || (body.contains("\"off\"")
                    && body.contains("\"false\"")
                    && body.contains("\"no\"")),
            "{name} の明示 off の表が変わった: {body}"
        );
    }
}


// ---------------------------------------------------------------------------
// task 200: 平坦な attn 入口 (`DENNO_PF_ATTN_FLAT`)
// ---------------------------------------------------------------------------

const SSM_SRC: &str = include_str!("../src/model/qwen4exp_ssm.rs");
const ATTN_SRC: &str = include_str!("../src/model/qwen4exp_attn.rs");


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
    // task 3800: decode MoE の融合の env は `model/exp_iq.rs` が持つ。
    let exp_iq_src = include_str!("../src/model/exp_iq.rs");
    for (env, ptx, _) in &rows {
        let found = cuda_rs().contains(&format!("\"{env}\""))
            || qwen_src.contains(&format!("\"{env}\""))
            || exp_pf_src.contains(&format!("\"{env}\""))
            || batch_src.contains(&format!("\"{env}\""))
            || exp_iq_src.contains(&format!("\"{env}\""));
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


const SEG_K_SRC: &str = include_str!("../kernels/kernels_seg_k.cu");


// ===========================================================================
// task 275: expert GEMV v3 (IQ2_S / IQ3_S の表を詰める) と
//           decode mix の down+inject 版。
// ===========================================================================

const EXP_IQ_V3_SRC: &str = include_str!("../kernels/kernels_exp_iq_v3.cu");
const EXP_IQ_TABLES_H: &str = include_str!("../kernels/kernels_exp_iq_tables.h");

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
        build_ptx_targets_all_text().contains("exp_iq_v3"),
        "targets_all に exp_iq_v3 が無い"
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
        head.contains("bool_or(v, DEFAULT_GDN_WB_LAST)")
            || head.contains("\"1\" | \"on\" | \"true\" | \"yes\""),
        "真値の集合が変わった"
    );
    assert!(
        head.contains("bool_or(v, DEFAULT_GDN_WB_LAST)")
            || head.contains("None | Some(\"\") => DEFAULT_GDN_WB_LAST"),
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



/// task 504: dn7 (1 対 = 4 レーン) を mix の down 以外へ広げた配線と既定 on。
///
/// 新しい `.cu` / `.ptx` は要らない (task 431 の `kernels_mix_dn7.ptx` を再利用)。
#[test]
fn task504_dn7_reused_for_out_head_and_gate_audit() {
    // 再生成は不要 (既存カーネルの再利用)。
    assert!(
        build_ptx_targets_all_text().contains("mix_upmix_q8 mix_dn5 mix_dn6 gdn_pf_wy5"),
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
    // 起動 (定義 1 + mix down 1 + full の qkv 1 + head 1 + task 4425 の
    // out 投影ヘルパ 1)。out / wo の 2 か所は task 4425 で
    // `launch_dn7_out_proj` に畳んだ (dn7 / dn7c を選ぶ 1 本)。
    assert_eq!(
        cuda_rs().matches("launch_mix_dn7(").count(),
        5,
        "launch_mix_dn7 の呼び出し点が 5 か所 (定義 1 + 起動 4) でない"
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
// task 514: UD-Q4_K_XL のホスト側 (page cache / RAM tier / 追い出し) の計器と
// リクエスト終端の page cache drop の配線。
// ---------------------------------------------------------------------------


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
    let cp = fn_body(cuda_rs(), "fn pf_copy_into_pin_impl(");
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
    // task 4446: COPYMT の `read(2)` の枝 (既定 off) がもう 1 対足すので 3 対。
    assert_eq!(
        cp.matches("exp_pf::note_rd_enter(").count(),
        3,
        "enter は 3 か所 (buffered pread / O_DIRECT バウンス / COPYMT)"
    );
    assert_eq!(
        cp.matches("exp_pf::note_rd_leave()").count(),
        3,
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

/// task 3941: 分割 DMA のバウンスが「深さを env から取る輪」になっていること
/// (静的検査)。2 枚固定の配列に戻したら落ちる。
///
/// 見るもの: (1) `PfUpSplit` が Vec の輪を持つ、(2) `pf_up_run_split` が
/// `up_ring_depth` / `ring_chunk` / `ring_index` を通す、(3) バウンスの再利用
/// 待ちを数えている (`bw_s` の台帳)、(4) 深さの上限と予算が exp_pf にある。
#[test]
fn t3941_up_ring_is_depth_driven_and_bounded() {
    let src = cuda_rs();
    // 2 枚固定の配列はもう無い (深さは Vec の長さ)。
    assert!(
        !src.contains("stage: [Option<PinMem>; 2]"),
        "バウンスが 2 枚固定に戻っている"
    );
    let body = fn_body(src, "fn pf_up_run_split(");
    for k in [
        "exp_pf::up_ring_depth()",
        // task 5096: 予算 (同時に生きるバウンス) をワーカー数で割れる形。
        "exp_pf::ring_chunk_in(depth, chunk, budget)",
        "exp_pf::ring_index(i, s.depth)",
        "exp_pf::note_up_bounce_wait(",
    ] {
        assert!(body.contains(k), "pf_up_run_split に {k} が無い");
    }
    // 深さは struct に持たせ、作り直しの判定にも入れる。
    let st = fn_body(src, "pub(crate) struct PfUpSplit {");
    assert!(st.contains("depth: usize"), "PfUpSplit に深さが無い");
    assert!(src.contains("s.depth != depth"), "深さが変わっても作り直さない");
    // 予算と上限は exp_pf 側の 1 箇所で決める。
    // task 3941: 既定 on (lab t3941a / t3941b で採った)。`0` / `2` で
    // task 481 の 2 枚へ切り戻せる。PTX を読まないので DEFAULT_ON_GATES には
    // 載せず、ここで既定を固定する (task 3637 / 3711 と同じ規律)。
    assert_eq!(
        denno_engine::model::exp_pf::DEFAULT_UP_RING,
        3,
        "lab で採った既定 (3 枚) が戻っている"
    );
    assert_eq!(
        denno_engine::model::exp_pf::up_ring_from_value(None),
        3,
        "未設定が既定 on でない"
    );
    assert_eq!(
        denno_engine::model::exp_pf::up_ring_from_value(Some("0")),
        2,
        "切り戻しの口が無い"
    );
    assert_eq!(denno_engine::model::exp_pf::MAX_UP_RING, 4);
    assert_eq!(denno_engine::model::exp_pf::UP_RING_BUDGET, 64 << 20);
    assert!(
        denno_engine::model::exp_pf::up_ring_bytes(
            denno_engine::model::exp_pf::MAX_UP_RING,
            denno_engine::model::exp_pf::ring_chunk(
                denno_engine::model::exp_pf::MAX_UP_RING,
                64 << 20
            ),
        ) <= denno_engine::model::exp_pf::UP_RING_BUDGET,
        "上限の深さでも予算に収まらない"
    );
    // 台帳に欄がある (発火の証拠を読むため)。
    assert!(EXP_PF_SRC.contains("up_ring={}"), "台帳に up_ring が無い");
    assert!(EXP_PF_SRC.contains("bw_s={:.2}"), "台帳に bw_s が無い");
    assert!(EXP_PF_SRC.contains("UP_RING_ENV"));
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

/// task 5096: 非 pread の依頼も `DENNO_PF_EXP_COPY_OPT2` で上げスレッドへ
/// 振ること (静的検査)。ゲート off では従来どおりワーカー 0 だけ。
#[test]
fn t5096_exp_copy_opt2_is_wired() {
    assert!(
        cuda_rs().contains("pub(crate) fn pf_up_route("),
        "依頼の振り分け関数が無い"
    );
    assert!(
        cuda_rs().contains("let i = pf_up_route(job.g, n, job.pread, opt2);"),
        "PfUp::submit が pf_up_route を通っていない"
    );
    assert!(
        cuda_rs().contains("exp_pf::exp_copy_opt2_on()"),
        "ゲートを読んでいない"
    );
    assert!(
        cuda_rs().contains("exp_pf::note_up_multiw()"),
        "発火を数えていない"
    );
    let split = fn_body(
        cuda_rs(),
        "fn pf_up_run_split(job: &PfUpJob, copy_ns: &mut u64, enq_ns: &mut u64) -> Result<()> {",
    );
    assert!(
        split.contains("up_ring_budget_for("),
        "輪の予算をワーカー数で割っていない"
    );
    assert!(
        split.contains("ring_chunk_in("),
        "予算つきの塊の計算が無い"
    );
    assert!(
        EXP_PF_SRC.contains("pub const EXP_COPY_OPT2_ENV: &str = \"DENNO_PF_EXP_COPY_OPT2\";"),
        "ゲートの名前が違う"
    );
    assert!(EXP_PF_SRC.contains("pub fn exp_copy_opt2_on()"));
    assert!(EXP_PF_SRC.contains("up_mw={mw}"), "台帳に発火の欄が無い");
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
            matches!(mode, "nofmad" | "fmad" | "nofmad_legacy" | "nofmad_maxb2"),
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
        // task 3754: 共通ヘルパ (`env_parse`) へ委譲している場合は、その
        // 実装 (真偽表) を見る。
        let body = if let Some(d) = body.find("::flag_on(") {
            let _ = d;
            let ev = std::fs::read_to_string(manifest.join("src/model/expert_vram.rs"))
                .expect("expert_vram.rs が読めない");
            let f0 = ev.find("fn flag_on(").expect("flag_on が無い");
            ev[f0..].chars().take(400).collect::<String>()
        } else {
            body
        };
        // task 3754: 共通ヘルパ (`env_parse`) へ委譲している場合は、その
        // 実装 (真偽表) を見る。
        let body = if body.contains("env_parse::") {
            std::fs::read_to_string(manifest.join("../denno-telemetry/src/env_parse.rs"))
                .expect("env_parse.rs が読めない")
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
    // task 4272: ssm 層の起動列を畳む DENNO_DEC_SSM_GRAPH を足した
    // (lab t4272a/b/c で採った。PTX を読まない)。
    assert_eq!(
        switches,
        vec![
            "DENNO_CUDA_GEMM".to_string(),
            "DENNO_CUDA_GDN_DEC_V2".to_string(),
            "DENNO_CUDA_FAST_INIT".to_string(),
            "DENNO_DEC_SSM_GRAPH".to_string()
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
    // task 4460: 同じ k 分割 GEMM の共有メモリ パディング版。acc[8] の退避は
    // 従来版と同じ 32 B (lab の PTX 再生成で確認)。
    ("kernels_mix_sk.ptx", "dno_mix_sk_q8_0p", 32),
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

/// このスイートの静的な本文 (`kernel_invariants.rs` + `tests/kernel_wiring/*.rs`)。
///
/// 配線テストを 1 本 1 ファイルへ分けたので、「名前で参照されている」の判定は
/// 両方の本文を連結して行う (ファイル名のソート順で連結するので順序は決定的)。
fn suite_source_text() -> String {
    let tests = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let mut out = std::fs::read_to_string(tests.join("kernel_invariants.rs"))
        .expect("kernel_invariants.rs が読めない");
    let wiring = tests.join("kernel_wiring");
    let mut names: Vec<String> = std::fs::read_dir(&wiring)
        .expect("tests/kernel_wiring が読めない")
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
    for n in names {
        out.push('\n');
        out.push_str(
            &std::fs::read_to_string(wiring.join(&n)).unwrap_or_else(|e| panic!("{n}: {e}")),
        );
    }
    out
}

/// `kernels/*.cu` は全数がどれかのテストから名前で参照されている。
///
/// 新しい `.cu` を足してテストを書かないとここで落ちる。専用テストを
/// `kernel_invariants.rs` か `tests/kernel_wiring/` に書くのが基本で、
/// `src/cuda/tests.rs` 側に書いたときだけ [`T2510_CU_COVERED_IN_SRC_TESTS`] に
/// 1 行足す。
#[test]
fn t2510_every_cu_is_referenced_by_a_test() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let own = suite_source_text();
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


/// task 3762: UD の seg 層で「和カーネル + 和の D2H」を 1 本のイベントで待つ
/// (`DENNO_DEC_UD_SYNC`) の配線。
///
/// 見るのは字面だけ (実際に統合できたかは lab の `[dec-ud-sync]` の
/// `merged=` と `[seg-prof] d2h` で読む)。cuda feature 無しでも走る。
#[test]
fn task3762_dec_ud_sync_merges_sum_wait_and_copy() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let pf = std::fs::read_to_string(manifest.join("src/cuda/moe_pf.rs"))
        .expect("moe_pf.rs が読めない");
    let gate = pf.find("dec_ud_sync::enabled()").expect("ゲートが無い");
    let issue = pf.find("seg_async_d2h_issue(outb.ptr").expect("コピーの発行が無い");
    let rec = pf
        .find("seg_async_d2h_record_merged()")
        .expect("統合イベントが無い");
    let miss = pf.find("let miss_r = cpu_miss();").expect("ミス計算が無い");
    let wait = pf
        .find("seg_async_d2h_wait_merged()")
        .expect("統合の待ちが無い");
    let collect = pf
        .find("seg_async_d2h_collect_nowait(dst)")
        .expect("待たない写しが無い");
    assert!(gate < issue, "ゲートがコピーより後ろにある");
    assert!(
        issue < rec,
        "イベントがコピーより前にある (待ちがコピーを覆わない)"
    );
    assert!(rec < miss, "イベントがミス計算より後ろにある");
    assert!(miss < wait, "待ちがミス計算より前にある (重ね打ちにならない)");
    assert!(wait < collect, "写しが待ちより前にある");
    // 統合できない層は従来の 2 段待ちへ落ちる (逃げ道)。
    let i = pf.find("let sync_r = if merged").expect("分岐が無い");
    assert!(
        pf[i..i + 500].contains("seg_ev::wait(5)"),
        "統合できなかった層の逃げ道が無い"
    );
    // カーネル本体 (cuda/mod.rs) に統合の口が揃っている。
    let md = std::fs::read_to_string(manifest.join("src/cuda/mod.rs"))
        .expect("cuda/mod.rs が読めない");
    assert!(
        md.contains("const UD_SYNC_EV: usize = 9;"),
        "専用スロットが無い"
    );
    for f in [
        "pub(crate) fn seg_async_d2h_record_merged()",
        "pub(crate) fn seg_async_d2h_wait_merged()",
        "pub(crate) fn seg_async_d2h_collect_nowait(",
        "pub(crate) fn seg_async_d2h_ready()",
    ] {
        assert!(md.contains(f), "{f} が無い");
    }
    // 台帳はリクエスト終端で 1 行 (ゲートと台帳の両方が on のときだけ)。
    let cli = std::fs::read_to_string(
        manifest.parent().unwrap().join("denno-cli/src/serve_flash.rs"),
    )
    .expect("serve_flash.rs が読めない");
    assert!(
        cli.contains("denno_engine::model::dec_ud_sync::stats_line()"),
        "台帳の行がリクエスト終端に無い"
    );
    // 既定は off (ゲート off では AtomicBool 1 回で従来と同一)。
    let du = std::fs::read_to_string(manifest.join("src/model/dec_ud_sync.rs"))
        .expect("dec_ud_sync.rs が読めない");
    assert!(du.contains("pub const ENV: &str = \"DENNO_DEC_UD_SYNC\";"));
    // 既定 on (明示的な偽値だけ切る)。
    assert!(du.contains("Some(\"0\") | Some(\"off\") | Some(\"false\") | Some(\"no\")"));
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
    // task 3704 が targets_all を 1 行 1 項目に整形したので、1 行前提でなく
    // targets_all=( から閉じ括弧までを切り出して項目を見る (task 3800)。
    let tstart = sh.find("targets_all=(").expect("targets_all が無い");
    let tbody = &sh[tstart + "targets_all=(".len()..];
    let tend = tbody.find(')').expect("targets_all=( が閉じていない");
    let items: Vec<&str> = tbody[..tend].split_whitespace().collect();
    assert!(items.contains(&"moe_fuse"), "targets_all に moe_fuse が無い");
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

/// task 3861: int8 tensor core の prefill expert GEMM (`kernels_exp_iq_tc8.cu`)。
///
/// 4 本のエントリ、int8 の mma、128 x 64 のタイル、build_ptx.sh の target、
/// ホスト側の名前 const が揃っていることを固定する。
#[test]
fn t3861_int8_expert_gemm_is_wired() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let src = std::fs::read_to_string(manifest.join("kernels/kernels_exp_iq_tc8.cu"))
        .expect("kernels_exp_iq_tc8.cu が読める");
    let names = [
        "dno_exp_tc8_gu_iq2s",
        "dno_exp_tc8_gu_iq3xxs",
        "dno_exp_tc8_dn_iq4nl",
        "dno_exp_tc8_dn_q2_0",
    ];
    for n in names {
        assert!(src.contains(n), "{n} が kernels_exp_iq_tc8.cu に無い");
    }
    assert!(
        src.contains("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32"),
        "int8 の mma.m16n8k32 が無い"
    );
    for k in [
        "#define T8_BM 128",
        "#define T8_BN 64",
        "#define T8_THREADS 256",
    ] {
        assert!(src.contains(k), "{k} が無い");
    }
    let sh = std::fs::read_to_string(manifest.join("kernels/build_ptx.sh"))
        .expect("build_ptx.sh が読める");
    assert!(
        sh.contains("kernels_exp_iq_tc8.cu|fmad|compute_90"),
        "build_ptx.sh に exp_iq_tc8 の規則が無い"
    );
    assert!(
        sh.contains(" exp_iq_tc8"),
        "build_ptx.sh の targets_all に exp_iq_tc8 が無い"
    );
    let host = std::fs::read_to_string(manifest.join("src/cuda/mod.rs"))
        .expect("src/cuda/mod.rs が読める");
    for n in names {
        assert!(host.contains(n), "ホストの const に {n} が無い");
    }
    assert!(
        host.contains("DENNO_EXP_TC8_PTX"),
        "PTX の差し替え env が無い"
    );
}

// ---------------------------------------------------------------------------
// task 3876: prefill attention v5 (`kernels_attn_pf5.cu` = v4 の 80 行ブロック)
// ---------------------------------------------------------------------------

const ATTN_PF5_SRC: &str = include_str!("../kernels/kernels_attn_pf5.cu");

/// v5 が v4 と同じタイル・同じ丸めで、1 ブロックの行数だけ 64 -> 80 にしたこと。
///
/// K/V の読みは行数に反比例するので、行数を増やすほど 1 行あたりの読みが減る。
/// 上限は動的 smem (99 KB) で、v5 は v4 の端数用 staging (stg) を捨てて 80 行を
/// 収める (端数行はホストが att を BQ 倍数まで確保して吸収する)。
#[test]
fn task3876_pf_attn_v5_is_v4_with_80_rows() {
    let d = defines(ATTN_PF5_SRC);
    let bq = eval_define("A5_BQ", &d);
    let bk = eval_define("A5_BK", &d);
    let qd = eval_define("A5_QD", &d);
    let pd = eval_define("A5_PD", &d);
    let thr = eval_define("A5_THREADS", &d);
    let smem = eval_define("A5_SMEM_BYTES", &d);
    assert_eq!(bq, 80, "A5_BQ が 80 でない (v4 の 64 から増えないと読みが減らない)");
    assert_eq!(bk, 32, "A5_BK が v4 と違う (キータイルを変えると丸め順が変わる)");
    assert_eq!(qd, 264, "A5_QD が 264 でない (256 + 8 の詰め物)");
    assert_eq!(pd, 40, "A5_PD が 40 でない (32 + 8 の詰め物)");
    assert_eq!(thr, 320, "A5_THREADS が 320 でない (10 warp = 5 行タイル x 2 半身)");
    // v4 の stg (8 warp x 16x16 f32 = 8 KiB) は無い。
    let expect = bq * qd * 2 + bk * qd * 2 + bk * qd * 2 + bq * pd * 2 + bq * bk * 4 + 2 * bq * 4;
    assert_eq!(expect, smem, "A5_SMEM_BYTES の見積りが違う");
    assert!(
        expect < 99 * 1024,
        "動的 smem {expect} B が実機の opt-in 上限 (99KB) を超える"
    );
    assert!(
        !ATTN_PF5_SRC.contains("float *stg") && !ATTN_PF5_SRC.contains("stg + warp"),
        "v5 に端数用の staging (stg) が残っている (att の BQ 倍数確保で置き換える)"
    );
    // ホスト側の定数と一致すること。
    assert_eq!(rust_const("ATTN_PF5_SMEM_BYTES"), smem, "cuda と不一致");
    assert_eq!(rust_const("ATTN_PF5_BQ"), bq, "cuda の ATTN_PF5_BQ が不一致");
    assert_eq!(rust_const("ATTN_PF5_THREADS"), thr, "cuda の ATTN_PF5_THREADS が不一致");
    assert_eq!(rust_const("ATTN_PF5_DH"), 256, "ATTN_PF5_DH が 256 でない");
    // 数値の芯は v4 と同じ形であること (ここが崩れたらビット一致しない)。
    assert!(
        ATTN_PF5_SRC.contains("const __nv_bfloat16 *__restrict__ kc,")
            && ATTN_PF5_SRC.contains("const __nv_bfloat16 *__restrict__ vc,"),
        "K/V の引数が bf16 でない"
    );
    assert!(
        ATTN_PF5_SRC.contains("const __nv_bfloat16 *ksrc = kc + (size_t)j * kv_dim + kh_off + dd;")
            && ATTN_PF5_SRC.contains("*reinterpret_cast<const uint2 *>(ksrc + 4 * blk);"),
        "K のタイル読みが 8 バイトのコピーでない"
    );
    assert!(
        ATTN_PF5_SRC.contains(
            "wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> bf;"
        ) && ATTN_PF5_SRC.contains("wmma::mma_sync(acc[t], af, bf, acc[t]);"),
        "v4 と同じ mma の形でない"
    );
    assert!(
        ATTN_PF5_SRC.contains("exp2f((s_sm[idx] - m0_sm[r]) * A5_LOG2E)")
            && ATTN_PF5_SRC.contains("m0_sm[tid] = (mx > -INFINITY) ? mx : 0.0f;"),
        "行最大と exp2 の扱いが v4 と違う"
    );
    assert!(
        ATTN_PF5_SRC.contains("const float inv = (l > 0.0f) ? 1.0f / l : 0.0f;"),
        "1/l の掛け方が v4 と違う"
    );
    // スレッド数 320 に対して、K/V タイルの読み手は 256 本だけ (残りは待つ)。
    assert!(
        ATTN_PF5_SRC.contains("if (tid < A5_BK * 8) {"),
        "K/V タイルの読み手を 32 キー x 8 に絞っていない (80 行 x 4 スレッドと衝突する)"
    );
    // build_ptx.sh: compute_90 で targets_all に入っていること。
    assert!(
        BUILD_PTX_SH.contains("attn_pf5)     echo \"kernels_attn_pf5.cu|nofmad|compute_90\""),
        "build_ptx.sh の attn_pf5 が compute_90 でない"
    );
    let targets = build_ptx_targets_all_text();
    assert!(
        targets.contains("attn_pf5"),
        "build_ptx.sh の targets_all に attn_pf5 が無い: {targets}"
    );
    // 入口名と引数 (12 個) の一致。
    assert!(
        cuda_rs().contains("b\"dno_attention_prefill5\\0\""),
        "cuda が dno_attention_prefill5 を読んでいない"
    );
    let sig = ATTN_PF5_SRC
        .find("extern \"C\" __global__ void dno_attention_prefill5(")
        .expect("入口 dno_attention_prefill5 が無い");
    let head = &ATTN_PF5_SRC[sig..];
    let head = &head[..head.find(')').expect("引数リストが閉じない")];
    let code: String = head
        .lines()
        .map(|l| match l.find("//") {
            Some(i) => &l[..i],
            None => l,
        })
        .collect::<Vec<_>>()
        .join(" ");
    assert_eq!(code.matches(',').count(), 11, "引数の数が v4 と違う");
}

/// task 3876: v5 の 80 行ブロックが v4 (64 行) と**同じ値**を出すことを CPU で
/// 模擬して固定する。
///
/// 行 i のキー範囲は causal (`j <= pos0 + i`) で決まり、ブロックの行数は
/// `jend = min(t_total, pos0 + i0 + BQ)` にしか効かない。BQ が増えたときに
/// 増えるのは**全キーが -inf になる後ろのタイル**だけで、そこは p = exp2(-inf)
/// = 0、PV への寄与も 0 なので値は変わらない (0 の符号だけが変わり得るが、
/// `==` では同じ)。ここでは 32 キー固定・タイル昇順・m0 は最初のタイルの行最大、
/// という v4 / v5 共通の手順をそのまま書き、BQ=64 と BQ=80 の出力を比較する。
#[test]
fn task3876_pf_attn_v5_matches_v4_on_cpu() {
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
    const BK: usize = 32;
    // 1 ブロック (bq 行) の attention を v4 / v5 と同じ手順で回す。
    #[allow(clippy::too_many_arguments)]
    fn block(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        n: usize,
        pos0: usize,
        t_total: usize,
        dh: usize,
        bq: usize,
        i0: usize,
        scale: f32,
    ) -> Vec<(usize, Vec<f32>)> {
        let jend = t_total.min(pos0 + i0 + bq);
        let mut rows: Vec<(usize, Vec<f32>)> = Vec::new();
        let mut l = vec![0f32; bq];
        let mut acc = vec![vec![0f32; dh]; bq];
        let mut m0 = vec![f32::NEG_INFINITY; bq];
        let mut j0 = 0usize;
        while j0 < jend {
            for r in 0..bq {
                let i = i0 + r;
                let mut s = [f32::NEG_INFINITY; BK];
                for (key, sv) in s.iter_mut().enumerate() {
                    let j = j0 + key;
                    if i < n && j < t_total && j <= pos0 + i {
                        let mut a = 0f64;
                        for d in 0..dh {
                            a += (bf16(q[i * dh + d]) as f64) * (bf16(k[j * dh + d]) as f64);
                        }
                        *sv = a as f32 * scale;
                    }
                }
                if j0 == 0 {
                    let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    m0[r] = if mx > f32::NEG_INFINITY { mx } else { 0.0 };
                }
                for key in 0..BK {
                    let p = bf16(((s[key] - m0[r]) * std::f32::consts::LOG2_E).exp2());
                    l[r] += p;
                    let j = j0 + key;
                    for d in 0..dh {
                        let vv = if j < t_total { bf16(v[j * dh + d]) } else { 0.0 };
                        acc[r][d] += p * vv;
                    }
                }
            }
            j0 += BK;
        }
        for r in 0..bq {
            let inv = if l[r] > 0.0 { 1.0 / l[r] } else { 0.0 };
            for d in 0..dh {
                acc[r][d] *= inv;
            }
            rows.push((i0 + r, std::mem::take(&mut acc[r])));
        }
        rows
    }
    let (dh, t_total, n) = (8usize, 200usize, 200usize);
    let mut rng = Sm(3876);
    let q: Vec<f32> = (0..n * dh).map(|_| rng.gauss()).collect();
    let k: Vec<f32> = (0..t_total * dh).map(|_| rng.gauss()).collect();
    let v: Vec<f32> = (0..t_total * dh).map(|_| rng.gauss()).collect();
    let scale = 1.0f32 / (dh as f32).sqrt();
    for &pos0 in &[0usize, 57, 128] {
        let mut got64: Vec<(usize, Vec<f32>)> = Vec::new();
        for b in 0..n.div_ceil(64) {
            got64.extend(block(&q, &k, &v, n, pos0, t_total, dh, 64, b * 64, scale));
        }
        let mut got80: Vec<(usize, Vec<f32>)> = Vec::new();
        for b in 0..n.div_ceil(80) {
            got80.extend(block(&q, &k, &v, n, pos0, t_total, dh, 80, b * 80, scale));
        }
        // 端数行 (i >= n) は書かれるが読まれないので比較しない。
        let got64: Vec<_> = got64.into_iter().filter(|r| r.0 < n).collect();
        let got80: Vec<_> = got80.into_iter().filter(|r| r.0 < n).collect();
        assert_eq!(got64.len(), n, "v4 の刻みが全行を覆っていない");
        assert_eq!(got80.len(), n, "v5 の刻みが全行を覆っていない");
        for (a, b) in got64.iter().zip(got80.iter()) {
            assert_eq!(a.0, b.0, "行の並びが違う");
            assert_eq!(a.1, b.1, "行 {} の値が v4 と v5 で違う (pos0={pos0})", a.0);
        }
    }
}

// ---------------------------------------------------------------------------
// task 3876: prefill attention v6 (`kernels_attn_pf6.cu` = v4 の K/V 連結読み)
// ---------------------------------------------------------------------------

const ATTN_PF6_SRC: &str = include_str!("../kernels/kernels_attn_pf6.cu");

/// v6 が v4 と同じタイル・同じ smem で、K/V のタイル読みだけ連結になっていること。
///
/// ncu (lab t3876c、`dno_attention_prefill4`) は L2 ヒット 93.2% / DRAM 4.2% /
/// L1/TEX 49.1% で、全セクタの 71% が過剰だった。原因は 1 warp が 4 キー行 x
/// 8 チャンクに散る読み方。v6 は 1 warp = 1 キー行 (32 lane x 16 B) にする。
#[test]
fn task3876_pf_attn_v6_coalesces_kv_tiles() {
    let d = defines(ATTN_PF6_SRC);
    let bq = eval_define("A6_BQ", &d);
    let bk = eval_define("A6_BK", &d);
    let qd = eval_define("A6_QD", &d);
    let pd = eval_define("A6_PD", &d);
    let thr = eval_define("A6_THREADS", &d);
    let smem = eval_define("A6_SMEM_BYTES", &d);
    assert_eq!(bq, 64, "A6_BQ が v4 と違う (行数は変えない)");
    assert_eq!(bk, 32, "A6_BK が v4 と違う");
    assert_eq!(thr, 256, "A6_THREADS が v4 と違う");
    assert_eq!(qd, 264, "A6_QD が 264 でない");
    assert_eq!(pd, 40, "A6_PD が 40 でない");
    let expect = bq * qd * 2
        + bk * qd * 2
        + bk * qd * 2
        + bq * pd * 2
        + bq * bk * 4
        + 2 * bq * 4
        + 8 * 16 * 16 * 4;
    assert_eq!(expect, smem, "A6_SMEM_BYTES の見積りが違う");
    // 連結読み: 1 warp = 1 キー行、16 B (uint4) x 32 lane、8 warp x 4 回。
    assert!(
        ATTN_PF6_SRC.contains("const int jl = (tid >> 5) + pass * 8;"),
        "キーの割り当てが 1 warp = 1 行になっていない"
    );
    assert!(
        ATTN_PF6_SRC.contains("const int dd = (tid & 31) * 8;"),
        "1 warp が 32 lane x 8 bf16 = 512 B を覆っていない"
    );
    assert!(
        ATTN_PF6_SRC.contains("*reinterpret_cast<uint4 *>(kd) = *reinterpret_cast<const uint4 *>(ksrc);")
            && ATTN_PF6_SRC.contains(
                "*reinterpret_cast<uint4 *>(vd) = *reinterpret_cast<const uint4 *>(vsrc);"
            ),
        "16 バイトの連結ロードになっていない"
    );
    assert!(
        !ATTN_PF6_SRC.contains("(tid & 7) * 32"),
        "v4 の散った読み (1 スレッド 32 要素飛び) が残っている"
    );
    // 数値の芯は v4 と同じ。
    assert!(
        ATTN_PF6_SRC.contains("exp2f((s_sm[idx] - m0_sm[r]) * A6_LOG2E)")
            && ATTN_PF6_SRC.contains("m0_sm[tid] = (mx > -INFINITY) ? mx : 0.0f;")
            && ATTN_PF6_SRC.contains("wmma::mma_sync(acc[t], af, bf, acc[t]);"),
        "数値の芯が v4 と違う"
    );
    assert_eq!(rust_const("ATTN_PF6_SMEM_BYTES"), smem, "cuda と不一致");
    assert_eq!(rust_const("ATTN_PF6_BQ"), bq, "cuda の ATTN_PF6_BQ が不一致");
    assert_eq!(rust_const("ATTN_PF6_THREADS"), thr, "cuda の ATTN_PF6_THREADS が不一致");
    assert_eq!(rust_const("ATTN_PF6_DH"), 256, "ATTN_PF6_DH が 256 でない");
    assert!(
        BUILD_PTX_SH.contains("attn_pf6)     echo \"kernels_attn_pf6.cu|nofmad|compute_90\""),
        "build_ptx.sh の attn_pf6 が compute_90 でない"
    );
    let targets = build_ptx_targets_all_text();
    assert!(targets.contains("attn_pf6"), "targets_all に attn_pf6 が無い");
    assert!(
        cuda_rs().contains("b\"dno_attention_prefill6\\0\""),
        "cuda が dno_attention_prefill6 を読んでいない"
    );
    // 引数は v4 と同じ 12 個。
    let sig = ATTN_PF6_SRC
        .find("extern \"C\" __global__ void dno_attention_prefill6(")
        .expect("入口 dno_attention_prefill6 が無い");
    let head = &ATTN_PF6_SRC[sig..];
    let head = &head[..head.find(')').expect("引数リストが閉じない")];
    let code: String = head
        .lines()
        .map(|l| match l.find("//") {
            Some(i) => &l[..i],
            None => l,
        })
        .collect::<Vec<_>>()
        .join(" ");
    assert_eq!(code.matches(',').count(), 11, "引数の数が v4 と違う");
}

// ---------------------------------------------------------------------------
// task 4236: prefill attention v7 (`kernels_attn_pf7.cu` = v6 の同期と往復を削る)
// ---------------------------------------------------------------------------

const ATTN_PF7_SRC: &str = include_str!("../kernels/kernels_attn_pf7.cu");

/// v7 が v6 と同じ値の作り方 (bf16 mma・最初のタイルの行最大・causal) のまま、
/// mask と exp2 の融合・行最大のレジスタ化・smem 経由の 1/l 掛けへ変わって
/// いること、そして配線が揃っていること。
///
/// ncu (lab t3916a、`dno_attention_prefill6`) は占有 16.7% (8 warp/SM)、
/// レジスタ 136/thread、smem 89.6 KB で 1 block/SM、共有メモリの余剰
/// wavefront 15% を出した。512 スレッド (16 warp) 版は lab t4236a で
/// 14k の full 段 gpu_busy が +4.3% の負けだったので、v7 は 8 warp のまま
/// タイル内の同期 (6 -> 4 回) と smem の往復だけを削る。
#[test]
fn task4236_pf_attn_v7_fuses_mask_and_drops_smem_roundtrip() {
    let d = defines(ATTN_PF7_SRC);
    let bq = eval_define("A7_BQ", &d);
    let bk = eval_define("A7_BK", &d);
    let qd = eval_define("A7_QD", &d);
    let pd = eval_define("A7_PD", &d);
    let ss = eval_define("A7_SS", &d);
    let thr = eval_define("A7_THREADS", &d);
    let smem = eval_define("A7_SMEM_BYTES", &d);
    assert_eq!(bq, 64, "A7_BQ が v6 と違う (行数は変えない)");
    assert_eq!(bk, 32, "A7_BK が v6 と違う");
    assert_eq!(thr, 256, "A7_THREADS が v6 と違う (8 warp のまま)");
    assert_eq!(qd, 264, "A7_QD が 264 でない");
    assert_eq!(pd, 40, "A7_PD が 40 でない");
    assert_eq!(ss, 36, "A7_SS が 36 float でない (32 は全行が同じ bank)");
    // 内訳: q / k / v / s / p / lst。s2_sm は持たない。
    let expect = bq * qd * 2 + bk * qd * 2 + bk * qd * 2 + bq * ss * 4 + bq * pd * 2 + bq * 4;
    assert_eq!(expect, smem, "A7_SMEM_BYTES の見積りが違う");
    assert!(
        (8 * 256 * 4) <= bq * ss * 4,
        "stg (8 warp x 256 f32) が s_sm の領域に収まらない"
    );
    assert!(
        !ATTN_PF7_SRC.contains("__launch_bounds__"),
        "launch bounds を付けるとレジスタが 128 に切られて v6 (136) と変わる"
    );
    // K/V: 1 warp = 1 キー行、8 warp x 4 回。
    assert!(
        ATTN_PF7_SRC.contains("const int jl = warp + pass * 8;"),
        "K/V のキー割り当てが 8 warp x 4 になっていない"
    );
    // mask と exp2 の融合、行最大はレジスタ (行 r = warp + 8k を同じ warp が持つ)。
    assert!(
        ATTN_PF7_SRC.contains("const int r = warp + k * 8;"),
        "行の割り当てが warp + 8k になっていない"
    );
    assert!(
        ATTN_PF7_SRC.contains("m0r[k] = (mx > -INFINITY) ? mx : 0.0f;"),
        "行最大をレジスタに持っていない"
    );
    assert!(
        !ATTN_PF7_SRC.contains("m0_sm"),
        "行最大が smem に残っている (バリアが 1 回増える)"
    );
    assert!(
        ATTN_PF7_SRC.contains("const float p = exp2f((s - m0r[k]) * A7_LOG2E);"),
        "exp2 が mask と同じパスに無い"
    );
    // l は v6 と同じ順の逐次和 (値のビット一致のため)。
    assert!(
        ATTN_PF7_SRC.contains("for (int kk = 0; kk < A7_BK; ++kk)")
            && ATTN_PF7_SRC.contains("l += __bfloat162float(p_sm[tid * A7_PD + kk]);"),
        "l の足し方が v6 と違う (ビット一致しなくなる)"
    );
    // 書き出しは smem 経由で 1/l を掛ける (global の読み直しをしない)。
    assert!(
        ATTN_PF7_SRC.contains("float *stg = s_sm;")
            && ATTN_PF7_SRC.contains("st[e] * lst_sm[mt * 16 + (e >> 4)]"),
        "書き出しが staging 経由の 1/l 掛けになっていない"
    );
    assert!(
        !ATTN_PF7_SRC.contains("att[(size_t)i * qd + h * dh + tid] *= inv;"),
        "v6 の global 読み直しの正規化が残っている"
    );
    // 数値の芯 (causal と scale) は v6 と同じ。
    assert!(
        ATTN_PF7_SRC.contains("j <= pos0 + i") && ATTN_PF7_SRC.contains("s = s * scale;"),
        "causal と scale の扱いが v6 と違う"
    );
    assert_eq!(rust_const("ATTN_PF7_SMEM_BYTES"), smem, "cuda と不一致");
    assert_eq!(rust_const("ATTN_PF7_BQ"), bq, "cuda の ATTN_PF7_BQ が不一致");
    assert_eq!(
        rust_const("ATTN_PF7_THREADS"),
        thr,
        "cuda の ATTN_PF7_THREADS が不一致"
    );
    assert_eq!(rust_const("ATTN_PF7_DH"), 256, "ATTN_PF7_DH が 256 でない");
    assert!(
        BUILD_PTX_SH.contains("attn_pf7)     echo \"kernels_attn_pf7.cu|nofmad|compute_90\""),
        "build_ptx.sh の attn_pf7 が compute_90 でない"
    );
    let targets = build_ptx_targets_all_text();
    assert!(targets.contains("attn_pf7"), "targets_all に attn_pf7 が無い");
    assert!(
        cuda_rs().contains("b\"dno_attention_prefill7\\0\""),
        "cuda が dno_attention_prefill7 を読んでいない"
    );
    // 引数は v6 と同じ 12 個。
    let sig = ATTN_PF7_SRC
        .find("dno_attention_prefill7(")
        .expect("入口 dno_attention_prefill7 が無い");
    let head = &ATTN_PF7_SRC[sig..];
    let head = &head[..head.find(')').expect("引数リストが閉じない")];
    let code: String = head
        .lines()
        .map(|l| match l.find("//") {
            Some(i) => &l[..i],
            None => l,
        })
        .collect::<Vec<_>>()
        .join(" ");
    assert_eq!(code.matches(',').count(), 11, "引数の数が v6 と違う");
}

/// v7 の 8 warp の割り当てが全要素をちょうど 1 回ずつ覆うこと (CPU で数える)。
///
/// ここが 1 つでも欠けると、その行/キー/次元は 0 のまま出る (テキストが壊れる)。
/// カーネルの添字の式をそのまま写して数える。
#[test]
fn task4236_pf_attn_v7_work_cover_is_exact() {
    const BQ: usize = 64;
    const BK: usize = 32;
    const DH: usize = 256;
    const NW: usize = 8;
    // (a) mask / exp2: (warp, k, lane) -> (row, key)
    let mut seen = vec![0u8; BQ * BK];
    for w in 0..NW {
        for k in 0..8 {
            let r = w + k * 8;
            for lane in 0..32 {
                assert!(r < BQ, "行 {r} が範囲外");
                seen[r * BK + lane] += 1;
            }
        }
    }
    assert!(seen.iter().all(|&c| c == 1), "mask/exp の被覆が 1 回ずつでない");
    // (b) K/V の読み: (warp, pass, lane) -> (jl, dd の 8 要素)
    let mut kv = vec![0u8; BK * DH];
    for w in 0..NW {
        for pass in 0..(BK / 8) {
            let jl = w + pass * 8;
            for lane in 0..32 {
                let d0 = lane * 8;
                for e in 0..8 {
                    kv[jl * DH + d0 + e] += 1;
                }
            }
        }
    }
    assert!(kv.iter().all(|&c| c == 1), "K/V の被覆が 1 回ずつでない");
    // (c) QK: 8 タイル x 16 kk = 128 段。タイルごとに kk 0..16 を 1 回ずつ。
    let mut kk_seen = vec![0u8; NW * (DH / 16)];
    for w in 0..NW {
        for kk in 0..(DH / 16) {
            kk_seen[w * (DH / 16) + kk] += 1;
        }
    }
    assert!(
        kk_seen.iter().all(|&c| c == 1),
        "QK のタイルが kk を 1 回ずつ覆っていない"
    );
    // (d) PV: (warp, t) -> (mt, 次元タイル)。4 行 x 16 次元 = 64 タイルを 1 回ずつ。
    let mut pv = vec![0u8; 4 * (DH / 16)];
    for w in 0..NW {
        let mt = w >> 1;
        let nd = w & 1;
        for t in 0..8 {
            pv[mt * (DH / 16) + (nd * 128 + t * 16) / 16] += 1;
        }
    }
    assert!(pv.iter().all(|&c| c == 1), "PV の次元タイルの被覆が 1 回ずつでない");
}

// ---------------------------------------------------------------------------
// task 3946: 活性の量子化を出力タイルのブロックの外へ出した int8 expert GEMM
// (`kernels_exp_iq_tc8q.cu`、`DENNO_PF_TC8_AQ`)
// ---------------------------------------------------------------------------

const EXP_TC8Q_SRC: &str = include_str!("../kernels/kernels_exp_iq_tc8q.cu");

/// 5 本のエントリ、タイル、build_ptx.sh の規則、ホスト側の名前 const が揃って
/// いること。どれか 1 つ欠けると静かに tc8 版へ落ちる (速度が動かない)。
#[test]
fn task3946_tc8q_is_wired() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let names = [
        "dno_exp_tc8q_quant",
        "dno_exp_tc8q_gu_iq2s",
        "dno_exp_tc8q_gu_iq3xxs",
        "dno_exp_tc8q_dn_iq4nl",
        "dno_exp_tc8q_dn_q2_0",
    ];
    for n in names {
        assert!(EXP_TC8Q_SRC.contains(n), "{n} が kernels_exp_iq_tc8q.cu に無い");
    }
    // tc8 と同じタイル (m 128 x n 64、1 ブロック 256 スレッド)。
    let d = defines(EXP_TC8Q_SRC);
    assert_eq!(eval_define("T8Q_BM", &d), 128, "T8Q_BM が tc8 と違う");
    assert_eq!(eval_define("T8Q_BN", &d), 64, "T8Q_BN が tc8 と違う");
    assert_eq!(eval_define("T8Q_LD", &d), 32, "T8Q_LD が mma の k と違う");
    assert_eq!(eval_define("T8Q_THREADS", &d), 256, "T8Q_THREADS が tc8 と違う");
    // 重みのデコードは tc8 と同じ表・同じ格子値。
    assert!(
        EXP_TC8Q_SRC.contains("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32"),
        "int8 の mma.m16n8k32 が無い"
    );
    let sh = std::fs::read_to_string(manifest.join("kernels/build_ptx.sh"))
        .expect("build_ptx.sh が読める");
    assert!(
        sh.contains("kernels_exp_iq_tc8q.cu|fmad|compute_90"),
        "build_ptx.sh に exp_iq_tc8q の規則が無い"
    );
    assert!(
        sh.contains(" exp_iq_tc8q"),
        "build_ptx.sh の targets_all に exp_iq_tc8q が無い"
    );
    let host = std::fs::read_to_string(manifest.join("src/cuda/mod.rs"))
        .expect("src/cuda/mod.rs が読める");
    for n in names {
        assert!(host.contains(n), "ホストの const に {n} が無い");
    }
    assert!(host.contains("DENNO_EXP_TC8Q_PTX"), "PTX の差し替え env が無い");
    // 引数の数 (ABI ゲート) と .cu の署名が一致すること。
    assert_eq!(rust_const("TC8Q_QUANT_NARGS"), 6, "quant の引数の数");
    assert_eq!(rust_const("TC8Q_GU_NARGS"), 13, "gu の引数の数");
    assert_eq!(rust_const("TC8Q_DN_NARGS"), 11, "down の引数の数");
    let sig = |name: &str| -> usize {
        let at = EXP_TC8Q_SRC
            .find(&format!("__global__ void {name}("))
            .unwrap_or_else(|| panic!("{name} の定義が無い"));
        let rest = &EXP_TC8Q_SRC[at..];
        let open = rest.find('(').expect("(");
        let close = rest.find(")\n{").expect(")");
        rest[open..close].matches(',').count() + 1
    };
    assert_eq!(sig("dno_exp_tc8q_quant"), 6, "quant の引数の数が違う");
    assert_eq!(sig("dno_exp_tc8q_gu_iq2s"), 13, "gu の引数の数が違う");
    assert_eq!(sig("dno_exp_tc8q_dn_iq4nl"), 11, "down の引数の数が違う");
}

/// 量子化が**出力タイルのブロックの内側から消えて**いること (これが速度の芯)。
///
/// tc8 版は各ブロックが `t8_q8` を nstep 回呼んでいた。tc8q 版は
/// (a) quant カーネルがグループの行を 1 回、(b) gu の書き出しが 32 列ブロックで 1 回
/// だけで、down は int8 をそのまま A 断片として読む。
#[test]
fn task3946_tc8q_quantizes_outside_the_tile_blocks() {
    // 内側の量子化関数そのものが無い (呼び出しも定義も無い)。
    assert!(!EXP_TC8Q_SRC.contains("t8q_q8"), "内側の量子化が残っている");
    // down は int8 をそのまま A 断片として読む。
    assert!(
        EXP_TC8Q_SRC.contains(
            "const unsigned int a0 = v0 ? *reinterpret_cast<const unsigned int*>(xq + xo0 + k0 + 4 * t)"
        ),
        "down が int8 を直接 A 断片として読んでいない"
    );
    // スケールは f32 で持つ (f16 に落とすと tc8 版とビット一致しない)。
    assert!(
        EXP_TC8Q_SRC.contains("const float* __restrict__ xs"),
        "量子化のスケールが f32 でない"
    );
    // gu は silu(g)*u を 32 列ブロックごとに落とす (2 ブロック = 64 列)。
    assert!(
        EXP_TC8Q_SRC.contains("for (int b = 0; b < 2; ++b) {"),
        "gu の書き出しが 32 列ブロックに分かれていない"
    );
    // quant カーネルは 1 スレッド 1 ブロック (32 要素)。
    assert!(
        EXP_TC8Q_SRC.contains("const int b = (int)(idx - (long long)r * nb);"),
        "quant カーネルの (行, ブロック) 分解が無い"
    );
}

/// 量子化の**32 要素の集合と丸め**が tc8 版と同一であること。
///
/// これが崩れると tc8q の出力が tc8 版とビット一致しなくなる (lab の md5 が
/// 変わる)。tc8 は lane t が k = 4t..4t+3 と 16+4t..+3 を持ち、gu の書き出しは
/// 32 列ブロック b を j = 4b..4b+3 の 8 列 x 4 レーンで持つ。どちらも 32 要素を
/// 重複なく覆うことを確かめる。
#[test]
fn task3946_tc8q_matches_tc8_quantization() {
    // (1) tc8 の `t8_q8`: 4 レーン x 8 要素 = 32。
    let mut seen = [false; 32];
    for t in 0..4usize {
        for u in 0..4usize {
            seen[4 * t + u] = true;
            seen[16 + 4 * t + u] = true;
        }
    }
    assert!(seen.iter().all(|&b| b), "t8_q8 の 32 要素が揃わない");
    // (2) gu の書き出し: 32 列ブロック b (b = 0,1) は j = 4b..4b+3 の 8 列を
    //     4 レーン (t) が 2 列ずつ持つ。
    for b in 0..2usize {
        let mut seen = [false; 32];
        for j in 4 * b..4 * b + 4 {
            for t in 0..4usize {
                let base = j * 8 + 2 * t - 32 * b;
                seen[base] = true;
                seen[base + 1] = true;
            }
        }
        assert!(seen.iter().all(|&c| c), "gu の 32 列ブロック {b} が揃わない");
    }
    // (3) 丸めの式が tc8 版と 1 文字も違わないこと (round-to-nearest-even、
    //     ±127 飽和、スケールは amax/127)。
    let tc8 = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/kernels_exp_iq_tc8.cu"),
    )
    .expect("kernels_exp_iq_tc8.cu が読める");
    for frag in [
        "const float inv = (a > 0.0f) ? (127.0f / a) : 0.0f;",
        "int q = __float2int_rn(v * inv);",
        "q = max(-127, min(127, q));",
        "(a > 0.0f) ? (a * (1.0f / 127.0f)) : 0.0f",
    ] {
        assert!(tc8.contains(frag), "tc8 版に {frag} が無い");
        assert!(EXP_TC8Q_SRC.contains(frag), "tc8q 版に {frag} が無い");
    }
    // (4) 実際に同じ値になること: 32 要素を 2 通りの順で amax しても同じ。
    let x: [f32; 32] = std::array::from_fn(|i| ((i as f32) * 0.37 - 4.1).sin() * 3.0);
    let a1 = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    // t8_q8 の順 (|v0.x| から始めて残りと max)。
    let mut a2 = x[0].abs();
    for v in &x[1..] {
        a2 = a2.max(v.abs());
    }
    assert_eq!(a1.to_bits(), a2.to_bits(), "amax が順序で変わる");
    let inv = 127.0f32 / a1;
    let rn = |v: f32| -> i32 {
        let s = v * inv;
        let f = s.floor();
        let d = s - f;
        let r = if d > 0.5 {
            f + 1.0
        } else if d < 0.5 {
            f
        } else if (f as i64) % 2 == 0 {
            f
        } else {
            f + 1.0
        };
        (r as i32).clamp(-127, 127)
    };
    let s = a1 * (1.0f32 / 127.0);
    // 32 要素を 8 要素ずつ 4 レーンに分けても、全部を 1 スレッドで見ても同じ。
    let mut whole = [0i32; 32];
    for (i, v) in x.iter().enumerate() {
        whole[i] = rn(*v);
    }
    let mut lane = [0i32; 32];
    for t in 0..4usize {
        for u in 0..4usize {
            lane[4 * t + u] = rn(x[4 * t + u]);
            lane[16 + 4 * t + u] = rn(x[16 + 4 * t + u]);
        }
    }
    assert_eq!(whole, lane, "レーン分割で int8 が変わる");
    assert!(s > 0.0, "スケールが 0");
}

// ---------------------------------------------------------------------------
// task 4131: hc combine のトークン単位 + float4 版 (`DENNO_PF_COMBINE2`)
// ---------------------------------------------------------------------------
/// `kernels_pf.cu` の `dno_pf_combine_v2` が
/// (a) v1 と同じ 5 引数・同じ丸め (`__fadd_rn(res, __fmul_rn(bo, w))`) で、
/// (b) 1 ブロック = 1 トークン + float4 で bo を 1 回だけ読み、
/// (c) sigmoid をブロックで 1 回だけ作って共有メモリから配り、
/// (d) ホストが形を見て撃ち、PTX にエントリがあること。
#[test]
fn t4131_combine2_is_token_major_float4_and_wired() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let cu = std::fs::read_to_string(manifest.join("kernels/kernels_pf.cu"))
        .expect("kernels_pf.cu が読めない");
    let host = std::fs::read_to_string(manifest.join("src/cuda/pf_chain.rs"))
        .expect("src/cuda/pf_chain.rs が読めない");
    let build = std::fs::read_to_string(manifest.join("kernels/build_ptx.sh"))
        .expect("build_ptx.sh が読めない");

    // (a) 入口・引数・丸め
    assert!(
        cu.contains("__global__ void dno_pf_combine_v2("),
        "dno_pf_combine_v2 が無い"
    );
    for needle in [
        "__fadd_rn(r.x, __fmul_rn(b.x, w))",
        "__fmul_rn(2.0f, __fdiv_rn(1.0f, __fadd_rn(1.0f, dno_pf_expf(",
        "dno_pf_expf(-inj[(size_t)t * (size_t)hc + (size_t)s])",
    ] {
        assert!(
            cu.contains(needle),
            "v1 と同じ丸めの式 {needle:?} が無い (ビット一致の契約が崩れた)"
        );
    }
    // (b) float4 と 1 ブロック = 1 トークン
    for needle in [
        "const float4 b = *reinterpret_cast<const float4 *>(bo + (size_t)t * (size_t)e + (size_t)i)",
        "float4 *rp = reinterpret_cast<float4 *>(res + (row0 + (size_t)s) * (size_t)e + (size_t)i)",
        "const int t = blockIdx.y;",
    ] {
        assert!(cu.contains(needle), "float4 / トークン単位の読みが無い: {needle:?}");
    }
    // (c) sigmoid は 1 ブロック hc 回 (wsh を共有メモリで配る)
    assert!(
        cu.contains("__shared__ float wsh[8]") && cu.contains("if (threadIdx.x < hc)"),
        "sigmoid をブロックで 1 回にする wsh の配りが無い"
    );
    // v1 の「1 ブロック 1 行」の形は残っている (フォールバック)
    assert!(
        cu.contains("__global__ void dno_pf_combine("),
        "v1 の dno_pf_combine が消えた (フォールバックが無い)"
    );

    // (d) ホスト: 形の門番 -> カーネル取得 -> 起動 -> 発火の記録
    for needle in [
        "fn pf_combine2_plan(",
        "fn pf_combine2_kernels(",
        "launch_async(k.combine2,",
        "PF_COMBINE2_CALLS.fetch_add(1",
        "pf_combine2_plan(nt, hc, e)",
        "hc > PF_COMBINE2_MAX_HC",
    ] {
        assert!(host.contains(needle), "ホストの配線が無い: {needle:?}");
    }
    // 既定 off (台帳)
    let audit = std::fs::read_to_string(manifest.join("src/gate_audit.rs"))
        .expect("src/gate_audit.rs が読めない");
    assert!(
        audit.contains("env: \"DENNO_PF_COMBINE2\"") && audit.contains("kernels_pf.ptx"),
        "gate_audit に DENNO_PF_COMBINE2 の台帳が無い"
    );
    // build_ptx: `pf` が kernels_pf.cu を compute する (PTX の出所)
    assert!(
        build.contains("pf)           echo \"kernels_pf.cu|nofmad\""),
        "build_ptx.sh の pf が kernels_pf.cu を指していない"
    );

    // PTX のエントリと引数の本数 (v1 と同じ 5 本)
    let ptx = std::fs::read_to_string(manifest.join("kernels/kernels_pf.ptx"))
        .expect("kernels_pf.ptx が読めない");
    let entries = ptx_kernels(&ptx);
    assert_eq!(
        entries.get("dno_pf_combine_v2"),
        Some(&5usize),
        "kernels_pf.ptx の dno_pf_combine_v2 の引数が 5 本でない (PTX 再生成が要る)"
    );
    assert_eq!(
        entries.get("dno_pf_combine"),
        Some(&5usize),
        "v1 のエントリが消えた"
    );
}


// ---------------------------------------------------------------------------
// task 4106: tc8q 版の smem の bank 衝突を消した第 2 版
// (`kernels_exp_iq_tc8q2.cu`、`DENNO_PF_TC8Q2`)
// ---------------------------------------------------------------------------

const EXP_TC8Q2_SRC: &str = include_str!("../kernels/kernels_exp_iq_tc8q2.cu");

/// 7 本のエントリ、タイル、build_ptx.sh の規則、ホスト側の名前 const、
/// ゲート台帳 (opt-in と既定 off の両方) が揃っていること。
#[test]
fn task4106_tc8q2_is_wired() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let names = [
        "dno_exp_tc8q2_quant",
        "dno_exp_tc8q2_gu_iq2s",
        "dno_exp_tc8q2_gu_iq3xxs",
        "dno_exp_tc8q2_gu_iq2s_o3",
        "dno_exp_tc8q2_gu_iq3xxs_o3",
        "dno_exp_tc8q2_dn_iq4nl",
        "dno_exp_tc8q2_dn_q2_0",
    ];
    for n in names {
        assert!(EXP_TC8Q2_SRC.contains(n), "{n} が kernels_exp_iq_tc8q2.cu に無い");
    }
    // tc8q と同じタイル (m 128 x n 64、1 ブロック 256 スレッド)。
    let d = defines(EXP_TC8Q2_SRC);
    assert_eq!(eval_define("T8Q2_BM", &d), 128, "T8Q2_BM が tc8q と違う");
    assert_eq!(eval_define("T8Q2_BN", &d), 64, "T8Q2_BN が tc8q と違う");
    assert_eq!(eval_define("T8Q2_LD", &d), 32, "T8Q2_LD が mma の k と違う");
    assert_eq!(eval_define("T8Q2_THREADS", &d), 256, "T8Q2_THREADS が tc8q と違う");
    // int8 mma と、register 上限の違う 2 組の launch_bounds。
    assert!(
        EXP_TC8Q2_SRC.contains("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32"),
        "int8 の mma.m16n8k32 が無い"
    );
    assert!(
        EXP_TC8Q2_SRC.contains("__launch_bounds__(T8Q2_THREADS, 2)"),
        "2 ブロック版の launch_bounds が無い"
    );
    assert!(
        EXP_TC8Q2_SRC.contains("__launch_bounds__(T8Q2_THREADS, 3)"),
        "3 ブロック版の launch_bounds が無い"
    );
    // smem の読み 4 本と書き 1 本がすべて同じ入れ替えを通ること
    // (1 本でも素の row*T8Q2_LD に戻ると 2-way 衝突が戻る)。
    assert!(
        EXP_TC8Q2_SRC.matches("t8q2_swz(").count() >= 5,
        "smem の番地計算が t8q2_swz を通っていない"
    );
    let sh = std::fs::read_to_string(manifest.join("kernels/build_ptx.sh"))
        .expect("build_ptx.sh が読める");
    assert!(
        sh.contains("kernels_exp_iq_tc8q2.cu|fmad|compute_90"),
        "build_ptx.sh に exp_iq_tc8q2 の規則が無い"
    );
    assert!(
        sh.contains(" exp_iq_tc8q2\n"),
        "build_ptx.sh の targets_all に exp_iq_tc8q2 が無い"
    );
    let host = std::fs::read_to_string(manifest.join("src/cuda/mod.rs"))
        .expect("src/cuda/mod.rs が読める");
    for n in names {
        assert!(host.contains(n), "ホストの const に {n} が無い");
    }
    assert!(host.contains("DENNO_EXP_TC8Q2_PTX"), "PTX の差し替え env が無い");
    // 引数の数 (ABI ゲート) と .cu の署名が一致すること。
    assert_eq!(rust_const("TC8Q2_QUANT_NARGS"), 6, "quant の引数の数");
    assert_eq!(rust_const("TC8Q2_GU_NARGS"), 13, "gu の引数の数");
    assert_eq!(rust_const("TC8Q2_DN_NARGS"), 11, "down の引数の数");
    let sig = |name: &str| -> usize {
        // `__launch_bounds__` 付きの定義なので、関数名 + `(` で探す
        // (名前は本体のどこにも再登場しない)。
        let at = EXP_TC8Q2_SRC
            .find(&format!("{name}("))
            .unwrap_or_else(|| panic!("{name} の定義が無い"));
        let rest = &EXP_TC8Q2_SRC[at..];
        let open = rest.find('(').expect("(");
        let close = rest.find(")\n{").expect(")");
        rest[open..close].matches(',').count() + 1
    };
    assert_eq!(sig("dno_exp_tc8q2_quant"), 6, "quant の引数の数が違う");
    assert_eq!(sig("dno_exp_tc8q2_gu_iq2s"), 13, "gu の引数の数が違う");
    assert_eq!(sig("dno_exp_tc8q2_dn_iq4nl"), 11, "down の引数の数が違う");
    // ゲート台帳: task 4221 で既定 on の台帳へ移った (PTX とエントリもそこにある)。
    assert!(
        GATE_AUDIT_SRC.contains("env: \"DENNO_PF_TC8Q2\""),
        "gate_audit に DENNO_PF_TC8Q2 が無い"
    );
    assert!(
        GATE_AUDIT_SRC.contains("path_env: \"DENNO_EXP_TC8Q2_PTX\""),
        "gate_audit に PTX の差し替え env が無い"
    );
    for n in names {
        assert!(GATE_AUDIT_SRC.contains(n), "既定 on の台帳に {n} が無い");
    }
    assert!(
        GATE_AUDIT_SRC.contains("on: crate::model::exp_pf::tc8q2_on"),
        "既定 on の台帳にゲート関数が無い"
    );
}

/// 行の 16 B 入れ替え (`t8q2_swz`) が **8 行 x 4 ワードを 32 バンクへ
/// 1 回ずつ**写すこと。ここが崩れると ncu の「過剰 smem wavefront 37%」が戻る。
#[test]
fn task4106_tc8q2_swizzle_removes_bank_conflicts() {
    // .cu の t8q2_swz と同じ式 (32 B 行、オフセットは 4 B ワード)。
    let swz = |row: usize, off: usize| -> usize { row * 32 + (off ^ (((row >> 2) & 1) << 4)) };
    // B 断片の 2 読み (4t と 16+4t): 8 行 x 4 レーン = 32 ワードが別バンク。
    for base in [0usize, 16] {
        let mut bank = [0usize; 32];
        for row in 0..8usize {
            for t in 0..4usize {
                let b = (swz(row, base + 4 * t) / 4) % 32;
                bank[b] += 1;
            }
        }
        assert!(
            bank.iter().all(|&c| c == 1),
            "読み (base={base}) が 32 バンクを 1 回ずつ覆っていない: {bank:?}"
        );
    }
    // 書き (8 B = 2 ワード x 4 スレッド x 8 行): 256 B なので 2 wavefront が最小。
    // 各バンクがちょうど 2 回ずつ。
    let mut bank = [0usize; 32];
    for row in 0..8usize {
        for wc in 0..4usize {
            let w = swz(row, wc * 8) / 4;
            assert_eq!(w % 2, 0, "8 B 書きが 2 ワード境界に乗っていない");
            bank[w % 32] += 1;
            bank[(w + 1) % 32] += 1;
        }
    }
    assert!(
        bank.iter().all(|&c| c == 2),
        "書きが最小の 2 wavefront になっていない: {bank:?}"
    );
    // 入れ替えを外すと 2 行が同じバンク群を踏む (テストが効いていることの確認)。
    let mut bad = [0usize; 32];
    for row in 0..8usize {
        for t in 0..4usize {
            bad[(row * 32 + 4 * t) / 4 % 32] += 1;
        }
    }
    assert!(bad.iter().any(|&c| c == 2), "素の行ストライドで衝突しないのはおかしい");
}

/// 量子化と積の順が tc8q 版と 1 文字も違わないこと (出力はビット一致)。
#[test]
fn task4106_tc8q2_matches_tc8q_math() {
    let tc8q = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/kernels_exp_iq_tc8q.cu"),
    )
    .expect("kernels_exp_iq_tc8q.cu が読める");
    for frag in [
        "const float inv = (a > 0.0f) ? (127.0f / a) : 0.0f;",
        "int q = __float2int_rn(v * inv);",
        "q = max(-127, min(127, q));",
        "(a > 0.0f) ? (a * (1.0f / 127.0f)) : 0.0f",
        "const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;",
        "o->s = db * (62.0f / 127.0f);",
        "ag[j][0] = fmaf((float)(int)cg[0], dx0 * fg.x, ag[j][0]);",
    ] {
        assert!(tc8q.contains(frag), "tc8q 版に {frag} が無い");
        assert!(EXP_TC8Q2_SRC.contains(frag), "tc8q2 版に {frag} が無い");
    }
    // gu の epilogue は 32 列ブロックで閉じる (register 削減の芯)。
    assert!(
        EXP_TC8Q2_SRC.contains("float p[4][4];"),
        "gu の epilogue が 32 列ブロックで閉じていない"
    );
}

// ---------------------------------------------------------------------------
// task 4221: tc8q2 は prefill 専用で、decode 経路に 1 行も触れない
// ---------------------------------------------------------------------------
//
// P4166 の lab で tc8q2 を入れた回だけ decode が +4.2% に見えた。tc8q2 は
// 層優先 prefill の expert FFN (`moe_experts_iq_pf_layer_stream_io`) だけが
// 選ぶカーネルで、decode はこの関数を通らない。ここでは
//   (a) decode 側のモジュールが tc8q2 を参照しないこと、
//   (b) 選択点が prefill の io 関数 1 箇所だけであること、
//   (c) VRAM の確保が tc8q (Iq8q) と同じ枝を通ること (新しい置き場が無い)
// をソースで固定する。数値の一致は lab の decode で読む。
#[test]
fn task4221_tc8q2_is_prefill_only_and_vram_neutral() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    // (a) decode 側は tc8q2 を 1 度も参照しない。
    for rel in [
        "src/cuda/moe_dec.rs",
        "src/model/qwen4exp/mod.rs",
        "src/model/qwen4exp/moe.rs",
        "src/model/qwen4exp/mt_exp.rs",
    ] {
        let s = std::fs::read_to_string(manifest.join(rel))
            .unwrap_or_else(|_| panic!("{rel} が読めない"));
        assert!(
            !s.contains("tc8q2"),
            "{rel} が tc8q2 を参照している (decode 経路に触ってはいけない)"
        );
    }
    // (b) 選択点は 1 箇所だけ。io 関数の中にある。
    let moe_pf = std::fs::read_to_string(manifest.join("src/cuda/moe_pf.rs"))
        .expect("src/cuda/moe_pf.rs が読めない");
    assert_eq!(
        moe_pf.matches("crate::model::exp_pf::tc8q2_on()").count(),
        1,
        "tc8q2 の選択点が 1 箇所でない"
    );
    let io_start = moe_pf
        .find("fn moe_experts_iq_pf_layer_stream_io(")
        .expect("io 関数が無い");
    let sel = moe_pf
        .find("crate::model::exp_pf::tc8q2_on()")
        .expect("選択点が無い");
    assert!(
        sel > io_start,
        "tc8q2 の選択が層優先 prefill の io 関数より前にある"
    );
    let after = moe_pf[io_start..]
        .find("\nfn ")
        .map(|i| io_start + i)
        .unwrap_or(moe_pf.len());
    assert!(sel < after, "tc8q2 の選択が io 関数の外にある");
    // (c) 活性の量子化の確保 (q_on) は tc8q と同じ枝を通る = 新しい置き場が無い。
    assert!(
        moe_pf.contains("Some(TcSet::Iq8q2(_))") && moe_pf.contains("Some(TcSet::Iq8q3(_))"),
        "q_on が Iq8q2 / Iq8q3 を含んでいない (確保の枝が tc8q と別になる)"
    );
    // カーネル側も device の malloc を持たない (smem だけ)。
    assert!(
        !EXP_TC8Q2_SRC.contains("cudaMalloc") && !EXP_TC8Q2_SRC.contains("malloc("),
        "tc8q2 の .cu が device の確保を持っている (VRAM 中立でない)"
    );
}

// ---------------------------------------------------------------------------
// task 4271: prefill の Q8_0 射影 (ssm の qkv / z / out) を int8 tensor core で回す
// (`kernels_gemm_tc_i8.cu`)。活性の量子化をタイルの外へ出した版。
// ---------------------------------------------------------------------------

const Q8_I8MMA_SRC: &str = include_str!("../kernels/kernels_gemm_tc_i8.cu");

#[test]
fn task4271_q8_i8mma_kernel_and_wiring() {
    let d = defines(Q8_I8MMA_SRC);
    assert_eq!(eval_define("GI_BM", &d), 128, "GI_BM");
    assert_eq!(eval_define("GI_BN", &d), 64, "GI_BN");
    assert_eq!(eval_define("GI_BK", &d), 256, "GI_BK");
    assert_eq!(eval_define("GI_LD", &d), 272, "GI_LD");
    assert_eq!(eval_define("GI_BLOCKS", &d), 8, "GI_BLOCKS");
    assert_eq!(eval_define("GI_THREADS", &d), 256, "GI_THREADS");
    // 共有メモリ: sW 2 x BN x LD (バイト) + sWd 2 x BLOCKS x BN x 2。
    let smem = eval_define("GI_SMEM_BYTES", &d);
    let expect = 2 * 64 * 272 + 2 * 8 * 64 * 2;
    assert_eq!(expect, smem, "GI_SMEM_BYTES の見積りが違う");
    assert!(expect <= 48 * 1024, "静的 smem {expect} B が 48 KiB を超える");
    // ホスト側のミラー定数 (cuda/mod.rs)。
    assert_eq!(rust_const("GI_BM"), 128, "GI_BM のミラー");
    assert_eq!(rust_const("GI_BN"), 64, "GI_BN のミラー");
    assert_eq!(rust_const("GI_BK"), 256, "GI_BK のミラー");

    // 2 つの入口 (extern "C" なので PTX の名前がそのまま引ける)。
    assert!(
        Q8_I8MMA_SRC.contains("extern \"C\" __global__ void dno_gemm_tc_i8_quant("),
        "入口 dno_gemm_tc_i8_quant が無い"
    );
    assert!(
        Q8_I8MMA_SRC.contains("extern \"C\" __global__ void dno_gemm_tc_i8_w("),
        "入口 dno_gemm_tc_i8_w が無い"
    );
    // 直接 PTX の int8 mma (bf16 の wmma ではない)。
    assert!(
        Q8_I8MMA_SRC.contains("mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32"),
        "int8 の mma.m16n8k32 が無い"
    );
    assert!(!Q8_I8MMA_SRC.contains("wmma::"), "bf16 の wmma が残っている");
    // cp.async の 2 段。
    for s in [
        "cp.async.cg.shared.global [%0], [%1], 16;",
        "cp.async.commit_group;",
        "cp.async.wait_group %0;",
    ] {
        assert!(Q8_I8MMA_SRC.contains(s), "cp.async が無い: {s}");
    }
    // 活性の量子化はタイルの外: gemm 本体に shfl (amax の縮約) が無い。
    // (task 4296 の第 3 版より前 = dno_gi_body の範囲だけを見る)
    let body_start = Q8_I8MMA_SRC
        .find("__device__ __forceinline__ void dno_gi_body(")
        .expect("dno_gi_body が無い");
    let body_tail = &Q8_I8MMA_SRC[body_start..];
    let body = &body_tail[..body_tail
        .find("// task 4296: 同じ Q8_0 射影の第 3 版")
        .expect("task 4296 の区切りが無い")];
    assert!(
        !body.contains("__shfl_xor_sync"),
        "gemm 本体に shfl (活性の量子化) が残っている"
    );
    // task 4271: ブロック別スケールは smem の sW から詰め直す (グローバル 2 B 読みを
    // しない)。ncu t4271b の過剰グローバルセクタ 57% の主因を消す変更。
    assert!(
        Q8_I8MMA_SRC.contains("__device__ __forceinline__ void dno_gi_sfill("),
        "sW から sWd を作る dno_gi_sfill が無い"
    );
    assert!(
        !Q8_I8MMA_SRC.contains("w + (size_t)(n0 + r) * row_bytes"),
        "ブロック別スケールをグローバルから 2 B ずつ読んでいる"
    );
    // 活性は uint2 (8 B) で読み、語順の置換は quant 側が行う。
    assert!(
        Q8_I8MMA_SRC.contains("const uint2 v = *reinterpret_cast<const uint2*>(p + 8 * t);"),
        "活性を uint2 で読んでいない (セクタが半分しか埋まらない)"
    );
    assert!(
        Q8_I8MMA_SRC.contains("(size_t)pw * 4"),
        "quant が語順を並べ替えていない"
    );

    // ホストが 2 つの入口を読む。
    assert!(cuda_rs().contains("b\"dno_gemm_tc_i8_quant\\0\""), "quant の入口を読んでいない");
    assert!(cuda_rs().contains("b\"dno_gemm_tc_i8_w\\0\""), "gemm の入口を読んでいない");
    // build_ptx.sh の target と targets_all。
    assert!(
        BUILD_PTX_SH.contains("gemm_tc_i8)   echo \"kernels_gemm_tc_i8.cu|fmad|compute_90\""),
        "build_ptx.sh の gemm_tc_i8 が compute_90 でない"
    );
    assert!(
        build_ptx_targets_all_text()
            .split_whitespace()
            .any(|t| t == "gemm_tc_i8"),
        "targets_all に gemm_tc_i8 が無い"
    );
    // ゲートが両方の台帳に載っている。
    assert!(
        GATE_AUDIT_SRC.contains("env: \"DENNO_PF_Q8_I8MMA\""),
        "gate_audit に DENNO_PF_Q8_I8MMA が無い"
    );
    // ssm の 2 つの起動サイト (qkv/z と out) が q8_i8mma を通る。
    let gdn = include_str!("../src/cuda/gdn.rs");
    assert!(gdn.contains("q8_i8mma_prepare(&ctx, xo, m, e)"), "qkv/z の量子化が無い");
    assert!(gdn.contains("q8_i8mma_prepare(&ctx, yo, m, vd)"), "out の量子化が無い");
    assert!(gdn.contains("q8_i8mma_gemm("), "q8_i8mma_gemm の起動が無い");
}

// ---------------------------------------------------------------------------
// task 4296: Q8_0 射影の行スケール版 (quant2 + w3/w4)。
//
// 旧版は b ループ (32 要素ブロック) ごとに dX を読み、c*dx*dW の 4 乗算を
// 払っていた。行スケール版は dX を行で 1 回だけ読み、内側は c*dW の 4 fma
// だけにする。w3 はさらに 1 warp = 32 トークンにして B 断片の読みを 2 本の
// mma で共有する (w4 は 16 トークンのまま)。
// ---------------------------------------------------------------------------
#[test]
fn task4296_q8_i8mma_row_scale_kernels_and_wiring() {
    // 3 つの入口が PTX の名前で引ける形で存在する。
    for name in [
        "dno_gemm_tc_i8_quant2",
        "dno_gemm_tc_i8_w3",
        "dno_gemm_tc_i8_w4",
    ] {
        assert!(
            Q8_I8MMA_SRC.contains(&format!("extern \"C\" __global__ void {name}(")),
            "入口 {name} が無い"
        );
    }
    // w3 は 32 トークン、w4 は 16 トークンの本体を呼ぶ (task 4991 で nsplit /
    // kslice が付いた。w3 / w4 は分割なしの 1, 0)。
    assert!(
        Q8_I8MMA_SRC.contains("dno_gi_body2<32>(w, xq, xs, out, nt, n_in, n_out, row_bytes, 1, 0);"),
        "w3 が 32 トークン版を呼んでいない"
    );
    assert!(
        Q8_I8MMA_SRC.contains("dno_gi_body2<16>(w, xq, xs, out, nt, n_in, n_out, row_bytes, 1, 0);"),
        "w4 が 16 トークン版を呼んでいない"
    );

    // 本体 (dno_gi_body2) は活性のスケールを b ループの外で読む = xs の読みが
    // 2 本 (tok[r][0] / tok[r][1]) だけ。旧版は b ごとに読んでいた。
    let start = Q8_I8MMA_SRC
        .find("void dno_gi_body2(")
        .expect("dno_gi_body2 が無い");
    let body2 = &Q8_I8MMA_SRC[start..];
    let body2 = &body2[..body2.find("// w3: 1 warp").unwrap_or(body2.len())];
    assert_eq!(
        body2.matches("__half2float(xs[").count(),
        2,
        "行スケール版の本体が活性スケールを b ループの中で読んでいる"
    );
    assert!(
        !body2.contains("dx0"),
        "行スケール版の本体に旧版の dx0 (ブロック別スケール) が残っている"
    );
    // 1 ブロックのトークン数は GI_BM * NTOK (16 -> 128、32 -> 256)。
    assert!(
        body2.contains("blockIdx.y * (GI_BM * NTOK)"),
        "ブロックのトークン数が GI_BM * NTOK でない"
    );
    // 量子化は行の amax を 1 回だけ取り、語順の置換は quant と同じ。
    let q2 = Q8_I8MMA_SRC
        .find("void dno_gemm_tc_i8_quant2(")
        .expect("quant2 が無い");
    let q2 = &Q8_I8MMA_SRC[q2..];
    let q2 = &q2[..q2.find("template <int TPW>").unwrap_or(q2.len())];
    assert_eq!(
        q2.matches("__shfl_xor_sync").count(),
        5,
        "quant2 の amax 縮約が 5 段でない"
    );
    assert!(
        q2.contains("(pw << 2) + (li & 3)"),
        "quant2 が quant と同じ語順の置換をしていない"
    );

    // ホスト: 任意ロード (古い PTX でも既定経路は動く) と variant の選択。
    let cuda = cuda_rs();
    let gemm = include_str!("../src/cuda/gemm.rs");
    for e in ["dno_gemm_tc_i8_quant2", "dno_gemm_tc_i8_w3", "dno_gemm_tc_i8_w4"] {
        assert!(
            gemm.contains(&format!("b\"{e}\\0\"")),
            "ホストが {e} を読んでいない"
        );
    }
    assert!(
        cuda.contains("quant2: Option<CUfunction>"),
        "Q8I8MmaGemm に quant2 の器が無い"
    );
    assert!(
        gemm.contains("let (f, grid_y) = if b.row_scale {"),
        "q8_i8mma_gemm が row_scale でカーネルを選んでいない"
    );
    assert!(
        gemm.contains("pf_q8_i8mma_variant_bm(variant)"),
        "grid.y が variant のトークン数を使っていない"
    );
    assert!(
        gemm.contains("b.row_scale = row_scale;"),
        "prepare が row_scale を記録していない"
    );

    // ゲートの台帳: 既定 off、PTX のエントリも両方の台帳に載っている。
    assert!(
        GATE_AUDIT_SRC.contains("env: \"DENNO_PF_Q8_I8MMA3\""),
        "gate_audit に DENNO_PF_Q8_I8MMA3 が無い"
    );
    assert!(
        GATE_AUDIT_SRC.contains("env: \"DENNO_PF_Q8_I8MMA4\""),
        "gate_audit に DENNO_PF_Q8_I8MMA4 が無い"
    );
    let env_gates = include_str!("../src/env_gates.rs");
    assert!(
        env_gates.contains("(\"DENNO_PF_Q8_I8MMA3\", \"on\")"),
        "KNOWN_ENV_DEFAULTS で DENNO_PF_Q8_I8MMA3 が既定 on でない"
    );
    assert!(
        env_gates.contains("(\"DENNO_PF_Q8_I8MMA4\", \"off\")"),
        "KNOWN_ENV_DEFAULTS に DENNO_PF_Q8_I8MMA4 が無い"
    );
    // w3 は既定 on なので DEFAULT_ON_GATES、w4 は opt-in。
    let on_at = GATE_AUDIT_SRC
        .find("pub const DEFAULT_ON_GATES")
        .expect("DEFAULT_ON_GATES が無い");
    let opt_at = GATE_AUDIT_SRC
        .find("pub const OPT_IN_PTX_GATES")
        .expect("OPT_IN_PTX_GATES が無い");
    let i3 = GATE_AUDIT_SRC
        .find("env: \"DENNO_PF_Q8_I8MMA3\"")
        .expect("DENNO_PF_Q8_I8MMA3 が無い");
    let i4 = GATE_AUDIT_SRC
        .find("env: \"DENNO_PF_Q8_I8MMA4\"")
        .expect("DENNO_PF_Q8_I8MMA4 が無い");
    assert!(
        on_at < i3 && i3 < opt_at,
        "DENNO_PF_Q8_I8MMA3 が DEFAULT_ON_GATES に無い"
    );
    assert!(i4 > opt_at, "DENNO_PF_Q8_I8MMA4 が OPT_IN に無い");
}

// ---------------------------------------------------------------------------
// task 4611: w3 の最適化版 (`dno_gemm_tc_i8_w3o`、`DENNO_PF_I8W3_OPT`)。
//
// w3 との違いは 2 つだけ。(1) ブロック別スケールの詰め直しを cp.async の
// 運び手 (wc==0 が偶数 b、wc==2 が奇数 b) に任せ、ステップの `__syncthreads`
// を 2 -> 1 に。(2) 活性の A 断片を 1 個先の b まで先読み。数値の流れは同じ。
// ---------------------------------------------------------------------------
#[test]
fn task4611_i8w3_opt_kernel_and_wiring() {
    // 入口が PTX の名前で引ける形で存在し、body2o を呼ぶ。
    assert!(
        Q8_I8MMA_SRC.contains("extern \"C\" __global__ void dno_gemm_tc_i8_w3o("),
        "入口 dno_gemm_tc_i8_w3o が無い"
    );
    assert!(
        Q8_I8MMA_SRC.contains("dno_gi_body2o<32>(w, xq, xs, out, nt, n_in, n_out, row_bytes);"),
        "w3o が最適化本体を呼んでいない"
    );

    // body2o の中身: ステップの barrier が 1 回だけ、詰め直しは wc で分担、
    // 先読み用の an[] がある。
    let start = Q8_I8MMA_SRC.find("void dno_gi_body2o(").expect("body2o が無い");
    let rest = &Q8_I8MMA_SRC[start..];
    let body = &rest[..rest
        .find("// task 4611: w3 の最適化版 (barrier 半減")
        .unwrap_or(rest.len())];
    assert_eq!(
        body.matches("__syncthreads();").count(),
        1,
        "body2o のステップ内 __syncthreads が 1 回でない (詰め直しを barrier の前へ)"
    );
    assert!(body.contains("if (wc == 0)"), "偶数 b の詰め直しが無い");
    assert!(body.contains("} else if (wc == 2) {"), "奇数 b の詰め直しが無い");
    assert!(body.contains("unsigned int an[NTOK][4];"), "A 断片の先読みが無い");
    // 数値の流れ: 行スケールを b ループの外で読み、f32 fma の順は同じ。
    assert_eq!(
        body.matches("__half2float(xs[").count(),
        2,
        "行スケールの読みが 2 本でない"
    );
    assert!(!body.contains("dx0"), "旧版のブロック別スケールが残っている");

    // ホスト: 任意ロードと、ゲート on のときだけ w3o を選ぶ分岐。
    let gemm = include_str!("../src/cuda/gemm.rs");
    assert!(gemm.contains("b\"dno_gemm_tc_i8_w3o\\0\""), "ホストが w3o を読んでいない");
    assert!(
        gemm.contains("if variant == 2 && pf_i8w3_opt_on()"),
        "ゲート on のとき w3o を選んでいない"
    );
    assert!(gemm.contains("fns.w3o.or(fns.w3)"), "PTX に w3o が無いとき w3 へ落ちない");
    assert!(cuda_rs().contains("w3o: Option<CUfunction>"), "Q8I8MmaGemm に w3o の器が無い");

    // ゲートの台帳: task 4656 で既定 on (DEFAULT_ON_GATES) へ移した。
    assert!(
        GATE_AUDIT_SRC.contains("env: \"DENNO_PF_I8W3_OPT\""),
        "gate_audit に DENNO_PF_I8W3_OPT が無い"
    );
    let env_gates = include_str!("../src/env_gates.rs");
    assert!(
        env_gates.contains("(\"DENNO_PF_I8W3_OPT\", \"on\")"),
        "KNOWN_ENV_DEFAULTS で DENNO_PF_I8W3_OPT が既定 on でない"
    );
    let on_at = GATE_AUDIT_SRC.find("pub const DEFAULT_ON_GATES").expect("DEFAULT_ON_GATES が無い");
    let opt_at = GATE_AUDIT_SRC
        .find("pub const OPT_IN_PTX_GATES")
        .expect("OPT_IN_PTX_GATES が無い");
    let off_at = GATE_AUDIT_SRC
        .find("pub const DEFAULT_OFF_GATES")
        .expect("DEFAULT_OFF_GATES が無い");
    let iw = GATE_AUDIT_SRC
        .find("env: \"DENNO_PF_I8W3_OPT\"")
        .expect("DENNO_PF_I8W3_OPT が無い");
    assert!(iw > on_at && iw < opt_at, "DENNO_PF_I8W3_OPT が既定 on の台帳に無い");
    // 既定 off の台帳には載っていない (二重登録しない)。
    assert!(
        !GATE_AUDIT_SRC[off_at..].contains("env: \"DENNO_PF_I8W3_OPT\""),
        "DENNO_PF_I8W3_OPT が既定 off の台帳にも載っている"
    );
}

// ---------------------------------------------------------------------------
// task 4656: w3o の占有を上げる版 (`dno_gemm_tc_i8_w3p`、DENNO_PF_I8W3_OPT2)。
// 出力行 32 / ブロック、smem 18,432 B、`__launch_bounds__(256, 2)`。
// ---------------------------------------------------------------------------
#[test]
fn task4656_i8w3_opt2_kernel_and_wiring() {
    let d = defines(Q8_I8MMA_SRC);
    assert_eq!(eval_define("GI_P_BN", &d), 32, "GI_P_BN");
    let smem = eval_define("GI_P_SMEM_BYTES", &d);
    let expect = 2 * 32 * 272 + 2 * 8 * 32 * 2;
    assert_eq!(expect, smem, "GI_P_SMEM_BYTES の見積りが違う");
    assert!(
        expect <= 32 * 1024,
        "w3p の静的 smem {expect} B が 32 KiB を超える (2 ブロック/SM の条件)"
    );
    // 2 ブロック/SM を強制する launch bounds (<= 128 regs/thread)。
    assert!(
        Q8_I8MMA_SRC.contains(
            "extern \"C\" __global__ void __launch_bounds__(256, 2) dno_gemm_tc_i8_w3p("
        ),
        "入口 dno_gemm_tc_i8_w3p が __launch_bounds__(256, 2) 付きで無い"
    );
    assert!(
        Q8_I8MMA_SRC.contains("dno_gi_body2p<32, GI_P_BN>(w, xq, xs, out, nt, n_in, n_out, row_bytes);"),
        "w3p が body2p を呼んでいない"
    );

    // body2p の中身: ステップの barrier は 1 回、j は NB/8 = 4 本、facc は 32 本。
    let start = Q8_I8MMA_SRC.find("void dno_gi_body2p(").expect("body2p が無い");
    let rest = &Q8_I8MMA_SRC[start..];
    let body = &rest[..rest
        .find("// task 4656: 2 ブロック/SM 版 (出力行 32 / ブロック")
        .unwrap_or(rest.len())];
    assert_eq!(
        body.matches("__syncthreads();").count(),
        1,
        "body2p のステップ内 __syncthreads が 1 回でない"
    );
    assert!(body.contains("constexpr int NJ = NB / 8;"), "NJ が NB/8 でない");
    assert!(body.contains("float facc[NJ][NTOK][4];"), "facc の形が違う");
    assert!(body.contains("unsigned int an[NTOK][4];"), "A 断片の先読みが無い");
    assert!(body.contains("if (wc == 0) {"), "行スケールの詰め直しが無い");
    // 数値の流れは w3o と同じ (行スケールを b ループの外で 2 本読むだけ)。
    assert_eq!(
        body.matches("__half2float(xs[").count(),
        2,
        "行スケールの読みが 2 本でない"
    );

    // ホスト: 任意ロード、ゲート on のときだけ w3p を選ぶ分岐、grid は n_out / 32。
    let gemm = include_str!("../src/cuda/gemm.rs");
    assert!(gemm.contains("b\"dno_gemm_tc_i8_w3p\\0\""), "ホストが w3p を読んでいない");
    assert!(
        gemm.contains("if variant == 2 && pf_i8w3_opt2_on() && fns.w3p.is_some()"),
        "ゲート on のとき w3p を選んでいない"
    );
    assert!(
        gemm.contains("gx = (n_out / bn) as u32;"),
        "w3p の grid.x が n_out / bn でない"
    );
    assert!(cuda_rs().contains("w3p: Option<CUfunction>"), "Q8I8MmaGemm に w3p の器が無い");

    // ゲートの台帳: OPT_IN に載り、既定 off。
    assert!(
        GATE_AUDIT_SRC.contains("env: \"DENNO_PF_I8W3_OPT2\""),
        "gate_audit に DENNO_PF_I8W3_OPT2 が無い"
    );
    let env_gates = include_str!("../src/env_gates.rs");
    assert!(
        env_gates.contains("(\"DENNO_PF_I8W3_OPT2\", \"off\")"),
        "KNOWN_ENV_DEFAULTS で DENNO_PF_I8W3_OPT2 が既定 off でない"
    );
}


// ---------------------------------------------------------------------------
// task 4902: shared expert 用 small-tile int8 GEMM (`dno_gemm_tc_i8_w3s`、
// DENNO_PF_SHARED_I8_OPT)。k ステップ 128 要素 (K=640 と K=2560 が割り切れる)、
// 128 トークン x 64 行、smem 18,432 B、`__launch_bounds__(256, 2)`。
// ---------------------------------------------------------------------------
#[test]
fn task4902_shared_i8_kernel_and_wiring() {
    let d = defines(Q8_I8MMA_SRC);
    assert_eq!(eval_define("GI_S_BN", &d), 64, "GI_S_BN");
    assert_eq!(eval_define("GI_S_NBLK", &d), 4, "GI_S_NBLK");
    assert_eq!(eval_define("GI_S_LD", &d), 136, "GI_S_LD");
    let smem = eval_define("GI_S_SMEM_BYTES", &d);
    let expect = 2 * 64 * 136 + 2 * 4 * 64 * 2;
    assert_eq!(expect, smem, "GI_S_SMEM_BYTES の見積りが違う");
    assert!(expect <= 32 * 1024, "w3s の静的 smem {expect} B が 32 KiB を超える");
    // k ステップ 128 は Q8_0 ブロック 4 個 = 136 B。
    assert_eq!(4 * 34, eval_define("GI_S_LD", &d), "k ステップのバイト数が 4 ブロックでない");
    assert!(
        Q8_I8MMA_SRC.contains(
            "extern \"C\" __global__ void __launch_bounds__(256, 2) dno_gemm_tc_i8_w3s("
        ),
        "入口 dno_gemm_tc_i8_w3s が __launch_bounds__(256, 2) 付きで無い"
    );
    assert!(
        Q8_I8MMA_SRC.contains("dno_gi_body3<16>(w, xq, xs, out, nt, n_in, n_out, row_bytes);"),
        "w3s が body3 を呼んでいない"
    );
    // body3 の中身: ステップ barrier は 1 回、k ステップは NBLK*32。
    let start = Q8_I8MMA_SRC.find("void dno_gi_body3(").expect("body3 が無い");
    let rest = &Q8_I8MMA_SRC[start..];
    let body = &rest[..rest.find("extern \"C\" __global__ void __launch_bounds__(256, 2) dno_gemm_tc_i8_w3s(").unwrap_or(rest.len())];
    assert_eq!(
        body.matches("__syncthreads();").count(),
        1,
        "body3 のステップ内 __syncthreads が 1 回でない"
    );
    assert!(body.contains("const int nstep = (n_in >> 5) / NBLK;"), "nstep が NBLK で割っていない");
    assert!(body.contains("const int k0 = st * (NBLK * 32);"), "k0 が NBLK*32 でない");
    assert!(body.contains("float facc[8][NTOK][4];"), "facc の形が違う");
    // 重みの流し込みは 1 行 4 スレッド (64 行を覆う)。1 行 8 スレッドだと
    // 32 行しか運ばず、残り半分の重みが 0 のままになる (lab t4902a で踏んだ)。
    assert!(body.contains("const int wr = tid >> 2;  // 行 (0..63)"), "wr が 1 行 4 スレッドでない");
    assert!(body.contains("const int wc = tid & 3;   // 8 B チャンクの担当 (0..3)"), "wc が 0..3 でない");
    // 136 は 16 の倍数でないので 16 B の cp.async は奇数ステップで整列違反になる
    // (lab t4902b の CUDA error 716)。流し込みは 8 B の cp.async だけを使う。
    let fill_start = Q8_I8MMA_SRC.find("void dno_gi_fill_s(").expect("fill_s が無い");
    let fill_rest = &Q8_I8MMA_SRC[fill_start..];
    let fill = &fill_rest[..fill_rest.find("template <int TPW>").unwrap_or(fill_rest.len())];
    assert!(fill.contains("for (int c = wc; c < 17; c += 4)"), "8 B チャンク 17 本のループが無い");
    assert!(fill.contains("dno_gi_cp8(dst + c * 8, src + c * 8);"), "8 B で運んでいない");
    assert!(!fill.contains("dno_gi_cp16("), "16 B の cp.async を fill で使っている");
    assert_ne!(136 % 16, 0, "136 が 16 の倍数になっている (前提が変わる)");

    // ホスト: 任意ロード、ゲート on のときだけ w3s を選ぶ分岐、grid は 64 行 / 128 トークン。
    let gemm = include_str!("../src/cuda/gemm.rs");
    assert!(gemm.contains("b\"dno_gemm_tc_i8_w3s\\0\""), "ホストが w3s を読んでいない");
    assert!(
        gemm.contains("if pf_shared_i8_opt_on() && pf_shared_i8_eligible(ty, nt, n_in, n_out)"),
        "shared の分岐が無い"
    );
    assert!(
        gemm.contains("q8_i8mma_prepare_shared(ctx, x, nt, n_in)?"),
        "prepare_shared を呼んでいない"
    );
    assert!(
        gemm.contains("q8_i8mma_gemm_shared(ctx, w, y, nt, n_in, n_out, rb)?"),
        "gemm_shared を呼んでいない"
    );
    assert!(
        gemm.contains("let gx = (n_out / PF_SHARED_I8_BN) as u32;")
            && gemm.contains("let gy = nt.div_ceil(PF_SHARED_I8_BM) as u32;"),
        "w3s の grid が 64 行 / 128 トークンでない"
    );
    assert!(cuda_rs().contains("w3s: Option<CUfunction>"), "Q8I8MmaGemm に w3s の器が無い");

    // ゲートの台帳: OPT_IN に載り、既定 off。
    assert!(
        GATE_AUDIT_SRC.contains("env: \"DENNO_PF_SHARED_I8_OPT\""),
        "gate_audit に DENNO_PF_SHARED_I8_OPT が無い"
    );
    let env_gates = include_str!("../src/env_gates.rs");
    assert!(
        env_gates.contains("\"DENNO_PF_SHARED_I8_OPT\""),
        "KNOWN_ENV_GATES に DENNO_PF_SHARED_I8_OPT が無い"
    );
    #[cfg(feature = "cuda")]
    assert!(
        denno_engine::gate_audit::DEFAULT_ON_GATES
            .iter()
            .any(|g| g.env == "DENNO_PF_SHARED_I8_OPT"),
        "DEFAULT_ON_GATES に DENNO_PF_SHARED_I8_OPT が載っていない"
    );
}

// ---------------------------------------------------------------------------
// task 4705: decode full attention (bf16 flashdec) の MAXB=2 版
// ---------------------------------------------------------------------------

const ATTN_DEC6_SRC: &str = include_str!("../kernels/kernels_attn_dec6.cu");

/// task 4705: `attn_dec7` は `kernels_attn_dec6.cu` を `-DDNO_FDT_MAXB=2` で
/// 作り直した PTX で、`DENNO_DEC_FULL_ATTN_OPT` の回だけ `dh <= 256` で選ばれる。
/// `.cu` 側の既定 (4) とホストの門 (`DEC7_MAX_DH = 2 * 128`) が食い違うと
/// b = 2 以降の要素が黙って落ちるので、ここで突き合わせる。
#[test]
fn t4705_attn_dec7_maxb2_is_wired() {
    // ---- build_ptx.sh: target と -D ----
    let targets = build_ptx_targets_all_text();
    assert!(
        targets.split_whitespace().any(|t| t == "attn_dec7"),
        "build_ptx.sh の targets_all に attn_dec7 が無い: {targets}"
    );
    assert!(
        BUILD_PTX_SH.contains("attn_dec7)    echo \"kernels_attn_dec6.cu|nofmad_maxb2|compute_90\""),
        "attn_dec7 の spec (kernels_attn_dec6.cu|nofmad_maxb2|compute_90) が変わった"
    );
    assert!(
        BUILD_PTX_SH.contains("-DDNO_FDT_MAXB=2"),
        "nofmad_maxb2 が -DDNO_FDT_MAXB=2 を渡していない"
    );
    // dec6 の PTX は今までどおり MAXB=4 で作る (既定経路を変えない)。
    assert!(
        BUILD_PTX_SH.contains("attn_dec6)    echo \"kernels_attn_dec6.cu|nofmad|compute_90\""),
        "attn_dec6 の spec が変わった (既定経路の PTX が別物になる)"
    );

    // ---- .cu: 既定は 4、MAXB=2 で dh = 256 を覆える ----
    let d = defines(ATTN_DEC6_SRC);
    let maxb = eval_define("DNO_FDT_MAXB", &d);
    assert_eq!(maxb, 4, "kernels_attn_dec6.cu の既定 DNO_FDT_MAXB が 4 でない");
    // 1 lane が 4 要素ずつ担当し、1 巡で MAXB * 128 要素。
    assert!(2 * 128 >= 256, "MAXB=2 が dh=256 を覆えていない");
    // 要素の番号は b * 128 + lane * 4 (ホストの門もこの式から決める)。
    assert!(
        ATTN_DEC6_SRC.contains("const int i = b * 128 + lane * 4;"),
        "要素の番号付け (b * 128 + lane * 4) が変わった (DEC7_MAX_DH を直すこと)"
    );

    // ---- ホスト: ゲート・門・読み込み先 ----
    let cuda = cuda_rs();
    assert!(
        cuda.contains("const DEC7_MAX_DH: usize = 256;"),
        "DEC7_MAX_DH が 2 * 128 = 256 でない"
    );
    assert!(
        cuda.contains("kernels_attn_dec7.ptx"),
        "dec7 の PTX パスが kernels_attn_dec7.ptx でない"
    );
    assert!(
        cuda.contains("DENNO_DEC_FULL_ATTN_OPT"),
        "ゲート名 DENNO_DEC_FULL_ATTN_OPT が無い"
    );
    // 選ぶ場所: ゲート on かつ dh <= 256 の回だけ dec7、それ以外は dec6。
    assert!(
        cuda.contains("fn bf16_dec_kernels(dh: usize) -> Option<&'static Dec6Kernels> {")
            && cuda.contains("if dec_full_attn_opt_on() && dec7_shape_ok(dh) {")
            && cuda.contains("dec7_kernels()"),
        "bf16_dec_kernels の選択 (ゲート + dh の門 -> dec7) が無い"
    );
    assert!(
        cuda.contains("let dec6_k = if bf16 { bf16_dec_kernels(dh) } else { None };"),
        "attn_launch が bf16_dec_kernels を通っていない"
    );
}

/// task 4745: `DENNO_PF_EXP_HC_FUSE` (MoE prefill の accum + hc combine 融合) が
/// 既定 on で、必要な PTX エントリと台帳の行を持つこと。
///
/// lab t4745a / t4745c の depth8k 2 組で 14k `other` busy が -34.9 / -35.7 ms、
/// t4745c の total gpu_busy が -130.1 ms (14k はビット一致 md5 37078bf1)。
#[test]
fn task4745_pf_exp_hc_fuse_is_default_on_and_wired() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let pf = std::fs::read_to_string(manifest.join("kernels/kernels_pf.cu"))
        .expect("kernels_pf.cu が読めない");
    assert!(
        pf.contains("__global__ void dno_pf_accum_hc("),
        "kernels_pf.cu に dno_pf_accum_hc が無い"
    );
    let ptx = std::fs::read_to_string(manifest.join("kernels/kernels_pf.ptx"))
        .expect("kernels_pf.ptx が読めない");
    let entries = ptx_kernels(&ptx);
    assert_eq!(
        entries.get("dno_pf_accum_hc"),
        Some(&9usize),
        "kernels_pf.ptx の dno_pf_accum_hc の引数が 9 本でない (PTX 再生成が要る)"
    );

    // 既定 on の台帳 (DEFAULT_ON_GATES) に載っている。
    let start = GATE_AUDIT_SRC
        .find("pub const DEFAULT_ON_GATES")
        .expect("DEFAULT_ON_GATES が無い");
    let body = &GATE_AUDIT_SRC[start..];
    let end = body.find("\n];").map(|e| e + 3).unwrap_or(body.len());
    let on_table = &body[..end];
    assert!(
        on_table.contains("env: \"DENNO_PF_EXP_HC_FUSE\""),
        "DEFAULT_ON_GATES に DENNO_PF_EXP_HC_FUSE が無い"
    );
    assert!(
        on_table.contains("ptx: \"kernels_pf.ptx\""),
        "DENNO_PF_EXP_HC_FUSE の PTX が kernels_pf.ptx でない"
    );
    // 既定 off の台帳には居ない。
    let off_start = GATE_AUDIT_SRC
        .find("pub const DEFAULT_OFF_GATES")
        .expect("DEFAULT_OFF_GATES が無い");
    let off_body = &GATE_AUDIT_SRC[off_start..];
    let off_end = off_body
        .find("\n];")
        .map(|e| e + 3)
        .unwrap_or(off_body.len());
    assert!(
        !off_body[..off_end].contains("env: \"DENNO_PF_EXP_HC_FUSE\""),
        "DENNO_PF_EXP_HC_FUSE が DEFAULT_OFF_GATES に残っている"
    );

    let env_gates = include_str!("../src/env_gates.rs");
    assert!(
        env_gates.contains("(\"DENNO_PF_EXP_HC_FUSE\", \"on\")"),
        "KNOWN_ENV_DEFAULTS で DENNO_PF_EXP_HC_FUSE が既定 on でない"
    );
    let pf_chain = include_str!("../src/cuda/pf_chain.rs");
    assert!(
        pf_chain.contains("bool_or(std::env::var(\"DENNO_PF_EXP_HC_FUSE\").ok().as_deref(), true)"),
        "pf_chain の読み取りが既定 on をリテラルで持っていない (env_gate_defaults_3654)"
    );
}
