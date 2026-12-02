//! task 3879: AVX-512 / VNNI カーネルの実行時 CPU 機能ガード監査。
//!
//! 2026-12-02 の CI は AVX-512 非対応ランナーで SIGILL した。原因は
//! `crates/denno-engine/src/model/moe_expert.rs` の dispatch が
//! `gemm_iq_zm_pick` を `gemm_iq_z_supported()` 抜きで呼んでいたこと。
//! 本テストは同じクラスのバグを再発させないために、
//!
//! 1. ワークスペースの `crates/*/src/**/*.rs` を走査し、
//!    `#[target_feature(enable = "...")]` を持つ関数を列挙する
//!    (avx512* / avx512vnni を含むものを「要ガード」と分類)。
//! 2. 各カーネルの参照箇所 (直接呼び出し / 関数ポインタ表への cast) をたどり、
//!    呼び出し側が実行時検出 (`*_supported()` / `*_zmm_ok()` /
//!    `gemv_vnni_enabled()`) でガードされているか、
//!    同じ機能集合を持つ `#[target_feature]` 関数の中からのみ参照されているか
//!    (allow-list) を静的に検証する。関数ポインタ表 (`*_pick`) は
//!    その表を返す関数の全呼び出し元まで再帰的に確認する。
//! 3. 実行時ゲートを落としたとき (env で無効化) に dispatch が沈み、
//!    安全なフォールバック経路が動く (SIGILL / panic しない) ことを確かめる。
//!
//! 実行:
//! `cargo test --release -p denno-engine --test simd_feature_guard_3879 -- --test-threads=1`

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// 監査対象のワークスペース (このテストは `crates/denno-engine/tests/` から走る)。
fn workspace_crates_dir() -> PathBuf {
    // CARGO_MANIFEST_DIR = <repo>/crates/denno-engine
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest
        .parent() // <repo>/crates
        .expect("crates ディレクトリ")
        .to_path_buf()
}

/// `dir` 以下の `.rs` を再帰的に集める (依存クレート無し)。
fn collect_rs(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_rs(&p, out);
        } else if p.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(p);
        }
    }
}

/// 1 本の `#[target_feature(enable = "...")]` 関数。
#[derive(Clone, Debug)]
struct Kernel {
    file: usize,
    name: String,
    feats: BTreeSet<String>,
    def_line: usize,
}

impl Kernel {
    fn needs_avx512_or_vnni(&self) -> bool {
        self.feats
            .iter()
            .any(|f| f.starts_with("avx512") || f.contains("vnni"))
    }
    fn covers(&self, other: &Kernel) -> bool {
        other.feats.is_subset(&self.feats)
    }
}

/// ソース 1 本。
struct Source {
    path: String,
    lines: Vec<String>,
}

/// 行から `fn <name>` を取り出す (定義行のみ。`fn(` の型表記は無視)。
fn fn_name(line: &str) -> Option<&str> {
    let idx = line.find("fn ")?;
    // `fn ` の直前が識別子の一部 (例: `unsafe fn` は空白区切りなので OK)。
    let rest = &line[idx + 3..];
    let rest = rest.trim_start();
    let end = rest
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(rest.len());
    if end == 0 {
        return None;
    }
    // 次の非空白が `(` か `<` のときだけ関数定義とみなす
    // (`fn(&[u8]) -> ...` のような型は `fn(` で end==0 なので除外済み)。
    let after = rest[end..].trim_start();
    if !(after.starts_with('(') || after.starts_with('<')) {
        return None;
    }
    Some(&rest[..end])
}

/// 属性行から enable の機能一覧を取り出す。
fn parse_features(line: &str) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    let Some(start) = line.find("enable") else {
        return set;
    };
    let Some(q0) = line[start..].find('"') else {
        return set;
    };
    let after = &line[start + q0 + 1..];
    let Some(q1) = after.find('"') else {
        return set;
    };
    for f in after[..q1].split(',') {
        let f = f.trim();
        if !f.is_empty() {
            set.insert(f.to_string());
        }
    }
    set
}

/// `open` の `{` から対応する `}` の行番号を返す (素朴なブレース計数)。
fn body_end(lines: &[String], open_line: usize) -> usize {
    let mut depth = 0i32;
    let mut started = false;
    for (i, line) in lines.iter().enumerate().skip(open_line) {
        for b in line.bytes() {
            match b {
                b'{' => {
                    depth += 1;
                    started = true;
                }
                b'}' => {
                    depth -= 1;
                    if started && depth == 0 {
                        return i;
                    }
                }
                _ => {}
            }
        }
    }
    lines.len().saturating_sub(1)
}

/// 全ソースから `#[target_feature(enable = ...)]` 関数を列挙する。
fn parse_kernels(sources: &[Source]) -> Vec<Kernel> {
    let mut out = Vec::new();
    for (fi, src) in sources.iter().enumerate() {
        let lines = &src.lines;
        for (i, line) in lines.iter().enumerate() {
            let t = line.trim_start();
            if !t.starts_with("#[target_feature(enable") {
                continue;
            }
            let feats = parse_features(line);
            if feats.is_empty() {
                continue;
            }
            // 直後の `fn NAME` を探す (属性が複数行続くことがある)。
            let mut def = None;
            for (j, l) in lines.iter().enumerate().skip(i + 1).take(8) {
                if let Some(name) = fn_name(l) {
                    def = Some((j, name.to_string()));
                    break;
                }
            }
            let Some((def_line, name)) = def else {
                continue;
            };
            out.push(Kernel {
                file: fi,
                name,
                feats,
                def_line,
            });
        }
    }
    out
}

/// `at` 行を含む最も内側の関数定義行を返す。
///
/// 単に上へ遡ると、直前に閉じた兄弟関数 (同じファイル内の別カーネル) を
/// 拾ってしまう。定義行から `}` までが `at` を含むものだけを候補にする。
fn enclosing_fn(src: &Source, at: usize) -> Option<usize> {
    (0..at)
        .rev()
        .find(|&i| fn_name(&src.lines[i]).is_some() && body_end(&src.lines, i) >= at)
}

/// 関数 `name` の定義行を (file, line) で返す。
fn find_def(kernels: &[Kernel], file: usize, line: usize) -> Option<usize> {
    kernels
        .iter()
        .position(|k| k.file == file && k.def_line == line)
}

/// 単語境界で `name` を探す (前後が識別子文字でない)。
fn word_occurrences(line: &str, name: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let bytes = line.as_bytes();
    let mut from = 0;
    while let Some(rel) = line[from..].find(name) {
        let pos = from + rel;
        let before_ok = pos == 0 || {
            let c = bytes[pos - 1] as char;
            !(c.is_ascii_alphanumeric() || c == '_')
        };
        let after_pos = pos + name.len();
        let after_ok = after_pos >= bytes.len() || {
            let c = bytes[after_pos] as char;
            !(c.is_ascii_alphanumeric() || c == '_')
        };
        if before_ok && after_ok {
            out.push(pos);
        }
        from = pos + name.len();
    }
    out
}

/// `rest` の先頭が `::<...>` なら閉じ `>` の次を返す。
fn skip_generics(rest: &str) -> &str {
    if !rest.starts_with("::<") {
        return rest;
    }
    let mut depth = 0i32;
    for (i, c) in rest.char_indices() {
        match c {
            '<' => depth += 1,
            '>' => {
                depth -= 1;
                if depth == 0 {
                    return &rest[i + 1..];
                }
            }
            _ => {}
        }
    }
    rest
}

/// 参照が関数ポインタ表への cast (`as K` 等) か。
fn is_item_ref(line: &str, col_end: usize) -> bool {
    let rest = skip_generics(line[col_end..].trim_start());
    rest.trim_start().starts_with("as ")
}

#[derive(Clone, Copy, Debug)]
struct RefSite {
    file: usize,
    line: usize,
    enclosing: Option<usize>,
    item_ref: bool,
}

/// `name` の参照箇所 (定義行とコメント行を除く) を全ソースから集める。
fn refs_of(sources: &[Source], name: &str, def_file: usize, def_line: usize) -> Vec<RefSite> {
    let mut out = Vec::new();
    for (fi, src) in sources.iter().enumerate() {
        for (i, line) in src.lines.iter().enumerate() {
            if fi == def_file && i == def_line {
                continue;
            }
            // 同名関数が複数定義されている (hsum16 は 2 か所) ので、
            // すべての定義行を参照から除く。
            if fn_name(line) == Some(name) {
                continue;
            }
            if line.trim_start().starts_with("//") {
                continue;
            }
            for col in word_occurrences(line, name) {
                let item_ref = is_item_ref(line, col + name.len());
                out.push(RefSite {
                    file: fi,
                    line: i,
                    enclosing: enclosing_fn(src, i),
                    item_ref,
                });
            }
        }
    }
    out
}

/// ガード式が prefix に現れるか。CPU 機能を実際に見る式だけを許可する。
fn has_guard(prefix: &str) -> bool {
    const GUARDS: &[&str] = &["_supported(", "_zmm_ok(", "gemv_vnni_enabled("];
    GUARDS.iter().any(|g| prefix.contains(g))
}

/// 参照箇所の手前 (関数先頭〜参照行) のテキスト。
fn prefix_text(sources: &[Source], r: &RefSite) -> String {
    let src = &sources[r.file];
    let start = r.enclosing.unwrap_or(0);
    let mut s = String::new();
    for line in &src.lines[start..r.line] {
        s.push_str(line);
        s.push('\n');
    }
    let line = &src.lines[r.line];
    // 参照行はそのまま足す (行内の手前もガード判定に使ってよい)。
    s.push_str(line);
    s
}

/// カーネル `k` の全参照がガード済みか検証し、失敗メッセージを返す。
fn audit_kernel(sources: &[Source], kernels: &[Kernel], k: &Kernel) -> Vec<String> {
    let mut errs = Vec::new();
    let refs = refs_of(sources, &k.name, k.file, k.def_line);
    for r in refs {
        // 同じ機能集合 (以上) を持つ target_feature 関数の中からの参照は安全。
        if let Some(e) = r.enclosing {
            if let Some(ei) = find_def(kernels, r.file, e) {
                if kernels[ei].covers(k) {
                    continue;
                }
            }
        }
        if has_guard(&prefix_text(sources, &r)) {
            continue;
        }
        // 関数ポインタ表 (`*_pick`) への cast は、表を返す関数の全呼び出し元を
        // 再帰的に確認する。
        if r.item_ref {
            if let Some(e) = r.enclosing {
                let ename = fn_name(&sources[r.file].lines[e]).unwrap_or("");
                let callers = refs_of(sources, ename, r.file, e);
                if !callers.is_empty() {
                    let mut ok = true;
                    for c in &callers {
                        if has_guard(&prefix_text(sources, c)) {
                            continue;
                        }
                        if let Some(ce) = c.enclosing {
                            if let Some(ci) = find_def(kernels, c.file, ce) {
                                if kernels[ci].covers(k) {
                                    continue;
                                }
                            }
                        }
                        ok = false;
                        errs.push(format!(
                            "{}:{}: {} を返す {} の呼び出し元 {}:{} に実行時ガードが無い",
                            sources[r.file].path,
                            r.line + 1,
                            k.name,
                            ename,
                            sources[c.file].path,
                            c.line + 1
                        ));
                    }
                    if ok {
                        continue;
                    }
                    continue;
                }
            }
        }
        errs.push(format!(
            "{}:{}: {} の参照が実行時ガード無し (enclosing={:?})",
            sources[r.file].path,
            r.line + 1,
            k.name,
            r.enclosing.map(|e| e + 1)
        ));
    }
    errs
}

fn load_sources() -> Vec<Source> {
    let crates_dir = workspace_crates_dir();
    let mut files = Vec::new();
    // `crates/*/src/**/*.rs` だけを対象にする (テスト自身は除く)。
    if let Ok(rd) = std::fs::read_dir(&crates_dir) {
        for entry in rd.flatten() {
            let src = entry.path().join("src");
            if src.is_dir() {
                collect_rs(&src, &mut files);
            }
        }
    }
    let mut sources = Vec::new();
    for p in files {
        let Ok(text) = std::fs::read_to_string(&p) else {
            continue;
        };
        if !text.contains("#[target_feature(enable") {
            continue;
        }
        sources.push(Source {
            path: p.display().to_string(),
            lines: text.lines().map(|s| s.to_string()).collect(),
        });
    }
    sources
}

#[test]
fn every_avx512_vnni_kernel_has_runtime_feature_guard() {
    let sources = load_sources();
    assert!(
        !sources.is_empty(),
        "`#[target_feature(enable = ...)]` を持つソースが 1 本も見つからない"
    );
    let kernels = parse_kernels(&sources);
    assert!(
        !kernels.is_empty(),
        "target_feature 関数が 1 本も見つからない"
    );

    // 監査対象 (avx512* / vnni) を固定する。新しいカーネルを足したらここも更新する。
    let expected: BTreeSet<&str> = [
        "gemm_iq_z",
        "gemm_iq_zm",
        "gemv_iq4nl_m1_avx512",
        "gemm_q4k_vnni",
        "gemm_q5_1_vnni",
        "gemm_q5_1_vnni4",
        "q5_1_pair_q",
        "hsum16",
        "hsum16_avx512",
        "gemv_q4k_vnni",
        "gemv_q5_1_vnni",
        "gemv_q8_0_vnni",
    ]
    .into_iter()
    .collect();

    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut per_name: BTreeMap<String, usize> = BTreeMap::new();
    for k in &kernels {
        if k.needs_avx512_or_vnni() {
            seen.insert(k.name.clone());
            *per_name.entry(k.name.clone()).or_insert(0) += 1;
        }
    }
    let missing: Vec<&str> = expected
        .iter()
        .copied()
        .filter(|n| !seen.contains(*n))
        .collect();
    let extra: Vec<&str> = seen
        .iter()
        .map(String::as_str)
        .filter(|n| !expected.contains(n))
        .collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "監査対象の avx512/vnni カーネル集合が変わった。missing={missing:?} extra={extra:?}"
    );
    // `hsum16` は 2 つの VNNI カーネル内に同名で定義されている。
    assert_eq!(per_name.get("hsum16").copied(), Some(2), "hsum16 の定義数");

    // 全カーネル (avx512/vnni) の参照を監査する。
    let mut errors = Vec::new();
    let mut audited = 0usize;
    for k in &kernels {
        if !k.needs_avx512_or_vnni() {
            continue;
        }
        audited += 1;
        errors.extend(audit_kernel(&sources, &kernels, k));
    }
    assert_eq!(audited, 13, "avx512/vnni カーネルの定義数");
    assert!(
        errors.is_empty(),
        "実行時ガードの無い AVX-512 / VNNI 参照が {} 件:\n{}",
        errors.len(),
        errors.join("\n")
    );
}

#[test]
fn feature_gates_disabled_fall_back_safely() {
    use denno_engine::kquant::GgmlType;
    use denno_engine::model::moe_expert::{
        expert_gemm_any, expert_gemv, gemm_iq_z_enabled, gemm_iq_z_supported, gemv_vnni_enabled,
        row_bytes, vnni_supported,
    };

    // ゲートを明示的に落とす (このテストバイナリは独立プロセスなので OnceLock は
    // まだ未初期化。先にここで env を入れておく)。
    std::env::set_var("DENNO_GEMM_IQ_Z", "0");
    std::env::set_var("DENNO_VNNI", "0");
    std::env::set_var("DENNO_GEMV_VNNI", "0");

    assert!(!gemm_iq_z_enabled(), "DENNO_GEMM_IQ_Z=0 で有効のまま");
    assert!(
        !gemm_iq_z_supported(),
        "DENNO_GEMM_IQ_Z=0 で supported のまま"
    );
    assert!(!gemv_vnni_enabled(), "DENNO_GEMV_VNNI=0 で有効のまま");

    // vnni_supported() は env を見ない純粋な CPU 判定。
    let cpu_vnni = cfg!(target_arch = "x86_64")
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512dq")
        && is_x86_feature_detected!("avx512vnni");
    assert_eq!(
        vnni_supported(),
        cpu_vnni,
        "vnni_supported() が CPU 機能と一致しない"
    );

    // IQ4_NL の GEMM をゲート off で回す (ZMM 経路に落ちないこと = SIGILL しない)。
    let n_in = 2560usize;
    let n_out = 7usize;
    let m = 3usize;
    let rb = row_bytes(GgmlType::IQ4Nl, n_in).expect("row_bytes(IQ4_NL)");
    let blocks = vec![0u8; rb * n_out];
    let xs: Vec<f32> = (0..m * n_in).map(|i| 0.01 * ((i % 7) as f32)).collect();
    let mut outs = vec![f32::NAN; m * n_out];
    expert_gemm_any(GgmlType::IQ4Nl, &blocks, n_in, n_out, &xs, m, &mut outs)
        .expect("ゲート off の IQ4_NL GEMM が失敗");
    assert!(
        outs.iter().all(|v| v.is_finite()),
        "ゲート off の IQ4_NL GEMM に非有限値"
    );

    // Q4_K の GEMV を VNNI off で回す (VNNI 経路に落ちないこと)。
    let rb = row_bytes(GgmlType::Q4K, n_in).expect("row_bytes(Q4_K)");
    let blocks = vec![0u8; rb * n_out];
    let x: Vec<f32> = (0..n_in).map(|i| 0.01 * ((i % 5) as f32)).collect();
    let mut out = vec![f32::NAN; n_out];
    expert_gemv(GgmlType::Q4K, &blocks, n_in, n_out, &x, &mut out)
        .expect("ゲート off の Q4_K GEMV が失敗");
    assert!(
        out.iter().all(|v| v.is_finite()),
        "ゲート off の Q4_K GEMV に非有限値"
    );
}
