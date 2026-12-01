use crate::*;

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
    let targets = build_ptx_targets_all_text();
    // 末尾固定テストを壊さないよう先頭に足していること。
    assert!(
        targets.starts_with("gdn_chain3 "),
        "gdn_chain3 が targets_all の先頭に無い: {targets}"
    );
}

// ---------------------------------------------------------------------------
// task 3510: decode GDN の連鎖カーネル (conv + scan + gated norm を 1 起動、
// 列 dv を nsplit ブロックへ割ってグリッドを nv*nsplit に増やす)
// ---------------------------------------------------------------------------
const GDN_CHAIN3_SRC: &str = include_str!("../../kernels/kernels_gdn_chain3.cu");
