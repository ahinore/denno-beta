// ---------------------------------------------------------------------------
// task 4996: prefill hc mix の up (Q8_0) + mixed + inject 部分和を 1 起動に畳む
// `DENNO_PF_MIX_ELEM_OPT` の配線。
//
// 動機 (lab t4996a の nsys、14k prefill): `dno_gemm_tc_i8_w3` (up) 87.7 ms と
// `dno_pf_mix_nongemm_fuse` (mixed + inject) 77.9 ms が 864 呼び出しで残り、
// up が書く gate [nt][hc][e] は mixed しか読まない (31.9 MB の書き + 読みが
// 毎回無駄)。エピローグまで畳むと gate が消える。
//
// 置き場: inject の部分和は down が使い終えた `PF_DEV.gate` を借りるので
// 常駐の増分は 0 MiB。
// ---------------------------------------------------------------------------

fn read(rel: &str) -> String {
    std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel))
        .unwrap_or_else(|e| panic!("{rel} が読めない: {e}"))
}

/// 1. ゲートの器と env 名 (既定 off)。
#[test]
fn task4996_mix_elem_opt_gate_is_wired() {
    let mix = read("src/cuda/mix.rs");
    for s in [
        "pub(crate) fn pf_mix_elem_from_value(",
        "pub(crate) fn pf_mix_elem_opt_on(",
        "pub(crate) fn pf_mix_elem_ok(",
        "std::env::var(\"DENNO_PF_MIX_ELEM_OPT\")",
        "pub(crate) static PF_MIX_ELEM_OPT_CALLS: AtomicU64 = AtomicU64::new(0);",
        "PF_MIX_ELEM_OPT_CALLS.fetch_add(1, Ordering::Relaxed);",
    ] {
        assert!(mix.contains(s), "mix.rs に {s} が無い");
    }
    // 既定はヘルパの中で決める (リテラル既定を持たない = 台帳の Default は `-`)。
    assert!(
        mix.contains("pub(crate) fn pf_mix_elem_from_value(v: Option<&str>) -> bool {"),
        "ELEM_OPT の解釈関数の形が違う"
    );
}

/// 2. カーネル: 融合 1 本と、up の形 (k = 320 / hc = 4 / Q8_0 340 B 行) の前提。
#[test]
fn task4996_upmixed_kernel_exists() {
    let cu = read("kernels/kernels_mix_nongemm.cu");
    for s in [
        "extern \"C\" __global__ void __launch_bounds__(MXU_THREADS, 2)\ndno_pf_mix_upmixed_q8(",
        "const float *__restrict__ lo,",
        "const unsigned char *__restrict__ w,",
        "const float *__restrict__ xn,",
        "const unsigned short *__restrict__ wi,",
        "float *__restrict__ mixed,",
        "float *__restrict__ part,",
        "int nt, int e, float inv_hc)",
        "dot = __dp4a((int)qw[j], (int)qx[j], dot);",
        "const float sig = __fdividef(1.0f, __fadd_rn(1.0f, __expf(-acc_s)));",
        "mixed[(size_t)t * (size_t)e + (size_t)d] = __fmul_rn(acc, inv_hc);",
        "part[((size_t)blockIdx.x * (size_t)nt + (size_t)t) * MXU_HC + (size_t)j] = ip[j];",
        "#define MXU_QSTRIDE (MXU_NIN + 4)",
        "__shared__ __align__(4) signed char sQ[MXU_HC * MXU_BN * MXU_QSTRIDE];",
    ] {
        assert!(cu.contains(s), "kernels_mix_nongemm.cu に {s} が無い");
    }
    // ホストの定数とカーネルの定数がずれていない (k / hc / 行長 / スレッド数)。
    let mix = read("src/cuda/mix.rs");
    for s in [
        "pub(crate) const PF_MIX_ELEM_THREADS: usize = 256;",
        "pub(crate) const PF_MIX_ELEM_TT: usize = 32;",
        "pub(crate) const PF_MIX_ELEM_HC: usize = 4;",
        "pub(crate) const PF_MIX_ELEM_K: usize = 320;",
        "pub(crate) const PF_MIX_ELEM_ROW: usize = PF_MIX_ELEM_K / 32 * 34;",
    ] {
        assert!(mix.contains(s), "mix.rs に {s} が無い");
    }
    assert!(
        cu.contains("#define MXU_THREADS 256")
            && cu.contains("#define MXU_TT 32")
            && cu.contains("#define MXU_HC 4")
            && cu.contains("#define MXU_NIN 320"),
        "カーネルの定数がホストと違う"
    );
}

/// 3. ホスト: 形の門番・置き場 (gate を借りる)・第 2 段 (red) の再利用。
#[test]
fn task4996_host_wiring() {
    let mix = read("src/cuda/mix.rs");
    for s in [
        "let elem = if pf_mix_elem_opt_on()",
        "&& pf_mix_elem_ok(e, hc, lr, nt, &pu_k)",
        "mix_nongemm_kernels().filter(|fns| !fns.upmixed.is_null())",
        "ctx.launch_async(fns.upmixed, grid, (threads, 1, 1), 0, &mut args)",
        "let (mut pmix3, mut ppart3) = (pm, gate.ptr());",
        "let (mut nc_c, mut total_c) = ((e / 8) as c_int, (nt * hc) as c_int);",
        "ctx.launch_async(fns.red, grid, (threads, 1, 1), 0, &mut args)",
        "b\"dno_pf_mix_upmixed_q8\\0\"",
    ] {
        assert!(mix.contains(s), "mix.rs に {s} が無い");
    }
    // PTX にエントリが入っている (lab で PTX=mix_nongemm を再生成したもの)。
    let ptx = read("kernels/kernels_mix_nongemm.ptx");
    assert!(
        ptx.contains("dno_pf_mix_upmixed_q8"),
        "PTX に dno_pf_mix_upmixed_q8 が無い (PTX=mix_nongemm で再生成が要る)"
    );
}

/// 4. 台帳 (`env_gates`)・監査 (`gate_audit`)・生成物 (`docs/ENV_GATES.md`)。
#[test]
fn task4996_is_in_the_ledgers() {
    let envs = read("src/env_gates.rs");
    assert!(
        envs.contains("\"DENNO_PF_MIX_ELEM_OPT\","),
        "env_gates.rs に ELEM_OPT が無い"
    );
    let gate = read("src/gate_audit.rs");
    assert!(
        gate.contains("env: \"DENNO_PF_MIX_ELEM_OPT\","),
        "gate_audit.rs に ELEM_OPT の監査が無い"
    );
    assert!(
        gate.contains("on: crate::cuda::pf_mix_elem_opt_on,"),
        "gate_audit.rs の監査がゲート関数を指していない"
    );
    assert!(
        gate.contains("entries: &[\"dno_pf_mix_upmixed_q8\"],"),
        "gate_audit.rs が upmixed のエントリを見ていない"
    );
    // 既定 off なので OPT_IN_PTX_GATES 側に載る (DEFAULT_ON_GATES ではない)。
    let on_at = gate
        .find("pub const DEFAULT_ON_GATES")
        .expect("DEFAULT_ON_GATES が無い");
    let opt_in_at = gate
        .find("pub const OPT_IN_PTX_GATES")
        .expect("OPT_IN_PTX_GATES が無い");
    let entry_at = gate
        .find("env: \"DENNO_PF_MIX_ELEM_OPT\",")
        .expect("ELEM_OPT の台帳行が無い");
    assert!(
        entry_at > opt_in_at && entry_at > on_at,
        "ELEM_OPT が OPT_IN_PTX_GATES に無い"
    );
    let docs = read("../../docs/ENV_GATES.md");
    assert!(
        docs.contains("| `DENNO_PF_MIX_ELEM_OPT` |"),
        "docs/ENV_GATES.md に ELEM_OPT が無い (gen-env-gates で再生成)"
    );
}
