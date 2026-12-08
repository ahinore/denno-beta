<!-- regenerate: cargo run -q -p denno-engine --bin gen-env-gates -->
# DENNO_* Gate Index

Complete index of every `DENNO_*` environment variable that the crates in
this workspace read at runtime. Generated from the source tree by
`cargo run -q -p denno-engine --bin gen-env-gates`; the page is derived data,
so never resolve a merge conflict here by hand: take either side, run that
command, and commit the result. `crates/denno-engine/tests/env_gate_doc_3699.rs`
fails when the committed page differs from the generator's output.

`crates/denno-engine/src/env_gates.rs` holds the same names as
`KNOWN_ENV_GATES` (re-exported as `denno_engine::gate_audit::KNOWN_ENV_GATES`),
so the code, this page, and `gate_audit` cannot drift apart. The curated
user-facing subset with defaults and semantics stays in `docs/ENV_VARS.md`.

The index covers statically visible reads: `env::var` / `env::var_os`, the
per-crate env helpers, and `const NAME = "DENNO_.."` values that are
referenced. Names passed to a helper only through a runtime variable are
out of scope.

The *Read in* column names the first file, in path order, that reads the gate.
The PTX requirement table in `gate_audit` names gates it audits but does not
read them, so it is used only for gates with no direct read site; `(const only)`
means the name is reached only through a referenced `const NAME = "DENNO_.."`.
When a gate is read from several files the column shows one of them.

The *Default* column is the value the gate takes when the variable is unset,
when that value is a literal at the read site (`on`, `off`, or a number), taken
from `denno_engine::gate_audit::KNOWN_ENV_DEFAULTS` (and verified against code
by `crates/denno-engine/tests/env_gate_defaults_3654.rs`). A `-` means the read
does not take a single literal default.

Counts are generated, not hand-trusted: `crates/denno-engine/tests/env_gate_counts_3689.rs`
also verifies that the `Total:` line equals the number of table rows, that each
`## PREFIX (N)` header equals the rows under it, that every row carries its
section's prefix, and that sections are ordered by descending row count (ties
alphabetically by prefix).

Total: 842 names.

## PF (305)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_PF_ATTN2_PTX` | `crates/denno-engine/src/cuda/ctx.rs` | - |
| `DENNO_PF_ATTN3_PTX` | `crates/denno-engine/src/cuda/ctx.rs` | - |
| `DENNO_PF_ATTN4_PTX` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_PF_ATTN5_PTX` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_PF_ATTN6_PTX` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_PF_ATTN7` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_PF_ATTN7_PTX` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_PF_ATTN9` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_PF_ATTN9_CHECK` | `crates/denno-engine/src/cuda/pf_chain.rs` | - |
| `DENNO_PF_ATTN9_DUMP` | `crates/denno-engine/src/cuda/pf_chain.rs` | - |
| `DENNO_PF_ATTN9_PTX` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_PF_ATTN_BQ80` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_PF_ATTN_DEVRES` | `crates/denno-engine/src/model/qwen4exp/prefill.rs` | - |
| `DENNO_PF_ATTN_FLAT` | `crates/denno-engine/src/model/qwen4exp/prefill.rs` | - |
| `DENNO_PF_ATTN_KVBF16` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_PF_ATTN_KVCOAL` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_PF_ATTN_NOSYNC` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_ATTN_TC` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_PF_ATTN_V3` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_PF_ATT_DBG` | `crates/denno-engine/src/model/qwen4exp/prof.rs` | off |
| `DENNO_PF_ATT_ILP` | `crates/denno-engine/src/model/qwen4exp_attn.rs` | on |
| `DENNO_PF_ATT_INPLACE` | `crates/denno-engine/src/model/qwen35.rs` | on |
| `DENNO_PF_ATT_PIPE` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_PF_ATT_ROPE_TAB` | `crates/denno-engine/src/model/qwen4exp_attn.rs` | on |
| `DENNO_PF_BA2` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_PF_BA2_PTX` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_PF_BA_FAST` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_PF_BA_LOG` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_PF_BA_PTX` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_PF_BG_WARM` | `crates/denno-engine/src/model/start_warm.rs` | - |
| `DENNO_PF_BG_WARM_MB` | `crates/denno-engine/src/model/start_warm.rs` | - |
| `DENNO_PF_BG_WARM_SECS` | `crates/denno-engine/src/model/start_warm.rs` | - |
| `DENNO_PF_BG_WARM_THREADS` | `crates/denno-engine/src/model/start_warm.rs` | - |
| `DENNO_PF_CHAIN_BIG` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_PF_CHUNK` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_CHUNK_BALANCE` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_CHUNK_BALANCE_LONG` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_COMBINE2` | `crates/denno-engine/src/cuda/pf_chain.rs` | - |
| `DENNO_PF_COMBINE2_PTX` | `crates/denno-engine/src/cuda/pf_chain.rs` | - |
| `DENNO_PF_D2D_FUSE` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_D2H_DIRECT` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_PF_DBG` | `crates/denno-engine/src/cuda/mod.rs` | off |
| `DENNO_PF_DEC_RESEED` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_DEC_RESEED_TOK` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_DEQUANT_CACHE_MB` | `crates/denno-engine/src/cuda/dec_argmax.rs` | - |
| `DENNO_PF_DEQUANT_CACHE_STATS` | `crates/denno-engine/src/model/exp_miss_up.rs` | - |
| `DENNO_PF_DMA_PROBE` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_EARLY_ROUTE` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_EARLY_ROUTE_KB` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_EARLY_ROUTE_MB` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_ELEM_PTX` | `crates/denno-engine/src/cuda/pf_chain.rs` | - |
| `DENNO_PF_EMBED_OVL` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_EMBED_PAR` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_ER_EARLY_EXIT` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_ER_KB_WIDE` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_ER_PAGE_HIT` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_ER_SMALL` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_EXPMOE_PREP_OPT` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_EXP_BG_DMA` | `crates/denno-engine/src/cuda/pf_preup.rs` | - |
| `DENNO_PF_EXP_BG_DMA_MB` | `crates/denno-engine/src/cuda/pf_preup.rs` | - |
| `DENNO_PF_EXP_BM256` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_EXP_COPYMT` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_EXP_COPYMT_THREADS` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_EXP_COPY_OPT2` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_EXP_GLUE_OPT` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_EXP_GU_OPT` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_EXP_HC_FUSE` | `crates/denno-engine/src/cuda/pf_chain.rs` | on |
| `DENNO_PF_EXP_IQ_MIN_ROWS` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_EXP_K` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_EXP_K_MIN_ROWS` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_EXP_OVERLAP2` | `crates/denno-engine/src/cuda/pf_preup.rs` | - |
| `DENNO_PF_EXP_OVERLAP2_MB` | `crates/denno-engine/src/cuda/pf_preup.rs` | - |
| `DENNO_PF_F32BLK_SMALL` | `crates/denno-engine/src/model/qwen4exp/prefill.rs` | - |
| `DENNO_PF_FADV_END` | `crates/denno-engine/src/model/expert_ram.rs` | - |
| `DENNO_PF_FFN_FUSED` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_PF_FULL_ATTN_OPT3` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_PF_FULL_ATTN_OPT3_CHECK` | `crates/denno-engine/src/cuda/pf_chain.rs` | - |
| `DENNO_PF_FULL_DEV` | `crates/denno-engine/src/model/qwen4exp/prefill.rs` | - |
| `DENNO_PF_FULL_DEVRES` | `crates/denno-engine/src/model/qwen4exp/prefill.rs` | - |
| `DENNO_PF_FULL_FUSED` | `crates/denno-engine/src/model/qwen4exp/prefill.rs` | - |
| `DENNO_PF_FULL_I8MMA` | `crates/denno-engine/src/cuda/gemm.rs` | on |
| `DENNO_PF_FULL_PREP_FUSE` | `crates/denno-engine/src/cuda/pf_chain.rs` | on |
| `DENNO_PF_GDN_C32` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_GDN_C64` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_GDN_C64_PAD` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_GDN_C64_PRE2` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_GDN_C64_PRE2_PTX` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_GDN_C64_PTX` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_GDN_C64_SMEM2` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_GDN_NORM2` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_GDN_NORM2_PTX` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_GDN_OPT3` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_GDN_OPT4` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_GDN_OPT5` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_GDN_PRE2_SPLIT` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_GDN_PRE2_SPLIT_PTX` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_GDN_SUB` | `crates/denno-engine/src/cuda/gdn.rs` | 1024 |
| `DENNO_PF_GDN_TC1` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_GDN_WB_ASYNC` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_GDN_WB_DIRECT` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_GDN_WB_LAST` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_GDN_WSTAT` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_GEMM_LOG` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_PF_HOSTPROF` | `crates/denno-engine/src/model/pf_host.rs` | - |
| `DENNO_PF_HOST_PREP_OPT` | `crates/denno-engine/src/model/exp_pf.rs` | on |
| `DENNO_PF_I8W3_OPT` | `crates/denno-engine/src/cuda/gemm.rs` | on |
| `DENNO_PF_I8W3_OPT2` | `crates/denno-engine/src/cuda/gemm.rs` | off |
| `DENNO_PF_INJ_F32_BF16` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_PF_IQ3_TC_FUSE` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_KV_ASYNC` | `crates/denno-engine/src/cuda/pf_chain.rs` | - |
| `DENNO_PF_KV_BULK` | `crates/denno-engine/src/model/qwen4exp_attn.rs` | - |
| `DENNO_PF_KV_DEFER` | `crates/denno-engine/src/cuda/pf_chain.rs` | - |
| `DENNO_PF_KV_HPAGE` | `crates/denno-engine/src/model/qwen4exp_attn.rs` | - |
| `DENNO_PF_KV_NORESIZE` | `crates/denno-engine/src/model/qwen4exp_attn.rs` | - |
| `DENNO_PF_KV_PUSH` | `crates/denno-engine/src/cuda/pf_chain.rs` | - |
| `DENNO_PF_KV_PUSH_PAR` | `crates/denno-engine/src/model/qwen4exp_attn.rs` | - |
| `DENNO_PF_KV_RESERVE` | `crates/denno-engine/src/model/qwen4exp_attn.rs` | - |
| `DENNO_PF_LAYER_PRE` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_LM_DBG` | `crates/denno-engine/src/model/qwen4exp/prefill.rs` | off |
| `DENNO_PF_LM_GL` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_LM_K_DEV` | `crates/denno-engine/src/model/qwen4exp/prefill.rs` | - |
| `DENNO_PF_LM_LAYER` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_LM_NEED_LEGACY` | `crates/denno-engine/src/model/qwen4exp/prefill.rs` | - |
| `DENNO_PF_LM_RELOAD` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_LM_RESERVE` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_LM_ROUTER_DEV` | `crates/denno-engine/src/model/qwen4exp/prefill.rs` | - |
| `DENNO_PF_LM_TILE` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_MEMADAPT` | `crates/denno-engine/src/model/pf_budget.rs` | - |
| `DENNO_PF_MEMADAPT_ANON_STRICT` | `crates/denno-engine/src/model/pf_budget.rs` | - |
| `DENNO_PF_MEMADAPT_HYST` | `crates/denno-engine/src/model/pf_budget.rs` | - |
| `DENNO_PF_MIRROR_DELTA` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_PF_MISS_CPU2` | `crates/denno-engine/src/model/pf_m1.rs` | - |
| `DENNO_PF_MISS_CPU2_R` | `crates/denno-engine/src/model/pf_m1.rs` | - |
| `DENNO_PF_MISS_LEDGER` | `crates/denno-engine/src/model/dec_ud_sync.rs` | - |
| `DENNO_PF_MISS_PROBE` | `crates/denno-engine/src/model/exp_miss_up.rs` | - |
| `DENNO_PF_MIXDEVIN` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_PF_MIXKEEP` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_PF_MIXKEEP_SSM` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_PF_MIX_D2H` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_PF_MIX_ELEM_OPT` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_PF_MIX_FAST` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_PF_MIX_FASTSIG` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_PF_MIX_FUSE` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_PF_MIX_FUSE_MAX` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_PF_MIX_FUSE_ROWS` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_PF_MIX_FUSE_TT` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_PF_MIX_GAMMA_CACHE` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_MIX_I8BUNDLE` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_PF_MIX_I8ZERO` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_PF_MIX_I8ZERO2` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_PF_MIX_I8ZERO_BUNDLE` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_PF_MIX_INJ` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_PF_MIX_INJ2` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_PF_MIX_KPROF` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_PF_MIX_NON_GEMM_FUSE` | `crates/denno-engine/src/cuda/mix.rs` | on |
| `DENNO_PF_MIX_NORMP` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_PF_MIX_Q8TC` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_PF_MIX_SMALL_BATCH` | `crates/denno-engine/src/model/qwen4exp/prefill.rs` | - |
| `DENNO_PF_MIX_SPLIT` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_PF_MIX_STAGE` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_PF_MIX_TC` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_PF_MIX_TCSK` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_PF_MIX_TCSK_NS` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_PF_NC` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_ONEPASS` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_OVERLAP` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_PF_PIN` | `crates/denno-engine/src/cuda/pf_chain.rs` | - |
| `DENNO_PF_PIN_FILE_ORDER` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_PIN_GROW` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_PIN_MIN_KB` | `crates/denno-engine/src/cuda/pf_chain.rs` | - |
| `DENNO_PF_PIN_STAGE` | `crates/denno-engine/src/cuda/pf_chain.rs` | - |
| `DENNO_PF_PLE_DEV` | `crates/denno-engine/src/cuda/pf_chain.rs` | - |
| `DENNO_PF_PLE_F32_GPU` | `crates/denno-engine/src/model/qwen4exp/prefill.rs` | - |
| `DENNO_PF_PLE_FAST` | `crates/denno-engine/src/model/qwen4exp/mix.rs` | - |
| `DENNO_PF_PLE_FLAT_REUSE` | `crates/denno-engine/src/model/qwen4exp/mix.rs` | - |
| `DENNO_PF_PLE_GPU` | `crates/denno-engine/src/model/qwen4exp/prefill.rs` | - |
| `DENNO_PF_PLE_KPROF` | `crates/denno-engine/src/model/qwen4exp/prof.rs` | off |
| `DENNO_PF_PLE_LJOIN` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_PLE_PAR` | `crates/denno-engine/src/ple.rs` | - |
| `DENNO_PF_PLE_PIN` | `crates/denno-engine/src/model/qwen4exp/mix.rs` | - |
| `DENNO_PF_PLE_PIPE` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_PLE_PRE` | `crates/denno-engine/src/ple.rs` | - |
| `DENNO_PF_PLE_PTX` | `crates/denno-engine/src/cuda/pf_chain.rs` | - |
| `DENNO_PF_PLE_RAM` | `crates/denno-engine/src/ple.rs` | - |
| `DENNO_PF_PLE_REUSE` | `crates/denno-engine/src/model/qwen4exp/mix.rs` | - |
| `DENNO_PF_PLE_THREADS` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_POOL` | `crates/denno-engine/src/model/pf_pool.rs` | - |
| `DENNO_PF_POOL_BIG` | `crates/denno-engine/src/model/pf_pool.rs` | - |
| `DENNO_PF_POOL_BIG_CHUNK` | `crates/denno-engine/src/model/pf_pool.rs` | - |
| `DENNO_PF_POOL_BIG_FREE` | `crates/denno-engine/src/model/pf_pool.rs` | - |
| `DENNO_PF_POOL_BIG_FREE_MB` | `crates/denno-engine/src/model/pf_pool.rs` | - |
| `DENNO_PF_POOL_BIG_MB` | `crates/denno-engine/src/model/pf_pool.rs` | - |
| `DENNO_PF_POOL_K_PLAN` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_POOL_MB` | `crates/denno-engine/src/model/pf_pool.rs` | - |
| `DENNO_PF_POOL_MIN_TOK` | `crates/denno-engine/src/model/pf_pool.rs` | - |
| `DENNO_PF_POOL_RESERVE_CPU_MB` | `crates/denno-engine/src/model/pf_pool.rs` | - |
| `DENNO_PF_POOL_RESERVE_MB` | `crates/denno-engine/src/model/pf_pool.rs` | - |
| `DENNO_PF_PREAD` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_PREAD_KB` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_PREAD_MERGE` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_PREAD_NC_FIRST` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_PREAD_ODIRECT` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_PREAD_ODIRECT_BOUNCE` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_PREAD_POOL_PER_UP` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_PREAD_THREADS` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_PROBE_MB` | `crates/denno-engine/src/cuda/pf_chain.rs` | 256 |
| `DENNO_PF_PTX` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_PF_Q8_I8MMA` | `crates/denno-engine/src/cuda/gemm.rs` | on |
| `DENNO_PF_Q8_I8MMA3` | `crates/denno-engine/src/cuda/gemm.rs` | on |
| `DENNO_PF_Q8_I8MMA4` | `crates/denno-engine/src/cuda/gemm.rs` | off |
| `DENNO_PF_Q8_I8MMA5` | `crates/denno-engine/src/cuda/gemm.rs` | off |
| `DENNO_PF_Q8_I8MMA5_MARGIN_MB` | `crates/denno-engine/src/cuda/gemm.rs` | 128 |
| `DENNO_PF_Q8_I8MMA_PTX` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_PF_QKV_PIN_DBG` | `crates/denno-engine/src/cuda/mod.rs` | off |
| `DENNO_PF_QKV_PIN_MAX` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_PF_QK_OVERLAP` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_PF_RANGE_LEDGER` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_RA_CACHE_MB` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_RA_GROUPS` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_RA_THREADS` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_REG_MB` | `crates/denno-engine/src/model/exp_pf.rs` | 16384 |
| `DENNO_PF_RESIDENT` | `crates/denno-engine/src/model/qwen4exp/prefill.rs` | - |
| `DENNO_PF_RESTORE_MT` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_RESTORE_NOSYNC` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_RESTORE_THREADS` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_RES_MT` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_RES_PIN` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_RES_XPROF` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_ROOFLINE` | `crates/denno-engine/src/model/qwen4exp/roofline.rs` | - |
| `DENNO_PF_ROPE_TAB` | `crates/denno-engine/src/model/qwen35.rs` | on |
| `DENNO_PF_ROUTER_DEV` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_PF_ROUTER_DEV_PTX` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_PF_ROUTER_FAST` | `crates/denno-engine/src/model/qwen4exp/prefill.rs` | - |
| `DENNO_PF_ROUTER_GPU` | `crates/denno-engine/src/model/qwen4exp/prefill.rs` | - |
| `DENNO_PF_ROUTER_PRE` | `crates/denno-engine/src/model/qwen4exp/prefill.rs` | - |
| `DENNO_PF_ROUTER_SM` | `crates/denno-engine/src/model/qwen4exp/prefill.rs` | - |
| `DENNO_PF_SCAN3` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_SCAN_FAST` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_SCAN_WY` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_SCAN_WY4` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_SCAN_WY4_PTX` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_SCAN_WY5` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_SCAN_WY5_PTX` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_SCAN_WY6` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_SCAN_WY6P` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_SCAN_WY6P_PTX` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_SCAN_WY6_PTX` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_SCAN_WY7` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_SCAN_WY7Q` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_SCAN_WY7Q_PTX` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_SCAN_WY7_PTX` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_SCAN_WY_PTX` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_PF_SHARED_DEV` | `crates/denno-engine/src/model/qwen4exp/prefill.rs` | - |
| `DENNO_PF_SHARED_I8_OPT` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_PF_SMALL_DEV` | `crates/denno-engine/src/model/qwen4exp/prefill.rs` | - |
| `DENNO_PF_SMALL_SPLITK` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_PF_SMALL_SPLITK2` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_PF_SN2_PTX` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_PF_SN3_PTX` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_PF_SN_PTX` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_PF_SPLIT_WIDE_KB` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_SSM_GEMM_GPU` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_PF_STAGE_NOSYNC` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_STAGE_WAIT` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_STAGE_WAIT_MS` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_STREAM` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_STREAM_CHUNK_KB` | `crates/denno-engine/src/model/exp_pf.rs` | 0 |
| `DENNO_PF_STREAM_FIRST_G` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_STREAM_GROUP` | `crates/denno-engine/src/model/exp_pf.rs` | 32 |
| `DENNO_PF_STREAM_LOOKAHEAD` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_STREAM_LOOKAHEAD_PREAD` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_STREAM_MB` | `crates/denno-engine/src/model/exp_pf.rs` | 512 |
| `DENNO_PF_STREAM_MIN_TOK` | `crates/denno-engine/src/model/exp_pf.rs` | 512 |
| `DENNO_PF_STREAM_NOSYNC` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_STREAM_PIN` | `crates/denno-engine/src/model/exp_pf.rs` | 1 |
| `DENNO_PF_STREAM_PREAD` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_STREAM_RETRY` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_STREAM_SPLIT` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_STREAM_SRC` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_STREAM_UT` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_STREAM_WC` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_TAB_ASYNC` | `crates/denno-engine/src/cuda/moe_pf.rs` | - |
| `DENNO_PF_TC2_PTX` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_PF_TC8Q2` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_TC8Q_V3` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_TC8_AQ` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_TC_EXP` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_TC_EXP_K` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_TC_GEMM` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_PF_TC_GEMM2` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_PF_TC_MIN_M` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_PF_TC_PTX` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_PF_TC_SHARED2` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_PF_TC_SHARED3` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_PF_TC_SHARED4` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_PF_TC_SMALLN` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_PF_TURN2_OPT2` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_PF_UP_DECOUPLE` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_UP_GPUWAIT` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_UP_RING` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_UP_SPLIT_KB` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_UP_WORKERS` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_PF_WORK_LEDGER` | `crates/denno-engine/src/model/pf_pool.rs` | - |
| `DENNO_PF_WORK_SLIM_UD` | `crates/denno-engine/src/model/pf_pool.rs` | - |
| `DENNO_PF_XFER_DBG` | `crates/denno-engine/src/model/q4ledger.rs` | off |

## DEC (78)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_DEC_DEFWAIT_CUT` | `crates/denno-engine/src/model/dec_defwait.rs` | off |
| `DENNO_DEC_DEV_PTX` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_DEC_EPI_PTX` | `crates/denno-engine/src/cuda/moe_dec.rs` | - |
| `DENNO_DEC_EXPGU` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_DEC_EXP_COMB_DEV` | `crates/denno-engine/src/model/exp_iq.rs` | - |
| `DENNO_DEC_EXP_D2H_STREAM` | `crates/denno-engine/src/model/exp_iq.rs` | - |
| `DENNO_DEC_EXP_DN2` | `crates/denno-engine/src/model/exp_iq.rs` | - |
| `DENNO_DEC_EXP_HIT2` | `crates/denno-engine/src/model/expert_vram.rs` | off |
| `DENNO_DEC_EXP_HOSTFAST` | `crates/denno-engine/src/model/exp_iq.rs` | - |
| `DENNO_DEC_EXP_IQ4NL_WAVE1` | `crates/denno-engine/src/model/exp_iq.rs` | - |
| `DENNO_DEC_EXP_IQ_LD2` | `crates/denno-engine/src/cuda/moe_dec.rs` | - |
| `DENNO_DEC_EXP_SUM4` | `crates/denno-engine/src/model/exp_iq.rs` | - |
| `DENNO_DEC_EXP_SUMDEV` | `crates/denno-engine/src/model/qwen4exp/mod.rs` | - |
| `DENNO_DEC_EXP_SUM_ZC` | `crates/denno-engine/src/model/exp_iq.rs` | - |
| `DENNO_DEC_FA_DEC7_PTX` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_DEC_FA_DN8` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_DEC_FA_LONG` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_DEC_FA_SHORT` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_DEC_FULL_ATTN_OPT` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_DEC_FULL_GRAPH` | `crates/denno-engine/src/cuda/dec_argmax.rs` | - |
| `DENNO_DEC_FUSE_MOE` | `crates/denno-engine/src/model/exp_iq.rs` | - |
| `DENNO_DEC_FUSE_MOE_PTX` | `crates/denno-engine/src/cuda/moe_pf.rs` | - |
| `DENNO_DEC_GDN_V3` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_DEC_GDN_V3_SPLIT` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_DEC_HEAD_FAST` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_DEC_HIT` | `crates/denno-engine/src/model/dec_hit.rs` | - |
| `DENNO_DEC_KV_BF16_CHUNK` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_DEC_KV_BF16_ONLY` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_DEC_KV_BF16_WAVES` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_DEC_LAYER_GRAPH` | `crates/denno-engine/src/cuda/dec_layer_graph.rs` | - |
| `DENNO_DEC_LRU_SAMPLE` | `crates/denno-engine/src/model/cache_policy.rs` | - |
| `DENNO_DEC_MISS_FAST` | `crates/denno-engine/src/model/exp_miss_up.rs` | - |
| `DENNO_DEC_MISS_PROBE` | `crates/denno-engine/src/model/exp_miss_up.rs` | - |
| `DENNO_DEC_MISS_READ` | `crates/denno-engine/src/model/exp_prefetch.rs` | - |
| `DENNO_DEC_MISS_SERIAL` | `crates/denno-engine/src/model/exp_iq.rs` | - |
| `DENNO_DEC_MISS_SPAWN` | `crates/denno-engine/src/model/exp_iq.rs` | - |
| `DENNO_DEC_MISS_STATS` | `crates/denno-engine/src/model/exp_miss_up.rs` | - |
| `DENNO_DEC_MISS_UP` | `crates/denno-engine/src/cuda/dec_argmax.rs` | - |
| `DENNO_DEC_MIX_DOWNW` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_DEC_MIX_DTHR` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_DEC_MIX_HCBLK` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_DEC_MIX_HOST_OPT` | `crates/denno-engine/src/cuda/mix.rs` | on |
| `DENNO_DEC_MIX_INJHOST` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_DEC_MIX_INJSEP` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_DEC_MIX_NORM_PAR` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_DEC_MIX_NOSYNC2` | `crates/denno-engine/src/cuda/mix.rs` | off |
| `DENNO_DEC_MIX_OPT3` | `crates/denno-engine/src/cuda/mix.rs` | off |
| `DENNO_DEC_MIX_UPMIX` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_DEC_MIX_UPW` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_DEC_MOE_DEVCHAIN` | `crates/denno-engine/src/cuda/router_devchain.rs` | off |
| `DENNO_DEC_NOSYNC_MIX` | `crates/denno-engine/src/cuda/mod.rs` | off |
| `DENNO_DEC_ONEVNT` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_DEC_OUT_COAL` | `crates/denno-engine/src/cuda/mix.rs` | off |
| `DENNO_DEC_OVERLAP` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_DEC_PIN_SMALL` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_DEC_PLE_PAR` | `crates/denno-engine/src/ple.rs` | - |
| `DENNO_DEC_PREF` | `crates/denno-engine/src/cuda/dec_argmax.rs` | - |
| `DENNO_DEC_PREF_CHUNKS` | `crates/denno-engine/src/model/exp_prefetch.rs` | - |
| `DENNO_DEC_PREF_MAX` | `crates/denno-engine/src/model/exp_markov.rs` | - |
| `DENNO_DEC_PREF_THREADS` | `crates/denno-engine/src/model/exp_prefetch.rs` | - |
| `DENNO_DEC_PREF_TOUCH` | `crates/denno-engine/src/model/exp_prefetch.rs` | - |
| `DENNO_DEC_PRO_ASYNC` | `crates/denno-engine/src/cuda/moe_dec.rs` | - |
| `DENNO_DEC_ROUTER_EARLY` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_DEC_ROUTER_Q8` | `crates/denno-engine/src/model/linear_gguf.rs` | - |
| `DENNO_DEC_ROUTER_TOPK_FAST` | `crates/denno-engine/src/model/qwen4exp/mod.rs` | - |
| `DENNO_DEC_SH2` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_DEC_SHARED_DEV` | `crates/denno-engine/src/model/qwen4exp/mod.rs` | - |
| `DENNO_DEC_SH_GU` | `crates/denno-engine/src/cuda/moe_dec.rs` | - |
| `DENNO_DEC_SH_PREBIND` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_DEC_SH_V5` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_DEC_SSM_GRAPH` | `crates/denno-engine/src/cuda/dec_graph.rs` | - |
| `DENNO_DEC_SYNC_AUDIT` | `crates/denno-engine/src/model/dec_sync_audit.rs` | off |
| `DENNO_DEC_SYNC_STREAM` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_DEC_UD_SYNC` | `crates/denno-engine/src/cuda/dec_argmax.rs` | - |
| `DENNO_DEC_UD_SYNC_LEDGER` | `crates/denno-engine/src/model/dec_ud_sync.rs` | - |
| `DENNO_DEC_UP_STREAM` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_DEC_UP_WORKER` | `crates/denno-engine/src/cuda/dec_argmax.rs` | - |
| `DENNO_DEC_UP_WORKER_MAX` | `crates/denno-engine/src/model/exp_markov.rs` | - |

## EXPERT (73)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_EXPERT_BATCH` | `crates/denno-engine/src/model/expert_batch.rs` | - |
| `DENNO_EXPERT_CACHE_CAP_MB` | `crates/denno-engine/src/model/expert_cache.rs` | - |
| `DENNO_EXPERT_CACHE_MB` | `crates/denno-engine/src/model/expert_cache.rs` | - |
| `DENNO_EXPERT_CACHE_POLICY` | `crates/denno-engine/src/model/cache_policy.rs` | - |
| `DENNO_EXPERT_CACHE_STATS` | `crates/denno-engine/src/model/expert_cache.rs` | - |
| `DENNO_EXPERT_DROP_CACHE_ON_START` | `crates/denno-engine/src/model/expert_ram.rs` | - |
| `DENNO_EXPERT_FILL_FREE` | `crates/denno-engine/src/mem_audit.rs` | - |
| `DENNO_EXPERT_FLAT_DECODE` | `crates/denno-engine/src/model/qwen4exp/moe.rs` | - |
| `DENNO_EXPERT_GATE_TINYLFU` | `crates/denno-engine/src/model/qwen4exp/moe.rs` | - |
| `DENNO_EXPERT_GPU` | `crates/denno-engine/src/model/qwen4exp/moe.rs` | - |
| `DENNO_EXPERT_GPU_CHECK` | `crates/denno-engine/src/model/expert_vram.rs` | - |
| `DENNO_EXPERT_GPU_MIN_HIT` | `crates/denno-engine/src/model/qwen4exp/moe.rs` | - |
| `DENNO_EXPERT_H2D_ASYNC` | `crates/denno-engine/src/model/h2d_ring.rs` | - |
| `DENNO_EXPERT_H2D_RING_SLOTS` | `crates/denno-engine/src/model/h2d_ring.rs` | - |
| `DENNO_EXPERT_HUGEPAGE` | `crates/denno-engine/src/model/qwen4exp/moe.rs` | - |
| `DENNO_EXPERT_IQ_GPU` | `crates/denno-engine/src/model/exp_iq.rs` | - |
| `DENNO_EXPERT_IQ_GPU_PF` | `crates/denno-engine/src/model/exp_pf.rs` | - |
| `DENNO_EXPERT_IQ_MIN_HITS` | `crates/denno-engine/src/model/exp_iq.rs` | - |
| `DENNO_EXPERT_IQ_PF_MIN_HITS` | `crates/denno-engine/src/model/exp_pf.rs` | 4 |
| `DENNO_EXPERT_IQ_PF_UPLOAD_MB` | `crates/denno-engine/src/model/exp_pf.rs` | 0 |
| `DENNO_EXPERT_IQ_PF_UPLOAD_ROWS` | `crates/denno-engine/src/model/exp_pf.rs` | 8 |
| `DENNO_EXPERT_IQ_PRELOAD_RESERVE_MB` | `crates/denno-engine/src/model/exp_stats.rs` | - |
| `DENNO_EXPERT_IQ_STATS_FILE` | `crates/denno-engine/src/model/exp_stats.rs` | - |
| `DENNO_EXPERT_IQ_UPLOAD` | `crates/denno-engine/src/model/exp_iq.rs` | - |
| `DENNO_EXPERT_IQ_UPLOAD_FULL` | `crates/denno-engine/src/model/exp_iq.rs` | - |
| `DENNO_EXPERT_LOOP` | `crates/denno-engine/src/model/qwen4exp/moe.rs` | - |
| `DENNO_EXPERT_MARKOV_MAX` | `crates/denno-engine/src/model/exp_markov.rs` | - |
| `DENNO_EXPERT_MARKOV_MAX_ENTRIES` | `crates/denno-engine/src/model/exp_markov.rs` | - |
| `DENNO_EXPERT_MARKOV_MIN_COUNT` | `crates/denno-engine/src/model/exp_markov.rs` | - |
| `DENNO_EXPERT_MARKOV_MIN_SHARE` | `crates/denno-engine/src/model/exp_markov.rs` | - |
| `DENNO_EXPERT_MARKOV_PREFETCH` | `crates/denno-engine/src/cuda/dec_argmax.rs` | - |
| `DENNO_EXPERT_MARKOV_TOPK` | `crates/denno-engine/src/model/exp_markov.rs` | - |
| `DENNO_EXPERT_MIN_W` | `crates/denno-engine/src/model/qwen4exp/moe.rs` | - |
| `DENNO_EXPERT_PAGE_HINT` | `crates/denno-engine/src/cuda/dec_argmax.rs` | - |
| `DENNO_EXPERT_PAGE_HINT_DEC_TOK` | `crates/denno-engine/src/model/exp_page_hint.rs` | - |
| `DENNO_EXPERT_PAGE_HINT_KEEP_TOK` | `crates/denno-engine/src/model/exp_page_hint.rs` | - |
| `DENNO_EXPERT_PAGE_HINT_MIN_TOK` | `crates/denno-engine/src/model/exp_page_hint.rs` | - |
| `DENNO_EXPERT_PAGE_HINT_WARM_MB` | `crates/denno-cli/src/serve_flash.rs` | - |
| `DENNO_EXPERT_PAGE_HINT_WILLNEED` | `crates/denno-engine/src/model/exp_page_hint.rs` | - |
| `DENNO_EXPERT_PF_CHECK_LAYERS` | `crates/denno-engine/src/model/exp_pf.rs` | 3 |
| `DENNO_EXPERT_PF_CHECK_ROWS` | `crates/denno-engine/src/model/exp_pf.rs` | 8 |
| `DENNO_EXPERT_PIN_H2D` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_EXPERT_POP_FALLBACK` | `crates/denno-engine/src/model/pop_init.rs` | - |
| `DENNO_EXPERT_POP_FILE` | `crates/denno-engine/src/model/pop_init.rs` | - |
| `DENNO_EXPERT_POP_INIT` | `crates/denno-cli/src/serve_metrics.rs` | - |
| `DENNO_EXPERT_POP_SAVE` | `crates/denno-engine/src/model/pop_init.rs` | - |
| `DENNO_EXPERT_PREFETCH` | `crates/denno-engine/src/model/qwen4exp/moe.rs` | - |
| `DENNO_EXPERT_RAM_ADAPT` | `crates/denno-engine/src/model/expert_ram.rs` | - |
| `DENNO_EXPERT_RAM_DBG` | `crates/denno-engine/src/model/expert_ram.rs` | - |
| `DENNO_EXPERT_RAM_DROP` | `crates/denno-engine/src/model/expert_ram.rs` | - |
| `DENNO_EXPERT_RAM_FILL` | `crates/denno-engine/src/model/exp_up_worker.rs` | - |
| `DENNO_EXPERT_RAM_MARGIN_MB` | `crates/denno-engine/src/model/expert_ram.rs` | - |
| `DENNO_EXPERT_RAM_MB` | `crates/denno-cli/src/serve_flash.rs` | - |
| `DENNO_EXPERT_RAM_PIN` | `crates/denno-engine/src/model/expert_ram.rs` | - |
| `DENNO_EXPERT_RAM_PROBE` | `crates/denno-engine/src/model/exp_miss_up.rs` | - |
| `DENNO_EXPERT_RAM_REBALANCE_SECS` | `crates/denno-engine/src/model/expert_ram.rs` | - |
| `DENNO_EXPERT_RAM_THREADS` | `crates/denno-engine/src/model/exp_prefetch.rs` | - |
| `DENNO_EXPERT_SCRATCH` | `crates/denno-engine/src/model/qwen4exp/moe.rs` | - |
| `DENNO_EXPERT_SLAB` | `crates/denno-engine/src/model/expert_slab.rs` | - |
| `DENNO_EXPERT_SLAB_DBG` | `crates/denno-engine/src/model/expert_slab.rs` | - |
| `DENNO_EXPERT_SLAB_MB` | `crates/denno-engine/src/model/expert_slab.rs` | - |
| `DENNO_EXPERT_SLAB_REUSE` | `crates/denno-engine/src/model/expert_slab.rs` | - |
| `DENNO_EXPERT_SLAB_REUSE_SLACK_PCT` | `crates/denno-engine/src/model/expert_slab.rs` | - |
| `DENNO_EXPERT_STATS_DIR` | `crates/denno-engine/src/model/exp_stats.rs` | - |
| `DENNO_EXPERT_TOPK` | `crates/denno-engine/src/model/qwen4exp/moe.rs` | - |
| `DENNO_EXPERT_VRAM_DYNAMIC` | `crates/denno-engine/src/model/expert_vram.rs` | - |
| `DENNO_EXPERT_VRAM_DYNAMIC_HYST_MB` | `crates/denno-engine/src/model/expert_vram.rs` | 64 |
| `DENNO_EXPERT_VRAM_DYNAMIC_HYST_TOKENS` | `crates/denno-engine/src/model/expert_vram.rs` | 1024 |
| `DENNO_EXPERT_VRAM_DYNAMIC_KV_PCT` | `crates/denno-engine/src/model/expert_vram.rs` | 100 |
| `DENNO_EXPERT_VRAM_DYNAMIC_MIN_MB` | `crates/denno-engine/src/model/expert_vram.rs` | 4096 |
| `DENNO_EXPERT_VRAM_MB` | `crates/denno-cli/src/serve_flash.rs` | - |
| `DENNO_EXPERT_WARM_FILE` | `crates/denno-engine/src/model/exp_stats.rs` | - |
| `DENNO_EXPERT_W_STATS` | `crates/denno-engine/src/model/qwen4exp/moe.rs` | - |

## MIX (41)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_MIX_BATCH_GPU` | `crates/denno-engine/src/model/qwen4exp/mix.rs` | - |
| `DENNO_MIX_BF16` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_CHAIN` | `crates/denno-engine/src/model/qwen4exp/mix.rs` | - |
| `DENNO_MIX_DEC_DEV` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_DEC_FOLD` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_DEC_UPW` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_DEV3_PTX` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_DEV_PTX` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_DN5_PTX` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_DN6_PTX` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_DN7C_PTX` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_DN7_PTX` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_DN8_PTX` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_DOWN_PTX` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_FAST` | `crates/denno-engine/src/model/qwen4exp/mix.rs` | - |
| `DENNO_MIX_FOLD_PTX` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_GPU` | `crates/denno-engine/src/auto_config.rs` | - |
| `DENNO_MIX_INJ2_PTX` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_INJ3_PTX` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_INJ_EARLY` | `crates/denno-engine/src/model/qwen4exp/mix.rs` | - |
| `DENNO_MIX_INJ_PTX` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_INJ_R4` | `crates/denno-engine/src/model/qwen4exp/mix.rs` | - |
| `DENNO_MIX_KPROF` | `crates/denno-engine/src/model/qwen4exp/prof.rs` | off |
| `DENNO_MIX_MCOL_PTX` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_NONGEMM_PTX` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_NORM_HOST` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_NOWAIT` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_PF_PTX` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_QCHAIN` | `crates/denno-engine/src/model/qwen4exp/mix.rs` | - |
| `DENNO_MIX_QK` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_QUANT_GPU` | `crates/denno-engine/src/model/qwen4exp/mix.rs` | - |
| `DENNO_MIX_SK_PTX` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_SPLIT_PTX` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_TCSK_PTX` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_UP4_PTX` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_UPMIX_PTX` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_UPQ8` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_UPQ8_PTX` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_UP_PTX` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_UP_REDUCE` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_MIX_ZC` | `crates/denno-engine/src/cuda/mix.rs` | - |

## GDN (31)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_GDN_BA_GPU` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_GDN_BA_ORDER_FIX` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_GDN_BA_PAR` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_GDN_CHAIN3_PTX` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_GDN_CORE_SCALAR` | `crates/denno-engine/src/gdn.rs` | - |
| `DENNO_GDN_DEC_GEMV` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_GDN_DEC_GEMV_LANES` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_GDN_DEC_GEMV_Q5K` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_GDN_DEC_KPROF` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_GDN_DEC_KPROF_N` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_GDN_DEC_V2_PTX` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_GDN_DEVSTATE` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_GDN_GPU_CHECK` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_GDN_GPU_SCAN` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_GDN_KPROF` | `crates/denno-engine/src/cuda/gdn.rs` | off |
| `DENNO_GDN_LANES` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_GDN_PF2_PTX` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_GDN_PF3_PTX` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_GDN_PF_CHAIN` | `crates/denno-engine/src/model/qwen4exp/prefill.rs` | - |
| `DENNO_GDN_PF_FAST` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_GDN_PF_KPROF` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_GDN_PF_PTX` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_GDN_PRE_SM` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_GDN_SCAN2` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_GDN_SCAN2_PTX` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_GDN_SCAN3` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_GDN_SCAN3_PTX` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_GDN_SUBMIT_DUMP` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_GDN_SUBMIT_SYNC` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_GDN_TAKE_ZERO` | `crates/denno-engine/src/model/qwen4exp_ssm.rs` | - |
| `DENNO_GDN_X_MIX` | `crates/denno-engine/src/cuda/mix.rs` | - |

## CUDA (25)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_CUDA` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_CUDA_DEC_MT_ATTN` | `crates/denno-cli/src/serve_flash.rs` | - |
| `DENNO_CUDA_DEC_MT_EXP` | `crates/denno-engine/src/gate_audit.rs` | - |
| `DENNO_CUDA_DEC_MT_MCOL` | `crates/denno-engine/src/cuda/dec_mt_mcol.rs` | - |
| `DENNO_CUDA_DEVICE` | `crates/denno-engine/src/cuda/ctx.rs` | 0 |
| `DENNO_CUDA_DEV_ARGMAX` | `crates/denno-engine/src/cuda/dec_argmax.rs` | - |
| `DENNO_CUDA_FAST_INIT` | `crates/denno-cli/src/serve_flash.rs` | - |
| `DENNO_CUDA_FUSED_QKV_POST` | `crates/denno-engine/src/cuda/qkv_post.rs` | - |
| `DENNO_CUDA_GDN_DEC_V2` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_CUDA_GDN_POOL` | `crates/denno-engine/src/cuda/gdn.rs` | - |
| `DENNO_CUDA_GEMM` | `crates/denno-engine/src/cuda/gemm.rs` | on |
| `DENNO_CUDA_GEMM_MIN_M` | `crates/denno-engine/src/cuda/gemm.rs` | 256 |
| `DENNO_CUDA_IQ3_LUT_OPT` | `crates/denno-engine/src/model/exp_iq.rs` | - |
| `DENNO_CUDA_KV_BF16` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_CUDA_KV_Q8` | `crates/denno-engine/src/cuda/kv_q8.rs` | - |
| `DENNO_CUDA_KV_Q8_KEEP_F32` | `crates/denno-engine/src/cuda/kv_q8.rs` | - |
| `DENNO_CUDA_KV_Q8_MB` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_CUDA_KV_Q8_PTX` | `crates/denno-engine/src/cuda/kv_q8.rs` | - |
| `DENNO_CUDA_L2_PERSIST` | `crates/denno-engine/src/cuda/l2.rs` | - |
| `DENNO_CUDA_L2_PERSIST_MB` | `crates/denno-engine/src/cuda/l2.rs` | - |
| `DENNO_CUDA_MAX_M` | `crates/denno-engine/src/cuda/mod.rs` | 16 |
| `DENNO_CUDA_MMA_I8` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_CUDA_MMA_I8_PTX` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_CUDA_PDL` | `crates/denno-engine/src/cuda/pdl.rs` | - |
| `DENNO_CUDA_PF_CHUNK_AUTO` | `crates/denno-engine/src/model/exp_pf.rs` | - |

## EXP (24)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_EXP_IQ_DN2_PTX` | `crates/denno-engine/src/cuda/moe_dec.rs` | - |
| `DENNO_EXP_IQ_LD2_PTX` | `crates/denno-engine/src/cuda/moe_dec.rs` | - |
| `DENNO_EXP_IQ_LUT_PTX` | `crates/denno-engine/src/cuda/moe_dec.rs` | - |
| `DENNO_EXP_IQ_PTX` | `crates/denno-engine/src/cuda/moe_dec.rs` | - |
| `DENNO_EXP_IQ_V2` | `crates/denno-engine/src/model/exp_iq.rs` | - |
| `DENNO_EXP_IQ_V2_PTX` | `crates/denno-engine/src/cuda/moe_dec.rs` | - |
| `DENNO_EXP_IQ_V3` | `crates/denno-engine/src/model/exp_iq.rs` | - |
| `DENNO_EXP_IQ_V3_PTX` | `crates/denno-engine/src/cuda/moe_dec.rs` | - |
| `DENNO_EXP_KPROF` | `crates/denno-engine/src/model/exp_kprof.rs` | off |
| `DENNO_EXP_KTC_PTX` | `crates/denno-engine/src/cuda/moe_pf.rs` | - |
| `DENNO_EXP_K_PF_PTX` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_EXP_MISS_FLAT` | `crates/denno-engine/src/model/qwen4exp/moe.rs` | - |
| `DENNO_EXP_MISS_ROWS` | `crates/denno-engine/src/model/qwen4exp/moe.rs` | - |
| `DENNO_EXP_MT_PTX` | `crates/denno-engine/src/cuda/exp_mt.rs` | - |
| `DENNO_EXP_PF_DBG` | `crates/denno-engine/src/model/qwen4exp/prefill.rs` | off |
| `DENNO_EXP_PF_PTX` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_EXP_SCRATCH` | `crates/denno-engine/src/model/qwen4exp/moe.rs` | - |
| `DENNO_EXP_TC8Q2_PTX` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_EXP_TC8Q3_PTX` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_EXP_TC8Q_PTX` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_EXP_TC8_PTX` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_EXP_TC_PTX` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_EXP_UP_FILL` | `crates/denno-engine/src/model/exp_up_worker.rs` | - |
| `DENNO_EXP_UP_FILL_MULT` | `crates/denno-engine/src/model/exp_up_worker.rs` | - |

## ATTN (16)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_ATTN_FLASHDEC` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_ATTN_FLASHDEC2` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_ATTN_FLASHDEC2_PTX` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_ATTN_FLASHDEC4_PTX` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_ATTN_FLASHDEC5_PTX` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_ATTN_FLASHDEC_CBG` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_ATTN_FLASHDEC_CHUNK` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_ATTN_FLASHDEC_ILP` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_ATTN_FLASHDEC_KHX` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_ATTN_FLASHDEC_MIN_CTX` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_ATTN_FLASHDEC_PTX` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_ATTN_FLASHDEC_TILE` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_ATTN_GQA_CHUNK` | `crates/denno-engine/src/model/qwen4exp_attn.rs` | 0 |
| `DENNO_ATTN_GQA_FAST` | `crates/denno-engine/src/model/qwen4exp_attn.rs` | on |
| `DENNO_ATTN_KPROF` | `crates/denno-engine/src/model/qwen4exp/prof.rs` | off |
| `DENNO_ATTN_MIRROR_FORGET` | `crates/denno-engine/src/cuda/attn.rs` | - |

## FLASH (16)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_FLASH_AUX_CTX` | `crates/denno-cli/src/serve_flash.rs` | - |
| `DENNO_FLASH_AUX_RATIO` | `crates/denno-cli/src/serve_flash.rs` | - |
| `DENNO_FLASH_AUX_TOK` | `crates/denno-cli/src/serve_flash.rs` | - |
| `DENNO_FLASH_DIR` | `crates/denno-cli/src/config.rs` | - |
| `DENNO_FLASH_HOST` | `crates/denno-cli/src/config.rs` | - |
| `DENNO_FLASH_MAX_BATCH` | `crates/denno-cli/src/serve_flash.rs` | - |
| `DENNO_FLASH_MAX_BODY` | `crates/denno-cli/src/serve_flash_http.rs` | - |
| `DENNO_FLASH_MAX_CTX` | `crates/denno-cli/src/config.rs` | - |
| `DENNO_FLASH_MAX_HEADERS` | `crates/denno-cli/src/serve_flash_http.rs` | 100 |
| `DENNO_FLASH_MAX_LINE` | `crates/denno-cli/src/serve_flash_http.rs` | - |
| `DENNO_FLASH_MAX_TOKENS` | `crates/denno-cli/src/config.rs` | - |
| `DENNO_FLASH_MODEL_REUSE` | `crates/denno-cli/src/serve_flash.rs` | - |
| `DENNO_FLASH_NAME` | `crates/denno-cli/src/config.rs` | - |
| `DENNO_FLASH_PORT` | `crates/denno-cli/src/config.rs` | - |
| `DENNO_FLASH_PREFIX_SPLICE` | `crates/denno-cli/src/serve_flash.rs` | - |
| `DENNO_FLASH_STRICT_ENV` | `crates/denno-cli/src/main.rs` | - |

## Q4 (15)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_Q4_ATTN_MIRROR_MB` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_Q4_DEDUP` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_Q4_DETERMINISTIC` | `crates/denno-engine/src/model/moe_expert.rs` | - |
| `DENNO_Q4_GEMV_C` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_Q4_GPU_ATTN` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_Q4_GPU_ATTN_KERNEL` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_Q4_GPU_ATTN_MIN` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_Q4_GPU_ATTN_PF` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_Q4_GPU_ATTN_PF_MIN` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_Q4_GPU_ATTN_PF_MIN_KV` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_Q4_GPU_ATTN_SPLIT` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_Q4_M_TILE` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_Q4_PROFILE` | `crates/denno-engine/src/mem_audit.rs` | off |
| `DENNO_Q4_TLINE` | `crates/denno-engine/src/model/q4ledger.rs` | off |
| `DENNO_Q4_TLINE_K` | `crates/denno-engine/src/cuda/mod.rs` | - |

## GEMV (14)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_GEMV_ASYNC` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_GEMV_FP16` | `crates/denno-engine/src/cuda/moe_dec.rs` | - |
| `DENNO_GEMV_FP16_PTX` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_GEMV_SHAPE` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_GEMV_TRACE` | `crates/denno-engine/src/cuda/gemm.rs` | 0 |
| `DENNO_GEMV_V2` | `crates/denno-engine/src/cuda/moe_dec.rs` | - |
| `DENNO_GEMV_V3` | `crates/denno-engine/src/cuda/moe_dec.rs` | - |
| `DENNO_GEMV_V3_PTX` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_GEMV_V3_ROWS` | `crates/denno-engine/src/cuda/moe_dec.rs` | - |
| `DENNO_GEMV_V4_PTX` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_GEMV_V5_LANES` | `crates/denno-engine/src/cuda/moe_dec.rs` | - |
| `DENNO_GEMV_V5_PTX` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_GEMV_V5_Q5K_PTX` | `crates/denno-engine/src/cuda/moe_dec.rs` | - |
| `DENNO_GEMV_VNNI` | `crates/denno-engine/src/model/moe_expert.rs` | - |

## MOE (14)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_MOE_BATCH_PTX` | `crates/denno-engine/src/cuda/moe_pf.rs` | - |
| `DENNO_MOE_FLAT` | `crates/denno-engine/src/model/qwen4exp/moe.rs` | - |
| `DENNO_MOE_FLAT_IDX` | `crates/denno-engine/src/model/qwen4exp/moe.rs` | - |
| `DENNO_MOE_FLAT_PHASE` | `crates/denno-engine/src/model/qwen4exp/moe.rs` | off |
| `DENNO_MOE_GROUPED_CHECK` | `crates/denno-engine/src/model/moe_grouped_gpu.rs` | - |
| `DENNO_MOE_GROUPED_GPU` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_MOE_GROUPED_MAX_PACK_MB` | `crates/denno-engine/src/model/moe_grouped_gpu.rs` | 2560 |
| `DENNO_MOE_GROUPED_PTX` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_MOE_GROUPED_VERIFY` | `crates/denno-engine/src/model/moe_grouped_gpu.rs` | - |
| `DENNO_MOE_M_DEBUG` | `crates/denno-engine/src/model/qwen4exp/prefill.rs` | off |
| `DENNO_MOE_PAR` | `crates/denno-engine/src/model/qwen4exp/moe.rs` | - |
| `DENNO_MOE_SCRATCH_KEEP_MB` | `crates/denno-engine/src/model/qwen4exp/moe.rs` | - |
| `DENNO_MOE_TOKSPLIT` | `crates/denno-engine/src/model/qwen4exp/moe.rs` | - |
| `DENNO_MOE_TOKSPLIT_MIN` | `crates/denno-engine/src/model/qwen4exp/moe.rs` | - |

## SEG (11)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_SEG_DN8` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_SEG_GU16` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_SEG_GU8` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_SEG_GU_FUSE` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_SEG_H2D_PIN` | `crates/denno-engine/src/model/seg_prof.rs` | - |
| `DENNO_SEG_K` | `crates/denno-engine/src/cuda/moe_dec.rs` | - |
| `DENNO_SEG_K_PTX` | `crates/denno-engine/src/cuda/moe_dec.rs` | - |
| `DENNO_SEG_LAYER` | `crates/denno-engine/src/model/expert_batch.rs` | - |
| `DENNO_SEG_PROF` | `crates/denno-engine/src/cuda/dec_argmax.rs` | - |
| `DENNO_SEG_SUM_ASYNC` | `crates/denno-engine/src/model/seg_prof.rs` | - |
| `DENNO_SEG_SUM_PIN` | `crates/denno-engine/src/model/seg_prof.rs` | - |

## BF16 (7)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_BF16_ACC` | `crates/denno-engine/src/model/moe_expert.rs` | - |
| `DENNO_BF16_CHUNK` | `crates/denno-engine/src/model/moe_expert.rs` | - |
| `DENNO_BF16_EXACT` | `crates/denno-engine/src/model/moe_expert.rs` | - |
| `DENNO_BF16_FAST` | `crates/denno-engine/src/model/moe_expert.rs` | - |
| `DENNO_BF16_GROUP` | `crates/denno-engine/src/model/moe_expert.rs` | - |
| `DENNO_BF16_PF` | `crates/denno-engine/src/model/moe_expert.rs` | - |
| `DENNO_BF16_SMALLN_PAR` | `crates/denno-engine/src/model/linear_gguf.rs` | - |

## FULL (7)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_FULL_DEC_ATTN_MIN` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_FULL_DEC_DBG` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_FULL_DEC_DEV` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_FULL_DEC_FAST` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_FULL_DEC_GEMV` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_FULL_DEC_MIRROR_FILL` | `crates/denno-engine/src/cuda/attn.rs` | - |
| `DENNO_FULL_DEC_MIRROR_FILL_MAX` | `crates/denno-engine/src/cuda/attn.rs` | - |

## KV (7)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_KV_BF16_PTX` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_KV_BUDGET_MB` | `crates/denno-engine/src/engine.rs` | - |
| `DENNO_KV_RADIX` | `crates/denno-cli/src/serve_flash.rs` | on |
| `DENNO_KV_SLOTS` | `crates/denno-cli/src/config.rs` | - |
| `DENNO_KV_SLOT_TOK` | `crates/denno-cli/src/serve_flash.rs` | - |
| `DENNO_KV_SNAPSHOT_DIR` | `crates/denno-engine/src/kv_snapshot.rs` | - |
| `DENNO_KV_SNAPSHOT_MB` | `crates/denno-engine/src/kv_snapshot.rs` | - |

## START (7)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_START_DROP_CACHE` | `crates/denno-engine/src/model/start_warm.rs` | - |
| `DENNO_START_PREFETCH` | `crates/denno-cli/src/serve_metrics.rs` | - |
| `DENNO_START_PREFETCH_EXTRA_MB` | `crates/denno-engine/src/model/start_warm.rs` | - |
| `DENNO_START_PREFETCH_SECS` | `crates/denno-engine/src/model/start_warm.rs` | - |
| `DENNO_START_PREFETCH_THREADS` | `crates/denno-engine/src/model/start_warm.rs` | - |
| `DENNO_START_WARM_EXPERTS` | `crates/denno-cli/src/serve_flash.rs` | - |
| `DENNO_START_WARM_MB` | `crates/denno-cli/src/serve_flash.rs` | - |

## STEER (7)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_STEER_APPLY` | `crates/denno-engine/src/model/steer.rs` | - |
| `DENNO_STEER_DIR` | `crates/denno-engine/src/model/steer.rs` | - |
| `DENNO_STEER_MODEL` | `crates/denno-cli/src/serve_flash.rs` | - |
| `DENNO_STEER_ORTHO` | `crates/denno-engine/src/model/steer.rs` | - |
| `DENNO_STEER_PTX` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_STEER_RECIPE` | `crates/denno-cli/src/config.rs` | - |
| `DENNO_STEER_RECORD` | `crates/denno-engine/src/model/steer.rs` | - |

## TELEMETRY (7)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_TELEMETRY` | `crates/denno-cli/src/serve_flash.rs` | - |
| `DENNO_TELEMETRY_ACT` | `crates/denno-telemetry/src/lib.rs` | - |
| `DENNO_TELEMETRY_ACT_DBG` | `crates/denno-telemetry/src/lib.rs` | - |
| `DENNO_TELEMETRY_ACT_TOPK` | `crates/denno-telemetry/src/lib.rs` | - |
| `DENNO_TELEMETRY_ARCH` | `crates/denno-telemetry/src/lib.rs` | - |
| `DENNO_TELEMETRY_ARCH_DBG` | `crates/denno-telemetry/src/lib.rs` | - |
| `DENNO_TELEMETRY_TOPK` | `crates/denno-telemetry/src/lib.rs` | - |

## GGUF (6)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_GGUF_CHUNKED_QUANT` | `crates/denno-engine/src/quant.rs` | - |
| `DENNO_GGUF_FILE` | `crates/denno-engine/src/model/qwen35.rs` | - |
| `DENNO_GGUF_GEMV_V5` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_GGUF_MADV_HINT` | `crates/denno-engine/src/gguf.rs` | - |
| `DENNO_GGUF_PASSTHROUGH` | `crates/denno-engine/src/quant.rs` | - |
| `DENNO_GGUF_VALIDATE_LAYOUT` | `crates/denno-engine/src/gguf.rs` | - |

## GPU (6)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_GPU_ATTN` | `crates/denno-engine/src/cuda/mod.rs` | off |
| `DENNO_GPU_GEMM` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_GPU_KV_MB` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_GPU_Q4_CHAIN` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_GPU_WEIGHT_MB` | `crates/denno-engine/src/auto_config.rs` | - |
| `DENNO_GPU_W_DBG` | `crates/denno-engine/src/cuda/mod.rs` | off |

## GEMM (5)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_GEMM_IQ_KPROF` | `crates/denno-engine/src/model/gemm_iq_kprof.rs` | off |
| `DENNO_GEMM_IQ_V2` | `crates/denno-engine/src/model/moe_expert.rs` | - |
| `DENNO_GEMM_IQ_Z` | `crates/denno-engine/src/model/moe_expert.rs` | - |
| `DENNO_GEMM_IQ_Z_R` | `crates/denno-engine/src/model/moe_expert.rs` | - |
| `DENNO_GEMM_IQ_Z_TG` | `crates/denno-engine/src/model/moe_expert.rs` | - |

## MAX (5)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_MAX_BODY_MB` | `(const only)` | - |
| `DENNO_MAX_PROMPT_TOKENS` | `crates/denno-engine/src/engine.rs` | - |
| `DENNO_MAX_QUEUE_DEPTH` | `(const only)` | - |
| `DENNO_MAX_REQUEST_ITEMS` | `(const only)` | - |
| `DENNO_MAX_SYSTEM` | `crates/denno-cli/src/serve_flash.rs` | - |

## PREFILL (5)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_PREFILL_BATCH` | `crates/denno-cli/src/serve_flash.rs` | on |
| `DENNO_PREFILL_BATCH_CHUNK` | `crates/denno-cli/src/serve_flash.rs` | - |
| `DENNO_PREFILL_MIX_SEQ` | `crates/denno-engine/src/model/qwen4exp/prefill.rs` | - |
| `DENNO_PREFILL_MIX_SEQ_MAX` | `crates/denno-engine/src/model/qwen4exp/prefill.rs` | - |
| `DENNO_PREFILL_WORK_MB` | `crates/denno-engine/src/model/expert_vram.rs` | 0 |

## ROUTER (5)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_ROUTER_FUSED` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_ROUTER_GPU` | `crates/denno-engine/src/auto_config.rs` | - |
| `DENNO_ROUTER_GPU_REDUCE` | `crates/denno-engine/src/cuda/gemm.rs` | - |
| `DENNO_ROUTER_IN_MIX` | `crates/denno-engine/src/cuda/mix.rs` | - |
| `DENNO_ROUTER_SANITIZE` | `crates/denno-engine/src/model/qwen4exp/moe.rs` | - |

## CHAT (4)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_CHAT_ALLOW_PARENT_PATHS` | `crates/denno-cli/src/chat.rs` | - |
| `DENNO_CHAT_MAX_LINE_BYTES` | `crates/denno-cli/src/chat.rs` | - |
| `DENNO_CHAT_TPL_FUEL` | `crates/denno-engine/src/tokenizer.rs` | - |
| `DENNO_CHAT_TPL_STRICT` | `crates/denno-engine/src/tokenizer.rs` | - |

## DEBUG (4)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_DEBUG_GDN_DUMP` | `crates/denno-engine/src/gdn.rs` | - |
| `DENNO_DEBUG_GDN_DUMP_LAYER` | `crates/denno-engine/src/gdn.rs` | - |
| `DENNO_DEBUG_LAYER_CHKSUM` | `crates/denno-engine/src/model/qwen35.rs` | off |
| `DENNO_DEBUG_LAYER_CHKSUM_FILE` | `crates/denno-engine/src/model/qwen35.rs` | - |

## DECODE (4)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_DECODE_CHAIN2` | `crates/denno-engine/src/model/qwen4exp/mod.rs` | - |
| `DENNO_DECODE_CHAIN2_EXP` | `crates/denno-engine/src/model/qwen4exp/mod.rs` | - |
| `DENNO_DECODE_CHAIN2_MIX` | `crates/denno-engine/src/model/qwen4exp/mod.rs` | - |
| `DENNO_DECODE_DBG` | `crates/denno-engine/src/cuda/mod.rs` | off |

## MODEL (4)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_MODEL_ALIASES` | `crates/denno-server/src/openai.rs` | - |
| `DENNO_MODEL_CHOICES` | `crates/denno-cli/src/serve_flash.rs` | - |
| `DENNO_MODEL_CREATED` | `crates/denno-server/src/openai.rs` | - |
| `DENNO_MODEL_SELECT` | `crates/denno-cli/src/serve_flash.rs` | - |

## MTP (4)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_MTP_KV_MAX_POS` | `crates/denno-engine/src/model/mtp.rs` | - |
| `DENNO_MTP_KV_MB` | `crates/denno-engine/src/model/mtp.rs` | - |
| `DENNO_MTP_PATH` | `crates/denno-cli/src/config.rs` | - |
| `DENNO_MTP_STATS` | `crates/denno-engine/src/model/qwen4exp/mt_exp.rs` | off |

## SPEC (4)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_SPEC` | `crates/denno-cli/src/serve_flash.rs` | - |
| `DENNO_SPEC_K` | `crates/denno-cli/src/serve_flash.rs` | 4 |
| `DENNO_SPEC_MIN_P` | `crates/denno-cli/src/serve_flash.rs` | - |
| `DENNO_SPEC_STATS` | `crates/denno-cli/src/serve_flash.rs` | - |

## MEM (3)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_MEM_BT` | `crates/denno-engine/src/cuda/mod.rs` | off |
| `DENNO_MEM_DBG` | `crates/denno-engine/src/cuda/mod.rs` | off |
| `DENNO_MEM_INVARIANT` | `crates/denno-engine/src/mem_audit.rs` | - |

## SCRATCH (3)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_SCRATCH_ARENA` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_SCRATCH_ARENA_DBG` | `crates/denno-engine/src/cuda/mod.rs` | off |
| `DENNO_SCRATCH_FREE` | `crates/denno-engine/src/cuda/mod.rs` | - |

## SH (3)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_SH_BEGIN_CACHE` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_SH_GU2_PTX` | `crates/denno-engine/src/cuda/moe_dec.rs` | - |
| `DENNO_SH_GU_PTX` | `crates/denno-engine/src/cuda/moe_dec.rs` | - |

## VRAM (3)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_VRAM_BUDGET_CARD` | `crates/denno-engine/src/mem_audit.rs` | - |
| `DENNO_VRAM_RESERVE_MB` | `crates/denno-engine/src/mem_audit.rs` | - |
| `DENNO_VRAM_TOTAL_MB` | `crates/denno-cli/src/serve_flash.rs` | - |

## ALLOC (2)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_ALLOC_FORCE_CHUNK` | `crates/denno-engine/src/cuda/mod.rs` | - |
| `DENNO_ALLOC_KEEP_EXPERTS` | `crates/denno-engine/src/cuda/mod.rs` | - |

## DEV (2)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_DEV_ARGMAX_PTX` | `crates/denno-engine/src/cuda/dec_argmax.rs` | - |
| `DENNO_DEV_PROFILE` | `crates/denno-engine/src/model/devprof.rs` | off |

## DRAIN (2)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_DRAIN_TIMEOUT_MS` | `crates/denno-cli/src/serve_flash.rs` | - |
| `DENNO_DRAIN_TIMEOUT_SECS` | `crates/denno-cli/src/serve_flash.rs` | - |

## F32 (2)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_F32_EXACT` | `crates/denno-engine/src/model/moe_expert.rs` | - |
| `DENNO_F32_GEMM_PIN_D2H` | `crates/denno-engine/src/cuda/gemm.rs` | - |

## HC (2)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_HC_MIX_FAST` | `crates/denno-engine/src/model/qwen4exp/mix.rs` | - |
| `DENNO_HC_NORM_QUAD` | `crates/denno-engine/src/model/hyper.rs` | - |

## HEAD (2)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_HEAD_PAR` | `crates/denno-engine/src/model/qwen4exp/mix.rs` | - |
| `DENNO_HEAD_PROF` | `crates/denno-engine/src/model/qwen4exp/prof.rs` | off |

## PLE (2)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_PLE_BATCH` | `crates/denno-engine/src/model/qwen4exp/prefill.rs` | - |
| `DENNO_PLE_PAR` | `crates/denno-engine/src/ple.rs` | 8 |

## PROFILE (2)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_PROFILE` | `crates/denno-engine/src/prof.rs` | off |
| `DENNO_PROFILE_SAMPLE` | `crates/denno-engine/src/prof.rs` | - |

## Q51 (2)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_Q51_BLK4` | `crates/denno-engine/src/model/moe_expert.rs` | - |
| `DENNO_Q51_SIMD` | `crates/denno-engine/src/model/moe_expert.rs` | - |

## QKV (2)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_QKV_POST_PTX` | `crates/denno-engine/src/cuda/qkv_post.rs` | - |
| `DENNO_QKV_POST_XCHECK` | `crates/denno-engine/src/cuda/qkv_post.rs` | 0 |

## RATE (2)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_RATE_LIMIT_BURST` | `crates/denno-server/src/ratelimit.rs` | - |
| `DENNO_RATE_LIMIT_RPM` | `crates/denno-server/src/ratelimit.rs` | - |

## SHARED (2)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_SHARED_OVERLAP` | `crates/denno-engine/src/model/qwen4exp/moe.rs` | - |
| `DENNO_SHARED_TAIL` | `crates/denno-engine/src/model/qwen4exp/moe.rs` | - |

## TELEM (2)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_TELEM_EXPERT_SKIP` | `crates/denno-engine/src/model/qwen4exp/moe.rs` | - |
| `DENNO_TELEM_LAZY` | `crates/denno-telemetry/src/lib.rs` | - |

## API (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_API_KEYS` | `crates/denno-server/src/lib.rs` | - |

## ARGMAX (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_ARGMAX_FAST` | `crates/denno-engine/src/sampler.rs` | - |

## AUTO (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_AUTO_CONFIG` | `crates/denno-cli/src/config.rs` | - |

## BATCH (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_BATCH_SLOTS` | `crates/denno-engine/src/engine.rs` | - |

## CHUNKED (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_CHUNKED_PREFILL_BUDGET` | `crates/denno-server/src/scheduler.rs` | - |

## CORS (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_CORS_ORIGIN` | `crates/denno-server/src/lib.rs` | - |

## CPU (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_CPU_GEMV_PAR` | `crates/denno-engine/src/model/linear_gguf.rs` | - |

## DISK (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_DISK_PROBE` | `crates/denno-engine/src/model/exp_pf.rs` | - |

## EMBED (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_EMBED_ONDEMAND` | `crates/denno-engine/src/quant.rs` | - |

## FAST (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_FAST_REDUCE` | `crates/denno-engine/src/cuda/mod.rs` | off |

## FC (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_FC_KPROF` | `crates/denno-engine/src/cuda/mod.rs` | off |

## FUSED (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_FUSED_GEMV` | `crates/denno-engine/src/model/linear_gguf.rs` | - |

## INTERVENE (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_INTERVENE` | `crates/denno-engine/src/model/intervene.rs` | - |

## IQ (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_IQ_KERNEL` | `crates/denno-engine/src/model/moe_expert.rs` | - |

## IQ2S (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_IQ2S_FAST` | `crates/denno-engine/src/model/moe_expert.rs` | - |

## IQ3S (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_IQ3S_FAST` | `crates/denno-engine/src/model/moe_expert.rs` | - |

## IQ3XXS (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_IQ3XXS_FAST` | `crates/denno-engine/src/model/moe_expert.rs` | - |

## IQ4NL (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_IQ4NL_M1` | `crates/denno-engine/src/model/moe_expert.rs` | - |

## IQ4XS (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_IQ4XS_FAST` | `crates/denno-engine/src/model/moe_expert.rs` | - |

## KERNEL (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_KERNEL_ATTR` | `crates/denno-engine/src/cuda/mod.rs` | - |

## LAUNCH (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_LAUNCH_DBG` | `crates/denno-engine/src/cuda/mod.rs` | - |

## METRICS (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_METRICS` | `crates/denno-cli/src/serve_metrics.rs` | on |

## MMAP (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_MMAP_WEIGHTS` | `crates/denno-engine/src/quant.rs` | - |

## MODELS (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_MODELS_OWNED_BY` | `crates/denno-cli/src/serve_flash.rs` | - |

## OPENAI (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_OPENAI_STRICT_CONTENT` | `crates/denno-server/src/openai.rs` | - |

## P271 (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_P271_SIGTERM_DIR` | `crates/denno-cli/src/serve_flash_synth.rs` | - |

## P38 (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_P38_SWEEP` | `crates/denno-engine/src/gguf.rs` | - |

## P42 (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_P42_SWEEP` | `crates/denno-engine/src/gguf.rs` | on |

## PF2 (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_PF2_PTX` | `crates/denno-engine/src/cuda/pf_chain.rs` | - |

## PF3 (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_PF3_PTX` | `crates/denno-engine/src/cuda/pf_chain.rs` | - |

## PRE (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_PRE_KPROF` | `crates/denno-engine/src/model/prekprof.rs` | off |

## PREFIX (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_PREFIX_CACHE_MAX_TOKENS` | `crates/denno-engine/src/engine.rs` | - |

## Q2 (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_Q2_0_FAST` | `crates/denno-engine/src/model/moe_expert.rs` | - |

## Q5K (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_Q5K_FAST` | `crates/denno-engine/src/model/moe_expert.rs` | - |

## Q6K (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_Q6K_FAST` | `crates/denno-engine/src/model/moe_expert.rs` | - |

## QSA (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_QSA` | `crates/denno-engine/src/model/qwen4exp_attn.rs` | off |

## REQUANT (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_REQUANT_Q8` | `crates/denno-engine/src/model/linear_gguf.rs` | off |

## REQUEST (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_REQUEST_TIMEOUT_SECS` | `(const only)` | - |

## SERVER (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_SERVER_METRICS` | `crates/denno-cli/src/serve_metrics.rs` | - |

## SLOT (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_SLOT_AUDIT` | `crates/denno-engine/src/kv_slot_audit.rs` | - |

## STRIP (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_STRIP_TOOLS` | `crates/denno-cli/src/serve_flash.rs` | - |

## TENSOR (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_TENSOR_TYPES` | `crates/denno-engine/src/model/qwen4exp/mod.rs` | off |

## VNNI (1)

| Variable | Read in | Default |
| --- | --- | --- |
| `DENNO_VNNI` | `crates/denno-engine/src/model/moe_expert.rs` | - |

