//! denno-engine: 最小限のLLM推論エンジン
//!
//! TensorFold構成の engine 相当。checkpoint(safetensors)読込、トークナイザ、
//! KVキャッシュ、サンプリング、デコードループを持つ。CPUのみ・自前カーネル。

pub mod auto_config;
pub mod engine;
pub mod gate_audit;
pub mod gguf;
pub mod gdn;
pub mod gpu_budget;
pub mod kquant;
pub mod kquant_tables;
pub mod kv_cache;
pub mod kv_slot_audit;
pub mod kv_snapshot;
pub mod load;
pub mod mem_audit;
pub mod model;
pub mod ple;
pub mod prefix_cache;
pub mod prof;
pub mod quant;
pub mod quant_matrix;
pub mod sampler;
pub mod spec_ngram;
pub mod tensor;
pub mod tok_gguf;
pub mod tokenizer;
pub mod toolmask;

/// P17: CUDA int8 オフロード (feature = "cuda" のみ。GPU 無し環境では完全に除外)。
#[cfg(feature = "cuda")]
pub mod cuda;

/// GPU の計器の読み出し口 (`cuda` feature の有無を問わず呼べる)。
pub mod gpu_report;

#[cfg(any(test, feature = "test-utils"))]
pub mod testutil;

/// task 1632: RoPE / 周波数表の f64 参照監査 (テスト時のみ)。
#[cfg(test)]
mod rope_audit;

pub use engine::{ChatMessage, ChatOutput, ChatSession, Engine, GenParams, PrefixHit, StopReason};
pub use engine::{TokenLogprob, TopLogprob};
pub use quant::{Linear, Quant8Linear, QuantMode};
pub use toolmask::ToolConstraint;

/// prof フックからテレメトリハブへの薄い委譲 (P13)。
/// prof.rs を denno-telemetry の直接依存から切り離すための関数。
pub fn telemetry_on() -> bool {
    denno_telemetry::enabled()
}

/// op の所要時間をテレメトリの OpSummary 累積に加算する。
pub fn telemetry_add_op(op: usize, ns: u64) {
    denno_telemetry::add_op(op, ns);
}

/// 層 forward の op 列記録 (P14: LayerRun フレーム用)。
pub fn telemetry_layer_begin(layer: u16) {
    denno_telemetry::layer_begin(layer);
}

pub fn telemetry_layer_flush() {
    denno_telemetry::layer_flush();
}
