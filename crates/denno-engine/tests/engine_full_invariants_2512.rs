//! Task 2512: クロスモジュール統合の不変条件ゲート (GGUF → tokenizer → engine →
//! prefix_cache → kv_snapshot → sampler → toolmask)。
//!
//! すべて公開 API と合成データだけで回す CPU 専用・決定的なスイート。外部モデル /
//! ネットワーク / GPU / 環境変数には触らない。
//!
//! 見る不変条件:
//! 1. 合成 GGUF (メタデータ + F32 テンソル) が mmap 経由で読め、レイアウト検証と
//!    デ量子化が決定的であること。
//! 2. GGUF メタデータから組んだ `GgufTokenizer` と、同じメタデータから組んだ
//!    `DennoTokenizer` が同じ id 列を返すこと (2 経路の一致)。
//! 3. engine の prefix cache が full prefill / live 再利用 / エントリ復元のどの経路でも
//!    **ビット同一の生成列**を返し、スロット会計が 0 に戻ること。
//! 4. prefix cache のトークン上限がエントリ数と出力の両方を壊さないこと。
//! 5. prefill 直後の KV が `kv_snapshot` の保存 → 復元でビット一致し、復元後の
//!    forward が直接 prefill した forward と一致すること。quota でディスクが
//!    上限内に収まり、一時ファイルが残らないこと。
//! 6. sampler が greedy / seed 付きで決定的で、-inf マスクされた id を絶対に
//!    選ばないこと。NaN temperature が greedy に倒れること。
//! 7. toolmask の拘束デコードが scaffold をバイト単位で強制し、Done まで EOS を
//!    禁止し、完了後は自由生成に戻ること。スロット会計が漏れないこと。

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use denno_engine::engine::Engine;
use denno_engine::gguf::{GgufFile, GgufValue};
use denno_engine::kv_cache::KvCache;
use denno_engine::kv_snapshot::{load, save, snapshot_path_for, total_bytes, SnapshotError};
use denno_engine::model::Model;
use denno_engine::sampler::Sampler;
use denno_engine::tok_gguf::GgufTokenizer;
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::{ChatMessage, ChatOutput, GenParams, PrefixHit, StopReason, ToolConstraint};

// ---------------------------------------------------------------------------
// 合成 GGUF の組み立て
// ---------------------------------------------------------------------------

// gguf.h の enum gguf_type と同一の値
const GT_U32: u32 = 4;
const GT_I32: u32 = 5;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;
const TY_F32: u32 = 0;

// tokenizer.ggml.token_type (llama_token_type)
const TT_NORMAL: i32 = 1;
const TT_CONTROL: i32 = 3;

/// GGUF に埋め込む chat template。role を落として content だけを並べる
/// (プロンプトの先頭バイトがメッセージ内容そのものになり、接頭辞の共通長を
/// テスト側で厳密に決められる)。
const CHAT_TEMPLATE: &str =
    "{% for m in messages %}{{ m.content }}\n{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}";

/// トークナイザを組むための最小の byte-level 語彙 (GPT-2 / Qwen の写像)。
fn byte_level_char(b: u8) -> char {
    fn printable(x: u8) -> bool {
        (33..=126).contains(&x) || (161..=172).contains(&x) || (174..=255).contains(&x)
    }
    if printable(b) {
        return b as char;
    }
    let mut n = 0u32;
    for x in 0u8..=255 {
        if printable(x) {
            continue;
        }
        if x == b {
            return char::from_u32(256 + n).unwrap();
        }
        n += 1;
    }
    unreachable!()
}

fn byte_tokens() -> Vec<String> {
    (0u8..=255)
        .map(|b| byte_level_char(b).to_string())
        .collect()
}

fn str_val(s: &str) -> Vec<u8> {
    let mut v = (s.len() as u64).to_le_bytes().to_vec();
    v.extend_from_slice(s.as_bytes());
    v
}

fn arr_val(elem_ty: u32, elems: &[Vec<u8>]) -> Vec<u8> {
    let mut v = elem_ty.to_le_bytes().to_vec();
    v.extend_from_slice(&(elems.len() as u64).to_le_bytes());
    for e in elems {
        v.extend_from_slice(e);
    }
    v
}

fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) & !(a - 1)
}

struct TensorDef {
    name: String,
    dims: Vec<u64>,
    data: Vec<u8>,
}

struct SynthGguf {
    kvs: Vec<u8>,
    kv_count: u64,
    tensors: Vec<TensorDef>,
}

impl SynthGguf {
    fn new() -> Self {
        Self {
            kvs: Vec::new(),
            kv_count: 0,
            tensors: Vec::new(),
        }
    }

    fn raw(&mut self, key: &str, ty: u32, val: &[u8]) -> &mut Self {
        self.kvs
            .extend_from_slice(&(key.len() as u64).to_le_bytes());
        self.kvs.extend_from_slice(key.as_bytes());
        self.kvs.extend_from_slice(&ty.to_le_bytes());
        self.kvs.extend_from_slice(val);
        self.kv_count += 1;
        self
    }

    fn str(&mut self, key: &str, val: &str) -> &mut Self {
        self.raw(key, GT_STRING, &str_val(val))
    }

    fn u32(&mut self, key: &str, val: u32) -> &mut Self {
        self.raw(key, GT_U32, &val.to_le_bytes())
    }

    fn arr_str(&mut self, key: &str, vals: &[String]) -> &mut Self {
        let elems: Vec<Vec<u8>> = vals.iter().map(|s| str_val(s)).collect();
        self.raw(key, GT_ARRAY, &arr_val(GT_STRING, &elems))
    }

    fn arr_i32(&mut self, key: &str, vals: &[i32]) -> &mut Self {
        let elems: Vec<Vec<u8>> = vals.iter().map(|v| v.to_le_bytes().to_vec()).collect();
        self.raw(key, GT_ARRAY, &arr_val(GT_I32, &elems))
    }

    fn tensor(&mut self, name: &str, dims: &[u64], data: Vec<u8>) -> &mut Self {
        self.tensors.push(TensorDef {
            name: name.to_string(),
            dims: dims.to_vec(),
            data,
        });
        self
    }

    /// ヘッダ (magic/version/件数/KV/テンソル情報) + 32 B 整列のデータ部。
    fn build(&self) -> Vec<u8> {
        let mut info_len = 0usize;
        for t in &self.tensors {
            info_len += 8 + t.name.len() + 4 + 8 * t.dims.len() + 4 + 8;
        }
        let base = 4 + 4 + 8 + 8 + self.kvs.len();
        let header_len = base + info_len;
        let data_start = align_up(header_len as u64, 32) as usize;

        let mut offsets = Vec::with_capacity(self.tensors.len());
        let mut off = 0u64;
        for t in &self.tensors {
            offsets.push(off);
            off = align_up(off + t.data.len() as u64, 32);
        }

        let mut b = Vec::with_capacity(data_start + off as usize);
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        b.extend_from_slice(&self.kv_count.to_le_bytes());
        b.extend_from_slice(&self.kvs);
        for (t, &o) in self.tensors.iter().zip(offsets.iter()) {
            b.extend_from_slice(&(t.name.len() as u64).to_le_bytes());
            b.extend_from_slice(t.name.as_bytes());
            b.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for d in &t.dims {
                b.extend_from_slice(&d.to_le_bytes());
            }
            b.extend_from_slice(&TY_F32.to_le_bytes());
            b.extend_from_slice(&o.to_le_bytes());
        }
        assert_eq!(b.len(), header_len, "ヘッダ長の見積りがずれた");
        b.resize(data_start, 0);
        for (t, &o) in self.tensors.iter().zip(offsets.iter()) {
            assert_eq!(
                b.len(),
                data_start + o as usize,
                "テンソルデータ位置がずれた"
            );
            b.extend_from_slice(&t.data);
            while b.len() % 32 != 0 {
                b.push(0);
            }
        }
        b
    }
}

/// 決定論的な重み列 (QuantMatModel と同じ LCG)。[-1, 1) の非整数刻み。
fn synth_weights(n: usize, seed: u32) -> Vec<f32> {
    let mut x = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        out.push(((x >> 16) % 2000) as f32 / 977.0 - 1.0);
    }
    out
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 4);
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}

/// 合成 GGUF の語彙 (256 byte-level + EOS 特殊トークン) と重み。
struct SynthModel {
    bytes: Vec<u8>,
    token_embd: Vec<f32>,
    output: Vec<f32>,
    eos: u32,
}

fn synth_model() -> SynthModel {
    let mut tokens = byte_tokens();
    let mut types = vec![TT_NORMAL; tokens.len()];
    tokens.push("<|im_end|>".to_string());
    types.push(TT_CONTROL);
    let eos = (tokens.len() - 1) as u32;

    let token_embd = synth_weights(32, 0x2512_0001);
    let output = synth_weights(32, 0x2512_0002);

    let mut g = SynthGguf::new();
    g.str("general.architecture", "llama")
        .str("general.name", "p2512-synth")
        .str("tokenizer.ggml.model", "gpt2")
        .str("tokenizer.ggml.pre", "qwen35")
        .arr_str("tokenizer.ggml.tokens", &tokens)
        .arr_i32("tokenizer.ggml.token_type", &types)
        .arr_str("tokenizer.ggml.merges", &[])
        .u32("tokenizer.ggml.eos_token_id", eos)
        .str("tokenizer.chat_template", CHAT_TEMPLATE)
        .tensor("token_embd.weight", &[8, 4], f32_bytes(&token_embd))
        .tensor("output.weight", &[4, 8], f32_bytes(&output));

    SynthModel {
        bytes: g.build(),
        token_embd,
        output,
        eos,
    }
}

// ---------------------------------------------------------------------------
// 一時ディレクトリ (テスト終了で必ず消す = リークさせない)
// ---------------------------------------------------------------------------

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("denno_p2512_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("一時ディレクトリを作れない");
        TempDir(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, bytes).expect("合成 GGUF を書けない");
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn open_gguf(dir: &TempDir, m: &SynthModel) -> GgufFile {
    let path = dir.write("synth.gguf", &m.bytes);
    GgufFile::open(&path).expect("合成 GGUF を開けない")
}

// ---------------------------------------------------------------------------
// GGUF メタデータから DennoTokenizer を組む (tok_gguf と同じ JSON 形)
// ---------------------------------------------------------------------------

const QWEN_SPLIT_PATTERN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
);

fn denno_tokenizer_from_gguf(f: &GgufFile) -> DennoTokenizer {
    let tokens: Vec<String> = match f.get("tokenizer.ggml.tokens").expect("tokens") {
        GgufValue::Arr(items) => items
            .iter()
            .map(|v| v.as_str().expect("token が文字列でない").to_string())
            .collect(),
        _ => panic!("tokens が配列でない"),
    };
    let types: Vec<i64> = match f.get("tokenizer.ggml.token_type").expect("token_type") {
        GgufValue::Arr(items) => items
            .iter()
            .map(|v| v.as_u64().expect("token_type が整数でない") as i64)
            .collect(),
        _ => panic!("token_type が配列でない"),
    };
    let mut vocab = serde_json::Map::new();
    let mut added: Vec<serde_json::Value> = Vec::new();
    for (id, t) in tokens.iter().enumerate() {
        vocab.insert(t.clone(), serde_json::json!(id));
        if types[id] == TT_CONTROL as i64 {
            added.push(serde_json::json!({
                "id": id,
                "content": t,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true,
            }));
        }
    }
    let tok_json = serde_json::json!({
        "version": "1.0",
        "added_tokens": added,
        "normalizer": serde_json::Value::Null,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": QWEN_SPLIT_PATTERN},
                    "behavior": "Isolated",
                    "invert": false,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": false,
                    "trim_offsets": false,
                    "use_regex": false,
                },
            ],
        },
        "post_processor": serde_json::Value::Null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": false,
            "use_regex": false,
        },
        "model": {
            "type": "BPE",
            "vocab": serde_json::Value::Object(vocab),
            "merges": [],
            "unk_token": serde_json::Value::Null,
            "byte_fallback": true,
        },
    });
    DennoTokenizer::from_json_str(&tok_json.to_string(), Some(CHAT_TEMPLATE.to_string()))
        .expect("DennoTokenizer を組めない")
}

// ---------------------------------------------------------------------------
// 合成モデル (重みは GGUF から読む。KV の全行に依存する logits を出す)
// ---------------------------------------------------------------------------

/// GGUF の `token_embd.weight` を係数に使い、KV 全行の加重和から argmax を決める。
/// KV の復元 / 切り詰めが 1 行でもずれると logits のビットが変わる。
struct KvWeightsModel {
    w: Vec<f32>,
    vocab: usize,
    eos: Vec<u32>,
}

impl KvWeightsModel {
    fn new(w: Vec<f32>, vocab: usize, eos: u32) -> Self {
        Self {
            w,
            vocab,
            eos: vec![eos],
        }
    }

    fn kv_k(t: u32, pos: usize, d: usize, layer: usize) -> f32 {
        (((t as usize + 2 * d + pos + layer) % 11) as f32) / 3.0
    }

    fn kv_v(t: u32, pos: usize, d: usize, layer: usize) -> f32 {
        (((t as usize + 3 * d + pos + layer) % 13) as f32) / 5.0
    }
}

impl Model for KvWeightsModel {
    fn context(&self) -> usize {
        64
    }

    fn eos_ids(&self) -> &[u32] {
        &self.eos
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let pos = cache.len();
        let kv_dim = cache.kv_dim();
        for (i, &t) in tokens.iter().enumerate() {
            let p = pos + i;
            for layer in 0..cache.n_layers() {
                let (k, v) = cache.kv_bufs(layer, tokens.len());
                for d in 0..kv_dim {
                    k[p * kv_dim + d] = Self::kv_k(t, p, d, layer);
                    v[p * kv_dim + d] = Self::kv_v(t, p, d, layer);
                }
            }
        }
        cache.advance(tokens.len());

        let len = cache.len();
        let mut score = 0.0f32;
        for layer in 0..cache.n_layers() {
            let (k, _) = cache.kv_bufs_ref(layer);
            for p in 0..len {
                for d in 0..kv_dim {
                    let idx = (p * 7 + d * 3 + layer) % self.w.len();
                    score += k[p * kv_dim + d] * self.w[idx];
                }
            }
        }
        let mut peak = ((score * 7.0).round() as i64).rem_euclid(self.vocab as i64) as usize;
        while self.eos.contains(&(peak as u32)) {
            peak = (peak + 1) % self.vocab;
        }
        let mut second = (peak + 2) % self.vocab;
        while self.eos.contains(&(second as u32)) || second == peak {
            second = (second + 1) % self.vocab;
        }
        let mut logits = vec![0.0f32; self.vocab];
        logits[peak] = 5.0;
        logits[second] = 1.0;
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(2, 4, 64)
    }
}

/// スクリプト通りにピークを出すモデル (toolmask 拘束の検証用)。
struct ScriptModel {
    peaks: Vec<u32>,
    fallback: u32,
    vocab: usize,
    eos: Vec<u32>,
    calls: usize,
}

impl ScriptModel {
    fn new(peaks: Vec<u32>, fallback: u32, vocab: usize, eos: u32) -> Self {
        Self {
            peaks,
            fallback,
            vocab,
            eos: vec![eos],
            calls: 0,
        }
    }
}

impl Model for ScriptModel {
    fn context(&self) -> usize {
        // 拘束デコードのスクリプト (scaffold + close + EOS) が丸ごと入る長さ。
        // 既定の 64 だと prompt 分を引いた max_tokens が script 長を下回り、
        // EOS に届く前に MaxTokens で切れる。
        256
    }

    fn eos_ids(&self) -> &[u32] {
        &self.eos
    }

    fn forward(&mut self, tokens: &[u32], cache: &mut KvCache) -> anyhow::Result<Vec<f32>> {
        let _ = cache.kv_bufs(0, tokens.len());
        cache.advance(tokens.len());
        let idx = self.calls.min(self.peaks.len().saturating_sub(1));
        self.calls += 1;
        let mut logits = vec![0.0f32; self.vocab];
        if let Some(&t) = self.peaks.get(idx) {
            if (t as usize) < self.vocab {
                logits[t as usize] = 5.0;
            }
        }
        if (self.fallback as usize) < self.vocab
            && Some(self.fallback) != self.peaks.get(idx).copied()
        {
            logits[self.fallback as usize] = 1.0;
        }
        Ok(logits)
    }

    fn new_cache(&self) -> KvCache {
        KvCache::new(1, 4, 256)
    }
}

// ---------------------------------------------------------------------------
// 共通ヘルパ
// ---------------------------------------------------------------------------

fn msgs(text: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: text.into(),
    }]
}

fn greedy(max_tokens: usize) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(0.0),
        ..Default::default()
    }
}

fn sampled(max_tokens: usize, seed: u64) -> GenParams {
    GenParams {
        max_tokens,
        temperature: Some(1.0),
        top_k: Some(5),
        seed: Some(seed),
        ..Default::default()
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Run {
    text: String,
    stop_reason: String,
    output_tokens: usize,
    input_tokens: usize,
    tokens: Vec<u32>,
    bits: Vec<u32>,
}

fn snapshot(out: ChatOutput) -> Run {
    Run {
        text: out.text,
        stop_reason: format!("{:?}", out.stop_reason),
        output_tokens: out.output_tokens,
        input_tokens: out.input_tokens,
        tokens: out.logprobs.iter().map(|l| l.token).collect(),
        bits: out.logprobs.iter().map(|l| l.logprob.to_bits()).collect(),
    }
}

fn run(e: &mut Engine, m: &[ChatMessage], p: &GenParams) -> Run {
    let mut s = e.begin_chat(None, m, p).expect("begin_chat");
    s.enable_logprobs(1);
    e.install_session(&mut s).expect("install_session");
    while !e.step_chat(&mut s, &mut |_| {}).expect("step_chat") {}
    e.release_session(&mut s);
    snapshot(s.into_output())
}

fn written_slots(e: &Engine) -> Vec<usize> {
    e.caches
        .iter()
        .enumerate()
        .filter(|(_, c)| c.len() > 0)
        .map(|(i, _)| i)
        .collect()
}

fn assert_accounting_zero(e: &Engine, ctx: &str) {
    assert_eq!(e.slot_busy_count(), 0, "{ctx}: busy スロットが残った");
    assert_eq!(e.slot_reserved_total(), 0, "{ctx}: KV 予約が残った");
    for i in 0..e.slot_count() {
        assert_eq!(e.slot_reserved(i), 0, "{ctx}: slot {i} の予約が残った");
    }
}

fn engine_with(m: &SynthModel, f: &GgufFile, name: &str) -> Engine {
    let tok = denno_tokenizer_from_gguf(f);
    let weights = f
        .dequant_tensor("token_embd.weight")
        .expect("重みのデ量子化");
    let model = KvWeightsModel::new(weights, tok.vocab_size(), m.eos);
    Engine::from_parts(Box::new(model), tok, name, None)
}

// ---------------------------------------------------------------------------
// 1. 合成 GGUF: レイアウト + 重み
// ---------------------------------------------------------------------------

#[test]
fn gguf_synthetic_weights_load_deterministically() {
    let dir = TempDir::new("gguf");
    let m = synth_model();
    let f = open_gguf(&dir, &m);

    f.validate_layout().expect("合成 GGUF のレイアウトが不正");
    assert_eq!(
        f.tensor_order,
        vec!["token_embd.weight".to_string(), "output.weight".to_string()]
    );
    assert_eq!(
        f.get("tokenizer.ggml.model").and_then(|v| v.as_str()),
        Some("gpt2")
    );
    assert_eq!(
        f.get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u64()),
        Some(m.eos as u64)
    );

    let embd = f.dequant_tensor("token_embd.weight").expect("embd");
    let out = f.dequant_tensor("output.weight").expect("output");
    assert_eq!(embd, m.token_embd, "GGUF の重みが書き込み値と違う");
    assert_eq!(out, m.output, "GGUF の重みが書き込み値と違う");
    assert_eq!(embd.len(), 32);
    assert!(embd.iter().all(|x| x.is_finite()));

    // 2 回開いても同じ値 (mmap 経由の読み出しが決定的)
    let f2 = open_gguf(&dir, &m);
    assert_eq!(f2.dequant_tensor("token_embd.weight").unwrap(), embd);

    // データ部は 32 B 整列
    let t = f.tensor("token_embd.weight").expect("tensor");
    assert_eq!((f.data_start + t.offset) % 32, 0);
}

// ---------------------------------------------------------------------------
// 2. GGUF → tokenizer: 2 経路の一致
// ---------------------------------------------------------------------------

#[test]
fn gguf_and_direct_tokenizer_agree_on_ids() {
    let dir = TempDir::new("tok");
    let m = synth_model();
    let f = open_gguf(&dir, &m);

    let gtok = GgufTokenizer::from_gguf(&f).expect("GgufTokenizer");
    let dtok = denno_tokenizer_from_gguf(&f);

    assert_eq!(gtok.vocab_size(), dtok.vocab_size());
    assert_eq!(gtok.eos(), Some(m.eos));
    assert_eq!(dtok.vocab_size(), 257);

    for s in ["", "A0", "hello world", "こんにちは", "\u{0}\t\r\n"] {
        assert_eq!(
            gtok.encode(s).unwrap(),
            dtok.encode(s).unwrap(),
            "encode が 2 経路で一致しない: {s:?}"
        );
        assert_eq!(dtok.decode(&dtok.encode(s).unwrap()).unwrap(), s);
    }

    // 特殊トークンは 1 id に固定される
    assert_eq!(dtok.encode("<|im_end|>").unwrap(), vec![m.eos]);
    assert_eq!(gtok.encode("<|im_end|>").unwrap(), vec![m.eos]);

    // chat template も同じ文字列・同じ id 列になる
    let want = dtok
        .apply_chat_template(None, &msgs("A0"), None, None)
        .expect("template");
    assert_eq!(want, "A0\nassistant:");
    assert_eq!(
        gtok.encode_chat(None, "A0").unwrap(),
        dtok.encode(&want).unwrap()
    );
}

// ---------------------------------------------------------------------------
// 3. engine + prefix cache: 経路が変わってもビット同一
// ---------------------------------------------------------------------------

#[test]
fn prefix_cache_paths_are_bit_identical_and_leak_free() {
    let dir = TempDir::new("pfx");
    let m = synth_model();
    let f = open_gguf(&dir, &m);
    let mut e = engine_with(&m, &f, "p2512-pfx");
    let tok = denno_tokenizer_from_gguf(&f);
    let slot_count = e.slot_count();

    // 基準: フレッシュなエンジン 2 台で A / B を流す
    let mut fa = engine_with(&m, &f, "p2512-pfx-fresh-a");
    let mut fb = engine_with(&m, &f, "p2512-pfx-fresh-b");
    let want_a = run(&mut fa, &msgs("A0"), &greedy(6));
    let want_b = run(&mut fb, &msgs("B1"), &greedy(6));
    assert_eq!(want_a.stop_reason, "MaxTokens");

    // A (full prefill) → A (live) → B (エントリ無し = full) → A (エントリ復元)
    // → B (エントリ復元)
    let a1 = run(&mut e, &msgs("A0"), &greedy(6));
    assert_eq!(e.last_prefix_hit(), PrefixHit::None);
    let a2 = run(&mut e, &msgs("A0"), &greedy(6));
    assert_eq!(
        e.last_prefix_hit(),
        PrefixHit::Live,
        "live 再利用が発火していない"
    );
    let b1 = run(&mut e, &msgs("B1"), &greedy(6));
    assert_eq!(e.last_prefix_hit(), PrefixHit::None);
    let a3 = run(&mut e, &msgs("A0"), &greedy(6));
    assert_eq!(
        e.last_prefix_hit(),
        PrefixHit::Entry,
        "エントリ復元が発火していない"
    );
    let b2 = run(&mut e, &msgs("B1"), &greedy(6));
    assert_eq!(e.last_prefix_hit(), PrefixHit::Entry);

    for (got, want, ctx) in [
        (&a1, &want_a, "A 初回"),
        (&a2, &want_a, "A live"),
        (&a3, &want_a, "A entry"),
        (&b1, &want_b, "B 初回"),
        (&b2, &want_b, "B entry"),
    ] {
        assert_eq!(got, want, "{ctx} の生成列がフレッシュ実行と不一致");
    }

    // seed 付きサンプリングでも経路に依らず同一 (RNG はセッション所有)
    let sp = sampled(6, 1234);
    let mut fs = engine_with(&m, &f, "p2512-pfx-fresh-s");
    let want_s = run(&mut fs, &msgs("C2"), &sp);
    let s1 = run(&mut e, &msgs("C2"), &sp);
    let s2 = run(&mut e, &msgs("C2"), &sp);
    assert_eq!(s1, want_s, "sampled 初回が不一致");
    assert_eq!(s2, want_s, "sampled prefix 再利用が不一致");

    // cancel (prefill 前 / decode 途中) を挟んでも会計が漏れない
    let mut cs = e.begin_chat(None, &msgs("D3"), &greedy(6)).expect("begin");
    e.install_session(&mut cs).expect("install");
    e.release_session(&mut cs);
    assert_accounting_zero(&e, "prefill 前 cancel");
    let mut cs = e.begin_chat(None, &msgs("D3"), &greedy(6)).expect("begin");
    e.install_session(&mut cs).expect("install");
    e.step_chat(&mut cs, &mut |_| {}).expect("step");
    e.release_session(&mut cs);
    assert_accounting_zero(&e, "decode 途中 cancel");
    assert_eq!(e.slot_count(), slot_count, "スロット数が増えた");

    // 1 スロットに残る KV は prompt + 生成分以内 (累積しない)
    let prompt_ids = tok
        .encode(
            &tok.apply_chat_template(None, &msgs("A0"), None, None)
                .unwrap(),
        )
        .unwrap();
    let slot = written_slots(&e)[0];
    assert!(
        e.caches[slot].len() <= prompt_ids.len() + 6,
        "KV 行が累積している: {} > {}",
        e.caches[slot].len(),
        prompt_ids.len() + 6
    );
}

// ---------------------------------------------------------------------------
// 4. prefix cache のトークン上限
// ---------------------------------------------------------------------------

#[test]
fn prefix_cache_budget_bounds_entries_without_changing_output() {
    let dir = TempDir::new("pfx-budget");
    let m = synth_model();
    let f = open_gguf(&dir, &m);
    let mut e = engine_with(&m, &f, "p2512-budget");
    let tok = denno_tokenizer_from_gguf(&f);

    let plen = tok
        .encode(
            &tok.apply_chat_template(None, &msgs("A0"), None, None)
                .unwrap(),
        )
        .unwrap()
        .len();
    // 1 エントリ (重み = prompt 長) だけが入る上限
    e.set_prefix_cache_max_tokens(plen);
    assert_eq!(e.prefix_cache_max_tokens(), plen);

    let prompts = ["A0", "B1", "C2", "D3"];
    let mut wants = Vec::new();
    for p in prompts {
        let mut fresh = engine_with(&m, &f, "p2512-budget-fresh");
        wants.push(run(&mut fresh, &msgs(p), &greedy(4)));
    }
    for (i, p) in prompts.iter().enumerate() {
        let got = run(&mut e, &msgs(p), &greedy(4));
        assert_eq!(got, wants[i], "{p}: 上限内 eviction で出力が変わった");
        assert!(
            e.prefix_cache_entries() <= 1,
            "{p}: 上限 {plen} でエントリが {} 個",
            e.prefix_cache_entries()
        );
        assert_accounting_zero(&e, p);
    }

    // 上限を 1 に落とすと全エントリが消える (単体で上限を超えるため)
    e.set_prefix_cache_max_tokens(1);
    assert_eq!(e.prefix_cache_entries(), 0);
}

// ---------------------------------------------------------------------------
// 5. kv_snapshot: 保存 → 復元のビット一致と quota
// ---------------------------------------------------------------------------

#[test]
fn kv_snapshot_roundtrip_matches_direct_prefill() {
    let dir = TempDir::new("snap");
    let m = synth_model();
    let f = open_gguf(&dir, &m);
    let mut e = engine_with(&m, &f, "p2512-snap");
    let tok = denno_tokenizer_from_gguf(&f);

    let prompt_text = tok
        .apply_chat_template(None, &msgs("A0"), None, None)
        .unwrap();
    let prompt_ids = tok.encode(&prompt_text).unwrap();
    let out = run(&mut e, &msgs("A0"), &greedy(2));
    let next_tok = out.tokens[0];
    let slot = written_slots(&e)[0];
    assert_eq!(
        e.caches[slot].len(),
        prompt_ids.len() + out.output_tokens - 1
    );

    // 直接 prefill した参照キャッシュ (engine と同じ forward 経路)
    let mut ref_model = KvWeightsModel::new(m.token_embd.clone(), tok.vocab_size(), m.eos);
    let mut ref_cache = ref_model.new_cache();
    let _ = ref_model.forward(&prompt_ids, &mut ref_cache).unwrap();
    let (rk, rv) = ref_cache.snapshot(prompt_ids.len());
    let (ek, ev) = e.caches[slot].snapshot(prompt_ids.len());
    assert_eq!(ek, rk, "engine の prefill KV が直接 forward と不一致 (K)");
    assert_eq!(ev, rv, "engine の prefill KV が直接 forward と不一致 (V)");

    // 保存 → 復元
    let fp = 0x2512_5a17_u64;
    let snap_dir = dir.path().join("snapshots");
    let path = save(
        &e.caches[slot],
        prompt_ids.len(),
        &snap_dir,
        fp,
        &prompt_ids,
        0,
    )
    .expect("save");
    assert_eq!(path, snapshot_path_for(&snap_dir, fp, &prompt_ids));

    let mut restored = ref_model.new_cache();
    load(&mut restored, &path, fp, &prompt_ids).expect("load");
    assert_eq!(restored.len(), prompt_ids.len());
    let (sk, sv) = restored.snapshot(prompt_ids.len());
    assert_eq!(sk, rk, "復元 K がビット一致しない");
    assert_eq!(sv, rv, "復元 V がビット一致しない");

    // 復元キャッシュからの継続 forward == 直接 prefill からの継続 forward
    let l_ref = ref_model.forward(&[next_tok], &mut ref_cache).unwrap();
    let l_snap = ref_model.forward(&[next_tok], &mut restored).unwrap();
    assert_eq!(
        l_ref.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        l_snap.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        "復元後の継続 forward が一致しない"
    );

    // 別プロンプトでの復元は拒否され、キャッシュは書き換わらない
    let other: Vec<u32> = prompt_ids.iter().map(|&t| (t + 1) % 257).collect();
    let mut untouched = ref_model.new_cache();
    let err = load(&mut untouched, &path, fp, &other).expect_err("別プロンプトを受理した");
    assert!(
        matches!(err, SnapshotError::PromptMismatch { .. }),
        "想定外のエラー: {err}"
    );
    assert_eq!(untouched.len(), 0, "失敗時にキャッシュが書き換わった");
    assert_eq!(untouched.capacity(), 0, "失敗時に KV を確保した");

    // quota: 3 本目で最古が消え、ディスクは上限内・一時ファイル無し
    let one = std::fs::metadata(&path).unwrap().len();
    let quota = one * 2;
    let p2: Vec<u32> = prompt_ids.iter().map(|&t| (t + 7) % 257).collect();
    let p3: Vec<u32> = prompt_ids.iter().map(|&t| (t + 13) % 257).collect();
    save(&e.caches[slot], prompt_ids.len(), &snap_dir, fp, &p2, quota).expect("save2");
    save(&e.caches[slot], prompt_ids.len(), &snap_dir, fp, &p3, quota).expect("save3");
    let used = total_bytes(&snap_dir).expect("total_bytes");
    assert!(used <= quota, "quota 超過: {used} > {quota}");
    let names: Vec<String> = std::fs::read_dir(&snap_dir)
        .unwrap()
        .map(|d| d.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        !names.iter().any(|n| n.starts_with('.')),
        "一時ファイルが残った: {names:?}"
    );
    assert!(names.len() <= 2, "quota 内の本数が多すぎる: {names:?}");
    // 残っているファイルはどれも load できる (壊れた断片を残さない)
    for n in &names {
        let mut c = ref_model.new_cache();
        let p = if n.contains(&format!(
            "{:x}",
            denno_engine::kv_snapshot::prompt_hash(&prompt_ids)
        )) {
            &prompt_ids
        } else if n.contains(&format!(
            "{:x}",
            denno_engine::kv_snapshot::prompt_hash(&p2)
        )) {
            &p2
        } else {
            &p3
        };
        load(&mut c, &snap_dir.join(n), fp, p).expect("残存スナップショットを読めない");
    }
    assert_accounting_zero(&e, "snapshot 後");
}

// ---------------------------------------------------------------------------
// 6. sampler: 決定性とマスクの尊重
// ---------------------------------------------------------------------------

#[test]
fn sampler_is_deterministic_and_never_picks_masked_ids() {
    let vocab = 257usize;
    let mut logits = vec![0.0f32; vocab];
    logits[3] = 5.0;
    logits[10] = 4.0;
    logits[200] = 3.0;

    // greedy は最大値の最初の添字
    let mut g = Sampler::new(Some(0.0), None, None, None);
    assert_eq!(g.sample(&logits), 3);
    // NaN temperature も greedy に倒れる (全確率 NaN 化しない)
    let mut nan = Sampler::new(Some(f32::NAN), Some(5), Some(0.9), None);
    assert_eq!(nan.sample(&logits), 3);

    // 同一 seed の 2 台は同じ列
    let mut a = Sampler::new(Some(1.0), Some(5), None, Some(42));
    let mut b = Sampler::new(Some(1.0), Some(5), None, Some(42));
    let seq_a: Vec<usize> = (0..64).map(|_| a.sample(&logits)).collect();
    let seq_b: Vec<usize> = (0..64).map(|_| b.sample(&logits)).collect();
    assert_eq!(seq_a, seq_b, "同一 seed でサンプリング列が違う");
    assert!(
        seq_a.iter().any(|&t| t != seq_a[0]),
        "seed 付きが定数になった"
    );

    // -inf マスクされた id は絶対に選ばない
    let mut masked = vec![f32::NEG_INFINITY; vocab];
    masked[7] = 0.5;
    let mut s = Sampler::new(Some(2.0), Some(40), Some(0.95), Some(9));
    for _ in 0..200 {
        assert_eq!(s.sample(&masked), 7, "マスク済み id が選ばれた");
    }

    // 語彙 0 でもパニックしない (契約外入力の防御)
    let mut e = Sampler::new(Some(1.0), Some(3), None, Some(1));
    assert_eq!(e.sample(&[]), 0);
}

// ---------------------------------------------------------------------------
// 7. toolmask: 拘束デコードの end-to-end
// ---------------------------------------------------------------------------

#[test]
fn toolmask_constrained_decode_forces_scaffold_and_blocks_eos() {
    let dir = TempDir::new("tool");
    let m = synth_model();
    let f = open_gguf(&dir, &m);
    let tok = denno_tokenizer_from_gguf(&f);
    let vocab = tok.vocab_size();

    // 生成したい本文 (byte-level なので 1 バイト = 1 トークン)
    let scaffold = "Checking.<tool_call>\n<function=get_weather>{}";
    let close = "</tool_call>";
    let mut peaks: Vec<u32> = tok.encode(scaffold).unwrap();
    let close_ids = tok.encode(close).unwrap();
    let open_idx = tok.encode("Checking.<tool_call>").unwrap().len();
    let head_idx = open_idx + 1;
    peaks.extend_from_slice(&close_ids);
    peaks.push(m.eos);
    let expected: String = tok.decode(&peaks).unwrap();

    let constraint = ToolConstraint {
        names: vec!["get_weather".into()],
    };
    let run_engine = |name: &str| -> (Engine, ChatOutput) {
        let model = ScriptModel::new(peaks.clone(), m.eos, vocab, m.eos);
        let tok2 = denno_tokenizer_from_gguf(&f);
        let mut e = Engine::from_parts(Box::new(model), tok2, name, None);
        let mut s = e
            .begin_chat_with_tools(
                None,
                &msgs("x"),
                &greedy(256),
                None,
                Some(&constraint),
                None,
            )
            .expect("begin_chat_with_tools");
        s.enable_logprobs(1);
        e.install_session(&mut s).expect("install");
        while !e.step_chat(&mut s, &mut |_| {}).expect("step") {}
        e.release_session(&mut s);
        (e, s.into_output())
    };

    let (e, out) = run_engine("p2512-tool");
    assert_eq!(out.text, expected);
    assert_eq!(
        out.stop_reason,
        StopReason::EndTurn,
        "拘束充足後に EOS で止まらない"
    );
    assert!(
        out.text.contains("<function=get_weather>"),
        "text={}",
        out.text
    );
    assert_accounting_zero(&e, "拘束デコード後");

    // Head 状態: 改行以外は -inf、改行だけが許容される
    let newline = out.logprobs[open_idx].token;
    assert_eq!(tok.decode(&[newline]).unwrap(), "\n");
    let finite: Vec<u32> = out.logprobs[open_idx]
        .top
        .iter()
        .filter(|t| t.logprob.is_finite())
        .map(|t| t.token)
        .collect();
    assert_eq!(finite, vec![newline], "Head で改行以外が許容された");
    // 次の "<function=" の "<" だけが許容される
    let lt = out.logprobs[head_idx].token;
    assert_eq!(tok.decode(&[lt]).unwrap(), "<");
    let finite: Vec<u32> = out.logprobs[head_idx]
        .top
        .iter()
        .filter(|t| t.logprob.is_finite())
        .map(|t| t.token)
        .collect();
    assert_eq!(finite, vec![lt], "Head で '<' 以外が許容された");

    // Done 前の全ステップで EOS は -inf (強制デコード)
    for (i, lp) in out.logprobs.iter().enumerate() {
        let eos_lp = lp.top.iter().find(|t| t.token == m.eos).map(|t| t.logprob);
        if let Some(v) = eos_lp {
            assert_eq!(v, f32::NEG_INFINITY, "ステップ {i} で EOS が許容された");
        }
    }

    // 決定性: 同じ拘束をもう 1 台で回しても同一
    let (_e2, out2) = run_engine("p2512-tool-2");
    assert_eq!(out.text, out2.text);
    assert_eq!(
        out.logprobs
            .iter()
            .map(|l| l.logprob.to_bits())
            .collect::<Vec<_>>(),
        out2.logprobs
            .iter()
            .map(|l| l.logprob.to_bits())
            .collect::<Vec<_>>()
    );
}
