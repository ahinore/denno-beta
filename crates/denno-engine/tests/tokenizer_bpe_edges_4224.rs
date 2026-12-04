//! task 4224: byte-level BPE トークナイザの merge 境界・特殊トークン・不正 UTF-8・
//! 巨大/空入力の不変条件 (CPU only)。
//!
//! 本ファイルは実際の BPE (tokenizer.json の model.type = "BPE" + ByteLevel
//! pre_tokenizer/decoder) を組み立て、次を固定する:
//!
//! 1. merge 境界: 最長一致の merge が語境界を越えない / 多バイト文字が 1 トークンに
//!    まとまる / 空・単一バイト・CJK・絵文字・結合文字・ZWJ の encode/decode 往復
//! 2. 特殊トークン: `<|im_start|>` 等の literal が 1 id になり、繰り返しも数えられ、
//!    decode では (special=true の契約どおり) 落ちる
//! 3. ストリーミング decode: 多バイト文字をバイト/トークン単位で分割供給しても
//!    U+FFFD を漏らさず、孤立した不正バイトは有界の U+FFFD になり panic しない
//! 4. 巨大入力: 64 KB の merge 不能 ASCII 連続、空白/記号の反復、特殊トークンの
//!    大量反復でも結果が有界・決定的で、無限バッファリングしない
//!
//! Engine 経由の E2E ストリーミングは ScriptModel (logits 長 48) に収まる
//! コンパクト BPE 語彙で別途検証する。外部モデルファイル不要・決定的。

use denno_engine::testutil::ScriptModel;
use denno_engine::tokenizer::DennoTokenizer;
use denno_engine::{ChatMessage, Engine, GenParams, StopReason};

/// `ScriptModel::eos_ids()` は常に [12] を返す。
const MODEL_EOS: u32 = 12;

/// GPT-2 byte_encoder の独立実装 (GPT-2 byte-level のエスケープ規則)。
fn byte_level_escape(bytes: &[u8]) -> String {
    fn is_bs(b: u32) -> bool {
        (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b)
    }
    let mut map = [0u32; 256];
    for b in 0..256u32 {
        if is_bs(b) {
            map[b as usize] = b;
        }
    }
    let mut n = 0u32;
    for b in 0..256u32 {
        if !is_bs(b) {
            map[b as usize] = 256 + n;
            n += 1;
        }
    }
    bytes
        .iter()
        .map(|&b| char::from_u32(map[b as usize]).unwrap())
        .collect()
}

/// バイト列を 1 バイト = 1 トークンに割った語彙と、byte -> id の対応を作る。
/// 与えたバイト列に現れるバイトだけを採番する (ScriptModel の logits 長 48 に
/// 収めるため)。id 12 (EOS) は生成列で使わないよう飛ばす。
fn compact_bpe(seqs: &[&[u8]]) -> (DennoTokenizer, Vec<Vec<u32>>, Vec<(u8, u32)>) {
    let mut order: Vec<u8> = Vec::new();
    for s in seqs {
        for &b in s.iter() {
            if !order.contains(&b) {
                order.push(b);
            }
        }
    }
    let mut next = 1u32;
    let mut pairs: Vec<(u8, u32)> = Vec::new();
    for &b in &order {
        if next == MODEL_EOS {
            next += 1;
        }
        pairs.push((b, next));
        next += 1;
    }
    let mut map = serde_json::Map::new();
    for &(b, id) in &pairs {
        map.insert(byte_level_escape(&[b]), serde_json::json!(id));
    }
    // 未知文字 (プロンプトのテンプレート断片) は [UNK] に落とす。生成列には出ない。
    map.insert("[UNK]".into(), serde_json::json!(1000));
    let json = serde_json::json!({
        "version": "1.0",
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false,
                          "trim_offsets": true, "use_regex": false},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false,
                    "trim_offsets": true, "use_regex": true},
        "model": {"type": "BPE", "dropout": null, "unk_token": "[UNK]",
                  "continuing_subword_prefix": null, "end_of_word_suffix": null,
                  "fuse_unk": false, "byte_fallback": false,
                  "vocab": serde_json::Value::Object(map), "merges": []},
    })
    .to_string();
    let tok = DennoTokenizer::from_json_str(&json, None).unwrap();
    let ids_for: Vec<Vec<u32>> = seqs
        .iter()
        .map(|s| {
            s.iter()
                .map(|b| pairs.iter().find(|(x, _)| x == b).unwrap().1)
                .collect()
        })
        .collect();
    assert!(
        ids_for.iter().flatten().all(|id| (*id as usize) < 48),
        "ScriptModel の logits 長 (48) を超える id を採番した"
    );
    (tok, ids_for, pairs)
}

/// 全 256 バイト + 追加の merge 連鎖 + 特殊トークンを持つ byte-level BPE。
struct BpeBuilder {
    vocab: Vec<(String, u32)>,
    index: std::collections::HashMap<String, u32>,
    merges: Vec<String>,
    next: u32,
}

impl BpeBuilder {
    fn new() -> Self {
        let mut b = BpeBuilder {
            vocab: Vec::new(),
            index: std::collections::HashMap::new(),
            merges: Vec::new(),
            next: 0,
        };
        for byte in 0u16..256 {
            b.insert(byte_level_escape(&[byte as u8]));
        }
        b
    }

    fn insert(&mut self, tok: String) -> u32 {
        if let Some(&id) = self.index.get(&tok) {
            return id;
        }
        let id = self.next;
        self.next += 1;
        self.index.insert(tok.clone(), id);
        self.vocab.push((tok, id));
        id
    }

    /// `bytes` 全体を 1 トークンにまとめる merge 連鎖を追加する。
    /// 途中の prefix も語彙に入れる (BPE の merge は語彙内の 2 トークンにしか効かない)。
    fn merge_chain(&mut self, bytes: &[u8]) {
        let parts: Vec<String> = bytes.iter().map(|b| byte_level_escape(&[*b])).collect();
        if parts.len() < 2 {
            return;
        }
        let mut prefix = parts[0].clone();
        for p in &parts[1..] {
            let merged = format!("{prefix}{p}");
            self.insert(merged.clone());
            self.merges.push(format!("{prefix} {p}"));
            prefix = merged;
        }
    }

    fn special(&mut self, content: &str) -> u32 {
        self.insert(content.to_string())
    }

    fn byte_id(&self, b: u8) -> u32 {
        *self.index.get(&byte_level_escape(&[b])).unwrap()
    }

    fn build(&self, specials: &[(&str, u32)]) -> DennoTokenizer {
        let mut map = serde_json::Map::new();
        for (t, id) in &self.vocab {
            map.insert(t.clone(), serde_json::json!(id));
        }
        let added: Vec<serde_json::Value> = specials
            .iter()
            .map(|(c, id)| {
                serde_json::json!({
                    "id": id, "content": c, "single_word": false, "lstrip": false,
                    "rstrip": false, "normalized": false, "special": true
                })
            })
            .collect();
        let json = serde_json::json!({
            "version": "1.0",
            "added_tokens": added,
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false,
                              "trim_offsets": true, "use_regex": false},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false,
                        "trim_offsets": true, "use_regex": true},
            "model": {"type": "BPE", "dropout": null, "unk_token": null,
                      "continuing_subword_prefix": null, "end_of_word_suffix": null,
                      "fuse_unk": false, "byte_fallback": false,
                      "vocab": serde_json::Value::Object(map),
                      "merges": self.merges},
        });
        DennoTokenizer::from_json_str(&json.to_string(), None).unwrap()
    }
}

const SPECIALS: &[&str] = &["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|im_sep|>"];

/// merge 連鎖と特殊トークンを持つ BPE トークナイザ。
fn bpe_tokenizer() -> (DennoTokenizer, BpeBuilder, Vec<(String, u32)>) {
    let mut b = BpeBuilder::new();
    // merge 境界の検証用: 語全体と、語を跨がない短い prefix。
    b.merge_chain(b"hello");
    b.merge_chain(b"world");
    b.merge_chain(b"ab");
    b.merge_chain(b"abc");
    // 多バイト文字を 1 トークンにまとめる merge 連鎖 (文字単位)。
    for s in ["日", "本", "語", "あ", "😀", "é", "\u{301}", "\u{200D}"] {
        b.merge_chain(s.as_bytes());
    }
    // 結合文字つき "e" + combining acute。
    b.merge_chain("e\u{301}".as_bytes());
    let mut special_ids = Vec::new();
    for s in SPECIALS {
        let id = b.special(s);
        special_ids.push((s.to_string(), id));
    }
    let tok = b.build(
        &special_ids
            .iter()
            .map(|(s, id)| (s.as_str(), *id))
            .collect::<Vec<_>>(),
    );
    (tok, b, special_ids)
}

fn special_id(specials: &[(String, u32)], s: &str) -> u32 {
    specials.iter().find(|(t, _)| t == s).unwrap().1
}

// ---------------------------------------------------------------- 1. 往復

#[test]
fn empty_and_single_byte_roundtrip() {
    let (tok, _b, _sp) = bpe_tokenizer();
    for s in ["", "A", " ", "\0", "\t", "\n", "~", "\u{7F}"] {
        let ids = tok.encode(s).unwrap();
        assert_eq!(tok.decode(&ids).unwrap(), s, "roundtrip {s:?}");
        if s.is_empty() {
            assert!(ids.is_empty());
        } else {
            // 単一バイトは 1 トークン (merge 不能)。
            assert_eq!(ids.len(), 1, "single byte {s:?} -> {ids:?}");
        }
    }
}

#[test]
fn multibyte_and_combining_roundtrip() {
    let (tok, _b, _sp) = bpe_tokenizer();
    let cases = [
        "日本語",
        "あいうえお",
        "😀🎉",
        "e\u{301}",                 // combining acute accent
        "👨\u{200D}👩\u{200D}👧",   // ZWJ family sequence
        "a\u{200D}b",               // isolated ZWJ
        "\u{200B}\u{200C}\u{200D}", // zero-width chars
        "日本語 hello 😀 e\u{301} 世界",
        "\u{FEFF}", // BOM / zero-width no-break
    ];
    for s in cases {
        let ids = tok.encode(s).unwrap();
        assert_eq!(tok.decode(&ids).unwrap(), s, "roundtrip {s:?}");
    }
}

#[test]
fn bpe_merge_boundaries_are_exact() {
    let (tok, b, _sp) = bpe_tokenizer();
    // "hello" は merge 連鎖で 1 トークン。
    let ids = tok.encode("hello").unwrap();
    assert_eq!(ids.len(), 1, "hello should be one merged token: {ids:?}");
    // "hellx" は "hell" までで止まり、x は別トークン (語を跨がない)。
    let ids = tok.encode("hellx").unwrap();
    assert_eq!(ids.len(), 2, "hellx should split before x: {ids:?}");
    assert_eq!(tok.decode(&ids).unwrap(), "hellx");
    // "abc" は "a b" -> "ab" -> "ab c" で 1 トークン、"abx" は 2。
    assert_eq!(tok.encode("abc").unwrap().len(), 1);
    assert_eq!(tok.encode("abx").unwrap().len(), 2);
    // 多バイト文字は文字単位で 1 トークン、"日本" は 2 トークン。
    assert_eq!(tok.encode("日").unwrap().len(), 1);
    assert_eq!(tok.encode("日本").unwrap().len(), 2);
    assert_eq!(tok.decode(&tok.encode("日本").unwrap()).unwrap(), "日本");
    // merge 結果の id は語彙内の byte トークンと異なる。
    assert_ne!(b.byte_id(b'h'), tok.encode("hello").unwrap()[0]);
}

// ---------------------------------------------------------------- 2. 特殊トークン

#[test]
fn special_token_literals_are_single_ids_and_dropped_on_decode() {
    let (tok, _b, sp) = bpe_tokenizer();
    for s in SPECIALS {
        let want = special_id(&sp, s);
        let ids = tok.encode(s).unwrap();
        assert_eq!(ids, vec![want], "{s:?} should be one special id");
        // special=true の契約: decode は特殊トークンを落とす。
        assert_eq!(tok.decode(&ids).unwrap(), "", "{s:?} dropped by decode");
    }
}

#[test]
fn repeated_special_literals_are_counted() {
    let (tok, _b, sp) = bpe_tokenizer();
    let end = special_id(&sp, "<|im_end|>");
    let start = special_id(&sp, "<|im_start|>");
    let ids = tok.encode("<|im_end|><|im_end|><|im_end|>").unwrap();
    assert_eq!(ids, vec![end; 3]);
    // 異種を交互に、前後に通常テキストを置いても特殊 id の個数は保たれる。
    let text = "x<|im_start|>y<|im_end|><|im_end|>z<|endoftext|>";
    let ids = tok.encode(text).unwrap();
    assert_eq!(
        ids,
        vec![
            tok.encode("x").unwrap()[0],
            start,
            tok.encode("y").unwrap()[0],
            end,
            end,
            tok.encode("z").unwrap()[0],
            special_id(&sp, "<|endoftext|>"),
        ]
    );
    // decode は特殊トークンを落とし、通常テキストだけを連結する。
    assert_eq!(tok.decode(&ids).unwrap(), "xyz");
}

#[test]
fn special_literals_inside_long_runs() {
    let (tok, _b, sp) = bpe_tokenizer();
    let end = special_id(&sp, "<|im_end|>");
    let n = 4096usize;
    let text = "<|im_end|>".repeat(n);
    let ids = tok.encode(&text).unwrap();
    assert_eq!(
        ids.len(),
        n,
        "each literal must map to exactly one special id"
    );
    assert!(ids.iter().all(|id| *id == end));
    assert_eq!(tok.decode(&ids).unwrap(), "");
}

// ---------------------------------------------------------------- 3. ストリーミング

/// engine の差分ストリーミングと同じ holdback 規則: 末尾が U+FFFD の間だけ
/// 末尾トークンを落として decode し直す。
fn stream_holdback(tok: &DennoTokenizer, ids: &[u32]) -> String {
    let mut n = ids.len();
    let mut full = tok.decode(&ids[..n]).unwrap();
    while n > 0 && full.ends_with('\u{FFFD}') {
        n -= 1;
        full = tok.decode(&ids[..n]).unwrap();
    }
    full
}

/// ストリーミングで確定してよいテキスト = lossy 変換から末尾の U+FFFD 連続を除いたもの。
fn expected_stream(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes)
        .into_owned()
        .trim_end_matches('\u{FFFD}')
        .to_string()
}

/// 終了時 (flush) の契約: 末尾の「完成し得るが切れている」UTF-8 列だけを落とす。
fn expected_terminated(bytes: &[u8]) -> String {
    match incomplete_tail_start(bytes) {
        Some(cut) => String::from_utf8_lossy(&bytes[..cut]).into_owned(),
        None => String::from_utf8_lossy(bytes).into_owned(),
    }
}

fn incomplete_tail_start(bytes: &[u8]) -> Option<usize> {
    let mut i = 0;
    while i < bytes.len() {
        match std::str::from_utf8(&bytes[i..]) {
            Ok(_) => return None,
            Err(e) => {
                let valid = e.valid_up_to();
                match e.error_len() {
                    Some(n) => i += valid + n,
                    None => return Some(i + valid),
                }
            }
        }
    }
    None
}

#[test]
fn streaming_split_multibyte_never_leaks_replacement() {
    let (tok, b, _sp) = bpe_tokenizer();
    for s in [
        "あ",
        "日本",
        "😀",
        "日本語😀",
        "e\u{301}",
        "👨\u{200D}👩\u{200D}👧",
    ] {
        let bytes = s.as_bytes();
        let ids: Vec<u32> = bytes.iter().map(|x| b.byte_id(*x)).collect();
        let mut prev = String::new();
        for cut in 0..=bytes.len() {
            // 生の decode は lossy (未完成列は U+FFFD) だが panic しない。
            let raw = tok.decode(&ids[..cut]).unwrap();
            assert_eq!(
                raw,
                String::from_utf8_lossy(&bytes[..cut]).into_owned(),
                "lossy mismatch at cut {cut} of {s:?}"
            );
            // ストリーミングは完成済み文字まで。U+FFFD を外へ出さない。
            let got = stream_holdback(&tok, &ids[..cut]);
            assert_eq!(got, expected_stream(&bytes[..cut]), "cut {cut} of {s:?}");
            assert!(
                !got.contains('\u{FFFD}'),
                "U+FFFD leaked at cut {cut} of {s:?}"
            );
            assert!(
                got.starts_with(&prev),
                "streaming not monotonic at cut {cut}"
            );
            assert!(s.starts_with(&got), "streamed text not a prefix of input");
            prev = got;
        }
        // 完成した列は全文がそのまま出る。
        assert_eq!(stream_holdback(&tok, &ids), s);
        assert_eq!(tok.decode(&ids).unwrap(), s);
    }
}

#[test]
fn streaming_invalid_orphan_bytes_are_bounded() {
    let (tok, b, _sp) = bpe_tokenizer();
    let cases: Vec<Vec<u8>> = vec![
        vec![0xFF],
        vec![0x80],
        vec![0xC0, 0xAF],             // overlong
        vec![0xE3, 0x28, 0xA1],       // invalid continuation
        vec![0xFF, b'A', 0x80, b'B'], // invalid bytes separated by ASCII
        vec![b'z', 0xF0, 0x9F],       // valid ASCII + truncated 4-byte
    ];
    for bytes in cases {
        let ids: Vec<u32> = bytes.iter().map(|x| b.byte_id(*x)).collect();
        let mut prev = String::new();
        for cut in 0..=bytes.len() {
            let raw = tok.decode(&ids[..cut]).unwrap();
            assert_eq!(
                raw,
                String::from_utf8_lossy(&bytes[..cut]).into_owned(),
                "lossy mismatch at cut {cut} of {bytes:?}"
            );
            let got = stream_holdback(&tok, &ids[..cut]);
            assert_eq!(
                got,
                expected_stream(&bytes[..cut]),
                "cut {cut} of {bytes:?}"
            );
            // 置換文字は「不正バイト数」を超えない (無限増殖しない)。
            assert!(
                got.chars().filter(|c| *c == '\u{FFFD}').count() <= cut,
                "replacement run grew unboundedly at cut {cut} of {bytes:?}"
            );
            assert!(
                got.starts_with(&prev),
                "streaming not monotonic at cut {cut}"
            );
            prev = got;
        }
        // ストリーミング (holdback) は不正バイトを U+FFFD として残すが、末尾の
        // 未完成列は flush まで確定しない (expected_stream がその規則)。
        assert_eq!(stream_holdback(&tok, &ids), expected_stream(&bytes));
    }
}

#[test]
fn streaming_long_invalid_run_is_bounded_and_flushes() {
    let (tok, b, _sp) = bpe_tokenizer();
    // 1024 個の孤立 0xFF。holdback は生成長で有界、flush で全量が U+FFFD になる。
    let n = 1024usize;
    let id = b.byte_id(0xFF);
    let ids = vec![id; n];
    // 途中のどの prefix でも holdback は末尾 U+FFFD 連続だけを落とす。
    for cut in [1usize, 2, 3, 17, 255, 1024] {
        let got = stream_holdback(&tok, &ids[..cut]);
        assert_eq!(got, "", "invalid-only run must stay held at cut {cut}");
    }
    // 末尾に ASCII が来たら確定して流れる。
    let mut ids2 = ids.clone();
    ids2.push(b.byte_id(b'A'));
    let got = stream_holdback(&tok, &ids2);
    assert_eq!(got.chars().filter(|c| *c == '\u{FFFD}').count(), n);
    assert!(got.ends_with('A'));
}

// ---------------------------------------------------------------- 4. 巨大入力

#[test]
fn huge_ascii_run_is_bounded_and_deterministic() {
    let (tok, _b, _sp) = bpe_tokenizer();
    let input = "a".repeat(64 * 1024);
    let t0 = std::time::Instant::now();
    let ids = tok.encode(&input).unwrap();
    let out = tok.decode(&ids).unwrap();
    let elapsed = t0.elapsed();
    assert_eq!(out, input);
    // 各トークンは 1 バイト以上を覆うので、トークン数はバイト数を超えない。
    assert!(
        ids.len() <= input.len(),
        "ids {} > bytes {}",
        ids.len(),
        input.len()
    );
    assert!(!ids.is_empty());
    // 決定的 (同じ入力は同じ id 列)。
    assert_eq!(tok.encode(&input).unwrap(), ids);
    // 有界時間 (過度に遅い実装の回帰を検出するための緩い上限)。
    assert!(
        elapsed < std::time::Duration::from_secs(60),
        "64 KB encode+decode took {elapsed:?}"
    );
}

#[test]
fn huge_repeated_whitespace_and_symbols_roundtrip() {
    let (tok, _b, _sp) = bpe_tokenizer();
    let mut input = String::new();
    for _ in 0..4096 {
        input.push_str(" \t\n\r\0");
        input.push_str("!@#$%^&*()_+-=[]{}|;:'\",.<>/?\\`~");
    }
    let ids = tok.encode(&input).unwrap();
    assert_eq!(tok.decode(&ids).unwrap(), input);
    assert!(ids.len() <= input.len());
}

#[test]
fn huge_multibyte_run_roundtrip() {
    let (tok, _b, _sp) = bpe_tokenizer();
    let input = "日本語😀e\u{301}".repeat(4096);
    let ids = tok.encode(&input).unwrap();
    assert_eq!(tok.decode(&ids).unwrap(), input);
    assert!(ids.len() <= input.len());
}

// ---------------------------------------------------------------- 5. Engine E2E

fn msgs(text: &str) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".into(),
        content: text.into(),
    }]
}

#[derive(Debug)]
struct Run {
    streamed: String,
    steps: Vec<String>,
    stop_reason: StopReason,
    text: String,
}

/// コンパクト BPE 語彙で Engine を回し、差分とステップ累積を返す。
fn run_engine(tok: DennoTokenizer, script: &[u32], max_tokens: usize) -> Run {
    let model = ScriptModel::new(script.to_vec(), 1);
    let mut eng = Engine::from_parts(Box::new(model), tok, "bpe4224", None);
    let params = GenParams {
        max_tokens,
        temperature: Some(0.0),
        ..Default::default()
    };
    let mut sess = eng
        .begin_chat(None, &msgs("P"), &params)
        .expect("begin_chat");
    eng.install_session(&mut sess).expect("install_session");
    let mut streamed = String::new();
    let mut steps = Vec::new();
    let mut guard = 0;
    while !eng
        .step_chat(&mut sess, &mut |d| streamed.push_str(d))
        .expect("step_chat")
    {
        steps.push(streamed.clone());
        guard += 1;
        assert!(guard < 5000, "生成が停止しない (max_tokens={max_tokens})");
    }
    steps.push(streamed.clone());
    eng.release_session(&mut sess);
    let out = sess.into_output();
    assert_eq!(out.text, streamed, "ChatOutput.text と差分連結が食い違った");
    Run {
        streamed,
        steps,
        stop_reason: out.stop_reason,
        text: out.text,
    }
}

#[test]
fn engine_streaming_split_multibyte_end_to_end() {
    for full in ["日本語😀", "あ😀e\u{301}"] {
        let bytes = full.as_bytes();
        for cut in 1..=bytes.len() {
            let seq = &bytes[..cut];
            let (tok, ids_for, _pairs) = compact_bpe(&[seq]);
            let ids = &ids_for[0];
            let r = run_engine(tok, ids, seq.len());
            assert_eq!(
                r.stop_reason,
                StopReason::MaxTokens,
                "cut {cut} of {full:?}"
            );
            let want = expected_terminated(seq);
            assert_eq!(r.streamed, want, "cut {cut} of {full:?}");
            assert_eq!(r.text, want);
            // 未完成末尾は U+FFFD として漏れない。
            assert!(
                !r.streamed.contains('\u{FFFD}'),
                "U+FFFD leaked at cut {cut} of {full:?}"
            );
            // 各ステップは最終テキストの接頭辞で単調。
            let mut prev = 0usize;
            for (k, s) in r.steps.iter().enumerate() {
                assert!(
                    want.starts_with(s.as_str()),
                    "step {k} not a prefix ({full:?})"
                );
                assert!(s.len() >= prev, "step {k} shrank");
                prev = s.len();
            }
        }
    }
}

#[test]
fn engine_streaming_invalid_orphans_bounded() {
    // 不正バイト混在: lossy で U+FFFD、panic せず、max_tokens で確実に停止する。
    let cases: Vec<Vec<u8>> = vec![
        vec![0xFF, b'A', 0x80, b'B'],
        vec![b'z', 0xF0, 0x9F],
        vec![0xE3, 0x28, 0xA1, b'!'],
    ];
    for seq in cases {
        let (tok, ids_for, _pairs) = compact_bpe(&[&seq]);
        let ids = &ids_for[0];
        let r = run_engine(tok, ids, seq.len());
        assert_eq!(r.stop_reason, StopReason::MaxTokens, "{seq:?}");
        // flush は末尾の未完成 UTF-8 列だけを落とし、不正バイトは U+FFFD で残す。
        let want = expected_terminated(&seq);
        assert_eq!(r.streamed, want, "{seq:?}");
        assert_eq!(r.text, want);
    }
}

#[test]
fn engine_streaming_long_invalid_run_does_not_hang() {
    // 40 個の孤立 0xFF (ScriptModel の context 64 とプロンプト長に収める)。
    // holdback は生成長で有界、flush で全量が U+FFFD として解放される。
    let n = 40usize;
    let seq = vec![0xFFu8; n];
    let (tok, ids_for, _pairs) = compact_bpe(&[&seq]);
    let ids = &ids_for[0];
    let r = run_engine(tok, ids, n);
    assert_eq!(r.stop_reason, StopReason::MaxTokens);
    assert_eq!(r.streamed.chars().filter(|c| *c == '\u{FFFD}').count(), n);
    assert_eq!(r.text, r.streamed);
    // 生成中は保留され、途中の累積は空のまま (不正バイトだけでは確定しない)。
    // 最後の要素だけが終了時 flush 後の全量。
    let (last, mid) = r.steps.split_last().unwrap();
    assert!(
        mid.iter().all(|s| s.is_empty()),
        "mid steps should stay empty: {:?}",
        mid
    );
    assert_eq!(last.chars().filter(|c| *c == '\u{FFFD}').count(), n);
}
