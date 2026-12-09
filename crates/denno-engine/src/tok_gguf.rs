//! P-MOE-F6: GGUF のメタデータから GPT-2 系 BPE のトークナイザを組み立てる。
//!
//! 配布物が GGUF だけで HF の `tokenizer.json` が無いモデルでもプロンプトを組める
//! ようにする経路。`tokenizer.ggml.*` (語彙 / マージ / 特殊トークン種別 / pre /
//! chat_template) を読み、`tokenizers` クレートの `Tokenizer` を JSON 経由で構築する。
//!
//! 既存の `tokenizer.rs` (HF ディレクトリ前提) には手を入れない。`DennoTokenizer` と
//! 同じ minijinja 設定で chat_template を描画するが、描画できないテンプレートのために
//! 「テンプレート文字列から ChatML の固定断片を取り出して組み立てる」経路も持つ
//! (`ChatFragments`)。

use anyhow::{anyhow, bail, Context, Result};

use crate::gguf::{GgufFile, GgufValue};

/// Qwen 系 (qwen2 / qwen3 / qwen35) の事前分割。HF の tokenizer.json の
/// `pre_tokenizer.pretokenizers[0].pattern.Regex` と同一の文字列。
const QWEN_SPLIT_PATTERN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
);

// tokenizer.ggml.token_type の値 (gguf 仕様 / llama.cpp の llama_token_type)
const TT_UNKNOWN: u32 = 2;
const TT_CONTROL: u32 = 3;
const TT_USER_DEFINED: u32 = 4;

/// task 131: [`GgufTokenizer::splice_after_content`] の目印。
///
/// chat_template の `|trim` を通っても消えない非空白文字だけで作り、描画結果の
/// 中で位置が一意に決まるようにする (私用面の文字は通常の本文に出てこない)。
const SPLICE_MARK: &str = "\u{10FFF0}DENNO-SPLICE-131\u{10FFF1}";

/// GGUF メタデータから組んだトークナイザ。
pub struct GgufTokenizer {
    tok: tokenizers::Tokenizer,
    chat_template: Option<String>,
    bos: Option<u32>,
    eos: Option<u32>,
    /// task 141: control / user_defined の id (`tokenizer.ggml.token_type`)。
    /// [`GgufTokenizer::align_trimmed_prefix`] が「content の終わり」を判定するのに使う。
    special: std::collections::HashSet<u32>,
    /// task 4419: control / user_defined のトークン文字列 (長い順)。
    /// 本文にこの文字列が現れると、素の [`Self::encode`] では特殊 id になってしまう。
    special_strings: Vec<String>,
    /// task 4419: 特殊トークンを added_tokens から外したトークナイザ。
    /// 本文 (user / assistant / system / tool の content) だけをこれで符号化し、
    /// 本文中の `<|im_end|>` 等が制御 id にならないようにする。
    plain: Option<tokenizers::Tokenizer>,
}

impl GgufTokenizer {
    /// GGUF のメタデータから GPT-2 系 BPE の Tokenizer を組み立てる。
    pub fn from_gguf(f: &GgufFile) -> Result<Self> {
        let model = meta_str(f, "tokenizer.ggml.model")?;
        if model != "gpt2" {
            bail!("tokenizer.ggml.model = {model:?} は未対応 (gpt2 のみ)");
        }
        // pre は未知の値を既定に落とさない (分割規則が変わると id 列が変わるため)。
        let pre = meta_str(f, "tokenizer.ggml.pre")?;
        let pattern = match pre.as_str() {
            "qwen35" | "qwen2" | "qwen3" => QWEN_SPLIT_PATTERN,
            other => bail!("tokenizer.ggml.pre = {other:?} は未対応 (qwen35/qwen2/qwen3 のみ)"),
        };

        let tokens = meta_str_array(f, "tokenizer.ggml.tokens")?;
        let merges = meta_str_array(f, "tokenizer.ggml.merges")?;
        if tokens.is_empty() {
            bail!("tokenizer.ggml.tokens が空");
        }
        // task 5174: GGUF 文字列は lossy 復号 (`gguf::rd_string`) されるため、不正な
        // UTF-8 バイト列は U+FFFD に潰れて静かに受理されてしまう。対応する byte-level
        // BPE (gpt2 / qwen 系) のトークン文字列は ASCII (0x21..=0x7E) + Latin-1
        // (0xA1..=0xFF) + U+0100..=U+0143 の範囲に閉じるので、U+FFFD を含む語彙 /
        // マージは「元のバイト列が不正 UTF-8」だった証拠。静かに壊れた語彙で動かさず、
        // ロード時に fail-closed で拒否する (重複検出より前に置き、原因を名指しする)。
        if let Some((id, t)) = tokens
            .iter()
            .enumerate()
            .find(|(_, t)| t.contains('\u{FFFD}'))
        {
            bail!("語彙 id {id} のトークンが不正な UTF-8 バイト列 (U+FFFD に潰れた): {t:?}");
        }
        if let Some((i, m)) = merges
            .iter()
            .enumerate()
            .find(|(_, m)| m.contains('\u{FFFD}'))
        {
            bail!("merges[{i}] が不正な UTF-8 バイト列 (U+FFFD に潰れた): {m:?}");
        }

        // 語彙: トークン文字列 → id (GGUF の並び順が id)。重複は黙って上書きしない。
        let mut vocab = serde_json::Map::with_capacity(tokens.len());
        let mut seen: std::collections::HashMap<&str, usize> =
            std::collections::HashMap::with_capacity(tokens.len());
        for (id, t) in tokens.iter().enumerate() {
            if t.is_empty() {
                bail!("語彙 id {id} が空文字列");
            }
            if let Some(prev) = seen.insert(t.as_str(), id) {
                bail!("語彙に重複したトークン {t:?} (id {prev} と {id})");
            }
            vocab.insert(t.clone(), serde_json::json!(id));
        }

        // merges は "a b" 形式。空白で 2 分割する (piece 自体に空白は現れない:
        // byte-level BPE では空白は Ġ にエスケープされる)。
        let mut pairs: Vec<serde_json::Value> = Vec::with_capacity(merges.len());
        for (i, m) in merges.iter().enumerate() {
            let (a, b) = m
                .split_once(' ')
                .ok_or_else(|| anyhow!("merges[{i}] = {m:?} に空白区切りが無い"))?;
            if a.is_empty() || b.is_empty() {
                bail!("merges[{i}] = {m:?} の片側が空");
            }
            pairs.push(serde_json::json!([a, b]));
        }

        // 特殊トークン: control / user_defined を added_tokens として登録する。
        // normalized:false が要点 (特殊トークンが事前分割でバラされない)。
        let mut added: Vec<serde_json::Value> = Vec::new();
        let mut unk: Option<String> = None;
        let mut special: std::collections::HashSet<u32> = std::collections::HashSet::new();
        if let Some(v) = f.get("tokenizer.ggml.token_type") {
            let GgufValue::Arr(types) = v else {
                bail!("tokenizer.ggml.token_type が配列でない");
            };
            if types.len() != tokens.len() {
                bail!(
                    "tokenizer.ggml.token_type の要素数 {} が語彙数 {} と違う",
                    types.len(),
                    tokens.len()
                );
            }
            for (id, v) in types.iter().enumerate() {
                let ty = v
                    .as_u64()
                    .ok_or_else(|| anyhow!("token_type[{id}] が整数でない"))?
                    as u32;
                match ty {
                    TT_UNKNOWN => unk = Some(tokens[id].clone()),
                    TT_CONTROL | TT_USER_DEFINED => {
                        special.insert(id as u32);
                        added.push(serde_json::json!({
                            "id": id,
                            "content": tokens[id],
                            "single_word": false,
                            "lstrip": false,
                            "rstrip": false,
                            "normalized": false,
                            "special": true,
                        }))
                    }
                    _ => {}
                }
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
                        "pattern": {"Regex": pattern},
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
            // decoder も ByteLevel。tokenizers 0.21 の ByteLevel は add_prefix_space /
            // trim_offsets に serde 既定値を持たないため、decode では未使用でも
            // 3 フィールドを明示する (欠けると構築が落ちる)。
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false,
            },
            "model": {
                "type": "BPE",
                "vocab": serde_json::Value::Object(vocab),
                "merges": pairs,
                "unk_token": unk,
                "byte_fallback": true,
            },
        });
        let bytes = serde_json::to_vec(&tok_json)?;
        let tok = tokenizers::Tokenizer::from_bytes(&bytes)
            .map_err(|e| anyhow!("tokenizer の構築に失敗: {e}"))?;
        // task 4419: 本文保護用の plain トークナイザ (特殊 added_tokens を外したもの)。
        let (special_strings, plain) = crate::tokenizer::build_plain_tokenizer(&tok_json);

        let bos = meta_token_id(f, "tokenizer.ggml.bos_token_id", tokens.len())?;
        let eos = meta_token_id(f, "tokenizer.ggml.eos_token_id", tokens.len())?;
        let chat_template = f
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        Ok(Self {
            tok,
            chat_template,
            bos,
            eos,
            special,
            special_strings,
            plain,
        })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self
            .tok
            .encode(text, false)
            .map_err(|e| anyhow!("encode失敗: {e}"))?
            .get_ids()
            .to_vec())
    }

    /// task 4419: 本文を「特殊トークンを持たない」トークナイザで符号化する。
    ///
    /// `plain` が無い (特殊トークンが 1 個も無い語彙) ときは [`Self::encode`] と同じ。
    fn encode_plain(&self, text: &str) -> Result<Vec<u32>> {
        let tok = self.plain.as_ref().unwrap_or(&self.tok);
        Ok(tok
            .encode(text, false)
            .map_err(|e| anyhow!("encode失敗: {e}"))?
            .get_ids()
            .to_vec())
    }

    /// task 4419: 本文に特殊トークン文字列が含まれるか (保護が必要か)。
    fn needs_content_guard(&self, system: Option<&str>, contents: &[&str]) -> bool {
        if self.special_strings.is_empty() {
            return false;
        }
        system
            .map(|s| crate::tokenizer::contains_special(s, &self.special_strings))
            .unwrap_or(false)
            || contents
                .iter()
                .any(|c| crate::tokenizer::contains_special(c, &self.special_strings))
    }

    /// task 5084: 本文単体ではなく本文の連結境界で特殊トークン文字列が生成されて
    /// いないかを判定する (HF 経路の同名処理と同一規則)。
    fn boundary_formed_special(
        &self,
        rendered: &str,
        system: Option<&str>,
        messages: &[(String, String)],
        tools: Option<&serde_json::Value>,
        enable_thinking: bool,
    ) -> bool {
        if self.special_strings.is_empty()
            || !crate::tokenizer::contains_special(rendered, &self.special_strings)
        {
            return false;
        }
        let blank = self.render_blank_messages(system, messages, tools, enable_thinking);
        let mut contents: Vec<&str> = Vec::with_capacity(messages.len() + 1);
        if let Some(s) = system {
            contents.push(s);
        }
        contents.extend(messages.iter().map(|(_, t)| t.as_str()));
        crate::tokenizer::special_formed_across_boundary(
            rendered,
            &contents,
            &self.special_strings,
            blank.as_deref(),
        )
    }

    /// task 5084: 各本文を 1 文字のプレースホルダ (`U+E000`) に置換して描画した
    /// 「テンプレート由来の特殊文字列だけ」の版 (minijinja 描画のみ)。
    fn render_blank_messages(
        &self,
        system: Option<&str>,
        messages: &[(String, String)],
        tools: Option<&serde_json::Value>,
        enable_thinking: bool,
    ) -> Option<String> {
        const PH: &str = "\u{E000}";
        let blank_sys = system.map(|s| {
            if s.is_empty() {
                String::new()
            } else {
                PH.to_string()
            }
        });
        let blank: Vec<(String, String)> = messages
            .iter()
            .map(|(r, _)| (r.clone(), PH.to_string()))
            .collect();
        self.render_messages(blank_sys.as_deref(), &blank, tools, enable_thinking)
    }

    /// task 4419: 保護対象の本文を囲む一意なマーカー列。
    ///
    /// 本文・テンプレートに現れない私用領域の文字列を作る (衝突したら nonce を進める)。
    /// 戻り値は (starts, ends, system を囲むか, 各メッセージを囲むか)。
    fn guard_markers(
        &self,
        system: Option<&str>,
        contents: &[&str],
    ) -> Result<(Vec<String>, Vec<String>, bool, Vec<bool>)> {
        let sys_wrapped = system
            .map(|s| crate::tokenizer::contains_special(s, &self.special_strings))
            .unwrap_or(false);
        let msg_wrapped: Vec<bool> = contents
            .iter()
            .map(|c| crate::tokenizer::contains_special(c, &self.special_strings))
            .collect();
        let mut nonce = 0u32;
        loop {
            let base = format!("\u{E000}DENNO4419{nonce}\u{E001}");
            let collision = system.map(|s| s.contains(&base)).unwrap_or(false)
                || contents.iter().any(|c| c.contains(&base))
                || self
                    .chat_template
                    .as_deref()
                    .map(|t| t.contains(&base))
                    .unwrap_or(false);
            if !collision {
                let n = contents.len();
                let mut starts = Vec::with_capacity(n + 1);
                let mut ends = Vec::with_capacity(n + 1);
                for i in 0..=n {
                    starts.push(format!("{base}S{i}\u{E002}"));
                    ends.push(format!("{base}E{i}\u{E002}"));
                }
                return Ok((starts, ends, sys_wrapped, msg_wrapped));
            }
            nonce += 1;
            if nonce > 10_000 {
                bail!("本文マーカーの衝突を解消できません");
            }
        }
    }

    /// task 4419: マーカー付きで描画した文字列を、マーカーの外 = テンプレート断片
    /// (特殊トークンを通常照合) / マーカーの内 = 本文 ([`Self::encode_plain`]) に
    /// 分割して連結する。
    fn split_marked(
        &self,
        marked: &str,
        starts: &[String],
        ends: &[String],
        sys_wrapped: bool,
        msg_wrapped: &[bool],
    ) -> Result<Vec<u32>> {
        let mut ids: Vec<u32> = Vec::new();
        let mut pos = 0usize;
        loop {
            let mut best: Option<(usize, usize)> = None;
            for i in 0..starts.len() {
                if !(i == 0 && !sys_wrapped) && !(i > 0 && !msg_wrapped[i - 1]) {
                    if let Some(f) = marked[pos..].find(starts[i].as_str()) {
                        let at = pos + f;
                        if best.map(|(b, _)| at < b).unwrap_or(true) {
                            best = Some((at, i));
                        }
                    }
                }
            }
            match best {
                None => {
                    if pos < marked.len() {
                        ids.extend(self.encode(&marked[pos..])?);
                    }
                    return Ok(ids);
                }
                Some((at, i)) => {
                    if at > pos {
                        ids.extend(self.encode(&marked[pos..at])?);
                    }
                    let region_start = at + starts[i].len();
                    let Some(fe) = marked[region_start..].find(ends[i].as_str()) else {
                        bail!("本文マーカーが閉じていません (task 4419)");
                    };
                    let region_end = region_start + fe;
                    ids.extend(self.encode_plain(&marked[region_start..region_end])?);
                    pos = region_end + ends[i].len();
                }
            }
        }
    }

    /// task 4419: 本文に特殊トークン文字列を含むメッセージ列を、マーカー経由で
    /// 描画して保護符号化する。描画に失敗したら fail-closed (素の encode に
    /// 落ちて特殊 id が漏れるより Err にする)。
    fn encode_messages_guarded(
        &self,
        system: Option<&str>,
        messages: &[(String, String)],
        tools: Option<&serde_json::Value>,
        enable_thinking: bool,
    ) -> Result<Vec<u32>> {
        if self.plain.is_none() {
            bail!("本文の制御トークン保護トークナイザを構築できません");
        }
        let contents: Vec<&str> = messages.iter().map(|(_, t)| t.as_str()).collect();
        let (starts, ends, _sys_wrapped, _msg_wrapped) = self.guard_markers(system, &contents)?;
        // task 5084: 保護経路では本文を **すべて** マーカーで囲む (境界連結での
        // 特殊文字列生成を防ぐ。HF 経路と同一)。
        let sys_wrapped = system.map(|s| !s.is_empty()).unwrap_or(false);
        let msg_wrapped = vec![true; messages.len()];
        let wrapped_system = match system {
            Some(s) if sys_wrapped => Some(format!("{}{}{}", starts[0], s, ends[0])),
            other => other.map(|s| s.to_string()),
        };
        let wrapped: Vec<(String, String)> = messages
            .iter()
            .enumerate()
            .map(|(i, (r, t))| {
                let t = if msg_wrapped[i] {
                    format!("{}{}{}", starts[i + 1], t, ends[i + 1])
                } else {
                    t.clone()
                };
                (r.clone(), t)
            })
            .collect();
        let Some(marked) =
            self.render_messages(wrapped_system.as_deref(), &wrapped, tools, enable_thinking)
        else {
            bail!("本文の制御トークン保護のための描画に失敗 (task 4419, fail-closed)");
        };
        self.split_marked(&marked, &starts, &ends, sys_wrapped, &msg_wrapped)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tok
            .decode(ids, true)
            .map_err(|e| anyhow!("decode失敗: {e}"))
    }

    /// 1 ターンの user メッセージを chat_template で展開してトークン列にする。
    ///
    /// `system` は空文字列なら付かない。テンプレートが無い場合は推測で組み立てず
    /// エラーにする。描画はまず minijinja (`DennoTokenizer` と同じ設定) で試し、
    /// 失敗したときだけテンプレート文字列から取り出した固定断片で組み立てる。
    ///
    /// `enable_thinking` は false を渡す (1 ターンの素の user → assistant 形状を
    /// 得るため。テンプレートが思考の指示文を system ブロックとして自動挿入するのを
    /// 避ける)。テンプレートがこの変数を持たなければ無視される。
    ///
    /// task 4419: user / system 本文に `<|im_end|>` 等の特殊トークン文字列が
    /// 含まれるときは、本文だけを plain トークナイザで符号化する (制御 id への
    /// 注入を防ぐ)。含まれないときは従来どおり描画結果をそのまま符号化する。
    pub fn encode_chat(&self, system: Option<&str>, user: &str) -> Result<Vec<u32>> {
        let text = self.render_chat(system, user)?;
        // task 5084: 本文単体に特殊文字列が無くても、本文の連結境界 (テンプレート
        // 断片との境界を含む) で生成されることがある。描画結果にテンプレート由来を
        // 超える出現があれば保護経路に入る。
        let per_content = self.needs_content_guard(system, &[user]);
        let needs = per_content || {
            let messages = [("user".to_string(), user.to_string())];
            self.boundary_formed_special(&text, system, &messages, None, false)
        };
        if !needs {
            return self.encode(&text);
        }
        if self.plain.is_none() {
            bail!("本文の制御トークン保護トークナイザを構築できません");
        }
        let (starts, ends, _sw, _mw) = self.guard_markers(system, &[user])?;
        // task 5084: 保護経路では本文をすべてマーカーで囲む。
        let sys_wrapped = system.map(|s| !s.is_empty()).unwrap_or(false);
        let msg_wrapped = vec![true; 1];
        let wrapped_system = match system {
            Some(s) if sys_wrapped => Some(format!("{}{}{}", starts[0], s, ends[0])),
            other => other.map(|s| s.to_string()),
        };
        let wrapped_user = format!("{}{}{}", starts[1], user, ends[1]);
        let marked = self.render_chat(wrapped_system.as_deref(), &wrapped_user)?;
        self.split_marked(&marked, &starts, &ends, sys_wrapped, &msg_wrapped)
    }

    /// chat_template を描画してプロンプト文字列にする。
    fn render_chat(&self, system: Option<&str>, user: &str) -> Result<String> {
        let Some(tpl) = &self.chat_template else {
            bail!("tokenizer.chat_template が無いのでチャットを組めない");
        };
        if let Some(s) = self.render_with_minijinja(tpl, system, user) {
            return Ok(s);
        }
        let frags = ChatFragments::extract(tpl)?;
        Ok(frags.render(system, user))
    }

    /// minijinja による描画。失敗/空出力なら None (呼び出し側が断片組み立てへ落ちる)。
    fn render_with_minijinja(&self, tpl: &str, system: Option<&str>, user: &str) -> Option<String> {
        let mut msgs: Vec<serde_json::Value> = Vec::new();
        if let Some(sys) = system {
            if !sys.is_empty() {
                msgs.push(serde_json::json!({"role": "system", "content": sys}));
            }
        }
        msgs.push(serde_json::json!({"role": "user", "content": user}));

        let token_str = |id: Option<u32>| -> serde_json::Value {
            id.and_then(|i| self.tok.id_to_token(i))
                .map(serde_json::Value::from)
                .unwrap_or(serde_json::Value::Null)
        };
        let ctx = serde_json::json!({
            "messages": msgs,
            "add_generation_prompt": true,
            "bos_token": token_str(self.bos),
            "eos_token": token_str(self.eos),
            "pad_token": serde_json::Value::Null,
            "tools": serde_json::Value::Null,
            "enable_thinking": false,
        });

        let env = crate::tokenizer::chat_template_env();
        match env.render_str(tpl, ctx) {
            Ok(s) if !s.is_empty() => Some(s),
            Ok(_) => None,
            Err(e) => {
                tracing::warn!("chat_template の描画に失敗、固定断片で組み立てる: {e}");
                None
            }
        }
    }

    /// メッセージ列を chat_template で描画してトークン列にする (多ターン用)。
    ///
    /// `messages` は `(role, text)` の古い順。`tools` は HF の tools 配列
    /// (無ければ `None`)。描画に失敗したら system と最後の user だけで組む
    /// ([`Self::encode_chat`]) に落ちる。
    pub fn encode_messages(
        &self,
        system: Option<&str>,
        messages: &[(String, String)],
        tools: Option<&serde_json::Value>,
        enable_thinking: bool,
    ) -> Result<Vec<u32>> {
        Ok(self
            .encode_messages_ex(system, messages, tools, enable_thinking)?
            .0)
    }

    /// [`Self::encode_messages`] の「描画経路を使ったか」付き版。
    ///
    /// 戻り値の bool は、プロンプト文字列が [`Self::render_messages`] の
    /// 結果と一致するか (= chat_template の描画に成功したか)。false のときは
    /// 1 ターン形 ([`Self::encode_chat`]) へ落ちており、メッセージ列を
    /// そのまま描画した文字列とは対応しない。task 131 の splice はこの
    /// 区別が要る (キャッシュ済みトークンが描画結果と対応している前提を
    /// 置けるかどうか)。
    pub fn encode_messages_ex(
        &self,
        system: Option<&str>,
        messages: &[(String, String)],
        tools: Option<&serde_json::Value>,
        enable_thinking: bool,
    ) -> Result<(Vec<u32>, bool)> {
        if let Some(s) = self.render_messages(system, messages, tools, enable_thinking) {
            // task 4419: 本文に特殊トークン文字列が無ければ従来経路とビット同一。
            let contents: Vec<&str> = messages.iter().map(|(_, t)| t.as_str()).collect();
            // task 5084: 本文単体に無くても連結境界で特殊文字列が生成されることが
            // あるため、描画結果にテンプレート由来を超える出現があれば保護する。
            let needs = self.needs_content_guard(system, &contents)
                || self.boundary_formed_special(&s, system, messages, tools, enable_thinking);
            if !needs {
                return Ok((self.encode(&s)?, true));
            }
            let ids = self.encode_messages_guarded(system, messages, tools, enable_thinking)?;
            return Ok((ids, true));
        }
        let last = messages
            .iter()
            .rev()
            .find(|(r, _)| r == "user")
            .map(|(_, t)| t.as_str())
            .unwrap_or("");
        Ok((self.encode_chat(system, last)?, false))
    }

    /// メッセージ列を chat_template で描画した文字列 (minijinja)。
    ///
    /// テンプレートが無い / 描画に失敗 / 空出力なら `None`。トークン化はしない
    /// (呼び出し側が部分文字列だけを encode できるようにするため。task 131)。
    pub fn render_messages(
        &self,
        system: Option<&str>,
        messages: &[(String, String)],
        tools: Option<&serde_json::Value>,
        enable_thinking: bool,
    ) -> Option<String> {
        let tpl = self.chat_template.as_ref()?;
        let mut msgs: Vec<serde_json::Value> = Vec::new();
        if let Some(sys) = system {
            if !sys.is_empty() {
                msgs.push(serde_json::json!({"role": "system", "content": sys}));
            }
        }
        for (role, text) in messages {
            msgs.push(serde_json::json!({"role": role, "content": text}));
        }
        let token_str = |id: Option<u32>| -> serde_json::Value {
            id.and_then(|i| self.tok.id_to_token(i))
                .map(serde_json::Value::from)
                .unwrap_or(serde_json::Value::Null)
        };
        let ctx = serde_json::json!({
            "messages": msgs,
            "add_generation_prompt": true,
            "bos_token": token_str(self.bos),
            "eos_token": token_str(self.eos),
            "pad_token": serde_json::Value::Null,
            "tools": tools.cloned().unwrap_or(serde_json::Value::Null),
            "enable_thinking": enable_thinking,
        });
        let env = crate::tokenizer::chat_template_env();
        match env.render_str(tpl, ctx) {
            Ok(s) if !s.is_empty() => Some(s),
            Ok(_) => None,
            Err(e) => {
                tracing::warn!("chat_template の描画に失敗、1 ターンに落とす: {e}");
                None
            }
        }
    }

    /// task 131: `messages[n]` の content を sentinel に差し替えて描画し、
    /// sentinel より後ろだけをトークン化して `cached` の後ろに継ぐ。
    ///
    /// テンプレートは assistant の content を `|trim` することが多く、生成
    /// テキストの末尾/先頭の空白は再描画で落ちる。落ちたぶんだけ
    /// 「前回食ったトークン列」と次ターンのプロンプトがずれて prefix cache が
    /// 効かなくなる。ここでは落ちた分を `cached` (= 前回食った列) のまま残し、
    /// content より後ろ (`<|im_end|>` 以降) だけを新しく食う。
    ///
    /// `cached` の文字列が `messages[..n]` の描画結果と対応していることは
    /// 呼び出し側が保証する。`n` が範囲外・描画失敗・sentinel が一意でない
    /// ときは `None` (呼び出し側は full prefill に落ちる)。
    pub fn splice_after_content(
        &self,
        system: Option<&str>,
        messages: &[(String, String)],
        tools: Option<&serde_json::Value>,
        enable_thinking: bool,
        n: usize,
        cached: &[u32],
    ) -> Result<Option<Vec<u32>>> {
        if n >= messages.len() {
            return Ok(None);
        }
        let mut msgs = messages.to_vec();
        msgs[n].1 = SPLICE_MARK.to_string();
        let Some(rendered) = self.render_messages(system, &msgs, tools, enable_thinking) else {
            return Ok(None);
        };
        let Some(pos) = rendered.find(SPLICE_MARK) else {
            return Ok(None);
        };
        let post = &rendered[pos + SPLICE_MARK.len()..];
        if post.contains(SPLICE_MARK) {
            return Ok(None);
        }
        let suffix = self
            .encode(post)
            .context("splice の後続をトークン化できない")?;
        let mut p = Vec::with_capacity(cached.len() + suffix.len());
        p.extend_from_slice(cached);
        p.extend_from_slice(&suffix);
        Ok(Some(p))
    }

    /// task 141: 描画済みプロンプト `prompt` をキャッシュ済みトークン列 `cached` に
    /// 整列し、食い残しの開始位置 `i` を返す (`cached` はそのまま前置きに残す)。
    ///
    /// task 131 の [`Self::splice_after_content`] は「最後に返した assistant の直後」
    /// しか継げなかった。テンプレートは assistant の content を毎ターン `|trim`
    /// するので、一度 splice したキャッシュは古い assistant の末尾空白を抱えた
    /// ままになり、次の描画とはその位置でずれる (本番 4 ターン目の
    /// `lcp=443 cached_tok=220(" ") prompt_tok=<|im_end|>`)。ここでは描画済みの
    /// トークン列そのものを突き合わせ、**キャッシュ側にだけ残っている空白トークン**
    /// を吸収して先へ進む。吸収するのは
    ///
    /// - 空白だけに復号できるトークン (特殊トークンは `decode` が空なので不可)
    /// - その連続の直後が特殊トークン (= メッセージ content の終わり) のとき
    ///
    /// に限る。テンプレートの `|trim` が落とすのは content の端の空白だけなので、
    /// これ以外の不一致 (本文の変更・別の会話) は必ず `None` になる。
    ///
    /// 戻り値は「食う」開始位置 (`prompt[i..]` をキャッシュの後ろに継ぐ)。
    /// 食うものが無い形 (プロンプトがキャッシュ以下) は `None`。
    pub fn align_trimmed_prefix(&self, cached: &[u32], prompt: &[u32]) -> Option<usize> {
        let mut j = 0usize;
        let mut i = 0usize;
        while j < cached.len() {
            if i < prompt.len() && cached[j] == prompt[i] {
                j += 1;
                i += 1;
                continue;
            }
            // 食い違い: キャッシュ側の空白連続を吸収できるか。吸収した直後に
            // 来るのが content の終端 (特殊トークン) のときだけ許す。連続が
            // キャッシュの末尾まで続く場合は、描画側の次のトークンが終端。
            let start = j;
            while j < cached.len() && self.is_blank_token(cached[j]) {
                j += 1;
            }
            let next = cached.get(j).or_else(|| prompt.get(i));
            let run = j - start;
            if run == 0 || !next.is_some_and(|&t| self.is_special_token(t)) {
                return None;
            }
        }
        if i < prompt.len() {
            Some(i)
        } else {
            // 完全一致 (食うものが無い) だけ許す。プロンプトが短くなった形は不可。
            (prompt.len() == cached.len()).then_some(i)
        }
    }

    /// task 141: トークン 1 個が空白だけに復号できるか。
    ///
    /// 特殊トークン (`<|im_end|>` など) は `decode` が空文字列を返すので false。
    /// 単体で UTF-8 にならないバイトトークンも false (吸収しない)。
    fn is_blank_token(&self, id: u32) -> bool {
        match self.decode(&[id]) {
            Ok(s) => !s.is_empty() && s.chars().all(char::is_whitespace),
            Err(_) => false,
        }
    }

    /// task 141: control / user_defined のトークンか (`<|im_end|>` など)。
    fn is_special_token(&self, id: u32) -> bool {
        self.special.contains(&id)
    }

    pub fn eos(&self) -> Option<u32> {
        self.eos
    }

    /// トークン 1 個の語彙上の文字列 (特殊トークンもそのまま返す)。
    ///
    /// 診断ログ用 (task 131 の `[flash] prefix miss:` の 1 行)。
    pub fn token_text(&self, id: u32) -> Option<String> {
        self.tok.id_to_token(id)
    }

    pub fn bos(&self) -> Option<u32> {
        self.bos
    }

    /// GGUF の chat_template (生の Jinja 文字列)。
    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }

    /// 語彙数 (added tokens 込み)。
    pub fn vocab_size(&self) -> usize {
        self.tok.get_vocab_size(true)
    }
}

fn meta_str(f: &GgufFile, key: &str) -> Result<String> {
    let v = f
        .get(key)
        .ok_or_else(|| anyhow!("メタデータ {key} が無い"))?;
    v.as_str()
        .map(|s| s.to_string())
        .ok_or_else(|| anyhow!("メタデータ {key} が文字列でない"))
}

fn meta_str_array(f: &GgufFile, key: &str) -> Result<Vec<String>> {
    let v = f
        .get(key)
        .ok_or_else(|| anyhow!("メタデータ {key} が無い"))?;
    let GgufValue::Arr(items) = v else {
        return Err(anyhow!("メタデータ {key} が配列でない"));
    };
    let mut out = Vec::with_capacity(items.len());
    for (i, it) in items.iter().enumerate() {
        out.push(
            it.as_str()
                .ok_or_else(|| anyhow!("{key}[{i}] が文字列でない"))?
                .to_string(),
        );
    }
    Ok(out)
}

fn meta_token_id(f: &GgufFile, key: &str, n_vocab: usize) -> Result<Option<u32>> {
    let Some(v) = f.get(key) else { return Ok(None) };
    let Some(raw) = v.as_u64() else {
        bail!("メタデータ {key} が整数でない");
    };
    if raw >= n_vocab as u64 {
        bail!("メタデータ {key} = {raw} が語彙数 {n_vocab} の外");
    }
    Ok(Some(raw as u32))
}

/// chat_template から取り出した ChatML の固定断片。
///
/// テンプレート文字列をハードコードせず、GGUF から読んだ Jinja 文字列中の
/// 文字列リテラルから「開始マーカー / ロール名との区切り / 終了ブロック」を拾う。
struct ChatFragments {
    /// 例: `<|im_start|>`
    start: String,
    /// ロール名の後ろに付く区切り。例: `"\n"`
    sep: String,
    /// 1 ブロックを閉じる断片 (末尾の区切り込み)。例: `"<|im_end|>\n"`
    end_block: String,
}

impl ChatFragments {
    fn extract(tpl: &str) -> Result<Self> {
        let lits = jinja_string_literals(tpl);

        // 1) 「開始マーカー + ロール名 + 区切り」の形のリテラルから start と sep を取る。
        let mut start_sep: Option<(String, String)> = None;
        'outer: for lit in &lits {
            for role in ["system", "assistant", "user"] {
                let Some(i) = lit.find(role) else { continue };
                let head = &lit[..i];
                let Some(m) = special_marker(head) else {
                    continue;
                };
                if head != m {
                    continue; // マーカーの前に別の文字が付いている断片は使わない
                }
                start_sep = Some((m.to_string(), lit[i + role.len()..].to_string()));
                break 'outer;
            }
        }
        let (start, sep) = start_sep.ok_or_else(|| {
            anyhow!("chat_template から「開始マーカー + ロール名 + 区切り」を取れない")
        })?;

        // 2) 終了マーカー: start 以外で最も多く現れるマーカー。
        let mut counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        for lit in &lits {
            let mut rest = lit.as_str();
            while let Some(m) = special_marker(rest) {
                if m != start {
                    *counts.entry(m.to_string()).or_default() += 1;
                }
                rest = &rest[m.len()..];
                if rest.is_empty() {
                    break;
                }
            }
        }
        let end_marker = counts
            .iter()
            .max_by_key(|(_, &n)| n)
            .map(|(m, _)| m.clone())
            .ok_or_else(|| anyhow!("chat_template から終了マーカーを取れない"))?;

        // 3) 終了ブロック: 終了マーカーで始まり、区切りまで含むリテラルを優先する。
        let mut end_block = end_marker.clone();
        for lit in &lits {
            if special_marker(lit) == Some(end_marker.as_str()) && lit.len() > end_marker.len() {
                end_block = lit.clone();
                if lit[end_marker.len()..] == sep {
                    break;
                }
            }
        }

        Ok(Self {
            start,
            sep,
            end_block,
        })
    }

    fn render(&self, system: Option<&str>, user: &str) -> String {
        let mut s = String::new();
        if let Some(sys) = system {
            if !sys.is_empty() {
                s.push_str(&self.start);
                s.push_str("system");
                s.push_str(&self.sep);
                s.push_str(sys);
                s.push_str(&self.end_block);
            }
        }
        s.push_str(&self.start);
        s.push_str("user");
        s.push_str(&self.sep);
        s.push_str(user);
        s.push_str(&self.end_block);
        s.push_str(&self.start);
        s.push_str("assistant");
        s.push_str(&self.sep);
        s
    }
}

/// 文字列の先頭が `<|...|>` 形式のマーカーならその部分を返す。
fn special_marker(s: &str) -> Option<&str> {
    let rest = s.strip_prefix("<|")?;
    let end = rest.find("|>")?;
    Some(&s[..2 + end + 2])
}

/// Jinja テンプレート中の文字列リテラルを順に取り出す (エスケープを解釈する)。
/// `{# ... #}` のコメントは飛ばす。テンプレートの意味解析はしない — 断片拾い専用。
fn jinja_string_literals(tpl: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut it = tpl.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        if c == '{' && tpl[i..].starts_with("{#") {
            // コメント終端まで読み飛ばす
            if let Some(rel) = tpl[i + 2..].find("#}") {
                let target = i + 2 + rel + 2;
                while let Some(&(k, _)) = it.peek() {
                    if k < target {
                        it.next();
                    } else {
                        break;
                    }
                }
            }
            continue;
        }
        if c != '\'' && c != '"' {
            continue;
        }
        let quote = c;
        let mut s = String::new();
        while let Some((_, c2)) = it.next() {
            if c2 == '\\' {
                match it.next() {
                    Some((_, 'n')) => s.push('\n'),
                    Some((_, 't')) => s.push('\t'),
                    Some((_, 'r')) => s.push('\r'),
                    Some((_, '\\')) => s.push('\\'),
                    Some((_, '\'')) => s.push('\''),
                    Some((_, '"')) => s.push('"'),
                    Some((_, other)) => {
                        s.push('\\');
                        s.push(other);
                    }
                    None => break,
                }
            } else if c2 == quote {
                break;
            } else {
                s.push(c2);
            }
        }
        out.push(s);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literals_are_extracted_with_escapes() {
        let tpl = "{# 'ignored' #}{{- '<|im_start|>system\\n' + 'x' }}{{ \"a\\tb\" }}";
        let lits = jinja_string_literals(tpl);
        assert_eq!(
            lits,
            vec![
                "<|im_start|>system\n".to_string(),
                "x".to_string(),
                "a\tb".to_string()
            ]
        );
    }

    #[test]
    fn fragments_are_taken_from_a_qwen_style_template() {
        // 実テンプレートと同じ構造の縮小版 (namespace / 条件分岐 / 文字列連結を含む)
        let tpl = concat!(
            "{%- set ns = namespace(n=0) %}",
            "{%- if tools %}{{- '<|im_start|>system\\n' }}{{- '<|im_end|>\\n' }}{%- endif %}",
            "{%- for m in messages %}",
            "{%- if m.role == \"user\" %}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>' + '\\n' }}",
            "{%- endif %}{%- endfor %}",
            "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}",
        );
        let f = ChatFragments::extract(tpl).unwrap();
        assert_eq!(f.start, "<|im_start|>");
        assert_eq!(f.sep, "\n");
        assert_eq!(f.end_block, "<|im_end|>\n");
        assert_eq!(
            f.render(Some("S"), "hi"),
            "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(
            f.render(None, "hi"),
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn fragments_without_role_literal_are_an_error() {
        let tpl = "{{ '<|im_start|>' + 'x' }}";
        assert!(ChatFragments::extract(tpl).is_err());
    }

    #[test]
    fn special_marker_detection() {
        assert_eq!(special_marker("<|im_end|>\n"), Some("<|im_end|>"));
        assert_eq!(special_marker("x<|im_end|>"), None);
        assert_eq!(special_marker("plain"), None);
    }
}
