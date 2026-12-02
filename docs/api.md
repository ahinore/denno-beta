# denno API 仕様(対応範囲)

機械可読の仕様は [`docs/openapi.yaml`](openapi.yaml) (OpenAPI 3.1)。
ルートと実装のドリフトは `crates/denno-server/tests/openapi_contract.rs` が落とす。
以下は各経路の意味とフィールド対応表(散文の一次資料)。

## ルート一覧 (実装との drift 検査の基準)

`crates/denno-server` のルータに登録されている全ルート。`代表ステータス` は
最小の正しいリクエストを投げたときに実際に返る値。
`crates/denno-server/tests/api_docs_drift_3106.rs` が、この表・ルータの
`.route(...)`・`docs/openapi.yaml` の 3 者をメソッド/パス/ステータスで突き合わせる。

| メソッド | パス | 代表ステータス | 認証 | 備考 |
| --- | --- | --- | --- | --- |
| GET | `/health` | 200 | 不要 | liveness |
| GET | `/ready` | 200 | 不要 | readiness (未準備は 503) |
| GET | `/metrics` | 200 | 不要 | Prometheus text |
| GET | `/v1/models` | 200 | 必要 | モデル一覧 |
| GET | `/v1/models/{id}` | 200 | 必要 | 未知 id は 404 |
| GET | `/v1/cache/stats` | 200 | 必要 | prefix cache 統計 |
| DELETE | `/v1/cache` | 200 | 必要 | prefix cache 全消去 |
| POST | `/v1/messages` | 200 | 必要 | Anthropic Messages |
| POST | `/v1/messages/count_tokens` | 200 | 必要 | トークン数見積り |
| POST | `/v1/chat/completions` | 200 | 必要 | OpenAI Chat |
| POST | `/v1/completions` | 200 | 必要 | OpenAI Completions |
| GET | `/api/tags` | 200 | 必要 | Ollama モデル一覧 |
| GET | `/api/version` | 200 | 必要 | Ollama バージョン |
| POST | `/api/chat` | 200 | 必要 | Ollama Chat |
| POST | `/api/generate` | 200 | 必要 | Ollama Generate |
| POST | `/api/show` | 200 | 必要 | Ollama show |
| GET | `/api/ps` | 200 | 必要 | Ollama ps |
| GET | `/v1/telemetry/ws` | 400 | 不要 | WS upgrade 無しは 400 |

「認証」は `--api-key` / `DENNO_API_KEYS` を設定した場合。`/health`・`/ready`・
`/metrics` はプローブとスクレイパがキーを持たないため常に不要。

## POST /v1/messages

Anthropic Messages API 互換。対応フィールド:

| フィールド | 対応 |
| --- | --- |
| `model` (必須) | serve 時の `--name` と一致が必要(不一致は 404 not_found_error)。`--name` 未指定時はモデルの repo 名 (例 `Qwen/Qwen2.5-0.5B-Instruct`) が既定値 |
| `max_tokens` (任意) | 生成上限。未指定時 1024 (s53) / 明示時は上限 4096 で clamp (s53)。`0` は「prefill のみ」として 0 のまま尊重。prompt+max_tokens が context 超過なら 400 |
| `max_completion_tokens` | s39: OpenAI chat completions 互換の別名。`max_tokens` 未指定時のみ使う (両方指定時は `max_tokens` 優先)。clamp・既定は同上 |
| `messages` (必須) | role は user/assistant。content は文字列 or `[{type:"text",...}]` |
| `system` | 文字列 or textブロック配列。ブロックの `cache_control` (P805) は受理して無視する |
| `temperature` | 0 で greedy |
| `top_p`, `top_k` | 対応 |
| `stop_sequences` | 生成テキスト中の最も早い出現で打ち切り |
| `repetition_penalty` | A2.5: HF 互換の反復ペナルティ (任意。未指定/1.0 = 無効) |
| `frequency_penalty` | s56: OpenAI 互換。文脈中の出現回数 × 係数を減算 (任意。未指定/0 = 無効)。詳細は §反復抑止 |
| `presence_penalty` | s56: OpenAI 互換。文脈に 1 回以上現れたトークンから係数を 1 回減算 (任意。未指定/0 = 無効)。詳細は §反復抑止 |
| `no_repeat_ngram_size` | s56: 既出 n-gram の続きを禁止 (任意。2〜1024。未指定 = 無効)。詳細は §反復抑止 |
| `stream` | true で SSE |
| `tools` | tool use 対応 (下記 §tool use)。空配列は tools 無しと同一 |
| `tool_choice` | `"auto"` / `"none"` / `"any"` / `{"type":"tool","name":"..."}`。既定 auto。tools 無しでの指定は 400 |
| `thinking` | s47/s52/s53c: `"off"` / `"brief"` / `"full"` の文字列、または Anthropic マップ `{"type":"enabled",...}` / `{"type":"disabled"}`。**どちらのマップも `off` 扱い** (s53c: 思考無効化のみ。`brief` の簡潔指示は注入されない)。`budget_tokens` 等の他フィールドは無視 (決定的)。**未指定 = `brief`**。未知の type や文字列/マップ以外は 400 (下記 §thinking 制御) |
| `metadata` 他 | 受け流す(パースのみ)。未知のフィールドは**拒否しない** (serde 既定 = 未知フィールド無視) |

レスポンス例(非ストリーミング):

```json
{
  "id": "msg_...",
  "type": "message",
  "role": "assistant",
  "model": "gpt2",
  "content": [{"type": "text", "text": "..."}],
  "stop_reason": "end_turn",
  "stop_sequence": null,
  "usage": {"input_tokens": 12, "output_tokens": 34,
            "cache_read_input_tokens": 0, "cache_creation_input_tokens": 12}
}
```

`stop_reason`: `end_turn` / `max_tokens` / `stop_sequence` / `tool_use`(tools 使用時)

`usage.cache_*` は P805: KV prefix cache の再利用量。`cache_read_input_tokens` は
prefill を省いた先頭トークン数、`cache_creation_input_tokens` は新規に prefill した
トークン数 (`input_tokens = cache_read + cache_creation`)。SSE では
`message_start.message.usage` に同じ 3 値が入る。

## トークン使用量の会計 (全 API スタイル共通)

同じ生成をどのスタイルで受けても、報告するトークン数は次の規則を満たす
(回帰テスト `crates/denno-server/tests/usage_counts_3829.rs` が固定):

- OpenAI の `usage` は `total_tokens = prompt_tokens + completion_tokens`。
  Anthropic / Ollama は total フィールドを持たない。
- `completion_tokens` / `output_tokens` / `eval_count` は **モデルが生成した
  トークン数**。EOS と stop 列のトークンも 1 回だけ数える。EOS / stop 列の
  文字列は本文に出ないため、本文のトークン数とはその分だけ違い得る
  (二重計上はしない)。
- Anthropic の `cache_read_input_tokens` は prefix 再利用長で、必ず
  `input_tokens` 以下。`cache_read_input_tokens + cache_creation_input_tokens =
  input_tokens`。OpenAI / Ollama の usage にキャッシュ内訳のフィールドは無い
  (再利用はメトリクス `denno_kv_cache_read_tokens_total` 側で見る)。
- 同じリクエストの最終ストリーム usage は非ストリーム usage と一致する。
  OpenAI は `stream_options.include_usage: true` の最終 usage chunk、
  Anthropic は `message_start` と `message_delta` のマージ、Ollama は最終
  NDJSON 行が対応する。
- クライアントが途中で切断したリクエストは完了扱いにせず、最終 usage を
  報告しない (切断後に usage chunk を作らない)。

## POST /v1/messages/count_tokens

P805: Anthropic 互換のトークン数見積り。生成と同じ正規化 (system / tools /
`thinking` の既定)・同じトークナイザで数え、**prefill も KV 消費もしない**。

リクエストは `/v1/messages` と同じ形 (`model` / `messages` 必須、`system` /
`tools` / `tool_choice` / `thinking` は任意)。`max_tokens` 等は無視される。

```json
{"input_tokens": 128}
```

値は同じ本文の `/v1/messages` が返す `usage.input_tokens` と一致する。
不正な本文は 400、未知モデルは 404。生成中でエンジンロックが 10 秒取れない
場合は 503 overloaded_error。

## POST /v1/chat/completions (OpenAI 互換)

P793: OpenAI Chat Completions API 互換の経路。`/v1/messages` と**同じ** Scheduler・
chat template・KV prefix cache・engine を通る (違うのはワイヤ形式だけ)。既定の
`thinking` も `/v1/messages` と同じ (`brief` = 思考無効 + 短答誘導文) なので、
同じ会話を両方へ投げると本文・usage は一致する。

| フィールド | 対応 |
| --- | --- |
| `model` (任意) | serve 時の `--name`。不一致は 404 (`error.type = invalid_request_error`)。空/未指定は受理 |
| `messages` (必須) | role は `system` / `developer` / `user` / `assistant` / `tool` / `function`。`system`・`developer` は system プロンプトへ、`tool`・`function` は `<tool_response>...</tool_response>` を包んだ user 発話として履歴へ織り込む。assistant の `tool_calls[]` は本文の後ろへ `<tool_call>` XML として連結 (`/v1/messages` の tool_use block と同一テキスト)。未知の role は 400 (`param = messages[i].role`)。空配列は 400 |
| `content` | 文字列 or content parts 配列 (`{"type":"text","text":...}` / `"input_text"`)。text 以外 (image_url 等) は無視。null は空文字。P2921: `DENNO_OPENAI_STRICT_CONTENT=1` のときは text 以外の part と空 parts 配列を 400 (`param = messages[i].content[j]`) で拒否する (既定 off) |
| `max_tokens` / `max_completion_tokens` | `max_tokens` 優先。未指定は 1024、明示は上限 4096 で clamp (どちらも `/v1/messages` と同一)。負値・型違い・i64 範囲外は 400 で `param` にフィールド名 (P3296) |
| `temperature` / `top_p` | 対応 (`--temperature-cap` のクランプも同一) |
| `stop` | 文字列 or 文字列配列 (空文字は無視) |
| `stream` | true で SSE |
| `stream_options.include_usage` | true で最終 usage chunk (choices が空の chunk) を追加 |
| `tools` / `tool_choice` | P797: OpenAI 形式 (`{"type":"function","function":{name,description,parameters}}`) を受理し、chat template の `tools` 変数へ渡す。`tool_choice` は `auto`/`none`/`required`/`{"type":"function","function":{"name":...}}` (詳細は下の「OpenAI tool calling」) |
| `response_format` | `{"type":"text"}` (無変換) / `{"type":"json_object"}` (JSON オブジェクトのみ返す指示を system へ追加) / `{"type":"json_schema", ...}` (P837: スキーマ指示。下の「Structured Outputs」)。それ以外の type は 400 (`param = response_format.type`) |
| `logprobs` / `top_logprobs` | P869: `true` で `choices[].logprobs.content[]` を生成トークンごとに埋める。`top_logprobs` は 0..=20 (範囲外・`logprobs` 無しでの指定は 400、`param = top_logprobs`)。語彙数を超える要求は語彙長で頭打ち。下の「logprobs / seed (P869)」 |
| `seed` | P869: サンプリング seed (任意の整数、負値も可)。同一 seed + 同一入力 + 同一温度なら出力系列が一致する。未指定は乱数 (従来と同じ) |
| その他 | 未知フィールドは無視 (serde 既定) |

応答 (非ストリーミング):

```json
{
  "id": "chatcmpl-1a2b...",
  "object": "chat.completion",
  "created": 1763900000,
  "model": "denno-test",
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "..."},
    "logprobs": null,
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 12, "completion_tokens": 34, "total_tokens": 46}
}
```

`finish_reason`: `stop` (`end_turn` / `stop_sequence`) / `length` (`max_tokens`) /
`tool_calls` (tool call を返したとき)。

### logprobs / seed (P869)

`logprobs: true` で `choices[0].logprobs` が `{content: [...], refusal: null}` になる。
`content[]` は生成トークン 1 個につき 1 要素で、EOS は含まない:

```json
{
  "content": [{
    "token": "Hello",
    "logprob": -0.1067,
    "bytes": [72, 101, 108, 108, 111],
    "top_logprobs": [
      {"token": "Hello", "logprob": -0.1067, "bytes": [72, 101, 108, 108, 111]},
      {"token": "Hi",    "logprob": -3.21,   "bytes": [72, 105]}
    ]
  }],
  "refusal": null
}
```

- `logprob` は **サンプル直前の logits** (反復抑止 / `tool_choice` マスク適用後、
  temperature 適用前) の log-softmax。`temperature` / `top_p` は掛けない
  (生のモデル分布。`/v1/messages` の数値経路には一切影響しない)
- `top_logprobs` は確率降順 (同値は token id 昇順) の上位 N 件
  (`logprobs: true` + `top_logprobs: N`、N は 0..=20)。件数は語彙長で頭打ち
- `bytes` はトークンの生バイト列 (byte-level BPE の分割トークンでも
  `token` の UTF-8 と一致する)
- `logprobs` 未指定 / `false` は `null` で、エンジン側も記録しない (追加コストゼロ)
- tool call を抽出した場合も `content[]` は **生成トークン列そのもの**
  (本文から除去した `<tool_call>` block の分も含む)
- ストリーミングでは content とは別の chunk で 1 トークンずつ流す
  (`delta: {}` + `logprobs.content` が 1 要素):

```
data: {...,"choices":[{"index":0,"delta":{},"logprobs":{"content":[{"token":"Hello","logprob":-0.1067,"bytes":[...],"top_logprobs":[...]}],"refusal":null},"finish_reason":null}]}
```

`seed` は OpenAI 互換の整数 (負値も 2 の補数として決定的に扱う)。同じ seed +
同じ入力 + 同じ temperature なら同じ出力系列になる (greedy は seed 不要で常に
決定論)。未指定は従来どおり乱数。

### OpenAI tool calling (P797)

`tools` を指定すると、モデル出力中の `<tool_call>` block を抽出して OpenAI 形式の
`tool_calls` として返す (`/v1/messages` の tool_use と同じ抽出器)。

非ストリーミング応答の `message`:

```json
{
  "role": "assistant",
  "content": "Checking.",
  "tool_calls": [{
    "id": "call_1a2b...",
    "type": "function",
    "function": {"name": "get_weather", "arguments": "{\"city\":\"Tokyo\"}"}
  }]
}
```

- `arguments` は JSON オブジェクトの **文字列** (`/v1/messages` の `input` と同じ値)
- block を除去した残りテキストは `content` に入る (残らなければ `null`)
- `finish_reason` は `tool_calls`

ストリーミングでは `delta.tool_calls` を OpenAI 仕様どおりに流す:

```
data: {...,"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_...","type":"function","function":{"name":"get_weather","arguments":""}}]},"finish_reason":null}]}
data: {...,"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\":\"Tokyo\"}"}}]},"finish_reason":null}]}
data: {...,"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}
```

`index` は tool call の通し番号 (0 始まり)。`id`/`type`/`function.name` は
その call の最初の chunk にだけ載り、`function.arguments` は増分だけを載せる
(クライアントは連結して JSON にする)。tool call を含むストリームでは
`finish_reason` が `tool_calls` になる。

- `tool_choice`: `auto` (既定) / `none` (モデルへ非公開・抽出もしない) /
  `required` (= `/v1/messages` の `any`。tool_call block までの拘束デコード) /
  `{"type":"function","function":{"name":"..."}}` (= `{"type":"tool","name":...}`)。
  未定義の名前は 400、`tools` 無しでの `tool_choice` は 400 (`param = tool_choice`)
- 履歴の `assistant.tool_calls[]` は `<tool_call>` XML、`role="tool"` の
  `content` は `<tool_response>` 包みでプロンプトへ入る (モデルから見ると
  `/v1/messages` の tool_use / tool_result と同じ形)。`arguments` が JSON
  オブジェクトの文字列でない履歴は 400 (`param = messages[i].tool_calls[j]`)
- `tool_call_id` は受理するが chat template は参照しない (対応検証はしない)

ストリーミング (`stream: true`)。`event:` 行は付けず `data:` 行だけを流し、
最後に `data: [DONE]` で終わる:

```
data: {"id":"chatcmpl-...","object":"chat.completion.chunk","created":...,"model":"denno-test","choices":[{"index":0,"delta":{"role":"assistant","content":""},"logprobs":null,"finish_reason":null}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk",...,"choices":[{"index":0,"delta":{"content":"..."},"logprobs":null,"finish_reason":null}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk",...,"choices":[{"index":0,"delta":{},"logprobs":null,"finish_reason":"stop"}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk",...,"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":34,"total_tokens":46}}

data: [DONE]
```

(usage chunk は `stream_options.include_usage: true` のときだけ。それ以外の chunk に
`usage` は入らない。) keep-alive は SSE コメント行 (`: ping`) で送るため、
`data:` を JSON として読むクライアントには見えない。生成中のクライアント切断は
scheduler の切断スイープで検知し、KV スロットを解放する (後続リクエストは通る)。

エラーは OpenAI 形式:

```json
{"error": {"message": "...", "type": "invalid_request_error", "param": "messages", "code": null}}
```

400 = リクエスト不正 (本文/role/messages)。404 = 未知モデル。503 = キュー溢れ。
500 = engine 側の失敗。

### Structured Outputs (`response_format: json_schema`, P837)

`response_format` に `json_schema` を渡すと、スキーマを検証したうえで
**スキーマ本文を system プロンプトへ埋め込んで** モデルに JSON を書かせる。

```json
{
  "model": "denno-test",
  "messages": [{"role": "user", "content": "Tokyo の天気は?"}],
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "weather",
      "description": "weather answer",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}, "temp_c": {"type": "number"}},
        "required": ["city", "temp_c"],
        "additionalProperties": false
      }
    }
  }
}
```

検証 (失敗は 400、`error.type = invalid_request_error`、
`error.param` は `response_format.json_schema`):

- `json_schema` はオブジェクト。`name` は必須・非空文字列。`description` は文字列。
  `strict` は真偽値。`schema` は必須で、JSON オブジェクトまたは真偽値。
- `schema` は 16 KiB 以内、ネストは 16 段以内。
- `$ref` は **常に 400** (参照解決の機構を持たず、解決せずに渡すと意味が変わるため)。
- `type` は `object` / `array` / `string` / `number` / `integer` / `boolean` / `null` の
  文字列のみ (型の配列形式は非対応)。

`strict: true` の追加制約 (満たさなければ **400**。黙って制約を捨てない):

- `oneOf` / `anyOf` / `allOf` / `not` / `if` / `then` / `else` /
  `patternProperties` / `$defs` / `definitions` / `prefixItems` /
  `unevaluatedProperties` / `unevaluatedItems` / `dependentSchemas` は非対応。
- `type: "object"` かつ `properties` を持つノードは `additionalProperties: false` と、
  全 property を列挙した `required` を要求する (OpenAI の strict と同じ規則)。

`strict` が false / 未指定なら上記キーワードは **受理して無視する**
(スキーマ JSON はそのままプロンプトへ渡るが、このサーバーは検査も保証もしない)。

**保証の範囲 (重要)**: この経路は **トークンレベルの拘束デコードを行わない**。
engine の拘束デコード (`toolmask.rs`) は `<tool_call>` XML スキャフォールド専用で、
任意の JSON Schema から許容トークン集合を組む機構は無い。したがって
「スキーマに適合した JSON が必ず出る」ことは保証しない — プロンプト指示と
リクエスト時のスキーマ検査までを行う。生成結果の再検証 (自動リトライ) もしない。
`json_object` / `text` の挙動は P797 から不変で、`/v1/messages` には影響しない。

## POST /v1/completions (OpenAI 旧 Completions, P837)

chat template を **通さない** raw prompt の続き生成。IDE の補完 / FIM や
評価ハーネスのように、役割ラベルを足したくないクライアント向け。
scheduler・KV prefix cache・サンプラ・usage の数え方は chat 経路と同一で、
違うのは「プロンプトの組み立て (テンプレート無し)」と「ワイヤ形式」だけ。

| フィールド | 対応 |
| --- | --- |
| `model` (任意) | serve 時の `--name`。不一致は 404 |
| `prompt` (必須) | 文字列 or 1 要素の文字列配列。空文字は 400。2 要素以上 (batch) は 400 (`param = prompt`)、トークン ID 配列は 400 (`param = prompt` / `prompt[0]`) |
| `max_tokens` / `max_completion_tokens` | `max_tokens` 優先。未指定は 1024、上限 4096 で clamp (chat と同じ)。負値・型違い・i64 範囲外は 400 で `param` にフィールド名 (P3296) |
| `temperature` / `top_p` | 対応 (`--temperature-cap` のクランプも同一) |
| `seed` | task 3016: chat と同じ整数 seed (負値も可)。同一 seed + 同一入力 + 同一 temperature で系列が一致。型違いは 400 (`param = seed`) |
| `stop` | 文字列 or 文字列配列 (空文字は無視)。打ち切った stop 列は `text` に含めない |
| `stream` | true で SSE |
| `stream_options.include_usage` | true で最終 usage chunk (choices が空) を追加 |
| `echo` | true なら `text` の先頭にプロンプト自身を付ける (SSE では最初の chunk) |
| その他 | 未知フィールドは無視 (serde 既定) |

非ストリーミング応答:

```json
{
  "id": "cmpl-1a2b3c4d5e6f7a8b9c0d1e2f",
  "object": "text_completion",
  "created": 1763900000,
  "model": "denno-test",
  "choices": [{
    "text": " ...",
    "index": 0,
    "logprobs": null,
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 12, "completion_tokens": 34, "total_tokens": 46}
}
```

`finish_reason` は `stop` (`end_turn` / `stop_sequence`) か `length` (`max_tokens`)。

SSE (`stream: true`)。`event:` 行は付けず `data:` 行だけを流し、最後に
`data: [DONE]` で終わる:

```
data: {"id":"cmpl-...","object":"text_completion","created":...,"model":"denno-test","choices":[{"text":" ...","index":0,"logprobs":null,"finish_reason":null}]}

data: {"id":"cmpl-...","object":"text_completion",...,"choices":[{"text":"","index":0,"logprobs":null,"finish_reason":"stop"}]}

data: [DONE]
```

(usage chunk は `stream_options.include_usage: true` のときだけ、最終 chunk の後ろに
`choices: []` で入る。`echo: true` のときはプロンプトが最初の chunk の `text` になる。)

エラーは chat 経路と同じ OpenAI 形式。400 = リクエスト不正 (prompt/model 以外の
型不正を含む)。404 = 未知モデル。503 = キュー溢れ。500 = engine 側の失敗。

## Ollama 互換 API (P841)

Open WebUI / Continue.dev / Zed / Obsidian Copilot などの Ollama クライアントが
base URL を差し替えるだけで繋がる facade。`/v1/messages` / `/v1/chat/completions` と
**同じ** Scheduler・chat template・KV prefix cache・切断 abort を通る (エンジン・
数値経路の変更は無い)。違うのはワイヤ形式だけ。

認証は他経路と同じ (`--api-key` 指定時は `x-api-key` か
`Authorization` ヘッダ (Bearer 形式) が必要)。

### GET /api/tags

```json
{"models": [{
  "name": "denno-test", "model": "denno-test",
  "modified_at": "2026-11-25T12:34:56Z", "size": 0,
  "digest": "<64 hex>",
  "details": {"parent_model": "", "format": "gguf", "family": "denno",
              "families": ["denno"], "parameter_size": "",
              "quantization_level": "<quant label>"}
}]}
```

`size` は 0、`digest` はモデル名から作る決定論的な表示用識別子 (重みのハッシュ
ではない — Ollama クライアントは表示にしか使わない)。

### GET /api/version

`{"version": "0.1.0-denno"}`

### POST /api/chat

| フィールド | 対応 |
| --- | --- |
| `model` (任意) | serve 時の `--name`。不一致は 404 |
| `messages` (必須) | `role` は `system` / `user` / `assistant` (それ以外は 400)。`content` は文字列 or text part 配列。tools (`tool` ロール / `tool_calls`) は非対応 |
| `stream` (任意) | **未指定は true** (Ollama の既定)。false で単一 JSON |
| `options.temperature` / `options.top_p` | 対応 (`--temperature-cap` のクランプも同一)。非有限値 (JSON の `1e40` は f32 で inf) は 400。負値・範囲外は Ollama の意味論 (`temperature <= 0` = greedy、`top_p` の無効値 = 無効) を保つため拒否しない |
| `options.num_predict` | 生成上限。正値のみ採用し、未指定と同じく既定 1024 / 上限 4096 で clamp。負値 (-1 / -2) と 0 は「未指定」扱い |
| `options.stop` | 文字列 or 文字列配列 |
| `options` 自体 | 省略可。`null` も未指定扱い |
| その他 | 未知フィールド (`options.num_ctx` / `options.top_k` / `options.repeat_penalty` / `options.seed` / `images` 等) は無視 |
| `keep_alive` (任意) | 受理して無視する (モデルは常駐)。`"5m"` 等の duration 文字列・整数・null・object・配列・bool を型も文法も検証しない |
| `format` (任意) | `"json"` (前後空白と大小文字を無視) は「JSON オブジェクトのみ返す」指示を system へ追加する。JSON Schema オブジェクトはスキーマ指示として埋め込む (32 KiB 超は無視)。それ以外の値は無視する (400 にしない) |
| 非有限値 | JSON の `NaN` / `Infinity` / `-Infinity` トークンは JSON 仕様外なのでパース段階で 400。`1e40` は f32 で inf になり `temperature` / `top_p` の有限性検査で 400 |

thinking の既定は `/v1/messages` と同じ (brief + `enable_thinking=false`) なので、
同じ会話なら本文・トークン数が `/v1/messages` と一致する。

非ストリーミング (`stream: false`):

```json
{"model": "denno-test", "created_at": "2026-11-25T12:34:56Z",
 "message": {"role": "assistant", "content": " ..."},
 "done": true, "done_reason": "stop",
 "total_duration": 12345678, "load_duration": 0,
 "prompt_eval_count": 12, "prompt_eval_duration": 0,
 "eval_count": 34, "eval_duration": 12345678}
```

ストリーミング (既定): `Content-Type: application/x-ndjson`。1 行 1 JSON で、
`done: false` の行を連結した `message.content` が非ストリーミング本文と一致する。
最終行だけ `done: true` + `done_reason` / `prompt_eval_count` / `eval_count` /
`total_duration` を持つ。

```
{"model":"denno-test","created_at":"...","message":{"role":"assistant","content":" ..."},"done":false}
{"model":"denno-test","created_at":"...","message":{"role":"assistant","content":""},"done":true,"done_reason":"stop",...}
```

### POST /api/generate

| フィールド | 対応 |
| --- | --- |
| `model` (任意) | 同上 (不一致は 404) |
| `prompt` (必須) | 空文字は 400 |
| `system` (任意) | `raw: false` のとき system として chat template に渡す |
| `raw` (任意) | true なら chat template を通さない (`/v1/completions` と同じ raw 経路。`system` は無視) |
| `stream` (任意) | 未指定は true。false で単一 JSON |
| `options.*` | `/api/chat` と同じ |
| `keep_alive` (任意) | `/api/chat` と同じ (受理して無視。型・文法は検証しない) |
| `format` (任意) | `/api/chat` と同じ。ただし `raw: true` は chat template を通さず system も使わないため、JSON 指示は付かない |

`raw: false` は `system` + user(= `prompt`) の chat 経路なので、同じ入力なら
`/api/chat` と同じ本文になる。ストリーミング行は `message` の代わりに
`"response": "<delta>"` を持つ:

```
{"model":"denno-test","created_at":"...","response":" ...","done":false}
{"model":"denno-test","created_at":"...","response":"","done":true,"done_reason":"stop",...}
```

### 時刻・時間・切断

- `created_at` は UTC の RFC3339 (秒精度)。1 本の応答内では同じ値
- 時間はナノ秒。engine から prefill / decode の内訳は取れないので
  `prompt_eval_duration` / `load_duration` は 0、`eval_duration` は
  `total_duration` と同じ値で近似する (**推定値**。0 除算を避けるため)
- ストリーミングの応答ボディは scheduler の生イベントを直接包むので、
  クライアント切断で受信端が落ち、生成は次のステップ境界で打ち切られて
  KV スロットが解放される (既存の切断経路と同一)
- `done_reason` は `stop` (`end_turn` / `stop_sequence`) か `length` (`max_tokens`)

### エラー

Ollama 形式の `{"error": "..."}`。400 = リクエスト不正 (messages 空 / prompt 空 /
未知 role / 型不正)、404 = 未知モデル、503 = キュー溢れまたは drain 中、
500 = engine 側の失敗。ステータスの分類は他経路と同じ。

## tool use (tools / tool_choice)

Anthropic 形式のツール定義を chat template の `tools` 変数 (Qwen/HF 形式へ変換) で
モデルに公開し、モデル出力中の `<tool_call>` block を構造化抽出して
Anthropic 形式の `tool_use` block として返す。

```json
{
  "tools": [{
    "name": "get_weather",
    "description": "Get current weather",
    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}
  }],
  "tool_choice": "auto"
}
```

- `tools[].input_schema` は必須 (JSON Schema・object 以外は 400)。`type` フィールドは受け流す。
  `properties` / `required` / `enum` / `anyOf` などの入れ子はそのまま受理し、`$ref` の解決はしない
- `tools[].name` はリクエスト内で一意 (重複は 400。大文字小文字は区別する)
- `tools[].description` は 16384 bytes まで (超過は 400)。`tools: []` は tools 未指定と同じ扱い
  (ただし `tool_choice` を伴うと 400)
- `tool_choice`: `auto`(既定)/ `none`(モデルへ非公開・抽出もしない)/ `any` / `{"type":"tool","name":...}`。
  **`any` / `tool` (強制) は拘束デコードが有効**: sample 直前に logits マスクを適用し、モデル生成を
  公式テンプレート形式の `<tool_call>` block へ強制する (`any` = 全定義ツール、`tool` = 指定ツールのみ許容)。
  block 完了 (`</tool_call>` 終端) まで EOS を抑制し、完了後は無マスク。
  `auto` / `none` / tools 無しは従来経路とビット同一
- `tools` + `stream:true` は対応する。`/v1/messages` は SSE の tool_use block、Ollama
  `/api/chat` は NDJSON の `done:false` 行に `message.tool_calls` を載せ、どちらも
  非ストリーミングと同じ本文・tool call・stop / done reason を返す

### 会話履歴 (assistant tool_use / user tool_result)

```json
{"role": "assistant", "content": [
  {"type": "text", "text": "Let me check."},
  {"type": "tool_use", "id": "toolu_...", "name": "get_weather", "input": {"city": "Tokyo"}}
]}
{"role": "user", "content": [
  {"type": "tool_result", "tool_use_id": "toolu_...", "content": "22C sunny"}
]}
```

- assistant の `tool_use` block は公式テンプレートと同一形式の `<tool_call>` XML テキストへ
  変換して履歴に織り込む (モデル自身の出力と同一形式)。`id` は会話内で一意が必須
- user の `tool_result` block は `<tool_response>` で包んで user テキストへ。
  `tool_use_id` は直前の assistant tool_use block と一致が必要 (未知参照は 400)。
  content は文字列 or text block 配列のみ
- 1 メッセージ内の block 順序は保持 (text と tool_use / tool_result の混在可)

### 応答

モデルが完全な `<tool_call>` block を出力した場合、その block はテキストから除去し
(残テキストは trim)、`tool_use` blocks を content に追加して `stop_reason: "tool_use"` を返す:

```json
{
  "content": [
    {"type": "text", "text": "..."},                       // 非空の場合のみ
    {"type": "tool_use", "id": "toolu_...", "name": "get_weather", "input": {"city": "Tokyo"}}
  ],
  "stop_reason": "tool_use"
}
```

- `id` は `toolu_` + 24 hex (応答ごとに新規採番)
- 抽出対象は公式テンプレートの XML 形式に加え JSON 形式
  (`{"name":..., "arguments":{...}}` — `parameters`/`input` キーも受ける) も許容
- パースに失敗した / 閉じていない `<tool_call>` block は除去せずテキストとして残す
  (モデルが形式例を本文に出した場合への防御)
- tool_call が 1 件も無い場合は従来どおり text block + 元の stop_reason

## thinking 制御 (thinking)

denno 拡張のトップレベル任意フィールド (s47・未指定 = `brief`)。s52 から 2 形式を受理する:

- 文字列形式: `"off"` / `"brief"` / `"full"`
  - `off`: chat template に `enable_thinking=false` を渡す (思考せず即答)
  - `brief` (既定): **`off` と同じく思考を無効化**し、system 冒頭に決定的な
    短答誘導文 (`回答は簡潔に、数文でまとめてください。`) を注入する。既存 system は保持。
    s53c の実測: 思考 ON + 誘導文では 9B が短い system で "Thinking Process:" の
    メタ分析を延々と書き回答に到達しなかったため、思考自体を止める方式に変更した。
  - `full`: 従来経路のまま (`enable_thinking` 変数を渡さない = 現行テンプレートでは思考 ON。
    注入なし・prompt はビット同一・アンカー不変)
- Anthropic マップ形式 (s52・Hermes 互換):
  - `{"type":"enabled", ...}` も `{"type":"disabled"}` も **`off` 扱い** (s53c 以降。
    s52 では enabled は `brief` 扱いだった。思考無効化のみで簡潔指示は注入しない)
  - `budget_tokens` 等の他フィールドは無視 (決定的)
  - 未知の `type` (欠落・非文字列含む) は 400 invalid_request_error
- 文字列 / オブジェクト以外 (数値・真偽値・配列等) も 400
- 不正値の `error.message` は診断のため受け取った値を反射するが、資格情報の形をした
  部分文字列 (`sk-…` 等) は `<redacted>` に置き換える (入れ子の配列 / オブジェクト内も対象)

**サーバー側の安全弁** (どちらも未指定なら従来とビット完全一致):
`denno serve --repetition-penalty <f32>` (§serve 既定値) と
`denno serve --temperature-cap <f32>` (実効 temperature を `min(要求値, cap)` に頭打ち。
`temperature` 未指定時は sampler 既定の `1.0` をクランプ)。負値・非有限値は起動時に拒否する。
`--temperature-cap 0.7` は「thinking 有効扱いのクライアントが `temperature: 1` を機械的に送る」
ケース (Thinking マップ = off 扱いなのに T=1 だけが残る) への対策として推奨。

不正値の 400 は `tool_choice` と同一のバリデーション慣習 (エラー形式は §エラー形式)。

## 反復抑止 (repetition_penalty / frequency_penalty / presence_penalty / no_repeat_ngram_size)

denno 拡張のトップレベル任意フィールド (s56)。A2.5 の `repetition_penalty` に 3 種を追加した。
**すべて未指定 (または無効値) なら従来経路とビット完全一致** — 数値経路は no-op で、適用自体を省略する。

| フィールド | 範囲 | 無効値 | 意味 |
| --- | --- | --- | --- |
| `repetition_penalty` | 有限値 (1.0 で無効) | 未指定 / `1.0` | HF 互換。正の logit は除算・負は乗算 (A2.5・既存仕様) |
| `frequency_penalty` | 有限値 (推奨 −2.0〜2.0) | 未指定 / `0.0` | 文脈中の**出現回数 × 係数**を logit から減算 |
| `presence_penalty` | 有限値 (推奨 −2.0〜2.0) | 未指定 / `0.0` | 文脈に**1 回以上**現れたトークンから係数を **1 回だけ**減算 |
| `no_repeat_ngram_size` | 整数 `2..=1024` | 未指定 | 文脈に既出の n-gram の**続き**を `-inf` で禁止 (llama.cpp / HF 準拠) |

- `frequency_penalty` / `presence_penalty` は OpenAI 互換の意味で、**`repetition_penalty` とは独立・別物** (前者は単純減算のみ)。負値は加算方向に働く。範囲外も拒否しない (既存 `temperature` と同じ作法)
- `no_repeat_ngram_size` が **1 以下または 1024 超なら 400** (`n == 1` は「直前トークン自身を禁止」という別の意味になり、無効と区別できないため明示的に弾く。無効化はフィールドを省略する)
- NaN / inf (JSON の `1e40` 等) は 400 invalid_request_error。`0.0` / `-0.0` は `None` に正規化する

### serve 既定値 (s56b)

`denno serve --repetition-penalty <f32>` を付けると、**リクエストが `repetition_penalty` を
指定しなかった場合のみ**その値が適用される (リクエスト指定が常に優先)。未指定の起動では
`None` のままなので出力は従来とビット完全一致する。`0` 以下・非有限値は起動時に拒否する。

根拠 (実測): Qwen3.5-9B int8 は「長い system (約 2.6k tok) + tools 9 個 (約 3.6k tok)」の
greedy 経路で出力が崩壊する (`.showError warning` 等の混入・偽 `user` ターン)。
同じ 6k 文脈でも tools 無しでは正常、tools があってもスキーマを縮めると正常。
`--repetition-penalty 1.05` を既定にすると同一プロンプトで正常な短答が得られる。

**適用順** (この順序はビット契約の一部で、変えてはならない):

```text
生 logits
  → ① repetition_penalty     (A2.5 の既存処理・位置/意味は不変)
  → ② frequency_penalty      (出現回数 × 係数の減算)
  → ③ presence_penalty       (出現有無につき 1 回の減算)
  → ④ no_repeat_ngram_size   (既出 n-gram の続きを -inf)
  → temperature → top-k → top-p → sample
```

- 逐次 decode とバッチ decode は同じ関数 (`AntiRepetition::apply`) を通るため、バッチ構成は出力に影響しない (RNG 不使用・決定論契約は不変)
- ①〜④ がすべて無効のとき `logits` には一切触らない (0 の減算すらしない = `-0.0` の符号も変わらない)
- 順序についての正直な注記: ②③ の内部順序は f32 で観測可能だが、④ を ②③ の前後どちらに置いても `-inf` マスクが支配するため f32 では観測できない (変異テストで生存を確認)。「最後に置く」はコード構造とこの仕様で担保する

参考実装: HF transformers `NoRepeatNGramLogitsProcessor` (Apache-2.0) / llama.cpp (MIT) の着想による独自実装 (逐語コピー無し)。

### serve の temperature 上限 (s67b)

`denno serve --temperature-cap <f32>` を付けると、**実効 temperature をこの値で頭打ち**にする
(`min(要求値, cap)`)。リクエストが `temperature` を省略した場合も sampler 既定の `1.0` を
`cap` でクランプする。**未指定 (既定 `None`) なら要求値がそのまま渡るので出力は従来とビット完全一致**。
負値・非有限値は起動時に拒否する。

根拠 (実測): Hermes などのクライアントは thinking を有効にすると Anthropic 互換 API 向けに
`temperature: 1` を機械的に付ける。denno は s52 の仕様で `thinking: {"type":"enabled"}` を
**off 扱い**にするため、思考は無効なのに `T=1` だけが残る。Qwen3.5-9B int8 に
「system 11,949 文字 + tools 26 個 (計 7.6k tok)」を渡すと、`T=1.0` では 2〜3 ターンで
中国語・ハングル等が混入して崩壊する (`…スケジュール bi` / `프로그래밍` / `Web 欢迎大家阅读`) が、
`T=0.7` では同一プロンプトで 4 ターンとも正常。運用では `--temperature-cap 0.7` を推奨。
なお本フラグはサーバー側の安全弁であり、クライアントが送る `temperature` の意味自体は変えない。

## SSE イベント列 (stream: true)

```
message_start → content_block_start → ping
  → content_block_delta (text_delta) × N
→ content_block_stop → message_delta (stop_reason, usage) → message_stop
```

tools + stream の場合、生成中の `<tool_call>` block は block 単位で確定した時点で tool_use block
として挿入される (content_block_start (type: tool_use, id/name/input) → content_block_delta
(input_json_delta) → content_block_stop を即時完結)。block 境界が delta で分割されても検出され、
パース失敗 / 未完結 block はテキストとして流れる (非ストリーミング抽出 `extract_tool_calls` と
同一規約・delta 結合も同一)。tool_use block を 1 つでも出した場合 message_delta の stop_reason は
`"tool_use"` (非ストリーミングと同一規則)

## エラー形式

```json
{"type": "error", "error": {"type": "invalid_request_error", "message": "..."}}
```

| type | status |
| --- | --- |
| invalid_request_error | 400 / 413 (ボディ上限超過) |
| authentication_error | 401 |
| not_found_error | 404 |
| rate_limit_error | 429 (全 KV スロットが実行中で空かないとき。Anthropic 経路) |
| overloaded_error | 503 (P4 の `--max-queue-depth` 上限超過時。`Retry-After` 付き) |
| api_error | 500 / 408 (ボディ読み込み期限) / 504 (生成の期限) |

この表の 6 種は Anthropic 封筒 (`{"type":"error","error":{...}}`) で返る。ただし
**ルータに一致しない経路と未対応メソッドは、プロトコルを問わず OpenAI 封筒**
(`{"error":{"message","type","param","code"}}`) になる:

| code | status | 条件 |
| --- | --- | --- |
| `unknown_route` | 404 | どのルートにも一致しない (`type = invalid_request_error`) |
| `method_not_allowed` | 405 | 既知ルートへの未対応メソッド。認証より手前で返る (`type = invalid_request_error`) |
| `not_implemented` | 501 | `/v1/embeddings` / `/v1/responses` (`type = api_error`) |

413 は経路を問わず Anthropic 封筒 (`invalid_request_error`) で返る。405 / 501 /
413 も `x-content-type-options: nosniff` は付く。`cache-control: no-store` は
パス依存で、推論 6 経路・`/metrics`・cache 管理の 405 には付き、それ以外の
経路の 405 / 413 / 501 には付かない。


- リクエスト本文が JSON として不正 / 必須フィールド欠落 (serde エラー) は 400 invalid_request_error
  (`invalid request body: ...`)。**未知のフィールドはエラーにしない** (無視する)
- 生成開始後に engine 側で判明したリクエスト不正 (prompt + max_tokens が context / KV スロット上限を
  超える等) は、メッセージに `invalid_request_error:` を含む場合のみ 400 に写像し、
  それ以外の実行時失敗は 500 api_error になる (`crates/denno-server/src/lib.rs` の `messages` ハンドラ)
- キュー溢れ (実行中 1 件に加えて `--max-queue-depth` 件が待ち行列にいる) は 503 overloaded_error
  (Anthropic の `overloaded_error` と同じ type 名・`server busy: request queue is full ...`)。
  P873 から `Retry-After: 1` を付ける。同じ状況の OpenAI 経路 (`/v1/chat/completions`,
  `/v1/completions`) は **429 rate_limit_exceeded**、Ollama 経路 (`/api/chat`, `/api/generate`) は
  **503** + `Retry-After` (プロトコルごとの過負荷表現に合わせる)。
  上表 6 種が s101 時点でコードに存在する全 type
- リクエスト期限 (`--request-timeout-secs` / `DENNO_REQUEST_TIMEOUT_SECS`、既定 0 = 無効) を
  超えた生成は、ステップ境界で打ち切られ KV スロットが解放される。非ストリームは 500 api_error
  (`timeout: request wall clock exceeded ...`)、SSE は `error` イベントで同じ本文を流して閉じる

認証: `--api-key` 指定時は `x-api-key` ヘッダ(または `Authorization` ヘッダの
Bearer 形式)が必要。`anthropic-version` ヘッダは検証せず受け流す。

## その他

- `GET /v1/models`: serve 中のモデルID と context_length。P793 から OpenAI 形式
  (`{"object":"list","data":[{"id","object":"model","created","owned_by":"denno"}]}`) の
  フィールドも併記する (既存の `type` / `display_name` / `context_length` / `has_more` は
  そのまま — Anthropic 側クライアントも同じ応答で動く)
- `GET /health`: `{"status": "ok"}`

## 運用・照会エンドポイント

ルート一覧のうち、上の各 API 節で説明していない経路の補足。

### GET /ready

`/health` (liveness) と別の readiness。モデルロード済み・ワーカー生存・drain 中で
ないときだけ 200、それ以外は 503。認証不要。本文は 200 と 503 で同じ形:

```json
{"status": "ready", "ready": true, "draining": false,
 "model_loaded": true, "worker_alive": true,
 "model": "denno-test", "context_length": 32768,
 "pending": 0, "in_flight": 0,
 "aborts": {"completed": 0, "timeout": 0, "disconnected": 0, "error": 0},
 "limits": {"max_queue_depth": 8, "request_timeout_secs": 0}}
```

`status` は `ready` / `loading` / `draining` のいずれか。

### GET /v1/models/{id}

canonical 名 (`--name`) または登録別名 (`DENNO_MODEL_ALIASES`) なら 200 で、
`/v1/models` の `data[0]` と同じモデルオブジェクトを返す。それ以外は 404 の
OpenAI 封筒。認証は他の `/v1` と同じ。不正な UTF-8 の id は 400 の OpenAI 封筒。

### GET /v1/cache/stats

prefix cache の計数と KV スロットの占有。認証は他の `/v1` と同じ。

```json
{"slots_used": 0, "slots_capacity": 32768,
 "hits": 0, "misses": 0, "hit_rate": 0.0, "total_reused_tokens": 0,
 "kv_slots": 4, "kv_slots_busy": 0}
```

`slots_capacity` は保持エントリ数の上限ではなく **トークン予算**。合計がこれを
超えると古い順に捨てる。`kv_slots` / `kv_slots_busy` は prefix エントリとは別の
スロット群 (実行中リクエストが握っている本数)。

### DELETE /v1/cache

保持中の prefix エントリを全消去する。in-flight の生成は止めず、各スロットの
KV も触らない (次のリクエストはフル prefill になる)。

```json
{"flushed": 0, "slots_used": 0, "slots_capacity": 32768}
```

### POST /api/show

Ollama のモデル情報。`model` (別名 `name` も可) が必須で、空/未指定は 400、
未知の名前は 404 (`{"error": ...}`)。重みは読まず、起動時に固定した
`AppState::info` だけを返すので生成中でも待たない。`license` / `parameters` /
`template` は空文字 (denno はこれらを公開しない)、`capabilities` は
`["completion"]`。`details` は `/api/tags` と同じ形。

### GET /api/ps

常駐中の 1 本だけを返す。denno は起動時のモデルをプロセス寿命まで保持するので
`expires_at` は 100 年後、`size` / `size_vram` は engine が重みの実バイト数を
公開しないため 0 (推定値を出さない)。

### GET /v1/telemetry/ws

推論テレメトリ (denno-trace) の WebSocket。互換 API とは独立で認証も要求しない
(`--api-key` の対象外)。`Upgrade: websocket` を伴わない通常の GET は 400
(`text/plain`)。

## レスポンスヘッダ (`denno serve` の全経路共通)

`header_hygiene` (最外層) が全応答 — 404 / 405 / 501 / 413 / 429 / SSE を含む — に付ける。

| ヘッダ | 値・条件 |
| --- | --- |
| `x-content-type-options` | 常に `nosniff` (MIME スニッフィング禁止) |
| `x-request-id` | クライアント値が印字可能 ASCII ならエコー、無ければ生成。常に存在 |
| `cache-control` | `no-store` — SSE、推論 6 経路 (`/v1/messages`, `/v1/messages/count_tokens`, `/v1/chat/completions`, `/v1/completions`, `/api/chat`, `/api/generate`)、`/metrics`、cache 管理 (`GET /v1/cache/stats`, `DELETE /v1/cache`) |
| `x-accel-buffering` | `no` (SSE のみ) |
| `retry-after` | 429 と過負荷 503 のみ (秒) |
| `x-denno-ttft-ms` | 生成結果を含む**非ストリーミング JSON** のみ。受付から応答完成までの壁時計 (ms) |
| `x-denno-decode-tps` | 同上。`output_tokens / 壁時計` の end-to-end スループット (prefill を含むので decode 速度の下限) |

`content-type` の扱い:

- 2xx/3xx の `application/json` / `text/*` は charset が無ければ `; charset=utf-8` を補う
  (通常の JSON は `application/json; charset=utf-8`)。
- エラー封筒は `application/json` のまま (charset 無し)。
- SSE は `text/event-stream` のまま、Ollama のストリームは `application/x-ndjson`。
- `/metrics` は `text/plain; version=0.0.4; charset=utf-8`。

CORS: `Access-Control-Allow-Methods` は `GET, POST, OPTIONS`、
`Access-Control-Expose-Headers` は `x-request-id, x-denno-ttft-ms, x-denno-decode-tps`。
許可リクエストヘッダは `content-type, x-api-key, authorization, anthropic-version,
x-request-id`。プリフライトはルーティング前に CORS 層が `204` で返す (未知パスでも 204)。

`denno-view` (ビューア) は別系統で、全応答 (200 / 400 / 404 / 405 / 502) に
`content-security-policy` (`default-src 'self'; base-uri 'none'; frame-ancestors 'none';
object-src 'none'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline';
img-src 'self' data: blob:; font-src 'self'; form-action 'self'`) と
`x-content-type-options: nosniff` を付ける。`cache-control` は `/status`, `/healthz`,
`/capture.bin`, `/api/*`, `/replay` と `/tokenizer.json` の 404、`/chat` の 502、
および全エラー本文が `no-store`、`/chat` の SSE 中継と同梱 JS が `no-cache`、
`/vendor/*` は 200 のみ `public, max-age=3600` (404 は `no-store`)。HTML と
`/replay` / `/tokenizer.json` / `/code/src` の 200 は明示的な指定なし。
502 の本文は固定 JSON で上流 URL を含まない。

## GET /metrics (Prometheus)

serve_flash (`denno serve-flash`、本番 8098) の Prometheus text format 0.0.4。
`denno serve` (denno-server) も同じ text format 0.0.4 で `/metrics` を返すが、
系列名は `denno_` 接頭辞の独自セット (`denno_server_ready` /
`denno_requests_in_flight` / `denno_prefix_cache_hits_total` など) で、下の
`vllm:` 系とは別 (こちらは `DENNO_METRICS` ゲートを持たず常に有効、認証不要)。
`Content-Type: text/plain; version=0.0.4; charset=utf-8`。
ゲートは `DENNO_METRICS` (既定 on)。`0` / `false` / `no` で経路ごと消える (404)。

- スクレイプは**読み取りスレッド**が答えるので、生成中でも待たされない
- decode / prefill のホットループはロックも確保もしない (atomic の加算だけ)
- `model_name` ラベルは serve 中のモデル名。`le` のバケットは全ヒストグラム共通で
  `0.05 0.1 0.25 0.5 1 2 4 8 16 32 64 128 +Inf` 秒
- 系列名は vLLM の reader がそのまま読めるように vLLM と同じ (`vllm:` 接頭辞)。
  vLLM に対応する名前が無いものだけ `denno_` を付ける

| 名前 | 型 | 意味 |
| --- | --- | --- |
| `vllm:prompt_tokens_total` | counter | 処理したプロンプトのトークン数 (`usage.input_tokens` の積算) |
| `vllm:generation_tokens_total` | counter | 生成したトークン数 (`usage.output_tokens` の積算) |
| `vllm:request_success_total` | counter | 終端まで走ったリクエスト数 (失敗も含む。失敗は次で分かる) |
| `vllm:request_failure_total` | counter | 生成が途中で失敗したリクエスト数 |
| `vllm:num_requests_running` | gauge | いま生成中のリクエスト数 (0 か 1) |
| `vllm:num_requests_waiting` | gauge | 待ち行列の長さ。denno は 1 本ずつ処理するので常に 0 (待ちはソケットの backlog) |
| `vllm:time_to_first_token_seconds` | histogram | リクエスト受付から最初の 1 トークンまでの秒 |
| `vllm:e2e_request_latency_seconds` | histogram | リクエスト全体の秒 (tokenize + prefill + decode) |
| `vllm:inter_token_latency_seconds` | histogram | トークン間隔の平均 (1 リクエスト 1 サンプル。out < 2 は記録しない) |
| `vllm:request_prefill_time_seconds` | histogram | prefill の秒 (prefix cache で再利用した前置きは含まない) |
| `vllm:prefix_cache_queries_total` | counter | prefix cache を引いたトークン数 (= プロンプトのトークン数) |
| `vllm:prefix_cache_hits_total` | counter | うち再利用できたトークン数 |
| `vllm:prompt_tokens_cached_total` | counter | 再利用したトークン数 (= `prefix_cache_hits_total` と同じ) |
| `vllm:num_preemptions_total` | counter | 先取りの回数。denno は 1 スロットで先取りしないので常に 0 |
| `vllm:kv_cache_usage_perc` | gauge | 文脈の使用率 (いまの文脈長 / `max_ctx`、0..1) |
| `vllm:cache_config_info` | gauge | 常に 1。ラベル `kv_cache_size_tokens` に `max_ctx` |
| `denno_last_decode_ms_per_token` | gauge | 直前のリクエストの decode 速度 (ms/token) |
| `denno_last_prefill_tokens_per_second` | gauge | 直前のリクエストの prefill 速度 (トークン/秒) |
| `denno_expert_vram_hit_rate` | gauge | 直前のリクエストの expert の VRAM ヒット率 (0..1) |
| `denno_expert_disk_read_bytes_total` | counter | プロセスがストレージから読んだバイト (`/proc/self/io` の `read_bytes`。expert の重みが主。ページキャッシュに載ったぶんは増えない) |
| `denno_expert_vram_used_bytes` | gauge | VRAM に常駐している expert のバイト数 |
| `denno_expert_vram_budget_bytes` | gauge | expert の VRAM 予算 (実効上限) |
| `denno_expert_ram_tier_bytes` | gauge | ホスト RAM tier に常駐している expert のバイト数 |
| `denno_expert_ram_tier_experts` | gauge | ホスト RAM tier の expert 本数 |
| `denno_build_info` | gauge | 常に 1。ラベル `build_sha` (短縮 SHA) と `version` |
