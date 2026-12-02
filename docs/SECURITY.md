# Security Model, Redaction Policy & Threat-Surface Reference

denno のセキュリティ制御を、`crates/` の実装に突き合わせて 1 か所にまとめる。
ここに書いた挙動はすべてコード上のシンボル名・ファイルパスとともに検証できる
(§10)。値・既定値は実装と一致させる。実装が変わったら本書も直す。

対象は 3 プロセス。

| プロセス | 実装 | 既定の待受 |
|---|---|---|
| `denno serve` | `crates/denno-server/` (axum) | `127.0.0.1:8080` |
| `denno serve-flash` | `crates/denno-cli/src/serve_flash.rs` (自前 HTTP/1.1) | `127.0.0.1:8098` |
| `denno-view` | `crates/denno-view/` (axum) | `0.0.0.0:8093` |

## 0. 脅威モデル

denno は「単一テナントのローカル推論サーバ」を想定する。TLS 終端・ユーザ管理・
監査ログは持たない。外向きに公開する場合は TLS と認証を持つリバースプロキシの
背後に置くことが前提で、本書は「既定で何が開くか」「何を設定すれば閉じるか」を
書く。

想定する入力の信頼度は 3 段階。

- **信頼する**: 運用者が置いた設定ファイル・API キー・KV スナップショット
  (`DENNO_KV_SNAPSHOT_DIR` 配下)。
- **半信頼**: クライアントが送る HTTP ヘッダ・クエリ・ボディ。値は検証・無害化
  してから使い、ログや応答へそのまま出さない。
- **非信頼**: モデルファイル (GGUF) とスナップショットのバイト列。壊れた・
  細工されたファイルで panic したり無制限にメモリを確保したりしないよう、
  パース時に境界検査する (§6)。ただし後述のとおり完全なサンドボックスではない。

---

## 1. 待受アドレス

- `denno serve`: `--host` 既定 `127.0.0.1`、`--port` 既定 `8080`
  (`crates/denno-cli/src/main.rs` の `Serve` 定義)。`TcpListener::bind` に
  `host:port` を渡すだけで、ホスト名の検証や非ループバック警告は無い。
  `--host 0.0.0.0` にするなら §2 の認証を必ず有効にする。
- `denno serve-flash`: `--host` / `--port` の既定は設定解決側で `127.0.0.1` /
  `8098` (`crates/denno-cli/src/config.rs` の既定表、env は `DENNO_FLASH_HOST` /
  `DENNO_FLASH_PORT`)。解決順は CLI > env > 設定ファイル > 既定。
- `denno-view`: `0.0.0.0:{port}` 固定。ホストを変えるフラグも env も無い
  (`crates/denno-view/src/main.rs` の `main`)。ポートは `VIEW_PORT` (既定 `8093`)。
  ループバックに閉じたい場合はファイアウォール / コンテナのポート公開で絞る。

---

## 2. API キー認証 (`denno serve`)

### 2.1 キーの解決

| 指定 | 意味 |
|---|---|
| `--api-key <KEY>` | 単一キー (カンマ区切りも可) |
| `--api-keys <KEYS>` | 複数キー (カンマ区切り) |
| `DENNO_API_KEYS` | 複数キー (カンマ区切り) |

実効キーは 3 つの**和**。`parse_api_keys` が各要素の前後空白を落とし、空要素と
重複を除いて順序を保つ。`resolve_api_keys` が複数出所を 1 本のカンマ区切りへ
まとめ、1 本も残らなければ `None` を返す (`crates/denno-server/src/lib.rs`)。
**`None` は認証無効**で、全 API が開放される (従来挙動)。

### 2.2 受理するヘッダと比較

- `x-api-key: <KEY>`
- `Authorization: Bearer <KEY>` (スキーム名は大小文字無視、`bearer_credential`)

両方あるときは、どれか 1 つが一致すれば通る (`check_auth`)。比較は
`constant_time_eq` による**定数時間比較**で、次の性質を持つ。

- 長さが違っても `max(a.len(), b.len())` 回だけ走査し、途中で早期 return しない
  (一致位置や接頭辞長をタイミングで漏らさない)。
- 長さの差は `(a.len() ^ b.len())` として差分に畳み込み、`black_box` で
  コンパイラによる早期打ち切りへの書き換えを防ぐ。
- `check_auth` は**全キー × 全候補**を走査し、どのキーで一致したかでも早期
  return しない。

失敗は `401` + `{"type":"error","error":{"type":"authentication_error",
"message":"invalid x-api-key"}}` (`ApiError::auth`)。メッセージは固定で、送られた
キーもキー本数も応答に含めない。

### 2.3 認証が掛かる経路

`check_auth` を呼ぶハンドラは次の通り (Anthropic は `lib.rs`、OpenAI は
`openai.rs`、Ollama は `ollama.rs`)。

- Anthropic: `POST /v1/messages`, `POST /v1/messages/count_tokens`
- OpenAI: `GET /v1/models`, `GET /v1/models/:id`, `POST /v1/chat/completions`,
  `POST /v1/completions`
- Ollama: `GET /api/tags`, `GET /api/version`, `POST /api/show`, `GET /api/ps`,
  `POST /api/chat`, `POST /api/generate`
- キャッシュ管理: `GET /v1/cache/stats`, `DELETE /v1/cache`

### 2.4 認証が掛からない経路 (意図的)

| パス | 理由 |
|---|---|
| `GET /health` | liveness。監視系はキーを持たない |
| `GET /ready` | readiness。同上 |
| `GET /metrics` | Prometheus スクレイパ用 |
| `GET /v1/telemetry/ws` | 推論テレメトリの WS。`DENNO_TELEMETRY` 有効時のみ開く |

`/metrics` はモデル名・リクエスト数・トークン数・レイテンシ分布を返す。公開範囲
に注意する。`/v1/telemetry/ws` は `DENNO_TELEMETRY` 未設定なら
`503 telemetry disabled` を返し、有効時は認証なしでフレームを流す
(`telemetry_ws` と `crates/denno-telemetry/src/lib.rs` の `enabled`)。

---

## 3. ヘッダ衛生

### 3.1 `denno serve` (`header_hygiene` ミドルウェア)

全応答 (404 / 405 / 501 を含む) に次を付ける。

- `x-content-type-options: nosniff` — MIME スニッフィング禁止。
- `cache-control: no-store` — 推論系の経路 (`is_inference_path`: `/v1/messages`,
  `/v1/messages/count_tokens`, `/v1/chat/completions`, `/v1/completions`,
  `/api/chat`, `/api/generate`) と `/metrics`。
- SSE (`content-type: text/event-stream`) は `cache-control: no-store` と
  `x-accel-buffering: no` (プロキシがチャンクを溜めない)。content-type は
  `text/event-stream` のまま。
- 2xx/3xx の `application/json` / `text/*` で charset が無ければ
  `charset=utf-8` を補う。エラー封筒は `application/json` (charset 無し) のまま
  固定する (既存テストが完全一致で固定)。

回帰テスト: `crates/denno-server/tests/header_hygiene_1036.rs`,
`anthropic_headers_1709.rs`, `compat_501_edge_1389.rs`。

### 3.2 `x-request-id` の無害化

クライアントの `x-request-id` は `sanitize_request_id_bytes` を通す。

- ASCII 印字可能文字 (0x21..=0x7E) だけを残す。制御文字・空白・非 ASCII は捨てる。
- `"` と `\` も落とす (ログ行・ヘッダへの注入を防ぐ)。
- `MAX_REQUEST_ID_LEN = 128` byte で切る。
- 有効文字が残らなければ `generate_request_id` が `req-` + 起動ごとの base +
  連番を振る。

無害化後の値が応答ヘッダ `x-request-id` とアクセスログの `request_id` の両方に
入る (`log_requests`)。

### 3.3 `denno-view`

動的な応答 ( `/status`, `/healthz`, `/replay`, `/capture.bin`, `/api/*`, `/chat`,
`/code/src` ) は `cache-control: no-store` (SSE は `no-cache` +
`x-accel-buffering: no`)。同梱アセット `/vendor/*` は 200 のときだけ
`public, max-age=3600`、404 は `no-store`。

`security_headers` ミドルウェアが **全応答** (200 / 400 / 404 / 405 / 502 / 504、
`/events` の SSE を含む) に次を一律で付ける。

- `content-security-policy` — `default-src 'self'` / `base-uri 'none'` /
  `frame-ancestors 'none'` / `object-src 'none'` / `script-src 'self'
  'unsafe-inline'` / `style-src 'self' 'unsafe-inline'` / `img-src 'self' data:
  blob:` / `font-src 'self'` / `form-action 'self'`。外部ホスト・ワイルドカード・
  `unsafe-eval` は無い。
- `x-content-type-options: nosniff`
- `referrer-policy: no-referrer`

回帰テスト: `crates/denno-view/tests/view_security_headers_3084.rs`,
`view_csp_headers_edge_2594.rs`, `view_http_edge_2169.rs`。

---

## 4. ボディ上限・レート制限・キュー・期限

### 4.1 ボディ上限 (`denno serve`)

| 指定 | 既定 | 意味 |
|---|---|---|
| `--max-body-mb <MB>` | 16 | ボディ上限 (MiB)。CLI は 1 以上のみ受理 |
| `DENNO_MAX_BODY_MB` | 16 | 同上 (env) |
| `--max-request-items <N>` | 4096 | `messages` / `tools` / `stop` など配列フィールドの要素数上限。超過は 400 |
| `DENNO_MAX_REQUEST_ITEMS` | 4096 | 同上 (env) |

`resolve_max_body_mb` が CLI > env > 16 を解決し、`clamp(1, MAX_BODY_MB_LIMIT)`
(上限 4096 MiB) する。2 段で効く。

1. `body_limit_middleware` が `Content-Length` を読み、上限超過ならボディを
   読む前に 413 を返す。
2. `Content-Length` を信じない / 持たない chunked ボディは
   `DefaultBodyLimit::max` が読み込み中に打ち切る。その平文 413 は同じ JSON
   封筒へ置き換える。

413 は `{"type":"error","error":{"type":"invalid_request_error", ...}}` で、上限
バイト数だけを含み、リクエスト内容は含めない (`payload_too_large_response`)。

`denno serve-flash` のボディ上限は `DENNO_FLASH_MAX_BODY` (既定 64 MiB、
`crates/denno-cli/src/serve_flash_http.rs`) だけで、CLI フラグは無い。
`Content-Length` を読み終えた時点で上限超過を 413 にし、`vec![0u8; content_length]`
の確保は上限内に限る。上限は env でしか変えられないので、信頼できない
ネットワークへ直接公開しないこと (§8.1)。

### 4.2 レート制限 (`denno serve`, トークンバケット)

| 変数 | 既定 | 意味 |
|---|---|---|
| `DENNO_RATE_LIMIT_RPM` | 未設定 = 無効 | 1 分あたりの許可数。0 / 不正 = 無効 |
| `DENNO_RATE_LIMIT_BURST` | `max(1, rpm/60)` | バケット容量 (瞬間許可数) |

実装は `crates/denno-server/src/ratelimit.rs`。`RateLimitConfig::from_env` を起動
時に 1 回だけ読む。

- 消費するのは **POST だけ** (`rate_limit_middleware` がメソッドを先に見る)。
  推論ルートはすべて POST なので、`GET` / `HEAD` / `PUT` / `DELETE` / `OPTIONS`
  は 405 等で終わるだけでトークンを消費せず、429 にもならない。プリフライト
  (`OPTIONS`) も同様。
- 対象は POST の推論エンドポイントのみ (`RATE_LIMIT_INFERENCE_PATHS`)。
  `/health`, `/ready`, `/metrics` は素通し (`RATE_LIMIT_BYPASS_PATHS`)。末尾
  スラッシュ 1 個の差は同一視する。
- 拒否は `429` + `Retry-After` (秒、最小 1)。封筒はパスに応じたプロトコル別
  (`protocol_error_response`: Anthropic は `type: error` の外枠、OpenAI は
  `error` オブジェクト、Ollama は `{"error": "..."}`)。拒否数は `/metrics` の
  カウンタに載る。

### 4.3 キュー深度・リクエスト期限・drain

| 項目 | 既定 | 上限 |
|---|---|---|
| `--max-queue-depth` (別名 `--max-queue`) / `DENNO_MAX_QUEUE_DEPTH` | 32 | 65536 |
| `--request-timeout-secs` / `DENNO_REQUEST_TIMEOUT_SECS` | 0 (無効) | 86400 |
| `DENNO_DRAIN_TIMEOUT_SECS` / `DENNO_DRAIN_TIMEOUT_MS` | 10 秒 | 600 秒 |

- キュー深度は 0 を 1 に切り上げ、`MAX_QUEUE_DEPTH_LIMIT` で頭打ち
  (`resolve_max_queue_depth`)。満杯時の応答はプロトコルごとに異なるが、いずれも
  `Retry-After` 付き (Anthropic 503 `overloaded_error` / OpenAI 429
  `rate_limit_exceeded` / Ollama 503)。
- リクエスト期限は 0 = 無期限 (従来挙動)。超過時は生成を打ち切り KV スロットを
  解放する (`resolve_request_timeout_secs`)。
- SIGTERM / SIGINT で新規要求を 503 にし、進行中を上限まで待って停止する
  (`crates/denno-server/src/lifecycle.rs` の `drain_timeout`)。

---

## 5. 秘密情報の redaction

### 5.1 起動サマリ

`format_startup_summary` は API キーの値を受け取らない。認証状態は
`AuthState` (無効 / 有効 + 本数) だけを持ち、出力は
`auth: enabled (N key(s), values hidden)` または
`auth: disabled (no api key configured)` になる
(`crates/denno-server/src/startup.rs`)。型として生キーを持たないので、整形結果へ
値が混入する経路が無い。回帰テスト:
`crates/denno-server/tests/startup_summary_971.rs`
(`api_keys_never_appear_in_any_summary_field`)。

### 5.2 アクセスログ

`log_requests` が出すのは `method` / `path` / `status` / `latency_ms` /
`duration_ms` / `request_id` (`crates/denno-server/src/logging.rs` の
`access_log_line`)。

- `path` はクエリ込みで残すが、`redact_path_and_query` が秘匿対象パラメータの
  **値だけ**を `REDACTED` に置き換える (`SENSITIVE_QUERY_NAMES`: `api_key`,
  `apikey`, `api-key`, `key`, `token`, `access_token`, `refresh_token`, `secret`,
  `client_secret`, `authorization`, `auth`, `password`。大小文字無視)。
  名前・順序・区切りは保つ。
- ヘッダ (`x-api-key` / `authorization`) とボディ (プロンプト) はログに書かない。
  例外は `RUST_LOG=debug` を **明示した** ときだけで、プロンプトと生成テキストの
  先頭 4096 byte が target `denno_prompt` の debug 行に載る
  (`logging::debug_preview` が制御文字を可視化して 1 行に保つ)。
  ヘッダの値は debug でも書かない。既定の `info` では本文を一切記録しない。
- `latency_ms` と `duration_ms` は同値で、どちらも常に有限の f64 (NaN / inf は
  0.0 に丸める)。
- `request_id` は §3.2 の無害化版。
- テキスト形式は `METHOD path rid=<id>` の 2 行 (`--log-format json` で JSON 1 行)。

回帰テスト: `crates/denno-server/tests/access_log_redaction_1101.rs` ほか。

### 5.3 `denno doctor` の環境変数監査

`denno doctor` はプロセスに効いている `DENNO_*` 環境変数を列挙するが、秘密名の
値は出さない (`crates/denno-cli/src/doctor.rs`)。

- `is_secret_key` は名前だけで判定する (値は見ない)。判定は
  `config::diag::is_secret_name` に委譲し、doctor 側に重複実装を持たない。
  `-` 区切りの名前 (`x-api-key` 等) は `_` に正規化して同じ規約で伏せる。
  `API_KEY` / `SECRET` / `TOKEN` / `PASSWORD` / `AUTH` を含むか、`_KEY` /
  `_KEYS` で終わる名前を伏せる。
- 例外は `config::diag::NON_SECRET_VALUE_NAMES` の完全一致のみ
  (`DENNO_FLASH_MAX_TOKENS`, `DENNO_MAX_TOKENS` は公開してよい数値)。綴りが 1 文字
  でも違えば伏せる fail-closed。
- 伏せた値は `<redacted>` になり、`redacted_keys` に名前が載る。テキスト / JSON
  のどちらでも生値は出ない。回帰テスト:
  `crates/denno-cli/tests/secret_redaction_1496.rs`。

### 5.4 `config::diag` と設定ファイルのエラー

`crates/denno-cli/src/config.rs` の `diag` モジュールも同じ規約
(`is_secret_name` / `show_value`)。診断メッセージに載せる値は秘密名なら常に
`<redacted>`。`NON_SECRET_VALUE_NAMES` の完全一致だけが例外。回帰テスト:
`crates/denno-cli/tests/config_diag_allowlist_1679.rs`。

設定ファイル (`key = value`) の解析エラーも同じ規約で、秘密名キーの値は
`<redacted>` に置き換える (`show_config_value`)。未対応の値・整数として読めない
値・値の後ろの余分な文字のいずれでも、キー名と行番号は残し、生値は出さない。
回帰テスト: `crates/denno-cli/tests/config_doctor_audit_1851.rs`。

### 5.5 ボディ JSON のパースエラー

ボディの JSON 型違いは 400 で返すが、`serde_json` のメッセージは受け取った値を
引用する (`invalid type: string "sk-...", expected i64`)。`json_body_error_message`
が引用された値だけを `<redacted>` に置き換え、`invalid request body: ...` の形に
そろえる (`crates/denno-server/src/lib.rs` の `redact_quoted_values`)。エラーの
種類・行・列は残すが、値は応答本文にも応答ヘッダにも出さない。対象は
`/v1/messages`, `/v1/messages/count_tokens`, `/v1/chat/completions`,
`/v1/completions`, `/api/chat`, `/api/generate`, `/api/show`。
回帰テスト: `crates/denno-server/tests/error_json_redact_2354.rs`。

### 5.6 エラー応答

- 認証失敗は固定文言 `invalid x-api-key` で、送信値もキー本数も出さない。
- `resolve_api_keys` / `parse_api_keys` は値をログに出さない。起動ログは本数のみ。
- 回帰テスト: `crates/denno-server/tests/auth_951.rs`
  (`responses_never_leak_a_configured_key`)。

### 5.7 注意

- キーを環境変数で渡すと `ps` / `/proc/<pid>/environ` / シェル履歴に残り得る。
  `--api-key` もプロセス引数に残る。共有ホストでは設定ファイル + 環境変数注入
  (systemd `EnvironmentFile` 等) を推奨する。
- ログは有界キューで、消費者が詰まると行が破棄される (可用性の設計)。監査目的の
  完全なログを期待しない。

---

## 6. 信頼できないファイルの割当上限

### 6.1 GGUF (`crates/denno-engine/src/gguf.rs`)

`parse_fields` はヘッダを読む段階で次を検査する。

- magic が `GGUF`、version が 2 か 3。
- `kv_count` / `tensor_count` は `u64` だが、そのまま `Vec::with_capacity` に
  渡さない。各エントリの最小消費 (kv 12 B / tensor 24 B) を掛けてバッファ長を
  超えるなら `EOF` エラーにする。巨大な宣言値で容量計算が破綻しない。
- 文字列は長さを `usize` に変換し、`checked_add` で `pos + len` の桁溢れを
  `EOF` エラーへ落とす。溢れたまま比較してスライスで panic しない。
- テンソルの `n_dims` は 4 以下。次元の積と `nbytes` は `checked_mul` /
  `checked_add` で計算し、溢れはエラー。
- 単一ファイル内のテンソル名重複は破損としてエラー。
- メタデータ配列の要素数は信頼せず、`Vec::with_capacity` の容量を
  `min(count, 1<<20, バッファ長)` に切る (4 B の入力から数十 MB を確保しない)。

テンソルのデータ範囲は `tensor_abs_range` が
`data_start + offset` / `+ nbytes` を `checked_add` で計算し、`end` が mmap 長
以下であることを保証する。全テンソルを一括検査する `validate_layout` は
`DENNO_GGUF_VALIDATE_LAYOUT=1` のとき `open` / `open_split` が自動で呼ぶ
(既定 off。壊れたファイルは各テンソルの実体アクセス時に同じ検査で落ちる)。
回帰テストは `gguf.rs` 内の `t912_*`。

### 6.2 DNKVSNAP (`crates/denno-engine/src/kv_snapshot.rs`)

KV スナップショットのヘッダ (72 B) とペイロードを `decode` が検証する。

- magic `DNKVSNAP`、version 1、`header_len == 72`。
- `payload_len` が実ファイルのペイロード長と一致すること。
- FNV-1a 64 の checksum が一致すること (検証は復元先キャッシュを書き換える前)。
- `kv_dim != 0`、`n_tokens * kv_dim` は `checked_mul`。
- 読み出しは `Reader::take` が `checked_add` で範囲を検査する。
- 復元 (`load`) は、モデル指紋・プロンプト hash・`n_tokens`・層数・`kv_dim`・
  GDN スロット長を**すべて**ライブのキャッシュと突き合わせてから
  `cache.restore` する。1 つでも違えばキャッシュは元のまま。
- ディスク使用量は `DENNO_KV_SNAPSHOT_MB` (既定 512 MiB、0 = 無制限) で抑え、
  1 本で上限を超えるなら `QuotaExceeded`。書き込みは一時ファイル + `fsync` +
  `rename`。

**残る前提**: ヘッダの `n_layers` (u32) や GDN の `conv_len` / `ssm_len` (u64) は
`with_capacity` / 長さ計算に使われる。壊れた値を入れると大きな確保を試み得る
(読み出しは直後に EOF で失敗するが、確保自体は走る)。この形式は運用者が管理する
ローカルキャッシュを前提にしており、`DENNO_KV_SNAPSHOT_DIR` を信頼できない
ファイルの置き場にしないこと。

---

## 7. `denno-view` の zero-CDN と公開面

### 7.1 zero-CDN

view は外部 CDN に依存しない。すべてのアセットをバイナリに埋め込む。

- `/3d` の importmap は bare specifier `three` と `three/addons/` を同一オリジンの
  `/vendor/three.module.js` / `/vendor/addons/` へ解決する
  (`crates/denno-view/src/index3d.html`)。
- `/vendor/*` ハンドラは `include_bytes!` で three.js 本体と addons 11 ファイルを
  配信する (`crates/denno-view/src/main.rs` の `vendor`)。存在しないパスは 404。
- HTML に外部 `<script src>` / `<link href>` は無い (favicon は `data:`)。`.mjs` は
  すべて同一オリジンから配信する。
- したがってブラウザは denno-view 以外のオリジンへ静的アセットを取りに行かない。
  回帰テスト: `crates/denno-view/tests/assets_audit_1309.rs`。

CSP は `security_headers` ミドルウェアが全応答に付ける (§3.3)。zero-CDN は
「外部参照が無い」構造に加えて、`default-src 'self'` / `script-src 'self'` の
CSP でも強制する。ワイルドカード・外部スキーム・`unsafe-eval` は入れない。
回帰テスト: `crates/denno-view/tests/view_security_headers_3084.rs`,
`view_csp_headers_edge_2594.rs`, `csp_routes_edge_1724.rs`。

### 7.2 公開面

- 待受は `0.0.0.0:8093` 固定 (§1)。認証・CORS 許可一覧・レート制限は無い。
  ボディ上限は axum の既定 (2 MiB) だけで、`denno-server` のような設定可能な
  上限は無い。
- `POST /chat` は上流 `{api}/v1/messages` へ中継するが、転送するヘッダは
  `content-type` だけ。`x-api-key` / `authorization` は転送しない。上流が認証を
  要求する構成では view 経由のチャットは 401 になる (資格情報を漏らさない代わり)。
- `/api/*` も同様に `content-type` とボディだけを中継する。
- `/code/src` はサーバ / エンジンのソースを JSON で返す。ビューワを公開しない。
- `VIEW_UPSTREAM` / `VIEW_RECORD` / `VIEW_REPLAY` / `VIEW_CAPTURE` /
  `VIEW_TOKENIZER` はローカルのファイルパスや上流 URL を読む。多人数で共有しない。
- 外向きに出す場合はリバースプロキシで認証・TLS・レート制限を掛け、ポート公開を
  絞る。

---

## 8. `denno serve-flash` の差分

serve-flash は `denno-server` のミドルウェアを使わない別実装 (`serve_flash.rs` と
`serve_flash_http.rs`)。`check_auth` / CORS 許可一覧 / レート制限は無い。ボディ
上限は独自の env だけで、既定値も `denno serve` と違う。

| 機能 | `denno serve` | `denno serve-flash` |
|---|---|---|
| API キー認証 | あり (定数時間) | なし |
| CORS 許可一覧 | あり (既定ループバック) | なし (`Access-Control-Allow-Origin: *` 固定) |
| ボディ上限 | あり (既定 16 MiB、CLI + env) | あり (既定 64 MiB、`DENNO_FLASH_MAX_BODY` のみ) |
| レート制限 | あり (任意) | なし |
| 既定待受 | `127.0.0.1:8080` | `127.0.0.1:8098` |

公開するならリバースプロキシ側で認証・ボディ上限・レート制限を必ず掛ける。

### 8.1 HTTP/1.x の framing

要求行・ヘッダ・本文の読み取りは `crates/denno-cli/src/serve_flash_http.rs` が
担当し、曖昧な framing は fail-closed で 4xx にする (front proxy との解釈差を
smuggling に使わせない)。

- 版は `HTTP/1.0` と `HTTP/1.1` だけ。それ以外 (HTTP/2 preface を含む) は 400。
  `HTTP/1.1` は空でない `Host` が必須。
- 行末は CRLF のみ。bare LF と行内の CR は 400。
- `Content-Length` は ASCII 数字のみ (`+3` / `-1` / `3, 3` / `0x10` は 400)。
  重複は同じ値だけ許し、食い違えば 400。
- `Transfer-Encoding` と `Content-Length` の併用は 400。`identity` 以外の
  transfer coding (chunked を含む) は未対応で 400。
- 上限は `DENNO_FLASH_MAX_LINE` (既定 8 KiB) / `DENNO_FLASH_MAX_HEADERS`
  (既定 100) / `DENNO_FLASH_MAX_BODY` (既定 64 MiB)。行長・本数超過は 431、
  本文長超過は割り当て前に 413。
- 0 バイト接続は正常終了、改行前・本文不足の部分 EOF は 400、読み取り待ちの
  失敗は 408。どの壊れ方でも panic せず、応答に内部パスを出さない。

回帰テスト: `crates/denno-cli/tests/serve_flash_http_audit_2101.rs`。

---

## 9. ハードニング・チェックリスト

1. 外向き公開は TLS + 認証付きリバースプロキシの背後に置く。
2. `denno serve`:
   - `--host 0.0.0.0` にするなら `--api-key` / `--api-keys` / `DENNO_API_KEYS` を
     必ず設定する。
   - 別オリジンのブラウザから使うときだけ `--cors-origin` を明示する (`*` は
     最終手段)。
   - 公開するなら `DENNO_RATE_LIMIT_RPM` と `--max-body-mb` を実運用に合わせる。
   - `--request-timeout-secs` を設定し、1 本の長時間生成がキューを占有しない
     ようにする。
3. `denno serve-flash`: ループバック既定を崩さない。公開時はプロキシで認証・
   上限を掛ける (§8)。
4. `denno-view`: `0.0.0.0` 固定なので、ファイアウォール / ポート公開で到達範囲を
   絞る (§7)。
5. `DENNO_TELEMETRY` は必要なときだけ有効にする (`/v1/telemetry/ws` は認証なし)。
6. API キーは環境変数 / 設定ファイル経由で渡し、シェル履歴やドキュメントに
   残さない (§5.7)。
7. `/metrics` の公開範囲を確認する (モデル名・トラフィック量が見える)。
8. `DENNO_KV_SNAPSHOT_DIR` に信頼できないファイルを置かない (§6.2)。

---

## 10. 検証手順

### 10.1 シンボルの実在確認

```sh
grep -n "fn constant_time_eq\|fn check_auth\|fn parse_api_keys\|fn resolve_api_keys" \
  crates/denno-server/src/lib.rs
grep -n "fn header_hygiene\|fn sanitize_request_id_bytes\|fn body_limit_middleware" \
  crates/denno-server/src/lib.rs
grep -n "SENSITIVE_QUERY_NAMES\|fn redact_path_and_query\|fn access_log_line" \
  crates/denno-server/src/logging.rs
grep -n "fn is_secret_key\|pub const REDACTED" crates/denno-cli/src/doctor.rs
grep -n "fn is_secret_name\|NON_SECRET_VALUE_NAMES\|fn show_config_value" \
  crates/denno-cli/src/config.rs
grep -n "fn json_body_error_message\|fn redact_quoted_values" \
  crates/denno-server/src/lib.rs
grep -n "fn parse_request_line\|fn read_line_limited\|DEFAULT_MAX_BODY" \
  crates/denno-cli/src/serve_flash_http.rs
grep -n "fn parse_fields\|fn tensor_abs_range\|fn validate_layout" \
  crates/denno-engine/src/gguf.rs
grep -n "pub const MAGIC\|fn decode\|fn load\b" crates/denno-engine/src/kv_snapshot.rs
grep -n "fn vendor\|importmap\|/vendor/" crates/denno-view/src/main.rs \
  crates/denno-view/src/index3d.html
```

### 10.2 既定値・上限の確認

```sh
grep -n "DEFAULT_MAX_BODY_MB\|MAX_BODY_MB_LIMIT" crates/denno-server/src/lib.rs
grep -n "DEFAULT_MAX_QUEUE_DEPTH\|MAX_QUEUE_DEPTH_LIMIT" crates/denno-server/src/lib.rs
grep -n "DEFAULT_REQUEST_TIMEOUT_SECS\|MAX_REQUEST_TIMEOUT_SECS" crates/denno-server/src/lib.rs
grep -n "DEFAULT_DRAIN_TIMEOUT_SECS\|MAX_DRAIN_TIMEOUT_SECS" crates/denno-server/src/lifecycle.rs
grep -n "fn default_burst\|RATE_LIMIT_RPM_ENV" crates/denno-server/src/ratelimit.rs
grep -n "DEFAULT_QUOTA_MB\|DENNO_KV_SNAPSHOT_MB" crates/denno-engine/src/kv_snapshot.rs
```

### 10.3 テストゲート

```sh
CARGO_TARGET_DIR=/work/target-dev5 cargo test --release -p denno-server \
  --test docs_consistency_1249
```

本書自体の環境固有情報 (LAN 私有 IPv4 / ホスト内部パス) の混入は
`docs_consistency_1249` が docs 全体を走査して検出する。関連する回帰テスト:

- 認証: `auth_951`, `auth_edge_1159`, `anthropic_headers_1709`
- CORS: `cors_916`, `cors_edge_1094`
- ボディ上限: `body_limit_946`, `body_limit_edge_1154`
- レート制限: `ratelimit_931`, `ratelimit_edge_1139`,
  `ratelimit_burst_audit_1826`
- ヘッダ衛生: `header_hygiene_1036`, `compat_501_edge_1389`
- 秘密非漏洩: `startup_summary_971`, `secret_redaction_1496`,
  `config_diag_allowlist_1679`, `config_doctor_audit_1851`,
  `error_json_redact_2354`
- serve-flash framing: `serve_flash_http_audit_2101`
- view アセット: `assets_audit_1309`, `csp_routes_edge_1724`
