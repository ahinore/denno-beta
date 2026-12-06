# 自作LLMサーバー denno-beta アーキテクチャ解説

> Rustで書いたAnthropic Messages API互換のLLMサーバー。
> LLMの動作原理(トークン化 → forward pass → サンプリング → デコードループ)をコードで理解することを目的に、**推論カーネルを完全自前実装**している(candle等の既存LLMライブラリは不使用)。
> リポジトリ: https://github.com/ahinore/denno-beta
> 構成の参考: ashhart/TensorFold (Zig製の同種サーバー)
> 開発の経緯・計測データは [開発史（巻に分けた読み物）](history/README.md) へ

---

## 1. 目的と設計方針

- 推論カーネルを**完全自前実装**したRust製LLMサーバー(Anthropic Messages API互換)
- 目的はLLMの動作原理のコードによる理解 → 既存推論ライブラリは不使用
- 単一バイナリ・seed固定のexact decoding(同seed+温度0なら**ビット完全同一出力**)・CPUのみで動作し、CUDA による GPU オフロードは `--features cuda` ビルドの optional(§8・線形層等は CPU とビット一致)
- 最適化・並列化をしても「同一入力→同一出力」を壊さないことを最優先の規律とする
- 運用方針: **ホストはクリーンに保ち、すべてDocker内で完結**

## 2. 全体アーキテクチャ

```mermaid
flowchart LR
    subgraph CLI["denno-cli (単一バイナリ)"]
        A[pull / models / info / generate / serve]
    end
    subgraph Server["denno-server (axum)"]
        B["POST /v1/messages<br/>(非ストリーミング + SSE)"]
        C["GET /v1/models, /health"]
        S[scheduler<br/>有界キュー + 連続バッチング]
    end
    subgraph Engine["denno-engine (推論コア)"]
        D[tokenizer<br/>HF tokenizers + chat template]
        E["model<br/>GPT-2 / Qwen2(Llama系) / Qwen3.5(GDN)"]
        F[KvCache<br/>スロットプール + prefix cache]
        G["Sampler<br/>greedy / temperature / top-p / top-k<br/>repetition penalty (A2.5)"]
        T[tensor<br/>sgemm / norm / rope]
        Q[quant<br/>int8 + SIMD i8×i8]
        U["cuda<br/>GPU オフロード (--features cuda)"]
        P[prof<br/>セルフプロファイラ]
        TL[telemetry<br/>捕捉フック]
    end
    subgraph View["denno-view (可視化中継・別プロセス)"]
        V[ダッシュボード<br/>WS multiplex + /chat プロキシ]
    end
    A --> B --> S --> D --> E --> T
    E --> F
    E --> G
    E --> Q
    E --> U
    TL -.->|観測のみ| W2[GET /v1/telemetry/ws]
    W2 --> V
```

- **単一バイナリ** `denno`(cli/server/engine + telemetry)に加え、可視化中継の `denno-view` を別プロセスで動かすcargoワークスペース
- Qwen2.5-0.5B〜7B-Instruct・GPT-2 124M・**Qwen3.5(GDN・GGUF ローダ経路・§12)**が動く。既定は CPU のみ、`--features cuda` ビルドで重み/KV/隠れ状態の VRAM 常駐+カーネルオフロード(§8)
- 推論は `std::sync::Mutex<Engine>` で保護しつつ、**スケジューラが1 forward単位でステップ実行**し、decode中にも新規prefillを割り込ませる(P4、P6で連続バッチング化)

```
denno-beta/
├── Cargo.toml                 # workspace (profile.dev opt-level=2)
├── .cargo/config.toml         # rustflags = ["-C", "target-cpu=native"]
├── crates/
│   ├── denno-engine/src/
│   │   ├── tensor.rs          # 行列積・正規化・RoPE・活性化
│   │   ├── quant.rs           # int8量子化 + SIMD i8×i8ドット積 (NEON/AVX2)
│   │   ├── kv_cache.rs        # KVキャッシュ (truncate で prefix cache)
│   │   ├── prefix_cache.rs    # マルチエントリ LRU prefix cache
│   │   ├── sampler.rs         # 温度/top-k/top-p サンプリング + repetition penalty (A2.5)
│   │   ├── load.rs            # safetensors 読み込み (単一/分割shard、F16/BF16→f32)
│   │   ├── tokenizer.rs       # tokenizer.json + minijinja chat template
│   │   ├── engine.rs          # begin/step_chat(): prefill→decode ステッパ
│   │   ├── cuda.rs            # CUDA カーネル呼び出し+GPU チェーン (feature "cuda"・§8)
│   │   ├── gguf.rs            # GGUF コンテナ/KV/テンソル読み込み (§12)
│   │   ├── kquant.rs          # GGML k-quant/IQ dequant (llama.cpp bit-exact)
│   │   ├── kquant_tables.rs   # ↑の自動生成テーブル (手編集禁止)
│   │   ├── prof.rs            # セルフプロファイラ (DENNO_PROFILE=1)
│   │   └── model/
│   │       ├── mod.rs         # Model トレイト + load_model ディスパッチ
│   │       ├── gpt2.rs        # GPT-2 (LayerNorm + GELU)
│   │       ├── llama.rs       # Llama/Qwen2 (RMSNorm + RoPE + SwiGLU + GQA)
│   │       ├── qwen35.rs      # Qwen3.5 ハイブリッド (GDN + full attention・§12)
│   │       └── gdn.rs         # Gated DeltaNet 数値コア (逐次 AR 形式)
│   ├── denno-server/src/
│   │   ├── lib.rs             # axum HTTPサーバー + SSE + テレメトリWS
│   │   └── scheduler.rs       # 有界キュー + 連続バッチング実行ワーカー
│   ├── denno-telemetry/src/   # テレメトリフレーム形式(依存ゼロ・DNTL+f16/varint)
│   ├── denno-view/src/        # 可視化中継サーバー(dashboard + WS multiplex + /chat)
│   └── denno-cli/src/         # clap サブコマンド + HF ダウンロード
└── docs/                      # API仕様・アーキテクチャ解説/開発履歴(日英)
```

## 3. リクエストから応答までの推論フロー

```mermaid
flowchart TB
    REQ["POST /v1/messages"] --> AUTH{"api key 検証<br/>model 名検証"}
    AUTH -->|"queue 満杯"| E503["503 overloaded_error"]
    AUTH --> TOK["tokenizer<br/>apply_chat_template → encode"]
    TOK --> SUB["scheduler.submit_chat<br/>有界キュー(mpsc sync_channel)"]
    SUB -->|"キュー満杯"| E503
    SUB --> W["ワーカー(単一スレッド)"]
    W --> ADMIT["admit: begin_chat<br/>chat template / max_tokens クランプ"]
    ADMIT --> PC{"prefix cache<br/>LCP 最大エントリ?<br/>(recurrent は prompt 全長一致のみ)"}
    PC -->|"ヒット"| TR["KV 再利用 (truncate)・recompute は差分のみ<br/>recurrent は KV+GDN 状態をペア復元 (truncate 不可)"]
    PC -->|"ミス"| PF["全 prompt を prefill<br/>(重み × 入力の GEMM)"]
    TR --> LIVE["live セッション"]
    PF --> LIVE
    LIVE --> LOOP["step_chat × N<br/>(エンジン mutex を 1 forward ずつ)"]
    LOOP --> PULL["ステップ間に新規到着を pull<br/>(スロットに空きがあれば admit)"]
    PULL --> BATCH["decode は全常駐セッションを<br/>1 forward にまとめる(P6)"]
    BATCH --> STOP{"停止条件?<br/>EOS / max_tokens / stop_seq"}
    STOP -->|"継続"| SAMP["sampler<br/>greedy / temperature / top_p / top_k<br/>repetition penalty (A2.5)<br/>seed 固定で決定論"]
    SAMP --> LOOP
    STOP -->|"停止"| OUT["ChatOutput<br/>text / stop_reason / usage"]
    OUT --> RESP["JSON または SSE<br/>(event: 行 + keep-alive 2秒)"]
```

### ポイント

- **prefill**(プロンプト全部を一括forward)と**decode**(1トークンずつ)の2段構成は実製品と同じ。prefillはバッチ行列積、decodeはmatvec
- **キューと503**: 同時受け付けは有界チャネル。実行中+待ち行列が満杯の間に来たリクエストは即 `503 overloaded_error`。進行中セッションは `MAX_ACTIVE_SESSIONS = 4` に制限
- **prefix cache**: promptトークン列とKVスナップショット群から**LCP(共通接頭辞)最大のエントリ**を選び、一致分だけKVを再利用。トークン予算(既定32k)超過でLRU退避。「直近」ではなく「LCP最大」を選ぶのが交互セッションでヒットさせる要点
- **step_chat の細分化**: エンジンmutexは1 forward分だけ取得。decode中でも新規のadmit/prefillが割り込め、常駐セッションのdecodeは1 forwardにまとめられる(§6.1)
- **決定論の担保**: samplerはseed固定、各ドットの累積順序を固定。同一入力→ビット同一出力。int8モードはアクティベーション量子化によりfp32と出力が異なるが、int8内では決定論
- **max_tokens クランプ**: context超過のmax_tokensはAnthropic APIなら400だが、学習用としてcontextに収まる範囲へクランプして続行

## 4. KVキャッシュ (kv_cache.rs)

Transformerのattentionは「過去の全トークンのK(鍵)とV(値)」を必要とする。生成1トークンごとに過去全部を再計算する代わりに、各層のK/Vをキャッシュし**新しいトークンの分だけ追記**する。

```rust
pub struct KvCache {
    n_layers: usize,   // 24 (Qwen2.5-0.5B)
    kv_dim: usize,     // kv_heads(2) × head_dim(64) = 128
    max_len: usize,    // 32768
    len: usize,        // 書き込み済みトークン数
    k: Vec<Vec<f32>>,  // 層ごとに [max_len, kv_dim] の連続バッファ
    v: Vec<Vec<f32>>,
}
```

- `advance(n)`: nトークン書き終えたら `len` を進める
- `truncate(len)`: `len` まで戻す(prefix cache用。戻した領域はstaleだがattentionは `0..len+n` しか参照しないため読まれず、次のforwardで上書きされる)
- 起動時に一括確保し、リクエスト間で再利用(再アロケートしない)
- **スロットプール**: エンジンは `caches: Vec<KvCache>`(環境変数 `DENNO_BATCH_SLOTS`、既定4)を持ち、セッションは完了まで自スロットを占有する(P6の連続バッチング。スロット内のKV行とcached_promptsは完了後も残置し、同一接頭辞の次セッションがtruncateのみで再利用できる)
- **サイズ感**: トークンあたり = 24層 × 128次元 × 2(K+V) × 4バイト = **約24.6KB/トークン**。コンテキスト最大で約800MB。Qwen2の**GQA**で、K/Vは2ヘッド分だけ保存し14個のqヘッドから共有する

## 5. 演算カーネル (tensor.rs / quant.rs)

重いGEMMは `matrixmultiply::sgemm`(AVX2/AVX512対応)に委譲し、rayonで並列化。

| 関数 | 役割 |
|---|---|
| `matmul(a, b, m, k, n)` | c = a@b (b: [k,n] row-major) |
| `matmul_bt(a, b, m, k, n)` | c = a@b^T (b: [n,k] nn.Linear形式) |
| `matvec_bt(a, b, k, n)` | m=1専用。**出力列分割で並列化**(下記) |
| `sgemm_acc(...)` | c += α·a@b^T (attentionのscores用) |
| `rmsnorm / layernorm` | 正規化 |
| `rope_rows` | RoPE (rotate_half方式) |
| `silu / gelu / softmax / add_bias` | 要素ごと演算 |

### decodeの並列化ポイント

prefillの行列積はmが大きいのでAの行で分割できるが、**decodeはm=1のmatvec**でA側に分割余地がない。代わりに出力列(=Bの行)で分割する:

```rust
c.par_iter_mut().enumerate().with_min_len(64).for_each(|(j, cj)| {
    *cj = dot(a, &b[j*k..][..k]);   // 出力jは独立なので並列化できる
});
```

### バッチdecodeカーネルと「順序保存SIMD」(P6/P9)

複数セッションのdecodeを1 forwardにまとめるバッチカーネル `matvec_rows_bt`(fp32)/`matvec_rows_bt_i8`(int8)には、**各出力要素のk累積を単独matvecと完全一致させる**という契約がある。ここでのSIMDの張り方は決定的に重要:

| 方向 | fp32 | int8 |
|---|---|---|
| **k方向**(内積の長さ) | ❌ 不可 — 部分和の順序が変わりビット非同一 | ⭕ 可 — i32累積は結合則が成立(SDOT) |
| **i方向**(バッチのセッション) | ⭕ 可(P9) — 各要素のk累積は逐次のまま4レーン同時 | (SDOTで十分) |
| **j方向**(出力チャネル) | ⭕ 可 — 独立チェーンとしてILPに使う | ⭕ 可 |

P9のfp32カーネルの構造:

```text
アクティベーション a[m,k] を [k][mp] に転置(ゼロパディング)
→ 4出力チャネル × 4バッチレーンを同時処理:
   acc[t] += vld1q(at + d*mp) * dup(row_t[d])   // vmul + vadd 分離命令
各レーンのd累積は厳密に逐次、FMA不使用(積と加算の丸めを分離)
→ どの行も matvec_bt とビット一致
```

カーネル単体で単独matvec×4比 **3.9〜5.9倍**(0.5B形状、m=4)。バッチdecodeの線形層はこれで重み帯域律速(soloと同じ)に戻った。バッチ時の残りの律速はattention本体(セッション毎の逐次処理)。

### int8量子化+SIMDカーネル (quant.rs)

- `--quant int8` で有効(opt-in)。fp32デフォルトは完全に変更なし
- 線形層の重みをロード時にper-channel scaleでオフライン量子化(**embedding は常にfp32**)
- decode時は**アクティベーションを動的量子化**し、真のi8×i8整数ドット積をSIMDで実行
  - aarch64: NEON `vdotq_s32`(FEAT_DotProd)/ x86: AVX2 `_mm256_madd_epi16`(`target_arch` cfg切替)
  - i32累積は結合則が成立するため、SIMDとスカラー参照が**ビット一致**(決定論維持)
- 効果: カーネル単体でfp32比5.4〜12.9倍、e2e decode 約14.4 → 約51 tok/s

### プロファイラ (prof.rs)

`DENNO_PROFILE=1` で有効化。リクエスト完了時に各フェーズ(embed/rmsnorm/rope/qkv/attn/oproj/gate_up/swiglu/down/lm_head/sampler/detok)の累積時間をログ出力。無効時はオーバーヘッドゼロ、数値経路に触れない。計測データは [計測・検証の巻](history/70_infra.md) の P7.5 の項を参照。

#### prefill / decode の分離と attn_core の内訳 (s57)

従来は 1 本の累積表だったため、decode (ステップ数ぶん積み上がる) の寄与が prefill の内訳を隠していた。現在は **3 表**をこの順に出す。

1. `[prefill]` — `tokens.len() > 1` の forward で計上された分
2. `[decode]` — 1 トークン forward (solo chain / per-op 経路) とバッチ decode で計上された分
3. `[cumulative]` — 従来表。各 op = prefill + decode、TOTAL も従来と同値 (互換用)

フェーズ切替は thread-local 1 個 (`prof::set_phase` / `with_phase`)。モデルは forward 入口で自分のフェーズを確定する (llama: `n>1` なら prefill、qwen35: prefill 専用関数とそれ以外)。PROFILE 無効時は `set_phase` を呼ばないので完全 no-op。

`attn_core` は **GDN (linear attention) と full attention を別バケット** (`attn_gdn` / `attn_full`) に積み、生の `attn_core` 行はその**合計**のまま出す (表構造は不変・内訳は直下のインデント行)。

```
  [prefill] total 32724.0 ms
  op                     ms    calls   share tok/call    via
  attn_core          18120.0      704   55.4%    256.0  mixed
    attn_gdn         12000.0      608   36.7%        -       
    attn_full         6120.0       96   18.7%        -       
```

列の意味:

| 列 | 意味 |
| --- | --- |
| `ms` | その op の累積時間 |
| `calls` | バケットへの計上回数 |
| `share` | フェーズ内合計に対する比率 (cumulative 表は `cum%` = 降順累積比率) |
| `tok/call` | 1 call あたりの平均トークン数 (**バッチ幅**)。prefill の GEMM なら ≈ 入力長、decode chain なら 1、`lm_head` は常に 1 |
| `via` | 実際に走った先: `gpu` = 全 call が GPU 経路 / `cpu` = GPU 経路が 1 度も発動せず / `mixed` = 両方 / `cpu*` = その op に GPU 選択肢が無い (CPU 要素演算・メモリコピー) |

`tok/call` が 1 なのに `via=gpu` なら「GPU に 1 トークンずつ投げている」= バッチ化の余地、`tok/call` が大きく `via=cpu` なら「CPU で一括 GEMM」= GPU 化の余地、という読み方をする。

`d2h_state` は従来どおり細分行 (`d2h_logits_wait` / `d2h_logits_copy` / `d2h_logits_pfhold` 等) を直下に出す。**注**: llama の prefill デバイスチェーン (`forward_prefill_gpu`) は qkv GEMM+rope と FFN (gate/up+swiglu+down) をそれぞれ 1 ディスパッチに融合しているため、前者は `qkv_proj`、後者は `gate_up_proj` に計上される (内部の `swiglu` / `down_proj` は分離できない)。GPT-2 は独自アーキテクチャ (bias/LayerNorm/GELU) のため現状プロファイル非対応。

## 6. HTTPサーバー (denno-server)

axum + tokio。Anthropic Messages API互換。

### エンドポイント
- `POST /v1/messages` — 非ストリーミング / SSEストリーミング(`"stream": true`)
- `GET /v1/models`, `GET /health`
- 認証: `x-api-key` ヘッダ(オプション)
- エラーはAnthropic形式: `{"type":"error","error":{"type":"...","message":"..."}}`

### SSEイベント列(Anthropic互換)

```
event: message_start        → メタデータ + usage(input_tokens)
event: content_block_start  → 空のtextブロック
event: ping
event: content_block_delta  ×N → {"delta":{"type":"text_delta","text":"..."}}
event: content_block_stop
event: message_delta        → stop_reason (end_turn/max_tokens/stop_sequence)
event: message_stop
```

実装上の重要ポイント:
- **各イベントに `event: <type>` 行が必要**。これが無いとHermesのクライアントが即パース失敗して無限リトライする
- **2秒間隔のkeep-alive**: prefill中にイベントが途切れるとクライアントがアイドルタイムアウトで切断するため
- 生成は `tokio::task::spawn_blocking` で別スレッドに追い出し、mpscチャネル経由でSSEに流す

### 6.1 連続バッチング(scheduler.rs + engine.rs、P6)

ワーカースレッド1つが**常駐セッション群**をまとめて進める。KVキャッシュは**スロットプール**(`DENNO_BATCH_SLOTS`既定4)で、セッションは完了まで自スロットを占有する(旧suspend/restoreローテーションは廃止)。

```mermaid
flowchart TB
    REQ["新リクエスト"] --> Q["有界キュー<br/>(満席なら 503)"]
    Q --> W{"空きスロット?<br/>active < MAX_ACTIVE"}
    W -->|あり| ADM["install_session<br/>空きスロット選定<br/>(LCP最大のスロットを優先)"]
    W -->|なし| WAIT["キューで待機"]
    ADM --> PRE{"prefill済?"}
    PRE -->|未| PF["step_chat: 残りプロンプトを<br/>1回のforwardで処理"]
    PRE -->|済| DEC
    PF --> DEC["step_chat_batch:<br/>全常駐セッションのサンプル+終了判定を個別に、<br/>forwardは 1回の forward_batch にまとめる"]
    DEC --> DONE{"全員完了?"}
    DONE -->|いいえ| W
    DONE -->|完了セッションあり| REL["release_session:<br/>スロット解放(prefix storeへのKV退避は<br/>prefill 直後に実施済み・A4)<br/>KV行とcached_promptsは残置<br/>→ 次セッションがゼロコピーlive再利用"]
    REL --> W
```

exactnessの根拠は2段:
1. **カーネル** — `matvec_rows_bt`/`matvec_rows_bt_i8` は各出力要素のk方向累積順が単独matvec(`matvec_bt`)と完全一致(sgemmは使わない)。rayonは行ブロック分割なので各要素の加算列は不変
2. **サンプラ** — 各セッションが独立したRNGを持つため、どのセッションと同時に実行しても出力は単独実行とビット同一(実機でfp32/int8とも4セッション同時=soloを確認)

スループットは0.5Bでfp32 1.35倍/int8 1.7倍(b=4)。0.5Bはb=4で旧fp32カーネル(スカラー)が演算律速に遷移したが、P9の順序保存SIMDでバッチ線形層は重み帯域律速(solo相当)に戻った。一方 3B int8(b=2)ではステップ時間ほぼ不変(78ms→81ms)で集約1.6倍=まだ帯域律速。**大型モデルほどバッチ効果が素直に効く**。バッチ時の残りの律速はattention本体(セッション毎の逐次処理)。

## 7. モデルの違い

### 7.1 ファミリー判定

`load_model()` が `config.json` の `model_type` を見てファミリーを決める。共通インターフェースは `Model` トレイト(`forward(tokens, cache) → logits`)だけ。エンジン・スケジューラ・サーバーはファミリーを意識しない。

```mermaid
flowchart LR
    A[config.json] -->|"model_type = gpt2"| B[Gpt2<br/>model/gpt2.rs]
    A -->|"model_type = qwen2"| C[LlamaQwen2<br/>model/llama.rs]
    A -->|"GGUF: arch = qwen35"| Q35["Qwen35<br/>model/qwen35.rs (§12)"]
    A -->|その他| D[エラー<br/>未対応の model_type]
    B --> E[Model トレイト<br/>forward / new_cache / eos_ids / context]
    C --> E
    Q35 --> E
```

### 7.2 アーキテクチャ比較

| 項目 | GPT-2 (`gpt2.rs`) | Qwen2 / Llama系 (`llama.rs`) |
|---|---|---|
| 位置エンコーディング | 学習済み絶対位置 `wpe` [ctx, e] | **RoPE**(rope_theta、既定100万) |
| 正規化 | LayerNorm(重み+bias) | **RMSNorm**(biasなし、eps) |
| 活性化関数 | GELU | **SwiGLU**(gate/up を分け、silu×down) |
| Attention | MHA(3e を1つの Conv1D `c_attn` で出す、biasあり) | **GQA**(q/k/v を独立の Linear で出す、biasなし) |
| Q/K/V ヘッド | Q=KV(全ヘッド) | KV ヘッド数は config(`0.5B`: Q14/KV2、`7B`: Q28/KV4) |
| lm_head | tied(`wte` を転置使用) | config の `tie_word_embeddings` で切替(3B/7B は untied → 独立 `lm_head.weight`) |
| EOS トークン | 1つ | **複数あり得る**(generation_config から2つ読む) |
| 重みの形 | `[out, in]`(Conv1D形式)→ `bt` カーネル | `[in, out]` → 通常の matvec カーネル |
| embedding | `wte` 常に fp32(gather 用) | 同じく常時 fp32(int8 モードでも量子化しない) |

### 7.3 レイヤー内部の処理の違い

**GPT-2 の 1 レイヤー:**

```mermaid
flowchart TB
    X[x 入力] --> N1["LayerNorm(重み + bias)"]
    N1 --> CAT["c_attn: 1つの Conv1D で Q,K,V を連結した<br/>[n, 3e] を一括出力(biasあり)"]
    CAT --> KVW["K, V を KVキャッシュへ書き込み<br/>(全ヘッド分)"]
    KVW --> ATT["causal attention<br/>位置i × ヘッドごとのループで<br/>q·k → softmax → Σ w·v"]
    ATT --> PROJ["c_proj(線形)+ bias"]
    X -->|"residual +"| ADD1[(+)]
    PROJ --> ADD1
    ADD1 --> N2["LayerNorm(重み + bias)"]
    N2 --> FC["c_fc: 4e に線形拡張"]
    FC --> ACT["GELU(活性化)"]
    ACT --> PROJ2["c_proj: e に線形投影"]
    ADD1 -->|"residual +"| ADD2[(+)]
    PROJ2 --> ADD2
```

**Qwen2(Llama系)の 1 レイヤー:**

```mermaid
flowchart TB
    X2[x 入力] --> N1B["rmsnorm(biasなし)"]
    N1B --> QKV["q/k/v を独立の Linear で3回計算<br/>(0.5B は q/k/v に bias あり)"]
    QKV --> R["RoPE 適用<br/>q は全ヘッド / k は kv_heads"]
    R --> KVW2["K, V を KVキャッシュへ書き込み<br/>(kv_heads 分だけ = GQA)"]
    KVW2 --> ATTB["GQA attention<br/>kv-head × group で scores = q@k^T を sgemm 一括計算<br/>→ causal mask → softmax → probs@V も行列積"]
    X2 -->|"residual +"| ADD1B[(+)]
    ATTB --> OP["o_proj(線形)"]
    OP --> ADD1B
    ADD1B --> N2B["rmsnorm(biasなし)"]
    N2B --> GU["gate Linear + up Linear"]
    GU --> SW["silu(gate) × up(SwiGLU)"]
    SW --> DOWN["down Linear"]
    ADD1B -->|"residual +"| ADD2B[(+)]
    DOWN --> ADD2B
```

**プログラム上の差分の要点:**

| 処理 | GPT-2 | Qwen2/Llama系 |
|---|---|---|
| 正規化 | LayerNorm(重み+bias) | rmsnorm(biasなし) |
| Q/K/V の出し方 | **1つのmatmulで連結出力** | **独立のLinearを3回** |
| 位置情報の注入 | なし(埋め込みで加算済み) | **attention直前のRoPE回転** |
| attention本体 | スカラーループ(位置iごと) | **sgemm行列積**(GQA) |
| MLP | 4e拡張 → GELU → 投影 | gate/up → silu×up → down |

最終層後: 両ファミリーとも最終正規化 → lm_head(重み × 隠れ状態)で logits。

### 7.4 GPT-2 のforwardフロー(プログラムの流れ)

`gpt2.rs` の `forward(tokens, cache)` が実行する処理の順序。**プロンプト(prefill)も生成中の1トークンも同じ関数**で、違いはトークン数 n(prefill: プロンプト全体、decode: 1)。

```mermaid
flowchart TB
    TOK["トークン列 tokens[n]"] --> EMB["埋め込み: x[i] = wte[tok_i] + wpe[pos_i]<br/>(位置は学習済みテーブルを直接参照)"]
    EMB --> L["▼ 24層ループ ─────────────────"]
    L --> LN1["layernorm(x) — 重み+bias"]
    LN1 --> QKV["c_attn: 1つの Conv1D で [n, 3e] を一括出力<br/>(Q,K,Vが連結・biasあり) → add_bias"]
    QKV --> KVW["K, V を KVキャッシュへ書き込み<br/>(全ヘッド = e次元)"]
    KVW --> ATT["causal attention:<br/>位置i × ヘッドごとのループで<br/>q·k → softmax → Σ w·v<br/>(スカラーdotの二重ループ)"]
    ATT --> PROJ["c_proj + bias → x に加算(residual)"]
    PROJ --> LN2["layernorm(x)"]
    LN2 --> MLP["mlp: 4e に拡張 → GELU → 投影 → x に加算(residual)"]
    MLP -->|"次の層 / 層終了"| L
    L --> FIN["最終 layernorm"]
    FIN --> LOG["logits = h @ wte^T<br/>(tied: 埋め込み行列を転置使用)"]
```

**特徴**: QKVを1つの大きなmatmulで同時出力する(GEMM 1回で済む=GPU向き)。位置情報は埋め込みの段階で付与済みなのでattention内に位置処理がない。attention本体は「位置iごと・ヘッドごと」の素直なループ構造。

### 7.5 Qwen2/Llama系 のforwardフロー(プログラムの流れ)

`llama.rs` の `forward(tokens, cache)`。同じ「埋め込み→層→logits」の骨格だが、中身が大きく違う。

```mermaid
flowchart TB
    TOK["トークン列 tokens[n]"] --> EMB["埋め込み: x[i] = embed[tok_i]<br/>(位置情報はまだ加えない)"]
    EMB --> L["▼ 24層ループ ─────────────────"]
    L --> N1["rmsnorm(x) — biasなし"]
    N1 --> QKV3["q/k/v を独立の Linear で3回計算<br/>(0.5Bは q/k/v にbiasあり — Llama系には通常ない)"]
    QKV3 --> ROPE["RoPE: q と k に相対位置を回転として注入<br/>(絶対位置テーブルは使わない)"]
    ROPE --> KVW["K, V を KVキャッシュへ書き込み<br/>(kv_heads 分だけ = GQA)"]
    KVW --> ATT["GQA attention (sgemmで一括):<br/>kv-head × group の二重ループだが<br/>scores = q@k^T を行列積で計算<br/>→ causal mask → softmax → probs@V も行列積"]
    ATT --> OPROJ["o_proj → x に加算(residual)"]
    OPROJ --> N2["rmsnorm(x)"]
    N2 --> MLP["gate_proj + up_proj → silu(gate)×up<br/>(SwiGLU) → down_proj → x に加算(residual)"]
    MLP -->|"次の層 / 層終了"| L
    L --> FIN["最終 rmsnorm"]
    FIN --> LOG["logits = lm_head(h)<br/>(untied: 独立重み / tied: embed^T)"]
```

**特徴**:
- **位置情報の注入場所が違う** — GPT-2は埋め込みで足し込むが、Qwen2はattentionの直前でRoPEとしてq/kを回転させる
- **QKVの計算が3つの独立Linear**(Llama系の標準形)。ただし0.5Bはq/k/vにbiasがある(通常のLlama系にない、無視すると出力が崩壊する)
- **attentionがGQA+行列積** — kv-headをgroup個のq-headで共有し、scores計算をsgemm(`sgemm_acc`)に委譲。GPT-2のスカラーループとは構造も速さも違う
- **MLPがSwiGLU** — Linear 2回+要素積+Linear 1回(GPT-2の1 Linear+GELU+1 Linearと違う)

### 7.6 両モデル共通のdecodeステップ(engine.rs)

モデルの差分は上記の `forward` 内部だけ。それを1ステップずつ回すループとサンプリングは共通:

```
step_chat() の 1 ステップ:
  apply_repetition_penalty       ← A2.5: penalty 指定時のみ既出ユニークトークンを抑制 (無効時はビット不変)
  sampler.sample(logits)        ← greedy / temperature / top-k / top-p (seed固定)
  → EOS / stop_sequences 判定
  → tok.decode(全生成) の差分をストリーミング
  → model.forward(&[next], cache)   ← 次の1トークン(prefillは &prompt_ids[lcp..] を一括)
```

prefillとdecodeで `forward` に渡る n が違うだけ、という設計。線形層は n>1 ならGEMM、n=1 なら出力分割並列のmatvec(`apply_bt`)に自動で切り替わる。

P6以降は複数セッション同時実行時に `step_chat_batch` が使われ、線形層は多列版 `apply_batch_bt`(→`matvec_rows_bt`)で1回のforwardにまとめられる(§6.1)。各要素の累積順はn=1のmatvecと一致するため、単独実行とビット同一の出力が保たれる。

### 7.7 Qwen2.5 サイズ別の違い

| モデル | tied | shard | fp32メモリ目安 | 実装上の差分 |
|---|---|---|---|---|
| 0.5B(本番稼働中) | tied | 単一ファイル | ~1GB(重み) | — |
| 1.5B | tied | 単一ファイル | ~3GB | 次元が大きいだけ。**既存バイナリでそのまま動作** |
| 3B | **untied** | **分割**(index.json + 2シャード) | ~12GB | ✅ 対応済み: 分割checkpoint + 非結合 lm_head。fp32 約2 tok/s、int8 約4.7 tok/s |
| 7B | untied | 分割 | ~28GB | ✅ 同コードで検証済み: fp32 約1.2 tok/s、int8 約2.1 tok/s |

- KVキャッシュの1トークンあたりサイズは `2(K,V) × n_layer × n_kv_head × head_dim × 4byte`。0.5Bは32kトークンで約805MB(prefix cacheのトークン予算の根拠)。1.5Bは約1.9GB。7BはGQA(4 KVヘッド)により0.5Bとほぼ同額
- 大型モデルはdecodeが重み帯域律速になるため、`--quant int8` + SIMDカーネルの効果が大きい(3Bでfp32の約2.4倍、7Bで約1.8倍)

### 7.8 モデルロードのフロー

```mermaid
flowchart LR
    PULL["denno pull REPO"] --> HUB["HF hub キャッシュに DL<br/>(単一 model.safetensors)"]
    PULL -->|"3B/7B: index.json"| SHARD["分割 shard を全て DL"]
    SERVE["denno serve REPO"] --> CFG[config.json を読む]
    CFG --> MT{"model_type?"}
    MT -->|gpt2| G2[Gpt2::load]
    MT -->|qwen2| LQ[LlamaQwen2::load]
    G2 --> Q{quant mode?}
    LQ --> Q
    Q -->|fp32| FP[重みをそのまま fp32 で保持]
    Q -->|int8| I8["線形層を per-channel scale でオフライン量子化<br/>(embedding は fp32 維持)"]
    FP --> READY[Model トレイトとして engine に渡す]
    I8 --> READY
```

`WeightStore` が単一/分割checkpointを透過的に扱う。テンソル名から `model.safetensors.index.json` の対応表でshardを解決する。

## 8. CUDA 最適化(実装済み — P17〜B3)

`--features cuda` ビルドで有効。P17 系で decode/prefill 両経路の GPU オフロードを実装し、P19-A1 で Qwen3.5(GDN)へ拡張。**13,252 トークンの cold prefill は 395.8s → 12.2s**(P17k 時点)で、B1 により rmsnorm とホスト往復も構造的に廃止。カーネルは全て自前実装(cuBLAS 不使用)で、PTX はコミット済み `.ptx` を「変更前ソースの再コンパイルが committed PTX と sha256 一致することを先に検証 → 再生成」の手順で管理する。

### 8.1 GPU 経路の全体像

基本構造は**重み・KV ミラー・隠れ状態を VRAM 常駐**させ、CPU は scheduler/tokenizer/sampler を担当する。カーネル呼び出しは `cuda.rs` に集約:

| 経路 | 構成 |
|---|---|
| decode チェーン(P17b/P17c/P17d/P17g/P17h) | 埋め込み → rmsnorm → rope(`dno_rope_qkv`)→ qkv GEMV(int8)→ attention(`dno_attention`+GPU KV ミラー)→ o_proj → swiglu → down が**隠れ状態デバイス常駐・同期なし**で連結。線形層は qkv/gate+up をグループ化呼び出し |
| prefill チェーン(P17i/P17j/P17k+B1) | 長 prefill は tiled int8 GEMM(`dno_gemm_i8`)+ flash 風 online softmax(`dno_attention_prefill`)+ FFN ブロック常駐(gate_up → swiglu → down)。**B1 の `forward_prefill_gpu`(llama 系)**で rmsnorm(`dno_add_rmsnorm`・residual 加算融合)も GPU 化し、「埋め込み 1 回 H2D → 層内全てデバイス常駐 → 最終行 1 回 D2H」に再構成(ホスト往復 81MB×4/層 = ~9GB/リクエスト相当を廃止・KV ミラー行 D2H と最終行のみ残存) |
| バッチ decode(B3) | b>1 の rope を `dno_rope_qk_batch` で GPU 化(ホスト生成テーブル+`(poss,dh,theta)` キャッシュ・失敗時はホスト不変で CPU フォールバック) |
| Qwen3.5(GDN・P19-A1/A1-r2) | Linear 自動オフロード+GDN スキャンカーネル(decode n==1 は単発・prefill n≥2048 は 3-pass chunked・§12.6)。GDN 状態は VRAM 常駐 |
| Qwen3.5 decode chain(C4) | decode (n==1) を solo chain 化: 埋め込み 1 回 H2D → 全層 GPU 内連結 → 最終 logits 1 回 sync+D2H。GDN 状態 (conv/ssm) は ping-pong GPU ミラーが**権威**・新状態はステップ毎にホストへ戻さない (s50 デルタ化 —「ホスト状態が実際に必要になる時点」(次の prefill 冒頭・CPU フォールバック時) に `chain_q35_gdn_flush_pending` で同期 D2H 1 回で回復・転送は bit そのまま)。失敗時は advance 前 None で従来 per-op 経路へフォールバック。新カーネル: `dno_matvec_f32`(beta/alpha fp32 matvec)/`dno_qknorm_rope_pi`(QK-Norm+partial interleaved rope)/`dno_attn_gate_mul`(sigmoid 出力ゲート) — いずれもビット一致。kernels_elem.ptx 未再生成の間は不発動 (lazy fetch・GPU_BROKEN にしない) |

- **需要ベース KV 確保(P17e)**: GPU KV ミラーは成長型確保+先行呼び出し予約(`kv_bufs(layer,n)`)でハード保証
- **all-or-nothing 契約**: チェーン途中失敗時は forward 全体を CPU 経路でやり直す(KV 書き込みは冪等・GPU/CPU 混合なし)
- **実測**: 9B Qwen3.5 int8 の cold prefill は CPU ~28s → GPU 2.09s(285 in/64 out・A1)→ 13,252 トークン 12.2s(P17k)

### 8.2 数値契約(exactness)

| 演算 | 契約 |
|---|---|
| 線形層(int8 GEMV/GEMM)・rmsnorm・rope・swiglu・residual 加算 | **CPU とビット一致**(int8 の i32 累積は結合則が成立+演算順序固定・`-fmad=false` で fma 縮約なし) |
| QK-Norm・partial interleaved rope・sigmoid 出力ゲート・beta/alpha fp32 matvec(C4) | **CPU とビット一致**(`dno_qknorm_rope_pi`/`dno_attn_gate_mul`/`dno_matvec_f32`) |
| attention(decode `dno_attention`/prefill `dno_attention_prefill`) | **数値緩和枠**(maxabs < 1e-3・cos > 0.999・ユーザー承認済み) |
| GDN スキャン | bit 一致不要(契約は「同一入力→同一出力+決定論」のみ・`expf` 等使用可) |

- **E2E 回帰判定基準**: 線形層中心のモデルは「CPU とのビット一致」、GDN モデルは「**(a) GPU 上の決定論(同一 payload → 同一出力)(b) 出力内容の妥当性**」。near-tie prompt では temperature 0 greedy でも緩和契約内の微小 drift(観測 ~4e-7)が 32 層のカオス的増幅で argmax を反転させ得るため(詳細は [prefill の巻](history/40_prefill_perf.md) の「8095 GPU E2E 回帰調査」の項)
- 逐次とバッチ prefill のビット一致、solo==batch decode などの既存契約は GPU 経路でも維持

### 8.3 CPU に残すもの

- tokenizer / detok(HF tokenizers、CPU向き)
- scheduler・HTTP(scheduler.rs、lib.rs)— CUDA移植の対象外
- engine の step_chat ループ本体(ただし中身が kernel launch の連発に変わる)
- sampler(RNG・top-p ソートは CPU のまま・§5 の決定論契約を維持)

## 9. 使い方

```bash
# モデルのダウンロード(HF hub キャッシュ ~/.cache/denno/hub に入る)
cargo run --release -- pull Qwen/Qwen2.5-0.5B-Instruct

# サーバー起動(seed 固定で exact decoding)
cargo run --release -- serve Qwen/Qwen2.5-0.5B-Instruct --name denno --port 8080 --seed 42

# CLI で直接生成(chat template あり/なし)
cargo run --release -- generate Qwen/Qwen2.5-0.5B-Instruct --prompt "1+1は?" --temperature 0 --seed 42
cargo run --release -- generate openai-community/gpt2 --prompt "The capital of France is" --raw --seed 42
```

### 可視化(denno-view)を起動する

```bash
# 1. サーバーをテレメトリONで起てる(DENNO_TELEMETRY=1 以外は同一コマンド)
DENNO_TELEMETRY=1 cargo run --release -- serve Qwen/Qwen2.5-0.5B-Instruct --name denno --port 8080 --seed 42

# 2. 別ターミナルで denno-view を起動(既定で ws://127.0.0.1:8080 のテレメトリWSに接続、:8093 で待受)
VIEW_TOKENIZER=~/.cache/denno/hub/models--Qwen--Qwen2.5-0.5B-Instruct/tokenizer.json \
  cargo run --release -p denno-view

# 3. ブラウザで http://localhost:8093/ を開き、内蔵チャットから話すと
#    モデル駆動プログラム・層パネル・KV/変数のアニメーションが連動して動く
```

`denno-view` の環境変数: `VIEW_UPSTREAM`(既定 `ws://127.0.0.1:8080/v1/telemetry/ws`)、`VIEW_PORT`(既定 8093)、`VIEW_RECORD`(フレームをファイル記録=リプレイ用)、`VIEW_TOKENIZER`(トークン文字表示用の tokenizer.json パス)。

Anthropic Messages API互換なので、公式SDKやAnthropic互換クライアントからそのまま使える(Python SDK例は README を参照)。

## 10. 既知の制約

- tool use (tools/tool_choice・tool_use/tool_result 履歴織り込み・`any`/`tool` の拘束デコード・streaming tool_use の SSE アセンブラ) 対応済み
- 1プロセス1モデル(マルチモデル同時serveは今後の候補)。複数セッションの同時decodeは連続バッチング(P6)で対応済み
- ビューアはJS版(WASM移植・リプレイスクラバー・L2テンソル表示は残課題)
- 大型モデルのDL検証・性能は [モデル対応の巻](history/20_models.md) に記録

## 11. 推論可視化(denno-trace)— 実装済みの構成(P13/P14)

dennoは学習用サーバーなので、推論時の**プログラムフロー・隠れ層の状態・KV状態**をリアルタイムに眺められる可視化機能を持つ(P13でテレメトリ基盤、P14でアニメーションUIを実装)。設計原則は3つ:

1. **推論処理と完全分離** — 可視化処理は推論プロセス内に入れない。dennoは観測データを流すだけ
2. **推論を絶対に待たせない** — boundedチャネル+ドロップ許容(消費が追いつかなければフレームを捨ててgap マーカーを流す)。待ち・ブロックは禁止
3. **OFFなら完全ゼロコスト** — 既定OFF(`DENNO_TELEMETRY`無しでは捕捉コードすら実行されない)。観測はread-onlyコピーのみで**数値経路に一切触れない**(bit-exact規律と両立)

### 11.1 全体構成

```mermaid
graph LR
  subgraph denno["denno サーバー (推論カーネル)"]
    K["捕捉フック (prof/forward/sampler/kv_cache)"] --> R["リングバッファ+専用転送スレッド"]
    R --> W["WSエンドポイント /v1/telemetry/ws (バイナリフレーム)"]
  end
  W -->|"WebSocket (f16/varint フラット形式)"| V["denno-view サーバー (別プロセス)"]
  V --> B["ブラウザ UI (HTML+JS版。WASM移植は残課題)"]
  V --> F["リプレイ記録 (VIEW_RECORD・後から巻き戻し再生用)"]
  V --> C["内蔵チャット (POST /chat → 上流 /v1/messages プロキシ)"]
```

- **denno(捕捉側)**: `prof.rs`のop計時とforward/sampler/kv_cache/engineのライフサイクルに観測点を持ち(read-only・数値経路に非接触)、専用スレッド経由でWebSocketへ流す。axumにWSルート1本(`/v1/telemetry/ws`)
- **denno-view(中継サーバー)**: 上流dennoへWSクライアント接続(切断時2秒再試行)、複数ブラウザへのmultiplex中継、`VIEW_RECORD`でフレームをファイル記録(リプレイ用素材)、内蔵チャット(送信するとアニメーションが自動連動)、`/tokenizer.json`(トークン文字表示)、`/code/src`(実装コード表示用、include_str!でコンパイル時埋め込み)
- **ビューア(UI)**: 現在はHTML+JS版(テレメトリのバイナリデコードもJSで実装しRust生成フレームで一致検証)。wasm-bindgen+canvas/WebGL2への移植が残課題

### 11.2 捕捉レベル(3段階・オンデマンド)

| レベル | 内容 | 転送量の目安 | 用途 |
|---|---|---|---|
| L0 フロー(常時ON) | phase遷移(prefill/decode)、op enter/exit(論理コールスタックをイベントの入れ子から再構築)、セッションライフサイクル、出力トークン列 | 数十B/step、**<0.5%** | プログラムフロー図・オップタイムライン |
| L1 統計 | 隠れ状態のノルム、KV使用率(layer×slotグリッド)、logits top-k(8)+エントロピー、samplerの選択 | 数百B/step、**1〜2%** | 状態の俯瞰・トークン分布 |
| L2 テンソル(focus制・P15候補) | 指定セッション×指定layerの隠れ状態ベクトル(f16)、attention確率(t_totalベクトル)、K/V実体 | **1セッションに限定+絞り込み**で≤5% | ヒートマップ・テンソルインスペクタ |

- **P13でL0/L1を、P14でその上のアニメーションUIを実装済み**。L2のfocus制は未実装(ビューア側から「このセッションの layer 14 の attention を見たい」とコマンドを送り、その組だけをストリーミングする計画)
- L2のベクトルは**f16に丸めて転送**(観測専用で数値経路に影響しないためbit-exact規律の対象外。帯域半減)

### 11.3 ワイヤ形式(denno-telemetry crate)

- 新crate `denno-telemetry`: 共有のフレーム型+エンコード/デコード(サーバー・ビューアの両方が使う)
- フレーム: `magic(4B) + version(u8) + kind(u8) + session_id(u32) + seq(u32) + payload(len-prefixed)`
- payloadは**フラット構造+LEB128 varint+f16テンソル**(推論ホットパスにJSON禁止 — シリアライズはゼロコピー方向で)
- `Gap { lost: u32 }` フレームで欠落を明示(黙って飛ばさない)
- version付き(将来の項目追加に耐える。ビューアは未知kindをスキップ)

### 11.4 denno側の実装(P13)

- `denno-telemetry` crate(依存ゼロ/stdのみ): フレーム型+エンコード/デコード。サーバー・ビューアが同一形式を共有
- kind: `ServerInfo / SessionAdmit / SessionDone / Prefill / Token / Step / OpSummary / KvUsage / Gap / TopK`(+P14で `LayerRun` — 1層のop列を実行順で1フレームに束ねたもの。`ServerInfo.layers`・`Prefill.tokens` も追加)
- 捕捉点: ①profのop計時内(既存フックにイベント発行を1行ずつ)②engineのphase遷移・セッションadmit/eos ③sampler後(top-k) ④kv_cacheのadvance(使用率。**空バッチでは発出しない** — アイドルポーリングでフレーム洪水になるため) ⑤detok後(出力トークン)
- 捕捉は**全て計算後のread-only参照**(隠れ状態はforward完了直後にコピー。途中を触らない)
- WS: axum `route("/v1/telemetry/ws", get(ws_handler))` — 接続直後にServerInfoを流し、ハブ→broadcast中継スレッドで配信(テレメトリ無効時は503)

### 11.5 ビューア(denno-view)の画面構成(実装済み)

3カラム構成。ブラウザ側も再生キュー+間引きで**推論を待たせない**(サーバー側はboundedチャネル+ドロップ)。

| 領域 | 見せるもの |
|---|---|
| 中央: 実装コードパネル | モデル駆動プログラムの擬似コード。実行中行がデバッガのPCのように前進し、prefill分岐・KV書き込み(attn_core直前)も実物の順序どおり。「real code ▸」でscheduler.rs/engine.rs/llama.rsの実装コード表示(include_str!埋め込み+内容アンカーマップ)に切替可能 |
| 中央: モデル駆動プログラム | denno serve→scheduler→engine.step_chat→model.forward{embed→層→final_norm→lm_head}→sampler→detok。稼働中関数が発光し「値」のパルス点がノード間を移動。入力トークンが上から降りてembedに流れ込み、出力トークンが下に並ぶ。KV/変数への書き込み(緑)・読み出し(ピンク)・消費(青)の飛線 |
| 左: KVスロット+変数+op timing | KVスロットカード(busy/トークン数/使用率バー)、hidden x/logits top-k/entropy/chosen token、op別実測ms |
| 右: モデル構造 | embed→decoder×24(ATT+MLPチップ)→final_norm→lm_head。LayerRunに応じてチップ個別発光+層行にop実測ms |
| 下段: チャット | 内蔵チャット(POST /chat プロキシ)。送信するとアニメーションが自動連動 |
| ヘッダ | speed スライダー(low=目で追えるスローモーション/high=ほぼ実時間・既定high)、モデルID表示 |

- 未実装: chrome tracing風オップタイムライン、テンソルインスペクタ、attentionビュー、リプレイスクラバー(L2とともに今後の候補)
- 60fps戦略: typed arrayにデコード→可視範囲のみ描画→`requestAnimationFrame`間引き。追いつかない時は表示をdecimate(データはdropせずバッファ、表示だけ落とす)

### 11.6 性能予算と決定論

- L0 <0.5% / L1 1〜2% / L2はfocus先1セッション≤5%(f16+絞り込み+boundedチャネル)。予算を超えたらフレームを落としてGapで報告(推論は絶対に遅くしない)
- テレメトリOFF時はコードパス自体が存在しないに等しく、**exactnessテスト・基準出力は不変**。ON時もread-onlyのため数値は変わらない(ただしA/B計測はテレメトリOFFで行う)

---
開発の経緯・検証データ・今後の計画: [開発史（巻に分けた読み物）](history/README.md)
## 12. Qwen3.5 ハイブリッドアーキテクチャ(Gated DeltaNet)と GGUF ローダ(P19)

> P19 で追加された 3 番目のモデルファミリー。従来の safetensors+`model_type` 判定の経路に加え、**GGUF 形式のローダ経路**と**再帰状態を持つ層(Gated DeltaNet)**という新しい要素が入った。計測データは [モデル対応の巻](history/20_models.md) の P19 の項。

### 12.1 Qwen3.5 の層構成(3:1 ハイブリッド)

Qwen3.5 は全層を 2 種類の層で構成する(0.8B: 24 層 = **18 GDN + 6 full attention**、3:1 周期。27B: 64 層 = 48+16):

- **GDN 層(Gated DeltaNet)**: attention の代わりに**再帰的な線形状態 SSM**(Delta Rule 系)で過去を記憶する。KV キャッシュを持たず、代わりに固定サイズの状態行列を持ち回す
- **full attention 層**: 従来の Qwen2/3 と同じ GQA attention(QK-Norm・partial MRoPE・sigmoid 出力ゲート付き)。KV キャッシュはこの層だけが使う

### 12.2 GDN の数値(1 トークン・head h)

```
g[h]   = ssm_a[h] * softplus(alpha[h] + ssm_dt[h])   # ssm_a は負値(= -exp(A_log)済み)
S      <- S * exp(g)                                  # 減衰(head ごとに異なる時間スケール)
sk[c]  = sum_r k[r] * S[r][c]
d[c]   = beta[h] * (v[c] - sk[c])                     # beta = sigmoid(W_beta*x) ∈ (0,1)
S[r][c]+= k[r] * d[c]                                 # delta rule の状態更新
o[c]   = sum_r q[r] * S[r][c]
出力    = rmsnorm(o) * w * silu(z)                    # gated RMS norm(attn_gate から z)
```

- q/k は事前に **L2 正規化**(x/sqrt(Σx²+eps)・q のみ追加で 1/sqrt(head_k_dim))
- softplus は ggml 規約(`x > 20 ? x : log(1+exp(x))`)
- **GQA head mapping はタイル repeat 規約**: n_v_heads > n_k_heads のとき v-head h が参照する k/q head は **`h % n_k_heads`**(cyclic タイル・GGUF/llama.cpp `ggml_repeat` と同一)。HF transformers の `repeat_interleave`(blocked・`h // g`)とは**異なる規約**で、GGUF 経路の意味論に従う(0.8B は nk==nv で同一・9B 2x・27B 3x。割り切れない構成はロード拒否)。旧実装の blocked は 27B 出力破綻の根因だった(2026-10-16 修正・[モデル対応の巻](history/20_models.md) の「GDN GQA head mapping」の項)
- 実装は llama.cpp `delta-net-base.cpp` の `build_delta_net_autoregressive`(逐次 AR 形式)の 1:1 移植。llama.cpp とのビット一致は要求せず、denno 契約(同一入力→同一出力+決定論)のみを担保(逐次 AR 形式と chunked 形式は数学的に等価)
- コード構成: `gdn.rs` に `GdnCore<'a>`(極小 f32 テンソル: conv1d/ssm_a/ssm_dt/ssm_norm の参照ビュー)+ `forward_token_core`(数学コア)。大きい行列(qkv/gate/beta/alpha/out)は既存 `Linear` を再利用 → `model/qwen35.rs` が層を組み立てる

### 12.3 GGUF ローダ経路(P19・新規)

従来は HF safetensors のみだったが、P19 で **GGUF 形式の第 2 の重み経路**が入った:

```
*.gguf (mmap) → gguf.rs(コンテナ/KV/テンソル情報)
  → kquant.rs + kquant_tables.rs(自動生成): GGML k-quant/IQ 18 型の dequant
     (llama.cpp と bit-exact: LCG fixture で 16 ブロック×18 型全一致)
  → dequant 済み f32 重みを既存の Fp32/Int8 パイプラインへ再量子化
     (新 GEMM は不要・Linear::new(w, k, n, mode) をそのまま使う)
```

- Unsloth Dynamic(UD-IQ2_XXS 等)のような**層ごとに異なる量子型の混合**でも、dequant してしまえば以降は既存経路と同一
- **Int8 モードでも `ssm_beta`/`ssm_alpha` は Fp32 維持**: sigmoid/softplus を通る制御信号で、per-row int8 の ~1% ノイズが出力を崩す(beta は delta rule 全体の強さ・alpha は減衰率に直接効く)
- `pick_gguf`: ディレクトリ内の .gguf から UD-IQ2_XXS 優先で選択(`DENNO_GGUF_FILE` で明示指定可)
- **ロード時形状ガード (`expect_ne`)**: 層テンソルを dequant する前に、GGUF ヘッダ上の形状 (ne) を config 由来の期待値と照合する (末尾の 1 は無視)。想定外の構造 (full-attn の q|gate 融合の有無・out-gate 構造・MTP 層の混入) を静かに誤読して logits を壊す前に、ロード時に明確なエラーで拒否する (27B out-gate 構造調査の反映)
- **MTP (nextn) 層の除外**: GGUF `block_count` が config `num_hidden_layers` を超過する分は、`nextn_predict_layers` と一致しかつ超過ブロックが `nextn.eh_proj` を持ち `ssm_a` を持たない場合のみ nextn (MTP) 層として読み飛ばす (27B: block_count=65 = trunk 64 + 1)。不整合はロード拒否 — nextn を通常層として読むと意味論が壊れるため
- **27B の full-attention 構造は 0.8B/9B と共通** (2026-10-16 確定): attn_q=[e, 2×heads×dh] 融合 (head ごと [q|gate])・out-gate は attention 後 o_proj 前 sigmoid・attn_output=[heads×dh, e] 非正方形。9B は heads×dh == e で偶然正方形なだけで、エンジンの既定経路が 3 サイズ共通で正解 (transformers modeling_qwen3_5 / llama.cpp qwen35.cpp / 実 GGUF ヘッダ照合)

### 12.4 再帰状態の管理(KvCache 拡張と engine の制約)

GDN は状態が「トークン位置ごと」ではなく**シーケンス全体の関数**なので、KV キャッシュ系の再利用設計に新たな制約を課す:

- KvCache に **GDN スロット**(`gdn: Vec<Option<(conv_buf, ssm_matrix)>>`・層ごと)を追加。`attach_gdn_slot` で確保・`reset()` でゼロクリア
- `Model::is_recurrent()`(既定 false・qwen35 のみ true)を新設。recurrent モデルでは:
  - **prefix cache entry の復元は「KV + GDN 状態のペア復元」で可能 (A4)** — エントリには **prompt 境界(prefill 直後・decode 前)** の GDN 状態スナップショットを KV とペアで保存する(`KvCache::gdn_snapshot()`/`gdn_restore()`・bit コピー)。状態はシーケンス全体の関数なので 1 つの位置でしか有効でなく、復元は「新しい prompt がエントリ prompt 全長を接頭辞として含む」(`best_full_match`)ときのみ。部分一致では KV のみの復元も行わず full prefill にフォールバックするため、**KV だけ復元して再帰状態を不整合にする経路は構造的に存在しない**
  - KV の live 再利用(truncate)は**純拡張(lcp == 現在長)のときのみ**安全。途中まで truncate すると GDN 状態が無効になるためフル prefill に落ちる
  - エントリへの退避タイミングは **prefill 直後**(engine の `step_chat` prefill 分岐)。完了時(`release_session`)には生成トークンで状態が進んでいるため退避できない。GDN 状態のバイト数は `bytes_per_token` でトークン換算し、prefix cache の LRU 予算に計上する(A4)
  - この制約を無視すると**同一 seed でも出力が変わる非決定論**になる(P19 で実測して修正済み)。A4 の復元経路は「復元後の継続 forward がフル prefill と bit 一致」をテストで担保する(qwen35 合成 27B シェイプ + engine テスト。対照実験として KV のみ復元だと出力が変わることも確認)

### 12.5 決定論・exactness 契約(P19 分)

- モデルレベル: forward の決定論(2 回 bit 一致)+ **キャッシュ連続性(forward(3)+forward(1) == forward(4) bit 一致)**
- dequant のみ llama.cpp との bit-exact を要求(GDN の逐次演算は要求しない)
- GDN 状態は KV と同じく「同じセッション内では単調に成長」するため、既存の KV 保証(P6 の solo==batch・P17e の需要ベース確保契約 `kv_bufs(layer,n)` 先行呼び出し)をそのまま継承する

### 12.6 GDN の GPU 化と chunked scan(P19-A1 / A1-r2)

GDN スキャンの GPU カーネル(`kernels/gdn.cu` + `kernels_gdn.ptx`)は **head ごと 1 ブロック(grid = nv)・スレッド = S の 1 列**を保持し、delta rule の全更新をスレッド内で完結させる(スレッド間 reduction 不要)。決定論の方針は launch 構成固定・昇順逐次和・atomic/ワープ縮約不使用。GDN は bit 一致不要契約のため `expf` 等を使用し、CPU との数値一致は緩和枠(maxabs < 1e-3・cos > 0.999)で担保する。k/q の head 対応は CPU と同一の**タイル repeat 規約**(`kh = h % nk`・§12.2)で、3 カーネル(`dno_gdn_scan`/`dno_gdn_chunk_pre`/`dno_gdn_chunk_scan`)共通(2026-10-16 修正)。

経路の割り振り(`cuda::gdn_scan_batch` が唯一の入口・前提 dk == dv / d_conv == 4):

- **decode(n==1)**: 単発カーネル `dno_gdn_scan` 1 launch。prefill バッチと同一カーネル・同一 launch 構成のため、GPU 上ではトークン逐次とバッチの GDN 出力が bit 一致になる
- **prefill(1 < n < 2048)**: 同じ単発カーネルを 1 launch(トークン逐次スキャン)
- **長 prefill(n ≥ 2048)**: 3-pass **chunked scan**(`dno_gdn_chunk_pre` / `dno_gdn_chunk_state` / `dno_gdn_chunk_scan`):
  1. K1(chunk 並列): 各 chunk のローカル遷移 W[ci] (S=0 起点のローカル AR 終状態) と M[ci] (恒等行列から列ごとに伝播した遷移行列)
  2. K2(chunk 直列): chunk 先頭状態 Sinit の直列伝播(Sinit[0]=S_in・Sinit[ci+1] = M[ci]·Sinit[ci] + W[ci])
  3. K3(chunk 並列): Sinit[ci] から chunk 内を逐次 AR スキャン → y と最終状態

- chunk 分割は `chunk_plan(n, 2048, 1024, 16)` を CPU 参照実装(`gdn::scan_chunked_core`)と共有。chunk_tokens=1024・最大 16 chunk・最終 chunk に端数が集中(全 chunk 非空)
- chunked は **GPU 専用**(CPU の forward 経路からは呼ばれない)ため、CPU の契約「逐次 == バッチ prefill bit 一致」は不変。単一 chunk は逐次 AR と bit 一致・複数 chunk は数学的に等価(丸め順のみ異なる)。GPU 上の chunked 経路も決定論(同一入力 → bit 一致)をテストで担保
- 数学の根拠: delta rule の 1 ステップは S への**線形**写像 S ← eg·(I − βkkᵀ)·S + βkvᵀ なので chunk をまたぐ依存を「ローカル遷移の計算」と「状態の伝播」に分解できる。k は L2 正規化(‖k‖≈1)・β ∈ (0,1)・eg = exp(g) < 1 で各因子のスペクトルノルム ≤ 1 → M は縮小写像となり丸め誤差が増幅しない
- **C4(デバイス常駐 decode chain・2026-10-16)**: decode (n==1) は `forward_decode_chain`(model/qwen35.rs)が GDN 層/Full 層を `chain_q35_gdn_scan`/`chain_q35_fullattn` で 1 ステップ完結させる。GDN 状態ミラーは KvMirror 拡張(ping-pong 2 面・`gdn_pos` で層ごとに seed 判定)— `dno_gdn_scan` は in/out 別ポインタ前提のため in==out エイリアスは禁止(nv>nk で複数ブロックが同一 conv チャネルを共有する)。**s50 から GDN 新状態はステップ毎にホストへ戻さない**(GPU ミラーが権威・ステップ毎 D2H ~75MB/step を削減)— `chain_q35_gdn_flush_pending` が「ホスト状態が実際に必要になる時点」(次の prefill 冒頭・CPU フォールバック時) に同期 D2H 1 回で回復する(転送は bit そのまま・pending 中のミラーは LRU エビクト対象外・回復不能時は要求を落とす)。kernels_elem.ptx に新カーネル(dno_matvec_f32/dno_qknorm_rope_pi/dno_attn_gate_mul)が無い(未再生成)場合は chain 不発動(lazy fetch が None をキャッシュ・GPU_BROKEN にはしない)。GPU 実機検証は人間対応


## 13. 最新の推論アーキテクチャ（2026-12 時点：`qwen4exp` / Blackwell CUDA / Intel Xe2 / 監査基盤）

P19 時点（§12）の Qwen3.5 密モデル経路から、現在は **512 expert スパース MoE＋3:1 GDN/Full ハイブリッド＋4 本並列残差ストリーム（Hyper-Connections）** を備えた `qwen4exp` 経路（`serve-flash`：対象 **Qwen3.8-Flash-Next** / **Qwen4-35B-A3B**）が主軸となっている。

### 13.1 `qwen4exp` 層構成と 3 階層 expert キャッシュ

```
入力トークン
  → PLE / N-gram SSD テーブル参照 (ple.rs, 層 2)
  → 48 層ループ (12 Hybrid Block × 4 層: 36 SSM/GDN 層 + 12 Full Attention 層)
      ├─ Hyper-Connections 4 並列残差ストリーム mix / combine (model/hyper.rs, hc=4)
      ├─ Mixer 段:
      │    ├─ SSM 層 (36 層): Gated DeltaNet (chunk-64 GPU scan / 逐次 decode)
      │    └─ Full 層 (12 層): Q/K norm + 部分 NeoX RoPE + FlashAttention / QSA (qwen4exp_qsa.rs)
      └─ MoE FFN 段:
           ├─ Router (512 expert → top-10 選択、昇順決定論合算)
           ├─ Shared expert (常駐 Q8_0)
           └─ 3 階層 Expert キャッシュ: VRAM (22 GB slab LRU) → RAM → SSD pread
  → lm_head / optional MTP (nextn, model/mtp.rs)
```

### 13.2 CUDA 最適化アーキテクチャ（RTX 5090 / Blackwell `sm_120`）

| 経路 | 主要カーネル・機構 | 既定ゲート / 特徴 |
|---|---|---|
| **Prefill MoE Expert** | `kernels_exp_iq_tc8q3.cu` (`tc8q3` INT8 Tensor Core `mma.sync`) | オンザフライ復号 (`IQ2_S`/`IQ3_XXS`/`IQ4_NL`/`Q2_0`)＋**`DENNO_PF_EXP_GLUE_OPT`** (`BYTOK` トークン単位 1 回量子化で 68.9→6.9 GB・ビット一致) |
| **Prefill Full Attention** | `kernels_attn_pf9.cu` (`dno_attention_prefill9`) | **`DENNO_PF_ATTN9`**: `wmma.m16n16k16` QK＋レジスタ常駐 softmax/PV＋`cp.async`＋2-head GQA 共有（14k `full -12%`・0 OOM） |
| **Prefill GDN (SSM)** | `kernels_gdn_pf_c64.cu` (`scan_opt3` + `wy_opt4`) | **`DENNO_PF_GDN_OPT4`**: chunk-64 スキャン最適化＋`sK`/`sQ` stride 136 による 32-way smem バンク衝突解消（ビット一致） |
| **Turn-2 KV 再利用** | f32 KV ミラー 1 行 D2D 保持 | **`DENNO_PF_TURN2_OPT2`**: 2 ターン目 H2D を `695 → 0.08 MB` へ削減（2k `0.17 s` / 8k `0.19〜0.20 s`） |
| **Decode 経路** | `mix_qchain` (`dn7`/`up4f`) + `dno_dec_exp_sum` | **`DENNO_DEC_EXP_SUM_ZC`**（pinned 直書き）・**`DENNO_MIX_NOWAIT`** 遅延待機。現在短文 `8.50 ms/tok`（`117.6 tok/s`、純 GPU 時間 `4.49 ms/tok`） |
| **VRAM 厳格規律** | `DENNO_EXPERT_VRAM_MB=22000` + `DENNO_GPU_WEIGHT_MB=12000` | 14k `depth8kaux` での余裕 ~23 MiB を守るため、常駐 VRAM 追加 0・既存一時スクラッチ再利用を原則化 |

### 13.3 Intel Arc Pro B60 バックエンド（Xe2 / Level Zero / OpenCL、`arc-port`）

ブランチ `arc-port` では Intel Arc Pro B60（24 GB VRAM、Xe2 アーキテクチャ）向けに Level Zero / OpenCL バックエンド（`crates/denno-engine/src/ze/`・`kernels_xe/`）を独立実装している。

- **INT8 XMX (DPAS) 統一パイプライン**: 行 1 スケール量子化＋`int32` 累算の `pf_gemm_q8_i8hm2` を `ssm` / `full` / `mix` / `shared` の全主要投影へ展開し、bf16 gate 化・因果マスク外出し `pf_attn20`・単一ハンドル `pf_iq_gemm` と合わせて **14k prefill `11.35 s`（`1,235 tok/s`）・c2000 `3.76 s`（`1,018 tok/s`）・decode 約 `30 ms/tok`（約 `33.3 tok/s`）** を `DEVICE_LOST = 0`・`spill = 0` で達成している。

### 13.4 ゲート台帳・配線テスト・セキュリティ堅牢化

- **単一情報源のゲート管理**: 800 超の環境変数ゲートを `env_gates.rs` / `gate_audit.rs` で集中管理し、`gen-env-gates` で [ENV_GATES.md](ENV_GATES.md) を自動生成する。配線不変条件は `crates/denno-engine/tests/kernel_wiring/` にモジュール分割して per-file で検証する。
- **入力境界・セキュリティ保護**: `GgufTokenizer` の本文に対する特殊トークン注入保護、`safetensors` / `MtpFile` の重複テンソル名拒否、`denno-view` のパストラバーサル・SSE 分断衛生、`prefix_cache` の飽和重み会計、2 vCPU CI での決定論ループバック検証を標準テストへ組み込んでいる。
- 2026-11-18〜12-06 の詳細な開発経緯は [第10巻 開発史](history/86_blackwell_xe2_evolution.md) を参照。
