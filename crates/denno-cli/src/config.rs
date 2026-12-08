//! task 906: `denno serve-flash` の設定ファイル (TOML サブセット) と解決順。
//!
//! 解決順は **CLI 引数 > `DENNO_*` 環境変数 > 設定ファイル > 既定値**。
//! このモジュールは値を「文字列 + 出所」の表として解決し、型と範囲の検査は
//! 取り出すとき (`Resolved::u16` など) に行う。ファイルの解析時には
//! 未知キー・型違い・範囲外を**行番号付き**で弾く。
//!
//! 設定ファイルは TOML のごく一部だけを受ける:
//! - `key = value` を 1 行 1 個 (セクション `[table]` は非対応)
//! - 値は `"..."` (エスケープ可) / `'...'` (リテラル) / 10 進整数
//! - `#` から行末はコメント
//!
//! 依存を増やさないため serde / toml は使わない (Cargo.lock にも無い)。

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

/// 設定として受け付けるキー (この順で `--print-config` に出る)。
pub const KEYS: [&str; 10] = [
    "dir",
    "host",
    "port",
    "max_ctx",
    "name",
    "max_tokens",
    "mtp_path",
    "kv_slots",
    "steer_recipe",
    "vram_budget",
];

/// キーの型と範囲。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Str,
    /// 10 進整数 (min..=max)。
    Int { min: u64, max: u64 },
}

/// キーごとの定義。(キー, 型, 環境変数, 既定値)
const SPEC: [(&str, Kind, Option<&str>, Option<&str>); 10] = [
    ("dir", Kind::Str, Some("DENNO_FLASH_DIR"), None),
    ("host", Kind::Str, Some("DENNO_FLASH_HOST"), Some("127.0.0.1")),
    (
        "port",
        // 0 は OS 任せのポート (従来の `--port 0` を壊さない)
        Kind::Int { min: 0, max: 65535 },
        Some("DENNO_FLASH_PORT"),
        Some("8098"),
    ),
    (
        "max_ctx",
        Kind::Int { min: 1, max: u32::MAX as u64 },
        Some("DENNO_FLASH_MAX_CTX"),
        Some("4096"),
    ),
    (
        "name",
        Kind::Str,
        Some("DENNO_FLASH_NAME"),
        Some("qwen3.8-flash-next"),
    ),
    (
        "max_tokens",
        Kind::Int { min: 1, max: u32::MAX as u64 },
        Some("DENNO_FLASH_MAX_TOKENS"),
        Some("512"),
    ),
    ("mtp_path", Kind::Str, Some("DENNO_MTP_PATH"), None),
    (
        "kv_slots",
        // serve_flash::KV_SLOTS_MAX と同じ上限 (ここは依存を持たないため数値で持つ)。
        // 0 は従来の `DENNO_KV_SLOTS=0` と同じ「未指定 (= 既定 2)」の意味。
        Kind::Int { min: 0, max: 8 },
        Some("DENNO_KV_SLOTS"),
        None,
    ),
    ("steer_recipe", Kind::Str, Some("DENNO_STEER_RECIPE"), None),
    ("vram_budget", Kind::Str, Some("DENNO_AUTO_CONFIG"), None),
];

fn spec(key: &str) -> Option<&'static (&'static str, Kind, Option<&'static str>, Option<&'static str>)> {
    SPEC.iter().find(|(k, ..)| *k == key)
}

/// キーに対応する環境変数名。
pub fn env_var(key: &str) -> Option<&'static str> {
    spec(key).and_then(|s| s.2)
}

/// キーの既定値 (無ければ `None`)。
pub fn default_value(key: &str) -> Option<&'static str> {
    spec(key).and_then(|s| s.3)
}

fn kind_of(key: &str) -> Option<Kind> {
    spec(key).map(|s| s.1)
}

fn valid_keys_hint() -> String {
    KEYS.join(", ")
}

/// env の値の前後から落とすのは ASCII 空白だけにする。
///
/// task 4989: `denno_telemetry::env_parse` の規則 (task 4464) と同じく、NBSP
/// (`\u{00A0}`) や全角空白 (`\u{3000}`) は値の一部として扱う。以前は
/// `str::trim` (Unicode 空白) を使っていたため、`DENNO_FLASH_PORT="\u{00A0}9002"`
/// が 9002 として黙って通り、env_parse 側の解釈と食い違っていた。
fn trim_env(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_ascii() && c.is_whitespace())
}

/// 設定ファイルの 1 値。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Value {
    Str(String),
    Int(i64),
}

impl Value {
    fn as_text(&self) -> String {
        match self {
            Value::Str(s) => s.clone(),
            Value::Int(n) => n.to_string(),
        }
    }
}

/// 解析済みの設定ファイル。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileConfig {
    /// エラーメッセージと出所表示に使うパス
    pub origin: String,
    pub entries: BTreeMap<String, Value>,
}

impl FileConfig {
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.entries.get(key)
    }
}

/// 設定ファイルの上限 (64 MiB)。`fsutil::MAX_TEXT_BYTES` と同じ値。
///
/// task 5124: `std::fs::read_to_string` は上限も種別検査も無いため、
/// `--config /dev/zero` で無限に読み続けて OOM し、`--config <FIFO>` は
/// 書き手が来るまで `open` でブロックしていた (起動が返らない)。設定ファイルは
/// 人が書く小さなテキストなので、通常ファイルだけを上限付きで読む (fail-closed)。
const MAX_CONFIG_BYTES: u64 = 64 << 20;

/// パスから読む。読めない / 解析できないときは人間向けの 1 行エラー。
#[allow(dead_code)] // bin と config を読むテストだけが使う (mod 取り込み型テストでは未使用)
pub fn load(path: &Path) -> Result<FileConfig, String> {
    let text = read_config_text(path)?;
    parse_str(&text, &path.display().to_string())
}

/// `path` を「通常ファイル + 上限付き」で読む (task 5124)。
///
/// 失敗条件: 存在しない / 通常ファイルでない (ディレクトリ・FIFO・デバイス・
/// 壊れた symlink) / 64 MiB を超える / UTF-8 でない。どれも
/// 「`--config` <path>: 読めない: ...」の形にそろえる (既存の文言互換)。
fn read_config_text(path: &Path) -> Result<String, String> {
    let unreadable = |e: &dyn std::fmt::Display| {
        format!("`--config` {}: 読めない: {e}", path.display())
    };
    // metadata は symlink を辿る。循環 symlink は ELOOP でここに落ちる。
    let meta = std::fs::metadata(path).map_err(|e| unreadable(&e))?;
    if !meta.is_file() {
        return Err(format!(
            "`--config` {}: 読めない: 通常ファイルでない (ディレクトリ / FIFO / デバイスは読まない)",
            path.display()
        ));
    }
    if meta.len() > MAX_CONFIG_BYTES {
        return Err(format!(
            "`--config` {}: 読めない: 大きすぎる ({} bytes, 上限 {MAX_CONFIG_BYTES})",
            path.display(),
            meta.len()
        ));
    }
    // metadata の後で伸びる競合に備え、読み取り側でも上限 + 1 で頭打ちにする。
    let mut buf = Vec::new();
    std::fs::File::open(path)
        .map_err(|e| unreadable(&e))?
        .take(MAX_CONFIG_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|e| unreadable(&e))?;
    if buf.len() as u64 > MAX_CONFIG_BYTES {
        return Err(format!(
            "`--config` {}: 読めない: 大きすぎる (上限 {MAX_CONFIG_BYTES} bytes を超えた)",
            path.display()
        ));
    }
    String::from_utf8(buf).map_err(|_| {
        format!(
            "`--config` {}: 読めない: UTF-8 として読めない (テキストファイルを指定する)",
            path.display()
        )
    })
}

/// 文字列から解析する。`origin` はエラー表示に使う (通常はパス)。
pub fn parse_str(text: &str, origin: &str) -> Result<FileConfig, String> {
    // task 3024: Windows のエディタが付ける BOM (U+FEFF) は先頭 1 個だけ読み飛ばす。
    // 読み飛ばさないと 1 行目のキーが `\u{feff}dir` になり、原因の分かりにくい
    // 「キーに使える文字は…」エラーになる。行番号は変わらない。
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    // task 4844: NUL バイト (U+0000) は設定ファイルに置けない。
    // 以前は引用符内の NUL がそのまま値になり、`--print-config` の本文や
    // エラーメッセージに生の NUL が出ていた (端末 / ログの消費者を壊す)。
    // パス (`dir` / `mtp_path` / `steer_recipe`) に入るとファイル操作も
    // InvalidInput で失敗するため、行番号付きで先に弾く (fail-closed)。
    if let Some(off) = text.find('\0') {
        let n = text[..off].bytes().filter(|b| *b == b'\n').count() + 1;
        return Err(format!(
            "{origin}:{n}: NUL バイト (U+0000) は設定ファイルに使えない"
        ));
    }
    let mut entries: BTreeMap<String, Value> = BTreeMap::new();
    let mut seen_lines: BTreeMap<String, usize> = BTreeMap::new();

    for (idx, raw) in text.lines().enumerate() {
        let n = idx + 1;
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') {
            return Err(format!(
                "{origin}:{n}: セクション ([...]) は未対応。`key = value` を並べる"
            ));
        }
        let eq = line.find('=').ok_or_else(|| {
            format!(
                "{origin}:{n}: `key = value` の形になっていない: {}",
                show_config_line(line)
            )
        })?;
        let key = line[..eq].trim();
        let rest = line[eq + 1..].trim();
        if key.is_empty() {
            return Err(format!("{origin}:{n}: キーが空"));
        }
        if !key
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            return Err(format!(
                "{origin}:{n}: キー `{key}` に使える文字は英数字 / `_` / `-` だけ"
            ));
        }
        let value = parse_value(rest, origin, n, key)?;

        let kind = kind_of(key)
            .ok_or_else(|| unknown_key_err(origin, n, key))?;
        let value = coerce(key, kind, value, origin, n)?;
        if let Some(prev) = seen_lines.get(key) {
            return Err(format!(
                "{origin}:{n}: キー `{key}` が重複 ({} 行目で既に定義)",
                prev
            ));
        }
        seen_lines.insert(key.to_string(), n);
        entries.insert(key.to_string(), value);
    }

    Ok(FileConfig {
        origin: origin.to_string(),
        entries,
    })
}

fn unknown_key_err(origin: &str, n: usize, key: &str) -> String {
    let mut best: Vec<&str> = KEYS
        .iter()
        .copied()
        .filter(|k| k.starts_with(key) || key.starts_with(k) || near(k, key))
        .collect();
    best.sort_unstable();
    let hint = if best.is_empty() {
        String::new()
    } else {
        format!("。もしかして: {}", best.join(", "))
    };
    format!(
        "{origin}:{n}: 未知のキー `{key}`{hint}。有効なキー: {}",
        valid_keys_hint()
    )
}

/// 1 文字違い / 部分一致の雑な類似判定 (誤字のヒント用)。
fn near(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len().abs_diff(b.len()) > 2 {
        return false;
    }
    let mut diff = 0usize;
    for (x, y) in a.iter().zip(b.iter()) {
        if x != y {
            diff += 1;
            if diff > 2 {
                return false;
            }
        }
    }
    diff <= 1
}

/// 設定キー `key` を秘密判定に掛けるときの名前。
///
/// 判定は env 名で行う。設定キー `max_tokens` は `*TOKEN*` に当たって伏せ扱いに
/// なってしまうが、同じ設定の env 名 `DENNO_FLASH_MAX_TOKENS` は
/// `diag::NON_SECRET_VALUE_NAMES` で「公開してよい数値」と明示されている。
/// 同じ値を env 経由なら出して設定ファイル経由なら伏せる、という食い違いを
/// 避けるため、既知キーは env 名に寄せる (未知キーはキー名のまま = fail-closed)。
fn secret_name_for_key(key: &str) -> &str {
    env_var(key).unwrap_or(key)
}

/// エラー文に載せる文字列を短くする。1 行が数 MB ある設定ファイルでも
/// エラーメッセージが端末やログを埋めないよう、先頭 120 文字 + `...` に切る
/// (task 3024: 巨大行の監査)。秘密の判定は切る前の全文で行う。
fn clip_for_error(text: &str) -> String {
    const LIMIT: usize = 120;
    match text.char_indices().nth(LIMIT) {
        Some((i, _)) => format!("{}...", &text[..i]),
        None => text.to_string(),
    }
}

/// エラー文に載せてよい値。秘密名のキーなら常に伏せる (`diag::is_secret_name`
/// と同じ規約。名前だけで判定し、値は見ない)。
///
/// task 4284: **未知のキーも伏せる**。既知キーの型違いは直す手掛かりとして値を
/// 出すが、未知キーは名前だけで直せる (有効キー一覧も併記される)。以前は
/// `foo = sk-...` のような未クォート値だけが構文エラー経由で stderr に出て、
/// `foo = "sk-..."` (未知キー + 正しい文字列) が値を出さないのと食い違っていた。
/// 未知キーは何を秘密として扱うべきか分からないため fail-closed にする。
fn show_config_value(key: &str, text: &str) -> String {
    if kind_of(key).is_none() || diag::is_secret_name(secret_name_for_key(key)) {
        "<redacted>".to_string()
    } else {
        format!("`{}`", clip_for_error(text))
    }
}

/// エラー文に載せてよい行。`=` の無い行はキーと値の境目が分からないため、
/// 秘密名らしい語を 1 つでも含むなら行ごと伏せる (fail-closed)。含まなければ
/// 誤字の手掛かりとしてそのまま出す。
fn show_config_line(line: &str) -> String {
    let looks_secret = line
        .split(|c: char| c.is_whitespace() || c == ':' || c == '=')
        .any(|token| {
            !token.is_empty() && diag::is_secret_name(secret_name_for_key(token))
        });
    if looks_secret {
        "<redacted>".to_string()
    } else {
        format!("`{}`", clip_for_error(line))
    }
}

fn parse_value(rest: &str, origin: &str, n: usize, key: &str) -> Result<Value, String> {
    if rest.is_empty() {
        return Err(format!("{origin}:{n}: 値が無い"));
    }
    let bytes = rest.as_bytes();
    if bytes[0] == b'"' {
        let (s, used) = parse_basic_string(rest, origin, n)?;
        ensure_trailing(&rest[used..], origin, n, key)?;
        return Ok(Value::Str(s));
    }
    if bytes[0] == b'\'' {
        let close = rest[1..].find('\'').ok_or_else(|| {
            format!("{origin}:{n}: 文字列の閉じ `'` が無い")
        })?;
        let s = rest[1..1 + close].to_string();
        ensure_trailing(&rest[1 + close + 1..], origin, n, key)?;
        return Ok(Value::Str(s));
    }
    // コメントを落として整数を試す
    let body = match rest.find('#') {
        Some(i) => rest[..i].trim(),
        None => rest,
    };
    let digits = body.trim_start_matches(['+', '-']);
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
        match body.parse::<i64>() {
            Ok(v) => Ok(Value::Int(v)),
            Err(_) => Err(format!(
                "{origin}:{n}: `{key}` の値 {} は整数として読めない",
                show_config_value(key, body)
            )),
        }
    } else {
        Err(format!(
            "{origin}:{n}: `{key}` の値 {} は未対応。文字列は `\"...\"`、数値は 10 進整数で書く",
            show_config_value(key, body)
        ))
    }
}

/// `"..."` を読む。返り値は (中身, 消費したバイト数)。
fn parse_basic_string(s: &str, origin: &str, n: usize) -> Result<(String, usize), String> {
    debug_assert!(s.starts_with('"'));
    let mut out = String::new();
    let mut chars = s.char_indices().skip(1);
    while let Some((i, c)) = chars.next() {
        match c {
            '"' => return Ok((out, i + 1)),
            '\\' => {
                let (_, e) = chars.next().ok_or_else(|| {
                    format!("{origin}:{n}: エスケープが行末で切れている")
                })?;
                match e {
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    'r' => out.push('\r'),
                    'b' => out.push('\u{08}'),
                    'f' => out.push('\u{0c}'),
                    '\\' => out.push('\\'),
                    '"' => out.push('"'),
                    // task 4914: `--print-config` が制御文字を `\uXXXX` で出す
                    // ので、その形を読み戻せるようにする (往復の維持)。
                    'u' => {
                        let mut code = 0u32;
                        for _ in 0..4 {
                            let (_, h) = chars.next().ok_or_else(|| {
                                format!("{origin}:{n}: `\\u` は 4 桁の 16 進数 (\\uXXXX) で書く")
                            })?;
                            let d = h.to_digit(16).ok_or_else(|| {
                                format!("{origin}:{n}: `\\u` は 4 桁の 16 進数 (\\uXXXX) で書く")
                            })?;
                            code = code * 16 + d;
                        }
                        let ch = char::from_u32(code).ok_or_else(|| {
                            format!("{origin}:{n}: `\\u{code:04X}` は Unicode スカラ値ではない")
                        })?;
                        // task 4844 の NUL 拒否をエスケープ経由で迂回させない。
                        if ch == '\0' {
                            return Err(format!(
                                "{origin}:{n}: NUL バイト (U+0000) は設定ファイルに使えない"
                            ));
                        }
                        out.push(ch);
                    }
                    other => {
                        return Err(format!(
                            "{origin}:{n}: 未対応のエスケープ `\\{other}` \
                             (\\n \\t \\r \\b \\f \\uXXXX \\\\ \\\" のみ)"
                        ))
                    }
                }
            }
            c => out.push(c),
        }
    }
    Err(format!("{origin}:{n}: 文字列の閉じ `\"` が無い"))
}

fn ensure_trailing(rest: &str, origin: &str, n: usize, key: &str) -> Result<(), String> {
    let t = rest.trim();
    if t.is_empty() || t.starts_with('#') {
        Ok(())
    } else {
        Err(format!(
            "{origin}:{n}: 値の後ろに余分な文字 {}",
            show_config_value(key, t)
        ))
    }
}

fn coerce(key: &str, kind: Kind, v: Value, origin: &str, n: usize) -> Result<Value, String> {
    match (kind, v) {
        (Kind::Str, Value::Str(s)) => Ok(Value::Str(s)),
        // vram_budget は `auto` か MiB の整数の両方を受ける
        (Kind::Str, Value::Int(i)) => Ok(Value::Str(i.to_string())),
        (Kind::Int { min, max }, Value::Int(i)) => {
            let u = u64::try_from(i).map_err(|_| {
                format!("{origin}:{n}: `{key}` は 0 以上 {max} 以下 (指定値 {i})")
            })?;
            if u < min || u > max {
                return Err(format!(
                    "{origin}:{n}: `{key}` の範囲は {min}..={max} (指定値 {i})"
                ));
            }
            Ok(Value::Int(i))
        }
        (Kind::Int { min, max }, Value::Str(s)) => Err(format!(
            "{origin}:{n}: `{key}` は整数 {min}..={max} で書く (指定値 {})",
            show_config_value(key, &s)
        )),
    }
}

/// 値の出所。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Cli,
    Env,
    Config,
    Default,
}

impl Source {
    pub fn as_str(self) -> &'static str {
        match self {
            Source::Cli => "cli",
            Source::Env => "env",
            Source::Config => "config",
            Source::Default => "default",
        }
    }
}

/// 解決済みの 1 値。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Slot {
    pub value: String,
    pub source: Source,
    /// env 名 / 設定ファイルのパス (cli / default では空)
    pub detail: String,
}

impl Slot {
    pub fn origin_label(&self) -> String {
        if self.detail.is_empty() {
            self.source.as_str().to_string()
        } else {
            format!("{} {}", self.source.as_str(), self.detail)
        }
    }
}

/// 数値として読むときの前処理。env 由来だけ ASCII 空白を落とす (task 4989)。
fn slot_raw(slot: &Slot) -> &str {
    match slot.source {
        Source::Env => trim_env(&slot.value),
        _ => slot.value.trim(),
    }
}

/// 全キーの解決結果。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resolved {
    slots: BTreeMap<&'static str, Slot>,
}

impl Resolved {
    pub fn slot(&self, key: &str) -> Option<&Slot> {
        self.slots.get(key)
    }

    /// 出所だけを見る (bin では未使用、テストと将来の診断用)。
    #[allow(dead_code)]
    pub fn source(&self, key: &str) -> Option<Source> {
        self.slot(key).map(|s| s.source)
    }

    /// 生の文字列 (未設定なら `None`)。
    pub fn string(&self, key: &str) -> Option<String> {
        self.slot(key).map(|s| s.value.clone())
    }

    pub fn path(&self, key: &str) -> Option<PathBuf> {
        self.string(key).map(PathBuf::from)
    }

    /// 非負整数。型・範囲の検査はここで行う (env / CLI 由来の値のため)。
    pub fn number(&self, key: &str) -> Result<Option<u64>, String> {
        let Some(slot) = self.slot(key) else {
            return Ok(None);
        };
        let Kind::Int { min, max } = kind_of(key).unwrap_or(Kind::Int { min: 1, max: u64::MAX })
        else {
            return Err(format!("`{key}` は整数ではない"));
        };
        let raw = slot_raw(slot);
        // task 3769: CLI 由来の範囲 / 型エラーは設定キーだけでなくフラグ名も出す
        // (`--max-ctx` を直せばよいと分かるようにする)。env / 設定ファイルは
        // 出所 (変数名 / パス) が既にメッセージに入っている。
        let cli_flag = if matches!(slot.source, Source::Cli) {
            format!("、フラグ --{}", key.replace('_', "-"))
        } else {
            String::new()
        };
        let n = raw.parse::<u64>().map_err(|_| {
            format!(
                "`{key}`: 整数 {min}..={max} を期待したが `{raw}` (出所: {}{cli_flag})",
                slot.origin_label()
            )
        })?;
        if n < min || n > max {
            return Err(format!(
                "`{key}`: 範囲は {min}..={max} (指定値 {n}、出所: {}{cli_flag})",
                slot.origin_label()
            ));
        }
        Ok(Some(n))
    }

    #[allow(dead_code)] // bin と config 系テストだけが使う
    pub fn u16(&self, key: &str) -> Result<Option<u16>, String> {
        match self.number(key)? {
            // task 4989: `n as u16` は黙って下位 16 ビットへ切り詰める
            // (例: max_ctx=65536 が 0 になる)。範囲外は Err にする。
            Some(n) => u16::try_from(n)
                .map(Some)
                .map_err(|_| format!("`{key}`: 値 {n} は u16 の範囲外 (0..=65535)")),
            None => Ok(None),
        }
    }

    #[allow(dead_code)] // bin と config 系テストだけが使う
    pub fn usize(&self, key: &str) -> Result<Option<usize>, String> {
        match self.number(key)? {
            // task 4989: 32 ビット環境で `as usize` が切り詰めないようにする。
            Some(n) => usize::try_from(n)
                .map(Some)
                .map_err(|_| format!("`{key}`: 値 {n} は usize の範囲外")),
            None => Ok(None),
        }
    }

    /// `--print-config` の本文。設定ファイルにそのまま貼れる TOML 風。
    pub fn render(&self) -> String {
        let mut out = String::new();
        out.push_str("# denno serve-flash resolved config (cli > env > config > default)\n");
        for key in KEYS {
            match self.slot(key) {
                Some(slot) => {
                    let text = match kind_of(key) {
                        Some(Kind::Int { .. }) => slot.value.clone(),
                        _ => quote(&slot.value),
                    };
                    // kv_slots = 0 は実行時「未指定 (= 既定 2)」に正規化される。
                    // print-config ではその旨を併記する (値と実効値の食い違い防止)。
                    let note = if key == "kv_slots" && slot_raw(slot) == "0" {
                        " (0 = 未指定 -> 既定 2)"
                    } else {
                        ""
                    };
                    // task 4914: 出所表示には設定ファイルのパス (CLI 由来) が入る。
                    // 生の改行 / 制御文字をそのまま書くと `--print-config` の行が
                    // 増殖し、偽の設定行を混ぜられる。1 行に畳んでから埋める。
                    out.push_str(&format!(
                        "{key} = {text}  # source: {}{note}\n",
                        escape_comment_controls(&slot.origin_label())
                    ));
                }
                None => out.push_str(&format!("# {key} = <unset>\n")),
            }
        }
        out
    }

    /// task 1001: 構造化サマリ。`--print-config --json` で出す形。
    ///
    /// キーは 1 個ずつ (serde_json::Map の既定で名前順)、未設定なら `{"set": false, "source": "unset"}`。
    /// 設定済みなら `set` / `value` (整数キーは JSON 数値) / `source` / `detail` /
    /// `origin` / `spec` を持つ。`origin` は `render()` の `# source:` と同じ表記。
    #[allow(dead_code)]
    pub fn summary_json(&self) -> serde_json::Value {
        let mut obj = serde_json::Map::new();
        for key in KEYS {
            let entry = match self.slot(key) {
                Some(slot) => {
                    let kind = kind_of(key).unwrap_or(Kind::Str);
                    let value = match kind {
                        Kind::Int { .. } => match slot_raw(slot).parse::<u64>() {
                            Ok(n) => serde_json::Value::from(n),
                            Err(_) => serde_json::Value::from(slot.value.clone()),
                        },
                        Kind::Str => serde_json::Value::from(slot.value.clone()),
                    };
                    let spec = match kind {
                        Kind::Int { min, max } => {
                            serde_json::json!({"kind": "int", "min": min, "max": max})
                        }
                        Kind::Str => serde_json::json!({"kind": "str"}),
                    };
                    serde_json::json!({
                        "set": true,
                        "value": value,
                        "source": slot.source.as_str(),
                        "detail": slot.detail,
                        "origin": slot.origin_label(),
                        "spec": spec,
                    })
                }
                None => serde_json::json!({"set": false, "source": "unset"}),
            };
            obj.insert(key.to_string(), entry);
        }
        serde_json::Value::Object(obj)
    }

    /// `summary_json` を整形した本文 (テストの往復用)。
    #[allow(dead_code)]
    pub fn render_json(&self) -> String {
        serde_json::to_string_pretty(&self.summary_json()).unwrap_or_else(|_| "{}".to_string())
    }
}

/// task 3169: 実行時の `vram_budget` (serve_flash::FlashConfig) に使う値。
///
/// **env (`DENNO_AUTO_CONFIG`) は含めない。** env は `serve_flash` が
/// `auto_config::auto_requested(.., env)` で真偽値として読み、`1` / `true` /
/// `yes` / `on` を「auto 計画」として扱う。以前は解決済みの値をそのまま
/// `FlashConfig::vram_budget` に入れていたため、`DENNO_AUTO_CONFIG=1` が
/// 「1 MiB の固定予算」に化け、`true` / `yes` は auto にならなかった。
/// 数値の MiB を env で渡す経路は無い (`--vram-budget` を使う。診断もそう案内する)。
///
/// CLI 明示値と設定ファイルの `vram_budget` だけを実行時の予算として返す。
// `config.rs` を `#[path]` で取り込むテストモジュールでは未使用なので、
// テストバイナリの dead_code 警告を出さない (本体の main.rs からは使う)。
#[allow(dead_code)]
pub fn runtime_vram_budget(r: &Resolved) -> Option<String> {
    match r.slot("vram_budget") {
        Some(s) if matches!(s.source, Source::Cli | Source::Config) => Some(s.value.clone()),
        _ => None,
    }
}

/// 設定ファイルの文字列として 1 行に収める。task 4914: `\n` / `\t` / `\r`
/// だけでなく `\b` / `\f` とその他の制御文字も TOML のエスケープにする。
/// 以前は BEL / ESC / DEL などが生のまま `--print-config` に出て、
/// 端末エスケープの注入や「1 キー 1 行」の崩れを起こせた。
/// `\uXXXX` は 4 桁 (制御文字は U+0000..=U+009F なので 4 桁で足りる)。
fn quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if c.is_control() => out.push_str(&format!("\\u{:04X}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// `# source:` コメントに埋める文字列から制御文字を落とす。コメントは
/// 再読込されないので `\u{..}` 表記でよい (行の増殖だけを防ぐ)。
fn escape_comment_controls(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push_str(&format!("\\u{{{:x}}}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// 解決する。`cli` は**明示された**引数だけを持つ (clap の既定値は入れない)。
/// `env` はプロセスの環境変数全体でよい (既知の `DENNO_*` だけ見る)。
pub fn resolve(
    cli: &[(&'static str, String)],
    env: &BTreeMap<String, String>,
    file: Option<&FileConfig>,
) -> Result<Resolved, String> {
    let mut slots: BTreeMap<&'static str, Slot> = BTreeMap::new();
    for key in KEYS {
        let key: &'static str = key;
        if let Some((k, v)) = cli.iter().find(|(k, _)| *k == key) {
            let _ = k;
            slots.insert(
                key,
                Slot {
                    value: v.clone(),
                    source: Source::Cli,
                    detail: String::new(),
                },
            );
            continue;
        }
        if let Some(env_name) = env_var(key) {
            if let Some(v) = env.get(env_name) {
                // 空 / 空白だけの env は未設定とみなす (export DENNO_FLASH_HOST= の事故)。
                // 空白は ASCII だけ (env_parse と同じ規則。NBSP は値の一部)。
                if !trim_env(v).is_empty() {
                    slots.insert(
                        key,
                        Slot {
                            value: v.clone(),
                            source: Source::Env,
                            detail: env_name.to_string(),
                        },
                    );
                    continue;
                }
            }
        }
        if let Some(f) = file {
            if let Some(v) = f.get(key) {
                slots.insert(
                    key,
                    Slot {
                        value: v.as_text(),
                        source: Source::Config,
                        detail: f.origin.clone(),
                    },
                );
                continue;
            }
        }
        if let Some(d) = default_value(key) {
            slots.insert(
                key,
                Slot {
                    value: d.to_string(),
                    source: Source::Default,
                    detail: String::new(),
                },
            );
        }
    }
    let resolved = Resolved { slots };
    // 早期に型・範囲を検査する (print-config でも同じ検査を通す)
    for key in KEYS {
        if kind_of(key).map(|k| matches!(k, Kind::Int { .. })).unwrap_or(false) {
            resolved.number(key)?;
        }
    }
    Ok(resolved)
}

#[allow(dead_code)]
pub mod diag {
    use super::*;

    // ---------------------------------------------------------------- 環境変数の診断
    //
    // task 1066: `DENNO_*` の「矛盾」と「読まれない名前」を、値を漏らさずに列挙する
    // 純関数。`serve-flash` の起動前チェックとテストから同じ関数を呼べるよう、
    // プロセスの env もファイルも触らない (`env` は呼び手が渡す)。
    //
    // 検出するもの:
    // 1. 未知の `DENNO_*` (綴り違いは近い名前を提案する)
    // 2. 大文字小文字の取り違え / `DENNO_` 接頭辞の欠け (どちらも読まれない)
    // 3. 非推奨の名前 (`DEPRECATED_ENV`) と、その後継との値の食い違い
    // 4. 空値 (解決では未設定扱い) / 整数キーの型・範囲外
    // 5. `DENNO_KV_SLOTS=0` (未指定の旧来の書き方)、`DENNO_AUTO_CONFIG` の真偽値以外
    // 6. 出所の食い違い (CLI が env を、env が設定ファイルを黙って上書きする)
    // 7. 実効値どうしの矛盾 (max_tokens > max_ctx)
    //
    // **値は秘密名 (`is_secret_name`) なら出さない**。名前だけを出す。

    /// 診断の重大度。`Warn` は起動を止めない、`Error` は解決が失敗する。
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    pub enum Level {
        Warn,
        Error,
    }

    impl Level {
        pub fn as_str(self) -> &'static str {
            match self {
                Level::Warn => "warn",
                Level::Error => "error",
            }
        }
    }

    /// 診断 1 件。`code` は安定した識別子 (`env_unknown` など)、`message` は表示用。
    /// `vars` は関係する環境変数名だけで、**値は入れない**。
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct Diag {
        pub level: Level,
        pub code: &'static str,
        pub vars: Vec<String>,
        pub message: String,
    }

    impl Diag {
        fn new(level: Level, code: &'static str, vars: Vec<String>, message: String) -> Self {
            Diag {
                level,
                code,
                vars,
                message,
            }
        }

        /// `[warn] DENNO_X: ...` の 1 行 (stderr にそのまま出せる形)。
        /// 関係する env 名が無い診断 (CLI が設定ファイルを上書きする等) は
        /// `[warn] : ...` のような空の区切りを出さない。
        pub fn line(&self) -> String {
            if self.vars.is_empty() {
                format!("[{}] {}", self.level.as_str(), self.message)
            } else {
                format!(
                    "[{}] {}: {}",
                    self.level.as_str(),
                    self.vars.join(", "),
                    self.message
                )
            }
        }
    }

    /// serve-flash の設定として解決に使う env 名 (`SPEC` から作る)。
    pub fn known_env_vars() -> Vec<&'static str> {
        let mut v: Vec<&'static str> = SPEC.iter().filter_map(|s| s.2).collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// 非推奨の env 名 → 後継の env 名。
    ///
    /// `DENNO_MAX_CTX` はこの crate のどこでも読まれない (config 解決は
    /// `DENNO_FLASH_MAX_CTX` だけを見る)。汎用名で設定したつもりで既定値のまま
    /// 動く事故があるので、後継を案内する。
    pub const DEPRECATED_ENV: [(&str, &str); 1] = [("DENNO_MAX_CTX", "DENNO_FLASH_MAX_CTX")];

    /// 値が秘密ではない「数値リミット」の名前。`*TOKEN*` の規約では伏せられるが、
    /// 中身は公開してよい上限値なので例外にする。
    ///
    /// **完全一致だけ**を例外にする (接尾辞・部分一致・大小の揺れは認めない)。
    /// 例外の綴りを少し変えた名前 (`DENNO_FLASH_MAX_TOKENS_X` など) は
    /// 従来どおり伏せる — fail-closed。
    pub const NON_SECRET_VALUE_NAMES: [&str; 2] = ["DENNO_FLASH_MAX_TOKENS", "DENNO_MAX_TOKENS"];

    /// 秘密っぽい名前か。**値は見ない** (名前だけで判定する)。
    /// doctor.rs の `is_secret_key` と同じ規約 (伏せすぎる側に倒す)。
    /// `NON_SECRET_VALUE_NAMES` の完全一致だけが例外。
    pub fn is_secret_name(name: &str) -> bool {
        if NON_SECRET_VALUE_NAMES.contains(&name) {
            return false;
        }
        // 区切りが `_` でなく `-` でも伏せる (`x-api-key` のような設定キー)。
        let k = name.to_ascii_uppercase().replace('-', "_");
        // `*_KEY` / `*_KEYS` は接尾辞だけでなく語としても見る。`FOO_KEY_FILE` の
        // ように後ろに語が続く名前を `ends_with` だけで判定すると漏れる。
        // `KEYRING` / `MONKEY` のような 1 語は語分割で一致しないので巻き込まない。
        let key_segment = k.split('_').any(|s| s == "KEY" || s == "KEYS");
        // `PASSWORD` だけでなく `PASS` / `PASSPHRASE` / `PASSWD` も伏せる
        // (task 3389: `DENNO_DB_PASS` が素通りしていた)。`KEYRING` / `MONKEY`
        // を巻き込まないため `KEY` は語単位のまま、区切り無しの `APIKEY` だけ
        // 別途拾う。
        k.contains("API_KEY")
            || k.contains("APIKEY")
            || key_segment
            || k.contains("SECRET")
            || k.contains("TOKEN")
            || k.contains("PASS")
            || k.contains("AUTH")
            || k.ends_with("_KEY")
            || k.ends_with("_KEYS")
    }

    /// メッセージに載せてよい値。秘密名なら常に伏せる。
    fn show_value(name: &str, value: &str) -> String {
        if is_secret_name(name) {
            "<redacted>".to_string()
        } else {
            format!("`{value}`")
        }
    }

    /// 編集距離 (バイト単位)。短い ASCII 名だけを想定する。
    fn edit_distance(a: &str, b: &str) -> usize {
        let (a, b) = (a.as_bytes(), b.as_bytes());
        let mut prev: Vec<usize> = (0..=b.len()).collect();
        let mut cur = vec![0usize; b.len() + 1];
        for i in 1..=a.len() {
            cur[0] = i;
            for j in 1..=b.len() {
                let cost = usize::from(a[i - 1] != b[j - 1]);
                cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
            }
            std::mem::swap(&mut prev, &mut cur);
        }
        prev[b.len()]
    }

    /// `want` に近い既知の env 名を距離順で返す (誤字のヒント用)。
    fn suggest_env(want: &str) -> Vec<&'static str> {
        let mut cands: Vec<(&'static str, usize)> = known_env_vars()
            .into_iter()
            .chain(DEPRECATED_ENV.iter().map(|(old, _)| *old))
            .map(|name| (name, edit_distance(want, name)))
            .filter(|(name, d)| *name != want && *d <= 2 && *d * 3 <= name.len())
            .collect();
        cands.sort_unstable();
        cands.into_iter().map(|(n, _)| n).collect()
    }

    /// serve-flash 自身が読むが `SPEC` には無い env 名 (解決には使わない)。
    ///
    /// `serve-flash --strict-env` を env でも立てられるようにするためのゲート。
    /// `SPEC` に足すと `--print-config` と解決順の表に出てしまうので、ここに置く。
    pub const KNOWN_NON_CONFIG_ENV: [&str; 1] = ["DENNO_FLASH_STRICT_ENV"];

    /// serve-flash 起動時の「未知の `DENNO_*`」報告から外す名前か。
    ///
    /// serve-flash の設定として解決に使うのは `SPEC` の 10 本だけなので、それ以外の
    /// `DENNO_*` はすべてこの起動では読まれない。ただし denno-engine / denno-server
    /// が読むチューニング名は 600 本以上あり (`DENNO_PF_*` / `DENNO_EXPERT_*` など)、
    /// ラボの env を毎回「未知」と言うと警告で埋まる。そこで既定では次だけを黙る:
    ///
    /// - エンジン側の名前空間 (`DENNO_FLASH_` 以外) で、設定名に近くないもの
    /// - 既知の非設定名 (`KNOWN_NON_CONFIG_ENV`)
    ///
    /// `DENNO_FLASH_` 空間と、設定名に近い名前 (誤字の疑い) は残す。
    /// 値の検査は元々「既知の名前」にしか無いので、黙っても検査は落ちない。
    pub fn is_quiet_unknown(name: &str) -> bool {
        if !name.starts_with("DENNO_") {
            return false;
        }
        if KNOWN_NON_CONFIG_ENV.contains(&name) {
            return true;
        }
        if name.starts_with("DENNO_FLASH_") {
            return false;
        }
        // 秘密っぽい名前は黙らない (読まれない API キーを設定している事故を
        // 見逃さない。値は出さず名前だけ出す)。
        if is_secret_name(name) {
            return false;
        }
        if known_env_vars().contains(&name) || DEPRECATED_ENV.iter().any(|(old, _)| *old == name) {
            return false;
        }
        // 設定名に近い = 誤字の疑いがあるので報告する
        suggest_env(name).is_empty()
    }

    /// `DENNO_AUTO_CONFIG` が真偽値として解釈できる綴りか。
    /// (`denno_engine::auto_config::auto_requested` が受けるのは真側の 5 つだけ。
    /// それ以外は黙って「無効」になるので、ここで列挙して警告する。)
    fn auto_config_spelling_ok(v: &str) -> bool {
        matches!(
            trim_env(v).to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes" | "auto" | "0" | "false" | "off" | "no"
        )
    }

    /// env だけを見る診断 (ファイルも CLI も見ない純関数)。
    pub fn diagnose_env(env: &BTreeMap<String, String>) -> Vec<Diag> {
        diagnose_env_with(env, false)
    }

    /// `diagnose_env` の scoped 版。`quiet_engine` が true なら
    /// `is_quiet_unknown` の名前を `env_unknown` として報告しない
    /// (serve-flash 起動用。ラボのエンジン env で警告を埋めない)。
    pub fn diagnose_env_with(env: &BTreeMap<String, String>, quiet_engine: bool) -> Vec<Diag> {
        let known = known_env_vars();
        let mut out: Vec<Diag> = Vec::new();

        for (name, value) in env {
            let upper = name.to_ascii_uppercase();
            let exact = known.contains(&name.as_str())
                || KNOWN_NON_CONFIG_ENV.contains(&name.as_str());
            let deprecated = DEPRECATED_ENV
                .iter()
                .find(|(old, _)| *old == upper.as_str());

            if let Some((old, new)) = deprecated {
                // 大小の取り違えも「読まれない」ので併せて言う
                let spelling = if *name == upper {
                    String::new()
                } else {
                    format!(" (変数名は大文字小文字を区別する。`{old}` と書く)")
                };
                out.push(Diag::new(
                    Level::Warn,
                    "env_deprecated",
                    vec![name.clone()],
                    format!(
                        "非推奨の名前。serve-flash は読まない。`{new}` を使う{spelling}"
                    ),
                ));
                continue;
            }

            // 大文字に直すと既知 = 大小の取り違え (接頭辞の検査より先に見る)
            let upper_known = known.iter().any(|k| *k == upper)
                || KNOWN_NON_CONFIG_ENV.contains(&upper.as_str());
            if !exact && upper_known {
                out.push(Diag::new(
                    Level::Warn,
                    "env_case",
                    vec![name.clone()],
                    format!("変数名は大文字小文字を区別する。`{upper}` と書く (この名前は読まれない)"),
                ));
                continue;
            }

            // `DENNO_` で始まらない名前: 既知の名前と近いときだけ拾う
            // (無関係な env を毎回警告しないため)。完全一致は上で弾いてある。
            if !name.starts_with("DENNO_") {
                let best = known
                    .iter()
                    .copied()
                    .map(|k| (edit_distance(&upper, k), k))
                    .filter(|(d, _)| *d <= 2)
                    .min();
                if let Some((_, best)) = best {
                    out.push(Diag::new(
                        Level::Warn,
                        "env_unprefixed",
                        vec![name.clone()],
                        format!("`DENNO_` 接頭辞が無いので読まれない。もしかして: `{best}`"),
                    ));
                }
                continue;
            }

            if !exact {
                // エンジン側の env (設定名に近くない `DENNO_*`) は黙る
                if quiet_engine && is_quiet_unknown(name) {
                    continue;
                }
                let hint = match suggest_env(name) {
                    v if v.is_empty() => String::new(),
                    v => format!("。もしかして: {}", v.join(", ")),
                };
                out.push(Diag::new(
                    Level::Warn,
                    "env_unknown",
                    vec![name.clone()],
                    format!("未知の `DENNO_*` は無視される{hint}"),
                ));
                continue;
            }

            // ここから既知の名前
            if trim_env(value).is_empty() {
                out.push(Diag::new(
                    Level::Warn,
                    "env_empty",
                    vec![name.clone()],
                    "空値は未設定として扱う (既定値 / 設定ファイルが使われる)".to_string(),
                ));
                continue;
            }

            let key = known
                .iter()
                .find(|k| **k == name.as_str())
                .and_then(|k| SPEC.iter().find(|s| s.2 == Some(*k)))
                .map(|s| s.0)
                .unwrap_or("");

            if let Some(Kind::Int { min, max }) = kind_of(key) {
                let raw = trim_env(value);
                match raw.parse::<u64>() {
                    Ok(n) if n >= min && n <= max => {}
                    Ok(n) => out.push(Diag::new(
                        Level::Error,
                        "env_out_of_range",
                        vec![name.clone()],
                        format!("`{key}` の範囲は {min}..={max} (指定値 {n})"),
                    )),
                    Err(_) => out.push(Diag::new(
                        Level::Error,
                        "env_not_integer",
                        vec![name.clone()],
                        format!(
                            "`{key}` は 10 進整数 {min}..={max} で書く (指定値 {})",
                            show_value(name, value)
                        ),
                    )),
                }
            }

            if name == "DENNO_KV_SLOTS" && trim_env(value) == "0" {
                out.push(Diag::new(
                    Level::Warn,
                    "kv_slots_legacy_zero",
                    vec![name.clone()],
                    "0 は「未指定」の旧来の書き方。既定 2 が使われる (明示するなら 1..=8)".to_string(),
                ));
            }

            if name == "DENNO_AUTO_CONFIG" && !auto_config_spelling_ok(value) {
                out.push(Diag::new(
                    Level::Warn,
                    "auto_config_spelling",
                    vec![name.clone()],
                    format!(
                        "真偽値として解釈できないので「無効」になる (指定値 {})。\
                         受け付けるのは 1/true/on/yes/auto/0/false/off/no。\
                         MiB は --vram-budget で渡す",
                        show_value(name, value)
                    ),
                ));
            }
        }

        sort_diags(&mut out);
        out
    }

    /// env と、CLI の明示値と、設定ファイルを突き合わせる。
    ///
    /// `resolve()` と同じ引数を取り、**解決はしない** (副作用なし)。解決自体が
    /// 失敗する場合は `resolve_error` を 1 件足し、実効値どうしの検査は飛ばす。
    pub fn diagnose(
        cli: &[(&'static str, String)],
        env: &BTreeMap<String, String>,
        file: Option<&FileConfig>,
    ) -> Vec<Diag> {
        diagnose_with(cli, env, file, false)
    }

    /// `diagnose` の scoped 版。`quiet_engine` の意味は `diagnose_env_with` と同じ。
    pub fn diagnose_with(
        cli: &[(&'static str, String)],
        env: &BTreeMap<String, String>,
        file: Option<&FileConfig>,
        quiet_engine: bool,
    ) -> Vec<Diag> {
        let mut out = diagnose_env_with(env, quiet_engine);

        for key in KEYS {
            let cli_val = cli.iter().find(|(k, _)| *k == key).map(|(_, v)| v.trim());
            let env_name = env_var(key);
            let env_val = env_name
                .and_then(|n| env.get(n).map(|v| (n, trim_env(v))))
                .filter(|(_, v)| !v.is_empty());
            let file_val = file
                .and_then(|f| f.get(key))
                .map(|v| v.as_text())
                .map(|v| v.trim().to_string());

            // CLI が env を黙って上書きする
            if let (Some(c), Some((n, e))) = (cli_val, env_val) {
                if c != e {
                    out.push(Diag::new(
                        Level::Warn,
                        "env_shadowed_by_cli",
                        vec![n.to_string()],
                        format!(
                            "`{key}` は CLI が最優先。env の値 {} は使われない (実効: {})",
                            show_value(n, e),
                            show_value(n, c)
                        ),
                    ));
                }
            }
            // env が設定ファイルを黙って上書きする
            if let (Some((n, e)), Some(f)) = (env_val, file_val.as_deref()) {
                if e != f {
                    // CLI があれば実効値はそちら。env が勝つと書くと嘘になる
                    // (task 3091: 3 段すべてが違うときの「実効」の誤表示)。
                    let effective = cli_val.unwrap_or(e);
                    out.push(Diag::new(
                        Level::Warn,
                        "config_shadowed_by_env",
                        vec![n.to_string()],
                        format!(
                            "`{key}` は env > 設定ファイル。{origin} の値 {} は使われない (実効: {})",
                            show_value(n, f),
                            show_value(n, effective),
                            origin = file.map(|f| f.origin.as_str()).unwrap_or("")
                        ),
                    ));
                }
            }
            // env が無く CLI が設定ファイルを上書きする
            if let (Some(c), None, Some(f)) = (cli_val, env_val, file_val.as_deref()) {
                if c != f {
                    let n = env_name.unwrap_or(key);
                    out.push(Diag::new(
                        Level::Warn,
                        "config_shadowed_by_cli",
                        vec![],
                        format!(
                            "`{key}` は CLI が最優先。{origin} の値 {} は使われない (実効: {})",
                            show_value(n, f),
                            show_value(n, c),
                            origin = file.map(|f| f.origin.as_str()).unwrap_or("")
                        ),
                    ));
                }
            }
        }

        match resolve(cli, env, file) {
            Ok(r) => value_diags(&r, &mut out),
            Err(e) => out.push(Diag::new(Level::Error, "resolve_error", vec![], e)),
        }

        sort_diags(&mut out);
        out
    }

    /// 解決済みの実効値どうしの矛盾を見る。
    fn value_diags(r: &Resolved, out: &mut Vec<Diag>) {
        // max_tokens が文脈長を超える: 文脈が埋まった時点で止まるので上限に届かない。
        if let (Ok(Some(mt)), Ok(Some(mc))) = (r.number("max_tokens"), r.number("max_ctx")) {
            if mt > mc {
                out.push(Diag::new(
                    Level::Warn,
                    "max_tokens_over_ctx",
                    vec![],
                    format!(
                        "max_tokens={mt} が max_ctx={mc} を超える。文脈が埋まった時点で止まるので {mt} には届かない"
                    ),
                ));
            }
        }
    }

    /// 出力順を安定させる (`code` → `vars`)。
    fn sort_diags(out: &mut [Diag]) {
        out.sort_by(|a, b| {
            a.code
                .cmp(b.code)
                .then_with(|| a.vars.join(",").cmp(&b.vars.join(",")))
                .then_with(|| a.message.cmp(&b.message))
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env_of(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn parses_flat_toml_subset() {
        let f = parse_str(
            "# comment\n\ndir = \"/models/flash\"\nport = 9001\nname = 'lite'\nmax_ctx = 2048 # tail\n",
            "t.toml",
        )
        .unwrap();
        assert_eq!(f.get("dir"), Some(&Value::Str("/models/flash".into())));
        assert_eq!(f.get("port"), Some(&Value::Int(9001)));
        assert_eq!(f.get("name"), Some(&Value::Str("lite".into())));
        assert_eq!(f.get("max_ctx"), Some(&Value::Int(2048)));
    }

    #[test]
    fn parses_escapes() {
        let f = parse_str("name = \"a\\\"b\\\\c\\td\"\n", "t.toml").unwrap();
        assert_eq!(f.get("name"), Some(&Value::Str("a\"b\\c\td".into())));
    }

    #[test]
    fn rejects_unknown_key_with_hint() {
        let e = parse_str("prot = 1\n", "t.toml").unwrap_err();
        assert!(e.contains("未知のキー `prot`"), "{e}");
        assert!(e.contains("port"), "{e}");
        assert!(e.contains("t.toml:1"), "{e}");
    }

    #[test]
    fn rejects_wrong_type() {
        let e = parse_str("port = \"abc\"\n", "t.toml").unwrap_err();
        assert!(e.contains("`port` は整数"), "{e}");
        let e = parse_str("max_ctx = 2048.5\n", "t.toml").unwrap_err();
        assert!(e.contains("未対応"), "{e}");
    }

    #[test]
    fn rejects_out_of_range() {
        let e = parse_str("port = 70000\n", "t.toml").unwrap_err();
        assert!(e.contains("0..=65535"), "{e}");
        let e = parse_str("kv_slots = 9\n", "t.toml").unwrap_err();
        assert!(e.contains("0..=8"), "{e}");
    }

    #[test]
    fn rejects_duplicates_and_sections() {
        assert!(parse_str("port = 1\nport = 2\n", "t.toml")
            .unwrap_err()
            .contains("重複"));
        assert!(parse_str("[serve]\nport = 1\n", "t.toml")
            .unwrap_err()
            .contains("セクション"));
    }

    /// task 4844: NUL バイトは引用符内でも拒否し、行番号を出す。
    #[test]
    fn rejects_nul_bytes_with_line_number() {
        let e = parse_str("dir = \"a\0b\"\n", "t.toml").unwrap_err();
        assert!(e.contains("NUL"), "{e}");
        assert!(e.contains("t.toml:1:"), "{e}");
        assert!(!e.contains('\0'), "エラー文に生の NUL: {e:?}");

        let e = parse_str("port = 5\nname = \"x\0y\"\n", "t.toml").unwrap_err();
        assert!(e.contains("t.toml:2:"), "{e}");
    }

    #[test]
    fn precedence_cli_env_file_default() {
        let f = parse_str("port = 9001\nhost = \"cfg-host\"\nname = \"cfg-name\"\n", "c.toml")
            .unwrap();
        let env = env_of(&[("DENNO_FLASH_PORT", "9002"), ("DENNO_FLASH_HOST", "env-host")]);
        let cli = vec![("port", "9003".to_string())];
        let r = resolve(&cli, &env, Some(&f)).unwrap();
        assert_eq!(r.string("port").as_deref(), Some("9003"));
        assert_eq!(r.source("port"), Some(Source::Cli));
        assert_eq!(r.string("host").as_deref(), Some("env-host"));
        assert_eq!(r.source("host"), Some(Source::Env));
        assert_eq!(r.string("name").as_deref(), Some("cfg-name"));
        assert_eq!(r.source("name"), Some(Source::Config));
        assert_eq!(r.string("max_ctx").as_deref(), Some("4096"));
        assert_eq!(r.source("max_ctx"), Some(Source::Default));
        assert_eq!(r.path("dir"), None);
        assert_eq!(r.source("dir"), None);
    }

    #[test]
    fn empty_env_is_unset() {
        let env = env_of(&[("DENNO_FLASH_HOST", "  ")]);
        let r = resolve(&[], &env, None).unwrap();
        assert_eq!(r.string("host").as_deref(), Some("127.0.0.1"));
        assert_eq!(r.source("host"), Some(Source::Default));
    }

    #[test]
    fn bad_env_number_is_actionable() {
        let env = env_of(&[("DENNO_FLASH_PORT", "http")]);
        let e = resolve(&[], &env, None).unwrap_err();
        assert!(e.contains("DENNO_FLASH_PORT"), "{e}");
        // 範囲外も出所付き
        let env = env_of(&[("DENNO_FLASH_PORT", "70000")]);
        let e = resolve(&[], &env, None).unwrap_err();
        assert!(e.contains("0..=65535"), "{e}");
    }

    #[test]
    fn render_marks_source_and_unset() {
        let env = env_of(&[("DENNO_FLASH_PORT", "9002")]);
        let r = resolve(&[], &env, None).unwrap();
        let s = r.render();
        assert!(s.contains("port = 9002  # source: env DENNO_FLASH_PORT"), "{s}");
        assert!(s.contains("host = \"127.0.0.1\"  # source: default"), "{s}");
        assert!(s.contains("# dir = <unset>"), "{s}");
    }

    #[test]
    fn every_key_has_a_spec() {
        for k in KEYS {
            assert!(spec(k).is_some(), "no spec for {k}");
        }
        assert_eq!(SPEC.len(), KEYS.len());
    }
}
