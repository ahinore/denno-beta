//! GGUF コンテナリーダ (P19)。
//!
//! v2/v3 形式に対応 (Qwen3.5 の unsloth GGUF は v3)。仕様:
//! https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/gguf.cpp
//!
//! - 参照: GGUF 形式仕様 (ggml/llama.cpp — MIT License,
//!   Copyright (c) 2023-2026 The ggml authors)。形式仕様の参照のみで、
//!   パーサ本体は独自の Rust 実装 (コードの逐語コピーは含まない)。
//! - メタデータ KV とテンソル情報のみパースし、データ部は mmap のまま参照する。
//! - テンソル名は llama.cpp が付ける正規名 (例: blk.0.attn_q.weight)。

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;

use crate::kquant::GgmlType;
use crate::quant::{ChunkedQuantStats, Linear};

#[derive(Debug)]
pub struct GgufError(pub String);

impl std::fmt::Display for GgufError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "gguf: {}", self.0)
    }
}

impl std::error::Error for GgufError {}

fn err<T>(msg: impl Into<String>) -> Result<T, GgufError> {
    Err(GgufError(msg.into()))
}

/// 読み込み時の全テンソル範囲検査を有効にする env ゲート (task 912)。
///
/// 既定は off。`DENNO_GGUF_VALIDATE_LAYOUT=1` で `open` / `open_split` が
/// テンソルのデータ範囲をファイル長と突き合わせ、外れていれば `Err` を返す。
/// 値が `0` のときは off (`=0` で明示的に切り戻せる)。
fn layout_validation_enabled() -> bool {
    match std::env::var_os("DENNO_GGUF_VALIDATE_LAYOUT") {
        None => false,
        Some(v) => v != "0",
    }
}

/// P1622: cold-start の読み出しヒント (madvise) を有効にする env ゲート。
///
/// 既定は off (未設定・空・`off`・`0`)。`willneed` / `sequential` のときだけ
/// [`GgufFile::advise_read_hint`] / [`GgufFile::advise_tensor_read_hint`] が
/// `madvise` を出す。未知の値はエラーにする (設定の typo を黙って無視しない)。
fn madvise_hint_mode() -> Result<Option<memmap2::Advice>, GgufError> {
    let raw = match std::env::var_os("DENNO_GGUF_MADV_HINT") {
        None => return Ok(None),
        Some(v) => match v.into_string() {
            Ok(s) => s,
            Err(_) => return err("DENNO_GGUF_MADV_HINT が UTF-8 でない"),
        },
    };
    match raw.trim() {
        "" | "off" | "0" => Ok(None),
        "willneed" => Ok(Some(memmap2::Advice::WillNeed)),
        "sequential" => Ok(Some(memmap2::Advice::Sequential)),
        other => err(format!(
            "DENNO_GGUF_MADV_HINT の値が不明: {other:?} (off|willneed|sequential)"
        )),
    }
}

const GT_U8: u32 = 0;
const GT_I8: u32 = 1;
const GT_U16: u32 = 2;
const GT_I16: u32 = 3;
const GT_U32: u32 = 4;
const GT_I32: u32 = 5;
const GT_F32: u32 = 6;
const GT_BOOL: u32 = 7;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;
const GT_U64: u32 = 10;
const GT_I64: u32 = 11;
const GT_F64: u32 = 12;

// GGUF メタデータ値型 (gguf.h enum gguf_type と同一)
#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    /// 配列はフラットに保持 (ネスト配列は未対応 = 仕様上も非推奨)
    Arr(Vec<GgufValue>),
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            GgufValue::U8(v) => Some(*v as u64),
            GgufValue::U16(v) => Some(*v as u64),
            GgufValue::U32(v) => Some(*v as u64),
            GgufValue::U64(v) => Some(*v),
            GgufValue::I8(v) => Some(*v as u64),
            GgufValue::I16(v) => Some(*v as u64),
            GgufValue::I32(v) => Some(*v as u64),
            GgufValue::I64(v) => Some(*v as u64),
            _ => None,
        }
    }
    /// 非負の整数として読む。負の符号付き整数は `None`。
    ///
    /// [`Self::as_u64`] は既存契約 (2 の補数で u64 に写す) を保つため、
    /// 個数・次元のように負値が意味を持たないキーではこちらを使う
    /// (task 4529: `-1` が `u64::MAX` に化けて上限検査をすり抜けるのを防ぐ)。
    pub fn as_u64_nonneg(&self) -> Option<u64> {
        match self {
            GgufValue::I8(v) => u64::try_from(*v).ok(),
            GgufValue::I16(v) => u64::try_from(*v).ok(),
            GgufValue::I32(v) => u64::try_from(*v).ok(),
            GgufValue::I64(v) => u64::try_from(*v).ok(),
            other => other.as_u64(),
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            GgufValue::F32(v) => Some(*v),
            GgufValue::F64(v) => Some(*v as f32),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            GgufValue::Bool(b) => Some(*b),
            _ => None,
        }
    }
    /// s164 (K5): 配列の要素数。配列以外は None。
    /// (既存の as_u64 / as_f32 / as_str / as_bool の意味は変えない = additive)
    pub fn as_array_len(&self) -> Option<usize> {
        match self {
            GgufValue::Arr(v) => Some(v.len()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    /// split GGUF 内のファイル番号 (単一ファイルなら常に 0)。
    /// `offset` / `nbytes` は **このファイル** のデータ部先頭からの値。
    pub file: usize,
    /// 次元 (ne[0] が最速・行)
    pub dims: [u64; 4],
    pub ty: GgmlType,
    /// データ部先頭からのオフセット
    pub offset: u64,
    pub nbytes: u64,
}

/// split GGUF の 1 パート (mmap とそのファイルのデータ部開始位置)。
struct GgufPart {
    mmap: std::sync::Arc<Mmap>,
    /// テンソルデータ部の **このファイル内** 開始位置
    data_start: u64,
    /// このパートのファイルパス (P-MOE-C1: mmap を通さない `pread` 読み用)。
    path: std::path::PathBuf,
}

impl GgufPart {
    fn map(path: &Path) -> Result<Self, GgufError> {
        let file = File::open(path).map_err(|e| GgufError(format!("open {path:?}: {e}")))?;
        let mmap = unsafe { Mmap::map(&file).map_err(|e| GgufError(format!("mmap {path:?}: {e}")))? };
        Ok(GgufPart {
            mmap: std::sync::Arc::new(mmap),
            data_start: 0,
            path: path.to_path_buf(),
        })
    }
}

pub struct GgufFile {
    /// split GGUF の各パート (split.no 昇順)。単一ファイルなら 1 要素。
    /// テンソルのデータは `GgufTensorInfo::file` が指すパートの mmap にある。
    parts: Vec<GgufPart>,
    pub version: u32,
    pub alignment: u64,
    /// テンソルデータ部のファイル内開始位置 (パート 0 の値)
    pub data_start: u64,
    pub metadata: HashMap<String, GgufValue>,
    /// (テンソル名 → 情報)。split でも 1 つの表にまとめる。
    pub tensors: HashMap<String, GgufTensorInfo>,
    /// ファイル内順 (dequant の列挙・検証用)。split では split.no 昇順の連結。
    pub tensor_order: Vec<String>,
}

/// split GGUF のシャード名を解釈する (`<stem>-<index>-of-<total>.gguf`、1 始まり)。
///
/// 返り値は `(stem, index, total, index の桁数, total の桁数)`。
/// パターンに合わない名前は `None` (単一ファイル扱いにフォールバック)。
fn parse_shard_name(name: &str) -> Option<(String, u64, u64, usize, usize)> {
    let body = name.strip_suffix(".gguf")?;
    let (left, total_s) = body.rsplit_once('-')?;
    let (left2, of) = left.rsplit_once('-')?;
    let (stem, index_s) = left2.rsplit_once('-')?;
    if of != "of" || stem.is_empty() {
        return None;
    }
    if index_s.is_empty()
        || total_s.is_empty()
        || !index_s.bytes().all(|b| b.is_ascii_digit())
        || !total_s.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let index = index_s.parse::<u64>().ok()?;
    let total = total_s.parse::<u64>().ok()?;
    Some((stem.to_string(), index, total, index_s.len(), total_s.len()))
}

/// split GGUF のシャード総数の上限 (task 4149)。
///
/// `of-999999999` のような壊れた宣言でディレクトリ全走査や巨大な確保をしないための
/// 上限。実在する分割モデルは数本〜数十本なので 65535 で十分。
const MAX_SPLIT_SHARDS: u64 = 65535;

/// 1 本の GGUF パスから、同じディレクトリ内の分割シャードを決定的な順序で解決する。
///
/// - ファイル名が `<stem>-<index>-of-<total>.gguf` に一致し `total > 1` なら、
///   同じ stem / total を持つ兄弟をディレクトリから集め、`index` 昇順に並べて返す。
/// - シャード番号は 1 始まり。`00000-of-...` / `...-of-00000` / `index > total` /
///   `total > MAX_SPLIT_SHARDS` は `Err` (パニックも巨大確保もしない)。
/// - 欠番があれば **欠けているシャード名を名指しして** `Err`。
/// - パターンに一致しない名前 (通常の単一ファイル) は `vec![path]` を返す
///   (従来どおりの単一ファイル経路)。`total == 1` も単一ファイルとして扱う。
///
/// 返すパスはすべて実在するファイル。並びはファイル名の index 昇順で、
/// 呼び出し側はそのまま [`GgufFile::open_split`] に渡せる。
pub fn discover_shard_paths(path: &Path) -> Result<Vec<PathBuf>, GgufError> {
    let file_name = match path.file_name().and_then(|s| s.to_str()) {
        Some(n) => n,
        None => return Ok(vec![path.to_path_buf()]),
    };
    let Some((stem, index, total, idx_w, total_w)) = parse_shard_name(file_name) else {
        return Ok(vec![path.to_path_buf()]);
    };
    // 1 始まり・件数の整合・上限。どれも走査前に弾く (OOM 防止)。
    if total == 0 {
        return err(format!("split シャード名の総数が 0: {file_name:?}"));
    }
    if total > MAX_SPLIT_SHARDS {
        return err(format!(
            "split シャード名の総数 {total} が上限 {MAX_SPLIT_SHARDS} を超える: {file_name:?}"
        ));
    }
    if index == 0 {
        return err(format!("split シャード番号が 0 (1 始まり): {file_name:?}"));
    }
    if index > total {
        return err(format!(
            "split シャード番号 {index} が総数 {total} を超える: {file_name:?}"
        ));
    }
    if total == 1 {
        return Ok(vec![path.to_path_buf()]);
    }

    let dir = match path.parent() {
        Some(d) if !d.as_os_str().is_empty() => d.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let entries = std::fs::read_dir(&dir).map_err(|e| {
        GgufError(format!(
            "split シャードのディレクトリを読めない {dir:?}: {e}"
        ))
    })?;
    // task 4604: 同じ index の候補を全部集めてから判定する。`read_dir` の列挙順は
    // ファイルシステム依存なので、その場で最初の重複を返すとエラー本文 (どの 2 本を
    // 名指しするか) が実行ごとに変わりうる。候補をパス順に並べてから最小の 2 本を
    // 名指しすることで、重複エラーも決定的にする (fail-closed は従来どおり)。
    let mut found: Vec<Vec<PathBuf>> = vec![Vec::new(); total as usize];
    for entry in entries {
        let entry =
            entry.map_err(|e| GgufError(format!("split シャードの列挙に失敗 {dir:?}: {e}")))?;
        let p = entry.path();
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let Some((s, i, t, _, _)) = parse_shard_name(name) else {
            continue;
        };
        if s != stem || t != total || i == 0 || i > total {
            continue;
        }
        if !p.is_file() {
            continue;
        }
        found[(i - 1) as usize].push(p);
    }
    for (i, cands) in found.iter_mut().enumerate() {
        cands.sort();
        if cands.len() > 1 {
            return err(format!(
                "split シャード番号 {} が重複: {:?} と {:?}",
                i + 1,
                cands[0],
                cands[1]
            ));
        }
    }
    let mut paths = Vec::with_capacity(total as usize);
    for (i, mut cands) in found.into_iter().enumerate() {
        match cands.pop() {
            Some(p) => paths.push(p),
            None => {
                let missing = format!(
                    "{stem}-{:0idx_w$}-of-{:0total_w$}.gguf",
                    i + 1,
                    total,
                    idx_w = idx_w,
                    total_w = total_w
                );
                return err(format!(
                    "split GGUF のシャードが欠けている: {missing} (split.count={total})"
                ));
            }
        }
    }
    Ok(paths)
}

impl GgufFile {
    /// 1 本のパスから分割シャードを自動解決して開く (task 4149)。
    ///
    /// [`discover_shard_paths`] で兄弟シャードを index 昇順に集め、[`Self::open_split`]
    /// に渡す。通常の単一ファイルはそのまま単一ファイルとして開く。
    pub fn open_sharded(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let paths = discover_shard_paths(path.as_ref())?;
        Self::open_split(&paths)
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let mut part = GgufPart::map(path.as_ref())?;
        let p = parse_fields(&part.mmap)?;
        part.data_start = p.data_start;
        let f = Self::from_parts(vec![part], p);
        // 2026-11-26 (task 912): 読み込み時に全テンソルの範囲を検査するのは
        // env ゲート `DENNO_GGUF_VALIDATE_LAYOUT=1` のときだけ (既定 off)。
        // 既定 on にしない理由: `denno tokenize` などのトークナイザ専用 GGUF は
        // 「テンソルを宣言するがデータを置かない」形が既存の利用 (テスト fixture
        // 含む) にあり、そこで開けなくなると後方互換が壊れる。境界検査そのものは
        // `tensor_bytes` / `validate_layout` が常に行う (パニックはしない)。
        if layout_validation_enabled() {
            f.validate_layout()?;
        }
        Ok(f)
    }

    /// P-MOE-A1: split GGUF (`*-00001-of-00006.gguf` 形式) を 1 つのテンソル表として開く。
    ///
    /// - 各パートの `split.count` / `split.no` / `split.tensors.count` を読み、
    ///   `split.no` 昇順に並べる。
    /// - `split.no` が 0..count-1 の連番でない (欠番・重複)、`split.count` が
    ///   渡したパス数と違う、`split.tensors.count` (全体の宣言値) が実際のテンソル数と
    ///   違う、テンソル名がパート間で重複する — のいずれかならエラー。
    /// - メタデータは `split.no == 0` のパートを正とし、他パートにしか無いキーだけ
    ///   補う (上書きはしない)。
    /// - テンソルの `offset` は各パートのデータ部先頭からの値のまま保持し、
    ///   `GgufTensorInfo::file` でパートを指す。`tensor_bytes` はパートを跨いで
    ///   正しいバイト列を返す。
    pub fn open_split(paths: &[std::path::PathBuf]) -> Result<Self, GgufError> {
        if paths.is_empty() {
            return err("open_split: パスが空");
        }
        if paths.len() == 1 {
            // task 4149: 分割 GGUF の 1 パートだけを渡された場合、`Self::open` は
            // `split.count` を見ずに「単一ファイル」として黙って開いていた。
            // ミドルシャード (`...-00002-of-00003.gguf`) を 1 本だけ渡すと、
            // 残りのパートのテンソルが欠けたまま成功する (silent corruption)。
            // 宣言されたパート数が 2 以上なら欠けとして明示エラーにする。
            // 単一ファイル (`split.count` 無し / 1) の経路は従来どおり。
            let f = Self::open(&paths[0])?;
            if let Some(count) = f.metadata.get("split.count").and_then(|v| v.as_u64()) {
                if count > 1 {
                    return err(format!(
                        "split.count={count} の GGUF を 1 パートだけで開こうとした: パートが欠けている ({:?})",
                        paths[0]
                    ));
                }
            }
            return Ok(f);
        }

        // 1. 全パートを mmap してヘッダを解析する。
        struct Shard {
            no: usize,
            count: usize,
            tensors_count: Option<u64>,
            path: std::path::PathBuf,
            part: GgufPart,
            parsed: ParsedFields,
        }
        let mut shards: Vec<Shard> = Vec::with_capacity(paths.len());
        for path in paths {
            let mut part = GgufPart::map(path)?;
            let parsed = parse_fields(&part.mmap)?;
            part.data_start = parsed.data_start;
            let kv = |k: &str| parsed.metadata.get(k).and_then(|v| v.as_u64());
            let (Some(no), Some(count)) = (kv("split.no"), kv("split.count")) else {
                return err(format!(
                    "split GGUF に split.no / split.count が無い: {path:?}"
                ));
            };
            shards.push(Shard {
                no: no as usize,
                count: count as usize,
                tensors_count: kv("split.tensors.count"),
                path: path.clone(),
                part,
                parsed,
            });
        }

        // 2. split.no 昇順に並べ、欠番・重複・件数不一致を弾く。
        shards.sort_by_key(|s| s.no);
        for (i, s) in shards.iter().enumerate() {
            if s.no != i {
                return err(format!(
                    "split.no が連番でない: 位置 {i} に split.no={} ({:?})",
                    s.no, s.path
                ));
            }
            if s.count != shards.len() {
                return err(format!(
                    "split.count={} が渡したパート数 {} と一致しない ({:?})",
                    s.count,
                    shards.len(),
                    s.path
                ));
            }
        }

        // 3. テンソル表を 1 つにまとめる (名前の重複は破損とみなす)。
        let mut tensors: HashMap<String, GgufTensorInfo> = HashMap::new();
        let mut tensor_order: Vec<String> = Vec::new();
        for (file, s) in shards.iter().enumerate() {
            for name in &s.parsed.tensor_order {
                let mut info = s.parsed.tensors[name].clone();
                info.file = file;
                if tensors.insert(name.clone(), info).is_some() {
                    return err(format!("テンソル名が split 間で重複: {name} ({:?})", s.path));
                }
                tensor_order.push(name.clone());
            }
        }

        // 4. `split.tensors.count` は **モデル全体のテンソル数** で、全パートに同じ値が
        //    書かれる (総和ではない)。実モデル (1,224 本 / 4 分割) では各パートが 1,224 を
        //    宣言するため、総和すると 4,896 になって必ず落ちる。
        //    全パートが同値を宣言していることを要求し、その値を実数と突き合わせる。
        let declared: Option<u64> = {
            let mut v: Option<u64> = None;
            let mut all = true;
            for s in &shards {
                match s.tensors_count {
                    Some(n) => match v {
                        None => v = Some(n),
                        Some(prev) if prev == n => {}
                        Some(prev) => {
                            return err(format!(
                                "split.tensors.count がパート間で食い違う: {prev} と {n} ({:?})",
                                s.path
                            ))
                        }
                    },
                    None => all = false,
                }
            }
            all.then_some(v.unwrap_or(0))
        };
        if let Some(declared) = declared {
            if declared != tensor_order.len() as u64 {
                return err(format!(
                    "split.tensors.count={declared} (全体の宣言値) が実際のテンソル数 {} と一致しない",
                    tensor_order.len()
                ));
            }
        }

        // 5. メタデータは split.no == 0 を正とし、欠けているキーだけ補う。
        let mut metadata = shards[0].parsed.metadata.clone();
        for s in &shards[1..] {
            for (k, v) in &s.parsed.metadata {
                metadata.entry(k.clone()).or_insert_with(|| v.clone());
            }
        }

        let head = shards.remove(0);
        let mut parts: Vec<GgufPart> = vec![head.part];
        parts.extend(shards.into_iter().map(|s| s.part));

        let f = GgufFile {
            parts,
            version: head.parsed.version,
            alignment: head.parsed.alignment,
            data_start: head.parsed.data_start,
            metadata,
            tensors,
            tensor_order,
        };
        // 2026-11-26 (task 912): 各パートのファイル長に対するテンソル範囲の検証。
        // split では「offset はそのパートのデータ部先頭から」なので、パートごとに
        // 自分の mmap 長で検査する (`tensor_abs_range` が `info.file` を見る)。
        // 単一ファイルと同じく既定 off の env ゲート (メタデータだけのパートを
        // 壊れたファイルと誤判定しないため)。
        if layout_validation_enabled() {
            f.validate_layout()?;
        }
        Ok(f)
    }

    fn from_parts(parts: Vec<GgufPart>, p: ParsedFields) -> Self {
        GgufFile {
            parts,
            version: p.version,
            alignment: p.alignment,
            data_start: p.data_start,
            metadata: p.metadata,
            tensors: p.tensors,
            tensor_order: p.tensor_order,
        }
    }

    /// パート数 (単一ファイルなら 1)
    pub fn part_count(&self) -> usize {
        self.parts.len()
    }

    /// P58-5: mmap のハンドル (共有カウンタを 1 つ増やすだけ・コピーなし)。
    /// 単一ファイル経路の互換のためパート 0 を返す。
    pub fn mmap_handle(&self) -> std::sync::Arc<Mmap> {
        std::sync::Arc::clone(&self.parts[0].mmap)
    }

    /// split GGUF の `file` 番目のパートの mmap ハンドル。
    pub fn mmap_handle_at(&self, file: usize) -> Option<std::sync::Arc<Mmap>> {
        self.parts.get(file).map(|p| std::sync::Arc::clone(&p.mmap))
    }

    /// P-MOE-C1: `file` 番目のパートのファイルパス。
    ///
    /// mmap を通さずに `pread` で行単位の読みだけを行いたい呼び出し
    /// ([`crate::ple::PleTable`]) 用。パスは `open` / `open_split` に渡したものが
    /// そのまま入っている。
    pub fn path_at(&self, file: usize) -> Option<&Path> {
        self.parts.get(file).map(|p| p.path.as_path())
    }

    /// P58-5: テンソルのデータが mmap 内で占める**絶対範囲** `(off, len)`。
    ///
    /// `tensor_bytes` と同じ検証 (存在・ファイル終端) を行い、外れたら `None`。
    /// split GGUF でパート 0 以外にあるテンソルは `None` を返す (呼び出し側は
    /// `tensor_mapping_parts` を使う)。既存の単一ファイル経路の意味は変えない。
    pub fn tensor_mapping(&self, name: &str) -> Option<(usize, usize)> {
        let (file, off, len) = self.tensor_mapping_parts(name)?;
        if file != 0 {
            return None;
        }
        Some((off, len))
    }

    /// P-MOE-A1: `(パート番号, そのパートの mmap 内オフセット, 長さ)`。
    pub fn tensor_mapping_parts(&self, name: &str) -> Option<(usize, usize, usize)> {
        let (file, start, end) = self.tensor_abs_range(name).ok()?;
        Some((file, start as usize, (end - start) as usize))
    }

    /// テンソルのデータが属するパートと、そのパートの mmap 内の絶対範囲
    /// `(ファイル番号, start, end)` を返す。
    ///
    /// 2026-11-26 (task 912): `data_start + offset` / `+ nbytes` は `u64` で
    /// 桁溢れしうる。溢れたまま比較すると終端検査を通り抜けてスライスで
    /// パニックするので、`checked_add` で溢れをエラーにし、`end` が
    /// 必ず `mmap.len()` 以下であることをここで保証する。
    fn tensor_abs_range(&self, name: &str) -> Result<(usize, u64, u64), GgufError> {
        let t = self
            .tensor(name)
            .ok_or_else(|| GgufError(format!("テンソル {name} が無い")))?;
        let part = self
            .parts
            .get(t.file)
            .ok_or_else(|| GgufError(format!("{name}: パート {} が範囲外", t.file)))?;
        let start = part
            .data_start
            .checked_add(t.offset)
            .ok_or_else(|| GgufError(format!("{name}: 開始位置の加算が桁溢れ")))?;
        let end = start
            .checked_add(t.nbytes)
            .ok_or_else(|| GgufError(format!("{name}: 終端の加算が桁溢れ")))?;
        if end > part.mmap.len() as u64 {
            return err(format!(
                "{name}: データがファイル終端を超過 ({end} > {})",
                part.mmap.len()
            ));
        }
        Ok((t.file, start, end))
    }

    /// 全テンソルのデータ範囲が各パートのファイル長に収まっているかを検証する。
    ///
    /// `DENNO_GGUF_VALIDATE_LAYOUT=1` のとき `open` / `open_split` が自動で呼ぶ
    /// (既定 off。理由は `open` のコメント参照)。壊れた・途中で切れたファイルを
    /// その場で `Err` にしたい呼び出し側は明示的に呼ぶ。
    pub fn validate_layout(&self) -> Result<(), GgufError> {
        // 2026-12-02 (task 3744): 各テンソルの範囲がファイル長に収まることに加え、
        // 同じパート内でテンソルの範囲が重ならないことも検査する。重なりは
        // 壊れたテンソル表 (offset の取り違え・切り詰め) の典型で、後段が
        // 別テンソルのデータを読む原因になる。
        let mut ranges: Vec<(usize, u64, u64, &str)> = Vec::with_capacity(self.tensor_order.len());
        for name in &self.tensor_order {
            let (file, start, end) = self.tensor_abs_range(name)?;
            ranges.push((file, start, end, name.as_str()));
        }
        ranges.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        for w in ranges.windows(2) {
            let (fa, _sa, ea, na) = w[0];
            let (fb, sb, _eb, nb) = w[1];
            if fa == fb && sb < ea {
                return err(format!(
                    "テンソルが重複: {na} [終端 {ea}) と {nb} [開始 {sb}) が重なる"
                ));
            }
        }
        Ok(())
    }

    /// P58-5: 読み終わったファイルページを手放す (`MADV_DONTNEED`)。
    ///
    /// mmap 経路 (`DENNO_MMAP_WEIGHTS=1`) では重みが mmap のスライスを参照し続ける
    /// ため写像がプロセスに残る。放っておくとロード中に触った全ページが RSS に
    /// 積み上がるので、ロード完了時に明示的に返す。ページは clean (読み取り専用)
    /// なので、次に触ったときにページキャッシュから再フォルトするだけで内容は
    /// 変わらない (数値・バイト列に影響しない)。
    ///
    /// memmap2 0.9.11 では `MADV_DONTNEED` は `Advice` ではなく
    /// `UncheckedAdvice` にあり、`unchecked_advise` (unsafe) でしか呼べない。
    pub fn release_resident_pages(&self) -> Result<(), GgufError> {
        // SAFETY: 各パートの mmap は `Mmap::map` が作る読み取り専用の共有ファイル写像で、
        // この写像に対して書き込みを行う経路はプロセス内に存在しない (Mmap は
        // `Deref<Target = [u8]>` のみで `&mut` を外に出さない)。`MADV_DONTNEED` は
        // clean なファイルページを捨てるだけで、以降の読み出しは同じファイル内容から
        // 再フォルトする。よって破棄後も参照先の内容は不変であり、
        // 「解放済みページへの書き込みで UB」という前提がここでは成立しない。
        for part in &self.parts {
            unsafe {
                part.mmap
                    .unchecked_advise(memmap2::UncheckedAdvice::DontNeed)
                    .map_err(|e| GgufError(format!("madvise(DONTNEED): {e}")))?;
            }
        }
        Ok(())
    }

    /// P1622: cold-start のページフォルト暖機 (`madvise`、既定 off)。
    ///
    /// `file` 番目のパートの mmap 全体に `DENNO_GGUF_MADV_HINT` の助言を出す
    /// (`willneed` = `MADV_WILLNEED` / `sequential` = `MADV_SEQUENTIAL`)。
    /// ゲートが off のときは syscall を出さず `Ok(())` を返す。
    ///
    /// 読み取り専用の共有写像への助言なので内容は変わらない。`WILLNEED` は
    /// 先読みを促すだけで、常駐を保証せず RSS 上限も変えない (溢れた分は
    /// カーネルが捨てる)。パート番号が範囲外ならゲートに関係なく `Err`。
    pub fn advise_read_hint(&self, file: usize) -> Result<(), GgufError> {
        let part = self
            .parts
            .get(file)
            .ok_or_else(|| GgufError(format!("advise_read_hint: パート {file} が範囲外")))?;
        let Some(advice) = madvise_hint_mode()? else {
            return Ok(());
        };
        part.mmap
            .advise(advice)
            .map_err(|e| GgufError(format!("madvise(パート {file}): {e}")))
    }

    /// P1622: テンソル 1 本のデータ範囲だけに `madvise` を出す (既定 off)。
    ///
    /// `tensor_bytes` と同じ範囲検査 ([`Self::tensor_abs_range`]) を通すので、
    /// 壊れた `offset` / `nbytes` や欠番のパートはゲートに関係なく `Err`。
    /// 長さ 0 のテンソルは何もしない (madvise は長さ 0 を `EINVAL` にする)。
    pub fn advise_tensor_read_hint(&self, name: &str) -> Result<(), GgufError> {
        let (file, start, end) = self.tensor_abs_range(name)?;
        let Some(advice) = madvise_hint_mode()? else {
            return Ok(());
        };
        if start == end {
            return Ok(());
        }
        let part = self
            .parts
            .get(file)
            .ok_or_else(|| GgufError(format!("{name}: パート {file} が範囲外")))?;
        part.mmap
            .advise_range(advice, start as usize, (end - start) as usize)
            .map_err(|e| GgufError(format!("madvise({name}): {e}")))
    }

    pub fn get(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    pub fn tensor(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensors.get(name)
    }

    /// テンソルの生バイト列を返す。split GGUF ではテンソルが属するパートから読む。
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], GgufError> {
        let (file, start, end) = self.tensor_abs_range(name)?;
        let part = self
            .parts
            .get(file)
            .ok_or_else(|| GgufError(format!("{name}: パート {file} が範囲外")))?;
        Ok(&part.mmap[start as usize..end as usize])
    }

    /// テンソル全体を f32 へデ量子化して返す (総要素数 = Π dims)。
    pub fn dequant_tensor(&self, name: &str) -> Result<Vec<f32>, GgufError> {
        let t = self
            .tensor(name)
            .ok_or_else(|| GgufError(format!("テンソル {name} が無い")))?;
        let bytes = self.tensor_bytes(name)?;
        // 2026-11-26 (task 912): 積の桁溢れを `as usize` で黙って切らない。
        let mut ne: u64 = 1;
        for d in t.dims.iter() {
            ne = ne
                .checked_mul(*d)
                .ok_or_else(|| GgufError(format!("{name}: 次元の積が u64 を超える")))?;
        }
        let n = usize::try_from(ne)
            .map_err(|_| GgufError(format!("{name}: 要素数 {ne} が usize を超える")))?;
        // 2026-12-03 (task 3874): 次元に 0 を含むヘッダは parse 時に 1 要素へ
        // 丸めて受理される (task 1979 の互換)。その dims のままデ量子化へ渡すと
        // `dequant_row` の「出力長とブロック列長の一致」検査でパニックする。
        // 要素数 0 は有効なモデルに現れないので、ここで Err に落とす。
        if n == 0 {
            return err(format!("{name}: 要素数が 0 (次元に 0 を含む)"));
        }
        let bs = t.ty.blck_size();
        if n % bs != 0 {
            return err(format!("{name}: 要素数 {n} がブロックサイズ {bs} の倍数でない"));
        }
        // task 5169: `dequant_row` は契約違反 (バイト長が要素数と不整合) を assert で
        // panic させる。`dequant_tensor` は `Result` を返す入口なので、パース由来の
        // `nbytes` が dims と食い違った場合 (手組みの `GgufTensorInfo` や将来の
        // パーサ変更) に panic せず Err へ落とす。正常なテンソルの出力は
        // `dequant_row` とビット一致する (checked 版は中で同じ本体を呼ぶ)。
        crate::kquant::dequant_row_checked(t.ty, bytes, n).map_err(GgufError)
    }

    /// P37: 行チャンク量子化の前処理。テンソルが `(k, n)` の 2-D として読め、
    /// 1 行がブロック境界に載っているときだけ
    /// `(生バイト列, 1 行のバイト数, 型)` を返す。
    ///
    /// どれか 1 つでも成り立たなければ `Ok(None)` を返し、呼び出し側は従来の
    /// `dequant_tensor` → 量子化へ落ちる (**fail-closed**)。
    fn chunked_rows(
        &self,
        name: &str,
        k: usize,
        n: usize,
    ) -> Result<Option<(&[u8], usize, GgmlType)>, GgufError> {
        let Some(t) = self.tensor(name) else {
            return Ok(None);
        };
        if t.dims.is_empty() || t.dims[0] as usize != k || n == 0 {
            return Ok(None);
        }
        let rows = t.dims[1..]
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d));
        // task 3272: 次元積が u64 を超える / usize に収まらないときは前提が
        // 崩れている = 従来経路へ (fail-closed)。`as usize` で黙って切らない。
        let Some(rows) = rows else {
            return Ok(None);
        };
        if usize::try_from(rows).ok() != Some(n) {
            return Ok(None);
        }
        let bs = t.ty.blck_size();
        if bs == 0 || k % bs != 0 {
            return Ok(None);
        }
        let Some(row_bytes) = (k / bs).checked_mul(t.ty.type_size()) else {
            return Ok(None);
        };
        let bytes = self.tensor_bytes(name)?;
        if n.checked_mul(row_bytes) != Some(bytes.len()) {
            return Ok(None);
        }
        Ok(Some((bytes, row_bytes, t.ty)))
    }

    /// P37: 2-D 線形重みを**行チャンクで**量子化する (テンソル全体の f32 を
    /// 作らない)。生成される量子化バイト列は従来経路
    /// (`dequant_tensor` → `Linear::new`) と同一。
    ///
    /// 形・型・バイト数のどれかが想定外なら `Ok(None)` (= 呼び出し側は従来経路)。
    /// ピーク一時領域は 1 チャンク分だけ (`ChunkedQuantStats::peak_bytes`)。
    pub fn linear_chunked(
        &self,
        name: &str,
        k: usize,
        n: usize,
        mode: crate::quant::QuantMode,
        chunk_rows: usize,
    ) -> Result<Option<(Linear, ChunkedQuantStats)>, GgufError> {
        let Some((bytes, row_bytes, ty)) = self.chunked_rows(name, k, n)? else {
            return Ok(None);
        };
        let res = crate::quant::gguf_rows_quantized_chunked(
            ty,
            mode,
            k,
            n,
            chunk_rows,
            |r0, rows, buf| {
                let off = r0 * row_bytes;
                let len = rows * row_bytes;
                buf.clear();
                buf.extend_from_slice(&bytes[off..off + len]);
                Ok(())
            },
        );
        match res {
            Ok(v) => Ok(Some(v)),
            Err(e) => {
                tracing::warn!("{name}: 行チャンク量子化を中止して従来経路へ ({e})");
                Ok(None)
            }
        }
    }

    /// P37: `token_embd.weight` 級の巨大 2-D 重みを、**常駐 f32 表** (embedding
    /// gather 用) と**量子化コピー** (tied lm_head 用) へ同じ行チャンクで埋める。
    ///
    /// 従来経路は (1) 全体を f32 へ展開 → (2) `embed.clone()` でもう 1 部 →
    /// (3) 量子化、で 2 部の f32 が同時に生きていた (27B Q4_0 で約 10.9 GB)。
    /// ここでは 1 チャンク分の f32 だけを経由する。
    pub fn embed_and_linear_chunked(
        &self,
        name: &str,
        k: usize,
        n: usize,
        mode: crate::quant::QuantMode,
        chunk_rows: usize,
    ) -> Result<Option<(Vec<f32>, Linear, ChunkedQuantStats)>, GgufError> {
        let Some((bytes, row_bytes, ty)) = self.chunked_rows(name, k, n)? else {
            return Ok(None);
        };
        let Some(total) = k.checked_mul(n) else {
            return Ok(None);
        };
        let mut table = vec![0f32; total];
        let res = crate::quant::gguf_rows_quantized_chunked_with_sink(
            ty,
            mode,
            k,
            n,
            chunk_rows,
            |r0, rows, buf| {
                let off = r0 * row_bytes;
                let len = rows * row_bytes;
                buf.clear();
                buf.extend_from_slice(&bytes[off..off + len]);
                Ok(())
            },
            |r0, w| {
                table[r0 * k..r0 * k + w.len()].copy_from_slice(w);
            },
        );
        match res {
            Ok((l, st)) => Ok(Some((table, l, st))),
            Err(e) => {
                tracing::warn!("{name}: 行チャンク量子化を中止して従来経路へ ({e})");
                Ok(None)
            }
        }
    }

    /// P42: `token_embd.weight` を **ファイル自身の生ブロックのまま**常駐させ、
    /// tied lm_head 用の量子化コピーを同じ行チャンクから作る。
    ///
    /// 従来の [`GgufFile::embed_and_linear_chunked`] は gather 用に `k*n` 個の
    /// f32 (27B Q4_0 で 5,085.6 MB) を常駐させる。ここではその代わりに
    /// `n*row_bytes` (同じ 27B で 715.2 MB) の生ブロックを確保するだけで、
    /// 行は呼び出し側が `kquant::dequant_row(_into)` で必要分だけ復元する
    /// (**再量子化はしない** — 復元値は f32 表の同じ行とビット一致。P38 が実
    /// 27B の全 248,320 行で `to_bits()` 差分 0 を実測)。
    ///
    /// `fill` は従来と同じチャンク読み出しなので、`blocks` は
    /// `tensor_bytes(name)` とバイト一致し、`Linear` は
    /// `embed_and_linear_chunked` が返すものとバイト一致する (同じ
    /// `gguf_rows_quantized_chunked_with_sink` を同じ順で通る)。
    ///
    /// 形・型・バイト数が想定外なら `Ok(None)` (呼び出し側は従来経路 = fail-closed)。
    pub fn embed_blocks_and_linear_chunked(
        &self,
        name: &str,
        k: usize,
        n: usize,
        mode: crate::quant::QuantMode,
        chunk_rows: usize,
    ) -> Result<Option<(EmbedBlocks, Linear, ChunkedQuantStats)>, GgufError> {
        let Some((bytes, row_bytes, ty)) = self.chunked_rows(name, k, n)? else {
            return Ok(None);
        };
        // P42 v1 は Q4_0 のみ (行境界 = ブロック境界が保証される型)。
        if ty != GgmlType::Q4_0 {
            return Ok(None);
        }
        let Some(total) = n.checked_mul(row_bytes) else {
            return Ok(None);
        };
        let mut blocks = vec![0u8; total];
        let res = crate::quant::gguf_rows_quantized_chunked_with_sink(
            ty,
            mode,
            k,
            n,
            chunk_rows,
            |r0, rows, buf| {
                let off = r0 * row_bytes;
                let len = rows * row_bytes;
                buf.clear();
                buf.extend_from_slice(&bytes[off..off + len]);
                // 同じチャンクを生ブロックの常駐先へも書く (ピークを増やさない)。
                blocks[off..off + len].copy_from_slice(&buf[..]);
                Ok(())
            },
            |_, _| {},
        );
        match res {
            Ok((l, st)) => Ok(Some((
                EmbedBlocks {
                    blocks: blocks.into(),
                    k,
                    n,
                    row_bytes,
                    ty,
                },
                l,
                st,
            ))),
            Err(e) => {
                tracing::warn!("{name}: 生ブロック常駐を中止して従来経路へ ({e})");
                Ok(None)
            }
        }
    }

    /// P58-5: [`GgufFile::embed_blocks_and_linear_chunked`] の **mmap 版**。
    ///
    /// `blocks` をヒープへ写さず、GGUF の mmap のスライス (`n * row_bytes` バイト)
    /// をそのまま持つ。tied lm_head 用の量子化コピーは従来と同じ行チャンクで
    /// 作る (こちらは再量子化なので mmap できない)。
    ///
    /// 数値は不変: 行復元に使うバイト列は従来経路が `bytes[off..off+len]` から
    /// コピーしていたものと同一範囲・同一内容で、`row_into` のデ量子化規則も
    /// 同じ。lm_head の量子化コピーも同じ `gguf_rows_quantized_chunked` を
    /// 同じ行順で通るので、バイト列は従来と一致する。
    ///
    /// 形・型・バイト数が想定外なら `Ok(None)` (呼び出し側は従来経路 = fail-closed)。
    pub fn embed_blocks_and_linear_chunked_mapped(
        &self,
        name: &str,
        k: usize,
        n: usize,
        mode: crate::quant::QuantMode,
        chunk_rows: usize,
    ) -> Result<Option<(EmbedBlocks, Linear, ChunkedQuantStats)>, GgufError> {
        let Some((bytes, row_bytes, ty)) = self.chunked_rows(name, k, n)? else {
            return Ok(None);
        };
        if ty != GgmlType::Q4_0 {
            return Ok(None);
        }
        let Some(total) = n.checked_mul(row_bytes) else {
            return Ok(None);
        };
        let Some((off, len)) = self.tensor_mapping(name) else {
            return Ok(None);
        };
        if len != total {
            return Ok(None);
        }
        let blocks = crate::quant::WeightBlocks::mapped(self.mmap_handle(), off, len);
        // lm_head 用の量子化コピー: ファイルは mmap 越しに読み、コピーを作らない。
        let res = crate::quant::gguf_rows_quantized_chunked(
            ty,
            mode,
            k,
            n,
            chunk_rows,
            |r0, rows, buf| {
                let o = r0 * row_bytes;
                let l = rows * row_bytes;
                buf.clear();
                buf.extend_from_slice(&bytes[o..o + l]);
                Ok(())
            },
        );
        match res {
            Ok((l, st)) => Ok(Some((
                EmbedBlocks { blocks, k, n, row_bytes, ty },
                l,
                st,
            ))),
            Err(e) => {
                tracing::warn!("{name}: mmap 生ブロック経路を中止して従来経路へ ({e})");
                Ok(None)
            }
        }
    }

    /// P42: [`GgufFile::embed_blocks_and_linear_chunked`] の前提判定 (ヘッダのみ)。
    ///
    /// `tied && chunked` は呼び出し側 (モデルローダ) の条件なのでここには無い。
    /// 1 つでも崩れたら `false` = 従来の f32 表経路。
    pub fn embed_blocks_eligible(&self, name: &str, k: usize, n: usize) -> bool {
        let Some(t) = self.tensor(name) else {
            return false;
        };
        embed_blocks_eligible(Some(t.ty), k, n, t.nbytes)
    }
}

/// P42: `token_embd` を生ブロック常駐 + 行デ量子化で扱えるかの **純関数**。
///
/// 前提 (どれか 1 つでも崩れたら従来の f32 表):
/// - ファイル型が Q4_0 (行境界 = ブロック境界)、
/// - `k` がブロックサイズ (32) の倍数、
/// - `nbytes == n * (k/32)*18` (= 行が隙間なく並ぶ)。
///
/// `vocab * e == elems` は `chunked_rows` が dims から検証済み。
pub fn embed_blocks_eligible(ty: Option<GgmlType>, k: usize, n: usize, nbytes: u64) -> bool {
    let bs = GgmlType::Q4_0.blck_size();
    if ty != Some(GgmlType::Q4_0) || k == 0 || n == 0 || bs == 0 || k % bs != 0 {
        return false;
    }
    // task 3272: `(k/bs)*18` は usize で、`n * row_bytes` は u64 で溢れうる。
    // 溢れは「前提が崩れた」= 従来の f32 表経路へ (fail-closed)。
    let Some(row_bytes) = (k / bs).checked_mul(GgmlType::Q4_0.type_size()) else {
        return false;
    };
    let Some(row_bytes) = u64::try_from(row_bytes).ok() else {
        return false;
    };
    (n as u64).checked_mul(row_bytes) == Some(nbytes)
}

/// P42: `token_embd.weight` の生ブロック常駐 (Option B) の戻り値。
///
/// `blocks` はファイルの `n*row_bytes` バイトそのもの (再量子化なし)。
/// 行 `r` は `blocks[r*row_bytes .. (r+1)*row_bytes]` を `ty` でデ量子化する。
#[derive(Debug, Clone)]
pub struct EmbedBlocks {
    /// ファイルの `n*row_bytes` バイトそのもの (再量子化なし)。
    /// P58-5: `DENNO_MMAP_WEIGHTS=1` ではヒープに写さず mmap のスライスを持つ。
    pub blocks: crate::quant::WeightBlocks,
    /// 1 行の要素数
    pub k: usize,
    /// 行数
    pub n: usize,
    /// 1 行のバイト数
    pub row_bytes: usize,
    pub ty: GgmlType,
}

/// P35: ヘッダ (メタデータ + テンソル情報) だけを保持する mmap 無しのビュー。
///
/// `GgufFile` は 16 GB 級のモデルを丸ごと mmap するが、ロード経路の検証
/// (P35 の passthrough 証明テスト) では「ヘッダだけ読んで、必要なテンソルの
/// バイト列を pread で必要分だけ読む」形にしたい。`GgufHeader::parse` は
/// ヘッダを含む先頭バッファ (`&[u8]`) から同じパーサで読み、データ部の
/// 絶対オフセット (`data_start + offset`) を呼び出し側へ渡す。
#[derive(Debug, Clone)]
pub struct GgufHeader {
    pub version: u32,
    pub alignment: u64,
    /// テンソルデータ部のファイル内開始位置
    pub data_start: u64,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
    pub tensor_order: Vec<String>,
}

impl GgufHeader {
    /// 先頭バッファからヘッダを解析する (データ部は含まなくてよい)。
    /// バッファがヘッダ末尾に届いていない場合は "EOF" 系のエラーを返すので、
    /// 呼び出し側はバッファを伸ばして再試行できる。
    pub fn parse(b: &[u8]) -> Result<Self, GgufError> {
        let p = parse_fields(b)?;
        Ok(GgufHeader {
            version: p.version,
            alignment: p.alignment,
            data_start: p.data_start,
            metadata: p.metadata,
            tensors: p.tensors,
            tensor_order: p.tensor_order,
        })
    }

    pub fn get(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    pub fn tensor(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensors.get(name)
    }

    /// テンソルデータのファイル内 [start, end) オフセット。
    pub fn tensor_range(&self, name: &str) -> Result<(u64, u64), GgufError> {
        let t = self
            .tensor(name)
            .ok_or_else(|| GgufError(format!("テンソル {name} が無い")))?;
        // 2026-11-26 (task 912): 桁溢れはエラー (wrap した範囲を返さない)。
        let start = self
            .data_start
            .checked_add(t.offset)
            .ok_or_else(|| GgufError(format!("{name}: 開始位置の加算が桁溢れ")))?;
        let end = start
            .checked_add(t.nbytes)
            .ok_or_else(|| GgufError(format!("{name}: 終端の加算が桁溢れ")))?;
        Ok((start, end))
    }
}

/// GGUF ヘッダの解析結果 (GgufFile / GgufHeader の共通部)。
struct ParsedFields {
    version: u32,
    alignment: u64,
    data_start: u64,
    metadata: HashMap<String, GgufValue>,
    tensors: HashMap<String, GgufTensorInfo>,
    tensor_order: Vec<String>,
}

/// ヘッダ部の解析本体 (mmap でも先頭バッファでも同じ関数を通す)。
fn parse_fields(b: &[u8]) -> Result<ParsedFields, GgufError> {
    let mut p = 0usize;

    let magic = rd_u32(b, &mut p)?;
    if magic != 0x46554747 {
        // task 2872: magic の生値 (先頭 4 バイト) は出さない。誤って鍵ファイル等を
        // 渡したときに、その先頭バイトがログに載るのを避ける。「GGUF でない」
        // ことだけを伝える。
        return err("bad magic (not GGUF)");
    }
    let version = rd_u32(b, &mut p)?;
    if version < 2 || version > 3 {
        return err(format!("GGUF v{version} は未対応 (v2/v3 のみ)"));
    }
    let tensor_count = rd_u64(b, &mut p)?;
    let kv_count = rd_u64(b, &mut p)?;

    // 2026-11-26 (task 912): 宣言された件数は `u64` なので、そのまま
    // `Vec::with_capacity` に渡すと容量計算でパニック/abort する。各エントリは
    // 最低でも 24 B (tensor) / 12 B (kv) を消費するので、バッファ長で上限を切る。
    // メッセージは "EOF" で始める (呼び出し側の「バッファを伸ばして再試行」を
    // 壊さないため)。
    if kv_count.saturating_mul(12) > b.len() as u64 {
        return err(format!(
            "EOF (kv_count={kv_count} がバッファ {} B に収まらない)",
            b.len()
        ));
    }
    if tensor_count.saturating_mul(24) > b.len() as u64 {
        return err(format!(
            "EOF (tensor_count={tensor_count} がバッファ {} B に収まらない)",
            b.len()
        ));
    }

    let mut metadata = HashMap::new();
    for _ in 0..kv_count {
        let key = rd_string(b, &mut p)?;
        let value = rd_value(b, &mut p)?;
        metadata.insert(key, value);
    }

    let mut tensor_order = Vec::with_capacity(tensor_count as usize);
    let mut tensors = HashMap::new();
    for _ in 0..tensor_count {
        let name = rd_string(b, &mut p)?;
        if tensors.contains_key(&name) {
            // 2026-11-26 (task 912): 単一ファイル内のテンソル名重複は破損
            // (split 経路のパート間重複検査と同じ規則)。
            return err(format!("テンソル名が重複: {name}"));
        }
        let n_dims = rd_u32(b, &mut p)? as usize;
        // 2026-11-29 (task 2827): 0 次元 (rank-0) テンソルは GGUF 仕様で不正
        // (llama.cpp も n_dims >= 1 を要求する)。従来は dims を読まずに
        // ne=1 として受理していたので、明示的に破損として落とす。
        if n_dims == 0 {
            return err(format!("{name}: n_dims=0 (最低 1 次元が必要)"));
        }
        if n_dims > 4 {
            return err(format!("{name}: n_dims={n_dims} > 4"));
        }
        let mut dims = [1u64; 4];
        for d in dims.iter_mut().take(n_dims) {
            *d = rd_u64(b, &mut p)?;
        }
        let ty_id = rd_u32(b, &mut p)?;
        let ty = GgmlType::from_id(ty_id)
            .ok_or_else(|| GgufError(format!("{name}: 未対応の型 id={ty_id}")))?;
        let offset = rd_u64(b, &mut p)?;

        // 2026-11-26 (task 912): 次元の積と nbytes はどちらも桁溢れしうる
        // (release では黙って wrap して nbytes が小さくなり、後段の範囲検査を
        // すり抜ける)。溢れは破損としてエラーにする。
        let mut ne: u64 = 1;
        for d in dims.iter().take(n_dims) {
            ne = ne
                .checked_mul(*d)
                .ok_or_else(|| GgufError(format!("{name}: 次元の積が u64 を超える")))?;
        }
        let ne = ne.max(1);
        let blck = ty.blck_size() as u64;
        let tsz = ty.type_size() as u64;
        let nbytes = (ne / blck)
            .checked_mul(tsz)
            .and_then(|v| v.checked_add(if ne % blck != 0 { tsz } else { 0 }))
            .ok_or_else(|| GgufError(format!("{name}: バイト数が u64 を超える")))?;
        tensor_order.push(name.clone());
        tensors.insert(
            name.clone(),
            GgufTensorInfo { name, file: 0, dims, ty, offset, nbytes },
        );
    }

    let alignment = metadata
        .get("general.alignment")
        .and_then(|v| v.as_u64())
        .unwrap_or(32);
    if alignment == 0 || !alignment.is_power_of_two() {
        return err(format!("general.alignment={alignment} (2の冪が必要)"));
    }
    // 2026-11-26 (task 912): 上限を設ける。巨大な alignment は data_start を
    // ファイル終端の彼方へ飛ばし、以降の範囲検査を無意味にする。
    if alignment > (1 << 24) {
        return err(format!("general.alignment={alignment} が大きすぎる (上限 16777216)"));
    }
    // データ部は alignment に整列 (u64 で計算。上限 2^24 なので溢れない)
    let data_start = ((p as u64) + alignment - 1) & !(alignment - 1);
    // 2026-11-16: unsloth 11-13 版の分割 GGUF は先頭がメタデータだけ (tensor 0 個) で、
    // 末尾の alignment 詰めが無い。tensor が無ければデータ部は読まないので許す。
    if data_start > b.len() as u64 && !tensors.is_empty() {
        return err("データ部がファイル終端を超えている");
    }

    Ok(ParsedFields {
        version,
        alignment,
        data_start,
        metadata,
        tensors,
        tensor_order,
    })
}

#[inline]
fn rd_u32(b: &[u8], p: &mut usize) -> Result<u32, GgufError> {
    if *p + 4 > b.len() {
        return err("EOF (u32)");
    }
    let v = u32::from_le_bytes([b[*p], b[*p + 1], b[*p + 2], b[*p + 3]]);
    *p += 4;
    Ok(v)
}

#[inline]
fn rd_u64(b: &[u8], p: &mut usize) -> Result<u64, GgufError> {
    if *p + 8 > b.len() {
        return err("EOF (u64)");
    }
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[*p..*p + 8]);
    *p += 8;
    Ok(u64::from_le_bytes(a))
}

/// 文字列 (`u64` 長 + UTF-8 バイト列) を読む。
///
/// 2026-11-26 (task 912): 長さが `u64` 由来なので `*p + len` が `usize` で
/// 桁溢れしうる。溢れたまま比較すると範囲チェックを通り抜けてスライスで
/// パニックするため、`checked_add` で溢れを EOF エラーに落とす。
/// エラー文字列は先頭が "EOF" であること — 呼び出し側 (`GgufHeader::parse` の
/// 再試行ループ) はそれを「バッファ不足」の合図に使う。
fn rd_string(b: &[u8], p: &mut usize) -> Result<String, GgufError> {
    let len_u64 = rd_u64(b, p)?;
    let len = usize::try_from(len_u64).map_err(|_| GgufError("EOF (string) 長すぎる".into()))?;
    let end = (*p)
        .checked_add(len)
        .ok_or_else(|| GgufError("EOF (string) 長さの加算が桁溢れ".into()))?;
    if end > b.len() {
        return err("EOF (string)");
    }
    let s = String::from_utf8_lossy(&b[*p..end]).into_owned();
    *p = end;
    Ok(s)
}

fn rd_value(b: &[u8], p: &mut usize) -> Result<GgufValue, GgufError> {
    let ty = rd_u32(b, p)?;
    Ok(match ty {
        GT_U8 => GgufValue::U8(rd_u8(b, p)?),
        GT_I8 => GgufValue::I8(rd_u8(b, p)? as i8),
        GT_U16 => GgufValue::U16(rd_u16(b, p)?),
        GT_I16 => GgufValue::I16(rd_u16(b, p)? as i16),
        GT_U32 => GgufValue::U32(rd_u32(b, p)?),
        GT_I32 => GgufValue::I32(rd_u32(b, p)? as i32),
        GT_F32 => GgufValue::F32(f32::from_bits(rd_u32(b, p)?)),
        GT_BOOL => GgufValue::Bool(rd_u8(b, p)? != 0),
        GT_STRING => GgufValue::Str(rd_string(b, p)?),
        GT_ARRAY => {
            let elem_ty = rd_u32(b, p)?;
            // 2026-11-28 (task 2437): 要素型の検査は要素数に関係なく先に行う。
            // 以前は要素数 0 だとループが 1 度も走らず、`array<array>` や未知の
            // 要素型が黙って通っていた (同じヘッダでも count>=1 なら拒否される)。
            if !is_scalar_value_ty(elem_ty) {
                return err(format!("未知の配列要素型 {elem_ty}"));
            }
            // 2026-11-28 (task 2617): 要素数は u64。`as usize` は 32-bit ターゲットで
            // 黙って切り捨てるので、収まらない値は EOF として落とす (x86_64 では
            // 常に成功し挙動は変わらない。task 912 の「as usize で黙って切らない」方針)。
            let count = usize::try_from(rd_u64(b, p)?)
                .map_err(|_| GgufError("EOF (array) 要素数が usize に収まらない".into()))?;
            // 2026-12-04 (task 4249): 要素は最低 1 B を消費する (u8/i8/bool が最小)。
            // 宣言数が残りバイト数を超えるなら 1 個も読めないので、確保する前に
            // EOF で落とす (小さな入力から数十 MB の Vec を確保しない)。
            // メッセージは要素型の EOF と同じ形にして、既存の契約
            // (`EOF (<型>)` で始まる) を保つ。
            let remaining = b.len() - *p;
            if count > remaining {
                return err(format!(
                    "EOF ({}) 宣言数 {count} が残り {remaining} B を超える",
                    scalar_ty_name(elem_ty)
                ));
            }
            // ここまでで `count <= 残りバイト数` が保証されているので、
            // 確保量は入力長に比例する (宣言数だけを根拠にした確保はしない)。
            let mut v = Vec::with_capacity(count);
            for _ in 0..count {
                v.push(rd_value_of(b, p, elem_ty)?);
            }
            GgufValue::Arr(v)
        }
        GT_U64 => GgufValue::U64(rd_u64(b, p)?),
        GT_I64 => GgufValue::I64(rd_u64(b, p)? as i64),
        GT_F64 => GgufValue::F64(f64::from_bits(rd_u64(b, p)?)),
        other => return err(format!("未知のメタデータ型 {other}")),
    })
}

/// 配列要素として使える型か (GT_ARRAY は GGUF 仕様でもネスト不可)。
///
/// 2026-11-28 (task 2437): `rd_value_of` は要素を読むときに型を検査するが、
/// 要素数 0 では 1 度も呼ばれない。宣言された要素型そのものを先に検査する。
fn is_scalar_value_ty(ty: u32) -> bool {
    matches!(
        ty,
        GT_U8
            | GT_I8
            | GT_U16
            | GT_I16
            | GT_U32
            | GT_I32
            | GT_F32
            | GT_BOOL
            | GT_STRING
            | GT_U64
            | GT_I64
            | GT_F64
    )
}

/// スカラー値型のエラー表記 (EOF メッセージ用)。`is_scalar_value_ty` の真の型だけ。
fn scalar_ty_name(ty: u32) -> &'static str {
    match ty {
        GT_U8 => "u8",
        GT_I8 => "i8",
        GT_U16 => "u16",
        GT_I16 => "i16",
        GT_U32 => "u32",
        GT_I32 => "i32",
        GT_F32 => "f32",
        GT_BOOL => "bool",
        GT_STRING => "string",
        GT_U64 => "u64",
        GT_I64 => "i64",
        GT_F64 => "f64",
        _ => "value",
    }
}

/// 配列要素用 (型を外から与える)
fn rd_value_of(b: &[u8], p: &mut usize, ty: u32) -> Result<GgufValue, GgufError> {
    Ok(match ty {
        GT_U8 => GgufValue::U8(rd_u8(b, p)?),
        GT_I8 => GgufValue::I8(rd_u8(b, p)? as i8),
        GT_U16 => GgufValue::U16(rd_u16(b, p)?),
        GT_I16 => GgufValue::I16(rd_u16(b, p)? as i16),
        GT_U32 => GgufValue::U32(rd_u32(b, p)?),
        GT_I32 => GgufValue::I32(rd_u32(b, p)? as i32),
        GT_F32 => GgufValue::F32(f32::from_bits(rd_u32(b, p)?)),
        GT_BOOL => GgufValue::Bool(rd_u8(b, p)? != 0),
        GT_STRING => GgufValue::Str(rd_string(b, p)?),
        GT_U64 => GgufValue::U64(rd_u64(b, p)?),
        GT_I64 => GgufValue::I64(rd_u64(b, p)? as i64),
        GT_F64 => GgufValue::F64(f64::from_bits(rd_u64(b, p)?)),
        other => return err(format!("未知の配列要素型 {other}")),
    })
}

#[inline]
fn rd_u8(b: &[u8], p: &mut usize) -> Result<u8, GgufError> {
    if *p >= b.len() {
        return err("EOF (u8)");
    }
    let v = b[*p];
    *p += 1;
    Ok(v)
}

#[inline]
fn rd_u16(b: &[u8], p: &mut usize) -> Result<u16, GgufError> {
    if *p + 2 > b.len() {
        return err("EOF (u16)");
    }
    let v = u16::from_le_bytes([b[*p], b[*p + 1]]);
    *p += 2;
    Ok(v)
}

// ===== P-MOE-A1: MoE (mixture of experts) レイアウト =====
//
// llama.cpp の MoE テンソル名・形状 (llama-model.cpp の create_tensor 呼び出し)
// に合わせて、GGUF からエキスパート段のテンソルを引く。**読解のみ**で、
// 推論経路 (エンジン / CUDA / サーバ) にはまだ繋がない。
//
// 形状の表記は GGUF の ne 順そのもの (ne[0] が最内 = 行方向)。
// llama.cpp も `ffn_gate_exps` を `{n_embd, n_ffn, n_expert}` で作るので、
// 下表と ne 順は一致する (反転しない)。

/// MoE テンソルへの参照。
///
/// 既存の [`GgufTensorInfo`] (名前・dims・量子型・オフセット・バイト数) を
/// そのまま保持し、split GGUF のパート番号を添える。単一ファイルなら
/// `file == 0` で `info.file` と一致する。
#[derive(Debug, Clone)]
pub struct TensorRef {
    /// split GGUF 内のファイル番号 (単一ファイルなら 0)
    pub file: usize,
    pub info: GgufTensorInfo,
}

impl TensorRef {
    fn new(t: &GgufTensorInfo) -> Self {
        TensorRef { file: t.file, info: t.clone() }
    }

    pub fn name(&self) -> &str {
        &self.info.name
    }

    pub fn ty(&self) -> GgmlType {
        self.info.ty
    }

    /// データ部先頭からのオフセット (パート内)
    pub fn offset(&self) -> u64 {
        self.info.offset
    }

    pub fn nbytes(&self) -> u64 {
        self.info.nbytes
    }

    /// GGUF の ne (ne[0] が最内)。未使用次元の 1 は落とす。
    pub fn ne(&self) -> Vec<u64> {
        let mut v = self.info.dims.to_vec();
        while v.len() > 1 && v.last() == Some(&1) {
            v.pop();
        }
        v
    }

    /// 要素数 (Π dims)。桁溢れは `u64::MAX` に飽和させる。
    ///
    /// パース済みのテンソルは `parse_fields` が次元積の桁溢れを拒否しているので
    /// 飽和しない。`GgufTensorInfo` を手で組む経路 (公開フィールド) でも
    /// release の wrap / debug の panic を起こさないようにするための防御。
    /// 溢れを明示的に扱いたいときは [`Self::n_elements_checked`] を使う。
    pub fn n_elements(&self) -> u64 {
        self.n_elements_checked().unwrap_or(u64::MAX)
    }

    /// 要素数 (Π dims)。次元積が `u64` を超えるなら `None` (task 3272)。
    pub fn n_elements_checked(&self) -> Option<u64> {
        self.info
            .dims
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
    }
}

/// 1 層分の MoE テンソル。`*_exps` はエキスパート重み、`gate_inp` はルータ。
#[derive(Debug, Clone)]
pub struct MoeExpertTensors {
    /// `blk.N.ffn_gate_exps.weight` — ne = [n_embd, n_ffn, n_expert]
    pub gate_exps: TensorRef,
    /// `blk.N.ffn_up_exps.weight` — ne = [n_embd, n_ffn, n_expert]
    pub up_exps: TensorRef,
    /// `blk.N.ffn_down_exps.weight` — ne = [n_ffn, n_embd, n_expert]
    pub down_exps: TensorRef,
    /// `blk.N.ffn_gate_inp.weight` — ne = [n_embd, n_expert] (ルータ)
    pub gate_inp: TensorRef,
    /// `blk.N.ffn_gate_inp.bias` — ne = [n_expert] (任意)
    pub gate_inp_bias: Option<TensorRef>,
    /// `blk.N.ffn_gate_shexp.weight` — ne = [n_embd, n_shared_ffn] (任意)
    pub shexp_gate: Option<TensorRef>,
    /// `blk.N.ffn_up_shexp.weight` — ne = [n_embd, n_shared_ffn] (任意)
    pub shexp_up: Option<TensorRef>,
    /// `blk.N.ffn_down_shexp.weight` — ne = [n_shared_ffn, n_embd] (任意)
    pub shexp_down: Option<TensorRef>,
}

/// MoE モデルのメタデータ + 層ごとのテンソル。
#[derive(Debug, Clone)]
pub struct MoeLayout {
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ffn: usize,
    pub n_shared: usize,
    pub n_shared_ffn: usize,
    /// index = 層番号。エキスパートテンソルを持たない層 (dense 層) は None。
    pub per_layer: Vec<Option<MoeExpertTensors>>,
}

impl GgufFile {
    /// テンソル名から [`TensorRef`] を引く。
    pub fn tensor_ref(&self, name: &str) -> Option<TensorRef> {
        self.tensor(name).map(TensorRef::new)
    }

    /// 層数を返す。`<arch>.block_count` が無ければテンソル名 `blk.N.*` の
    /// 最大 N + 1 から推定する (最小構成のテスト GGUF 用の保険)。
    fn infer_layer_count(&self) -> usize {
        let mut max = None;
        for name in self.tensors.keys() {
            let Some(rest) = name.strip_prefix("blk.") else { continue };
            let Some((num, _)) = rest.split_once('.') else { continue };
            if let Ok(n) = num.parse::<usize>() {
                max = Some(max.map_or(n, |m: usize| m.max(n)));
            }
        }
        max.map_or(0, |m| m + 1)
    }

    /// P-MOE-A1: MoE メタデータと層ごとのエキスパートテンソルを返す。
    ///
    /// 接頭辞は `general.architecture` の値 (`qwen35` など) を使う。仕様は
    /// `<arch>.expert_count` など。`expert_count` / `expert_used_count` /
    /// `expert_feed_forward_length` のいずれかが無ければ **dense とみなして
    /// `None`** を返す (既存 dense 経路の判定を変えない)。
    ///
    /// 層ごとのテンソルが 4 本 (`ffn_{gate,up,down}_exps.weight` +
    /// `ffn_gate_inp.weight`) 揃わない層は `per_layer[i] == None`。
    /// 形状の妥当性検査 (n_embd / n_ffn / n_expert との一致) はここでは行わない
    /// — 読解のみのタスクなので、値はそのまま返す。
    pub fn moe_layout(&self) -> Option<MoeLayout> {
        let arch = self
            .metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("qwen35");
        let kv = |key: &str| {
            self.metadata
                .get(&format!("{arch}.{key}"))
                .and_then(|v| v.as_u64_nonneg())
                .map(|v| v as usize)
        };

        let n_expert = kv("expert_count").filter(|&n| n > 0)?;
        let n_expert_used = kv("expert_used_count")?;
        let n_ffn = kv("expert_feed_forward_length")?;
        let n_shared = kv("expert_shared_count").unwrap_or(0);
        let n_shared_ffn = kv("expert_shared_feed_forward_length").unwrap_or(0);
        // 2026-12-02 (task 3744): `block_count` は u64 由来で u64::MAX 級の値を
        // 書ける。そのまま `Vec::with_capacity` と `0..n_layer` に渡すと確保で
        // パニックし、ループも事実上終わらない。実在するモデルの層数より十分
        // 大きい上限を設け、超える値は破損とみなして `None` (この API の
        // エラー表現) を返す。通常の値では従来どおり宣言値をそのまま使う。
        const MAX_MOE_LAYERS: usize = 4096;
        let n_layer = match kv("block_count") {
            Some(n) if n > MAX_MOE_LAYERS => return None,
            Some(n) => n,
            None => self.infer_layer_count(),
        };

        let mut per_layer = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let p = format!("blk.{i}.");
            let get = |suffix: &str| self.tensor_ref(&format!("{p}{suffix}"));
            let (Some(gate_exps), Some(up_exps), Some(down_exps), Some(gate_inp)) = (
                get("ffn_gate_exps.weight"),
                get("ffn_up_exps.weight"),
                get("ffn_down_exps.weight"),
                get("ffn_gate_inp.weight"),
            ) else {
                per_layer.push(None);
                continue;
            };
            per_layer.push(Some(MoeExpertTensors {
                gate_exps,
                up_exps,
                down_exps,
                gate_inp,
                gate_inp_bias: get("ffn_gate_inp.bias"),
                shexp_gate: get("ffn_gate_shexp.weight"),
                shexp_up: get("ffn_up_shexp.weight"),
                shexp_down: get("ffn_down_shexp.weight"),
            }));
        }

        Some(MoeLayout { n_expert, n_expert_used, n_ffn, n_shared, n_shared_ffn, per_layer })
    }
}

#[cfg(test)]
mod tests {
    //! P35: GGUF の Q4_0 生ブロックを再量子化せずに積んでよいかの実データ証明。
    //!
    //! ホストのメモリ規律: 16 GB のモデルを mmap しない・全体を読まない・
    //! 2 部コピーを持たない。ヘッダだけ先頭バッファから解析し (`GgufHeader`)、
    //! テンソルのバイト列は pread (`seek` + `read_exact`) で 1 チャンク
    //! (行境界に整列した ~4 MB) ずつ読んで、f32 展開 → 再量子化 → 生バイト比較を
    //! その場で捨てる。ピークは 1 チャンク分 (数十 MB)。

    use super::*;
    use crate::kquant::{dequant_row, GgmlType};
    use crate::quant::{
        gguf_rows_quantized_chunked, ChunkedQuantStats, Linear, Quant8Linear, QuantMode, Q4Linear,
        Q4_BLOCK_BYTES, Q4_BLOCK_ELEMS,
    };
    use std::collections::BTreeMap;
    use std::io::{Read, Seek, SeekFrom};

    /// サンプルするテンソル数の上限 (既定スイートを重くしない・時間を有界にする)
    const MAX_TENSORS: usize = 100;
    /// 1 回に読むバイト数の目安 (行境界に切り上げ)
    const CHUNK_BYTES: usize = 4 << 20;
    /// ヘッダ読みの上限 (27B のヘッダは数 MB。ここを超えるのは異常)
    const HEADER_CAP: usize = 512 << 20;

    fn mem_available_gib() -> Option<f64> {
        let s = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                let kb: f64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kb / (1024.0 * 1024.0));
            }
        }
        None
    }

    /// ヘッダだけを先頭バッファから解析する (mmap しない)。足りなければ伸ばす。
    fn read_header(file: &mut std::fs::File, file_len: u64) -> GgufHeader {
        let mut want = 1usize << 20;
        loop {
            let n = want.min(file_len as usize);
            let mut buf = vec![0u8; n];
            file.seek(SeekFrom::Start(0)).expect("seek");
            file.read_exact(&mut buf).expect("read header");
            match GgufHeader::parse(&buf) {
                Ok(h) => return h,
                Err(e) => {
                    let short = e.0.contains("EOF") || e.0.contains("データ部がファイル終端");
                    if !short || n >= HEADER_CAP {
                        panic!("GGUF ヘッダ解析失敗 ({n} B 読み): {e}");
                    }
                    want *= 2;
                }
            }
        }
    }

    /// このプロセスのピーク RSS (VmHWM) を bytes で返す。
    fn peak_rss_bytes() -> Option<u64> {
        let s = std::fs::read_to_string("/proc/self/status").ok()?;
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kb * 1024);
            }
        }
        None
    }

    /// VmHWM を現在の RSS まで戻す (Linux: /proc/self/clear_refs へ "5")。
    /// これで「直前の区間だけのピーク」を測れる。
    fn reset_peak_rss() {
        let _ = std::fs::write("/proc/self/clear_refs", "5");
    }

    /// 現在の RSS (VmRSS) を bytes で返す (区間の基準値)。
    fn rss_now_bytes() -> Option<u64> {
        let s = std::fs::read_to_string("/proc/self/status").ok()?;
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kb * 1024);
            }
        }
        None
    }

    /// 実測 RSS の増分 (MB)。基準が取れないときは NaN。
    fn delta_mb(peak: Option<u64>, base: Option<u64>) -> f64 {
        match (peak, base) {
            (Some(p), Some(b)) => p.saturating_sub(b) as f64 / 1e6,
            _ => f64::NAN,
        }
    }

    #[derive(Default)]
    struct Stat {
        /// 型に属するテンソル総数 (ファイル全体)
        total: usize,
        total_bytes: u64,
        /// サンプルした本数
        sampled: usize,
        /// passthrough 対象 (型 Q4_0・2D・k が 32 の倍数・バイト数一致)
        eligible: usize,
        /// 生ブロック == 再量子化バイト列 だった本数
        identical: usize,
        compared_bytes: u64,
        /// 最初の不一致 (テンソル名, テンソル内バイト位置, ファイル内絶対位置,
        /// ファイル側のブロックスケール, 再量子化側のブロックスケール,
        /// そのブロック内で一致したバイト数 / 18)
        first_diff: Option<FirstDiff>,
    }

    #[derive(Debug, Clone)]
    struct FirstDiff {
        name: String,
        byte_in_tensor: u64,
        file_offset: u64,
        stored_scale: f32,
        requant_scale: f32,
        /// スケール (先頭 2B) を除く 16B のニブルが一致したか
        nibbles_equal: bool,
    }

    /// P35: 実 GGUF の Q4_0 生ブロックが、engine の再量子化経路
    /// (GGUF → fp32 → Q4_0) と **ビット一致**するかを型ごとに判定する。
    ///
    /// 実行:
    ///   GGUF_PATH=/work/models/Qwen3.8-27B-Q4_0.gguf \
    ///   cargo test --release -p denno-engine --features cuda --lib -- --ignored \
    ///     --nocapture q4_verbatim_matches_requant_real_gguf
    #[test]
    #[ignore]
    fn q4_verbatim_matches_requant_real_gguf() {
        let path = match std::env::var("GGUF_PATH") {
            Ok(p) => std::path::PathBuf::from(p),
            Err(_) => {
                let d = std::path::PathBuf::from("/work/models/Qwen3.8-27B-Q4_0.gguf");
                if !d.exists() {
                    eprintln!("skip: GGUF_PATH 未設定かつ /work/models に既定モデルが無い");
                    return;
                }
                d
            }
        };

        // メモリ規律: 8 GiB 未満なら走らせない (ホストが OOM 寸前のことがある)
        match mem_available_gib() {
            Some(g) if g < 8.0 => {
                panic!("MemAvailable {g:.1} GiB < 8 GiB — 走らせない (`free -g` を確認してから再実行)")
            }
            Some(g) => println!("[p35] MemAvailable {g:.1} GiB"),
            None => println!("[p35] MemAvailable 不明 (/proc/meminfo 無し) — 続行"),
        }

        let mut file = std::fs::File::open(&path).expect("GGUF を開けない");
        let file_len = file.metadata().expect("metadata").len();
        println!("[p35] file {} ({:.2} GiB)", path.display(), file_len as f64 / (1u64 << 30) as f64);

        // ヘッダだけを先頭バッファから解析する (mmap しない)。足りなければ伸ばす。
        let hdr = read_header(&mut file, file_len);
        println!(
            "[p35] version {} / alignment {} / data_start {} / {} tensors",
            hdr.version,
            hdr.alignment,
            hdr.data_start,
            hdr.tensor_order.len()
        );

        // 型ごとの全テンソル (ファイル順) と総バイト数
        let mut by_ty: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut stats: BTreeMap<String, Stat> = BTreeMap::new();
        for name in &hdr.tensor_order {
            let t = hdr.tensor(name).expect("tensor_order の名前は必ず引ける");
            let key = format!("{:?}", t.ty);
            by_ty.entry(key.clone()).or_default().push(name.clone());
            let st = stats.entry(key).or_default();
            st.total += 1;
            st.total_bytes += t.nbytes;
        }

        // 型ごとに均等間隔でサンプルする (合計 ~MAX_TENSORS 本)
        let per_ty = (MAX_TENSORS / by_ty.len().max(1)).max(1);
        let mut sampled: Vec<String> = Vec::new();
        for names in by_ty.values() {
            if names.len() <= per_ty {
                sampled.extend(names.iter().cloned());
            } else {
                for i in 0..per_ty {
                    let idx = i * (names.len() - 1) / (per_ty.max(2) - 1);
                    sampled.push(names[idx].clone());
                }
            }
        }
        println!("[p35] sampling {} tensors ({} per type cap)", sampled.len(), per_ty);

        let t0 = std::time::Instant::now();
        for name in &sampled {
            let t = hdr.tensor(name).expect("sampled name").clone();
            let key = format!("{:?}", t.ty);
            let k = t.dims[0] as usize;
            let n: usize = t.dims[1..].iter().product::<u64>() as usize;
            let row_bytes = if k > 0 && k % Q4_BLOCK_ELEMS == 0 {
                Q4Linear::row_bytes(k)
            } else {
                0
            };
            let eligible = t.ty == GgmlType::Q4_0
                && row_bytes > 0
                && t.dims[2..].iter().all(|&d| d == 1)
                && n > 0
                && t.nbytes as usize == n * row_bytes;

            let st = stats.get_mut(&key).expect("型は登録済み");
            st.sampled += 1;
            if !eligible {
                println!("[p35]   {name:<40} {key:<6} k={k:<6} n={n:<6} n/a (layout != Q4_0)");
                continue;
            }
            st.eligible += 1;

            let (start, end) = hdr.tensor_range(name).expect("range");
            assert_eq!(end - start, t.nbytes, "{name}: range と nbytes の不一致");
            let rows_per_chunk = (CHUNK_BYTES / row_bytes).max(1);
            let mut row = 0usize;
            let mut identical = true;
            while row < n {
                let rows = (n - row).min(rows_per_chunk);
                let off = start + (row * row_bytes) as u64;
                file.seek(SeekFrom::Start(off)).expect("seek");
                let mut buf = vec![0u8; rows * row_bytes];
                file.read_exact(&mut buf).expect("read tensor chunk");
                // 現行の再量子化経路と同一の関数 (dequant_row → Q4Linear::quantize)
                let w = dequant_row(GgmlType::Q4_0, &buf, rows * k);
                let q = Q4Linear::quantize(&w, k, rows);
                st.compared_bytes += buf.len() as u64;
                if q.blocks != buf {
                    let i = q
                        .blocks
                        .iter()
                        .zip(buf.iter())
                        .position(|(a, b)| a != b)
                        .expect("!= なら必ず差がある");
                    let b0 = (i / Q4_BLOCK_BYTES) * Q4_BLOCK_BYTES;
                    let stored_scale = half::f16::from_le_bytes([buf[b0], buf[b0 + 1]]).to_f32();
                    let requant_scale =
                        half::f16::from_le_bytes([q.blocks[b0], q.blocks[b0 + 1]]).to_f32();
                    let nibbles_equal = buf[b0 + 2..b0 + Q4_BLOCK_BYTES]
                        == q.blocks[b0 + 2..b0 + Q4_BLOCK_BYTES];
                    st.first_diff = Some(FirstDiff {
                        name: name.clone(),
                        byte_in_tensor: i as u64,
                        file_offset: off + i as u64,
                        stored_scale,
                        requant_scale,
                        nibbles_equal,
                    });
                    identical = false;
                    break;
                }
                row += rows;
            }
            if identical {
                st.identical += 1;
                println!("[p35]   {name:<40} {key:<6} k={k:<6} n={n:<6} BIT-IDENTICAL");
            } else {
                let d = st.first_diff.as_ref().expect("DIFF なら first_diff がある");
                println!(
                    "[p35]   {name:<40} {key:<6} k={k:<6} n={n:<6} DIFF @byte {} (file {}) \
                     scale {:.6e} -> {:.6e} nibbles {}",
                    d.byte_in_tensor,
                    d.file_offset,
                    d.stored_scale,
                    d.requant_scale,
                    if d.nibbles_equal { "equal" } else { "differ" }
                );
            }
        }
        let secs = t0.elapsed().as_secs_f64();

        println!("\n=== P35 per-type verdict (verbatim GGUF blocks vs re-quantised) ===");
        println!(
            "{:<8} {:>7} {:>7} {:>7} {:>8} {:>9} {:>10}  verdict",
            "type", "total", "GiB", "sampled", "eligible", "identical", "GiB(comp)"
        );
        let mut any_eligible = false;
        let mut all_identical = true;
        for (ty, st) in &stats {
            if st.eligible > 0 {
                any_eligible = true;
            }
            let verdict = if st.eligible == 0 {
                "n/a: not Q4_0 layout (stays on the fp32 path)"
            } else if st.identical == st.eligible {
                "BIT-IDENTICAL"
            } else {
                all_identical = false;
                "NOT identical (keep fp32 path)"
            };
            println!(
                "{:<8} {:>7} {:>7.2} {:>7} {:>8} {:>9} {:>10.2}  {verdict}",
                ty,
                st.total,
                st.total_bytes as f64 / (1u64 << 30) as f64,
                st.sampled,
                st.eligible,
                st.identical,
                st.compared_bytes as f64 / (1u64 << 30) as f64
            );
            if let Some(d) = &st.first_diff {
                println!(
                    "    first diff: {} byte {} within tensor (file offset {}); \
                     block scale {:.6e} (file) vs {:.6e} (re-quant), nibbles {}",
                    d.name,
                    d.byte_in_tensor,
                    d.file_offset,
                    d.stored_scale,
                    d.requant_scale,
                    if d.nibbles_equal { "equal" } else { "differ" }
                );
            }
        }
        println!("\n[p35] {:.1} s, {} tensors compared", secs, sampled.len());

        assert!(
            any_eligible,
            "Q4_0 テンソルが 1 本も比較されていない (対象ファイル/型を確認)"
        );
        // 安全不変条件: passthrough を許可している型は、このサンプルで
        // ビット一致していなければならない。逆に「一致しない型」は許可リストに
        // 入れてはいけない (P35 の実測では Q4_0 が一致せず、許可リストは空)。
        for (ty, st) in &stats {
            let allow = match ty.as_str() {
                "Q4_0" => crate::quant::gguf_passthrough_allows(GgmlType::Q4_0),
                _ => false,
            };
            if allow {
                assert!(
                    st.identical == st.eligible && st.eligible > 0,
                    "{ty} は passthrough 許可リストにあるがビット一致しない \
                     → 許可リストから外すこと (fp32 経路を維持)"
                );
            }
        }
        let _ = all_identical; // 判定は上の表とレポートに出す (テストの合否ではない)
    }

    // -----------------------------------------------------------------------
    // P37: 行チャンク量子化のバイト一致証明 (実 GGUF)
    // -----------------------------------------------------------------------

    /// サンプルするテンソル数の上限 (メモリと時間を有界にする)
    const MAX_SAMPLE: usize = 10;
    /// int8 の副次比較を行う要素数の上限 (token_embd の 1.27 G 要素は除外)
    const INT8_ELEM_LIMIT: usize = 64 << 20;

    /// 1 テンソル分の判定結果
    struct ChunkVerdict {
        name: String,
        ty: GgmlType,
        k: usize,
        n: usize,
        identical: bool,
        /// 最初の不一致バイト位置 (テンソル内)
        first_diff: Option<usize>,
        /// チャンク経路の統計 (1 チャンクの一時領域 = ピーク)
        chunk: ChunkedQuantStats,
        /// チャンク経路の実測ピーク RSS (区間内) と区間開始時の RSS
        chunk_rss: Option<u64>,
        chunk_base_rss: Option<u64>,
        /// 従来経路 (全体 f32) の計算上のピーク f32 一時領域
        whole_f32_bytes: usize,
        /// 従来経路の実測ピーク RSS (区間内) と区間開始時の RSS
        whole_rss: Option<u64>,
        whole_base_rss: Option<u64>,
        /// int8 の副次比較 (None = 対象外)
        int8: Option<bool>,
    }

    /// P37 の受け入れ条件: 行チャンク量子化が「テンソル全体を f32 へ展開 →
    /// 量子化」と**バイト一致**することを実 GGUF で示す。
    ///
    /// - 比較するのは `Q4Linear` の blocks (engine の `--quant q4` の重みそのもの)。
    ///   チャンク経路 = `gguf_rows_quantized_chunked` (pread で行チャンクだけ読む)、
    ///   従来経路 = `dequant_row(全体)` → `Q4Linear::quantize` (= `Linear::new`)。
    /// - メモリ規律: mmap しない (`GgufHeader` だけ先頭バッファから解析)、
    ///   テンソルは seek + read_exact、2 部コピーを持たない。
    ///   `MemAvailable` が 8 GiB 未満なら走らせない。
    /// - サンプルは 10 本まで (token_embd + output + ffn 3 + attn 4 + ssm_out)。
    ///
    /// 実行:
    ///   GGUF_PATH=/work/models/Qwen3.8-27B-Q4_0.gguf \
    ///   CARGO_TARGET_DIR=/tmp/p37-target \
    ///   cargo test --release -p denno-engine --features cuda --lib -- --ignored \
    ///     --nocapture q4_chunked_matches_whole_tensor_real_gguf
    #[test]
    #[ignore]
    fn q4_chunked_matches_whole_tensor_real_gguf() {
        let path = match std::env::var("GGUF_PATH") {
            Ok(p) => std::path::PathBuf::from(p),
            Err(_) => {
                let d = std::path::PathBuf::from("/work/models/Qwen3.8-27B-Q4_0.gguf");
                if !d.exists() {
                    eprintln!("skip: GGUF_PATH 未設定かつ /work/models に既定モデルが無い");
                    return;
                }
                d
            }
        };

        // メモリ規律: 8 GiB 未満なら走らせない (ホストが OOM 寸前のことがある)
        let avail_gib = mem_available_gib();
        match avail_gib {
            Some(g) if g < 8.0 => {
                panic!("MemAvailable {g:.1} GiB < 8 GiB — 走らせない (`free -g` を確認してから再実行)")
            }
            Some(g) => println!("[p37] MemAvailable {g:.1} GiB"),
            None => println!("[p37] MemAvailable 不明 (/proc/meminfo 無し) — 続行"),
        }

        let mut file = std::fs::File::open(&path).expect("GGUF を開けない");
        let file_len = file.metadata().expect("metadata").len();
        println!(
            "[p37] file {} ({:.2} GiB)",
            path.display(),
            file_len as f64 / (1u64 << 30) as f64
        );
        let hdr = read_header(&mut file, file_len);
        println!("[p37] {} tensors / data_start {}", hdr.tensor_order.len(), hdr.data_start);

        // 代表テンソル: token_embd (最大) → output (K 系) → ffn 3 種 → attn 4 種
        let mut sampled: Vec<String> = Vec::new();
        for name in ["token_embd.weight", "output.weight"] {
            if hdr.tensor(name).is_some() {
                sampled.push(name.to_string());
            }
        }
        for suf in [
            ".ffn_up.weight",
            ".ffn_gate.weight",
            ".ffn_down.weight",
            ".attn_q.weight",
            ".attn_qkv.weight",
            ".attn_v.weight",
            ".attn_output.weight",
            ".ssm_out.weight",
        ] {
            if let Some(n) = hdr.tensor_order.iter().find(|n| n.ends_with(suf)) {
                if !sampled.iter().any(|s| s == n) {
                    sampled.push(n.clone());
                }
            }
        }
        sampled.truncate(MAX_SAMPLE);
        println!("[p37] sampling {} tensors:", sampled.len());
        for s in &sampled {
            println!("[p37]   {s}");
        }

        let mut verdicts: Vec<ChunkVerdict> = Vec::new();
        for name in &sampled {
            let t = hdr.tensor(name).expect("sampled name").clone();
            let k = t.dims[0] as usize;
            let n: usize = t.dims[1..].iter().product::<u64>() as usize;
            let bs = t.ty.blck_size();
            let row_bytes =
                if bs > 0 && k % bs == 0 { (k / bs) * t.ty.type_size() } else { 0 };
            if t.dims.len() < 2 || row_bytes == 0 || n == 0 || t.nbytes as usize != n * row_bytes {
                println!(
                    "[p37]   {name:<32} n/a (2-D として読めない: dims={:?} k={k} n={n})",
                    t.dims
                );
                continue;
            }
            let elems = k * n;
            let (start, end) = hdr.tensor_range(name).expect("range");
            assert_eq!(end - start, t.nbytes, "{name}: range と nbytes の不一致");

            // メモリ見積り: 従来経路は生バイトと f32 が同時に生きる。
            // 足りないのに確保すると abort するので、先に弾く。
            let need = t.nbytes + 4 * elems as u64;
            if let Some(g) = avail_gib {
                let avail = (g * (1u64 << 30) as f64) as u64;
                assert!(
                    need + (2u64 << 30) < avail,
                    "{name}: 従来経路の見積り {:.2} GiB + 余裕 2 GiB が MemAvailable {:.2} GiB を超過 — \
                     メモリを空けてから再実行",
                    need as f64 / (1u64 << 30) as f64,
                    g
                );
            }

            // (a) 行チャンク経路を**先に**測る (直前の巨大確保が無い clean な
            //     RSS 基準で測るため)。必要な行だけ pread して 1 チャンクずつ量子化。
            reset_peak_rss();
            let chunk_base_rss = rss_now_bytes();
            let rows = crate::quant::chunk_rows_for(k);
            let mut reader = |r0: usize, rows: usize, buf: &mut Vec<u8>| -> Result<(), String> {
                let off = start + (r0 * row_bytes) as u64;
                let len = rows * row_bytes;
                buf.clear();
                buf.resize(len, 0);
                file.seek(SeekFrom::Start(off)).map_err(|e| format!("seek {off}: {e}"))?;
                file.read_exact(buf).map_err(|e| format!("read {len} @{off}: {e}"))
            };
            let (a_q4, st) =
                gguf_rows_quantized_chunked(t.ty, QuantMode::Q4_0, k, n, rows, &mut reader)
                    .expect("行チャンク量子化 (Q4_0)");
            let chunk_rss = peak_rss_bytes();

            // (b) 従来経路: テンソル全体を f32 へ展開 → 量子化 (= Linear::new)
            reset_peak_rss();
            let whole_base_rss = rss_now_bytes();
            let mut raw = vec![0u8; t.nbytes as usize];
            reader(0, n, &mut raw).expect("read whole tensor");
            let whole = dequant_row(t.ty, &raw, elems);
            drop(raw);
            let b_q4 = Q4Linear::quantize(&whole, k, n);
            let b_q8 = if elems <= INT8_ELEM_LIMIT {
                Some(Quant8Linear::quantize(&whole, k, n))
            } else {
                None
            };
            let whole_rss = peak_rss_bytes();
            drop(whole);

            // int8 の副次比較 (チャンク経路も従来経路も同じ `Quant8Linear`)
            let a_q8 = if b_q8.is_some() {
                let (l, _) =
                    gguf_rows_quantized_chunked(t.ty, QuantMode::Int8, k, n, rows, &mut reader)
                        .expect("行チャンク量子化 (int8)");
                Some(l)
            } else {
                None
            };

            // 参照のまま比較する (大きな blocks を clone しない)
            let (a_blocks, b_blocks) = match &a_q4 {
                Linear::Q4(a) => (&a.blocks, &b_q4.blocks),
                _ => panic!("Q4 の線形重みではない"),
            };
            let identical = a_blocks == b_blocks;
            let first_diff = a_blocks.iter().zip(b_blocks.iter()).position(|(x, y)| x != y);
            let int8 = match (&a_q8, &b_q8) {
                (Some(Linear::Q8(a)), Some(b)) => {
                    let bits = |v: &Vec<f32>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    Some(a.w == b.w && bits(&a.scale) == bits(&b.scale))
                }
                (None, None) => None,
                _ => Some(false),
            };
            println!(
                "[p37]   {name:<32} {:?} k={k:<6} n={n:<6} {}  chunks={} x {} rows  \
                 chunk-peak={:.1} MB (rss {} MB over base {} MB)  whole-f32={:.1} MB (rss {} MB over base {} MB)  int8={}",
                t.ty,
                if identical { "IDENTICAL" } else { "DIFF" },
                st.chunks,
                st.chunk_rows,
                st.peak_bytes() as f64 / 1e6,
                delta_mb(chunk_rss, chunk_base_rss),
                chunk_base_rss.map(|b| b as f64 / 1e6).unwrap_or(f64::NAN),
                elems as f64 * 4.0 / 1e6,
                delta_mb(whole_rss, whole_base_rss),
                whole_base_rss.map(|b| b as f64 / 1e6).unwrap_or(f64::NAN),
                match int8 {
                    Some(true) => "IDENTICAL".to_string(),
                    Some(false) => "DIFF".to_string(),
                    None => "n/a (>64Mi elems)".to_string(),
                }
            );
            if let Some(i) = first_diff {
                let b0 = (i / Q4_BLOCK_BYTES) * Q4_BLOCK_BYTES;
                println!(
                    "[p37]     !!! 最初の不一致 byte {i} (ブロック先頭 {b0}, ブロック内 {} B)",
                    i - b0
                );
            }
            verdicts.push(ChunkVerdict {
                name: name.clone(),
                ty: t.ty,
                k,
                n,
                identical,
                first_diff,
                chunk: st,
                chunk_rss,
                chunk_base_rss,
                whole_f32_bytes: elems * 4,
                whole_rss,
                whole_base_rss,
                int8,
            });
        }

        println!("\n=== P37 per-tensor verdict (行チャンク vs 全体 f32 → 量子化) ===");
        println!(
            "{:<32} {:<6} {:>6} {:>7} {:>10} {:>13} {:>13} {:>10} {:>10}  q4/int8",
            "tensor",
            "type",
            "k",
            "n",
            "verdict",
            "chunk peak(MB)",
            "whole f32(MB)",
            "rss ch(MB)",
            "rss wh(MB)"
        );
        let mut all_identical = true;
        let mut max_chunk_peak = 0usize;
        let mut max_whole_peak = 0usize;
        for v in &verdicts {
            all_identical &= v.identical;
            max_chunk_peak = max_chunk_peak.max(v.chunk.peak_bytes());
            max_whole_peak = max_whole_peak.max(v.whole_f32_bytes);
            println!(
                "{:<32} {:<6} {:>6} {:>7} {:>10} {:>13.2} {:>13.2} {:>10.1} {:>10.1}  {}/{}",
                v.name,
                format!("{:?}", v.ty),
                v.k,
                v.n,
                if v.identical { "IDENTICAL" } else { "DIFF" },
                v.chunk.peak_bytes() as f64 / 1e6,
                v.whole_f32_bytes as f64 / 1e6,
                delta_mb(v.chunk_rss, v.chunk_base_rss),
                delta_mb(v.whole_rss, v.whole_base_rss),
                if v.identical { "ok" } else { "DIFF" },
                match v.int8 {
                    Some(true) => "ok",
                    Some(false) => "DIFF",
                    None => "n/a",
                }
            );
        }
        println!(
            "[p37] max peak transient (COMPUTED): chunked {:.2} MB / whole-tensor {:.2} MB ({:.0}x)",
            max_chunk_peak as f64 / 1e6,
            max_whole_peak as f64 / 1e6,
            max_whole_peak as f64 / max_chunk_peak.max(1) as f64
        );
        for v in &verdicts {
            if !v.identical {
                println!(
                    "[p37] NOT IDENTICAL: {} {:?} k={} n={} first_diff={:?}",
                    v.name, v.ty, v.k, v.n, v.first_diff
                );
            }
        }

        assert!(!verdicts.is_empty(), "比較したテンソルが 0 本 (対象ファイル/型を確認)");
        assert!(
            verdicts.iter().any(|v| v.name == "token_embd.weight"),
            "token_embd.weight が比較されていない (受け入れ条件)"
        );
        assert!(
            all_identical,
            "行チャンク量子化が従来経路とバイト一致しないテンソルがある → そのテンソルは \
             チャンク経路を有効にしてはいけない (上の表と first_diff を参照)"
        );
    }

    // =====================================================================
    // P38: token_embd.weight の f32 gather 表 (27B Q4_0 で 5.086 GB 常駐) を
    // 「行単位のオンデマンド・デ量子化」で置き換えられるかの証明テスト。
    //
    // 表はローダがファイルの Q4_0 ブロックを **デ量子化するだけ** で作られる
    // (再量子化ではない) ので、同じブロックから 1 行だけデ量子化すれば
    // ビット一致するはず — それを実測で確かめる。数値経路は一切変更しない。
    // =====================================================================

    /// P38: 1 行分の判定。
    #[derive(Debug, Clone)]
    struct P38Row {
        row: usize,
        /// 行が属するローダのチャンク先頭行
        chunk_r0: usize,
        /// (a) 1 行だけ pread → dequant と (b) 表の同じ行がビット一致したか
        identical: bool,
        /// 最初の不一致要素 (None = 全一致)
        first_diff: Option<usize>,
        a_bits: u32,
        b_bits: u32,
    }

    fn p38_push(v: &mut Vec<usize>, n: usize, r: usize) {
        if r < n && !v.contains(&r) {
            v.push(r);
        }
    }

    /// P38 のサンプル行: 行 0・最終行・チャンク境界の前後・等間隔の散らし。
    fn p38_sample_rows(n: usize, chunk_rows: usize, want: usize) -> Vec<usize> {
        let mut v: Vec<usize> = Vec::new();
        p38_push(&mut v, n, 0);
        p38_push(&mut v, n, 1);
        p38_push(&mut v, n, 2);
        p38_push(&mut v, n, n - 1);
        p38_push(&mut v, n, n - 2);
        for c in 0..3usize {
            let b = c * chunk_rows;
            p38_push(&mut v, n, b.saturating_sub(1));
            p38_push(&mut v, n, b);
            p38_push(&mut v, n, b + 1);
        }
        let step = (n / want.max(1)).max(1);
        let mut r = 3usize;
        while v.len() < want && r < n - 1 {
            p38_push(&mut v, n, r);
            r += step;
        }
        let mut r = n / 2;
        while v.len() < want && r < n - 1 {
            p38_push(&mut v, n, r);
            r += 1;
        }
        v.sort_unstable();
        v
    }

    /// P38: ファイルの [off, off + rows*row_bytes) を pread する (mmap しない)。
    fn p38_read_rows(
        file: &mut std::fs::File,
        off: u64,
        row_bytes: usize,
        rows: usize,
    ) -> Vec<u8> {
        let len = rows * row_bytes;
        let mut buf = vec![0u8; len];
        file.seek(SeekFrom::Start(off)).expect("seek rows");
        file.read_exact(&mut buf).expect("read rows");
        buf
    }

    /// P38 の受け入れ条件テスト。
    ///
    /// 実行:
    ///   GGUF_PATH=/work/models/Qwen3.8-27B-Q4_0.gguf \
    ///   CARGO_TARGET_DIR=/tmp/p38-target \
    ///   cargo test --release -p denno-engine --features cuda --lib -- --ignored \
    ///     --nocapture q4_row_dequant_matches_embed_table_real_gguf
    ///
    /// 環境変数:
    ///   DENNO_P38_SWEEP=0 で全行スイープ (248,320 行) を省略する (既定は実行)。
    #[test]
    #[ignore]
    #[allow(unused_assignments)]
    fn q4_row_dequant_matches_embed_table_real_gguf() {
        let path = match std::env::var("GGUF_PATH") {
            Ok(p) => std::path::PathBuf::from(p),
            Err(_) => {
                let d = std::path::PathBuf::from("/work/models/Qwen3.8-27B-Q4_0.gguf");
                if !d.exists() {
                    eprintln!("skip: GGUF_PATH 未設定かつ /work/models に既定モデルが無い");
                    return;
                }
                d
            }
        };

        // メモリ規律: 8 GiB 未満なら走らせない (ホストが OOM 寸前のことがある)
        let avail_gib = mem_available_gib();
        match avail_gib {
            Some(g) if g < 8.0 => {
                panic!("MemAvailable {g:.1} GiB < 8 GiB — 走らせない (`free -g` を確認してから再実行)")
            }
            Some(g) => println!("[p38] MemAvailable {g:.2} GiB"),
            None => println!("[p38] MemAvailable 不明 (/proc/meminfo 無し) — 続行"),
        }

        let mut file = std::fs::File::open(&path).expect("GGUF を開けない");
        let file_len = file.metadata().expect("metadata").len();
        println!(
            "[p38] file {} ({:.2} GiB)",
            path.display(),
            file_len as f64 / (1u64 << 30) as f64
        );
        let hdr = read_header(&mut file, file_len);
        let t = hdr
            .tensor("token_embd.weight")
            .expect("token_embd.weight が無い")
            .clone();
        assert!(t.dims.len() >= 2, "token_embd.weight が 2-D でない: {:?}", t.dims);
        let k = t.dims[0] as usize; // 5120 (= e, 行の最内)
        // 行数は dim1 以降の積 (GGUF は末尾に 1 を詰めるので dims.len() は 4 になり得る)
        let n: usize = t.dims[1..].iter().product::<u64>() as usize; // 248320 (= vocab)
        let elems = k * n;
        let bs = t.ty.blck_size();
        assert!(bs > 0 && k % bs == 0, "1 行 {k} 要素がブロック {bs} の倍数でない");
        let row_bytes = (k / bs) * t.ty.type_size();
        assert_eq!(
            t.nbytes as usize,
            n * row_bytes,
            "nbytes と 行数×行長 の不一致 (行が連続でない)"
        );
        let (start, end) = hdr.tensor_range("token_embd.weight").expect("range");
        assert_eq!(end - start, t.nbytes, "tensor_range と nbytes の不一致");
        let table_bytes = elems * 4;
        let raw_bytes = t.nbytes as usize;
        println!(
            "[p38] tensor {:?} k={k} n={n} blocks/row={} row_bytes={row_bytes} \
             raw={:.1} MB  f32 table={:.1} MB ({:.3} GiB)  file+{start}",
            t.ty,
            k / bs,
            raw_bytes as f64 / 1e6,
            table_bytes as f64 / 1e6,
            table_bytes as f64 / (1u64 << 30) as f64
        );

        let chunk_rows = crate::quant::chunk_rows_for(k).clamp(1, n);
        println!(
            "[p38] loader chunk = {chunk_rows} rows ({} elems, f32 {:.1} MB, raw {:.1} MB) — \
             P37 の embed_and_linear_chunked と同じ粒度",
            chunk_rows * k,
            (chunk_rows * k * 4) as f64 / 1e6,
            (chunk_rows * row_bytes) as f64 / 1e6
        );

        // ---- サンプル行 (受け入れ条件: 32 行以上・行 0・最終行・散らし) ----
        let want = 40usize;
        let rows = p38_sample_rows(n, chunk_rows, want);
        assert!(
            rows.len() >= 32,
            "サンプル行が 32 未満 ({} 行) — 受け入れ条件を満たさない",
            rows.len()
        );
        println!("[p38] sampling {} rows", rows.len());

        // ---- (a) 1 行だけ pread → dequant_row  /  (b) ローダのチャンクの同じ行 ----
        // (b) は `gguf_rows_quantized_chunked_with_sink` が表へ書く値そのもの
        //     (quant.rs の `dequant_row(ty, &buf, rows * k)` → sink → table コピー)。
        let mut verdicts: Vec<P38Row> = Vec::new();
        let mut chunk_cache: std::collections::BTreeMap<usize, Vec<f32>> =
            std::collections::BTreeMap::new();
        let mut per_row_peak = 0usize;
        reset_peak_rss();
        let base_rss = rss_now_bytes();
        for &r in &rows {
            let r0 = (r / chunk_rows) * chunk_rows;
            if !chunk_cache.contains_key(&r0) {
                // 直前のチャンクだけ保持する (全チャンクを溜めない)
                chunk_cache.clear();
                let crows = (n - r0).min(chunk_rows);
                let buf = p38_read_rows(
                    &mut file,
                    start + (r0 * row_bytes) as u64,
                    row_bytes,
                    crows,
                );
                let w = dequant_row(t.ty, &buf, crows * k);
                chunk_cache.insert(r0, w);
            }
            let table = chunk_cache.get(&r0).expect("chunk");

            // (a) この行のブロックだけを pread してデ量子化する
            let a = dequant_row(
                t.ty,
                &p38_read_rows(&mut file, start + (r * row_bytes) as u64, row_bytes, 1),
                k,
            );
            per_row_peak = per_row_peak.max(row_bytes + k * 4);

            // (b) 表の同じ行
            let b = &table[(r - r0) * k..(r - r0) * k + k];
            let first_diff = a
                .iter()
                .zip(b.iter())
                .position(|(x, y)| x.to_bits() != y.to_bits());
            let (a_bits, b_bits) = match first_diff {
                Some(i) => (a[i].to_bits(), b[i].to_bits()),
                None => (0, 0),
            };
            verdicts.push(P38Row {
                row: r,
                chunk_r0: r0,
                identical: first_diff.is_none(),
                first_diff,
                a_bits,
                b_bits,
            });
        }
        let per_row_rss = delta_mb(peak_rss_bytes(), base_rss);

        println!("\n=== P38 per-row verdict (1 行 dequant vs ローダの表の同じ行) ===");
        println!(
            "{:>8} {:>10} {:>10} {:>10}  first_diff",
            "row", "chunk_r0", "verdict", "elems"
        );
        for v in &verdicts {
            println!(
                "{:>8} {:>10} {:>10} {:>10}  {}",
                v.row,
                v.chunk_r0,
                if v.identical { "IDENTICAL" } else { "DIFF" },
                k,
                match v.first_diff {
                    None => "-".to_string(),
                    Some(i) => format!("elem {i}: a={:#010x} b={:#010x}", v.a_bits, v.b_bits),
                }
            );
        }
        let all_identical = verdicts.iter().all(|v| v.identical);
        let distinct_chunks = {
            let mut c: Vec<usize> = verdicts.iter().map(|v| v.chunk_r0).collect();
            c.sort_unstable();
            c.dedup();
            c.len()
        };
        println!(
            "[p38] sampled {} rows over {} loader chunks: {} identical / {} diff",
            verdicts.len(),
            distinct_chunks,
            verdicts.iter().filter(|v| v.identical).count(),
            verdicts.iter().filter(|v| !v.identical).count()
        );
        println!(
            "[p38] per-row path transient (COMPUTED) = row_bytes {} B + f32 row {} B = {} B ({:.1} KB); \
             measured rss delta {:.2} MB (chunk cache {:.1} MB を含む)",
            row_bytes,
            k * 4,
            per_row_peak,
            per_row_peak as f64 / 1e3,
            per_row_rss,
            (chunk_rows * k * 4) as f64 / 1e6
        );

        // ---- 追加の参照: テンソル全体を 1 回の dequant_row で f32 表にする ----
        // (メモリ規律: 5.086 GB + 生 715 MB。MemAvailable が 20 GiB 以上のときだけ)
        let whole_ok = match avail_gib {
            Some(g) if g >= 20.0 => {
                let need = table_bytes + raw_bytes + (2usize << 30);
                let avail = (g * (1u64 << 30) as f64) as usize;
                if need < avail {
                    println!(
                        "[p38] whole-tensor table 参照を実行 (必要 {:.2} GiB < MemAvailable {g:.2} GiB)",
                        need as f64 / (1u64 << 30) as f64
                    );
                    reset_peak_rss();
                    let wbase = rss_now_bytes();
                    let raw = p38_read_rows(&mut file, start, row_bytes, n);
                    let whole = dequant_row(t.ty, &raw, elems);
                    drop(raw);
                    let wpeak = peak_rss_bytes();
                    let mut bad = 0usize;
                    for &r in &rows {
                        let a = dequant_row(
                            t.ty,
                            &p38_read_rows(
                                &mut file,
                                start + (r * row_bytes) as u64,
                                row_bytes,
                                1,
                            ),
                            k,
                        );
                        let b = &whole[r * k..r * k + k];
                        if a.iter().zip(b.iter()).any(|(x, y)| x.to_bits() != y.to_bits()) {
                            bad += 1;
                            println!("[p38] WHOLE-TENSOR DIFF at row {r}");
                        }
                    }
                    println!(
                        "[p38] whole-tensor table 参照: {} rows compared, {bad} diff, \
                         measured rss +{:.0} MB (計算値 {:.1} MB)",
                        rows.len(),
                        delta_mb(wpeak, wbase),
                        (table_bytes + raw_bytes) as f64 / 1e6
                    );
                    drop(whole);
                    Some(bad == 0)
                } else {
                    println!(
                        "[p38] whole-tensor table 参照をスキップ (必要 {:.2} GiB + 余裕 2 GiB > \
                         MemAvailable {g:.2} GiB)",
                        need as f64 / (1u64 << 30) as f64
                    );
                    None
                }
            }
            _ => {
                println!(
                    "[p38] whole-tensor table 参照をスキップ (MemAvailable {} GiB < 20 GiB の規律) \
                     — 代わりに全行スイープでローダのチャンク表の全行と突き合わせる",
                    avail_gib.map(|g| format!("{g:.2}")).unwrap_or_else(|| "?".to_string())
                );
                None
            }
        };

        // ---- 全行スイープ (メモリ有界): 全 248,320 行を 1 行 dequant と比較 ----
        let sweep_on = std::env::var("DENNO_P38_SWEEP")
            .ok()
            .map(|v| {
                !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "no" | "off"
                )
            })
            .unwrap_or(true);
        let (mut swept_rows, mut swept_bad, mut sweep_first_bad) = (0usize, 0usize, None::<usize>);
        let mut sweep_rss = f64::NAN;
        if sweep_on {
            reset_peak_rss();
            let sbase = rss_now_bytes();
            let t0 = std::time::Instant::now();
            let mut r0 = 0usize;
            while r0 < n {
                let crows = (n - r0).min(chunk_rows);
                let buf = p38_read_rows(
                    &mut file,
                    start + (r0 * row_bytes) as u64,
                    row_bytes,
                    crows,
                );
                let w = dequant_row(t.ty, &buf, crows * k);
                for j in 0..crows {
                    let per = dequant_row(
                        t.ty,
                        &buf[j * row_bytes..(j + 1) * row_bytes],
                        k,
                    );
                    let tab = &w[j * k..(j + 1) * k];
                    if per
                        .iter()
                        .zip(tab.iter())
                        .any(|(x, y)| x.to_bits() != y.to_bits())
                    {
                        swept_bad += 1;
                        if sweep_first_bad.is_none() {
                            sweep_first_bad = Some(r0 + j);
                        }
                    }
                }
                swept_rows += crows;
                r0 += crows;
            }
            sweep_rss = delta_mb(peak_rss_bytes(), sbase);
            println!(
                "[p38] FULL SWEEP: {swept_rows} rows / {swept_bad} diff (first {:?}) in {:.2} s, \
                 peak rss +{:.1} MB (1 チャンクだけ保持)",
                sweep_first_bad,
                t0.elapsed().as_secs_f64(),
                sweep_rss
            );
        } else {
            println!("[p38] FULL SWEEP をスキップ (DENNO_P38_SWEEP=0)");
        }

        // ---- マイクロベンチ: B 行のオンデマンド・デ量子化 ----
        // 実経路 = 1 行ずつ seek + read_exact + dequant_row。
        // 予算 17.3 ms/token (docs/KPI.md: 17.28〜17.32 ms/token) に対する算術。
        const DECODE_MS_PER_TOKEN: f64 = 17.30;
        println!("\n=== P38 microbench (B 行/token のオンデマンド・デ量子化) ===");
        println!(
            "{:>3} {:>10} {:>12} {:>12} {:>12} {:>12} {:>10}",
            "B", "reps", "median us", "us/row", "mean us", "pure-dq us/row", "% of 17.30ms"
        );
        for &b in &[1usize, 8usize, 32usize] {
            // 決定的に散らした行 id (重複なし)
            let ids: Vec<usize> = (0..b).map(|i| (i * 7919 + 13) % n).collect();
            // ページキャッシュを温める
            for _ in 0..3 {
                for &r in &ids {
                    let _ = dequant_row(
                        t.ty,
                        &p38_read_rows(&mut file, start + (r * row_bytes) as u64, row_bytes, 1),
                        k,
                    );
                }
            }
            let reps = match b {
                1 => 300usize,
                8 => 150,
                _ => 80,
            };
            let mut samples: Vec<f64> = Vec::with_capacity(reps);
            for _ in 0..reps {
                let t0 = std::time::Instant::now();
                let mut acc = 0f32;
                for &r in &ids {
                    let w = dequant_row(
                        t.ty,
                        &p38_read_rows(&mut file, start + (r * row_bytes) as u64, row_bytes, 1),
                        k,
                    );
                    acc += w[0] + w[k - 1];
                }
                std::hint::black_box(acc);
                samples.push(t0.elapsed().as_secs_f64());
            }
            samples.sort_by(|x, y| x.partial_cmp(y).expect("finite"));
            let med = samples[samples.len() / 2];
            let mean = samples.iter().sum::<f64>() / samples.len() as f64;

            // 純デ量子化 (I/O 無し) の単価: 1 行分のバイト列を 1 回だけ読んで使い回す
            let rowbuf = p38_read_rows(&mut file, start, row_bytes, 1);
            let pure_reps = 500usize;
            let t1 = std::time::Instant::now();
            for _ in 0..pure_reps {
                std::hint::black_box(dequant_row(t.ty, &rowbuf, k));
            }
            let pure_per_row = t1.elapsed().as_secs_f64() / pure_reps as f64;

            println!(
                "{:>3} {:>10} {:>12.2} {:>12.2} {:>12.2} {:>12.2} {:>10.4}",
                b,
                reps,
                med * 1e6,
                med * 1e6 / b as f64,
                mean * 1e6,
                pure_per_row * 1e6,
                med * 1e3 / DECODE_MS_PER_TOKEN * 100.0
            );
            println!(
                "[p38]   B={b}: {:.1} us/token → decode 予算 {DECODE_MS_PER_TOKEN:.2} ms の {:.3} % \
                 (arithmetic against the KPI, not a GPU measurement)",
                med * 1e6,
                med * 1e3 / DECODE_MS_PER_TOKEN * 100.0
            );
        }

        // ---- 判定 ----
        assert!(verdicts.iter().any(|v| v.row == 0), "行 0 がサンプルに無い");
        assert!(
            verdicts.iter().any(|v| v.row == n - 1),
            "最終行 (行 {}) がサンプルに無い",
            n - 1
        );
        assert!(
            distinct_chunks >= 8,
            "サンプルが {} チャンクにしか跨っていない (散らし不足)",
            distinct_chunks
        );
        assert!(
            all_identical,
            "1 行 dequant がローダの f32 表の同じ行とビット一致しない → 置き換え不可"
        );
        if sweep_on {
            assert_eq!(
                swept_bad, 0,
                "全行スイープで {swept_bad} 行が不一致 (最初の行 {:?})",
                sweep_first_bad
            );
        }
        if let Some(false) = whole_ok {
            panic!("whole-tensor 表の参照とビット一致しない行がある");
        }
        println!("\n[p38] VERDICT: per-row dequant of token_embd.weight is BIT-IDENTICAL to the \
                  loader's f32 table row ({} sampled rows + {} swept rows)", verdicts.len(), swept_rows);
    }

    // =====================================================================
    // P42: 常駐 f32 表 (5,086 MB) を「ファイル自身の Q4_0 生ブロック +
    // 行オンデマンド復元」(Option B) へ置き換える経路の証明。
    //
    //  (1) 前提判定 (純関数) が想定外の形を必ず弾く
    //  (2) `embed_blocks_and_linear_chunked` の生ブロックがテンソルのバイト列と
    //      一致し、lm_head コピーが従来経路とバイト一致する (合成 GGUF)
    //  (3) 実 27B で `EmbedTable::Q4Rows` の行がローダの f32 表の同じ行と
    //      全行ビット一致する (#[ignore]・mmap しない・MemAvailable ガード)
    // =====================================================================

    /// 合成 Q4_0 ブロック列 (`n` 行 × `k` 要素・k は 32 の倍数)。
    /// スケールは f16 の実在値 (有限・負値 = 実ファイルと同じ符号)、
    /// ニブルは決定的な擬似乱数。
    fn p42_synth_blocks(k: usize, n: usize) -> (Vec<u8>, usize) {
        assert!(k % 32 == 0, "k={k} が 32 の倍数でない");
        let row_bytes = (k / 32) * 18;
        let mut blocks = vec![0u8; n * row_bytes];
        const SCALES: [u16; 6] = [0x9c00, 0xa400, 0x8e66, 0xb1c3, 0x9400, 0x9d55];
        let mut s = 0x1234_5678u32;
        #[allow(unused_mut)]
        let mut next = |s: &mut u32| -> u32 {
            *s ^= *s << 13;
            *s ^= *s >> 17;
            *s ^= *s << 5;
            *s
        };
        for r in 0..n {
            for b in 0..(k / 32) {
                let off = r * row_bytes + b * 18;
                let sc = SCALES[(next(&mut s) as usize) % SCALES.len()];
                blocks[off..off + 2].copy_from_slice(&sc.to_le_bytes());
                for j in 0..16 {
                    blocks[off + 2 + j] = (next(&mut s) & 0xff) as u8;
                }
            }
        }
        (blocks, row_bytes)
    }

    /// 合成 Q4_0 GGUF (1 テンソル・v3・alignment 32) を書く。
    /// ヘッダ配置は実ファイルと同じ規則 (データ部は 32 B 整列)。
    fn p42_write_gguf_q4(path: &std::path::Path, name: &str, k: usize, n: usize, blocks: &[u8]) {
        const ALIGN: usize = 32;
        fn u32b(v: &mut Vec<u8>, x: u32) {
            v.extend_from_slice(&x.to_le_bytes());
        }
        fn u64b(v: &mut Vec<u8>, x: u64) {
            v.extend_from_slice(&x.to_le_bytes());
        }
        fn strb(v: &mut Vec<u8>, s: &str) {
            u64b(v, s.len() as u64);
            v.extend_from_slice(s.as_bytes());
        }
        let mut b = Vec::new();
        u32b(&mut b, 0x4655_4747); // magic
        u32b(&mut b, 3); // version
        u64b(&mut b, 1); // tensor_count
        u64b(&mut b, 1); // kv_count
        strb(&mut b, "general.architecture");
        u32b(&mut b, 8); // GT_STRING
        strb(&mut b, "qwen3_5");
        strb(&mut b, name);
        u32b(&mut b, 2); // n_dims
        u64b(&mut b, k as u64);
        u64b(&mut b, n as u64);
        u32b(&mut b, 2); // GGML_TYPE Q4_0
        u64b(&mut b, 0); // offset
        while b.len() % ALIGN != 0 {
            b.push(0);
        }
        b.extend_from_slice(blocks);
        std::fs::write(path, b).unwrap();
    }

    /// P42: 前提判定の表 (陽性 1 + 陰性 5)。
    #[test]
    fn embed_blocks_eligible_rejects_unexpected_geometry() {
        let k = 128usize; // 4 ブロック/行
        let n = 7usize;
        let row_bytes = (k / 32) * 18;
        let nbytes = (n * row_bytes) as u64;
        // 陽性: Q4_0・k は 32 の倍数・nbytes == n*row_bytes
        assert!(embed_blocks_eligible(Some(GgmlType::Q4_0), k, n, nbytes));
        // 陰性 1: 型が Q4_0 でない
        assert!(!embed_blocks_eligible(Some(GgmlType::F16), k, n, nbytes));
        assert!(!embed_blocks_eligible(Some(GgmlType::Q8_0), k, n, nbytes));
        // 陰性 2: テンソルが無い
        assert!(!embed_blocks_eligible(None, k, n, nbytes));
        // 陰性 3: 1 行がブロック境界に載らない
        assert!(!embed_blocks_eligible(Some(GgmlType::Q4_0), k + 1, n, nbytes));
        // 陰性 4: nbytes が行数×行長でない (行が隙間なく並ばない)
        assert!(!embed_blocks_eligible(Some(GgmlType::Q4_0), k, n, nbytes - 1));
        assert!(!embed_blocks_eligible(
            Some(GgmlType::Q4_0),
            k,
            n,
            nbytes + row_bytes as u64
        ));
        // 陰性 5: 行数 0 / 行長 0
        assert!(!embed_blocks_eligible(Some(GgmlType::Q4_0), k, 0, 0));
        assert!(!embed_blocks_eligible(Some(GgmlType::Q4_0), 0, n, 0));
    }

    /// P42: 生ブロック経路が (a) テンソルのバイト列そのもの・(b) lm_head コピーが
    /// 従来経路とバイト一致・(c) 行復元が f32 表の同じ行とビット一致、を合成
    /// GGUF で確かめる。
    #[test]
    fn embed_blocks_and_linear_chunked_matches_f32_table_path() {
        use crate::model::qwen35::EmbedTable;
        let k = 128usize;
        let n = 7usize;
        let chunk_rows = 3usize; // 端数チャンクを作る (7 = 3+3+1)
        let (blocks, row_bytes) = p42_synth_blocks(k, n);
        assert_eq!(blocks.len(), n * row_bytes);

        let dir = std::env::temp_dir().join(format!("denno_p42_gguf_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.gguf");
        p42_write_gguf_q4(&path, "token_embd.weight", k, n, &blocks);

        let f = GgufFile::open(&path).expect("合成 GGUF を開けない");
        let t = f.tensor("token_embd.weight").expect("tensor").clone();
        assert_eq!(t.ty, GgmlType::Q4_0);
        assert_eq!(t.nbytes as usize, n * row_bytes);
        assert!(f.embed_blocks_eligible("token_embd.weight", k, n));

        // (a) 生ブロック == テンソルのバイト列
        let (bl, l_blocks, st) = f
            .embed_blocks_and_linear_chunked(
                "token_embd.weight",
                k,
                n,
                QuantMode::Q4_0,
                chunk_rows,
            )
            .expect("生ブロック経路がエラー")
            .expect("生ブロック経路が None");
        assert_eq!(bl.blocks.as_slice(), f.tensor_bytes("token_embd.weight").unwrap());
        assert_eq!(bl.blocks.as_slice(), &blocks[..]);
        assert_eq!((bl.k, bl.n, bl.row_bytes), (k, n, row_bytes));
        assert_eq!(bl.ty, GgmlType::Q4_0);
        assert_eq!(st.chunks, 3, "端数チャンクを含む 3 チャンク");

        // (b) lm_head コピーは従来 (f32 表) 経路とバイト一致
        let (table, l_table, _) = f
            .embed_and_linear_chunked("token_embd.weight", k, n, QuantMode::Q4_0, chunk_rows)
            .expect("f32 表経路がエラー")
            .expect("f32 表経路が None");
        match (&l_blocks, &l_table) {
            (Linear::Q4(a), Linear::Q4(b)) => {
                assert_eq!(a.blocks, b.blocks, "lm_head の Q4 コピーが従来経路と不一致");
            }
            _ => panic!("Q4_0 モードで Q4Linear が返らない"),
        }
        assert_eq!(l_blocks.weight_bytes(), l_table.weight_bytes());

        // (c) 行復元 (EmbedTable::Q4Rows) == f32 表の同じ行 (ビット一致)
        let emb = EmbedTable::Q4Rows {
            blocks: blocks.into(),
            k,
            n,
            row_bytes,
            ty: GgmlType::Q4_0 as u16,
        };
        let mut buf = vec![0.0f32; k];
        for r in 0..n {
            emb.row_into(r, &mut buf);
            let want = &table[r * k..(r + 1) * k];
            for (i, (a, b)) in buf.iter().zip(want.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "row {r} elem {i}: 生ブロック復元 {a} != f32 表 {b}"
                );
            }
            assert_eq!(emb.row(r, k).as_ref(), want, "row {r} (row()) が不一致");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// P58-5: mmap 経路 ([`GgufFile::embed_blocks_and_linear_chunked_mapped`]) が、
    /// 従来のヒープ実体化経路と**同じ生ブロック・同じ lm_head コピー**を返し、
    /// 行復元もビット一致することを合成 GGUF で確かめる
    /// (= 置き場所だけが違い、数値は不変)。
    #[test]
    fn embed_blocks_mapped_path_matches_heap_path() {
        use crate::model::qwen35::EmbedTable;
        let k = 128usize;
        let n = 7usize;
        let chunk_rows = 3usize; // 端数チャンクを作る (7 = 3+3+1)
        let (blocks, row_bytes) = p42_synth_blocks(k, n);
        assert_eq!(blocks.len(), n * row_bytes);

        let dir = std::env::temp_dir().join(format!("denno_p58_gguf_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.gguf");
        p42_write_gguf_q4(&path, "token_embd.weight", k, n, &blocks);

        let f = GgufFile::open(&path).expect("合成 GGUF を開けない");
        // tensor_mapping は tensor_bytes と同じ範囲 (mmap 内の絶対位置) を返す
        let (off, len) = f.tensor_mapping("token_embd.weight").expect("tensor_mapping");
        assert_eq!(len, blocks.len());
        assert_eq!(&f.mmap_handle()[off..off + len], &blocks[..]);

        let (bl_h, l_h, st_h) = f
            .embed_blocks_and_linear_chunked("token_embd.weight", k, n, QuantMode::Q4_0, chunk_rows)
            .expect("ヒープ経路がエラー")
            .expect("ヒープ経路が None");
        let (bl_m, l_m, st_m) = f
            .embed_blocks_and_linear_chunked_mapped(
                "token_embd.weight",
                k,
                n,
                QuantMode::Q4_0,
                chunk_rows,
            )
            .expect("mmap 経路がエラー")
            .expect("mmap 経路が None");

        assert!(!bl_h.blocks.is_mapped(), "従来経路が mmap になっている");
        assert!(bl_m.blocks.is_mapped(), "mmap 経路が選ばれていない (分岐が通っていない)");
        assert_eq!(bl_m.blocks.as_slice(), bl_h.blocks.as_slice(), "生ブロックが不一致");
        assert_eq!(bl_m.blocks.as_slice(), &blocks[..], "生ブロックがファイルと不一致");
        assert_eq!(
            (bl_m.k, bl_m.n, bl_m.row_bytes, bl_m.ty),
            (bl_h.k, bl_h.n, bl_h.row_bytes, bl_h.ty)
        );
        assert_eq!(st_m.chunks, st_h.chunks, "チャンク数が不一致");
        assert_eq!(st_m.chunk_rows, st_h.chunk_rows);
        // tied lm_head 用の量子化コピーは従来経路とバイト一致 (数値不変の根拠)
        match (&l_m, &l_h) {
            (Linear::Q4(a), Linear::Q4(b)) => {
                assert_eq!(a.blocks, b.blocks, "lm_head の Q4 コピーが従来経路と不一致");
                assert_eq!(a.blocks.len(), b.blocks.len());
            }
            _ => panic!("Q4_0 モードで Q4Linear が返らない"),
        }

        // 行復元 (gather) が全行でビット一致
        let mk = |bl: &EmbedBlocks| EmbedTable::Q4Rows {
            blocks: bl.blocks.clone(),
            k: bl.k,
            n: bl.n,
            row_bytes: bl.row_bytes,
            ty: bl.ty as u16,
        };
        let (e_h, e_m) = (mk(&bl_h), mk(&bl_m));
        let (mut b1, mut b2) = (vec![0.0f32; k], vec![0.0f32; k]);
        for r in 0..n {
            e_h.row_into(r, &mut b1);
            e_m.row_into(r, &mut b2);
            for i in 0..k {
                assert_eq!(b1[i].to_bits(), b2[i].to_bits(), "row {r} elem {i} が不一致");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// P58-5: 実 27B Q4_0 で `tensor_mapping` が `tensor_bytes` と同じ範囲を指し、
    /// mmap 生ブロック越しの行復元が同じ行のデ量子化とビット一致することを確かめる。
    ///
    /// mmap はするが触るのは `token_embd` の数行だけ (常駐は数十 MB)。
    /// 実行:
    ///   GGUF_PATH=/work/models/Qwen3.8-27B-Q4_0.gguf \
    ///   cargo test --release -p denno-engine --features cuda --lib -- --ignored \
    ///     p58_mmap_embed_blocks_real_gguf
    #[test]
    #[ignore]
    fn p58_mmap_embed_blocks_real_gguf() {
        let path = match std::env::var("GGUF_PATH") {
            Ok(p) => std::path::PathBuf::from(p),
            Err(_) => {
                let d = std::path::PathBuf::from("/work/models/Qwen3.8-27B-Q4_0.gguf");
                if !d.exists() {
                    eprintln!("skip: GGUF_PATH 未設定かつ既定モデルが無い");
                    return;
                }
                d
            }
        };
        let f = GgufFile::open(&path).expect("GGUF を開けない");
        let name = "token_embd.weight";
        let t = f.tensor(name).expect("token_embd.weight が無い").clone();
        assert_eq!(t.ty, GgmlType::Q4_0);
        let k = t.dims[0] as usize;
        let n = t.dims[1] as usize;
        let (off, len) = f.tensor_mapping(name).expect("tensor_mapping");
        assert_eq!(len, t.nbytes as usize, "mmap 範囲が nbytes と不一致");
        let bytes = f.tensor_bytes(name).expect("tensor_bytes");
        assert_eq!(&f.mmap_handle()[off..off + len], bytes, "mmap 範囲が tensor_bytes と不一致");
        let wb = crate::quant::WeightBlocks::mapped(f.mmap_handle(), off, len);
        assert!(wb.is_mapped());
        let row_bytes = (k / 32) * 18;
        assert_eq!(len, n * row_bytes);
        for r in [0usize, 1, n / 2, n - 1] {
            let mut got = vec![0f32; k];
            crate::kquant::dequant_row_into(
                GgmlType::Q4_0,
                &wb[r * row_bytes..(r + 1) * row_bytes],
                &mut got,
            );
            let want = crate::kquant::dequant_row(
                GgmlType::Q4_0,
                &bytes[r * row_bytes..(r + 1) * row_bytes],
                k,
            );
            for i in 0..k {
                assert_eq!(
                    got[i].to_bits(),
                    want[i].to_bits(),
                    "行 {r} 要素 {i} が mmap 越しと tensor_bytes で不一致"
                );
            }
        }
        println!("[p58] mmap 生ブロック {len} B (k={k} n={n}) の行復元が tensor_bytes と一致");
    }

    /// P58-5: 実 27B Q4_0 の `token_embd` で、従来経路と mmap 経路の
    /// **重みヒープ実体量**を測る (数値は `quant::weight_memory` の計数 =
    /// 匿名 RSS に載る分。mmap 分はファイル由来ページ)。
    ///
    /// 実行:
    ///   GGUF_PATH=/work/models/Qwen3.8-27B-Q4_0.gguf \
    ///   cargo test --release -p denno-engine --features cuda --lib -- --ignored \
    ///     --nocapture p58_mmap_weights_heap_bytes_real_gguf
    #[test]
    #[ignore]
    fn p58_mmap_weights_heap_bytes_real_gguf() {
        let path = match std::env::var("GGUF_PATH") {
            Ok(p) => std::path::PathBuf::from(p),
            Err(_) => {
                let d = std::path::PathBuf::from("/work/models/Qwen3.8-27B-Q4_0.gguf");
                if !d.exists() {
                    eprintln!("skip: GGUF_PATH 未設定かつ既定モデルが無い");
                    return;
                }
                d
            }
        };
        let k = 5120usize;
        let n = 248_320usize;
        let rows = crate::quant::chunk_rows_for(k);
        let f = GgufFile::open(&path).expect("GGUF を開けない");
        assert!(f.embed_blocks_eligible("token_embd.weight", k, n));

        // 従来経路: 生ブロックをヒープへ写す
        let before = crate::quant::weight_memory();
        let heap_path = f
            .embed_blocks_and_linear_chunked("token_embd.weight", k, n, QuantMode::Q4_0, rows)
            .expect("heap path err")
            .expect("heap path None");
        let after_heap = crate::quant::weight_memory();
        let heap_delta = after_heap.heap_bytes.saturating_sub(before.heap_bytes);
        println!(
            "[p58] heap path: blocks {} MB (mapped={}) / 重みヒープ増分 {} MB (lm_head コピー込み)",
            heap_path.0.blocks.len() as f64 / 1e6,
            heap_path.0.blocks.is_mapped(),
            heap_delta as f64 / 1e6
        );
        assert!(!heap_path.0.blocks.is_mapped());
        drop(heap_path);

        // mmap 経路: 生ブロックはファイルのスライス (コピーなし)
        let before2 = crate::quant::weight_memory();
        let mm = f
            .embed_blocks_and_linear_chunked_mapped("token_embd.weight", k, n, QuantMode::Q4_0, rows)
            .expect("mmap path err")
            .expect("mmap path None");
        let after_mm = crate::quant::weight_memory();
        let mm_heap_delta = after_mm.heap_bytes.saturating_sub(before2.heap_bytes);
        let mm_mapped_delta = after_mm.mapped_bytes.saturating_sub(before2.mapped_bytes);
        println!(
            "[p58] mmap path: blocks {} MB (mapped={}) / 重みヒープ増分 {} MB / mmap 増分 {} MB",
            mm.0.blocks.len() as f64 / 1e6,
            mm.0.blocks.is_mapped(),
            mm_heap_delta as f64 / 1e6,
            mm_mapped_delta as f64 / 1e6
        );
        assert!(mm.0.blocks.is_mapped(), "mmap 経路が選ばれていない");
        assert_eq!(mm.0.blocks.len(), heap_path_len(&mm.0));
        println!(
            "[p58] VERDICT: token_embd のヒープ実体が {} MB 減る (数値は同一)",
            (heap_delta as f64 - mm_heap_delta as f64) / 1e6
        );
    }

    /// P58-5: 実 27B Q4_0 で「エンジンがメモリに持つ Q4_0 ブロック」が
    /// **ファイルのブロックそのものか**を測る (= 層の線形重みを mmap の
    /// スライスで置き換えられるかの判定)。
    ///
    /// 従来経路は `dequant_row` → `Q4Linear::quantize` の**再量子化**を通るので、
    /// ファイルのブロックと一致しなければ mmap 化は数値変更になる。
    ///
    /// 実行:
    ///   GGUF_PATH=/work/models/Qwen3.8-27B-Q4_0.gguf \
    ///   cargo test --release -p denno-engine --features cuda --lib -- --ignored \
    ///     --nocapture p58_file_blocks_differ_from_requant_real_gguf
    #[test]
    #[ignore]
    fn p58_file_blocks_differ_from_requant_real_gguf() {
        let path = match std::env::var("GGUF_PATH") {
            Ok(p) => std::path::PathBuf::from(p),
            Err(_) => {
                let d = std::path::PathBuf::from("/work/models/Qwen3.8-27B-Q4_0.gguf");
                if !d.exists() {
                    eprintln!("skip: GGUF_PATH 未設定かつ既定モデルが無い");
                    return;
                }
                d
            }
        };
        let f = GgufFile::open(&path).expect("GGUF を開けない");
        // 代表的な Q4_0 線形重み (層 0/3 の注意・FFN)
        let names = [
            "blk.0.attn_qkv.weight",
            "blk.0.ffn_gate.weight",
            "blk.3.attn_q.weight",
            "blk.3.ffn_up.weight",
        ];
        let mut checked = 0usize;
        let mut same_all = true;
        for name in names {
            let Some(t) = f.tensor(name) else {
                println!("[p58] {name}: 無い (skip)");
                continue;
            };
            if t.ty != GgmlType::Q4_0 {
                println!("[p58] {name}: 型 {:?} (Q4_0 でないので対象外)", t.ty);
                continue;
            }
            let k = t.dims[0] as usize;
            let n: usize = t.dims[1..].iter().product::<u64>() as usize;
            let row_bytes = (k / 32) * 18;
            let bytes = f.tensor_bytes(name).expect("tensor_bytes");
            let rows = 2usize;
            let src = &bytes[..rows * row_bytes];
            let w = crate::kquant::dequant_row(t.ty, src, rows * k);
            // 2 行ぶんだけ量子化する (テンソル全体を作らない)
            let mut re = Q4Linear::zeros(k, rows);
            re.quantize_rows_into(0, &w);
            let re_bytes = re.blocks.as_slice();
            let diff = src.iter().zip(re_bytes.iter()).filter(|(a, b)| a != b).count();
            checked += 1;
            if diff > 0 {
                same_all = false;
            }
            println!(
                "[p58] {name}: k={k} n={n} 2 行 {} B 中 {} B が再量子化で変化 ({:.1}%)",
                src.len(),
                diff,
                100.0 * diff as f64 / src.len() as f64
            );
        }
        assert!(checked > 0, "Q4_0 テンソルを 1 本も検査していない");
        if same_all {
            println!("[p58] VERDICT: ファイルのブロック == 再量子化ブロック (mmap 化しても数値不変)");
        } else {
            println!(
                "[p58] VERDICT: ファイルのブロック != 再量子化ブロック (mmap 化は数値変更になる)"
            );
        }
    }

    fn heap_path_len(bl: &EmbedBlocks) -> usize {
        bl.blocks.len()
    }

    /// P42: 実 27B Q4_0 で、生ブロック常駐 + 行復元 (`EmbedTable::Q4Rows`) が
    /// ローダのチャンク dequant (= f32 表の作り方) と **全行ビット一致**する
    /// ことを確かめる。
    ///
    /// 実行:
    ///   GGUF_PATH=/work/models/Qwen3.8-27B-Q4_0.gguf \
    ///   CARGO_TARGET_DIR=/tmp/p42-target \
    ///   cargo test --release -p denno-engine --features cuda --lib -- --ignored \
    ///     --nocapture q4_embed_rows_ondemand_matches_loader_real_gguf
    ///
    /// 環境変数: `DENNO_P42_SWEEP=0` で全行スイープを省略 (既定は実行)。
    /// mmap しない (ヘッダ + pread のみ)。常駐は Option B と同じ 715.2 MB +
    /// 1 チャンク (16.8 MB)。
    #[test]
    #[ignore]
    fn q4_embed_rows_ondemand_matches_loader_real_gguf() {
        use crate::model::qwen35::EmbedTable;
        let path = match std::env::var("GGUF_PATH") {
            Ok(p) => std::path::PathBuf::from(p),
            Err(_) => {
                let d = std::path::PathBuf::from("/work/models/Qwen3.8-27B-Q4_0.gguf");
                if !d.exists() {
                    eprintln!("skip: GGUF_PATH 未設定かつ /work/models に既定モデルが無い");
                    return;
                }
                d
            }
        };
        // メモリ規律: 8 GiB 未満なら走らせない
        match mem_available_gib() {
            Some(g) if g < 8.0 => {
                panic!("MemAvailable {g:.1} GiB < 8 GiB — 走らせない (`free -g` を確認)")
            }
            Some(g) => println!("[p42] MemAvailable {g:.2} GiB"),
            None => println!("[p42] MemAvailable 不明 (/proc/meminfo 無し) — 続行"),
        }

        let mut file = std::fs::File::open(&path).expect("GGUF を開けない");
        let file_len = file.metadata().expect("metadata").len();
        let hdr = read_header(&mut file, file_len);
        let t = hdr
            .tensor("token_embd.weight")
            .expect("token_embd.weight が無い")
            .clone();
        let k = t.dims[0] as usize;
        let n: usize = t.dims[1..].iter().product::<u64>() as usize;
        assert_eq!(t.ty, GgmlType::Q4_0, "P42 v1 は Q4_0 のみ");
        assert!(
            embed_blocks_eligible(Some(t.ty), k, n, t.nbytes),
            "前提判定が false (k={k} n={n} nbytes={})",
            t.nbytes
        );
        let row_bytes = (k / 32) * 18;
        let (start, end) = hdr.tensor_range("token_embd.weight").expect("range");
        assert_eq!(end - start, t.nbytes);
        println!(
            "[p42] k={k} n={n} row_bytes={row_bytes} raw={:.1} MB f32 table={:.1} MB",
            t.nbytes as f64 / 1e6,
            (k * n * 4) as f64 / 1e6
        );

        // 生ブロックを pread で読む (全体 map しない)。読みは行境界に整列。
        reset_peak_rss();
        let base_rss = rss_now_bytes();
        let t_read = std::time::Instant::now();
        let mut blocks = vec![0u8; n * row_bytes];
        let rows_per_read = ((64usize << 20) / row_bytes).max(1);
        let mut r0 = 0usize;
        while r0 < n {
            let rows = (n - r0).min(rows_per_read);
            let buf = p38_read_rows(
                &mut file,
                start + (r0 * row_bytes) as u64,
                row_bytes,
                rows,
            );
            blocks[r0 * row_bytes..(r0 + rows) * row_bytes].copy_from_slice(&buf);
            r0 += rows;
        }
        println!(
            "[p42] raw blocks resident {:.1} MB (pread {:.2} s, peak RSS +{:.1} MB)",
            blocks.len() as f64 / 1e6,
            t_read.elapsed().as_secs_f64(),
            delta_mb(peak_rss_bytes(), base_rss)
        );
        let emb = EmbedTable::Q4Rows {
            blocks: blocks.into(),
            k,
            n,
            row_bytes,
            ty: GgmlType::Q4_0 as u16,
        };
        // 参照側でも同じ生ブロックを読む (コピーを作らない)。
        let raw: &[u8] = match &emb {
            EmbedTable::Q4Rows { blocks, .. } => blocks,
            EmbedTable::F32(_) => unreachable!(),
        };

        // 参照: ローダ (gguf_rows_quantized_chunked_with_sink) と同じチャンクで
        // dequant した f32 表の同じ行。
        let chunk_rows = crate::quant::chunk_rows_for(k).clamp(1, n);
        let sweep_on = denno_telemetry::env_parse::bool_or(std::env::var("DENNO_P42_SWEEP").ok().as_deref(), true);
        let sample = p38_sample_rows(n, chunk_rows, 40);
        let t_cmp = std::time::Instant::now();
        let mut buf = vec![0.0f32; k];
        let mut checked = 0usize;
        let mut bad = 0usize;
        let mut first_bad: Option<(usize, usize, u32, u32)> = None;
        let mut c0 = 0usize;
        while c0 < n {
            let rows = (n - c0).min(chunk_rows);
            let w = dequant_row(
                t.ty,
                &raw[c0 * row_bytes..(c0 + rows) * row_bytes],
                rows * k,
            );
            let row_list: Vec<usize> = if sweep_on {
                (0..rows).collect()
            } else {
                sample
                    .iter()
                    .filter(|&&r| r >= c0 && r < c0 + rows)
                    .map(|&r| r - c0)
                    .collect()
            };
            for rr in row_list {
                emb.row_into(c0 + rr, &mut buf);
                let want = &w[rr * k..(rr + 1) * k];
                checked += 1;
                for (i, (a, b)) in buf.iter().zip(want.iter()).enumerate() {
                    if a.to_bits() != b.to_bits() {
                        bad += 1;
                        if first_bad.is_none() {
                            first_bad = Some((c0 + rr, i, a.to_bits(), b.to_bits()));
                        }
                        break;
                    }
                }
            }
            c0 += rows;
        }
        println!(
            "[p42] compared {checked} rows (sweep={sweep_on}, chunk_rows={chunk_rows}) in {:.2} s",
            t_cmp.elapsed().as_secs_f64()
        );
        assert_eq!(
            bad, 0,
            "行復元がローダの f32 表とビット不一致 ({bad} 行・最初 {first_bad:?})"
        );
        assert_eq!(checked, if sweep_on { n } else { sample.len() });

        // P42: 製品経路 (常駐ブロック + row_into・pread 無し) の 1 行コストを
        // CPU で実測する。GPU の KPI (ms/token) はここでは測らない。
        const BENCH_ROWS: usize = 20_000;
        let t_bench = std::time::Instant::now();
        let mut acc = 0.0f64;
        for i in 0..BENCH_ROWS {
            let r = (i * 7919) % n; // 行を散らす (キャッシュに載り切らない)
            emb.row_into(r, &mut buf);
            acc += buf[0] as f64;
        }
        let per_row_us = t_bench.elapsed().as_secs_f64() * 1e6 / BENCH_ROWS as f64;
        println!(
            "[p42] product-path row_into: {per_row_us:.3} us/row over {BENCH_ROWS} rows \
             (resident blocks, no pread; checksum {acc:.3})"
        );
        println!("[p42] VERDICT: EmbedTable::Q4Rows is BIT-IDENTICAL to the loader's f32 table ({checked} rows)");
    }

    /// P58D-FIX: `release_resident_pages` (`MADV_DONTNEED`) が実行時に成功し、
    /// 破棄後も同じバイト列が読めることを合成 GGUF で確かめる。
    ///
    /// memmap2 0.9.11 では `MADV_DONTNEED` が `Advice` に無く `UncheckedAdvice`
    /// (unsafe な `unchecked_advise`) 側にしかない。コンパイルが通るだけでは
    /// 「その syscall が実際に Ok を返す」証拠にならないので、ここで呼ぶ。
    /// あわせて advise 後の再読み出しが advise 前と 1 バイトも変わらないこと
    /// (ページキャッシュからの再フォルトで内容が保たれること) を見る。
    /// RSS は実測値を出すだけ (ページ単位の丸めで数十 KiB 揺れるため合否には
    /// 使わない)。
    #[test]
    fn release_resident_pages_advise_succeeds_and_bytes_survive() {
        let k = 4096usize;
        let n = 4096usize; // 4096/32*18*4096 = 9.4 MB を実際に触る
        let (blocks, _row_bytes) = p42_synth_blocks(k, n);
        let dir = std::env::temp_dir().join(format!("denno_p58d_madv_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.gguf");
        p42_write_gguf_q4(&path, "token_embd.weight", k, n, &blocks);

        let f = GgufFile::open(&path).expect("合成 GGUF を開けない");
        // 全ページを載せる (この時点で RSS に写像のページが乗る)
        let before = f
            .tensor_bytes("token_embd.weight")
            .expect("tensor_bytes")
            .to_vec();
        let rss_before = rss_now_bytes();
        f.release_resident_pages()
            .expect("madvise(MADV_DONTNEED) が失敗した");
        let rss_after = rss_now_bytes();
        // advise 後の再読み出し (ページキャッシュから再フォルト) が同一
        let after = f.tensor_bytes("token_embd.weight").expect("tensor_bytes");
        assert_eq!(
            before.as_slice(),
            after,
            "MADV_DONTNEED 後の再読み出しでバイト列が変わった"
        );
        if let (Some(b), Some(a)) = (rss_before, rss_after) {
            println!(
                "[p58d] touched {:.1} MB / VmRSS before {:.1} MB after {:.1} MB (drop {:.1} MB)",
                before.len() as f64 / 1e6,
                b as f64 / 1e6,
                a as f64 / 1e6,
                b.saturating_sub(a) as f64 / 1e6
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    // =====================================================================
    // task 912: 壊れた / 途中で切れた GGUF の境界検査
    //
    // 目的は「変な入力でパニックしない・必ず `Err` を返す」ことの証拠。
    // 実モデルは使わず、ヘッダをバイト列で組み立てて渡す。
    // =====================================================================

    const T912_DEFAULT_ALIGN: usize = 32;

    fn t912_u32(v: &mut Vec<u8>, x: u32) {
        v.extend_from_slice(&x.to_le_bytes());
    }

    fn t912_u64(v: &mut Vec<u8>, x: u64) {
        v.extend_from_slice(&x.to_le_bytes());
    }

    fn t912_str(v: &mut Vec<u8>, s: &str) {
        t912_u64(v, s.len() as u64);
        v.extend_from_slice(s.as_bytes());
    }

    fn t912_pad(v: &mut Vec<u8>, align: usize) {
        while v.len() % align != 0 {
            v.push(0);
        }
    }

    /// テスト用メタデータ値 (GGUF の型 id をそのまま書く)。
    #[derive(Clone, Copy)]
    enum T912Val<'a> {
        Str(&'a str),
        U32(u32),
        U64(u64),
    }

    impl T912Val<'_> {
        fn write(&self, v: &mut Vec<u8>) {
            match *self {
                T912Val::Str(s) => {
                    t912_u32(v, 8); // GT_STRING
                    t912_str(v, s);
                }
                T912Val::U32(x) => {
                    t912_u32(v, 4); // GT_U32
                    t912_u32(v, x);
                }
                T912Val::U64(x) => {
                    t912_u32(v, 10); // GT_U64
                    t912_u64(v, x);
                }
            }
        }
    }

    struct T912Tensor<'a> {
        name: &'a str,
        dims: &'a [u64],
        ty: u32,
        offset: u64,
    }

    /// 合成 GGUF をバイト列で返す。`data_len` バイトのデータ部を後ろに付ける。
    fn t912_gguf(
        version: u32,
        alignment: Option<u32>,
        kvs: &[(&str, T912Val)],
        tensors: &[T912Tensor],
        data_len: usize,
    ) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        t912_u32(&mut b, version);
        t912_u64(&mut b, tensors.len() as u64);
        let kv_extra = usize::from(alignment.is_some());
        t912_u64(&mut b, (kvs.len() + kv_extra) as u64);
        for (k, v) in kvs {
            t912_str(&mut b, k);
            v.write(&mut b);
        }
        if let Some(a) = alignment {
            t912_str(&mut b, "general.alignment");
            T912Val::U32(a).write(&mut b);
        }
        for t in tensors {
            t912_str(&mut b, t.name);
            t912_u32(&mut b, t.dims.len() as u32);
            for d in t.dims {
                t912_u64(&mut b, *d);
            }
            t912_u32(&mut b, t.ty);
            t912_u64(&mut b, t.offset);
        }
        let align = match alignment {
            Some(a) if a.is_power_of_two() && a as usize <= 4096 => a as usize,
            _ => T912_DEFAULT_ALIGN,
        };
        t912_pad(&mut b, align);
        let n = b.len();
        b.resize(n + data_len, 0);
        b
    }

    /// Q4_0 (32 要素 / 18 B) の `n` 行 × `k` 要素のバイト数。
    fn t912_q4_bytes(k: u64, n: u64) -> u64 {
        (k / 32) * 18 * n
    }

    /// テスト専用の一時ディレクトリ (drop で消す)。
    struct T912Dir(std::path::PathBuf);

    impl T912Dir {
        fn new(tag: &str) -> Self {
            use std::sync::atomic::{AtomicU32, Ordering};
            static N: AtomicU32 = AtomicU32::new(0);
            let n = N.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir().join(format!("denno_t912_{tag}_{}_{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).expect("temp dir");
            T912Dir(p)
        }

        fn write(&self, name: &str, bytes: &[u8]) -> std::path::PathBuf {
            let p = self.0.join(name);
            std::fs::write(&p, bytes).expect("write gguf");
            p
        }
    }

    impl Drop for T912Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// テスト中だけ env を立てるガード (drop で元に戻す)。
    ///
    /// ゲート (`DENNO_GGUF_VALIDATE_LAYOUT`) は `open` のたびに読むので、
    /// テストのスコープ外へ漏らさないようここで確実に戻す。
    struct EnvVar {
        key: &'static str,
        prev: Option<std::ffi::OsString>,
    }

    /// env ゲートを触るテスト同士を直列化する (env はプロセス全体で共有)。
    fn t912_env_lock() -> std::sync::MutexGuard<'static, ()> {
        static L: std::sync::Mutex<()> = std::sync::Mutex::new(());
        L.lock().unwrap_or_else(|e| e.into_inner())
    }

    impl EnvVar {
        fn set(key: &'static str, val: &str) -> Self {
            let prev = std::env::var_os(key);
            std::env::set_var(key, val);
            EnvVar { key, prev }
        }
    }

    impl Drop for EnvVar {
        fn drop(&mut self) {
            match self.prev.take() {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }

    /// 正常な合成 GGUF (2 テンソル) が実際に通ることの基準線。
    /// 以降の異常系テストはこの形を 1 バイトずつ壊して作る。
    #[test]
    fn t912_baseline_synth_gguf_parses_and_reads_bytes() {
        let dir = T912Dir::new("baseline");
        let dims = [128u64, 3];
        let nb = t912_q4_bytes(128, 3);
        let buf = t912_gguf(
            3,
            None,
            &[("general.architecture", T912Val::Str("qwen3_5"))],
            &[T912Tensor { name: "blk.0.attn_q.weight", dims: &dims, ty: 2, offset: 0 }],
            nb as usize,
        );
        let path = dir.write("t.gguf", &buf);
        let f = GgufFile::open(&path).expect("合成 GGUF を開けない");
        assert_eq!(f.version, 3);
        assert_eq!(f.alignment, 32);
        assert_eq!(f.part_count(), 1);
        assert_eq!(f.get("general.architecture").and_then(|v| v.as_str()), Some("qwen3_5"));
        let t = f.tensor("blk.0.attn_q.weight").expect("tensor");
        assert_eq!(t.nbytes, nb);
        assert_eq!(f.tensor_bytes("blk.0.attn_q.weight").expect("bytes").len(), nb as usize);
        assert_eq!(f.tensor_mapping_parts("blk.0.attn_q.weight"), Some((0, f.data_start as usize, nb as usize)));
        assert!(f.tensor_mapping("blk.0.attn_q.weight").is_some());
        f.validate_layout().expect("validate_layout");
    }

    /// ヘッダの全プレフィックス長でパースする。途中で切れた入力はすべて `Err`、
    /// パニックはしない (以前は `rd_string` の `usize` 桁溢れでスライス panic が
    /// ありえた)。
    #[test]
    fn t912_truncated_prefixes_are_clean_errors() {
        let dims = [64u64, 2];
        let buf = t912_gguf(
            3,
            None,
            &[
                ("general.architecture", T912Val::Str("qwen4exp")),
                ("qwen4exp.block_count", T912Val::U32(1)),
            ],
            &[
                T912Tensor { name: "a.weight", dims: &dims, ty: 2, offset: 0 },
                T912Tensor { name: "b.weight", dims: &dims, ty: 2, offset: 72 },
            ],
            (t912_q4_bytes(64, 2) * 2) as usize,
        );
        let full = parse_fields(&buf).expect("完全なヘッダは通る");
        assert_eq!(full.tensor_order.len(), 2);

        // ヘッダ末尾 (データ部の手前) までの全長で切る
        let header_len = full.data_start as usize;
        let mut ok = 0;
        let mut eof = 0;
        for len in 0..header_len {
            match parse_fields(&buf[..len]) {
                Ok(_) => ok += 1,
                Err(e) => {
                    assert!(!e.0.is_empty(), "len={len}: 空のエラー文字列");
                    if e.0.starts_with("EOF") {
                        eof += 1;
                    }
                }
            }
            // データ部だけを切る (ヘッダ長以上) のも混ぜる
            if len % 7 == 0 {
                let cut = header_len + len.min(buf.len() - header_len);
                match parse_fields(&buf[..cut]) {
                    Ok(_) | Err(_) => {}
                }
            }
        }
        assert!(eof > 0, "EOF エラーが 1 件も出ていない (切り詰め検出が効いていない)");
        assert!(ok < header_len, "全ての切り詰めが通ってしまった (検査が効いていない)");
    }

    /// `kv_count` / `tensor_count` に `u64::MAX` 級の値を書かれても、
    /// 事前確保で abort せず `Err` を返す。
    #[test]
    fn t912_huge_counts_rejected_without_allocation() {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        t912_u32(&mut b, 3);
        t912_u64(&mut b, u64::MAX); // tensor_count
        t912_u64(&mut b, u64::MAX); // kv_count
        let e = parse_fields(&b).err().expect("u64::MAX 件数が通った");
        assert!(e.0.starts_with("EOF"), "予期しないエラー: {}", e.0);

        // tensor_count だけ巨大
        let mut b2 = Vec::new();
        b2.extend_from_slice(b"GGUF");
        t912_u32(&mut b2, 3);
        t912_u64(&mut b2, u64::MAX / 2);
        t912_u64(&mut b2, 0);
        let e2 = parse_fields(&b2).err().expect("巨大 tensor_count が通った");
        assert!(e2.0.starts_with("EOF"), "予期しないエラー: {}", e2.0);
    }

    /// 文字列長 `u64::MAX` は `*p + len` の桁溢れを起こしていた。
    #[test]
    fn t912_string_length_overflow_is_eof_error() {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        t912_u32(&mut b, 3);
        t912_u64(&mut b, 0); // tensor_count
        t912_u64(&mut b, 1); // kv_count
        t912_u64(&mut b, u64::MAX); // key の長さ (桁溢れ)
        let e = parse_fields(&b).err().expect("長さ u64::MAX の文字列が通った");
        assert!(e.0.starts_with("EOF"), "予期しないエラー: {}", e.0);

        // usize::MAX ちょうどでも通らない
        let mut b2 = b.clone();
        b2.truncate(b2.len() - 8);
        t912_u64(&mut b2, usize::MAX as u64);
        let e2 = parse_fields(&b2).err().expect("長さ usize::MAX の文字列が通った");
        assert!(e2.0.starts_with("EOF"), "予期しないエラー: {}", e2.0);
    }

    /// 次元の積 (`u64`) の桁溢れはエラー。wrap した `nbytes` を返さない。
    #[test]
    fn t912_dimension_product_overflow_rejected() {
        let dims = [u64::MAX, 4, 2, 2];
        let buf = t912_gguf(
            3,
            None,
            &[],
            &[T912Tensor { name: "huge.weight", dims: &dims, ty: 2, offset: 0 }],
            0,
        );
        let e = parse_fields(&buf).err().expect("次元の積の桁溢れが通った");
        assert!(e.0.contains("次元の積"), "予期しないエラー: {}", e.0);

        // nbytes だけが溢れる組み合わせ (要素数の積は u64 に収まる)
        // F32 (blck 1・4 B) で ne = 2^63 → nbytes = 2^65 が溢れる
        let dims2 = [1u64 << 63];
        let buf2 = t912_gguf(
            3,
            None,
            &[],
            &[T912Tensor { name: "huge2.weight", dims: &dims2, ty: 0, offset: 0 }],
            0,
        );
        let e2 = parse_fields(&buf2).err().expect("nbytes の桁溢れが通った");
        assert!(e2.0.contains("バイト数"), "予期しないエラー: {}", e2.0);
    }

    /// `general.alignment` は 2 の冪・0 でない・上限以下。
    #[test]
    fn t912_alignment_validation() {
        let dims = [32u64, 1];
        let nb = t912_q4_bytes(32, 1) as usize;
        for bad in [0u32, 3, 24, 1 << 25] {
            let buf = t912_gguf(
                3,
                Some(bad),
                &[],
                &[T912Tensor { name: "t.weight", dims: &dims, ty: 2, offset: 0 }],
                nb,
            );
            let e = parse_fields(&buf).err().expect(&format!("alignment={bad} が通った"));
            assert!(e.0.contains("alignment"), "alignment={bad} のエラー: {}", e.0);
        }
        // 正常値は通る (バッファ側もその alignment で詰めてある)
        for ok in [1u32, 32, 64] {
            let buf = t912_gguf(
                3,
                Some(ok),
                &[],
                &[T912Tensor { name: "t.weight", dims: &dims, ty: 2, offset: 0 }],
                nb,
            );
            let pf = parse_fields(&buf).expect("正しい alignment が落ちた");
            assert_eq!(pf.alignment, ok as u64);
            assert_eq!(pf.data_start % ok as u64, 0, "data_start が alignment に整列していない");
        }
    }

    /// 単一ファイル内のテンソル名重複は破損 (split のパート間重複と同じ規則)。
    #[test]
    fn t912_duplicate_tensor_names_rejected() {
        let dims = [32u64, 1];
        let nb = t912_q4_bytes(32, 1) as usize;
        let buf = t912_gguf(
            3,
            None,
            &[],
            &[
                T912Tensor { name: "dup.weight", dims: &dims, ty: 2, offset: 0 },
                T912Tensor { name: "dup.weight", dims: &dims, ty: 2, offset: 32 },
            ],
            2 * nb,
        );
        let e = parse_fields(&buf).err().expect("テンソル名重複が通った");
        assert!(e.0.contains("重複"), "予期しないエラー: {}", e.0);
    }

    /// version と magic、未対応の型 id、未対応のメタデータ型。
    #[test]
    fn t912_version_magic_and_type_ids() {
        let dims = [32u64, 1];
        let nb = t912_q4_bytes(32, 1) as usize;
        for v in [0u32, 1, 4, u32::MAX] {
            let buf = t912_gguf(
                v,
                None,
                &[],
                &[T912Tensor { name: "t.weight", dims: &dims, ty: 2, offset: 0 }],
                nb,
            );
            let e = parse_fields(&buf).err().expect(&format!("v{v} が通った"));
            assert!(e.0.contains("未対応"), "v{v} のエラー: {}", e.0);
        }
        // v2 は通る
        for v in [2u32, 3] {
            let buf = t912_gguf(
                v,
                None,
                &[],
                &[T912Tensor { name: "t.weight", dims: &dims, ty: 2, offset: 0 }],
                nb,
            );
            parse_fields(&buf).expect("v2/v3 が落ちた");
        }

        let mut bad_magic = t912_gguf(
            3,
            None,
            &[],
            &[T912Tensor { name: "t.weight", dims: &dims, ty: 2, offset: 0 }],
            nb,
        );
        bad_magic[0] = b'X';
        let e = parse_fields(&bad_magic).err().expect("bad magic が通った");
        assert!(e.0.contains("bad magic"), "予期しないエラー: {}", e.0);

        // 型 id 999
        let buf = t912_gguf(
            3,
            None,
            &[],
            &[T912Tensor { name: "t.weight", dims: &dims, ty: 999, offset: 0 }],
            nb,
        );
        let e = parse_fields(&buf).err().expect("未知の型 id が通った");
        assert!(e.0.contains("型 id"), "予期しないエラー: {}", e.0);

        // n_dims = 5
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        t912_u32(&mut b, 3);
        t912_u64(&mut b, 1);
        t912_u64(&mut b, 0);
        t912_str(&mut b, "t.weight");
        t912_u32(&mut b, 5);
        for _ in 0..5 {
            t912_u64(&mut b, 2);
        }
        t912_u32(&mut b, 2);
        t912_u64(&mut b, 0);
        let e = parse_fields(&b).err().expect("n_dims=5 が通った");
        assert!(e.0.contains("n_dims"), "予期しないエラー: {}", e.0);

        // 未知のメタデータ型 (id 99)
        let mut b2 = Vec::new();
        b2.extend_from_slice(b"GGUF");
        t912_u32(&mut b2, 3);
        t912_u64(&mut b2, 0);
        t912_u64(&mut b2, 1);
        t912_str(&mut b2, "k");
        t912_u32(&mut b2, 99);
        let e = parse_fields(&b2).err().expect("未知のメタデータ型が通った");
        assert!(e.0.contains("メタデータ型"), "予期しないエラー: {}", e.0);
    }

    /// 決定的な擬似乱数でヘッダを 1 バイトずつ壊す。`Ok` でも `Err` でもよいが、
    /// パニックしてはいけない (両方の結果が出ることも確かめる)。
    #[test]
    fn t912_byte_mutation_fuzz_never_panics() {
        let dims = [64u64, 2];
        let base = t912_gguf(
            3,
            Some(32),
            &[
                ("general.architecture", T912Val::Str("qwen4exp")),
                ("qwen4exp.block_count", T912Val::U32(2)),
                ("qwen4exp.x", T912Val::U64(u64::MAX)),
            ],
            &[
                T912Tensor { name: "blk.0.a.weight", dims: &dims, ty: 2, offset: 0 },
                T912Tensor { name: "blk.1.b.weight", dims: &dims, ty: 8, offset: 144 },
            ],
            (t912_q4_bytes(64, 2) * 2) as usize,
        );
        parse_fields(&base).expect("基準の合成 GGUF が通らない");

        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut ok = 0usize;
        let mut err = 0usize;
        const ITERS: usize = 4000;
        for _ in 0..ITERS {
            let mut b = base.clone();
            let mutations = 1 + (next() % 4) as usize;
            for _ in 0..mutations {
                let i = (next() as usize) % b.len();
                // 8 割は 1 バイト書き換え、2 割は u64 幅の極端値
                if next() % 10 < 8 {
                    b[i] = (next() & 0xff) as u8;
                } else {
                    let i = i.min(b.len().saturating_sub(8));
                    let v = if next() % 2 == 0 { u64::MAX } else { 1u64 << 62 };
                    let n = 8.min(b.len() - i);
                    b[i..i + n].copy_from_slice(&v.to_le_bytes()[..n]);
                }
            }
            // 3 割はランダム長に切り詰める
            if next() % 10 < 3 {
                let n = (next() as usize) % b.len();
                b.truncate(n);
            }
            match parse_fields(&b) {
                Ok(_) => ok += 1,
                Err(e) => {
                    assert!(!e.0.is_empty(), "空のエラー文字列");
                    err += 1;
                }
            }
        }
        println!("[t912] mutation fuzz: {ITERS} 回で Ok {ok} / Err {err}");
        assert!(err > 0, "壊した入力が 1 件もエラーにならなかった");
        assert!(ok > 0, "健全な入力が 1 件も通らなかった (fuzz が効いていない)");
    }

    /// 途中で切れた実ファイルは `validate_layout` で `Err` (遅延エラーにしない)。
    /// env ゲート `DENNO_GGUF_VALIDATE_LAYOUT` の挙動もここで確かめる。
    #[test]
    fn t912_open_truncated_data_is_error() {
        let _lock = t912_env_lock();
        assert!(!layout_validation_enabled(), "既定が off でない");
        let dir = T912Dir::new("trunc");
        let dims = [64u64, 4];
        let nb = t912_q4_bytes(64, 4) as usize;
        let buf = t912_gguf(
            3,
            None,
            &[],
            &[T912Tensor { name: "t.weight", dims: &dims, ty: 2, offset: 0 }],
            nb,
        );
        // データ部を 10 B 削る
        let path = dir.write("trunc.gguf", &buf[..buf.len() - 10]);
        // 既定 (ゲート off) では open は通り、validate_layout が Err
        let f = GgufFile::open(&path).expect("ゲート off の open が落ちた");
        let e = f.validate_layout().err().expect("データ欠けが validate_layout を通過した");
        assert!(e.0.contains("ファイル終端"), "予期しないエラー: {}", e.0);
        let e2 = f.tensor_bytes("t.weight").err().expect("tensor_bytes が欠けを通した");
        assert!(e2.0.contains("ファイル終端"), "予期しないエラー: {}", e2.0);
        assert!(f.tensor_mapping_parts("t.weight").is_none());

        // ゲート on なら open 自体が Err
        let _g = EnvVar::set("DENNO_GGUF_VALIDATE_LAYOUT", "1");
        let e3 = GgufFile::open(&path).err().expect("ゲート on で open が通った");
        assert!(e3.0.contains("ファイル終端"), "予期しないエラー: {}", e3.0);
        // 完全なファイルはゲート on でも開ける (基準線)
        let ok = dir.write("ok.gguf", &buf);
        GgufFile::open(&ok).expect("完全なファイルが開けない");
    }

    /// env ゲートの on/off (値 `0` は明示的な切り戻し)。
    #[test]
    fn t912_validate_layout_env_gate() {
        let _lock = t912_env_lock();
        assert!(!layout_validation_enabled(), "既定が off でない");
        {
            let _g = EnvVar::set("DENNO_GGUF_VALIDATE_LAYOUT", "1");
            assert!(layout_validation_enabled());
        }
        {
            let _g = EnvVar::set("DENNO_GGUF_VALIDATE_LAYOUT", "0");
            assert!(!layout_validation_enabled(), "=0 が off になっていない");
        }
        assert!(!layout_validation_enabled());
    }

    /// テンソルの offset が巨大な値だと `data_start + offset` が桁溢れする。
    /// `open` と `tensor_bytes` の両方がパニックせず `Err` を返す。
    #[test]
    fn t912_tensor_offset_overflow_is_error() {
        // `DENNO_GGUF_VALIDATE_LAYOUT` を立てるテストと同時に走ると、ゲート off の
        // 前提 (`open` が通る) が崩れる。env はプロセス全体なので直列化する。
        let _lock = t912_env_lock();
        let dir = T912Dir::new("off");
        let dims = [64u64, 1];
        let nb = t912_q4_bytes(64, 1) as usize;
        for off in [u64::MAX, u64::MAX - 4, 1u64 << 63] {
            let buf = t912_gguf(
                3,
                None,
                &[],
                &[T912Tensor { name: "t.weight", dims: &dims, ty: 2, offset: off }],
                nb,
            );
            // ヘッダだけのパースは通る (ファイル長を知らないため)
            let hdr = GgufHeader::parse(&buf).expect("ヘッダだけのパースが落ちた");
            // `u64::MAX` 級はヘッダ側の `tensor_range` でも桁溢れになる。
            // `1<<63` は加算自体は溢れないのでファイル長でしか弾けない。
            if off >= u64::MAX - 4 {
                let e = hdr
                    .tensor_range("t.weight")
                    .err()
                    .expect("tensor_range の桁溢れが通った");
                assert!(e.0.contains("桁溢れ"), "offset={off} のエラー: {}", e.0);
            } else {
                let r = hdr.tensor_range("t.weight").expect("1<<63 の範囲計算が落ちた");
                assert!(r.1 > r.0);
            }

            let path = dir.write("off.gguf", &buf);
            // 既定 (ゲート off) の open は通るが、範囲検査は必ず Err
            let f = GgufFile::open(&path).expect("ゲート off の open が落ちた");
            let e2 = f
                .validate_layout()
                .err()
                .expect("offset 巨大の GGUF が validate_layout を通過した");
            assert!(
                e2.0.contains("桁溢れ") || e2.0.contains("ファイル終端"),
                "offset={off} の validate_layout エラー: {}",
                e2.0
            );
            let e3 = f
                .tensor_bytes("t.weight")
                .err()
                .expect("tensor_bytes が巨大 offset を通した");
            assert!(
                e3.0.contains("桁溢れ") || e3.0.contains("ファイル終端"),
                "offset={off} の tensor_bytes エラー: {}",
                e3.0
            );
        }
    }

    // ---- split GGUF の境界検査 ----

    /// 1 パートぶんの合成 split シェード。
    fn t912_shard(
        no: u64,
        count: u64,
        total: Option<u64>,
        kvs: &[(&str, T912Val)],
        tensors: &[T912Tensor],
        data_len: usize,
    ) -> Vec<u8> {
        let mut all: Vec<(&str, T912Val)> = Vec::new();
        all.push(("split.no", T912Val::U64(no)));
        all.push(("split.count", T912Val::U64(count)));
        if let Some(t) = total {
            all.push(("split.tensors.count", T912Val::U64(t)));
        }
        all.extend_from_slice(kvs);
        t912_gguf(3, None, &all, tensors, data_len)
    }

    /// 正常な 3 分割 (2 + 1 テンソル) が 1 つの表にまとまり、`tensor_bytes` が
    /// 各パートから正しいバイト列を返す。
    #[test]
    fn t912_split_baseline_ok() {
        // P4264: env ゲートを立てる他のテストと同時に走ると、`open_split` の
        // 自動 validate_layout が有効になり、下の重複オフセットが弾かれる。
        // env はプロセス全体なので直列化する (t912_env_lock の規約)。
        let _lock = t912_env_lock();
        let dir = T912Dir::new("split_ok");
        let dims = [64u64, 1];
        let nb = t912_q4_bytes(64, 1) as usize;
        // パート 0: 2 テンソル (offset 0, nb)。Q4_0 64 要素 = 36 B なので
        // 2 本目は 32 ではなく nb から始める (32 は 4 B 重なり、validate_layout が拒否する)。
        let mut s0 = t912_shard(
            0,
            2,
            Some(3),
            &[("general.architecture", T912Val::Str("qwen4exp"))],
            &[
                T912Tensor { name: "a.weight", dims: &dims, ty: 2, offset: 0 },
                T912Tensor { name: "b.weight", dims: &dims, ty: 2, offset: nb as u64 },
            ],
            2 * nb,
        );
        let mut s1 = t912_shard(
            1,
            2,
            Some(3),
            &[],
            &[T912Tensor { name: "c.weight", dims: &dims, ty: 2, offset: 0 }],
            nb,
        );
        // 各パートのデータ部を識別できるよう、データ中身を no で埋める
        let d0 = parse_fields(&s0).expect("shard0 header").data_start as usize;
        let d1 = parse_fields(&s1).expect("shard1 header").data_start as usize;
        for b in &mut s0[d0..] {
            *b = 0x11;
        }
        for b in &mut s1[d1..] {
            *b = 0x22;
        }
        let p0 = dir.write("m-00001-of-00002.gguf", &s0);
        let p1 = dir.write("m-00002-of-00002.gguf", &s1);

        let f = GgufFile::open_split(&[p0, p1]).expect("正常な split が開けない");
        assert_eq!(f.part_count(), 2);
        assert_eq!(f.tensor_order.len(), 3);
        assert_eq!(f.get("general.architecture").and_then(|v| v.as_str()), Some("qwen4exp"));
        assert!(!f.tensor_bytes("a.weight").expect("a").iter().any(|&b| b != 0x11));
        assert!(!f.tensor_bytes("c.weight").expect("c").iter().any(|&b| b != 0x22));
        assert_eq!(f.tensor("c.weight").expect("c").file, 1);
        assert!(f.tensor_mapping("c.weight").is_none(), "パート 1 のテンソルに tensor_mapping が返った");
        assert!(f.tensor_mapping_parts("c.weight").is_some());
        // 逆順に渡しても split.no で並ぶ
        let p0b = dir.write("m-00001-of-00002.gguf", &s0);
        let p1b = dir.write("m-00002-of-00002.gguf", &s1);
        let f2 = GgufFile::open_split(&[p1b, p0b]).expect("逆順の split が開けない");
        assert_eq!(f2.tensor_order, f.tensor_order);
        // パス 1 本は単一ファイル経路へ落ちる
        let single = dir.write("single.gguf", &t912_gguf(3, None, &[], &[T912Tensor { name: "s.weight", dims: &dims, ty: 2, offset: 0 }], nb));
        let f3 = GgufFile::open_split(&[single]).expect("1 本の open_split");
        assert_eq!(f3.part_count(), 1);
        // 空は Err
        assert!(GgufFile::open_split(&[]).is_err());
    }

    /// split の整合性検査 (欠番・件数不一致・ヘッダ欠け・名前重複・全体数不一致)。
    #[test]
    fn t912_split_rejects_broken_layouts() {
        let dir = T912Dir::new("split_bad");
        let dims = [64u64, 1];
        let nb = t912_q4_bytes(64, 1) as usize;
        let t = |name: &'static str| T912Tensor { name, dims: &dims, ty: 2, offset: 0 };

        // 欠番 (0 と 2)
        let a = dir.write("a1.gguf", &t912_shard(0, 2, Some(2), &[], &[t("a.weight")], nb));
        let b = dir.write("a2.gguf", &t912_shard(2, 2, Some(2), &[], &[t("b.weight")], nb));
        let e = GgufFile::open_split(&[a, b]).err().expect("欠番が通った");
        assert!(e.0.contains("連番"), "予期しないエラー: {}", e.0);

        // split.count が渡したパート数と違う
        let a = dir.write("b1.gguf", &t912_shard(0, 3, Some(2), &[], &[t("a.weight")], nb));
        let b = dir.write("b2.gguf", &t912_shard(1, 3, Some(2), &[], &[t("b.weight")], nb));
        let e = GgufFile::open_split(&[a, b]).err().expect("count 不一致が通った");
        assert!(e.0.contains("split.count"), "予期しないエラー: {}", e.0);

        // split.no / split.count が無い
        let a = dir.write("c1.gguf", &t912_gguf(3, None, &[], &[t("a.weight")], nb));
        let b = dir.write("c2.gguf", &t912_shard(1, 2, Some(2), &[], &[t("b.weight")], nb));
        let e = GgufFile::open_split(&[a, b]).err().expect("split.no 無しが通った");
        assert!(e.0.contains("split.no"), "予期しないエラー: {}", e.0);

        // パート間でテンソル名が重複
        let a = dir.write("d1.gguf", &t912_shard(0, 2, Some(2), &[], &[t("same.weight")], nb));
        let b = dir.write("d2.gguf", &t912_shard(1, 2, Some(2), &[], &[t("same.weight")], nb));
        let e = GgufFile::open_split(&[a, b]).err().expect("split 間の名前重複が通った");
        assert!(e.0.contains("重複"), "予期しないエラー: {}", e.0);

        // split.tensors.count が実際と違う
        let a = dir.write("e1.gguf", &t912_shard(0, 2, Some(99), &[], &[t("a.weight")], nb));
        let b = dir.write("e2.gguf", &t912_shard(1, 2, Some(99), &[], &[t("b.weight")], nb));
        let e = GgufFile::open_split(&[a, b]).err().expect("tensors.count 不一致が通った");
        assert!(e.0.contains("split.tensors.count"), "予期しないエラー: {}", e.0);

        // パート間で split.tensors.count が食い違う
        let a = dir.write("f1.gguf", &t912_shard(0, 2, Some(2), &[], &[t("a.weight")], nb));
        let b = dir.write("f2.gguf", &t912_shard(1, 2, Some(3), &[], &[t("b.weight")], nb));
        let e = GgufFile::open_split(&[a, b]).err().expect("tensors.count 食い違いが通った");
        assert!(e.0.contains("食い違う"), "予期しないエラー: {}", e.0);
    }

    /// split のうち 1 パートだけデータが途中で切れている場合、
    /// `open_split` が `Err` を返す (パートごとのファイル長で検査している証拠)。
    #[test]
    fn t912_split_part_beyond_file_end_is_error() {
        let dir = T912Dir::new("split_eof");
        let dims = [64u64, 2];
        let nb = t912_q4_bytes(64, 2) as usize;
        let s0 = t912_shard(
            0,
            2,
            Some(2),
            &[],
            &[T912Tensor { name: "a.weight", dims: &dims, ty: 2, offset: 0 }],
            nb,
        );
        // パート 1 はデータを 8 B 削る
        let mut s1 = t912_shard(
            1,
            2,
            Some(2),
            &[],
            &[T912Tensor { name: "b.weight", dims: &dims, ty: 2, offset: 0 }],
            nb,
        );
        s1.truncate(s1.len() - 8);
        let p0 = dir.write("g1.gguf", &s0);
        let p1 = dir.write("g2.gguf", &s1);
        let f = GgufFile::open_split(&[p0, p1]).expect("ゲート off の open_split が落ちた");
        let e = f
            .validate_layout()
            .err()
            .expect("データ欠けのパートが validate_layout を通過した");
        assert!(e.0.contains("ファイル終端"), "予期しないエラー: {}", e.0);
        // ゲート on なら open_split 自体が Err
        let _lock = t912_env_lock();
        let _g = EnvVar::set("DENNO_GGUF_VALIDATE_LAYOUT", "1");
        let e_gate = GgufFile::open_split(&[dir.write("g1b.gguf", &s0), dir.write("g2b.gguf", &s1)])
            .err()
            .expect("ゲート on で open_split が通った");
        assert!(e_gate.0.contains("ファイル終端"), "予期しないエラー: {}", e_gate.0);
        drop(_g);

        // offset がそのパートのファイル長を超える場合も Err
        let s0 = t912_shard(
            0,
            2,
            Some(2),
            &[],
            &[T912Tensor { name: "a.weight", dims: &dims, ty: 2, offset: 1 << 40 }],
            nb,
        );
        let s1 = t912_shard(
            1,
            2,
            Some(2),
            &[],
            &[T912Tensor { name: "b.weight", dims: &dims, ty: 2, offset: 0 }],
            nb,
        );
        let p0 = dir.write("h1.gguf", &s0);
        let p1 = dir.write("h2.gguf", &s1);
        let f = GgufFile::open_split(&[p0, p1]).expect("ゲート off の open_split が落ちた");
        let e = f
            .validate_layout()
            .err()
            .expect("offset 超過のパートが validate_layout を通過した");
        assert!(e.0.contains("ファイル終端"), "予期しないエラー: {}", e.0);
    }

    // ---- P1622: 3-4 分割のシャード境界ルックアップと madvise ゲート ----

    /// P1622: 4 分割で、各パートの先頭 (offset 0) と末尾 (ファイル終端ちょうど) の
    /// テンソルが、正しいパート・パート内絶対範囲・バイト列に解決される。
    /// パートごとにヘッダ長 (= `data_start`) が違うので、offset の基準が
    /// パート 0 の `data_start` に固定されていないことも同時に見る。
    #[test]
    fn t1622_split_four_shards_boundary_lookups() {
        let dir = T912Dir::new("p1622_boundary");
        let dims = [64u64, 1];
        let nb = t912_q4_bytes(64, 1) as usize;
        assert_eq!(nb, 36, "Q4_0 2 ブロック × 18 B の前提が崩れた");
        let names = ["s0", "s1", "s2", "s3"];
        let offsets = [0u64, nb as u64];
        // パートごとに違うメタデータを足して data_start をずらす。
        // パート 1 はパート 0 と同じキーに別の値を持つ (パート 0 が優先されること)。
        let extra: [&[(&str, T912Val<'static>)]; 4] = [
            &[("general.architecture", T912Val::Str("qwen4exp"))],
            &[
                ("general.architecture", T912Val::Str("other")),
                ("shard.only.one", T912Val::Str("x")),
            ],
            &[("only.in.shard2", T912Val::U32(7))],
            &[],
        ];
        let mut blobs: Vec<Vec<u8>> = Vec::new();
        let mut data_starts: Vec<usize> = Vec::new();
        let mut paths: Vec<std::path::PathBuf> = Vec::new();
        for (i, name) in names.iter().enumerate() {
            let ta = format!("{name}.a");
            let tb = format!("{name}.b");
            let mut bytes = t912_shard(
                i as u64,
                4,
                Some(8),
                extra[i],
                &[
                    T912Tensor { name: &ta, dims: &dims, ty: 2, offset: offsets[0] },
                    T912Tensor { name: &tb, dims: &dims, ty: 2, offset: offsets[1] },
                ],
                2 * nb,
            );
            let ds = parse_fields(&bytes).expect("shard ヘッダ").data_start as usize;
            data_starts.push(ds);
            // パート識別用の埋め草 (0x10 + パート番号)
            for b in &mut bytes[ds..] {
                *b = 0x10 + i as u8;
            }
            paths.push(dir.write(&format!("m-{:05}-of-{:05}.gguf", i + 1, 4), &bytes));
            blobs.push(bytes);
        }
        // ヘッダ長が全部同じだと「パートごとの data_start」を見る意味が無い
        let mut sorted = data_starts.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), 4, "data_start がパート間で同じ: {data_starts:?}");

        // 渡す順は split.no と無関係 (2, 0, 3, 1)
        let order = [2usize, 0, 3, 1];
        let passed: Vec<std::path::PathBuf> = order.iter().map(|&i| paths[i].clone()).collect();
        let f = GgufFile::open_split(&passed).expect("4 分割が開けない");
        assert_eq!(f.part_count(), 4);
        let expect: Vec<String> = names
            .iter()
            .flat_map(|n| [format!("{n}.a"), format!("{n}.b")])
            .collect();
        assert_eq!(f.tensor_order, expect, "tensor_order が split.no 昇順の連結でない");

        for (i, name) in names.iter().enumerate() {
            for (suffix, oi) in [("a", 0usize), ("b", 1usize)] {
                let t = format!("{name}.{suffix}");
                let info = f.tensor(&t).expect("テンソルが無い");
                assert_eq!(info.file, i, "{t}: パート番号が違う");
                assert_eq!(info.offset, offsets[oi], "{t}: offset が違う");
                assert_eq!(info.nbytes, nb as u64, "{t}: nbytes が違う");
                let (file, start, len) = f.tensor_mapping_parts(&t).expect("mapping_parts");
                assert_eq!(file, i, "{t}: mapping_parts のパートが違う");
                assert_eq!(
                    start,
                    data_starts[i] + offsets[oi] as usize,
                    "{t}: パート {i} の data_start 基準でない"
                );
                assert_eq!(len, nb);
                let bytes = f.tensor_bytes(&t).expect("tensor_bytes");
                assert_eq!(bytes.len(), nb);
                assert!(
                    bytes.iter().all(|&b| b == 0x10 + i as u8),
                    "{t}: パート {i} 以外のバイト列が返った"
                );
                if i == 0 {
                    assert_eq!(f.tensor_mapping(&t), Some((start, nb)));
                } else {
                    assert!(
                        f.tensor_mapping(&t).is_none(),
                        "{t}: パート {i} に単一ファイル用 tensor_mapping が返った"
                    );
                }
            }
            // 末尾テンソルはパートのファイル終端ちょうどで終わる
            assert_eq!(
                data_starts[i] + 2 * nb,
                blobs[i].len(),
                "パート {i} の末尾がファイル終端と一致しない (fixture の前提)"
            );
        }

        // メタデータはパート 0 が正、他パートにしか無いキーだけ補う
        assert_eq!(
            f.get("general.architecture").and_then(|v| v.as_str()),
            Some("qwen4exp"),
            "パート 0 のメタデータが優先されていない"
        );
        assert_eq!(f.get("only.in.shard2").and_then(|v| v.as_u64()), Some(7));
        assert_eq!(f.get("shard.only.one").and_then(|v| v.as_str()), Some("x"));

        // パート単位のアクセサ
        for (i, path) in paths.iter().enumerate() {
            assert_eq!(f.path_at(i), Some(path.as_path()), "パート {i} のパスが違う");
            let m = f.mmap_handle_at(i).expect("mmap_handle_at");
            assert_eq!(m.len(), blobs[i].len(), "パート {i} の mmap 長が違う");
        }
        assert!(f.path_at(4).is_none());
        assert!(f.mmap_handle_at(4).is_none());
        f.validate_layout().expect("4 分割のレイアウトが不正と判定された");
    }

    /// P1622: `madvise` ヒントは既定 off で完全に不活性、ゲート on でも
    /// 内容を変えない。未知の値と範囲外はゲートに関係なく `Err`。
    #[test]
    fn t1622_madvise_hint_gate_default_off_and_opt_in() {
        let _lock = t912_env_lock();
        let dir = T912Dir::new("p1622_madv");
        let dims = [64u64, 2];
        let nb = t912_q4_bytes(64, 2) as usize;
        let mut paths: Vec<std::path::PathBuf> = Vec::new();
        for i in 0..3u64 {
            let t = format!("p{i}.weight");
            let mut bytes = t912_shard(
                i,
                3,
                Some(3),
                &[],
                &[T912Tensor { name: &t, dims: &dims, ty: 2, offset: 0 }],
                nb,
            );
            let ds = parse_fields(&bytes).expect("shard ヘッダ").data_start as usize;
            for b in &mut bytes[ds..] {
                *b = 0x40 + i as u8;
            }
            paths.push(dir.write(&format!("h-{:05}-of-{:05}.gguf", i + 1, 3), &bytes));
        }
        let f = GgufFile::open_split(&paths).expect("3 分割が開けない");
        let prev = std::env::var_os("DENNO_GGUF_MADV_HINT");

        // 既定 (未設定): syscall を出さず Ok、内容も不変
        std::env::remove_var("DENNO_GGUF_MADV_HINT");
        for i in 0..3 {
            f.advise_read_hint(i).expect("既定 off の advise_read_hint が失敗");
        }
        for name in &f.tensor_order {
            f.advise_tensor_read_hint(name).expect("既定 off の tensor hint が失敗");
        }
        assert_eq!(f.tensor_bytes("p1.weight").expect("bytes")[0], 0x41);
        // 範囲外のパート / 未知のテンソルは既定でも Err
        assert!(f.advise_read_hint(3).is_err(), "範囲外パートが通った");
        assert!(
            f.advise_tensor_read_hint("no.such.weight").is_err(),
            "未知のテンソルが通った"
        );

        for mode in ["willneed", "sequential"] {
            let _g = EnvVar::set("DENNO_GGUF_MADV_HINT", mode);
            for i in 0..3 {
                f.advise_read_hint(i)
                    .unwrap_or_else(|e| panic!("{mode} のパート {i} hint: {}", e.0));
            }
            for name in &f.tensor_order {
                f.advise_tensor_read_hint(name)
                    .unwrap_or_else(|e| panic!("{mode} の {name} hint: {}", e.0));
            }
            // 助言は読み取り専用写像への助言なので内容は変わらない
            for (i, name) in ["p0.weight", "p1.weight", "p2.weight"].iter().enumerate() {
                let b = f.tensor_bytes(name).expect("bytes");
                assert!(
                    b.iter().all(|&x| x == 0x40 + i as u8),
                    "{mode} の助言後に {name} の内容が変わった"
                );
            }
        }

        // 未知の値は黙って無視せず Err
        {
            let _g = EnvVar::set("DENNO_GGUF_MADV_HINT", "bogus");
            let e = f.advise_read_hint(0).err().expect("未知のモードが通った");
            assert!(e.0.contains("DENNO_GGUF_MADV_HINT"), "予期しないエラー: {}", e.0);
            let e = f
                .advise_tensor_read_hint("p0.weight")
                .err()
                .expect("未知のモードが通った");
            assert!(e.0.contains("DENNO_GGUF_MADV_HINT"), "予期しないエラー: {}", e.0);
        }

        // 元の env へ戻す (EnvVar の drop でも戻るが、明示的に揃える)
        match prev {
            Some(v) => std::env::set_var("DENNO_GGUF_MADV_HINT", v),
            None => std::env::remove_var("DENNO_GGUF_MADV_HINT"),
        }
    }
}
