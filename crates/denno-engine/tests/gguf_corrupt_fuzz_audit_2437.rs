//! Task 2437: `gguf.rs` の敵対的ヘッダ (巨大文字列長・ネスト配列・巨大件数・
//! 重なり offset・不正 UTF-8 キー) の監査と不変条件の固定。
//!
//! 対象は公開 API (`GgufHeader::parse` / `GgufFile::open` /
//! `GgufFile::tensor_bytes` / `GgufFile::validate_layout`) のみ。
//!
//! - どの入力でも **パニックしない** (プロセス abort もしない)
//! - 宣言数を信じた過剰確保をしない (集計アロケータでピーク増分を測る)
//! - 壊れた入力は `Err`、境界ちょうどの入力は `Ok`
//!
//! すべて CPU のみ。テストは `serial()` で直列化する (確保量の計測が
//! プロセス全体で共有のため)。

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use denno_engine::gguf::{GgufFile, GgufHeader};

const GT_U8: u32 = 0;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;
const GT_U64: u32 = 10;

// ===== 割り当て量の監視 =====

struct CountingAlloc;

static CUR: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn note_alloc(bytes: usize) {
    let now = CUR.fetch_add(bytes, Ordering::SeqCst) + bytes;
    PEAK.fetch_max(now, Ordering::SeqCst);
}

unsafe impl std::alloc::GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        let p = std::alloc::System.alloc(layout);
        if !p.is_null() {
            note_alloc(layout.size());
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        CUR.fetch_sub(layout.size(), Ordering::SeqCst);
        std::alloc::System.dealloc(ptr, layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, old: std::alloc::Layout, new_size: usize) -> *mut u8 {
        let p = std::alloc::System.realloc(ptr, old, new_size);
        if !p.is_null() {
            CUR.fetch_sub(old.size(), Ordering::SeqCst);
            note_alloc(new_size);
        }
        p
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn measure_peak_growth(f: impl FnOnce()) -> usize {
    let base = CUR.load(Ordering::SeqCst);
    PEAK.store(base, Ordering::SeqCst);
    f();
    PEAK.swap(base, Ordering::SeqCst).saturating_sub(base)
}

fn serial() -> MutexGuard<'static, ()> {
    static L: Mutex<()> = Mutex::new(());
    L.lock().unwrap_or_else(|e| e.into_inner())
}

// ===== 一時ディレクトリ =====

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        use std::sync::atomic::AtomicU32;
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("denno_2437_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("temp dir");
        TempDir(p)
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, bytes).expect("write gguf");
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// ===== 合成 GGUF =====

fn u32b(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}

fn u64b(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}

/// 生バイトのキー/名前 (不正 UTF-8 を作れるように `&[u8]` を受ける)。
fn raw_str(v: &mut Vec<u8>, s: &[u8]) {
    u64b(v, s.len() as u64);
    v.extend_from_slice(s);
}

#[derive(Clone)]
enum Val<'a> {
    Str(&'a str),
    /// GT_STRING を宣言し、長さだけ書いて中身を書かない。
    StrDeclared(u64),
    U64(u64),
    /// GT_ARRAY (要素型 u8)。`declared` は実データ長と一致しなくてよい。
    ArrU8 {
        declared: u64,
        data: &'a [u8],
    },
    /// GT_ARRAY (要素型は任意 id)。
    ArrRaw {
        elem_ty: u32,
        declared: u64,
    },
}

impl Val<'_> {
    fn write(&self, v: &mut Vec<u8>) {
        match *self {
            Val::Str(s) => {
                u32b(v, GT_STRING);
                raw_str(v, s.as_bytes());
            }
            Val::StrDeclared(n) => {
                u32b(v, GT_STRING);
                u64b(v, n);
            }
            Val::U64(x) => {
                u32b(v, GT_U64);
                u64b(v, x);
            }
            Val::ArrU8 { declared, data } => {
                u32b(v, GT_ARRAY);
                u32b(v, GT_U8);
                u64b(v, declared);
                v.extend_from_slice(data);
            }
            Val::ArrRaw { elem_ty, declared } => {
                u32b(v, GT_ARRAY);
                u32b(v, elem_ty);
                u64b(v, declared);
            }
        }
    }
}

struct TensorSpec<'a> {
    name: &'a [u8],
    dims: &'a [u64],
    ty: u32,
    offset: u64,
}

const DEFAULT_ALIGN: usize = 32;

/// ヘッダ + `data_len` バイトのデータ部。データ部は 0 で埋める。
fn synth(
    version: u32,
    alignment: Option<u64>,
    kvs: &[(&[u8], Val)],
    tensors: &[TensorSpec],
    data_len: usize,
) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    u32b(&mut b, version);
    u64b(&mut b, tensors.len() as u64);
    u64b(
        &mut b,
        (kvs.len() + usize::from(alignment.is_some())) as u64,
    );
    for (k, val) in kvs {
        raw_str(&mut b, k);
        val.write(&mut b);
    }
    if let Some(a) = alignment {
        raw_str(&mut b, b"general.alignment");
        Val::U64(a).write(&mut b);
    }
    for t in tensors {
        raw_str(&mut b, t.name);
        u32b(&mut b, t.dims.len() as u32);
        for d in t.dims {
            u64b(&mut b, *d);
        }
        u32b(&mut b, t.ty);
        u64b(&mut b, t.offset);
    }
    let align = match alignment {
        Some(a) if a.is_power_of_two() && a <= 65536 => a as usize,
        _ => DEFAULT_ALIGN,
    };
    while b.len() % align != 0 {
        b.push(0);
    }
    let n = b.len();
    b.resize(n + data_len, 0);
    b
}

/// Q4_0: 32 要素あたり 18 B。
fn q4_bytes(ne: u64) -> u64 {
    (ne / 32) * 18
}

// ===== 1. 巨大な文字列長 (キー / 値 / 配列要素 / テンソル名) =====

#[test]
fn huge_string_lengths_are_eof_in_every_slot() {
    let _g = serial();
    let dir = TempDir::new("strlen");
    // u64::MAX は usize 加算が溢れる領域、1<<48 は usize には収まるが
    // バッファより遥かに大きい領域を突く。
    for len in [u64::MAX, u64::MAX - 3, 1u64 << 48] {
        // (a) メタデータ値 (GT_STRING) の宣言長
        let b = synth(3, None, &[(b"k", Val::StrDeclared(len))], &[], 0);
        let p = dir.write("value.gguf", &b);
        let e = GgufFile::open(&p).err().expect("巨大な文字列値長が通った");
        assert!(e.0.starts_with("EOF"), "len={len}: {}", e.0);

        // (b) 配列要素 (GT_STRING) の宣言長 — 要素数 1 で中身が無い
        let mut raw = Vec::new();
        raw.extend_from_slice(b"GGUF");
        u32b(&mut raw, 3);
        u64b(&mut raw, 0);
        u64b(&mut raw, 1);
        raw_str(&mut raw, b"a");
        u32b(&mut raw, GT_ARRAY);
        u32b(&mut raw, GT_STRING);
        u64b(&mut raw, 1);
        u64b(&mut raw, len);
        let p = dir.write("elem.gguf", &raw);
        let e = GgufFile::open(&p).err().expect("巨大な配列要素長が通った");
        assert!(e.0.starts_with("EOF"), "elem len={len}: {}", e.0);

        // (c) テンソル名の宣言長
        let mut raw = Vec::new();
        raw.extend_from_slice(b"GGUF");
        u32b(&mut raw, 3);
        u64b(&mut raw, 1);
        u64b(&mut raw, 0);
        u64b(&mut raw, len);
        let p = dir.write("name.gguf", &raw);
        let e = GgufFile::open(&p)
            .err()
            .expect("巨大なテンソル名長が通った");
        assert!(e.0.starts_with("EOF"), "name len={len}: {}", e.0);

        // (d) メタデータキーの宣言長
        let mut raw = Vec::new();
        raw.extend_from_slice(b"GGUF");
        u32b(&mut raw, 3);
        u64b(&mut raw, 0);
        u64b(&mut raw, 1);
        u64b(&mut raw, len);
        let p = dir.write("key.gguf", &raw);
        let e = GgufFile::open(&p).err().expect("巨大なキー長が通った");
        assert!(e.0.starts_with("EOF"), "key len={len}: {}", e.0);
    }
}

#[test]
fn string_length_exactly_at_buffer_end_is_accepted() {
    let _g = serial();
    let dir = TempDir::new("strexact");
    // 値の文字列長がバッファ終端にちょうど一致する (1 バイトの余りも無い)。
    // データ部が無いので、ヘッダはここで終わる。
    let mut raw = Vec::new();
    raw.extend_from_slice(b"GGUF");
    u32b(&mut raw, 3);
    u64b(&mut raw, 0);
    u64b(&mut raw, 1);
    raw_str(&mut raw, b"k");
    u32b(&mut raw, GT_STRING);
    raw_str(&mut raw, b"v");
    let p = dir.write("exact.gguf", &raw);
    let f = GgufFile::open(&p).unwrap_or_else(|e| panic!("境界ちょうどが落ちた: {}", e.0));
    assert_eq!(f.get("k").and_then(|v| v.as_str()), Some("v"));
    // data_start はヘッダ末尾を alignment (既定 32) に切り上げた位置。
    assert_eq!(f.data_start % 32, 0);
    assert!(f.data_start >= raw.len() as u64);
    assert_eq!(f.data_start, (raw.len() as u64).div_ceil(32) * 32);
}

// ===== 2. ネスト配列 / 未知の配列要素型 (要素数 0 でも拒否) =====

#[test]
fn illegal_array_element_types_rejected_even_with_zero_count() {
    let _g = serial();
    // 要素数 1 の経路は既存テストが見ている。要素数 0 では「要素を読む」処理が
    // 走らないため、型検査をループの外に出していないと黙って通ってしまう。
    for (tag, elem_ty) in [
        ("nested", GT_ARRAY),
        ("unknown13", 13u32),
        ("unknown99", 99u32),
        ("max", u32::MAX),
    ] {
        for count in [0u64, 1] {
            let b = synth(
                3,
                None,
                &[(
                    b"a",
                    Val::ArrRaw {
                        elem_ty,
                        declared: count,
                    },
                )],
                &[],
                0,
            );
            let e = GgufHeader::parse(&b)
                .err()
                .unwrap_or_else(|| panic!("{tag} count={count} が通った"));
            assert!(
                e.0.contains("未知の配列要素型"),
                "{tag} count={count}: {}",
                e.0
            );
        }
    }

    // 正当な要素型は要素数 0 でも通る (誤検出しない)。
    for elem_ty in [GT_U8, GT_STRING, GT_U64, 1, 2, 3, 5, 6, 7, 11, 12] {
        let b = synth(
            3,
            None,
            &[(
                b"a",
                Val::ArrRaw {
                    elem_ty,
                    declared: 0,
                },
            )],
            &[],
            0,
        );
        let h = GgufHeader::parse(&b)
            .unwrap_or_else(|e| panic!("要素型 {elem_ty} の空配列が落ちた: {}", e.0));
        assert_eq!(h.get("a").and_then(|v| v.as_array_len()), Some(0));
    }
}

// ===== 3. 巨大な kv_count / tensor_count =====

#[test]
fn huge_declared_counts_error_without_excessive_allocation() {
    let _g = serial();
    let dir = TempDir::new("counts");

    let base = {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        u32b(&mut b, 3);
        b
    };

    // (kv_count, tensor_count) の組。バッファ長 24 B に対して
    // 1 件あたり 12 B (kv) / 24 B (tensor) の下限を超える値を突く。
    let cases: [(u64, u64); 5] = [
        (u64::MAX, u64::MAX),
        (u64::MAX, 0),
        (0, u64::MAX),
        (3, 0), // 24 B / 12 B = 2 件まで → 3 は超過
        (0, 2), // 24 B / 24 B = 1 件まで → 2 は超過
    ];
    for (kv_count, tensor_count) in cases {
        let mut b = base.clone();
        u64b(&mut b, tensor_count);
        u64b(&mut b, kv_count);
        let mut is_err = false;
        let growth = measure_peak_growth(|| {
            is_err = GgufHeader::parse(&b).is_err();
        });
        assert!(is_err, "kv={kv_count} tensor={tensor_count} が通った");
        assert!(
            growth < 1024 * 1024,
            "kv={kv_count} tensor={tensor_count} で {growth} B 確保した"
        );
    }

    // 実ファイル経由でも同じ (mmap 長で上限を切っている)。
    let b = synth(
        3,
        None,
        &[(
            b"a",
            Val::ArrU8 {
                declared: u64::MAX,
                data: &[],
            },
        )],
        &[],
        0,
    );
    assert!(b.len() < 1024, "前置きが大きすぎる: {} B", b.len());
    let p = dir.write("huge_arr.gguf", &b);
    let mut is_err = false;
    let growth = measure_peak_growth(|| {
        is_err = GgufFile::open(&p).is_err();
    });
    assert!(is_err, "巨大な配列宣言が通った");
    assert!(growth < 1024 * 1024, "巨大配列宣言で {growth} B 確保した");
}

#[test]
fn n_dims_boundaries_rejected() {
    let _g = serial();
    let dir = TempDir::new("ndims");
    for n_dims in [5u32, 6, 100, u32::MAX] {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        u32b(&mut b, 3);
        u64b(&mut b, 1);
        u64b(&mut b, 0);
        raw_str(&mut b, b"t");
        u32b(&mut b, n_dims);
        let p = dir.write("nd.gguf", &b);
        let e = GgufFile::open(&p).err().expect("n_dims 超過が通った");
        assert!(e.0.contains("n_dims"), "n_dims={n_dims}: {}", e.0);
    }
}

// ===== 4. 重なり / 桁溢れ offset =====

#[test]
fn overlapping_and_overflowing_tensor_offsets_never_panic() {
    let _g = serial();
    let dir = TempDir::new("offset");
    let dims = [32u64, 1];
    let nb = q4_bytes(32) as usize;
    let data_len = 4096;
    let b = synth(
        3,
        None,
        &[],
        &[
            TensorSpec {
                name: b"same_a",
                dims: &dims,
                ty: 2,
                offset: 0,
            },
            TensorSpec {
                name: b"same_b",
                dims: &dims,
                ty: 2,
                offset: 0,
            },
            TensorSpec {
                name: b"partial",
                dims: &dims,
                ty: 2,
                offset: (nb - 2) as u64,
            },
            TensorSpec {
                name: b"wrap",
                dims: &dims,
                ty: 2,
                offset: u64::MAX,
            },
            TensorSpec {
                name: b"tail",
                dims: &dims,
                ty: 2,
                offset: (data_len - 4) as u64,
            },
        ],
        data_len,
    );
    let p = dir.write("overlap.gguf", &b);

    let mut opened = None;
    let growth = measure_peak_growth(|| {
        opened = Some(GgufFile::open(&p).expect("重なり offset で open が落ちた"));
    });
    assert!(growth < 1024 * 1024, "offset 検査で {growth} B 確保した");
    let f = opened.unwrap();

    // 同一 offset の 2 本は同じバイト列を返す (パニックしない)。
    let a = f.tensor_bytes("same_a").expect("same_a");
    let bb = f.tensor_bytes("same_b").expect("same_b");
    assert_eq!(a.len(), nb);
    assert_eq!(a, bb);

    // 部分的に重なる 2 本は、重なり部分のバイトが一致する。
    let c = f.tensor_bytes("partial").expect("partial");
    assert_eq!(c.len(), nb);
    assert_eq!(&a[nb - 2..], &c[..2]);

    // 加算が桁溢れする offset と、ファイル終端を超える offset は Err。
    let e = f.tensor_bytes("wrap").err().expect("wrap が通った");
    assert!(e.0.contains("桁溢れ"), "wrap: {}", e.0);
    let e = f.tensor_bytes("tail").err().expect("tail が通った");
    assert!(e.0.contains("超過"), "tail: {}", e.0);

    // 範囲検査 (opt-in) も同じ判定で Err になり、パニックしない。
    let e = f.validate_layout().err().expect("validate_layout が通った");
    assert!(e.0.contains("超過") || e.0.contains("桁溢れ"), "{}", e.0);
}

#[test]
fn zero_length_and_tiny_files_are_errors_not_panics() {
    let _g = serial();
    let dir = TempDir::new("tiny");
    for (tag, bytes) in [
        ("empty", &b""[..]),
        ("magic_only", &b"GGU"[..]),
        ("no_counts", &b"GGUF\x03\x00\x00\x00"[..]),
    ] {
        let p = dir.write(&format!("{tag}.gguf"), bytes);
        assert!(GgufFile::open(&p).is_err(), "{tag} が通った");
        assert!(GgufHeader::parse(bytes).is_err(), "{tag} (parse) が通った");
    }
}

// ===== 5. 不正 UTF-8 のキー / テンソル名 =====

#[test]
fn invalid_utf8_keys_and_names_are_lossy_not_panics() {
    let _g = serial();
    let dir = TempDir::new("utf8");
    let dims = [32u64, 1];
    let nb = q4_bytes(32) as usize;

    // キー: 0xFF は UTF-8 として不正 → 置換文字 1 個になる (パニックしない)。
    let b = synth(3, None, &[(&[b'k', 0xFF], Val::U64(7))], &[], 0);
    let p = dir.write("key.gguf", &b);
    let f = GgufFile::open(&p).expect("不正 UTF-8 キーで open が落ちた");
    let lossy = "k\u{FFFD}";
    assert_eq!(f.get(lossy).and_then(|v| v.as_u64()), Some(7));

    // テンソル名: 別々の不正バイト列が同じ置換文字列に潰れると
    // 「重複」として弾かれる (黙って上書きしない)。
    let b = synth(
        3,
        None,
        &[],
        &[
            TensorSpec {
                name: &[b't', 0xFF],
                dims: &dims,
                ty: 2,
                offset: 0,
            },
            TensorSpec {
                name: &[b't', 0xFE],
                dims: &dims,
                ty: 2,
                offset: nb as u64,
            },
        ],
        nb * 2,
    );
    let p = dir.write("names.gguf", &b);
    let e = GgufFile::open(&p).err().expect("潰れた名前の重複が通った");
    assert!(e.0.contains("重複"), "{}", e.0);
}

// ===== 6. 変異 fuzz: パニックしない =====

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

#[test]
fn mutated_headers_never_panic() {
    let _g = serial();
    let dims = [32u64, 1];
    let nb = q4_bytes(32) as usize;
    let valid = synth(
        3,
        None,
        &[
            (b"general.name", Val::Str("x")),
            (
                b"a",
                Val::ArrU8 {
                    declared: 3,
                    data: &[1, 2, 3],
                },
            ),
            (b"n", Val::U64(4)),
        ],
        &[TensorSpec {
            name: b"t.weight",
            dims: &dims,
            ty: 2,
            offset: 0,
        }],
        nb,
    );

    let mut rng = Rng(0x2437_5EED_0001);
    let mut ok = 0usize;
    let growth = measure_peak_growth(|| {
        for _ in 0..4000 {
            let mut m = valid.clone();
            let flips = 1 + (rng.next() % 4) as usize;
            for _ in 0..flips {
                let i = (rng.next() as usize) % m.len();
                m[i] = rng.next() as u8;
            }
            // 壊れた入力は Err でよい。Ok も可 (内容は問わない)。
            if GgufHeader::parse(&m).is_ok() {
                ok += 1;
            }
        }
    });
    assert!(
        ok < 4000,
        "変異が 1 つも効いていない (テストの前提が壊れた)"
    );
    assert!(
        growth < 16 * 1024 * 1024,
        "変異ヘッダ 4000 本のピーク増分 {growth} B (上限 16 MiB)"
    );
}

#[test]
fn mutated_files_open_or_error_without_panic() {
    let _g = serial();
    let dir = TempDir::new("fuzzfile");
    let dims = [32u64, 1];
    let nb = q4_bytes(32) as usize;
    let valid = synth(
        3,
        None,
        &[(
            b"a",
            Val::ArrU8 {
                declared: 2,
                data: &[9, 8],
            },
        )],
        &[TensorSpec {
            name: b"t.weight",
            dims: &dims,
            ty: 2,
            offset: 0,
        }],
        nb,
    );
    let p = dir.write("fuzz.gguf", &valid);

    let mut rng = Rng(0x2437_5EED_0002);
    for _ in 0..200 {
        let mut m = valid.clone();
        let flips = 1 + (rng.next() % 3) as usize;
        for _ in 0..flips {
            let i = (rng.next() as usize) % m.len();
            m[i] = rng.next() as u8;
        }
        std::fs::write(&p, &m).expect("rewrite");
        // 開けても開けなくてもよい。落ちないことだけが条件。
        if let Ok(f) = GgufFile::open(&p) {
            for name in &f.tensor_order {
                let _ = f.tensor_bytes(name);
            }
            let _ = f.validate_layout();
        }
    }
}
