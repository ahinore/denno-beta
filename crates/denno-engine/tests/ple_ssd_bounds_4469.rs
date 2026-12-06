//! task 4469: PLE / SSD N-gram 表の破損ファイル・境界 ID・オフセット溢れ・
//! デ量子化の範囲監査 (CPU のみ、GPU / CUDA / ネットワーク不要)。
//!
//! 対象は公開 API (`GgufFile` / `GgufHeader` / `PleTable` / `PleNgram`) だけで、
//! 実モデルには依存しない。壊れた / 切り詰めた / 値域外のファイルを作り、
//! panic・OOB 読み・整数溢れが起きないことと、エラーが必ず `Err` で返ることを
//! 固定する。既存の `ple_ssd.rs` / `ple_edge_1794.rs` / `ple_audit_2037.rs` が
//! 正常系の数値一致を見るのに対し、ここは **入力の壊れ方** を主眼に置く。

use std::path::{Path, PathBuf};

use denno_engine::gguf::{GgufFile, GgufHeader};
use denno_engine::kquant::{dequant_row, GgmlType};
use denno_engine::ple::{PleNgram, PleTable, PLE_TABLE_NAME};

const ALIGN: usize = 32;

// GGUF メタデータ型 id
const GT_U32: u32 = 4;
const GT_STRING: u32 = 8;
const GT_ARRAY: u32 = 9;
const GT_U64: u32 = 10;

// ggml_type id
const TY_F32: u32 = 0;
const TY_IQ4_NL: u32 = 20;

const ROWS: usize = 64;
const DIM: usize = 160;
const ROW_BYTES: usize = (DIM / 32) * 18; // 5 ブロック x 18 B = 90

// ---- 最小 GGUF ライタ ---------------------------------------------------------

fn push_str(b: &mut Vec<u8>, s: &str) {
    b.extend_from_slice(&(s.len() as u64).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
}

fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

/// メタデータ 1 個分。
enum Kv {
    Str(&'static str),
    U32(u32),
    U64(u64),
    ArrU64(Vec<u64>),
}

impl Kv {
    fn write(&self, b: &mut Vec<u8>) {
        match self {
            Kv::Str(s) => {
                b.extend_from_slice(&GT_STRING.to_le_bytes());
                push_str(b, s);
            }
            Kv::U32(v) => {
                b.extend_from_slice(&GT_U32.to_le_bytes());
                b.extend_from_slice(&v.to_le_bytes());
            }
            Kv::U64(v) => {
                b.extend_from_slice(&GT_U64.to_le_bytes());
                b.extend_from_slice(&v.to_le_bytes());
            }
            Kv::ArrU64(v) => {
                b.extend_from_slice(&GT_ARRAY.to_le_bytes());
                b.extend_from_slice(&GT_U64.to_le_bytes());
                b.extend_from_slice(&(v.len() as u64).to_le_bytes());
                for x in v {
                    b.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
    }
}

struct TensorSpec {
    name: &'static str,
    dims: Vec<u64>,
    ty: u32,
    data: Vec<u8>,
    /// ヘッダに書くデータ部オフセットの上書き (None = 自動で詰める)。
    offset: Option<u64>,
}

impl TensorSpec {
    fn iq4(name: &'static str, dim: usize, rows: usize, data: Vec<u8>) -> Self {
        TensorSpec {
            name,
            dims: vec![dim as u64, rows as u64],
            ty: TY_IQ4_NL,
            data,
            offset: None,
        }
    }
}

/// 最小 GGUF を組み立ててバイト列で返す。
///
/// `tensor_count` / `kv_count` / `alignment` は壊れたヘッダを作るための上書き。
/// `None` なら実データから決める。
#[allow(clippy::too_many_arguments)]
fn gguf_bytes(
    magic: &[u8; 4],
    version: u32,
    tensor_count: Option<u64>,
    kv_count: Option<u64>,
    kvs: &[(&'static str, Kv)],
    alignment: Option<u64>,
    tensors: &[TensorSpec],
) -> Vec<u8> {
    let mut head = Vec::new();
    head.extend_from_slice(magic);
    head.extend_from_slice(&version.to_le_bytes());
    let tc = tensor_count.unwrap_or(tensors.len() as u64);
    let kc = kv_count.unwrap_or((kvs.len() + alignment.is_some() as usize) as u64);
    head.extend_from_slice(&tc.to_le_bytes());
    head.extend_from_slice(&kc.to_le_bytes());
    for (k, v) in kvs {
        push_str(&mut head, k);
        v.write(&mut head);
    }
    if let Some(a) = alignment {
        push_str(&mut head, "general.alignment");
        Kv::U64(a).write(&mut head);
    }

    let mut offsets = Vec::with_capacity(tensors.len());
    let mut cur = 0usize;
    for t in tensors {
        offsets.push(t.offset.unwrap_or(cur as u64));
        cur = align_up(cur + t.data.len(), ALIGN);
    }
    for (t, off) in tensors.iter().zip(&offsets) {
        push_str(&mut head, t.name);
        head.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            head.extend_from_slice(&d.to_le_bytes());
        }
        head.extend_from_slice(&t.ty.to_le_bytes());
        head.extend_from_slice(&off.to_le_bytes());
    }

    let mut out = head;
    out.resize(align_up(out.len(), ALIGN), 0);
    for t in tensors {
        out.extend_from_slice(&t.data);
        out.resize(align_up(out.len(), ALIGN), 0);
    }
    out
}

/// 正常な GGUF を書き出す (32 B 整列、general.alignment = 32)。
fn write_gguf(path: &Path, kvs: &[(&'static str, Kv)], tensors: &[TensorSpec]) {
    let b = gguf_bytes(b"GGUF", 3, None, None, kvs, Some(ALIGN as u64), tensors);
    std::fs::write(path, b).expect("テスト GGUF の書き出し");
}

/// 1 テンソルだけを任意の `n_dims` / 型 id で書く (次元数の異常用)。
fn one_tensor_bytes(name: &str, n_dims: u32, dims: &[u64], ty: u32, offset: u64) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes()); // tensor_count
    b.extend_from_slice(&0u64.to_le_bytes()); // kv_count
    push_str(&mut b, name);
    b.extend_from_slice(&n_dims.to_le_bytes());
    for d in dims {
        b.extend_from_slice(&d.to_le_bytes());
    }
    b.extend_from_slice(&ty.to_le_bytes());
    b.extend_from_slice(&offset.to_le_bytes());
    b
}

// ---- 乱数・一時ディレクトリ ---------------------------------------------------

/// 決定的な擬似乱数 (xorshift32)。外部クレートに依存しない。
struct Rng(u32);

impl Rng {
    fn new(seed: u32) -> Self {
        Rng(seed | 1)
    }
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        use std::sync::atomic::{AtomicU32, Ordering};
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("denno_ple4469_{tag}_{}_{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("temp dir");
        TempDir(p)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// ---- 合成 IQ4_NL データ -------------------------------------------------------

/// スケールを指定して IQ4_NL の生バイト列を作る (`scales` を巡回)。
fn synth_rows_with_scales(rows: usize, seed: u32, scales: &[u16]) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(rows * ROW_BYTES);
    for _ in 0..rows {
        for _ in 0..(DIM / 32) {
            let d = scales[(rng.next_u32() as usize) % scales.len()];
            out.extend_from_slice(&d.to_le_bytes());
            for _ in 0..16 {
                out.push((rng.next_u32() & 0xff) as u8);
            }
        }
    }
    assert_eq!(out.len(), rows * ROW_BYTES);
    out
}

/// 妥当な有限スケール (1.0 / 0.5 / 0.25 / 2.0)。
fn synth_rows(rows: usize, seed: u32) -> Vec<u8> {
    synth_rows_with_scales(rows, seed, &[0x3C00, 0x3800, 0x3400, 0x4000])
}

fn valid_table(tag: &str, rows: usize) -> (TempDir, PathBuf, Vec<u8>) {
    let dir = TempDir::new(tag);
    let path = dir.path("ple.gguf");
    let data = synth_rows(rows, 0x4469_0001);
    write_gguf(
        &path,
        &[("general.architecture", Kv::Str("qwen35next"))],
        &[TensorSpec::iq4(PLE_TABLE_NAME, DIM, rows, data.clone())],
    );
    (dir, path, data)
}

// ---- 1. 0 バイト / bad magic / 未対応バージョン --------------------------------

#[test]
fn zero_byte_bad_magic_and_version_are_clean_errors() {
    let dir = TempDir::new("magic");

    // 0 バイトファイル。mmap が失敗しても panic せず Err。
    let empty = dir.path("empty.gguf");
    std::fs::write(&empty, []).unwrap();
    let e = GgufFile::open(&empty).err().expect("0 バイトは Err");
    assert!(!e.to_string().is_empty());

    // 4 バイト未満 (magic の読み取りが EOF)。
    for n in 0..4usize {
        let p = dir.path(&format!("short{n}.gguf"));
        std::fs::write(&p, vec![b'G'; n]).unwrap();
        assert!(GgufFile::open(&p).is_err(), "{n} バイトが通った");
    }

    // magic 違いは "bad magic" で落ちる (生バイトはログに出さない契約)。
    let bad = dir.path("bad.gguf");
    let mut b = gguf_bytes(b"XXXX", 3, Some(0), Some(0), &[], None, &[]);
    b.truncate(32);
    std::fs::write(&bad, b).unwrap();
    let e = GgufFile::open(&bad).err().expect("bad magic は Err");
    assert!(e.to_string().contains("bad magic"), "{e}");

    // v1 / v4 は未対応。
    for v in [1u32, 4u32] {
        let p = dir.path(&format!("v{v}.gguf"));
        std::fs::write(&p, gguf_bytes(b"GGUF", v, Some(0), Some(0), &[], None, &[])).unwrap();
        let e = GgufFile::open(&p).err().expect("未対応バージョンは Err");
        assert!(e.to_string().contains("未対応"), "v{v}: {e}");
    }
}

// ---- 2. ヘッダの全切り詰め位置で panic しない ---------------------------------

#[test]
fn truncating_a_valid_file_never_panics_and_fails_closed() {
    let (dir, _path, _data) = valid_table("trunc", ROWS);
    let full = {
        let mut b = gguf_bytes(
            b"GGUF",
            3,
            None,
            None,
            &[("general.architecture", Kv::Str("qwen35next"))],
            Some(ALIGN as u64),
            &[TensorSpec::iq4(
                PLE_TABLE_NAME,
                DIM,
                ROWS,
                synth_rows(ROWS, 0x4469_0002),
            )],
        );
        b.truncate(b.len());
        b
    };
    let data_start = GgufHeader::parse(&full).expect("full header").data_start as usize;

    // ヘッダ内の全バイト位置: 解析は Err か、テンソルデータが無いので Err。
    for cut in 0..data_start {
        let p = dir.path(&format!("h{cut}.gguf"));
        std::fs::write(&p, &full[..cut]).unwrap();
        assert!(
            GgufFile::open(&p).is_err(),
            "ヘッダ {cut} B で開けてしまった"
        );
        // 先頭バッファ API も同じ入力で panic しない。
        assert!(GgufHeader::parse(&full[..cut]).is_err() || cut >= data_start);
    }

    // データ部の代表点: ヘッダは通るが PleTable::open が必ず落ちる。
    let mut cuts = vec![data_start, data_start + 1, data_start + ROW_BYTES / 2];
    cuts.push(full.len() - 1);
    for cut in cuts {
        let p = dir.path(&format!("d{cut}.gguf"));
        std::fs::write(&p, &full[..cut]).unwrap();
        let f = GgufFile::open(&p).expect("ヘッダは完全なので開ける");
        let tref = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");
        let e = PleTable::open(&tref, &f).expect_err("切り詰めデータは Err");
        assert!(!e.to_string().is_empty());
        assert!(f.validate_layout().is_err(), "validate_layout も Err");
    }

    // 完全なファイルだけが開ける。
    let p = dir.path("full.gguf");
    std::fs::write(&p, &full).unwrap();
    let f = GgufFile::open(&p).expect("full");
    let tref = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");
    assert!(PleTable::open(&tref, &f).is_ok());
}

// ---- 3. 過大な宣言数 (巨大確保の回避) ----------------------------------------

#[test]
fn oversized_header_counts_error_without_allocating() {
    let dir = TempDir::new("counts");

    // tensor_count / kv_count が u64::MAX。
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&u64::MAX.to_le_bytes());
    b.extend_from_slice(&u64::MAX.to_le_bytes());
    let p = dir.path("max.gguf");
    std::fs::write(&p, &b).unwrap();
    let e = GgufFile::open(&p).err().expect("u64::MAX 件数は Err");
    assert!(e.to_string().contains("EOF"), "{e}");

    // 片方だけ巨大でも同じ。
    for (tc, kc) in [(u64::MAX, 0u64), (0, u64::MAX), (1_000_000_000, 0)] {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&tc.to_le_bytes());
        b.extend_from_slice(&kc.to_le_bytes());
        let p = dir.path(&format!("c{tc}_{kc}.gguf"));
        std::fs::write(&p, &b).unwrap();
        let e = GgufFile::open(&p).err().expect("過大件数は Err");
        assert!(e.to_string().contains("EOF"), "tc={tc} kc={kc}: {e}");
    }
}

// ---- 4. 長さ・整列・次元数・型 id の異常 -------------------------------------

#[test]
fn malformed_lengths_alignment_dims_and_type_ids_are_errors() {
    let dir = TempDir::new("malformed");

    // 文字列長 u64::MAX: 加算が溢れても panic しない。
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&u64::MAX.to_le_bytes());
    let p = dir.path("strlen.gguf");
    std::fs::write(&p, &b).unwrap();
    let e = GgufFile::open(&p).err().expect("巨大文字列長は Err");
    assert!(e.to_string().contains("EOF"), "{e}");

    // 配列要素数 u64::MAX: 残りバイト数で先に落ちる (確保しない)。
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    push_str(&mut b, "x");
    b.extend_from_slice(&GT_ARRAY.to_le_bytes());
    b.extend_from_slice(&GT_U64.to_le_bytes());
    b.extend_from_slice(&u64::MAX.to_le_bytes());
    let p = dir.path("arrcount.gguf");
    std::fs::write(&p, &b).unwrap();
    let e = GgufFile::open(&p).err().expect("巨大配列数は Err");
    assert!(e.to_string().contains("EOF"), "{e}");

    // general.alignment の異常 (0 / 2 の冪でない / 上限超え)。
    for (a, what) in [(0u64, "0"), (3, "非冪"), (1 << 25, "上限超え")] {
        let p = dir.path(&format!("align{a}.gguf"));
        std::fs::write(&p, gguf_bytes(b"GGUF", 3, Some(0), None, &[], Some(a), &[])).unwrap();
        assert!(GgufFile::open(&p).is_err(), "alignment {what} が通った");
    }

    // n_dims = 0 / 5。
    for (nd, dims) in [(0u32, vec![]), (5u32, vec![1, 1, 1, 1, 1])] {
        let p = dir.path(&format!("nd{nd}.gguf"));
        std::fs::write(&p, one_tensor_bytes("t", nd, &dims, TY_F32, 0)).unwrap();
        assert!(GgufFile::open(&p).is_err(), "n_dims={nd} が通った");
    }

    // 未知の型 id。
    let p = dir.path("ty.gguf");
    std::fs::write(&p, one_tensor_bytes("t", 1, &[4], 99, 0)).unwrap();
    let e = GgufFile::open(&p).err().expect("未知の型 id は Err");
    assert!(e.to_string().contains("型 id"), "{e}");
}

// ---- 5. オフセット算術の溢れ / ファイル外 -------------------------------------

#[test]
fn tensor_offset_overflow_and_out_of_file_are_rejected() {
    let dir = TempDir::new("offset");

    // 正常なヘッダから data_start を知る。
    let probe = gguf_bytes(
        b"GGUF",
        3,
        None,
        None,
        &[],
        Some(ALIGN as u64),
        &[TensorSpec::iq4(
            PLE_TABLE_NAME,
            DIM,
            4,
            vec![0u8; 4 * ROW_BYTES],
        )],
    );
    let data_start = GgufHeader::parse(&probe).expect("probe header").data_start;

    // data_start + offset が u64 を溢れる。
    // end = start + nbytes が溢れる。
    // どちらもファイル終端検査に届く前に checked_add で None になる。
    let offsets = [
        u64::MAX - 8,
        u64::MAX - data_start - 10,
        u64::MAX / 2,
        1 << 40,
    ];
    for (i, off) in offsets.iter().enumerate() {
        let mut spec = TensorSpec::iq4(PLE_TABLE_NAME, DIM, 4, vec![0u8; 4 * ROW_BYTES]);
        spec.offset = Some(*off);
        let p = dir.path(&format!("off{i}.gguf"));
        std::fs::write(
            &p,
            gguf_bytes(b"GGUF", 3, None, None, &[], Some(ALIGN as u64), &[spec]),
        )
        .unwrap();
        let f = GgufFile::open(&p).expect("ヘッダは解析できる");
        let tref = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");
        let e = PleTable::open(&tref, &f).expect_err("範囲外 offset は Err");
        assert!(!e.to_string().is_empty(), "offset={off}");
        assert!(f.tensor_bytes(PLE_TABLE_NAME).is_err());
        assert!(f.validate_layout().is_err());
    }
}

// ---- 6. TensorRef の改ざんは突き合わせで弾く ----------------------------------

#[test]
fn mutated_tensor_refs_are_rejected_by_metadata_crosscheck() {
    let (_dir, path, _data) = valid_table("mutref", ROWS);
    let f = GgufFile::open(&path).expect("open");
    let base = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");

    // 各フィールドを 1 つずつずらす。PleTable::open は必ず Err。
    let mut cases: Vec<(&str, Box<dyn Fn(&mut denno_engine::gguf::TensorRef)>)> = Vec::new();
    cases.push(("nbytes", Box::new(|t| t.info.nbytes += 1)));
    cases.push(("dims0", Box::new(|t| t.info.dims[0] += 32)));
    cases.push(("dims1", Box::new(|t| t.info.dims[1] += 1)));
    cases.push(("offset", Box::new(|t| t.info.offset += 1)));
    cases.push(("ty", Box::new(|t| t.info.ty = GgmlType::F32)));
    cases.push((
        "file",
        Box::new(|t| {
            t.file = 1;
            t.info.file = 1;
        }),
    ));
    for (what, mutate) in cases {
        let mut t = base.clone();
        mutate(&mut t);
        let e = PleTable::open(&t, &f).expect_err("改ざん参照は Err");
        assert!(!e.to_string().is_empty(), "{what}: 空メッセージ");
    }
}

// ---- 7. 量子型・形状の不一致 ------------------------------------------------

#[test]
fn wrong_quant_type_and_bad_shapes_are_rejected() {
    let dir = TempDir::new("shape");

    // PLE 表は IQ4_NL のみ。F32 は型で弾く。
    {
        let p = dir.path("f32.gguf");
        write_gguf(
            &p,
            &[],
            &[TensorSpec {
                name: PLE_TABLE_NAME,
                dims: vec![DIM as u64, 4],
                ty: TY_F32,
                data: vec![0u8; DIM * 4 * 4],
                offset: None,
            }],
        );
        let f = GgufFile::open(&p).expect("open");
        let t = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");
        let e = PleTable::open(&t, &f).expect_err("F32 は Err");
        assert!(e.to_string().contains("量子型"), "{e}");
    }

    // n_dim がブロック長 32 の倍数でない。
    {
        let p = dir.path("dim33.gguf");
        // gguf 側の nbytes: ne = 33*2 = 66 -> (66/32)*18 + 18 = 54。
        write_gguf(
            &p,
            &[],
            &[TensorSpec {
                name: PLE_TABLE_NAME,
                dims: vec![33, 2],
                ty: TY_IQ4_NL,
                data: vec![0u8; 54],
                offset: None,
            }],
        );
        let f = GgufFile::open(&p).expect("open");
        let t = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");
        let e = PleTable::open(&t, &f).expect_err("33 次元は Err");
        assert!(e.to_string().contains("倍数"), "{e}");
    }

    // 1 次元テンソル。
    {
        let p = dir.path("rank1.gguf");
        write_gguf(
            &p,
            &[],
            &[TensorSpec {
                name: PLE_TABLE_NAME,
                dims: vec![DIM as u64],
                ty: TY_IQ4_NL,
                data: vec![0u8; ROW_BYTES],
                offset: None,
            }],
        );
        let f = GgufFile::open(&p).expect("open");
        let t = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");
        let e = PleTable::open(&t, &f).expect_err("1 次元は Err");
        assert!(e.to_string().contains("2"), "{e}");
    }

    // 次元に 0 (n_dim=0 / n_rows=0)。
    for (dims, data) in [
        (vec![0u64, 4u64], vec![0u8; 18]),
        (vec![DIM as u64, 0], vec![0u8; 18]),
    ] {
        let p = dir.path(&format!("zero{}.gguf", dims[0]));
        write_gguf(
            &p,
            &[],
            &[TensorSpec {
                name: PLE_TABLE_NAME,
                dims,
                ty: TY_IQ4_NL,
                data,
                offset: None,
            }],
        );
        let f = GgufFile::open(&p).expect("open");
        let t = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");
        assert!(PleTable::open(&t, &f).is_err(), "0 次元が通った");
    }
}

// ---- 8. PLE メタデータのオフセット算術 / 件数境界 ----------------------------

const ARCH: &str = "qwen4exp";
const EOS: u32 = 5;
const N_DIM: u32 = 160;

struct PleCfg {
    n_gram: u32,
    per_gram: u32,
    mult: Vec<u64>,
    offsets: Vec<u64>,
    vocabs: Vec<u64>,
}

impl PleCfg {
    fn small() -> Self {
        PleCfg {
            n_gram: 3,
            per_gram: 8,
            mult: vec![1, 2, 3],
            offsets: (0..16).map(|h| h * 4).collect(),
            vocabs: vec![4; 16],
        }
    }

    fn kvs(&self) -> Vec<(&'static str, Kv)> {
        vec![
            ("general.architecture", Kv::Str(ARCH)),
            ("qwen4exp.ple.layers", Kv::ArrU64(vec![1])),
            ("qwen4exp.ple.ngram_size", Kv::U32(self.n_gram)),
            ("qwen4exp.ple.heads_per_ngram", Kv::U32(self.per_gram)),
            ("qwen4exp.ple.eos_token_id", Kv::U32(EOS)),
            ("qwen4exp.embedding_length_per_layer_input", Kv::U32(N_DIM)),
            (
                "qwen4exp.ple.layer_multipliers",
                Kv::ArrU64(self.mult.clone()),
            ),
            (
                "qwen4exp.ple.head_offsets",
                Kv::ArrU64(self.offsets.clone()),
            ),
            (
                "qwen4exp.ple.head_vocab_sizes",
                Kv::ArrU64(self.vocabs.clone()),
            ),
        ]
    }
}

fn open_cfg(tag: &str, cfg: &PleCfg, tensors: &[TensorSpec]) -> (TempDir, GgufFile) {
    let dir = TempDir::new(tag);
    let path = dir.path("ple.gguf");
    write_gguf(&path, &cfg.kvs(), tensors);
    let f = GgufFile::open(&path).expect("open gguf");
    (dir, f)
}

#[test]
fn ple_metadata_offset_arithmetic_and_count_bounds_are_checked() {
    // offset + vocab が u64 を溢れる。
    let mut cfg = PleCfg {
        n_gram: 2,
        per_gram: 1,
        mult: vec![1, 1],
        offsets: vec![u64::MAX],
        vocabs: vec![1],
    };
    let (_d, f) = open_cfg("ovf_u64", &cfg, &[]);
    let e = PleNgram::from_meta(&f).expect_err("u64 溢れは Err");
    assert!(e.to_string().contains("オーバーフロー"), "{e}");

    // offset + vocab が i32::MAX を超える。
    cfg.offsets = vec![i32::MAX as u64];
    cfg.vocabs = vec![1];
    let (_d, f) = open_cfg("ovf_i32", &cfg, &[]);
    let e = PleNgram::from_meta(&f).expect_err("i32 超過は Err");
    assert!(e.to_string().contains("i32"), "{e}");

    // ちょうど i32::MAX に収まる端は通る。
    cfg.offsets = vec![(i32::MAX - 1) as u64];
    cfg.vocabs = vec![1];
    let (_d, f) = open_cfg("edge_i32", &cfg, &[]);
    assert!(PleNgram::from_meta(&f).is_ok(), "i32::MAX ちょうどは通る");

    // vocab 0。
    cfg.offsets = vec![0];
    cfg.vocabs = vec![0];
    let (_d, f) = open_cfg("vocab0", &cfg, &[]);
    assert!(PleNgram::from_meta(&f).is_err());

    // n_gram / per_gram / n_heads の境界。
    let cases: Vec<(&str, PleCfg)> = vec![
        (
            "ngram1",
            PleCfg {
                n_gram: 1,
                per_gram: 1,
                mult: vec![1],
                offsets: vec![0],
                vocabs: vec![4],
            },
        ),
        (
            "ngram33",
            PleCfg {
                n_gram: 33,
                per_gram: 1,
                mult: vec![1; 33],
                offsets: vec![0],
                vocabs: vec![4],
            },
        ),
        (
            "pergram0",
            PleCfg {
                n_gram: 2,
                per_gram: 0,
                mult: vec![1, 1],
                offsets: vec![],
                vocabs: vec![],
            },
        ),
        (
            "toomanyheads",
            PleCfg {
                n_gram: 2,
                per_gram: 4097,
                mult: vec![1, 1],
                offsets: vec![0; 4097],
                vocabs: vec![1; 4097],
            },
        ),
    ];
    for (tag, cfg) in cases {
        let (_d, f) = open_cfg(tag, &cfg, &[]);
        assert!(PleNgram::from_meta(&f).is_err(), "{tag} が通った");
    }

    // 配列長の不一致 (mult / offsets / vocabs)。
    let mut cfg = PleCfg::small();
    cfg.mult = vec![1, 2];
    let (_d, f) = open_cfg("mult_len", &cfg, &[]);
    assert!(PleNgram::from_meta(&f).is_err());

    let mut cfg = PleCfg::small();
    cfg.offsets.pop();
    let (_d, f) = open_cfg("off_len", &cfg, &[]);
    assert!(PleNgram::from_meta(&f).is_err());

    let mut cfg = PleCfg::small();
    cfg.vocabs.pop();
    let (_d, f) = open_cfg("voc_len", &cfg, &[]);
    assert!(PleNgram::from_meta(&f).is_err());
}

#[test]
fn ple_metadata_dimension_and_row_range_mismatches_are_rejected() {
    // 表の次元が embedding_length_per_layer_input と違う。
    let mut cfg = PleCfg::small();
    cfg.offsets = vec![0; 16];
    cfg.vocabs = vec![4; 16];
    let bad_dim = synth_rows(4, 0x4469_0010);
    // dim 128 の IQ4_NL: 4 ブロック x 18 B = 72 B / 行。
    let (_d, f) = open_cfg(
        "dim_mismatch",
        &cfg,
        &[TensorSpec {
            name: PLE_TABLE_NAME,
            dims: vec![128, 4],
            ty: TY_IQ4_NL,
            data: vec![0u8; 4 * 72],
            offset: None,
        }],
    );
    let e = PleNgram::from_meta(&f).expect_err("次元不一致は Err");
    assert!(e.to_string().contains("次元"), "{e}");
    let _ = bad_dim;

    // 表の行数がヘッド範囲の最大より少ない。
    let cfg = PleCfg {
        n_gram: 2,
        per_gram: 1,
        mult: vec![1, 1],
        offsets: vec![0],
        vocabs: vec![8],
    };
    let (_d, f) = open_cfg(
        "rows_mismatch",
        &cfg,
        &[TensorSpec::iq4(
            PLE_TABLE_NAME,
            DIM,
            4,
            synth_rows(4, 0x4469_0011),
        )],
    );
    let e = PleNgram::from_meta(&f).expect_err("行数不足は Err");
    assert!(e.to_string().contains("行数"), "{e}");

    // 整合していれば通る。
    let (_d, f) = open_cfg(
        "rows_ok",
        &cfg,
        &[TensorSpec::iq4(
            PLE_TABLE_NAME,
            DIM,
            8,
            synth_rows(8, 0x4469_0012),
        )],
    );
    assert!(PleNgram::from_meta(&f).is_ok());
}

// ---- 9. 境界トークン ID / 空・1 トークン・繰り返し ---------------------------

#[test]
fn boundary_token_ids_empty_single_and_repeated_sequences() {
    let cfg = PleCfg::small();
    let (_d, f) = open_cfg(
        "tok_bounds",
        &cfg,
        &[TensorSpec::iq4(
            PLE_TABLE_NAME,
            DIM,
            ROWS,
            synth_rows(ROWS, 0x4469_0020),
        )],
    );
    let ng = PleNgram::from_meta(&f).expect("from_meta");
    let ple = {
        let t = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");
        PleTable::open(&t, &f).expect("PleTable::open")
    };

    // 0 / 語彙内の端 / 語彙外 / u32::MAX。行 index は必ずヘッド範囲に落ちる。
    for tok in [0u32, 3, 4, 1_000_000, u32::MAX] {
        let idx = ng.indices(&[tok]).expect("indices");
        assert_eq!(idx.len(), ng.n_heads());
        for (h, &r) in idx.iter().enumerate() {
            let lo = (h * 4) as i32;
            assert!(
                r >= lo && r < lo + 4,
                "token {tok} head {h}: {r} が [{lo}, {}) の外",
                lo + 4
            );
        }
        let out = ng.gather(&ple, &[tok]).expect("gather");
        assert!(out.iter().all(|v| v.is_finite()), "token {tok} に NaN/Inf");
        // 繰り返しはビット一致。
        let again = ng.gather(&ple, &[tok]).expect("gather again");
        assert_eq!(
            out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            again.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    // 空の窓は Err (panic しない)。
    assert!(ng.indices(&[]).is_err());
    assert!(ng.gather(&ple, &[]).is_err());
    assert!(ng.gather_many(&ple, &[&[1u32], &[]]).is_err());

    // 1 トークンは EOS 埋めの 2 トークンと一致する。
    assert_eq!(
        ng.indices(&[7]).expect("one"),
        ng.indices(&[7, EOS]).expect("one+eos")
    );

    // 同じ列の繰り返しは決定的で、まとめ引きは単発とビット一致。
    let ctxs: Vec<&[u32]> = vec![&[5, 5, 5], &[0], &[u32::MAX, 3, 4]];
    let many = ng.gather_many(&ple, &ctxs).expect("gather_many");
    let per = ng.n_heads() * ple.n_dim();
    let mut flat = Vec::new();
    for c in &ctxs {
        flat.extend(ng.gather(&ple, c).expect("gather"));
    }
    assert_eq!(many.len(), flat.len());
    for i in 0..flat.len() {
        assert_eq!(
            many[i].to_bits(),
            flat[i].to_bits(),
            "まとめ引きの位置 {i} が単発と違う"
        );
    }
    let many2 = ng.gather_many(&ple, &ctxs).expect("gather_many again");
    assert_eq!(
        many.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        many2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(per * ctxs.len(), many.len());
}

// ---- 10. デ量子化の有限性・決定性 -------------------------------------------

#[test]
fn dequant_is_finite_and_deterministic_for_extreme_finite_scales() {
    // 最大有限 f16 (65504)、最小の非正規 (2^-24)、負の最大有限、1.0。
    let scales: [u16; 4] = [0x7BFF, 0x0001, 0xFBFF, 0x3C00];
    let data = synth_rows_with_scales(ROWS, 0x4469_0030, &scales);
    let (_dir, path, _data) = {
        let dir = TempDir::new("dequant");
        let path = dir.path("ple.gguf");
        write_gguf(
            &path,
            &[],
            &[TensorSpec::iq4(PLE_TABLE_NAME, DIM, ROWS, data.clone())],
        );
        (dir, path, data.clone())
    };
    let f = GgufFile::open(&path).expect("open");
    let t = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");
    let ple = PleTable::open(&t, &f).expect("PleTable::open");

    let rows: Vec<u32> = (0..ROWS as u32).collect();
    let mut out = vec![0f32; ROWS * DIM];
    ple.gather_rows(&rows, &mut out).expect("gather");
    assert!(
        out.iter().all(|v| v.is_finite()),
        "有限スケールから NaN/Inf が出た"
    );
    // 参照デコードとビット一致。
    let full = {
        let mut o = vec![0f32; ROWS * DIM];
        for r in 0..ROWS {
            let want = dequant_row(
                GgmlType::IQ4Nl,
                &data[r * ROW_BYTES..(r + 1) * ROW_BYTES],
                DIM,
            );
            o[r * DIM..(r + 1) * DIM].copy_from_slice(&want);
        }
        o
    };
    for i in 0..out.len() {
        assert_eq!(out[i].to_bits(), full[i].to_bits(), "要素 {i}");
    }

    // parts を振ってもビット一致 (行は独立)。
    for parts in 1..=8usize {
        let mut p = vec![0f32; ROWS * DIM];
        ple.gather_rows_par(&rows, &mut p, parts).expect("par");
        for i in 0..p.len() {
            assert_eq!(out[i].to_bits(), p[i].to_bits(), "parts={parts} 要素 {i}");
        }
    }
}

#[test]
fn poisoned_scale_bytes_do_not_panic_or_read_out_of_bounds() {
    // Inf (0x7C00) / NaN (0x7E00) を含む壊れた表。値は非有限になりうるが、
    // panic・OOB は無く、同じバイト列からは同じビット列が返ることを固定する。
    let scales: [u16; 2] = [0x7C00, 0x7E00];
    let data = synth_rows_with_scales(8, 0x4469_0031, &scales);
    let dir = TempDir::new("poison");
    let path = dir.path("ple.gguf");
    write_gguf(
        &path,
        &[],
        &[TensorSpec::iq4(PLE_TABLE_NAME, DIM, 8, data.clone())],
    );
    let f = GgufFile::open(&path).expect("open");
    let t = f.tensor_ref(PLE_TABLE_NAME).expect("tensor_ref");
    let ple = PleTable::open(&t, &f).expect("PleTable::open");

    let rows: Vec<u32> = (0..8u32).collect();
    let mut a = vec![0f32; 8 * DIM];
    ple.gather_rows(&rows, &mut a).expect("gather");
    let mut b = vec![0f32; 8 * DIM];
    ple.gather_rows(&rows, &mut b).expect("gather again");
    for i in 0..a.len() {
        assert_eq!(a[i].to_bits(), b[i].to_bits(), "要素 {i} が非決定的");
    }
    // 参照実装 (同じ dequant_row_into) とビット一致。
    for r in 0..8usize {
        let want = dequant_row(
            GgmlType::IQ4Nl,
            &data[r * ROW_BYTES..(r + 1) * ROW_BYTES],
            DIM,
        );
        for d in 0..DIM {
            assert_eq!(
                a[r * DIM + d].to_bits(),
                want[d].to_bits(),
                "行 {r} 次元 {d}"
            );
        }
    }
}

// ---- 11. ランダムなバイト化けで panic しない --------------------------------

#[test]
fn random_byte_mutations_never_panic() {
    let dir = TempDir::new("fuzz");
    let base = gguf_bytes(
        b"GGUF",
        3,
        None,
        None,
        &[("general.architecture", Kv::Str(ARCH))],
        Some(ALIGN as u64),
        &[TensorSpec::iq4(
            PLE_TABLE_NAME,
            DIM,
            ROWS,
            synth_rows(ROWS, 0x4469_0040),
        )],
    );

    for trial in 0..300u32 {
        let mut rng = Rng::new(trial ^ 0x9E37_79B9);
        let mut b = base.clone();
        let n_mut = 1 + (rng.next_u32() % 8) as usize;
        for _ in 0..n_mut {
            let i = (rng.next_u32() as usize) % b.len();
            b[i] = rng.next_u32() as u8;
        }
        let p = dir.path(&format!("m{trial}.gguf"));
        std::fs::write(&p, &b).unwrap();
        // どの結果でも panic しなければよい。開けたら全 API を一通り触る。
        if let Ok(f) = GgufFile::open(&p) {
            let _ = f.validate_layout();
            let _ = PleNgram::from_meta(&f);
            if let Some(t) = f.tensor_ref(PLE_TABLE_NAME) {
                if let Ok(ple) = PleTable::open(&t, &f) {
                    let mut out = vec![0f32; ple.n_dim()];
                    let _ = ple.gather_rows(&[0], &mut out);
                    let _ = ple.gather_rows_par(&[0], &mut out, 4);
                }
            }
        }
    }
}

#[test]
fn random_header_bytes_never_panic() {
    // ヘッダ解析 (先頭バッファ API) に任意のバイト列を渡す。Err か Ok のどちらでも
    // panic / OOB が無いことだけを見る (決定論的な擬似乱数)。
    let mut rng = Rng::new(0x4469_0050);
    for _ in 0..600 {
        let len = (rng.next_u32() % 512) as usize;
        let mut buf = vec![0u8; len];
        for x in buf.iter_mut() {
            *x = rng.next_u32() as u8;
        }
        // 一定割合で正しい magic を入れて、より深い経路も通す。
        if len >= 4 && rng.next_u32() & 1 == 0 {
            buf[..4].copy_from_slice(b"GGUF");
        }
        let _ = GgufHeader::parse(&buf);
    }
}
