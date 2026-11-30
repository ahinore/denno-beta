//! Task 3272: テンソルの次元・ストライド・バイト数計算の桁溢れ監査。
//!
//! 対象は `denno_engine` の公開 API で、極端な形 (0 次元 / `u64::MAX` /
//! ブロック境界に載らない行長 / 非 2 冪のブロック長) を渡したときに
//! **wrap も panic もしない**こと。CPU のみ・ファイル I/O は MTP の
//! safetensors ヘッダ 1 件だけ (一時ディレクトリに作り、テスト内で消す)。
//!
//! 監査した不変条件:
//! - GGUF ヘッダ: 次元積 / nbytes の桁溢れは `Err`、0 次元は要素数 1 に丸める、
//!   量子型の nbytes はブロック長で切り上げ (非 2 冪のブロック長を含む)。
//! - `embed_blocks_eligible`: 行バイト数と `n * row_bytes` の桁溢れは `false`。
//!   (unchecked 実装では wrap した積が `nbytes` と一致して true になり得る)
//! - `gguf_rows_quantized_chunked`: 行バイト数 / 総バイト数の桁溢れは `Err` で、
//!   `fill` を一度も呼ばない。
//! - `moe_expert::row_bytes`: `(n_in/blck)*type_size` の桁溢れは `Err`。
//! - `TensorRef::n_elements`: 桁溢れは飽和 (`u64::MAX`) し、checked 版は `None`。
//! - MTP safetensors の shape 積: 桁溢れは `Err` (data_offsets の検査へ進まない)。

use denno_engine::gguf::{embed_blocks_eligible, GgufError, GgufHeader, GgufTensorInfo, TensorRef};
use denno_engine::kquant::GgmlType;
use denno_engine::model::moe_expert;
use denno_engine::quant::{gguf_rows_quantized_chunked, QuantMode};

const MAGIC: u32 = 0x4655_4747;
const VERSION: u32 = 3;

// ggml type id (kquant::GgmlType::from_id)
const TY_F32: u32 = 0;
const TY_Q4_0: u32 = 2;
const TY_Q8_0: u32 = 8;
const TY_Q4K: u32 = 12;
const TY_Q5K: u32 = 13;

// ===== GGUF ヘッダ組み立て (テスト専用・最小) =====

struct Header {
    tensors: Vec<u8>,
    tensor_count: u64,
}

impl Header {
    fn new() -> Self {
        Header { tensors: Vec::new(), tensor_count: 0 }
    }

    fn tensor(&mut self, name: &str, dims: &[u64], ty_id: u32, offset: u64) -> &mut Self {
        self.tensors
            .extend_from_slice(&(name.len() as u64).to_le_bytes());
        self.tensors.extend_from_slice(name.as_bytes());
        self.tensors
            .extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            self.tensors.extend_from_slice(&d.to_le_bytes());
        }
        self.tensors.extend_from_slice(&ty_id.to_le_bytes());
        self.tensors.extend_from_slice(&offset.to_le_bytes());
        self.tensor_count += 1;
        self
    }

    fn build(&self) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&MAGIC.to_le_bytes());
        b.extend_from_slice(&VERSION.to_le_bytes());
        b.extend_from_slice(&self.tensor_count.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes()); // kv_count
        b.extend_from_slice(&self.tensors);
        b
    }
}

fn parse_one(dims: &[u64], ty_id: u32) -> Result<GgufHeader, GgufError> {
    let mut h = Header::new();
    h.tensor("t.weight", dims, ty_id, 0);
    let raw = h.build();
    // テンソル 1 本ぶんのデータ部を確保しておく (nbytes の範囲検査はしないが、
    // data_start がバッファ終端を超えないようにする)。
    let mut padded = raw;
    padded.resize(padded.len() + 4096, 0);
    GgufHeader::parse(&padded)
}

fn tensor_info(dims: [u64; 4], ty: GgmlType) -> GgufTensorInfo {
    GgufTensorInfo {
        name: "t".to_string(),
        file: 0,
        dims,
        ty,
        offset: 0,
        nbytes: 0,
    }
}

// ===== GGUF ヘッダ: 0 次元 / 桁溢れ / ブロック境界 =====

#[test]
fn zero_dims_clamp_to_one_element_and_one_block() {
    // ne = Π dims は 0 でも `max(1)` で 1 要素として扱う (既存仕様)。
    // F32: blck=1 -> 4 B。Q4_0: blck=32 -> 切り上げ 1 ブロック = 18 B。
    let f32_zero = parse_one(&[0], TY_F32).expect("0 次元 F32 は通る");
    assert_eq!(f32_zero.tensor("t.weight").unwrap().nbytes, 4);
    let q4_zero = parse_one(&[0, 5], TY_Q4_0).expect("0 次元 Q4_0 は通る");
    assert_eq!(q4_zero.tensor("t.weight").unwrap().nbytes, 18);
    assert_eq!(q4_zero.tensor("t.weight").unwrap().dims, [0, 5, 1, 1]);
}

#[test]
fn zero_rank_tensor_is_rejected() {
    let msg = parse_one(&[], TY_F32).expect_err("n_dims=0 は破損").0;
    assert!(msg.contains("n_dims=0"), "{msg}");
}

#[test]
fn dim_product_overflow_is_rejected() {
    for dims in [
        [u64::MAX, 2, 1, 1],
        [u64::MAX, u64::MAX, 1, 1],
        [1 << 40, 1 << 40, 1, 1],
    ] {
        let msg = parse_one(&dims, TY_F32)
            .expect_err("次元積の桁溢れが通った")
            .0;
        assert!(msg.contains("次元の積"), "dims={dims:?}: {msg}");
    }
}

#[test]
fn nbytes_overflow_is_rejected() {
    // 要素数は u64 に収まるが *4 で溢れる。
    let msg = parse_one(&[u64::MAX], TY_F32)
        .expect_err("nbytes の桁溢れが通った")
        .0;
    assert!(msg.contains("バイト数"), "{msg}");
    // 量子型でも同じ。Q8_0 は ts(34) > blck(32) なので u64::MAX 要素で溢れる。
    let msg = parse_one(&[u64::MAX], TY_Q8_0)
        .expect_err("量子型 nbytes の桁溢れが通った")
        .0;
    assert!(msg.contains("バイト数"), "{msg}");
    // 参考: Q4_0 は ts(18) < blck(32) なので u64::MAX 要素でも u64 に収まる。
    let q4 = parse_one(&[u64::MAX], TY_Q4_0).expect("Q4_0 の nbytes は収まる");
    assert_eq!(
        q4.tensor("t.weight").unwrap().nbytes,
        (u64::MAX / 32) * 18 + 18
    );
}

#[test]
fn quantized_nbytes_rounds_up_for_non_power_of_two_block_sizes() {
    // Q4_0: blck=32 / ts=18 -> 33 要素は 2 ブロック 36 B。
    assert_eq!(
        parse_one(&[33], TY_Q4_0).unwrap().tensor("t.weight").unwrap().nbytes,
        36
    );
    // Q8_0: blck=32 / ts=34 -> 1 要素でも 34 B。
    assert_eq!(
        parse_one(&[1], TY_Q8_0).unwrap().tensor("t.weight").unwrap().nbytes,
        34
    );
    // Q4_K: blck=256 / ts=144 -> 257 要素は 2 ブロック 288 B。
    assert_eq!(
        parse_one(&[257], TY_Q4K).unwrap().tensor("t.weight").unwrap().nbytes,
        288
    );
    // Q5_K: blck=256 / ts=176 -> 256 要素ちょうどは 1 ブロック 176 B。
    assert_eq!(
        parse_one(&[256], TY_Q5K).unwrap().tensor("t.weight").unwrap().nbytes,
        176
    );
}

// ===== embed_blocks_eligible: 行バイト数と積の桁溢れ =====

#[test]
fn embed_blocks_eligible_normal_case_is_true() {
    // k=64 (32 の倍数), row_bytes=36, n=3 -> 108 B。
    assert!(embed_blocks_eligible(Some(GgmlType::Q4_0), 64, 3, 108));
    // 行長がブロック境界に載らない / n=0 / 型違いは false。
    assert!(!embed_blocks_eligible(Some(GgmlType::Q4_0), 65, 3, 108));
    assert!(!embed_blocks_eligible(Some(GgmlType::Q4_0), 64, 0, 0));
    assert!(!embed_blocks_eligible(Some(GgmlType::Q8_0), 64, 3, 108));
    assert!(!embed_blocks_eligible(None, 64, 3, 108));
}

#[test]
fn embed_blocks_eligible_overflow_is_false_not_wrapped_true() {
    // k = 2^64-32 (32 の倍数)。row_bytes = (2^59-1)*18 は usize に収まるが、
    // n = usize::MAX との積は u64 で wrap する。wrap 値は 2^64-36 なので、
    // unchecked 実装は nbytes = 2^64-36 で true を返してしまう。
    let k = usize::MAX - 31;
    let wrapped = u64::MAX - 35; // = 2^64 - 36
    assert!(
        !embed_blocks_eligible(Some(GgmlType::Q4_0), k, usize::MAX, wrapped),
        "積の桁溢れを wrap させて true にした"
    );
    // 桁溢れしない nbytes でも false (積が一致しない)。
    assert!(!embed_blocks_eligible(Some(GgmlType::Q4_0), k, usize::MAX, 0));
    // 小さい k で n だけ巨大でも false。
    assert!(!embed_blocks_eligible(Some(GgmlType::Q4_0), 32, usize::MAX, u64::MAX));
}

// ===== gguf_rows_quantized_chunked: 行バイト数 / 総バイト数の桁溢れ =====

fn fill_must_not_run(_r0: usize, _rows: usize, _buf: &mut Vec<u8>) -> Result<(), String> {
    panic!("桁溢れなのに fill が呼ばれた");
}

#[test]
fn chunked_quant_rejects_row_bytes_overflow_before_alloc() {
    // Q8_0 は blck=32 / ts=34 (ts > blck) なので、(k/32)*34 が usize を溢れる
    // k が存在する。k = 2^64-32 のとき (2^59-1)*34 > usize::MAX。
    let k = usize::MAX - 31;
    let e = gguf_rows_quantized_chunked(
        GgmlType::Q8_0,
        QuantMode::Q4_0,
        k,
        1,
        1,
        fill_must_not_run,
    )
    .expect_err("行バイト数の桁溢れが通った");
    assert!(e.contains("溢れる"), "{e}");
}

#[test]
fn chunked_quant_rejects_total_bytes_overflow_before_alloc() {
    // Q4_0: row_bytes=18。n = usize::MAX で n*row_bytes が溢れる。
    // (この検査が無いと Q4Linear::zeros の確保で abort する)
    let e = gguf_rows_quantized_chunked(
        GgmlType::Q4_0,
        QuantMode::Q4_0,
        32,
        usize::MAX,
        usize::MAX,
        fill_must_not_run,
    )
    .expect_err("総バイト数の桁溢れが通った");
    assert!(e.contains("溢れる"), "{e}");
}

#[test]
fn chunked_quant_rejects_zero_and_unaligned_shapes() {
    let e = gguf_rows_quantized_chunked(GgmlType::Q4_0, QuantMode::Q4_0, 0, 1, 1, fill_must_not_run)
        .expect_err("k=0 が通った");
    assert!(e.contains("形状が不正"), "{e}");
    let e = gguf_rows_quantized_chunked(GgmlType::Q4_0, QuantMode::Q4_0, 32, 0, 1, fill_must_not_run)
        .expect_err("n=0 が通った");
    assert!(e.contains("形状が不正"), "{e}");
    let e = gguf_rows_quantized_chunked(GgmlType::Q4_0, QuantMode::Q4_0, 33, 1, 1, fill_must_not_run)
        .expect_err("k がブロック長の倍数でないのに通った");
    assert!(e.contains("倍数"), "{e}");
}

// ===== moe_expert::row_bytes: ブロック非整列と桁溢れ =====

#[test]
fn expert_row_bytes_checks_alignment_and_overflow() {
    // 正常値 (Q4_K 2560 要素 -> 10 ブロック x 144 = 1440 B)。
    assert_eq!(moe_expert::row_bytes(GgmlType::Q4K, 2560).unwrap(), 1440);
    // 0 / ブロック長の倍数でない。
    assert!(moe_expert::row_bytes(GgmlType::Q4K, 0).is_err());
    for (ty, bad) in [
        (GgmlType::Q4K, 257usize),
        (GgmlType::Q5K, 255),
        (GgmlType::Q5_1, 33),
        (GgmlType::Q8_0, 31),
    ] {
        assert!(moe_expert::row_bytes(ty, bad).is_err(), "{ty:?}/{bad}");
    }
    // F32 / F16 は blck=1 なので、巨大 n_in で *4 / *2 が溢れる。
    assert!(moe_expert::row_bytes(GgmlType::F32, usize::MAX).is_err());
    assert!(moe_expert::row_bytes(GgmlType::F16, usize::MAX).is_err());
    // Q8_0 (ts=34 > blck=32) は (n/32)*34 が溢れる n_in で Err。
    assert!(moe_expert::row_bytes(GgmlType::Q8_0, usize::MAX - 31).is_err());
}

// ===== TensorRef::n_elements: 飽和と checked 版 =====

#[test]
fn tensor_ref_n_elements_saturates_on_overflow() {
    let t = TensorRef {
        file: 0,
        info: tensor_info([u64::MAX, 4, 1, 1], GgmlType::F32),
    };
    assert_eq!(t.n_elements(), u64::MAX, "桁溢れが飽和していない");
    assert_eq!(t.n_elements_checked(), None);

    let ok = TensorRef {
        file: 0,
        info: tensor_info([64, 32, 4, 1], GgmlType::Q4K),
    };
    assert_eq!(ok.n_elements(), 64 * 32 * 4);
    assert_eq!(ok.n_elements_checked(), Some(64 * 32 * 4));
    // ne() は末尾の 1 を落とす。
    assert_eq!(ok.ne(), vec![64, 32, 4]);
}

// ===== MTP safetensors: shape 積の桁溢れ =====

#[test]
fn mtp_shape_product_overflow_is_rejected() {
    use denno_engine::model::mtp::{MtpConfig, MtpModel};

    let dir = std::env::temp_dir().join(format!(
        "denno_t3272_mtp_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let path = dir.join("mtp.safetensors");
    // shape の積が u64 を超える 1 テンソルだけの safetensors ヘッダ。
    let hdr = r#"{"big.weight":{"dtype":"F32","shape":[18446744073709551615,4],"data_offsets":[0,16]}}"#;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    bytes.extend_from_slice(hdr.as_bytes());
    bytes.extend_from_slice(&[0u8; 16]);
    std::fs::write(&path, &bytes).expect("write safetensors");

    let res = MtpModel::open_with_config(&path, MtpConfig::qwen38_flash_next());
    let e = match res {
        Ok(_) => panic!("shape 積の桁溢れが通った"),
        Err(e) => format!("{e}"),
    };
    assert!(
        e.contains("桁あふれ") || e.contains("収まらない"),
        "予期しないエラー: {e}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
