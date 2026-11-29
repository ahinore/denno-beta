//! task 945: decode full attention の KV を Q8_0 (32 要素ブロック) で持つ原型。
//!
//! 背景: qwen4exp の decode full attention は K/V を **f32 のまま** VRAM の
//! ミラー (`Q4AttnMirror`) に持つ (1 層 1 本 = `cap x kv_dim x 4 B`)。14k 文脈の
//! 実形 (`kv_dim=512`, full attention 12 層) では約 704 MiB が KV だけで消える。
//! Q8_0 (32 値 = f16 スケール 2 B + i8 x 32 = 34 B) にすると同じ行が 26.6 % に
//! なり、K/V ミラーの 73 % を返せる。
//!
//! このモジュールは **数値とゲートと PTX の読み込み** だけを持つ (デバイスに
//! 触らない = GPU 無しで単体テストできる):
//!
//! - [`pack_row`] / [`dequant_row`]: `.cu` の `dno_attn_kvq8_decode` と同じ
//!   ブロック定義。スケールは f16 に丸めた値を **そのまま** 量子化にも逆量子化
//!   にも使う (カーネル側と 1 bit も違えないため)。
//! - [`gate_on`]: `DENNO_CUDA_KV_Q8` (既定 off)。
//! - [`kvq8_kernels`]: `kernels/kernels_attn_kvq8.ptx` を実行時読み込み。
//!
//! レイアウト (ggml の Q8_0 と同じ):
//!
//! ```text
//! 1 行 = [kv_dim/32] ブロック、1 ブロック = 34 B
//!   +0 .. +1 : スケール d (f16 LE)
//!   +2 .. +33: 量子化値 q (i8 x 32)
//! 逆量子化: x = (f32)q * (f32)d
//! ```

use std::ffi::c_void;
use std::os::raw::c_char;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use anyhow::{bail, Result};

use super::{lib, ptx_entry_params, CUfunction, CUmodule, CUDA_SUCCESS};

/// 1 ブロックの要素数 (ggml Q8_0 と同じ)。
pub const Q8_K: usize = 32;
/// 1 ブロックのバイト数 (f16 スケール 2 B + i8 x 32)。
pub const Q8_BLOCK_BYTES: usize = 34;

/// 1 行あたりのバイト数。`kv_dim` が 32 の倍数でないと Q8_0 に載らない。
pub fn row_bytes(kv_dim: usize) -> Option<usize> {
    if kv_dim == 0 || kv_dim % Q8_K != 0 {
        return None;
    }
    Some(kv_dim / Q8_K * Q8_BLOCK_BYTES)
}

/// f16 (LE 2 バイト列) -> f32。ビット展開で書く (`__half2float` と全 65536
/// パターンで一致することを `kernels_exp_iq_v3.cu` の task 640 で確認済みの
/// 式と同じ。`.cu` 側も同じ式を使うので、ここが参照実装)。
pub(crate) fn f16_le_to_f32(b: [u8; 2]) -> f32 {
    let h = (b[0] as u32) | ((b[1] as u32) << 8);
    let sign = (h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1f;
    let man = h & 0x3ff;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            // 非正規化数: 仮数を正規化する
            let mut e: i32 = -14;
            let mut m = man;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// f32 -> f16 (LE 2 バイト列)。`half::f16` の丸め (round-to-nearest-even) と
/// 同じ。量子化のスケールはこの丸め後の値を使う。
pub(crate) fn f32_to_f16_le(x: f32) -> [u8; 2] {
    half::f16::from_f32(x).to_le_bytes()
}

/// 1 行を Q8_0 へ量子化する。`src.len()` は 32 の倍数、`dst` は
/// `src.len()/32*34` バイト。
///
/// ggml の `quantize_row_q8_0` と同じ定義 (maxabs / 127 をスケール、四捨五入、
/// ±127 にクランプ)。ただしスケールは **f16 に丸めた値** を量子化にも使う
/// (カーネルの逆量子化と完全に同じ値で割るため)。
pub fn pack_row(src: &[f32], dst: &mut [u8]) {
    debug_assert_eq!(src.len() % Q8_K, 0);
    debug_assert_eq!(dst.len(), src.len() / Q8_K * Q8_BLOCK_BYTES);
    for (bi, blk) in src.chunks_exact(Q8_K).enumerate() {
        let mut amax = 0.0f32;
        for &x in blk {
            let a = x.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let db = f32_to_f16_le(d);
        let df = f16_le_to_f32(db);
        let inv = if df > 0.0 { 1.0 / df } else { 0.0 };
        let o = bi * Q8_BLOCK_BYTES;
        dst[o..o + 2].copy_from_slice(&db);
        for (i, &x) in blk.iter().enumerate() {
            let q = (x * inv).round().clamp(-127.0, 127.0) as i8;
            dst[o + 2 + i] = q as u8;
        }
    }
}

/// Q8_0 の 1 行を f32 へ戻す (`x = (f32)q * (f32)d`)。テストの参照実装
/// (`.cu` の逆量子化と同じ式であることを [`tests::kernel_load_index_mirror_covers_exactly_once`]
/// が固定する)。task 3027: 監査 (統合テスト) から使うため cfg(test) を外した。
pub fn dequant_row(src: &[u8], dst: &mut [f32]) {
    debug_assert_eq!(src.len() % Q8_BLOCK_BYTES, 0);
    debug_assert_eq!(dst.len(), src.len() / Q8_BLOCK_BYTES * Q8_K);
    for (bi, blk) in src.chunks_exact(Q8_BLOCK_BYTES).enumerate() {
        let d = f16_le_to_f32([blk[0], blk[1]]);
        let o = bi * Q8_K;
        for i in 0..Q8_K {
            dst[o + i] = (blk[2 + i] as i8) as f32 * d;
        }
    }
}

/// 複数行をまとめて量子化する (`src.len() = rows * kv_dim`)。
pub fn pack_rows(src: &[f32], kv_dim: usize, dst: &mut [u8]) {
    let rb = row_bytes(kv_dim).expect("kv_dim は 32 の倍数");
    for (r, row) in src.chunks_exact(kv_dim).enumerate() {
        pack_row(row, &mut dst[r * rb..(r + 1) * rb]);
    }
}

/// 複数行をまとめて逆量子化する (テストの参照実装)。task 3027: 統合テストから
/// 使うため cfg(test) を外した。
pub fn dequant_rows(src: &[u8], kv_dim: usize, dst: &mut [f32]) {
    let rb = row_bytes(kv_dim).expect("kv_dim は 32 の倍数");
    for (r, blk) in src.chunks_exact(rb).enumerate() {
        dequant_row(blk, &mut dst[r * kv_dim..(r + 1) * kv_dim]);
    }
}

/// Q8_0 ミラーが f32 ミラーに対して何割になるか (テストと REPORT の見積り用)。
#[cfg(test)]
pub(crate) fn bytes_ratio(kv_dim: usize) -> Option<f64> {
    let rb = row_bytes(kv_dim)?;
    Some(rb as f64 / (kv_dim * 4) as f64)
}

// ---------------------------------------------------------------------------
// ゲート (`DENNO_CUDA_KV_Q8`、既定 off)
// ---------------------------------------------------------------------------

/// ゲートの解釈 (純関数)。既定 off。真値は `1` / `on` / `true` / `yes` だけ。
pub(crate) fn parse_gate(v: Option<&str>) -> bool {
    match v.map(|s| s.trim().to_ascii_lowercase()) {
        Some(s) => matches!(s.as_str(), "1" | "on" | "true" | "yes"),
        None => false,
    }
}

#[cfg(test)]
static GATE_FORCE: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

/// ゲートが開いているか。1 プロセス 1 回だけ env を読む。
pub(crate) fn gate_on() -> bool {
    #[cfg(test)]
    {
        let f = GATE_FORCE.load(Ordering::Relaxed);
        if f >= 0 {
            return f == 1;
        }
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_gate(std::env::var("DENNO_CUDA_KV_Q8").ok().as_deref()))
}

/// テスト用: env を介さずゲートを差し替える (`None` で env の解釈に戻す)。
#[cfg(test)]
pub(crate) fn set_gate_for_test(on: Option<bool>) {
    GATE_FORCE.store(
        match on {
            Some(true) => 1,
            Some(false) => 0,
            None => -1,
        },
        Ordering::Relaxed,
    );
}

/// Q8 ミラーと f32 ミラーを同居させるか (`DENNO_CUDA_KV_Q8_KEEP_F32`、既定 off)。
///
/// 既定 off = Q8 ミラーに載せた層の f32 ミラー行を **解放する** (VRAM を返す)。
/// 次の prefill はホスト KV から行を積み直す (ホストが正なので安全)。
/// A/B と「f32 を残した場合の VRAM」を見るために on にできる。
pub(crate) fn keep_f32_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_gate(std::env::var("DENNO_CUDA_KV_Q8_KEEP_F32").ok().as_deref()))
}

// ---------------------------------------------------------------------------
// PTX の読み込み
// ---------------------------------------------------------------------------

/// カーネルの引数の個数 (`.cu` の `dno_attn_kvq8_decode` と一致)。
/// 足りない引数を渡すと不定値で起動するので、載せる前に数える。
pub(crate) const KVQ8_NARGS: usize = 11;
/// 1 行の量子化カーネル (`dno_kvq8_pack_row`) の引数の個数。
pub(crate) const KVQ8_PACK_NARGS: usize = 5;

/// 実行時の統計 (lab のログで発火とフォールバックを数える)。
static KVQ8_CALLS: AtomicU64 = AtomicU64::new(0);
static KVQ8_FALLBACKS: AtomicU64 = AtomicU64::new(0);
/// ミラーへ積んだ行数 / 送ったバイト数 (f32 との比較用)。
static KVQ8_ROWS: AtomicU64 = AtomicU64::new(0);
static KVQ8_H2D_BYTES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn note_call(rows: usize, bytes: usize) {
    KVQ8_CALLS.fetch_add(1, Ordering::Relaxed);
    KVQ8_ROWS.fetch_add(rows as u64, Ordering::Relaxed);
    KVQ8_H2D_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);
}

pub(crate) fn note_fallback() {
    KVQ8_FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

/// `(calls, fallbacks, rows, h2d_bytes)`。
pub(crate) fn counters() -> (u64, u64, u64, u64) {
    (
        KVQ8_CALLS.load(Ordering::Relaxed),
        KVQ8_FALLBACKS.load(Ordering::Relaxed),
        KVQ8_ROWS.load(Ordering::Relaxed),
        KVQ8_H2D_BYTES.load(Ordering::Relaxed),
    )
}

/// PTX のパス。`DENNO_CUDA_KV_Q8_PTX` で差し替え可。
fn kvq8_ptx_path() -> std::path::PathBuf {
    match std::env::var("DENNO_CUDA_KV_Q8_PTX") {
        Ok(p) if !p.is_empty() => std::path::PathBuf::from(p),
        _ => std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("kernels")
            .join("kernels_attn_kvq8.ptx"),
    }
}

/// Q8_0 KV attention のカーネル。
pub(crate) struct Kvq8Kernels {
    /// プロセス終了まで保持する (unload しない)。
    _module: CUmodule,
    pub(crate) f_dec: CUfunction,
    /// 1 行を f32 -> Q8_0 へ量子化する (decode のデバイス連鎖は今トークンの行を
    /// デバイスにしか持たないため)。
    pub(crate) f_pack: CUfunction,
}

unsafe impl Send for Kvq8Kernels {}
unsafe impl Sync for Kvq8Kernels {}

/// PTX を 1 回だけ読む。読めない・entry が無い・引数の数が違う場合は `None`
/// を焼き付ける (呼び出し側は f32 経路へ静かに落ちる)。
pub(crate) fn kvq8_kernels() -> Option<&'static Kvq8Kernels> {
    static K: OnceLock<Option<Kvq8Kernels>> = OnceLock::new();
    K.get_or_init(|| {
        let path = kvq8_ptx_path();
        let mut image = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) => {
                eprintln!(
                    "[attn-kvq8] PTX が読めない ({}) : {e} → f32 の attention へ",
                    path.display()
                );
                return None;
            }
        };
        let text = String::from_utf8_lossy(&image).into_owned();
        if ptx_entry_params(&text, "dno_attn_kvq8_decode") != Some(KVQ8_NARGS) {
            eprintln!(
                "[attn-kvq8] PTX の dno_attn_kvq8_decode が {KVQ8_NARGS} 引数でない \
                 (再生成が必要) → f32 の attention へ"
            );
            return None;
        }
        if ptx_entry_params(&text, "dno_kvq8_pack_row") != Some(KVQ8_PACK_NARGS) {
            eprintln!(
                "[attn-kvq8] PTX の dno_kvq8_pack_row が {KVQ8_PACK_NARGS} 引数でない \
                 (再生成が必要) → f32 の attention へ"
            );
            return None;
        }
        image.push(0);
        let lib = lib().ok()?;
        let mut module: CUmodule = std::ptr::null_mut();
        unsafe {
            if (lib.module_load_data)(&mut module, image.as_ptr() as *const c_void) != CUDA_SUCCESS
            {
                eprintln!("[attn-kvq8] cuModuleLoadData 失敗 → f32 の attention へ");
                return None;
            }
        }
        let mut f_dec: CUfunction = std::ptr::null_mut();
        let mut f_pack: CUfunction = std::ptr::null_mut();
        unsafe {
            if (lib.module_get_function)(
                &mut f_dec,
                module,
                b"dno_attn_kvq8_decode\0".as_ptr() as *const c_char,
            ) != CUDA_SUCCESS
                || (lib.module_get_function)(
                    &mut f_pack,
                    module,
                    b"dno_kvq8_pack_row\0".as_ptr() as *const c_char,
                ) != CUDA_SUCCESS
            {
                eprintln!("[attn-kvq8] PTX にカーネルが無い (再生成が必要) → f32 の attention へ");
                return None;
            }
        }
        eprintln!(
            "[attn-kvq8] PTX ok: dno_attn_kvq8_decode nargs={KVQ8_NARGS}, \
             dno_kvq8_pack_row nargs={KVQ8_PACK_NARGS}"
        );
        Some(Kvq8Kernels {
            _module: module,
            f_dec,
            f_pack,
        })
    })
    .as_ref()
}

/// ミラー 1 本のバイト数 (`rows x row_bytes`)。f32 版との比較用。
#[cfg(test)]
pub(crate) fn mirror_bytes(rows: usize, kv_dim: usize) -> Option<usize> {
    Some(rows.checked_mul(row_bytes(kv_dim)?)?)
}

/// 不正な形を弾く (呼び出し側の門)。
pub(crate) fn check(kv_dim: usize) -> Result<usize> {
    match row_bytes(kv_dim) {
        Some(b) => Ok(b),
        None => bail!("kv_q8: kv_dim {kv_dim} が 32 の倍数でない"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 決定的な擬似乱数 (xorshift)。外部クレートに依存しない。
    fn rnd(state: &mut u64) -> f32 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        ((*state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    #[test]
    fn row_bytes_layout_matches_ggml_q8_0() {
        assert_eq!(row_bytes(0), None);
        assert_eq!(row_bytes(31), None);
        assert_eq!(row_bytes(32), Some(34));
        assert_eq!(row_bytes(512), Some(544));
        assert_eq!(row_bytes(2048), Some(2176));
        // 26.6 % (f32 比)
        let r = bytes_ratio(512).unwrap();
        assert!((r - 0.265625).abs() < 1e-12, "{r}");
    }

    #[test]
    fn f16_roundtrip_is_ieee() {
        for x in [0.0f32, 1.0, -1.0, 0.1, 1e-7, -3.5e-8, 65504.0, 1.0 / 3.0] {
            let b = f32_to_f16_le(x);
            let y = f16_le_to_f32(b);
            let expect = half::f16::from_f32(x).to_f32();
            assert_eq!(y.to_bits(), expect.to_bits(), "x={x}");
        }
        // 非正規化数のビットも half と同じ
        for h in [0x0001u16, 0x03ff, 0x8001, 0x7bff, 0x7c00, 0xfc00] {
            let b = h.to_le_bytes();
            let y = f16_le_to_f32(b);
            assert_eq!(
                y.to_bits(),
                half::f16::from_bits(h).to_f32().to_bits(),
                "{h:#06x}"
            );
        }
    }

    #[test]
    fn pack_dequant_roundtrip_error_is_bounded() {
        let mut st = 0x1234_5678_9abc_def0u64;
        for kv_dim in [32usize, 512, 2048] {
            let rb = row_bytes(kv_dim).unwrap();
            let x: Vec<f32> = (0..kv_dim).map(|_| rnd(&mut st) * 3.0).collect();
            let mut q = vec![0u8; rb];
            pack_row(&x, &mut q);
            let mut y = vec![0.0f32; kv_dim];
            dequant_row(&q, &mut y);
            for b in 0..kv_dim / Q8_K {
                let amax = x[b * Q8_K..(b + 1) * Q8_K]
                    .iter()
                    .fold(0.0f32, |m, v| m.max(v.abs()));
                let d = f16_le_to_f32([q[b * Q8_BLOCK_BYTES], q[b * Q8_BLOCK_BYTES + 1]]);
                // 丸め 1 回ぶん (0.5 d) + f16 スケールの相対誤差
                let tol = 0.5 * d + amax * 1e-3 + 1e-6;
                for i in 0..Q8_K {
                    let e = (y[b * Q8_K + i] - x[b * Q8_K + i]).abs();
                    assert!(e <= tol, "kv_dim={kv_dim} blk={b} i={i} err={e} tol={tol}");
                }
            }
        }
    }

    #[test]
    fn pack_is_exact_for_q8_representable_values() {
        // スケールが f16 で正確に表せる値 (2 の冪) なら往復は厳密。
        // ブロックの maxabs を 127*d にするとスケールが d ぴったりになる。
        let d = 1.0f32 / 128.0; // = 2^-7 (f16 で厳密)
        let x: Vec<f32> = (0..32)
            .map(|i| ((i as i32 % 255) - 127) as f32 * d)
            .collect();
        let mut q = vec![0u8; row_bytes(32).unwrap()];
        pack_row(&x, &mut q);
        let mut y = vec![0.0f32; 32];
        dequant_row(&q, &mut y);
        for i in 0..32 {
            assert!((y[i] - x[i]).abs() <= 1e-9, "i={i} {} vs {}", y[i], x[i]);
        }
    }

    #[test]
    fn pack_handles_zero_block() {
        let x = vec![0.0f32; 32];
        let mut q = vec![0xffu8; 34];
        pack_row(&x, &mut q);
        assert_eq!(&q[0..2], &[0, 0]);
        assert!(q[2..].iter().all(|&b| b == 0));
        let mut y = vec![1.0f32; 32];
        dequant_row(&q, &mut y);
        assert!(y.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn rows_pack_and_dequant_agree_with_row_functions() {
        let kv_dim = 64;
        let mut st = 0x0bad_c0de_1234_5678u64;
        let x: Vec<f32> = (0..kv_dim * 3).map(|_| rnd(&mut st)).collect();
        let rb = row_bytes(kv_dim).unwrap();
        let mut q = vec![0u8; rb * 3];
        pack_rows(&x, kv_dim, &mut q);
        let mut y = vec![0.0f32; kv_dim * 3];
        dequant_rows(&q, kv_dim, &mut y);
        for r in 0..3 {
            let mut q1 = vec![0u8; rb];
            pack_row(&x[r * kv_dim..(r + 1) * kv_dim], &mut q1);
            assert_eq!(&q[r * rb..(r + 1) * rb], &q1[..], "row {r}");
            let mut y1 = vec![0.0f32; kv_dim];
            dequant_row(&q1, &mut y1);
            assert_eq!(&y[r * kv_dim..(r + 1) * kv_dim], &y1[..], "row {r}");
        }
    }

    #[test]
    fn gate_truth_table() {
        assert!(!parse_gate(None));
        assert!(!parse_gate(Some("")));
        assert!(!parse_gate(Some("0")));
        assert!(!parse_gate(Some("off")));
        assert!(!parse_gate(Some("no")));
        for v in ["1", "on", "true", "yes", "ON", " True "] {
            assert!(parse_gate(Some(v)), "{v}");
        }
    }

    #[test]
    fn set_gate_for_test_overrides_env() {
        set_gate_for_test(Some(true));
        assert!(gate_on());
        set_gate_for_test(Some(false));
        assert!(!gate_on());
        set_gate_for_test(None);
        // env 未設定なので false
        assert!(!gate_on());
    }

    #[test]
    fn mirror_bytes_is_quarter_of_f32() {
        let rows = 14336;
        let b8 = mirror_bytes(rows, 512).unwrap();
        let b32 = rows * 512 * 4;
        assert_eq!(b8, rows * 544);
        assert!(b8 * 4 > b32 && b8 * 3 < b32); // 26.6 %
    }

    /// f64 の参照 attention (decode 1 トークン)。GQA: q head h は kv head
    /// `h / group` を見る。`q` は [heads*dh]、`k`/`v` は [len*kv_dim]。
    fn attn_ref_f64(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        len: usize,
        kv_dim: usize,
        dh: usize,
        group: usize,
        scale: f32,
    ) -> Vec<f64> {
        let heads = q.len() / dh;
        let mut out = vec![0.0f64; q.len()];
        for h in 0..heads {
            let kh = h / group;
            let off = kh * dh;
            let mut sc = Vec::with_capacity(len);
            let mut mx = f64::NEG_INFINITY;
            for j in 0..len {
                let mut s = 0.0f64;
                for d in 0..dh {
                    s += q[h * dh + d] as f64 * k[j * kv_dim + off + d] as f64;
                }
                let s = s * scale as f64;
                mx = mx.max(s);
                sc.push(s);
            }
            let mut sum = 0.0f64;
            for s in sc.iter_mut() {
                *s = (*s - mx).exp();
                sum += *s;
            }
            for j in 0..len {
                let p = sc[j] / sum;
                for d in 0..dh {
                    out[h * dh + d] += p * v[j * kv_dim + off + d] as f64;
                }
            }
        }
        out
    }

    /// Q8_0 に量子化した K/V での attention は、f32 の K/V での attention と
    /// どれだけ違うか (量子化だけの差)。参照は f64 で取る。
    #[test]
    fn attention_reference_parity_with_q8_kv() {
        let (dh, group, heads, len) = (32usize, 2usize, 4usize, 37usize);
        let n_kv = heads / group;
        let kv_dim = n_kv * dh;
        let mut st = 0x5eed_1234_9876_abcdu64;
        let q: Vec<f32> = (0..heads * dh).map(|_| rnd(&mut st)).collect();
        // K/V は「1 行 = 1 ベクトル」らしい値 (標準偏差 1 程度)
        let k: Vec<f32> = (0..len * kv_dim).map(|_| rnd(&mut st) * 1.5).collect();
        let v: Vec<f32> = (0..len * kv_dim).map(|_| rnd(&mut st) * 1.5).collect();
        let scale = 1.0f32 / (dh as f32).sqrt();

        // 1) Q8 へ量子化して戻す (カーネルが読む値と同じ)。
        let rb = row_bytes(kv_dim).unwrap();
        let mut kq = vec![0u8; len * rb];
        let mut vq = vec![0u8; len * rb];
        pack_rows(&k, kv_dim, &mut kq);
        pack_rows(&v, kv_dim, &mut vq);
        let mut k8 = vec![0.0f32; len * kv_dim];
        let mut v8 = vec![0.0f32; len * kv_dim];
        dequant_rows(&kq, kv_dim, &mut k8);
        dequant_rows(&vq, kv_dim, &mut v8);

        let out_f32 = attn_ref_f64(&q, &k, &v, len, kv_dim, dh, group, scale);
        let out_q8 = attn_ref_f64(&q, &k8, &v8, len, kv_dim, dh, group, scale);

        let mut max_abs = 0.0f64;
        let mut max_ref = 0.0f64;
        let mut worst_rel = 0.0f64;
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (a, b) in out_f32.iter().zip(out_q8.iter()) {
            max_abs = max_abs.max((a - b).abs());
            max_ref = max_ref.max(a.abs());
            worst_rel = worst_rel.max((a - b).abs() / a.abs().max(1e-3));
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        // 打ち消し合いで 0 に近い要素は相対誤差が暴れるので、判定は行列全体の
        // `max|diff| / max|ref|` と cos で取る (per-element の worst は記録だけ)。
        let rel = max_abs / max_ref;
        eprintln!(
            "[kv-q8] attention parity: max|diff|={max_abs:.3e} max|ref|={max_ref:.3e} \
             global_rel={rel:.3e} worst_elem_rel={worst_rel:.3e} cos={cos:.9}"
        );
        // 量子化だけの差 (Q8_0 は 32 値あたり 0.4 % 程度)。attention は softmax の
        // 重み付き平均なので差は縮む。
        assert!(max_abs < 5e-3, "max|diff|={max_abs:e}");
        assert!(rel < 1e-2, "global_rel={rel:e}");
        assert!(cos > 0.999_99, "cos={cos}");

        // 2) 参照パリティ: dequant した値をそのまま f32 の入力にした attention と、
        //    f64 真値の attention が一致すること (演算の写し間違いの検出)。
        let out_f64 = attn_ref_f64(&q, &k8, &v8, len, kv_dim, dh, group, scale);
        for (a, b) in out_q8.iter().zip(out_f64.iter()) {
            assert!((a - b).abs() <= 1e-12, "{a} vs {b}");
        }

        // 3) 再量子化は不動点 (pack(dequant(pack)) == pack)。
        let mut kq2 = vec![0u8; len * rb];
        pack_rows(&k8, kv_dim, &mut kq2);
        assert_eq!(kq, kq2, "再量子化が不動点でない");
    }

    /// `.cu` の `dno_kvq8_pack_row` の演算列をそのまま写した量子化。
    ///
    /// - maxabs は warp の xor 縮約 (16,8,4,2,1) で取る (fmaxf は丸め無しなので
    ///   順序に依らないが、.cu と同じ順で書く)。
    /// - スケールは f16 に丸めた値をそのまま量子化にも使う (`__float2half_rn`)。
    /// - 量子化は `roundf` (= Rust の f32::round、0 から遠い側) して ±127 にクランプ。
    fn pack_row_kernel_mirror(src: &[f32], dst: &mut [u8]) {
        for (bi, blk) in src.chunks_exact(Q8_K).enumerate() {
            let mut m = [0.0f32; 32];
            for lane in 0..32 {
                m[lane] = blk[lane].abs();
            }
            for off in [16usize, 8, 4, 2, 1] {
                let prev = m;
                for lane in 0..32 {
                    m[lane] = m[lane].max(prev[lane ^ off]);
                }
            }
            let amax = m[0];
            let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
            let dh = half::f16::from_f32(d); // __float2half_rn と同じ丸め
            let df = dh.to_f32(); // __half2float
            let inv = if df > 0.0 { 1.0 / df } else { 0.0 };
            let o = bi * Q8_BLOCK_BYTES;
            dst[o..o + 2].copy_from_slice(&dh.to_le_bytes());
            for lane in 0..32 {
                let q = (blk[lane] * inv).round().clamp(-127.0, 127.0) as i8;
                dst[o + 2 + lane] = q as u8;
            }
        }
    }

    /// ホストの量子化と **デバイスの量子化カーネルの写し** が同じバイト列を
    /// 作ること (1 トークン 1 行をデバイスで量子化しても、ホストで量子化した行と
    /// 同じ値になる = ミラーの行が経路によって変わらない)。
    #[test]
    fn kernel_pack_mirror_matches_host_pack() {
        let mut st = 0x2468_ace0_1357_9bdfu64;
        for kv_dim in [32usize, 512, 2048] {
            let rb = row_bytes(kv_dim).unwrap();
            // 0 のブロック・大きな値・小さな値 (f16 非正規化スケール) を混ぜる。
            let mut x: Vec<f32> = (0..kv_dim).map(|_| rnd(&mut st) * 3.0).collect();
            // ブロックごとに 0 / 極小 (f16 非正規化スケール) / 極大 を混ぜる。
            for i in 0..kv_dim {
                x[i] *= match (i / Q8_K) % 4 {
                    0 => 0.0,
                    1 => 1e-7,
                    2 => 1e4,
                    _ => 1.0,
                };
            }
            let mut a = vec![0u8; rb];
            let mut b = vec![0u8; rb];
            pack_row(&x, &mut a);
            pack_row_kernel_mirror(&x, &mut b);
            assert_eq!(
                a, b,
                "kv_dim={kv_dim}: ホストとカーネル写しのバイト列が違う"
            );
        }
    }

    /// `.cu` の協調ロードの索引算術をそのまま写して、1 要素の取りこぼし・
    /// 重複・別ブロック読みが無いことを確かめる (GPU 無しでできる検証)。
    #[test]
    fn kernel_load_index_mirror_covers_exactly_once() {
        let kv_dim = 512; // n_kv=2, dh=256
        let dh = 256;
        let n_kv = kv_dim / dh;
        let rb = row_bytes(kv_dim).unwrap();
        let mut st = 0xfeed_face_dead_beefu64;
        // 行ごとに違う値を作る (行の取り違えを検出できるように)
        let rows = 7usize;
        let x: Vec<f32> = (0..rows * kv_dim).map(|_| rnd(&mut st) * 2.0).collect();
        let mut q = vec![0u8; rows * rb];
        pack_rows(&x, kv_dim, &mut q);
        let mut y = vec![0.0f32; rows * kv_dim];
        dequant_rows(&q, kv_dim, &mut y);

        for kh in 0..n_kv {
            let kh_off = kh * dh;
            let dh4 = dh / 4;
            // n 行ぶんのタイルを 1 スレッドずつ回す (カーネルの f ループ)
            let n = 4usize; // tile のつもり
            let nthreads = 7usize; // 端数を出す (block 32*group=384 でも同じ式)
            let mut seen = vec![false; n * dh];
            let nf4 = n * dh4;
            // スレッド tid が f = tid, tid+nthreads, ... を持つ (blockDim の写し)
            for tid in 0..nthreads {
                let mut f = tid;
                while f < nf4 {
                    let row = f / dh4;
                    let c4 = f - row * dh4;
                    let e = kh_off + c4 * 4;
                    let blk = e >> 5;
                    let inb = e & 31;
                    assert!(inb + 3 < Q8_K, "4 要素が 1 ブロックを跨いだ");
                    let off = (row * rb) + blk * Q8_BLOCK_BYTES;
                    let d = f16_le_to_f32([q[off], q[off + 1]]);
                    for j in 0..4 {
                        let v = (q[off + 2 + inb + j] as i8) as f32 * d;
                        let idx = row * dh + c4 * 4 + j;
                        assert!(!seen[idx], "重複: row={row} idx={idx}");
                        seen[idx] = true;
                        assert_eq!(
                            v.to_bits(),
                            y[row * kv_dim + kh_off + c4 * 4 + j].to_bits(),
                            "row={row} kh={kh} c4={c4} j={j}"
                        );
                    }
                    f += nthreads;
                }
            }
            assert!(seen.iter().all(|&s| s), "取りこぼし: {seen:?}");
        }
    }
}
