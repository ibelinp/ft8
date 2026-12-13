//! LDPC(174,k): encoder, parity check, and the belief-propagation decoder.
//! Ported from ft8_lib's `ldpc.c` and the `encode174` half of `encode.c`,
//! then made table-driven so two codes share it:
//!
//! - FT8/FT4: LDPC(174,91). Codeword = 91 payload bits (77 message + 14 CRC)
//!   followed by 83 parity bits.
//! - JS8: LDPC(174,87), the code FT8 used before WSJT-X 2.0. Codeword = 87
//!   parity bits followed by 87 payload bits (72 message + 3 i3 + 12 CRC),
//!   the order JS8 sends them in.
//!
//! The free functions (`check`, `encode`, `bp_decode`) are the FT8 code and keep
//! their original signatures; other codes go through an [`LdpcCode`].

use crate::constants::{
    LDPC_GENERATOR, LDPC_K, LDPC_K_BYTES, LDPC_M, LDPC_MN, LDPC_N, LDPC_NM, LDPC_NUM_ROWS,
};
use crate::constants_js8::{JS8_LDPC_GENERATOR, JS8_LDPC_MN, JS8_LDPC_NM, JS8_LDPC_NUM_ROWS};

/// The most parity checks any supported code has (JS8: 87).
const MAX_M: usize = 87;

/// An LDPC code of length [`LDPC_N`], described by its tables.
///
/// `nm` and `mn` are 1-based with 0 as padding, the convention ft8_lib uses.
#[derive(Clone, Copy, Debug)]
pub struct LdpcCode {
    /// Payload bits, CRC included.
    pub k: usize,
    /// Parity bits; `k + m == LDPC_N`.
    pub m: usize,
    /// Codeword layout: parity first (JS8) or payload first (FT8).
    pub parity_first: bool,
    /// Row `i` gives parity bit `i`: the payload bits, packed MSB first, to XOR.
    pub generator: &'static [[u8; 12]],
    /// Codeword bits taking part in each check, 1-based, padded with 0.
    pub nm: &'static [[u8; 7]],
    /// Live entries per row of `nm`.
    pub num_rows: &'static [u8],
    /// The 3 checks each codeword bit is in, 1-based.
    pub mn: &'static [[u8; 3]; LDPC_N],
}

/// FT8 / FT4.
pub const FT8_LDPC: LdpcCode = LdpcCode {
    k: LDPC_K,
    m: LDPC_M,
    parity_first: false,
    generator: &LDPC_GENERATOR,
    nm: &LDPC_NM,
    num_rows: &LDPC_NUM_ROWS,
    mn: &LDPC_MN,
};

/// JS8 (all submodes).
pub const JS8_LDPC: LdpcCode = LdpcCode {
    k: 87,
    m: 87,
    parity_first: true,
    generator: &JS8_LDPC_GENERATOR,
    nm: &JS8_LDPC_NM,
    num_rows: &JS8_LDPC_NUM_ROWS,
    mn: &JS8_LDPC_MN,
};

/// Rational approximations, kept bit-for-bit from ft8_lib. They are not just an
/// optimisation: the decoder's convergence behaviour — and so which marginal
/// signals decode — depends on their exact shape, so "improving" them to
/// `f32::tanh` would silently change results.
fn fast_tanh(x: f32) -> f32 {
    if x < -4.97 {
        return -1.0;
    }
    if x > 4.97 {
        return 1.0;
    }
    let x2 = x * x;
    let a = x * (945.0 + x2 * (105.0 + x2));
    let b = 945.0 + x2 * (420.0 + x2 * 15.0);
    a / b
}

fn fast_atanh(x: f32) -> f32 {
    let x2 = x * x;
    let a = x * (945.0 + x2 * (-735.0 + x2 * 64.0));
    let b = 945.0 + x2 * (-1050.0 + x2 * 225.0);
    a / b
}

impl LdpcCode {
    /// Where the payload bits start in a codeword.
    #[inline]
    pub fn payload_offset(&self) -> usize {
        if self.parity_first {
            self.m
        } else {
            0
        }
    }

    #[inline]
    fn parity_offset(&self) -> usize {
        if self.parity_first {
            0
        } else {
            self.k
        }
    }

    /// The payload bits of a codeword, one byte per bit.
    pub fn payload<'a>(&self, codeword: &'a [u8; LDPC_N]) -> &'a [u8] {
        &codeword[self.payload_offset()..self.payload_offset() + self.k]
    }

    /// Number of failed parity checks; 0 means a valid codeword.
    pub fn check(&self, codeword: &[u8; LDPC_N]) -> usize {
        match self.m {
            LDPC_M => self.fixed::<LDPC_M>().check(codeword),
            MAX_M => self.fixed::<MAX_M>().check(codeword),
            _ => unreachable!("no LDPC code with {} checks", self.m),
        }
    }

    /// The tables as fixed-size arrays. The decoder's inner loops are the hot
    /// path of the whole crate; with the sizes known at compile time the bounds
    /// checks fold away, which with slices cost ~13% of decode time.
    fn fixed<const M: usize>(&self) -> Fixed<'static, M> {
        Fixed {
            nm: self.nm.try_into().expect("nm has m rows"),
            num_rows: self.num_rows.try_into().expect("num_rows has m entries"),
            mn: self.mn,
        }
    }

    /// Encode `k` payload bits (packed MSB first, unused bits zero) into a
    /// 174-bit codeword, returned as one byte per bit.
    pub fn encode(&self, message: &[u8]) -> [u8; LDPC_N] {
        let k_bytes = self.k.div_ceil(8);
        let mut out = [0u8; LDPC_N];
        let (po, qo) = (self.payload_offset(), self.parity_offset());
        for i in 0..self.k {
            out[po + i] = (message[i / 8] >> (7 - (i % 8))) & 1;
        }
        for i in 0..self.m {
            let mut nsum = 0u32;
            for j in 0..k_bytes {
                nsum ^= (message[j] & self.generator[i][j]).count_ones();
            }
            out[qo + i] = (nsum & 1) as u8;
        }
        out
    }

    /// Belief-propagation decode of 174 log-likelihoods (`log P(0)/P(1)`).
    ///
    /// Returns the hard-decision bits and the smallest parity-error count seen;
    /// 0 means a clean codeword. ft8_lib also ships a sum-product decoder, but it
    /// allocates two 83×174 f32 planes (~115 kB of stack) and `decode.c` does not
    /// use it — this one needs under 3 kB, which matters in wasm.
    pub fn bp_decode(&self, codeword: &[f32; LDPC_N], max_iters: usize) -> ([u8; LDPC_N], usize) {
        match self.m {
            LDPC_M => self.fixed::<LDPC_M>().bp_decode(codeword, max_iters),
            MAX_M => self.fixed::<MAX_M>().bp_decode(codeword, max_iters),
            _ => unreachable!("no LDPC code with {} checks", self.m),
        }
    }
}

/// An [`LdpcCode`]'s parity-check tables with `M` fixed at compile time.
struct Fixed<'a, const M: usize> {
    nm: &'a [[u8; 7]; M],
    num_rows: &'a [u8; M],
    mn: &'a [[u8; 3]; LDPC_N],
}

impl<const M: usize> Fixed<'_, M> {
    fn check(&self, codeword: &[u8; LDPC_N]) -> usize {
        let mut errors = 0;
        for m in 0..M {
            let mut x = 0u8;
            for i in 0..self.num_rows[m] as usize {
                x ^= codeword[self.nm[m][i] as usize - 1];
            }
            if x != 0 {
                errors += 1;
            }
        }
        errors
    }

    fn bp_decode(&self, codeword: &[f32; LDPC_N], max_iters: usize) -> ([u8; LDPC_N], usize) {
        let mut tov = [[0.0f32; 3]; LDPC_N];
        let mut toc = [[0.0f32; 7]; M];
        let mut plain = [0u8; LDPC_N];
        let mut min_errors = M;

        for _ in 0..max_iters {
            // Hard decision from the current beliefs (tov is zero on the first pass).
            let mut plain_sum = 0u32;
            for n in 0..LDPC_N {
                plain[n] = ((codeword[n] + tov[n][0] + tov[n][1] + tov[n][2]) > 0.0) as u8;
                plain_sum += plain[n] as u32;
            }
            // All-zeros satisfies every parity check but is not a legal message, so
            // converging there means we have lost the signal, not found it.
            if plain_sum == 0 {
                break;
            }

            let errors = self.check(&plain);
            if errors < min_errors {
                min_errors = errors;
                if errors == 0 {
                    break;
                }
            }

            // Bits → checks.
            for m in 0..M {
                for n_idx in 0..self.num_rows[m] as usize {
                    let n = self.nm[m][n_idx] as usize - 1;
                    let mut tnm = codeword[n];
                    for m_idx in 0..3 {
                        if self.mn[n][m_idx] as usize - 1 != m {
                            tnm += tov[n][m_idx];
                        }
                    }
                    toc[m][n_idx] = fast_tanh(-tnm / 2.0);
                }
            }

            // Checks → bits.
            for n in 0..LDPC_N {
                for m_idx in 0..3 {
                    let m = self.mn[n][m_idx] as usize - 1;
                    let mut tmn = 1.0f32;
                    for n_idx in 0..self.num_rows[m] as usize {
                        if self.nm[m][n_idx] as usize - 1 != n {
                            tmn *= toc[m][n_idx];
                        }
                    }
                    tov[n][m_idx] = -2.0 * fast_atanh(tmn);
                }
            }
        }

        (plain, min_errors)
    }
}

/// FT8: number of failed parity checks; 0 means a valid codeword.
pub fn check(codeword: &[u8; LDPC_N]) -> usize {
    FT8_LDPC.check(codeword)
}

/// FT8: encode 91 payload bits (12 bytes, MSB first) into a 174-bit codeword,
/// returned as one byte per bit.
pub fn encode(message: &[u8; LDPC_K_BYTES]) -> [u8; LDPC_N] {
    FT8_LDPC.encode(message)
}

/// FT8: belief-propagation decode; see [`LdpcCode::bp_decode`].
pub fn bp_decode(codeword: &[f32; LDPC_N], max_iters: usize) -> ([u8; LDPC_N], usize) {
    FT8_LDPC.bp_decode(codeword, max_iters)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random payloads — no rand dependency, and a failure
    /// reproduces exactly.
    fn payload(seed: u64) -> [u8; LDPC_K_BYTES] {
        let mut s = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mut m = [0u8; LDPC_K_BYTES];
        for b in m.iter_mut() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *b = (s >> 33) as u8;
        }
        m[11] &= 0xE0; // 91 bits used of 96; keep the pad clear
        m
    }

    /// The tables and the encoder have to agree before anything else can be
    /// trusted: an encoded word must satisfy every parity check by construction.
    #[test]
    fn encoded_words_are_valid_codewords() {
        for seed in 0..64 {
            let cw = encode(&payload(seed));
            assert_eq!(check(&cw), 0, "seed {seed} encoded to an invalid codeword");
        }
    }

    /// Soft-decision input with no noise: the decoder must return exactly the
    /// bits that went in.
    #[test]
    fn decodes_a_clean_codeword() {
        for seed in 0..32 {
            let cw = encode(&payload(seed));
            let mut llr = [0.0f32; LDPC_N];
            for i in 0..LDPC_N {
                llr[i] = if cw[i] == 1 { 4.0 } else { -4.0 };
            }
            let (plain, errors) = bp_decode(&llr, 20);
            assert_eq!(errors, 0, "seed {seed} failed to converge");
            assert_eq!(plain, cw, "seed {seed} decoded to the wrong codeword");
        }
    }

    /// The point of the code. LDPC(174,91) should shrug off a handful of
    /// flipped bits; if the Nm/Mn tables were transposed or off by one this is
    /// what would catch it, since clean decoding alone would still pass.
    #[test]
    fn corrects_flipped_bits() {
        let mut recovered = 0;
        for seed in 0..32 {
            let cw = encode(&payload(seed));
            let mut llr = [0.0f32; LDPC_N];
            for i in 0..LDPC_N {
                llr[i] = if cw[i] == 1 { 4.0 } else { -4.0 };
            }
            // Flip 6 bits, spread across the word.
            for k in 0..6 {
                let i = (seed as usize * 7 + k * 29) % LDPC_N;
                llr[i] = -llr[i];
            }
            let (plain, errors) = bp_decode(&llr, 30);
            if errors == 0 && plain == cw {
                recovered += 1;
            }
        }
        assert!(
            recovered >= 30,
            "only {recovered}/32 recovered from 6 bit errors"
        );
    }

    /// Noise with no signal must not produce a confident answer.
    #[test]
    fn rejects_garbage() {
        let mut llr = [0.0f32; LDPC_N];
        let mut s = 12345u64;
        for v in llr.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = ((s >> 40) as i32 as f32 % 200.0) / 100.0 - 1.0;
        }
        let (_, errors) = bp_decode(&llr, 30);
        assert!(errors > 0, "random LLRs decoded to a valid codeword");
    }

    fn js8_payload(seed: u64) -> [u8; 12] {
        let mut m = payload(seed);
        m[10] &= 0xFE; // 87 bits used
        m[11] = 0;
        m
    }

    /// The JS8 tables (generated from the js8 repo) must agree with each other
    /// in the parity-first layout: every encoded word passes every check.
    #[test]
    fn js8_encoded_words_are_valid_codewords() {
        for seed in 0..64 {
            let msg = js8_payload(seed);
            let cw = JS8_LDPC.encode(&msg);
            assert_eq!(JS8_LDPC.check(&cw), 0, "seed {seed}");
            // Payload sits after the 87 parity bits, untouched.
            for i in 0..87 {
                assert_eq!(cw[87 + i], (msg[i / 8] >> (7 - i % 8)) & 1);
            }
        }
    }

    /// Mn and Nm must describe the same graph, or BP silently mis-routes.
    #[test]
    fn js8_tables_are_transposes() {
        for (bit, checks) in JS8_LDPC.mn.iter().enumerate() {
            for &chk in checks {
                let row = &JS8_LDPC.nm[chk as usize - 1];
                assert!(
                    row.iter().any(|&b| b as usize == bit + 1),
                    "bit {bit} / check {chk}"
                );
            }
        }
        let edges: usize = JS8_LDPC.num_rows.iter().map(|&n| n as usize).sum();
        assert_eq!(edges, 3 * LDPC_N);
    }

    #[test]
    fn js8_corrects_flipped_bits() {
        let mut recovered = 0;
        for seed in 0..32 {
            let cw = JS8_LDPC.encode(&js8_payload(seed));
            let mut llr = [0.0f32; LDPC_N];
            for i in 0..LDPC_N {
                llr[i] = if cw[i] == 1 { 4.0 } else { -4.0 };
            }
            for k in 0..6 {
                let i = (seed as usize * 7 + k * 29) % LDPC_N;
                llr[i] = -llr[i];
            }
            let (plain, errors) = JS8_LDPC.bp_decode(&llr, 30);
            if errors == 0 && plain == cw {
                recovered += 1;
            }
        }
        assert!(
            recovered >= 30,
            "only {recovered}/32 recovered from 6 bit errors"
        );
    }

    /// The two codes are not interchangeable: an FT8 codeword fails JS8's checks.
    #[test]
    fn codes_do_not_cross_validate() {
        let cw = FT8_LDPC.encode(&payload(3));
        assert!(JS8_LDPC.check(&cw) > 0);
        let cw = JS8_LDPC.encode(&js8_payload(3));
        assert!(FT8_LDPC.check(&cw) > 0);
    }
}
