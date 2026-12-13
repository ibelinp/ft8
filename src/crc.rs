//! The CRC over the source-encoded message. Ported from ft8_lib's `crc.c`,
//! then made generic so FT8 (CRC-14) and JS8 (CRC-12) share one routine.
//!
//! The free functions (`compute`, `add`, `extract`, `check`) are the FT8 ones
//! and keep their original behaviour; other protocols use a [`CrcSpec`].

use crate::constants::{CRC_POLYNOMIAL, CRC_WIDTH};

/// Everything that differs between the CRCs this crate knows.
///
/// The CRC sits directly after the payload bits, and is computed over the
/// payload zero-extended to `covered_bits`. Both CRCs here are the plain
/// MSB-first shift register with the top bit implicit, so
/// "zero-extended to `covered_bits`" is the whole difference in coverage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrcSpec {
    /// CRC width in bits.
    pub width: u32,
    /// Polynomial, leading 1 implicit.
    pub poly: u16,
    /// Payload bits the CRC protects; the CRC is stored right after them.
    pub payload_bits: usize,
    /// Bits run through the register: the payload plus zero padding.
    pub covered_bits: usize,
    /// XORed into the result. Lets a protocol make its CRC differ from another
    /// that uses the same polynomial, so their frames never pass each other's check.
    pub xor_out: u16,
}

/// FT8 / FT4: CRC-14 over 77 bits zero-extended to 82.
pub const FT8_CRC: CrcSpec = CrcSpec {
    width: CRC_WIDTH,
    poly: CRC_POLYNOMIAL,
    payload_bits: 77,
    covered_bits: 82,
    xor_out: 0,
};

/// JS8: CRC-12 (poly 0xC06) over 75 bits, XORed with 42.
///
/// JS8Call computes it as an *augmented* CRC over 88 bits (75 + 13 zeros):
/// `boost::augmented_crc<12, 0xC06>(11 bytes) ^ 42`. An augmented CRC over
/// n + W bits equals this module's direct CRC over n bits, so that is 76 bits
/// here. The test vectors below were checked against Boost itself.
pub const JS8_CRC: CrcSpec = CrcSpec {
    width: 12,
    poly: 0xC06,
    payload_bits: 75,
    covered_bits: 76,
    xor_out: 42,
};

#[inline]
fn get_bit(buf: &[u8], i: usize) -> u16 {
    ((buf[i / 8] >> (7 - (i % 8))) & 1) as u16
}

#[inline]
fn set_bit(buf: &mut [u8], i: usize, v: u16) {
    let mask = 0x80u8 >> (i % 8);
    if v & 1 != 0 {
        buf[i / 8] |= mask;
    } else {
        buf[i / 8] &= !mask;
    }
}

impl CrcSpec {
    #[inline]
    fn mask(&self) -> u16 {
        ((1u32 << self.width) - 1) as u16
    }

    /// Modulo-2 division over the first `num_bits` of `message`, MSB first,
    /// with no XOR applied. `message` must be zero past `num_bits` up to the
    /// end of the last byte it touches.
    pub fn remainder(&self, message: &[u8], num_bits: usize) -> u16 {
        let topbit = 1u16 << (self.width - 1);
        let mut remainder: u16 = 0;
        let mut idx_byte = 0;
        for idx_bit in 0..num_bits {
            if idx_bit % 8 == 0 {
                remainder ^= (message[idx_byte] as u16) << (self.width - 8);
                idx_byte += 1;
            }
            remainder = if remainder & topbit != 0 {
                (remainder << 1) ^ self.poly
            } else {
                remainder << 1
            };
        }
        remainder & self.mask()
    }

    /// The CRC of the payload at the front of `buf`, ignoring anything stored
    /// after it.
    pub fn calculate(&self, buf: &[u8]) -> u16 {
        let mut scratch = [0u8; 16];
        for i in 0..self.payload_bits {
            set_bit(&mut scratch, i, get_bit(buf, i));
        }
        self.remainder(&scratch, self.covered_bits) ^ self.xor_out
    }

    /// The CRC stored after the payload.
    pub fn extract(&self, buf: &[u8]) -> u16 {
        (0..self.width as usize).fold(0u16, |acc, i| {
            (acc << 1) | get_bit(buf, self.payload_bits + i)
        })
    }

    /// Copy the payload into `out`, clear everything after it, and store the CRC
    /// directly after the payload. `out` must hold payload + CRC bits.
    pub fn add(&self, payload: &[u8], out: &mut [u8]) {
        out.fill(0);
        for i in 0..self.payload_bits {
            set_bit(out, i, get_bit(payload, i));
        }
        let crc = self.calculate(out);
        for i in 0..self.width as usize {
            set_bit(
                out,
                self.payload_bits + i,
                crc >> (self.width as usize - 1 - i),
            );
        }
    }

    /// Does the stored CRC match the payload?
    pub fn check(&self, buf: &[u8]) -> bool {
        self.calculate(buf) == self.extract(buf)
    }
}

/// FT8: modulo-2 division over `num_bits` of `message` (MSB first).
pub fn compute(message: &[u8], num_bits: usize) -> u16 {
    FT8_CRC.remainder(message, num_bits)
}

/// FT8: pull the transmitted CRC out of a 91-bit payload (bits 77..91).
pub fn extract(a91: &[u8]) -> u16 {
    FT8_CRC.extract(a91)
}

/// FT8: append the CRC to a 77-bit payload, yielding the 91 bits the LDPC
/// encoder takes. The CRC covers the payload zero-extended from 77 to 82 bits,
/// which is why the spare bits are cleared first — get that wrong and every
/// message fails its own checksum.
pub fn add(payload: &[u8], a91: &mut [u8]) {
    FT8_CRC.add(payload, &mut a91[..12]);
}

/// FT8: does a 91-bit payload carry a CRC matching its own contents?
pub fn check(a91: &[u8]) -> bool {
    FT8_CRC.check(a91)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MASK: u16 = (1 << CRC_WIDTH) - 1;

    /// A CRC that always returns zero, or ignores its input, would still pass a
    /// naive round-trip. Pin the actual value and check it moves with the data.
    #[test]
    fn add_then_extract_round_trips() {
        let payload = [
            0x12u8, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0, 0x11, 0x22, 0, 0,
        ];
        let mut a91 = [0u8; 12];
        add(&payload, &mut a91);
        let stored = extract(&a91);
        assert!(check(&a91), "freshly added CRC must verify");
        assert_ne!(
            stored, 0,
            "a zero CRC here would mean the function is inert"
        );

        // The first 77 bits must be preserved exactly.
        assert_eq!(a91[..9], payload[..9]);
        assert_eq!(a91[9] & 0xF8, payload[9] & 0xF8);
    }

    #[test]
    fn detects_a_single_flipped_bit() {
        let payload = [
            0x12u8, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0, 0x11, 0x22, 0, 0,
        ];
        let mut a91 = [0u8; 12];
        add(&payload, &mut a91);
        for bit in 0..77 {
            let mut bad = a91;
            bad[bit / 8] ^= 0x80 >> (bit % 8);
            assert!(!check(&bad), "flipping payload bit {bit} went undetected");
        }
    }

    #[test]
    fn width_is_14_bits() {
        for seed in 0u8..64 {
            let payload = [seed; 12];
            let mut a91 = [0u8; 12];
            add(&payload, &mut a91);
            assert!(extract(&a91) <= MASK, "CRC wider than 14 bits");
        }
    }

    /// The generic path must give the pre-refactor FT8 answer bit for bit:
    /// the ft8_lib routine, written out the way it was before.
    #[test]
    fn ft8_matches_the_original_routine() {
        fn original(message: &[u8], num_bits: usize) -> u16 {
            const TOPBIT: u16 = 1 << (CRC_WIDTH - 1);
            let mut r: u16 = 0;
            let mut idx = 0;
            for b in 0..num_bits {
                if b % 8 == 0 {
                    r ^= (message[idx] as u16) << (CRC_WIDTH - 8);
                    idx += 1;
                }
                r = if r & TOPBIT != 0 {
                    (r << 1) ^ CRC_POLYNOMIAL
                } else {
                    r << 1
                };
            }
            r & MASK
        }
        let mut s = 7u64;
        for _ in 0..500 {
            let mut a = [0u8; 12];
            for b in a.iter_mut() {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *b = (s >> 40) as u8;
            }
            let mut z = a;
            z[9] &= 0xF8;
            z[10] = 0;
            z[11] = 0;
            assert_eq!(FT8_CRC.calculate(&a), original(&z, 82));
        }
    }

    /// Pack a JS8 frame (12 chars of the 64-char alphabet + 3-bit i3) the way
    /// JS8_SPEC.md §3.2 does, into 75 bits MSB first.
    pub(crate) fn js8_payload(frame: &str, i3: u8) -> [u8; 12] {
        const A: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-+";
        let mut v: u128 = 0;
        for c in frame.bytes() {
            v = (v << 6) | A.iter().position(|&x| x == c).unwrap() as u128;
        }
        v = (v << 3) | i3 as u128;
        let mut out = [0u8; 12];
        for i in 0..75 {
            set_bit(&mut out, i, ((v >> (74 - i)) & 1) as u16);
        }
        out
    }

    /// js8 repo tests/vectors.json "crc12"; each value was also produced by
    /// `boost::augmented_crc<12, 0xC06>(...) ^ 42`, which is what JS8Call runs.
    #[test]
    fn js8_crc_matches_boost_vectors() {
        for (frame, i3, want) in [
            ("000000000000", 0u8, 42u16),
            ("SN5-lUuJkby0", 1, 2966),
            ("++++++++++++", 7, 3716),
        ] {
            let p = js8_payload(frame, i3);
            assert_eq!(JS8_CRC.calculate(&p), want, "{frame} i3={i3}");
            let mut a87 = [0u8; 12];
            JS8_CRC.add(&p, &mut a87);
            assert_eq!(JS8_CRC.extract(&a87), want);
            assert!(JS8_CRC.check(&a87));
        }
    }

    #[test]
    fn js8_detects_every_single_bit_flip() {
        let mut a87 = [0u8; 12];
        JS8_CRC.add(&js8_payload("SN5-lUuJkby0", 3), &mut a87);
        for bit in 0..87 {
            let mut bad = a87;
            bad[bit / 8] ^= 0x80 >> (bit % 8);
            assert!(!JS8_CRC.check(&bad), "bit {bit} undetected");
        }
    }
}
