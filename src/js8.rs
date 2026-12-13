//! JS8, physical layer only: frames in, tones and audio out, and decoding via
//! [`Monitor`](crate::Monitor) with [`Protocol::Js8`].
//!
//! A JS8 frame is 72 bits, written as 12 characters of a 64-character
//! alphabet, plus a 3-bit `i3` field (First / Last / Data flags). What the 72
//! bits *mean* — heartbeats, directed messages, compressed text — is the
//! message layer, which lives in the separate `js8` crate
//! (github.com/ibelinp/js8). This module stops at the frame.
//!
//! Protocol details are in that repo's JS8_SPEC.md; section numbers below
//! refer to it.

use crate::decode::{fsk8_tones, Fsk8, Protocol, JS8_MODIFIED, JS8_NORMAL};
use crate::message::PAYLOAD_BYTES;

/// JS8's speed variants (§2). All carry the same frame; they differ in symbol
/// rate, slot length, start delay and Costas arrays.
///
/// JS8Call also defines "Ultra" (4 s), but ships it disabled, so it is left out.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Js8Submode {
    /// 6.25 Bd, 15 s slots, 50 Hz wide. The one most stations use.
    Normal,
    /// 10 Bd, 10 s slots, 80 Hz wide.
    Fast,
    /// 20 Bd, 6 s slots, 160 Hz wide.
    Turbo,
    /// 3.125 Bd, 30 s slots, 25 Hz wide.
    Slow,
}

impl Js8Submode {
    /// Every submode, slowest-slot last.
    pub const ALL: [Js8Submode; 4] = [Self::Normal, Self::Fast, Self::Turbo, Self::Slow];

    /// Samples per symbol at JS8's native 12 kHz.
    pub const fn samples_per_symbol(self) -> u32 {
        match self {
            Self::Normal => 1920,
            Self::Fast => 1200,
            Self::Turbo => 600,
            Self::Slow => 3840,
        }
    }

    /// Symbol period in seconds; also 1 / tone spacing.
    pub fn symbol_period(self) -> f32 {
        self.samples_per_symbol() as f32 / 12000.0
    }

    /// Slot length in seconds. Slots start on multiples of this from UTC
    /// midnight.
    pub fn slot_time(self) -> f32 {
        match self {
            Self::Normal => 15.0,
            Self::Fast => 10.0,
            Self::Turbo => 6.0,
            Self::Slow => 30.0,
        }
    }

    /// How long after the slot boundary JS8Call starts transmitting, seconds.
    pub fn start_delay(self) -> f32 {
        match self {
            Self::Normal | Self::Slow => 0.5,
            Self::Fast => 0.2,
            Self::Turbo => 0.1,
        }
    }

    /// Sync arrays, tone map and codes.
    pub fn fsk8(self) -> &'static Fsk8 {
        match self {
            Self::Normal => &JS8_NORMAL,
            _ => &JS8_MODIFIED,
        }
    }
}

/// The 64 characters a frame is written in (§3.1), index = 6-bit value.
pub const ALPHABET: &[u8; 64] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-+";

/// `i3` bit: first frame of a message.
pub const I3_FIRST: u8 = 1;
/// `i3` bit: last frame of a message.
pub const I3_LAST: u8 = 2;
/// `i3` bit: "fast data" frame, all 72 bits compressed text (§4.9.3).
pub const I3_DATA: u8 = 4;

/// One JS8 frame: 72 bits as 12 alphabet characters, plus the 3-bit `i3`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct Js8Frame {
    chars: [u8; 12],
    /// Transmission flags: [`I3_FIRST`], [`I3_LAST`], [`I3_DATA`].
    pub i3: u8,
}

impl Js8Frame {
    /// A frame from its 12-character text form. `None` unless `text` is
    /// exactly 12 characters of [`ALPHABET`].
    pub fn new(text: &str, i3: u8) -> Option<Self> {
        let b = text.as_bytes();
        if b.len() != 12 || !b.iter().all(|c| ALPHABET.contains(c)) {
            return None;
        }
        let mut chars = [0u8; 12];
        chars.copy_from_slice(b);
        Some(Self { chars, i3: i3 & 7 })
    }

    /// A frame from its 72 bits (the low 72 bits of `bits`).
    pub fn from_bits(bits: u128, i3: u8) -> Self {
        let mut chars = [0u8; 12];
        for (i, c) in chars.iter_mut().enumerate() {
            *c = ALPHABET[((bits >> (66 - 6 * i)) & 63) as usize];
        }
        Self { chars, i3: i3 & 7 }
    }

    /// The 72 frame bits, MSB first in the low bits of the result.
    pub fn bits(&self) -> u128 {
        self.chars.iter().fold(0u128, |acc, c| {
            (acc << 6) | ALPHABET.iter().position(|x| x == c).unwrap_or(0) as u128
        })
    }

    /// The 12-character text form.
    pub fn as_str(&self) -> &str {
        // Only ever built from ALPHABET, which is ASCII.
        core::str::from_utf8(&self.chars).unwrap_or("")
    }

    /// The 75 bits the CRC protects (72 frame + 3 i3), packed MSB first —
    /// what [`fsk8_tones`] and the decoder's `Message` payload carry.
    pub fn to_payload(&self) -> [u8; PAYLOAD_BYTES] {
        let v = (self.bits() << 3) | self.i3 as u128;
        let mut out = [0u8; PAYLOAD_BYTES];
        for i in 0..75 {
            out[i / 8] |= (((v >> (74 - i)) & 1) as u8) << (7 - i % 8);
        }
        out
    }

    /// Inverse of [`to_payload`](Self::to_payload). Bits past 75 are ignored.
    pub fn from_payload(payload: &[u8; PAYLOAD_BYTES]) -> Self {
        let mut v = 0u128;
        for i in 0..75 {
            v = (v << 1) | ((payload[i / 8] >> (7 - i % 8)) & 1) as u128;
        }
        Self::from_bits(v >> 3, (v & 7) as u8)
    }

    pub fn is_first(&self) -> bool {
        self.i3 & I3_FIRST != 0
    }

    pub fn is_last(&self) -> bool {
        self.i3 & I3_LAST != 0
    }

    pub fn is_data(&self) -> bool {
        self.i3 & I3_DATA != 0
    }
}

impl core::fmt::Display for Js8Frame {
    /// `SN5-lUuJkby0 3`: the frame, then i3 — the way JS8Call's ALL.TXT logs it.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} {}", self.as_str(), self.i3)
    }
}

/// The 79 tones for a frame in a given submode (§3.5).
pub fn tones(frame: &Js8Frame, submode: Js8Submode) -> [u8; 79] {
    fsk8_tones(submode.fsk8(), &frame.to_payload())
}

/// Transmittable audio for a frame: the burst only, `start_delay` after the
/// slot boundary is the caller's job. `f0_hz` is the frequency of tone 0.
pub fn modulate(frame: &Js8Frame, submode: Js8Submode, f0_hz: f32, sample_rate: f32) -> Vec<f32> {
    crate::modulate::modulate(
        &frame.to_payload(),
        Protocol::Js8(submode),
        f0_hz,
        sample_rate,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_round_trips_through_bits_and_payload() {
        let f = Js8Frame::new("SN5-lUuJkby0", 3).unwrap();
        assert_eq!(f.as_str(), "SN5-lUuJkby0");
        assert_eq!(Js8Frame::from_bits(f.bits(), f.i3), f);
        assert_eq!(Js8Frame::from_payload(&f.to_payload()), f);
        assert_eq!(f.to_string(), "SN5-lUuJkby0 3");
        assert!(f.is_first() && f.is_last() && !f.is_data());
    }

    #[test]
    fn rejects_bad_text() {
        assert!(Js8Frame::new("SN5-lUuJkby", 0).is_none()); // 11 chars
        assert!(Js8Frame::new("SN5-lUuJkby/", 0).is_none()); // not in alphabet
    }

    /// Same vectors as decode.rs, reached through the public frame API.
    #[test]
    fn tones_match_reference_vectors() {
        let f = Js8Frame::new("SN5-lUuJkby0", 3).unwrap();
        let s: String = tones(&f, Js8Submode::Fast)
            .iter()
            .map(|t| char::from(b'0' + t))
            .collect();
        assert_eq!(
            s,
            "0623541642266077044134604017266636311502364342705765736702356457400316022506413"
        );
    }

    use crate::{decode_with, Message, MonitorConfig};

    /// Deterministic Gaussian noise (Box–Muller on an LCG).
    struct Noise(u64);
    impl Noise {
        fn uniform(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 + 0.5) / (1u64 << 24) as f32
        }
        fn gauss(&mut self) -> f32 {
            let (u1, u2) = (self.uniform(), self.uniform());
            (-2.0 * u1.ln()).sqrt() * (core::f32::consts::TAU * u2).cos()
        }
    }

    /// One slot of 12 kHz audio: each frame at its own `(f0, amplitude)`,
    /// starting at the submode's start delay, plus unit-variance noise × `noise`.
    fn slot(sm: Js8Submode, sigs: &[(Js8Frame, f32, f32)], noise: f32, seed: u64) -> Vec<f32> {
        let mut audio = vec![0f32; (sm.slot_time() * 12000.0) as usize];
        let start = (sm.start_delay() * 12000.0) as usize;
        for (frame, f0, amp) in sigs {
            for (i, v) in modulate(frame, sm, *f0, 12000.0).iter().enumerate() {
                audio[start + i] += amp * v;
            }
        }
        let mut n = Noise(seed);
        for v in audio.iter_mut() {
            *v += noise * n.gauss();
        }
        audio
    }

    fn decode(audio: &[f32], protocol: Protocol) -> Vec<crate::Decode> {
        decode_with(
            audio,
            MonitorConfig {
                protocol,
                ..MonitorConfig::default()
            },
        )
    }

    /// Noise σ that puts a unit-amplitude sine at `snr_db` in the 2500 Hz
    /// bandwidth WSJT-X and JS8Call report SNR against, at 12 kHz.
    fn sigma_for_snr(snr_db: f32) -> f32 {
        // Signal power ½; noise power σ² spread over 6 kHz, 2500 Hz of it counted.
        (0.5 / 10f32.powf(snr_db / 10.0) * 6000.0 / 2500.0).sqrt()
    }

    fn frame(i: u64) -> Js8Frame {
        let mut n = Noise(i * 7919 + 1);
        let bits = (0..3).fold(0u128, |a, _| {
            (a << 24) | (n.uniform() * 16_777_216.0) as u128
        });
        Js8Frame::from_bits(bits, (i % 8) as u8)
    }

    /// Audio → Monitor → frame, for every submode: the frame, its frequency and
    /// its start time must all come back.
    #[test]
    fn every_submode_round_trips_through_audio() {
        for sm in Js8Submode::ALL {
            let f = frame(sm as u64);
            let audio = slot(sm, &[(f, 1500.0, 1.0)], 0.3, 1);
            let got = decode(&audio, Protocol::Js8(sm));
            assert_eq!(got.len(), 1, "{sm:?}: {got:?}");
            let d = &got[0];
            assert_eq!(d.js8_frame(), Some(f), "{sm:?}");
            assert_eq!(d.protocol, Protocol::Js8(sm));
            let spacing = 1.0 / sm.symbol_period();
            assert!(
                (d.freq_hz - 1500.0).abs() <= spacing / 2.0,
                "{sm:?} freq {}",
                d.freq_hz
            );
            // The Monitor reports start times about one symbol late, FT8
            // included (its window trails the audio); accept that here.
            let late = d.time_sec - sm.start_delay();
            assert!(
                (0.0..=1.5 * sm.symbol_period()).contains(&late),
                "{sm:?} time {}",
                d.time_sec
            );
            assert_eq!(d.text().to_string(), f.to_string());
        }
    }

    /// A late start must still be found: the time search spans the same
    /// seconds in every submode, not the same number of symbols.
    #[test]
    fn finds_late_starts_in_every_submode() {
        for sm in Js8Submode::ALL {
            let f = frame(50 + sm as u64);
            let late = sm.start_delay() + 1.5;
            let mut audio = vec![0f32; (sm.slot_time() * 12000.0) as usize];
            let start = (late * 12000.0) as usize;
            for (i, v) in modulate(&f, sm, 1100.0, 12000.0).iter().enumerate() {
                audio[start + i] += v;
            }
            let got = decode(&audio, Protocol::Js8(sm));
            assert_eq!(got.first().and_then(|d| d.js8_frame()), Some(f), "{sm:?}");
        }
    }

    #[test]
    fn normal_searches_the_same_window_as_ft8() {
        assert_eq!(
            Protocol::Js8(Js8Submode::Normal).time_search(),
            Protocol::Ft8.time_search()
        );
    }

    /// A busy Normal slot: eight stations 60 Hz apart, mixed strengths.
    #[test]
    fn decodes_a_crowded_slot() {
        let sigs: Vec<_> = (0..8)
            .map(|i| {
                (
                    frame(100 + i),
                    600.0 + 60.0 * i as f32,
                    0.2 + 0.1 * (i % 4) as f32,
                )
            })
            .collect();
        let audio = slot(Js8Submode::Normal, &sigs, 1.0, 2);
        let got = decode(&audio, Protocol::Js8(Js8Submode::Normal));
        for (f, f0, _) in &sigs {
            assert!(
                got.iter()
                    .any(|d| d.js8_frame() == Some(*f) && (d.freq_hz - f0).abs() < 4.0),
                "missing {f} at {f0} Hz; got {:?}",
                got.iter().map(|d| d.text()).collect::<Vec<_>>()
            );
        }
        assert_eq!(got.len(), sigs.len(), "no extra decodes");
    }

    /// Normal has FT8's symbol rate and code strength, and this decoder gets
    /// half of FT8 frames at about −19 dB (2500 Hz); at −18 dB JS8 should get
    /// most frames, and report an SNR near the truth.
    #[test]
    fn decodes_weak_signals() {
        let sm = Js8Submode::Normal;
        let mut ok = 0;
        let trials = 20;
        for t in 0..trials {
            let f = frame(200 + t);
            let audio = slot(
                sm,
                &[(f, 1000.0 + 13.0 * t as f32, 1.0)],
                sigma_for_snr(-18.0),
                t,
            );
            let got = decode(&audio, Protocol::Js8(sm));
            if let Some(d) = got.iter().find(|d| d.js8_frame() == Some(f)) {
                ok += 1;
                assert!(
                    (d.status.snr_db + 18.0).abs() < 4.0,
                    "snr {}",
                    d.status.snr_db
                );
            }
            // Whatever else comes out must at least be a real frame.
            assert!(got.iter().all(|d| d.js8_frame() == Some(f)), "false decode");
        }
        assert!(ok >= trials * 3 / 4, "{ok}/{trials} at -18 dB");
    }

    /// Different codes, CRCs and Costas arrays: no protocol may decode another's
    /// signal, which is what lets SpectraRemote run several monitors on one
    /// audio stream.
    #[test]
    fn protocols_do_not_decode_each_other() {
        // JS8 in every submode, heard by every other monitor.
        for tx in Js8Submode::ALL {
            let audio = slot(tx, &[(frame(300), 1200.0, 1.0)], 0.1, 3);
            for rx in Js8Submode::ALL {
                let n = decode(&audio, Protocol::Js8(rx)).len();
                assert_eq!(n, usize::from(rx == tx), "tx {tx:?} rx {rx:?}");
            }
            assert!(
                decode(&audio, Protocol::Ft8).is_empty(),
                "FT8 heard JS8 {tx:?}"
            );
        }
        // FT8 heard by JS8 Normal, which has the same symbol rate and layout.
        let msg = Message::encode_std("CQ", "K1ABC", "FN42").unwrap();
        let mut audio = vec![0f32; 15 * 12000];
        for (i, v) in crate::modulate(&msg.payload, Protocol::Ft8, 1200.0, 12000.0)
            .iter()
            .enumerate()
        {
            audio[6000 + i] = *v;
        }
        assert_eq!(decode(&audio, Protocol::Ft8).len(), 1);
        assert!(decode(&audio, Protocol::Js8(Js8Submode::Normal)).is_empty());
    }

    /// The analysis bins must land exactly on the tone spacing, so a block must
    /// be a whole number of samples per symbol at 12 kHz.
    #[test]
    fn symbol_periods_are_exact_at_12k() {
        for sm in Js8Submode::ALL {
            assert_eq!(
                (12000.0 * sm.symbol_period()) as u32,
                sm.samples_per_symbol(),
                "{sm:?}"
            );
            // The burst fits in the slot after the start delay.
            assert!(sm.start_delay() + 79.0 * sm.symbol_period() < sm.slot_time());
        }
    }
}
