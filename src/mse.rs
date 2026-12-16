//! Multiset encodings (the paper's MSE), with the IBLT and Newton–Girard as
//! its two instantiations.
//!
//! An encoding is a vector of scalars of `Z_t`, as centered representatives.
//! Encodings add up: decoding the
//! sum of the encodings of some elements gives the multiset of those
//! elements.

use rand::Rng;

use crate::iblt::{Iblt, IbltError};
use crate::ng::{Ng, NgError};
use crate::rings::RHO_MAX;

/// Bytes of the encoding's key in the CRS.
pub(crate) const KEY_BYTES: usize = 16;

/// The paper's `ε_MSE`: a round's encoding fails to decode with probability at
/// most `2^-EPS_MSE`.
pub(crate) const EPS_MSE: u32 = 40;

pub(crate) trait MultisetEncoding {
    fn element_bytes(&self) -> usize;

    /// The number of scalars an encoding takes.
    fn n_scalars(&self) -> usize;

    /// Writes the encoding of `element` into `out`, or, if `cover`, the
    /// encoding of the empty multiset, as centered representatives mod `t`.
    /// `out` has [`Self::n_scalars`] entries, and every one is written. The
    /// time taken doesn't depend on `cover`, and the addresses written don't
    /// depend on the element's random key.
    fn encode_into<R: Rng>(&self, rng: &mut R, element: &[u8], cover: bool, out: &mut [i64]);

    /// The multiset of elements, in no particular order, from a sum of
    /// encodings, centered mod `t` as decryption returns it.
    fn decode(&self, sum: &[i64]) -> Result<Vec<Vec<u8>>, MseError>;
}

/// A mask that keeps a write, all ones, or, for `cover`, zeroes it. Encodings
/// apply it to every write instead of branching on `cover`.
pub(crate) fn keep_mask(cover: bool) -> i64 {
    std::hint::black_box(cover as i64) - 1
}

/// A draw uniform in `[0, modulus)` up to `modulus / 2^128`: the top 64 bits
/// of 128 random bits times the modulus. A reduction would divide by the
/// modulus, which takes time that depends on the bits, and a rejection would
/// branch on them.
pub(crate) fn uniform_below<R: Rng>(rng: &mut R, modulus: u64) -> u64 {
    let modulus = modulus as u128;
    let (high, low) = (rng.next_u64() as u128, rng.next_u64() as u128);
    ((high * modulus + ((low * modulus) >> 64)) >> 64) as u64
}

/// Why a sum of encodings could not be decoded.
#[derive(Debug, PartialEq)]
pub enum MseError {
    /// The IBLT could not decode the sum.
    Iblt(IbltError),
    /// NG could not decode the sum.
    Ng(NgError),
    /// A decoded element is not the chunking of any byte string: a symbol is
    /// at least `2^b`, `b` the bits per symbol, or bits past the element's
    /// last byte are set.
    NotAnElement,
}

/// The multiset encoding a session uses, chosen at setup.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Encoding {
    /// The IBLT, which peels.
    Iblt,
    /// Newton–Girard power sums, smaller than the IBLT.
    NewtonGirard,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Mse {
    Iblt(Iblt),
    Ng(Ng),
}

impl Mse {
    /// `encoding` for up to `capacity` elements of `element_bytes` bytes. The
    /// IBLT takes `key` as its PRF key; NG has no key and ignores it.
    pub(crate) fn new(
        encoding: Encoding,
        capacity: usize,
        element_bytes: usize,
        key: [u8; KEY_BYTES],
    ) -> Self {
        assert!(
            (1..=RHO_MAX as usize).contains(&capacity),
            "the capacity must be between 1 and RHO_MAX"
        );
        match encoding {
            Encoding::Iblt => Self::Iblt(Iblt::new(capacity, element_bytes, key)),
            Encoding::NewtonGirard => Self::Ng(Ng::new(capacity, element_bytes)),
        }
    }
}

impl MultisetEncoding for Mse {
    fn element_bytes(&self) -> usize {
        match self {
            Self::Iblt(p) => p.element_bytes(),
            Self::Ng(p) => p.element_bytes(),
        }
    }

    fn n_scalars(&self) -> usize {
        match self {
            Self::Iblt(p) => p.n_scalars(),
            Self::Ng(p) => p.n_scalars(),
        }
    }

    fn encode_into<R: Rng>(&self, rng: &mut R, element: &[u8], cover: bool, out: &mut [i64]) {
        match self {
            Self::Iblt(p) => p.encode_into(rng, element, cover, out),
            Self::Ng(p) => p.encode_into(rng, element, cover, out),
        }
    }

    fn decode(&self, sum: &[i64]) -> Result<Vec<Vec<u8>>, MseError> {
        match self {
            Self::Iblt(p) => p.decode(sum),
            Self::Ng(p) => p.decode(sum),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "between 1 and RHO_MAX")]
    fn capacity_above_rho_max_rejected() {
        Mse::new(
            Encoding::NewtonGirard,
            RHO_MAX as usize + 1,
            8,
            [0; KEY_BYTES],
        );
    }

    #[test]
    #[should_panic(expected = "between 1 and RHO_MAX")]
    fn capacity_zero_rejected() {
        Mse::new(Encoding::Iblt, 0, 8, [0; KEY_BYTES]);
    }
}

/// Tests that the encodings don't branch or access memory depending on `cover`,
/// run under Valgrind by `scripts/ct_check.py`, which reports both for data
/// marked secret: here only `cover`, not the element or the key.
#[cfg(test)]
mod ct {
    use super::*;
    use crate::valgrind::{public, secret};
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    fn encode(encoding: Encoding, cover: bool) -> Vec<i64> {
        let mse = Mse::new(encoding, 8, 32, [3; KEY_BYTES]);
        let mut rng = ChaCha20Rng::from_seed([5; 32]);
        let mut out = vec![0i64; mse.n_scalars()];
        let cover = std::hint::black_box(cover);
        secret(&cover);
        mse.encode_into(&mut rng, &[0xA5; 32], std::hint::black_box(cover), &mut out);
        public(&out[..]);
        out
    }

    #[test]
    #[ignore = "run under Valgrind by scripts/ct_check.py"]
    fn encode_into_does_not_branch_or_index_on_cover() {
        for encoding in [Encoding::Iblt, Encoding::NewtonGirard] {
            assert!(encode(encoding, true).iter().all(|&x| x == 0));
            assert!(encode(encoding, false).iter().any(|&x| x != 0));
        }
    }

    #[test]
    #[ignore = "control: Valgrind should report it"]
    fn control_branch_on_cover() {
        let cover = std::hint::black_box(true);
        secret(&cover);
        let mut n = 0u64;
        if std::hint::black_box(cover) {
            n = std::hint::black_box(n + 1);
        }
        public(&n);
        std::hint::black_box(n);
    }
}
