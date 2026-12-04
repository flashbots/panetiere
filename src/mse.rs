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

    /// Writes the encoding of `element` into `out`, as centered
    /// representatives mod `t`. `out` has [`Self::n_scalars`] entries, all zero.
    fn encode_into<R: Rng>(&self, rng: &mut R, element: &[u8], out: &mut [i64]);

    /// Writes the encoding of the empty multiset into `out`, as
    /// [`Self::encode_into`].
    fn encode_empty_into(&self, out: &mut [i64]);

    /// The multiset of elements, in no particular order, from a sum of
    /// encodings, centered mod `t` as decryption returns it.
    fn decode(&self, sum: &[i64]) -> Result<Vec<Vec<u8>>, MseError>;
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

    fn encode_into<R: Rng>(&self, rng: &mut R, element: &[u8], out: &mut [i64]) {
        match self {
            Self::Iblt(p) => p.encode_into(rng, element, out),
            Self::Ng(p) => p.encode_into(rng, element, out),
        }
    }

    fn encode_empty_into(&self, out: &mut [i64]) {
        match self {
            Self::Iblt(p) => p.encode_empty_into(out),
            Self::Ng(p) => p.encode_empty_into(out),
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
