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

pub(crate) trait MultisetEncoding {
    /// Scalars per encoding.
    fn scalars(&self) -> usize;

    /// Writes the encoding of `element` into `out`, as centered
    /// representatives mod `t`. `out` has [`Self::scalars`] entries, all zero.
    fn encode_into<R: Rng>(&self, rng: &mut R, element: &[u8], out: &mut [i64]);

    /// Writes the encoding of the empty multiset into `out`, as
    /// [`Self::encode_into`].
    fn encode_empty_into(&self, out: &mut [i64]);

    /// The multiset of elements, in no particular order, from a sum of
    /// encodings, centered mod `t` as decryption returns it.
    fn decode(&self, sum: &[i64]) -> Result<Vec<Vec<u8>>, MseError>;
}

#[derive(Debug, PartialEq)]
pub(crate) enum MseError {
    Iblt(IbltError),
    Ng(NgError),
    /// A decoded element is not the chunking of any byte string: a symbol is
    /// at least `2^b`, `b` the bits per symbol, or bits past the element's
    /// last byte are set.
    NotAnElement,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Mse {
    Iblt(Iblt),
    Ng(Ng),
}

impl MultisetEncoding for Mse {
    fn scalars(&self) -> usize {
        match self {
            Self::Iblt(p) => p.scalars(),
            Self::Ng(p) => p.scalars(),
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
