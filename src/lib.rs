// Index arithmetic over parallel coefficient/limb arrays reads better than
// iterator chains in the ring kernels.
#![allow(clippy::needless_range_loop)]

pub mod bulletin;
mod chunking;
pub mod common_reference_string;
pub(crate) mod cs;
pub(crate) mod dgauss;
#[cfg(test)]
mod e2e;
#[doc(hidden)]
pub mod hvc_stream;
#[doc(hidden)]
pub mod hvc_sum;
pub(crate) mod iblt;
mod iblt_shape;
pub(crate) mod kahe;
pub(crate) mod mse;
pub(crate) mod ng;
mod packing;
pub mod pke;
pub mod protocol;
#[cfg(test)]
mod reference_params;
pub(crate) mod rings;
pub(crate) mod sss;
pub(crate) mod tree;
#[cfg(test)]
mod valgrind;

#[doc(hidden)]
pub use rings::HvcPoly;
pub use rings::{KahePoly, N};

pub(crate) use rings::{
    pointwise_dot_cs, pointwise_dot_kahe, CsNTTPoly, CsPoly, KaheNTTPoly, CS_MODULUS,
    CS_MODULUS_OVER_TWO, KAHE_MODULUS,
};

/// Draw `n` independent 256-bit seeds from `rng`, serially and in order
pub(crate) fn fork_seeds<R: rand::Rng>(rng: &mut R, n: usize) -> Vec<[u8; 32]> {
    (0..n).map(|_| rng.gen()).collect()
}
