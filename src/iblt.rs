//! The IBLT multiset encoding.
//!
//! ```text
//!   r ← Z_{t^ω}                            (per-element key)
//!   r_k := (r / t^k) mod t                 (k ∈ [ω])
//!   for i ∈ [θ]:
//!     j := AES-128_{prf_key}(i ‖ r) mod δ
//!     C[i,j] += 1; K_k[i,j] += r_k
//!     V_s[i,j] += x_s                      (s ∈ [ξ])
//! ```

use aes::cipher::{BlockEncrypt as _, KeyInit as _};
use aes::Aes128;
use rand::Rng;
use rayon::prelude::*;

use crate::chunking;
use crate::common_reference_string::{Expander, Seed};
use crate::iblt_shape::iblt_shape;
use crate::mse::{keep_mask, MseError, MultisetEncoding, EPS_MSE, KEY_BYTES};
use crate::rings::{center_lifted_i64, lift_centered_i64, BITS_PER_CHUNK, PLAINTEXT_MODULUS};

/// The key length `ω`: a key `r ∈ Z_{t^ω}` has `ω` base-`t` limbs.
pub(crate) const IBLT_OMEGA: usize = 2;
// AES-128 takes the encoding's whole key as its key.
const _: () = assert!(KEY_BYTES == 16);
/// Bytes of the AES block that carry the row index; `r` takes the rest.
const ROW_BYTES: usize = 4;
/// `t^ω`, the number of keys. `t^2 ≈ 2^68`, so u128.
const R_SPACE: u128 = {
    let t = PLAINTEXT_MODULUS as u128;
    let mut p: u128 = 1;
    let mut i = 0;
    while i < IBLT_OMEGA {
        p *= t;
        i += 1;
    }
    p
};
/// Every `r` must fit the remainder of a single AES block, or distinct values
/// of `r` would be truncated onto the same positions.
const _: () = assert!(R_SPACE <= 1u128 << ((16 - ROW_BYTES) * 8));

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Iblt {
    /// Rows.
    theta: usize,
    /// Buckets per row.
    delta: usize,
    /// The most elements one sum holds: `decode` emits at most this many,
    /// which bounds its work on a forged table.
    capacity: usize,
    /// Bytes per element; an element is chunked into
    /// [`Self::element_symbols`] symbols of `Z_t`.
    element_bytes: usize,
    /// AES-128 key for the bucket positions. Sampled uniformly at setup and
    /// shared with every client and the recipient; it may be public but must
    /// not be chosen by anyone.
    prf_key: [u8; KEY_BYTES],
}

/// Why the IBLT could not decode a sum of encodings.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum IbltError {
    /// Cells remain that peeling cannot resolve: the sum holds more elements
    /// than the capacity, or is not a sum of encodings, or, with probability
    /// at most `2^-EPS_MSE`, it is an honest sum within the capacity.
    #[error("peeling stalled with cells left")]
    PeelStalled,
    /// Peeling produced more than `capacity` elements, so the table is not an
    /// honest sum of at most `capacity` insertions.
    #[error("peeling produced more elements than the capacity")]
    OverCapacity,
    /// A cell with count one holds a key that does not hash to that cell, so
    /// the table is not a sum of encodings.
    #[error("a cell with count one holds a key that does not hash to it")]
    KeyMismatch,
}

/// The position PRF with its key schedule expanded once, so the `θ` lookups
/// of an insertion or a peel share it.
fn prf_cipher(key: &[u8; KEY_BYTES]) -> Aes128 {
    Aes128::new(key.as_slice().into())
}

/// Bucket of the element with randomness `r` in `row`: AES-128 under the
/// session key on the single block `row ‖ r`, reduced mod `δ`. The key is
/// used for nothing else, so no domain separation is needed.
fn prf_bucket(cipher: &Aes128, row: usize, r: u128, delta: usize) -> usize {
    let mut block = [0u8; 16];
    block[..ROW_BYTES].copy_from_slice(&(row as u32).to_le_bytes());
    block[ROW_BYTES..].copy_from_slice(&r.to_le_bytes()[..16 - ROW_BYTES]);
    cipher.encrypt_block((&mut block).into());
    (u128::from_le_bytes(block) % delta as u128) as usize
}

impl Iblt {
    /// The IBLT for up to `capacity` elements of `element_bytes` bytes: the
    /// smallest `θ × δ` table whose decoding fails with probability at most
    /// `2^-EPS_MSE`, under the PRF key `prf_key`.
    fn new(capacity: usize, element_bytes: usize, prf_key: [u8; KEY_BYTES]) -> Self {
        assert!(capacity >= 1, "capacity must be ≥ 1");
        assert!(
            (capacity as u64) < PLAINTEXT_MODULUS,
            "capacity must be below the modulus t"
        );
        assert!(element_bytes >= 1, "element_bytes must be ≥ 1");
        let (theta, delta) = iblt_shape(capacity, EPS_MSE);
        Self {
            theta,
            delta,
            capacity,
            element_bytes,
            prf_key,
        }
    }

    /// The paper's `MSE.Setup`: the IBLT for up to `capacity` elements of
    /// `element_bytes` bytes, with its PRF key read from `seed`.
    pub(crate) fn setup(seed: &Seed, capacity: usize, element_bytes: usize) -> Self {
        let mut key = [0u8; KEY_BYTES];
        Expander::new(seed, b"key", 0).fill(&mut key);
        Self::new(capacity, element_bytes, key)
    }

    /// The shape `(θ, δ)`: rows and buckets per row.
    #[cfg(test)]
    pub(crate) fn shape(&self) -> (usize, usize) {
        (self.theta, self.delta)
    }

    /// `ξ`: symbols per element.
    pub(crate) fn element_symbols(&self) -> usize {
        chunking::symbols(self.element_bytes, BITS_PER_CHUNK)
    }

    fn cells(&self) -> usize {
        self.theta * self.delta
    }

    /// One element takes one cell per row, so each cell is written once. Each
    /// write is masked with `keep`, as [`keep_mask`] gives it. Never inlined,
    /// so that every caller runs the one copy the constant-time test checks.
    #[inline(never)]
    fn encode_with_r(&self, element: &[u8], r: u128, keep: i64, out: &mut [i64]) {
        assert_eq!(
            element.len(),
            self.element_bytes,
            "element length must match params.element_bytes",
        );
        debug_assert!(r < R_SPACE, "r must be in [0, t^ω)");
        debug_assert_eq!(out.len(), self.n_scalars());
        let t = PLAINTEXT_MODULUS as u128;
        let mut limbs = [0i64; IBLT_OMEGA];
        let mut acc = r;
        for limb in limbs.iter_mut() {
            *limb = center_lifted_i64((acc % t) as i64, PLAINTEXT_MODULUS as i64);
            acc /= t;
        }
        let symbols = chunking::pack(element, BITS_PER_CHUNK, self.element_symbols());
        let cells = self.cells();
        let cipher = prf_cipher(&self.prf_key);
        for row in 0..self.theta {
            let idx = row * self.delta + prf_bucket(&cipher, row, r, self.delta);
            out[idx] = 1 & keep;
            for (ell, &limb) in limbs.iter().enumerate() {
                out[(1 + ell) * cells + idx] = limb & keep;
            }
            for (s, &x) in symbols.iter().enumerate() {
                out[(1 + IBLT_OMEGA + s) * cells + idx] =
                    center_lifted_i64(x as i64, PLAINTEXT_MODULUS as i64) & keep;
            }
        }
    }

    /// Peels `table`, a sum of encodings lifted into `[0, t)`, and returns the
    /// elements as symbols in `[0, t)`.
    fn peel(&self, table: &mut [u64]) -> Result<Vec<Vec<u64>>, IbltError> {
        let cells = self.cells();
        let n_symbols = self.element_symbols();
        let (c, rest) = table.split_at_mut(cells);
        let (k, v) = rest.split_at_mut(IBLT_OMEGA * cells);

        let mut queue: Vec<usize> = (0..cells).filter(|&idx| c[idx] == 1).collect();
        let mut emitted: Vec<Vec<u64>> = Vec::new();
        let mut limbs = [0u64; IBLT_OMEGA];
        let mut x = vec![0u64; n_symbols];
        let t = PLAINTEXT_MODULUS as u128;
        let cipher = prf_cipher(&self.prf_key);
        while let Some(idx) = queue.pop() {
            if c[idx] != 1 {
                continue;
            }
            let (row, col) = (idx / self.delta, idx % self.delta);
            let mut r: u128 = 0;
            let mut place: u128 = 1;
            for (ell, limb) in limbs.iter_mut().enumerate() {
                *limb = k[ell * cells + idx];
                r += *limb as u128 * place;
                place *= t;
            }
            // the paper's two guards: an honest sum never trips them, and a
            // forged table cannot make peeling run past `capacity` elements
            if emitted.len() >= self.capacity {
                return Err(IbltError::OverCapacity);
            }
            if prf_bucket(&cipher, row, r, self.delta) != col {
                return Err(IbltError::KeyMismatch);
            }
            for (s, xs) in x.iter_mut().enumerate() {
                *xs = v[s * cells + idx];
            }
            emitted.push(x.clone());
            for i in 0..self.theta {
                let cell = i * self.delta + prf_bucket(&cipher, i, r, self.delta);
                c[cell] = sub_mod_t(c[cell], 1);
                for (ell, &limb) in limbs.iter().enumerate() {
                    k[ell * cells + cell] = sub_mod_t(k[ell * cells + cell], limb);
                }
                for (s, &xs) in x.iter().enumerate() {
                    v[s * cells + cell] = sub_mod_t(v[s * cells + cell], xs);
                }
                if c[cell] == 1 {
                    queue.push(cell);
                }
            }
        }
        if table.iter().any(|&x| x != 0) {
            return Err(IbltError::PeelStalled);
        }
        Ok(emitted)
    }
}

/// `a − b mod t` for `a, b` in `[0, t)`.
#[inline]
fn sub_mod_t(a: u64, b: u64) -> u64 {
    let d = a + PLAINTEXT_MODULUS - b;
    if d >= PLAINTEXT_MODULUS {
        d - PLAINTEXT_MODULUS
    } else {
        d
    }
}

impl Iblt {
    #[cfg(test)]
    pub(crate) fn prf_key(&self) -> &[u8; KEY_BYTES] {
        &self.prf_key
    }
}

impl MultisetEncoding for Iblt {
    fn element_bytes(&self) -> usize {
        self.element_bytes
    }

    /// `(1 + ω + ξ)` scalars per cell: C, K_0…K_{ω-1}, V_0…V_{ξ-1}, each
    /// a block of `θ·δ` cells, row-major.
    fn n_scalars(&self) -> usize {
        (1 + IBLT_OMEGA + self.element_symbols()) * self.cells()
    }

    fn encode_into<R: Rng>(&self, rng: &mut R, element: &[u8], cover: bool, out: &mut [i64]) {
        let r: u128 = rng.gen::<u128>() % R_SPACE;
        self.encode_with_r(element, r, keep_mask(cover), out);
    }

    fn decode(&self, sum: &[i64]) -> Result<Vec<Vec<u8>>, MseError> {
        debug_assert_eq!(sum.len(), self.n_scalars());
        let mut table: Vec<u64> = sum
            .par_iter()
            .map(|&x| lift_centered_i64(x, PLAINTEXT_MODULUS as i64) as u64)
            .collect();
        let elements = self
            .peel(&mut table)
            .map_err(MseError::Iblt)?
            .par_iter()
            .map(|symbols| {
                chunking::unpack(symbols, BITS_PER_CHUNK, self.element_bytes)
                    .map_err(|_| MseError::NotAnElement)
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(elements)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rings::center_i64;
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    fn params_for(capacity: usize, element_bytes: usize, seed: u8) -> Iblt {
        Iblt::setup(&[seed; 32], capacity, element_bytes)
    }

    #[test]
    fn setup_reads_the_key_from_the_seed() {
        let seed = [4; 32];
        let mut key = [0u8; KEY_BYTES];
        Expander::new(&seed, b"key", 0).fill(&mut key);
        assert_eq!(Iblt::setup(&seed, 8, 40), Iblt::new(8, 40, key));
        assert_ne!(Iblt::setup(&[5; 32], 8, 40), Iblt::new(8, 40, key));
    }

    /// `n` distinct elements of `len` bytes.
    fn elements(n: usize, len: usize) -> Vec<Vec<u8>> {
        (0..n)
            .map(|i| (0..len).map(|j| (i * 31 + j * 7 + 1) as u8).collect())
            .collect()
    }

    fn sorted(mut elements: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
        elements.sort();
        elements
    }

    fn sum_of<R: Rng>(pp: &Iblt, rng: &mut R, elements: &[Vec<u8>]) -> Vec<i64> {
        let mut sum = vec![0i64; pp.n_scalars()];
        for e in elements {
            let mut out = vec![0i64; pp.n_scalars()];
            pp.encode_into(rng, e, false, &mut out);
            for (a, b) in sum.iter_mut().zip(out) {
                *a = center_i64(*a + b, PLAINTEXT_MODULUS as i64);
            }
        }
        sum
    }

    /// Adds `delta` to the block of scalars `block` (0 for C, 1.. for the key
    /// limbs, then the symbols) in every cell the encoding occupies.
    fn shift(pp: &Iblt, sum: &mut [i64], block: usize, delta: i64) {
        let cells = pp.cells();
        for idx in 0..cells {
            if sum[idx] != 0 {
                let x = &mut sum[block * cells + idx];
                *x = center_i64(*x + delta, PLAINTEXT_MODULUS as i64);
            }
        }
    }

    /// An honest encoding of one element whose cell keys are then moved so
    /// the count-one cell's key no longer hashes to it.
    #[test]
    fn forged_cell_key_rejected() {
        let mut rng = ChaCha20Rng::from_seed([7u8; 32]);
        let pp = params_for(4, 4, 3);
        let mut sum = sum_of(&pp, &mut rng, &[vec![42, 0, 0, 0]]);
        shift(&pp, &mut sum, 1, 1);
        assert_eq!(pp.decode(&sum), Err(MseError::Iblt(IbltError::KeyMismatch)));
    }

    /// One more honest element than the capacity peels fine but is refused,
    /// since the table then is not a sum the scheme promises to decode.
    #[test]
    fn over_capacity_rejected() {
        let mut rng = ChaCha20Rng::from_seed([8u8; 32]);
        let pp = params_for(3, 1, 8);
        let sum = sum_of(&pp, &mut rng, &elements(4, 1));
        assert_eq!(
            pp.decode(&sum),
            Err(MseError::Iblt(IbltError::OverCapacity))
        );
    }

    #[test]
    fn single_element_round_trip() {
        let mut rng = ChaCha20Rng::from_seed([0u8; 32]);
        let pp = params_for(4, 1, 1);
        assert_eq!(
            pp.decode(&sum_of(&pp, &mut rng, &[vec![42]])),
            Ok(vec![vec![42]])
        );
    }

    #[test]
    fn multi_element_round_trip() {
        let mut rng = ChaCha20Rng::from_seed([1u8; 32]);
        let pp = params_for(8, 2, 2);
        let want = elements(8, 2);
        assert_eq!(
            pp.decode(&sum_of(&pp, &mut rng, &want)).map(sorted),
            Ok(sorted(want))
        );
    }

    /// 64-byte elements take 16 symbols; the counters and keys are shared
    /// across all of them.
    #[test]
    fn multi_symbol_round_trip() {
        let mut rng = ChaCha20Rng::from_seed([13u8; 32]);
        let pp = params_for(10, 64, 17);
        assert_eq!(pp.element_symbols(), 16);
        let want = elements(10, 64);
        assert_eq!(
            pp.decode(&sum_of(&pp, &mut rng, &want)).map(sorted),
            Ok(sorted(want))
        );
    }

    /// An element writes one cell per row: the counter, the key limbs and the
    /// symbols, centered mod `t`.
    #[test]
    fn encoding_layout() {
        let pp = params_for(4, 8, 5);
        let mut out = vec![0i64; pp.n_scalars()];
        let r = 12_345_678_901_234_567_890u128 % R_SPACE;
        let element = [0xFF; 8];
        pp.encode_with_r(&element, r, keep_mask(false), &mut out);
        let cells = pp.cells();
        let cipher = prf_cipher(&pp.prf_key);
        let t = PLAINTEXT_MODULUS as i64;
        let limbs = (0..IBLT_OMEGA).map(|k| (r / (t as u128).pow(k as u32) % t as u128) as u64);
        let symbols = chunking::pack(&element, BITS_PER_CHUNK, 2);
        let want: Vec<i64> = limbs
            .chain(symbols)
            .map(|x| center_lifted_i64(x as i64, t))
            .collect();
        assert!(want[1] != 0, "the second limb is checked");
        for row in 0..pp.theta {
            let idx = row * pp.delta + prf_bucket(&cipher, row, r, pp.delta);
            assert_eq!(out[idx], 1);
            for (block, &x) in want.iter().enumerate() {
                let got = out[(1 + block) * cells + idx];
                assert_eq!(got, x, "block {block}");
                assert!(got.abs() <= t / 2);
            }
        }
        assert_eq!(out.iter().filter(|&&x| x != 0).count(), pp.theta * 5);
    }

    #[test]
    fn cover_is_the_empty_encoding() {
        let mut rng = ChaCha20Rng::from_seed([0x23; 32]);
        let pp = params_for(4, 8, 6);
        let mut out = vec![0i64; pp.n_scalars()];
        pp.encode_into(&mut rng, &[0xFF; 8], true, &mut out);
        assert!(out.iter().all(|&x| x == 0));
        assert_eq!(pp.decode(&out), Ok(vec![]));
    }

    /// An element of zero bytes is not the empty encoding: it occupies cells
    /// and peels back out.
    #[test]
    fn zero_element_is_not_the_empty_encoding() {
        let mut rng = ChaCha20Rng::from_seed([0x11; 32]);
        let pp = params_for(2, 1, 9);
        let sum = sum_of(&pp, &mut rng, &[vec![7], vec![0]]);
        assert_eq!(pp.decode(&sum).map(sorted), Ok(vec![vec![0], vec![7]]));
    }

    #[test]
    #[should_panic(expected = "element length must match")]
    fn element_length_mismatch_panics() {
        let mut rng = ChaCha20Rng::from_seed([29u8; 32]);
        let pp = params_for(4, 3, 41);
        pp.encode_into(&mut rng, &[1, 2], false, &mut vec![0; pp.n_scalars()]);
    }

    #[test]
    fn sum_that_is_no_element_rejected() {
        let mut rng = ChaCha20Rng::from_seed([37u8; 32]);
        let pp = params_for(4, 8, 43);
        // symbol 0 is zero, so adding 2^34 gives 2^34 < t
        let honest = sum_of(&pp, &mut rng, &[vec![0, 0, 0, 0, 0, 6, 7, 8]]);
        let first = 1 + IBLT_OMEGA;
        let mut wide = honest.clone();
        shift(&pp, &mut wide, first, 1 << BITS_PER_CHUNK);
        assert_eq!(pp.decode(&wide), Err(MseError::NotAnElement));
        // 8 bytes take two symbols; bit 64 of the element is padding
        let mut padded = honest;
        shift(&pp, &mut padded, first + 1, 1 << (64 - BITS_PER_CHUNK));
        assert_eq!(pp.decode(&padded), Err(MseError::NotAnElement));
    }
}
