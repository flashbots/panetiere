//! Additive Multi-Set Encoding
//!
//! ```text
//!   r ← Z_{t^L}                            (per-element randomness)
//!   r_ℓ := (r / t^ℓ) mod t                 (ℓ ∈ [L])
//!   for i ∈ [γ]:
//!     j := AES-128_{prf_key}(i ‖ r) mod δ
//!     C[i,j] += 1; K_ℓ[i,j] += r_ℓ
//!     V_s[i,j] += x_s                      (s ∈ [ξ])
//! ```

use crate::{KahePoly, N};
use aes::cipher::{BlockEncrypt as _, KeyInit as _};
use aes::Aes128;
use rand::Rng;
use rayon::prelude::*;

use crate::chunking;
use crate::rings::{center_i64, center_lifted_i64, lift_i64, BITS_PER_CHUNK, PLAINTEXT_MODULUS};

/// Number of base-`t` limbs for `r`: fixed at 2. `r ∈ Z_{t^2}`.
pub const K_LIMBS: usize = 2;
/// AES-128 key length for the position PRF.
pub const PRF_KEY_BYTES: usize = 16;
/// Bytes of the AES block that carry the row index; `r` takes the rest.
const ROW_BYTES: usize = 4;
/// `t^K_LIMBS`, the size of the randomness space. `t^2 ≈ 2^68`, so u128.
const R_SPACE: u128 = {
    let t = PLAINTEXT_MODULUS as u128;
    let mut p: u128 = 1;
    let mut i = 0;
    while i < K_LIMBS {
        p *= t;
        i += 1;
    }
    p
};
/// Every `r` must fit the remainder of a single AES block, or distinct values
/// of `r` would be truncated onto the same positions.
const _: () = assert!(R_SPACE <= 1u128 << ((16 - ROW_BYTES) * 8));

#[derive(Clone, Debug, PartialEq)]
pub struct IbltParams {
    pub gamma: usize,
    /// Buckets per row.
    pub delta: usize,
    /// The paper's ρ: `decode` emits at most this many elements, which bounds
    /// its work on a forged table.
    pub capacity: usize,
    /// Bytes per element; an element is chunked into
    /// [`Self::element_symbols`] symbols of `Z_t`.
    pub element_bytes: usize,
    /// AES-128 key for the bucket positions. Sampled uniformly at setup and
    /// shared with every client and the recipient; it may be public but must
    /// not be chosen by anyone.
    pub prf_key: [u8; PRF_KEY_BYTES],
}

impl IbltParams {
    /// Uniform `γ × δ` layout (standard IBLT shape) for up to `capacity`
    /// elements, with a freshly sampled PRF key. For whoever sets up the
    /// session; the key then travels to the other parties with the rest of
    /// the parameters.
    #[cfg(test)]
    pub fn new<R: rand::CryptoRng + Rng>(
        rng: &mut R,
        gamma: usize,
        delta: usize,
        capacity: usize,
        element_bytes: usize,
    ) -> Self {
        let mut prf_key = [0u8; PRF_KEY_BYTES];
        rng.fill(&mut prf_key);
        Self::with_key(gamma, delta, capacity, element_bytes, prf_key)
    }

    /// Same layout under a PRF key received from the session's setup. Every
    /// party must hold the same key or their bucket positions disagree.
    pub fn with_key(
        gamma: usize,
        delta: usize,
        capacity: usize,
        element_bytes: usize,
        prf_key: [u8; PRF_KEY_BYTES],
    ) -> Self {
        assert!(gamma >= 2, "γ must be ≥ 2 (Theorem 3 needs γ ≥ 2)");
        assert!(delta >= 1, "δ must be ≥ 1");
        assert!(capacity >= 1, "capacity must be ≥ 1");
        assert!(
            (capacity as u64) < PLAINTEXT_MODULUS,
            "capacity must be below the modulus t"
        );
        assert!(element_bytes >= 1, "element_bytes must be ≥ 1");
        Self {
            gamma,
            delta,
            capacity,
            element_bytes,
            prf_key,
        }
    }

    /// `ξ`: symbols per element.
    pub(crate) fn element_symbols(&self) -> usize {
        chunking::symbols(self.element_bytes, BITS_PER_CHUNK)
    }

    pub fn total_cells(&self) -> usize {
        self.gamma * self.delta
    }

    /// `(1 + K_LIMBS + element_symbols)` scalars per cell: C, K_0…K_{L-1},
    /// V_0…V_{ξ-1}.
    pub fn total_scalars(&self) -> usize {
        (1 + K_LIMBS + self.element_symbols()) * self.total_cells()
    }

    /// `t^K_LIMBS`, the size of the randomness space.
    pub fn r_space(&self) -> u128 {
        R_SPACE
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct IbltEncoding {
    pub params: IbltParams,
    /// Counters per cell; row-major `gamma × delta`.
    pub c: Vec<i64>,
    /// Randomness accumulator limbs. `k[ℓ]` has `gamma*delta` entries.
    pub k: Vec<Vec<i64>>,
    /// Payload accumulator symbols. `v[s]` has `gamma*delta` entries.
    pub v: Vec<Vec<i64>>,
}

#[derive(Debug, PartialEq)]
pub enum IbltError {
    PeelStalled,
    /// Peeling produced more than `capacity` elements, so the table is not an
    /// honest sum of at most `capacity` insertions.
    OverCapacity,
    /// A cell with count one holds a key that does not hash to that cell, so
    /// the table was not produced by `insert`.
    KeyMismatch,
    /// A peeled element is not the chunking of any byte string.
    NotAnElement,
}

/// The position PRF with its key schedule expanded once, so the `γ` lookups
/// of an insertion or a peel share it.
fn prf_cipher(key: &[u8; PRF_KEY_BYTES]) -> Aes128 {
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

impl IbltEncoding {
    pub fn new(params: IbltParams) -> Self {
        let n = params.total_cells();
        let k = (0..K_LIMBS).map(|_| vec![0i64; n]).collect();
        let v = (0..params.element_symbols())
            .map(|_| vec![0i64; n])
            .collect();
        Self {
            c: vec![0; n],
            k,
            v,
            params,
        }
    }

    fn idx(&self, row: usize, col: usize) -> usize {
        row * self.params.delta + col
    }

    /// May be called repeatedly; one item per client is enforced by client code,
    /// not by this multiset encoding.
    pub fn insert<R: Rng>(&mut self, rng: &mut R, element: &[u8]) {
        let r: u128 = rng.gen::<u128>() % self.params.r_space();
        self.insert_with_r(element, r);
    }

    pub fn insert_with_r(&mut self, element: &[u8], r: u128) {
        assert_eq!(
            element.len(),
            self.params.element_bytes,
            "element length must match params.element_bytes",
        );
        let symbols: Vec<i64> =
            chunking::pack(element, BITS_PER_CHUNK, self.params.element_symbols())
                .into_iter()
                .map(|s| s as i64)
                .collect();
        self.insert_symbols_with_r(&symbols, r);
    }

    fn insert_symbols_with_r(&mut self, payload: &[i64], r: u128) {
        debug_assert!(r < self.params.r_space(), "r must be in [0, t^K_LIMBS)");
        let t = PLAINTEXT_MODULUS as u128;
        let mut limbs = [0i64; K_LIMBS];
        let mut acc = r;
        for limb in limbs.iter_mut() {
            *limb = center_lifted_i64((acc % t) as i64, PLAINTEXT_MODULUS as i64);
            acc /= t;
        }
        let payload_reduced: Vec<i64> = payload
            .iter()
            .map(|&x| center_i64(x, PLAINTEXT_MODULUS as i64))
            .collect();
        let cipher = prf_cipher(&self.params.prf_key);
        for row in 0..self.params.gamma {
            let col = prf_bucket(&cipher, row, r, self.params.delta);
            let idx = self.idx(row, col);
            self.c[idx] = center_i64(self.c[idx] + 1, PLAINTEXT_MODULUS as i64);
            for ell in 0..K_LIMBS {
                self.k[ell][idx] =
                    center_i64(self.k[ell][idx] + limbs[ell], PLAINTEXT_MODULUS as i64);
            }
            for s in 0..payload_reduced.len() {
                self.v[s][idx] = center_i64(
                    self.v[s][idx] + payload_reduced[s],
                    PLAINTEXT_MODULUS as i64,
                );
            }
        }
    }

    /// The multiset of elements, sorted.
    pub fn decode(&self) -> Result<Vec<Vec<u8>>, IbltError> {
        let mut elements = self
            .peel()?
            .par_iter()
            .map(|symbols| {
                let canonical: Vec<u64> = symbols.iter().map(|&s| s as u64).collect();
                chunking::unpack(&canonical, BITS_PER_CHUNK, self.params.element_bytes)
                    .map_err(|_| IbltError::NotAnElement)
            })
            .collect::<Result<Vec<_>, _>>()?;
        elements.sort();
        Ok(elements)
    }

    /// The peeled elements, as symbols in `[0, t)`.
    fn peel(&self) -> Result<Vec<Vec<i64>>, IbltError> {
        let mut c = self.c.clone();
        let mut k = self.k.clone();
        let mut v = self.v.clone();

        let mut queue: Vec<(usize, usize)> = Vec::new();
        for row in 0..self.params.gamma {
            for col in 0..self.params.delta {
                if c[row * self.params.delta + col] == 1 {
                    queue.push((row, col));
                }
            }
        }

        let mut emitted: Vec<Vec<i64>> = Vec::new();
        let mut limb_signed = [0i64; K_LIMBS];
        let mut x_star_buf = vec![0i64; self.params.element_symbols()];
        let t_u128 = PLAINTEXT_MODULUS as u128;
        let cipher = prf_cipher(&self.params.prf_key);
        while let Some((row, col)) = queue.pop() {
            let idx = row * self.params.delta + col;
            if c[idx] != 1 {
                continue;
            }
            let mut r_star: u128 = 0;
            let mut place: u128 = 1;
            for ell in 0..K_LIMBS {
                let signed = k[ell][idx];
                limb_signed[ell] = signed;
                r_star += lift_i64(signed, PLAINTEXT_MODULUS as i64) as u128 * place;
                place *= t_u128;
            }
            // the paper's two guards: an honest sum never trips them, and a
            // forged table cannot make peeling run past `capacity` elements
            if emitted.len() >= self.params.capacity {
                return Err(IbltError::OverCapacity);
            }
            if prf_bucket(&cipher, row, r_star, self.params.delta) != col {
                return Err(IbltError::KeyMismatch);
            }
            for s in 0..x_star_buf.len() {
                x_star_buf[s] = v[s][idx];
            }
            emitted.push(
                x_star_buf
                    .iter()
                    .map(|&x| lift_i64(x, PLAINTEXT_MODULUS as i64))
                    .collect(),
            );
            for i in 0..self.params.gamma {
                let j = prf_bucket(&cipher, i, r_star, self.params.delta);
                let cell = i * self.params.delta + j;
                c[cell] = center_i64(c[cell] - 1, PLAINTEXT_MODULUS as i64);
                for ell in 0..K_LIMBS {
                    k[ell][cell] =
                        center_i64(k[ell][cell] - limb_signed[ell], PLAINTEXT_MODULUS as i64);
                }
                for s in 0..x_star_buf.len() {
                    v[s][cell] = center_i64(v[s][cell] - x_star_buf[s], PLAINTEXT_MODULUS as i64);
                }
                if c[cell] == 1 {
                    queue.push((i, j));
                }
            }
        }

        if c.iter().any(|&x| x != 0)
            || k.iter().any(|limb| limb.iter().any(|&x| x != 0))
            || v.iter().any(|sym| sym.iter().any(|&x| x != 0))
        {
            return Err(IbltError::PeelStalled);
        }
        Ok(emitted)
    }

    pub fn n_polys(params: &IbltParams) -> usize {
        params.total_scalars().div_ceil(N)
    }

    /// Cover-traffic message: zero polys
    pub fn cover(params: &IbltParams) -> Vec<KahePoly> {
        Self::new(params.clone()).pack()
    }

    pub fn pack(&self) -> Vec<KahePoly> {
        let total = self.params.total_scalars();
        let n_polys = total.div_ceil(N);
        let mut polys = Vec::with_capacity(n_polys);
        let mut buf = [0i64; N];
        let mut written = 0usize;
        let mut feed = |val: i64, polys: &mut Vec<KahePoly>| {
            buf[written % N] = val;
            written += 1;
            if written.is_multiple_of(N) {
                polys.push(KahePoly::from_coeffs(buf));
                buf = [0i64; N];
            }
        };
        for &x in &self.c {
            feed(x, &mut polys);
        }
        for limb in &self.k {
            for &x in limb {
                feed(x, &mut polys);
            }
        }
        for sym in &self.v {
            for &x in sym {
                feed(x, &mut polys);
            }
        }
        if !written.is_multiple_of(N) {
            polys.push(KahePoly::from_coeffs(buf));
        }
        debug_assert_eq!(polys.len(), n_polys);
        polys
    }

    pub fn unpack(params: &IbltParams, polys: &[KahePoly]) -> Self {
        let total = params.total_scalars();
        assert_eq!(polys.len(), total.div_ceil(N));
        let mut flat: Vec<i64> = Vec::with_capacity(polys.len() * N);
        for p in polys {
            let mut q = *p;
            q.center();
            flat.extend_from_slice(q.coeffs());
        }

        let cells = params.total_cells();
        let c = flat[..cells].to_vec();
        let k: Vec<Vec<i64>> = (0..K_LIMBS)
            .map(|ell| flat[(1 + ell) * cells..(2 + ell) * cells].to_vec())
            .collect();
        let v_base = (1 + K_LIMBS) * cells;
        let v: Vec<Vec<i64>> = (0..params.element_symbols())
            .map(|s| flat[v_base + s * cells..v_base + (s + 1) * cells].to_vec())
            .collect();
        Self {
            params: params.clone(),
            c,
            k,
            v,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    fn params_for(gamma: usize, delta: usize, element_bytes: usize, seed: u8) -> IbltParams {
        // sized the way `channel` does: γ·δ = 3ρ cells hold ρ elements
        let capacity = (gamma * delta).div_ceil(3);
        let mut rng = ChaCha20Rng::from_seed([seed; 32]);
        IbltParams::new(&mut rng, gamma, delta, capacity, element_bytes)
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

    /// An honest table with one element, whose cell keys are then moved so
    /// the count-one cell's key no longer hashes to it.
    #[test]
    fn forged_cell_key_rejected() {
        let mut rng = ChaCha20Rng::from_seed([7u8; 32]);
        let mut enc = IbltEncoding::new(params_for(4, 16, 4, 3));
        enc.insert(&mut rng, &[42, 0, 0, 0]);
        for limb in enc.k.iter_mut() {
            for cell in limb.iter_mut() {
                if *cell != 0 {
                    *cell = center_i64(*cell + 1, PLAINTEXT_MODULUS as i64);
                }
            }
        }
        assert_eq!(enc.decode(), Err(IbltError::KeyMismatch));
    }

    /// One more honest element than the capacity peels fine but is refused,
    /// since the table then is not a sum the scheme promises to decode.
    #[test]
    fn over_capacity_rejected() {
        let mut rng = ChaCha20Rng::from_seed([8u8; 32]);
        let mut enc = IbltEncoding::new(IbltParams::new(&mut rng, 4, 64, 3, 1));
        for x in [1, 2, 3, 4] {
            enc.insert(&mut rng, &[x]);
        }
        assert_eq!(enc.decode(), Err(IbltError::OverCapacity));
    }

    #[test]
    fn single_element_round_trip() {
        let mut rng = ChaCha20Rng::from_seed([0u8; 32]);
        let mut enc = IbltEncoding::new(params_for(4, 16, 1, 1));
        enc.insert(&mut rng, &[42]);
        assert_eq!(enc.decode(), Ok(vec![vec![42]]));
    }

    #[test]
    fn multi_element_round_trip() {
        let mut rng = ChaCha20Rng::from_seed([1u8; 32]);
        let mut enc = IbltEncoding::new(params_for(4, 64, 2, 2));
        let want = elements(8, 2);
        for e in &want {
            enc.insert(&mut rng, e);
        }
        assert_eq!(enc.decode(), Ok(sorted(want)));
    }

    #[test]
    fn pack_unpack_round_trip() {
        let mut rng = ChaCha20Rng::from_seed([4u8; 32]);
        let pp = params_for(4, 32, 3, 5);
        let mut enc = IbltEncoding::new(pp.clone());
        let want = elements(5, 3);
        for e in &want {
            enc.insert(&mut rng, e);
        }
        let polys = enc.pack();
        assert_eq!(polys.len(), IbltEncoding::n_polys(&pp));
        let restored = IbltEncoding::unpack(&pp, &polys);
        assert_eq!(restored, enc);
        assert_eq!(restored.decode(), Ok(sorted(want)));
    }

    #[test]
    fn pack_sum_unpacks_to_union() {
        let mut rng = ChaCha20Rng::from_seed([6u8; 32]);
        let pp = params_for(4, 32, 3, 7);
        let mut a = IbltEncoding::new(pp.clone());
        let mut b = IbltEncoding::new(pp.clone());
        let want = elements(6, 3);
        for e in &want[..3] {
            a.insert(&mut rng, e);
        }
        for e in &want[3..] {
            b.insert(&mut rng, e);
        }
        let summed: Vec<KahePoly> = a.pack().iter().zip(b.pack()).map(|(x, y)| *x + y).collect();
        assert_eq!(
            IbltEncoding::unpack(&pp, &summed).decode(),
            Ok(sorted(want))
        );
    }

    /// 64-byte elements take 16 symbols; the counters and keys are shared
    /// across all of them.
    #[test]
    fn multi_symbol_round_trip() {
        let mut rng = ChaCha20Rng::from_seed([13u8; 32]);
        let pp = params_for(4, 64, 64, 17);
        assert_eq!(pp.element_symbols(), 16);
        let mut enc = IbltEncoding::new(pp);
        let want = elements(10, 64);
        for e in &want {
            enc.insert(&mut rng, e);
        }
        assert_eq!(enc.decode(), Ok(sorted(want)));
    }

    #[test]
    #[should_panic(expected = "element length must match")]
    fn element_length_mismatch_panics() {
        let mut rng = ChaCha20Rng::from_seed([29u8; 32]);
        let mut enc = IbltEncoding::new(params_for(4, 32, 3, 41));
        enc.insert(&mut rng, &[1, 2]);
    }

    /// Adds `delta` to symbol `s` of the one element in `enc`, in every cell
    /// it occupies.
    fn shift_symbol(enc: &mut IbltEncoding, s: usize, delta: i64) {
        for idx in 0..enc.c.len() {
            if enc.c[idx] != 0 {
                enc.v[s][idx] = center_i64(enc.v[s][idx] + delta, PLAINTEXT_MODULUS as i64);
            }
        }
    }

    #[test]
    fn sum_that_is_no_element_rejected() {
        let mut rng = ChaCha20Rng::from_seed([37u8; 32]);
        let pp = params_for(4, 16, 8, 43);
        let mut honest = IbltEncoding::new(pp);
        // symbol 0 is zero, so adding 2^34 gives 2^34 < t
        honest.insert(&mut rng, &[0, 0, 0, 0, 0, 6, 7, 8]);
        // a symbol of 2^34 or more
        let mut wide = honest.clone();
        shift_symbol(&mut wide, 0, 1 << BITS_PER_CHUNK);
        assert_eq!(wide.decode(), Err(IbltError::NotAnElement));
        // 8 bytes take two symbols; bit 64 of the element is padding
        let mut padded = honest;
        shift_symbol(&mut padded, 1, 1 << (64 - BITS_PER_CHUNK));
        assert_eq!(padded.decode(), Err(IbltError::NotAnElement));
    }
}
