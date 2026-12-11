//! Key-additive homomorphic encryption
//!
//! Lives on the prime ring `R_{q_kahe}` (`KahePoly`; q ≈ 2^46.0).
//! The modulus is chosen for headroom in the noise budget.
//!
//! Per-poly form:
//!
//! ```text
//! Enc(m, sk):  sample e ← D_σ^μ;  c = m + a·sk + t·e   mod q_kahe
//! Dec(c, sk):  ((c − a·sk) mod q_kahe) reduced mod t   (centered representatives)
//! ```
//!
//! Enc is computed in two steps: [`KaheScheme::enc_zero`] gives
//! `a·sk + t·e` before the message exists, and
//! [`Ciphertext::add_plaintext`] adds `m` once it does.
//!
//! Parameters:
//! - `a ∈ R_{q_kahe}^μ` — public vector.
//! - `sk ← D_σ` — a single discrete-Gaussian ring element.
//! - `e ← D_σ^μ` — discrete Gaussian fresh error.
//! - `σ =` [`SIGMA`] for both, sampled by [`crate::dgauss`].
//! - `t_modulus` — plaintext modulus. Plaintext lives in `R_t^μ` with centered
//!   representatives in `[−(t−1)/2, (t−1)/2]`. Aggregate decryption returns
//!   `Σm mod t`.

use crate::dgauss;
use crate::packing::{
    add_unpacked_poly64, bits_for_signed64, pack_poly64, poly_packed_len64, MAX_BITS64,
};
use crate::rings::{center_i64, MU_MAX, RHO_MAX};
use crate::{
    pointwise_dot_kahe, CsPoly, KaheNTTPoly, KahePoly, CS_MODULUS_OVER_TWO, KAHE_MODULUS,
    KAHE_MODULUS_OVER_TWO, N,
};
use rand::{CryptoRng, Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use rayon::prelude::*;

/// KAHE scheme contract.
pub(crate) trait KaheScheme {
    type Params;
    type Key: Clone;
    type AggKey: Clone;
    type Message: Clone;
    type Ciphertext: Clone;

    fn gen<R: CryptoRng + Rng>(rng: &mut R, pp: &Self::Params) -> Self::Key;
    /// The encryption of zero under `k`, to which the plaintext is added
    /// later ([`Ciphertext::add_plaintext`]): together they are the paper's
    /// `Enc(k, m)`.
    fn enc_zero<R: CryptoRng + Rng>(
        rng: &mut R,
        pp: &Self::Params,
        k: &Self::Key,
    ) -> Self::Ciphertext;
    fn dec(pp: &Self::Params, c: &Self::Ciphertext, k: &Self::AggKey) -> Self::Message;
    #[cfg(test)]
    fn agg_ctxt(cs: &[Self::Ciphertext]) -> Self::Ciphertext;
    #[cfg(test)]
    fn agg_key(ks: &[Self::Key]) -> Self::AggKey;
}

pub(crate) struct KaheParams {
    pub(crate) a_ntt: Vec<KaheNTTPoly>,
    pub(crate) mu_kahe: usize,
    pub(crate) t_modulus: u64,
}

/// A *fresh* KAHE key — one discrete-Gaussian ring element. Only valid input to
/// [`KaheScheme::enc_zero`].
#[derive(Clone)]
pub(crate) struct KaheKey(KahePoly);

impl KaheKey {
    pub(crate) fn inner(&self) -> &KahePoly {
        &self.0
    }
}

/// Aggregate KAHE key — element of `R_{q_kahe}`
#[derive(Clone)]
pub(crate) struct KaheAggKey(KahePoly);

impl KaheAggKey {
    pub(crate) fn inner(&self) -> &KahePoly {
        &self.0
    }
    pub(crate) fn from_component(component: KahePoly) -> Self {
        Self(component)
    }
}

// A ciphertext goes on the wire with each coefficient packed as its centered
// representative, in `[-(q-1)/2, (q-1)/2]`: unique only for an odd `q`, and
// it must fit the 64-bit packer.
const _: () = assert!(KAHE_MODULUS % 2 == 1, "KAHE_MODULUS should be odd");
const _: () = assert!(
    bits_for_signed64((KAHE_MODULUS / 2) as u64) <= MAX_BITS64,
    "KAHE coefficients should fit the 64-bit packer"
);

/// A KAHE ciphertext: one ring element per plaintext element.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Ciphertext(Vec<KahePoly>);

/// Most ciphertexts [`Ciphertext::sum_from_bytes`] sums: a field of
/// `⌈log₂ q⌉` bits, less the offset `(q-1)/2`, is below `2q` in absolute
/// value, even one that's then rejected, and the sums must stay in `i64`.
const MAX_SUMMANDS: usize = (i64::MAX / (2 * KAHE_MODULUS)) as usize;

/// Why bytes are not the wire form of a ciphertext.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CiphertextDecodeError {
    /// The bytes are not as long as a ciphertext of the expected width.
    WrongLength,
    /// A coefficient is not a canonical residue, which the encoder never
    /// writes.
    OutOfRange,
}

impl Ciphertext {
    /// The ring elements, one per plaintext element.
    pub(crate) fn polys(&self) -> &[KahePoly] {
        &self.0
    }

    /// Adds `plaintext` to what this ciphertext encrypts: an encryption of
    /// `m` becomes one of `m + plaintext` under the same key, since this
    /// scheme encrypts as `m + a·sk + t·e`. A client encrypts zero
    /// ([`KaheScheme::enc_zero`]) before its message exists and adds the
    /// message here.
    pub(crate) fn add_plaintext(&mut self, plaintext: &[KahePoly]) {
        assert_eq!(
            self.0.len(),
            plaintext.len(),
            "the plaintext should be as wide as the ciphertext",
        );
        self.0
            .par_iter_mut()
            .zip(plaintext.par_iter())
            .for_each(|(c, m)| *c += *m);
    }

    /// Length of the wire form of a ciphertext under `pp`.
    pub(crate) fn wire_len(pp: &KaheParams) -> usize {
        pp.mu_kahe * poly_packed_len64(KAHE_MODULUS)
    }

    /// The wire form: the ring elements, packed one after the other. Its
    /// length follows from the parameters, so it has no header.
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        // Each ring element packs into a whole number of bytes, so they are
        // packed in parallel, each into its own chunk.
        let len = poly_packed_len64(KAHE_MODULUS);
        let mut out = vec![0u8; self.0.len() * len];
        out.par_chunks_mut(len)
            .zip(self.0.par_iter())
            .for_each(|(chunk, p)| {
                let mut packed = Vec::with_capacity(len);
                pack_poly64(p.coeffs(), KAHE_MODULUS, &mut packed);
                chunk.copy_from_slice(&packed);
            });
        out
    }

    /// The sum of the ciphertexts under `pp` in `inputs`, given as their wire
    /// forms ([`Self::to_bytes`]); the sum of none is zero. Each input is
    /// unpacked straight into the sum, without building its ring elements.
    ///
    /// # Errors
    ///
    /// The index of an input that doesn't parse, any one if there are
    /// several, and why.
    ///
    /// # Panics
    ///
    /// If there are more inputs than the sum can hold in `i64`, far more
    /// than any round has.
    pub(crate) fn sum_from_bytes(
        pp: &KaheParams,
        inputs: &[&[u8]],
    ) -> Result<Self, (usize, CiphertextDecodeError)> {
        assert!(
            inputs.len() <= MAX_SUMMANDS,
            "there should be at most {MAX_SUMMANDS} ciphertexts to sum"
        );
        let mu = pp.mu_kahe;
        let len = Self::wire_len(pp);
        // One contiguous run of inputs per thread, each summed into its own
        // accumulator: splitting finer would allocate and merge an
        // accumulator of `mu` ring elements for every few inputs.
        let run = inputs.len().div_ceil(rayon::current_num_threads()).max(1);
        let sum = inputs
            .par_chunks(run)
            .enumerate()
            .map(|(r, inputs)| {
                let mut sum = vec![[0i64; N]; mu];
                for (k, bytes) in inputs.iter().enumerate() {
                    let i = r * run + k;
                    if bytes.len() != len {
                        return Err((i, CiphertextDecodeError::WrongLength));
                    }
                    let mut start = 0;
                    for acc in &mut sum {
                        start = add_unpacked_poly64(bytes, start, KAHE_MODULUS, acc)
                            .ok_or((i, CiphertextDecodeError::OutOfRange))?;
                    }
                }
                Ok(sum)
            })
            .try_reduce_with(|mut a, b| {
                for (x, y) in a.iter_mut().zip(&b) {
                    for (x, y) in x.iter_mut().zip(y) {
                        *x += y;
                    }
                }
                Ok(a)
            })
            .transpose()?;
        let polys = match sum {
            None => vec![KahePoly::default(); mu],
            Some(sum) => sum
                .into_iter()
                .map(|coeffs| {
                    let mut p = KahePoly::from_coeffs(coeffs);
                    p.center();
                    p
                })
                .collect(),
        };
        Ok(Self(polys))
    }
}

fn pad_poly(a_ntt: &[KaheNTTPoly], sk_ntt: &KaheNTTPoly, i: usize) -> KahePoly {
    KahePoly::from(&pointwise_dot_kahe(
        std::slice::from_ref(&a_ntt[i]),
        std::slice::from_ref(sk_ntt),
    ))
}

/// `t · e` for an error `e` of the sampler, as a centered polynomial. The
/// product is at most `t ·` [`dgauss::MAX_ABS`], which setup checks is below
/// `q/2`, so it needs no reduction and gets none: a `%` on it would take time
/// that depends on the error.
fn scale_error(e: &KahePoly, t: i64) -> KahePoly {
    KahePoly::from_coeffs(e.coeffs().map(|c| c * t))
}

/// Crucially centers mod `q` first and doesn't lift into `[0, q)`, which
/// would skew the mod-t residue whenever `q ≢ 0 (mod t)`.
pub(crate) fn poly_mod_t(poly: &KahePoly, t: u64) -> KahePoly {
    let mut p = *poly;
    p.center();
    let t_i = t as i64;
    let mut coeffs = [0i64; N];
    for (out, &c) in coeffs.iter_mut().zip(p.coeffs().iter()) {
        *out = center_i64(c, t_i);
    }
    KahePoly::from_coeffs(coeffs)
}

// ---------------------------------------------------------------
// Bridge: HVC ↔ KAHE via centered-representative re-interpretation
// ---------------------------------------------------------------

/// Lift a `CsPoly` (centered repr in `[-q_cs/2, q_cs/2]`) into a `KahePoly`
/// at q_kahe by reinterpreting coefficients as signed integers. Lossless iff
/// `‖input‖_∞ ≤ q_cs/2`, which holds for Shamir-recovered sums of up to
/// `RHO_MAX` fresh keys (checked below).
pub(crate) fn lift_cs_to_kahe(p: &CsPoly) -> KahePoly {
    // A key's coefficients are at most `MAX_ABS` in absolute value.
    const _: () = assert!(RHO_MAX as i64 * dgauss::MAX_ABS <= CS_MODULUS_OVER_TWO as i64);
    let mut q = *p;
    q.center();
    debug_assert!(
        q.coeffs().iter().all(|&c| c.abs() <= CS_MODULUS_OVER_TWO),
        "lift_cs_to_kahe: input not centered after center()"
    );
    let coeffs: [i64; N] = core::array::from_fn(|i| q.coeffs()[i] as i64);
    KahePoly::from_signed_coeffs(&coeffs)
}

/// Reduce a small `KahePoly` (a fresh KAHE secret key, `‖·‖_∞ ≤`
/// [`dgauss::MAX_ABS`] `= 101`) into a `CsPoly` by centered-rep re-interpretation.
/// Lossless iff `‖input‖_∞ ≤ q_cs/2`. Used at the client side to feed Shamir
/// sharing, which operates over `R_{q_cs}`.
pub(crate) fn kahe_to_cs_centered(p: &KahePoly) -> CsPoly {
    let mut q = *p;
    q.center();
    debug_assert!(
        q.coeffs()
            .iter()
            .all(|&c| c.abs() <= CS_MODULUS_OVER_TWO as i64),
        "kahe_to_cs_centered: coefficient magnitude exceeds q_cs/2 = {} \
         (callers must only bridge small Gaussian-bounded values)",
        CS_MODULUS_OVER_TWO
    );
    let coeffs: [i32; N] = core::array::from_fn(|i| q.coeffs()[i] as i32);
    CsPoly::from_coeffs(coeffs)
}

pub(crate) struct Kahe;

impl Kahe {
    pub(crate) fn setup_with_dims<R: Rng>(
        rng: &mut R,
        mu_kahe: usize,
        t_modulus: u64,
    ) -> KaheParams {
        assert!(mu_kahe >= 1, "μ_kahe must be ≥ 1");
        assert!(
            mu_kahe <= MU_MAX,
            "μ_kahe must be ≤ {MU_MAX}, the widest ciphertext q is chosen for"
        );
        assert!(t_modulus >= 2, "t_modulus must be ≥ 2");
        assert!(
            t_modulus <= (KAHE_MODULUS_OVER_TWO / dgauss::MAX_ABS) as u64,
            "t_modulus · MAX_ABS must stay below q/2, so that errors scale without a reduction"
        );
        // Sample directly NTT-resident — uniform-in-NTT slot is statistically
        // equivalent to NTT(uniform coeff poly) and saves `μ` forward NTTs.
        let a_ntt: Vec<KaheNTTPoly> = {
            let mut values: Vec<_> = std::iter::repeat_with(KaheNTTPoly::default)
                .take(mu_kahe)
                .collect();
            for value in &mut values {
                value.fill_random(rng);
            }
            values
        };
        KaheParams {
            a_ntt,
            mu_kahe,
            t_modulus,
        }
    }
}

/// The parameter `σ` of the discrete Gaussian distribution of keys and errors,
/// with probabilities proportional to `exp(−x²/(2σ²))`: the reference
/// parameter set's, for which [`dgauss`]'s table is generated.
pub(crate) const SIGMA: f64 = dgauss::SIGMA;

impl KaheScheme for Kahe {
    type Params = KaheParams;
    type Key = KaheKey;
    type AggKey = KaheAggKey;
    type Message = Vec<KahePoly>;
    type Ciphertext = Ciphertext;

    fn gen<R: CryptoRng + Rng>(rng: &mut R, _pp: &KaheParams) -> KaheKey {
        KaheKey(dgauss::sample_poly(rng))
    }

    /// The encryption of zero under one key `sk`: for position `i ∈ [0, μ)`,
    /// `c_i = a_i·sk + t·e_i`, with a fresh `e_i ← D_σ`.
    fn enc_zero<R: CryptoRng + Rng>(rng: &mut R, pp: &KaheParams, k: &KaheKey) -> Ciphertext {
        let t = pp.t_modulus as i64;
        let sk_ntt = KaheNTTPoly::from(k.inner());
        let total = pp.mu_kahe;
        let seeds = crate::fork_seeds(rng, total);
        let c = (0..total)
            .into_par_iter()
            .map(|i| {
                let pad = pad_poly(&pp.a_ntt, &sk_ntt, i);
                let mut item_rng = ChaCha20Rng::from_seed(seeds[i]);
                let e = dgauss::sample_poly(&mut item_rng);
                let te = scale_error(&e, t);
                pad + te
            })
            .collect();
        Ciphertext(c)
    }

    /// `((c_i − a_i·sk_agg) mod q_kahe) reduced mod t`, per position.
    fn dec(pp: &KaheParams, c: &Ciphertext, k: &KaheAggKey) -> Vec<KahePoly> {
        let c = c.polys();
        debug_assert_eq!(
            c.len(),
            pp.mu_kahe,
            "the ciphertext should be as wide as the parameters"
        );
        let sk_ntt = KaheNTTPoly::from(k.inner());
        let total = c.len();
        (0..total)
            .into_par_iter()
            .map(|i| {
                let pad = pad_poly(&pp.a_ntt, &sk_ntt, i);
                let raw = c[i] - pad;
                poly_mod_t(&raw, pp.t_modulus)
            })
            .collect()
    }

    #[cfg(test)]
    fn agg_ctxt(cs: &[Ciphertext]) -> Ciphertext {
        let mut sum = vec![KahePoly::default(); cs.first().map_or(0, |c| c.0.len())];
        for c in cs {
            for (s, &p) in sum.iter_mut().zip(&c.0) {
                *s += p;
            }
        }
        Ciphertext(sum)
    }

    #[cfg(test)]
    fn agg_key(ks: &[KaheKey]) -> KaheAggKey {
        KaheAggKey(
            ks.iter()
                .fold(KahePoly::default(), |acc, k| acc + *k.inner()),
        )
    }
}

// Suppress unused warning for re-exported KAHE_MODULUS_OVER_TWO consumers
// (used by bridge debug assertions transitively).
const _: i64 = KAHE_MODULUS_OVER_TWO;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rings::PLAINTEXT_MODULUS;
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    /// `m` encrypted under `k` as a client encrypts: zero first, then the
    /// plaintext added.
    fn encrypt<R: CryptoRng + Rng>(
        rng: &mut R,
        pp: &KaheParams,
        k: &KaheKey,
        m: &[KahePoly],
    ) -> Ciphertext {
        let mut c = Kahe::enc_zero(rng, pp, k);
        c.add_plaintext(m);
        c
    }

    fn one_poly<R: Rng>(rng: &mut R) -> KaheParams {
        Kahe::setup_with_dims(rng, 1, PLAINTEXT_MODULUS)
    }

    fn rand_message_poly<R: Rng>(rng: &mut R, t: u64) -> KahePoly {
        let half = (t / 2) as i64;
        let mut coeffs = [0i64; N];
        for c in coeffs.iter_mut() {
            *c = rng.gen_range(0..t) as i64 - half;
        }
        KahePoly::from_coeffs(coeffs)
    }

    #[test]
    fn round_trip() {
        let mut rng = ChaCha20Rng::from_seed([7u8; 32]);
        let pp = one_poly(&mut rng);
        let k = Kahe::gen(&mut rng, &pp);
        let m: Vec<KahePoly> = (0..pp.mu_kahe)
            .map(|_| rand_message_poly(&mut rng, pp.t_modulus))
            .collect();
        let c = encrypt(&mut rng, &pp, &k, &m);
        let agg = Kahe::agg_key(std::slice::from_ref(&k));
        assert_eq!(Kahe::dec(&pp, &c, &agg), m);
    }

    #[test]
    fn round_trip_at_the_ends_of_the_centered_range() {
        let mut rng = ChaCha20Rng::from_seed([8u8; 32]);
        let pp = one_poly(&mut rng);
        let k = Kahe::gen(&mut rng, &pp);
        let h = (pp.t_modulus as i64 - 1) / 2;
        let mut coeffs = [0i64; N];
        coeffs[..4].copy_from_slice(&[h, -h, h - 1, -h + 1]);
        let m = vec![KahePoly::from_coeffs(coeffs)];
        let c = encrypt(&mut rng, &pp, &k, &m);
        let agg = Kahe::agg_key(std::slice::from_ref(&k));
        let got = Kahe::dec(&pp, &c, &agg);
        assert_eq!(got[0].coeffs()[..4], [h, -h, h - 1, -h + 1]);
    }

    #[test]
    fn additive_homomorphism() {
        let mut rng = ChaCha20Rng::from_seed([11u8; 32]);
        let pp = one_poly(&mut rng);
        let n = 5;
        let keys: Vec<KaheKey> = (0..n).map(|_| Kahe::gen(&mut rng, &pp)).collect();
        let msgs: Vec<Vec<KahePoly>> = (0..n)
            .map(|_| {
                (0..pp.mu_kahe)
                    .map(|_| rand_message_poly(&mut rng, pp.t_modulus))
                    .collect()
            })
            .collect();
        let ctxts: Vec<Ciphertext> = keys
            .iter()
            .zip(&msgs)
            .map(|(k, m)| encrypt(&mut rng, &pp, k, m))
            .collect();

        let agg_c = Kahe::agg_ctxt(&ctxts);
        let agg_k = Kahe::agg_key(&keys);
        let agg_m_expected: Vec<KahePoly> = (0..pp.mu_kahe)
            .map(|i| {
                let summed = msgs.iter().fold(KahePoly::default(), |a, x| a + x[i]);
                poly_mod_t(&summed, pp.t_modulus)
            })
            .collect();

        assert_eq!(Kahe::dec(&pp, &agg_c, &agg_k), agg_m_expected);
    }

    #[test]
    fn shamir_recovered_agg_key_round_trip() {
        use crate::sss::{ShamirParams, ShamirSharing};

        let mut rng = ChaCha20Rng::from_seed([23u8; 32]);
        let pp = one_poly(&mut rng);
        let n_servers = 4;
        let t = 3;
        let shamir = ShamirParams::new(t, n_servers);
        let k = Kahe::gen(&mut rng, &pp);

        // Shamir runs over CsPoly (R_{q_cs}). Bridge KAHE → CS for shares,
        // recover at q_cs, bridge CS → KAHE for decryption.
        let secret_cs = kahe_to_cs_centered(k.inner());
        let shares = ShamirSharing::share(&mut rng, &shamir, &secret_cs);
        let samples: Vec<(usize, CsPoly)> = (0..t).map(|i| (i, shares[i])).collect();
        let recovered_cs = ShamirSharing::recover(&shamir, &samples).unwrap();
        let agg = KaheAggKey::from_component(lift_cs_to_kahe(&recovered_cs));

        let m: Vec<KahePoly> = (0..pp.mu_kahe)
            .map(|_| rand_message_poly(&mut rng, pp.t_modulus))
            .collect();
        let c = encrypt(&mut rng, &pp, &k, &m);
        assert_eq!(Kahe::dec(&pp, &c, &agg), m);
    }

    /// Aggregating ρ=200 ciphertexts decrypts to `Σm mod t` at the default
    /// parameters (sanity check for the noise budget at the bench operating point).
    #[test]
    fn aggregate_200_decrypts() {
        let mut rng = ChaCha20Rng::from_seed([29u8; 32]);
        let pp = one_poly(&mut rng);
        let n = 200;
        let keys: Vec<KaheKey> = (0..n).map(|_| Kahe::gen(&mut rng, &pp)).collect();
        let msgs: Vec<Vec<KahePoly>> = (0..n)
            .map(|_| {
                (0..pp.mu_kahe)
                    .map(|_| rand_message_poly(&mut rng, pp.t_modulus))
                    .collect()
            })
            .collect();
        let ctxts: Vec<Ciphertext> = keys
            .iter()
            .zip(&msgs)
            .map(|(k, m)| encrypt(&mut rng, &pp, k, m))
            .collect();

        let agg_c = Kahe::agg_ctxt(&ctxts);
        let agg_k = Kahe::agg_key(&keys);
        let agg_m_expected: Vec<KahePoly> = (0..pp.mu_kahe)
            .map(|i| {
                let summed = msgs.iter().fold(KahePoly::default(), |a, x| a + x[i]);
                poly_mod_t(&summed, pp.t_modulus)
            })
            .collect();
        assert_eq!(Kahe::dec(&pp, &agg_c, &agg_k), agg_m_expected);
    }

    #[test]
    fn round_trip_wide_mu() {
        let mut rng = ChaCha20Rng::from_seed([13u8; 32]);
        let pp = Kahe::setup_with_dims(&mut rng, 20, PLAINTEXT_MODULUS);
        let k = Kahe::gen(&mut rng, &pp);
        let m: Vec<KahePoly> = (0..pp.mu_kahe)
            .map(|_| rand_message_poly(&mut rng, pp.t_modulus))
            .collect();
        let c = encrypt(&mut rng, &pp, &k, &m);
        assert_eq!(c.polys().len(), pp.mu_kahe);
        let agg = Kahe::agg_key(std::slice::from_ref(&k));
        assert_eq!(Kahe::dec(&pp, &c, &agg), m);
    }

    #[test]
    #[should_panic(expected = "μ_kahe must be ≤")]
    fn setup_rejects_mu_above_max() {
        let mut rng = ChaCha20Rng::from_seed([14u8; 32]);
        Kahe::setup_with_dims(&mut rng, MU_MAX + 1, PLAINTEXT_MODULUS);
    }

    #[test]
    fn additive_homomorphism_wide_mu() {
        let mut rng = ChaCha20Rng::from_seed([17u8; 32]);
        let pp = Kahe::setup_with_dims(&mut rng, 12, PLAINTEXT_MODULUS);
        let n = 5;
        let keys: Vec<KaheKey> = (0..n).map(|_| Kahe::gen(&mut rng, &pp)).collect();
        let msgs: Vec<Vec<KahePoly>> = (0..n)
            .map(|_| {
                (0..pp.mu_kahe)
                    .map(|_| rand_message_poly(&mut rng, pp.t_modulus))
                    .collect()
            })
            .collect();
        let ctxts: Vec<Ciphertext> = keys
            .iter()
            .zip(&msgs)
            .map(|(k, m)| encrypt(&mut rng, &pp, k, m))
            .collect();
        let agg_c = Kahe::agg_ctxt(&ctxts);
        let agg_k = Kahe::agg_key(&keys);
        let agg_m_expected: Vec<KahePoly> = (0..pp.mu_kahe)
            .map(|i| {
                let summed = msgs.iter().fold(KahePoly::default(), |a, x| a + x[i]);
                poly_mod_t(&summed, pp.t_modulus)
            })
            .collect();
        assert_eq!(Kahe::dec(&pp, &agg_c, &agg_k), agg_m_expected);
    }

    #[test]
    fn bridge_round_trip_small_values() {
        // The sum of up to `RHO_MAX` keys, as Shamir recovers it.
        let bound = RHO_MAX as i32 * dgauss::MAX_ABS as i32;
        let mut rng = ChaCha20Rng::from_seed([41u8; 32]);
        for i in 0..50 {
            let mut coeffs = [0i32; N];
            for c in coeffs.iter_mut() {
                *c = rng.gen_range(-bound..=bound);
            }
            if i == 0 {
                (coeffs[0], coeffs[1]) = (bound, -bound);
            }
            let cs = CsPoly::from_coeffs(coeffs);
            let kahe = lift_cs_to_kahe(&cs);
            // The lift preserves centered representatives for small inputs.
            for (a, b) in cs.coeffs().iter().zip(kahe.coeffs().iter()) {
                assert_eq!(*a as i64, *b);
            }
            // Round trip via kahe_to_cs_centered.
            let back = kahe_to_cs_centered(&kahe);
            for (a, b) in cs.coeffs().iter().zip(back.coeffs().iter()) {
                assert_eq!(*a, *b);
            }
        }
    }

    fn mean_and_variance(samples: &[i64]) -> (f64, f64) {
        let n = samples.len() as f64;
        let mean = samples.iter().map(|&x| x as f64).sum::<f64>() / n;
        let variance = samples
            .iter()
            .map(|&x| (x as f64 - mean).powi(2))
            .sum::<f64>()
            / n;
        (mean, variance)
    }

    // the discrete gaussian of width σ has variance σ², up to a negligible term
    fn assert_gaussian(samples: &[i64], sigma: f64, tolerance: f64) {
        let (mean, variance) = mean_and_variance(samples);
        let expected = sigma * sigma;
        assert!(mean.abs() < tolerance * sigma, "mean {mean}");
        assert!(
            (variance / expected - 1.0).abs() < tolerance,
            "variance {variance}, expected {expected}"
        );
        let largest = samples.iter().map(|x| x.abs()).max().unwrap_or(0);
        assert!(
            largest <= dgauss::MAX_ABS,
            "sample {largest} past the table's end"
        );
        assert!(
            largest as f64 > 3.0 * sigma,
            "no sample beyond three widths"
        );
    }

    // a fresh key is a gaussian poly of width σ, new on every call
    #[test]
    fn fresh_key_is_a_gaussian_poly() {
        let mut rng = ChaCha20Rng::from_seed([44u8; 32]);
        let pp = one_poly(&mut rng);
        let keys: Vec<KaheKey> = (0..32).map(|_| Kahe::gen(&mut rng, &pp)).collect();
        let mut coeffs = Vec::new();
        for k in &keys {
            let mut p = *k.inner();
            p.center();
            coeffs.extend_from_slice(p.coeffs());
        }
        assert_gaussian(&coeffs, SIGMA, 0.1);
        assert!(keys[0].inner() != keys[1].inner());
    }

    // `c − m − pad` is `t·e` for a gaussian `e` of width σ
    fn assert_scaled_noise(pp: &KaheParams, unmasked: &[KahePoly]) {
        let t = pp.t_modulus as i64;
        let mut noise = Vec::new();
        for poly in unmasked {
            let mut p = *poly;
            p.center();
            for &x in p.coeffs() {
                assert_eq!(x % t, 0, "not a multiple of t");
                noise.push(x / t);
            }
        }
        assert_gaussian(&noise, SIGMA, 0.1);
    }

    // the paper's ciphertext is `m + a·sk + t·e`: the pad puts it far from
    // the message, and removing the pad leaves gaussian noise scaled by t
    #[test]
    fn ciphertext_is_message_plus_pad_plus_scaled_noise() {
        let mut rng = ChaCha20Rng::from_seed([45u8; 32]);
        let pp = Kahe::setup_with_dims(&mut rng, 16, PLAINTEXT_MODULUS);
        let k = Kahe::gen(&mut rng, &pp);
        let m: Vec<KahePoly> = (0..pp.mu_kahe)
            .map(|_| rand_message_poly(&mut rng, pp.t_modulus))
            .collect();
        let c = encrypt(&mut rng, &pp, &k, &m);
        for i in 0..pp.mu_kahe {
            let mut masked = c.polys()[i] - m[i];
            masked.center();
            let far = masked
                .coeffs()
                .iter()
                .filter(|x| x.abs() > crate::KAHE_MODULUS / 8)
                .count();
            assert!(far > N / 2, "position {i} is not masked: {far} of {N}");
        }

        // under the key 1 the pad is `a` itself, so removing it needs no
        // multiplication and leaves only the noise
        let mut one = [0i64; N];
        one[0] = 1;
        let unit_key = KaheKey(KahePoly::from_coeffs(one));
        let c_unit = encrypt(&mut rng, &pp, &unit_key, &m);
        let unmasked: Vec<KahePoly> = (0..pp.mu_kahe)
            .map(|i| c_unit.polys()[i] - m[i] - KahePoly::from(&pp.a_ntt[i]))
            .collect();
        assert_scaled_noise(&pp, &unmasked);
    }

    // two encryptions of one message under one key differ: the noise is fresh
    #[test]
    fn encryption_noise_is_fresh() {
        let mut rng = ChaCha20Rng::from_seed([47u8; 32]);
        let pp = one_poly(&mut rng);
        let k = Kahe::gen(&mut rng, &pp);
        let m = vec![rand_message_poly(&mut rng, pp.t_modulus)];
        let first = encrypt(&mut rng, &pp, &k, &m);
        let second = encrypt(&mut rng, &pp, &k, &m);
        assert!(first != second);
    }

    fn rand_ciphertext<R: Rng>(rng: &mut R, pp: &KaheParams) -> Ciphertext {
        Ciphertext((0..pp.mu_kahe).map(|_| KahePoly::rand_poly(rng)).collect())
    }

    /// The same ciphertext with every ring element in centered
    /// representatives, as decoding gives it.
    fn centered(c: &Ciphertext) -> Ciphertext {
        let mut c = c.clone();
        for p in &mut c.0 {
            p.center();
        }
        c
    }

    /// The wire form is the ring elements, each packed on its own, one after
    /// the other, as long as `wire_len` says.
    #[test]
    fn ciphertext_is_its_ring_elements_packed_one_after_the_other() {
        let mut rng = ChaCha20Rng::from_seed([4u8; 32]);
        let pp = Kahe::setup_with_dims(&mut rng, 5, PLAINTEXT_MODULUS);
        let c = rand_ciphertext(&mut rng, &pp);
        let mut serial = Vec::new();
        for p in c.polys() {
            pack_poly64(p.coeffs(), KAHE_MODULUS, &mut serial);
        }
        assert_eq!(c.to_bytes(), serial);
        assert_eq!(serial.len(), Ciphertext::wire_len(&pp));
    }

    /// A ciphertext parses back from its wire form as a sum of one, and a
    /// sum of several is the sum of the ciphertexts; the sum of none is zero.
    #[test]
    fn ciphertexts_sum_from_their_bytes() {
        let mut rng = ChaCha20Rng::from_seed([5u8; 32]);
        let pp = Kahe::setup_with_dims(&mut rng, 3, PLAINTEXT_MODULUS);
        let cs: Vec<Ciphertext> = (0..5).map(|_| rand_ciphertext(&mut rng, &pp)).collect();
        let bytes: Vec<Vec<u8>> = cs.iter().map(Ciphertext::to_bytes).collect();
        let inputs: Vec<&[u8]> = bytes.iter().map(Vec::as_slice).collect();

        assert_eq!(
            Ciphertext::sum_from_bytes(&pp, &inputs[..1]),
            Ok(centered(&cs[0]))
        );
        assert_eq!(
            Ciphertext::sum_from_bytes(&pp, &inputs),
            Ok(centered(&Kahe::agg_ctxt(&cs)))
        );
        assert_eq!(
            Ciphertext::sum_from_bytes(&pp, &[]),
            Ok(Ciphertext(vec![KahePoly::default(); 3]))
        );
    }

    /// An input that doesn't parse is named by its index: one of the wrong
    /// length, or with a field above `q - 1` in its second ring element.
    #[test]
    fn ciphertexts_that_dont_parse_are_named() {
        let mut rng = ChaCha20Rng::from_seed([6u8; 32]);
        let pp = Kahe::setup_with_dims(&mut rng, 2, PLAINTEXT_MODULUS);
        let good = rand_ciphertext(&mut rng, &pp).to_bytes();
        let mut longer = rand_ciphertext(&mut rng, &pp);
        longer.0.push(KahePoly::rand_poly(&mut rng));
        let longer = longer.to_bytes();
        let mut non_canonical = good.clone();
        let bits = 8 * poly_packed_len64(KAHE_MODULUS) / N;
        let at = 8 * poly_packed_len64(KAHE_MODULUS) + 5 * bits;
        crate::packing::set_field(&mut non_canonical, at, bits as u32, KAHE_MODULUS as u64);
        for (bad, why) in [
            (&good[1..], CiphertextDecodeError::WrongLength),
            (&longer[..], CiphertextDecodeError::WrongLength),
            (&non_canonical[..], CiphertextDecodeError::OutOfRange),
        ] {
            let inputs = [&good[..], &good[..], &good[..], bad, &good[..]];
            assert_eq!(Ciphertext::sum_from_bytes(&pp, &inputs), Err((3, why)));
        }
    }

    /// With more inputs than threads, each thread sums a run of several, and
    /// an input that doesn't parse is still named by its index among all. The
    /// pool has 4 threads, so each run has 25 inputs on any machine.
    #[test]
    fn long_sums_name_the_input_that_doesnt_parse() {
        let mut rng = ChaCha20Rng::from_seed([7u8; 32]);
        let pp = Kahe::setup_with_dims(&mut rng, 1, PLAINTEXT_MODULUS);
        let cs: Vec<Ciphertext> = (0..100).map(|_| rand_ciphertext(&mut rng, &pp)).collect();
        let bytes: Vec<Vec<u8>> = cs.iter().map(Ciphertext::to_bytes).collect();
        let mut inputs: Vec<&[u8]> = bytes.iter().map(Vec::as_slice).collect();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("a pool of 4 threads should build");
        pool.install(|| {
            assert_eq!(
                Ciphertext::sum_from_bytes(&pp, &inputs),
                Ok(centered(&Kahe::agg_ctxt(&cs)))
            );
            let short = &bytes[71][1..];
            inputs[71] = short;
            assert_eq!(
                Ciphertext::sum_from_bytes(&pp, &inputs),
                Err((71, CiphertextDecodeError::WrongLength))
            );
        });
    }
}
