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
//! Parameters:
//! - `a ∈ R_{q_kahe}^μ` — public vector.
//! - `sk ← D_σ` — a single discrete-Gaussian ring element.
//! - `e ← D_σ^μ` — discrete Gaussian fresh error.
//! - `σ =` [`SIGMA`] for both, sampled by [`crate::dgauss`].
//! - `t_modulus` — plaintext modulus. Plaintext lives in `R_t^μ` with centered
//!   representatives in `[−(t−1)/2, (t−1)/2]`. Aggregate decryption returns
//!   `Σm mod t`.

use crate::crs::{CrsExpander, Seed};
use crate::dgauss;
use crate::rings::{center_i64, MU_MAX, RHO_MAX};
use crate::{
    pointwise_dot_kahe, CsPoly, KaheNTTPoly, KahePoly, CS_MODULUS_OVER_TWO, KAHE_MODULUS_OVER_TWO,
    N,
};
use rand::{CryptoRng, Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use rayon::prelude::*;
use std::sync::OnceLock;

/// KAHE scheme contract.
pub trait KaheScheme {
    type Params;
    type Key: Clone;
    type AggKey: Clone;
    type Message: Clone;
    type Ciphertext: Clone;

    fn gen<R: CryptoRng + Rng>(rng: &mut R, pp: &Self::Params) -> Self::Key;
    fn enc<R: CryptoRng + Rng>(
        rng: &mut R,
        pp: &Self::Params,
        k: &Self::Key,
        m: &Self::Message,
    ) -> Self::Ciphertext;
    fn dec(pp: &Self::Params, c: &Self::Ciphertext, k: &Self::AggKey) -> Self::Message;
    #[cfg(test)]
    fn agg_ctxt(cs: &[Self::Ciphertext]) -> Self::Ciphertext;
    #[cfg(test)]
    fn agg_key(ks: &[Self::Key]) -> Self::AggKey;
}

pub struct KaheParams {
    /// The seed `a` is expanded from.
    seed: Seed,
    a_ntt: OnceLock<Vec<KaheNTTPoly>>,
    pub mu_kahe: usize,
    pub t_modulus: u64,
}

/// A *fresh* KAHE key — one discrete-Gaussian ring element. Only valid input to
/// [`KaheScheme::enc`].
#[derive(Clone)]
pub struct KaheKey(KahePoly);

impl KaheKey {
    pub(crate) fn inner(&self) -> &KahePoly {
        &self.0
    }
}

/// Aggregate KAHE key — element of `R_{q_kahe}`
#[derive(Clone)]
pub struct KaheAggKey(KahePoly);

impl KaheAggKey {
    pub(crate) fn inner(&self) -> &KahePoly {
        &self.0
    }
    pub fn from_component(component: KahePoly) -> Self {
        Self(component)
    }
}

fn pad_poly(a_ntt: &[KaheNTTPoly], sk_ntt: &KaheNTTPoly, i: usize) -> KahePoly {
    KahePoly::from(&pointwise_dot_kahe(
        std::slice::from_ref(&a_ntt[i]),
        std::slice::from_ref(sk_ntt),
    ))
}

/// Accumulate `Σ_client cs[client][pos]` into an `i64[N]` accumulator. Summing
/// ρ centered coefficients (each `≤ q/2 < 2^48`) reaches `ρ·2^48 < 2^63` for
/// any realistic ρ, so plain i64 accumulation with one final reduction is safe.
/// The AVX2 specialization is x86-only by design; other targets use the scalar
/// fallback and should not treat this loop as part of the portable NTT backend.
fn accumulate_pos(acc: &mut [i64; N], cs: &[&[KahePoly]], pos: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            unsafe { accumulate_pos_avx2(acc, cs, pos) };
            return;
        }
    }
    for client in cs {
        let src = client[pos].coeffs();
        for i in 0..N {
            acc[i] += src[i];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_pos_avx2(acc: &mut [i64; N], cs: &[&[KahePoly]], pos: usize) {
    use std::arch::x86_64::*;
    debug_assert_eq!(N % 4, 0);
    for client in cs {
        let src = client[pos].coeffs().as_ptr();
        let mut i = 0usize;
        while i < N {
            let v = _mm256_loadu_si256(src.add(i) as *const __m256i);
            let a = _mm256_loadu_si256(acc.as_ptr().add(i) as *const __m256i);
            let s = _mm256_add_epi64(a, v);
            _mm256_storeu_si256(acc.as_mut_ptr().add(i) as *mut __m256i, s);
            i += 4;
        }
    }
}

/// `poly[i] · scale` mod q. Products reach `q/2 · t ≈ 2^83`,
/// so i128.
fn scale_poly(poly: &KahePoly, scale: i64) -> KahePoly {
    let mut coeffs = [0i64; N];
    let q = crate::KAHE_MODULUS as i128;
    for (out, &c) in coeffs.iter_mut().zip(poly.coeffs().iter()) {
        *out = ((c as i128) * (scale as i128) % q) as i64;
    }
    let mut p = KahePoly::from_coeffs(coeffs);
    p.center();
    p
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
pub fn lift_cs_to_kahe(p: &CsPoly) -> KahePoly {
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
pub fn kahe_to_cs_centered(p: &KahePoly) -> CsPoly {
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

pub struct Kahe;

impl KaheParams {
    /// The vector `a`, in the NTT domain, expanded from the parameters' seed
    /// (see [`crate::crs`]) at first use and sampled in coefficient form.
    ///
    /// Sampling in the NTT domain would save `μ` forward NTTs, but the `a`
    /// expanded from a seed would then depend on the NTT's root of unity and
    /// evaluation order, which another implementation may choose differently.
    pub(crate) fn a_ntt(&self) -> &[KaheNTTPoly] {
        if let Some(a) = self.a_ntt.get() {
            return a;
        }
        // Expanded outside the cell: while this thread waits for the parallel
        // expansion, rayon may run another task on it that reads `a`, and that
        // read would block forever inside `get_or_init`. Threads that arrive
        // before the first expansion finishes each expand `a`; one result is
        // kept.
        let a: Vec<KaheNTTPoly> = (0..self.mu_kahe)
            .into_par_iter()
            .map(|i| {
                let a = KahePoly::uniform(&mut CrsExpander::new(&self.seed, b"a", i));
                KaheNTTPoly::from(&a)
            })
            .collect();
        self.a_ntt.get_or_init(|| a)
    }

    /// Expands `a` now rather than at first use.
    pub fn expand_a(&self) {
        self.a_ntt();
    }

    /// Whether `a` has been expanded.
    #[cfg(test)]
    pub(crate) fn a_is_expanded(&self) -> bool {
        self.a_ntt.get().is_some()
    }

    pub(crate) fn zero_message(&self) -> Vec<KahePoly> {
        vec![KahePoly::default(); self.mu_kahe]
    }
}

impl Kahe {
    /// Parameters for `μ = mu_kahe` polynomials and plaintext modulus
    /// `t_modulus`, with the vector `a` expanded from `seed` at first use
    /// ([`KaheParams::a_ntt`]) or by [`KaheParams::expand_a`].
    pub fn setup(seed: &Seed, mu_kahe: usize, t_modulus: u64) -> KaheParams {
        assert!(mu_kahe >= 1, "μ_kahe must be ≥ 1");
        assert!(
            mu_kahe <= MU_MAX,
            "μ_kahe must be ≤ {MU_MAX}, the widest ciphertext q is chosen for"
        );
        assert!(t_modulus >= 2, "t_modulus must be ≥ 2");
        KaheParams {
            seed: *seed,
            a_ntt: OnceLock::new(),
            mu_kahe,
            t_modulus,
        }
    }

    pub fn agg_ctxt_refs(cs: &[&[KahePoly]]) -> Vec<KahePoly> {
        if cs.is_empty() {
            return Vec::new();
        }
        let len = cs[0].len();
        debug_assert!(cs.iter().all(|c| c.len() == len));
        let q = crate::KAHE_MODULUS;
        (0..len)
            .into_par_iter()
            .map(|pos| {
                let mut acc = [0i64; N];
                accumulate_pos(&mut acc, cs, pos);
                let mut coeffs = [0i64; N];
                for (out, &a) in coeffs.iter_mut().zip(acc.iter()) {
                    *out = center_i64(a, q);
                }
                KahePoly::from_coeffs(coeffs)
            })
            .collect()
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
    type Ciphertext = Vec<KahePoly>;

    fn gen<R: CryptoRng + Rng>(rng: &mut R, _pp: &KaheParams) -> KaheKey {
        KaheKey(dgauss::sample_poly(rng))
    }

    /// Encrypt up to `μ` plaintext polys under one key `sk`. For position
    /// `i ∈ [0, μ)`: `c_i = m_i + a_i·sk + t·e_i`, with a fresh `e_i ← D_σ`.
    fn enc<R: CryptoRng + Rng>(
        rng: &mut R,
        pp: &KaheParams,
        k: &KaheKey,
        m: &Vec<KahePoly>,
    ) -> Vec<KahePoly> {
        debug_assert!(m.len() <= pp.mu_kahe);
        let t = pp.t_modulus as i64;
        let a_ntt = pp.a_ntt();
        let sk_ntt = KaheNTTPoly::from(k.inner());
        let total = m.len();
        let seeds = crate::fork_seeds(rng, total);
        (0..total)
            .into_par_iter()
            .map(|i| {
                let pad = pad_poly(a_ntt, &sk_ntt, i);
                let mut item_rng = ChaCha20Rng::from_seed(seeds[i]);
                let e = dgauss::sample_poly(&mut item_rng);
                let te = scale_poly(&e, t);
                m[i] + pad + te
            })
            .collect()
    }

    /// `((c_i − a_i·sk_agg) mod q_kahe) reduced mod t`, per position.
    fn dec(pp: &KaheParams, c: &Vec<KahePoly>, k: &KaheAggKey) -> Vec<KahePoly> {
        debug_assert!(c.len() <= pp.mu_kahe);
        let a_ntt = pp.a_ntt();
        let sk_ntt = KaheNTTPoly::from(k.inner());
        let total = c.len();
        (0..total)
            .into_par_iter()
            .map(|i| {
                let pad = pad_poly(a_ntt, &sk_ntt, i);
                let raw = c[i] - pad;
                poly_mod_t(&raw, pp.t_modulus)
            })
            .collect()
    }

    #[cfg(test)]
    fn agg_ctxt(cs: &[Vec<KahePoly>]) -> Vec<KahePoly> {
        let refs: Vec<&[KahePoly]> = cs.iter().map(Vec::as_slice).collect();
        Self::agg_ctxt_refs(&refs)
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

    fn one_poly<R: Rng>(rng: &mut R) -> KaheParams {
        Kahe::setup(&rng.gen(), 1, PLAINTEXT_MODULUS)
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
        let c = Kahe::enc(&mut rng, &pp, &k, &m);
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
        let c = Kahe::enc(&mut rng, &pp, &k, &m);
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
        let ctxts: Vec<Vec<KahePoly>> = keys
            .iter()
            .zip(&msgs)
            .map(|(k, m)| Kahe::enc(&mut rng, &pp, k, m))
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
        let c = Kahe::enc(&mut rng, &pp, &k, &m);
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
        let ctxts: Vec<Vec<KahePoly>> = keys
            .iter()
            .zip(&msgs)
            .map(|(k, m)| Kahe::enc(&mut rng, &pp, k, m))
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
        let pp = Kahe::setup(&rng.gen(), 20, PLAINTEXT_MODULUS);
        let k = Kahe::gen(&mut rng, &pp);
        let m: Vec<KahePoly> = (0..pp.mu_kahe)
            .map(|_| rand_message_poly(&mut rng, pp.t_modulus))
            .collect();
        let c = Kahe::enc(&mut rng, &pp, &k, &m);
        assert_eq!(c.len(), pp.mu_kahe);
        let agg = Kahe::agg_key(std::slice::from_ref(&k));
        assert_eq!(Kahe::dec(&pp, &c, &agg), m);
    }

    /// `a` is expanded only when it is first used or `expand_a` is called, and
    /// both give the same `a`.
    #[test]
    fn a_is_expanded_at_first_use_or_on_request() {
        let seed = [16u8; 32];
        let lazy = Kahe::setup(&seed, 3, PLAINTEXT_MODULUS);
        let eager = Kahe::setup(&seed, 3, PLAINTEXT_MODULUS);
        assert!(!lazy.a_is_expanded());
        assert!(!eager.a_is_expanded());
        eager.expand_a();
        assert!(eager.a_is_expanded());
        assert_eq!(lazy.a_ntt(), eager.a_ntt());
        assert!(lazy.a_is_expanded());
    }

    /// Many parallel tasks reading `a` for the first time all get it. With the
    /// expansion inside the cell's initialization, this hangs.
    #[test]
    fn first_use_from_parallel_tasks_gets_a() {
        for round in 0..20u8 {
            let pp = Kahe::setup(&[round; 32], 64, PLAINTEXT_MODULUS);
            let total: usize = (0..64).into_par_iter().map(|_| pp.a_ntt().len()).sum();
            assert_eq!(total, 64 * 64);
        }
    }

    #[test]
    #[should_panic(expected = "μ_kahe must be ≤")]
    fn setup_rejects_mu_above_max() {
        let mut rng = ChaCha20Rng::from_seed([14u8; 32]);
        Kahe::setup(&rng.gen(), MU_MAX + 1, PLAINTEXT_MODULUS);
    }

    /// A message shorter than `μ` is legal — the trailing positions are unused.
    #[test]
    fn round_trip_partial_width() {
        let mut rng = ChaCha20Rng::from_seed([19u8; 32]);
        let pp = Kahe::setup(&rng.gen(), 20, PLAINTEXT_MODULUS);
        let k = Kahe::gen(&mut rng, &pp);
        let m: Vec<KahePoly> = (0..13)
            .map(|_| rand_message_poly(&mut rng, pp.t_modulus))
            .collect();
        let c = Kahe::enc(&mut rng, &pp, &k, &m);
        assert_eq!(c.len(), 13);
        let agg = Kahe::agg_key(std::slice::from_ref(&k));
        assert_eq!(Kahe::dec(&pp, &c, &agg), m);
    }

    #[test]
    fn additive_homomorphism_wide_mu() {
        let mut rng = ChaCha20Rng::from_seed([17u8; 32]);
        let pp = Kahe::setup(&rng.gen(), 12, PLAINTEXT_MODULUS);
        let n = 5;
        let keys: Vec<KaheKey> = (0..n).map(|_| Kahe::gen(&mut rng, &pp)).collect();
        let msgs: Vec<Vec<KahePoly>> = (0..n)
            .map(|_| {
                (0..pp.mu_kahe)
                    .map(|_| rand_message_poly(&mut rng, pp.t_modulus))
                    .collect()
            })
            .collect();
        let ctxts: Vec<Vec<KahePoly>> = keys
            .iter()
            .zip(&msgs)
            .map(|(k, m)| Kahe::enc(&mut rng, &pp, k, m))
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
        let pp = Kahe::setup(&rng.gen(), 16, PLAINTEXT_MODULUS);
        let k = Kahe::gen(&mut rng, &pp);
        let m: Vec<KahePoly> = (0..pp.mu_kahe)
            .map(|_| rand_message_poly(&mut rng, pp.t_modulus))
            .collect();
        let c = Kahe::enc(&mut rng, &pp, &k, &m);
        for i in 0..pp.mu_kahe {
            let mut masked = c[i] - m[i];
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
        let c_unit = Kahe::enc(&mut rng, &pp, &unit_key, &m);
        let unmasked: Vec<KahePoly> = (0..pp.mu_kahe)
            .map(|i| c_unit[i] - m[i] - KahePoly::from(&pp.a_ntt()[i]))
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
        let first = Kahe::enc(&mut rng, &pp, &k, &m);
        let second = Kahe::enc(&mut rng, &pp, &k, &m);
        assert!(first != second);
    }
}
