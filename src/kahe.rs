//! Key-additive homomorphic encryption
//!
//! Lives on the prime ring `R_{q_kahe}` (`KahePoly`; q ≈ 2^46.0).
//! The modulus is chosen for headroom in the noise budget.
//!
//! Per-poly form:
//!
//! ```text
//! Enc(m, sk):  sample e ← D_{σ_e}^μ;  c = m + a·sk + t·e   mod q_kahe
//! Dec(c, sk):  ((c − a·sk) mod q_kahe) reduced mod t   (centered representatives)
//! ```
//!
//! Parameters:
//! - `a ∈ R_{q_kahe}^μ` — public vector.
//! - `sk ← D_{σ_s}` — a single discrete-Gaussian ring element (σ_s = 6.80).
//! - `e ← D_{σ_e}^μ` — discrete Gaussian fresh error (single `D_σ`, σ_e = 6.80).
//! - `t_modulus` — plaintext modulus. Plaintext lives in `R_t^μ` with centered
//!   representatives in `[−(t−1)/2, (t−1)/2]`. Aggregate decryption returns
//!   `Σm mod t`.

use crate::rings::{center_i64, MU_MAX};
use crate::{
    pointwise_dot_kahe, CsPoly, KaheNTTPoly, KahePoly, CS_MODULUS_OVER_TWO, KAHE_MODULUS_OVER_TWO,
    N,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use rand_distr::{Distribution, Normal};
use rayon::prelude::*;

/// KAHE scheme contract.
pub trait KaheScheme {
    type Params;
    type Key: Clone;
    type AggKey: Clone;
    type Message: Clone;
    type Ciphertext: Clone;

    fn gen<R: Rng>(rng: &mut R, pp: &Self::Params) -> Self::Key;
    fn enc<R: Rng>(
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
    pub a_ntt: Vec<KaheNTTPoly>,
    pub mu_kahe: usize,
    pub sigma_s: f64,
    pub sigma_e: f64,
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

fn sample_dg<R: Rng>(rng: &mut R, sigma: f64) -> i64 {
    let normal = Normal::new(0.0, sigma).expect("σ > 0");
    let tail = (8.0 * sigma).ceil() as i64;
    loop {
        let x = normal.sample(rng).round() as i64;
        if x.abs() <= tail {
            return x;
        }
    }
}

fn sample_dg_poly<R: Rng>(rng: &mut R, sigma: f64) -> KahePoly {
    let mut coeffs = [0i64; N];
    for c in coeffs.iter_mut() {
        *c = sample_dg(rng, sigma);
    }
    KahePoly::from_coeffs(coeffs)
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
/// `‖input‖_∞ ≤ q_cs/2`, which holds for Shamir-recovered sums of small
/// Gaussian keys (`‖Σ sk‖_∞ ≪ q_cs/2` at any realistic n_clients).
pub fn lift_cs_to_kahe(p: &CsPoly) -> KahePoly {
    let mut q = *p;
    q.center();
    debug_assert!(
        q.coeffs().iter().all(|&c| c.abs() <= CS_MODULUS_OVER_TWO),
        "lift_cs_to_kahe: input not centered after center()"
    );
    let coeffs: [i64; N] = core::array::from_fn(|i| q.coeffs()[i] as i64);
    KahePoly::from_signed_coeffs(&coeffs)
}

/// Reduce a small `KahePoly` (a fresh KAHE secret key — Gaussian σ_s ≈ 6.80,
/// `‖·‖_∞ ≤ ⌈8σ_s⌉ = 55`) into a `CsPoly` by centered-rep re-interpretation.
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
    pub(crate) fn zero_message(&self) -> Vec<KahePoly> {
        vec![KahePoly::default(); self.mu_kahe]
    }
}

impl Kahe {
    pub fn setup_with_dims<R: Rng>(
        rng: &mut R,
        mu_kahe: usize,
        sigma_s: f64,
        sigma_e: f64,
        t_modulus: u64,
    ) -> KaheParams {
        assert!(mu_kahe >= 1, "μ_kahe must be ≥ 1");
        assert!(
            mu_kahe <= MU_MAX,
            "μ_kahe must be ≤ {MU_MAX}, the widest ciphertext q is chosen for"
        );
        assert!(t_modulus >= 2, "t_modulus must be ≥ 2");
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
            sigma_s,
            sigma_e,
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

pub const SIGMA_S_DEFAULT: f64 = 6.80;
pub const SIGMA_E_DEFAULT: f64 = 6.80;

impl KaheScheme for Kahe {
    type Params = KaheParams;
    type Key = KaheKey;
    type AggKey = KaheAggKey;
    type Message = Vec<KahePoly>;
    type Ciphertext = Vec<KahePoly>;

    fn gen<R: Rng>(rng: &mut R, pp: &KaheParams) -> KaheKey {
        KaheKey(sample_dg_poly(rng, pp.sigma_s))
    }

    /// Encrypt up to `μ` plaintext polys under one key `sk`. For position
    /// `i ∈ [0, μ)`: `c_i = m_i + a_i·sk + t·e_i`, with a fresh `e_i ← D_{σ_e}`.
    fn enc<R: Rng>(rng: &mut R, pp: &KaheParams, k: &KaheKey, m: &Vec<KahePoly>) -> Vec<KahePoly> {
        debug_assert!(m.len() <= pp.mu_kahe);
        let t = pp.t_modulus as i64;
        let sk_ntt = KaheNTTPoly::from(k.inner());
        let total = m.len();
        let seeds = crate::fork_seeds(rng, total);
        (0..total)
            .into_par_iter()
            .map(|i| {
                let pad = pad_poly(&pp.a_ntt, &sk_ntt, i);
                let mut item_rng = ChaCha20Rng::from_seed(seeds[i]);
                let e = sample_dg_poly(&mut item_rng, pp.sigma_e);
                let te = scale_poly(&e, t);
                m[i] + pad + te
            })
            .collect()
    }

    /// `((c_i − a_i·sk_agg) mod q_kahe) reduced mod t`, per position.
    fn dec(pp: &KaheParams, c: &Vec<KahePoly>, k: &KaheAggKey) -> Vec<KahePoly> {
        debug_assert!(c.len() <= pp.mu_kahe);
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
        Kahe::setup_with_dims(rng, 1, SIGMA_S_DEFAULT, SIGMA_E_DEFAULT, PLAINTEXT_MODULUS)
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
        let pp = Kahe::setup_with_dims(
            &mut rng,
            20,
            SIGMA_S_DEFAULT,
            SIGMA_E_DEFAULT,
            PLAINTEXT_MODULUS,
        );
        let k = Kahe::gen(&mut rng, &pp);
        let m: Vec<KahePoly> = (0..pp.mu_kahe)
            .map(|_| rand_message_poly(&mut rng, pp.t_modulus))
            .collect();
        let c = Kahe::enc(&mut rng, &pp, &k, &m);
        assert_eq!(c.len(), pp.mu_kahe);
        let agg = Kahe::agg_key(std::slice::from_ref(&k));
        assert_eq!(Kahe::dec(&pp, &c, &agg), m);
    }

    #[test]
    #[should_panic(expected = "μ_kahe must be ≤")]
    fn setup_rejects_mu_above_max() {
        let mut rng = ChaCha20Rng::from_seed([14u8; 32]);
        Kahe::setup_with_dims(
            &mut rng,
            MU_MAX + 1,
            SIGMA_S_DEFAULT,
            SIGMA_E_DEFAULT,
            PLAINTEXT_MODULUS,
        );
    }

    /// A message shorter than `μ` is legal — the trailing positions are unused.
    #[test]
    fn round_trip_partial_width() {
        let mut rng = ChaCha20Rng::from_seed([19u8; 32]);
        let pp = Kahe::setup_with_dims(
            &mut rng,
            20,
            SIGMA_S_DEFAULT,
            SIGMA_E_DEFAULT,
            PLAINTEXT_MODULUS,
        );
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
        let pp = Kahe::setup_with_dims(
            &mut rng,
            12,
            SIGMA_S_DEFAULT,
            SIGMA_E_DEFAULT,
            PLAINTEXT_MODULUS,
        );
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
        // Realistic Shamir-recovered range: |coef| ≤ N_clients · 8σ_s ≈ 3600.
        let mut rng = ChaCha20Rng::from_seed([41u8; 32]);
        for _ in 0..50 {
            let mut coeffs = [0i32; N];
            for c in coeffs.iter_mut() {
                *c = rng.gen_range(-3600i32..=3600);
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

    // a rounded gaussian of width σ has variance σ² + 1/12
    fn assert_gaussian(samples: &[i64], sigma: f64, tolerance: f64) {
        let (mean, variance) = mean_and_variance(samples);
        let expected = sigma * sigma + 1.0 / 12.0;
        assert!(mean.abs() < tolerance * sigma, "mean {mean}");
        assert!(
            (variance / expected - 1.0).abs() < tolerance,
            "variance {variance}, expected {expected}"
        );
        let tail = (8.0 * sigma).ceil() as i64;
        let largest = samples.iter().map(|x| x.abs()).max().unwrap_or(0);
        assert!(largest <= tail, "sample {largest} past the tail cut {tail}");
        assert!(
            largest as f64 > 3.0 * sigma,
            "no sample beyond three widths"
        );
    }

    // the sampler is a rounded gaussian of the requested width, cut at eight
    // widths; the seed is fixed, so this cannot flake
    #[test]
    fn gaussian_sampler_has_the_requested_width() {
        // any width other than the default, so the sampler must use its argument
        const ANOTHER_WIDTH: f64 = 3.2;
        let mut rng = ChaCha20Rng::from_seed([43u8; 32]);
        for sigma in [SIGMA_S_DEFAULT, ANOTHER_WIDTH] {
            let samples: Vec<i64> = (0..200_000).map(|_| sample_dg(&mut rng, sigma)).collect();
            assert_gaussian(&samples, sigma, 0.02);
        }
    }

    // a fresh key is a gaussian poly of width σ_s, new on every call
    #[test]
    fn fresh_key_is_a_gaussian_poly() {
        let mut rng = ChaCha20Rng::from_seed([44u8; 32]);
        let pp = Kahe::setup_with_dims(
            &mut rng,
            1,
            SIGMA_S_DEFAULT,
            SIGMA_E_DEFAULT,
            PLAINTEXT_MODULUS,
        );
        let keys: Vec<KaheKey> = (0..32).map(|_| Kahe::gen(&mut rng, &pp)).collect();
        let mut coeffs = Vec::new();
        for k in &keys {
            let mut p = *k.inner();
            p.center();
            coeffs.extend_from_slice(p.coeffs());
        }
        assert_gaussian(&coeffs, pp.sigma_s, 0.1);
        assert!(keys[0].inner() != keys[1].inner());
    }

    // `c − m − pad` is `t·e` for a gaussian `e` of width σ_e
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
        assert_gaussian(&noise, pp.sigma_e, 0.1);
    }

    // the paper's ciphertext is `m + a·sk + t·e`: the pad puts it far from
    // the message, and removing the pad leaves gaussian noise scaled by t
    #[test]
    fn ciphertext_is_message_plus_pad_plus_scaled_noise() {
        let mut rng = ChaCha20Rng::from_seed([45u8; 32]);
        let pp = Kahe::setup_with_dims(
            &mut rng,
            16,
            SIGMA_S_DEFAULT,
            SIGMA_E_DEFAULT,
            PLAINTEXT_MODULUS,
        );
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
            .map(|i| c_unit[i] - m[i] - KahePoly::from(&pp.a_ntt[i]))
            .collect();
        assert_scaled_noise(&pp, &unmasked);
    }

    // two encryptions of one message under one key differ: the noise is fresh
    #[test]
    fn encryption_noise_is_fresh() {
        let mut rng = ChaCha20Rng::from_seed([47u8; 32]);
        let pp = Kahe::setup_with_dims(
            &mut rng,
            1,
            SIGMA_S_DEFAULT,
            SIGMA_E_DEFAULT,
            PLAINTEXT_MODULUS,
        );
        let k = Kahe::gen(&mut rng, &pp);
        let m = vec![rand_message_poly(&mut rng, pp.t_modulus)];
        let first = Kahe::enc(&mut rng, &pp, &k, &m);
        let second = Kahe::enc(&mut rng, &pp, &k, &m);
        assert!(first != second);
    }
}
