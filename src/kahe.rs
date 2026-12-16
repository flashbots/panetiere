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

use crate::common_reference_string::{Expander, Seed};
use crate::dgauss;
use crate::packing::{
    add_unpacked_poly64, bits_for_signed64, pack_poly64, poly_packed_len64, MAX_BITS64,
};
use crate::rings::{center_i64, KAHE_MODULUS_OVER_TWO, MU_MAX};
use crate::{pointwise_dot_kahe, KaheNTTPoly, KahePoly, KAHE_MODULUS, N};
use rand::{CryptoRng, Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use rayon::prelude::*;
use std::sync::OnceLock;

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
    /// The seed `a` is expanded from.
    seed: Seed,
    a_ntt: OnceLock<Vec<KaheNTTPoly>>,
    pub(crate) mu_kahe: usize,
    pub(crate) t_modulus: u64,
}

impl KaheParams {
    /// The vector `a`, in the NTT domain, expanded from the parameters' seed
    /// (see [`crate::common_reference_string`]) at first use and sampled in
    /// coefficient form.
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
                let a = KahePoly::uniform(&mut Expander::new(&self.seed, b"a", i));
                KaheNTTPoly::from(&a)
            })
            .collect();
        self.a_ntt.get_or_init(|| a)
    }

    /// Expands `a` now rather than at first use.
    pub(crate) fn expand_a(&self) {
        self.a_ntt();
    }

    /// Whether `a` has been expanded.
    #[cfg(test)]
    pub(crate) fn a_is_expanded(&self) -> bool {
        self.a_ntt.get().is_some()
    }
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
/// `q/2`, so the scaling needs no reduction: a `%` on it would take time that
/// depends on the error. The addition that follows reduces on its own.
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

pub(crate) struct Kahe;

impl Kahe {
    /// Parameters for `μ = mu_kahe` polynomials and plaintext modulus
    /// `t_modulus`, with the vector `a` expanded from `seed` at first use
    /// ([`KaheParams::a_ntt`]) or by [`KaheParams::expand_a`].
    pub(crate) fn setup(seed: &Seed, mu_kahe: usize, t_modulus: u64) -> KaheParams {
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
        KaheParams {
            seed: *seed,
            a_ntt: OnceLock::new(),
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
        let a_ntt = pp.a_ntt();
        let sk_ntt = KaheNTTPoly::from(k.inner());
        let total = pp.mu_kahe;
        let seeds = crate::fork_seeds(rng, total);
        let c = (0..total)
            .into_par_iter()
            .map(|i| {
                let pad = pad_poly(a_ntt, &sk_ntt, i);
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
        let pp = Kahe::setup(&rng.gen(), 20, PLAINTEXT_MODULUS);
        let k = Kahe::gen(&mut rng, &pp);
        let m: Vec<KahePoly> = (0..pp.mu_kahe)
            .map(|_| rand_message_poly(&mut rng, pp.t_modulus))
            .collect();
        let c = encrypt(&mut rng, &pp, &k, &m);
        assert_eq!(c.polys().len(), pp.mu_kahe);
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
    /// expansion inside the cell's initialization, they would deadlock: rarely
    /// with a few threads, almost always with 32. So the reads run on a pool
    /// of their own with 32 threads, whatever the machine's cores, and the
    /// test fails if they haven't finished after a minute. Two polynomials
    /// are enough for the expansion to run in parallel, and so to deadlock,
    /// and they keep the test fast without optimizations, where many threads
    /// arrive before the first expansion finishes and each expands `a`.
    #[test]
    fn first_use_from_parallel_tasks_gets_a() {
        use std::sync::mpsc::{channel, RecvTimeoutError};
        use std::time::Duration;
        const THREADS: usize = 32;
        const TIMEOUT: Duration = Duration::from_secs(60);
        const ROUNDS: u8 = 50;
        const MU: usize = 2;
        const TASKS: usize = 64;
        let (sender, receiver) = channel();
        std::thread::spawn(move || {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(THREADS)
                .build()
                .expect("the test's thread pool should build");
            let totals: Vec<usize> = pool.install(|| {
                (0..ROUNDS)
                    .map(|round| {
                        let pp = Kahe::setup(&[round; 32], MU, PLAINTEXT_MODULUS);
                        (0..TASKS).into_par_iter().map(|_| pp.a_ntt().len()).sum()
                    })
                    .collect()
            });
            // The test may have given up already.
            let _ = sender.send(totals);
        });
        match receiver.recv_timeout(TIMEOUT) {
            Ok(totals) => assert_eq!(totals, vec![TASKS * MU; ROUNDS as usize]),
            Err(RecvTimeoutError::Timeout) => {
                panic!("reading `a` from parallel tasks deadlocked")
            }
            Err(RecvTimeoutError::Disconnected) => {
                panic!("reading `a` from parallel tasks panicked")
            }
        }
    }

    #[test]
    #[should_panic(expected = "μ_kahe must be ≤")]
    fn setup_rejects_mu_above_max() {
        let mut rng = ChaCha20Rng::from_seed([14u8; 32]);
        Kahe::setup(&rng.gen(), MU_MAX + 1, PLAINTEXT_MODULUS);
    }

    #[test]
    #[should_panic(expected = "t_modulus · MAX_ABS must stay below q/2")]
    fn setup_rejects_t_that_overflows_the_scaling() {
        let mut rng = ChaCha20Rng::from_seed([15u8; 32]);
        let t = (KAHE_MODULUS_OVER_TWO / dgauss::MAX_ABS) as u64 + 1;
        Kahe::setup(&rng.gen(), 1, t);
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
            .map(|i| c_unit.polys()[i] - m[i] - KahePoly::from(&pp.a_ntt()[i]))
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
        let pp = Kahe::setup(&rng.gen(), 5, PLAINTEXT_MODULUS);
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
        let pp = Kahe::setup(&rng.gen(), 3, PLAINTEXT_MODULUS);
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
        let pp = Kahe::setup(&rng.gen(), 2, PLAINTEXT_MODULUS);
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
        let pp = Kahe::setup(&rng.gen(), 1, PLAINTEXT_MODULUS);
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
