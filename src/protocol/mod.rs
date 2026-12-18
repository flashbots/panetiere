pub mod client;
mod key_share;
mod message;
pub mod recipient;
pub mod server;

pub use crate::common_reference_string::{Seed, SEED_BYTES};
pub use crate::iblt::IbltError;
pub use crate::mse::{Encoding, MseError};
pub use crate::ng::NgError;
pub use message::{DecodeError, EncodeError};

use crate::common_reference_string::child_seed;
use crate::cs::{
    AggregatedOpening, Commitment, Cs, FreshOpening, HidingMerkleCommitment, KAPPA_CS, MU_CS,
};
use crate::kahe::{Ciphertext, Kahe, KaheParams, SIGMA};
use crate::mse::{Mse, MultisetEncoding};
use crate::pke;
use crate::rings::{PLAINTEXT_MODULUS, RHO_MAX};
use crate::sss::ShamirParams;

/// The paper's statistical security target for nonce collisions.
pub(crate) const SECURITY_BITS: usize = 128;

/// `log₂ Q`, the attacker's budget of random oracle queries.
const ORACLE_QUERY_BITS: u32 = 64;

/// The nonce `s`, `ℓ = 208` bits.
pub(crate) const NONCE_BYTES: usize = 26;

// `ρ(Q + ρ) / 2^ℓ ≤ 2^-SECURITY_BITS` for `ρ = RHO_MAX`.
const _: () = {
    let rho = RHO_MAX as u128;
    assert!(
        rho * ((1u128 << ORACLE_QUERY_BITS) + rho) <= 1u128 << (8 * NONCE_BYTES - SECURITY_BITS)
    );
};

/// The message's length, a little-endian `u32` at the start of the frame.
pub(crate) const LENGTH_BYTES: usize = 4;

/// Bytes of an element for frames of `frame_bytes`: the nonce and the frame.
pub(crate) fn element_bytes(frame_bytes: usize) -> usize {
    assert!(
        frame_bytes >= LENGTH_BYTES,
        "a frame must hold the message's length"
    );
    assert!(
        u32::try_from(frame_bytes - LENGTH_BYTES).is_ok(),
        "a message's length must fit its 4-byte prefix"
    );
    NONCE_BYTES + frame_bytes
}

/// A client's index in a round, below [`ProtocolParams::max_clients`]: the
/// slot its post takes.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Ord, PartialOrd)]
pub struct ClientId(pub(crate) u32);

impl ClientId {
    pub fn new(id: u32) -> Self {
        Self(id)
    }

    pub fn get(self) -> u32 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Ord, PartialOrd)]
pub struct ServerId(pub(crate) u32);

impl ServerId {
    pub fn new(id: u32) -> Self {
        Self(id)
    }

    pub fn get(self) -> u32 {
        self.0
    }
}

/// Client's unique per-round session id to prevent replays
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct SessionId(pub(crate) [u8; 32]);

impl SessionId {
    pub fn new(id: [u8; 32]) -> Self {
        Self(id)
    }
}

/// Why a client's post makes a round fail, at a server or at the recipient.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PostFault {
    /// The sealed opening doesn't decrypt under the key of the server it is
    /// sealed for, the session, the client's slot and that server.
    UndecryptableOpening,
    /// The sealed opening decrypts, but not to an opening.
    MalformedOpening,
    /// The commitment doesn't parse.
    MalformedCommitment,
    /// The opening is not a fresh opening of the client's commitment at the
    /// position of the server it is for.
    InvalidOpening,
    /// The ciphertext doesn't parse: it is not the packed coefficients the
    /// encoding uses, each below `q`, with the bits that fill the last byte
    /// all zero. Only the recipient reads ciphertexts.
    MalformedCiphertext,
}

/// AEAD associated data for one sealed opening.
pub(crate) fn opening_aad(sid: &SessionId, client: ClientId, server: ServerId) -> Vec<u8> {
    const DOMAIN: &[u8] = b"panetiere/opening/v1";
    let mut aad = Vec::with_capacity(DOMAIN.len() + 32 + 8);
    aad.extend_from_slice(DOMAIN);
    aad.extend_from_slice(&sid.0);
    aad.extend_from_slice(&client.0.to_le_bytes());
    aad.extend_from_slice(&server.0.to_le_bytes());
    aad
}

/// The Shamir threshold `⌊γ/2⌋ + 1` for `γ = n_servers`, under which both
/// anonymity and guaranteed output delivery hold as long as the honest servers
/// are a majority.
///
/// A threshold `t` gives anonymity against up to `t − 1` corrupt servers and
/// guaranteed output delivery against up to `min(t − 1, γ − t)`. For
/// `t = ⌊γ/2⌋ + 1` these are `⌊γ/2⌋` and `⌈γ/2⌉ − 1`, i.e. every corrupt
/// minority. This is the threshold `t_s` of the paper. A larger `t` trades output
/// delivery for anonymity; see [`ProtocolParams::with_threshold`].
pub fn honest_majority_threshold(n_servers: usize) -> usize {
    n_servers / 2 + 1
}

/// The seed of one configuration: the child of `seed` labeled
/// `"config" ‖ e ‖ γ ‖ C ‖ L`, where `e` is the encoding's code
/// ([`Encoding::code`]), `γ = n_servers`, `C = capacity` and
/// `L = frame_bytes`, each as 4 little-endian bytes.
pub(crate) fn config_seed(
    seed: &Seed,
    n_servers: usize,
    encoding: Encoding,
    capacity: usize,
    frame_bytes: usize,
) -> Seed {
    let le32 = |value: usize| {
        u32::try_from(value)
            .expect("the configuration's numbers should fit in 32 bits")
            .to_le_bytes()
    };
    let mut label = b"config".to_vec();
    label.extend_from_slice(&encoding.code().to_le_bytes());
    for value in [n_servers, capacity, frame_bytes] {
        label.extend_from_slice(&le32(value));
    }
    child_seed(seed, &label)
}

/// Bundle of public parameters carried through one protocol session.
pub struct ProtocolParams {
    pub(crate) kahe: KaheParams,
    pub(crate) cs: <HidingMerkleCommitment as Cs>::Params,
    pub(crate) shamir: ShamirParams,
    /// Aggregate capacity derived at setup from commitment and KAHE bounds.
    pub(crate) max_clients: usize,
    pub(crate) mse: Mse,
}

impl ProtocolParams {
    /// Parameters for `n_servers` servers and rounds of up to `capacity`
    /// messages of up to `max_message_bytes` bytes each, under `encoding`,
    /// with the honest-majority threshold ([`honest_majority_threshold`]).
    /// Each message travels in a frame with its 4-byte length, so frames, the
    /// paper's `L`, have `L = max_message_bytes + 4` bytes. The capacity is the
    /// most senders in one round; with cover traffic that is fewer than the
    /// number of clients.
    ///
    /// The common reference string (CRS), made of KAHE's vector `a`, the
    /// commitment's parameters and the encoding's key, is derived from `seed`
    /// and these arguments, as [`crate::common_reference_string`] describes.
    /// Every party that knows them gets the same parameters, and different
    /// arguments give independent CRSs. The seed must be unpredictable and
    /// chosen by no party, and the arguments must be fixed before it is drawn.
    ///
    /// KAHE's vector `a` is expanded at first use, or by [`Self::expand`].
    ///
    /// # Panics
    ///
    /// If the number of servers is below 2 or not below the Shamir modulus
    /// `p = 150,413`; if the capacity is not between 1 and `RHO_MAX`, or above
    /// the most clients a round can decode; if `max_message_bytes` does not fit
    /// the frame's 4-byte length; or if the encoding takes more than `MU_MAX`
    /// polynomials, i.e. the messages are too long for the capacity.
    pub fn from_seed(
        seed: &Seed,
        n_servers: usize,
        encoding: Encoding,
        capacity: usize,
        max_message_bytes: usize,
    ) -> Self {
        assert!(n_servers >= 2, "there must be at least 2 servers");
        let frame_bytes = max_message_bytes.saturating_add(LENGTH_BYTES);
        let shamir = ShamirParams::new(honest_majority_threshold(n_servers), n_servers);
        let element_bytes = element_bytes(frame_bytes);
        let config = config_seed(seed, n_servers, encoding, capacity, frame_bytes);
        let mse = Mse::setup(
            &child_seed(&config, b"mse"),
            encoding,
            capacity,
            element_bytes,
        );
        let kahe = Kahe::setup(
            &child_seed(&config, b"kahe"),
            mse.n_scalars(),
            PLAINTEXT_MODULUS,
        );
        let cs = HidingMerkleCommitment::setup(
            &child_seed(&config, b"hiding_vector_commitment"),
            n_servers,
            MU_CS,
            KAPPA_CS,
        );
        let max_clients = aggregate_capacity(&kahe, &cs);
        assert!(
            capacity <= max_clients,
            "the capacity must not exceed the most clients a round can decode"
        );
        Self {
            max_clients,
            kahe,
            cs,
            shamir,
            mse,
        }
    }

    /// Largest message [`Client::finalize`](client::Client::finalize) accepts.
    pub fn max_message_bytes(&self) -> usize {
        self.mse.element_bytes() - NONCE_BYTES - LENGTH_BYTES
    }
}

impl ProtocolParams {
    /// Replace the Shamir threshold, keeping everything else. The setup uses
    /// [`honest_majority_threshold`]; this sets any other `1 ≤ t ≤ n_servers`.
    pub fn with_threshold(mut self, t: usize) -> Self {
        self.shamir = ShamirParams::new(t, self.shamir.n);
        self
    }

    /// Expands the parts of the CRS that are otherwise expanded at first use,
    /// so that a client or the recipient doesn't pay for it in a round. This
    /// is KAHE's vector `a`, which takes `μ` polynomials of 16 KiB each. A
    /// server never uses it and doesn't need to call this. Calling it before
    /// using the parameters from several threads also avoids expanding `a`
    /// more than once.
    pub fn expand(&self) {
        self.kahe.expand_a();
    }

    pub fn n_servers(&self) -> usize {
        self.shamir.n
    }

    /// The Shamir threshold `t`.
    pub fn threshold(&self) -> usize {
        self.shamir.t
    }

    /// Largest client set a round can decode, derived at setup from the
    /// commitment and KAHE noise bounds.
    pub fn max_clients(&self) -> usize {
        self.max_clients
    }

    /// `KahePoly` count of one KAHE plaintext message.
    pub fn message_polys(&self) -> usize {
        self.kahe.mu_kahe()
    }

    /// The KAHE plaintext modulus `t`.
    pub fn plaintext_modulus(&self) -> u64 {
        self.kahe.t_modulus
    }

    /// The KAHE ciphertext modulus `q`.
    pub fn ciphertext_modulus(&self) -> u64 {
        crate::rings::KAHE_MODULUS as u64
    }

    /// Length in bytes of a client's ciphertext on the wire.
    pub fn ciphertext_len(&self) -> usize {
        Ciphertext::wire_len(&self.kahe)
    }

    /// Length in bytes of a client's commitment on the wire.
    pub fn commitment_len(&self) -> usize {
        Commitment::wire_len()
    }

    /// Length in bytes of one of a client's sealed openings: its opening for
    /// one server, encrypted to that server.
    pub fn sealed_opening_len(&self) -> usize {
        FreshOpening::wire_len(&self.cs) + pke::SEAL_OVERHEAD
    }

    /// Length in bytes of a server's entry in a round of `complete_posts`
    /// complete posts: its aggregated opening, packed for a sum over all of
    /// them.
    pub fn entry_len(&self, complete_posts: usize) -> usize {
        AggregatedOpening::wire_len(&self.cs, complete_posts)
    }

    /// The parameter `σ` of the discrete Gaussian distribution of the
    /// coefficients of KAHE keys and errors, with probabilities proportional
    /// to `exp(−x²/(2σ²))`.
    pub fn sigma(&self) -> f64 {
        SIGMA
    }
}

fn aggregate_capacity(kahe: &KaheParams, cs: &crate::cs::CsParams) -> usize {
    // The reference parameters are generated for at most `RHO_MAX` clients, and
    // the conversion of the summed keys back into KAHE's ring (`key_share`)
    // relies on it.
    let commitment_cap = ((cs.r_bound / cs.beta_cs).min(cs.beta_agg_hvc / crate::rings::ETA)
        as usize)
        .min(RHO_MAX as usize);
    let t = kahe.t_modulus as f64;
    // Eight-sigma aggregate noise plus the worst-case centered message sum.
    (1..=commitment_cap)
        .take_while(|&rho| {
            let rho = rho as f64;
            t * (8.0 * SIGMA * rho.sqrt() + rho / 2.0) < crate::rings::KAHE_MODULUS as f64 / 2.0
        })
        .last()
        .unwrap_or(0)
}

/// Parameters whose encoding fits one polynomial: NG for 8 messages of one
/// byte. For the tests of what lies below the encoding, which encrypt
/// arbitrary plaintexts as wide as its ciphertexts carry.
#[cfg(test)]
pub(crate) fn setup_one_poly<R: rand::CryptoRng + rand::Rng>(
    rng: &mut R,
    n_servers: usize,
) -> ProtocolParams {
    let pp = ProtocolParams::from_seed(&rng.gen(), n_servers, Encoding::NewtonGirard, 8, 1);
    assert_eq!(pp.message_polys(), 1);
    pp
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mse::EPS_MSE;
    use crate::ng::Ng;
    use crate::reference_params::{int, reference};
    use crate::rings::MU_MAX;
    use crate::N;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha20Rng;

    #[test]
    fn every_setup_uses_the_honest_majority_threshold() {
        let mut rng = ChaCha20Rng::from_seed([93; 32]);
        for (gamma, t) in [
            (1, 1),
            (2, 2),
            (3, 2),
            (4, 3),
            (7, 4),
            (8, 5),
            (16, 9),
            (64, 33),
        ] {
            assert_eq!(honest_majority_threshold(gamma), t);
        }
        for gamma in [7, 8] {
            let t = honest_majority_threshold(gamma);
            let pp = setup_one_poly(&mut rng, gamma);
            assert_eq!(pp.shamir.t, t);
            let pp = pp.with_threshold(gamma - 1);
            assert_eq!((pp.shamir.t, pp.shamir.n), (gamma - 1, gamma));
        }
    }

    /// With one server, the Shamir sharing hands it the key.
    #[test]
    #[should_panic(expected = "at least 2 servers")]
    fn setup_rejects_a_single_server() {
        setup_one_poly(&mut ChaCha20Rng::from_seed([94; 32]), 1);
    }

    #[test]
    fn aggregate_capacity_tracks_parameter_bounds() {
        let mut rng = ChaCha20Rng::from_seed([91; 32]);
        let pp = setup_one_poly(&mut rng, 4);
        assert_eq!(pp.max_clients, 300);

        let kahe = Kahe::setup(&rng.gen(), N, PLAINTEXT_MODULUS * 2);
        let max_clients = aggregate_capacity(&kahe, &pp.cs);
        assert!(max_clients > 0 && max_clients < 300);
        let budget = |rho: usize| {
            kahe.t_modulus as f64 * (8.0 * SIGMA * (rho as f64).sqrt() + rho as f64 / 2.0)
        };
        let half_q = crate::rings::KAHE_MODULUS as f64 / 2.0;
        assert!(budget(max_clients) < half_q);
        assert!(budget(max_clients + 1) >= half_q);
    }

    /// A ciphertext carries only the coefficients the encoding uses, 46 bits
    /// each: its last ring element is cut short on the wire.
    #[test]
    fn ciphertexts_carry_only_the_coefficients_the_encoding_uses() {
        for encoding in [Encoding::NewtonGirard, Encoding::Iblt] {
            let pp = ProtocolParams::from_seed(&[0; 32], 4, encoding, 100, 4096);
            let n_scalars = pp.mse.n_scalars();
            assert!(!n_scalars.is_multiple_of(N), "{encoding:?}");
            assert_eq!(
                pp.ciphertext_len(),
                (n_scalars * 46).div_ceil(8),
                "{encoding:?}"
            );
        }
    }

    /// NG for the reference setting fits the width `q` is chosen for: frames
    /// of the reference length at the largest capacity.
    #[test]
    fn reference_frame_fits_the_reference_width() {
        let frame = int(&reference(), "/setting/msg_bytes") as usize;
        let ng = Ng::new(RHO_MAX as usize, element_bytes(frame));
        let polys = ng.n_scalars().div_ceil(N);
        assert!(polys <= MU_MAX, "{polys}");
    }

    #[test]
    fn security_targets_match_reference() {
        let r = reference();
        assert_eq!(int(&r, "/setting/eps_mse"), u64::from(EPS_MSE));
        assert_eq!(int(&r, "/setting/secpar"), SECURITY_BITS as u64);
        assert_eq!(int(&r, "/kahe/mse/nonce_bits"), 8 * NONCE_BYTES as u64);
    }

    #[test]
    #[should_panic(expected = "must hold the message's length")]
    fn frame_must_hold_the_length() {
        element_bytes(LENGTH_BYTES - 1);
    }

    #[test]
    #[should_panic(expected = "must fit its 4-byte prefix")]
    fn message_length_must_fit_the_prefix() {
        element_bytes(LENGTH_BYTES + u32::MAX as usize + 1);
    }

    // with noise to spare, the commitment bounds alone cap the set
    #[test]
    fn commitment_bounds_cap_the_set_when_noise_does_not() {
        // the capacity doesn't depend on the tree or on the ciphertext width
        const DUMMY_SERVERS: usize = 4;
        const DUMMY_COEFFICIENTS: usize = N;
        // one-bit messages: the noise budget is then far above any set size
        const SMALLEST_T_MODULUS: u64 = 2;
        let mut rng = ChaCha20Rng::from_seed([97; 32]);
        let pp = setup_one_poly(&mut rng, DUMMY_SERVERS);
        let kahe = Kahe::setup(&rng.gen(), DUMMY_COEFFICIENTS, SMALLEST_T_MODULUS);
        assert_eq!(pp.cs.r_bound / pp.cs.beta_cs, RHO_MAX);
        assert_eq!(pp.cs.beta_agg_hvc / crate::rings::ETA, RHO_MAX);
        assert_eq!(aggregate_capacity(&kahe, &pp.cs), RHO_MAX as usize);
    }

    /// The digest of each part of the CRS that `from_seed` derives for the
    /// seed 0, 1, …, 31, 4 servers, capacity 8 and frames of 64 bytes. KAHE's
    /// `a`, the leaf commitment's `a` and `B` and the IBLT's key are read from
    /// the parameters. The hashes keep their polynomials private, so `g` and
    /// `h` are recomputed from the specification;
    /// `from_seed_derives_each_part_as_specified` checks that the parameters
    /// hold them.
    fn common_reference_string_digests(encoding: Encoding) -> (usize, Vec<(&'static str, String)>) {
        use crate::common_reference_string::known_answers::{digest, digest_bytes};
        use crate::common_reference_string::Expander;
        use crate::rings::{lift_i64, HvcPoly, CS_MODULUS, HVC_WIDTH, KAHE_MODULUS};
        use crate::{CsPoly, KahePoly};
        let seed: Seed = core::array::from_fn(|i| i as u8);
        // messages of 60 bytes: frames of 64, the `L` of the known answers
        let pp = ProtocolParams::from_seed(&seed, 4, encoding, 8, 64 - LENGTH_BYTES);
        let kahe_a = pp.kahe.a_ntt().iter().map(|a| {
            let a = KahePoly::from(a);
            a.coeffs()
                .iter()
                .map(|&coefficient| lift_i64(coefficient, KAHE_MODULUS) as u64)
                .collect()
        });
        let cs = |a: &crate::CsNTTPoly| {
            let a = CsPoly::from(a);
            a.coeffs()
                .iter()
                .map(|&coefficient| coefficient.rem_euclid(CS_MODULUS) as u64)
                .collect()
        };
        let chipmunk_vector_commitment = child_seed(
            &child_seed(
                &config_seed(&seed, 4, encoding, 8, 64),
                b"hiding_vector_commitment",
            ),
            b"chipmunk_vector_commitment",
        );
        let hvc = |label: &[u8], count: usize| -> Vec<Vec<u64>> {
            (0..count)
                .map(|i| {
                    let polynomial =
                        HvcPoly::uniform(&mut Expander::new(&chipmunk_vector_commitment, label, i));
                    polynomial
                        .coeffs()
                        .iter()
                        .map(|&coefficient| coefficient as u64)
                        .collect()
                })
                .collect()
        };
        let mut digests = vec![
            ("KAHE_A", digest(kahe_a)),
            ("LEAF_A", digest(pp.cs.a_ntt.iter().map(cs))),
            (
                "LEAF_B",
                digest(pp.cs.b_matrix_ntt.iter().flatten().map(cs)),
            ),
            (
                "CHIPMUNK_VECTOR_COMMITMENT_G",
                digest(hvc(b"g", pp.cs.xi() * HVC_WIDTH)),
            ),
            (
                "CHIPMUNK_VECTOR_COMMITMENT_H",
                digest(hvc(b"h", 2 * HVC_WIDTH)),
            ),
        ];
        if let Mse::Iblt(iblt) = &pp.mse {
            digests.push(("KEY", digest_bytes(iblt.prf_key())));
        }
        (pp.message_polys(), digests)
    }

    /// Every part of the CRS, for both encodings, against an independent
    /// implementation of the specification,
    /// `scripts/common_reference_string_known_answers.py`.
    #[test]
    fn from_seed_matches_known_answers() {
        use crate::common_reference_string::known_answers::*;
        let iblt = [
            ("KAHE_A", KNOWN_IBLT_KAHE_A),
            ("LEAF_A", KNOWN_IBLT_LEAF_A),
            ("LEAF_B", KNOWN_IBLT_LEAF_B),
            (
                "CHIPMUNK_VECTOR_COMMITMENT_G",
                KNOWN_IBLT_CHIPMUNK_VECTOR_COMMITMENT_G,
            ),
            (
                "CHIPMUNK_VECTOR_COMMITMENT_H",
                KNOWN_IBLT_CHIPMUNK_VECTOR_COMMITMENT_H,
            ),
            ("KEY", KNOWN_IBLT_KEY),
        ];
        let ng = [
            ("KAHE_A", KNOWN_NG_KAHE_A),
            ("LEAF_A", KNOWN_NG_LEAF_A),
            ("LEAF_B", KNOWN_NG_LEAF_B),
            (
                "CHIPMUNK_VECTOR_COMMITMENT_G",
                KNOWN_NG_CHIPMUNK_VECTOR_COMMITMENT_G,
            ),
            (
                "CHIPMUNK_VECTOR_COMMITMENT_H",
                KNOWN_NG_CHIPMUNK_VECTOR_COMMITMENT_H,
            ),
        ];
        for (encoding, mu, expected) in [
            (Encoding::Iblt, KNOWN_IBLT_MU, &iblt[..]),
            (Encoding::NewtonGirard, KNOWN_NG_MU, &ng[..]),
        ] {
            let (got_mu, got) = common_reference_string_digests(encoding);
            assert_eq!(got_mu, mu, "{encoding:?}");
            let expected: Vec<_> = expected
                .iter()
                .map(|&(part, digest)| (part, digest.to_string()))
                .collect();
            assert_eq!(got, expected, "{encoding:?}");
        }
    }

    #[test]
    fn from_seed_derives_the_common_reference_string_from_the_seed_and_the_configuration() {
        let params = |seed: &Seed, n_servers, encoding, capacity, max_message_bytes| {
            ProtocolParams::from_seed(seed, n_servers, encoding, capacity, max_message_bytes)
        };
        let pp = params(&[5; 32], 4, Encoding::Iblt, 8, 64);
        let again = params(&[5; 32], 4, Encoding::Iblt, 8, 64);
        assert_eq!(pp.kahe.a_ntt(), again.kahe.a_ntt());
        assert_eq!(pp.cs.a_ntt, again.cs.a_ntt);
        assert_eq!(pp.cs.b_matrix_ntt, again.cs.b_matrix_ntt);
        assert!(pp.cs.node_hash == again.cs.node_hash);
        assert_eq!(pp.mse, again.mse);
        // Another seed, or a change of any argument, gives an independent
        // CRS. The commitment's parameters are compared, since all of them
        // are in every configuration.
        for other in [
            params(&[6; 32], 4, Encoding::Iblt, 8, 64),
            params(&[5; 32], 5, Encoding::Iblt, 8, 64),
            params(&[5; 32], 4, Encoding::NewtonGirard, 8, 64),
            params(&[5; 32], 4, Encoding::Iblt, 9, 64),
            params(&[5; 32], 4, Encoding::Iblt, 8, 65),
        ] {
            assert_ne!(pp.cs.a_ntt, other.cs.a_ntt);
            assert_ne!(pp.cs.b_matrix_ntt, other.cs.b_matrix_ntt);
            assert!(pp.cs.node_hash != other.cs.node_hash);
            assert_ne!(pp.kahe.a_ntt()[0], other.kahe.a_ntt()[0]);
        }
    }

    /// Each scheme gets the seed derived under its label from the
    /// configuration's seed and reads each part from its own stream, as
    /// `common_reference_string` specifies.
    #[test]
    fn from_seed_derives_each_part_as_specified() {
        use crate::common_reference_string::Expander;
        use crate::cs::LeafHash;
        use crate::rings::{HvcPoly, HVC_WIDTH};
        use crate::tree::NodeHash;
        use crate::{CsNTTPoly, CsPoly, KaheNTTPoly, KahePoly};
        let seed = [9; 32];
        let pp = ProtocolParams::from_seed(&seed, 4, Encoding::Iblt, 8, 64 - LENGTH_BYTES);
        let config = config_seed(&seed, 4, Encoding::Iblt, 8, 64);

        let kahe = child_seed(&config, b"kahe");
        for (i, a) in pp.kahe.a_ntt().iter().enumerate() {
            let expected = KahePoly::uniform(&mut Expander::new(&kahe, b"a", i));
            assert_eq!(*a, KaheNTTPoly::from(&expected));
        }

        let hiding_vector_commitment = child_seed(&config, b"hiding_vector_commitment");
        let (leaf_commitment, chipmunk_vector_commitment) = (
            child_seed(&hiding_vector_commitment, b"leaf_commitment"),
            child_seed(&hiding_vector_commitment, b"chipmunk_vector_commitment"),
        );
        let cs_poly = |label: &[u8], i: usize| {
            CsNTTPoly::from(&CsPoly::uniform(&mut Expander::new(
                &leaf_commitment,
                label,
                i,
            )))
        };
        let kappa = pp.cs.kappa_cs;
        for (j, a) in pp.cs.a_ntt.iter().enumerate() {
            assert_eq!(*a, cs_poly(b"a", j));
        }
        for (k, row) in pp.cs.b_matrix_ntt.iter().enumerate() {
            for (j, b) in row.iter().enumerate() {
                assert_eq!(*b, cs_poly(b"b", k * kappa + j));
            }
        }
        let h = core::array::from_fn(|i| {
            HvcPoly::uniform(&mut Expander::new(&chipmunk_vector_commitment, b"h", i))
        });
        assert!(pp.cs.node_hash == NodeHash::new(&h));
        let g: Vec<HvcPoly> = (0..pp.cs.xi() * HVC_WIDTH)
            .map(|i| HvcPoly::uniform(&mut Expander::new(&chipmunk_vector_commitment, b"g", i)))
            .collect();
        assert!(pp.cs.leaf_hash == LeafHash::new(&g));

        let mse = Mse::setup(
            &child_seed(&config, b"mse"),
            Encoding::Iblt,
            8,
            element_bytes(64),
        );
        assert_eq!(pp.mse, mse);
    }
}
