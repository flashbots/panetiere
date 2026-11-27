//! Application payload layer over the multiset encodings.

use crate::KahePoly;
use rand::{CryptoRng, Rng};
use rayon::prelude::*;
use sha3::digest::{ExtendableOutput as _, Update as _, XofReader as _};
use sha3::Shake256;

pub use crate::iblt::IbltError;
use crate::iblt::{self, IbltEncoding, IbltParams};
use crate::iblt_shape::iblt_shape;
use crate::kahe::{SIGMA_E_DEFAULT, SIGMA_S_DEFAULT};
pub use crate::ng::NgError;
use crate::ng::{NgEncoding, NgParams, NG_OMEGA};
use crate::protocol::{ProtocolParams, SessionId};
use crate::rings::{PLAINTEXT_MODULUS, RHO_MAX};

// Two of `RHO_MAX` sketch keys collide with probability at most
// `RHO_MAX²/t^ω`, which must not exceed the multiset encoding's error bound.
const _: () = assert!(
    ((RHO_MAX as u128 * RHO_MAX as u128) << EPS_MSE)
        <= (PLAINTEXT_MODULUS as u128).pow(NG_OMEGA as u32)
);

/// The paper's `ε_MSE`: a round's encoding fails to decode with probability at
/// most `2^-EPS_MSE`.
const EPS_MSE: u32 = 40;

/// The paper's statistical security target for nonce collisions.
const SECURITY_BITS: usize = 128;

/// `log₂ Q`, the attacker's budget of random oracle queries.
const ORACLE_QUERY_BITS: u32 = 64;

/// Separates the masking oracle from every other use of SHAKE256.
const ORACLE_DOMAIN: &[u8] = b"panetiere/ro-mask/v2";

/// The nonce `s`, `ℓ = 208` bits.
const NONCE_BYTES: usize = 26;

// `ρ(Q + ρ) / 2^ℓ ≤ 2^-SECURITY_BITS` for `ρ = RHO_MAX`.
const _: () = {
    let rho = RHO_MAX as u128;
    assert!(
        rho * ((1u128 << ORACLE_QUERY_BITS) + rho) <= 1u128 << (8 * NONCE_BYTES - SECURITY_BITS)
    );
};

/// The message's length, a little-endian `u32` at the start of the frame.
const LENGTH_BYTES: usize = 4;

#[derive(Debug, PartialEq)]
pub enum ChannelError {
    /// Peeling stalled: the encoding held more elements than `δ` was sized for,
    /// so the round's payloads are unrecoverable.
    PeelStalled,
    /// The peeling table is not an honest sum: over capacity, a cell whose key
    /// does not hash to it, or an element that is no byte string.
    MalformedEncoding(IbltError),
    /// The NG encoding could not be decoded — over capacity, or a malformed
    /// contribution.
    SketchFailed(NgError),
    /// Fewer polys than the parameters describe.
    ShortPlaintext { got: usize, need: usize },
    /// Recovered element count disagrees with what the caller expected.
    CountMismatch { got: usize, expected: usize },
    /// The message is longer than the channel's messages.
    PayloadTooLong { got: usize, max: usize },
    /// A decoded frame is not one `encode_message` produces: its length is
    /// above the maximum, or bytes after the message are not zero.
    MalformedFrame { claimed: u32, max: usize },
}

/// The multiset encoding a channel sits on.
#[derive(Clone, Debug, PartialEq)]
enum Encoding {
    Iblt(IbltParams),
    Ng(NgParams),
}

/// Sizing and keying for one channel, over either multiset encoding. `Iblt`
/// peels; `Ng` is ~3× smaller. Both are all-or-nothing.
///
/// Every element is `s ‖ (frame ⊕ RO(s))`: a fresh nonce `s`, then the frame
/// (the message's length, the message and zeros) masked by a random oracle on
/// that nonce, so no client can make its own element depend on an honest one
/// before the round decodes.
#[derive(Clone, Debug, PartialEq)]
pub struct ChannelParams {
    encoding: Encoding,
    max_payload_bytes: usize,
}

impl ChannelParams {
    /// Peeling channel for up to `capacity` messages of up to `message_bytes`
    /// each, with a freshly sampled PRF key. For whoever sets up the session.
    /// The capacity is the most senders in one round; with cover traffic that
    /// is fewer than the number of clients.
    pub fn for_messages<R: CryptoRng + Rng>(
        rng: &mut R,
        capacity: u32,
        message_bytes: usize,
    ) -> Self {
        let mut prf_key = [0u8; iblt::PRF_KEY_BYTES];
        rng.fill(&mut prf_key);
        Self::for_messages_with_key(capacity, message_bytes, prf_key)
    }

    /// [`Self::for_messages`] under a PRF key received from the session's
    /// setup, for the other parties of that session.
    pub fn for_messages_with_key(
        capacity: u32,
        message_bytes: usize,
        prf_key: [u8; iblt::PRF_KEY_BYTES],
    ) -> Self {
        let capacity = capacity.max(1) as usize;
        let (theta, delta) = iblt_shape(capacity, EPS_MSE);
        Self {
            encoding: Encoding::Iblt(IbltParams::with_key(
                theta,
                delta,
                capacity,
                element_bytes(message_bytes),
                prf_key,
            )),
            max_payload_bytes: message_bytes,
        }
    }

    /// The PRF key of a peeling channel, to send to the session's other
    /// parties. `None` for a sketch channel, which has no key.
    pub fn prf_key(&self) -> Option<[u8; iblt::PRF_KEY_BYTES]> {
        self.iblt().map(|p| p.prf_key)
    }

    /// Sketch channel for up to `capacity` messages of up to `message_bytes`
    /// each.
    pub fn prony_for_messages(capacity: u32, message_bytes: usize) -> Self {
        let capacity = capacity.max(1) as usize;
        Self {
            encoding: Encoding::Ng(NgParams::new(capacity, element_bytes(message_bytes))),
            max_payload_bytes: message_bytes,
        }
    }

    /// The peeling parameters underneath.
    pub(crate) fn iblt(&self) -> Option<&IbltParams> {
        match &self.encoding {
            Encoding::Iblt(p) => Some(p),
            Encoding::Ng(_) => None,
        }
    }

    /// The sketch parameters underneath.
    #[cfg(test)]
    pub(crate) fn ng(&self) -> Option<&NgParams> {
        match &self.encoding {
            Encoding::Ng(p) => Some(p),
            Encoding::Iblt(_) => None,
        }
    }

    /// `KahePoly` width of one packed encoding — every client contributes this
    /// many, real or cover.
    pub fn n_polys(&self) -> usize {
        match &self.encoding {
            Encoding::Iblt(p) => IbltEncoding::n_polys(p),
            Encoding::Ng(p) => NgEncoding::n_polys(p),
        }
    }

    /// Largest message [`encode_message`] accepts.
    pub fn max_payload_bytes(&self) -> usize {
        self.max_payload_bytes
    }

    /// Protocol parameters whose KAHE width is exactly one packed encoding.
    pub fn protocol_params<R: Rng>(&self, rng: &mut R, n_servers: usize) -> ProtocolParams {
        ProtocolParams::setup_with_kahe_dims_full(
            rng,
            n_servers,
            self.n_polys(),
            SIGMA_S_DEFAULT,
            SIGMA_E_DEFAULT,
            PLAINTEXT_MODULUS,
        )
    }
}

/// Bytes of an element for messages of up to `message_bytes`: nonce, length
/// and message.
fn element_bytes(message_bytes: usize) -> usize {
    assert!(
        u32::try_from(message_bytes).is_ok(),
        "a message's length must fit its 4-byte prefix"
    );
    NONCE_BYTES + LENGTH_BYTES + message_bytes
}

/// XORs `RO(s)`, the first `frame.len()` bytes of `SHAKE256(domain ‖ sid ‖ s)`,
/// into `frame`. The domain, `sid` and nonce all have fixed lengths, so the
/// input is unambiguous.
fn mask(sid: &SessionId, nonce: &[u8], frame: &mut [u8]) {
    let mut hasher = Shake256::default();
    hasher.update(ORACLE_DOMAIN);
    hasher.update(&sid.0);
    hasher.update(nonce);
    let mut reader = hasher.finalize_xof();
    let mut block = [0u8; 136];
    for chunk in frame.chunks_mut(block.len()) {
        reader.read(&mut block[..chunk.len()]);
        for (b, m) in chunk.iter_mut().zip(&block) {
            *b ^= m;
        }
    }
}

pub fn encode_message<R: CryptoRng + Rng>(
    rng: &mut R,
    p: &ChannelParams,
    sid: &SessionId,
    payload: &[u8],
) -> Result<Vec<KahePoly>, ChannelError> {
    if payload.len() > p.max_payload_bytes {
        return Err(ChannelError::PayloadTooLong {
            got: payload.len(),
            max: p.max_payload_bytes,
        });
    }
    let mut element = vec![0u8; element_bytes(p.max_payload_bytes)];
    let (nonce, frame) = element.split_at_mut(NONCE_BYTES);
    rng.fill(nonce);
    frame[..LENGTH_BYTES].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    frame[LENGTH_BYTES..LENGTH_BYTES + payload.len()].copy_from_slice(payload);
    mask(sid, nonce, frame);
    Ok(encode_element(rng, p, &element))
}

fn encode_element<R: Rng>(rng: &mut R, p: &ChannelParams, element: &[u8]) -> Vec<KahePoly> {
    match &p.encoding {
        Encoding::Iblt(params) => {
            let mut enc = IbltEncoding::new(params.clone());
            enc.insert(rng, element);
            enc.pack()
        }
        Encoding::Ng(params) => NgEncoding::encode(params, rng, element),
    }
}

pub fn cover(p: &ChannelParams) -> Vec<KahePoly> {
    match &p.encoding {
        Encoding::Iblt(params) => IbltEncoding::cover(params),
        Encoding::Ng(params) => NgEncoding::cover(params),
    }
}

/// The round's messages, sorted.
///
/// `expect` optionally checks the total decoded item count, not items per client.
/// Leave it `None` when the active-sender count is unknown (e.g. with cover traffic).
/// The IBLT's residual and NG's column checks test decoding consistency, not per-client
/// input validity or payload authenticity.
pub fn decode_messages(
    p: &ChannelParams,
    sid: &SessionId,
    plaintext: &[KahePoly],
    expect: Option<usize>,
) -> Result<Vec<Vec<u8>>, ChannelError> {
    let need = p.n_polys();
    if plaintext.len() < need {
        return Err(ChannelError::ShortPlaintext {
            got: plaintext.len(),
            need,
        });
    }
    let elements = match &p.encoding {
        Encoding::Iblt(params) => IbltEncoding::unpack(params, &plaintext[..need])
            .decode()
            .map_err(|e| match e {
                IbltError::OverCapacity | IbltError::KeyMismatch | IbltError::NotAnElement => {
                    ChannelError::MalformedEncoding(e)
                }
                IbltError::PeelStalled => ChannelError::PeelStalled,
            })?,
        Encoding::Ng(params) => NgEncoding::unpack(params, &plaintext[..need])
            .decode()
            .map_err(ChannelError::SketchFailed)?,
    };
    if let Some(expected) = expect {
        if elements.len() != expected {
            return Err(ChannelError::CountMismatch {
                got: elements.len(),
                expected,
            });
        }
    }
    let mut messages = elements
        .into_par_iter()
        .map(|mut element| {
            let (nonce, frame) = element.split_at_mut(NONCE_BYTES);
            mask(sid, nonce, frame);
            let (length, rest) = frame.split_at(LENGTH_BYTES);
            let claimed = u32::from_le_bytes(length.try_into().unwrap());
            let len = claimed as usize;
            if len > p.max_payload_bytes || rest[len..].iter().any(|&b| b != 0) {
                return Err(ChannelError::MalformedFrame {
                    claimed,
                    max: p.max_payload_bytes,
                });
            }
            Ok(rest[..len].to_vec())
        })
        .collect::<Result<Vec<_>, _>>()?;
    messages.sort();
    Ok(messages)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    const SID: SessionId = SessionId([0x11; 32]);

    /// Both encodings, same sizing, so every test below runs twice.
    fn variants(rho: u32, bytes: usize) -> Vec<ChannelParams> {
        let mut rng = ChaCha20Rng::from_seed([0x5C; 32]);
        vec![
            ChannelParams::for_messages(&mut rng, rho, bytes),
            ChannelParams::prony_for_messages(rho, bytes),
        ]
    }

    /// A party that receives the setup's key rebuilds the identical channel,
    /// so its bucket positions agree with everyone else's.
    #[test]
    fn receiver_rebuilds_channel_from_key() {
        let mut rng = ChaCha20Rng::from_seed([0x3A; 32]);
        let setup = ChannelParams::for_messages(&mut rng, 8, 64);
        let key = setup.prf_key().expect("peeling channel has a key");
        assert_eq!(ChannelParams::for_messages_with_key(8, 64, key), setup);

        assert_eq!(ChannelParams::prony_for_messages(8, 64).prf_key(), None);
    }

    /// Sum `n` contributions positionally, as the protocol's aggregation does.
    fn sum(polys: &[Vec<KahePoly>]) -> Vec<KahePoly> {
        let mut acc = polys[0].clone();
        for p in &polys[1..] {
            for (a, b) in acc.iter_mut().zip(p) {
                *a += *b;
            }
        }
        acc
    }

    #[test]
    fn round_trip_at_capacity() {
        for p in variants(8, 64) {
            let mut rng = ChaCha20Rng::from_seed([1u8; 32]);
            assert!(p.max_payload_bytes() >= 64);

            let payloads: Vec<Vec<u8>> = (0..8u8)
                .map(|i| {
                    (0..64)
                        .map(|j| i.wrapping_mul(31).wrapping_add(j))
                        .collect()
                })
                .collect();
            let contributions: Vec<Vec<KahePoly>> = payloads
                .iter()
                .map(|m| encode_message(&mut rng, &p, &SID, m).unwrap())
                .collect();

            let mut got = decode_messages(&p, &SID, &sum(&contributions), Some(8)).unwrap();
            let mut want = payloads;
            got.sort();
            want.sort();
            assert_eq!(got, want, "{p:?}");
        }
    }

    #[test]
    fn payload_one_byte_over_capacity_rejected() {
        for p in variants(8, 64) {
            let mut rng = ChaCha20Rng::from_seed([2u8; 32]);
            let max = p.max_payload_bytes();
            assert!(encode_message(&mut rng, &p, &SID, &vec![7u8; max]).is_ok());
            assert_eq!(
                encode_message(&mut rng, &p, &SID, &vec![7u8; max + 1]),
                Err(ChannelError::PayloadTooLong { got: max + 1, max })
            );
        }
    }

    #[test]
    fn cover_only_round_decodes_empty() {
        for p in variants(8, 32) {
            let covers: Vec<Vec<KahePoly>> = (0..8).map(|_| cover(&p)).collect();
            assert_eq!(
                decode_messages(&p, &SID, &sum(&covers), Some(0))
                    .unwrap()
                    .len(),
                0,
                "{p:?}"
            );
        }
    }

    /// The regression this module exists for: an over-subscribed structure must
    /// surface as an error, not as an empty round.
    #[test]
    fn oversubscribed_fails_loudly() {
        for p in variants(4, 16) {
            let mut rng = ChaCha20Rng::from_seed([3u8; 32]);
            // Sized for 4, given 40.
            let contributions: Vec<Vec<KahePoly>> = (0..40u8)
                .map(|i| encode_message(&mut rng, &p, &SID, &[i, i, i, i]).unwrap())
                .collect();
            assert!(
                decode_messages(&p, &SID, &sum(&contributions), None).is_err(),
                "{p:?}"
            );
        }
    }

    #[test]
    fn count_mismatch_reported() {
        for p in variants(8, 16) {
            let mut rng = ChaCha20Rng::from_seed([4u8; 32]);
            let contributions: Vec<Vec<KahePoly>> = (0..3u8)
                .map(|i| encode_message(&mut rng, &p, &SID, &[i; 4]).unwrap())
                .collect();
            let plain = sum(&contributions);
            assert!(decode_messages(&p, &SID, &plain, Some(3)).is_ok(), "{p:?}");
            assert_eq!(
                decode_messages(&p, &SID, &plain, Some(5)),
                Err(ChannelError::CountMismatch {
                    got: 3,
                    expected: 5
                })
            );
        }
    }

    #[test]
    fn short_plaintext_reported() {
        for p in variants(8, 16) {
            let need = p.n_polys();
            assert_eq!(
                decode_messages(&p, &SID, &vec![KahePoly::default(); need - 1], None),
                Err(ChannelError::ShortPlaintext {
                    got: need - 1,
                    need
                })
            );
        }
    }

    #[test]
    fn protocol_params_width_matches_encoding() {
        for p in variants(16, 128) {
            let mut rng = ChaCha20Rng::from_seed([5u8; 32]);
            let pp = p.protocol_params(&mut rng, 4);
            assert_eq!(pp.message_polys(), p.n_polys(), "{p:?}");
        }
    }

    #[test]
    fn every_byte_value_round_trips() {
        for p in variants(8, 256) {
            let mut rng = ChaCha20Rng::from_seed([6u8; 32]);
            let payloads: Vec<Vec<u8>> = (0..4u8)
                .map(|i| (0..=255u8).map(|b| b.rotate_left(u32::from(i))).collect())
                .collect();
            let contributions: Vec<Vec<KahePoly>> = payloads
                .iter()
                .map(|m| encode_message(&mut rng, &p, &SID, m).unwrap())
                .collect();
            let mut want = payloads;
            want.sort();
            assert_eq!(
                decode_messages(&p, &SID, &sum(&contributions), Some(4)).unwrap(),
                want,
                "{p:?}"
            );
        }
    }

    /// The sketch of the reference setting fits the width `q` is chosen for:
    /// a 1 MiB message at the largest capacity.
    #[test]
    fn reference_message_fits_the_reference_width() {
        let p = ChannelParams::prony_for_messages(crate::rings::RHO_MAX, 1 << 20);
        assert!(p.n_polys() <= crate::rings::MU_MAX, "{}", p.n_polys());
        assert!(p.max_payload_bytes() >= 1 << 20);
    }

    #[test]
    fn security_targets_match_reference() {
        use crate::reference_params::{int, reference};
        let r = reference();
        assert_eq!(int(&r, "/setting/eps_mse"), u64::from(EPS_MSE));
        assert_eq!(int(&r, "/setting/secpar"), SECURITY_BITS as u64);
        assert_eq!(int(&r, "/kahe/mse/nonce_bits"), 8 * NONCE_BYTES as u64);
    }

    /// The reference set's element is `⌈(ℓ + |m|)/(ω·b)⌉` elements of `F`, for
    /// the MSE's message length `|m|`; a channel uses 4 bytes of it for the
    /// message's length.
    #[test]
    fn element_length_matches_reference() {
        use crate::reference_params::{int, reference};
        let r = reference();
        let mse_message = int(&r, "/setting/msg_bytes") as usize;
        let p = ChannelParams::prony_for_messages(RHO_MAX, mse_message - LENGTH_BYTES);
        let xi = int(&r, "/kahe/mse/xi") as usize;
        assert_eq!(p.ng().unwrap().element_symbols().div_ceil(NG_OMEGA), xi);
    }

    #[test]
    #[should_panic(expected = "must fit its 4-byte prefix")]
    fn message_length_must_fit_the_prefix() {
        ChannelParams::prony_for_messages(4, u32::MAX as usize + 1);
    }

    fn oracle(sid: &SessionId, nonce: &[u8], n: usize) -> Vec<u8> {
        let mut frame = vec![0u8; n];
        mask(sid, nonce, &mut frame);
        frame
    }

    #[test]
    fn oracle_is_deterministic_and_separates_sessions() {
        let a = oracle(&SID, &[1, 2, 3], 1000);
        assert_eq!(a, oracle(&SID, &[1, 2, 3], 1000));
        assert_ne!(a, oracle(&SID, &[1, 2, 4], 1000));
        assert_ne!(a, oracle(&SessionId([0x22; 32]), &[1, 2, 3], 1000));
        // the first bytes don't depend on how many are read
        assert_eq!(oracle(&SID, &[1, 2, 3], 137)[..], a[..137]);
    }

    /// The decoded elements of the encoding underneath, before unmasking.
    fn raw_elements(p: &ChannelParams, plain: &[KahePoly]) -> Vec<Vec<u8>> {
        match &p.encoding {
            Encoding::Iblt(params) => IbltEncoding::unpack(params, plain).decode().unwrap(),
            Encoding::Ng(params) => NgEncoding::unpack(params, plain).decode().unwrap(),
        }
    }

    /// The encoding of an element whose frame, before masking, is `frame`.
    fn encode_frame(rng: &mut ChaCha20Rng, p: &ChannelParams, frame: &[u8]) -> Vec<KahePoly> {
        let mut element = vec![0u8; NONCE_BYTES];
        rng.fill(&mut element[..]);
        element.extend_from_slice(frame);
        let (nonce, frame) = element.split_at_mut(NONCE_BYTES);
        mask(&SID, nonce, frame);
        encode_element(rng, p, &element)
    }

    #[test]
    fn encoding_carries_only_the_masked_payload() {
        for p in variants(4, 64) {
            let mut rng = ChaCha20Rng::from_seed([7u8; 32]);
            let payload = vec![0x42u8; 64];
            let plain = encode_message(&mut rng, &p, &SID, &payload).unwrap();
            let raw = raw_elements(&p, &plain);
            assert_eq!(raw.len(), 1);
            let masked = &raw[0][NONCE_BYTES + LENGTH_BYTES..];
            let same = masked.iter().filter(|&&b| b == 0x42).count();
            assert!(same < 8, "{same} of 64 bytes unmasked, {p:?}");
            assert_eq!(
                decode_messages(&p, &SID, &plain, Some(1)).unwrap(),
                vec![payload]
            );
        }
    }

    /// Zero padding alone would eat these; the length header keeps them.
    #[test]
    fn trailing_zero_bytes_and_empty_messages_survive() {
        // rho=8 for 4 inserts: the peel stalls on some seeds when delta is
        // sized exactly to rho.
        for p in variants(8, 16) {
            let mut rng = ChaCha20Rng::from_seed([8u8; 32]);
            let payloads: Vec<Vec<u8>> = vec![vec![], vec![0], vec![1, 0, 0], vec![0; 16]];
            let contributions: Vec<Vec<KahePoly>> = payloads
                .iter()
                .map(|m| encode_message(&mut rng, &p, &SID, m).unwrap())
                .collect();
            let mut want = payloads;
            want.sort();
            assert_eq!(
                decode_messages(&p, &SID, &sum(&contributions), Some(4)).unwrap(),
                want,
                "{p:?}"
            );
        }
    }

    #[test]
    fn wrong_session_does_not_unmask() {
        for p in variants(4, 16) {
            let mut rng = ChaCha20Rng::from_seed([9u8; 32]);
            let payload = vec![5u8; 16];
            let plain = encode_message(&mut rng, &p, &SID, &payload).unwrap();
            let other = SessionId([0x22; 32]);
            assert_ne!(
                decode_messages(&p, &other, &plain, Some(1)),
                Ok(vec![payload]),
                "{p:?}"
            );
        }
    }

    /// A malicious client can claim any length; decoding refuses one that
    /// overruns its element instead of reading past it.
    #[test]
    fn overlong_length_header_rejected() {
        for p in variants(4, 8) {
            let mut rng = ChaCha20Rng::from_seed([11u8; 32]);
            let max = p.max_payload_bytes();
            let mut frame = vec![0u8; LENGTH_BYTES + max];
            frame[..LENGTH_BYTES].copy_from_slice(&(max as u32 + 1).to_le_bytes());
            let plain = encode_frame(&mut rng, &p, &frame);
            assert_eq!(
                decode_messages(&p, &SID, &plain, Some(1)),
                Err(ChannelError::MalformedFrame {
                    claimed: max as u32 + 1,
                    max
                })
            );
        }
    }

    #[test]
    fn nonzero_bytes_after_the_message_rejected() {
        for p in variants(4, 8) {
            let mut rng = ChaCha20Rng::from_seed([13u8; 32]);
            let mut frame = vec![0u8; LENGTH_BYTES + 8];
            frame[..LENGTH_BYTES].copy_from_slice(&3u32.to_le_bytes());
            frame[LENGTH_BYTES + 3] = 1;
            let plain = encode_frame(&mut rng, &p, &frame);
            assert_eq!(
                decode_messages(&p, &SID, &plain, Some(1)),
                Err(ChannelError::MalformedFrame { claimed: 3, max: 8 })
            );
        }
    }

    /// The sketch is the reason to pick it: same payload, far fewer polys.
    #[test]
    fn sketch_is_smaller_than_peeling() {
        let v = variants(300, 16 * 1024);
        assert!(v[1].n_polys() * 2 < v[0].n_polys(), "{:?}", v[1].n_polys());
    }
}
