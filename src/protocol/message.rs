//! The message layer: a client's message framed, masked and encoded into its
//! plaintext, and the round's plaintext decoded back into the messages.

use rand::{CryptoRng, Rng};
use rayon::prelude::*;
use sha3::digest::{ExtendableOutput as _, Update as _, XofReader as _};
use sha3::Shake256;

use super::{ProtocolParams, SessionId, LENGTH_BYTES, NONCE_BYTES};
use crate::mse::{MseError, MultisetEncoding};
use crate::{KahePoly, N};

/// Separates the masking oracle from every other use of SHAKE256.
const ORACLE_DOMAIN: &[u8] = b"panetiere/ro-mask/v2";

/// Why a message cannot be encoded.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum EncodeError {
    /// The message is longer than a frame holds
    /// ([`ProtocolParams::max_message_bytes`]).
    #[error("the message is {got} bytes, but a frame holds at most {max}")]
    MessageTooLong {
        /// The message's length in bytes.
        got: usize,
        /// The longest message a frame holds.
        max: usize,
    },
}

/// Why the round's plaintext does not decode to its messages.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum DecodeError {
    /// The sum could not be decoded: it holds more elements than the
    /// capacity, or is not a sum of honest encodings, or, with probability at
    /// most `2^-EPS_MSE`, it is an honest sum within the capacity.
    #[error("the sum of encodings does not decode")]
    Undecodable(#[source] MseError),
    /// The sum holds more elements than there are complete posts.
    #[error("the sum holds {got} elements, but there are only {max} complete posts")]
    TooManyElements {
        /// The number of elements decoded.
        got: usize,
        /// The number of complete posts.
        max: usize,
    },
    /// A decoded frame is not one a client produces: its length is above the
    /// maximum, or bytes after the message are not zero.
    #[error(
        "a decoded frame claims a message of {claimed} bytes, but a frame holds at most {max}, or has nonzero bytes after the message"
    )]
    MalformedFrame {
        /// The length the frame claims for its message.
        claimed: u32,
        /// The longest message a frame holds.
        max: usize,
    },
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

/// Copies `message` to the start of `frame` and zeros the rest, in time that
/// doesn't depend on the message's length: every byte of `frame` is written
/// with a masked read. The only branch is the bounds check, which goes the
/// same way for every non-empty message and costs the same either way. Which
/// bytes of `message` are read still depends on its length.
fn copy_padded(frame: &mut [u8], message: &[u8]) {
    let last = message.len().saturating_sub(1);
    for (i, out) in frame.iter_mut().enumerate() {
        let inside = ((i < message.len()) as u8).wrapping_neg();
        *out = message.get(i.min(last)).copied().unwrap_or(0) & inside;
    }
}

impl ProtocolParams {
    /// The plaintext of `message`'s element `s ‖ (frame ⊕ RO(s))`: a fresh
    /// nonce `s`, then the frame (the message's length, the message and zeros)
    /// masked by a random oracle on that nonce, so no client can make its own
    /// element depend on an honest one before the round decodes. For `None`,
    /// the plaintext of the empty multiset, which a client without a message
    /// sends. The encoding writes its scalars straight into the coefficients of
    /// the plaintext's polynomials, in order, and the last one is padded with
    /// zeros.
    pub(crate) fn encode_message<R: CryptoRng + Rng>(
        &self,
        rng: &mut R,
        sid: &SessionId,
        message: Option<&[u8]>,
    ) -> Result<Vec<KahePoly>, EncodeError> {
        // Cover traffic encodes an empty message, so that it takes as long as
        // a message, and asks the encoding to write the empty multiset.
        let cover = message.is_none();
        let message = message.unwrap_or_default();
        let max = self.max_message_bytes();
        if message.len() > max {
            return Err(EncodeError::MessageTooLong {
                got: message.len(),
                max,
            });
        }
        let n_scalars = self.mse.n_scalars();
        let mut coeffs = vec![[0i64; N]; n_scalars.div_ceil(N)];
        let out = &mut coeffs.as_flattened_mut()[..n_scalars];
        let mut element = vec![0u8; self.mse.element_bytes()];
        let (nonce, frame) = element.split_at_mut(NONCE_BYTES);
        rng.fill(nonce);
        frame[..LENGTH_BYTES].copy_from_slice(&(message.len() as u32).to_le_bytes());
        copy_padded(&mut frame[LENGTH_BYTES..], message);
        mask(sid, nonce, frame);
        self.mse.encode_into(rng, &element, cover, out);
        Ok(coeffs.into_iter().map(KahePoly::from_coeffs).collect())
    }

    /// The round's messages, sorted, so that their order does not reveal who
    /// sent which. `plaintext` is the round's plaintext as decryption returns
    /// it, centered mod `t`.
    ///
    /// The sum may hold at most `max_elements` elements, one per complete
    /// post; fewer if some clients send cover traffic. The IBLT's residual
    /// and NG's column checks test decoding consistency, not per-client input
    /// validity or message authenticity.
    pub(crate) fn decode_messages(
        &self,
        sid: &SessionId,
        plaintext: &[KahePoly],
        max_elements: usize,
    ) -> Result<Vec<Vec<u8>>, DecodeError> {
        assert_eq!(
            plaintext.len(),
            self.message_polys(),
            "the plaintext should have the parameters' width"
        );
        let n_scalars = self.mse.n_scalars();
        let coeffs: Vec<[i64; N]> = plaintext.par_iter().map(|p| *p.coeffs()).collect();
        let elements = self
            .mse
            .decode(&coeffs.as_flattened()[..n_scalars])
            .map_err(DecodeError::Undecodable)?;
        if elements.len() > max_elements {
            return Err(DecodeError::TooManyElements {
                got: elements.len(),
                max: max_elements,
            });
        }
        let max = self.max_message_bytes();
        let mut messages = elements
            .into_par_iter()
            .map(|mut element| {
                let (nonce, frame) = element.split_at_mut(NONCE_BYTES);
                mask(sid, nonce, frame);
                let (length, rest) = frame.split_at(LENGTH_BYTES);
                let claimed = u32::from_le_bytes(
                    length
                        .try_into()
                        .expect("the length field should be 4 bytes"),
                );
                let len = claimed as usize;
                if len > max || rest[len..].iter().any(|&b| b != 0) {
                    return Err(DecodeError::MalformedFrame { claimed, max });
                }
                Ok(rest[..len].to_vec())
            })
            .collect::<Result<Vec<_>, _>>()?;
        messages.sort();
        Ok(messages)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iblt::IbltError;
    use crate::ng::NgError;
    use crate::protocol::Encoding;
    use crate::rings::PLAINTEXT_MODULUS;
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    const SID: SessionId = SessionId([0x11; 32]);

    /// Both encodings, same sizing, so every test below runs twice.
    fn variants(capacity: usize, frame_bytes: usize) -> Vec<ProtocolParams> {
        let mut rng = ChaCha20Rng::from_seed([0x5C; 32]);
        [Encoding::Iblt, Encoding::NewtonGirard]
            .map(|e| ProtocolParams::from_seed(&rng.gen(), 2, e, capacity, frame_bytes))
            .into()
    }

    /// The plaintext that decrypting the aggregate of `polys` gives.
    fn sum(polys: &[Vec<KahePoly>]) -> Vec<KahePoly> {
        let mut acc = polys[0].clone();
        for p in &polys[1..] {
            for (a, b) in acc.iter_mut().zip(p) {
                *a += *b;
            }
        }
        acc.iter()
            .map(|p| crate::kahe::poly_mod_t(p, PLAINTEXT_MODULUS))
            .collect()
    }

    #[test]
    fn round_trip_at_capacity() {
        for p in variants(8, 68) {
            let mut rng = ChaCha20Rng::from_seed([1u8; 32]);
            assert_eq!(p.max_message_bytes(), 64);

            let messages: Vec<Vec<u8>> = (0..8u8)
                .map(|i| {
                    (0..64)
                        .map(|j| i.wrapping_mul(31).wrapping_add(j))
                        .collect()
                })
                .collect();
            let contributions: Vec<Vec<KahePoly>> = messages
                .iter()
                .map(|m| p.encode_message(&mut rng, &SID, Some(m)).unwrap())
                .collect();
            let n_scalars = p.mse.n_scalars();
            assert!(
                !n_scalars.is_multiple_of(N),
                "the plaintext should be padded"
            );
            for c in &contributions {
                let coeffs: Vec<i64> = c.iter().flat_map(|poly| poly.coeffs().to_vec()).collect();
                assert!(coeffs[n_scalars..].iter().all(|&x| x == 0));
            }

            let mut got = p.decode_messages(&SID, &sum(&contributions), 8).unwrap();
            let mut want = messages;
            got.sort();
            want.sort();
            assert_eq!(got, want, "{:?}", p.mse);
        }
    }

    #[test]
    fn message_one_byte_too_long_rejected() {
        for p in variants(8, 64) {
            let mut rng = ChaCha20Rng::from_seed([2u8; 32]);
            let max = p.max_message_bytes();
            assert!(p
                .encode_message(&mut rng, &SID, Some(&vec![7u8; max]))
                .is_ok());
            assert_eq!(
                p.encode_message(&mut rng, &SID, Some(&vec![7u8; max + 1])),
                Err(EncodeError::MessageTooLong { got: max + 1, max })
            );
        }
    }

    #[test]
    fn copy_padded_copies_the_message_and_zeros_the_rest() {
        for message in [&[][..], &[7], &[1, 2, 3], &[9; 5]] {
            let mut frame = [0xEE; 5];
            copy_padded(&mut frame, message);
            assert_eq!(&frame[..message.len()], message);
            assert!(frame[message.len()..].iter().all(|&b| b == 0));
        }
    }

    /// Cover takes the random draws an empty message takes, the nonce and the
    /// encoding's key, so it runs the encoding rather than skipping it.
    #[test]
    fn cover_draws_what_an_empty_message_draws() {
        for p in variants(8, 32) {
            let mut cover = ChaCha20Rng::from_seed([9u8; 32]);
            let mut empty = cover.clone();
            p.encode_message(&mut cover, &SID, None).unwrap();
            p.encode_message(&mut empty, &SID, Some(&[])).unwrap();
            assert_ne!(cover.get_word_pos(), 0);
            assert_eq!(cover.get_word_pos(), empty.get_word_pos(), "{:?}", p.mse);
        }
    }

    #[test]
    fn cover_is_empty_and_a_cover_only_round_decodes_empty() {
        for p in variants(8, 32) {
            let mut rng = ChaCha20Rng::from_seed([5u8; 32]);
            let covers: Vec<Vec<KahePoly>> = (0..8)
                .map(|_| p.encode_message(&mut rng, &SID, None).unwrap())
                .collect();
            assert!(covers.iter().flatten().all(|c| *c == KahePoly::default()));
            assert_eq!(
                p.decode_messages(&SID, &sum(&covers), 0).unwrap().len(),
                0,
                "{:?}",
                p.mse
            );
        }
    }

    /// A sum of more messages than the capacity, which the multiset encoding
    /// makes no promise about. The IBLT decoder rejects it at its capacity
    /// guard or stalls. NG's Λ doesn't split for this seed, but it would with
    /// probability about 1/C!, and the wrong elements would then usually,
    /// but not certainly, fail the element's padding bits or the frame.
    #[test]
    fn oversubscribed_fails_loudly() {
        let encodings = [Encoding::Iblt, Encoding::NewtonGirard];
        for (p, encoding) in variants(4, 16).into_iter().zip(encodings) {
            let mut rng = ChaCha20Rng::from_seed([3u8; 32]);
            // Sized for 4, given 40.
            let contributions: Vec<Vec<KahePoly>> = (0..40u8)
                .map(|i| {
                    p.encode_message(&mut rng, &SID, Some(&[i, i, i, i]))
                        .unwrap()
                })
                .collect();
            let decoded = p.decode_messages(&SID, &sum(&contributions), contributions.len());
            let expected = match encoding {
                Encoding::Iblt => matches!(
                    decoded,
                    Err(DecodeError::Undecodable(MseError::Iblt(
                        IbltError::OverCapacity | IbltError::PeelStalled
                    )))
                ),
                Encoding::NewtonGirard => matches!(
                    decoded,
                    Err(DecodeError::Undecodable(
                        MseError::Ng(NgError::NotSplit) | MseError::NotAnElement
                    ) | DecodeError::MalformedFrame { .. })
                ),
            };
            assert!(expected, "{encoding:?}: {decoded:?}");
        }
    }

    /// Fewer elements than complete posts decode, more don't.
    #[test]
    fn more_elements_than_posts_reported() {
        for p in variants(8, 16) {
            let mut rng = ChaCha20Rng::from_seed([4u8; 32]);
            let contributions: Vec<Vec<KahePoly>> = (0..3u8)
                .map(|i| p.encode_message(&mut rng, &SID, Some(&[i; 4])).unwrap())
                .collect();
            let plain = sum(&contributions);
            for max in [3, 5] {
                assert!(p.decode_messages(&SID, &plain, max).is_ok(), "{:?}", p.mse);
            }
            assert_eq!(
                p.decode_messages(&SID, &plain, 2),
                Err(DecodeError::TooManyElements { got: 3, max: 2 })
            );
        }
    }

    #[test]
    #[should_panic(expected = "the plaintext should have the parameters' width")]
    fn plaintext_of_another_width_panics() {
        let p = &variants(8, 16)[0];
        let _ = p.decode_messages(&SID, &vec![KahePoly::default(); p.message_polys() + 1], 0);
    }

    #[test]
    fn every_byte_value_round_trips() {
        for p in variants(8, 260) {
            let mut rng = ChaCha20Rng::from_seed([6u8; 32]);
            let messages: Vec<Vec<u8>> = (0..4u8)
                .map(|i| (0..=255u8).map(|b| b.rotate_left(u32::from(i))).collect())
                .collect();
            let contributions: Vec<Vec<KahePoly>> = messages
                .iter()
                .map(|m| p.encode_message(&mut rng, &SID, Some(m)).unwrap())
                .collect();
            let mut want = messages;
            want.sort();
            assert_eq!(
                p.decode_messages(&SID, &sum(&contributions), 4).unwrap(),
                want,
                "{:?}",
                p.mse
            );
        }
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
    fn raw_elements(p: &ProtocolParams, plain: &[KahePoly]) -> Vec<Vec<u8>> {
        let n_scalars = p.mse.n_scalars();
        let coeffs: Vec<[i64; N]> = plain.iter().map(|poly| *poly.coeffs()).collect();
        p.mse.decode(&coeffs.as_flattened()[..n_scalars]).unwrap()
    }

    /// The encoding of an element whose frame, before masking, is `frame`.
    fn encode_frame(rng: &mut ChaCha20Rng, p: &ProtocolParams, frame: &[u8]) -> Vec<KahePoly> {
        let mut element = vec![0u8; NONCE_BYTES];
        rng.fill(&mut element[..]);
        element.extend_from_slice(frame);
        let (nonce, frame) = element.split_at_mut(NONCE_BYTES);
        mask(&SID, nonce, frame);
        let n_scalars = p.mse.n_scalars();
        let mut coeffs = vec![[0i64; N]; n_scalars.div_ceil(N)];
        p.mse.encode_into(
            rng,
            &element,
            false,
            &mut coeffs.as_flattened_mut()[..n_scalars],
        );
        coeffs.into_iter().map(KahePoly::from_coeffs).collect()
    }

    #[test]
    fn encoding_carries_only_the_masked_message() {
        for p in variants(4, 68) {
            let mut rng = ChaCha20Rng::from_seed([7u8; 32]);
            let message = vec![0x42u8; 64];
            let plain = p.encode_message(&mut rng, &SID, Some(&message)).unwrap();
            let raw = raw_elements(&p, &plain);
            assert_eq!(raw.len(), 1);
            let masked = &raw[0][NONCE_BYTES + LENGTH_BYTES..];
            let same = masked.iter().filter(|&&b| b == 0x42).count();
            assert!(same < 8, "{same} of 64 bytes unmasked, {:?}", p.mse);
            assert_eq!(p.decode_messages(&SID, &plain, 1).unwrap(), vec![message]);
        }
    }

    /// Zero padding alone would eat these; the length header keeps them.
    #[test]
    fn trailing_zero_bytes_and_empty_messages_survive() {
        for p in variants(4, 20) {
            let mut rng = ChaCha20Rng::from_seed([8u8; 32]);
            let messages: Vec<Vec<u8>> = vec![vec![], vec![0], vec![1, 0, 0], vec![0; 16]];
            let contributions: Vec<Vec<KahePoly>> = messages
                .iter()
                .map(|m| p.encode_message(&mut rng, &SID, Some(m)).unwrap())
                .collect();
            let mut want = messages;
            want.sort();
            assert_eq!(
                p.decode_messages(&SID, &sum(&contributions), 4).unwrap(),
                want,
                "{:?}",
                p.mse
            );
        }
    }

    #[test]
    fn wrong_session_does_not_unmask() {
        for p in variants(4, 20) {
            let mut rng = ChaCha20Rng::from_seed([9u8; 32]);
            let message = vec![5u8; 16];
            let plain = p.encode_message(&mut rng, &SID, Some(&message)).unwrap();
            let other = SessionId([0x22; 32]);
            assert!(
                matches!(
                    p.decode_messages(&other, &plain, 1),
                    Err(DecodeError::MalformedFrame { .. })
                ),
                "{:?}",
                p.mse
            );
        }
    }

    /// A malicious client can claim any length; decoding refuses one that
    /// overruns its element instead of reading past it.
    #[test]
    fn overlong_length_header_rejected() {
        for p in variants(4, 8) {
            let mut rng = ChaCha20Rng::from_seed([11u8; 32]);
            let max = p.max_message_bytes();
            let mut frame = vec![0u8; LENGTH_BYTES + max];
            frame[..LENGTH_BYTES].copy_from_slice(&(max as u32 + 1).to_le_bytes());
            let plain = encode_frame(&mut rng, &p, &frame);
            assert_eq!(
                p.decode_messages(&SID, &plain, 1),
                Err(DecodeError::MalformedFrame {
                    claimed: max as u32 + 1,
                    max
                })
            );
        }
    }

    #[test]
    fn nonzero_bytes_after_the_message_rejected() {
        for p in variants(4, 12) {
            let mut rng = ChaCha20Rng::from_seed([13u8; 32]);
            let mut frame = vec![0u8; LENGTH_BYTES + 8];
            frame[..LENGTH_BYTES].copy_from_slice(&3u32.to_le_bytes());
            frame[LENGTH_BYTES + 3] = 1;
            let plain = encode_frame(&mut rng, &p, &frame);
            assert_eq!(
                p.decode_messages(&SID, &plain, 1),
                Err(DecodeError::MalformedFrame { claimed: 3, max: 8 })
            );
        }
    }
}
