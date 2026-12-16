//! The client: from a message, or none for cover traffic, to its post as
//! wire bytes.

use rand::{CryptoRng, Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use rayon::prelude::*;

use crate::{CsPoly, KahePoly};

use super::key_share::share_key;
use super::{opening_aad, ClientId, ServerId, SessionId};
use super::{EncodeError, ProtocolParams};
use crate::cs::{Commitment, Cs, FreshOpening, HidingMerkleCommitment};
use crate::kahe::{Ciphertext, Kahe, KaheKey, KaheScheme};
use crate::pke;

/// Pack one per-server opening, bound to `(sid, client_id, server_id)`.
pub(crate) fn seal_opening<R: CryptoRng + Rng>(
    rng: &mut R,
    pp: &ProtocolParams,
    sid: &SessionId,
    client_id: ClientId,
    server_id: ServerId,
    opening: &FreshOpening,
    recipient: &pke::PublicKey,
) -> Vec<u8> {
    pke::encrypt(
        rng,
        recipient,
        &opening.to_bytes(&pp.cs),
        &opening_aad(sid, client_id, server_id),
    )
}

/// Batch form of [`seal_opening`]: `openings[i]` sealed for server `i`,
/// under `servers[i]`.
fn seal_openings<R: CryptoRng + Rng>(
    rng: &mut R,
    pp: &ProtocolParams,
    sid: &SessionId,
    client_id: ClientId,
    openings: &[FreshOpening],
    servers: &[pke::PublicKey],
) -> Vec<Vec<u8>> {
    let seeds = crate::fork_seeds(rng, servers.len());
    servers
        .par_iter()
        .zip(openings.par_iter())
        .zip(seeds.par_iter())
        .enumerate()
        .map(|(i, ((key, opening), seed))| {
            let mut item_rng = ChaCha20Rng::from_seed(*seed);
            let server = ServerId(i as u32);
            seal_opening(&mut item_rng, pp, sid, client_id, server, opening, key)
        })
        .collect()
}

/// Sample a fresh KAHE secret key.
fn kahe_keygen<R: CryptoRng + Rng>(rng: &mut R, pp: &ProtocolParams) -> KaheKey {
    Kahe::gen(rng, &pp.kahe)
}

/// Commit to the per-server shares.
/// Returns the public commitment and the per-server openings.
fn cs_commit<R: Rng>(
    rng: &mut R,
    pp: &ProtocolParams,
    shares_per_server: &[CsPoly],
) -> (Commitment, Vec<FreshOpening>) {
    let as_vectors: Vec<Vec<CsPoly>> = shares_per_server.iter().map(|s| vec![*s]).collect();
    HidingMerkleCommitment::commit(rng, &pp.cs, &as_vectors)
}

/// A client's round. [`Client::new`] does everything that doesn't depend on
/// the message, so it can run ahead of time; [`Client::finalize`] adds the
/// message.
pub struct Client<'a> {
    pp: &'a ProtocolParams,
    client_id: ClientId,
    sid: SessionId,
    encrypted_zero: Ciphertext,
    commitment: Commitment,
    sealed_openings: Vec<Vec<u8>>,
}

impl<'a> Client<'a> {
    /// Draws a fresh KAHE key and encrypts zero under it, splits the key into
    /// Shamir shares, one per server, commits to the shares and seals each
    /// server's opening to that server, bound to `sid`. Nothing is sent: the
    /// sealed openings are part of the output of [`Self::finalize`].
    /// `servers` holds the servers' public keys, server `i`'s at index `i`.
    ///
    /// # Panics
    ///
    /// If `servers` doesn't hold one public key per server of `pp`, or if
    /// `client_id` is not below [`ProtocolParams::max_clients`].
    pub fn new<R: CryptoRng + Rng>(
        rng: &mut R,
        pp: &'a ProtocolParams,
        sid: &SessionId,
        client_id: ClientId,
        servers: &[pke::PublicKey],
    ) -> Self {
        assert_eq!(
            servers.len(),
            pp.n_servers(),
            "there should be one key per server"
        );
        assert!(
            (client_id.0 as usize) < pp.max_clients,
            "the client id should be one of the parameters' client slots"
        );
        let key = kahe_keygen(rng, pp);
        let encrypted_zero = Kahe::enc_zero(rng, &pp.kahe, &key);
        let shares_per_server = share_key(rng, pp, &key);
        let (commitment, openings) = cs_commit(rng, pp, &shares_per_server);
        let sealed_openings = seal_openings(rng, pp, sid, client_id, &openings, servers);
        Self {
            pp,
            client_id,
            sid: *sid,
            encrypted_zero,
            commitment,
            sealed_openings,
        }
    }

    /// The client's output for `message`, or for cover traffic if `None`. The
    /// message is framed, masked by the random oracle on a fresh nonce and
    /// encoded with the parameters' multiset encoding, and the encoding is
    /// added to the encryption of zero.
    ///
    /// # Errors
    ///
    /// [`EncodeError::MessageTooLong`] if the message is longer than
    /// [`ProtocolParams::max_message_bytes`]. The client is consumed even
    /// then, so a caller that created it ahead of time checks the length
    /// first.
    pub fn finalize<R: CryptoRng + Rng>(
        self,
        rng: &mut R,
        message: Option<&[u8]>,
    ) -> Result<ClientOutput, EncodeError> {
        let plaintext = self.pp.encode_message(rng, &self.sid, message)?;
        Ok(self.finalize_with_plaintext(&plaintext))
    }

    /// [`Self::finalize`] for a plaintext given as polynomials.
    pub(crate) fn finalize_with_plaintext(mut self, plaintext: &[KahePoly]) -> ClientOutput {
        self.encrypted_zero.add_plaintext(plaintext);
        ClientOutput {
            client_id: self.client_id,
            ciphertext: self.encrypted_zero.to_bytes(),
            commitment: self.commitment.to_bytes(),
            sealed_openings: self.sealed_openings,
        }
    }
}

/// A client's output as wire bytes, each part for the bulletin to keep on its
/// own: the ciphertext, the commitment to the key shares, and one sealed
/// opening per server.
#[derive(Clone)]
pub struct ClientOutput {
    client_id: ClientId,
    ciphertext: Vec<u8>,
    commitment: Vec<u8>,
    sealed_openings: Vec<Vec<u8>>,
}

impl ClientOutput {
    /// The client this output is from.
    pub fn client_id(&self) -> ClientId {
        self.client_id
    }

    /// The KAHE ciphertext, which the recipient sums.
    pub fn ciphertext(&self) -> &[u8] {
        &self.ciphertext
    }

    /// The commitment to the key shares, which every server checks its
    /// opening against.
    pub fn commitment(&self) -> &[u8] {
        &self.commitment
    }

    /// One sealed opening per server, server `i`'s at index `i`, encrypted to
    /// server `i`'s key so that only it can open it.
    pub fn sealed_openings(&self) -> &[Vec<u8>] {
        &self.sealed_openings
    }

    /// The ciphertext, the commitment and the sealed openings, without
    /// copying them. The client id isn't among them; read it with
    /// [`Self::client_id`] first.
    pub fn into_parts(self) -> (Vec<u8>, Vec<u8>, Vec<Vec<u8>>) {
        (self.ciphertext, self.commitment, self.sealed_openings)
    }

    /// The output without its last sealed opening, as an incomplete post.
    #[cfg(test)]
    pub(crate) fn without_an_opening(mut self) -> Self {
        self.sealed_openings.pop();
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::server::unseal;
    use crate::protocol::Encoding;
    use rand_chacha::ChaCha20Rng;

    #[test]
    fn finalize_gives_the_parts_as_bytes_and_rejects_a_long_message() {
        let mut rng = ChaCha20Rng::from_seed([0x71; 32]);
        let pp = ProtocolParams::setup(&mut rng, 3, Encoding::NewtonGirard, 4, 64);
        let servers: Vec<_> = (0..3)
            .map(|_| pke::PrivateKey::generate(&mut rng).public())
            .collect();
        let sid = SessionId([0x17; 32]);
        let client = |rng: &mut ChaCha20Rng| Client::new(rng, &pp, &sid, ClientId(5), &servers);

        let max = pp.max_message_bytes();
        let too_long = client(&mut rng).finalize(&mut rng, Some(&vec![1; max + 1]));
        assert_eq!(
            too_long.err(),
            Some(EncodeError::MessageTooLong { got: max + 1, max })
        );
        for message in [Some(&[7u8; 3][..]), None] {
            let out = client(&mut rng).finalize(&mut rng, message).unwrap();
            assert_eq!(out.client_id(), ClientId(5));
            assert_eq!(out.ciphertext().len(), pp.ciphertext_len());
            assert_eq!(out.commitment().len(), pp.commitment_len());
            assert!(Commitment::from_bytes(out.commitment()).is_ok());
            assert_eq!(out.sealed_openings().len(), 3);
            for sealed in out.sealed_openings() {
                assert_eq!(sealed.len(), pp.sealed_opening_len());
            }
        }
    }

    /// Server `i`'s opening is at index `i`: it unseals under server `i`'s
    /// key, as server `i`, and under no other.
    #[test]
    fn opening_i_is_sealed_for_server_i_only() {
        let mut rng = ChaCha20Rng::from_seed([0x74; 32]);
        let pp = ProtocolParams::setup(&mut rng, 3, Encoding::NewtonGirard, 4, 64);
        let keys: Vec<_> = (0..3)
            .map(|_| pke::PrivateKey::generate(&mut rng))
            .collect();
        let servers: Vec<_> = keys.iter().map(pke::PrivateKey::public).collect();
        let sid = SessionId([0x18; 32]);
        let out = Client::new(&mut rng, &pp, &sid, ClientId(5), &servers)
            .finalize(&mut rng, None)
            .unwrap();
        for (i, sealed) in out.sealed_openings().iter().enumerate() {
            for (j, key) in keys.iter().enumerate() {
                let server = ServerId(j as u32);
                let unsealed = unseal(key, &sid, ClientId(5), server, sealed, &pp.cs);
                assert_eq!(unsealed.is_ok(), i == j, "opening {i}, server {j}");
            }
        }
    }

    fn servers(n: u32) -> Vec<pke::PublicKey> {
        let mut rng = ChaCha20Rng::from_seed([0x72; 32]);
        (0..n)
            .map(|_| pke::PrivateKey::generate(&mut rng).public())
            .collect()
    }

    #[test]
    #[should_panic(expected = "there should be one key per server")]
    fn new_rejects_a_missing_server_key() {
        let mut rng = ChaCha20Rng::from_seed([0x73; 32]);
        let pp = ProtocolParams::setup(&mut rng, 3, Encoding::NewtonGirard, 4, 64);
        Client::new(&mut rng, &pp, &SessionId([0; 32]), ClientId(0), &servers(2));
    }

    #[test]
    #[should_panic(expected = "the client id should be one of the parameters' client slots")]
    fn new_rejects_a_client_id_out_of_range() {
        let mut rng = ChaCha20Rng::from_seed([0x75; 32]);
        let pp = ProtocolParams::setup(&mut rng, 3, Encoding::NewtonGirard, 4, 64);
        let id = ClientId(pp.max_clients as u32);
        Client::new(&mut rng, &pp, &SessionId([0; 32]), id, &servers(3));
    }
}

/// Tests that the client doesn't branch or access memory depending on its
/// secrets, run under Valgrind by `scripts/ct_check.py`, which reports both for
/// data marked secret: here every random byte the client draws, so the key,
/// the errors, the shares, the hiding and the nonces, and the message. The
/// parameters and the servers' keys are public.
#[cfg(test)]
mod ct {
    use super::*;
    use crate::protocol::Encoding;
    use crate::valgrind::{public, secret};
    use rand::RngCore;

    /// An RNG whose every output is secret.
    struct SecretRng(ChaCha20Rng);

    impl RngCore for SecretRng {
        fn next_u32(&mut self) -> u32 {
            let x = self.0.next_u32();
            secret(&x);
            x
        }
        fn next_u64(&mut self) -> u64 {
            let x = self.0.next_u64();
            secret(&x);
            x
        }
        fn fill_bytes(&mut self, dest: &mut [u8]) {
            self.0.fill_bytes(dest);
            secret(dest);
        }
        fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), rand::Error> {
            self.fill_bytes(dest);
            Ok(())
        }
    }

    impl CryptoRng for SecretRng {}

    fn post(encoding: Encoding, message: Option<&[u8]>) -> ClientOutput {
        let mut setup_rng = ChaCha20Rng::from_seed([0x2A; 32]);
        let pp = ProtocolParams::setup(&mut setup_rng, 3, encoding, 4, 32);
        let servers: Vec<_> = (0..3)
            .map(|_| pke::PrivateKey::generate(&mut setup_rng).public())
            .collect();
        let sid = SessionId([0x17; 32]);
        let mut rng = SecretRng(ChaCha20Rng::from_seed([0x3B; 32]));
        if let Some(message) = message {
            secret(message);
        }
        let client = Client::new(&mut rng, &pp, &sid, ClientId(1), &servers);
        let out = client
            .finalize(&mut rng, std::hint::black_box(message))
            .expect("the message fits the frame");
        public(out.ciphertext());
        public(out.commitment());
        for opening in out.sealed_openings() {
            public(&opening[..]);
        }
        out
    }

    #[test]
    #[ignore = "run under Valgrind by scripts/ct_check.py"]
    fn client_does_not_branch_or_index_on_secrets() {
        for encoding in [Encoding::Iblt, Encoding::NewtonGirard] {
            let message = [0xA5u8; 7];
            let out = post(encoding, Some(&message));
            assert_eq!(out.sealed_openings().len(), 3);
            let cover = post(encoding, None);
            assert_eq!(cover.sealed_openings().len(), 3);
        }
    }

    #[test]
    #[ignore = "control: Valgrind should report it"]
    fn control_branch_on_the_message() {
        let message = std::hint::black_box([0xA5u8; 7]);
        secret(&message);
        let mut n = 0u64;
        if std::hint::black_box(message[0]) > 0x80 {
            n = std::hint::black_box(n + 1);
        }
        public(&n);
        std::hint::black_box(n);
    }
}
