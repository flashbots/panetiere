use rand::{CryptoRng, Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use rayon::prelude::*;

use crate::{CsPoly, KahePoly};

use super::{opening_aad, ClientId, ServerId, SessionId};
use super::{EncodeError, ProtocolParams};
use crate::bulletin::ciphertext_to_bytes;
use crate::cs::{fresh_opening_pack_bounds, Commitment, Cs, HidingMerkleCommitment, Opening};
use crate::kahe::{kahe_to_cs_centered, Kahe, KaheKey, KaheScheme};
use crate::pke;
use crate::sss::ShamirSharing;

/// Pack one per-server opening, bound to `(sid, client_id, server_id)`.
pub(crate) fn seal_opening<R: CryptoRng + Rng>(
    rng: &mut R,
    pp: &ProtocolParams,
    sid: &SessionId,
    client_id: ClientId,
    server_id: ServerId,
    opening: &Opening,
    recipient: &pke::PublicKey,
) -> Vec<u8> {
    let (r_b, t_b) = fresh_opening_pack_bounds(&pp.cs);
    pke::encrypt(
        rng,
        recipient,
        &opening.pack(r_b, t_b).to_bytes(),
        &opening_aad(sid, client_id, server_id),
    )
}

/// Batch form of [`seal_opening`]
pub(crate) fn seal_openings<R: CryptoRng + Rng>(
    rng: &mut R,
    pp: &ProtocolParams,
    sid: &SessionId,
    client_id: ClientId,
    openings: &[Opening],
    servers: &[(ServerId, pke::PublicKey)],
) -> SealedOpenings {
    let seeds = crate::fork_seeds(rng, servers.len());
    servers
        .par_iter()
        .zip(openings.par_iter())
        .zip(seeds.par_iter())
        .map(|(((sid_server, xpub), opening), seed)| {
            let mut item_rng = ChaCha20Rng::from_seed(*seed);
            (
                *sid_server,
                seal_opening(
                    &mut item_rng,
                    pp,
                    sid,
                    client_id,
                    *sid_server,
                    opening,
                    xpub,
                ),
            )
        })
        .collect()
}

/// Sample a fresh KAHE secret key.
pub(crate) fn kahe_keygen<R: CryptoRng + Rng>(rng: &mut R, pp: &ProtocolParams) -> KaheKey {
    Kahe::gen(rng, &pp.kahe)
}

/// Encrypt `message` under `key`.
pub(crate) fn kahe_encrypt<R: CryptoRng + Rng>(
    rng: &mut R,
    pp: &ProtocolParams,
    key: &KaheKey,
    message: &<Kahe as KaheScheme>::Message,
) -> <Kahe as KaheScheme>::Ciphertext {
    Kahe::enc(rng, &pp.kahe, key, message)
}

/// Bridge the KAHE key into R_{q_cs} via centered-rep and Shamir-share it. One
/// share per server, `pp.shamir.n` of them.
/// The protocol assumes clients execute this honestly: the share commitment
/// does not prove degree consistency.
pub(crate) fn shamir_share<R: Rng>(rng: &mut R, pp: &ProtocolParams, key: &KaheKey) -> Vec<CsPoly> {
    ShamirSharing::share(rng, &pp.shamir, &kahe_to_cs_centered(key.inner()))
}

/// Commit to the per-server shares.
/// Returns the public commitment and the per-server openings.
pub(crate) fn cs_commit<R: Rng>(
    rng: &mut R,
    pp: &ProtocolParams,
    shares_per_server: &[CsPoly],
) -> (Commitment, Vec<Opening>) {
    let as_vectors: Vec<Vec<CsPoly>> = shares_per_server.iter().map(|s| vec![*s]).collect();
    HidingMerkleCommitment::commit(rng, &pp.cs, &as_vectors)
}

/// One sealed opening per server, with the server it is for.
pub type SealedOpenings = Vec<(ServerId, Vec<u8>)>;

/// A client's round. [`Client::new`] does everything that doesn't depend on
/// the message, so it can run ahead of time; [`Client::finalize`] adds the
/// message.
pub struct Client<'a> {
    pp: &'a ProtocolParams,
    client_id: ClientId,
    sid: SessionId,
    encrypted_zero: Vec<KahePoly>,
    commitment: Commitment,
    sealed_openings: SealedOpenings,
}

impl<'a> Client<'a> {
    /// Draws a fresh KAHE key and encrypts zero under it, splits the key into
    /// Shamir shares, one per server, commits to the shares and seals each
    /// server's opening to that server, bound to `sid`. Nothing is sent: the
    /// sealed openings are part of the output of [`Self::finalize`].
    ///
    /// # Panics
    ///
    /// If `servers` doesn't hold each server's public key, one per server of
    /// `pp`, ordered by [`ServerId`] from 0, or if `client_id` is not below
    /// [`ProtocolParams::max_clients`].
    pub fn new<R: CryptoRng + Rng>(
        rng: &mut R,
        pp: &'a ProtocolParams,
        sid: &SessionId,
        client_id: ClientId,
        servers: &[(ServerId, pke::PublicKey)],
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
        assert!(
            servers
                .iter()
                .enumerate()
                .all(|(i, (id, _))| id.get() as usize == i),
            "the keys should be ordered by server id"
        );
        let key = kahe_keygen(rng, pp);
        let encrypted_zero = kahe_encrypt(rng, pp, &key, &pp.kahe.zero_message());
        let shares_per_server = shamir_share(rng, pp, &key);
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
        assert_eq!(
            self.encrypted_zero.len(),
            plaintext.len(),
            "the plaintext should be as wide as the ciphertext",
        );
        self.encrypted_zero
            .par_iter_mut()
            .zip(plaintext.par_iter())
            .for_each(|(ciphertext, plaintext)| *ciphertext += *plaintext);
        ClientOutput {
            client_id: self.client_id,
            ciphertext: ciphertext_to_bytes(&self.encrypted_zero),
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
    sealed_openings: SealedOpenings,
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

    /// One sealed opening per server, each for that server only.
    pub fn sealed_openings(&self) -> &[(ServerId, Vec<u8>)] {
        &self.sealed_openings
    }

    /// The ciphertext, the commitment and the sealed openings, without
    /// copying them. The client id isn't among them; read it with
    /// [`Self::client_id`] first.
    pub fn into_parts(self) -> (Vec<u8>, Vec<u8>, SealedOpenings) {
        (self.ciphertext, self.commitment, self.sealed_openings)
    }

    /// The output without the opening sealed for `server`, as an incomplete
    /// post.
    #[cfg(test)]
    pub(crate) fn without_opening(mut self, server: ServerId) -> Self {
        self.sealed_openings.retain(|(s, _)| *s != server);
        self
    }
}

/// A client's round over `plaintext`: its post, parsed back from the wire
/// bytes, and its sealed openings.
#[cfg(test)]
pub(crate) fn client_round_from_plaintext<R: CryptoRng + Rng>(
    rng: &mut R,
    pp: &ProtocolParams,
    sid: &SessionId,
    client_id: ClientId,
    plaintext: Vec<KahePoly>,
    servers: &[(ServerId, pke::PublicKey)],
) -> (crate::bulletin::ClientBulletinEntry, SealedOpenings) {
    let output = Client::new(rng, pp, sid, client_id, servers).finalize_with_plaintext(&plaintext);
    parse_output(pp, output)
}

/// The post in `output`, parsed back from its wire bytes, and its sealed
/// openings.
#[cfg(test)]
pub(crate) fn parse_output(
    pp: &ProtocolParams,
    output: ClientOutput,
) -> (crate::bulletin::ClientBulletinEntry, SealedOpenings) {
    let mu = pp.message_polys();
    let (ciphertext, commitment, sealed_openings) = output.into_parts();
    let post = crate::bulletin::ClientBulletinEntry::try_from_parts(mu, &ciphertext, &commitment)
        .expect("a client's post should parse");
    (post, sealed_openings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bulletin::ciphertext_len;
    use crate::protocol::Encoding;
    use rand_chacha::ChaCha20Rng;

    #[test]
    fn finalize_gives_the_parts_as_bytes_and_rejects_a_long_message() {
        let mut rng = ChaCha20Rng::from_seed([0x71; 32]);
        let pp = ProtocolParams::setup(&mut rng, 3, Encoding::NewtonGirard, 4, 64);
        let servers: Vec<_> = (0..3)
            .map(|i| (ServerId(i), pke::PrivateKey::generate(&mut rng).public()))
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
            assert_eq!(out.ciphertext().len(), ciphertext_len(pp.message_polys()));
            assert!(Commitment::from_bytes(out.commitment()).is_some());
            let servers_sealed_for: Vec<ServerId> =
                out.sealed_openings().iter().map(|(s, _)| *s).collect();
            assert_eq!(servers_sealed_for, [ServerId(0), ServerId(1), ServerId(2)]);
        }
    }

    fn servers(n: u32) -> Vec<(ServerId, pke::PublicKey)> {
        let mut rng = ChaCha20Rng::from_seed([0x72; 32]);
        (0..n)
            .map(|i| (ServerId(i), pke::PrivateKey::generate(&mut rng).public()))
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
    #[should_panic(expected = "the keys should be ordered by server id")]
    fn new_rejects_server_keys_out_of_order() {
        let mut rng = ChaCha20Rng::from_seed([0x74; 32]);
        let pp = ProtocolParams::setup(&mut rng, 3, Encoding::NewtonGirard, 4, 64);
        let mut keys = servers(3);
        keys.swap(0, 1);
        Client::new(&mut rng, &pp, &SessionId([0; 32]), ClientId(0), &keys);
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
