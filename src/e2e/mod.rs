//! End-to-end rounds through every role, in the crate so they can reach
//! internals: tampered openings, raw ring elements, the encodings directly.

mod end_to_end;
mod mse_e2e;
mod recipient_e2e;

use rand::{CryptoRng, Rng};

use crate::bulletin::InMemoryBulletin;
use crate::cs::{AggregatedOpening, FreshOpening};
use crate::kahe::poly_mod_t;
use crate::pke;
use crate::protocol::client::{seal_opening, Client, ClientOutput};
use crate::protocol::recipient::{Decrypted, Recipient, RecipientError, RecipientInput};
use crate::protocol::server::{unseal, Server, ServerError, ServerInput};
use crate::protocol::{setup_one_poly, ClientId, ProtocolParams, ServerId, SessionId};
use crate::{KahePoly, N};

/// Publishes `output` on `bulletin` as its client would, part by part.
pub(crate) fn publish(bulletin: &InMemoryBulletin, output: ClientOutput) {
    let client = output.client_id();
    let (ciphertext, commitment, sealed_openings) = output.into_parts();
    bulletin.publish_post(client, ciphertext, commitment, sealed_openings);
}

/// `plaintext` with the coefficients beyond those the ciphertexts under `pp`
/// carry set to zero: decryption leaves them meaningless, so the tests compare
/// only the carried ones.
pub(crate) fn carried(pp: &ProtocolParams, plaintext: Vec<KahePoly>) -> Vec<KahePoly> {
    let mut coefficients: Vec<[i64; N]> = plaintext
        .iter()
        .map(|ring_element| *ring_element.coeffs())
        .collect();
    coefficients.as_flattened_mut()[pp.kahe.n_coefficients()..].fill(0);
    coefficients
        .into_iter()
        .map(KahePoly::from_coeffs)
        .collect()
}

/// A polynomial with centered coefficients in `[−(t−1)/2, (t−1)/2]`, the
/// KAHE plaintext space `R_t`, for parameters of one ring element: random
/// in the coefficients its ciphertexts carry and zero beyond.
pub(crate) fn rand_message_poly<R: Rng>(rng: &mut R, pp: &ProtocolParams) -> KahePoly {
    assert_eq!(
        pp.message_polys(),
        1,
        "the parameters should take one ring element"
    );
    let t = pp.kahe.t_modulus;
    let half = t as i64 / 2;
    let mut coefficients = [0i64; N];
    for coefficient in &mut coefficients[..pp.kahe.n_coefficients()] {
        *coefficient = rng.gen_range(0..t) as i64 - half;
    }
    KahePoly::from_coeffs(coefficients)
}

/// The parameters, the servers' keys and one round's posts, as wire bytes.
/// Every post is complete; tests of incomplete posts go through
/// `InMemoryBulletin`.
pub(crate) struct Round {
    pub(crate) pp: ProtocolParams,
    pub(crate) sid: SessionId,
    pub(crate) server_keys: Vec<pke::PrivateKey>,
    /// Client `j`'s ciphertext and commitment.
    pub(crate) posts: Vec<RecipientInput<Vec<u8>>>,
    /// Client `j`'s sealed openings, server `i`'s at index `i`.
    pub(crate) sealed: Vec<Vec<Vec<u8>>>,
}

impl Round {
    /// A round for `pp` with fresh server keys and no posts yet.
    pub(crate) fn new<R: CryptoRng + Rng>(rng: &mut R, pp: ProtocolParams, sid: SessionId) -> Self {
        let server_keys = (0..pp.n_servers())
            .map(|_| pke::PrivateKey::generate(rng))
            .collect();
        Self {
            pp,
            sid,
            server_keys,
            posts: Vec::new(),
            sealed: Vec::new(),
        }
    }

    /// [`Self::new`] with parameters whose plaintext is one polynomial.
    pub(crate) fn one_poly<R: CryptoRng + Rng>(
        rng: &mut R,
        n_servers: usize,
        sid: SessionId,
    ) -> Self {
        let pp = setup_one_poly(rng, n_servers);
        Self::new(rng, pp, sid)
    }

    /// A round with parameters whose plaintext is one polynomial, in which
    /// `n_clients` clients each post a random plaintext, and the plaintext
    /// the recipient should recover: the sum of theirs mod `t`.
    pub(crate) fn of_random_plaintexts<R: CryptoRng + Rng>(
        rng: &mut R,
        n_servers: usize,
        n_clients: usize,
        sid: SessionId,
    ) -> (Self, Vec<KahePoly>) {
        let mut round = Self::one_poly(rng, n_servers, sid);
        let t = round.pp.kahe.t_modulus;
        let mut sum = KahePoly::default();
        for _ in 0..n_clients {
            let m = rand_message_poly(rng, &round.pp);
            sum += m;
            round.post_plaintext(rng, &[m]);
        }
        (round, vec![poly_mod_t(&sum, t)])
    }

    /// The servers' public keys, as the clients take them.
    pub(crate) fn servers(&self) -> Vec<pke::PublicKey> {
        self.server_keys
            .iter()
            .map(pke::PrivateKey::public)
            .collect()
    }

    /// A client for the next slot, before its message.
    pub(crate) fn client<R: CryptoRng + Rng>(&self, rng: &mut R) -> Client<'_> {
        let id = ClientId(self.posts.len() as u32);
        Client::new(rng, &self.pp, &self.sid, id, &self.servers())
    }

    /// Adds `output` as the next post.
    pub(crate) fn post(&mut self, output: ClientOutput) {
        assert_eq!(
            output.client_id().0 as usize,
            self.posts.len(),
            "the posts should come in client order"
        );
        let (ciphertext, commitment, sealed) = output.into_parts();
        self.posts.push(RecipientInput {
            ciphertext,
            commitment,
        });
        self.sealed.push(sealed);
    }

    /// Adds the next client's post of `plaintext`.
    pub(crate) fn post_plaintext<R: CryptoRng + Rng>(
        &mut self,
        rng: &mut R,
        plaintext: &[KahePoly],
    ) {
        let output = self.client(rng).finalize_with_plaintext(plaintext);
        self.post(output);
    }

    /// Adds the next client's post of `message`, or of cover if `None`.
    pub(crate) fn post_message<R: CryptoRng + Rng>(&mut self, rng: &mut R, message: Option<&[u8]>) {
        let output = self
            .client(rng)
            .finalize(rng, message)
            .expect("the message should fit");
        self.post(output);
    }

    /// Server `server`'s round over every post.
    pub(crate) fn run_server(&self, server: usize) -> Result<Vec<u8>, ServerError> {
        self.run_server_with(server, &self.pp)
    }

    /// Server `server`'s round over every post, with parameters `pp` of its
    /// own.
    pub(crate) fn run_server_with(
        &self,
        server: usize,
        pp: &ProtocolParams,
    ) -> Result<Vec<u8>, ServerError> {
        let posts: Vec<_> = self
            .posts
            .iter()
            .zip(&self.sealed)
            .map(|(post, sealed)| {
                let sealed_opening = &sealed[server];
                Some(ServerInput {
                    commitment: &post.commitment,
                    sealed_opening,
                })
            })
            .collect();
        Server::new(pp, ServerId(server as u32), &self.server_keys[server]).run(&self.sid, &posts)
    }

    /// Every server's round over every post.
    pub(crate) fn run_servers(&self) -> Vec<Result<Vec<u8>, ServerError>> {
        (0..self.server_keys.len())
            .map(|i| self.run_server(i))
            .collect()
    }

    /// Every server's entry, for a round in which every server's round
    /// succeeds.
    pub(crate) fn entries(&self) -> Vec<Option<Vec<u8>>> {
        self.run_servers()
            .into_iter()
            .map(|entry| Some(entry.expect("every server's round should succeed")))
            .collect()
    }

    /// What the recipient takes from every post.
    pub(crate) fn recipient_posts(&self) -> Vec<Option<RecipientInput<&[u8]>>> {
        self.posts
            .iter()
            .map(|post| {
                Some(RecipientInput {
                    ciphertext: post.ciphertext.as_slice(),
                    commitment: post.commitment.as_slice(),
                })
            })
            .collect()
    }

    /// The recipient's round over every post and `entries`, up to the
    /// plaintext, [`carried`].
    pub(crate) fn run_to_plaintext(
        &self,
        entries: &[Option<Vec<u8>>],
    ) -> Result<Decrypted, RecipientError> {
        Recipient::new(&self.pp)
            .run_to_plaintext(&self.recipient_posts(), entries)
            .map(|mut decrypted| {
                decrypted.plaintext = carried(&self.pp, decrypted.plaintext);
                decrypted
            })
    }

    /// Replaces the opening `client` sealed for `server` by that opening
    /// changed by `change`, sealed again.
    pub(crate) fn tamper<R: CryptoRng + Rng>(
        &mut self,
        rng: &mut R,
        client: u32,
        server: u32,
        change: impl FnOnce(&mut FreshOpening),
    ) {
        let (client, server) = (ClientId(client), ServerId(server));
        let key = &self.server_keys[server.0 as usize];
        let sealed = &mut self.sealed[client.0 as usize][server.0 as usize];
        let mut opening = unseal(key, &self.sid, client, server, sealed, &self.pp.cs)
            .expect("the opening should unseal");
        change(&mut opening);
        *sealed = seal_opening(
            rng,
            &self.pp,
            &self.sid,
            client,
            server,
            &opening,
            &key.public(),
        );
    }

    /// `entry`, a server's entry over all posts, changed by `change`.
    pub(crate) fn tamper_entry(
        &self,
        entry: &[u8],
        change: impl FnOnce(&mut AggregatedOpening),
    ) -> Vec<u8> {
        let mut opening = AggregatedOpening::from_bytes(&self.pp.cs, self.posts.len(), entry)
            .expect("the entry should parse");
        change(&mut opening);
        opening.to_bytes(&self.pp.cs)
    }
}
