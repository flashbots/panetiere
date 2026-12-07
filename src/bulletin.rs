//! Public bulletin (in-memory v1).

use std::sync::Mutex;

use rayon::prelude::*;

#[cfg(test)]
use crate::cs::unpack_poly64;
use crate::cs::{
    add_unpacked_poly64, aggregated_opening_pack_bounds, pack_poly64, poly_packed_len64,
    Commitment, Opening, PackedOpening,
};
use crate::hvc_sum::reduce_hvc_sum;
use crate::protocol::client::ClientOutput;
use crate::protocol::server::ServerInput;
use crate::protocol::{ClientId, ProtocolParams, ServerId};
use crate::rings::center_i32;
#[cfg(test)]
use crate::rings::center_i64;
use crate::{KahePoly, KAHE_MODULUS, N as POLY_N};
use chipmunk_code::HVC_MODULUS;

/// A client's ciphertext and commitment, parsed.
#[cfg(test)]
#[derive(Clone)]
pub(crate) struct ClientBulletinEntry {
    pub(crate) ctxt: Vec<KahePoly>,
    pub(crate) comm: Commitment,
}

#[cfg(test)]
impl ClientBulletinEntry {
    /// The post from the wire bytes of the client's ciphertext and commitment;
    /// `None` unless both parse and the ciphertext has `mu` ring elements.
    pub(crate) fn try_from_parts(mu: usize, ciphertext: &[u8], commitment: &[u8]) -> Option<Self> {
        Some(ClientBulletinEntry {
            ctxt: ciphertext_from_bytes(mu, ciphertext)?,
            comm: Commitment::from_bytes(commitment)?,
        })
    }

    pub(crate) fn to_parts(&self) -> (Vec<u8>, Vec<u8>) {
        (ciphertext_to_bytes(&self.ctxt), self.comm.to_bytes())
    }
}

/// The wire form of a ciphertext: its ring elements, packed one after the
/// other. Its length follows from the parameters, so it has no header.
pub(crate) fn ciphertext_to_bytes(ctxt: &[KahePoly]) -> Vec<u8> {
    // Each ring element packs into a whole number of bytes, so they are packed
    // in parallel, each into its own chunk.
    let len = poly_packed_len64(KAHE_MODULUS);
    let mut out = vec![0u8; ciphertext_len(ctxt.len())];
    out.par_chunks_mut(len)
        .zip(ctxt.par_iter())
        .for_each(|(chunk, p)| {
            let mut packed = Vec::with_capacity(len);
            pack_poly64(p.coeffs(), KAHE_MODULUS, &mut packed);
            chunk.copy_from_slice(&packed);
        });
    out
}

pub(crate) fn ciphertext_len(mu: usize) -> usize {
    mu * poly_packed_len64(KAHE_MODULUS)
}

/// Inverse of [`ciphertext_to_bytes`]; `None` unless `bytes` are `mu` packed
/// ring elements with every coefficient in range.
#[cfg(test)]
fn ciphertext_from_bytes(mu: usize, bytes: &[u8]) -> Option<Vec<KahePoly>> {
    if bytes.len() != ciphertext_len(mu) {
        return None;
    }
    let len = poly_packed_len64(KAHE_MODULUS);
    (0..mu)
        .map(|i| {
            let (coeffs, _) = unpack_poly64(bytes, i * len, KAHE_MODULUS)?;
            Some(KahePoly::from_coeffs(coeffs))
        })
        .collect()
}

/// Why a post cannot be added to a [`PostSum`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PostError {
    /// The post does not parse.
    Malformed,
    /// The post's ciphertext is not the length of exactly `μ` ring elements.
    WrongCiphertextLength,
}

/// Most posts one [`PostSum`] takes: every coefficient added is below
/// `4q + 2` in absolute value, and the sums must stay in `i64`.
const MAX_POSTS: usize = (i64::MAX / (4 * KAHE_MODULUS + 2)) as usize;

/// A running sum of client posts, ciphertexts and commitments alike. Both are
/// added unreduced and reduced once, in [`PostSum::finish`]. Posts are added
/// from their wire bytes, without building their polynomials
/// ([`PostSum::add`]); a post that cannot be added leaves the sum unchanged.
/// Sums over disjoint sets of posts combine with [`PostSum::merge`], in any
/// order.
#[derive(Clone)]
pub(crate) struct PostSum {
    mu: usize,
    /// Empty until the first post, so an unused sum costs nothing.
    ctxt: Vec<[i64; POLY_N]>,
    comm: Vec<i64>,
    posts: usize,
}

impl PostSum {
    /// An empty sum of posts whose ciphertexts have `mu` ring elements.
    pub fn new(mu: usize) -> Self {
        Self {
            mu,
            ctxt: Vec::new(),
            comm: Vec::new(),
            posts: 0,
        }
    }

    /// Add a post given as the wire bytes of its ciphertext and commitment.
    /// The ciphertext is unpacked straight into the sum.
    pub fn add(&mut self, ciphertext: &[u8], commitment: &[u8]) -> Result<(), PostError> {
        if ciphertext.len() != ciphertext_len(self.mu) {
            return Err(PostError::WrongCiphertextLength);
        }
        let comm = Commitment::from_bytes(commitment).ok_or(PostError::Malformed)?;
        self.start_post();
        let mut start = 0;
        for (k, acc) in self.ctxt.iter_mut().enumerate() {
            match add_unpacked_poly64(ciphertext, start, KAHE_MODULUS, acc) {
                Some(next) => start = next,
                None => {
                    // A field outside its bound: the decoded values of
                    // polynomials 0..=k are already in the sum. Take them
                    // out again, so a rejected post leaves the sum unchanged.
                    self.undo_ctxt(ciphertext, k);
                    return Err(PostError::Malformed);
                }
            }
        }
        self.add_commitment(&comm);
        Ok(())
    }

    /// Subtract the decoded values of the ciphertext's first `k + 1`
    /// polynomials, which [`Self::add`] added before it found a malformed
    /// one, and forget the post.
    #[cold]
    fn undo_ctxt(&mut self, ciphertext: &[u8], k: usize) {
        let mut start = 0;
        for acc in &mut self.ctxt[..=k] {
            let mut added = [0i64; POLY_N];
            let _ = add_unpacked_poly64(ciphertext, start, KAHE_MODULUS, &mut added);
            for (x, y) in acc.iter_mut().zip(added) {
                *x -= y;
            }
            start += poly_packed_len64(KAHE_MODULUS);
        }
        self.posts -= 1;
    }

    /// Add a parsed post.
    #[cfg(test)]
    pub(crate) fn add_entry(&mut self, post: &ClientBulletinEntry) -> Result<(), PostError> {
        if post.ctxt.len() != self.mu {
            return Err(PostError::WrongCiphertextLength);
        }
        self.start_post();
        for (acc, poly) in self.ctxt.iter_mut().zip(&post.ctxt) {
            for (x, &c) in acc.iter_mut().zip(poly.coeffs()) {
                *x += center_i64(c, KAHE_MODULUS);
            }
        }
        self.add_commitment(&post.comm);
        Ok(())
    }

    /// Add a sum over other posts into this one.
    pub fn merge(&mut self, other: PostSum) {
        assert_eq!(self.mu, other.mu, "PostSum::merge: different μ");
        if other.posts == 0 {
            return;
        }
        if self.posts == 0 {
            *self = other;
            return;
        }
        self.posts += other.posts;
        assert!(
            self.posts <= MAX_POSTS,
            "PostSum: too many posts to sum in i64"
        );
        for (a, b) in self.ctxt.iter_mut().zip(&other.ctxt) {
            for (x, y) in a.iter_mut().zip(b) {
                *x += y;
            }
        }
        for (x, y) in self.comm.iter_mut().zip(&other.comm) {
            *x += y;
        }
    }

    /// The summed ciphertext and commitment, reduced. An empty sum is `μ`
    /// zero ring elements and the zero commitment.
    pub fn finish(self) -> (Vec<KahePoly>, Commitment) {
        if self.posts == 0 {
            return (
                vec![KahePoly::default(); self.mu],
                Commitment {
                    root: reduce_hvc_sum([0; POLY_N]),
                },
            );
        }
        let ctxt = self
            .ctxt
            .into_iter()
            .map(|coeffs| {
                let mut p = KahePoly::from_coeffs(coeffs);
                p.center();
                p
            })
            .collect();
        let comm: [i64; POLY_N] = self.comm.try_into().expect("N coefficients");
        (
            ctxt,
            Commitment {
                root: reduce_hvc_sum(comm),
            },
        )
    }

    fn start_post(&mut self) {
        if self.posts == 0 {
            self.ctxt = vec![[0; POLY_N]; self.mu];
            self.comm = vec![0; POLY_N];
        }
        self.posts += 1;
        assert!(
            self.posts <= MAX_POSTS,
            "PostSum: too many posts to sum in i64"
        );
    }

    fn add_commitment(&mut self, comm: &Commitment) {
        for (x, &c) in self.comm.iter_mut().zip(comm.root.coeffs()) {
            *x += center_i32(c, HVC_MODULUS) as i64;
        }
    }
}

#[derive(Clone)]
pub struct ServerBulletinEntry {
    pub(crate) server_id: ServerId,
    pub(crate) clients: Vec<ClientId>,
    pub(crate) agg_open: Opening,
}

impl ServerBulletinEntry {
    pub fn server_id(&self) -> ServerId {
        self.server_id
    }

    /// The client set this server summed over.
    pub fn clients(&self) -> &[ClientId] {
        &self.clients
    }

    /// Wire form: `server_id: u32 LE ‖ |clients|: u32 LE ‖ clients: u32 LE each
    /// ‖ agg_open`. The aggregated opening is bit-packed against the bounds for
    /// `|clients|` summed openings (`aggregated_opening_pack_bounds`) and
    /// carries its own header. The server's share is not posted: the recipient
    /// gets it from verifying the opening.
    pub fn to_bytes(&self, pp: &ProtocolParams) -> Vec<u8> {
        let (r_b, t_b) = aggregated_opening_pack_bounds(&pp.cs, self.clients.len() as u32);
        let opening = self.agg_open.pack(r_b, t_b).to_bytes();
        let mut out = Vec::with_capacity(8 + 4 * self.clients.len() + opening.len());
        out.extend_from_slice(&self.server_id.0.to_le_bytes());
        out.extend_from_slice(&(self.clients.len() as u32).to_le_bytes());
        for c in &self.clients {
            out.extend_from_slice(&c.0.to_le_bytes());
        }
        out.extend_from_slice(&opening);
        out
    }

    /// Inverse of [`Self::to_bytes`]. Checks lengths and the opening's header
    /// before allocating; whether the opening has the shape the parameters
    /// require, and whether it verifies, is left to the recipient.
    pub fn try_from_bytes(bytes: &[u8]) -> Option<Self> {
        let word = |i: usize| -> Option<u32> {
            Some(u32::from_le_bytes(
                bytes.get(4 * i..4 * i + 4)?.try_into().ok()?,
            ))
        };
        let server_id = ServerId(word(0)?);
        let n_clients = word(1)? as usize;
        let clients_end = 8usize.checked_add(n_clients.checked_mul(4)?)?;
        if bytes.len() < clients_end {
            return None;
        }
        let clients = (0..n_clients)
            .map(|i| word(2 + i).map(ClientId))
            .collect::<Option<Vec<_>>>()?;
        let packed = PackedOpening::from_bytes(&bytes[clients_end..])?;
        let agg_open = Opening::from_packed(&packed).ok()?;
        Some(Self {
            server_id,
            clients,
            agg_open,
        })
    }
}

/// A bulletin for a round of `n_clients` client slots and `n_servers`
/// servers, kept in memory: a stand-in for tests and the demo, with no
/// persistence, ordering or authentication. The posting phase has no end
/// here, so every party has to take its view after the last post.
pub struct InMemoryBulletin {
    n_servers: usize,
    inner: Mutex<Inner>,
}

struct Inner {
    clients: Vec<Option<ClientOutput>>,
    servers: Vec<ServerBulletinEntry>,
}

impl InMemoryBulletin {
    /// An empty bulletin with `n_clients` client slots, for a round with
    /// `n_servers` servers.
    pub fn new(n_clients: usize, n_servers: usize) -> Self {
        Self {
            n_servers,
            inner: Mutex::new(Inner {
                clients: vec![None; n_clients],
                servers: Vec::new(),
            }),
        }
    }

    /// Publishes a client's output: its ciphertext, its commitment and its
    /// sealed openings. A client's first post counts.
    ///
    /// # Panics
    ///
    /// If the client's id is not one of the bulletin's client slots.
    pub fn publish_client(&self, output: ClientOutput) {
        let mut inner = self.inner.lock().unwrap();
        let slot = inner
            .clients
            .get_mut(output.client_id().get() as usize)
            .expect("the client id should be one of the bulletin's client slots");
        if slot.is_none() {
            *slot = Some(output);
        }
    }

    /// Publishes a server's entry.
    pub fn publish_server(&self, p: ServerBulletinEntry) {
        self.inner.lock().unwrap().servers.push(p);
    }

    /// Every client's post, in client order.
    pub fn clients(&self) -> Vec<ClientOutput> {
        self.inner
            .lock()
            .unwrap()
            .clients
            .iter()
            .flatten()
            .cloned()
            .collect()
    }

    /// Every server's entry, in the order they were published.
    pub fn servers(&self) -> Vec<ServerBulletinEntry> {
        self.inner.lock().unwrap().servers.clone()
    }

    /// Whether a post is complete: it has a sealed opening for every server.
    /// The ciphertext and the commitment are part of every post.
    fn complete(&self, output: &ClientOutput) -> bool {
        (0..self.n_servers as u32).all(|i| {
            output
                .sealed_openings()
                .iter()
                .any(|(server, _)| server.get() == i)
        })
    }

    /// The clients whose posts are complete, the paper's `I`.
    pub fn complete_clients(&self) -> Vec<ClientId> {
        let inner = self.inner.lock().unwrap();
        inner
            .clients
            .iter()
            .flatten()
            .filter(|output| self.complete(output))
            .map(ClientOutput::client_id)
            .collect()
    }

    /// What `server` downloads: for every client slot, the commitment and
    /// the opening sealed for `server` if the post is complete, as
    /// [`Server::run`](crate::protocol::server::Server::run) takes them.
    ///
    /// # Panics
    ///
    /// If `server` is not one of the bulletin's servers.
    pub fn server_view(&self, server: ServerId) -> Vec<Option<ServerInput<Vec<u8>>>> {
        assert!(
            (server.get() as usize) < self.n_servers,
            "the server id should be one of the bulletin's servers"
        );
        let inner = self.inner.lock().unwrap();
        inner
            .clients
            .iter()
            .map(|slot| {
                let output = slot.as_ref().filter(|output| self.complete(output))?;
                let (_, sealed) = output
                    .sealed_openings()
                    .iter()
                    .find(|(s, _)| *s == server)?;
                Some(ServerInput {
                    commitment: output.commitment().to_vec(),
                    sealed_opening: sealed.clone(),
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chipmunk_code::HVCPoly;
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    #[test]
    fn client_bulletin_entry_round_trip() {
        let mut rng = ChaCha20Rng::from_seed([3u8; 32]);
        for mu_kahe in [1usize, 2, 4] {
            let ctxt: Vec<KahePoly> = (0..mu_kahe)
                .map(|_| KahePoly::rand_poly(&mut rng))
                .collect();
            let entry = ClientBulletinEntry {
                ctxt,
                comm: Commitment {
                    root: HVCPoly::rand_poly(&mut rng),
                },
            };
            let (ciphertext, commitment) = entry.to_parts();
            assert_eq!(ciphertext.len(), ciphertext_len(mu_kahe));
            let parse = ClientBulletinEntry::try_from_parts;
            let back = parse(mu_kahe, &ciphertext, &commitment).unwrap();
            assert_eq!(back.ctxt, entry.ctxt);
            assert_eq!(back.comm.root, entry.comm.root);
            assert!(parse(mu_kahe, &ciphertext[1..], &commitment).is_none());
            assert!(parse(mu_kahe, &ciphertext, &commitment[1..]).is_none());
            assert!(parse(mu_kahe + 1, &ciphertext, &commitment).is_none());
            assert!(parse(mu_kahe - 1, &ciphertext, &commitment).is_none());
        }
    }

    /// Honest posts for a round with `n_servers` servers: called with a
    /// client's index, it gives that client's post, sending cover.
    fn poster(seed: u8, n_servers: u32) -> impl FnMut(u32) -> ClientOutput {
        use crate::protocol::client::Client;
        use crate::protocol::{setup_one_poly, SessionId};
        let mut rng = ChaCha20Rng::from_seed([seed; 32]);
        let pp = setup_one_poly(&mut rng, n_servers as usize);
        let servers: Vec<_> = (0..n_servers)
            .map(|i| {
                (
                    ServerId(i),
                    crate::pke::PrivateKey::generate(&mut rng).public(),
                )
            })
            .collect();
        move |client| {
            Client::new(
                &mut rng,
                &pp,
                &SessionId([1; 32]),
                ClientId(client),
                &servers,
            )
            .finalize(&mut rng, None)
            .unwrap()
        }
    }

    #[test]
    fn in_memory_bulletin_keeps_what_is_published() {
        let outputs: Vec<ClientOutput> = (0..2).map(poster(8, 3)).collect();

        let bulletin = InMemoryBulletin::new(3, 3);
        for output in &outputs {
            bulletin.publish_client(output.clone());
        }
        let got = bulletin.clients();
        assert_eq!(got.len(), outputs.len());
        for (got, want) in got.iter().zip(&outputs) {
            assert_eq!(got.client_id(), want.client_id());
            assert_eq!(got.ciphertext(), want.ciphertext());
            assert_eq!(got.commitment(), want.commitment());
            assert_eq!(got.sealed_openings(), want.sealed_openings());
        }
        assert_eq!(bulletin.complete_clients(), vec![ClientId(0), ClientId(1)]);
        assert!(bulletin.servers().is_empty());

        // a server sees both posts, and nothing in the empty slot
        let inputs = bulletin.server_view(ServerId(1));
        assert_eq!(inputs.len(), 3);
        for (input, want) in inputs.iter().zip(&outputs) {
            let input = input.as_ref().expect("the post should be complete");
            assert_eq!(input.commitment, want.commitment());
            assert_eq!(input.sealed_opening, want.sealed_openings()[1].1.as_slice());
        }
        assert!(inputs[2].is_none());
    }

    /// A post that lacks a server's sealed opening is incomplete, so no server
    /// sees it, and a client's second post doesn't replace its first.
    #[test]
    fn incomplete_post_is_left_out_and_first_post_counts() {
        let mut post = poster(9, 3);
        let first = post(0);
        let second = post(0);
        let incomplete = post(1).without_opening(ServerId(2));

        let bulletin = InMemoryBulletin::new(2, 3);
        bulletin.publish_client(first.clone());
        bulletin.publish_client(second);
        bulletin.publish_client(incomplete);
        assert_eq!(bulletin.complete_clients(), vec![ClientId(0)]);
        for server in 0..3 {
            let inputs = bulletin.server_view(ServerId(server));
            assert_eq!(
                inputs[0]
                    .as_ref()
                    .expect("the first post should be complete")
                    .commitment,
                first.commitment()
            );
            assert!(inputs[1].is_none());
        }
    }

    #[test]
    #[should_panic(expected = "the client id should be one of the bulletin's client slots")]
    fn post_outside_the_client_slots_panics() {
        let output = poster(10, 1)(1);
        InMemoryBulletin::new(1, 1).publish_client(output);
    }

    #[test]
    #[should_panic(expected = "the server id should be one of the bulletin's servers")]
    fn view_of_an_unknown_server_panics() {
        InMemoryBulletin::new(1, 2).server_view(ServerId(2));
    }

    #[test]
    fn ciphertext_is_its_ring_elements_packed_one_after_the_other() {
        let mut rng = ChaCha20Rng::from_seed([4u8; 32]);
        let ctxt: Vec<KahePoly> = (0..5).map(|_| KahePoly::rand_poly(&mut rng)).collect();
        let mut serial = Vec::new();
        for p in &ctxt {
            pack_poly64(p.coeffs(), KAHE_MODULUS, &mut serial);
        }
        assert_eq!(ciphertext_to_bytes(&ctxt), serial);
    }

    fn rand_entry(rng: &mut ChaCha20Rng, mu: usize) -> ClientBulletinEntry {
        ClientBulletinEntry {
            ctxt: (0..mu).map(|_| KahePoly::rand_poly(rng)).collect(),
            comm: Commitment {
                root: HVCPoly::rand_poly(rng),
            },
        }
    }

    fn reference_sum(entries: &[ClientBulletinEntry]) -> (Vec<KahePoly>, Commitment) {
        let ctxts: Vec<&[KahePoly]> = entries.iter().map(|e| e.ctxt.as_slice()).collect();
        let comms: Vec<&Commitment> = entries.iter().map(|e| &e.comm).collect();
        (
            crate::kahe::Kahe::agg_ctxt_refs(&ctxts),
            crate::cs::HidingMerkleCommitment::sum_commitment_refs(&comms),
        )
    }

    /// Adding posts from their bytes, adding them parsed, and merging partial
    /// sums in either order all give the sum of the parsed posts.
    #[test]
    fn post_sum_from_bytes_parsed_and_merged_agree() {
        let mut rng = ChaCha20Rng::from_seed([5u8; 32]);
        let entries: Vec<_> = (0..5).map(|_| rand_entry(&mut rng, 3)).collect();
        let (want_ctxt, want_comm) = reference_sum(&entries);

        let mut bytes = PostSum::new(3);
        let mut parsed = PostSum::new(3);
        for e in &entries {
            let (ciphertext, commitment) = e.to_parts();
            bytes.add(&ciphertext, &commitment).unwrap();
            parsed.add_entry(e).unwrap();
        }
        let mut front = PostSum::new(3);
        let mut back = PostSum::new(3);
        for (i, e) in entries.iter().enumerate() {
            let half = if i < 2 { &mut front } else { &mut back };
            let (ciphertext, commitment) = e.to_parts();
            half.add(&ciphertext, &commitment).unwrap();
        }
        let mut merged_ab = front.clone();
        merged_ab.merge(back.clone());
        let mut merged_ba = back;
        merged_ba.merge(front);
        let mut with_empty = PostSum::new(3);
        with_empty.merge(merged_ab.clone());
        with_empty.merge(PostSum::new(3));

        for sum in [bytes, parsed, merged_ab, merged_ba, with_empty] {
            assert_eq!(sum.posts, 5);
            let (ctxt, comm) = sum.finish();
            assert_eq!(ctxt, want_ctxt);
            assert_eq!(comm.root, want_comm.root);
        }
    }

    /// An empty sum is μ zero ring elements and the zero commitment.
    #[test]
    fn empty_post_sum_is_zero() {
        let (ctxt, comm) = PostSum::new(2).finish();
        assert_eq!(ctxt, vec![KahePoly::default(); 2]);
        assert!(comm.root.coeffs().iter().all(|&c| c == 0));
    }

    /// A post that cannot be added is reported and leaves the sum unchanged.
    #[test]
    fn post_sum_rejects_bad_posts_and_stays_unchanged() {
        let mut rng = ChaCha20Rng::from_seed([6u8; 32]);
        let good = rand_entry(&mut rng, 2);
        let mut sum = PostSum::new(2);
        let (ciphertext, commitment) = good.to_parts();
        sum.add(&ciphertext, &commitment).unwrap();
        let (want_ctxt, want_comm) = sum.clone().finish();

        let longer = rand_entry(&mut rng, 3);
        let mut extended = commitment.clone();
        extended.push(0);
        for (ciphertext, commitment, why) in [
            (
                &ciphertext[..],
                &commitment[..commitment.len() - 1],
                PostError::Malformed,
            ),
            (&ciphertext[..], &extended[..], PostError::Malformed),
            (
                &ciphertext[1..],
                &commitment[..],
                PostError::WrongCiphertextLength,
            ),
            (
                &longer.to_parts().0[..],
                &commitment[..],
                PostError::WrongCiphertextLength,
            ),
        ] {
            assert_eq!(sum.add(ciphertext, commitment), Err(why));
        }
        // A ciphertext field above q - 1, in the second polynomial, after the
        // first has been added: all ones in the 46 bits of its coefficient 5.
        let mut non_canonical = ciphertext.clone();
        let bits = 8 * poly_packed_len64(KAHE_MODULUS) / POLY_N;
        let at = 8 * poly_packed_len64(KAHE_MODULUS) + 5 * bits;
        for k in at..at + bits {
            non_canonical[k / 8] |= 1 << (k % 8);
        }
        assert_eq!(
            sum.add(&non_canonical, &commitment),
            Err(PostError::Malformed)
        );
        assert_eq!(
            sum.add_entry(&longer),
            Err(PostError::WrongCiphertextLength)
        );

        assert_eq!(sum.posts, 1);
        let (ctxt, comm) = sum.finish();
        assert_eq!(ctxt, want_ctxt);
        assert_eq!(comm.root, want_comm.root);
    }
}
