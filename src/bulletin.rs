//! Public bulletin (in-memory v1).

use std::sync::Mutex;

use rayon::prelude::*;

use crate::packing::{pack_poly64, poly_packed_len64};
use crate::protocol::client::ClientOutput;
use crate::protocol::recipient::RecipientInput;
use crate::protocol::server::ServerInput;
use crate::protocol::{ClientId, ServerId};
use crate::{KahePoly, KAHE_MODULUS};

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
    servers: Vec<Option<Vec<u8>>>,
}

impl InMemoryBulletin {
    /// An empty bulletin with `n_clients` client slots, for a round with
    /// `n_servers` servers.
    pub fn new(n_clients: usize, n_servers: usize) -> Self {
        Self {
            n_servers,
            inner: Mutex::new(Inner {
                clients: vec![None; n_clients],
                servers: vec![None; n_servers],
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

    /// Publishes `server`'s entry, as [`Server::run`] returns it. A server's
    /// first entry counts.
    ///
    /// # Panics
    ///
    /// If `server` is not one of the bulletin's servers.
    ///
    /// [`Server::run`]: crate::protocol::server::Server::run
    pub fn publish_server(&self, server: ServerId, entry: Vec<u8>) {
        let mut inner = self.inner.lock().unwrap();
        let slot = inner
            .servers
            .get_mut(server.get() as usize)
            .expect("the server id should be one of the bulletin's servers");
        if slot.is_none() {
            *slot = Some(entry);
        }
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

    /// What the recipient downloads of the posts: for every client slot, the
    /// ciphertext and the commitment if the post is complete, as
    /// [`Recipient::run`] takes them.
    ///
    /// [`Recipient::run`]: crate::protocol::recipient::Recipient::run
    pub fn recipient_view(&self) -> Vec<Option<RecipientInput<Vec<u8>>>> {
        let inner = self.inner.lock().unwrap();
        inner
            .clients
            .iter()
            .map(|slot| {
                let output = slot.as_ref().filter(|output| self.complete(output))?;
                Some(RecipientInput {
                    ciphertext: output.ciphertext().to_vec(),
                    commitment: output.commitment().to_vec(),
                })
            })
            .collect()
    }

    /// What the recipient downloads of the entries: for every server, its
    /// entry if it published one, as [`Recipient::run`] takes them.
    ///
    /// [`Recipient::run`]: crate::protocol::recipient::Recipient::run
    pub fn entries(&self) -> Vec<Option<Vec<u8>>> {
        self.inner.lock().unwrap().servers.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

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

        // the recipient sees both posts and no entries yet
        let posts = bulletin.recipient_view();
        assert_eq!(posts.len(), 3);
        for (post, want) in posts.iter().zip(&outputs) {
            let post = post.as_ref().expect("the post should be complete");
            assert_eq!(post.ciphertext, want.ciphertext());
            assert_eq!(post.commitment, want.commitment());
        }
        assert!(posts[2].is_none());
        assert_eq!(bulletin.entries(), vec![None, None, None]);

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

    /// A post that lacks a server's sealed opening is incomplete, so neither
    /// the servers nor the recipient see it, and a client's second post
    /// doesn't replace its first.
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
        let posts = bulletin.recipient_view();
        assert_eq!(
            posts[0]
                .as_ref()
                .expect("the first post should be complete")
                .ciphertext,
            first.ciphertext()
        );
        assert!(posts[1].is_none());
    }

    /// The recipient sees each server's first entry in that server's slot.
    #[test]
    fn server_entries_go_to_their_slots_and_the_first_counts() {
        let bulletin = InMemoryBulletin::new(1, 3);
        bulletin.publish_server(ServerId(2), vec![2]);
        bulletin.publish_server(ServerId(0), vec![0]);
        bulletin.publish_server(ServerId(2), vec![3]);
        assert_eq!(bulletin.entries(), vec![Some(vec![0]), None, Some(vec![2])]);
    }

    #[test]
    #[should_panic(expected = "the server id should be one of the bulletin's servers")]
    fn entry_of_an_unknown_server_panics() {
        InMemoryBulletin::new(1, 2).publish_server(ServerId(2), Vec::new());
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
}
