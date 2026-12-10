//! Public bulletin (in-memory v1).

use std::sync::Mutex;

use crate::protocol::recipient::RecipientInput;
use crate::protocol::server::ServerInput;
use crate::protocol::{ClientId, ServerId};

/// A bulletin for a round of `n_clients` client slots and `n_servers`
/// servers, kept in memory: a stand-in for tests and the demo, with no
/// persistence, ordering or authentication. The posting phase has no end
/// here, so every party has to take its view after the last post.
pub struct InMemoryBulletin {
    n_servers: usize,
    inner: Mutex<Inner>,
}

struct Inner {
    /// Only complete posts: each has exactly one sealed opening per server.
    posts: Vec<Option<Post>>,
    entries: Vec<Option<Vec<u8>>>,
}

/// A client's post, as wire bytes.
#[derive(Clone)]
struct Post {
    ciphertext: Vec<u8>,
    commitment: Vec<u8>,
    sealed_openings: Vec<Vec<u8>>,
}

impl InMemoryBulletin {
    /// An empty bulletin with `n_clients` client slots, for a round with
    /// `n_servers` servers.
    pub fn new(n_clients: usize, n_servers: usize) -> Self {
        Self {
            n_servers,
            inner: Mutex::new(Inner {
                posts: vec![None; n_clients],
                entries: vec![None; n_servers],
            }),
        }
    }

    /// Publishes `client`'s post: its ciphertext, its commitment and its
    /// sealed openings, server `i`'s at index `i`, as
    /// [`ClientOutput::into_parts`] gives them. A client's first complete post
    /// counts: a post is complete if it has exactly one sealed opening per
    /// server, and an incomplete one is dropped and leaves the slot free.
    /// Completeness depends only on the sealed openings: the ciphertext and
    /// the commitment are part of every post and aren't checked here.
    ///
    /// # Panics
    ///
    /// If `client` is not one of the bulletin's client slots.
    ///
    /// [`ClientOutput::into_parts`]: crate::protocol::client::ClientOutput::into_parts
    pub fn publish_post(
        &self,
        client: ClientId,
        ciphertext: Vec<u8>,
        commitment: Vec<u8>,
        sealed_openings: Vec<Vec<u8>>,
    ) {
        let mut inner = self.inner.lock().unwrap();
        let slot = inner
            .posts
            .get_mut(client.get() as usize)
            .expect("the client id should be one of the bulletin's client slots");
        if slot.is_none() && sealed_openings.len() == self.n_servers {
            *slot = Some(Post {
                ciphertext,
                commitment,
                sealed_openings,
            });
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
    pub fn publish_entry(&self, server: ServerId, entry: Vec<u8>) {
        let mut inner = self.inner.lock().unwrap();
        let slot = inner
            .entries
            .get_mut(server.get() as usize)
            .expect("the server id should be one of the bulletin's servers");
        if slot.is_none() {
            *slot = Some(entry);
        }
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
            .posts
            .iter()
            .map(|slot| {
                let post = slot.as_ref()?;
                Some(ServerInput {
                    commitment: post.commitment.clone(),
                    sealed_opening: post.sealed_openings[server.get() as usize].clone(),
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
            .posts
            .iter()
            .map(|slot| {
                let post = slot.as_ref()?;
                Some(RecipientInput {
                    ciphertext: post.ciphertext.clone(),
                    commitment: post.commitment.clone(),
                })
            })
            .collect()
    }

    /// What the recipient downloads of the entries: for every server, its
    /// entry if it published one, as [`Recipient::run`] takes them.
    ///
    /// [`Recipient::run`]: crate::protocol::recipient::Recipient::run
    pub fn entries(&self) -> Vec<Option<Vec<u8>>> {
        self.inner.lock().unwrap().entries.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::e2e::publish;
    use crate::protocol::client::ClientOutput;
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
            .map(|_| crate::pke::PrivateKey::generate(&mut rng).public())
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

    /// The recipient and every server see the complete posts in their
    /// clients' slots, each its part, and nothing in an empty slot.
    #[test]
    fn views_show_each_party_its_part_of_the_posts() {
        let outputs: Vec<ClientOutput> = (0..2).map(poster(8, 3)).collect();

        let bulletin = InMemoryBulletin::new(3, 3);
        for output in &outputs {
            publish(&bulletin, output.clone());
        }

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

        // every server sees both posts with the opening sealed for it, and
        // nothing in the empty slot
        for server in 0..3 {
            let inputs = bulletin.server_view(ServerId(server));
            assert_eq!(inputs.len(), 3);
            for (input, want) in inputs.iter().zip(&outputs) {
                let input = input.as_ref().expect("the post should be complete");
                assert_eq!(input.commitment, want.commitment());
                assert_eq!(
                    input.sealed_opening,
                    want.sealed_openings()[server as usize]
                );
            }
            assert!(inputs[2].is_none());
        }
    }

    /// A post that lacks a server's sealed opening, or has one too many, is
    /// incomplete, so neither the servers nor the recipient see it, and a
    /// client's second post doesn't replace its first. An incomplete post
    /// leaves the slot free for a complete one.
    #[test]
    fn incomplete_post_is_left_out_and_first_post_counts() {
        let mut post = poster(9, 3);
        let first = post(0);
        let second = post(0);
        let incomplete = post(1).without_an_opening();
        let (ciphertext, commitment, mut one_too_many) = post(1).into_parts();
        one_too_many.push(one_too_many[0].clone());
        let complete = post(1);

        let bulletin = InMemoryBulletin::new(2, 3);
        publish(&bulletin, first.clone());
        publish(&bulletin, second);
        publish(&bulletin, incomplete);
        bulletin.publish_post(ClientId(1), ciphertext, commitment, one_too_many);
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

        publish(&bulletin, complete.clone());
        for server in 0..3 {
            let inputs = bulletin.server_view(ServerId(server));
            assert_eq!(
                inputs[1]
                    .as_ref()
                    .expect("the complete post should take the free slot")
                    .sealed_opening,
                complete.sealed_openings()[server as usize]
            );
        }
        assert_eq!(
            bulletin.recipient_view()[1]
                .as_ref()
                .expect("the complete post should take the free slot")
                .ciphertext,
            complete.ciphertext()
        );
    }

    /// The recipient sees each server's first entry in that server's slot.
    #[test]
    fn server_entries_go_to_their_slots_and_the_first_counts() {
        let bulletin = InMemoryBulletin::new(1, 3);
        bulletin.publish_entry(ServerId(2), vec![2]);
        bulletin.publish_entry(ServerId(0), vec![0]);
        bulletin.publish_entry(ServerId(2), vec![3]);
        assert_eq!(bulletin.entries(), vec![Some(vec![0]), None, Some(vec![2])]);
    }

    #[test]
    #[should_panic(expected = "the server id should be one of the bulletin's servers")]
    fn entry_of_an_unknown_server_panics() {
        InMemoryBulletin::new(1, 2).publish_entry(ServerId(2), Vec::new());
    }

    #[test]
    #[should_panic(expected = "the client id should be one of the bulletin's client slots")]
    fn post_outside_the_client_slots_panics() {
        InMemoryBulletin::new(1, 1).publish_post(ClientId(1), Vec::new(), Vec::new(), Vec::new());
    }

    #[test]
    #[should_panic(expected = "the server id should be one of the bulletin's servers")]
    fn view_of_an_unknown_server_panics() {
        InMemoryBulletin::new(1, 2).server_view(ServerId(2));
    }
}
