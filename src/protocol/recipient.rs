//! The recipient: from the complete posts and the servers' entries to the
//! round's messages.

use rayon::prelude::*;

use crate::cs::{AggregatedOpening, Commitment, Cs, HidingMerkleCommitment};
use crate::kahe::{Ciphertext, Kahe, KaheScheme};
use crate::{CsPoly, KahePoly};

use super::key_share::recover_key;
use super::{ClientId, DecodeError, PostFault, ProtocolParams, ServerId, SessionId};

/// What the recipient takes from a complete client post: the ciphertext and
/// the commitment, as wire bytes.
///
/// `B` holds the bytes: owned buffers (`Vec<u8>`) or slices of a larger
/// receive buffer (`&[u8]`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RecipientInput<B> {
    /// The client's KAHE ciphertext.
    pub ciphertext: B,
    /// The client's commitment to its key shares.
    pub commitment: B,
}

/// Why a server's entry is left out.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum EntryFault {
    /// The entry doesn't parse as an aggregated opening.
    #[error("the entry does not parse as an aggregated opening")]
    MalformedOpening,
    /// The entry is not an opening of the summed commitments at its
    /// server's position.
    #[error("the entry does not open the summed commitments at the server's position")]
    InvalidOpening,
}

/// A server's entry that is left out, and why. Unlike the server's
/// [`ServerError::BadClientPost`], anyone can check this: the entry and the
/// commitments are public.
///
/// [`ServerError::BadClientPost`]: super::server::ServerError::BadClientPost
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
#[error("the entry of {server} is left out")]
pub struct BadServerEntry {
    /// The server that published the entry.
    pub server: ServerId,
    /// What is wrong with the entry.
    #[source]
    pub reason: EntryFault,
}

/// The recipient's output: the round's messages and the server entries that
/// were left out.
#[derive(Clone, Debug)]
pub struct RecipientOutput {
    messages: Vec<Vec<u8>>,
    bad_entries: Vec<BadServerEntry>,
    complete_posts: usize,
}

impl RecipientOutput {
    /// The round's messages, sorted, so that their order doesn't reveal who
    /// sent which.
    pub fn messages(&self) -> &[Vec<u8>] {
        &self.messages
    }

    /// The server entries that were left out, in server order.
    pub fn bad_entries(&self) -> &[BadServerEntry] {
        &self.bad_entries
    }

    /// How many complete posts the round summed: the anonymity set of its
    /// messages.
    pub fn complete_posts(&self) -> usize {
        self.complete_posts
    }

    /// The messages, without copying them.
    pub fn into_messages(self) -> Vec<Vec<u8>> {
        self.messages
    }
}

/// Why the recipient's round fails.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum RecipientError {
    /// More client slots than the parameters support.
    #[error("{got} client slots, but a round takes at most {max}")]
    TooManyClients {
        /// The number of slots given.
        got: usize,
        /// The most clients a round takes.
        max: usize,
    },
    /// More server slots than the parameters have servers.
    #[error("{got} server slots, but there are {max} servers")]
    TooManyServers {
        /// The number of slots given.
        got: usize,
        /// The number of servers.
        max: usize,
    },
    /// A complete post that doesn't parse. Unlike the server's
    /// [`ServerError::BadClientPost`], anyone can check this: the ciphertexts
    /// and commitments are public. The honest servers publish nothing for
    /// such a round if the commitment is the fault.
    ///
    /// [`ServerError::BadClientPost`]: super::server::ServerError::BadClientPost
    #[error("the post of {client} has a fault")]
    BadClientPost {
        /// The client whose post has the fault.
        client: ClientId,
        /// What is wrong with the post.
        #[source]
        reason: PostFault,
    },
    /// Fewer valid entries than the threshold. The error has no `source`:
    /// the reasons are in `bad_entries`, one per entry left out.
    #[error(
        "{valid} valid entries, but the threshold is {need} ({} left out)",
        .bad_entries.len()
    )]
    NotEnoughServers {
        /// The number of valid entries.
        valid: usize,
        /// The threshold `t`.
        need: usize,
        /// The entries that were left out, in server order.
        bad_entries: Vec<BadServerEntry>,
    },
    /// The round's plaintext doesn't decode, or holds more messages than
    /// there are complete posts.
    #[error("the round's plaintext does not decode")]
    Decode(#[source] DecodeError),
}

/// The round's plaintext, before decoding, and what the recipient found on
/// the way.
pub(crate) struct Decrypted {
    pub(crate) plaintext: Vec<KahePoly>,
    pub(crate) bad_entries: Vec<BadServerEntry>,
    pub(crate) complete_posts: usize,
}

/// The recipient. It holds the parameters and runs one round per
/// [`Self::run`].
pub struct Recipient<'a> {
    pp: &'a ProtocolParams,
}

impl<'a> Recipient<'a> {
    /// The recipient for the rounds of `pp`.
    pub fn new(pp: &'a ProtocolParams) -> Self {
        Self { pp }
    }

    /// The recipient's round: the round's messages, sorted.
    ///
    /// `posts[j]` is client `j`'s post if that post is complete, and `None`
    /// otherwise, by the same rule as for the servers
    /// ([`Server::run`](super::server::Server::run)). `entries[i]` is server
    /// `i`'s entry if it published one, and `None` otherwise.
    ///
    /// The recipient sums the complete posts and checks every entry against
    /// the summed commitments at its server's position, as a sum over the
    /// complete posts, which is how
    /// [`Server::run`](super::server::Server::run) packs it. It recovers the
    /// summed key from the first `t` valid entries, by server id, decrypts
    /// the summed ciphertexts and decodes them. The plaintext may hold fewer
    /// messages than there are complete posts, since a client may send cover
    /// traffic, but not more. Entries that don't parse or don't verify are
    /// left out and reported in [`RecipientOutput::bad_entries`]; missing
    /// entries are not, since an honest server publishes nothing if a post is
    /// faulty.
    ///
    /// # Errors
    ///
    /// [`RecipientError::TooManyClients`] or
    /// [`RecipientError::TooManyServers`] if there are more slots than the
    /// parameters support; [`RecipientError::BadClientPost`] naming one
    /// client whose post doesn't parse if there is any;
    /// [`RecipientError::NotEnoughServers`], with the entries left out, if
    /// fewer than `t` entries are valid; and [`RecipientError::Decode`] if
    /// the plaintext doesn't decode.
    pub fn run<B, E>(
        &self,
        sid: &SessionId,
        posts: &[Option<RecipientInput<B>>],
        entries: &[Option<E>],
    ) -> Result<RecipientOutput, RecipientError>
    where
        B: AsRef<[u8]> + Sync,
        E: AsRef<[u8]> + Sync,
    {
        let decrypted = self.run_to_plaintext(posts, entries)?;
        let messages = self
            .pp
            .decode_messages(sid, &decrypted.plaintext, decrypted.complete_posts)
            .map_err(RecipientError::Decode)?;
        Ok(RecipientOutput {
            messages,
            bad_entries: decrypted.bad_entries,
            complete_posts: decrypted.complete_posts,
        })
    }

    /// [`Self::run`] up to the plaintext, without decoding it.
    pub(crate) fn run_to_plaintext<B, E>(
        &self,
        posts: &[Option<RecipientInput<B>>],
        entries: &[Option<E>],
    ) -> Result<Decrypted, RecipientError>
    where
        B: AsRef<[u8]> + Sync,
        E: AsRef<[u8]> + Sync,
    {
        let pp = self.pp;
        if posts.len() > pp.max_clients {
            return Err(RecipientError::TooManyClients {
                got: posts.len(),
                max: pp.max_clients,
            });
        }
        if entries.len() > pp.n_servers() {
            return Err(RecipientError::TooManyServers {
                got: entries.len(),
                max: pp.n_servers(),
            });
        }
        let complete: Vec<(ClientId, &RecipientInput<B>)> = posts
            .iter()
            .enumerate()
            .filter_map(|(j, post)| Some((ClientId(j as u32), post.as_ref()?)))
            .collect();
        let ciphertexts: Vec<&[u8]> = complete
            .iter()
            .map(|(_, p)| p.ciphertext.as_ref())
            .collect();
        let commitments: Vec<&[u8]> = complete
            .iter()
            .map(|(_, p)| p.commitment.as_ref())
            .collect();
        let bad_post = |i: usize, reason| RecipientError::BadClientPost {
            client: complete[i].0,
            reason,
        };
        // the commitments first: summing them costs less than the ciphertexts
        let commitment = Commitment::sum_from_bytes(&commitments)
            .map_err(|(i, _)| bad_post(i, PostFault::MalformedCommitment))?;
        let ciphertext = Ciphertext::sum_from_bytes(&pp.kahe, &ciphertexts)
            .map_err(|(i, _)| bad_post(i, PostFault::MalformedCiphertext))?;
        let complete_posts = complete.len();

        let checked: Vec<Result<(ServerId, CsPoly), BadServerEntry>> = entries
            .par_iter()
            .enumerate()
            .filter_map(|(i, entry)| entry.as_ref().map(|entry| (ServerId(i as u32), entry)))
            .map(|(server, entry)| {
                check_entry(pp, &commitment, server, complete_posts, entry.as_ref())
                    .map(|share| (server, share))
                    .map_err(|reason| BadServerEntry { server, reason })
            })
            .collect();
        let mut shares = Vec::with_capacity(checked.len());
        let mut bad_entries = Vec::new();
        for result in checked {
            match result {
                Ok((server, share)) => shares.push((server.0 as usize, share)),
                Err(bad) => bad_entries.push(bad),
            }
        }
        let t = pp.shamir.t;
        if shares.len() < t {
            return Err(RecipientError::NotEnoughServers {
                valid: shares.len(),
                need: t,
                bad_entries,
            });
        }
        let key = recover_key(pp, &shares);
        Ok(Decrypted {
            plaintext: Kahe::dec(&pp.kahe, &ciphertext, &key),
            bad_entries,
            complete_posts,
        })
    }
}

/// The share `server`'s entry, parsed as a sum over `clients` complete
/// posts, opens the summed commitments to at that server's position.
fn check_entry(
    pp: &ProtocolParams,
    commitment: &Commitment,
    server: ServerId,
    clients: usize,
    entry: &[u8],
) -> Result<CsPoly, EntryFault> {
    let opening = AggregatedOpening::from_bytes(&pp.cs, clients, entry)
        .map_err(|_| EntryFault::MalformedOpening)?;
    HidingMerkleCommitment::verify(&pp.cs, commitment, server.0 as usize, &opening)
        .map(|share| share[0])
        .ok_or(EntryFault::InvalidOpening)
}
