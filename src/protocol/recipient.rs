//! The recipient: from the complete posts and the servers' entries to the
//! round's messages.

use rayon::prelude::*;

use crate::bulletin::ciphertext_len;
use crate::cs::{add_unpacked_poly64, AggregatedOpening, Commitment, Cs, HidingMerkleCommitment};
use crate::hvc_sum::reduce_hvc_sum;
use crate::kahe::{lift_cs_to_kahe, Kahe, KaheAggKey, KaheScheme};
use crate::rings::center_i32;
use crate::sss::ShamirSharing;
use crate::{CsPoly, KahePoly, KAHE_MODULUS, N};
use chipmunk_code::HVC_MODULUS;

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
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EntryFault {
    /// The entry doesn't parse as an aggregated opening.
    MalformedOpening,
    /// The entry is not an opening of the summed commitments at its
    /// server's position.
    InvalidOpening,
}

/// A server's entry that is left out, and why. Unlike the server's
/// [`ServerError::BadClientPost`], anyone can check this: the entry and the
/// commitments are public.
///
/// [`ServerError::BadClientPost`]: super::server::ServerError::BadClientPost
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BadServerEntry {
    /// The server that published the entry.
    pub server: ServerId,
    /// What is wrong with the entry.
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
#[derive(Debug, PartialEq)]
pub enum RecipientError {
    /// More client slots than the parameters support.
    TooManyClients {
        /// The number of slots given.
        got: usize,
        /// The most clients a round takes.
        max: usize,
    },
    /// More server slots than the parameters have servers.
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
    BadClientPost {
        /// The client whose post has the fault.
        client: ClientId,
        /// What is wrong with the post.
        reason: PostFault,
    },
    /// Fewer valid entries than the threshold.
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
    Decode(DecodeError),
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
        let mu = pp.kahe.mu_kahe;
        let sum = posts
            .par_iter()
            .enumerate()
            .filter_map(|(j, post)| post.as_ref().map(|post| (ClientId(j as u32), post)))
            .try_fold(
                || PostSum::new(mu),
                |sum, (client, post)| {
                    sum.add(post.ciphertext.as_ref(), post.commitment.as_ref())
                        .map_err(|reason| RecipientError::BadClientPost { client, reason })
                },
            )
            .try_reduce(
                || PostSum::new(mu),
                |mut a, b| {
                    a.merge(b);
                    Ok(a)
                },
            )?;
        let (ciphertext, commitment) = sum.finish();
        let complete_posts = posts.iter().flatten().count();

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
        let key = ShamirSharing::recover(&pp.shamir, &shares)
            .expect("the shares of t distinct servers should give a key");
        let key = KaheAggKey::from_component(lift_cs_to_kahe(&key));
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

/// Most posts one [`PostSum`] takes: every coefficient added is below
/// `4q + 2` in absolute value, and the sums must stay in `i64`.
const MAX_POSTS: usize = (i64::MAX / (4 * KAHE_MODULUS + 2)) as usize;

/// A running sum of client posts, ciphertexts and commitments alike. Both are
/// added unreduced and reduced once, in [`PostSum::finish`]. Posts are added
/// from their wire bytes, without building their polynomials
/// ([`PostSum::add`]), which consumes the sum, so that a sum a post could
/// not be added to is dropped. Sums over disjoint sets of posts combine with
/// [`PostSum::merge`], in any order.
#[derive(Clone)]
pub(crate) struct PostSum {
    mu: usize,
    /// Empty until the first post, so an unused sum costs nothing.
    ctxt: Vec<[i64; N]>,
    comm: Vec<i64>,
    posts: usize,
}

impl PostSum {
    /// An empty sum of posts whose ciphertexts have `mu` ring elements.
    pub(crate) fn new(mu: usize) -> Self {
        Self {
            mu,
            ctxt: Vec::new(),
            comm: Vec::new(),
            posts: 0,
        }
    }

    /// The sum with a post added, given as the wire bytes of its ciphertext
    /// and commitment. The ciphertext is unpacked straight into the sum.
    pub(crate) fn add(mut self, ciphertext: &[u8], commitment: &[u8]) -> Result<Self, PostFault> {
        if ciphertext.len() != ciphertext_len(self.mu) {
            return Err(PostFault::MalformedCiphertext);
        }
        let comm = Commitment::from_bytes(commitment).ok_or(PostFault::MalformedCommitment)?;
        self.start_post();
        let mut start = 0;
        for acc in &mut self.ctxt {
            start = add_unpacked_poly64(ciphertext, start, KAHE_MODULUS, acc)
                .ok_or(PostFault::MalformedCiphertext)?;
        }
        self.add_commitment(&comm);
        Ok(self)
    }

    /// Add a sum over other posts into this one.
    pub(crate) fn merge(&mut self, other: PostSum) {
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
    pub(crate) fn finish(self) -> (Vec<KahePoly>, Commitment) {
        if self.posts == 0 {
            return (
                vec![KahePoly::default(); self.mu],
                Commitment {
                    root: reduce_hvc_sum([0; N]),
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
        let comm: [i64; N] = self
            .comm
            .try_into()
            .expect("the sum should have N coefficients");
        (
            ctxt,
            Commitment {
                root: reduce_hvc_sum(comm),
            },
        )
    }

    fn start_post(&mut self) {
        if self.posts == 0 {
            self.ctxt = vec![[0; N]; self.mu];
            self.comm = vec![0; N];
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bulletin::ciphertext_to_bytes;
    use crate::cs::poly_packed_len64;
    use chipmunk_code::HVCPoly;
    use rand::SeedableRng;
    use rand_chacha::ChaCha20Rng;

    /// A random ciphertext of `mu` ring elements and a random commitment.
    fn rand_post(rng: &mut ChaCha20Rng, mu: usize) -> (Vec<KahePoly>, Commitment) {
        let ctxt = (0..mu).map(|_| KahePoly::rand_poly(rng)).collect();
        let comm = Commitment {
            root: HVCPoly::rand_poly(rng),
        };
        (ctxt, comm)
    }

    fn bytes((ctxt, comm): &(Vec<KahePoly>, Commitment)) -> (Vec<u8>, Vec<u8>) {
        (ciphertext_to_bytes(ctxt), comm.to_bytes())
    }

    fn reference_sum(posts: &[(Vec<KahePoly>, Commitment)]) -> (Vec<KahePoly>, Commitment) {
        let mut ctxt = vec![KahePoly::default(); posts[0].0.len()];
        for (c, _) in posts {
            for (sum, &p) in ctxt.iter_mut().zip(c) {
                *sum += p;
            }
        }
        for p in &mut ctxt {
            p.center();
        }
        let comms: Vec<&Commitment> = posts.iter().map(|(_, comm)| comm).collect();
        (
            ctxt,
            crate::cs::HidingMerkleCommitment::sum_commitment_refs(&comms),
        )
    }

    /// Adding posts from their bytes, and merging partial sums in either
    /// order, all give the sum of the posts.
    #[test]
    fn post_sum_from_bytes_and_merged_agree() {
        let mut rng = ChaCha20Rng::from_seed([5u8; 32]);
        let posts: Vec<_> = (0..5).map(|_| rand_post(&mut rng, 3)).collect();
        let (want_ctxt, want_comm) = reference_sum(&posts);

        let add = |sum: PostSum, post| {
            let (ciphertext, commitment) = bytes(post);
            sum.add(&ciphertext, &commitment).unwrap()
        };
        let all = posts.iter().fold(PostSum::new(3), add);
        let front = posts[..2].iter().fold(PostSum::new(3), add);
        let back = posts[2..].iter().fold(PostSum::new(3), add);
        let mut merged_ab = front.clone();
        merged_ab.merge(back.clone());
        let mut merged_ba = back;
        merged_ba.merge(front);
        let mut with_empty = PostSum::new(3);
        with_empty.merge(merged_ab.clone());
        with_empty.merge(PostSum::new(3));

        for sum in [all, merged_ab, merged_ba, with_empty] {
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

    /// A post that cannot be added is reported, after other posts too.
    #[test]
    fn post_sum_rejects_bad_posts() {
        let mut rng = ChaCha20Rng::from_seed([6u8; 32]);
        let (ciphertext, commitment) = bytes(&rand_post(&mut rng, 2));
        let sum = || {
            PostSum::new(2)
                .add(&ciphertext, &commitment)
                .expect("a valid post should be added")
        };

        let (longer, _) = bytes(&rand_post(&mut rng, 3));
        let mut extended = commitment.clone();
        extended.push(0);
        // A ciphertext field above q - 1, in the second polynomial, after the
        // first has been added: all ones in the 46 bits of its coefficient 5.
        let mut non_canonical = ciphertext.clone();
        let bits = 8 * poly_packed_len64(KAHE_MODULUS) / N;
        let at = 8 * poly_packed_len64(KAHE_MODULUS) + 5 * bits;
        for k in at..at + bits {
            non_canonical[k / 8] |= 1 << (k % 8);
        }
        for (ciphertext, commitment, why) in [
            (
                &ciphertext[..],
                &commitment[..commitment.len() - 1],
                PostFault::MalformedCommitment,
            ),
            (
                &ciphertext[..],
                &extended[..],
                PostFault::MalformedCommitment,
            ),
            (
                &ciphertext[1..],
                &commitment[..],
                PostFault::MalformedCiphertext,
            ),
            (&longer[..], &commitment[..], PostFault::MalformedCiphertext),
            (
                &non_canonical[..],
                &commitment[..],
                PostFault::MalformedCiphertext,
            ),
        ] {
            assert_eq!(sum().add(ciphertext, commitment).err(), Some(why));
        }
    }
}
