//! The server: from the complete posts to its entry as wire bytes.

use rand::{CryptoRng, Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use rayon::prelude::*;

use crate::cs::{
    aggregated_opening_pack_bounds, batch_capacity, batch_weights, Commitment, Cs,
    HidingMerkleCommitment, Opening, PackedOpening,
};
use crate::pke;

use super::{opening_aad, ClientId, PostFault, ProtocolParams, ServerId, SessionId};

/// What a server takes from a complete client post: the commitment and the
/// sealed opening addressed to it, as wire bytes.
///
/// `B` holds the bytes: owned buffers (`Vec<u8>`) or slices of a larger
/// receive buffer (`&[u8]`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ServerInput<B> {
    /// The client's commitment to its key shares.
    pub commitment: B,
    /// The opening the client sealed for this server.
    pub sealed_opening: B,
}

/// Why a server's round fails.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ServerError {
    /// More client slots than the parameters support.
    TooManyClients {
        /// The number of slots given.
        got: usize,
        /// The most clients a round takes.
        max: usize,
    },
    /// A complete post with a fault. The server publishes nothing for the
    /// round, as in the paper, and names the client, but other parties can't
    /// check the claim.
    BadClientPost {
        /// The client whose post has the fault.
        client: ClientId,
        /// What is wrong with the post.
        reason: PostFault,
    },
}

/// A server. It holds what lasts across rounds, the parameters, its id and its
/// key, and runs one round per [`Self::run`].
pub struct Server<'a> {
    pp: &'a ProtocolParams,
    server_id: ServerId,
    key: &'a pke::PrivateKey,
}

impl<'a> Server<'a> {
    /// The server with id `server_id` and private key `key`, for the rounds
    /// of `pp`.
    ///
    /// # Panics
    ///
    /// If `server_id` is not one of the servers of `pp`.
    pub fn new(pp: &'a ProtocolParams, server_id: ServerId, key: &'a pke::PrivateKey) -> Self {
        assert!(
            (server_id.0 as usize) < pp.n_servers(),
            "the server id should be one of the parameters' servers"
        );
        Self { pp, server_id, key }
    }

    /// The server's round: its entry for the bulletin, as wire bytes. The
    /// entry is the sum of the openings, the paper's `d_i`. The bulletin slot
    /// says which server published it; the position inside the entry has to
    /// match that slot.
    ///
    /// `posts[j]` is client `j`'s post if that post is complete, i.e., its
    /// ciphertext, its commitment and all its sealed openings are on the
    /// bulletin, and `None` otherwise. The set of complete posts is the
    /// paper's `I`: every honest server and the recipient have to see the same
    /// one, and every honest client's post has to be in it, which a consistent
    /// broadcast provides.
    ///
    /// For every complete post, the server unseals its opening and checks it
    /// against the client's commitment, and it sums the openings only if all
    /// of them pass. It checks them in a batch, with random weights from a
    /// generator it seeds from the operating system, so that no client can
    /// know them when it posts.
    ///
    /// A server runs once per session: `run` keeps no state, so whoever runs
    /// it has to record which sessions it answered, durably, before
    /// publishing the entry. Two entries for one session over different sets
    /// of posts differ by the key shares of the clients in one set but not
    /// the other, so `t` servers that run twice would reveal those clients'
    /// keys.
    ///
    /// # Errors
    ///
    /// [`ServerError::TooManyClients`] if `posts` has more slots than
    /// the parameters support, and [`ServerError::BadClientPost`] naming
    /// one client whose post has a fault if there is any.
    pub fn run<B>(
        &self,
        sid: &SessionId,
        posts: &[Option<ServerInput<B>>],
    ) -> Result<Vec<u8>, ServerError>
    where
        B: AsRef<[u8]> + Sync,
    {
        let max = self.pp.max_clients;
        if posts.len() > max {
            return Err(ServerError::TooManyClients {
                got: posts.len(),
                max,
            });
        }
        let parsed: Vec<(ClientId, Opening, Commitment)> = posts
            .par_iter()
            .enumerate()
            .filter_map(|(j, post)| post.as_ref().map(|post| (ClientId(j as u32), post)))
            .map(|(client, post)| {
                self.parse(sid, client, post)
                    .map(|(opening, commitment)| (client, opening, commitment))
                    .map_err(|reason| ServerError::BadClientPost { client, reason })
            })
            .collect::<Result<_, _>>()?;
        let mut clients = Vec::with_capacity(parsed.len());
        let mut openings = Vec::with_capacity(parsed.len());
        let mut commitments = Vec::with_capacity(parsed.len());
        for (client, opening, commitment) in parsed {
            clients.push(client);
            openings.push(opening);
            commitments.push(commitment);
        }
        let entry = aggregate(
            &mut ChaCha20Rng::from_entropy(),
            self.pp,
            self.server_id,
            &clients,
            &openings,
            &commitments,
        )?;
        let (r_bound, tree_bound) =
            aggregated_opening_pack_bounds(&self.pp.cs, clients.len() as u32);
        Ok(entry.pack(r_bound, tree_bound).to_bytes())
    }

    fn parse<B: AsRef<[u8]>>(
        &self,
        sid: &SessionId,
        client: ClientId,
        post: &ServerInput<B>,
    ) -> Result<(Opening, Commitment), PostFault> {
        // the commitment first: parsing it costs less than unsealing
        let commitment = Commitment::from_bytes(post.commitment.as_ref())
            .ok_or(PostFault::MalformedCommitment)?;
        let opening = unseal(
            self.key,
            sid,
            client,
            self.server_id,
            post.sealed_opening.as_ref(),
        )?;
        Ok((opening, commitment))
    }
}

/// The opening `client` sealed for `server` in session `sid`.
pub(crate) fn unseal(
    key: &pke::PrivateKey,
    sid: &SessionId,
    client: ClientId,
    server: ServerId,
    sealed: &[u8],
) -> Result<Opening, PostFault> {
    let plain = pke::decrypt(key, sealed, &opening_aad(sid, client, server))
        .map_err(|_| PostFault::UndecryptableOpening)?;
    let packed = PackedOpening::from_bytes(&plain).ok_or(PostFault::MalformedOpening)?;
    Opening::from_packed(&packed).map_err(|_| PostFault::MalformedOpening)
}

/// Random combinations checked per server round: a bad opening slips past
/// each with probability at most `2^-15`, so nine leave `2^-135`, the
/// smallest count past the 128-bit target.
const BATCH_COMBOS: usize = 9;

/// The paper's server step over `clients`, whose openings and commitments are
/// at the same indices: every client's opening must open that client's own
/// commitment at this server's position, within the fresh norm bounds, or the
/// server publishes nothing. Only then are the openings summed, so a bad client
/// can never make an honest server's aggregate fail at the recipient. `rng`
/// draws the weights of the batch check.
pub(crate) fn aggregate<R: CryptoRng + Rng>(
    rng: &mut R,
    pp: &ProtocolParams,
    server_id: ServerId,
    clients: &[ClientId],
    openings: &[Opening],
    commitments: &[Commitment],
) -> Result<Opening, ServerError> {
    debug_assert_eq!(clients.len(), openings.len());
    debug_assert_eq!(clients.len(), commitments.len());
    let cs = &pp.cs;
    let invalid = |client: ClientId| ServerError::BadClientPost {
        client,
        reason: PostFault::InvalidOpening,
    };
    let position = server_id.0 as usize;
    // position, shape and norms per client, then the ring arithmetic once
    // over random combinations of the whole set; only a failing batch pays
    // for the per-client check that names the culprit
    let culprit = clients
        .par_iter()
        .zip(openings.par_iter())
        .find_map_first(|(client, op)| {
            (op.server_index != position
                || op.path_index != position
                || !HidingMerkleCommitment::check_fresh_shape(cs, op))
            .then_some(*client)
        });
    if let Some(client) = culprit {
        return Err(invalid(client));
    }
    let opening_refs: Vec<&Opening> = openings.iter().collect();
    let comm_refs: Vec<&Commitment> = commitments.iter().collect();
    // one batch per `batch_capacity` openings, so a round larger than the i32
    // accumulators allow is still checked in batches rather than per client
    let capacity = batch_capacity(cs);
    let batched = capacity > 0
        && opening_refs
            .chunks(capacity)
            .zip(comm_refs.chunks(capacity))
            .all(|(openings, comms)| {
                let weights = batch_weights(rng, BATCH_COMBOS, openings.len());
                HidingMerkleCommitment::verify_fresh_batch_shaped(cs, comms, openings, &weights)
            });
    if !batched {
        let culprit = clients
            .par_iter()
            .zip(openings.par_iter())
            .zip(commitments.par_iter())
            .find_map_first(|((client, op), comm)| {
                (!HidingMerkleCommitment::verify_fresh(cs, comm, op)).then_some(*client)
            });
        if let Some(client) = culprit {
            return Err(invalid(client));
        }
    }

    // Every opening passed the shape and position checks above, so the sum
    // cannot fail. An empty set gives the zero opening, as in the paper, where
    // each server starts from d_i = 0 and publishes it if I is empty.
    Ok(
        HidingMerkleCommitment::sum_openings(cs, position, &opening_refs)
            .expect("every opening should have passed the shape and position checks"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cs::CsParams;
    use crate::protocol::client::{Client, ClientOutput};
    use crate::protocol::setup_one_poly;
    use crate::CsPoly;

    const SERVERS: usize = 4;
    const POSITION: u32 = 1;

    /// One client's commitment and its opening at `POSITION`.
    fn commit_one(rng: &mut ChaCha20Rng, cs: &CsParams) -> (Commitment, Opening) {
        let shares: Vec<Vec<CsPoly>> = (0..SERVERS)
            .map(|_| (0..cs.mu_cs).map(|_| CsPoly::rand_poly(rng)).collect())
            .collect();
        let (comm, mut openings) = HidingMerkleCommitment::commit(rng, cs, &shares);
        (comm, openings.swap_remove(POSITION as usize))
    }

    /// A round of `clients` honest clients, as the server at `POSITION` sees
    /// it once it has unsealed and parsed their posts.
    fn round(
        rng: &mut ChaCha20Rng,
        cs: &CsParams,
        clients: u32,
    ) -> (Vec<ClientId>, Vec<Opening>, Vec<Commitment>) {
        let ids: Vec<ClientId> = (0..clients).map(ClientId).collect();
        let (commitments, openings) = ids.iter().map(|_| commit_one(rng, cs)).unzip();
        (ids, openings, commitments)
    }

    /// [`aggregate`] for the server at `POSITION`.
    fn aggregate_at(
        rng: &mut ChaCha20Rng,
        pp: &ProtocolParams,
        ids: &[ClientId],
        openings: &[Opening],
        commitments: &[Commitment],
    ) -> Result<Opening, ServerError> {
        aggregate(rng, pp, ServerId(POSITION), ids, openings, commitments)
    }

    /// An entry as `run` packs it, for a sum of `n_clients` openings.
    fn entry_bytes(pp: &ProtocolParams, n_clients: usize, entry: &Opening) -> Vec<u8> {
        let (r_bound, tree_bound) = aggregated_opening_pack_bounds(&pp.cs, n_clients as u32);
        entry.pack(r_bound, tree_bound).to_bytes()
    }

    /// An entry parsed back from its wire bytes, as the recipient parses it.
    fn parse_entry(bytes: &[u8]) -> Option<Opening> {
        Opening::from_packed(&PackedOpening::from_bytes(bytes)?).ok()
    }

    /// The bad opening's client, named as an invalid opening.
    fn invalid(client: u32) -> Option<ServerError> {
        Some(ServerError::BadClientPost {
            client: ClientId(client),
            reason: PostFault::InvalidOpening,
        })
    }

    /// A server's entry, its aggregated opening, survives its wire form: it
    /// parses back to the same bytes, still verifies against the summed
    /// commitments, and has the predicted length. Truncated or extended bytes
    /// do not parse.
    #[test]
    fn server_entry_round_trips_through_its_wire_form() {
        let mut rng = ChaCha20Rng::from_seed([80u8; 32]);
        let pp = setup_one_poly(&mut rng, SERVERS);
        for clients in [1u32, 5] {
            let (ids, openings, commitments) = round(&mut rng, &pp.cs, clients);
            let entry = aggregate_at(&mut rng, &pp, &ids, &openings, &commitments).unwrap();
            let bytes = entry_bytes(&pp, ids.len(), &entry);
            assert_eq!(bytes.len(), pp.cs.aggregated_server_crypto_len(clients));

            let parsed = parse_entry(&bytes).expect("the entry should parse");
            assert_eq!(entry_bytes(&pp, ids.len(), &parsed), bytes);
            let refs: Vec<&Commitment> = commitments.iter().collect();
            let summed = HidingMerkleCommitment::sum_commitment_refs(&refs);
            let share = HidingMerkleCommitment::verify(&pp.cs, &summed, &entry);
            assert!(share.is_some());
            assert_eq!(
                HidingMerkleCommitment::verify(&pp.cs, &summed, &parsed),
                share
            );

            assert!(parse_entry(&bytes[..bytes.len() - 1]).is_none());
            let mut longer = bytes.clone();
            longer.push(0);
            assert!(parse_entry(&longer).is_none());
            // cut inside the opening's header
            assert!(parse_entry(&bytes[..27]).is_none());
        }
    }

    /// A batch that fails falls back to the per-client check, which names
    /// the client whose opening is bad.
    #[test]
    fn failed_batch_names_the_bad_opening() {
        let mut rng = ChaCha20Rng::from_seed([81u8; 32]);
        let pp = setup_one_poly(&mut rng, SERVERS);
        let (ids, mut openings, commitments) = round(&mut rng, &pp.cs, 5);
        assert!(aggregate_at(&mut rng, &pp, &ids, &openings, &commitments).is_ok());

        // still within the fresh bounds, but not an opening of its leaf
        openings[3].r_mut().swap(0, 1);
        assert_eq!(
            aggregate_at(&mut rng, &pp, &ids, &openings, &commitments).err(),
            invalid(3)
        );
    }

    /// An opening with `r` at the aggregate bound is algebraically valid, so
    /// the batch accepts it; only the per-client shape gate turns it away.
    #[test]
    fn oversized_randomness_is_turned_away_before_the_batch() {
        let mut rng = ChaCha20Rng::from_seed([82u8; 32]);
        let mut pp = setup_one_poly(&mut rng, SERVERS);
        let (ids, mut openings, mut commitments) = round(&mut rng, &pp.cs, 5);

        let fresh_bound = pp.cs.beta_cs;
        pp.cs.beta_cs = pp.cs.r_bound;
        let (comm, opening) = commit_one(&mut rng, &pp.cs);
        pp.cs.beta_cs = fresh_bound;
        commitments[2] = comm;
        openings[2] = opening;
        assert_eq!(
            aggregate_at(&mut rng, &pp, &ids, &openings, &commitments).err(),
            invalid(2)
        );
    }

    /// An empty round gives the zero opening, as the paper's server does for
    /// an empty I (d_i = 0), and that opening verifies against the empty sum
    /// of commitments with the zero share.
    #[test]
    fn empty_round_gives_the_zero_opening() {
        let mut rng = ChaCha20Rng::from_seed([84u8; 32]);
        let pp = setup_one_poly(&mut rng, SERVERS);
        let entry =
            aggregate_at(&mut rng, &pp, &[], &[], &[]).expect("an empty round should be valid");
        assert_eq!(entry.server_index, POSITION as usize);
        let empty_sum = HidingMerkleCommitment::sum_commitment_refs(&[]);
        assert_eq!(
            HidingMerkleCommitment::verify(&pp.cs, &empty_sum, &entry),
            Some(vec![CsPoly::default()])
        );
        // but not against an actual commitment
        let (comm, _) = commit_one(&mut rng, &pp.cs);
        assert!(HidingMerkleCommitment::verify(&pp.cs, &comm, &entry).is_none());
    }

    /// More clients than one batch holds still verify, and a bad one is
    /// still named.
    #[test]
    fn round_larger_than_a_batch() {
        let mut rng = ChaCha20Rng::from_seed([83u8; 32]);
        let mut pp = setup_one_poly(&mut rng, SERVERS);
        let (ids, mut openings, commitments) = round(&mut rng, &pp.cs, 5);
        // a looser fresh bound still accepts these openings but leaves room
        // for only two per batch
        pp.cs.beta_cs = i32::MAX as u32 / (2 * (crate::cs::BATCH_WEIGHT_BOUND as u32 - 1));
        assert_eq!(batch_capacity(&pp.cs), 2);
        assert!(aggregate_at(&mut rng, &pp, &ids, &openings, &commitments).is_ok());

        // still within the fresh bounds, but not an opening of its leaf
        openings[4].r_mut().swap(0, 1);
        assert_eq!(
            aggregate_at(&mut rng, &pp, &ids, &openings, &commitments).err(),
            invalid(4)
        );
    }

    /// Not cryptographic: every draw is the same, so every batch weight is.
    /// Only for showing that the batch check is what runs. The weights are
    /// drawn with `next_u32` only.
    struct ConstantRng;

    impl rand::RngCore for ConstantRng {
        fn next_u32(&mut self) -> u32 {
            1 << 31
        }
        fn next_u64(&mut self) -> u64 {
            unreachable!("the batch weights should only call next_u32")
        }
        fn fill_bytes(&mut self, _dest: &mut [u8]) {
            unreachable!("the batch weights should only call next_u32")
        }
        fn try_fill_bytes(&mut self, _dest: &mut [u8]) -> Result<(), rand::Error> {
            unreachable!("the batch weights should only call next_u32")
        }
    }

    impl CryptoRng for ConstantRng {}

    /// With every weight equal, the batch checks only the sum of the openings,
    /// so two openings whose defects cancel pass it, although each fails on
    /// its own. That they are accepted shows that the batch check is what
    /// runs; with random weights, they are caught.
    #[test]
    fn batch_check_is_what_runs() {
        let mut rng = ChaCha20Rng::from_seed([91u8; 32]);
        let pp = setup_one_poly(&mut rng, SERVERS);
        let (ids, mut openings, commitments) = round(&mut rng, &pp.cs, 2);

        // trade one coefficient of r between the two openings: each is off by
        // their difference, and the sum is unchanged
        let mut first = *openings[0].r()[0].coeffs();
        let mut second = *openings[1].r()[0].coeffs();
        let k = first
            .iter()
            .zip(&second)
            .position(|(a, b)| a != b)
            .expect("two random polynomials should differ");
        std::mem::swap(&mut first[k], &mut second[k]);
        openings[0].r_mut()[0] = CsPoly::from_coeffs(first);
        openings[1].r_mut()[0] = CsPoly::from_coeffs(second);
        for (opening, commitment) in openings.iter().zip(&commitments) {
            assert!(HidingMerkleCommitment::check_fresh_shape(&pp.cs, opening));
            assert!(!HidingMerkleCommitment::verify_fresh(
                &pp.cs, commitment, opening
            ));
        }

        let equal_weights = aggregate(
            &mut ConstantRng,
            &pp,
            ServerId(POSITION),
            &ids,
            &openings,
            &commitments,
        );
        assert!(equal_weights.is_ok());
        assert!(matches!(
            aggregate_at(&mut rng, &pp, &ids, &openings, &commitments),
            Err(ServerError::BadClientPost {
                reason: PostFault::InvalidOpening,
                ..
            })
        ));
    }

    /// An opening filed under another server, or at another tree position,
    /// is turned away by name, whichever of the two is off.
    #[test]
    fn opening_for_another_position_names_the_client() {
        let mut rng = ChaCha20Rng::from_seed([85u8; 32]);
        let pp = setup_one_poly(&mut rng, SERVERS);
        let (ids, openings, commitments) = round(&mut rng, &pp.cs, 5);

        let mut wrong_server = openings.clone();
        wrong_server[1].server_index += 1;
        assert_eq!(
            aggregate_at(&mut rng, &pp, &ids, &wrong_server, &commitments).err(),
            invalid(1)
        );

        let mut wrong_position = openings;
        wrong_position[3].path_index += 1;
        assert_eq!(
            aggregate_at(&mut rng, &pp, &ids, &wrong_position, &commitments).err(),
            invalid(3)
        );
    }

    /// The parameters, the servers' keys and `clients` honest clients' posts,
    /// every client sending cover.
    fn posts(
        rng: &mut ChaCha20Rng,
        clients: u32,
    ) -> (ProtocolParams, Vec<pke::PrivateKey>, Vec<ClientOutput>) {
        let pp = setup_one_poly(rng, SERVERS);
        let keys: Vec<pke::PrivateKey> = (0..SERVERS)
            .map(|_| pke::PrivateKey::generate(rng))
            .collect();
        let servers: Vec<(ServerId, pke::PublicKey)> = keys
            .iter()
            .enumerate()
            .map(|(i, key)| (ServerId(i as u32), key.public()))
            .collect();
        let outputs = (0..clients)
            .map(|j| {
                Client::new(rng, &pp, &SID, ClientId(j), &servers)
                    .finalize(rng, None)
                    .expect("cover should always fit")
            })
            .collect();
        (pp, keys, outputs)
    }

    const SID: SessionId = SessionId([0x51; 32]);

    /// What the server at `POSITION` takes from every post.
    fn inputs(outputs: &[ClientOutput]) -> Vec<Option<ServerInput<&[u8]>>> {
        outputs
            .iter()
            .map(|output| {
                Some(ServerInput {
                    commitment: output.commitment(),
                    sealed_opening: &output.sealed_openings()[POSITION as usize].1,
                })
            })
            .collect()
    }

    fn fault(client: u32, reason: PostFault) -> ServerError {
        ServerError::BadClientPost {
            client: ClientId(client),
            reason,
        }
    }

    /// The server sums exactly the complete posts: its entry verifies against
    /// the sum of their commitments, and not against the sum over every post.
    #[test]
    fn run_sums_the_complete_posts() {
        let mut rng = ChaCha20Rng::from_seed([86u8; 32]);
        let (pp, keys, outputs) = posts(&mut rng, 4);
        let server = Server::new(&pp, ServerId(POSITION), &keys[POSITION as usize]);
        let mut posts = inputs(&outputs);
        posts[2] = None;
        let bytes = server
            .run(&SID, &posts)
            .expect("every complete post should be valid");
        let entry = parse_entry(&bytes).expect("the entry should parse");
        let commitments: Vec<Commitment> = [0, 1, 3]
            .iter()
            .map(|&j| Commitment::from_bytes(outputs[j].commitment()).unwrap())
            .collect();
        let refs: Vec<&Commitment> = commitments.iter().collect();
        let summed = HidingMerkleCommitment::sum_commitment_refs(&refs);
        assert!(HidingMerkleCommitment::verify(&pp.cs, &summed, &entry).is_some());
        // and not against the sum over every post
        let all: Vec<Commitment> = outputs
            .iter()
            .map(|output| Commitment::from_bytes(output.commitment()).unwrap())
            .collect();
        let all = HidingMerkleCommitment::sum_commitment_refs(&all.iter().collect::<Vec<_>>());
        assert!(HidingMerkleCommitment::verify(&pp.cs, &all, &entry).is_none());

        // no complete post at all gives the zero opening
        let bytes = server
            .run(&SID, &[None::<ServerInput<&[u8]>>, None])
            .expect("an empty round should be valid");
        let entry = parse_entry(&bytes).expect("the entry should parse");
        let empty_sum = HidingMerkleCommitment::sum_commitment_refs(&[]);
        assert!(HidingMerkleCommitment::verify(&pp.cs, &empty_sum, &entry).is_some());
    }

    /// A sealed opening for another session, client or server doesn't
    /// decrypt, and neither does a truncated one. Each is its client's fault.
    #[test]
    fn opening_that_does_not_unseal_names_its_client() {
        let mut rng = ChaCha20Rng::from_seed([87u8; 32]);
        let (pp, keys, outputs) = posts(&mut rng, 4);
        let server = Server::new(&pp, ServerId(POSITION), &keys[POSITION as usize]);
        let honest = inputs(&outputs);
        assert!(server.run(&SID, &honest).is_ok());

        // in another session no post decrypts, and one of them is named
        let other_session = SessionId([0x52; 32]);
        assert!(matches!(
            server.run(&other_session, &honest),
            Err(ServerError::BadClientPost {
                reason: PostFault::UndecryptableOpening,
                ..
            })
        ));

        let mut other_client = honest.clone();
        other_client[1] = Some(ServerInput {
            sealed_opening: honest[2].unwrap().sealed_opening,
            ..honest[1].unwrap()
        });
        assert_eq!(
            server.run(&SID, &other_client),
            Err(fault(1, PostFault::UndecryptableOpening))
        );

        let mut other_server = honest.clone();
        other_server[2] = Some(ServerInput {
            sealed_opening: &outputs[2].sealed_openings()[0].1,
            ..honest[2].unwrap()
        });
        assert_eq!(
            server.run(&SID, &other_server),
            Err(fault(2, PostFault::UndecryptableOpening))
        );

        let sealed = honest[3].unwrap().sealed_opening;
        let mut truncated = honest.clone();
        truncated[3] = Some(ServerInput {
            sealed_opening: &sealed[..sealed.len() - 1],
            ..honest[3].unwrap()
        });
        assert_eq!(
            server.run(&SID, &truncated),
            Err(fault(3, PostFault::UndecryptableOpening))
        );
    }

    /// A sealed opening that decrypts to something other than an opening, and
    /// a commitment that doesn't parse, are their client's fault, as is a
    /// commitment the opening doesn't open. With several faulty posts, one of
    /// them is named.
    #[test]
    fn malformed_or_invalid_post_names_its_client() {
        let mut rng = ChaCha20Rng::from_seed([88u8; 32]);
        let (pp, keys, outputs) = posts(&mut rng, 4);
        let server = Server::new(&pp, ServerId(POSITION), &keys[POSITION as usize]);
        let honest = inputs(&outputs);

        let junk = pke::encrypt(
            &mut rng,
            &keys[POSITION as usize].public(),
            b"not an opening",
            &opening_aad(&SID, ClientId(1), ServerId(POSITION)),
        );
        let mut malformed_opening = honest.clone();
        malformed_opening[1] = Some(ServerInput {
            sealed_opening: &junk,
            ..honest[1].unwrap()
        });
        assert_eq!(
            server.run(&SID, &malformed_opening),
            Err(fault(1, PostFault::MalformedOpening))
        );

        let commitment = honest[2].unwrap().commitment;
        let mut malformed_commitment = honest.clone();
        malformed_commitment[2] = Some(ServerInput {
            commitment: &commitment[1..],
            ..honest[2].unwrap()
        });
        assert_eq!(
            server.run(&SID, &malformed_commitment),
            Err(fault(2, PostFault::MalformedCommitment))
        );

        let mut wrong_commitment = honest.clone();
        wrong_commitment[3] = Some(ServerInput {
            commitment: honest[0].unwrap().commitment,
            ..honest[3].unwrap()
        });
        assert_eq!(
            server.run(&SID, &wrong_commitment),
            Err(fault(3, PostFault::InvalidOpening))
        );

        // with several faulty posts, one of them is named, with its fault
        let mut several = malformed_commitment.clone();
        several[3] = wrong_commitment[3];
        several[1] = malformed_opening[1];
        let named = server.run(&SID, &several).err();
        assert!(
            [
                fault(1, PostFault::MalformedOpening),
                fault(2, PostFault::MalformedCommitment),
                fault(3, PostFault::InvalidOpening),
            ]
            .iter()
            .any(|want| named.as_ref() == Some(want)),
            "{named:?}"
        );
    }

    #[test]
    fn more_slots_than_the_parameters_support_is_an_error() {
        let mut rng = ChaCha20Rng::from_seed([89u8; 32]);
        let (pp, keys, _) = posts(&mut rng, 0);
        let server = Server::new(&pp, ServerId(POSITION), &keys[POSITION as usize]);
        let max = pp.max_clients;
        assert!(server
            .run(&SID, &vec![None::<ServerInput<&[u8]>>; max])
            .is_ok());
        assert_eq!(
            server.run(&SID, &vec![None::<ServerInput<&[u8]>>; max + 1]),
            Err(ServerError::TooManyClients { got: max + 1, max })
        );
    }

    #[test]
    #[should_panic(expected = "the server id should be one of the parameters' servers")]
    fn server_id_out_of_range_panics() {
        let mut rng = ChaCha20Rng::from_seed([90u8; 32]);
        let pp = setup_one_poly(&mut rng, SERVERS);
        Server::new(
            &pp,
            ServerId(SERVERS as u32),
            &pke::PrivateKey::generate(&mut rng),
        );
    }
}
