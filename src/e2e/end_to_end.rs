use super::{publish, rand_message_poly, Round};
use crate::bulletin::InMemoryBulletin;
use crate::kahe::poly_mod_t;
use crate::protocol::client::{seal_opening, Client};
use crate::protocol::recipient::{Recipient, RecipientInput};
use crate::protocol::server::{unseal, Server, ServerError, ServerInput};
use crate::protocol::PostFault;
use crate::protocol::{ClientId, Encoding, ProtocolParams, ServerId, SessionId, LENGTH_BYTES};
use crate::KahePoly;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

/// These tests each run a single protocol execution, so one session id suffices.
/// `session_binding_rejects_replay` uses its own distinct ids.
const SESSION: SessionId = SessionId([0x5D; 32]);

/// A round of `n_clients` random plaintexts, and their sum mod `t`.
fn round_of_sums(
    rng: &mut ChaCha20Rng,
    n_servers: usize,
    n_clients: usize,
) -> (Round, Vec<KahePoly>) {
    Round::of_random_plaintexts(rng, n_servers, n_clients, SESSION)
}

/// What a full round from a fixed seed puts on the wire, and the plaintext
/// the recipient recovers.
type Transcript = (
    Vec<RecipientInput<Vec<u8>>>,
    Vec<Vec<Vec<u8>>>,
    Vec<Option<Vec<u8>>>,
    Vec<KahePoly>,
);

/// A full round from a fixed seed: the posts, the sealed openings, the
/// servers' entries and the recovered plaintext.
fn run_full_round_bytes(seed: [u8; 32], n_servers: usize, n_clients: usize) -> Transcript {
    let mut rng = ChaCha20Rng::from_seed(seed);
    let (round, _) = round_of_sums(&mut rng, n_servers, n_clients);
    let entries = round.entries();
    let plaintext = round
        .run_to_plaintext(&entries)
        .expect("the round should decrypt")
        .plaintext;
    (round.posts, round.sealed, entries, plaintext)
}

/// The rayon-parallelized phases (kahe enc/dec, cs commit, seal, the sums,
/// verify) fork RNG streams per work item so the transcript is bit-identical
/// regardless of how many threads actually run it.
#[test]
fn full_round_is_thread_count_invariant() {
    let seed = [77u8; 32];
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| run_full_round_bytes(seed, 5, 6));
    let many = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .unwrap()
        .install(|| run_full_round_bytes(seed, 5, 6));
    assert_eq!(one, many);
}

/// Servers never expand KAHE's `a`, and their entries are accepted by a
/// recipient whose parameters have it.
#[test]
fn servers_never_expand_kahe_a() {
    let mut rng = ChaCha20Rng::from_seed([0x3A; 32]);
    let seed: [u8; 32] = rng.gen();
    let params =
        || ProtocolParams::from_seed(&seed, 4, Encoding::NewtonGirard, 8, LENGTH_BYTES + 1);
    let (pp, server_pp) = (params(), params());
    pp.expand();
    assert!(pp.kahe.a_is_expanded());
    let mut round = Round::new(&mut rng, pp, SESSION);
    let t = round.pp.kahe.t_modulus;
    let mut sum = KahePoly::default();
    for _ in 0..3 {
        let m = rand_message_poly(&mut rng, t);
        sum += m;
        round.post_plaintext(&mut rng, &[m]);
    }
    let entries: Vec<_> = (0..round.server_keys.len())
        .map(|i| {
            let posts: Vec<_> = round
                .posts
                .iter()
                .zip(&round.sealed)
                .map(|(post, sealed)| {
                    Some(ServerInput {
                        commitment: &post.commitment,
                        sealed_opening: &sealed[i],
                    })
                })
                .collect();
            let server = Server::new(&server_pp, ServerId(i as u32), &round.server_keys[i]);
            Some(
                server
                    .run(&SESSION, &posts)
                    .expect("the server's round should succeed"),
            )
        })
        .collect();
    let decrypted = round
        .run_to_plaintext(&entries)
        .expect("the recipient should accept the entries");
    assert_eq!(decrypted.plaintext, vec![poly_mod_t(&sum, t)]);
    assert!(!server_pp.kahe.a_is_expanded());
}

#[test]
fn client_round_accepts_message_after_offline_work() {
    let mut rng = ChaCha20Rng::from_seed([0x39; 32]);
    let mut round = Round::one_poly(&mut rng, 4, SESSION);
    let message = rand_message_poly(&mut rng, round.pp.kahe.t_modulus);
    let client = round.client(&mut rng);
    let output = client.finalize_with_plaintext(&[message]);
    round.post(output);
    let decrypted = round.run_to_plaintext(&round.entries()).unwrap();
    assert_eq!(
        decrypted.plaintext,
        vec![poly_mod_t(&message, round.pp.kahe.t_modulus)]
    );
}

#[test]
fn end_to_end_recovers_sum() {
    let mut rng = ChaCha20Rng::from_seed([42u8; 32]);
    let (round, want) = round_of_sums(&mut rng, 4, 8);
    let decrypted = round
        .run_to_plaintext(&round.entries())
        .expect("the round should decrypt");
    assert_eq!(decrypted.plaintext, want);
    assert_eq!(decrypted.complete_posts, 8);
    assert!(decrypted.bad_entries.is_empty());
}

#[test]
fn end_to_end_small() {
    let mut rng = ChaCha20Rng::from_seed([99u8; 32]);
    for (s, c) in [(2usize, 1usize), (2, 3), (3, 5), (4, 1)] {
        let (round, want) = round_of_sums(&mut rng, s, c);
        let decrypted = round
            .run_to_plaintext(&round.entries())
            .expect("the round should decrypt");
        assert_eq!(decrypted.plaintext, want, "s={s} c={c}");
    }
}

/// An envelope cannot be replayed into another session, re-attributed to another
/// client, or misfiled against another server's slot.
#[test]
fn session_binding_rejects_replay() {
    let mut rng = ChaCha20Rng::from_seed([0x9Cu8; 32]);
    let round_a = SessionId([0xA1; 32]);
    let round_b = SessionId([0xB2; 32]);
    let round = Round::one_poly(&mut rng, 4, round_a);
    let servers = round.servers();
    let cid = ClientId(7);
    let m = rand_message_poly(&mut rng, round.pp.kahe.t_modulus);
    let (_, _, sealed_openings) = Client::new(&mut rng, &round.pp, &round_a, cid, &servers)
        .finalize_with_plaintext(&[m])
        .into_parts();
    let target = ServerId(0);
    let sealed = &sealed_openings[0];
    let key = &round.server_keys[0];

    assert!(
        unseal(key, &round_a, cid, target, sealed, &round.pp.cs).is_ok(),
        "the honest context should open"
    );
    assert_eq!(
        unseal(key, &round_b, cid, target, sealed, &round.pp.cs).err(),
        Some(PostFault::UndecryptableOpening),
        "an envelope from another session should not open"
    );
    assert_eq!(
        unseal(key, &round_a, ClientId(8), target, sealed, &round.pp.cs).err(),
        Some(PostFault::UndecryptableOpening),
        "an envelope should not be re-attributed to another client"
    );
    assert_eq!(
        unseal(key, &round_a, cid, ServerId(1), sealed, &round.pp.cs).err(),
        Some(PostFault::UndecryptableOpening),
        "an envelope should not be misfiled against another server's slot"
    );
}

fn invalid(client: u32) -> ServerError {
    ServerError::BadClientPost {
        client: ClientId(client),
        reason: PostFault::InvalidOpening,
    }
}

/// A client whose opening does not open its commitment is named by the server
/// it targeted, which publishes nothing. The other servers are unaffected and still
/// reach the threshold, so the round completes without blaming an honest server.
#[test]
fn bad_opening_is_named_by_server_not_blamed_on_it() {
    let mut rng = ChaCha20Rng::from_seed([2u8; 32]);
    let (mut round, want) = round_of_sums(&mut rng, 4, 4);
    assert_eq!(round.pp.shamir.t, 3);
    // swapping two polynomials of r keeps the opening within its bounds, but
    // it no longer opens the client's commitment
    round.tamper(&mut rng, 1, 0, |opening| opening.r_mut().swap(0, 1));

    let results = round.run_servers();
    assert_eq!(results[0].as_ref().err(), Some(&invalid(1)));
    let entries: Vec<Option<Vec<u8>>> = results.into_iter().map(Result::ok).collect();
    let decrypted = round
        .run_to_plaintext(&entries)
        .expect("the remaining servers should reach the threshold");
    assert_eq!(decrypted.plaintext, want);
    assert!(decrypted.bad_entries.is_empty());
}

/// A commitment on the bulletin that the client's openings do not open is
/// caught by every server, each naming that client.
#[test]
fn opening_against_wrong_commitment_rejected() {
    let mut rng = ChaCha20Rng::from_seed([3u8; 32]);
    let (mut round, _) = round_of_sums(&mut rng, 4, 4);
    round.posts[2].commitment = round.posts[3].commitment.clone();

    for result in round.run_servers() {
        assert_eq!(result.err(), Some(invalid(2)));
    }
}

/// A valid opening for another server's position, sealed for this server, is
/// rejected, since summing it at this position would corrupt the aggregate.
#[test]
fn opening_for_other_position_rejected() {
    let mut rng = ChaCha20Rng::from_seed([4u8; 32]);
    let (mut round, _) = round_of_sums(&mut rng, 4, 4);
    let from_server_1 = unseal(
        &round.server_keys[1],
        &SESSION,
        ClientId(0),
        ServerId(1),
        &round.sealed[0][1],
        &round.pp.cs,
    )
    .expect("the opening should unseal");
    round.sealed[0][0] = seal_opening(
        &mut rng,
        &round.pp,
        &SESSION,
        ClientId(0),
        ServerId(0),
        &from_server_1,
        &round.server_keys[0].public(),
    );

    assert_eq!(round.run_server(0).err(), Some(invalid(0)));
}

/// A post that lacks one server's sealed opening is incomplete: every server
/// and the recipient leave it out, and the recipient recovers the other
/// clients' sum.
#[test]
fn incomplete_post_is_left_out_by_every_server() {
    let mut rng = ChaCha20Rng::from_seed([5u8; 32]);
    let round = Round::one_poly(&mut rng, 4, SESSION);
    let (pp, servers) = (&round.pp, round.servers());

    let bulletin = InMemoryBulletin::new(4, servers.len());
    let mut sum = KahePoly::default();
    for j in 0..4 {
        let m = rand_message_poly(&mut rng, pp.kahe.t_modulus);
        let output = Client::new(&mut rng, pp, &SESSION, ClientId(j), &servers)
            .finalize_with_plaintext(&[m]);
        if j == 2 {
            publish(&bulletin, output.without_an_opening());
        } else {
            sum += m;
            publish(&bulletin, output);
        }
    }
    let complete: Vec<bool> = bulletin
        .recipient_view()
        .iter()
        .map(Option::is_some)
        .collect();
    assert_eq!(complete, [true, true, false, true]);

    for (i, key) in round.server_keys.iter().enumerate() {
        let server_id = ServerId(i as u32);
        let posts = bulletin.server_view(server_id);
        assert!(posts[2].is_none());
        let entry = Server::new(pp, server_id, key)
            .run(&SESSION, &posts)
            .expect("every complete post should be valid");
        bulletin.publish_entry(server_id, entry);
    }

    let posts = bulletin.recipient_view();
    let entries = bulletin.entries();
    let decrypted = Recipient::new(pp)
        .run_to_plaintext(&posts, &entries)
        .expect("the complete posts should decrypt");
    assert_eq!(
        decrypted.plaintext,
        vec![poly_mod_t(&sum, pp.kahe.t_modulus)]
    );
    assert_eq!(decrypted.complete_posts, 3);
    assert!(decrypted.bad_entries.is_empty());
}

/// Threshold recovery: with t = ⌊γ/2⌋+1, decryption succeeds with any t of
/// the γ entries.
#[test]
fn recovers_from_t_of_n_servers() {
    let mut rng = ChaCha20Rng::from_seed([101u8; 32]);
    let (round, want) = round_of_sums(&mut rng, 5, 4);
    assert_eq!(round.pp.shamir.t, 3);
    let entries = round.entries();
    for chosen in [[0usize, 1, 2], [0, 2, 4], [1, 3, 4], [2, 3, 4]] {
        let subset: Vec<Option<Vec<u8>>> = (0..5)
            .map(|i| entries[i].clone().filter(|_| chosen.contains(&i)))
            .collect();
        let decrypted = round
            .run_to_plaintext(&subset)
            .expect("t entries should be enough");
        assert_eq!(decrypted.plaintext, want, "subset {chosen:?}");
    }
}
