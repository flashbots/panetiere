#![allow(clippy::needless_range_loop, clippy::type_complexity)]

use super::{run_servers, server_entries};
use crate::bulletin::{ClientBulletinEntry, InMemoryBulletin, ServerBulletinEntry};
use crate::cs::Opening;
use crate::kahe::poly_mod_t;
use crate::pke;
use crate::protocol::client::{
    client_round_from_plaintext, parse_output, seal_opening, Client, SealedOpenings,
};
use crate::protocol::server::{unseal, PostFault, Server, ServerRoundError};
use crate::protocol::verify::aggregate_and_decrypt_unverified;
use crate::protocol::{setup_one_poly, ProtocolParams};
use crate::protocol::{ClientId, ServerId, SessionId};
use crate::{KahePoly, N};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

/// These tests each run a single protocol execution, so one session id suffices.
/// `session_binding_rejects_replay` uses its own distinct ids.
const SESSION: SessionId = SessionId([0x5D; 32]);

/// Full round from a fixed seed: per-client ctxt + commitment bytes + sealed
/// envelopes, plus the recovered message. Used to check that panetiere's
/// rayon-parallelized phases are thread-count-invariant.
fn run_full_round_bytes(
    seed: [u8; 32],
    n_servers: usize,
    n_clients: usize,
) -> (
    Vec<Vec<KahePoly>>,
    Vec<Vec<u8>>,
    Vec<SealedOpenings>,
    Vec<KahePoly>,
) {
    let mut rng = ChaCha20Rng::from_seed(seed);
    let pp = setup_one_poly(&mut rng, n_servers);
    let server_ids: Vec<ServerId> = (0..n_servers as u32).map(ServerId).collect();
    let server_keys: Vec<pke::PrivateKey> = (0..n_servers)
        .map(|_| pke::PrivateKey::generate(&mut rng))
        .collect();
    let servers: Vec<(ServerId, pke::PublicKey)> = server_ids
        .iter()
        .map(|&sid| (sid, server_keys[sid.0 as usize].public()))
        .collect();
    let client_ids: Vec<ClientId> = (0..n_clients as u32).map(ClientId).collect();

    let mut ctxts = Vec::with_capacity(n_clients);
    let mut comm_bytes = Vec::with_capacity(n_clients);
    let mut sealed_all = Vec::with_capacity(n_clients);
    let mut client_entries = Vec::with_capacity(n_clients);

    for &cid in &client_ids {
        let m = rand_message_poly(&mut rng, pp.kahe.t_modulus);
        let (post, sealed_openings) =
            client_round_from_plaintext(&mut rng, &pp, &SESSION, cid, vec![m], &servers);
        ctxts.push(post.ctxt.clone());
        comm_bytes.push(post.comm.to_bytes());
        sealed_all.push(sealed_openings);
        client_entries.push((cid, post));
    }

    let canonical = client_ids.clone();
    let server_outputs = server_entries(&pp, &server_keys, &SESSION, &client_entries, &sealed_all);
    let recovered =
        aggregate_and_decrypt_unverified(&pp, &canonical, &client_entries, &server_outputs)
            .expect("verify failed");

    (ctxts, comm_bytes, sealed_all, recovered)
}

/// The rayon-parallelized phases (kahe enc/dec/agg_ctxt, cs commit, seal,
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

/// Sample a polynomial with centered coefficients in `[−(t−1)/2, (t−1)/2]`,
/// the KAHE plaintext space `R_t`.
fn rand_message_poly<R: Rng>(rng: &mut R, t: u64) -> KahePoly {
    let half = t as i64 / 2;
    let mut coeffs = [0i64; N];
    for c in coeffs.iter_mut() {
        *c = rng.gen_range(0..t) as i64 - half;
    }
    KahePoly::from_coeffs(coeffs)
}

#[test]
fn client_round_accepts_message_after_offline_work() {
    let mut rng = ChaCha20Rng::from_seed([0x39; 32]);
    let pp = setup_one_poly(&mut rng, 4);
    let server_keys: Vec<_> = (0..4)
        .map(|_| pke::PrivateKey::generate(&mut rng))
        .collect();
    let servers: Vec<_> = server_keys
        .iter()
        .enumerate()
        .map(|(i, key)| (ServerId(i as u32), key.public()))
        .collect();
    let message = rand_message_poly(&mut rng, pp.kahe.t_modulus);
    let client = Client::new(&mut rng, &pp, &SESSION, ClientId(0), &servers);
    let (post, sealed_openings) = parse_output(&pp, client.finalize_with_plaintext(&[message]));
    let posts = [(ClientId(0), post.clone())];
    let outputs = server_entries(&pp, &server_keys, &SESSION, &posts, &[sealed_openings]);
    let recovered =
        aggregate_and_decrypt_unverified(&pp, &[ClientId(0)], &[(ClientId(0), post)], &outputs)
            .unwrap();
    assert_eq!(recovered, vec![poly_mod_t(&message, pp.kahe.t_modulus)]);
}

fn run<R: rand::Rng + rand::CryptoRng>(
    rng: &mut R,
    n_servers: usize,
    n_clients: usize,
) -> (KahePoly, KahePoly) {
    let mut rng = rng;
    let pp = setup_one_poly(rng, n_servers);
    let server_ids: Vec<ServerId> = (0..n_servers as u32).map(ServerId).collect();
    let server_keys: Vec<pke::PrivateKey> = (0..n_servers)
        .map(|_| pke::PrivateKey::generate(&mut rng))
        .collect();
    let servers: Vec<(ServerId, pke::PublicKey)> = server_ids
        .iter()
        .map(|&sid| (sid, server_keys[sid.0 as usize].public()))
        .collect();
    let client_ids: Vec<ClientId> = (0..n_clients as u32).map(ClientId).collect();

    let mut messages = Vec::with_capacity(n_clients);
    let mut client_entries = Vec::with_capacity(n_clients);
    let mut sealed_all = Vec::new();

    for &cid in &client_ids {
        let m = rand_message_poly(rng, pp.kahe.t_modulus);
        messages.push(m);
        let (post, sealed_openings) =
            client_round_from_plaintext(rng, &pp, &SESSION, cid, vec![m], &servers);
        client_entries.push((cid, post));
        sealed_all.push(sealed_openings);
    }

    let canonical = client_ids.clone();
    let server_outputs: Vec<_> =
        server_entries(&pp, &server_keys, &SESSION, &client_entries, &sealed_all);

    let recovered =
        aggregate_and_decrypt_unverified(&pp, &canonical, &client_entries, &server_outputs)
            .expect("verify failed");
    assert_eq!(recovered.len(), pp.kahe.mu_kahe);

    let expected = poly_mod_t(
        &messages
            .iter()
            .copied()
            .fold(KahePoly::default(), |a, x| a + x),
        pp.kahe.t_modulus,
    );
    (expected, recovered[0])
}

#[test]
fn end_to_end_recovers_sum() {
    let mut rng = ChaCha20Rng::from_seed([42u8; 32]);
    let (expected, recovered) = run(&mut rng, 4, 8);
    assert_eq!(expected, recovered);
}

/// An envelope cannot be replayed into another session, re-attributed to another
/// client, or misfiled against another server's slot.
#[test]
fn session_binding_rejects_replay() {
    let mut rng = ChaCha20Rng::from_seed([0x9Cu8; 32]);
    let n_servers = 4;
    let pp = setup_one_poly(&mut rng, n_servers);
    let server_ids: Vec<ServerId> = (0..n_servers as u32).map(ServerId).collect();
    let server_keys: Vec<pke::PrivateKey> = (0..n_servers)
        .map(|_| pke::PrivateKey::generate(&mut rng))
        .collect();
    let servers: Vec<(ServerId, pke::PublicKey)> = server_ids
        .iter()
        .map(|&sid| (sid, server_keys[sid.0 as usize].public()))
        .collect();

    let round_a = SessionId([0xA1; 32]);
    let round_b = SessionId([0xB2; 32]);
    let cid = ClientId(7);
    let m = rand_message_poly(&mut rng, pp.kahe.t_modulus);
    let (_, sealed_openings) =
        client_round_from_plaintext(&mut rng, &pp, &round_a, cid, vec![m], &servers);
    let (target, sealed) = &sealed_openings[0];
    assert_eq!(*target, server_ids[0]);

    assert!(
        unseal(&server_keys[0], &round_a, cid, *target, sealed).is_ok(),
        "the honest context must open"
    );
    assert_eq!(
        unseal(&server_keys[0], &round_b, cid, *target, sealed).err(),
        Some(PostFault::UndecryptableOpening),
        "an envelope from another session must not open"
    );
    assert_eq!(
        unseal(&server_keys[0], &round_a, ClientId(8), *target, sealed).err(),
        Some(PostFault::UndecryptableOpening),
        "an envelope must not be re-attributed to another client"
    );
    assert_eq!(
        unseal(&server_keys[0], &round_a, cid, server_ids[1], sealed).err(),
        Some(PostFault::UndecryptableOpening),
        "an envelope must not be misfiled against another server's slot"
    );
}

#[test]
fn tampered_server_opening_rejected() {
    let mut rng = ChaCha20Rng::from_seed([1u8; 32]);
    let n_servers = 4;
    let n_clients = 4;
    let pp = setup_one_poly(&mut rng, n_servers);
    let server_ids: Vec<ServerId> = (0..n_servers as u32).map(ServerId).collect();
    let server_keys: Vec<pke::PrivateKey> = (0..n_servers)
        .map(|_| pke::PrivateKey::generate(&mut rng))
        .collect();
    let servers: Vec<(ServerId, pke::PublicKey)> = server_ids
        .iter()
        .map(|&sid| (sid, server_keys[sid.0 as usize].public()))
        .collect();
    let client_ids: Vec<ClientId> = (0..n_clients as u32).map(ClientId).collect();

    let mut client_entries = Vec::new();
    let mut sealed_all = Vec::new();
    for &cid in &client_ids {
        let m = rand_message_poly(&mut rng, pp.kahe.t_modulus);
        let (post, sealed_openings) =
            client_round_from_plaintext(&mut rng, &pp, &SESSION, cid, vec![m], &servers);
        client_entries.push((cid, post));
        sealed_all.push(sealed_openings);
    }
    let canonical = client_ids;
    let mut server_outputs: Vec<_> =
        server_entries(&pp, &server_keys, &SESSION, &client_entries, &sealed_all);

    // swapping two polynomials of r keeps the opening within its bounds, but it
    // doesn't open the summed commitment, so server 0's share can't be recovered
    server_outputs[0].agg_open.r_mut().swap(0, 1);
    let result =
        aggregate_and_decrypt_unverified(&pp, &canonical, &client_entries, &server_outputs);
    assert_eq!(
        result,
        Err(crate::protocol::verify::VerifyError::InvalidServerOpening(
            0
        ))
    );
}

#[test]
fn below_floor_anonymity_set_rejected() {
    use crate::protocol::verify::VerifyError;

    let mut rng = ChaCha20Rng::from_seed([21u8; 32]);
    let n_servers = 4;
    let n_clients = 4;
    let mut pp = setup_one_poly(&mut rng, n_servers);
    pp.min_clients = n_clients + 1;
    let server_ids: Vec<ServerId> = (0..n_servers as u32).map(ServerId).collect();
    let server_keys: Vec<pke::PrivateKey> = (0..n_servers)
        .map(|_| pke::PrivateKey::generate(&mut rng))
        .collect();
    let servers: Vec<(ServerId, pke::PublicKey)> = server_ids
        .iter()
        .map(|&sid| (sid, server_keys[sid.0 as usize].public()))
        .collect();
    let client_ids: Vec<ClientId> = (0..n_clients as u32).map(ClientId).collect();

    let mut client_entries = Vec::new();
    let mut sealed_all = Vec::new();
    for &cid in &client_ids {
        let m = rand_message_poly(&mut rng, pp.kahe.t_modulus);
        let (post, sealed_openings) =
            client_round_from_plaintext(&mut rng, &pp, &SESSION, cid, vec![m], &servers);
        client_entries.push((cid, post));
        sealed_all.push(sealed_openings);
    }
    let canonical = client_ids;
    let server_outputs: Vec<_> =
        server_entries(&pp, &server_keys, &SESSION, &client_entries, &sealed_all);

    let result =
        aggregate_and_decrypt_unverified(&pp, &canonical, &client_entries, &server_outputs);
    assert_eq!(
        result,
        Err(VerifyError::AnonymitySetTooSmall {
            got: n_clients,
            min: n_clients + 1
        })
    );

    pp.min_clients = n_clients;
    aggregate_and_decrypt_unverified(&pp, &canonical, &client_entries, &server_outputs)
        .expect("at-floor set must verify");
}

/// The parameters, the servers' keys and one round's posts, as the servers
/// and the recipient read them off the bulletin.
struct Round {
    pp: ProtocolParams,
    server_keys: Vec<pke::PrivateKey>,
    canonical: Vec<ClientId>,
    client_entries: Vec<(ClientId, ClientBulletinEntry)>,
    sealed: Vec<SealedOpenings>,
}

impl Round {
    fn run_servers(&self) -> Vec<Result<ServerBulletinEntry, ServerRoundError>> {
        run_servers(
            &self.pp,
            &self.server_keys,
            &SESSION,
            &self.client_entries,
            &self.sealed,
        )
    }

    /// Replaces the opening `client` sealed for `server` by that opening
    /// changed by `change`, sealed again.
    fn tamper(
        &mut self,
        rng: &mut ChaCha20Rng,
        client: u32,
        server: u32,
        change: impl FnOnce(&mut Opening),
    ) {
        let (client, server) = (ClientId(client), ServerId(server));
        let key = &self.server_keys[server.0 as usize];
        let sealed = &mut self.sealed[client.0 as usize][server.0 as usize].1;
        let mut opening =
            unseal(key, &SESSION, client, server, sealed).expect("the opening should unseal");
        change(&mut opening);
        *sealed = seal_opening(
            rng,
            &self.pp,
            &SESSION,
            client,
            server,
            &opening,
            &key.public(),
        );
    }
}

fn setup_round(rng: &mut ChaCha20Rng, n_servers: usize, n_clients: usize) -> Round {
    let pp = setup_one_poly(rng, n_servers);
    let server_keys: Vec<pke::PrivateKey> = (0..n_servers)
        .map(|_| pke::PrivateKey::generate(rng))
        .collect();
    let servers: Vec<(ServerId, pke::PublicKey)> = server_keys
        .iter()
        .enumerate()
        .map(|(i, key)| (ServerId(i as u32), key.public()))
        .collect();
    let client_ids: Vec<ClientId> = (0..n_clients as u32).map(ClientId).collect();

    let mut client_entries = Vec::new();
    let mut sealed = Vec::new();
    for &cid in &client_ids {
        let m = rand_message_poly(rng, pp.kahe.t_modulus);
        let (post, sealed_openings) =
            client_round_from_plaintext(rng, &pp, &SESSION, cid, vec![m], &servers);
        client_entries.push((cid, post));
        sealed.push(sealed_openings);
    }
    Round {
        pp,
        server_keys,
        canonical: client_ids,
        client_entries,
        sealed,
    }
}

fn invalid(client: u32) -> ServerRoundError {
    ServerRoundError::BadClientPost {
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
    let mut round = setup_round(&mut rng, 4, 4);
    assert_eq!(round.pp.shamir.t, 3);
    // swapping two polynomials of r keeps the opening within its bounds, but
    // it no longer opens the client's commitment
    round.tamper(&mut rng, 1, 0, |opening| opening.r_mut().swap(0, 1));

    let mut results = round.run_servers();
    assert_eq!(results[0].as_ref().err(), Some(&invalid(1)));
    let server_outputs: Vec<_> = results.drain(1..).map(|r| r.unwrap()).collect();
    aggregate_and_decrypt_unverified(
        &round.pp,
        &round.canonical,
        &round.client_entries,
        &server_outputs,
    )
    .expect("remaining servers reach the threshold");
}

/// A commitment on the bulletin that the client's openings do not open is
/// caught by every server, each naming that client.
#[test]
fn opening_against_wrong_commitment_rejected() {
    let mut rng = ChaCha20Rng::from_seed([3u8; 32]);
    let mut round = setup_round(&mut rng, 4, 4);
    round.client_entries[2].1.comm = round.client_entries[3].1.comm.clone();

    for result in round.run_servers() {
        assert_eq!(result.err(), Some(invalid(2)));
    }
}

/// A valid opening for another server's position, sealed for this server, is
/// rejected, since summing it at this position would corrupt the aggregate.
#[test]
fn opening_for_other_position_rejected() {
    let mut rng = ChaCha20Rng::from_seed([4u8; 32]);
    let mut round = setup_round(&mut rng, 4, 4);
    let from_server_1 = unseal(
        &round.server_keys[1],
        &SESSION,
        ClientId(0),
        ServerId(1),
        &round.sealed[0][1].1,
    )
    .expect("the opening should unseal");
    round.sealed[0][0].1 = seal_opening(
        &mut rng,
        &round.pp,
        &SESSION,
        ClientId(0),
        ServerId(0),
        &from_server_1,
        &round.server_keys[0].public(),
    );

    assert_eq!(round.run_servers()[0].as_ref().err(), Some(&invalid(0)));
}

/// A post that lacks one server's sealed opening is incomplete: every server
/// leaves it out, and the recipient recovers the other clients' sum.
#[test]
fn incomplete_post_is_left_out_by_every_server() {
    let mut rng = ChaCha20Rng::from_seed([5u8; 32]);
    let n_servers = 4;
    let pp = setup_one_poly(&mut rng, n_servers);
    let server_keys: Vec<pke::PrivateKey> = (0..n_servers)
        .map(|_| pke::PrivateKey::generate(&mut rng))
        .collect();
    let servers: Vec<(ServerId, pke::PublicKey)> = server_keys
        .iter()
        .enumerate()
        .map(|(i, key)| (ServerId(i as u32), key.public()))
        .collect();

    let bulletin = InMemoryBulletin::new(4, n_servers);
    let mut sent = Vec::new();
    for j in 0..4 {
        let m = rand_message_poly(&mut rng, pp.kahe.t_modulus);
        let output = Client::new(&mut rng, &pp, &SESSION, ClientId(j), &servers)
            .finalize_with_plaintext(&[m]);
        if j == 2 {
            bulletin.publish_client(output.without_opening(ServerId(3)));
        } else {
            sent.push(m);
            bulletin.publish_client(output);
        }
    }
    let complete = bulletin.complete_clients();
    assert_eq!(complete, vec![ClientId(0), ClientId(1), ClientId(3)]);

    for (i, key) in server_keys.iter().enumerate() {
        let server_id = ServerId(i as u32);
        let posts = bulletin.server_view(server_id);
        let bytes = Server::new(&pp, server_id, key)
            .run(&SESSION, &posts)
            .expect("every complete post should be valid");
        bulletin.publish_server(
            ServerBulletinEntry::try_from_bytes(&bytes).expect("the entry should parse"),
        );
    }
    let entries = bulletin.servers();
    assert_eq!(entries.len(), server_keys.len());
    for entry in &entries {
        assert_eq!(entry.clients, complete);
    }

    let posts: Vec<(ClientId, ClientBulletinEntry)> = bulletin
        .clients()
        .into_iter()
        .filter(|output| complete.contains(&output.client_id()))
        .map(|output| (output.client_id(), parse_output(&pp, output).0))
        .collect();
    let recovered = aggregate_and_decrypt_unverified(&pp, &complete, &posts, &entries)
        .expect("the complete posts should decrypt");
    let sum = sent.iter().fold(KahePoly::default(), |acc, &m| acc + m);
    assert_eq!(recovered, vec![poly_mod_t(&sum, pp.kahe.t_modulus)]);
}

#[test]
fn end_to_end_small() {
    let mut rng = ChaCha20Rng::from_seed([99u8; 32]);
    for (s, c) in [(1usize, 1usize), (2, 1), (2, 3), (3, 5), (4, 1)] {
        let (expected, recovered) = run(&mut rng, s, c);
        assert_eq!(expected, recovered, "s={} c={}", s, c);
    }
}

/// Threshold recovery: with t = ⌊γ/2⌋+1, decryption succeeds with any t of γ
/// server outputs in any order. Verifier picks the first `t` after sorting.
#[test]
fn recovers_from_t_of_n_servers() {
    let mut rng = ChaCha20Rng::from_seed([101u8; 32]);
    let n_servers = 5;
    let n_clients = 4;
    let pp = setup_one_poly(&mut rng, n_servers);
    assert_eq!(pp.shamir.t, 3);
    let server_ids: Vec<ServerId> = (0..n_servers as u32).map(ServerId).collect();
    let server_keys: Vec<pke::PrivateKey> = (0..n_servers)
        .map(|_| pke::PrivateKey::generate(&mut rng))
        .collect();
    let servers: Vec<(ServerId, pke::PublicKey)> = server_ids
        .iter()
        .map(|&sid| (sid, server_keys[sid.0 as usize].public()))
        .collect();
    let client_ids: Vec<ClientId> = (0..n_clients as u32).map(ClientId).collect();

    let mut messages = Vec::with_capacity(n_clients);
    let mut client_entries = Vec::new();
    let mut sealed_all = Vec::new();
    for &cid in &client_ids {
        let m = rand_message_poly(&mut rng, pp.kahe.t_modulus);
        messages.push(m);
        let (post, sealed_openings) =
            client_round_from_plaintext(&mut rng, &pp, &SESSION, cid, vec![m], &servers);
        client_entries.push((cid, post));
        sealed_all.push(sealed_openings);
    }
    let canonical = client_ids.clone();
    let outputs: Vec<_> = server_entries(&pp, &server_keys, &SESSION, &client_entries, &sealed_all);

    let expected = poly_mod_t(
        &messages
            .iter()
            .copied()
            .fold(KahePoly::default(), |a, x| a + x),
        pp.kahe.t_modulus,
    );

    // Pick any t outputs and verify decryption succeeds.
    for &chosen in &[
        [0usize, 1, 2].as_slice(),
        &[0, 2, 4],
        &[1, 3, 4],
        &[2, 3, 4],
    ] {
        let subset: Vec<_> = chosen.iter().map(|&i| outputs[i].clone()).collect();
        let recovered = aggregate_and_decrypt_unverified(&pp, &canonical, &client_entries, &subset)
            .expect("verify failed");
        assert_eq!(recovered.len(), 1);
        assert_eq!(recovered[0], expected, "subset {:?}", chosen);
    }
}
