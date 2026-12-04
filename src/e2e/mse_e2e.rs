//! Both multiset encodings through a round of every role, with more clients
//! than the encoding's capacity: the clients without a message send the empty
//! encoding, which takes none of it.

use crate::channel::{decode_messages, encode_message};
use crate::cs::Commitment;
use crate::pke;
use crate::protocol::client::run_client_round;
use crate::protocol::server::{run_server_round, unseal_opening, ServerInbox};
use crate::protocol::verify::aggregate_and_decrypt_unverified;
use crate::protocol::{ClientId, Encoding, ProtocolParams, ServerId, SessionId};
use crate::KahePoly;
use rand::{CryptoRng, Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

const SESSION: SessionId = SessionId([0x3C; 32]);

/// Long enough that both encodings take more than one polynomial.
const FRAME_BYTES: usize = 4096;

/// The plaintext the recipient recovers from one round in which client `i`
/// sends `plaintexts[i]`.
fn round<R: CryptoRng + Rng>(
    rng: &mut R,
    pp: &ProtocolParams,
    plaintexts: Vec<Vec<KahePoly>>,
) -> Vec<KahePoly> {
    let n_servers = pp.n_servers();
    let server_keys: Vec<pke::PrivateKey> = (0..n_servers)
        .map(|_| pke::PrivateKey::generate(rng))
        .collect();
    let servers: Vec<(ServerId, pke::PublicKey)> = (0..n_servers)
        .map(|i| (ServerId(i as u32), server_keys[i].public()))
        .collect();
    let canonical: Vec<ClientId> = (0..plaintexts.len() as u32).map(ClientId).collect();

    let mut client_entries = Vec::new();
    let mut inboxes: Vec<ServerInbox> = servers
        .iter()
        .map(|&(server_id, _)| ServerInbox {
            server_id,
            items: vec![],
        })
        .collect();
    for (&cid, plaintext) in canonical.iter().zip(plaintexts) {
        let round = run_client_round(rng, pp, &SESSION, cid, plaintext, &servers);
        client_entries.push((cid, round.encrypted_message));
        for (idx, (sid, sealed)) in round.sealed_openings.into_iter().enumerate() {
            let opening =
                unseal_opening(&server_keys[idx], &SESSION, cid, sid, &sealed).expect("unseal");
            inboxes[idx].items.push((cid, opening));
        }
    }
    let commitments: Vec<(ClientId, Commitment)> = client_entries
        .iter()
        .map(|(cid, e)| (*cid, e.comm.clone()))
        .collect();
    let outputs: Vec<_> = inboxes
        .iter()
        .map(|inbox| run_server_round(pp, inbox, &canonical, &commitments).expect("every client"))
        .collect();
    aggregate_and_decrypt_unverified(pp, &canonical, &client_entries, &outputs).expect("decrypts")
}

#[test]
fn messages_and_cover_recover_through_a_round() {
    let mut rng = ChaCha20Rng::from_seed([0xC1; 32]);
    let (n_active, n_cover) = (4, 8);
    for encoding in [Encoding::Iblt, Encoding::NewtonGirard] {
        let pp = ProtocolParams::from_seed(&rng.gen(), 3, encoding, n_active, FRAME_BYTES);
        assert!(pp.message_polys() > 1, "{encoding:?}");
        let messages: Vec<Vec<u8>> = (0..n_active)
            .map(|i| {
                (0..pp.max_message_bytes())
                    .map(|j| ((i * 97 + j * 31) % 251) as u8)
                    .collect()
            })
            .collect();
        let mut plaintexts: Vec<Vec<KahePoly>> = messages
            .iter()
            .map(|m| encode_message(&mut rng, &pp, &SESSION, m).unwrap())
            .collect();
        plaintexts.extend((0..n_cover).map(|_| pp.empty_plaintext()));

        let plaintext = round(&mut rng, &pp, plaintexts);
        let mut want = messages;
        want.sort();
        assert_eq!(
            decode_messages(&pp, &SESSION, &plaintext, Some(n_active)),
            Ok(want),
            "{encoding:?}"
        );
    }
}
