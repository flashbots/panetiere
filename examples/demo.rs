//! End-to-end demo over the path the README recommends: one client round each,
//! from the message to wire bytes, the servers' aggregate, and the recipient's
//! canonical-set policy and `channel` decoding.
//!
//! Eight clients take part; six carry a message and two send cover traffic, so
//! six elements come back out of an anonymity set of eight. Recovery order
//! follows the encoding, not the client order — that is the point.

use std::collections::HashMap;

use panetiere::bulletin::InMemoryBulletin;
use panetiere::channel;
use panetiere::pke;
use panetiere::protocol::client::{Client, ClientOutput};
use panetiere::protocol::recipient::{recover_unverified_direct_from_bytes, SetPolicy};
use panetiere::protocol::server::{run_server_round, unseal_opening, ServerInbox};
use panetiere::protocol::{ClientId, Commitment, Encoding, ProtocolParams, ServerId, SessionId};
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;

const N_SERVERS: usize = 4;
const N_COVER: usize = 2;
/// Anonymity floor: never decrypt over fewer clients than this.
const MIN_CLIENTS: usize = 4;
const FRAME_BYTES: usize = 32;

fn main() {
    let mut rng = ChaCha20Rng::from_seed([0u8; 32]);

    let messages: &[&[u8]] = &[
        b"hello from client 0",
        b"client 1 says hi",
        b"another from #2",
        b"#3: anonymous broadcast",
        b"client 4 here",
        b"final note from 5",
    ];
    let n_clients = messages.len() + N_COVER;

    // The setup sizes the multiset encoding for "this many messages of this
    // many bytes", and that fixes the KAHE width every client must contribute.
    let pp = ProtocolParams::setup(
        &mut rng,
        N_SERVERS,
        Encoding::Iblt,
        messages.len(),
        FRAME_BYTES,
    )
    .with_min_clients(MIN_CLIENTS);

    println!(
        "Panetière demo: {} clients ({} messages + {} cover), {} servers, t = {}",
        n_clients,
        messages.len(),
        N_COVER,
        N_SERVERS,
        pp.threshold(),
    );
    println!(
        "  plaintext width {} KahePoly, up to {} bytes per message",
        pp.message_polys(),
        pp.max_message_bytes(),
    );

    // Long-lived server keys, plus a session id unique to this execution.
    let server_keys: Vec<pke::PrivateKey> = (0..N_SERVERS)
        .map(|_| pke::PrivateKey::generate(&mut rng))
        .collect();
    let servers: Vec<(ServerId, pke::PublicKey)> = server_keys
        .iter()
        .enumerate()
        .map(|(i, k)| (ServerId::new(i as u32), k.public()))
        .collect();
    let session = SessionId::new([0xD1; 32]);

    // Each client posts its whole output on the bulletin: the ciphertext and
    // the commitment, and one sealed opening per server, which only that
    // server can open. A transport carries the wire bytes.
    let bulletin = InMemoryBulletin::new();
    for i in 0..n_clients {
        let cid = ClientId::new(i as u32);
        let output = Client::new(&mut rng, &pp, &session, cid, &servers)
            .finalize(&mut rng, messages.get(i).copied())
            .expect("every message should fit");
        bulletin.publish_client(output);
    }

    // Whoever fixes the canonical set announces it; here everyone took part.
    let canonical: Vec<ClientId> = (0..n_clients as u32).map(ClientId::new).collect();
    bulletin.publish_canonical(canonical.clone());

    // Each server unseals its own openings, each holding its Shamir share of
    // a client's KAHE key, and checks every opening against the client's
    // commitment before summing, so a bad client cannot get a server blamed.
    let posts = bulletin.clients();
    let commitments: Vec<(ClientId, Commitment)> = posts
        .iter()
        .map(|post| {
            let commitment =
                Commitment::from_bytes(post.commitment()).expect("every commitment should parse");
            (post.client_id(), commitment)
        })
        .collect();
    for ((sid, _), key) in servers.iter().zip(&server_keys) {
        let items = posts
            .iter()
            .map(|post| {
                let (_, sealed) = post
                    .sealed_openings()
                    .iter()
                    .find(|(s, _)| s == sid)
                    .expect("every client should seal an opening for every server");
                let opening = unseal_opening(key, &session, post.client_id(), *sid, sealed)
                    .expect("every opening should unseal");
                (post.client_id(), opening)
            })
            .collect();
        let entry = run_server_round(
            &pp,
            &ServerInbox::new(*sid, items),
            &canonical,
            &commitments,
        )
        .expect("every canonical client should have posted");
        bulletin.publish_server(entry);
    }

    // The recipient holds nothing secret: it decides the set, drops servers
    // whose shares fail their opening, then decrypts.
    let by_client: HashMap<ClientId, &ClientOutput> =
        posts.iter().map(|post| (post.client_id(), post)).collect();
    let policy = SetPolicy::anchored(&canonical, MIN_CLIENTS, n_clients);
    let recovered = recover_unverified_direct_from_bytes(
        &pp,
        &policy,
        |cid| {
            let post = by_client.get(&cid)?;
            Some((post.ciphertext(), post.commitment()))
        },
        &bulletin.servers(),
    )
    .expect("the round should recover");

    let decoded =
        channel::decode_messages(&pp, &session, recovered.plaintext(), Some(messages.len()))
            .expect("the messages should decode");

    println!(
        "\nanonymity set {}, servers excluded {:?}",
        recovered.canonical().len(),
        recovered.culprits(),
    );
    println!(
        "recovered {} messages, sorted — the order says nothing about who sent what:",
        decoded.len(),
    );
    for p in &decoded {
        println!("  {:?}", std::str::from_utf8(p).unwrap_or("<non-utf8>"));
    }

    let got: Vec<&[u8]> = decoded.iter().map(Vec::as_slice).collect();
    let mut want: Vec<&[u8]> = messages.to_vec();
    want.sort();
    assert_eq!(got, want);
    println!("\nok: every message recovered from the summed ciphertext");
}
