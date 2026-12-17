//! End-to-end demo over the path the README recommends: one round of each
//! role, from wire bytes to wire bytes, over an in-memory bulletin.
//!
//! Eight clients take part; six carry a message and two send cover traffic, so
//! six messages come back out of an anonymity set of eight, sorted, so their
//! order says nothing about who sent which.

use panetiere::bulletin::InMemoryBulletin;
use panetiere::pke;
use panetiere::protocol::client::Client;
use panetiere::protocol::recipient::Recipient;
use panetiere::protocol::server::Server;
use panetiere::protocol::{ClientId, Encoding, ProtocolParams, ServerId, SessionId};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

const N_SERVERS: usize = 4;
const N_COVER: usize = 2;
const MESSAGE_BYTES: usize = 28;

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
    let pp = ProtocolParams::from_seed(
        &rng.gen(),
        N_SERVERS,
        Encoding::Iblt,
        messages.len(),
        MESSAGE_BYTES,
    );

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
    let servers: Vec<pke::PublicKey> = server_keys.iter().map(pke::PrivateKey::public).collect();
    let session = SessionId::new([0xD1; 32]);

    // Each client posts its whole output on the bulletin: the ciphertext and
    // the commitment, and one sealed opening per server, which only that
    // server can open. A transport carries the wire bytes.
    let bulletin = InMemoryBulletin::new(n_clients, N_SERVERS);
    for i in 0..n_clients {
        let cid = ClientId::new(i as u32);
        let (ciphertext, commitment, sealed_openings) =
            Client::new(&mut rng, &pp, &session, cid, &servers)
                .finalize(&mut rng, messages.get(i).copied())
                .expect("every message should fit")
                .into_parts();
        bulletin.publish_post(cid, ciphertext, commitment, sealed_openings);
    }

    // The complete posts, those with a sealed opening for every server, are
    // the set the round runs over. Every server and the recipient derive the
    // same set from the bulletin; here every client's post is complete.
    // Each server unseals its own openings, each holding its Shamir share of
    // a client's KAHE key, and checks every opening against the client's
    // commitment before summing, so a bad client cannot get a server blamed.
    for (i, key) in server_keys.iter().enumerate() {
        let server = ServerId::new(i as u32);
        let inputs = bulletin.server_view(server);
        let entry = Server::new(&pp, server, key)
            .run(&session, &inputs)
            .expect("every complete post should be valid");
        bulletin.publish_entry(server, entry);
    }

    // The recipient holds nothing secret: it sums the complete posts, leaves
    // out entries that don't verify, decrypts and decodes.
    let posts = bulletin.recipient_view();
    let entries = bulletin.entries();
    let output = Recipient::new(&pp)
        .run(&session, &posts, &entries)
        .expect("the round should decode");
    let decoded = output.messages();

    println!(
        "\nanonymity set {}, bad entries {:?}",
        output.complete_posts(),
        output.bad_entries(),
    );
    println!(
        "recovered {} messages, sorted — the order says nothing about who sent what:",
        decoded.len(),
    );
    for p in decoded {
        println!("  {:?}", std::str::from_utf8(p).unwrap_or("<non-utf8>"));
    }

    let got: Vec<&[u8]> = decoded.iter().map(Vec::as_slice).collect();
    let mut want: Vec<&[u8]> = messages.to_vec();
    want.sort();
    assert_eq!(got, want);
    println!("\nok: every message recovered from the summed ciphertext");
}
