//! One round through the public API only, with everything that crosses the
//! wire sent as bytes. A missing public item fails to compile here, and a
//! round that compiles but does not recover fails the assertions.

use panetiere::pke;
use panetiere::protocol::client::Client;
use panetiere::protocol::recipient::{Recipient, RecipientInput};
use panetiere::protocol::server::{Server, ServerInput};
use panetiere::protocol::{
    round_wire_sizes, ClientId, Encoding, ProtocolParams, ServerId, SessionId,
};
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;

const N_SERVERS: usize = 4;
const N_COVER: usize = 1;
const FRAME_BYTES: usize = 16;

#[test]
fn round_over_the_wire() {
    let mut rng = ChaCha20Rng::from_seed([7u8; 32]);
    let messages: &[&[u8]] = &[b"first", b"second", b"third"];
    let n_clients = messages.len() + N_COVER;

    let pp = ProtocolParams::setup(
        &mut rng,
        N_SERVERS,
        Encoding::Iblt,
        messages.len(),
        FRAME_BYTES,
    );
    let sizes = round_wire_sizes(pp.n_servers(), pp.message_polys(), n_clients as u32);
    let session = SessionId::new([0x5A; 32]);

    // servers publish their keys as bytes and keep the private half as bytes.
    let server_keys: Vec<Vec<u8>> = (0..N_SERVERS)
        .map(|_| pke::PrivateKey::generate(&mut rng).to_bytes())
        .collect();
    let servers: Vec<(ServerId, pke::PublicKey)> = server_keys
        .iter()
        .enumerate()
        .map(|(i, k)| {
            let public = pke::PrivateKey::try_from_bytes(k)
                .expect("private key round-trips")
                .public()
                .to_bytes();
            let public = pke::PublicKey::try_from_bytes(&public).expect("public key round-trips");
            (ServerId::new(i as u32), public)
        })
        .collect();

    let mut posts: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    let mut envelopes: Vec<Vec<Vec<u8>>> = vec![Vec::new(); N_SERVERS];
    for i in 0..n_clients {
        let cid = ClientId::new(i as u32);
        let client = Client::new(&mut rng, &pp, &session, cid, &servers);
        let (ciphertext, commitment, sealed) = client
            .finalize(&mut rng, messages.get(i).copied())
            .expect("message fits")
            .into_parts();
        assert_eq!(ciphertext.len(), sizes.client_ciphertext());
        assert_eq!(commitment.len(), sizes.client_commitment());
        posts.push((ciphertext, commitment));
        for (sid, envelope) in sealed {
            envelopes[sid.get() as usize].push(envelope);
        }
    }

    // every post is complete, so every server takes every client's
    // commitment and the opening sealed for it
    let mut entries = Vec::new();
    for (idx, (sid, _)) in servers.iter().enumerate() {
        let key = pke::PrivateKey::try_from_bytes(&server_keys[idx]).expect("key parses");
        let inputs: Vec<_> = posts
            .iter()
            .zip(&envelopes[idx])
            .map(|((_, commitment), envelope)| {
                Some(ServerInput {
                    commitment,
                    sealed_opening: envelope,
                })
            })
            .collect();
        let entry = Server::new(&pp, *sid, &key)
            .run(&session, &inputs)
            .expect("every post should be valid");
        assert_eq!(entry.len(), sizes.server_entry());
        entries.push(Some(entry));
    }

    let posts: Vec<_> = posts
        .iter()
        .map(|(ciphertext, commitment)| {
            Some(RecipientInput {
                ciphertext,
                commitment,
            })
        })
        .collect();
    let output = Recipient::new(&pp)
        .run(&session, &posts, &entries)
        .expect("the round should decode");
    assert!(output.bad_entries().is_empty());
    let decoded = output.messages();
    let mut want: Vec<&[u8]> = messages.to_vec();
    want.sort();
    let got: Vec<&[u8]> = decoded.iter().map(Vec::as_slice).collect();
    assert_eq!(got, want);
}
