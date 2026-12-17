//! Both multiset encodings through a round of every role, with more clients
//! than the encoding's capacity: the clients without a message send the empty
//! encoding, which takes none of it.

use super::{publish, Round};
use crate::bulletin::InMemoryBulletin;
use crate::protocol::recipient::Recipient;
use crate::protocol::server::Server;
use crate::protocol::{Encoding, ProtocolParams, ServerId, SessionId};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

const SESSION: SessionId = SessionId([0x3C; 32]);

/// Long enough that both encodings take more than one polynomial.
const MESSAGE_BYTES: usize = 4092;

#[test]
fn messages_and_cover_recover_through_a_round() {
    let mut rng = ChaCha20Rng::from_seed([0xC1; 32]);
    let (n_active, n_cover) = (4, 8);
    for encoding in [Encoding::Iblt, Encoding::NewtonGirard] {
        let pp = ProtocolParams::from_seed(&rng.gen(), 3, encoding, n_active, MESSAGE_BYTES);
        assert!(pp.message_polys() > 1, "{encoding:?}");
        let messages: Vec<Vec<u8>> = (0..n_active)
            .map(|i| {
                (0..pp.max_message_bytes())
                    .map(|j| ((i * 97 + j * 31) % 251) as u8)
                    .collect()
            })
            .collect();
        let mut round = Round::new(&mut rng, pp, SESSION);
        let bulletin = InMemoryBulletin::new(n_active + n_cover, 3);
        for message in messages
            .iter()
            .map(|m| Some(&m[..]))
            .chain((0..n_cover).map(|_| None))
        {
            let output = round
                .client(&mut rng)
                .finalize(&mut rng, message)
                .expect("the message should fit");
            publish(&bulletin, output.clone());
            round.post(output);
        }
        for (i, key) in round.server_keys.iter().enumerate() {
            let id = ServerId(i as u32);
            let entry = Server::new(&round.pp, id, key)
                .run(&SESSION, &bulletin.server_view(id))
                .expect("every post should be valid");
            bulletin.publish_entry(id, entry);
        }

        let posts = bulletin.recipient_view();
        let entries = bulletin.entries();
        let output = Recipient::new(&round.pp)
            .run(&SESSION, &posts, &entries)
            .expect("the round should decode");
        let mut want = messages;
        want.sort();
        assert_eq!(output.messages(), want, "{encoding:?}");
        assert!(output.bad_entries().is_empty());
        assert_eq!(output.complete_posts(), n_active + n_cover, "{encoding:?}");
    }
}
