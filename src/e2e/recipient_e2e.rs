//! The recipient over a real round: faulty and missing entries, faulty posts,
//! and the shape of its inputs.

use super::Round;
use crate::protocol::recipient::{
    BadServerEntry, Decrypted, EntryFault, Recipient, RecipientError, RecipientInput,
};
use crate::protocol::server::{Server, ServerInput};
use crate::protocol::{ClientId, DecodeError, PostFault, ServerId, SessionId};
use crate::KahePoly;
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;

const SESSION: SessionId = SessionId([0x71; 32]);

/// A post as the recipient takes it, owned.
type Post = RecipientInput<Vec<u8>>;

/// One honest round of `n_clients` random plaintexts, and their sum mod `t`.
fn round(seed: u8, n_servers: usize, n_clients: usize) -> (Round, Vec<KahePoly>) {
    let mut rng = ChaCha20Rng::from_seed([seed; 32]);
    Round::of_random_plaintexts(&mut rng, n_servers, n_clients, SESSION)
}

fn bad(server: u32, reason: EntryFault) -> BadServerEntry {
    BadServerEntry {
        server: ServerId(server),
        reason,
    }
}

/// Entries that don't open the summed commitments are left out and
/// reported, and the others still reach the threshold.
#[test]
fn invalid_entries_are_left_out_and_reported() {
    let (r, want) = round(3, 5, 4);
    assert_eq!(r.pp.shamir.t, 3);
    let mut entries = r.entries();
    for i in [1usize, 3] {
        let entry = entries[i].take().unwrap();
        // within the aggregate bounds, but not an opening of the sum
        entries[i] = Some(r.tamper_entry(&entry, |opening| opening.r_mut().swap(0, 1)));
    }
    let decrypted = r
        .run_to_plaintext(&entries)
        .expect("three valid entries should be enough");
    assert_eq!(decrypted.plaintext, want);
    assert_eq!(
        decrypted.bad_entries,
        vec![
            bad(1, EntryFault::InvalidOpening),
            bad(3, EntryFault::InvalidOpening)
        ]
    );
}

/// An entry that doesn't parse and a valid entry in another server's slot
/// are faults of the server in that slot: an entry opens the summed
/// commitments only at the position of the server that computed it.
#[test]
fn malformed_or_misplaced_entries_are_faults() {
    let (r, want) = round(4, 5, 4);
    let mut entries = r.entries();
    let entry = entries[0].clone().unwrap();
    entries[0] = Some(entry[..entry.len() - 1].to_vec());
    entries[2] = Some(entry);
    let decrypted = r
        .run_to_plaintext(&entries)
        .expect("three valid entries should be enough");
    assert_eq!(decrypted.plaintext, want);
    assert_eq!(
        decrypted.bad_entries,
        vec![
            bad(0, EntryFault::MalformedOpening),
            bad(2, EntryFault::InvalidOpening)
        ]
    );
}

/// A missing entry is not a fault: an honest server publishes nothing for a
/// round with a faulty post.
#[test]
fn missing_entries_are_not_faults() {
    let (r, want) = round(5, 5, 4);
    let mut entries = r.entries();
    entries[1] = None;
    entries.truncate(4);
    let decrypted = r.run_to_plaintext(&entries).unwrap();
    assert_eq!(decrypted.plaintext, want);
    assert!(decrypted.bad_entries.is_empty());
}

/// Fewer valid entries than the threshold, whether the others are missing
/// or faulty, fail the round, and the faulty ones are reported.
#[test]
fn fewer_valid_entries_than_the_threshold_fail() {
    let (r, _) = round(6, 4, 4);
    assert_eq!(r.pp.shamir.t, 3);
    let mut entries = r.entries();
    entries[0] = None;
    let entry = entries[2].take().unwrap();
    entries[2] = Some(r.tamper_entry(&entry, |opening| opening.r_mut().swap(0, 1)));
    assert_eq!(
        r.run_to_plaintext(&entries).err(),
        Some(RecipientError::NotEnoughServers {
            valid: 2,
            need: 3,
            bad_entries: vec![bad(2, EntryFault::InvalidOpening)],
        })
    );
    assert_eq!(
        r.run_to_plaintext(&[]).err(),
        Some(RecipientError::NotEnoughServers {
            valid: 0,
            need: 3,
            bad_entries: Vec::new(),
        })
    );
}

/// The servers and the recipient have to agree on the complete posts. If
/// the recipient counts a post the servers didn't, or the other way round, no
/// entry is valid: whether an entry still parses depends on whether the
/// packing widths for the two counts differ, but none opens the sum.
#[test]
fn recipient_and_servers_on_other_posts_fail() {
    let mut rng = ChaCha20Rng::from_seed([11; 32]);
    let (mut r, _) = Round::of_random_plaintexts(&mut rng, 4, 3, SESSION);
    let every_entry_bad = |result: Result<Decrypted, RecipientError>| {
        matches!(
            result,
            Err(RecipientError::NotEnoughServers { valid: 0, need: 3, bad_entries })
                if bad_entries.iter().map(|bad| bad.server.0).eq(0..4)
        )
    };
    let entries = r.entries();

    // the recipient leaves out a post the servers summed
    let mut posts = r.recipient_posts();
    posts[1] = None;
    assert!(every_entry_bad(
        Recipient::new(&r.pp).run_to_plaintext(&posts, &entries)
    ));

    // the recipient sums a post the servers didn't see
    let t = r.pp.kahe.t_modulus;
    let m = super::rand_message_poly(&mut rng, t);
    r.post_plaintext(&mut rng, &[m]);
    assert!(every_entry_bad(r.run_to_plaintext(&entries)));
}

/// A post whose ciphertext or commitment doesn't parse is its client's
/// fault. With several, one of them is named.
#[test]
fn malformed_post_names_its_client() {
    let (r, _) = round(7, 4, 5);
    let entries = r.entries();
    let run_with = |change: &dyn Fn(&mut [Post])| {
        let mut posts = r.posts.clone();
        change(&mut posts);
        let inputs: Vec<_> = posts.into_iter().map(Some).collect();
        Recipient::new(&r.pp)
            .run_to_plaintext(&inputs, &entries)
            .err()
    };
    let fault = |client: u32, reason| {
        Some(RecipientError::BadClientPost {
            client: ClientId(client),
            reason,
        })
    };
    assert_eq!(
        run_with(&|posts| {
            posts[1].commitment.pop();
        }),
        fault(1, PostFault::MalformedCommitment)
    );
    assert_eq!(
        run_with(&|posts| {
            posts[3].ciphertext.pop();
        }),
        fault(3, PostFault::MalformedCiphertext)
    );
    let named = run_with(&|posts| {
        posts[1].commitment.pop();
        posts[3].ciphertext.pop();
    });
    assert!(
        [
            fault(1, PostFault::MalformedCommitment),
            fault(3, PostFault::MalformedCiphertext),
        ]
        .contains(&named),
        "{named:?}"
    );

    // with an empty slot before it, a post's index among the complete posts
    // is not its client's
    let mut posts: Vec<_> = r.posts.iter().cloned().map(Some).collect();
    posts[0] = None;
    posts[3]
        .as_mut()
        .expect("slot 3 should hold a post")
        .ciphertext
        .pop();
    assert_eq!(
        Recipient::new(&r.pp)
            .run_to_plaintext(&posts, &entries)
            .err(),
        fault(3, PostFault::MalformedCiphertext)
    );
}

/// More slots than the parameters support are an error.
#[test]
fn more_slots_than_the_parameters_support_are_errors() {
    let (r, _) = round(8, 4, 1);
    let recipient = Recipient::new(&r.pp);
    let max = r.pp.max_clients();
    let posts = vec![None::<RecipientInput<&[u8]>>; max + 1];
    assert_eq!(
        recipient.run_to_plaintext(&posts, &r.entries()).err(),
        Some(RecipientError::TooManyClients { got: max + 1, max })
    );
    let mut entries = r.entries();
    entries.push(None);
    assert_eq!(
        r.run_to_plaintext(&entries).err(),
        Some(RecipientError::TooManyServers { got: 5, max: 4 })
    );
}

/// A round without a complete post decodes to no messages.
#[test]
fn empty_round_has_no_messages() {
    let (r, _) = round(9, 4, 0);
    let entries: Vec<Option<Vec<u8>>> = r
        .server_keys
        .iter()
        .enumerate()
        .map(|(i, key)| {
            let server = Server::new(&r.pp, ServerId(i as u32), key);
            let posts = [None::<ServerInput<&[u8]>>; 3];
            Some(
                server
                    .run(&SESSION, &posts)
                    .expect("an empty round should be valid"),
            )
        })
        .collect();
    let posts = [None::<RecipientInput<&[u8]>>; 3];
    let output = Recipient::new(&r.pp)
        .run(&SESSION, &posts, &entries)
        .expect("an empty round should decode");
    assert!(output.messages().is_empty());
    assert!(output.bad_entries().is_empty());
    assert_eq!(output.complete_posts(), 0);
}

/// A post whose plaintext holds two messages makes the round hold more
/// messages than complete posts, which the recipient rejects.
#[test]
fn more_messages_than_posts_are_rejected() {
    let mut rng = ChaCha20Rng::from_seed([10; 32]);
    let mut r = Round::one_poly(&mut rng, 4, SESSION);
    let mut plaintext = r.pp.encode_message(&mut rng, &SESSION, Some(&[1])).unwrap();
    let second = r.pp.encode_message(&mut rng, &SESSION, Some(&[2])).unwrap();
    for (p, q) in plaintext.iter_mut().zip(second) {
        *p += q;
    }
    r.post_plaintext(&mut rng, &plaintext);
    r.post_message(&mut rng, Some(&[3]));
    assert_eq!(
        Recipient::new(&r.pp)
            .run(&SESSION, &r.recipient_posts(), &r.entries())
            .err(),
        Some(RecipientError::Decode(DecodeError::TooManyElements {
            got: 3,
            max: 2
        }))
    );
}
