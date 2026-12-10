//! The recipient over a real round: faulty and missing entries, faulty posts,
//! and the shape of its inputs.

use super::Round;
use crate::cs::Opening;
use crate::protocol::recipient::{
    BadServerEntry, EntryFault, Recipient, RecipientError, RecipientInput,
};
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

/// An entry that doesn't parse, a valid entry in another server's slot, an
/// entry that claims another server, and an entry at another position of
/// the tree, are faults of the server in that slot.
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

    let honest = r.entries();
    let tampered = |from: usize, change: &dyn Fn(&mut Opening)| {
        r.tamper_entry(honest[from].as_ref().unwrap(), change)
    };
    for (slot, entry) in [
        // claims another server
        (3, tampered(3, &|opening| opening.server_index += 1)),
        // another position of the tree
        (4, tampered(4, &|opening| opening.path_index -= 1)),
        // server 0's entry, claiming server 1: it still opens the sum at
        // server 0's position
        (1, tampered(0, &|opening| opening.server_index = 1)),
    ] {
        let mut entries = honest.clone();
        entries[slot] = Some(entry);
        let decrypted = r
            .run_to_plaintext(&entries)
            .expect("four valid entries should be enough");
        assert_eq!(decrypted.plaintext, want);
        assert_eq!(
            decrypted.bad_entries,
            vec![bad(slot as u32, EntryFault::InvalidOpening)]
        );
    }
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
/// the recipient counts a post the servers didn't, or the other way round,
/// no entry opens its sum.
#[test]
fn recipient_and_servers_on_other_posts_fail() {
    let mut rng = ChaCha20Rng::from_seed([11; 32]);
    let (mut r, _) = Round::of_random_plaintexts(&mut rng, 4, 3, SESSION);
    let every_entry_bad = || {
        Some(RecipientError::NotEnoughServers {
            valid: 0,
            need: 3,
            bad_entries: (0..4).map(|i| bad(i, EntryFault::InvalidOpening)).collect(),
        })
    };
    let entries = r.entries();

    // the recipient leaves out a post the servers summed
    let mut posts = r.recipient_posts();
    posts[1] = None;
    assert_eq!(
        Recipient::new(&r.pp)
            .run_to_plaintext(&posts, &entries)
            .err(),
        every_entry_bad()
    );

    // the recipient sums a post the servers didn't see
    let t = r.pp.kahe.t_modulus;
    let m = super::rand_message_poly(&mut rng, t);
    r.post_plaintext(&mut rng, &[m]);
    assert_eq!(r.run_to_plaintext(&entries).err(), every_entry_bad());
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
    let posts = vec![None::<RecipientInput<&[u8]>>; 3];
    let output = Recipient::new(&r.pp)
        .run(&SESSION, &posts, &r.entries())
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
