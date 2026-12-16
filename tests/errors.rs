//! The public error types implement `Error` and `Display`, so a caller can
//! log them as text and walk their source chain.

use std::error::Error;

use panetiere::protocol::recipient::{BadServerEntry, EntryFault, RecipientError};
use panetiere::protocol::server::ServerError;
use panetiere::protocol::{ClientId, DecodeError, IbltError, MseError, PostFault, ServerId};

/// The messages of an error and of each of its sources, outermost first.
fn chain(error: &dyn Error) -> Vec<String> {
    let mut messages = vec![error.to_string()];
    let mut source = error.source();
    while let Some(e) = source {
        messages.push(e.to_string());
        source = e.source();
    }
    messages
}

#[test]
fn decode_error_reports_its_source_chain() {
    let error = RecipientError::Decode(DecodeError::Undecodable(MseError::Iblt(
        IbltError::PeelStalled,
    )));
    assert_eq!(
        chain(&error),
        [
            "the round's plaintext does not decode",
            "the sum of encodings does not decode",
            "the IBLT does not decode",
            "peeling stalled with cells left",
        ]
    );
}

#[test]
fn faults_name_the_party() {
    let error = ServerError::BadClientPost {
        client: ClientId::new(3),
        reason: PostFault::InvalidOpening,
    };
    assert_eq!(
        chain(&error),
        [
            "the post of client 3 has a fault",
            "the opening does not open the commitment at the server's position",
        ]
    );

    let entry = BadServerEntry {
        server: ServerId::new(1),
        reason: EntryFault::MalformedOpening,
    };
    assert_eq!(
        chain(&entry),
        [
            "the entry of server 1 is left out",
            "the entry does not parse as an aggregated opening",
        ]
    );

    let error = RecipientError::NotEnoughServers {
        valid: 2,
        need: 3,
        bad_entries: vec![entry],
    };
    assert_eq!(
        error.to_string(),
        "2 valid entries, but the threshold is 3: 1 entries were left out"
    );
    assert!(error.source().is_none());
}

#[test]
fn errors_box_as_dyn_error() {
    let boxed: Box<dyn Error> = Box::new(RecipientError::TooManyServers { got: 5, max: 4 });
    assert_eq!(boxed.to_string(), "5 server slots, but there are 4 servers");
}
