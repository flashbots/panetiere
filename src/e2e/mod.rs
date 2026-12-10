//! End-to-end rounds through every role, in the crate so they can reach
//! internals: tampered openings, raw ring elements, the encodings directly.

mod end_to_end;
mod mse_e2e;
mod recipient_e2e;

use crate::bulletin::{ClientBulletinEntry, ServerBulletinEntry};
use crate::pke;
use crate::protocol::client::SealedOpenings;
use crate::protocol::server::{Server, ServerInput, ServerRoundError};
use crate::protocol::{ClientId, ProtocolParams, ServerId, SessionId};

/// Every server's round over the complete posts of clients 0, 1, …: client
/// `j`'s commitment is in `posts[j]`, and its sealed openings, in server
/// order, in `sealed[j]`. Server `i` has key `keys[i]`.
pub(crate) fn run_servers(
    pp: &ProtocolParams,
    keys: &[pke::PrivateKey],
    sid: &SessionId,
    posts: &[(ClientId, ClientBulletinEntry)],
    sealed: &[SealedOpenings],
) -> Vec<Result<ServerBulletinEntry, ServerRoundError>> {
    let commitments: Vec<Vec<u8>> = posts
        .iter()
        .enumerate()
        .map(|(j, (client, post))| {
            assert_eq!(client.0 as usize, j, "the posts should be in client order");
            post.comm.to_bytes()
        })
        .collect();
    keys.iter()
        .enumerate()
        .map(|(i, key)| {
            let inputs: Vec<_> = commitments
                .iter()
                .zip(sealed)
                .map(|(commitment, sealed)| {
                    let (server, sealed_opening) = &sealed[i];
                    assert_eq!(
                        server.0 as usize, i,
                        "the openings should be in server order"
                    );
                    Some(ServerInput {
                        commitment,
                        sealed_opening,
                    })
                })
                .collect();
            Server::new(pp, ServerId(i as u32), key)
                .run(sid, &inputs)
                .map(|bytes| {
                    ServerBulletinEntry::try_from_bytes(&bytes).expect("an entry should parse")
                })
        })
        .collect()
}

/// [`run_servers`] for a round in which every server's round succeeds.
pub(crate) fn server_entries(
    pp: &ProtocolParams,
    keys: &[pke::PrivateKey],
    sid: &SessionId,
    posts: &[(ClientId, ClientBulletinEntry)],
    sealed: &[SealedOpenings],
) -> Vec<ServerBulletinEntry> {
    run_servers(pp, keys, sid, posts, sealed)
        .into_iter()
        .map(|entry| entry.expect("every server's round should succeed"))
        .collect()
}
