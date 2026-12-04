//! Profiling driver. Runs one fixed (S, N) cell of the protocol many times
//! so callgrind / perf has a steady-state hot path to collect on.
//!
//! Build with debug info:
//!   cargo build --profile profiling --example profile
//!
//! Run under callgrind:
//!   valgrind --tool=callgrind --callgrind-out-file=callgrind.out \
//!            ./target/profiling/examples/profile
//!
//! Then open `callgrind.out` in kcachegrind.
//!
//! Workload knobs via env vars:
//!   PROFILE_S=8         server count (default 8)
//!   PROFILE_N=16        canonical client count (default 16)
//!   PROFILE_ITERS=10    iterations of the timed inner loop (default 10)
//!   PROFILE_ENCODING=ng multiset encoding, `ng` or `iblt` (default ng)
//!   PROFILE_CAPACITY=0  messages per round (0 = PROFILE_N)
//!   PROFILE_FRAME_BYTES=5 bytes per frame, a message of up to 4 bytes less
//!                       (default 5); with the capacity and encoding, this
//!                       sets the KAHE width
//!   PROFILE_THRESHOLD=0 Shamir threshold (0 = honest majority, ⌊S/2⌋ + 1)
//!   PROFILE_ROLE=all    which party's work the timed loop repeats:
//!                       `all` runs the whole round per iteration;
//!                       `client`, `server` or `recipient` builds that role's
//!                       inputs once and then repeats only its own work, which
//!                       is what one process in a deployment actually runs.
//!
//! Each role is parallelised the way a deployment is: client rounds run
//! concurrently across clients, every server unseals and sums its inbox in
//! parallel with the others, and the recipient runs alone. Every client sends
//! the empty encoding: the protocol's cost does not depend on the plaintext,
//! so the profile is the protocol and not the encoding.
//!
//! Tip: keep ITERS low under callgrind (it adds ~50× overhead). For perf
//! sampling, push ITERS to 100+ to dilute startup noise.

use std::collections::HashMap;

use panetiere::bulletin::ServerBulletinEntry;
use panetiere::pke;
use panetiere::protocol::client::Client;
use panetiere::protocol::recipient::{recover_unverified_direct_from_bytes, Recovered, SetPolicy};
use panetiere::protocol::server::{run_server_round, unseal_openings, ServerInbox};
use panetiere::protocol::{ClientId, Commitment, Encoding, ProtocolParams, ServerId, SessionId};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use rayon::prelude::*;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

#[derive(Clone, Copy, PartialEq)]
enum Role {
    All,
    Client,
    Server,
    Recipient,
}

impl Role {
    fn from_env() -> Self {
        match std::env::var("PROFILE_ROLE").as_deref() {
            Err(_) | Ok("all") => Role::All,
            Ok("client") => Role::Client,
            Ok("server") => Role::Server,
            Ok("recipient") => Role::Recipient,
            Ok(other) => panic!("PROFILE_ROLE={other:?}: want all|client|server|recipient"),
        }
    }
}

fn session(iter: usize) -> SessionId {
    let mut sid_bytes = [0u8; 32];
    sid_bytes[..8].copy_from_slice(&(iter as u64).to_le_bytes());
    SessionId::new(sid_bytes)
}

struct Cell {
    pp: ProtocolParams,
    servers: Vec<(ServerId, pke::PublicKey)>,
    server_keys: Vec<pke::PrivateKey>,
    client_ids: Vec<ClientId>,
}

/// What the clients publish, ciphertext and commitment as bytes, and what
/// each server receives, sealed.
struct ClientPhase {
    posts: Vec<(ClientId, Vec<u8>, Vec<u8>)>,
    sealed_per_server: Vec<Vec<(ClientId, Vec<u8>)>>,
}

impl Cell {
    /// Every client's round, concurrently, each on its own forked seed. Every
    /// client sends cover traffic.
    fn client_phase<R: Rng>(&self, rng: &mut R, sid: &SessionId) -> ClientPhase {
        let seeds: Vec<[u8; 32]> = (0..self.client_ids.len()).map(|_| rng.gen()).collect();
        let rounds: Vec<_> = self
            .client_ids
            .par_iter()
            .zip(seeds.par_iter())
            .map(|(&cid, seed)| {
                let mut client_rng = ChaCha20Rng::from_seed(*seed);
                Client::new(&mut client_rng, &self.pp, sid, cid, &self.servers)
                    .finalize(&mut client_rng, None)
                    .expect("a cover client should not fail")
            })
            .collect();

        let mut posts = Vec::with_capacity(rounds.len());
        let mut sealed_per_server: Vec<Vec<(ClientId, Vec<u8>)>> = (0..self.servers.len())
            .map(|_| Vec::with_capacity(rounds.len()))
            .collect();
        for round in rounds {
            let cid = round.client_id();
            let (ciphertext, commitment, sealed_openings) = round.into_parts();
            posts.push((cid, ciphertext, commitment));
            for (idx, (_, sealed)) in sealed_openings.into_iter().enumerate() {
                sealed_per_server[idx].push((cid, sealed));
            }
        }
        ClientPhase {
            posts,
            sealed_per_server,
        }
    }

    /// Every server's round, concurrently: unseal the inbox, then verify and sum.
    fn server_phase(
        &self,
        sid: &SessionId,
        sealed_per_server: &[Vec<(ClientId, Vec<u8>)>],
        commitments: &[(ClientId, Commitment)],
    ) -> Vec<ServerBulletinEntry> {
        sealed_per_server
            .par_iter()
            .enumerate()
            .map(|(idx, sealed)| {
                let server_id = ServerId::new(idx as u32);
                let items = unseal_openings(&self.server_keys[idx], sid, server_id, sealed)
                    .into_iter()
                    .zip(sealed)
                    .map(|(opening, (cid, _))| {
                        (
                            *cid,
                            opening.expect("envelope unseals under its own session"),
                        )
                    })
                    .collect();
                let inbox = ServerInbox::new(server_id, items);
                run_server_round(&self.pp, &inbox, &self.client_ids, commitments)
                    .expect("every canonical client posted")
            })
            .collect()
    }

    fn recipient_phase(
        &self,
        posts: &[(ClientId, Vec<u8>, Vec<u8>)],
        outputs: &[ServerBulletinEntry],
    ) -> Recovered {
        let n = self.client_ids.len();
        let policy = SetPolicy::anchored(&self.client_ids, n, n);
        let by_client: HashMap<ClientId, (&[u8], &[u8])> = posts
            .iter()
            .map(|(cid, ciphertext, commitment)| (*cid, (&ciphertext[..], &commitment[..])))
            .collect();
        recover_unverified_direct_from_bytes(
            &self.pp,
            &policy,
            |cid| by_client.get(&cid).copied(),
            outputs,
        )
        .expect("an honest round should recover")
    }
}

fn commitments_of(posts: &[(ClientId, Vec<u8>, Vec<u8>)]) -> Vec<(ClientId, Commitment)> {
    posts
        .iter()
        .map(|(cid, _, commitment)| {
            let commitment =
                Commitment::from_bytes(commitment).expect("every commitment should parse");
            (*cid, commitment)
        })
        .collect()
}

fn main() {
    let s = env_usize("PROFILE_S", 8);
    let n = env_usize("PROFILE_N", 16);
    let iters = env_usize("PROFILE_ITERS", 10);
    let encoding = match std::env::var("PROFILE_ENCODING").as_deref() {
        Ok("iblt") => Encoding::Iblt,
        Ok("ng") | Err(_) => Encoding::NewtonGirard,
        Ok(other) => panic!("PROFILE_ENCODING must be `ng` or `iblt`, not `{other}`"),
    };
    let capacity = match env_usize("PROFILE_CAPACITY", 0) {
        0 => n,
        c => c,
    };
    let frame_bytes = env_usize("PROFILE_FRAME_BYTES", 5);
    let role = Role::from_env();

    let mut rng = ChaCha20Rng::from_seed([(s as u8).wrapping_mul(7) ^ n as u8; 32]);
    let pp = ProtocolParams::setup(&mut rng, s, encoding, capacity, frame_bytes);
    // PROFILE_THRESHOLD = 0 keeps the honest-majority ⌊S/2⌋ + 1.
    let pp = match env_usize("PROFILE_THRESHOLD", 0) {
        0 => pp,
        t => pp.with_threshold(t),
    };

    eprintln!(
        "profile: S={} N={} iters={} role={} threads={} (μ_kahe={}, threshold={})",
        s,
        n,
        iters,
        std::env::var("PROFILE_ROLE").unwrap_or_else(|_| "all".into()),
        rayon::current_num_threads(),
        pp.message_polys(),
        pp.threshold()
    );
    let server_keys: Vec<pke::PrivateKey> = (0..s)
        .map(|_| pke::PrivateKey::generate(&mut rng))
        .collect();
    let servers: Vec<(ServerId, pke::PublicKey)> = server_keys
        .iter()
        .enumerate()
        .map(|(idx, key)| (ServerId::new(idx as u32), key.public()))
        .collect();
    let client_ids: Vec<ClientId> = (0..n as u32).map(ClientId::new).collect();
    let cell = Cell {
        pp,
        servers,
        server_keys,
        client_ids,
    };

    match role {
        Role::All => {
            for iter in 0..iters {
                // one session per iteration, as a real deployment would do per round
                let sid = session(iter);
                let clients = cell.client_phase(&mut rng, &sid);
                let commitments = commitments_of(&clients.posts);
                let outputs = cell.server_phase(&sid, &clients.sealed_per_server, &commitments);
                let _recovered = cell.recipient_phase(&clients.posts, &outputs);
                if iter == 0 {
                    eprintln!("profile: first iteration completed");
                }
            }
        }
        Role::Client => {
            for iter in 0..iters {
                let sid = session(iter);
                let _clients = cell.client_phase(&mut rng, &sid);
                if iter == 0 {
                    eprintln!("profile: first iteration completed");
                }
            }
        }
        Role::Server => {
            let sid = session(0);
            let clients = cell.client_phase(&mut rng, &sid);
            let commitments = commitments_of(&clients.posts);
            eprintln!("profile: server inputs ready");
            for iter in 0..iters {
                let _outputs = cell.server_phase(&sid, &clients.sealed_per_server, &commitments);
                if iter == 0 {
                    eprintln!("profile: first iteration completed");
                }
            }
        }
        Role::Recipient => {
            let sid = session(0);
            let clients = cell.client_phase(&mut rng, &sid);
            let commitments = commitments_of(&clients.posts);
            let outputs = cell.server_phase(&sid, &clients.sealed_per_server, &commitments);
            eprintln!("profile: recipient inputs ready");
            for iter in 0..iters {
                let _recovered = cell.recipient_phase(&clients.posts, &outputs);
                if iter == 0 {
                    eprintln!("profile: first iteration completed");
                }
            }
        }
    }
    eprintln!("profile: done {} iterations", iters);
}
