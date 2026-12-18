# Panetière

[![codecov](https://codecov.io/gh/flashbots/panetiere/branch/main/graph/badge.svg)](https://codecov.io/gh/flashbots/panetiere)

This repository is a reference implementation of **Panetière: Efficient Anonymous Broadcast**, an efficient anonymous broadcast
protocol. Clients each publish one message; a threshold of servers cooperates to
reveal the *sum* of the clients' encrypted vectors and nothing else, and an application-side
encoding turns that sum back into the individual messages. Not audited — do not use in production.

This file is the integration guide: architecture, roles, and the call sequence.
Tests and benchmarks are in [TESTING.md](TESTING.md).

The protocol requires authenticated, consistent broadcast delivery: callers must
supply the same unmodified client posts, bound to their sender and session, to
all participants. The library does not implement that channel.

Ring arithmetic comes from [negacyclic-rings](https://github.com/Ruteri/negacyclic-rings).
The Ring-SIS hash and Merkle tree of the commitment layer, in `src/tree.rs`,
follow [Chipmunk](https://eprint.iacr.org/2023/1820) (Fleischhacker, Herold,
Simkin and Zhang; [reference implementation](https://github.com/GottfriedHerold/Chipmunk)).

## Roles

- **Client** — encrypts its vector under a fresh KAHE key, Shamir-shares *that
  key* across the servers, and commits to the shares. Each share rides an
  ML-KEM-sealed envelope to its server: the key material is what matters, the
  envelope is only transport. Clients run inside a TEE, but a client that breaks TEEs
  costs liveness, not privacy; the client image lives in [github.com/flashbots/flashbots-images](https://github.com/flashbots/flashbots-images).
- **Server** — holds one Shamir share of every client's KAHE key. It publishes
  the sum of the openings of those shares. The summed opening verifies against
  the summed commitment and opens it to the sum of the shares.
- **Recipient** — verifies the openings, which gives it each server's summed
  share, interpolates $\sum sk$ from any $t$ of them, decrypts $\sum ct$,
  decodes.

Any $t$ shares reconstruct $\sum sk$, so **anonymity needs at least $S - t + 1$
servers that each run once per session.** Two entries of one server for one
session over different client sets differ by the key shares of the clients in
one set but not the other, so $t$ servers that run twice reveal those clients'
keys. `Server::run` keeps no state, so a deployment has to record which sessions
each server answered.
The round's client set is the clients whose posts are complete on the bulletin:
every server and the recipient run over the posts they are given as complete,
and every honest server and the recipient must be given the same ones, which a
consistent bulletin provides. A round takes at most `ProtocolParams::max_clients`
clients, derived from the commitment and KAHE noise budgets (300 with default
parameters, potentially lower with custom parameters).

## Architecture

Everything over the ring arithmetic is linear in the plaintext — encryption,
commitment and the multiset encodings all commute with summation, which is what
makes the round work. Panetière owns its ring parameters and thin semantic types
in `src/rings.rs`; `negacyclic-rings` provides the arithmetic. The layers above
are, bottom-up, the schemes (`kahe`, `sss`, `cs`, `pke`), the round drivers
under `protocol::`, the multiset encodings (`iblt`, `ng`) behind one trait in
`mse`, chosen at setup and working on slices of scalars, and the message layer
`protocol::message`, which turns messages into plaintexts (`Vec<KahePoly>`) and
back. Only `protocol`, `bulletin`, `pke` and `common_reference_string` are
public; the schemes underneath are internal.

| Module | |
|---|---|
| `common_reference_string` | the specification of the CRS's derivation from a public seed, and the derivation |
| `kahe` | key-additive homomorphic encryption, its ciphertexts and their wire form |
| `dgauss` | constant-time discrete Gaussian sampler for KAHE keys and errors |
| `sss` | Shamir *t*-of-*n* sharing over the CS ring |
| `cs` | additive vector commitment with addition hiding, its openings and their wire form |
| `pke` | ML-KEM-768 + AES-GCM envelopes for the key shares |
| `packing` | bit-packing of integers and ring elements, used by every wire form |
| `bulletin` | an in-memory bulletin |
| `protocol::*` | the three roles: `client`, `server`, `recipient` |
| `protocol::key_share` | the KAHE key through Shamir sharing: into the CS ring and back |
| `protocol::message` | message layer: frames, masks and encodes messages |
| `iblt` / `ng` | the two multiset encodings (IBLT with peeling; Newton–Girard, MDS) |

## Ingress

Each client posts its ciphertext and commitment, and the recipient downloads
all of them. That download is the bottleneck — at the reference cell below it
is 2.12 GB per round (300 clients × 7.06 MB of ciphertext) against 0.14 GB of
key-share envelopes, and 6.15 GB with the IBLT in place of NG.

## Integration

One direct round, end to end:

```mermaid
sequenceDiagram
    participant C as Client (×ρ)
    participant B as Bulletin
    participant S as Server (×S)
    participant R as Recipient

    Note over C: Client::new — fresh KAHE key<br/>finalize — message or cover masked, encrypted
    C->>B: ciphertext, commitment, sealed openings (separate wire bytes)
    B-->>S: commitments and its own sealed openings of the complete posts (its Shamir shares)
    Note over S: Server::run — unseal and verify each opening,<br/>all-or-nothing over the complete posts
    S->>B: summed opening (opens to the summed share)
    B-->>R: client ciphertexts and commitments + server entries
    Note over R: Recipient::run — sum the complete posts, verify each entry, leave out faulty ones,<br/>interpolate Σsk from t shares, decrypt Σct, decode Σm mod t back to messages
```

### Setup

```rust
let seed: Seed = /* 32 public bytes, see below */;
let pp = ProtocolParams::from_seed(
    &seed,
    n_servers,
    Encoding::NewtonGirard,
    capacity,
    frame_bytes,
);
let server_key = pke::PrivateKey::generate(&mut rng);              // one per server
let servers: Vec<pke::PublicKey> = /* server i's key at index i */;
let session = SessionId::new(/* 32 fresh bytes */);
```

The setup uses the Shamir threshold `honest_majority_threshold(γ) = ⌊γ/2⌋ + 1`
for γ servers (the paper's *t*<sub>s</sub>): anonymity and output delivery both
hold as long as the honest servers are a majority. `.with_threshold(t)` sets
another threshold; a threshold *t* gives anonymity against *t* − 1
corrupt servers and output delivery against min(*t* − 1, γ − *t*).
Output delivery holds against clients that follow the protocol or stop
(fail-stop). A malicious client can make a round fail, for example with a
malformed element or simply with a garbage ciphertext; anonymity holds against
malicious clients.

`ProtocolParams` holds the common reference string (CRS), which `from_seed`
derives from a 32-byte seed and its other arguments with SHAKE256, so only the
seed and the arguments have to be shared; different arguments give independent
CRSs. The module `common_reference_string` specifies the derivation. The seed
has to be unpredictable, and no party may choose it: a party that chooses it can
try seeds until it gets a CRS it likes. The output of a public randomness beacon
qualifies if the round is fixed before its output is published. A longer source
that isn't uniform, but has enough min-entropy that no one can guess it, can be
hashed to 32 bytes. The other arguments have to be fixed before the seed is
drawn, too, or a party could try many of them instead of many seeds.
`ServerId::new(i)` is the server's index into the set of servers.
**`SessionId` must be unique per execution:** sealed
openings are bound to `(sid, client_id, server_id)` as AEAD associated data, so
reuse lets an envelope be replayed from one round into another.

### Message layer

The setup sizes the multiset encoding from "at most $C$ senders, frames of $L$
bytes", and that fixes $\mu_\mathrm{kahe}$: every client contributes exactly
`pp.message_polys()` polys, real or cover. The capacity $C$ is the most messages
one round can carry: the number of clients, or fewer when some of them only send
cover traffic. The IBLT is the smallest table whose decoding fails with
probability at most $2^{-40}$ at that capacity; its PRF key is part of the CRS.

The client and the recipient implement the paper's one-shot protocol: each
element a client inserts (`Client::finalize`) is the byte string
$s \| (m \oplus \mathrm{RO}(s))$ for a nonce $s$ drawn from the caller's
cryptographically secure RNG, with
$\mathrm{RO}(s) = \mathrm{SHAKE256}(\texttt{"panetiere/ro-mask/v2"} \| \mathit{sid} \| s)$,
and the recipient (`Recipient::run`) unmasks them and returns the messages sorted. The
masked part $m$ is the frame of $L$ bytes: the message's length as a 4-byte
little-endian integer, the message and zeros, so messages have up to $L - 4$
bytes and trailing zero bytes survive the padding. The masking is what allows
the security proof to fix the corrupted clients' inputs before the honest
messages are known. The honest messages themselves are hidden by the encryption.
The nonce is sized so that $\rho(Q + \rho)/|N| \le 2^{-128}$ with $Q = 2^{64}$
oracle queries at the largest round of $\rho = 300$ clients: 26 bytes. Both
encodings chunk an element into 34-bit symbols of $\mathbb{Z}_t$.

The setup takes either multiset encoding: `Encoding::Iblt` or
`Encoding::NewtonGirard`. NG is smaller per client, hence less ciphertext to
move; recovery is all-or-nothing for both. NG also needs a prime plaintext
modulus $t$; both encodings use the same prime, `PLAINTEXT_MODULUS`. NG's keys
and values are elements of
$F_{t^2} = F_t[Z]/(Z^2 - 3)$, two plaintext slots each, so two of $C$ keys
collide with probability at most $C^2/t^2$ (about $2^{-51.5}$ at $C = 300$).

### Client

```rust
// Ahead of time: key generation, zero encryption, Shamir sharing, the
// key-share commitment and the sealed openings.
let client = Client::new(&mut rng, &pp, &sid, client_id, &servers);
// At the fixed emission point: Some(message), or None for cover traffic.
let output = client.finalize(&mut rng, Some(message))?; // EncodeError
let (ciphertext, commitment, sealed) = output.into_parts(); // all wire bytes
```

`Client::new` does all the work that doesn't depend on the message, so it can
run before the message is known. `finalize` frames the message, masks it,
encodes it with the parameters' multiset encoding and adds it to the encryption
of zero; it consumes the client and must run at the same scheduled point for
real messages and covers.

All three parts go on the bulletin, and each role reads what it needs: a server
the commitments and its own sealed openings, the recipient the ciphertexts and
the commitments. The sealed openings go on the bulletin too, although only their
server can open them: a post is complete, and its client part of the round, only
if all of them are there, and every party has to see that the same way. Each
envelope holds a commitment `FreshOpening` whose committed value is that
server's Shamir share of the KAHE key — that share is the secret, the envelope
only carries it. `servers` holds server `i`'s key at index `i`, and
`sealed_openings()` holds the opening for server `i` at index `i`. The key
is fresh per round — a hard requirement of the scheme.

### Server

```rust
let server = Server::new(&pp, server_id, &server_key);  // once, for every round
// posts[j]: client j's commitment and the opening it sealed for this server,
// as bytes, if its post is complete, and None otherwise
let entry = server.run(&session, &posts)?;  // the server's entry, as bytes
```

A client's post is complete if its ciphertext, its commitment and all its
sealed openings are on the bulletin. `posts[j]` is
`Some(ServerInput { commitment, sealed_opening })` for a complete post of client
`j` and `None` otherwise; client ids are indices below `pp.max_clients()`.
The bytes can be owned (`Vec<u8>`) or borrowed (`&[u8]`).
`InMemoryBulletin::server_view` gives a server its posts.

Before summing, the server unseals every opening and checks it against that
client's own commitment at the server's position, as the paper's server step
does. If any post has a fault, the server returns
`ServerError::BadClientPost { client, reason }`, naming one such client,
and publishes nothing, so a misbehaving client can never make an honest
server's aggregate fail at the recipient. The reason (`PostFault`) says whether
the opening didn't decrypt or parse, the commitment didn't parse, or the
opening doesn't open the commitment. The openings are checked in a batch with
random weights from a generator the server seeds from the operating system, so
that no client can know them when it posts.

The round is **all-or-nothing over the complete posts**, because $\sum sk$ and
$\sum ct$ must cover exactly the same clients or decryption yields noise.

### Recipient

```rust
let recipient = Recipient::new(&pp);
// posts[j]: client j's ciphertext and commitment, as bytes, if its post is
// complete, and None otherwise; entries[i]: server i's entry, if it published one
let output = recipient.run(&session, &posts, &entries)?;
// output.messages(), sorted; output.bad_entries(); output.complete_posts()
```

`posts[j]` is `Some(RecipientInput { ciphertext, commitment })` for a complete
post of client `j`, by the same rule as for the servers, and `None` otherwise.
`entries[i]` is server `i`'s entry as `Server::run` returns it, or `None` if
the server published nothing. `InMemoryBulletin::recipient_view` and
`InMemoryBulletin::entries` give the recipient both.

The recipient sums the complete posts and checks every entry against the summed
commitments at its server's position. Entries that don't parse or don't verify
are left out and come back in `bad_entries`, with the reason
(`EntryFault`); anyone can check that, since the entries and commitments are
public. A missing entry is not a fault: an honest server publishes nothing if a
post is faulty. The recipient interpolates $\sum sk$ from the first $t$ valid
entries, decrypts $\sum ct$ and decodes the plaintext $\sum m_i \bmod t$. The
plaintext may hold fewer messages than there are complete posts, since a client
may send cover traffic, but not more.

## Errors

The server's round fails with `ServerError`: `BadClientPost { client, reason }`
or `TooManyClients` (see [Server](#server)). The recipient's round fails with
`RecipientError`:
`BadClientPost { client, reason }` if a complete post's ciphertext or commitment
doesn't parse, naming one such client; `NotEnoughServers`, with the entries
left out, if fewer than $t$ entries are valid; `Decode(DecodeError)` if the plaintext doesn't decode; and
`TooManyClients` or `TooManyServers` if there are more slots than the
parameters support.

Every error the public API returns implements `std::error::Error` and
`Display`, and a wrapped error
is the `source` of the one that holds it, so `?` into an `eyre::Result` or a
`Box<dyn Error>` works and a report shows the whole chain: the round's plaintext
does not decode, because the sum of encodings does not decode, because peeling
stalled. `ClientId` and `ServerId` display as `client 3` and `server 1`.

On the message side, a sum that cannot be decoded surfaces as
`DecodeError::Undecodable(MseError)`, with the encoding's own reason inside.
Even an honest sum within the capacity fails to decode with probability at most
$2^{-40}$. An over-subscribed IBLT stalls or exceeds the capacity
(`MseError::Iblt(IbltError::{PeelStalled, OverCapacity})`). NG is the paper's Newton–Girard
encoding, which only guarantees a correct decoding for at most $C$ elements
from honest clients, and its decoder does not detect every round outside that:

- More contributors than the capacity make `Λ` fail to split, which surfaces
  as `MseError::Ng(NgError::NotSplit)`. With honest
  contributors, `Λ` still splits with probability about 1/C!, which isn't
  small for small C (1/24 at C = 4, always at C = 1). The round then decodes
  to up to C wrong elements. Checks that exist for other reasons usually
  reject them: the padding bits of an element's last symbol
  (`MseError::NotAnElement`), and the frame's length and zero bytes
  (`DecodeError::MalformedFrame`). How often depends on the element's length,
  and nothing guarantees it.
- A malicious client can change cells of `V`, and the round then decodes to
  garbled messages. Below capacity, the columns of `V` the solve did not use
  usually catch this as `NgError::CheckFailed`. In a full round, with
  exactly $C$ contributors, there are no such columns, so nothing does, and a
  malicious client can add elements to make a round full.
- Malicious contributions can also cancel each other out and look like an
  empty round.

Detecting every incorrect decoding would need a check above the encoding, such
as a tag on each element, which is not part of the construction. An
IBLT that is not an honest sum comes back as
`MseError::Iblt(IbltError::{OverCapacity, KeyMismatch})`: the
decoder checks, as the paper's does, that each peeled key hashes to the cell it
was read from and stops after `capacity` elements, so a forged contribution
costs the recipient at most `capacity` peels.
A `PostFault::UndecryptableOpening` is a wrong session, a wrong client or
server, or a tampered envelope.

Nothing that arrives over the wire can panic a peer. Every remote input is
validated and rejected by value: an opening parses only from exactly the
length the parameters prescribe, so every opening has their shape before it is
verified or summed, and `ShamirSharing::recover` checks index range and
distinctness. The `assert!`s that remain are on what the caller passes in — the
arguments of `ProtocolParams::from_seed`, the server keys passed to `Client::new`
(one per server) and its client id (below `max_clients`), and the server id
passed to `Server::new` — and on invariants inside the crate, such
as the shapes and positions of openings; a violation of either is a bug, not an
attack. Range checks on the ring bridges are `debug_assert!`, so they only run
in the debug test profile.

## Side channels

Two parts are constant time. The sampler of KAHE keys and errors (`dgauss`)
compares every sample with its whole table, without branches or memory accesses
that depend on the sample. The multiset encodings neither branch nor index on
whether a client sends a message or cover traffic, and the message is copied
into its frame over the frame's whole length, so cover takes a client as long as
a message of any length. The rest of the code makes no such attempt. For
example, the IBLT encoding writes to cells at positions derived from the
element's random key; the copy reads the message only as far as it goes, which
someone watching the cache could see; and the encodings, the Shamir sharing and
the additions in the KAHE ring reduce secret values with `%` and `rem_euclid`,
which may compile to divisions. The KAHE errors are small enough by
construction that scaling them by `t` needs no reduction.

## Wire formats

The crate serialises the crypto objects and nothing else — framing, transport,
retries and authenticated delivery are the caller's.

- A client's ciphertext and commitment come as bytes
  (`ClientOutput::{ciphertext, commitment}`): the ciphertext's ring elements and
  the commitment's, each bit-packed against its modulus, with no header. The
  roles take them as bytes too: a server parses each commitment, and the
  recipient parses and sums the commitments, and sums the ciphertexts straight
  from their bytes.
- A server's entry comes as bytes from `Server::run`: its aggregated opening,
  bit-packed against the bounds for a sum over the complete posts, with no
  header. The recipient knows that count too. The bulletin slot says which
  server published it: the entry verifies only at that server's position.
- `pke::{PublicKey, PrivateKey}::{to_bytes, try_from_bytes}`.
- Sealed openings are already bytes (`ClientOutput::sealed_openings`), opened
  by `Server::run`: each a fresh opening, bit-packed against the fresh bounds
  with no header, then encrypted to its server.
- `ProtocolParams::{ciphertext_len, commitment_len, sealed_opening_len,
  entry_len}` give the length of each, for a transport or a size check before
  parsing.

`bulletin::InMemoryBulletin` is a `Mutex`-backed vector of client posts as
wire bytes, one slot per client, and of server entries, one slot per server, for
tests and the demo — no persistence, ordering or authentication. It is not a
bulletin board. Clients publish with `publish_post`, servers with
`publish_entry`; `server_view` and `recipient_view` give each party the complete
posts, and `entries` gives the servers' entries. `publish_post` keeps a client's
first complete post; an incomplete one, without exactly one sealed opening per
server, is dropped and leaves the slot free.

## Contributing

Taking part means following the [code of conduct](CODE_OF_CONDUCT.md),
which says how to report a problem and how it is handled.
