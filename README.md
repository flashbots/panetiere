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
[Chipmunk](https://github.com/Ruteri/Chipmunk) supplies the Ring-SIS hash and
Merkle tree used by the commitment layer.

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

Any $t$ shares reconstruct $\sum sk$, so **anonymity needs enough servers to refuse
to decrypt over any client set other than the canonical one — at least
$S - t + 1$ of them.** The canonical set is a slice the caller supplies; the verifier
only checks that the servers it counts agree on it. `ProtocolParams::min_clients` and
`SetPolicy::min_clients` set its minimum size. Recovery enforces
`ProtocolParams::max_clients`, derived from the commitment and KAHE noise budgets
(300 with default parameters, potentially lower with custom parameters). `SetPolicy::max_clients` can tighten this cap, not raise it.

## Architecture

Everything over the ring arithmetic is linear in the plaintext — encryption,
commitment and the multiset encodings all commute with summation,
which is what makes the round work. Panetière owns its ring parameters and thin
semantic types in `src/rings.rs`; `negacyclic-rings` provides the arithmetic.
The layers above are, bottom-up, the schemes (`kahe`, `sss`, `cs`, `pke`), the round
drivers under `protocol::`, the multiset encodings (`iblt`, `ng`) behind one trait
in `mse`, chosen at setup and working on slices of scalars, and the message
layer `channel`, which turns messages into plaintexts (`Vec<KahePoly>`) and
back. Only `protocol`, `bulletin`, `channel` and `pke` are public;
the schemes underneath are internal.

| Module | |
|---|---|
| `kahe` | key-additive homomorphic encryption, plus the CS↔KAHE bridge |
| `dgauss` | constant-time discrete Gaussian sampler for KAHE keys and errors |
| `sss` | Shamir *t*-of-*n* sharing over the CS ring |
| `cs` | additive vector commitment with addition hiding; `Opening` wire form |
| `pke` | ML-KEM-768 + AES-GCM envelopes for the key shares |
| `bulletin` | published entry types and their byte encodings |
| `protocol::*` | the round drivers, verifier, recipient policy |
| `channel` | message layer: frames and masks messages over either encoding |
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

    Note over C: channel::encode_message / cover<br/>run_client_round — fresh KAHE key
    C->>B: ClientBulletinEntry (ciphertext + commitment)
    C->>S: sealed opening — that server's Shamir share of the KAHE key
    B-->>S: canonical client set
    B-->>S: client commitments
    Note over S: unseal_opening, then run_server_round —<br/>verify each opening, all-or-nothing over the canonical set
    S->>B: summed opening (opens to the summed share)
    B-->>R: all client posts + server entries
    Note over R: recover_unverified_direct — verify each opening, drop culprits,<br/>interpolate Σsk from t shares, decrypt Σct
    Note over R: channel::decode_messages — Σm mod t back to messages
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
let servers: Vec<(ServerId, pke::PublicKey)> = /* ordered by ServerId */;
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

`ProtocolParams` holds the CRS, which `from_seed` derives from a 32-byte seed
and its other arguments with SHAKE256, so only the seed and the arguments have
to be shared; different arguments give independent CRSs. The module `crs`
specifies the derivation. The seed has to be unpredictable, and no party may
choose it: a party that chooses it can try seeds until it gets a CRS it likes.
The output of a public randomness beacon qualifies if the round is fixed before
its output is published. A longer source that isn't uniform, but has enough
min-entropy that no one can guess it, can be hashed to 32 bytes. The other
arguments have to be fixed before the seed is drawn, too, or a party could try
many of them instead of many seeds.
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

```rust
let mine = channel::encode_message(&mut rng, &pp, &sid, message)?;   // or pp.empty_plaintext()
// ... round ...
let msgs: Vec<Vec<u8>> = channel::decode_messages(&pp, &sid, &plaintext, Some(active))?;
```

`channel` implements the paper's one-shot protocol: each element it inserts is
the byte string $s \| (m \oplus \mathrm{RO}(s))$ for a nonce $s$ drawn from the caller's cryptographically secure RNG,
with $\mathrm{RO}(s) = \mathrm{SHAKE256}(\texttt{"panetiere/ro-mask/v2"} \| \mathit{sid} \| s)$,
and decoding unmasks every element and returns the messages sorted. The masked
part $m$ is the frame of $L$ bytes: the message's length as a 4-byte
little-endian integer, the message and zeros, so messages have up to $L - 4$
bytes and trailing zero bytes survive the padding. The masking is what allows the security proof to fix the corrupted clients' inputs before the honest messages are known. The honest messages themselves are hidden by the encryption. The nonce is sized so that $\rho(Q + \rho)/|N| \le 2^{-128}$ with
$Q = 2^{64}$ oracle queries at the largest round of $\rho = 300$ clients: 26
bytes. Both encodings chunk an element into 34-bit symbols of $\mathbb{Z}_t$.

The setup takes either multiset encoding: `Encoding::Iblt` or
`Encoding::NewtonGirard`. NG is smaller per client, hence less ciphertext to
move; recovery is all-or-nothing for both. NG also needs a prime plaintext
modulus $t$; both encodings use the same prime, `PLAINTEXT_MODULUS`. NG's keys
and values are elements of
$F_{t^2} = F_t[Z]/(Z^2 - 3)$, two plaintext slots each, so two of $C$ keys
collide with probability at most $C^2/t^2$ (about $2^{-51.5}$ at $C = 300$).

### Client

```rust
pub fn run_client_round<R: CryptoRng + Rng>(
    rng: &mut R, pp: &ProtocolParams, sid: &SessionId, client_id: ClientId,
    message: Vec<KahePoly>, servers: &[(ServerId, pke::PublicKey)],
) -> ClientRoundOutput;               // client_id(), post(), sealed_openings(), into_parts()

ClientRound::new(...).finalize(&message) -> ClientRoundOutput;
```

The expensive message-independent work can run ahead using opaque client rounds:

```rust
let round = ClientRound::new(&mut rng, &pp, &next_session, client_id, &servers);
// At the fixed emission point, for both real and cover traffic:
let output = round.finalize(&message);
```

This moves key generation, zero encryption, Shamir sharing, the key-share
commitment, and sealed openings out of the message-critical path. `ClientRound`
exposes no publishable fields; `finalize` consumes it and must run at the
same scheduled point for real messages and covers.

Publish `post()`; send `sealed_openings()[i]` to server
`i` over any channel (already CCA2-sealed and context-bound). Each envelope holds a commitment
`Opening` whose committed value is that server's Shamir share of the KAHE key —
that share is the secret, the envelope only carries it. `servers` must be
ordered by `ServerId`, and
`sealed_openings()` comes back in that order. The key is fresh per round — a hard
requirement of the scheme.

### Server

```rust
let op = unseal_opening(&server_key, &session, client_id, server_id, sealed)?;  // Option
let entry = run_server_round(
    &pp,
    &ServerInbox::new(server_id, items),
    canonical,
    commitments,                          // each client's post.commitment(), off the bulletin
)?;
```

Before summing, the server checks every canonical client's opening against
that client's own commitment at the server's position, as the paper's server
step does. A failing opening returns `ServerRoundError::BadOpening(client)` and
the server posts nothing, so a misbehaving client can never make an honest
server's aggregate fail at the recipient; the named client can be dropped and
the round re-run without it.

The round is **all-or-nothing over `canonical`**: a client in the set with
nothing in the inbox, or no commitment on the bulletin, returns
`ServerRoundError::MissingClient` rather than summing a smaller set, because
$\sum sk$ and $\sum ct$ must cover exactly the same clients or decryption yields
noise. Extra inbox entries are ignored, so the same round can be re-run over any
subset of what arrived. `unseal_openings` is the batch form.

### Recipient

`protocol::recipient` owns the canonical-set rule and drops faulty servers
instead of failing the round.

```rust
let policy = SetPolicy::anchored(&announced, min_clients, pp.max_clients());
let recovered =
    recover_unverified_direct(&pp, &policy, |cid| bulletin.get(cid), &server_outputs)?;
// recovered.canonical(), recovered.plaintext(), recovered.culprits()
```

Decoding is strictly over the canonical client set: servers that shared over
any other set do not count towards $t$. `culprits` are the servers excluded to
reach the threshold. `recover_unverified_once` is one attempt over a caller-named set with
no exclusion.

The plaintext is $\sum m_i \bmod t$ as `KahePoly`s, which goes straight back
to the message layer.

## Errors

One `VerifyError` variant is server-attributable and carries an index into
`server_outputs`: `InvalidServerOpening(i)`. The
`recover_*` functions act on exactly those, excluding and retrying until $t$
remain; everything else fails the round. A rejected round comes back as
`RecipientError::Rejected(RejectReason)`, so a caller can report *why* rather
than "no output". `RecipientError::BelowShareThreshold` is expected early in a
round and is worth demoting to trace level.

On the message side, a sum that cannot be decoded surfaces as
`ChannelError::Undecodable(MseError)`, with the encoding's own reason inside.
Even an honest sum within the capacity fails to decode with probability at most
$2^{-40}$. An over-subscribed IBLT stalls
(`MseError::Iblt(IbltError::PeelStalled)`). NG is the paper's Newton–Girard
encoding, which only guarantees a correct decoding for at most $C$ elements
from honest clients, and its decoder does not detect every round outside that:

- More contributors than the capacity make `Λ` fail to split, which surfaces
  as `MseError::Ng(NgError::NotSplit)`. With honest
  contributors, `Λ` still splits with probability about 1/C!, and the round
  then decodes to garbage.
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
A `None` from
`unseal_opening` is wrong session, wrong client/server, or a tampered envelope.

Nothing that arrives over the wire can panic a peer. Every remote input is
validated and rejected by value: `PackedOpening::from_bytes` and
`Opening::from_packed` bound the declared header before allocating,
`Cs::sum_openings` returns `None` if the openings disagree on shape or position,
`ShamirSharing::recover` checks index range and
distinctness, and the verifier rejects an out-of-range or duplicated
`ServerId` before using it. The `assert!`s that remain are on locally
supplied arguments — parameter constructors (`ShamirParams::new`,
`Iblt::new`, `Ng::new`) and the element length in the
multiset encodings' `MultisetEncoding::encode_into` — where a violation is a
caller bug, not an attack. Range checks on the ring bridges are `debug_assert!`,
so they only run in the debug test profile.

## Side channels

Only the sampler of KAHE keys and errors (`dgauss`) is constant time: it
compares every sample with its whole table, without branches or memory accesses
that depend on the sample. The rest of the code makes no such attempt. For
example, a client without a message (cover traffic) skips the encoding and
finishes earlier, which is visible in when its post arrives; the IBLT encoding
writes to cells at positions derived from the element's random key; and
reductions with `%` on secret values compile to divisions.

## Wire formats

The crate serialises the crypto objects and nothing else — framing, transport,
retries and authenticated delivery are the caller's.

- `ClientBulletinEntry::{to_bytes, try_from_bytes}`.
- `ServerBulletinEntry::{to_bytes, try_from_bytes}`; encoding takes the
  `ProtocolParams`, since the aggregated opening is bit-packed against the
  bounds for its client count.
- `pke::{PublicKey, PrivateKey}::{to_bytes, try_from_bytes}`.
- Sealed openings are already bytes (`ClientRoundOutput::sealed_openings`), opened
  with `unseal_opening`.
- `round_wire_sizes(n_servers, ctxt_polys, rho)` budgets a round without
  sampling a CRS.

`bulletin::InMemoryBulletin` is a `Mutex`-backed vector for tests and the demo —
no persistence, ordering or authentication. It is not a bulletin board.

## Contributing

Taking part means following the [code of conduct](CODE_OF_CONDUCT.md),
which says how to report a problem and how it is handled.
