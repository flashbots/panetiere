# panetiere-sim

Runs a Panetière round over a network instead of in one process. Each role is
its own node with a small HTTP API, and `run.sh` puts every node in its own
Docker container with its own shaped link (delay, loss, upload and download
rate).

```bash
sim/run.sh                                        # 4 servers, 8 clients, 8 messages
SIM_CLIENTS=50 SIM_MESSAGES=40 CLIENT_UP=10mbit SIM_ROUNDS=3 sim/run.sh
```

Each round writes one JSON line to `target/sim/results.jsonl`. It holds the
coordinator's phase times and a list of timed steps ("spans") from every node.

## Metrics

Each span has a start and end time (unix microseconds), and where it applies
the bytes moved and the CPU time used. Containers on one host share a clock, so
spans from different nodes line up on one timeline.

| Node | Spans |
|---|---|
| client | `download_keys` (first round only), `client_round` (CPU), `upload_post`, `upload_opening_<server>` |
| server | `download_canonical`, `download_commitments`, `receive_openings` (first to last arrival), `server_round` (unseals and checks the openings, then sums them; CPU), `upload_entry` |
| recipient | `download_canonical`, `download_entry_<server>`, `download_post_<client>`, `recover` (CPU: sums the posts, checks the entries, decrypts and decodes) |
| bulletin | `receive_posts`, `receive_entries` (first to last arrival) |

CPU spans record the whole process's CPU time, so CPU time divided by wall
time is the number of cores the step kept busy.

Every node report also has `usage`, measured over the whole process since that
node's previous report: CPU time (including networking and serialization, not
only the CPU spans), peak memory, memory at the time of the report, and
bytes sent and received on the network interface (headers and resent
packets included). From
the second round on that is one round. The bulletin keeps every round's posts,
so its memory grows from round to round.

```bash
sim/analyze.sh target/sim/results.jsonl                          # table per round
sim/analyze.sh target/sim/results.jsonl --html target/sim/timeline.html
sim/sweep.sh SIM_CLIENTS=8,16,32 SIM_MESSAGE_BYTES=1024,16384     # every combination
sim/analyze.sh target/sim/sweep.jsonl --csv                      # one row per round
```

The table gives, for each step: count, median and slowest time, the slowest
node, bytes, throughput and cores used, and for each role the share of the
round it spent busy, and each role's CPU time and peak memory. The HTML page draws every node's spans on one timeline,
so idle time and the critical path are visible at a glance.

Needs Docker with Compose, and `jq` for `analyze.sh`. The containers need `NET_ADMIN`, and the host needs
the `ifb` and `sch_netem` kernel modules for download shaping.

`run.sh` builds the binary on the host and runs it in `debian:trixie-slim`
containers. So the host's glibc must not be newer than trixie's (2.41), or the
binary will not start in the containers. If your cargo config builds with
`target-cpu=native`, the containers must also run on the same kind of CPU.

## Several machines

`deploy.sh` runs the same deployment over several machines reached by ssh.
Each node still gets its own container with its own shaped link, but nodes
reach each other at `<host>:<port>`, and the coordinator runs on the
bulletin's host. It takes every `run.sh` setting, plus a file naming the hosts
for each role:

```
bulletin  sim-a
recipient sim-b
server    sim-c sim-d sim-e sim-f
client    sim-g
```

Servers and clients are spread over their hosts in turn.

```bash
SIM_HOSTS=hosts.txt sim/deploy.sh check          # docker, kernel modules, clock
SIM_HOSTS=hosts.txt SIM_ROUNDS=2 sim/deploy.sh
```

Nodes reach each other by IP address, looked up once at the start: name
lookups in a burst of hundreds of connections get dropped and stall the round.
`sim/sweep.sh` runs `deploy.sh` instead of `run.sh` with
`SIM_RUNNER=sim/deploy.sh`. The image is only copied to hosts that do not
have the same build yet.

Every host needs Docker (run with `sudo`), the `ifb` and `sch_netem` kernel
modules, a synced clock, and must reach the others on ports 8080, 8081,
8100+ (servers) and 9000+ (clients). The binary is built here and shipped
inside the image, so the hosts need no checkout. If the hosts reach each
other by a short name but this machine needs a longer one for ssh, set
`SIM_SSH_DOMAIN` (for example `.coat-trench.ts.net`). `SIM_SSH_USER` sets the
user to log in as.

Spans from different machines only line up as well as their clocks agree.

## Roles

| Role | Does |
|---|---|
| `bulletin` | Stores client posts, server entries and the canonical set per session. Serves commitments on their own, so servers do not download ciphertexts. |
| `server` | Serves its public key, collects sealed openings, and on `/round` fetches the canonical set and commitments, runs the server round and posts its entry. |
| `client` | On `/round`, encodes its message (or cover), runs the client round, and uploads its post and every opening at the same time. |
| `recipient` | On `/round`, downloads every server entry and client post, recovers and decodes. |
| `coordinator` | Waits for every node, then drives each round phase by phase and checks the recovered messages. |

Every node derives the public parameters from the same `SIM_*` settings and
seed, so nothing has to be sent around for setup.

## Settings

All settings are environment variables.

| Variable | Default | |
|---|---|---|
| `SIM_SERVERS` / `SIM_CLIENTS` | 4 / 8 | |
| `SIM_MESSAGES` | `SIM_CLIENTS` | clients `0..SIM_MESSAGES` send a message, the rest send cover. Every post has room for this many messages, so a post grows with `messages × message bytes` (measured with `iblt`: about 16–18× that payload at 8 messages, about 5.5× at 64; with `ng`: about 1.5–2× at 8 messages, about 1.4× at 64), and the recipient downloads every post |
| `SIM_MESSAGE_BYTES` | 32 | length of every message. Client `i` sends `message from client i` padded with zeros to this length, so it must be at least 21–24 bytes depending on the client count. A frame adds 4 bytes for the length |
| `SIM_ENCODING` | `iblt` | how messages are packed into the sum: `iblt` or `ng` (Newton–Girard) |
| `SIM_ROUNDS` | 1 | the first round includes connection setup, so use 2 or more and compare |
| `SIM_LABEL` | none | copied into every report; `sweep.sh` sets it |
| `SIM_RESULTS` | `target/sim/results.jsonl` | |
| `SIM_SEED` | 0 | seed for the shared parameters |
| `<ROLE>_DELAY` | see `run.sh` | one-way delay on outgoing traffic |
| `<ROLE>_LOSS` | none | outgoing packet loss, e.g. `0.1%` |
| `<ROLE>_UP` / `<ROLE>_DOWN` | see `run.sh` | rate limits, e.g. `20mbit` |
| `<ROLE>_CPUS` | client 1, server 4, recipient 8 | CPU budget per node, as if it were its own machine; empty for no limit |
| `SIM_READY_TIMEOUT_SECS` | 120 | how long the coordinator waits for every node to start |
| `SIM_ROUND_TIMEOUT_SECS` | 600 | how long one round may take before the run fails, so a stalled connection fails the run instead of hanging it (and `sweep.sh` goes on). Between nodes, a transfer that sends nothing for 30 s also fails |

Default links:

| `<ROLE>` | delay | up | down | CPUs |
|---|---|---|---|---|
| `CLIENT` | 40ms | 20mbit | 100mbit | 1 |
| `RECIPIENT` | 40ms | 20mbit | 100mbit | 8 |
| `SERVER` | 10ms | 1gbit | 1gbit | 4 |
| `BULLETIN` | 5ms | 1gbit | 1gbit | no limit |

Every node report records the link and CPUs it ran with (`link`).

`<ROLE>` is `BULLETIN`, `SERVER`, `CLIENT` or `RECIPIENT`. Set a value to the
empty string to leave that part of the link unshaped.

## How big a run fits

- **CPU.** All clients compute at once. Compute times are only realistic while
  `SIM_CLIENTS × CLIENT_CPUS` stays under the host's CPU count; `run.sh` warns
  past that. Network times stay valid either way. To go bigger, give clients a
  fraction of a CPU (`CLIENT_CPUS=0.5`), which models slower clients.
- **ARP table.** Every pair of containers that talk needs an entry in one
  table shared by the whole host, about `2 × clients × (servers + 3)` entries.
  Linux allows 1024 by default, which is about 70 clients with 4 servers.
  `run.sh` stops with the `sysctl` command to raise it.
- **Host packet queue.** Each address lookup is copied to every container, so
  big runs send bursts of packets that overflow the host's incoming queue
  (`net.core.netdev_max_backlog`, 1000 by default). Dropped packets act like
  extra loss. `run.sh` warns when the host dropped packets during a run; raise
  the queue with `sudo sysctl -w net.core.netdev_max_backlog=30000`.
- **Open connections.** The bulletin holds one connection per request at
  once, over a thousand at 64 clients and 16 servers. Containers get 65536
  open files and a listen queue of 4096; Docker's default of 1024 files
  stalled such rounds for minutes.
- **Memory.** About 55 MB per client at 8 messages of 16 kB. The bulletin keeps
  every post in memory.
- **Docker.** A bridge network takes at most about 1000 containers.

## Limits

- Every client is honest and every server answers, so the canonical set is
  always all clients.
- All containers share the host's CPUs, so compute times for clients that run
  at the same time are slower than on separate machines.
- The roles start from a coordinator request rather than running freely, so
  the phases never overlap.
- Spans across nodes only line up when the nodes share a clock. On separate
  machines, clock skew shifts each node's spans.
