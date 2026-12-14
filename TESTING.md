# Tests and benchmarks

How to test and benchmark Panetière.

## Toolchain

Install rustup 1.28 or newer. In Ubuntu 26.04:

```sh
sudo apt install build-essential curl
curl --proto '=https' --tlsv1.2 --silent --show-error --fail https://sh.rustup.rs | sh
```

In a new shell, install the Rust version and its components from `rust-toolchain.toml`:

```sh
rustup toolchain install
```

## Tests and benches

Add all the target architectures:

```sh
rustup target add x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu riscv64gc-unknown-linux-gnu
```

```sh
RAYON_NUM_THREADS=8 cargo test -j 8
```

KAHE runs on a single 64-bit NTT over its prime modulus; the CS auxiliary
domain uses a two-prime RNS parameter set from `src/rings.rs`, whose 32-bit NTT
channels dispatch to scalar, AVX2, or NEON. CS and NG retain their own
field arithmetic. The discrete Gaussian sampler (`src/dgauss.rs`) has an AVX2
and a scalar kernel; its tests compare both with a plain comparison at every
threshold of its table. Whether the compiled sampler is constant time depends
on the compiler and the target, so `python3 scripts/ct_check.py` checks the
compiled code on the machine it runs on: the tests in `ct` modules run under
Valgrind, which reports any branch or memory access that depends on what they
mark secret, the sample or whether an encoding writes cover traffic, and the
sampler's kernels must contain no division. It needs Valgrind and objdump. CI
runs it with the toolchain that `rust-toolchain.toml` pins, on x86-64 and arm64.

The end-to-end tests in `src/e2e/` are the executable spec: `end_to_end.rs` (full round,
*t*-of-*n*, replay and tampered openings, incomplete posts, thread
invariance), `mse_e2e.rs` (both encodings through every role, with cover
traffic beyond the capacity), `recipient_e2e.rs` (faulty and missing server
entries, faulty posts, more messages than posts, every `RecipientError`).
`tests/smoke.rs` runs one round through the public API only, with every
wire item sent as bytes.

### Lint

CI also checks formatting and runs clippy:

```sh
cargo fmt --all --check
RUSTFLAGS="" cargo clippy --target x86_64-unknown-linux-gnu --all-targets -- -D warnings
RUSTFLAGS="" cargo clippy --target aarch64-unknown-linux-gnu --all-targets -- -D warnings
```

`RUSTFLAGS=""` overrides a local `target-cpu=native`.

### Other architectures

Emulate other architectures with qemu. On Ubuntu 26.04:

```sh
sudo apt install qemu-user
```

For each architecture other than your own, install its linker and C library,
edit the linker and runner in `~/.cargo/config.toml` and run the tests.

To emulate x86-64:

```sh
sudo apt install gcc-x86-64-linux-gnu libc6-dev-amd64-cross
```

```toml
[target.x86_64-unknown-linux-gnu]
linker = "x86_64-linux-gnu-gcc"
runner = "qemu-x86_64 -L /usr/x86_64-linux-gnu"
```

```sh
RUSTFLAGS="" cargo test --target x86_64-unknown-linux-gnu
```

To emulate aarch64:

```sh
sudo apt install gcc-aarch64-linux-gnu libc6-dev-arm64-cross
```

```toml
[target.aarch64-unknown-linux-gnu]
linker = "aarch64-linux-gnu-gcc"
runner = "qemu-aarch64 -L /usr/aarch64-linux-gnu"
```

```sh
RUSTFLAGS="" cargo test --target aarch64-unknown-linux-gnu
```

To emulate riscv64:

```sh
sudo apt install gcc-riscv64-linux-gnu libc6-dev-riscv64-cross
```

```toml
[target.riscv64gc-unknown-linux-gnu]
linker = "riscv64-linux-gnu-gcc"
runner = "qemu-riscv64 -L /usr/riscv64-linux-gnu"
```

```sh
RUSTFLAGS="" cargo test --target riscv64gc-unknown-linux-gnu
```

## Paper benchmark

`bench/` is a separate package in the workspace, `paper_bench`. It measures the compute time of each role at the paper's parameters, through the public API only. For each combination of encoding, number of clients, number of servers and message size, it times one client, one server and the recipient, from the bytes each receives to the bytes it sends, and reports the exact length of every message.

```sh
cargo build --release -p paper_bench
RAYON_NUM_THREADS=8 taskset -c 0-7 target/release/paper_bench
```

It prints one table per setting and rewrites the CSV file after each one, so a run that is stopped early keeps what it measured. Both start with a line that records the revision, compiler, CPU, the CPUs the process may use, threads, repetitions and seed. Pinning with `taskset` is optional; it keeps runs comparable.

The settings are environment variables, all optional:

| Variable | Default | Meaning |
|---|---|---|
| `PAPER_ENCODINGS` | `ng,iblt` | multiset encodings |
| `PAPER_CLIENTS` | `100,300,300x100` | client counts: `ρ`, or `ρxC` for ρ clients of which C send a message and ρ − C send cover traffic |
| `PAPER_SERVERS` | `8,16,32` | server counts γ |
| `PAPER_MESSAGE_BYTES` | `4096,16384` | frame sizes `L` in bytes (messages of up to `L` − 4 bytes) |
| `PAPER_REPETITIONS` | `5` | timed repetitions per role; odd, so the median is a measured value |
| `PAPER_SEED` | `0` | seed, hashed into every setting's inputs |
| `PAPER_CSV` | `paper_bench.csv` | output file |
| `RAYON_NUM_THREADS` | all CPUs | threads |

The default grid is the paper's, 36 settings, and takes about 5 minutes on a laptop. For a single setting:

```sh
PAPER_ENCODINGS=ng PAPER_CLIENTS=100 PAPER_SERVERS=8 PAPER_MESSAGE_BYTES=4096 target/release/paper_bench
```

## Weekly benchmark

`scripts/weekly-benchmark/` runs the paper benchmark and the Criterion benchmarks once a week on a dedicated host with two NUMA nodes, in an Incus container on Ubuntu 26.04.

The container gets one hardware thread of each core of NUMA node 1, and the benchmarks use 8 of them, with their memory on the same node. The other hardware threads of those cores stay unused. During the run, `run.sh` sets the frequency governor of those CPUs to `performance` and moves the host's own processes (`system.slice` and `user.slice`) to node 0, and then puts both back. Virtual machines in `machine.slice` are not moved.

The container has `security.nesting=true`. Without it, under the AppArmor profile of Incus 6.0, systemd in Ubuntu 26.04 never finishes starting and the container gets no network.

Set it up once, as root on the host, from a checkout of this repository:

```sh
sudo apt install incus
sudo incus admin init --preseed < scripts/weekly-benchmark/incus-preseed.yaml
sudo scripts/weekly-benchmark/create-container.sh
sudo install --directory /usr/local/lib/panetiere-benchmark
sudo install --target-directory=/usr/local/lib/panetiere-benchmark scripts/weekly-benchmark/run.sh scripts/weekly-benchmark/cpus.sh
sudo install --mode=644 --target-directory=/etc/systemd/system scripts/weekly-benchmark/panetiere-benchmark.service scripts/weekly-benchmark/panetiere-benchmark.timer
sudo systemctl daemon-reload
sudo systemctl enable --now panetiere-benchmark.timer
```

The timer runs every Sunday at 03:00 UTC. To run it now:

```sh
sudo systemctl start panetiere-benchmark.service
```

Each run makes a directory in `/var/lib/panetiere-benchmark`, named by its start time in UTC, with `host.txt` (the host's state and the commit measured), `run.log`, `paper_bench.csv` and `criterion.tar.gz`. Criterion compares each run with the one before, as its results stay in the container.

The settings are environment variables, all optional. Set them with `sudo systemctl edit panetiere-benchmark.service`, as `Environment=` lines under `[Service]`:

| Variable | Default | Meaning |
|---|---|---|
| `BENCHMARK_CONTAINER` | `panetiere-benchmark` | container name |
| `BENCHMARK_NODE` | `1` | NUMA node for the container's CPUs and the benchmarks' memory |
| `BENCHMARK_MEMORY` | `128GiB` | container memory limit, for `create-container.sh` |
| `BENCHMARK_THREADS` | `8` | threads, and CPUs the benchmarks run on |
| `BENCHMARK_REF` | `origin/main` | revision to measure |
| `BENCHMARK_RESULTS` | `/var/lib/panetiere-benchmark` | where the results go |
| `BENCHMARK_RESERVE` | `yes` | `no` leaves the host's processes on the container's node |
| `BENCHMARK_TURBO` | `off` | turns off turbo on the whole host during the run, for steadier numbers; `keep` leaves it as it is |
| `BENCHMARK_RUSTFLAGS` | empty, as in CI | for example `-C target-cpu=native` |
| `PAPER_*` | see above, except `PAPER_REPETITIONS=31` in the unit, for steadier medians | passed to `paper_bench`, except `PAPER_CSV` |
