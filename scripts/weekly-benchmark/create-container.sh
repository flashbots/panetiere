#!/usr/bin/env bash
# Creates the Incus container for the weekly benchmark on the benchmark host.
# Run it as root, once, after `incus admin init`. See TESTING.md.
#
# The container gets one hardware thread of each core in one NUMA node, so it
# shares no core with the host, and a clone of the repository for the user
# `benchmark`.
set -euo pipefail

here=$(dirname "$(readlink --canonicalize "$0")")
source "$here/cpus.sh"

name=${BENCHMARK_CONTAINER:-panetiere-benchmark}
node=${BENCHMARK_NODE:-1}
memory=${BENCHMARK_MEMORY:-128GiB}
image=${BENCHMARK_IMAGE:-images:ubuntu/26.04}
repo=${BENCHMARK_REPO:-https://github.com/flashbots/panetiere.git}

cpus=$(node_cores "$node")
if [[ -z $cpus ]]; then
    echo "NUMA node $node has no CPUs" >&2
    exit 1
fi
echo "Container $name: CPUs $cpus (node $node), memory $memory"

# Nesting: systemd 259 in Ubuntu 26.04 sandboxes services in user namespaces,
# and without nesting the AppArmor profile of Incus 6.0 blocks signals to
# them, so systemd-networkd never starts and the container has no network.
incus launch "$image" "$name" \
    --config security.nesting=true \
    --config limits.cpu="$cpus" \
    --config limits.memory="$memory" \
    --config limits.memory.swap=false \
    --config boot.autostart=true

# Wait for the network before installing packages.
for _ in $(seq 60); do
    if incus exec "$name" -- getent hosts archive.ubuntu.com >/dev/null; then
        break
    fi
    sleep 1
done

incus exec "$name" -- apt-get update --quiet
incus exec "$name" -- env DEBIAN_FRONTEND=noninteractive \
    apt-get install --quiet --yes build-essential ca-certificates curl git numactl
incus exec "$name" -- useradd --create-home --shell /bin/bash benchmark

# rustup installs the toolchain that rust-toolchain.toml names on each run.
# `incus exec --user` takes a numeric ID and doesn't set HOME.
uid=$(incus exec "$name" -- id --user benchmark)
incus exec "$name" --user "$uid" --group "$uid" --cwd /home/benchmark \
    --env HOME=/home/benchmark --env REPO="$repo" -- bash -s <<'EOF'
set -euo pipefail
curl --proto '=https' --tlsv1.2 --silent --show-error --fail https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain none
git clone --quiet "$REPO" panetiere
EOF
echo "Container $name is ready"
