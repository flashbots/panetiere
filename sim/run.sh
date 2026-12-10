#!/usr/bin/env bash
# runs one simulated deployment in docker: a bulletin, the servers, the
# clients and a recipient, each in its own container with its own shaped link,
# then a coordinator that drives the rounds. one json line per round is written
# to $SIM_RESULTS (target/sim/results.jsonl by default); read it with
# sim/analyze.sh.
#
# every setting is an environment variable, for example:
#   SIM_SERVERS=5 SIM_CLIENTS=20 SIM_MESSAGES=10 CLIENT_UP=10mbit sim/run.sh
set -euo pipefail
cd "$(dirname "$0")/.."

SIM_IMAGE=panetiere-sim
source sim/lib.sh

# every container talking to another needs an entry in the kernel's arp
# table, which is shared by the whole host. clients each talk to the servers,
# the bulletin and the coordinator, and those talk back to every client.
arp_needed=$((2 * (SIM_CLIENTS * (SIM_SERVERS + 2) + SIM_CLIENTS + SIM_SERVERS + 2)))
arp_limit=$(cat /proc/sys/net/ipv4/neigh/default/gc_thresh3 2>/dev/null || echo 1024)
if [ "$arp_needed" -gt "$arp_limit" ]; then
    echo "this run needs about $arp_needed arp entries, but the host allows $arp_limit." >&2
    echo "raise the limit (resets on reboot) with:" >&2
    echo "  sudo sysctl -w net.ipv4.neigh.default.gc_thresh1=4096 net.ipv4.neigh.default.gc_thresh2=8192 net.ipv4.neigh.default.gc_thresh3=16384" >&2
    exit 1
fi

# all clients compute at the same time, so past this point they wait on each
# other for cpu and their compute times stop being what one machine would see
if [ -n "$CLIENT_CPUS" ]; then
    wanted=$(awk -v n="$SIM_CLIENTS" -v c="$CLIENT_CPUS" 'BEGIN { printf "%d", n * c + 0.999 }')
    if [ "$wanted" -gt "$(nproc)" ]; then
        echo "warning: $SIM_CLIENTS clients x $CLIENT_CPUS cpus is more than the $(nproc) cpus here;" \
            "client compute times will be inflated" >&2
    fi
fi

out=target/sim
compose="$out/compose.yml"
: "${SIM_RESULTS:=$out/results.jsonl}"
mkdir -p "$out"

cargo build --release -p panetiere-sim
docker build -q -t panetiere-sim sim/docker >/dev/null

url() { echo "http://$1:8080"; }

server_urls=()
for ((i = 0; i < SIM_SERVERS; i++)); do server_urls+=("$(url "server-$i")"); done
client_urls=()
for ((i = 0; i < SIM_CLIENTS; i++)); do client_urls+=("$(url "client-$i")"); done

{
    compose_header "$PWD/target/release/panetiere-sim:/usr/local/bin/panetiere-sim:ro"
    service bulletin BULLETIN bulletin
    for ((i = 0; i < SIM_SERVERS; i++)); do
        service "server-$i" SERVER server "SIM_INDEX: \"$i\"" "SIM_BULLETIN: $(url bulletin)"
    done
    for ((i = 0; i < SIM_CLIENTS; i++)); do
        service "client-$i" CLIENT client "SIM_INDEX: \"$i\"" "SIM_BULLETIN: $(url bulletin)" \
            "SIM_SERVER_URLS: $(join "${server_urls[@]}")"
    done
    service recipient RECIPIENT recipient "SIM_BULLETIN: $(url bulletin)"
    coordinator_service
} >"$compose"

dc() { docker compose -f "$compose" "$@"; }
trap 'dc --profile coordinator down --remove-orphans >/dev/null 2>&1' EXIT

dc up -d --quiet-pull
# packets the host itself drops act like loss nobody asked for, so they are counted
host_drops() {
    local n=0 _cpu dropped _rest
    while read -r _cpu dropped _rest; do n=$((n + 16#$dropped)); done </proc/net/softnet_stat
    echo "$n"
}
drops_before=$(host_drops)
dc run --rm -T coordinator >"$SIM_RESULTS"
echo "results written to $SIM_RESULTS" >&2
drops=$(($(host_drops) - drops_before))
if [ "$drops" -gt 0 ]; then
    echo "warning: the host dropped $drops packets during this run, so links were lossier than set." >&2
    echo "  raise the backlog with: sudo sysctl -w net.core.netdev_max_backlog=30000" >&2
fi
