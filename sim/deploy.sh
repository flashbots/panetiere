#!/usr/bin/env bash
# runs one simulated deployment across several machines, reached over ssh.
# like run.sh, each node gets its own container with its own shaped link, but
# the containers are spread over the hosts listed in $SIM_HOSTS, and nodes
# reach each other at <host>:<port>. the coordinator runs on the bulletin's
# host. one json line per round is written to $SIM_RESULTS.
#
# the hosts file names the machines for each role, for example:
#   bulletin  sim-a
#   recipient sim-b
#   server    sim-c sim-d
#   client    sim-e sim-f
# servers and clients are spread over their hosts in turn. every host needs
# docker, the ifb and sch_netem kernel modules, and must reach the others on
# the node ports. check the hosts first with:
#   SIM_HOSTS=hosts.txt sim/deploy.sh check
#
# every run.sh setting works here too, for example:
#   SIM_HOSTS=hosts.txt SIM_CLIENTS=16 SIM_ROUNDS=2 sim/deploy.sh
set -euo pipefail
cd "$(dirname "$0")/.."

: "${SIM_HOSTS:?set SIM_HOSTS to a file naming the hosts for each role}"
SIM_IMAGE=panetiere-sim-deploy
source sim/lib.sh

# reads the hosts for one role from the hosts file
hosts_for() {
    awk -v role="$1" '$1 == role { for (i = 2; i <= NF; i++) print $i }' "$SIM_HOSTS"
}
mapfile -t bulletin_hosts < <(hosts_for bulletin)
mapfile -t recipient_hosts < <(hosts_for recipient)
mapfile -t server_hosts < <(hosts_for server)
mapfile -t client_hosts < <(hosts_for client)
for role in bulletin recipient server client; do
    if [ -z "$(hosts_for "$role")" ]; then
        echo "$SIM_HOSTS names no host for $role" >&2
        exit 1
    fi
done
bulletin_host=${bulletin_hosts[0]}
recipient_host=${recipient_hosts[0]}
mapfile -t all_hosts < <(printf '%s\n' "$bulletin_host" "$recipient_host" \
    "${server_hosts[@]}" "${client_hosts[@]}" | sort -u)

# runs a command on a host. SIM_SSH_DOMAIN is added to the name for ssh only,
# for when the hosts reach each other by short name but this machine does not.
# SIM_SSH_USER is the user to log in as, if not the same as here.
on() {
    local host=$1
    shift
    ssh -o BatchMode=yes "${SIM_SSH_USER:+$SIM_SSH_USER@}$host${SIM_SSH_DOMAIN:-}" "$@"
}

# waits for background jobs and fails if any of them failed
wait_all() {
    local failed=0 pid
    for pid in $(jobs -p); do wait "$pid" || failed=1; done
    return "$failed"
}

if [ "${1:-}" = check ]; then
    for host in "${all_hosts[@]}"; do
        if on "$host" 'sudo docker version -f "docker {{.Server.Version}}" &&
            sudo modprobe ifb && sudo modprobe sch_netem && echo "ifb and netem ok" &&
            (timedatectl show -p NTPSynchronized --value | sed "s/^/clock synced: /")'; then
            echo "$host ok"
        else
            echo "$host is not ready" >&2
        fi
    done
    exit 0
fi

# each node gets its own port, so several can share a host
bulletin_port=8080
recipient_port=8081
server_port() { echo $((8100 + $1)); }
client_port() { echo $((9000 + $1)); }
server_host() { echo "${server_hosts[$(($1 % ${#server_hosts[@]}))]}"; }
client_host() { echo "${client_hosts[$(($1 % ${#client_hosts[@]}))]}"; }

# only the hosts this run puts a node on, so a hosts file can list spares
mapfile -t all_hosts < <({
    echo "$bulletin_host"
    echo "$recipient_host"
    for ((i = 0; i < SIM_SERVERS; i++)); do server_host "$i"; done
    for ((i = 0; i < SIM_CLIENTS; i++)); do client_host "$i"; done
} | sort -u)

# nodes reach each other by address, not by name: a round opens hundreds of
# connections at once, and name lookups that burst get dropped and retried
# seconds later, which stalls the round.
out=target/sim/deploy
rm -rf "$out"
mkdir -p "$out/addr"
for host in "${all_hosts[@]}"; do
    on "$host" "hostname -I | cut -d' ' -f1" >"$out/addr/$host" &
done
wait_all
declare -A addr
for host in "${all_hosts[@]}"; do
    addr[$host]=$(<"$out/addr/$host")
    if [ -z "${addr[$host]}" ]; then
        echo "could not read the address of $host" >&2
        exit 1
    fi
done
server_urls=()
for ((i = 0; i < SIM_SERVERS; i++)); do
    server_urls+=("http://${addr[$(server_host "$i")]}:$(server_port "$i")")
done
client_urls=()
for ((i = 0; i < SIM_CLIENTS; i++)); do
    client_urls+=("http://${addr[$(client_host "$i")]}:$(client_port "$i")")
done
bulletin_url="http://${addr[$bulletin_host]}:$bulletin_port"
# coordinator_service names nodes through url()
url() {
    case $1 in
    bulletin) echo "$bulletin_url" ;;
    recipient) echo "http://${addr[$recipient_host]}:$recipient_port" ;;
    esac
}

: "${SIM_RESULTS:=target/sim/results.jsonl}"

# one compose file per host, holding only that host's nodes
for host in "${all_hosts[@]}"; do compose_header >"$out/$host.yml"; done
PORT=$bulletin_port service bulletin BULLETIN bulletin >>"$out/$bulletin_host.yml"
coordinator_service >>"$out/$bulletin_host.yml"
PORT=$recipient_port service recipient RECIPIENT recipient "SIM_BULLETIN: $bulletin_url" \
    >>"$out/$recipient_host.yml"
for ((i = 0; i < SIM_SERVERS; i++)); do
    PORT=$(server_port "$i") service "server-$i" SERVER server "SIM_INDEX: \"$i\"" \
        "SIM_BULLETIN: $bulletin_url" >>"$out/$(server_host "$i").yml"
done
for ((i = 0; i < SIM_CLIENTS; i++)); do
    PORT=$(client_port "$i") service "client-$i" CLIENT client "SIM_INDEX: \"$i\"" \
        "SIM_BULLETIN: $bulletin_url" "SIM_SERVER_URLS: $(join "${server_urls[@]}")" \
        >>"$out/$(client_host "$i").yml"
done

# the image carries the binary, since the hosts do not have this checkout
cargo build --release -p panetiere-sim
mkdir -p "$out/image"
cp sim/docker/entrypoint.sh target/release/panetiere-sim "$out/image/"
sed 's|^ENTRYPOINT|COPY panetiere-sim /usr/local/bin/panetiere-sim\nENTRYPOINT|' \
    sim/docker/Dockerfile >"$out/image/Dockerfile"
docker build -q -t "$SIM_IMAGE" "$out/image" >/dev/null
image_id=$(docker image inspect -f '{{.Id}}' "$SIM_IMAGE")
docker save "$SIM_IMAGE" | gzip >"$out/image.tar.gz"

# the image is only copied to hosts that do not have this exact build yet
echo "setting up ${#all_hosts[@]} hosts" >&2
for host in "${all_hosts[@]}"; do
    {
        if [ "$(on "$host" "sudo docker image inspect -f '{{.Id}}' $SIM_IMAGE 2>/dev/null")" != "$image_id" ]; then
            on "$host" 'sudo docker load -q' <"$out/image.tar.gz" >/dev/null
        fi
        on "$host" 'mkdir -p panetiere-sim && cat > panetiere-sim/compose.yml' <"$out/$host.yml"
    } &
done
wait_all

dc() {
    local host=$1
    shift
    on "$host" sudo docker compose -f panetiere-sim/compose.yml "$@"
}
stop_all() {
    for host in "${all_hosts[@]}"; do
        dc "$host" --profile coordinator down --remove-orphans >/dev/null 2>&1 &
    done
    wait
}
trap stop_all EXIT

for host in "${all_hosts[@]}"; do dc "$host" up -d --quiet-pull & done
wait_all
dc "$bulletin_host" run --rm -T coordinator >"$SIM_RESULTS"
echo "results written to $SIM_RESULTS" >&2
