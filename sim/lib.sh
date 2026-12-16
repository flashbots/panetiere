# shared by run.sh and deploy.sh: the settings, and functions that write the
# compose services for each node. meant to be sourced.

: "${SIM_SEED:=0}"
: "${SIM_SERVERS:=4}"
: "${SIM_CLIENTS:=8}"
: "${SIM_MESSAGES:=$SIM_CLIENTS}"
: "${SIM_MESSAGE_BYTES:=32}"
: "${SIM_ENCODING:=iblt}"
: "${SIM_ROUNDS:=1}"
: "${SIM_LABEL:=}"

# link profiles: one-way delay, loss, upload and download rate per role.
# an empty value leaves that part of the link unshaped.
: "${BULLETIN_DELAY=5ms}" "${BULLETIN_LOSS=}" "${BULLETIN_UP=1gbit}" "${BULLETIN_DOWN=1gbit}"
: "${SERVER_DELAY=10ms}" "${SERVER_LOSS=}" "${SERVER_UP=1gbit}" "${SERVER_DOWN=1gbit}"
: "${CLIENT_DELAY=40ms}" "${CLIENT_LOSS=}" "${CLIENT_UP=20mbit}" "${CLIENT_DOWN=100mbit}"
: "${RECIPIENT_DELAY=40ms}" "${RECIPIENT_LOSS=}" "${RECIPIENT_UP=20mbit}" "${RECIPIENT_DOWN=100mbit}"

# cpu budget per node, as if each node were its own machine with this many
# cores. empty means no limit, and the node's thread pool assumes it has the
# whole host.
: "${BULLETIN_CPUS=}" "${SERVER_CPUS=4}" "${CLIENT_CPUS=1}" "${RECIPIENT_CPUS=8}"
: "${SIM_READY_TIMEOUT_SECS:=120}"
: "${SIM_ROUND_TIMEOUT_SECS:=600}"

join() { local IFS=,; echo "$*"; }

# writes the compose header. $1 is how the containers get the binary: a
# volume line, or nothing when the image already holds it.
compose_header() {
    cat <<YAML
name: panetiere-sim
x-setup: &setup
  SIM_SEED: "$SIM_SEED"
  SIM_SERVERS: "$SIM_SERVERS"
  SIM_CLIENTS: "$SIM_CLIENTS"
  SIM_MESSAGES: "$SIM_MESSAGES"
  SIM_MESSAGE_BYTES: "$SIM_MESSAGE_BYTES"
  SIM_ENCODING: "$SIM_ENCODING"
  RUST_LOG: "\${RUST_LOG:-info}"
x-node: &node
  image: $SIM_IMAGE
  cap_add: [NET_ADMIN]
  # every connection is an open file, and the bulletin holds one per client
  # and server request at once; docker's default of 1024 stalls big rounds
  ulimits:
    nofile: 65536
YAML
    if [ -n "${1:-}" ]; then
        echo "  volumes:"
        echo "    - $1"
    fi
    echo "services:"
}

# writes one service. $1 name, $2 link profile prefix, $3 role, rest are extra
# env lines. with PORT set, the node is also reachable on that host port.
service() {
    local name=$1 profile=$2 role=$3
    shift 3
    local delay="${profile}_DELAY" loss="${profile}_LOSS" up="${profile}_UP" down="${profile}_DOWN"
    local cpus_var="${profile}_CPUS"
    local cpus="${!cpus_var}"
    cat <<YAML
  $name:
    <<: *node
    command: ["$role"]
YAML
    if [ -n "${PORT:-}" ]; then echo "    ports: [\"$PORT:8080\"]"; fi
    if [ -n "$cpus" ]; then
        # the thread pool is sized to the budget so it does not fight itself
        local threads
        threads=$(awk -v c="$cpus" 'BEGIN { t = int(c + 0.999); print (t < 1 ? 1 : t) }')
        echo "    cpus: $cpus"
        echo "    environment:"
        echo "      RAYON_NUM_THREADS: \"$threads\""
    else
        echo "    environment:"
    fi
    cat <<YAML
      <<: *setup
      NET_DELAY: "${!delay}"
      NET_LOSS: "${!loss}"
      NET_UP: "${!up}"
      NET_DOWN: "${!down}"
      SIM_CPUS: "$cpus"
YAML
    for line in "$@"; do echo "      $line"; done
}

# writes the coordinator service, which only starts with `run`.
coordinator_service() {
    cat <<YAML
  coordinator:
    <<: *node
    profiles: [coordinator]
    command: ["coordinator"]
    environment:
      <<: *setup
      SIM_ROUNDS: "$SIM_ROUNDS"
      SIM_LABEL: "$SIM_LABEL"
      SIM_READY_TIMEOUT_SECS: "$SIM_READY_TIMEOUT_SECS"
      SIM_ROUND_TIMEOUT_SECS: "$SIM_ROUND_TIMEOUT_SECS"
      SIM_BULLETIN: $(url bulletin)
      SIM_SERVER_URLS: $(join "${server_urls[@]}")
      SIM_CLIENT_URLS: $(join "${client_urls[@]}")
      SIM_RECIPIENT: $(url recipient)
YAML
}
