# shellcheck shell=bash
# Helpers to choose CPUs by NUMA node, sourced by the other scripts.

# Print a sorted, comma-separated list of the numbers read on standard input.
join_cpus() {
    sort --numeric-sort --unique | paste --serial --delimiters=,
}

# Print the first hardware thread of each core in NUMA node $1. The other
# threads of those cores stay unused, so no two benchmark threads share a core.
node_cores() {
    local dir id siblings
    for dir in /sys/devices/system/node/node"$1"/cpu[0-9]*; do
        id=${dir##*cpu}
        siblings=$(<"$dir/topology/thread_siblings_list")
        if [[ ${siblings%%[,-]*} == "$id" ]]; then
            echo "$id"
        fi
    done | join_cpus
}

# Print every CPU of the NUMA nodes other than $1, all threads included.
other_nodes_cpus() {
    local dir
    for dir in /sys/devices/system/node/node[0-9]*; do
        if [[ $dir != */node"$1" ]]; then
            cat "$dir/cpulist"
        fi
    done | paste --serial --delimiters=,
}
