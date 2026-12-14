#!/usr/bin/env bash
# Runs the weekly benchmark in the container that create-container.sh made,
# and copies the results to the host. Run it as root on the benchmark host;
# the systemd timer in this directory runs it once a week. See TESTING.md.
#
# While it runs, it sets the CPU frequency governor of the container's CPUs to
# `performance`, turns off turbo on the whole host, and keeps the host's own
# processes off the container's NUMA node, and it puts them back when it ends.
set -euo pipefail

here=$(dirname "$(readlink --canonicalize "$0")")
source "$here/cpus.sh"

name=${BENCHMARK_CONTAINER:-panetiere-benchmark}
node=${BENCHMARK_NODE:-1}
threads=${BENCHMARK_THREADS:-8}
ref=${BENCHMARK_REF:-origin/main}
results=${BENCHMARK_RESULTS:-/var/lib/panetiere-benchmark}
# yes: move system.slice and user.slice off the node during the run.
reserve=${BENCHMARK_RESERVE:-yes}
# off: turn off turbo during the run, for steadier numbers.
turbo=${BENCHMARK_TURBO:-off}
# Compiler flags for the benchmark builds; empty, as in CI.
rustflags=${BENCHMARK_RUSTFLAGS:-}

container_cpus=$(incus config get "$name" limits.cpu)
benchmark_cpus=$(tr , '\n' <<<"$container_cpus" | head --lines="$threads" | paste --serial --delimiters=,)
if (( $(tr , '\n' <<<"$benchmark_cpus" | wc --lines) < threads )); then
    echo "Container $name has fewer than $threads CPUs: $container_cpus" >&2
    exit 1
fi

out="$results/$(date --utc +%Y-%m-%dT%H%MZ)"
mkdir --parents "$out"
exec > >(tee "$out/run.log") 2>&1

# Put the host back as it was, whatever happens.
declare -A old_governor=()
old_no_turbo=
old_system_cpus=
old_user_cpus=
restore() {
    local policy
    for policy in "${!old_governor[@]}"; do
        echo "${old_governor[$policy]}" >"$policy/scaling_governor" || true
    done
    if [[ -n $old_no_turbo ]]; then
        echo "$old_no_turbo" >/sys/devices/system/cpu/intel_pstate/no_turbo || true
    fi
    if [[ $reserve == yes ]]; then
        systemctl set-property --runtime system.slice AllowedCPUs="$old_system_cpus" || true
        systemctl set-property --runtime user.slice AllowedCPUs="$old_user_cpus" || true
    fi
}
trap restore EXIT
trap 'exit 1' TERM INT

if [[ $reserve == yes ]]; then
    old_system_cpus=$(systemctl show --property=AllowedCPUs --value system.slice)
    old_user_cpus=$(systemctl show --property=AllowedCPUs --value user.slice)
    others=$(other_nodes_cpus "$node")
    systemctl set-property --runtime system.slice AllowedCPUs="$others"
    systemctl set-property --runtime user.slice AllowedCPUs="$others"
fi
for cpu in $(tr , ' ' <<<"$container_cpus"); do
    [[ -e /sys/devices/system/cpu/cpu$cpu/cpufreq/scaling_governor ]] || continue
    policy=$(readlink --canonicalize "/sys/devices/system/cpu/cpu$cpu/cpufreq")
    if [[ -z ${old_governor[$policy]+set} ]]; then
        old_governor[$policy]=$(<"$policy/scaling_governor")
        echo performance >"$policy/scaling_governor"
    fi
done
if [[ $turbo == off && -w /sys/devices/system/cpu/intel_pstate/no_turbo ]]; then
    old_no_turbo=$(</sys/devices/system/cpu/intel_pstate/no_turbo)
    echo 1 >/sys/devices/system/cpu/intel_pstate/no_turbo
fi

{
    echo "date: $(date --utc --iso-8601=seconds)"
    echo "host: $(hostname)"
    echo "kernel: $(uname --kernel-release)"
    echo "microcode: $(grep --max-count=1 microcode /proc/cpuinfo | cut --delimiter=: --fields=2)"
    echo "container: $name, CPUs $container_cpus"
    echo "benchmark CPUs: $benchmark_cpus, memory node $node, threads $threads"
    echo "governor: $(cat /sys/devices/system/cpu/cpu"${benchmark_cpus%%,*}"/cpufreq/scaling_governor 2>/dev/null || echo none)"
    echo "no_turbo: $(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null || echo none)"
    echo "host slices reserved: $reserve"
    echo "RUSTFLAGS: $rustflags"
    echo "load: $(cat /proc/loadavg)"
    if command -v virsh >/dev/null; then
        echo "running VMs: $(virsh --connect qemu:///system list --name | awk NF | wc --lines)"
    fi
} | tee "$out/host.txt"

# PAPER_* variables set on the host pass through, for a shorter run.
paper_env=()
for variable in $(compgen -e PAPER_); do
    [[ $variable == PAPER_CSV ]] || paper_env+=(--env "$variable=${!variable}")
done

# `incus exec --user` takes a numeric ID and doesn't set HOME.
uid=$(incus exec "$name" -- id --user benchmark)
incus exec "$name" --user "$uid" --group "$uid" --cwd /home/benchmark/panetiere \
    --env HOME=/home/benchmark --env RUSTFLAGS="$rustflags" --env REF="$ref" \
    --env CPUS="$benchmark_cpus" --env NODE="$node" --env THREADS="$threads" \
    "${paper_env[@]}" -- bash -s <<'EOF'
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH" CARGO_TERM_COLOR=never
pinned=(numactl --physcpubind="$CPUS" --membind="$NODE" env RAYON_NUM_THREADS="$THREADS")
git fetch --quiet origin
git checkout --quiet --detach "$REF"
git log --oneline --max-count=1
rustup toolchain install --no-self-update
cargo build --release --locked --package paper_bench
cargo bench --locked --package panetiere --bench ring_kernels --no-run
rm --force paper_bench.csv
"${pinned[@]}" PAPER_CSV=paper_bench.csv target/release/paper_bench
"${pinned[@]}" cargo bench --locked --package panetiere --bench ring_kernels
EOF

incus file pull "$name/home/benchmark/panetiere/paper_bench.csv" "$out/"
incus exec "$name" -- tar --create --gzip --directory=/home/benchmark/panetiere/target criterion >"$out/criterion.tar.gz"
# The checkout happens in the container, so the commit is known only now.
commit=$(incus exec "$name" --user "$uid" --group "$uid" --env HOME=/home/benchmark \
    -- git -C /home/benchmark/panetiere rev-parse HEAD)
echo "commit: $commit" | tee --append "$out/host.txt"
echo "Results in $out"
