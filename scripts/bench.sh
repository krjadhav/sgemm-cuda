#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")/.."
bin=${BENCH_BIN:-build/sgemm_bench}
out=${RESULTS_DIR:-results}
dry=false
if [[ ${1:-} == --dry-run ]]; then dry=true; shift; fi
[[ $# == 0 ]] || exit 1
if ! $dry; then
    mkdir -p "$out"
    printf 'kernel,name,m,n,k,iters,ms,gflops,checked,max_abs,max_rel,status\n' > "$out/bench.csv"
    : > "$out/autotune.log"
fi
kernels=({1..12})
if $dry; then
    kernels+=(0)
elif "$bin" --kernel 0 --size 128 --iters 1 --csv >/dev/null 2>&1; then
    kernels+=(0)
fi
failed=0
for size in 128 512 1024 2048 4092 8192; do
    for kernel in "${kernels[@]}"; do
        args=(--kernel "$kernel" --size "$size" --iters 50 --csv)
        if [[ $kernel == 12 && $size == 4092 ]]; then
            args+=(--errors "$out/k12-errors.csv")
        fi
        if $dry; then echo "$bin ${args[*]}"; continue; fi
        rc=0
        row=$("$bin" "${args[@]}" 2> >(tee -a "$out/autotune.log" >&2)) || rc=$?
        case $rc in
            0) status=pass ;;
            2) status=fail; failed=2 ;;
            *) exit "$rc" ;;
        esac
        if [[ $kernel == 12 && $row != *k10_fallback* ]]; then
            if ! awk -F, '{exit !($11+0 <= 1e-5)}' <<< "$row"; then status=fail; failed=2; fi
        fi
        printf '%s,%s\n' "$row" "$status" >> "$out/bench.csv"
    done
done
exit "$failed"
