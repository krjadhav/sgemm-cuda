#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} == --dry-run ]]; then exec scripts/bench.sh --dry-run; fi
mkdir -p results
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv | tee results/device.csv
arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')
make ARCH="$arch"
status=0
scripts/bench.sh || status=$?
[[ $status == 0 || $status == 2 ]] || exit "$status"
if command -v ncu >/dev/null; then
    metric=lts__t_sector_hit_rate.pct
    echo factor,hit_rate > results/l2.csv
    for factor in 1 2 4 8; do
        file=results/ncu-swizzle-$factor.csv
        if ncu --csv --page raw --metrics "$metric" --launch-count 1 --log-file "$file" \
            build/sgemm_bench --kernel 9 --size 4092 --swizzle "$factor" --no-check --iters 1; then
            python3 - "$factor" "$file" "$metric" >> results/l2.csv <<'PY'
import csv, sys
factor, path, metric = sys.argv[1:]
with open(path) as f:
    for row in csv.reader(f):
        if metric in row:
            column = row.index(metric)
            break
    else:
        sys.exit("L2 metric unavailable")
    for row in csv.reader(f):
        if len(row) > column and row[0].isdigit():
            print(f"{factor},{float(row[column]):g}")
            break
PY
        else
            echo "L2 counters unavailable; see $file" >&2
            break
        fi
    done
fi
python3 scripts/plot.py --blog
scripts/dump_sass.sh build/sgemm_bench
exit "$status"
