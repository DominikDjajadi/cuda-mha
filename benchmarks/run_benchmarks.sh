#!/usr/bin/env bash
# Run from any directory; build targets and write fresh benchmark logs.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python3}
mode=${1:-library}
mkdir -p benchmark_results
case "$mode" in
  native)
    make native naive
    while read -r n d h; do
      for method in mha naive; do
        build/bench_"$method" "$n" "$d" "$h" 30 | tee "benchmark_results/native_${method}_${n}_${d}_${h}.txt"
      done
    done < benchmarks/native_workloads.txt
    ;;
  library)
    make library
    while read -r n d h; do
      groups=(all)
      if [[ "$n" == 8192 ]]; then groups=(allocated persistent); fi
      for group in "${groups[@]}"; do
        "$PYTHON" -u benchmarks/bench_workspace_s34.py "$n" "$d" "$h" 60 --lib build/libmha.so --group "$group" | tee "benchmark_results/n${n}_d${d}_h${h}_${group}.txt"
      done
    done < benchmarks/library_workloads.txt
    ;;
  sdpa)
    make library
    while read -r n d h; do
      "$PYTHON" -u benchmarks/bench_sdpa.py "$n" "$d" "$h" 60 --lib build/libmha.so --group persistent | tee "benchmark_results/sdpa_${n}_${d}_${h}.txt"
    done < benchmarks/sdpa_workloads.txt
    ;;
  *) echo "Usage: $0 [native|library|sdpa]" >&2; exit 2;;
esac
