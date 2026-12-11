#!/usr/bin/env bash
# Run from the project root (or place this script in the project root).
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

output="${1:-cuda_mha_submission.zip}"
[[ "$output" = /* ]] || output="$PWD/$output"

for item in README.md Makefile src benchmarks; do
    if [[ ! -e "$item" ]]; then
        printf 'Missing required submission item: %s\n' "$item" >&2
        exit 1
    fi
done

# Build a fresh archive so deleted files cannot survive from a previous run.
# Include source and reproduction instructions, not binaries or local caches.
tmpdir=$(mktemp -d)
trap 'rm -rf -- "$tmpdir"' EXIT
zip -q -r "$tmpdir/submission.zip" README.md Makefile src benchmarks \
    -x '*/__pycache__/*' '*/__pycache__/' '*.pyc' '*.pyo' \
       '*.o' '*.obj' '*.so' '*.so.*' '*.a' '*.exe' '*.dll' \
       '*/build/*' '*/build/' '*/.git/*' '*/.DS_Store' \
       '*.ncu-rep' '*.nsys-rep' '*.qdrep' '*.sqlite' '*.zip' \
       '*/.venv/*' '*/.venv/'
zip -T "$tmpdir/submission.zip"
mkdir -p -- "$(dirname -- "$output")"
mv -f -- "$tmpdir/submission.zip" "$output"
printf '\nCreated %s\n\n' "$output"
unzip -l "$output"
