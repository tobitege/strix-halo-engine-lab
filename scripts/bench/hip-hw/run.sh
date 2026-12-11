#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 ]]; then
    printf 'usage: %s {build|smoke|timing} BUILD_DIR\n' "$0" >&2
    exit 2
fi
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
case $1 in
    build)
        mkdir -p -- "$2"
        out=$(cd -- "$2" && pwd)
        cd -- "$out"
        "${HIPCC:-hipcc}" --offload-arch=gfx1151 -std=c++20 -O3 -pthread \
            -mno-wavefrontsize64 -fno-fast-math -ffp-contract=off -fdenormal-fp-math=ieee \
            -Rpass-analysis=kernel-resource-usage -save-temps=obj \
            -I"$root/include" -I"$root/src" "$root/scripts/bench/hip-hw/bench.hip" -o hip-hw-bench
        ;;
    smoke)
        status=0
        for arm in q4 copy moe; do
            "$2/hip-hw-bench" "$arm" --check-only || status=1
        done
        exit "$status"
        ;;
    timing)
        exec "$2/hip-hw-bench" all
        ;;
    *)
        printf 'unknown action %s\n' "$1" >&2
        exit 2
        ;;
esac
