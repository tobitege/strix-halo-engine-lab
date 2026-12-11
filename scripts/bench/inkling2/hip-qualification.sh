#!/usr/bin/env bash
# Collect the default HIP HTTP trials used by qualification-table.py.
set -euo pipefail
if [[ $# != 4 && $# != 5 ]]; then
    echo "usage: $0 BUILD MODEL_DIR FIXTURES NEW_OUT [default|long|q8]" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
source "$here/../common/runlib.sh"
kit_clean_env
server=$1/strix-serve
model=$2/model-00001-of-00001.safetensors
tokenizer=$2/tokenizer.json
fixtures=$3
out=$4
mode=${5:-default}
endpoint="http://127.0.0.1:${PORT:-18197}"
bands=(1024 8192 32768 131072)
case "$mode" in
    default|q8) ;;
    long) bands=(1048512) ;;
    *) kit_die "expected default, long or q8" ;;
esac
[[ -x $server && -s $model && -s $tokenizer ]] || kit_die "need a built strix-serve, model shard and tokenizer"
for n in "${bands[@]}"; do
    [[ -s $fixtures/prompt-$n.ids ]] || kit_die "missing prompt-$n.ids"
done
mkdir -- "$out"
git -C "$KIT_ROOT" rev-parse HEAD > "$out/revision.txt"
sha256sum "$server" "$model" "$tokenizer" > "$out/sha256.txt"

run_case() (
    n=$1 tier=$2 round=$3 route=${4:-default}
    mode_args=()
    if [[ $route == q8 ]]; then mode_args=(--qualify-q8); fi
    dir="$out/http-$n-$tier-$route-$round"
    mkdir -- "$dir"
    setsid "$server" --model inkling2-mini --profile "$tier" --bind 127.0.0.1 --port "${PORT:-18197}" \
        --context "$((n + 64))" --slots 1 -- --checkpoint "$model" --tokenizer "$tokenizer" --backend hip "${mode_args[@]}" \
        > "$dir/server.log" 2>&1 &
    server_pid=$!
    trap 'kit_sampler_stop; kit_stop_group "$server_pid"' EXIT
    printf '%s\n' "$server_pid" > "$dir/pid"
    KIT_SAMPLER_KIND=amd kit_sampler_start "$dir"
    for ((attempt=0; attempt<1800; ++attempt)); do
        kill -0 "$server_pid"
        if curl -fsS --max-time 1 "$endpoint/health" > "$dir/health.json" 2>/dev/null; then break; fi
        sleep 1
    done
    test -s "$dir/health.json"
    "$KIT_PY" "$here/http-qualification.py" "$endpoint" "$fixtures/prompt-$n.ids" "$n" --generate 64 > "$dir/request.json"
    awk '/^VmHWM:/{print $2}' "/proc/$server_pid/status" > "$dir/peak-rss-kib.txt"
    kit_sampler_stop
    [[ ! -s $dir/sampler.error ]] || kit_die "memory sampling failed for ${dir##*/}"
    awk 'NF>=9 && $6~/^[0-9]+$/ && $7~/^[0-9]+$/{if(!n||$6>peak) peak=$6; if(!n||$7<avail) avail=$7; n++}
         END{if(!n) exit 1; print peak, avail}' "$dir/samples.tsv" > "$dir/peak-gtt-bytes-min-available-kib.txt"
    kill -0 "$server_pid"
    trap - EXIT
    kit_stop_group "$server_pid"
)

if [[ $mode == default ]]; then
    for n in "${bands[@]}"; do
        round=0
        for tier in exact fast fast exact exact fast; do
            run_case "$n" "$tier" "$((round+=1))"
        done
    done
    "$KIT_PY" "$here/qualification-table.py" "$out" --require-complete > "$out/hip-qualification.md"
elif [[ $mode == long ]]; then
    run_case "${bands[0]}" exact 1
else
    for n in "${bands[@]}"; do
        for trial in 1 2 3; do
            run_case "$n" exact "q8-control-$trial"
            run_case "$n" fast "$trial" q8
        done
    done
fi
