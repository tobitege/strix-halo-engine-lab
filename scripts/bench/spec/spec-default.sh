#!/usr/bin/env bash
# Speculation-default check of one served engine (any backend, single node or pair): the production command with its
# default drafting (arm "on") against the same command with drafting off (arm "off", STRIX_MTP=0), same greedy request.
# Speculation never changes greedy output: the completions must be identical (IDENTITY PASS); GAIN is the ON / OFF
# decode rate of the default route. Optional lever arms (--arm NAME:VAR=VALUE[,VAR=VALUE]) run the default command with
# those variables and are compared with "on" (ids must stay identical; GAIN = lever / default).
#
#   spec-default.sh --engine NAME --port P --model MODEL_NAME [--concurrency 1] [--max-tokens 300]
#                   [--prompt-file F (default prompts/classes/prose.txt)] [--ready-path /v1/models | --ready-log REGEX]
#                   [--peer-cmd 'RANK1 SERVER CMD'] [--arm NAME:VAR=VALUE[,VAR=VALUE]]... [--order off,on]
#                   -- SERVER_CMD...
#
# Each arm is one serve-decode.sh start (common/serve-decode.sh: preflight, sampler, receipts, validity) with
# spec_identity.py as its client. Arm variables reach rank 0 through KIT_KEEP_ENV and rank 1 through an `env` prefix of
# the peer command. Output: KIT_OUT/<engine>-<arm>/ (receipts) and KIT_OUT/<engine>-summary.txt with the lines
#   SPEC-ARM label=<arm> ...   IDENTITY <engine>[:<arm>] C=<c> PASS|FAIL   GAIN <engine>[:<arm>] C=<c> decode=x agg=y
# Exit 1 when any identity fails or an arm did not complete. Hosts, binaries and models come from the arguments.
set -u
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../../.." && pwd)
engine='' port='' model='' conc=1 maxt=300 prompt=$root/scripts/bench/prompts/classes/prose.txt ready=() peer_cmd='' order=off,on
arms=()
while (($#)); do
    case $1 in
        --engine) engine=$2 ;; --port) port=$2 ;; --model) model=$2 ;; --concurrency) conc=$2 ;; --max-tokens) maxt=$2 ;;
        --prompt-file) prompt=$2 ;; --ready-path) ready=(--ready-path "$2") ;; --ready-log) ready=(--ready-log "$2") ;;
        --peer-cmd) peer_cmd=$2 ;; --arm) arms+=("$2") ;; --order) order=$2 ;;
        --) shift; break ;;
        *) echo "spec-default: unknown option $1" >&2; exit 2 ;;
    esac
    shift 2
done
[[ -n $engine && -n $port && -n $model && $# -gt 0 && -s $prompt ]] || { sed -n '2,15p' "$0" >&2; exit 2; }
out=${KIT_OUT:-bench-out}; mkdir -p -- "$out"; sum=$out/$engine-summary.txt; : >"$sum"
py=${KIT_PYTHON:-python3}
client() {  # arm label
    printf '%q -I %q run --url "$KIT_URL" --model %q --prompt-file %q --max-tokens %d --concurrency %d --label %q'         "$py" "$here/spec_identity.py" "$model" "$prompt" "$maxt" "$conc" "$1"
    printf ' --out "$KIT_RUN_DIR/spec.json" --client-result "$KIT_RUN_DIR/client-result.json"'
}

run_arm() {  # name "VAR=VALUE,..." (empty: the production command)
    local name=$1 vars=$2 keep="${KIT_KEEP_ENV:-}" pfx='' peer=() kv
    local -a assign=()
    [[ -z $vars ]] || IFS=, read -ra assign <<<"$vars"
    for kv in "${assign[@]}"; do keep+=" ${kv%%=*}"; pfx+="$kv "; done
    [[ -z $peer_cmd ]] || peer=(--peer-cmd "${pfx:+env $pfx}$peer_cmd")
    echo "== $engine arm $name ${vars:-default}" | tee -a "$sum"
    (for kv in "${assign[@]}"; do export "${kv?}"; done
     KIT_KEEP_ENV="$keep" bash "$root/scripts/bench/common/serve-decode.sh" --tag "$engine-$name" --arm "$name" \
        --port "$port" "${ready[@]}" "${peer[@]}" --client-cmd "$(client "$name")" -- "${@:3}") \
        >"$out/$engine-$name.log" 2>&1
    local rc=$?
    grep -a '^SPEC-' "$out/$engine-$name/client.txt" 2>/dev/null | tee -a "$sum"
    [[ -s $out/$engine-$name/spec.json ]] || { echo "ROOT-CAUSE $engine arm $name rc=$rc: no client result; $(tail -3 "$out/$engine-$name.log" | tr '\n' ' ' | cut -c1-300)" | tee -a "$sum"; return 1; }
    return 0
}

status=0
IFS=, read -ra base <<<"$order"
for a in "${base[@]}"; do
    case $a in off) run_arm off STRIX_MTP=0 "$@" || status=1 ;; on) run_arm on '' "$@" || status=1 ;;
        *) echo "spec-default: --order takes off and on" >&2; exit 2 ;; esac
done
if [[ -s $out/$engine-off/spec.json && -s $out/$engine-on/spec.json ]]; then
    "$py" -I "$here/spec_identity.py" compare "$out/$engine-off/spec.json" "$out/$engine-on/spec.json" --engine "$engine" | tee -a "$sum"
    ((PIPESTATUS[0] == 0)) || status=1
fi
for spec in "${arms[@]}"; do
    name=${spec%%:*}; vars=${spec#*:}
    run_arm "$name" "$vars" "$@" || { status=1; continue; }
    [[ -s $out/$engine-on/spec.json ]] || continue
    "$py" -I "$here/spec_identity.py" compare "$out/$engine-on/spec.json" "$out/$engine-$name/spec.json" \
        --engine "$engine:$name" | tee -a "$sum"
    ((PIPESTATUS[0] == 0)) || status=1
done
echo "SPEC-DEFAULT $engine status=$status" | tee -a "$sum"
exit "$status"
