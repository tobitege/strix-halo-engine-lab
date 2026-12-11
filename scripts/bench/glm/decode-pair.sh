#!/usr/bin/env bash
# GLM pair decode: arms interleaved per round (A B A B ...), one load per arm and round, greedy decode after a prompt.
#
#   scripts/bench/common/ticket.sh OUT glm/decode-pair --bin BIN --model MODEL_DIR --prompt P.u32
#       [--arm 'NAME|ARGS|ENV' ...] [--rounds 2] [--decode 128] [--capacity 8448] [--max-rows N]
#
#   BIN   strix-glm5-rank; prompt: little-endian uint32 ids (common/prompt_ids.py --format u32 with the model's
#         tokenizer.json); a comma list runs every prompt in the same load (prefill, then the decode), so
#         'P8K,P512,P8K' gives a cold and a warm 8K prefill and the decode at two context lengths per load.
#   arms  default 'exl3|--profile fast --mtp 0|STRIX_GLM_PF_WMMA=1' and the same with STRIX_GLM_MODEL_FORMAT=fast_i4
#         (C1 plain decode; fast_i4 needs the FAST chunked prefill, so both arms pin it); '--mtp 1' arms measure the
#         speculative decode. Rank 1 runs on KIT_PEER.
# Each prompt prints "rank R decode: prompt N tokens prefill X s, T tokens, Y ms/token (Z tok/s), tokens fnv H" on both
# ranks; the receipt (family glm-decode) takes the prefills as cold/warm rows, Y as metric decode_ms_pI and the
# per-prompt (tokens, fnv) as rank evidence (must match between ranks); arms of different numerical identity change
# the fnv. Telemetry validity covers the whole run (a decode window). One '== TAG ...' line per arm and prompt.
set -u
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=scripts/bench/common/runlib.sh
source "$here/../common/runlib.sh"
bin='' model='' prompt='' arms=() rounds=2 decode=128 cap=8448 rows='' pbin='' pmodel='' pprompt=''
pair_env=${GLM_PAIR_ENV:-STRIX_DIST_USB4_TIMEOUT_MS=120000 STRIX_DIST_WAIT_TIMEOUT_MS=120000 HSA_DISABLE_FRAGMENT_ALLOCATOR=1}
while (($#)); do
    case $1 in
        --bin) bin=$2 ;; --model) model=$2 ;; --prompt) prompt=$2 ;; --arm) arms+=("$2") ;; --rounds) rounds=$2 ;;
        --decode) decode=$2 ;; --capacity) cap=$2 ;; --max-rows) rows=$2 ;; --peer-bin) pbin=$2 ;; --peer-model) pmodel=$2 ;; --peer-prompt) pprompt=$2 ;;
        -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
        *) kit_die "unknown argument $1" ;;
    esac
    shift 2
done
[[ -x $bin && -e $model && -n $prompt ]] || kit_die 'need --bin, --model and --prompt'
((${#arms[@]})) || arms=('exl3|--profile fast --mtp 0|STRIX_GLM_PF_WMMA=1'
                         'fast_i4|--profile fast --mtp 0|STRIX_GLM_PF_WMMA=1 STRIX_GLM_MODEL_FORMAT=fast_i4')
pbin=${pbin:-$bin} pmodel=${pmodel:-$model} pprompt=${pprompt:-$prompt}
out=${KIT_OUT:-bench-out}
kit_same_binary "$bin" "$pbin"
read -ra PE <<<"$pair_env"
IFS=, read -ra prompt_list <<<"$prompt"; nprompts=${#prompt_list[@]}
# decode_lines BASE: one summary line per prompt (rank 0 timing, both ranks' tokens fnv) and the MTP acceptance.
decode_lines() {
    local r1; r1=$(kit_py receipt.py show-evidence "$1-r1/receipt.json" 2>/dev/null)
    grep -a -E '^rank 0 (decode|mtp-spec):|fast_i4 budget' "$1-r0/stdout" "$1-r0/stderr" 2>/dev/null | cut -d: -f2- | cut -c1-200 |
        sed "s|^|== $(basename "$1") |"
    echo "== $(basename "$1") r1 evidence ${r1:-missing}"
}
for ((r = 0; r < rounds; r++)); do
    for a in "${arms[@]}"; do
        IFS='|' read -r name args envs <<<"$a"; read -ra A <<<"$args"; read -ra E <<<"$envs"
        tag=$name-$r
        kit_fits 60 || { echo "== $tag SKIP (left $(kit_left) s)"; continue; }
        export KIT_TAG=$tag KIT_ARM=$name KIT_ROUND=$r KIT_TOKENS=$decode KIT_EXPECTED=$nprompts
        export KIT_RECEIPT_ARGS='--family glm-decode'
        # --max-rows only when given: the engine default sizes the prefill path for the product (a larger chunk path
        # plus the load-time margin may not fit beside the weights, e.g. fast_i4 at 8192 rows).
        base=(--world 2 --transport usb4-auto --slots 1 --capacity "$cap" --decode "$decode" ${rows:+--max-rows "$rows"})
        p1=(env "${PE[@]}" "${E[@]}" "$pbin" "$pmodel" --rank 1 "${base[@]}" --prompt "$pprompt" "${A[@]}")
        p0=(env "${PE[@]}" "${E[@]}" "$bin" "$model" --rank 0 "${base[@]}" --prompt "$prompt" "${A[@]}")
        echo "#### $tag args[$args] env[$envs] t+$(($(date +%s) - KIT_T0))s"
        kit_pair_arm "$out/$tag" "$(($(kit_left) - 3))" '^rank [01] decode:|fast_i4 budget|rank 1|what\(\)' p1 p0
        decode_lines "$out/$tag"
        sleep "${KIT_SETTLE_S:-2}"
    done
done
