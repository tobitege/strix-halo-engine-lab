#!/usr/bin/env bash
# MiniMax pair sessions: arms interleaved per round (A B A B ...), one load per arm and round, every session of the
# list in that load (first = cold, last = warm prefill), each followed by its decode steps.
#
#   scripts/bench/common/ticket.sh OUT minimax/prefill-pair --bin BIN --model MODEL_DIR
#       --sessions NAME=P.u32:STEPS[,NAME=P.u32:STEPS...] [--arm 'NAME|ARGS|ENV' ...] [--rounds 2]
#       [--capacity 16384] [--max-rows 4096]
#
#   BIN   strix-minimax-rank; prompts: little-endian uint32 ids (common/prompt_ids.py --format u32 with the model's
#         tokenizer.json). 'c=P8K.u32:64,s=P512.u32:128,w=P8K.u32:64' gives a cold and a warm 8K prefill and the
#         decode at two context lengths per load. STRIX_SESSION_CACHE=0: a repeated prompt is prefilled again.
#   arms  default 'fast|--profile fast|' and 'iu4|--profile fast|STRIX_MM_IU4_LAYERS=38-59'. Rank 1 runs on KIT_PEER.
# Each session prints "rank R NAME: prompt N tokens, TTFT X s, prefill ..." (receipt family minimax: the timing rows
# and the rank evidence) and, with STEPS > 0, "rank R NAME: decode S steps at ctx C: median(...) Y ms/token ...".
# One '== TAG ...' line per arm and session (rank 0 TTFT, decode, tokens fnv).
set -u
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=scripts/bench/common/runlib.sh
source "$here/../common/runlib.sh"
bin='' model='' sessions='' arms=() rounds=2 cap=16384 rows=4096 pbin='' pmodel=''
pair_env=${MM_PAIR_ENV:-STRIX_DIST_USB4_TIMEOUT_MS=120000 STRIX_DIST_WAIT_TIMEOUT_MS=120000 HSA_DISABLE_FRAGMENT_ALLOCATOR=1}
while (($#)); do
    case $1 in
        --bin) bin=$2 ;; --model) model=$2 ;; --sessions) sessions=$2 ;; --arm) arms+=("$2") ;; --rounds) rounds=$2 ;;
        --capacity) cap=$2 ;; --max-rows) rows=$2 ;; --peer-bin) pbin=$2 ;; --peer-model) pmodel=$2 ;;
        -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
        *) kit_die "unknown argument $1" ;;
    esac
    shift 2
done
[[ -x $bin && -e $model && -n $sessions ]] || kit_die 'need --bin, --model and --sessions'
((${#arms[@]})) || arms=('fast|--profile fast|' 'iu4|--profile fast|STRIX_MM_IU4_LAYERS=38-59')
pbin=${pbin:-$bin} pmodel=${pmodel:-$model}
out=${KIT_OUT:-bench-out}
kit_same_binary "$bin" "$pbin"
read -ra PE <<<"$pair_env"
SA=() files=()
IFS=, read -ra SS <<<"$sessions"
for s in "${SS[@]}"; do
    [[ $s == *=*:* ]] || kit_die "session '$s' is not NAME=FILE:STEPS"
    SA+=(--session "${s%%=*}:${s#*=}"); f=${s#*=}; files+=("${f%:*}")
done
kit_peer_inputs "$model" "${files[@]}"
for ((r = 0; r < rounds; r++)); do
    for a in "${arms[@]}"; do
        IFS='|' read -r name args envs <<<"$a"; read -ra A <<<"$args"; read -ra E <<<"$envs"
        tag=$name-$r
        kit_fits 60 || { echo "== $tag SKIP (left $(kit_left) s)"; continue; }
        export KIT_TAG=$tag KIT_ARM=$name KIT_ROUND=$r KIT_TOKENS=0 KIT_EXPECTED=${#SS[@]}
        export KIT_RECEIPT_ARGS='--need-prefill --family minimax --evict-whole-run'
        export KIT_PEER_WAIT=${KIT_PEER_WAIT:-30}
        peer_out=${KIT_PEER_OUT:-$out}
        q=(STRIX_SESSION_CACHE=0 STRIX_MM_STATE_FNV=1)
        p1=(env "${PE[@]}" "${q[@]}" "${E[@]}" "$pbin" "$pmodel" 1 usb4-auto "$peer_out/$tag-r1/w"
            --slots 1 --capacity "$cap" --max-rows "$rows" "${SA[@]}" "${A[@]}")
        p0=(env "${PE[@]}" "${q[@]}" "${E[@]}" "$bin" "$model" 0 usb4-auto "$out/$tag-r0/w"
            --slots 1 --capacity "$cap" --max-rows "$rows" "${SA[@]}" "${A[@]}")
        echo "#### $tag args[$args] env[$envs] t+$(($(date +%s) - KIT_T0))s"
        # Rank 1 prints its first 'rank 1' line only once the transport to rank 0 is up: its early kv / strix-kv line
        # is the ready signal (rank 0 must start before rank 1 can connect).
        kit_pair_arm "$out/$tag" "$(($(kit_left) - 3))" '^kv=|^strix-kv:|rank 1|what\(\)' p1 p0
        grep -a -h -E '^rank 0 [^ ]+: (prompt|decode|tokens fnv)|IU4|fast_i4' "$out/$tag-r0/stdout" "$out/$tag-r0/stderr" 2>/dev/null |
            cut -c1-200 | sed "s|^|== $tag |" | head -12
        sleep "${KIT_SETTLE_S:-2}"
    done
done
