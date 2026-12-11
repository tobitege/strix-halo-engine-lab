#!/usr/bin/env bash
# Served Qwen long-context curve on one node: one server, one streamed request per context length (ascending), each
# with its own prompt (no shared prefix, so cached_tokens = 0), temperature 0, a fixed output length.
#
#   scripts/bench/qwen/ctx-curve.sh --bin BIN --model MODEL --ids-dir DIR --calib CALIB.ids --out OUT
#       [--profile fast] [--sizes 2K,4K,8K,16K,32K,64K,128K,256K] [--context 262144] [--max-tokens 256]
#       [--port 18691] [--cap-s 450] [--env 'NAME=VALUE ...'] [--args 'extra server words']
#
#   DIR    c<S>.ids + warm.ids from: ctx_curve_client.py mkids BASE.ids DIR --sizes ... (prompt = S - max-tokens ids)
#   CALIB  the server's startup calibration prompt (the served MTP route needs >= 17 ids)
#   cap-s  the whole call (load + requests + teardown); a size that no longer fits is printed SKIP, not run
# Output: OUT/curve.txt (head: binary sha, kernel, IOMMU PerfOpt, GPU clock, MemAvailable; the server's route lines;
# one CURVE line per size), OUT/curve.jsonl, OUT/srv.err. Server stop: TERM, 60 s grace, then KILL.
set -u
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
bin='' model='' ids='' calib='' out='' prof=fast sizes=2K,4K,8K,16K,32K,64K,128K,256K ctx=262144 maxt=256 port=18691 cap=450 envs='' args=''
while (($#)); do
    case $1 in
        --bin) bin=$2 ;; --model) model=$2 ;; --ids-dir) ids=$2 ;; --calib) calib=$2 ;; --out) out=$2 ;; --profile) prof=$2 ;;
        --sizes) sizes=$2 ;; --context) ctx=$2 ;; --max-tokens) maxt=$2 ;; --port) port=$2 ;; --cap-s) cap=$2 ;;
        --env) envs=$2 ;; --args) args=$2 ;;
        -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
        *) echo "ctx-curve: unknown argument $1" >&2; exit 2 ;;
    esac
    shift 2
done
[[ -x $bin && -e $model && -d $ids && -f $calib && -n $out ]] || { echo 'ctx-curve: need --bin --model --ids-dir --calib --out' >&2; exit 2; }
T0=$(date +%s); mkdir -p "$out"; S=$out/curve.txt; : > "$S"
log() { echo "$*" | cut -c1-600 | tee -a "$S"; }
clk() { cat /sys/class/drm/card*/device/pp_dpm_sclk 2>/dev/null | grep '\*' | head -1 | tr -s ' ' | cut -c1-40; }
log "ctx-curve $(date -Is) profile=$prof sizes=$sizes ctx=$ctx max_tokens=$maxt cap=$cap"
log "bin $(sha256sum "$bin" | cut -c1-16) model $(basename "$model") kernel $(uname -r) perfopt $(cat /sys/module/amdgpu/parameters/iommu_perfopt 2>/dev/null || echo n/a)"
log "start clk [$(clk)] memavail_mb $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) load $(cut -d' ' -f1-3 /proc/loadavg) compiles $(pgrep -c -f 'cc1plus|clang')"
read -ra E <<<"$envs"; read -ra A <<<"$args"; read -ra I <<<"$(tr -s '\n' ' ' < "$calib")"
setsid env "${E[@]}" "$bin" "$model" "${I[@]}" --context "$ctx" --generate 1 --profile "$prof" --http-default-max-tokens "$maxt" \
    --http-serve --http-port "$port" --http-bind 127.0.0.1 --http-batch 0 "${A[@]}" > "$out/srv.out" 2> "$out/srv.err" &
spid=$!
up=0; for _ in $(seq 1 300); do
    grep -q 'listening on' "$out/srv.err" 2>/dev/null && { up=1; break; }
    kill -0 $spid 2>/dev/null || break; sleep 1
done
log "server ready=$up after $(( $(date +%s) - T0 )) s"
grep -h -E 'profile |auto-prefill|QSA budget|mtp: drafter|http slots|kv |KV |prompt column|capability|turbo' "$out/srv.err" | head -14 | cut -c1-300 | sed 's/^/  srv: /' | tee -a "$S"
rc=3
if ((up)); then
    python3 -I "$here/ctx_curve_client.py" run --port "$port" --ids-dir "$ids" --sizes "$sizes" --max-tokens "$maxt" \
        --deadline $((T0 + cap - 75)) --out "$out/curve.jsonl" 2>&1 | tee -a "$S"
    rc=${PIPESTATUS[0]}
else
    tail -5 "$out/srv.err" | cut -c1-300 | sed 's/^/  srv err: /' | tee -a "$S"
fi
log "end clk [$(clk)] memavail_mb $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)"
kill -TERM -- -$spid 2>/dev/null; for _ in $(seq 1 60); do kill -0 $spid 2>/dev/null || break; sleep 1; done
kill -0 $spid 2>/dev/null && { kill -KILL -- -$spid 2>/dev/null; log "server KILL after 60 s grace"; }
log "client rc=$rc wall $(( $(date +%s) - T0 )) s"
exit "$rc"
