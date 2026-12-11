#!/usr/bin/env bash
# Shared runner library for the measurement kits under scripts/bench/<area>/ (sourced, not executed).
#
# Every kit run is one directory holding: cmd.txt, stdout, stderr (+ stderr.ts: arrival time of every line),
# samples.tsv (GPU power/clock/temp/busy, GTT, MemAvailable, MemFree, kfd evicted_ms of the run's process tree),
# klog.txt (kernel events inside the run window), meta.json (rc, wall, binary sha, host memory at start) and,
# after kit_receipt, receipt.json + one summary line. Validity, warm/cold and ABAB rules live in receipt.py /
# abab.py so every family reports them the same way.
#
# No host, user or model path is built in: peers come from KIT_PEER (ssh alias), binaries and models from the
# kit's arguments. Environment knobs (all optional):
#   KIT_OUT          output root (default ./bench-out)            KIT_BUDGET   seconds for the whole ticket
#   KIT_PEER         ssh alias of the second node for pair arms   KIT_PEER_ROOT repo checkout on the peer (default: same path)
#   KIT_SAMPLE_S     sampler period (default 0.2)                 KIT_KEEP_ENV  space-separated STRIX_* names kept by kit_clean_env
#   KIT_PYTHON       python interpreter (default python3)       KIT_STOP_GRACE_S seconds a stopped run gets after TERM (10)
#   KIT_GUARD_KEYS (below) guard the start of a run on each rank: see host_preflight.py for every limit
#   KIT_RECEIPT_COPY_DIR durable directory: kit_summary_done copies summary.txt and every receipt there
# shellcheck disable=SC2034
KIT_LIB=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
KIT_ROOT=$(cd -- "$KIT_LIB/../../.." && pwd)
KIT_PY=${KIT_PYTHON:-python3}
KIT_T0=${KIT_T0:-$(date +%s)}
export KIT_T0

kit_log() { printf '%s %s\n' "$(date +%T)" "$*" >&2; }
kit_die() { printf 'kit: %s\n' "$*" >&2; exit 2; }
kit_py() { "$KIT_PY" -I "$KIT_LIB/$1" "${@:2}"; }

# Use the same per-node lock file with `flock -x FILE cmake --build ...` on the build lane.
# An enclosing ticket keeps the descriptor open across all arms and nested run1.sh calls.
kit_take_node_lease() {
    [[ -n ${KIT_NODE_LOCK:-} && ${KIT_NODE_LEASE_HELD:-} != "$KIT_NODE_LOCK" ]] || return 0
    if ! exec {KIT_NODE_LEASE_FD}>>"$KIT_NODE_LOCK"; then
        kit_log "cannot open node lease $KIT_NODE_LOCK"
        return 75
    fi
    if ! flock -n -x "$KIT_NODE_LEASE_FD"; then
        exec {KIT_NODE_LEASE_FD}>&-
        kit_log "node lease unavailable: $KIT_NODE_LOCK (build or GPU turn active)"
        return 75
    fi
    export KIT_NODE_LEASE_HELD=$KIT_NODE_LOCK
}

# Seconds left in the ticket budget (KIT_BUDGET unset = unlimited, prints 999999).
kit_left() {
    if [[ -z ${KIT_BUDGET:-} ]]; then echo 999999; return; fi
    echo $((KIT_BUDGET - ($(date +%s) - KIT_T0)))
}
# kit_fits NEED: true when at least NEED seconds (+3 s margin) remain.
kit_fits() { (($(kit_left) > $1 + 3)); }

# Drop inherited engine levers; device binding is infrastructure, not an arm's tuning.
# KIT_KEEP_ENV lists additional exceptions.
kit_clean_env() {
    local v keep=" STRIX_DEVICES STRIX_DEVICE ${KIT_KEEP_ENV:-} "
    for v in $(env | sed -n 's/^\(STRIX_[A-Z0-9_]*\)=.*/\1/p'); do
        [[ $keep == *" $v "* ]] || unset "$v"
    done
}

kit_mem() { kit_py meminfo.py; }
kit_sha() { sha256sum "$1" | cut -c1-16; }

# kit_peer CMD...: run a command on KIT_PEER (non-interactive, never reads stdin).
kit_peer() {
    [[ -n ${KIT_PEER:-} ]] || kit_die 'KIT_PEER is not set (ssh alias of the second node)'
    ssh -n -o BatchMode=yes -o ConnectTimeout=3 -o ServerAliveInterval=15 "$KIT_PEER" "$@"
}
kit_peer_root() { echo "${KIT_PEER_ROOT:-$KIT_ROOT}"; }

# The preflight limits a kit may declare (host_preflight.py): forwarded unchanged to the peer rank.
KIT_GUARD_KEYS=(KIT_MAX_TCTL_C KIT_MAX_GPU_C KIT_MAX_NVME_C KIT_MIN_MEM_GIB KIT_MAX_SHM_USED_GIB KIT_MAX_OWN_SHM_GIB
    KIT_BUILD_LOCK KIT_BUILD_EXCLUSIVE KIT_GPU_EXCLUSIVE KIT_LAST_TURN_FILE KIT_MIN_GAP_S KIT_REQUIRE_LOCALE_C
    KIT_REQUIRE_IOMMU_PERFOPT KIT_REQUIRE_USB4_CLX KIT_REQUIRE_USB4_LAYOUT)
kit_host_guard_env() {
    local key out=("LC_ALL=C")
    for key in "${KIT_GUARD_KEYS[@]}"; do out+=("$key=${!key:-}"); done
    printf '%q ' "${out[@]}"
}
# kit_host_guarded: true when the kit declared at least one preflight limit.
kit_host_guarded() {
    local key
    for key in "${KIT_GUARD_KEYS[@]}"; do [[ -n ${!key:-} ]] && return 0; done
    return 1
}

# Run both admission checks before either process starts. Preserve each rank's diagnostic on failure.
kit_pair_preflight() {
    local local_out=$1 peer_out=$2 root guards rc=0
    root=$(kit_peer_root)
    guards=$(kit_host_guard_env)
    LC_ALL=C kit_py host_preflight.py >"$local_out" || { kit_log 'ABORT local pair preflight failed'; rc=2; }
    kit_peer "cd $(printf %q "$root") && env $guards timeout 5 python3 -I scripts/bench/common/host_preflight.py" \
        >"$peer_out" 2>"$peer_out.stderr" || { kit_log 'ABORT peer pair preflight failed'; rc=2; }
    return "$rc"
}

# kit_peer_inputs ARG...: fail fast, before any GPU time, when the peer rank cannot read an input the local rank
# reads. Each ARG is a path, NAME=PATH, or a ':'-separated spec (e.g. d:/p/x.u32:128); every absolute field that
# exists locally must be readable on KIT_PEER under the same path. A missing input names every missing path.
kit_peer_inputs() {
    local a f miss need=()
    for a in "$@"; do
        IFS=: read -ra F <<<"${a#*=}"
        for f in "${F[@]}"; do [[ $f == /* && -e $f ]] && need+=("$f"); done
    done
    ((${#need[@]})) || return 0
    miss=$(kit_peer "for f in $(printf '%q ' "${need[@]}"); do [ -r \"\$f\" ] || echo \"\$f\"; done") ||
        kit_die 'peer input check failed (peer unreachable)'
    [[ -z $miss ]] || kit_die "peer $KIT_PEER is missing inputs: $(echo $miss)"
    kit_log "peer inputs ok (${#need[@]} paths)"
}

# kit_same_binary LOCAL_BIN [PEER_BIN]: abort a pair ticket when the two nodes run different binaries.
kit_same_binary() {
    local a b
    a=$(kit_sha "$1")
    b=$(kit_peer sha256sum "${2:-$1}" | cut -c1-16)
    kit_log "binary local $a peer $b"
    [[ $a == "$b" ]] || kit_die "binaries differ (local $a, peer $b)"
}

# kit_warm_pagecache FILE...: read the model into the page cache with 8 parallel readers (cold-disk effects are
# not part of any prefill figure; the ticket header records how long it took).
kit_warm_pagecache() {
    local f sz blk=$((16 * 1024 * 1024)) n=8 per i t0
    t0=$(date +%s)
    for f in "$@"; do
        [[ -f $f ]] || continue
        sz=$(stat -c %s "$f"); per=$(((sz / blk + n) / n))
        for ((i = 0; i < n; i++)); do
            timeout 120 dd if="$f" of=/dev/null bs=$blk skip=$((i * per)) count=$per status=none &
        done
    done
    wait
    kit_log "page-cache warm $(($(date +%s) - t0)) s"
}

# kit_pid_live PID: true while PID runs (an exited, unreaped child counts as gone).
kit_pid_live() {
    local s
    if { read -r s <"/proc/$1/stat"; } 2>/dev/null; then
        s=${s##*) }
        [[ ${s:0:1} != [ZX] ]]
    else
        [[ ! -d /proc/self ]] && kill -0 "$1" 2>/dev/null
    fi
}
# kit_group_members PGID: process ids of the group (pgrep, or a /proc scan where pgrep is missing).
kit_group_members() {
    local f s rest
    if command -v pgrep >/dev/null 2>&1; then pgrep -g "$1" 2>/dev/null; return 0; fi
    for f in /proc/[0-9]*/stat; do
        { read -r s <"$f"; } 2>/dev/null || continue
        rest=${s##*) }; read -r _ _ s _ <<<"$rest"
        [[ $s == "$1" ]] && { f=${f#/proc/}; echo "${f%/stat}"; }
    done
    return 0
}
# timeout owns a process group. Stop only that group: TERM, wait up to KIT_STOP_GRACE_S (default 10, clamped to the
# ticket budget) for the leader to exit, then KILL what is left. A GNU timeout leader arms its own -k KILL alarm on
# ANY signal it receives, so it is not signalled: its processes get the TERM directly and the leader reports the
# child's status (0 for a clean shutdown, 143 for death by TERM). KIT_STOP_RC is that status (137 after the KILL).
kit_stop_group() {
    local pid=${1:-} rc=0 grace=${KIT_STOP_GRACE_S:-10} left comm='' p n
    KIT_STOP_RC=0
    [[ -n $pid ]] || return 0
    left=$(kit_left)
    ((left - 2 < grace)) && grace=$((left > 3 ? left - 2 : 1))
    { read -r comm <"/proc/$pid/comm"; } 2>/dev/null || true
    if [[ $comm == timeout ]]; then
        # The group plus the leader's direct children (a child may have left the group); each gets one TERM.
        for p in $({ kit_group_members "$pid"; pgrep -P "$pid" 2>/dev/null; } | sort -un); do
            [[ $p == "$pid" ]] || kill -TERM "$p" 2>/dev/null || true
        done
    else
        kill -TERM -- "-$pid" 2>/dev/null || true
        kill -TERM "$pid" 2>/dev/null || true
    fi
    for ((n = 0; n < grace * 10; n++)); do
        kit_pid_live "$pid" || break
        sleep 0.1
    done
    pkill -KILL -P "$pid" 2>/dev/null || true
    kill -KILL -- "-$pid" 2>/dev/null || true
    kill -KILL "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || rc=$?
    KIT_STOP_RC=$rc
}

# Sampler: one row per KIT_SAMPLE_S seconds:
#   time power_uW sclk_Hz temp_mC busy_pct gtt_used_B MemAvailable_kB MemFree_kB evicted_ms [tctl_mC]
# evicted_ms sums /sys/class/kfd/kfd/proc/<pid>/stats_*/evicted_ms over the run's process and its children.
# (KIT_KFD_PROC replaces that root in the host tests.)
kit_sample_loop() {
    export LC_ALL=C
    local dir=$1 kind=$2 hw=$3 dev=$4 ev p f tctl v
    shift 4
    set -o pipefail
    while :; do
        if [[ $kind == nvidia ]]; then
            nvidia-smi --query-gpu=power.draw,clocks.sm,temperature.gpu,utilization.gpu,memory.used \
                --format=csv,noheader,nounits -i "${KIT_NVIDIA_GPU:-0}" |
                awk -F', *' -v t="$(date +%s.%N)" \
                'NF != 5 {exit 1} {printf "%s %d %d %d %d %d 0 0 0\n", t, $1*1e6, $2*1e6, $3*1000, $4, $5*1048576; n++} END {if (!n) exit 1}' || {
                    echo 'nvidia sampler failed' >>"$dir/sampler.error"; return 1;
                }
        else
            ev=0
            if [[ -s $dir/pid ]]; then
                for p in $(cat "$dir/pid") $(pgrep -P "$(cat "$dir/pid")" 2>/dev/null); do
                    # A kfd entry can vanish between the glob and the read (process or queue teardown): it adds 0
                    # instead of an empty operand, which would abort this shell with an arithmetic error.
                    for f in "${KIT_KFD_PROC:-/sys/class/kfd/kfd/proc}/$p"/stats_*/evicted_ms; do
                        { read -r v <"$f"; } 2>/dev/null && [[ $v =~ ^[0-9]+$ ]] && ev=$((ev + v))
                    done
                done
            fi
            tctl=-
            for f in "$@"; do
                if { read -r v <"$f"; } 2>/dev/null && [[ $v =~ ^-?[0-9]+$ ]]; then
                    if [[ $tctl == - ]] || ((v > tctl)); then tctl=$v; fi
                fi
            done
            printf '%s %s %s %s %s %s %s %s\n' "$(date +%s.%N)" \
                "$(cat "$hw/power1_average")" "$(cat "$hw/freq1_input")" \
                "$(cat "$hw/temp1_input")" "$(cat "$dev/gpu_busy_percent")" \
                "$(cat "$dev/mem_info_gtt_used")" \
                "$(awk '/^MemAvailable:/{a=$2} /^MemFree:/{f=$2} END{printf "%s %s", a, f}' /proc/meminfo)" "$ev" "$tctl" || return 1
        fi
        sleep "${KIT_SAMPLE_S:-0.2}"
    done
}
kit_sampler_start() {
    local dir=$1 kind=amd hw='' dev='' label value tctl=()
    KIT_SAMPLER_DIR=$dir
    KIT_SAMPLER=''
    if [[ ${KIT_SAMPLER_KIND:-auto} == nvidia || ( ${KIT_SAMPLER_KIND:-auto} == auto && ! -d /sys/class/kfd ) ]] &&
        command -v nvidia-smi >/dev/null 2>&1; then
        kind=nvidia
    else
        hw=$(ls -d /sys/class/drm/card*/device/hwmon/hwmon* 2>/dev/null | head -1)
        dev=${hw%/hwmon/*}
        [[ -r $hw/power1_average && -r $hw/freq1_input && -r $dev/mem_info_gtt_used ]] || {
            echo 'no GPU telemetry source' >"$dir/sampler.error"; return 1;
        }
    fi
    for label in /sys/class/hwmon/hwmon*/temp*_label; do
        if [[ -r $label ]] && { read -r value <"$label"; } 2>/dev/null && [[ $value == Tctl ]]; then
            tctl+=("${label%_label}_input")
        fi
    done
    timeout -k 1 999999 bash -c "$(declare -f kit_sample_loop); kit_sample_loop \"\$@\"" bench-sampler \
        "$dir" "$kind" "$hw" "$dev" "${tctl[@]}" >>"$dir/samples.tsv" 2>>"$dir/sampler.error" &
    KIT_SAMPLER=$!
}
kit_sampler_stop() {
    if [[ -n ${KIT_SAMPLER:-} ]]; then
        kill -0 "$KIT_SAMPLER" 2>/dev/null || echo 'sampler exited early' >>"$KIT_SAMPLER_DIR/sampler.error"
        kit_stop_group "$KIT_SAMPLER"
    fi
    KIT_SAMPLER=''
}

# Timestamp both producer streams and wait for both stampers before reading receipts.
kit_start_run() {
    local dir=$1 cap=$2 outfd errfd
    shift 2
    local buffering=()
    command -v stdbuf >/dev/null && buffering=(stdbuf -oL -eL)
    exec {outfd}> >(kit_py stamp.py "$dir/stdout"); KIT_OUT_LOG=$!
    exec {errfd}> >(kit_py stamp.py "$dir/stderr"); KIT_ERR_LOG=$!
    ( echo "$BASHPID" >"$dir/pid"; exec timeout -k 1 "$cap" "${buffering[@]}" "$@" ) >&$outfd 2>&$errfd &
    KIT_RUN_PID=$!
    exec {outfd}>&- {errfd}>&-
}
kit_logs_done() { wait "$KIT_OUT_LOG" "$KIT_ERR_LOG"; }

# kit_run DIR CAP_S CMD...: run one process under the sampler with time-stamped stderr. Never returns non-zero
# for a failing command; the receipt records rc and marks the run invalid instead.
kit_run() {
    local dir=$1 cap=$2 k0 s e rc
    shift 2
    rm -rf -- "$dir"; mkdir -p -- "$dir"
    printf '%q ' "$@" >"$dir/cmd.txt"; echo >>"$dir/cmd.txt"
    local mem; mem=$(kit_mem)
    if ! LC_ALL=C kit_py host_preflight.py >"$dir/preflight.json"; then
        echo 'kit: host preflight failed' >&2
        kit_py receipt.py meta "$dir" --rc 2 --wall-ms 0 --mem "$mem" --host-tag "${KIT_HOST_TAG:-local}"
        return 0
    fi
    kit_sampler_start "$dir"
    k0=$(date '+%Y-%m-%d %H:%M:%S'); s=$(date +%s%N)
    kit_start_run "$dir" "$cap" "$@"
    rc=0; wait "$KIT_RUN_PID" || rc=$?
    kit_logs_done
    e=$(date +%s%N); sleep 0.3; kit_sampler_stop
    journalctl -k --since "$k0" --no-pager 2>/dev/null | grep -aiE 'evict|amdgpu|kfd|thunderbolt|nhi|oom|reset' |
        grep -v '^-- ' | head -20 >"$dir/klog.txt" || true
    local bin=$1; [[ $bin == env ]] && bin=$(awk '{for(i=2;i<=NF;i++) if ($i !~ /=/) {print $i; exit}}' "$dir/cmd.txt")
    local shutdown=(); [[ -f $dir/intentional-shutdown ]] && shutdown=(--intentional-shutdown)
    kit_py receipt.py meta "$dir" "${shutdown[@]}" --rc "$rc" --wall-ms $(((e - s) / 1000000)) --mem "$mem" \
        --host-tag "${KIT_HOST_TAG:-local}" --bin-sha "$( [[ -f $bin ]] && kit_sha "$bin" || echo -)"
    return 0
}

# kit_receipt DIR TAG [receipt.py options]: write receipt.json and print one summary line.
kit_receipt() { kit_py receipt.py summarize "$1" --tag "$2" "${@:3}"; }

# Archive receipts before any optional cleanup. Return failure when any file cannot be copied.
kit_copy_receipts() {
    local out=$1 dest
    [[ -n ${KIT_RECEIPT_COPY_DIR:-} ]] || return 0
    dest=$KIT_RECEIPT_COPY_DIR/$(basename -- "$out")
    mkdir -p -- "$dest" && dest=$(cd -- "$dest" && pwd -P) || return 1
    (
        cd -- "$out" || return 1
        find . -type f \( -name receipt.json -o -name meta.json -o -name preflight.json \
            -o -name '*.preflight.json' -o -name summary.txt \) -exec cp --parents -p -t "$dest" -- {} +
    )
}

# kit_summary_done OUT: final step of every ticket: summary.txt (<= 60 lines) and a .done marker.
kit_summary_done() {
    local out=$1
    {
        if [[ -f $out/ticket.log ]]; then
            grep -a '^ticket \|^kit rc' "$out/ticket.log"
            grep -a '^== \|SKIP\|ABORT' "$out/ticket.log" | head -38
        fi
        kit_py abab.py summary "$out" || true
    } >"$out/summary.full" 2>&1
    head -60 "$out/summary.full" >"$out/summary.tmp"
    mv -f "$out/summary.tmp" "$out/summary.txt"
    rm -f "$out/summary.full"
    if ! kit_copy_receipts "$out"; then
        kit_log "receipt archive failed; scratch retained"
    elif [[ -n ${KIT_CLEANUP_PREFIX:-} ]]; then
        local archive_fs
        if [[ -n ${KIT_RECEIPT_COPY_DIR:-} ]] &&
            archive_fs=$(stat -f -c %T -- "$KIT_RECEIPT_COPY_DIR") && [[ $archive_fs != tmpfs ]] &&
            [[ -s $KIT_RECEIPT_COPY_DIR/$(basename -- "$out")/summary.txt ]]; then
            kit_py host_preflight.py clean "$KIT_CLEANUP_PREFIX" "${KIT_CLEANUP_TTL_S:-}" >&2 ||
                kit_log 'scratch cleanup failed'
        else
            kit_log 'scratch retained: cleanup needs a receipt archive outside tmpfs'
        fi
    fi
    touch "$out/.done"
}

# kit_pair_arm BASE CAP READY_RX PEER_CMD_ARRAY LOCAL_CMD_ARRAY
# Two-rank arm: rank 1 starts on KIT_PEER (run1.sh there, same receipt rules), the kit waits until the peer's
# stderr matches READY_RX (max KIT_PEER_WAIT s, default 120), then runs rank 0 locally.
# A peer exit or a missing ready signal refuses the arm before rank 0 starts.
# Receipts: BASE-r0/receipt.json (arm KIT_ARM) and BASE-r1/receipt.json copied back (arm KIT_ARM@r1).
# The peer writes under KIT_PEER_OUT (default: the same path as KIT_OUT).
kit_pair_arm() {
    local base=$1 cap=$2 ready=$3 started wait_limit pdir cap0 root preflight_env
    local peer_ready=0 peer_rc=0 local_rc=0 failure=()
    local -n peer_cmd=$4 local_cmd=$5
    root=$(kit_peer_root)
    # A unique peer directory prevents the probe from matching READY from a previous arm.
    pdir=${KIT_PEER_OUT:-$KIT_OUT}/$(basename "$base")-r1-$(date +%s%N)-$BASHPID
    preflight_env=$(kit_host_guard_env)
    if kit_host_guarded; then
        kit_pair_preflight "$base-r0.preflight.json" "$base-r1.preflight.json" || kit_die 'pair preflight failed'
    fi
    kit_peer "cd $(printf %q "$root") && env $preflight_env KIT_NODE_LOCK=$(printf %q "${KIT_PEER_NODE_LOCK:-${KIT_NODE_LOCK:-}}") KIT_TAG=$(printf %q "${KIT_TAG:-x}-r1") KIT_ARM=$(printf %q "${KIT_ARM:-x}@r1") \
        KIT_WORKLOAD=$(printf %q "${KIT_WORKLOAD:-}") KIT_ROUND=${KIT_ROUND:-0} KIT_TOKENS=${KIT_TOKENS:-0} KIT_HOST_TAG=peer KIT_RECEIPT_ARGS=$(printf %q "${KIT_RECEIPT_ARGS:-}") \
        bash scripts/bench/common/run1.sh $(printf %q "$pdir") $cap -- $(printf '%q ' "${peer_cmd[@]}")" >"$base-r1.log" 2>&1 &
    local pid=$!
    started=$SECONDS
    wait_limit=${KIT_PEER_WAIT:-120}
    ((wait_limit > cap - 2)) && wait_limit=$((cap - 2))
    while ((SECONDS - started < wait_limit)) && kill -0 "$pid" 2>/dev/null; do
        if kit_peer "grep -aqE $(printf %q "$ready") $(printf %q "$pdir/stderr") $(printf %q "$pdir/stdout") 2>/dev/null"; then
            peer_ready=1
            break
        fi
        sleep 0.5
    done
    cap0=$((cap - (SECONDS - started) - 2))
    if ((peer_ready && cap0 > 0)) && kill -0 "$pid" 2>/dev/null; then
        echo "  peer ready after $((SECONDS - started)) s"
        KIT_HOST_TAG=local bash "$KIT_LIB/run1.sh" "$base-r0" "$cap0" -- "${local_cmd[@]}" || local_rc=$?
    else
        local reason='peer exited or never became ready within the pair budget'
        kit_log "ABORT $reason"
        failure=(--failure "$reason")
        kill -TERM "$pid" 2>/dev/null || true
        local_rc=2
    fi
    wait "$pid" || peer_rc=$?
    mkdir -p -- "$base-r0" "$base-r1"
    kit_peer "cat $(printf %q "$pdir/receipt.json")" >"$base-r1/receipt.json" 2>/dev/null || rm -f -- "$base-r1/receipt.json"
    kit_py receipt.py pair "$base-r0/receipt.json" "$base-r1/receipt.json" --expected "${KIT_EXPECTED:-0}" "${failure[@]}" || true
    head -8 "$base-r1.log" | sed 's/^/  r1| /'
    ((local_rc == 0 && peer_rc == 0))
}
