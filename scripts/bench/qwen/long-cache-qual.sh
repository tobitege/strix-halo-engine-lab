#!/usr/bin/env bash
# Long-context prefix-cache qualification for the plain single tiled-MTP Qwen server (rows QPC-SINGLE-T8K-v1 /
# QPC-SINGLE-T16K-v1): one context per run, two server starts on the same binary and command.
#   ON : explicit host budget = one full-context chain (the automatic floor), turn 1 cold, turn 2 warm.
#   OFF: STRIX_PREFIX_CACHE=0, the same two turns (turn 2 recomputes).
# Gate lines (stdout, also OUT/summary.txt):
#   qual ctx=C arm=on|off t1_ms t2_ms t2_cached prompt_tokens answer_sha   (one per arm)
#   QUAL ctx=C gpu=PASS|FAIL (turn-2 answers equal ON vs OFF and turn-1 equal) cost=PASS|FAIL (warm t2 < cold t2)
#        hit=PASS|FAIL (t2_cached > 0) ttft_cold_ms ttft_warm_ms speedup
# The family identity is in the ON arm's server stderr (startup "qwen cache policy" record: family, evidence, identity).
#
#   long-cache-qual.sh --bin BIN --model MODEL --ctx 65536|131072|262144 [--port 18690] [--out DIR] [--max-tokens 64]
#                      [--chain-bytes N (default 29952*ctx + 254 MiB, rounded up to 256 MiB)] [-- extra server args]
# Words: about one token per generated word; the system prompt takes 80 % of the context so turn 2 still fits.
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
bin= model= ctx= port=18690 out=${OUT:-./long-cache-qual} max_tokens=64 chain=
while [ $# -gt 0 ]; do case $1 in
  --bin) bin=$2; shift 2;; --model) model=$2; shift 2;; --ctx) ctx=$2; shift 2;; --port) port=$2; shift 2;;
  --out) out=$2; shift 2;; --max-tokens) max_tokens=$2; shift 2;; --chain-bytes) chain=$2; shift 2;;
  --) shift; break;; *) echo "long-cache-qual: unknown $1" >&2; exit 64;; esac; done
[ -n "$bin" ] && [ -n "$model" ] && [ -n "$ctx" ] || { echo "long-cache-qual: --bin --model --ctx required" >&2; exit 64; }
mib=$((1 << 20))
[ -n "$chain" ] || chain=$(( ( (29952 * ctx + 254 * mib) / (256 * mib) + 1 ) * 256 * mib ))
words=$(( ctx * 8 / 10 ))
mkdir -p "$out"
client="python3 $here/common/session_turns.py --scenarios turns --turns 2 --system-words $words --user-words 1100 \
 --reply-words 600 --max-tokens $max_tokens --timeout 400"
server=("$bin" "$model" --profile fast --context "$ctx" --http-serve --http-bind 127.0.0.1 --http-port "$port" --http-batch 0 "$@")
run_arm() {  # arm env-prefix server-extra...
  local arm=$1; shift
  KIT_OUT="$out" "$here/common/serve-decode.sh" --tag "kc-$ctx-$arm" --port "$port" --arm "$arm" --ready-s 300 \
    --client-cmd "$client" -- "$@" > "$out/$arm.log" 2>&1 || { echo "qual ctx=$ctx arm=$arm FAILED (see $out/$arm.log)"; return 1; }
}
run_arm on "${server[@]}" --prefix-cache-host-bytes "$chain"
run_arm off env STRIX_PREFIX_CACHE=0 "${server[@]}"
python3 - "$out" "$ctx" <<'EOF' | tee "$out/summary.txt"
import glob, json, sys
out, ctx = sys.argv[1], sys.argv[2]
arms = {}
for arm in ("on", "off"):
    rows = []
    for p in glob.glob(f"{out}/**/session-turns.jsonl", recursive=True):
        if f"kc-{ctx}-{arm}" in p:
            rows += [json.loads(l) for l in open(p)]
    t = {r["turn"]: r for r in rows if r.get("scenario") == "turns" and "error" not in r}
    if 1 not in t or 2 not in t:
        print(f"qual ctx={ctx} arm={arm} INCOMPLETE rows={len(rows)}"); sys.exit(1)
    arms[arm] = t
    print(f"qual ctx={ctx} arm={arm} t1_ms={t[1]['ttft_ms']} t2_ms={t[2]['ttft_ms']} t2_cached={t[2]['cached_tokens']} "
          f"prompt_tokens={t[2]['prompt_tokens']} answer_sha={t[1]['answer_sha']},{t[2]['answer_sha']}")
on, off = arms["on"], arms["off"]
gpu = on[1]["answer_sha"] == off[1]["answer_sha"] and on[2]["answer_sha"] == off[2]["answer_sha"]
cost = on[2]["ttft_ms"] < off[2]["ttft_ms"]
hit = (on[2]["cached_tokens"] or 0) > 0
print(f"QUAL ctx={ctx} gpu={'PASS' if gpu else 'FAIL'} cost={'PASS' if cost else 'FAIL'} hit={'PASS' if hit else 'FAIL'} "
      f"ttft_cold_ms={off[2]['ttft_ms']} ttft_warm_ms={on[2]['ttft_ms']} speedup={off[2]['ttft_ms'] / on[2]['ttft_ms']:.2f}")
EOF
