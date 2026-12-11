#!/usr/bin/env bash
# C1 decode GEMV pricing helper (host-side only; no device work).
#   run.sh floors BW_GBPS            family table with floor us/call and ms/token at that bandwidth
#   run.sh trace TRACE.csv MAP.json [PREFILL_HEAD_LAUNCHES]
#                                    per-token table; steps = LM-head launches minus prefill launches
# Env: FAMILY_ROOFLINE = path to family_roofline.py; MARKER = regex of the once-per-step kernel.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
case "${1:-}" in
floors)
  bw=${2:?usage: run.sh floors BW_GBPS}
  awk -F'\t' -v bw="$bw" 'BEGIN{OFS="\t"} /^#/{next} NR==2{print $1,$2,$5,$6,"floor_us","floor_ms_per_token";next}
    {if($5=="TBD"){print $1,$2,"TBD",$6,"TBD","TBD"} else {u=$5/(bw*1e3); print $1,$2,$5,$6,sprintf("%.2f",u),sprintf("%.3f",u*$6/1e3)}}' "$here/families.tsv" ;;
trace)
  csv=${2:?usage: run.sh trace TRACE.csv MAP.json [SKIP]}; map=${3:?map}; skip=${4:-1}
  : "${FAMILY_ROOFLINE:?set FAMILY_ROOFLINE=path/to/family_roofline.py}"
  python3 "$FAMILY_ROOFLINE" trace "$csv" --map "$map" --unit token \
    --count-marker "${MARKER:-lm_head}" --marker-skip "$skip" ;;
*) echo "usage: run.sh floors BW_GBPS | trace TRACE.csv MAP.json [SKIP]" >&2; exit 2 ;;
esac
