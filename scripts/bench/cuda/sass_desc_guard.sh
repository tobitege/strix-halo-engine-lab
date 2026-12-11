#!/usr/bin/env bash
# Compile-only SASS guard (no GPU): a memory descriptor is a 64-bit uniform register pair, so its index must be even. An odd
# desc[URn] is an encoding ptxas should never emit; the r16 narrow MoE form hit one (L2 cache-hinted 8-byte cp.async with a
# uniform shared offset, sm_120, CUDA 13.0) and the first launch faulted with "illegal instruction".
# Usage: sass_desc_guard.sh <binary-or-cubin> [cuobjdump]   exit 0 = clean, 1 = bad descriptor found, 2 = usage / tool error / empty dump
set -euo pipefail
bin=${1:?usage: sass_desc_guard.sh <binary-or-cubin> [cuobjdump]}
tool=${2:-cuobjdump}
# Stream the SASS through awk (no copy of the dump in a shell variable). Two symptoms of the bad encoding: an odd
# desc[URn] index, and an LDGSTS whose address adds a uniform register ([R+URn]). An empty dump (no functions or no
# LDGSTS) is a tool error, never a PASS.
set +o pipefail
result=$("$tool" -sass "$bin" 2>/dev/null | awk '
  /Function :/ {fn = $NF; f++}
  /LDGSTS/ {l++}
  /desc\[UR[0-9]*[13579]\]/ || /LDGSTS.*\+UR[0-9]/ {n++; if (n <= 5) {gsub(/  +/, " "); print fn ": " $0}}
  END {print "functions " f + 0 " ldgsts " l + 0 " bad " n + 0}')
set -o pipefail
printf '%s\n' "$result"
read -r _ functions _ ldgsts _ bad <<< "$(printf '%s\n' "$result" | tail -n 1)"
if [ "${functions:-0}" = "0" ] || [ "${ldgsts:-0}" = "0" ]; then
  echo "sass_desc_guard: $tool produced no functions or no LDGSTS for $bin" >&2; exit 2
fi
if [ "$bad" != "0" ]; then echo "sass_desc_guard: FAIL ($bad bad descriptor operands)"; exit 1; fi
echo "sass_desc_guard: PASS"
