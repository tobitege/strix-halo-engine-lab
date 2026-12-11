# C1 decode GEMV pricing kit

Host-side helper plus a design for the device bench that prices every C1 decode GEMV family.

## What it fixes versus the earlier trace pricing
1. Per-token denominator. `family_roofline.py trace --unit token` now refuses `--per` and requires
   `--decode-steps N` or `--count-marker REGEX [--marker-skip K]`. The marker is a kernel launched once per
   step (the LM head); steps = launches - K prefill launches. Never use the requested `--generate` count:
   EOS can end the run early.
2. Isolated cold-DRAM timing: required design below (no app implements it yet).
3. Family coverage: `families.tsv` lists all families. Rows marked TBD or "confirm" need the GGUF
   format census (bytes depend on the pack format; the non-head rows assume Q8_0 and BF16 and will
   overstate a Q4_K pack).

## Usage
    bash run.sh floors 228                       # floor us/call and ms/token at a bandwidth (GB/s)
    FAMILY_ROOFLINE=path/to/family_roofline.py bash run.sh trace TRACE.csv MAP.json 1

## Required no-model bench (not yet in the repo)
Existing no-model benches rotate cold copies but time private stand-in kernels
(`tests/core/dense_rows_split_bench_hip.hip`, `tests/hip_mmx_moe_bench.hip`), not the shipped C1 launchers.
The new mode must launch the shipped launchers (LM head in `src/hip_lm_head_launcher.hip`, HC in
`src/hip_hyper_mix_launcher.hip`, shared/GDN/QSA/router/routed launchers) with:
- per family N = ceil(96 MiB / bytes_per_call) + 1 distinct weight copies (total above the 32 MiB MALL),
  launches cycling copy i mod N, back-to-back, median of 5 rounds, hipEvent timing;
- a streaming-read calibration kernel in the same process (>= 1 GiB read) printing GB/s;
- a per-family line: family, shape, bytes/call, us/call, GB/s, % of calibrated bandwidth;
- output checked bitwise against the stock launch before timing.
