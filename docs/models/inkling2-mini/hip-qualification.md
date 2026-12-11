# Inkling 2 Mini HIP qualification

The HIP CLI, text HTTP service, CLI image input and CLI DSpark are connected. Label the `--profile exact` reference arm **BASE** pending a bitwise reference for the same device arithmetic. Record the effective route and weight identity for every arm. A FAST selection that resolves to BASE supplies a resolver and identity check. A changing FAST route needs quality and measured speed receipts in the same regime.

| Gate | Evidence in the tree | Evidence needed for completion |
| --- | --- | --- |
| Checkpoint and tokenizer | Pinned single-shard text schema, optional index validation, tokenizer tests | Hash the shard, config, index and tokenizer used by each run. Pin the independent reference source and arithmetic. |
| CPU operators and loop | Synthetic CPU forward, loop restart and prior-pass messages, relative attention, convolution, packed experts, cache wrap and retry | Official-weight prefill and teacher-forced decode against independent logits and intermediate tensors. Cover both repeat boundaries, full/sliding attention and positions 1023–1025. |
| HIP text | Resident decoder and operator, verify and cohort fixtures | Integrated device fixtures, official-weight generation IDs, prefill and teacher-forced decode parity, with per-visit and per-block checkpoints and continuation across wrap after rollback. |
| HIP vision | Shared tower and splice, CPU/media fixtures, standalone tower comparison | Compare pixels, tower hidden/projected rows, image placement, first language logits and complete continuation IDs. Run the built-in image recipe end to end. |
| HIP DSpark | Separate `mtp.safetensors` shape validation, native drafter and synthetic device fixture | Official sidecar load, committed IDs/state vs serial, accepted/rejected windows and restore, with throughput and acceptance receipts. HTTP refuses DSpark. |
| Profiles and context | BASE and FAST CLI/serve resolution, held-out gate, context and KV planning | Effective profile identity on integrated binary, quality and gain by regime, 1K–128K and long-context capacity/continuation. |
| Placement | Single worker, two full-model replicas, shared PP/EP/TP predictions | Two-node throughput and native fidelity/transport checks for partitioned execution. |
| Small reuse | Shared kernels and execution mechanisms | Small checkpoint contract and non-looped binding are tracked separately. |

## Device build and inputs

Run on Linux with ROCm/gfx1151. Use pre-existing local assets. `MODEL_DIR` contains the [pinned Mini checkpoint](README.md#checkpoint-inspection). `OUT` is a fresh directory outside the source tree. `FIXTURES` contains plain-text token fixtures `text-{1,1023,1024,1025}.ids` and `prompt-{1024,8192,32768,131072,1048512}.ids` in whitespace-separated form, plus `image.json` with a fixed question and local image as a PNG data URL. `REF` contains independent expected artifacts for the same cases. Record the reference package commit, compiler, revision, file hashes, device, memory budgets, kernel and power settings. Keep receipts and fixtures outside Git.

```bash
set -euo pipefail
: "${MODEL_DIR:?}" "${OUT:?}" "${FIXTURES:?}" "${REF:?}"
mkdir "$OUT"
model="$MODEL_DIR/model-00001-of-00001.safetensors"
tokenizer="$MODEL_DIR/tokenizer.json"
b=build-inkling-hip
cmake -S . -B "$b" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=ON -DSTRIX_ENABLE_HIP_RUNTIME=ON -DSTRIX_HIP_ARCHS=gfx1151 \
  -DSTRIX_INKLING2_TOKENIZER_JSON="$tokenizer"
mapfile -t fixtures < <(ctest --test-dir "$b" -N -L '^inkling2$' -R '^strix-hip-inkling2-mini-' \
  | sed -n 's/^ *Test *#[0-9]*: \(strix-hip-inkling2-mini-.*\)$/\1/p')
test "${#fixtures[@]}" -gt 0
cmake --build "$b" --target strix-inkling2-mini-inspect strix-inkling2-mini-cpu \
  strix-inkling2-mini-hip strix-serve strix-inkling2-vision-gate \
  strix-inkling2-vision-gate-hip "${fixtures[@]}"
ctest --test-dir "$b" -L '^inkling2$' -R '^strix-hip-inkling2-mini-' --output-on-failure \
  | tee "$OUT/hip-operators.log"
git rev-parse HEAD > "$OUT/revision.txt"
sha256sum "$b/strix-inkling2-mini-hip" "$b/strix-serve" "$model" "$tokenizer" \
  "$MODEL_DIR/config.json" "$MODEL_DIR/model.safetensors.index.json" > "$OUT/sha256.txt"
"$b/strix-inkling2-mini-inspect" "$model" "$MODEL_DIR/model.safetensors.index.json" \
  > "$OUT/checkpoint.txt"
```

## Three-minute text and cache gate

Prepare the binaries and reference pack before the device turn. Build `strix-hip-inkling2-mini-verify-rows-test` and the six `strix-hip-inkling2-mini-{attention-prepare,attention-projected-bias,attention,short-conv,residual,grouped}-test` targets in the HIP build. Use the official shard and record its SHA-256, the reference package revision and the machine settings as described above.

The local reference pack contains `prompt.ids` with 2052 teacher tokens, plus `prefill.f32` and `decode.f32` with three full little-endian FP32 rows each. Each row is the 200058 scores after consuming the token at zero-based position 1023, 1024 or 1025. Use the checkpoint's independent reference for both arms. For prefill pass the first 1026 tokens and export its last three rows. For decode prefill 1023 tokens and feed the next three one at a time. `reference.json` has `schema` set to `inkling2-mini-boundary/v1`, `checkpoint_revision` set to the pinned revision, `reference_revision` identifying the independent implementation, `positions` equal to `[1023, 1024, 1025]`, and a `sha256` object keyed by the three data filenames. Set the two numerical limits before running.

```bash
python3 scripts/bench/inkling2/device-parity.py "$b" "$model" "$REF/boundary" "$OUT/boundary" \
  --max-abs "$LOGIT_MAX_ABS" --max-rel-l2 "$LOGIT_MAX_REL_L2"
```

Append `--check-inputs` for an offline pack and binary preflight. The device command caps the operator and model run at 180 seconds and retains the logs and JSON verdict. The model fixture loads weights once. It compares independent logits and top-1 at the sliding-window boundary, then exercises the physical KV ring rollover. It captures live KV and convolution history, restores the prior checkpoint, discards a staged window and partially accepts a window across the wrap. It compares checkpoint bytes, full continuation scores and picks to serial execution on the same decoder. Independent per-visit operator tensors, block intermediates, complete generation IDs, and CLI/server and DSpark qualification have separate checks.

## Text, image and DSpark

`REF/text-$n.generated` and `REF/image.generated` hold the independently generated lines in the form `generated ID ID ...`. `REF/*.f32` contains matching little-endian FP32 rows. The native arms export full greedy sequences and terminal prompt logits. With a bitwise independent reference, compare its corresponding files with `cmp`. For a different evaluation order, publish the absolute and relative L2 limits before the run as `LOGIT_MAX_ABS` and `LOGIT_MAX_REL_L2`. Report numerical agreement separately from the token-ID check.

```bash
for n in 1 1023 1024 1025; do
  read -r -a ids <<< "$(xargs < "$FIXTURES/text-$n.ids")"
  test "${#ids[@]}" -eq "$n"
  for backend in cpu hip; do
    "$b/strix-inkling2-mini-$backend" "$model" "${ids[@]}" --profile exact \
      --speculation off --generate 64 --logits "$OUT/text-$n.$backend.f32" \
      > "$OUT/text-$n.$backend.out" 2> "$OUT/text-$n.$backend.log"
    grep '^generated ' "$OUT/text-$n.$backend.out" | diff -u "$REF/text-$n.generated" -
    test "$(wc -c < "$OUT/text-$n.$backend.f32")" -eq 800232
  done
done

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 tools/vision/inkling2_vision_ref.py \
  --checkpoint "$MODEL_DIR" --out "$OUT/vision-ref" synth:40x40:7 synth:160x80:8
"$b/strix-inkling2-vision-gate" --checkpoint "$MODEL_DIR" --ref "$OUT/vision-ref" \
  --backend host synth_40x40_7 synth_160x80_8 | tee "$OUT/vision-tower-host.txt"
"$b/strix-inkling2-vision-gate-hip" --checkpoint "$MODEL_DIR" --ref "$OUT/vision-ref" \
  --backend hip synth_40x40_7 synth_160x80_8 | tee "$OUT/vision-tower-hip.txt"
for backend in cpu hip; do
  "$b/strix-inkling2-mini-$backend" "$model" --tokenizer "$tokenizer" \
    --messages "$FIXTURES/image.json" --profile exact --speculation off \
    --generate 64 --logits "$OUT/image.$backend.f32" \
    > "$OUT/image.$backend.out" 2> "$OUT/image.$backend.log"
  grep '^generated ' "$OUT/image.$backend.out" | diff -u "$REF/image.generated" -
  test "$(wc -c < "$OUT/image.$backend.f32")" -eq 800232
done

sha256sum "$MODEL_DIR/mtp.safetensors" >> "$OUT/sha256.txt"
read -r -a ids <<< "$(xargs < "$FIXTURES/text-1025.ids")"
"$b/strix-inkling2-mini-hip" "$model" "${ids[@]}" --profile exact \
  --speculation off --generate 64 > "$OUT/serial.out" 2> "$OUT/serial.log"
"$b/strix-inkling2-mini-hip" "$model" "${ids[@]}" --profile exact --speculation auto \
  --dspark "$MODEL_DIR/mtp.safetensors" --generate 64 > "$OUT/dspark.out" 2> "$OUT/dspark.log"
diff -u <(grep '^generated ' "$OUT/serial.out") <(grep '^generated ' "$OUT/dspark.out")
grep '^speculation mode ' "$OUT/dspark.out"
```

```bash
: "${LOGIT_MAX_ABS:?}" "${LOGIT_MAX_REL_L2:?}"
python3 - "$REF" "$OUT" "$LOGIT_MAX_ABS" "$LOGIT_MAX_REL_L2" <<'PY' | tee "$OUT/logit-comparison.txt"
import math
from pathlib import Path
import struct
import sys

ref, out = map(Path, sys.argv[1:3])
max_abs, max_rel = map(float, sys.argv[3:])
if not all(math.isfinite(limit) and limit >= 0 for limit in (max_abs, max_rel)):
    sys.exit("comparison limits must be finite and nonnegative")
row = struct.Struct("<200058f")
failed = False
for case in ("text-1", "text-1023", "text-1024", "text-1025", "image"):
    expected = row.unpack((ref / f"{case}.f32").read_bytes())
    norm = math.sqrt(math.fsum(value * value for value in expected))
    if not math.isfinite(norm) or norm == 0:
        sys.exit(f"{case}: unusable reference logits")
    for backend in ("cpu", "hip"):
        actual = row.unpack((out / f"{case}.{backend}.f32").read_bytes())
        delta = [a - b for a, b in zip(actual, expected)]
        if not all(map(math.isfinite, delta)):
            sys.exit(f"{case} {backend}: non-finite logit difference")
        absolute = max(map(abs, delta))
        relative = math.sqrt(math.fsum(value * value for value in delta)) / norm
        passed = absolute <= max_abs and relative <= max_rel
        failed |= not passed
        print(f"{case} {backend} max_abs={absolute:.9g} rel_l2={relative:.9g} {'PASS' if passed else 'FAIL'}")
sys.exit(failed)
PY
```

The tower gate uses its axial reference recipe. The end-to-end CLI arm must record the built-in `inkling2-vision-v1` identity and use expected logits for that recipe. For DSpark require proposed rows and both acceptance and restore witnesses, including across a wrap. The present CLI emits prompt-end scores, generated IDs and drafter counters. Independent text export, a native per-visit trace and real-checkpoint rollback digests are prerequisites for the remaining stage/state comparisons.

## FAST gate and measurements

Collect the two regimes of the explicit Q8_0 candidate with disjoint held-out prose, code and structured sources and a genuine evaluation-order null. Each class requires at least 800 scored rows. Provide enough input for 13 disjoint windows per class and band. This command covers the requested bands. Qualification also requires a measured gain of the effective candidate route in each selected regime.

```bash
python3 scripts/bench/inkling2/build-fast-gate-windows.py "$b/strix-inkling2-mini-hip" "$model" "$OUT/windows" \
  --tokenizer "$tokenizer" --count 13 \
  --source "prose=$FIXTURES/held-prose.txt" --source "code=$FIXTURES/held-code.txt" \
  --source "structured=$FIXTURES/held-structured.txt" \
  --band 1K=1024 --band 8K=8192 --band 32K=32768 --band 128K=131072
for mode in prefill decode; do
  for arm in REF REF2 NULL CAND CANDF NULLF; do
    bash scripts/bench/inkling2/fast-gate-v2.sh arm "$b/strix-inkling2-mini-hip" "$model" \
      "$OUT/windows/windows.tsv" "$OUT/q8-$mode" "$arm" "$mode"
  done
  bash scripts/bench/inkling2/fast-gate-v2.sh --expect-identical "$OUT/windows/windows.tsv" "$OUT/q8-$mode" "$mode"
  bash scripts/bench/inkling2/fast-gate-v2.sh qual "$OUT/windows/windows.tsv" "$OUT/q8-$mode" "$mode"
done
```

Run on an otherwise idle device. Measure the default HTTP path first. `ttft_ms` is client request-to-first-content. Prefill and decode rates use the server receipt. `VmHWM` is peak process RSS in KiB. GTT is device-wide sampled bytes. Record minimum MemAvailable separately on UMA to avoid double-counting. The commands run three interleaved trials per tier and context, with a fresh server per run and the model already loaded at request time. At 1M the prompt leaves room for 64 generated IDs. Record any admission refusal and its cause.

```bash
bash scripts/bench/inkling2/hip-qualification.sh "$b" "$MODEL_DIR" "$FIXTURES" "$OUT/http"
python3 scripts/bench/inkling2/qualification-table.py "$OUT/http" --require-complete --write
```

The kit emits a rendered copy at `$OUT/http/hip-qualification.md`. The optional `--write` above applies the eight default-arm rows to this document. The generator uses medians of the three timing trials, the largest RSS and GTT peaks, and the lowest available memory. It checks full completion IDs and the recorded arithmetic policy across trials within a tier. Review the referenced receipts and hardware metadata before publishing. Pass `long` or `q8` as the final kit argument and use a separate output directory for the long-context or explicit Q8_0 runs. Record their admission and quality verdicts separately.

<!-- inkling2-hip-http:begin -->
| Input tokens | Tier | Effective route/identity | TTFT ms | Prefill tok/s | Decode tok/s | Peak RSS KiB | Peak GTT bytes | Min available KiB | Receipt |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1024 | BASE | Pending | | | | | | | |
| 1024 | FAST | Pending | | | | | | | |
| 8192 | BASE | Pending | | | | | | | |
| 8192 | FAST | Pending | | | | | | | |
| 32768 | BASE | Pending | | | | | | | |
| 32768 | FAST | Pending | | | | | | | |
| 131072 | BASE | Pending | | | | | | | |
| 131072 | FAST | Pending | | | | | | | |
| 1048512 | BASE | Pending | | | | | | | |

<!-- inkling2-hip-http:end -->

## Placement predictions

For a topology of at least three ranks with measured memory and link parameters, include the checkpoint shard and a workload size. Both entry points print the shared `multi_device.partitions[].line` prediction in effective configuration.

```bash
strix run inkling2-mini --backend hip --asset "$model" --topology "$TOPOLOGY" \
  --placement-prompt-rows 32768 --placement layers --profile exact --print-effective-config
strix-serve --model inkling2-mini --backend hip --asset "$model" --topology "$TOPOLOGY" \
  --placement-prompt-rows 32768 --placement layers --profile exact --print-effective-config
```

`layers` predicts pipeline prefill over logical visit cuts with windows of up to 8192 tokens and charges a state handoff for single-rank decode. The seam cost uses the largest cut payload. The state cost uses full-context BF16 KV for all visits, an upper bound before local-window clipping. `--placement tensor --profile fast` inspects TP with a partial-sum fold across GQA groups and EP with expert-ID residency and routed rows returned in slot order. `exact` refuses TP with that fold. These are cost predictions. The shared launcher admits single-device execution and the router admits replicas. The standalone two-rank prefill binder has its own device gates.

For the optional replica arm, start both workers and the router as in the [two-node example](README.md#two-nodes-replicas), with the checkpoint, tokenizer, profile, context and slots of the single-worker control. Set `SINGLE` and `PAIR` to the respective base URLs. Verify complete response IDs and each worker's request count. Record one- and two-worker prefill and decode rates and ratios, batch makespan, aggregate throughput and per-node peak memory.

```bash
for arm in single pair; do
  endpoint=$SINGLE
  if [ "$arm" = pair ]; then endpoint=$PAIR; fi
  python3 scripts/bench/inkling2/http-qualification.py "$endpoint" "$FIXTURES/prompt-8192.ids" 8192 \
    --generate 64 > "$OUT/$arm-a.json" & first_pid=$!
  python3 scripts/bench/inkling2/http-qualification.py "$endpoint" "$FIXTURES/prompt-8192.ids" 8192 \
    --generate 64 > "$OUT/$arm-b.json" & second_pid=$!
  wait "$first_pid"
  wait "$second_pid"
done
```
