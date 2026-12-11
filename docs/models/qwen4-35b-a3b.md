# Qwen4-35B-A3B weight packs

The Qwen4 converter takes a local BF16 release directory and writes a GGUF target.
Use `--mtp-out FILE` to emit a separate MTP drafter. Keep the matching drafter with
the selected target and check the effective configuration before comparing CLI and HTTP.
Described-model loading uses `STRIX_QWEN_DESCRIBED_MODELS=qwen4-35b-a3b` where required.
See [two-node inference](../engine/serve/two-node.md#qwen4-replicas-and-paired-prefill)
for replica admission and paired prefill.

| Pack | Stored weights | Selection |
| --- | --- | --- |
| Q8_0 | Existing Q8_0 pack and its declared PLE storage | Supply the model file for the incumbent EXACT route. |
| G5 (`qwen4-udplus-g5-q5ple-v1`) | Q5_K routed gate/up, copied Q5_K or Q6_K routed down, and a Q5_1 PLE n-gram table | The HIP TURBO launcher preset selects the adjacent `qwen4fix4-g5.gguf` when present. |
| UD+5 (`qwen4-udplus-q5ple-v1`) | Q4_K routed gate/up in blocks 0–23. Later gate/up are Q5_K. | Supply the asset explicitly. TURBO qualification remains pending. |
| Q8HC (`qwen4-strix-q8hc-v1`) | Q8_0 experts, dense weights, indexer and PLE. Block and output HC mixers are BF16. Norms, routing and other declared auxiliaries keep FP32. | Build with the recipe-capable converter and supply the asset explicitly. FAST qualification is pending. |
| H32 (`qwen4-h32-iq4-nl-v1`) | Rotated IQ4_NL for all routed expert roles with a shared signed Hadamard basis | Explicit HIP TURBO candidate when the H32 pack binding is available. |

## Run the G5 preset

Place `qwen4fix4-g5.gguf` beside the supplied asset and select the HIP preset through
the launcher.

```sh
strix run qwen4-35b-a3b --backend hip --profile turbo --asset MODEL.gguf
```

The launcher projects `--turbo-profile-model` and `--turbo-profile-model-pack`. The
decoder selects the file before discovering the drafter. It prints the selected file and
checks the declared pack against the GGUF tensor types. A missing preset file keeps the
supplied asset and emits a note. An existing preset file with a different pack is an error.

For an explicit TURBO pack comparison, pass the native weight selection after the
launcher's `--` separator.

```sh
strix run qwen4-35b-a3b --backend hip --profile turbo --asset CANDIDATE.gguf -- --turbo-weights native
```

Explicit `--turbo-weight-bits`, `--turbo-weights-pack` and
`--turbo-weights-profile-pack` also keep the supplied GGUF. Keep the pack and its
matching drafter fixed when changing a runtime switch.

## Build G5 and the Q8HC quality candidate

The following commands require the recipe-capable converter. `--plan-only` checks the
mapping and sizes before writing. G5 regenerates gate/up for blocks 0–23 from the BF16
release and copies later gate/up and all down from `G5_BASE.gguf`. The converter checks
source names, shapes, storage types and extents before copying.

```sh
python3 tools/qwen4/convert.py HF_DIR qwen4fix4-g5.gguf \
  --recipe tools/qwen4/recipes/g5.json --recipe-source G5_BASE.gguf --receipt g5.json

python3 tools/qwen4/convert.py HF_DIR qwen4-strix-q8hc-v1.gguf \
  --recipe tools/qwen4/recipes/q8hc.json --receipt q8hc.json
```

The converter in the base integration can build the same layout with the legacy
pack controls. Pass both source GGUF shards as a comma-separated `--take-from` list
and use the matching UD+5 file for reuse.

```sh
python3 tools/qwen4/convert.py HF_DIR qwen4fix4-g5.gguf --pack q4_k --ple-type q5_1 \
  --take-from EXPERTS-1.gguf,EXPERTS-2.gguf --reuse UDPLUS.gguf --expert-raise gate_up:q5_k@0-23
```

The recipe chooses the formats for the whole target. Its optional
`--mtp-out` emits the standard Q8_0 sidecar. The HIP Q8HC candidate uses the file-backed
PLE lookup for its Q8_0 table.

Evidence for these combinations is **pending integrated run**. Use the
[optimization catalog](../optimizations.md#qwen4-weight-packs) for runtime controls and the
[gate methodology](../methodology.md#tiers-and-gate-v2) for qualification.
