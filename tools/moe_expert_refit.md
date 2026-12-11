# Refit affine4 expert banks

`strix-moe-expert-refit` is a host tool for recalibrating existing affine4 G16
expert banks against released MXFP8 or BF16 projection weights. It accepts expert counts,
projection shapes, checkpoint names, and moment consumers from a JSON plan.
Build the `strix-moe-expert-refit` CMake target with the host compiler.

```sh
strix-moe-expert-refit seed plan.json seed --threads 4
strix-moe-expert-refit plan.json fit.moments gate.tsv new-pack \
    --eval eval.moments --threads 4 --min-rows 16 --require-all
```

The plan lists the input bank files and their projections. Relative paths in
the plan resolve next to the plan file.

```json
{
  "format": "strix-moe-affine4-refit/v1",
  "banks": [
    {
      "source": "seed/layer20.safetensors",
      "metadata": {"format": "engine-bank-format", "checkpoint_revision": "checkpoint-id"},
      "projections": [
        {
          "prefix": "w13",
          "reference": "model.safetensors.index.json",
          "tensor": "layers.20.experts.w13",
          "reference_scales": "layers.20.experts.w13_scale",
          "consumer": "layers.20.experts.{expert}.gate",
          "shared_consumer": "layers.20.experts.{expert}.up",
          "reference_order": "split-to-interleaved"
        }
      ]
    }
  ]
}
```

Each projection points to a tensor with shape `[experts, outputs, inputs]`.
With `reference_scales`, the tool reads E4M3 codes and the matching U8 E8M0
scales of shape `[experts, outputs, inputs/32]`. It decodes one expert at a time
to FP32 from the released checkpoint. Omit `reference_scales` for direct BF16
tensors. The reference may be a safetensors file, index, or checkpoint directory.

Use `seed` to construct a G16 bank from the same reference. The bank's metadata
comes from the plan and must match its engine's loader contract. Use the same
seed directory in the refit plan. The seed uses power-of-two row factors and a
fixed grid of affine steps and offsets. It writes the decoded squared weight
error and reference energy to `seed.json`. These metrics measure reconstruction
before the activation-weighted fit. A seed projection has four planes with names
starting with the specified prefix.

| Suffix | Wire type | Shape |
|---|---|---|
| `.packed` | U8 | `[experts, outputs, inputs/2]` |
| `.tags` | U8 | `[experts, outputs, inputs/16]` |
| `.scales` | F16 | `[experts, outputs]` |
| `.table` | F16 | `[experts, 256, 2]` |

The default `reference_order` is `same`. `split-to-interleaved` maps the first
and second halves of the reference onto the even and odd seed rows. The
optional `shared_consumer` field checks that both legs of a fused projection
have the same calibration input.

Capture the activations presented to each expert projection with a model tap.
In Inkling's resident CLI, set `STRIX_CALIB_EXPERT_MOMENTS` to a new output file
and pass a teacher-forced manifest with `--profile exact --expert-batch-decode
--no-step-graph --gate-mode prefill --gate-rows 2 --gate-arm CAL --gate-out DIR
--gate-manifest FILE`. Use the native checkpoint and free routing. The capture
records BF16 gate/up and down operands for the MXFP8 coda layers and tags every
input by its expert and prompt window. Use separate fit and evaluation runs.
The shared `strix-calib-moments-from-rows --layout diagonal` tool can convert
recorded input rows to the moments format. Set the consumer names to the values
in the plan after substituting the expert index. The tool checks the gate
manifest and optional evaluation moments for overlap with the calibration IDs.
`--min-rows` defaults to one. Experts below that threshold retain their seed
bytes. `--require-all` requires coverage for every listed projection and expert.

The fit minimizes the sum of squared projection weight errors weighted by the
corresponding activation second moments. Each sweep solves for shared scale
and offset pairs using the current group assignments, then reconsiders codes
and the table entry for each group of 16. It scores the decoded BF16 values
before accepting an update. The diagonal objective approximates projection
output error. End-to-end logit KL requires held-out model execution.

The output directory contains the banks under the original basenames and
`refit.json` with before/after scores and coverage. The tool preserves bank
metadata, row multipliers, and the original layout. Select the output as a
candidate pack in the engine's FAST or TURBO qualification workflow.
