# Inkling 2 Small

The host CLI can inspect the published checkpoint contract and estimate the
memory required for one target-only text slot. Generation, serving, vision
and speculation await a Small runtime binding and qualification.

The [model declaration](../../../models/inkling2-small.toml) pins the
publisher's mixed NVFP4/MXFP8 checkpoint. The text decoder has 48 physical
layers and visits each layer once. Each six-layer residual block has five
local layers followed by one global layer. All layers have 384 routed
experts and select eight per token. The residual width is 4,608, the
query width is 6,144, and the eight KV heads have a width of 128 each.
[Published model card, configuration and index](https://huggingface.co/thinkingmachines/Inkling-2-Small/tree/885d78bfca61a7e9a498e33cfa7ad35850533b8c)

## Forward specification

| Stage | Shared component used by Mini | Small binding data |
| --- | --- | --- |
| Tokenize, embed and normalize | Shared tokenizer and Inkling chat formatter, tensor lookup and RMSNorm | Checkpoint tokenizer/template and `model.llm.` roles. Embedding and head are each `[201024, 4608]`. |
| Block residual reads and end-of-block capture | [Residual mixing](../../../src/core/residual_mix.hpp) and [prepared GQA residual input](../../../src/attn_core/prepared_gqa_residual.hpp) | Eight blocks of six physical layers. Retain the completed block vectors and current residual per row. Global attention has separate Q, K and V residual queries. |
| Prepare Q/K/V and apply attention | [Prepared GQA](../../../src/attn_core/prepared_gqa.hpp) and [attention with a sink and learned relative bias](../../../src/attn_core/prepared_gqa_attention.hpp) | Q is `[6144, 4608]`, K and V are each `[1024, 4608]`. Relative width is 16 with extent 1,024. The declaration carries the four-tap convolutions, clipping, normalization and global position scaling. |
| Append K/V and retain convolution history | [Shared visit-cache layout](../../../include/strix/session/kv_row_append.hpp) | One BF16 K/V cache per physical layer, capped local rings, full history in eight global layers, and four FP32 convolution histories with three retained rows each. |
| Route and apply MoE | [Shared routing](../../../src/moe_core/route.hpp), [grouped microscaled execution](../../../src/moe_core/grouped_microscaled.hpp) and [matrix formats](../../../include/strix/weight/formats/microscaled.hpp) | Sigmoid top-8 with selection bias and renormalization. Routed width is 2,304. Logical gate/up slab is `[384, 4608, 4608]` with interleaved rows, and down is `[384, 4608, 2304]`. Layers 0–39 use NVFP4 and 40–47 use MXFP8. |
| Final residual, normalization and logits | Shared residual mixing, projection and sampling | Final residual query and vocabulary head. Only 200,058 logits are valid. Apply the 30.0 softcap and stop at 200006. |
| Optional MTP and vision | Shared [drafter discovery](../../../include/strix/spec/draft/drafter_discovery.hpp), verification, and the [Inkling vision adapter](../../../src/inkling2/inkling2_vision.hpp) | The declaration records the original five-layer MTP sidecar, its residual taps, and the vision tower geometry. Device admission and Small-specific binding checks are pending. |

`models/inkling2-small.toml` holds the Small-specific dimensions, schedule,
tensor role names and artifact names. `include/strix/model_data/inkling2_small.hpp`
is derived from that file. `src/inkling2/inkling2_small_spec.hpp` supplies the
per-rank model footprint to the shared deployment planner. A future executor
needs checkpoint admission across the 24 shards and bindings at Small's
widths and expert count. The Mini pair prefill and hand-off route ends with a
single decoder holding the whole model. Small's resident pair needs both ranks
to keep their layer ranges through decode.

## Host CLI and memory

```sh
strix inspect inkling2-small --json
strix plan inkling2-small --context 1048576 --devices tests/fixtures/cli/inkling2-small-single.toml --json
strix plan inkling2-small --context 1048576 --devices tests/fixtures/cli/inkling2-small-pair.toml --json
```

Run the host CLI regression with `python tests/inkling2/small_spec_cli_test.py PATH_TO_STRIX`.

The plans read a [device declaration](../../devices.md) and report
`measurement: false`, `execution: false`, and the chosen topology, rank
budgets and footprints. A pair declaration needs a link. The example
inventory files use hypothetical effective ceilings, in GiB.

| Context | Single, 512 GiB | Pair, 256 GiB per rank |
| --- | ---: | ---: |
| 131,072 tokens | 379.59 GiB | 219.95 / 184.70 GiB |
| 1,048,576 tokens | 407.59 GiB | 237.45 / 195.20 GiB |

These are estimated requirements including the default 8 GiB deployment
margin and a provisional 4 GiB workspace per rank. The planner starts with
the 390,056,448,320-byte indexed tensor payload. It computes the expert
slabs from shared packing strides, then reserves the remainder on each
rank as an upper bound for the unassigned tensors and outer scales.
The pair cuts after 30 layers, on a block boundary. Rank 0 owns layers
0–29 and the embedding, and rank 1 owns layers 30–47 and the head.
Each rank keeps its layer K/V and convolution state. The estimate
reserves two seam buffers for the embedding, completed block vectors
and current residual for a window of up to 128 prompt rows. Local
K/V rings round up for that append window and cap at the requested
context. Global layers reserve the full context.

The official weights require roughly 363.27 GiB before runtime state,
so both a 128 GiB node and a pair of 128 GiB nodes are refused. The
estimate covers the indexed checkpoint and one target-only text slot.
MTP weights and state, vision execution buffers, multiple slots, and any
backend-specific weight images require separate budgets.
