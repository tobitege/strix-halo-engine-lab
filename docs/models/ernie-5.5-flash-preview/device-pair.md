# Device engine (pair)

ERNIE 5.5 Flash Preview runs on the two Strix Halo nodes as a layer pair: rank 0
owns the embedding and layers [0,22), rank 1 owns layers [22,43) and the head
(final hyper-connection, final RMS, MultiMax, BF16 vocabulary projection). The
seam is four FP32 residual streams per row (65,536 B) over the shared pair link.
The default tier is EXACT. The native rank and server use the same profile resolver.
FAST and TURBO leave the decoded-tile candidate off unless it is explicitly enabled.

## Pair session protocol

`include/strix/ernie/pair_session.hpp` holds the pair session protocol once. The
native rank (`strix-ernie-rank`) and the shared server (`strix-serve`) use the
same prompt pipeline and verify commands over the same device class
(`src/ernie/hip/rank_device.hpp`) and read `--rank`, `--model`, `--port` and
`--ctx` through the same parser and resolver (`take_pair_option`,
`resolve_settings`). There is no second defaults branch.

A request opens with a header marked as a pipelined prompt (prompt length, window
rows, request ordinal, sampling flag) and the prompt ids. Both ranks then run the
prompt through the shared layer pipeline (`strix/pair/layer_pipeline.hpp`): windows
in prompt order, rank 1 runs window w while rank 0 runs window w + 1, and the
residual rows of a window cross over one `pair::Pipe` on the same link. Each later
token is one step: a header of one row and its stream row. After the prompt and
after every step the follower answers the greedy id (first maximum). A request that samples also receives the vocabulary row, in 64 KiB
frames, and the lead decides the token with the shared sampler
(`strix/serve/job_sampling.hpp`); temperature 0 never leaves the follower's id.
Every request starts at position 0 on both ranks with fresh attention history.

## Serving

Start both ranks together (each loads its checkpoint copy, then the pair link
opens; `ERNIE_TRANSPORT=usb4auto|tcp`, `ERNIE_PEER` on rank 1 for tcp):

```sh
strix-serve --model ernie-5.5-flash-preview -- --rank 1 --model RANK1_COPY_DIR
strix-serve --model ernie-5.5-flash-preview -- --rank 0 --model RANK0_COPY_DIR \
  [--tokenizer PATH] [--ctx N] [--slots N] [--prefill-window ROWS] [--max-tokens N] [--model-id NAME]
```

Rank 0 binds the HTTP listener; rank 1 takes the follower role of the shared
shell and serves no HTTP. `--print-effective-config` prints each value with its
origin and the context limits. The chat route uses the ERNIE chat template and
output parser (`strix/serve/ernie_chat.hpp`); `/v1/completions` takes a
token-id prompt and `return_token_ids` for exactness checks.

The shared cohort scheduler admits up to eight resident requests at contexts
through 16,384 positions. At longer contexts the automatic limit is one slot.
Set `--slots 1` on both ranks to serve requests serially. Both ranks must use
the same `--ctx` and `--slots` values and run the same build.

Each slot has its own attention history. The two ranks interleave passes across
slots using shared weights and scratch. A forward uses rows from one request.
When several requests decode one row each, rank 0 runs the next request's
layers while rank 1 runs the previous one (shared lane overlap,
`include/strix/pair/lane_overlap.hpp`). Each request still runs the same rows
on its own state, so its tokens do not change. Requests that sample or feed the
model drafter run one at a time. Set `STRIX_PAIR_LANE_OVERLAP=0` on rank 0 to
run every request one at a time.
The model drafter uses slot 0 when it is the only live request. Set
`STRIX_MTP=0` on both ranks for target-only decoding or pass `--no-mtp`.

Use `--greedy-id-only 1` in the family arguments to try the native ID-only
wire for greedy HTTP requests. Sampled requests still receive scores. The
default is `0` pending the device A/B. `--draft-depth N` caps draft proposals
to 0–7 tokens, with 0 disabling drafting. `--window-costs` supplies measured
half-window costs to the shared pipeline selector. With no costs, the solver
uses `--prefill-window`.

The provisional `--decoded-tile 1` arm requires FAST or TURBO. When the
MXFP4 layout and row count qualify for grouping, `--expert-grouping 0`
keeps that arm on the routed sweep for comparison.

## One node (`--world 1`)

```sh
strix-serve --model ernie-5.5-flash-preview -- --world 1 --model FULL_CHECKPOINT --ctx 4096 --slots 8
```

`--world 1` loads the full checkpoint on one node (rank 0, no follower, no link) and serves the same shared
`CohortSession` / `FixedKvCohort` through `pair::LocalSlots` (`include/strix/ernie/serve_slots.hpp`). The resident rank
runs all 43 layers and the head; one cohort round is one grouped device pass: the attention of each slot runs on its own
KV history and positions, the FFN and the head share the packed rows. Prompts that fit one native window share a pass
(`STRIX_SERVE_PREFILL_GROUP=auto|0`). The pair keeps the per-lane protocol above; it is not changed by this mode.

`--prefix-cache on|off` (default on) keeps aligned resident prompt and committed reply prefixes on one node
(`--world 1`, exact KV rows). The layer pair (`--world 2`) carries nothing between requests: the option has no effect
there, startup prints `ernie: prefix_cache off (world 2)` (a warning when `--prefix-cache on` was given), and
`--print-effective-config` (`prefix_cache`, `prefix_cache_reason`, `prefix_cache_requested`) and `/v1/capabilities`
(`prefix_cache.active`, `prefix_cache.reason`) report it. `--session-cache-mb N`
enables bounded RAM snapshots for requests with a `session` ID, and the shared session CLI moves a snapshot to disk
(`--session-prompt PROMPT.u32 --session-save DIR`, then `--session-load DIR --session-suffix SUFFIX.u32 --session-output
OUT`). Reuse restarts at a 128-row compressor boundary and replays the tail; the DSpark taps of slot zero are not restored.
Both options, and the exact-KV requirement (no `--decoded-tile`), apply to `--world 1` only.

## Limits (labelled)

| Limit | Value | Note |
| --- | ---: | --- |
| Positions per request | `--ctx`, default 16,384 | both ranks size their attention caches by it at load; at most 1,048,576 (the model maximum) |
| Rows in one prompt window | `--prefill-window`, default 2,048 | a multiple of 128 (the attention sub-piece), at most 8,192; the head runs on the last row of the last window only |

A prompt of `--ctx` tokens or more is refused as `context`, and a reply is cut at
the limit. The high-compression attention pools groups of 128 positions on the
device and the MLA layers select 2,048 rows below a window of 128 on the device,
so neither cache bounds the context any more.

## Routed experts in SP2

The native rank and server accept a complete checked expert sidecar with `--profile turbo --expert-pack FILE`.
Both ranks need the same sidecar and the full checkpoint named by `--model`.
The sidecar replaces the three routed projections of each target expert. The shared expert and drafter
use their checkpoint weights. EXACT and FAST select the checkpoint expert format. FAST qualification
requires gate v2 and a measured improvement for the intended workload.

```sh
strix-lowbit-pack-plan --model-description examples/ernie-pack-description.json \
  --cold sp2 --budget-gib 108 --reserve-gib 15 > ernie-sp2.tsv
strix-lowbit-calib-pack --model MODEL_DIR --plan ernie-sp2.tsv --technique rtn --table fixed \
  --checked-role routed_expert --threads 8 --out ernie-sp2.pack
strix-pack verify --model MODEL_DIR --pack ernie-sp2.pack
```

The SP2 file has 576 payload bytes per 2,048-weight row. The resident row has 580 bytes, or 2.265625
bits per weight including the scale and row metadata. The model has 64,512 routed matrices and an estimated
92.0 GiB of total resident weight payload with SP2. Budget separately for the fixed workspace, KV, allocation
overhead and process memory. The compact rows use the shared slot and expert-major sweeps. Large-prompt
performance and model fidelity of the SP2 route await qualification.

## Measured receipts

Pair decode, four fixed chats of 35 to 56 prompt rows, 16 generated ids each:

| Binary | Decode tok/s | Note |
| --- | ---: | --- |
| `29af8b7ee` | 6.73 to 6.76 | before the parallel norms |
| `a5d704d04` integrated build | 12.88 to 13.03 | chats 1 to 3; chat 0 measured 6.74 and includes the first-chat warm-up |

Time to first token 972 to 1,368 ms for 35 to 56 prompt rows. Load 78 to 84 s
per rank. Ids 16 of 16 equal to the host declared-order goldens on the four
fixed chats.

A served receipt (the same chats through `/v1/completions`) is pending.

## Packed HTTP decode qualification

`strix-serve --model ernie-5.5-flash-preview --asset MODEL_DIR -- --rank R --ctx 8192 --slots 8 --pair-decode-batch on`
enables packed decode on the pair. Both ranks use the same flag, context and slot count. Prefill uses
the layer pipeline. A plain decode round packs one target row per live request, with each row using
its own resident KV history. A lone request uses the same forward as the serial path. Use
`--pair-decode-batch off` (the default) for the incumbent per-lane forward.
With packed decode, `--pair-decode-shape` on rank 0 sets how a step's rows reach the ranks. `grouped`
(the default) sends one packed round. `rotated` splits the rows into two cohorts balanced by context
and issues both before reading either reply. Rank 0 then runs the second cohort's layers while rank 1
runs the first. `auto` picks a shape from rank 0's own stage timings, using the shared
`choose_decode_shape` and `DecodeShapeMeter` in `include/strix/pair/lane_overlap.hpp`. It returns to
`grouped` when measured rotated rounds are no faster. A step stays packed when the transport does not
verify delivery, when one cohort would be empty, or when both cohorts include a lane that reads scores.
Rank 1 is unchanged. The ids match the packed round only because the rank's decode rows are batch
invariant. Rank 0 prints one `ernie pair decode shape` line at exit with rounds, predicted and measured
ms per shape, and the reason for each packed step. The device identity check and timing receipts are
pending, so `grouped` stays the default. On rank 0,
`--prompt-u32 FILE --max-tokens N` runs one greedy request through the same scheduler and prints
the full generated IDs.

## Performance measurements

### Strix Halo prefill

These Strix Halo measurements use Radeon 8060S graphics, 128 GB per node and factory power limits.

Measured on `42fd3c3f7e`, 2026-11-30. FAST with default settings except where marked TURBO. Measured
pairs used host-only USB4 transport with the 2bq layout. CLI rows at 32,500 tokens come from one run.
HTTP runs discarded warm-up.

| Model | Hardware | Route | Profile | Prompt (tokens) | Prefill (tok/s) |
| --- | --- | --- | --- | --- | ---: |
| ERNIE 5.5 Flash Preview | USB4 pair | CLI (layers) | FAST | 2,048 / 8,192 / 32,500 | 368.4 / 566.4 / 594.8 |

ERNIE used synthetic repeated-token prompts.

### Strix Halo HTTP cohorts

Measured on `42fd3c3f7e`, 2026-11-30. FAST with default settings. C denotes concurrent clients. Aggregate
wall-clock tok/s include TTFT, with up to 128 output tokens per request after warm-up. Runs used short
prompts and the listed slot settings.

| Model | Hardware | Server | C1 | C2 | C4 | C8 | C16 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| ERNIE 5.5 Flash Preview | USB4 pair | 1 slot, serialized | — | — | — | 16.7 | — |
