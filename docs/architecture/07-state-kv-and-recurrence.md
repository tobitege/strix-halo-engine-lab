# 07 — KV, Recurrent State and Snapshots

## Decision

Every request owns logically independent execution state.

Concurrency, speculative decoding and prefix reuse MUST preserve that independence.

## State classes

A session may contain:

- attention KV;
- recurrent state;
- convolution or short-history state;
- sparse-attention index state;
- n-gram history;
- RNG state;
- speculative checkpoints;
- accepted position;
- prompt-cache metadata.

Each class MUST have explicit lifetime and byte accounting.

## Allocation

Persistent session state SHOULD be allocated from capacity-known pools created after model admission.

Unbounded per-token allocation is forbidden.

The engine SHOULD know the maximum number of positions and sessions it can sustain before accepting traffic.

## KV layout

KV layout SHOULD optimize the dominant decode access pattern while keeping append operations simple.

The layout MUST support:

- deterministic indexing;
- prefix retention;
- rollback or truncation;
- bounded context growth;
- per-session isolation.

## Shared KV and tier policy

The shared session layer owns KV slots, their generations, lifecycle and snapshot
contracts. Family bindings supply physical row and page layouts, including the rolling
or sparse state the model needs. Prompt chunks, decode and draft verification use the
same logical slot and position. Only committed rows become visible to later requests or
prefix reuse. Cache identity and rank agreement include the effective KV precision.
[Session KV contract](../../include/strix/session/kv.hpp).

On routes that expose the shared KV control, set `--kv PRECISION` or the serving
configuration key `kv`. EXACT requires the model's native reference storage, including
any model-defined quantization. FAST and TURBO resolve qualified formats by route and
regime. An explicit admitted value overrides the tier choice. Inspect the effective
configuration or `strix-kv` receipt for the precision, format identity and source.
[Engine option reference](../getting-started/engine-reference.md).

| Format | Model-route behavior |
| --- | --- |
| BF16 | Reference storage on Qwen3.8-27B HIP and CUDA. `--kv bf16` requests BF16 explicitly. |
| FP8 | Qualified CUDA dense Qwen TURBO regimes pair the E4M3 shadow with its decode attention. DeepSeek keeps its model-defined FP8 and FP4 storage in every tier. |
| INT8 | Qwen3.8-27B HIP FAST and TURBO decode CLIs default to the Int8G16 split-K shadow on main. Qwen Flash Next's token-scaled QSA INT8 is a separate opt-in format. |
| INT4 | READY for Qwen3.8-27B HIP as the TURBO default and an explicit option outside EXACT. The separate CUDA binding is READY for explicit trial. |
| NVFP4 | READY for explicit CUDA dense Qwen use outside EXACT. Its identity and gate evidence are separate from signed INT4. |

Qwen3.8-27B HIP FAST reads tiles overlapping the first 256 sink positions or the last
256 visible positions from the BF16 master and reads the other tiles from the Int8G16
shadow. Tile boundaries follow each query's position. `STRIX_KV8_BF16_HEAD` and
`STRIX_KV8_BF16_TAIL` override those counts. Set both to `0` to read the full shadow.
`--kv bf16` under FAST retains BF16 split-K. Use `--decode-attn exact` without a
conflicting KV request to select the exact BF16 walk. The FAST INT8 default reports
`source=fast-default`.

The Int4G16 shadow uses signed four-bit codes with a half-precision scale per 16
features. Both shadows retain the BF16 master. The narrower format reduces shadow
size and decode read traffic while the master continues to count against capacity.
Select `--kv int8` or `--kv bf16` to override the incoming HIP TURBO INT4 default.
[HIP and CUDA rollout and gate evidence](../models/qwen3.8-27b/README.md#tier-defaults).

The shared quantized read contract covers mapped rows, independent key/value scales
and causal and window masking. HIP binds IU8/IU4 products and CUDA binds INT8,
E4M3 and NVFP4 products where the corresponding device body is available. Model
adoption requires writer and reader bindings, capacity accounting and qualification of
serial, resumed and speculative execution under the same KV identity.
[Low-precision operations](06-quantization-and-numerics.md#shared-low-precision-operations).

## Recurrent state

Recurrent state MUST have a canonical update order.

Speculative execution MUST NOT commit recurrent state until the corresponding tokens are accepted.

Rollback design MUST compare at least these candidate strategies when recurrent state is material:

- full per-candidate snapshots;
- one pre-window snapshot plus accepted-prefix replay/recompute;
- sparse checkpoints inside a window plus bounded replay.

The comparison MUST include retained bytes, bytes written per speculative cycle, replay arithmetic, extra input retention and rejection position. Snapshot size alone is not a sufficient metric.

Where full snapshots are expensive, the preferred starting strategy is:

1. retain the minimal pre-update state needed;
2. verify candidate tokens;
3. replay or recompute accepted updates;
4. restore rejected tails without cloning the entire state per draft.

## Snapshots

Snapshots SHOULD store only valid state, not full allocated capacity.

Snapshot validity MUST include partially completed auxiliary structures such as sparse-index blocks, convolution windows, short histories and any other state whose logical boundary may lag the accepted token position.

Transient speculative state SHOULD be released when no active round needs it; retained conversation state MUST NOT keep draft-only capacity indefinitely.

Persistent snapshots MUST include enough identity to reject incompatible reuse, including:

- model identity;
- execution-layout identity;
- kernel-plan identity;
- context/chunk-plan identity;
- state-schema version.

## Prefix reuse

A retained prefix MUST correspond to a real semantic boundary in the rendered token stream.

Reuse MUST stop at the longest prefix for which all required state classes are valid.

A cached prefix that matches token IDs but not recurrent, sparse or auxiliary state MUST NOT be reused.

## Eviction

Prefix state is a bounded cache.

Eviction policy SHOULD consider:

- bytes held;
- rebuild cost;
- recency;
- session activity;
- current memory pressure.

Admission takes priority over retaining old prefixes.
