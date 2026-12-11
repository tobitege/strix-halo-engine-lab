# Block drafter levers

The resident block drafter (`src/spec/dflash/dflash_resident.hpp`) reads four levers. They are rows of
`profile::drafter::kLevers` (`include/strix/profile/drafter.hpp`) and resolve through the shared profile resolver over the
entry point's lookup. All four are off by default on every tier. An explicit `1` that the tier, the backend or a sibling
lever does not allow is refused at startup. It is never switched off silently.

| Switch | Lever | Class | Runs under | Identity of `1` | Pending |
|---|---|---|---|---|---|
| `STRIX_DRAFT_SPLITKV_WINDOW` | `draft.split-kv-window` | bit-changing | TURBO, HIP | `split-kv-window-wmma@1` | integrated-preset speed receipt |
| `STRIX_DFLASH_SPLIT_HALF` | `draft.split-half` | bit-changing (schedule of `draft.split-kv-window`) | TURBO, HIP, with `STRIX_DRAFT_SPLITKV_WINDOW=1` | `split-kv-window-wmma@1+half-tiles@1` | device fixture (half-tile records == stored 16-row records), ISA reading of the G = 8 program |
| `STRIX_DFLASH_SHORTLIST_HEAD` | `draft.shortlist-head` | bit-changing | FAST / TURBO, HIP | `shortlist-head-fma8-reference@1` | acceptance receipt against the full head; binding to the shared LM-head family |
| `STRIX_DFLASH_RAGGED_HEAD` | `draft.ragged-head` | EXACT schedule | every tier and backend | `v1` (incumbent) | timing receipt |

## `STRIX_DFLASH_SPLIT_HALF`

Each program handles eight query rows, as half tiles over a clean ring. The block's own K/V rows are staged from the
pass's prepared rows and never stored in the ring. The ring therefore holds committed context only. The records are the
split-KV window form, bit for bit (host oracle). That makes this a schedule of that lever, so it carries the same tier.
It needs a windowed drafter of 4, 8 or 16 block rows and GQA group 4 or 8. It also needs no key-split workspace.
`STRIX_DFLASH_SPLIT_KV` defaults on and admits that workspace on engines that qualify, so set `STRIX_DFLASH_SPLIT_KV=0`
together with this lever. The incumbent 16-row `segment_body` is unchanged. The half-tile program is a separate body
(`half_segment_body`, `src/attn_core/split_kv_window_decode.hpp`).

## `STRIX_DFLASH_SHORTLIST_HEAD`

Proposals are scored over three sets of candidates:

- the static ids;
- the control ranges;
- a hot-rare table filled from the token stream.

The scores come from the scalar reference scorer, which is not the arithmetic of the engine's full head. The verifier
still decides every emitted token, so greedy output does not change. Proposals, their confidences and the proposal
digest can change, so acceptance can move. The row counts, control ranges and miss window are the model's drafter
policy. The adapter supplies them through `shortlist_geometry()`, `shortlist_pressure()` and `shortlist_head_table()`;
nothing is compiled in. The serve layer must also report each lane's prompt and committed ids
(`observe_prompt_tokens`, `observe_committed_tokens`). Otherwise the lane's pass holds the full head (`unfed`).

## `STRIX_DFLASH_RAGGED_HEAD`

When a cohort pass has lanes with different proposal counts, only their live rows are packed for the head and the
top-k. Every live pick and confidence equals the uniform pass, bit for bit. Rows past a lane's count are cleared to
pick 0 and confidence 0.
