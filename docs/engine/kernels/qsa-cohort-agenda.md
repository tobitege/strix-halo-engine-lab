# QSA cohort agenda (selected-key prefill attention)

Header: `src/attn_core/qsa_cohort_agenda.hpp` (vendor-free, host and device). Host test:
`tests/qsa_cohort_agenda_tests.cpp` (`strix-qsa-cohort-agenda-tests`).

## Contract

A cohort is R (1..32) neighbouring query rows of one prefill group. Row r selected `n[r]` KV tokens,
its slots `0..n[r]-1`, non-decreasing, repeats allowed. The agenda holds:

- `entries`: the ascending distinct tokens of the cohort, each with an R-bit row mask;
- `slot_entry[r * stride + j]`: the entry that serves slot j of row r (repeats share an entry);
- `runs`: maximal runs of consecutive entries on one KV page (`page_tokens`, 0 = unpaged), each
  with its matrix chunk count (`chunk` entries per chunk) and tail (`count % chunk`, 0 = none);
- `reads`: KV rows read by the per-row route (sum of `n[r]`), by the cohort route (union size) and
  the page-run count, for receipts.

The union is built in parallel with the rank form of `strix/attn_rowgroup_union.hpp`, extended to
repeats: slot j of row r owns its token when it is the token's first slot in row r and no lower row
holds it; the entry index of a token is the number of owned tokens below it, summed over rows from
the per-row owner prefix counts.

## Route and identity

`build<R>()` resolves the route. The cohort route needs 1..32 rows, non-decreasing rows, at most
65535 slots per row and a union within `Capacity::entries`; otherwise the per-row route is kept and
the refusal is named (`rows`, `order`, `slots`, `capacity`).

The agenda changes which work-item loads a K/V row, never what a slot computes. A body that writes
each (row, slot) score from its entry at the row's own slot, with the per-slot product tree of the
per-row kernels, and keeps the row-ordered softmax and value sums, is EXACT (bitwise). A body that
re-associates sums across slots or entries is a FAST/TURBO identity, behind an explicit lever and
its quality gate.

## Status

Host contract and EXACT oracle only. No device kernel binds the agenda yet and no default changes;
the device binding, its KV counters at 8K/32K and its bitwise check are listed in the work ticket.
