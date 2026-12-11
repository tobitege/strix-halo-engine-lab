# SCL quality gate (Q-gate)

Checks that the optional selective contrastive lookahead (SCL) decoding lever
does not lower answer quality. CPU only, standard library only. The gate uses 840 procedurally generated, exactly checkable rows: 6 families
(arith, time, list, algebra, units, string) x 2 strata (`plain`: reasoning
effort none, 160 tokens; `think`: effort low, 1024 tokens) x 70 rows. Every
prompt asks for a final line `Answer: <value>`.

## Arms (same rows)
- `base`: plain greedy decode.
- `null`: lever on with a threshold that never triggers. Its token ids must be
  byte-identical to `base`; any difference marks the run INVALID.
- `scl`: lever on.

## Commands
    python scl_qgate.py build --out rows.jsonl [--seed 1] [--per-cell 70]
    python scl_qgate.py build --check rows.jsonl      # exit 1 if it differs
    python scl_qgate.py extract "text ... Answer: 42"
    python scl_qgate.py reduce --rows rows.jsonl --arm base=b.jsonl \
        --arm null=n.jsonl --arm scl=s.jsonl [--budget-ms N] --out report.json
    python scl_qgate.py selftest

## Result contract
One JSON object per line per arm, any order, extra keys ignored:
`id`, `text`, `ids_sha`, `decode_tokens`, `decode_ms`, `prefill_ms`, `wall_ms`.
A row missing from an arm is an error. The answer is the last `Answer:` line,
normalised (whitespace, lowercase am/pm, no trailing period, plain integers).
No such line counts as wrong.

## Verdict rule (per non-base arm, paired against base)
b = base right and arm wrong, c = base wrong and arm right. The p-value is
the exact two-sided McNemar binomial test (up to b+c = 2000).

- `INVALID`: null identity failed.
- `FAIL`: a stratum has a significant loss (delta < 0, p < 0.05), or the
  overall delta is negative.
- `PASS (gain)`: overall delta >= 0 with p < 0.05 for a gain.
- `PASS (neutral)`: overall delta >= 0 and no significant stratum loss.
- `OVER-BUDGET` is added when `--budget-ms` is given and the mean wall time
  per task exceeds it.
