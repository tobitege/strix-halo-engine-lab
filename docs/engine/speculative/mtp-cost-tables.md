# Persisted MTP window-cost tables

The Qwen MTP min-p window controller chooses, every cycle, between serial decode and the R2 / R4 / R8 verify
windows by expected tokens per measured millisecond. A new request used to start with no cost estimates: each window
size was first tried, then timed. Window-cost tables keep the measured costs between processes and give the next
request a starting point.

## What is stored

One small text file per key. Entries are named `r1` (serial, ms per emitted token) and `r2`, `r4`, `r8` (ms per
verify cycle); each holds the median of at least three measured cycles and its sample count. The file repeats every key
field and carries a format version, a generation, an epoch and a checksum.

Key fields (a table is used only when all of them match):

| Field | Content |
|---|---|
| engine | `qwen-mtp-minp` |
| binary | SHA-256 of the running executable |
| device | HIP device name, architecture, compute units, memory, clock, HIP runtime and driver versions |
| model | target model content identity |
| policy | requested route (tiled, HTTP, batched, `--http-batch` value or `auto`, cohort size), kernel plan, execution and numerical profile identities, optimization profile, the effective CLI without prompts and outputs, and the `STRIX_` / `HIP_` / `HSA_` / `AMD_` / `ROCR_` / `GPU_` environment (except `STRIX_COST_TABLE*` and `STRIX_CYCLE_LOG`) |
| bucket | context bucket: 0 below 8192 positions, then one per doubling |

The automatic HTTP slot capacity is not keyed: it follows free memory at startup and differs between runs of the
same command.

## How the controller uses it

- The prior is bootstrap-only. It is kept apart from the measured samples and adds no sample weight: a window size uses
  its table cost only until it has a timed sample of its own in this request, and every remaining prior expires after
  4 cycles. Warm-up, acceptance calibration and re-probing are unchanged.
- Used only when every window owner passes the existing policy-selection (serial-equivalence) guard; never for sampled,
  cohort, depth/survival-controller or timing-independent sessions.
- Drift check: on each load a rotating 15 % of the entries (at least one) is re-timed instead of seeded; a re-timed
  entry more than 15 % away from the table withdraws the whole table (`STRIX_COST_TABLE_RECHECK`,
  `STRIX_COST_TABLE_DRIFT`).
- Writes happen at the next request and at teardown: locked merge, atomic replace, never throwing. A missing, corrupt,
  oversized or mismatched file is ignored (cold start) and replaced by the next store.
- One stderr line per loaded bucket: `cost-table: qwen-mtp-minp bucket B loaded|missing|corrupt|version|mismatch
  entries=N recheck=rX file=<name>`. `STRIX_CYCLE_LOG=1` prints one line per window (rows, emitted tokens, ms, cost in
  use, own samples, live priors).

## Separately priced draft work

For the Qwen HIP TURBO greedy route with several admitted prefix windows, start the CLI or HTTP server
with `STRIX_MTP_CONTROLLER=priced-minp` to try the separately priced controller.
`STRIX_MTP_CONTROLLER=min-p` selects the unpriced min-p controller; an unset control selects the seeded
controller below under FAST and TURBO. Fixed-depth, sampled and timing-independent
verification retain their existing schedules. The single-request controller does not change cohort
row planning.

The controller learns elapsed draft time per completed predictor step and the remaining cycle cost
per verify width. When comparing continuation with stopping, it adds the cost of the full proposed
chain to each width's residual cost. The draft's min-p and the target's acceptance rules still apply.
The priced controller starts each request with fresh costs and does not import the combined costs in
the persisted table. The CLI receipt names the active controller `priced-minp-v1`.

`STRIX_CYCLE_LOG=1` also emits `mtp-cycle-timing` lines for single-request cycles. They include
physical and active verify rows, executed draft steps, accepted candidates, emitted tokens and
host elapsed times for drafting, verification including prefix commit, and reconciliation. Joined
device chains report `joined=1` and their draft work can extend into the verification interval.
Use logging-off runs for throughput. Device qualification is pending.

For adaptive Qwen HIP greedy decode in FAST or TURBO, the default (unset `STRIX_MTP_CONTROLLER`, or
`seeded-minp`) is the separately priced seeded controller when the request starts on a committed prefix shorter than 512
positions. The CLI and single-request HTTP server use the same policy. The first cycle buys at most
one draft. The first timed R2 cycle sets the scale for other widths and the predictor step estimate
replaces its initial relative prior. Until the request has timed two widths, each additional
verify row adds one quarter of the R2 cost. After that, a width without its own sample is priced
on the slope of the request's timed widths: the line through the two widest timed widths below it,
or between the nearest timed widths around it, never with a falling slope. A width with one timed
sample is ranked at no more than that prediction, so one slow first window cannot rule it out. Its
second sample decides. Estimates are request-local. A wider owner runs when its expected yield pays
for the draft and verification work, with no compulsory warm-up or re-probe.
The fixed quarter-per-row prior priced R8 at 2.5 x R2. That is about 1.5 x its measured cost on
gfx1151 (R2 23.7, R4 27.8 ms verify), so no request ever drafted toward R8 or timed it, and code
lost its 8-row windows (49 instead of 40 cycles for 127 tokens).

The verifier keeps its admitted physical widths and bounds routed expert work by the candidate
prefix. `STRIX_MTP_CONTROLLER=min-p` restores the previous controller. Measured on Qwen4 Q4_K C1
en-prose, 256 tokens, ids equal: FAST 3,484 -> 3,418 ms (-1.9 %, 3/3 rounds) and TURBO 4,116 -> 3,988 ms
(-3.1 %, 2/2); a 2,048-token prompt is unchanged (not engaged). Requests
starting at 512 positions or later, EXACT, sampled decode, fixed-depth decode and explicit
confidence cuts retain their existing policy. The CLI receipt names the candidate `seeded-minp-v2`
(cost model `measured-slope-prior-v2`). With
`STRIX_CYCLE_LOG=1`, both entry points log activation at the first seeded cycle.

## Where the tables live and how to switch them off

On by default. Tables live in `STRIX_COST_TABLE_DIR` when it is set, else under the user cache directory:
`$XDG_CACHE_HOME/strix/cost-tables`, else `~/.cache/strix/cost-tables` (Windows: `%LOCALAPPDATA%/strix/cost-tables`).
The directory is created on the first store; if it cannot be written, the run simply has no table (cold start, as
before). A directory inside a source checkout (any ancestor holding `.git`) is refused. Deleting the directory resets
every table.

OFF: `STRIX_COST_TABLE=0`, or `STRIX_COST_TABLE_DIR=off` (also `0` or empty).
The historical baseline (`--baseline`, `STRIX_BASELINE=1`, `STRIX_QPF2K_DEFAULTS=0`) also turns the default directory
off; an explicit `STRIX_COST_TABLE_DIR` still applies there. The first MTP verifier of a process logs
`cost-table: directory source=env|default|off|baseline|refused|unavailable [dir=...]`.

## Measurement

gfx1151, Qwen3.8-Flash-Next with the distillG MTP sidecar, min-p 0.7, rows 2/4/8, HTTP server, 8 short prompts x 2
passes, 100 tokens, 6 paired cold/warm rounds (one pair per turn, order alternating, prompt order rotated, frozen
starting table, per-window log in every arm): decode rate over the first 32 tokens +3.3 % (95 requests), first 64
+0.5 %, whole request +0.15 % (95 % CI -0.19 to +0.49 %, warm faster in 5 of 6 rounds). Token ids, per-position
committed full-logit SHA-256 and final-state SHA-256 equal the no-table run (CLI agent/en2/es2 and the server set,
including requests whose window schedule changed).
