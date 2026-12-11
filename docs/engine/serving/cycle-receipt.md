# Serve cycle receipt

`STRIX_SERVE_RECEIPT=1` enables round receipts in the batched Qwen MTP adapter and shared cohort decoder. The switch is off by default.

The shared cohort decoder batches cycle and lane-cost lines in up to 64 KiB before writing to stderr. It flushes when
the decoder becomes idle, before the run summary, and on orderly shutdown. An unfinished batch can be lost when the
process is killed. Step tracing flushes these lines immediately.

## What is emitted

One line per decode round on the server log:

```
serve cycle seq=N lanes=L rows=R useful=U pad=P emitted=E draft_rows=a/b/c/d/e/f/g/h draft_ms=.. verify_ms=.. host_ms=.. ms=.. prompt=0|1 begin_ns=.. end_ns=.. admitted=A forwards=F solo=s/n/w/p/a/o
```

| Field | Meaning |
|---|---|
| `lanes` | Requests that ran target rows in the round. |
| `admitted` | Requests holding a slot when the round ran (decoding or still reading their prompt). |
| `forwards` | Logical target executions. Qwen MTP counts shared windows once and includes the lane-local target executions. The shared cohort uses the backend's verify pass count when available, otherwise one pass per verify or lane speculator step. Device dispatch counts and weight traffic require a device trace. Zero indicates that the count is unavailable. |
| `tokens_per_pass` | Emitted tokens divided by logical target executions, present on rounds with a pass count. The window ratio divides the sum of emitted tokens by the sum of passes over those same rounds. |
| `slot_digest` | FNV-1a over the ordered slot, committed frontier, and emitted IDs. It records the scheduler's slot assignment and token publication. |
| `rng_digest` | FNV-1a over sampled slots and each sampler's cumulative digest of issued target uniforms. The per-request digest in `sampling_receipt` includes absolute positions and uniform bit patterns. Cycle digests depend on slot order. |
| `solo` | Lanes that verified in a forward of their own, by reason: `single` (only decoding lane), `no_rows` (no window rows, e.g. no draft), `wide`, `padding`, `alone` (only lane of its group or chunk), `no_owner`. |
| `rows` | Physical verify rows: a lane's rows of a shared window, its own window owner, or the serial rows it consumed. |
| `useful` / `pad` | Rows that carried the pending row or a drafted candidate, and the rest. `useful + pad = rows`. |
| `emitted` | Tokens committed to the lanes by the round. |
| `draft_rows` | Draft rows by depth: entry `d` counts the lanes whose draft reached depth `d + 1`. |
| `draft_ms` | Wall time spent proposing drafts. |
| `verify_ms` | The rest of the runtime's cycle: target verification and selection. |
| `host_ms` | The rest of the round: applying results and delivering tokens. |
| `unaccounted_ms` | The shared cohort's signed residual after removing the measured host decision, commit, and row planning from `host_ms`. Device accept/repair is already inside verify wall time. |
| `majflt` / `minflt` / `nivcsw` | Major faults, minor faults, and involuntary context switches of the Linux scheduler thread during this decode interval. |
| `process_page_faults` / `thread_context_switches` | Windows deltas for total page faults across the process and total dispatch switches of the scheduler thread. These counters have no hard/soft or voluntary/involuntary split. The log uses `-1` for unavailable counters on either OS. |
| `ms` | Wall time of the round. A prompt unit of the same scheduler step is not included. |
| `prompt` | 1 when a prompt unit ran in the same scheduler step: the round is outside the steady-state window. |

At the first round the server prints one activation line per serve lever, with the resolved state rather than
the raw environment:

```
serve lever name=cohort_rows env=STRIX_COHORT_ROWS active=0 value=0
```

When the batch server returns it prints `serve ledger <json>`. The same object is served by the status route
under `cycle_ledger` while the switch is on and at least one round was recorded. It carries the cumulative
totals, the per-lane-count table of rounds without a prompt unit, and the least-squares fit
`fixed_ms + row_ms x rows + lane_ms x lanes`.

The shared cohort decoder also writes one `strix-serve-request/v1` JSON record when an
accepted request completes. `request_id` is the scheduler's request key and `finish` is its
final disposition. `generated_ids` contains the full ordered result, including a terminating
stop ID when present. Cancelled or failed requests carry the IDs accumulated before completion.
`ids_digest` is 64-bit FNV-1a over the IDs in order, encoding each ID as eight little-endian bytes.
The hash excludes the request key, lane assignment and timing.

The served benchmark kit extracts these records to `req_ids.txt` as JSON lines sorted by
request ID. For EXACT qualification, verify successful completion of the full workload and
compare the entire `generated_ids` array for each matching request. Match requests by workload
input if the server-assigned IDs differ across runs. Cycle and run digests track scheduling.

## Reading it

`tools/serve_bench.py` computes the steady-state aggregate rate from these lines (`--log`) or from two ledger
snapshots (`--status-path`), never from client timestamps:

```
python3 tools/serve_bench.py --url http://127.0.0.1:PORT --chat --prompt-file prompt.txt \
    --concurrency 1,8,16 --max-tokens 128 --arrival-offsets-ms 0,0,250,250 \
    --receipt --log server.log --out result.json
```

Repeat `--prompt-file` to mix prompt lengths. `--arrival-offsets-ms` repeats the release pattern within
each burst. The JSON keeps the actual client arrival stamps and the planned offsets. TTFT uses client
arrival to first content. Decode tokens per second for each request use the tokens published after
its first group divided by the time from its first to last group. ITL uses one interval per token
after the first. Tokens with a shared publication stamp have zero elapsed time between them. The
JSON records the publication source and p99 sample counts. Reported tails use linear interpolation.

With the same switch the HTTP process logs its first listening socket and the first committed token
published after that mark. The ready-to-first-token time includes the wait for the first request.
For a startup measurement, send the first request promptly after readiness and record the model,
profile, cache state, and prompt. The batch service gate also records process-launch to client-observed
readiness.

The model loader emits `serve startup stage=model_load begin_ns=... end_ns=... elapsed_ms=...`
on the instrumented routes. This interval follows the real load, including its admission retries when
they occur inside the loader, and excludes listening and first-token time.

On Linux, `scripts/bench/rtx/serve-route.sh --host-health` writes `host-health.json` per arm with
before and after snapshots of `MemAvailable` and memory and I/O PSI. A separate runner can wrap its
arm command with `python3 tools/serve_host_health.py run --out host-health.json --log server.log -- COMMAND ...`.
After all arms finish, run `python3 tools/serve_host_health.py check ARM1/host-health.json ARM2/host-health.json ...`.
The session check exits nonzero for failed arms, missing load or memory evidence, load times above
1.5 times the session median, or changes in `MemAvailable` or cumulative memory stall time.
The I/O stall totals are recorded for diagnosis.

The receipt is read-only: it does not change scheduling, drafting or selection, so token ids are those of a
run without it.

## Time between steps

A serve loop's "between steps" figure counts only busy gaps: gaps after which a request was still running and
that last less than 1 s (`include/strix/serve/step_gap.hpp`). A gap during which the loop had no running request
(startup, client turnaround, the next request's prompt) is reported apart as idle seconds, never divided by the step
count. Where the loop records its between-step work, the busy gap is split into drafting, prompt prefill and the host
residual. The two-node DeepSeek server prints this split on its `loop profile` and `cohort route between steps` lines.
