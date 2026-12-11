# Adaptive depth and selective lookahead

The shared core owns the layer schedule, scored verification windows and adaptive
selection. Models declare the loop, sidecar roles and SCL parameters in their
specifications. Optional extra depth, selective exit and SCL default to off.
The off settings execute the checkpoint's native schedule, including the three
trained core passes of Inkling 2 Mini. EXACT uses that reference bit for bit.

## Looped depth

| Runtime control | Resolution |
| --- | --- |
| `--loop off\|N\|auto` or `STRIX_LOOP` | `off` selects native depth. `N` requests a depth within the model's `[loop]` bound. `auto` selects the model's recorded quality depth under a declared quality preset and native depth otherwise. |
| `--profile quality` | Explicit launcher preset combining a declared base tier with a loop setting. A model must declare both `[presets.quality]` and `[loop]`. |
| `--loop-exit off\|on` or `STRIX_LOOP_EXIT` | `on` arms the model's `[loop.exit]` threshold on the resolved loop plan. The CLI value wins over the environment. |

For depth, the CLI wins over the environment, then any selected quality preset, then
the built-in off setting. The shared plan resolves the visit order and the KV and
recurrent-state slots. With selective exit armed, an early row that passes the
threshold feeds the coda through the corresponding exit bridge. Later tokens still
need a defined KV and recurrent-state policy for the skipped passes.

The separate READY loop and exit slice exposes plan inspection and host references for the
exit head and bridge. Changed depth and selective exit require an admitted engine
binding. A Qwen3.8-27B adapter implementation has been exercised at build level
with launcher forwarding pending. The Inkling selective-exit device binding and
skipped-pass state rule are pending. Inspect the resolved plan before launch.

## Selective contrastive lookahead

SCL reads the gap between the two highest final logits. Above the threshold it
keeps the plain pick. Below it, layer contrast compares final logits with logits
from a tapped intermediate residual over a plausible token set. At the lowest
margins, the bound drafter extends promising branches. The target scores each
branch in a multi-row verify window and discards the window in full. The selected
token then enters the ordinary one-row step with no speculative state committed.

Set `--scl off|on|on:key=value,...` or `STRIX_SCL`. The CLI value wins.
The READY Inkling 2 Mini HIP and CUDA CLI binding supports greedy serial decode.
Its server resolves the same option and declines activation. Normal block
speculation yields to this serial path when SCL is active. The drafter extends the
lookahead branches. The model specification supplies the initial thresholds, tap,
branch count and depth. [SCL controls](../optimizations/scl.md).

## Measurement

The latest resident Inkling CUDA pilot ran all four arms on 83 cases at build
`fb8d5dfe3f`. The reference after rewind matched a fresh model load on the identity
cases. The pilot verified the capture protocol and observed higher candidate cost
per token. It produced no quality verdict. The full held-out [Q-gate campaign](q-gate.md)
is pending.

## Prior work

The pieces are known. What is ours is the integration into the shared core: the existing drafter
supplies the branches and the existing multi-row verify pass with rollback scores them.

- Margin and entropy triggers: Entropy-Aware Branching (arXiv 2503.21961); uncertainty-guided
  lookahead for code, AdaDec (arXiv 2506.08980); Entropy-Tree (arXiv 2601.15296); critical tokens
  (arXiv 2411.19943); forking paths (arXiv 2412.14009); Confident Adaptive Language Modeling
  (arXiv 2207.07061).
- Layer contrast: DoLa (arXiv 2309.03883); Contrastive Decoding (arXiv 2210.15097); Entropy Guided
  Extrapolative Decoding (arXiv 2404.09338); Active Layer-Contrastive Decoding (arXiv 2505.23657);
  SeLaR (arXiv 2604.08299).
- Multi-row verification and branching: Lookahead Decoding (arXiv 2402.02057); Chain-of-Thought
  Reasoning Without Prompting (arXiv 2402.10200).
- Recurrent and adaptive depth: recurrent-depth latent reasoning (arXiv 2502.05171); Ouro / LoopLM
  (arXiv 2510.25741); Encode-Think-Decode (arXiv 2510.07358); AdaPonderLM (arXiv 2603.01914);
  ANIRA (arXiv 2602.08864); Adaptive Depth in Looped Transformers (arXiv 2607.20519);
  Mixture-of-Depths (arXiv 2404.02258).
