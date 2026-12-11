# Model families

Model metadata, model-file admission, and serving support are separate contracts.
`models/registry.toml` and `models/*.toml` describe selectable models for the shared
serve shell; they do not add kernels or prove that a family can execute. The shared
shell resolves an explicit registry ID/name, or a family alias when it selects one
entry, through `--model`. Metadata `--inspect` reports the description and whether
a shared serve factory is linked. `--family-inspect` calls the linked factory's
deferred inspection after family validation, before service construction/device
work. Neither inspection mode executes a model.

The GGUF `ModelFamily` admission registry in
`include/strix/model_family_registry.hpp` is distinct: it validates architecture,
metadata and reader limits for GGUF admission. TOML selection does not imply that
every listed family is registered in that older registry, and shared serve
registration does not migrate that registry or a rank executable.

## Current migration status

- **Gemma4 / Nemotron** is the first real shared serving adapter. The shared
  `strix-serve` factory and the legacy Gemma4 serve executable both use the shared
  `SessionRuntime` owner. Its family planner preserves Gemma4's grouped execution.
- **MiniMax** has a real registry factory, extracted native Runner/resources and
  a thin compatibility entry using the common shell. The leader returns
  `Lead::runtime()`; rank 1 follows without an HTTP listener. Physical slot
  bindings and the native no-listener follower service are implemented.
  Explicit default-OFF [paired eager state](../engine/minimax-paired-state.md)
  connects generic storage hooks to the native Runner/follower for the bounded
  no-configured-drafter operator profile. Ordinary service construction remains
  OFF. A separate typed plain-greedy R1 library activation implements consumed
  input, retained-candidate decode, external append, grouped mixed cycles and
  lane cancellation/resume with complete paired rollback. Page COW, fork and
  completed-turn caching remain unsupported; native compiler/device gates are
  NOT RUN. The combined source/default selector audit
  includes shared session and runtime owners; stale source receipt rows remain
  unresolved for missing attributable provenance. Host fixtures do not
  establish model fidelity or native performance, and both-rank qualification
  remains pending.
- **Qwen HIP, Hy4, ERNIE and Inkling 2 Mini** register shared service factories
  when their service targets are built. DeepSeek and GLM continue to use their
  own rank entry points. Use `strix-serve --list-models` to inspect the factories
  in the current binary.

`STRIX_LEGACY_MAINS` controls inclusion of the Gemma4 and MiniMax compatibility
executables in the default build. With the compatibility-target build split,
`OFF` leaves them available by explicit target name and omits them from the
default build and packages. The shared server, family libraries and tests are
available with the option off. Register a family factory with
`strix_serve_register_engine` so the shell can install it from the generated table.
[Shared serve shell](../engine/session-layer.md#shell-build-and-inspection) ·
[Español](../engine/session-layer.es.md)

Preserve provenance for adopted code, dependencies, model assets and official
mathematical or ISA references. Keep external review correspondence and
comparative inspection artifacts outside public documentation; describe this
project's contracts and qualification evidence without implying independent
authorship of adopted material. See the repository's publication policy.

## Shared session family kit

Read the contracts in [session-layer](../engine/session-layer.md),
[Spanish session guide](../engine/session-layer.es.md),
[execution backends](../engine/backends.md), and
[recurrent state](../engine/recurrent-state.md).

- **Engine:** family adapters expose prefill/decode and optional mixed advance
  and lane hooks, along with effective `Capabilities` and an execution receipt.
  Unsupported policies fail closed. The family retains tokenization, chat
  semantics, arithmetic, stop handling, and compute planning. Gemma4's actual
  mixed route submits grouped native plans; this contract does not scalarize it.
- **Backend:** neutral buffers, queues, events, copies, budgets, operation lookup,
  and grouped-plan execution form the seam. The CPU implementation is an
  executable reference for host correctness, not an engine capable of loading
  and running arbitrary models. Gemma4 still uses its existing target resources
  and kernels through the grouped-plan adapter. The HIP resource adapter is thin;
  CUDA/Vulkan/SYCL/Level Zero model execution is not implemented by this API.
  Shared headers contain no accelerator SDK types.
- **KvStore:** generation-checked handles own slot lifecycles and rank views.
  Snapshots are sealed to payload provenance, schema, rank order, frontier and
  purpose. Prompt-reuse snapshots restore consumed state with a fresh sampler and
  drafter; full resume snapshots preserve pending tokens and complete sampler,
  draft, selection and policy cursors on every rank. Attention truncation alone
  cannot restore recurrent state.
- **PrefixCache:** longest-prefix lookup and admission use explicit eviction,
  duplicate, size and accounting policy. Identity includes model, numerical
  profile, state format and rank topology; matching token IDs alone never prove
  that opaque state can be restored. Gemma4 retains its legacy cache settings.
- **SessionHooks / SessionRuntime:** family hooks bridge typed request admission,
  engine advancement and physical rank state. The shared runtime owns queue
  admission, leases, prefix admission, accounting/publication and finish. Family
  planners keep native grouping, arithmetic and stop semantics.
- **SessionService / ServiceFactory:** a service owns assets, engine, store,
  queue, runtime and request handling with assets outliving their users. Factories
  validate and inspect before construction. `strix-serve` installs factories by
  explicit static-link references; registry descriptions alone do not install
  one. Adding a family currently requires build/factory integration edits.

## Reuse and qualification

Before adding a shape-specific kernel, inspect the shared blocks and backend
operation registry for an existing implementation that can express the required
operation. Reuse it through its contract where semantics and layout match. A
shared-kernel change still requires the affected families' complete exactness,
ISA and performance gates. Host references and synthetic replay establish only
their stated host contracts, never accelerator parity, model fidelity or
no-slowdown.

Gemma4's independent original-source frozen host replay supports migration claims
for its listed synthetic cases. Both current serve mains execute the migrated
implementation and are not independent old/new evidence. Standalone Debug and
Release host suites each passed 15 tests; root Debug passed 17 with two official
tokenizer skips. These results do not qualify device execution, real-model
fidelity, native speed, or universal backend portability. See the replay matrix
and remaining gates in [the English contract](../engine/session-layer.md).

For Gemma4 a local host replay can be built without accelerator SDKs:

```sh
cmake -S tests/gemma4_session -B build/gemma4-session-p5
cmake --build build/gemma4-session-p5 --config Debug
ctest --test-dir build/gemma4-session-p5 -C Debug --output-on-failure
```

An actual service run uses the shared shell and the family argument separator;
provide valid local assets for the selected checkpoint:

```sh
strix-serve --model nemotron_3_5_bolt_e4b -- MODEL.gguf --rope-tables TABLE_DIR --tokenizer tokenizer.json
```

Metadata inspection is `strix-serve --model gemma4 --inspect`; it reads registry
and description metadata only. Deferred family inspection is
`strix-serve --model gemma4 --family-inspect`; it validates and invokes the linked
family inspection callback without constructing the service or starting device
work. Host-only tests and the CPU reference do not execute the command's model.

## GGUF admission registry

`include/strix/model_family_registry.hpp` defines
`ModelFamily{name, architectures, validate, describe, reader_limits}`.
`register_model_family(family)` permits an identical repeat and rejects clashing
names or architectures. `find_model_family(architecture)` and
`registered_model_families()` query it. `admit_model_file(path)` reads the
architecture, applies the family's reader limits, validates the parsed metadata,
and rejects files without a matching registered family.

Registration remains explicit, for example
`strix::deepseek41::register_family()`. A static library must be explicitly
referenced by its program so its registration code is linked. Model description
registry rows are not substitutes for this admission call.

### Weight packs and the TURBO model file

A model file is also admitted against declared weight packs
(`include/strix/weight_pack.hpp`, per family in for example
`include/strix/qwen_weight_packs.hpp`). A pack declaration is a list of rules
(tensor role, name pattern, admitted GGUF types). The first declaration whose rules
admit every tensor names the pack. The decision comes from tensor types only, never
from a file hash. A run on a TURBO-class pack prints `weight-pack: <id> <arithmetic>`.

A model whose TURBO pack is a whole model file declares it in its TOML:
`[presets.turbo.<backend>] model_file` (a file name beside the model) and
`model_pack` (the pack id that file must admit as). The launcher's turbo preset
passes them to the engine as `--turbo-profile-model` / `--turbo-profile-model-pack`.
The engine then loads that file in place of the given one. It refuses to run if
the file admits as any other pack. When the file is absent, the given model is
kept and a note is printed. An explicit weight request (`--turbo-weights`, `--turbo-weight-bits`,
`--turbo-weights-pack` or `--turbo-weights-profile-pack`) also keeps the given model.

Qwen4-35B-A3B declares `qwen4fix4-g5.gguf` for its HIP TURBO launcher preset. Tensor types
identify it as `qwen4-udplus-g5-q5ple-v1`. The Q8HC quality recipe builds an explicit
asset with BF16 hyper-connections and Q8_0 experts, dense weights, indexer and PLE.
Its integrated FAST qualification is pending. See the [Qwen4 pack guide](qwen4-35b-a3b.md)
for conversion and asset selection.

A Qwen4 pack converted with `tools/qwen4/convert.py --ple-proj-q8` stores the two
PLE projections (`blk.N.ple_key.weight`, `blk.N.ple_value.weight`) in Q8_0 and
carries the metadata label `qwen4exp.ple.projection_pack =
turbo:qwen4-ple-proj-q8-v1`, an unqualified TURBO candidate. The shared reader
(`read_ple_projection_label`, `include/strix/qwen_weight_packs.hpp`) checks the
label apart from the pack census: the census still names the pack the tensor
types admit, and the PLE table (`per_layer_token_embd`) has its own rule, so a
Q8_0 table never stands for Q8_0 projections. An unknown or non-string label, a
block with one projection, or a projection that is not Q8_0 is refused by every
entry, including the shared admission (`admit_file` / `admit_model`). Files
without the label load as before.

The label requires `--profile turbo` and the file named by explicit path (a
profile preset never substitutes it). The rule is the same on every backend:
HIP CLI and HTTP share one entry, and the CUDA loader applies it at load.
Startup prints `ple-projection-pack: <label> q8_0 pairs N (candidate)` (on HIP
after the `weight-pack:` census line). The CUDA `--print-effective-config`
reports `ple_projection_pack` with the label, the pair count and any refusal.

Qwen4-35B-A3B has an explicit HIP candidate, `qwen4-turbo-mixpack-v1`.
Convert it from the local BF16 release with the existing Qwen4 converter.

```sh
python3 tools/qwen4/convert.py "$BF16_DIR" qwen4-mixpack.gguf --pack mixpack \
  --mtp-out qwen4-mixpack-mtp.gguf --receipt qwen4-mixpack.json --plan-only
python3 tools/qwen4/convert.py "$BF16_DIR" qwen4-mixpack.gguf --pack mixpack \
  --mtp-out qwen4-mixpack-mtp.gguf --receipt qwen4-mixpack.json --jobs 6
```

The target stores Q4_K routed gate, up and down experts, Q6_K hyper-connection
and full-attention projections, and Q8_0 GDN, shared experts, embedding and head.
PLE uses a Q5_1 table and BF16 projections. The indexer projections stay BF16
and router weights, norms, convolution and recurrence gains stay F32. The MTP
sidecar follows the existing Q8_0 contract and shares the target embedding and
head. The receipt gives the payload size by type and the written file digests.
With `--reuse`, supply a local pack from the same BF16 release and quantizer
to copy tensors whose name, type and shape already match the recipe.

Select the candidate by passing its GGUF as the model path to the HIP binary.
The loader checks the declared pack against the tensor inventory and reports
the identity in its startup receipt and effective configuration. The Q6_K HC
and attention projections use generic dispatch where Q8_0-only kernels decline
them. Native parity, workload measurements and gate v2 TURBO are pending.

UD+5 (`qwen4-udplus-q5ple-v1`, gate/up Q4_K in blocks 0-23) is still admitted when
it is loaded explicitly, under its own label. It is unqualified (gate v2 TURBO fails
1 of 52 windows). See `docs/optimizations.json` for both entries.

## Adding or changing a family

1. **Contract and admission.** Define geometry, tensor manifest and validation
   against actual metadata. Register only the architectures and reader limits the
   implementation supports.
2. **Execution plan.** Record ordered operations, tensor/storage expectations,
   activation and persistent-state ownership, and numerical identity. Keep
   family-specific semantics in the family adapter.
3. **Reuse before specialization.** Check shared operation blocks first. Add a
   kernel only when the existing contracts cannot express the required layout or
   arithmetic. Do not edit another family's hot path casually.
4. **Tests and gates.** Add host references and device comparisons for the exact
   operation sequence. A shared kernel change needs exactness and ISA review for
   every affected family, plus complete workload performance qualification.
   Host-only evidence must be labeled as such.
5. **Build and serving integration.** Wire targets into the actual family build,
   install a `ServiceFactory` through an explicit static reference if migrating
   serving, and keep rank-main work separately scoped. TOML metadata alone does
   not create runtime support.

## deepseek41 as the worked example

The family is registered through its explicit `register_family()` call. Its
existing GGUF reader contract retains numeric metadata arrays when configured
through `Limits::max_retained_array_elements`; the default remains zero. This
reader behavior is opt-in and leaves default parsing unchanged.

| Piece | Existing example | Library area |
|---|---|---|
| Contract, plan and registration | `deepseek41_model`, `deepseek41_plan`, `deepseek41_family` | `strix_family_deepseek41` |
| Formats, A8 and MoE windows | `ds41_formats`, `ds41_moe`, `hip_ds41_formats` | `strix_ds41_formats`, `strix_ds41_hip` |
| Layer sites and attention | `ds41_layer`, `ds41_attention`, HIP counterparts | `strix_ds41_layer`, `strix_ds41_attention` |
| Prefill and runners | `ds41_prefill`, host/device forwards | `strix_ds41_runtime`, `strix_ds41_device_forward` |

The MiniMax source audit includes the family source tree and the shared session
contracts, queue/storage/backend/prefix owners, runtime implementation, root
registration, and session CMake module. Its scope excludes shared HTTP,
tokenizer/registry, and transport implementations governed by separate gates;
Gemma4 family code and nested tests also remain separately gated. New files in
the MiniMax/shared-owner scope fail closed until reviewed. Seven older
device/default/shared-core receipt fingerprints have a tracked historical
version, but changed afterward and are not yet reconciled with selector gates.
They remain unresolved. This audit is source review only and grants no
numerical, model-fidelity, device, or performance qualification. Gemma4 host completed-turn integration is implemented; native qualification
remains separate.

Completed-turn reuse is a separate default-OFF shared library policy. Producers
need `turn_commit`, quiescent pending-anchor sealing and complete prompt-reuse
state that initializes new-request sampling. Ordinary `prefix_cache` support
is independent. Supply stable asset/arithmetic/schema/template/topology identity,
complete retained bytes and final-phase admission through the shared hooks; see
[conversation cache](../engine/conversation-cache.md). Shared host fakes do not
qualify a family producer or native/distributed adoption.

Final-phase admission (`turn_checkpoint`) precedes commit; optional
`turn_snapshot` prepares a sealed candidate after commit/frontier validation and
before prompt capture. Absence preserves commit-prepared producers. Zero byte
bounds refuse before work. Shared standalone tests pass 11/11 in Debug/Release,
legacy ON/OFF. The real Gemma continuation/turn-commit/turn-cache tests are centrally
registered against its production engine. Gemma4 host completed-turn producer integration is implemented. Its separate
family validation is not certified by the MiniMax paired-state tests. Native state, physical COW/fork,
distributed sessions and numerical/performance gates remain unqualified.


Serving consolidation ends with ONE request/slot owner, ONE `ApiService` with
messages/responses/tokenize for every family, and ONE pooled cache/checkpoint/
durable writer. Adoption order: Gemma4, MiniMax, Qwen, DS41, GLM. Extra current
implementations remain work; two launchers do not establish completion. The
[deletion inventory and compatibility gates](../engine/session-layer.md#consolidation-end-state-and-migration-order)
name the policy/IO removed in each slice. Generic resource/state/page implementations
remain held until a production adopter; frozen fanout contracts remain intact.
MiniMax resident prefill now uses the shared cache/slot owner, separate from its
default-OFF generic state/input profiles. RAM retention now delegates to the existing `PrefixStateCache`/pool/ledger for
Gemma4 snapshots/turns and MiniMax resident/named paths, with one injected owner
per service. The common host checkpoint IO now has actual Qwen named-session,
MiniMax named-session and pooled-prefix publication adapters, preserving legacy
formats and family manifest/rank policy. Gemma4 retains typed RAM snapshots.
The [checkpoint storage contract](../engine/checkpoint-storage.md) records the
remaining platform and adopter gates. Shared test registration alone does not
complete the single frontend/loop/cache/checkpoint/writer migration. Other family
policies and native qualification remain outstanding in the stated order. No
device owner is serialized by the RAM owner and no new fork/COW or portability
is advertised.
