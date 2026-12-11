#pragma once

#include "strix/recur/slot_commit.hpp"
#include "strix/execution_binding.hpp"
#include "strix/gdn_recurrent_layout.hpp"
#include "strix/gdn_recurrent_storage.hpp"
#include "strix/hip_runtime_launchers.hpp"
#include "strix/launch_dispatch.hpp"
#include "strix/model_contract.hpp"
#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/recurrent_state_type.hpp"

#include <cstdint>
#include <string>
#include <span>

namespace strix {

class HipGdnIslands;

// Compiled GDN head geometry of the prepared-window, prefill-row and known-window kernels: their lane mapping (4 keys per
// lane x 32 lanes), the 128-row state tile staging and the register conv window are instantiated from it. A contract
// whose gdn key/value head dim or conv taps differ declines those routes through admits(); the dense value width (out
// projection K, CORE16 scratch row) is value_heads x value_head_dim.
template <std::uint32_t KeyHeadDim, std::uint32_t ValueHeadDim, std::uint32_t ConvKernel>
struct HipGdnHeadDims {
    static constexpr std::uint32_t key_head_dim = KeyHeadDim, value_head_dim = ValueHeadDim, conv_kernel = ConvKernel;
    [[nodiscard]] static constexpr bool admits(std::uint64_t key, std::uint64_t value, std::uint64_t taps) {
        return key == key_head_dim && value == value_head_dim && taps == conv_kernel;
    }
    [[nodiscard]] static constexpr std::uint64_t value_width(std::uint64_t value_heads) { return value_heads * value_head_dim; }
};
// Instantiated from the descriptor (models/qwen3.8-flash-next.toml -> strix/model_data). Every descriptor that reaches
// these routes today uses the same instance (tests/gdn_dims_trait_tests.cpp pins Qwen3.8 Flash Next, Qwen4-35B-A3B and
// Qwen3.8-27B against it), so one compiled instance serves them all.
using HipGdnRowSpanDims = HipGdnHeadDims<static_cast<std::uint32_t>(model_data::qwen3_8_flash_next::gdn::key_head_dim),
    static_cast<std::uint32_t>(model_data::qwen3_8_flash_next::gdn::value_head_dim),
    static_cast<std::uint32_t>(model_data::qwen3_8_flash_next::gdn::conv_kernel)>;

struct HipGdnLauncherConfig {
    ModelContract model =
        ModelContract::qwen38_flash_next();
    HipActivationStorage activation =
        HipActivationStorage::bf16;
    bool enable_device_graph_inputs = false;
    bool virtual_q8_input_projections = false;
    bool prefetch_q8_input_projections = false;
    // Explicit eager geometry overlay; requires the two input options above.
    bool wave8_q8_input_projections = false;
    bool virtual_q8_output_projection = false;
    // Explicit eager FP32 output organization; requires virtual Q8 output.
    bool wave8_q8_output_projection = false;
    // Eager experimental LDS organization; persistent state layout is unchanged.
    HipGdnRecurrentLayout recurrent_layout = HipGdnRecurrentLayout::baseline;
    // Chosen with the session allocation/import; never converted per token.
    GdnRecurrentStorage recurrent_storage = GdnRecurrentStorage::key_value;
    // model.recurrent_state owns allocation, dispatch and identity together.
    // Dense A8 numerical profile (dense-a8-q80-v1): every Q8_0 projection of the
    // step (R1, windows and prompt rows) runs Q8_0 x per-32 int8 activations
    // through q8_rows::launch_dense_a8. Different numerics from the exact path.
    bool dense_a8_projections = false;
    // fast-prefill-f16wmma-v1: prompt launches of 32..256 rows run q8_rows::launch_dense_f16 (prefill only).
    bool dense_f16_prefill = false;
    // The capability prompt route's FP16 family of this launcher (kFastPrefillCap* bit; dense_f16_prefill is then set
    // without dense A8): every prompt launch of 32..256 rows runs launch_dense_f16, whatever the dense A8 row width and
    // the STRIX_QPF2K_DENSE tiled forms (same bits), so the family is FP16 at every 32-row group of any row count.
    bool capability_prompt_f16 = false;
    bool prefill_q8_bf16 = false;
    // tail-mask32-v1 (TURBO, explicit STRIX_PREFILL_TAIL_MASK32=1, with dense_f16_prefill): a prompt tail of 8..24 rows
    // runs one masked 32-row FP16 WMMA launch instead of exact rows (strix/prompt_tail_plan.hpp).
    bool prefill_tail_mask32 = false;
    // fast-prefill component dense8: prompt launches of 64..256 rows run q8_rows::launch_dense_g64 (prefill only).
    bool dense_g64_prefill = false;
    // Select either projection independently for a mixed allocation.
    bool prefill_g64_in = false, prefill_g64_out = false;
    bool dense_trellis_projections = false;
};

// Closed eager R2 window helper. Each context remains an R1 row view. Both
// rows are deeply validated before any enqueue; recurrence updates row0 then
// row1 on the same state. No allocation, synchronization or session publication.
// Caller retains contexts, config, resources and owners through stream quiescence.
void gdn_known_window_r2_preflight(std::span<const ExecutionDispatchContext, 2> rows,
    const HipGdnLauncherConfig& config);
void gdn_known_window_r2_launch(std::span<const ExecutionDispatchContext, 2> rows,
    const HipGdnLauncherConfig& config);
// Closed mixed variant: paired Q8 qkv/z/out and incumbent F32 beta/alpha
// projections for each row. The same deep admission and lifetime rules apply.
void gdn_known_window_r2_f32_gates_preflight(std::span<const ExecutionDispatchContext, 2> rows,
    const HipGdnLauncherConfig& config);
void gdn_known_window_r2_f32_gates_launch(std::span<const ExecutionDispatchContext, 2> rows,
    const HipGdnLauncherConfig& config);

// Closed R4/R8 mixed-format windows. Three large Q8 projections share weights
// across every row; the small F32 gates and causal state transitions retain
// ascending R1 order. No padding rows, capture, storage conversion or commit.
// Known-prompt prefill: T rows (multiple of 8, >= 16) of one GDN layer at consecutive positions, committed in
// order (no deferral). Same per-row arithmetic as the window kernels; conv history and state written once.
// q8_gates: all five projections Q8_0 (beta/alpha projected in the Q8 input rows site, as the all-Q8 R2 pair
// entry does) instead of Q8 qkv/z/out with F32 beta/alpha.
void gdn_known_prefill_rows_preflight(std::span<const ExecutionDispatchContext> rows, const HipGdnLauncherConfig& config,
    bool q8_gates = false);
void gdn_known_prefill_rows_launch(std::span<const ExecutionDispatchContext> rows, const HipGdnLauncherConfig& config,
    bool q8_gates = false);
void gdn_known_window_rows_preflight(std::span<const ExecutionDispatchContext> rows,
    const HipGdnLauncherConfig& config, bool q8_gates = false);
void gdn_known_window_rows_launch(std::span<const ExecutionDispatchContext> rows,
    const HipGdnLauncherConfig& config, bool q8_gates = false);

// Deferred-commit GDN window: one GDN layer, T = 1..8 consecutive rows.
// A window never commits its own rows. It first applies the `pending_rows`
// accepted rows that the previous window saved in slot `pending_slot` to the
// recurrent matrix and conv history (each read once, written once if any are
// pending), then runs its T rows from that state in registers, producing each
// row's output exactly as the serial R1 path would, and saves every row's
// commit inputs (pre-conv BF16 qkv, normalized k, v, beta, gate) in the other
// slot. The control word is device memory, so enqueues are graph-capturable.
// After acceptance the caller stores {n_keep, pending_slot ^ 1}; the standalone
// commit applies the pending rows and the caller then stores pending_rows = 0
// before any serial GDN token. Every GDN layer of a round shares one control.
inline constexpr std::uint32_t gdn_row_span_max_rows = 8;
// Sessions of one GDN cohort call (kCohortOperatorMaxSessions). The fused part 2 table holds gdn_row_span_max_rows segments
// (kernel argument budget), so a wider cohort launches it once per eight sessions; each block owns one session's state.
inline constexpr std::uint32_t gdn_row_span_cohort_max_segments = 64;
// Rows of one GDN cohort call (the sessions of several 8-row chunks). Parts 1 and 4 run as launches of at most 32
// rows (16 / 32-row tiles of the same kernels); a padded tail never ends past this capacity.
inline constexpr std::uint32_t gdn_row_span_cohort_max_rows = 128;
struct GdnRowSpanLayer {
    // Q8_0 qkv/z/out; beta/alpha both F32 or both Q8_0; conv/dt/a/norm F32/F16/BF16 (ggml types).
    const void *qkv = nullptr, *z = nullptr, *beta = nullptr, *alpha = nullptr, *out = nullptr;
    const void *conv = nullptr, *dt = nullptr, *a = nullptr, *norm = nullptr;
    std::uint32_t gate_type = 0, conv_type = 0, dt_type = 0, a_type = 0, norm_type = 0;
    // qkv/z/out ggml types: Q8_0, or GSQ dense types under dense A8 (STRIX_GSQ_Q20_A8=1); gates may then be BF16.
    std::uint32_t qkv_type = 8, z_type = 8, out_type = 8;
    float* matrix = nullptr;             // config.recurrent_storage order
    std::uint16_t* conv_state = nullptr; // [conv channels][kernel] BF16 history
    void* retained = nullptr;            // gdn_row_span_retained_bytes(): [2 slots][8 rows]
    // Alternate views for narrow exact decode. All other consumers bind qkv/z/out above.
    std::uintptr_t qkv_planes4 = 0, z_planes4 = 0, out_planes4 = 0;
};
// `workspace` uses the R1 temporary layout: qkv | z | beta | gate | core (FP32).
struct GdnRowSpanRow { const std::uint16_t* input = nullptr; std::uint16_t* output = nullptr; float* workspace = nullptr; };
[[nodiscard]] std::uint64_t gdn_row_span_retained_row_bytes(const ModelContract& model);
[[nodiscard]] std::uint64_t gdn_row_span_retained_bytes(const ModelContract& model);
// Requires wave8 Q8 input and output projections, BF16 activations, kernel 4.
// Any recurrent LDS layout (all share one reduction tree) and either storage.
void gdn_row_span_enqueue(const GdnRowSpanLayer& layer, std::span<const GdnRowSpanRow> rows,
    const GdnRowSpanControl* control, const HipGdnLauncherConfig& config, void* stream);
// Applies the pending rows to matrix + conv history; a no-op when none are pending.
void gdn_row_span_commit_enqueue(const GdnRowSpanLayer& layer, const GdnRowSpanControl* control,
    const HipGdnLauncherConfig& config, void* stream);
// Mode-table form: each context is one R1 GDN row of the same layer at
// consecutive positions (R1 admission per row). Layer L uses the retained
// block at GDN ordinal L - (L + 1) / full_attention_interval.
struct HipGdnRowSpanConfig {
    HipGdnLauncherConfig gdn;
    void* retained = nullptr; // gdn_layers x gdn_row_span_retained_bytes(model)
    std::uint64_t retained_bytes = 0;
    const GdnRowSpanControl* control = nullptr;
};
void gdn_row_span_rows_preflight(std::span<const ExecutionDispatchContext> rows, const HipGdnRowSpanConfig& config);
void gdn_row_span_rows_launch(std::span<const ExecutionDispatchContext> rows, const HipGdnRowSpanConfig& config);
// Commit for the layer of `row` (any R1 GDN context of that layer) on the current stream.
void gdn_row_span_commit_launch(const ExecutionDispatchContext& row, const HipGdnRowSpanConfig& config);
// Multi-layer, multi-span persistent commit (src/ops/recur/gated_delta_commit_span.hpp): the pending rows of several
// (layer, session) spans in launches of up to 48 spans (every session of as many whole layers as fit) instead of one
// launch per span; each head's update is the per-layer commit's. `spans` is layer-major (every session of the first layer,
// then the next layer); `sessions` is the session count. A no-op for spans with no pending rows.
struct GdnRowSpanCommitSpan {
    GdnRowSpanLayer layer;
    const GdnRowSpanControl* control = nullptr;
};
void gdn_row_span_commit_spans_enqueue(std::span<const GdnRowSpanCommitSpan> spans, std::uint32_t sessions,
    const HipGdnLauncherConfig& config, void* stream);
// STRIX_GDN_COMMIT_SPANS=1 (default off). The window-accumulate state cadence uses the multi-span commit regardless.
[[nodiscard]] bool gdn_row_span_commit_spans_enabled();
// Commit of every layer in `rows` (one R1 GDN context per layer, one session) on the current stream: the multi-span
// commit when enabled, else gdn_row_span_commit_launch per layer.
void gdn_row_span_commit_layers_launch(std::span<const ExecutionDispatchContext> rows, const HipGdnRowSpanConfig& config);
// The same for several sessions (each lists the same layers in the same order): one multi-span launch covers
// whole layers of every session.
struct HipGdnRowSpanCommitSession {
    std::span<const ExecutionDispatchContext> rows;
    const HipGdnRowSpanConfig* config = nullptr;
};
void gdn_row_span_commit_cohort_launch(std::span<const HipGdnRowSpanCommitSession> sessions);
// Output-norm prologue (STRIX_QPF2K_GDN_OUT_PROLOGUE): releases the side stream and events this launcher created for
// `stream` on the current device. The owner of an execution stream calls it before destroying that stream; a no-op
// when the route never ran on it.
void gdn_out_prologue_release(void* stream);
// Cohort of several sessions' windows of one layer (at most eight rows in total): each segment
// is one session's layer state, consecutive rows and control, admitted as by gdn_row_span_enqueue.
// The input projections, gates, gated norm and output projection run once for all rows (each
// row's arithmetic exactly as in its own window); prepare and recurrence run per segment.
struct GdnRowSpanCohortSegment {
    GdnRowSpanLayer layer;
    std::span<const GdnRowSpanRow> rows;
    const GdnRowSpanControl* control = nullptr;
    // Optional host snapshot of the same control word, owned by this round until enqueue returns. When set the
    // segmented prepare and recurrence take it by value and never read the mapped word (the commit still uses `control`).
    const GdnRowSpanControl* replay = nullptr;
};
void gdn_row_span_cohort_enqueue(std::span<const GdnRowSpanCohortSegment> segments, const HipGdnLauncherConfig& config,
    void* stream);
// Cohort form: the rows of several sessions (at most eight in total), each segment one session's
// consecutive rows with that session's own window configuration (retained rows and control). Every
// segment passes the complete single-session binding. The input projections, gates, gated norm and
// output projection run once for all rows (each row's arithmetic exactly as in its own window);
// prepare and recurrence run per segment from that session's state. Same layer and weights.
struct HipGdnRowSpanCohortSegment {
    std::span<const ExecutionDispatchContext> rows;
    const HipGdnRowSpanConfig* config = nullptr;
    const GdnRowSpanControl* replay = nullptr;
};
void gdn_row_span_cohort_rows_preflight(std::span<const HipGdnRowSpanCohortSegment> segments);
void gdn_row_span_cohort_rows_launch(std::span<const HipGdnRowSpanCohortSegment> segments);

#ifdef STRIX_BUILD_KNOWN_WINDOW_DIAGNOSTIC
// Test-only incumbent R1 sequence (same kernels and dispatch as the serial
// launcher, without graph validation) on the window's pointer views.
void gdn_row_span_serial_row_probe(const GdnRowSpanLayer& layer, const GdnRowSpanRow& row,
    const HipGdnLauncherConfig& config, void* stream);
enum class GdnKnownWindowProjectionDirection { bf16_to_fp32, fp32_to_bf16 };
enum class GdnKnownWindowProjectionMode { incumbent_row_loop, rows2 };
enum class GdnKnownWindowFormat : std::uint32_t { q8_all5 = 2, q8_rows2_f32_gates = 3 };
// Test-only full input-stage payloads. Both modes perform complete typed row
// admission; neither updates the causal state, core workspace or final output.
void gdn_known_window_r2_input_stage_probe(std::span<const ExecutionDispatchContext, 2> rows,
    const HipGdnLauncherConfig& config, GdnKnownWindowFormat format,
    GdnKnownWindowProjectionMode mode);
struct GdnKnownWindowProjectionView { std::uintptr_t address = 0; std::uint64_t bytes = 0; };
enum class GdnRetainedWindowMode { serial_rows, retained_rows };
struct GdnRecurrentWindowRowView {
    GdnKnownWindowProjectionView qkv, beta, gate, core;
};
// Standalone recurrence experiment on preprocessed FP32 rows, not a decoder
// modality. Canonical key/value geometry 16/48/128, R2/R4, key-value matrix.
// Caller retains exclusive state/output owners and immutable input rows until
// completion of the explicit eager stream. No allocation, reset or commit.
void gdn_recurrent_window_probe(std::span<const GdnRecurrentWindowRowView> rows,
    GdnKnownWindowProjectionView state, std::uint32_t key_heads,
    std::uint32_t value_heads, std::uint32_t head_dim, GdnRetainedWindowMode, void* stream);
// Test-only projection payloads on independent row addresses (contiguous
// or strided). Same incumbent epilogues; no state mutation, allocation or sync.
void gdn_known_window_r2_projection_probe(GdnKnownWindowProjectionDirection,
    GdnKnownWindowProjectionMode, std::span<const GdnKnownWindowProjectionView, 2> input,
    GdnKnownWindowProjectionView weights, std::span<const GdnKnownWindowProjectionView, 2> output,
    std::uint32_t width, std::uint32_t outputs, void* stream);
// T = 1..8, 16, 32 or 64 rows: the q8_rows engine (exact or A8) or the R1 kernel per row.
enum class GdnKnownWindowRowsProbeMode { rows, rows_a8, row_loop, decode_native, decode_planes4 };
void gdn_known_window_rows_projection_probe(GdnKnownWindowProjectionDirection,
    std::span<const GdnKnownWindowProjectionView> input, GdnKnownWindowProjectionView weights,
    std::span<const GdnKnownWindowProjectionView> output,
    std::uint32_t width, std::uint32_t outputs, void* stream,
    GdnKnownWindowRowsProbeMode mode = GdnKnownWindowRowsProbeMode::rows);
namespace testing {
// The q8_rows lane form caches its repacked weight images by weight address. A fixture that frees GDN weights
// and allocates new ones (the allocator may return the same addresses) calls this after uploading them.
void invalidate_gdn_projection_weights();
}  // namespace testing
// T = 1..8 rows of the dense A8 sites with GSQ-RCO typed segments (ggml types, 8 = Q8_0) through the engine's own
// site types and q8_rows::launch: bf16_to_fp32 = the input site (1..4 segments, output[m * rows + r]),
// fp32_to_bf16 = the output site (one segment, output[r]).
void gdn_gsq_rows_projection_probe(GdnKnownWindowProjectionDirection, std::span<const std::uint32_t> types,
    std::span<const GdnKnownWindowProjectionView> weights, std::span<const std::uint32_t> counts,
    std::span<const GdnKnownWindowProjectionView> input, std::span<const GdnKnownWindowProjectionView> output,
    std::uint32_t width, void* stream);
#endif

void register_hip_gdn_kernel_variant(
    const ModelContract& model,
    const ExecutionBindingRequest& request,
    const HipGdnLauncherConfig& config,
    kernels::KernelRegistry& registry,
    kernels::QualificationStatus qualification =
        kernels::QualificationStatus::experimental);

[[nodiscard]] ExecutionLauncher
make_hip_gdn_launcher(
    std::string kernel_id,
    HipGdnLauncherConfig* config,
    bool reserve_device_scratch = true);

class HipGdnLauncherBundle {
public:
    explicit HipGdnLauncherBundle(
        HipGdnLauncherConfig config)
        : config_(config) {}

    HipGdnLauncherBundle(
        const HipGdnLauncherBundle&) = delete;
    HipGdnLauncherBundle& operator=(
        const HipGdnLauncherBundle&) = delete;
    HipGdnLauncherBundle(
        HipGdnLauncherBundle&&) = delete;
    HipGdnLauncherBundle& operator=(
        HipGdnLauncherBundle&&) = delete;

    // Caller retains islands until all borrowing plans/dispatchers and their work are quiescent.
    void register_for_compiled_execution(
        const CompiledSerialExecution& compiled,
        ExecutionLauncherRegistry& registry, HipGdnIslands* islands = nullptr,
        bool reserve_device_scratch = true);

private:
    HipGdnLauncherConfig config_;
};

}  // namespace strix
