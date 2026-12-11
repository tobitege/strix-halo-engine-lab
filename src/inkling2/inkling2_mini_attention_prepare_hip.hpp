#pragma once

#include "attn_core/prepared_gqa_glue_hip.hpp"
#include "inkling2_mini_attention_hip.hpp"
#include "inkling2_mini_attention_prepare_device.hpp"
#include "inkling2_mini_dense_hip.hpp"
#include "strix/env_flags.hpp"
#include "strix/profile/all_on_engaged.hpp"
#include "serve/resident_dense_rows.hpp"

#include <iostream>
#include "core/iu4a4_projections.hpp"

#include <algorithm>
#include <array>
#include <type_traits>
#include <variant>

namespace strix::inkling2 {

using MiniHipProjectionInputs = MiniProjectionInputs;
using MiniHipProjectionWeights = MiniProjectionWeights;
using MiniHipProjectionWorkspace = MiniProjectionWorkspace;
using MiniHipPreparedAttention = MiniPreparedAttention;

namespace detail {

struct MiniPreparedHipBackend : attn_core::PreparedGqaRowsDevice<MiniPreparedGqaShape, hipStream_t> {
    using Status = hipError_t;
    static constexpr auto success = hipSuccess;
    static constexpr auto invalid = hipErrorInvalidValue;

    // The stage's plain BF16 rounds fold into their producers (attn_core::detail::PreparedGqaFoldsRounds) when `fold`
    // is set (the resolved prepared-round-fold setting; off keeps every separate round): the convolutions round their
    // reads and stores with scalar_float::bf16_round, and the output projection rounds each completed sum in its store
    // at prefill heights with core::RoundStore::separate, the function of the separate Bf16Round pass, in every store of
    // enqueue_bf16_rows (shared WMMA tile, image tiles, FMA rows): its bits for every sum, NaN payloads included. Decode
    // heights (tight rows, whose epilogue has only the incumbent store) keep the separate round.
    static constexpr bool kFoldRounds = true;
    bool fold = false;
    bool wide_decode = false;
    serve::ResidentDensePolicy dense_policy{};
    bool packed_window = false;
    bool fold_rounds() const { return fold; }
    bool store_round(unsigned rows) const { return !wide_decode && rows > core::gemv_rows::max_rows; }
    bool exact_wide(unsigned rows) const { return wide_decode && rows > core::gemv_rows::max_rows; }

    // Decode heights: one launch for up to dense_linear::kTightGroupMax projections of one input (q, relative, sink,
    // gate, and k / v where they share it). Each block runs its projection's own tight-row body, so the stored values
    // are the bits of the narrower groups; fewer launches per visit. STRIX_INKLING_HIP_TIGHT_GROUP=0 keeps the
    // fma_rows::kGroupMax groups.
    bool use_wide_tight_group(unsigned rows) const {
        static const bool enabled = strix::envcfg::flag("STRIX_INKLING_HIP_TIGHT_GROUP", true);
        return enabled && (rows <= core::gemv_rows::max_rows || exact_wide(rows));
    }

    // The decode glue of a one-row visit as one grouped launch (attn_core::PreparedGqaGroupedGlue; same bits as the
    // separate stages), with the round fold on. STRIX_INKLING_HIP_PREPARE_GLUE=0 keeps the separate stages.
    static bool glue_enabled() {
        static const bool enabled = strix::envcfg::flag("STRIX_INKLING_HIP_PREPARE_GLUE", true);
        return enabled;
    }
    bool decode_glue_admitted() const { return glue_enabled(); }

    // One decode row of the output projection with a store tail (attn_core::enqueue_prepared_gqa_output_tail): the
    // single tight-rows launch linear() makes for it, the separate round and the tail as one launch
    // (core::fma_rows::try_enqueue_bf16_row_tail). Any other call keeps linear() + round().
    bool linear_tail_admits(const float* input, unsigned width, unsigned rows,
                            std::span<const MiniAttentionLinear> views) const {
        return !dense_policy.hip_fixed_wmma() && rows == 1U && views.size() == 1U && !views.front().round_bf16 &&
               core::fma_rows::bf16_rows_input_aligned(input) &&
               core::fma_rows::bf16_rows_path(width, rows, views, kVocabulary) ==
                   core::fma_rows::Bf16RowsPath::tight_rows;
    }
    template <class Tail>
    Status linear_tail(const float* input, unsigned width, unsigned rows, std::span<const MiniAttentionLinear> views,
                       const Tail& tail) const {
        if (!linear_tail_admits(input, width, rows, views)) return invalid;
        const auto launched = core::fma_rows::try_enqueue_bf16_row_tail(input, width, views.front(), kVocabulary,
                                                                        tail, stream);
        return launched ? *launched : invalid;
    }
    static float value_rms_epsilon() { return kMiniHipRmsEpsilon; }
    Status decode_glue(const attn_core::PreparedGqaGlueArgs& glue, attn_core::PreparedPagedKvDestination paged = {}) const {
        return attn_core::enqueue_prepared_gqa_glue<MiniPreparedGqaShape>(glue, stream, paged);
    }

    // The multi-row prologue (STRIX_SERVE_PREPARED_GQA_PROLOGUE): the eight elementwise stages after the projections
    // of a verify pass or a lane step as one launch, with the bits of the folding stage sequence. A one-row host
    // visit keeps decode_glue, which also owns the cache append; here the append stays with the attention stage.
    std::optional<Status> try_prologue(const attn_core::PreparedGqaGlueArgs& glue, unsigned rows,
        std::span<const attn_core::PreparedGqaGroup> groups, const attn_core::PreparedGqaStepLanes* lanes,
        attn_core::PreparedKvWrite* write) const {
        if (!fold || !glue_enabled() || (!lanes && rows == 1U) || !attn_core::prepared_gqa_prologue_enabled())
            return std::nullopt;
        auto args = glue;
        args.value_rms_epsilon = value_rms_epsilon();  // the epsilon of rms_values
        args.kv = {};
        // Device lanes with a bound BF16 lane cache (the visit owner admitted it: bind_prepared_gqa_hip_cache_lanes)
        // also take the K/V append here; the step-lane attention then skips its store (write->written).
        const auto* cache = lanes && write && write->prologue_lanes.slots != 0U ? &write->prologue_lanes : nullptr;
        const auto status = attn_core::enqueue_prepared_gqa_prologue<MiniPreparedGqaShape>(args, rows, groups, lanes,
                                                                                          stream, cache);
        if (status == hipSuccess && write) {
            write->prologue_prepared = true;  // tapes written
            write->written = cache != nullptr;
        }
        return status;
    }

    bool linear_admitted(const float* input, unsigned width, unsigned rows,
                         std::span<const MiniAttentionLinear> views) const {
        return dense_rows(rows).admits(input, width, rows, views);
    }

    Status linear(const float* input, unsigned width, unsigned rows, std::span<const MiniAttentionLinear> views) const {
        return dense_rows(rows).enqueue(input, width, rows, views, stream);
    }

    [[nodiscard]] serve::ResidentHipDenseRows dense_rows(unsigned rows) const {
        return {dense_policy, kVocabulary, exact_wide(rows), use_wide_tight_group(rows), packed_window};
    }

    // Default on: EXACT plain decode ids equal in 3/3 ABAB pairs and +0.7 % (32.27 -> 32.50 tok/s, 1,093 -> 1,037
    // dispatches per token; gfx1151 one node). STRIX_INK_HIP_GROUP_QKV=0 keeps the separate launches.
    static bool grouped_linear_enabled() {
        static const bool enabled = strix::envcfg::flag(
            "STRIX_INK_HIP_GROUP_QKV", true, strix::EnvFlagMatch::exact);
        return enabled;
    }
    std::optional<Status> try_grouped_linear(
        unsigned width, std::span<const core::InputRowProjection<MiniAttentionLinear>> members) const {
        if (dense_policy.hip_fixed_wmma() || !grouped_linear_enabled() ||
            !core::fma_rows::image_routes_device_qualified(stream)) return std::nullopt;
        return core::fma_rows::try_enqueue_bf16_wide_row(width, members, kVocabulary, stream);
    }

    Status rms_values(float* value, unsigned rows) const {
        // Ordered operands: the bits of the grouped glue's value norm, NaN payloads included (prepared_gqa.hpp).
        return enqueue_mini_hip_rms<ops::norm::Bf16OrderedOperandsTraits>(
            {value, nullptr, value, rows * kKvHeads, kHeadWidth, kHeadWidth, kHeadWidth}, stream);
    }
};

// The resident backend's prefill projections: each call goes through the shared routed entry, which stores the call's
// BF16 operand image once in operand_image (rows x widest input u16) when its whole-tile projections pay for it
// (same bits as linear() above; other calls make the launches linear() makes).
struct MiniPreparedHipImageBackend : MiniPreparedHipBackend {
    std::span<std::uint16_t> operand_image;

    Status linear(const float* input, unsigned width, unsigned rows, std::span<const MiniAttentionLinear> views) const {
        if (dense_rows(rows).binds_fixed_identity(rows) || use_wide_tight_group(rows) || exact_wide(rows))
            return MiniPreparedHipBackend::linear(input, width, rows, views);
        static const bool compact = strix::envcfg::flag(
            "STRIX_INKLING2_HIP_ATTN_PREP_COMPACT", false, strix::EnvFlagMatch::exact);
        if (compact && rows > core::gemv_rows::max_rows) {
            // One record with --all-on: a call with a narrow projection that the compact schedule leaves on the shared
            // tile (an ordered alias between its projections; the shared split rule) says so once.
            if (core::fma_rows::bf16_compact_narrow_present(width, rows, views) &&
                !core::fma_rows::bf16_compact_call_split(input, width, rows, views)) {
                static const bool recorded = strix::profile::all_on::engaged(
                    "STRIX_INKLING2_HIP_ATTN_PREP_COMPACT", false,
                    "a narrow projection shares bytes with another projection of its call", std::cerr);
                (void)recorded;
            }
            return core::fma_rows::enqueue_bf16_rows_routed<core::fma_rows::Bf16RowsSchedule::compact_narrow>(
                input, width, rows, views, kVocabulary, operand_image, stream);
        }
        return core::fma_rows::enqueue_bf16_rows_routed(input, width, rows, views, kVocabulary, operand_image, stream);
    }

    // The output gate stores the gated rows as that image when the output projection reads its whole call from it
    // (attn_core::PreparedGqaGateImage; same bits as gate() + linear()). The plan is admitted before anything is
    // enqueued: the image shares no byte with the gate's inputs, the weights or the outputs.
    core::fma_rows::Bf16ImageCallPlan output_image_plan(unsigned width, unsigned rows,
                                                        std::span<const MiniAttentionLinear> views, const float* input,
                                                        const float* logits) const {
        // Under the fixed identity the output projection of a prompt chunk stays on gate + linear (fixed bits at every
        // height); the image route stores the incumbent bits.
        if (exact_wide(rows) || !dense_policy.hip_prompt_image_routes()) return core::fma_rows::Bf16ImageCallPlan::refused();
        const float* sources[2] = {input, logits};
        return core::fma_rows::plan_bf16_rows_from_image(width, rows, views, kVocabulary, operand_image, sources);
    }
    Status gate_image(const float* input, const float* logits, std::size_t elements) const {
        if (elements > operand_image.size()) return hipErrorInvalidValue;
        namespace prep = core::row_transforms;
        return prep::elements(elements, prep::Bf16SigmoidProductImage{input, logits, operand_image.data()}, stream);
    }
    Status linear_image(const core::fma_rows::Bf16ImageCallPlan& plan, unsigned width, unsigned rows,
                        std::span<const MiniAttentionLinear> views) const {
        return core::fma_rows::enqueue_bf16_rows_from_image(plan, operand_image, width, rows, views, kVocabulary,
                                                            stream);
    }
};

// The same backend for a visit whose flash projects the relative bias (MiniHipAttentionProjectedPolicy).
struct MiniPreparedHipProjectedBackend : MiniPreparedHipBackend {
    bool relative_bias_in_attention(unsigned) const { return true; }
};

// The resident image backend for a visit whose flash projects the relative bias.
struct MiniPreparedHipImageProjectedBackend : MiniPreparedHipImageBackend {
    bool relative_bias_in_attention(unsigned) const { return true; }
};

// The A4W4 dense lever's load-time state (kMiniDenseA4w4): the rotated call images of the resident backend, keyed by
// the BF16 weights of their segments, and the quantised-row workspace. Calls of at least min_rows rows use it.
struct MiniHipDenseA4w4 {
    std::span<const core::iu4a4_projections::SegmentKey> keys;
    std::span<const core::iu4a4_projections::Layout> layouts;
    std::span<const core::iu4a4_projections::Seal> seals;
    std::span<const core::iu4a4_projections::Image> images;
    core::iu4a4_projections::Workspace workspace{};
    unsigned min_rows = 2U;
};

// Base (an image backend above) with the A4W4 dense lever: a call whose projections hold every segment of one image
// runs those on the image (one quantise pass + one GEMM, core/iu4a4_projections.hpp) and its other projections on
// Base; the output projection quantises gate(attended, gate_logits) in the same pass (gated_linear). a4w4 null, a
// shorter call or no matching image: Base's routes, unchanged.
template <class Base>
struct MiniPreparedHipA4w4 : Base {
    const MiniHipDenseA4w4* a4w4 = nullptr;

    hipError_t linear(const float* input, unsigned width, unsigned rows, std::span<const MiniAttentionLinear> views) const {
        namespace ip = core::iu4a4_projections;
        unsigned index[ip::kMaxSegments]{};
        const unsigned image = matched(width, rows, views, index);
        if (image == ip::kNoImage) return Base::linear(input, width, rows, views);
        if (auto status = run(input, nullptr, width, rows, image, views, index); status != hipSuccess) return status;
        std::array<MiniAttentionLinear, kMaxCall> rest{};
        std::size_t count = 0;
        const unsigned* first = index;
        const unsigned* last = index + a4w4->layouts[image].count;
        for (std::size_t i = 0; i < views.size(); ++i)
            if (std::find(first, last, static_cast<unsigned>(i)) == last) rest[count++] = views[i];
        return count == 0U ? hipSuccess : Base::linear(input, width, rows, std::span(rest).first(count));
    }

    template <class Linear>
    bool gated_linear_admits(unsigned width, unsigned rows, std::span<const Linear> call) const {
        unsigned index[core::iu4a4_projections::kMaxSegments]{};
        const auto views = bf16_views(call);
        if (views.count != call.size()) return false;
        const unsigned image = matched(width, rows, std::span(views.rows).first(views.count), index);
        return image != core::iu4a4_projections::kNoImage && a4w4->layouts[image].count == call.size();
    }
    template <class Linear>
    hipError_t gated_linear(const float* attended, const float* gate_logits, unsigned width, unsigned rows,
                            std::span<const Linear> call) const {
        unsigned index[core::iu4a4_projections::kMaxSegments]{};
        const auto views = bf16_views(call);
        const std::span<const MiniAttentionLinear> all = std::span(views.rows).first(views.count);
        const unsigned image = views.count == call.size() ? matched(width, rows, all, index) : core::iu4a4_projections::kNoImage;
        if (image == core::iu4a4_projections::kNoImage) return hipErrorInvalidValue;
        return run(attended, gate_logits, width, rows, image, all, index);
    }

private:
    static constexpr std::size_t kMaxCall = 16U;
    struct Views {
        std::array<MiniAttentionLinear, kMaxCall> rows{};
        std::size_t count = 0;
    };
    // The BF16 projections of a call (a compact resident weight has no image: such a call keeps its route).
    template <class Linear>
    static Views bf16_views(std::span<const Linear> call) {
        Views out;
        for (const auto& projection : call) {
            if (out.count == kMaxCall) return {};
            MiniAttentionLinear view{};
            if constexpr (std::is_same_v<Linear, MiniAttentionLinear>) {
                view = projection;
            } else {
                const auto* bits = std::get_if<const std::uint16_t*>(&projection.weights);
                if (!bits) return {};
                view.weights = *bits;
                view.outputs = projection.outputs;
                view.output = projection.output;
            }
            out.rows[out.count++] = view;
        }
        return out;
    }
    unsigned matched(unsigned width, unsigned rows, std::span<const MiniAttentionLinear> views,
                     unsigned (&index)[core::iu4a4_projections::kMaxSegments]) const {
        namespace ip = core::iu4a4_projections;
        if (!a4w4 || rows < a4w4->min_rows || views.empty() || views.size() > kMaxCall) return ip::kNoImage;
        const unsigned image = ip::match_call<MiniAttentionLinear>(a4w4->keys, a4w4->layouts, a4w4->seals, width,
            static_cast<unsigned>(core::iu4a4_rot::WeightRule::amax), views, index);
        if (image == ip::kNoImage || image >= a4w4->images.size() || a4w4->layouts[image].in != width ||
            !ip::admits(a4w4->images[image], rows, a4w4->workspace, false))
            return ip::kNoImage;
        return image;  // the image holds each matrix as stored (its row pitch included): keyed by the weights pointer
    }
    hipError_t run(const float* x0, const float* x1, unsigned width, unsigned rows, unsigned image,
                   std::span<const MiniAttentionLinear> views,
                   const unsigned (&index)[core::iu4a4_projections::kMaxSegments]) const {
        namespace ip = core::iu4a4_projections;
        const auto& im = a4w4->images[image];
        float* outputs[ip::kMaxSegments]{};
        for (unsigned s = 0; s < im.layout.count; ++s) outputs[s] = views[index[s]].output;
        return ip::enqueue_call(x0, x1, width, rows, im, std::span<float* const>(outputs, im.layout.count),
                                views[index[0]].round_bf16, a4w4->workspace, this->stream);
    }
};

}  // namespace detail

inline hipError_t enqueue_mini_hip_attention_prepare(
    LayerVisit visit, unsigned first_position, unsigned rows, const MiniProjectionInputs& inputs,
    const MiniProjectionWeights& weights, const MiniProjectionWorkspace& work,
    const MiniPreparedAttention& output, hipStream_t stream, bool fold = false) {
    if (!valid_mini_visit(visit)) return hipErrorInvalidValue;
    return attn_core::enqueue_prepared_gqa<MiniPreparedGqaShape>(detail::MiniPreparedHipBackend{{stream}, fold},
        is_full_attention(visit.physical_layer), first_position, rows, inputs, weights, work, output);
}

inline hipError_t enqueue_mini_hip_attention_output(
    unsigned rows, const std::uint16_t* output_weight, const float* attended, const float* gate_logits,
    float* gated, float* output, hipStream_t stream, std::size_t output_row_bytes = 0U, bool fold = false) {
    return attn_core::enqueue_prepared_gqa_output<MiniPreparedGqaShape>(detail::MiniPreparedHipBackend{{stream}, fold},
                                                   rows, output_weight, attended, gate_logits, gated, output, output_row_bytes);
}

inline hipError_t enqueue_mini_hip_post_convolution(
    unsigned rows, const float* weights, const float* input,
    float* history, float* output, hipStream_t stream, bool fold = false) {
    return attn_core::enqueue_prepared_gqa_post_convolution<MiniPreparedGqaShape>(detail::MiniPreparedHipBackend{{stream}, fold},
                                                  rows, weights, input, history, output);
}

// KV belongs to the same visit as the two histories in work. On an enqueue
// failure the caller rolls back the visit or discards the transaction.
inline hipError_t enqueue_mini_hip_attention_forward(
    LayerVisit visit, unsigned first_position, unsigned rows, const MiniProjectionInputs& inputs,
    const MiniProjectionWeights& weights, const MiniProjectionWorkspace& work, const MiniPreparedAttention& prepared,
    const MiniAttentionOutputRows& output, const MiniHipAttentionCache& cache, unsigned* failure, hipStream_t stream,
    std::span<float> workspace = {}, unsigned splits = 1, const std::uint32_t* device_position = nullptr,
    bool project_bias = true, bool fold = false) {
    const MiniHipAttentionRows attention{prepared.query, prepared.key, prepared.value, prepared.relative_logits,
                                        prepared.sinks, output.attended, first_position, rows};
    if (!can_enqueue_mini_hip_attention(visit, attention, cache, failure, workspace.size(), splits))
        return hipErrorInvalidValue;
    const auto* bias_weights = weights.projection(MiniAttentionProjection::relative_bias);
    if (project_bias &&
        mini_hip_bias_in_attention(rows, splits, device_position, work.relative_features, bias_weights)) {
        // The flash projects the bias: the prepare stage skips the image and its producer (same logits, same flag).
        return attn_core::enqueue_prepared_gqa_forward<MiniPreparedGqaShape>(
            detail::MiniPreparedHipProjectedBackend{{{stream}, fold}}, is_full_attention(visit.physical_layer),
            first_position, rows, inputs, weights, work, prepared, output, failure, [&] {
                return enqueue_mini_hip_attention_projected<true>(visit, attention, cache, work.relative_features,
                                                                  bias_weights, failure, stream);
            }, device_position);
    }
    return attn_core::enqueue_prepared_gqa_forward<MiniPreparedGqaShape>(
        detail::MiniPreparedHipBackend{{stream}, fold}, is_full_attention(visit.physical_layer), first_position, rows,
        inputs, weights, work, prepared, output, failure, [&] {
            return enqueue_mini_hip_attention<true>(visit, attention, cache, failure, stream, workspace, splits,
                                                   device_position);
        }, device_position);
}

}  // namespace strix::inkling2
