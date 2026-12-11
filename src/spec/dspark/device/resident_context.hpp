#pragma once

#include "core/bf16_reference.hpp"
#include "core/dense_row_plan.hpp"
#include "core/row_transforms.hpp"
#include "core/weight_slice_loader.hpp"
#include "ops/rope/split_half_device.hpp"
#include "spec/dflash/dflash_rows.hpp"
#include "spec/dspark/device/resident_taps.hpp"
#include "strix/device/runtime.hpp"
#include "strix/session/kv_row_append.hpp"
#include "strix/spec/resident_runtime.hpp"
#include "strix/weight/tensor_access.hpp"

#if defined(__HIPCC__)
#include "attn_core/cache_rows.hpp"
#include "attn_core/prepared_bf16_attention.hpp"
#include "core/hip_weight_uploader.hpp"
#include "ops/norm/rms_bf16_rows.hpp"
#else
#include "cuda/core/weight_uploader.hpp"
#include "strix/cuda_core/attention.hpp"
#include "strix/cuda_core/norms.hpp"
#endif

#include <algorithm>
#include <array>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::spec::dspark {

template <class Traits>
class ResidentWeights {
    using D = typename Traits::Checkpoint;
    using Taps = typename Traits::Taps;

    static void require(weight::Status status) {
        if (!status) throw std::runtime_error("DSpark: " + status.detail);
    }

    static weight::ResidentSlicePlan read(const weight::TensorLookup& source) {
        std::vector<weight::ResidentSlicePlan::NamedTensor> tensors;
        for (const auto& tensor : D::schema().tensors)
            tensors.push_back({tensor.name, source.find(tensor.name)});
        return weight::ResidentSlicePlan::make(std::move(tensors), Traits::weight_alignment);
    }

    static weight::TensorLookup open(const std::string& path) {
        weight::TensorLookup input;
        require(input.open_safetensors(path, D::schema()));
        return input;
    }

    ResidentWeights(const weight::TensorLookup& source, device::native::Stream stream)
        : ResidentWeights(source, read(source), stream) {}

    ResidentWeights(const weight::TensorLookup& source, const weight::ResidentSlicePlan& plan,
                            device::native::Stream stream)
        : storage_(plan.bytes()), tensors_(weight::ResidentSlices::bind(plan, storage_.span())),
          fusion_(Taps::count * Taps::count) {
#if defined(__HIPCC__)
        core::HipWeightUploader uploader;
#else
        cuda::core::WeightUploader uploader;
#endif
        core::WeightSliceLoader loader(uploader, {});
        loader.load_resident(plan, storage_.span());
        std::array<float, Taps::count * Taps::count> coefficients{};
        require(source.read_floats("fuse_weight", coefficients));
        for (unsigned row = 0; row < Taps::count; ++row)
            core::softmax_bf16_reference(std::span(coefficients).subspan(row * Taps::count,
                                                                       Taps::count));
        device::native::copy(fusion_.data(), coefficients.data(), sizeof(coefficients), device::native::host_to_device, stream);
        device::native::synchronize(stream);
    }

public:
    ResidentWeights(const std::string& path, device::native::Stream stream)
        : ResidentWeights(open(path), stream) {}

    // The sidecar's header against the model's MTP block schema, read before any device resource is reserved for it:
    // empty when this loader accepts the file, else the loader's reason (an auto-discovered sidecar is then declined).
    // The schema fixes every tensor's name and shape; no target-checkpoint identity is stored in the sidecar, so a
    // same-schema drafter trained elsewhere loads (verification keeps the ids exact; only its acceptance can differ).
    [[nodiscard]] static std::string sidecar_problem(const std::string& path) {
        try {
            weight::TensorLookup input;
            const auto status = input.open_safetensors(path, D::schema());
            if (!status) return status.detail.empty() ? std::string("unreadable sidecar") : status.detail;
            for (const auto& tensor : D::schema().tensors) static_cast<void>(input.find(tensor.name));
            return {};
        } catch (const std::exception& error) {
            return error.what();
        }
    }

    [[nodiscard]] const std::uint16_t* get(std::string_view name) const { return tensors_.bf16(name).data(); }
    [[nodiscard]] const float* fusion(unsigned row) const { return fusion_.data() + row * Taps::count; }

private:
    device::native::Buffer<std::uint8_t> storage_;
    weight::ResidentSlices tensors_;
    device::native::Buffer<float> fusion_;
};

template <class Traits>
struct DeviceRows {
    using D = typename Traits::Checkpoint;
    using Taps = typename Traits::Taps;
    static constexpr unsigned kHiddenWidth = Traits::hidden_width;
    static constexpr unsigned kKvWidth = Traits::kv_width;
    static constexpr unsigned kKvHeads = Traits::kv_heads;
    static constexpr unsigned kHeadWidth = Traits::head_width;
    static constexpr unsigned kQueryHeads = Traits::query_heads;

    static void rms(float* input, const std::uint16_t* gain, float* output,
                    unsigned rows, unsigned width, device::native::Stream stream) {
#if defined(__HIPCC__)
        const auto status = ops::norm::enqueue_rms_bf16_rows({input, gain, output, rows, width, width, width},
            D::epsilon, ops::norm::RmsRowsReduction::parallel, stream);
#else
        const cuda_core::GroupedView layout{rows, 1U, width};
        const auto status = cuda_core::rmsnorm_bf16(input, layout, gain, output, layout, D::epsilon, stream);
#endif
        device::native::check(status, "normalize DSpark rows");
    }

    static void norm_rotary(float* input, const std::uint16_t* gain, unsigned rows, unsigned heads,
                            unsigned first, device::native::Stream stream, const std::uint32_t* device_first = nullptr) {
        rms(input, gain, input, rows * heads, kHeadWidth, stream);
        const auto elements = std::size_t{rows} * heads * (kHeadWidth / 2U);
        const ops::rope::SplitHalfBf16 rotation{input, kHeadWidth, heads, first, D::rope_theta};
        const auto status = device_first
            ? core::pointwise::elements(elements, ops::rope::SplitHalfBf16At{rotation, device_first}, stream)
            : core::pointwise::elements(elements, rotation, stream);
        device::native::check(status, "rotate DSpark heads");
    }

    static void fuse(const std::uint16_t* taps, const float* coefficients, const std::uint16_t* gain,
                     float* output, unsigned rows, device::native::Stream stream) {
        device::native::check(core::pointwise::elements(std::size_t{rows} * kHiddenWidth,
            core::row_transforms::MixBf16Rows<Taps::count>{taps, coefficients, output, kHiddenWidth}, stream),
            "mix DSpark taps");
        rms(output, gain, output, rows, kHiddenWidth, stream);
    }

    static void store_context(session::VisitKvRows cache, const float* k, const float* v, unsigned first,
                              unsigned rows, unsigned* failure, device::native::Stream stream) {
#if defined(__HIPCC__)
        const attn::cache_rows::Rows layout{kKvWidth, cache.wrapped ? cache.slots : 0U};
        device::native::check(attn_core::cache_rows::store_pair(
            {k, kKvWidth, nullptr, first, rows, layout, cache.keys, failure},
            {v, kKvWidth, nullptr, first, rows, layout, cache.values, failure}, stream), "store DSpark KV");
#else
        (void)failure;
        const cuda_core::AttentionDims dims{kQueryHeads, kKvHeads, kHeadWidth, 1.0F, cache.slots};
        device::native::check(cuda_core::kv_store_prepared_bf16(dims, k, v,
            reinterpret_cast<__nv_bfloat16*>(cache.keys), reinterpret_cast<__nv_bfloat16*>(cache.values),
            first, rows, cache.wrapped, stream), "store DSpark KV");
#endif
    }

#if defined(__HIPCC__)
    template <bool RowWindow>
    struct HipAttentionPolicy
        : attn_core::dense::PreparedBf16Policy<kHeadWidth, kQueryHeads / kKvHeads, false, false, 1U, 16U, true,
                                             false, RowWindow> {
        static constexpr float kScaleLog2 = Traits::attention_scale_log2;
    };
#endif

    static void attend(unsigned window, bool row_window, unsigned anchor, session::VisitKvRows cache,
                       const float* q, const float* k, const float* v, float* output, const std::uint16_t* zeros, unsigned* failure,
                       device::native::Stream stream, const std::uint32_t* device_anchor = nullptr) {
        constexpr auto block = D::block;
#if defined(__HIPCC__)
        namespace dense = attn_core::dense;
        const attn_core::PreparedGqaAttentionRows rows{q, k, v, nullptr, nullptr, output, anchor, block};
        const dense::PreparedBf16Cache view{cache.keys, cache.values, zeros, cache.slots, cache.wrapped};
        if (device_anchor) {
            const auto enqueue = [&]<bool RowWindow> {
                using Policy = HipAttentionPolicy<RowWindow>;
                const auto args = dense::bind_prepared_bf16<Policy>(kKvHeads, window, 0U, rows, view, failure);
                return dense::launch_prepared_bf16_block_replay<Policy, RowWindow>(args, device_anchor, stream);
            };
            device::native::check(core::pointwise::elements(std::size_t{block} * kKvWidth,
                spec::dflash::row_ops::StoreIndirectKv{k, v, cache.keys, cache.values, device_anchor, nullptr,
                    kKvWidth, cache.wrapped ? cache.slots : 0U, failure}, stream), "store replayed DSpark block");
            device::native::check(row_window ? enqueue.template operator()<true>() : enqueue.template operator()<false>(),
                            "attend replayed DSpark block");
            return;
        }
        const auto status = row_window
            ? dense::append_prepared_bf16<HipAttentionPolicy<true>, true>(kKvHeads, window, 0U, rows, view, failure, stream, {}, 1U)
            : dense::append_prepared_bf16<HipAttentionPolicy<false>, true>(kKvHeads, window, 0U, rows, view, failure, stream, {}, 1U);
        device::native::check(status, "attend DSpark block");
#else
        (void)zeros;
        const cuda_core::AttentionDims dims{kQueryHeads, kKvHeads, kHeadWidth, Traits::attention_scale, cache.slots};
        const cuda_core::PreparedBf16Flash policy{nullptr, nullptr, 0U, window, cache.wrapped, true, row_window};
        device::native::check(cuda_core::append_attention_prepared_bf16(dims, policy, q, k, v,
            reinterpret_cast<__nv_bfloat16*>(cache.keys), reinterpret_cast<__nv_bfloat16*>(cache.values),
            anchor, block, output, stream, cuda_core::FlashPipe::pad2, failure, device_anchor), "attend DSpark block");
#endif
    }
};

template <class Traits>
class ResidentContext {
    using D = typename Traits::Checkpoint;
    using Taps = typename Traits::Taps;
    static constexpr unsigned kHiddenWidth = Traits::hidden_width;
    static constexpr unsigned kKvWidth = Traits::kv_width;
    static constexpr unsigned kKvHeads = Traits::kv_heads;
    using Ops = DeviceRows<Traits>;
    using Weights = ResidentWeights<Traits>;
    using CachePlan = typename Traits::CachePlan;
    static constexpr unsigned kMaxContext = Traits::max_context;
    static constexpr unsigned kChunk = Traits::projection_rows;

public:
    ResidentContext(unsigned positions, const Weights& weights)
        : weights_(weights), positions_(positions),
          cache_plan_(std::min(kMaxContext, positions + D::block - 1U), 1U),
          cache_(cache_plan_),
          mixed_(kChunk * kHiddenWidth), keys_(kChunk * kKvWidth), values_(kChunk * kKvWidth),
          markov_(kHiddenWidth) {}

    struct TapLane {
        ResidentContext* context;
        std::span<const std::uint16_t> taps;
    };

    // Consumes an append-only view bounded by the target's committed frontier.
    // No tap bytes move to the host. A late refresh skips already expired local rows.
    template <class Backend>
    void refresh(std::span<const std::uint16_t> taps, Backend& backend, unsigned max_rows,
                 unsigned* failure, device::native::Stream stream) {
        const TapLane lane{this, taps};
        refresh_batch(std::span<const TapLane>(&lane, 1U), backend, max_rows, failure, stream);
    }

    template <class Backend>
    static void refresh_batch(std::span<const TapLane> lanes, Backend& backend, unsigned max_rows,
                              unsigned* failure, device::native::Stream stream) {
        if (lanes.empty()) return;
        constexpr auto width = Taps::width;
        auto& scratch = *lanes.front().context;
        const auto& weights = scratch.weights_;
        const auto chunk = std::min(max_rows, kChunk);
        std::vector<unsigned> ends;
        ends.reserve(lanes.size());
        bool any = false;
        for (const auto& lane : lanes) {
            const auto& context = *lane.context;
            const auto count = lane.taps.size() / width;
            if (chunk == 0U || lane.taps.size() % width != 0U || count < context.projected() ||
                count > context.positions_ || &context.weights_ != &weights)
                throw std::invalid_argument("invalid committed DSpark context");
            ends.push_back(static_cast<unsigned>(count));
            any = any || count != context.projected();
        }
        if (!any) return;

        std::vector<spec::LaneTapRange> ranges(lanes.size());
        for (unsigned layer = 0; layer < D::layers; ++layer) {
            const auto prefix = "layers." + std::to_string(layer) + ".";
            const auto* gain = weights.get(prefix + "dflare_norm.weight");
            const auto* key_gain = weights.get(prefix + "self_attn.k_norm_ctx.weight");
            const std::array projections{
                core::Bf16RowProjection{weights.get(prefix + "self_attn.k_proj_ctx.weight"), kKvWidth, scratch.keys_.data(), true},
                core::Bf16RowProjection{weights.get(prefix + "self_attn.v_proj_ctx.weight"), kKvWidth, scratch.values_.data(), true}};
            const auto window = D::window(layer);
            for (std::size_t i = 0; i < lanes.size(); ++i) {
                const auto end = ends[i];
                const auto first = std::max(lanes[i].context->projected(), window == 0U ? 0U : end - std::min(end, window));
                ranges[i] = {first, end};
            }
            spec::for_each_tap_batch(ranges, chunk, [&](auto slices, unsigned rows) {
                for (const auto& slice : slices)
                    Ops::fuse(lanes[slice.lane].taps.data() + Taps::elements(slice.first),
                        weights.fusion(layer), gain, scratch.mixed_.data() + std::size_t{slice.offset} * kHiddenWidth,
                        slice.rows, stream);
                backend.dense(scratch.mixed_.data(), kHiddenWidth, rows, projections);
                for (const auto& slice : slices) {
                    const auto offset = std::size_t{slice.offset} * kKvWidth;
                    auto* keys = scratch.keys_.data() + offset;
                    Ops::norm_rotary(keys, key_gain, slice.rows, kKvHeads, slice.first, stream);
                    Ops::store_context(lanes[slice.lane].context->cache(layer),
                        keys, scratch.values_.data() + offset, slice.first, slice.rows, failure, stream);
                }
            });
        }
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            auto& context = *lanes[i].context;
            if (ends[i] == context.projected()) continue;
            Ops::fuse(lanes[i].taps.last(width).data(), weights.fusion(D::layers),
                weights.get("markov_head.dflare_norm.weight"), context.markov_.data(), 1U, stream);
            context.frontier_.publish(ends[i]);
        }
    }

    // A long initial prompt keeps its eager projection widths. Subsequent
    // passes project at most one block of newly committed taps in the graph.
    template <class Backend>
    [[nodiscard]] exec::DraftGraphInput stage(std::span<const std::uint16_t> taps, Backend& backend, unsigned max_rows,
        unsigned* failure, device::native::Stream stream) {
        const auto count = taps.size() / Taps::width;
        if (count < projected() || count == 0U || count > positions_ ||
            taps.size() % Taps::width != 0U || max_rows < D::block || D::block > kChunk)
            throw std::invalid_argument("invalid captured DSpark tap frontier");
        const auto end = static_cast<unsigned>(count);
        if (end - projected() > D::block) refresh(taps, backend, max_rows, failure, stream);
        return {taps.data(), projected(), end - projected(), end, 0U};
    }

    template <class Backend>
    void enqueue(const exec::DraftGraphInput* input, Backend& backend, unsigned* failure, device::native::Stream stream) {
        using Mix = core::row_transforms::MixBf16Rows<Taps::count>;
        const auto project = [&](const auto& operation, unsigned rows, const std::uint16_t* gain, float* output) {
            device::native::check(core::pointwise::elements(std::size_t{rows} * kHiddenWidth, operation, stream),
                            "mix captured DSpark taps");
            Ops::rms(output, gain, output, rows, kHiddenWidth, stream);
        };
        for (unsigned layer = 0; layer < D::layers; ++layer) {
            const auto prefix = "layers." + std::to_string(layer) + ".";
            const std::array projections{
                core::Bf16RowProjection{weights_.get(prefix + "self_attn.k_proj_ctx.weight"), kKvWidth, keys_.data(), true},
                core::Bf16RowProjection{weights_.get(prefix + "self_attn.v_proj_ctx.weight"), kKvWidth, values_.data(), true}};
            project(spec::dspark::MixCapturedTaps<Taps::count, false>{Mix{nullptr, weights_.fusion(layer), mixed_.data(),
                kHiddenWidth}, input}, D::block, weights_.get(prefix + "dflare_norm.weight"), mixed_.data());
            backend.dense(mixed_.data(), kHiddenWidth, D::block, projections);
            Ops::norm_rotary(keys_.data(), weights_.get(prefix + "self_attn.k_norm_ctx.weight"),
                                            D::block, kKvHeads, 0U, stream, &input->tap_begin);
            const auto kv = cache(layer);
            device::native::check(core::pointwise::elements(std::size_t{D::block} * kKvWidth,
                spec::dflash::row_ops::StoreIndirectKv{keys_.data(), values_.data(), kv.keys, kv.values,
                    &input->tap_begin, &input->tap_rows, kKvWidth, kv.wrapped ? kv.slots : 0U, failure}, stream),
                "store captured DSpark context");
        }
        project(spec::dspark::MixCapturedTaps<Taps::count, true>{Mix{nullptr, weights_.fusion(D::layers), markov_.data(),
            kHiddenWidth}, input}, 1U, weights_.get("markov_head.dflare_norm.weight"), markov_.data());
    }

    void publish(const exec::DraftGraphInput& input) {
        if (input.tap_begin != projected() || input.frontier < input.tap_begin ||
            input.frontier - input.tap_begin != input.tap_rows || input.tap_rows > D::block)
            throw std::logic_error("stale DSpark tap projection");
        frontier_.publish(input.frontier);
    }

    // A new target sequence (a served slot reused): the next refresh projects its rows from position 0 again.
    void bind(std::uint64_t generation) noexcept { frontier_.bind(generation, 0U); }
    [[nodiscard]] unsigned projected() const noexcept { return frontier_.position(); }
    [[nodiscard]] unsigned projected(std::uint64_t generation) const noexcept { return frontier_.position(generation); }

    [[nodiscard]] session::VisitKvRows cache(unsigned layer) {
        return session::slice_kv_visit(cache_plan_, layer, cache_.planes());
    }
    [[nodiscard]] const float* markov() const { return markov_.data(); }

private:
    const Weights& weights_;
    unsigned positions_;
    ResidentTapFrontier frontier_;
    CachePlan cache_plan_;
    session::ResidentRowSlot<CachePlan, device::native::Buffer> cache_;
    device::native::Buffer<float> mixed_, keys_, values_, markov_;
};

}  // namespace strix::spec::dspark
