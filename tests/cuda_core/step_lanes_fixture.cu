// Multi-request decode step lanes (strix/exec/step_lanes.hpp, strix/state/lane_view.hpp) identity, EXACT. Every lane-batched stage
// that resolves its operands on the device (slot directory + X3 step block) must equal the incumbent one-row
// stage of each valid lane bit for bit, padded lanes must leave every session state untouched, and a program
// captured once for a width class must replay a DIFFERENT request set (other slots, other positions) with the
// bits of the one-row stages on that set:
//   conv      causal_conv::launch_lanes vs launch_with_store (rows = 1) per lane: output + history bytes
//   clip      l2_clip_bf16_rows vs l2_clip_bf16 at first = the lane position, with and without position scale
//   attn      append_attention_prepared_bf16_step_lanes vs append_attention_prepared_bf16 per lane: output,
//             K/V cache bytes of every slot, failure flag; full and sliding caches, both pipes
//   graph     WidthStepGraphs: capture with request set A, replay with set B, then set C; outputs and the
//             state of every slot equal the per-lane eager chain A, B, C
// Production FP flags (no FMA contraction, IEEE division/sqrt), sm_120a.
#include "core/row_transforms.hpp"
#include "core/short_convolution.hpp"
#include "attn_core/decode_lane_tile.hpp"
#include "attn_core/masks.hpp"
#include "cuda/core/attn_lanes.cuh"
#include "strix/cuda_core/attention_step_lanes.hpp"
#include "strix/device/runtime.hpp"
#include "strix/exec/width_graphs.hpp"
#include "strix/exec/step_lanes.hpp"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <span>
#include <vector>

namespace {
namespace cc = strix::cuda_core;
namespace ex = strix::exec;
namespace conv = strix::core::causal_conv;
namespace rt = strix::core::row_transforms;

void check(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "step-lanes %s: %s\n", operation, cudaGetErrorString(status));
    std::exit(EXIT_FAILURE);
}

template <typename T>
class Device {
public:
    explicit Device(std::size_t count) : count_(count) { check(cudaMalloc(&ptr_, count_ * sizeof(T)), "cudaMalloc"); }
    explicit Device(const std::vector<T>& data) : Device(data.size()) { upload(data); }
    ~Device() { if (ptr_) (void)cudaFree(ptr_); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void upload(const std::vector<T>& data) {
        check(cudaMemcpy(ptr_, data.data(), count_ * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
    [[nodiscard]] T* data() const { return ptr_; }
    [[nodiscard]] std::vector<T> download() const {
        std::vector<T> out(count_);
        check(cudaMemcpy(out.data(), ptr_, count_ * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return out;
    }

private:
    std::size_t count_;
    T* ptr_ = nullptr;
};

class Values {
public:
    explicit Values(std::uint32_t seed) : state_(seed) {}
    float next(float scale) {
        state_ = state_ * 1664525U + 1013904223U;
        return static_cast<float>(static_cast<int>(state_ >> 16) - 32768) * (scale / 32768.0F);
    }
    template <typename T>
    std::vector<T> make(std::size_t count, float scale) {
        std::vector<T> out(count);
        for (auto& v : out) v = T(next(scale));
        return out;
    }

private:
    std::uint32_t state_;
};

template <typename T>
bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

template <typename T>
bool same_rows(const std::vector<T>& a, const std::vector<T>& b, std::size_t row, std::size_t width) {
    return std::memcmp(a.data() + row * width, b.data() + row * width, width * sizeof(T)) == 0;
}

// A device step block + slot directory for one test.
struct Directory {
    explicit Directory(std::uint32_t states, std::uint32_t slots)
        : states_(states), slots_(slots), host(std::size_t{states} * slots), device(host.size()), block(1) {}
    void set(std::uint32_t state, std::uint32_t slot, const void* base) {
        host[std::size_t{state} * slots_ + slot] = {reinterpret_cast<std::uint64_t>(base), 0, 0, 0, 0};
    }
    void publish() { device.upload(host); }
    void upload_step(const ex::StepBlock& step) { block.upload(std::vector<ex::StepBlock>{step}); }
    [[nodiscard]] strix::state::LaneView lanes(std::uint32_t width) const {
        return ex::step_lane_view(block.data(), device.data(), slots_, width);
    }

    std::uint32_t states_, slots_;
    std::vector<strix::state::SlotEntry> host;
    Device<strix::state::SlotEntry> device;
    Device<ex::StepBlock> block;
};

std::vector<ex::CohortLane> lanes_of(const std::vector<std::uint32_t>& slots, const std::vector<std::uint32_t>& positions) {
    std::vector<ex::CohortLane> out;
    for (std::size_t i = 0; i < slots.size(); ++i) out.push_back({slots[i], positions[i], 7U + static_cast<std::uint32_t>(i)});
    return out;
}

// ---- conv ------------------------------------------------------------------------------------------------

template <bool RoundOutput, bool RoundInput>
bool conv_case(const char* name, bool dynamic, std::vector<std::uint32_t> slots, std::uint32_t width, std::uint32_t seed) {
    constexpr std::uint32_t kSlots = 6;
    const strix::core::ShortConvolution plan{1024, 4, dynamic ? 8U : 0U, 1.0F, dynamic ? 3.0F : 2.0F};
    const std::size_t history_floats = (plan.taps - 1) * plan.channels;
    const std::size_t visit_offset = 3 * history_floats;  // the plane holds other visits first
    const std::size_t slot_floats = visit_offset + history_floats + 256;
    Values values(seed);
    const auto lanes = static_cast<std::uint32_t>(slots.size());
    const auto input = values.make<float>(std::size_t{width} * plan.channels, 2.0F);
    const auto weights = values.make<float>(plan.taps * plan.channels, 1.0F);
    const auto taps = values.make<float>(std::size_t{width} * (dynamic ? plan.dynamic_groups * plan.taps : 1U), 0.5F);
    const auto pool = values.make<float>(kSlots * slot_floats, 1.5F);

    const Device<float> d_input(input), d_weights(weights), d_taps(taps);
    Device<float> ref_pool(pool), lane_pool(pool);
    const Device<float> ref_out(std::vector<float>(std::size_t{width} * plan.channels, NAN));
    const Device<float> lane_out(std::vector<float>(std::size_t{width} * plan.channels, -NAN));
    for (std::uint32_t i = 0; i < lanes; ++i) {
        const conv::Args args{1U, d_input.data() + std::size_t{i} * plan.channels, d_weights.data(),
                              dynamic ? d_taps.data() + std::size_t{i} * plan.dynamic_groups * plan.taps : nullptr,
                              ref_pool.data() + slots[i] * slot_floats + visit_offset,
                              ref_out.data() + std::size_t{i} * plan.channels};
        check(conv::launch_with_store<RoundOutput, RoundInput>(plan, args, nullptr), "per-lane conv");
    }
    Directory directory(1, kSlots);
    for (std::uint32_t s = 0; s < kSlots; ++s) directory.set(0, s, lane_pool.data() + s * slot_floats);
    directory.publish();
    std::vector<std::uint32_t> positions(slots.size(), 5U);
    directory.upload_step(ex::make_cohort_step(lanes_of(slots, positions), width, kSlots, 4096U));
    const strix::state::LaneState<float> history{directory.lanes(width), {0U, visit_offset * sizeof(float)}};
    const conv::LaneArgs<strix::state::LaneState<float>> args{width, d_input.data(), d_weights.data(),
                                                        dynamic ? d_taps.data() : nullptr, history, lane_out.data()};
    check(conv::launch_lanes<RoundOutput, RoundInput>(plan, args, nullptr), "lanes conv");
    check(cudaDeviceSynchronize(), "sync");
    const auto ro = ref_out.download(), lo = lane_out.download();
    bool ok = same_bytes(ref_pool.download(), lane_pool.download());  // valid slots committed, others untouched
    for (std::uint32_t i = 0; i < lanes; ++i) ok = ok && same_rows(ro, lo, i, plan.channels);
    for (std::uint32_t i = lanes; i < width; ++i) {
        for (std::size_t c = 0; c < plan.channels; ++c) ok = ok && std::isfinite(lo[i * plan.channels + c]);
    }
    std::printf("step-lanes conv-%s %s\n", name, ok ? "PASS" : "FAIL");
    return ok;
}

// Mixed step windows (exec::make_cohort_window_step): several consecutive rows of one slot are one causal window.
// Reference: each window's multi-row launch_with_store on its slot (the eager staged window). The lanes launch must give
// the same output rows and history bytes, write the window's input rows on the slot tape of a taped window (the
// history rows they become), and leave untaped tapes and padding untouched.
template <bool RoundOutput, bool RoundInput>
bool conv_window_case(const char* name, bool dynamic, std::vector<ex::CohortWindow> windows, std::uint32_t width,
                      std::uint32_t seed) {
    constexpr std::uint32_t kSlots = 6, kTapeRows = 8;
    const strix::core::ShortConvolution plan{1024, 4, dynamic ? 8U : 0U, 1.0F, dynamic ? 3.0F : 2.0F};
    const std::size_t history_floats = (plan.taps - 1) * plan.channels;
    const std::size_t visit_offset = 3 * history_floats;
    const std::size_t slot_floats = visit_offset + history_floats + 256;
    const std::size_t tape_offset = 2 * kTapeRows * plan.channels;  // other streams first
    const std::size_t tape_floats = tape_offset + kTapeRows * plan.channels;
    Values values(seed);
    std::uint32_t rows = 0;
    for (const auto& w : windows) rows += w.rows;
    const auto input = values.make<float>(std::size_t{width} * plan.channels, 2.0F);
    const auto weights = values.make<float>(plan.taps * plan.channels, 1.0F);
    const auto taps = values.make<float>(std::size_t{width} * (dynamic ? plan.dynamic_groups * plan.taps : 1U), 0.5F);
    const auto pool = values.make<float>(kSlots * slot_floats, 1.5F);
    const auto tapes = values.make<float>(kSlots * tape_floats, 3.0F);

    const Device<float> d_input(input), d_weights(weights), d_taps(taps);
    Device<float> ref_pool(pool), lane_pool(pool), lane_tapes(tapes);
    const Device<float> ref_out(std::vector<float>(std::size_t{width} * plan.channels, NAN));
    const Device<float> lane_out(std::vector<float>(std::size_t{width} * plan.channels, -NAN));
    std::uint32_t row = 0;
    for (const auto& w : windows) {
        const conv::Args args{w.rows, d_input.data() + std::size_t{row} * plan.channels, d_weights.data(),
                              dynamic ? d_taps.data() + std::size_t{row} * plan.dynamic_groups * plan.taps : nullptr,
                              ref_pool.data() + w.slot * slot_floats + visit_offset,
                              ref_out.data() + std::size_t{row} * plan.channels};
        check(conv::launch_with_store<RoundOutput, RoundInput>(plan, args, nullptr), "per-window conv");
        row += w.rows;
    }
    Directory directory(2, kSlots);
    for (std::uint32_t s = 0; s < kSlots; ++s) {
        directory.set(0, s, lane_pool.data() + s * slot_floats);
        directory.set(1, s, lane_tapes.data() + s * tape_floats);
    }
    directory.publish();
    std::vector<std::uint32_t> ids(rows, 7U);
    directory.upload_step(ex::make_cohort_window_step(windows, ids, width, kSlots, 4096U));
    const strix::state::LaneState<float> history{directory.lanes(width), {0U, visit_offset * sizeof(float)},
                                                 {1U, tape_offset * sizeof(float)}};
    const conv::LaneArgs<strix::state::LaneState<float>> args{width, d_input.data(), d_weights.data(),
                                                        dynamic ? d_taps.data() : nullptr, history, lane_out.data()};
    check(conv::launch_lanes<RoundOutput, RoundInput>(plan, args, nullptr), "lanes window conv");
    check(cudaDeviceSynchronize(), "sync");
    const auto ro = ref_out.download(), lo = lane_out.download();
    bool ok = same_bytes(ref_pool.download(), lane_pool.download());
    for (std::uint32_t i = 0; i < rows; ++i) ok = ok && same_rows(ro, lo, i, plan.channels);
    for (std::uint32_t i = rows; i < width; ++i) {
        for (std::size_t c = 0; c < plan.channels; ++c) ok = ok && std::isfinite(lo[i * plan.channels + c]);
    }
    auto expected = tapes;
    row = 0;
    for (const auto& w : windows) {
        for (std::uint32_t r = 0; w.tape && r < w.rows; ++r) {
            for (std::size_t c = 0; c < plan.channels; ++c) {
                float v = input[(row + r) * plan.channels + c];
                if constexpr (RoundInput) v = strix::weight::scalar_float::bf16_round(v);
                expected[w.slot * tape_floats + tape_offset + r * plan.channels + c] = v;
            }
        }
        row += w.rows;
    }
    ok = ok && same_bytes(expected, lane_tapes.download());
    std::printf("step-lanes conv-window-%s %s\n", name, ok ? "PASS" : "FAIL");
    return ok;
}

// ---- clip ------------------------------------------------------------------------------------------------

bool clip_case(const char* name, bool scale, std::vector<std::uint32_t> positions, std::uint32_t seed) {
    constexpr unsigned kGroups = 24, kWidth = 128;
    const auto rows = static_cast<unsigned>(positions.size());
    Values values(seed);
    const auto input = values.make<float>(std::size_t{rows} * kGroups * kWidth, 4.0F);
    std::vector<std::uint16_t> gain(kGroups * kWidth);
    for (auto& g : gain) g = static_cast<std::uint16_t>(0x3F80U + (values.next(1.0F) > 0.0F ? 1U : 0U));
    const Device<float> ref(input), lanes(input);
    const Device<std::uint16_t> d_gain(gain);
    const rt::LogPositionScale position_scale = scale ? rt::LogPositionScale{0U, 8U, 0.1F} : rt::LogPositionScale{};
    for (unsigned r = 0; r < rows; ++r) {
        auto* row = ref.data() + std::size_t{r} * kGroups * kWidth;
        auto per_row = position_scale;
        per_row.first = positions[r];
        check(rt::l2_clip_bf16({row, d_gain.data(), row, 1U, kGroups, kWidth, 1.0e-6F, 22.6F, per_row}, nullptr),
              "per-row clip");
    }
    std::vector<ex::StepBlock> block(1);
    for (unsigned r = 0; r < rows; ++r) block[0].row[r].position = positions[r];
    const Device<ex::StepBlock> d_block(block);
    check(rt::l2_clip_bf16_rows({lanes.data(), d_gain.data(), lanes.data(), rows, kGroups, kWidth, 1.0e-6F, 22.6F,
                                 position_scale}, nullptr,
                                ex::step_lane_view(d_block.data(), nullptr, 0U, rows).position, ex::kStepRowWords),
          "rows clip");
    check(cudaDeviceSynchronize(), "sync");
    const bool ok = same_bytes(ref.download(), lanes.download());
    std::printf("step-lanes clip-%s %s\n", name, ok ? "PASS" : "FAIL");
    return ok;
}

// ---- attention -------------------------------------------------------------------------------------------

constexpr unsigned kHeads = 24, kKvHeads = 8, kDim = 128, kExtent = 1024, kWindow = 1024;
constexpr unsigned kContext = 4096U;

struct AttnPool {
    AttnPool(std::uint32_t slots, std::size_t cache, std::uint32_t seed, std::size_t offset = 0U)
        : slots_(slots), offset_(offset == 0U ? cache : offset), plane_(offset_ + cache + 512U) {
        Values values(seed);
        image = values.make<__nv_bfloat16>(std::size_t{slots} * 2 * plane_, 1.0F);
    }
    // Slot s: keys plane then values plane; the visit has guards on both sides.
    [[nodiscard]] std::size_t keys(std::uint32_t slot) const { return std::size_t{slot} * 2 * plane_; }
    [[nodiscard]] std::size_t values(std::uint32_t slot) const { return keys(slot) + plane_; }
    [[nodiscard]] std::size_t offset() const { return offset_; }

    std::uint32_t slots_;
    std::size_t offset_, plane_;
    std::vector<__nv_bfloat16> image;
};

struct AttnRows {
    AttnRows(std::uint32_t width, std::uint32_t seed) {
        Values values(seed);
        q = values.make<float>(std::size_t{width} * kHeads * kDim, 2.0F);
        k = values.make<float>(std::size_t{width} * kKvHeads * kDim, 2.0F);
        v = values.make<float>(std::size_t{width} * kKvHeads * kDim, 1.0F);
        bias = values.make<float>(std::size_t{width} * kHeads * kExtent, 0.5F);
        sinks = values.make<float>(std::size_t{width} * kHeads, 1.0F);
    }
    std::vector<float> q, k, v, bias, sinks;
};

// Reference: the incumbent one-row append of each valid lane on its own caches, in lane order.
void reference_attention(const AttnPool& pool, Device<__nv_bfloat16>& image, const AttnRows& rows,
                         const Device<float>& dq, const Device<float>& dk, const Device<float>& dv,
                         const Device<float>& db, const Device<float>& ds, float* out, unsigned* failure,
                         bool sliding, cc::FlashPipe pipe, const std::vector<std::uint32_t>& slots,
                         const std::vector<std::uint32_t>& positions, std::uint32_t cache_slots, cudaStream_t stream) {
    static_cast<void>(rows);
    const cc::AttentionDims dims{kHeads, kKvHeads, kDim, 1.0F / std::sqrt(static_cast<float>(kDim)), cache_slots};
    for (std::size_t i = 0; i < slots.size(); ++i) {
        cc::PreparedBf16Flash prepared{db.data() + i * kHeads * kExtent, ds.data() + i * kHeads, kExtent,
                                       sliding ? kWindow : 0U, sliding};
        check(cc::append_attention_prepared_bf16(dims, prepared, dq.data() + i * kHeads * kDim,
                  dk.data() + i * kKvHeads * kDim, dv.data() + i * kKvHeads * kDim,
                  image.data() + pool.keys(slots[i]) + pool.offset(), image.data() + pool.values(slots[i]) + pool.offset(),
                  positions[i], 1U, out + i * kHeads * kDim, stream, pipe, failure), "per-lane append");
    }
}

cc::PreparedBf16StepLanes step_lanes(const Directory& directory, const AttnPool& pool, std::uint32_t width,
                                     std::uint32_t cache_slots, bool sliding) {
    const auto bytes = pool.offset() * sizeof(__nv_bfloat16);
    return {directory.lanes(width), {0U, bytes}, {1U, bytes}, cache_slots, sliding ? 1U : 0U};
}

void bind_directory(Directory& directory, const AttnPool& pool, const Device<__nv_bfloat16>& image) {
    for (std::uint32_t s = 0; s < pool.slots_; ++s) {
        directory.set(0, s, image.data() + pool.keys(s));
        directory.set(1, s, image.data() + pool.values(s));
    }
    directory.publish();
}

bool attn_case(const char* name, bool sliding, cc::FlashPipe pipe, std::vector<std::uint32_t> slots,
               std::vector<std::uint32_t> positions, std::uint32_t width, std::uint32_t seed,
               std::span<const ex::CohortWindow> windows = {},
               cc::PreparedDecodeLanes layout = cc::PreparedDecodeLanes::legacy) {
    constexpr std::uint32_t kSlots = 7;
    const std::uint32_t cache_slots = sliding ? kWindow + 64U : kContext;
    const AttnPool pool(kSlots, std::size_t{cache_slots} * kKvHeads * kDim, seed);
    const AttnRows rows(width, seed + 1U);
    const Device<float> dq(rows.q), dk(rows.k), dv(rows.v), db(rows.bias), ds(rows.sinks);
    Device<__nv_bfloat16> ref_image(pool.image), lane_image(pool.image);
    const Device<float> ref_out(std::vector<float>(std::size_t{width} * kHeads * kDim, NAN));
    const Device<float> lane_out(std::vector<float>(std::size_t{width} * kHeads * kDim, -NAN));
    const Device<unsigned> ref_fail(std::vector<unsigned>{0}), lane_fail(std::vector<unsigned>{0});
    reference_attention(pool, ref_image, rows, dq, dk, dv, db, ds, ref_out.data(), ref_fail.data(), sliding, pipe,
                        slots, positions, cache_slots, nullptr);

    Directory directory(2, kSlots);
    bind_directory(directory, pool, lane_image);
    if (windows.empty()) {
        directory.upload_step(ex::make_cohort_step(lanes_of(slots, positions), width, kSlots, kContext));
    } else {
        const std::vector<std::uint32_t> tokens(slots.size(), 1U);
        directory.upload_step(ex::make_cohort_window_step(windows, tokens, width, kSlots, kContext));
    }
    const cc::AttentionDims dims{kHeads, kKvHeads, kDim, 1.0F / std::sqrt(static_cast<float>(kDim)), 0U};
    const cc::PreparedBf16Flash shape{nullptr, nullptr, kExtent, sliding ? kWindow : 0U, false};
    const cc::PreparedBf16LaneImages images{dq.data(), dk.data(), dv.data(), db.data(), ds.data(), lane_out.data()};
    check(cc::append_attention_prepared_bf16_step_lanes(dims, shape, images,
              step_lanes(directory, pool, width, cache_slots, sliding), nullptr, pipe, lane_fail.data(), layout),
          "step-lanes append");
    check(cudaDeviceSynchronize(), "sync");
    const auto ro = ref_out.download(), lo = lane_out.download();
    bool ok = same_bytes(ref_image.download(), lane_image.download()) && same_bytes(ref_fail.download(), lane_fail.download()) &&
              lane_fail.download()[0] == 0U;
    constexpr std::size_t row_size = std::size_t{kHeads} * kDim;
    if (layout == cc::PreparedDecodeLanes::legacy) {
        for (std::size_t i = 0; i < slots.size(); ++i) ok = ok && same_rows(ro, lo, i, row_size);
    } else {
        for (std::size_t i = 0; i < lo.size(); ++i)
            ok = ok && (i < slots.size() * row_size ? std::abs(ro[i] - lo[i]) <= 0.00002F : lo[i] == 0.0F);
    }
    std::printf("step-lanes attn-%s %s\n", name, ok ? "PASS" : "FAIL");
    return ok;
}

// ---- graph: capture once, replay other request sets ------------------------------------------------------

struct Request {
    std::vector<std::uint32_t> slots, positions;
    std::vector<ex::CohortWindow> windows{};
    std::vector<unsigned> shards{};
};

enum class DecodeGraphPlan { incumbent, compact, full_window, four_rows };

struct GraphChecks {
    const char* name;
    std::size_t step = 0;
    bool ok = true;

    template <class... Args>
    void fail(const char* format, Args... args) {
        std::fprintf(stderr, "step-lanes graph-%s step=%zu ", name, step);
        std::fprintf(stderr, format, args...);
        std::fputc('\n', stderr);
        ok = false;
    }

    template <class T>
    void image(const char* label, const std::vector<T>& expected, const std::vector<T>& actual) {
        if (same_bytes(expected, actual)) return;
        const auto* ref = reinterpret_cast<const unsigned char*>(expected.data());
        const auto* got = reinterpret_cast<const unsigned char*>(actual.data());
        const auto bytes = expected.size() * sizeof(T);
        if (expected.size() != actual.size()) {
            fail("%s size got=%zu expected=%zu", label, actual.size(), expected.size());
            return;
        }
        const auto byte = static_cast<std::size_t>(std::mismatch(ref, ref + bytes, got).first - ref);
        fail("%s byte=%zu got=0x%02x expected=0x%02x", label, byte, unsigned{got[byte]}, unsigned{ref[byte]});
    }
};

// The separate output gate of the production output stage (prepared_gqa gate()): the bitwise reference of the
// gate the planned split merge stores under STRIX_CUDA_ATTN_FUSED_GATE.
__global__ void separate_output_gate(const float* attended, const float* logits, float* gated, std::size_t elements) {
    const auto i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i < elements) rt::Bf16SigmoidProduct{attended, logits, gated}(i);
}

bool graph_case(const char* name, cc::FlashPipe pipe, std::uint32_t width, const std::vector<Request>& steps,
                std::uint32_t seed, unsigned splits = 1U,
                cc::PreparedDecodeLanes layout = cc::PreparedDecodeLanes::legacy, bool sliding = false,
                DecodeGraphPlan planned = DecodeGraphPlan::incumbent, unsigned multiprocessors = 128U,
                unsigned max_position = kContext, unsigned slots = 8U) {
    const unsigned cache_slots = sliding ? kWindow + 64U : max_position;
    const strix::core::ShortConvolution plan{kKvHeads * kDim, 4, 0U, 1.0F, 2.0F};
    const std::size_t history_floats = (plan.taps - 1) * plan.channels;
    // Long linear fixtures need full cache images, with the same guarded offsets.
    const AttnPool pool(slots, std::size_t{cache_slots} * kKvHeads * kDim, seed,
                        max_position > kContext ? 512U : 0U);
    Values values(seed + 3U);
    const auto histories = values.make<float>(slots * history_floats, 1.0F);
    const auto weights = values.make<float>(plan.taps * plan.channels, 1.0F);
    const Device<float> d_weights(weights);
    Device<__nv_bfloat16> ref_image(pool.image), lane_image(pool.image);
    Device<float> ref_hist(histories), lane_hist(histories);

    Directory directory(3, slots);
    bind_directory(directory, pool, lane_image);
    for (std::uint32_t s = 0; s < slots; ++s) directory.set(2, s, lane_hist.data() + s * history_floats);
    directory.publish();

    strix::device::native::StreamOwner owner;
    const auto stream = owner.get();
    ex::WidthStepGraphs graphs;
    // The program reads the graph object's block: point the directory view at it.
    const auto view = ex::step_lane_view(graphs.block(), directory.device.data(), slots, width);
    const cc::AttentionDims dims{kHeads, kKvHeads, kDim, 1.0F / std::sqrt(static_cast<float>(kDim)), 0U};
    const cc::PreparedBf16Flash shape{nullptr, nullptr, kExtent, sliding ? kWindow : 0U, false};
    const auto bytes = pool.offset() * sizeof(__nv_bfloat16);
    using Split = strix::attn_core::DecodeStepKeySplit;
    const bool candidate = planned != DecodeGraphPlan::incumbent && layout == cc::PreparedDecodeLanes::packed_queries;
    const bool planned_pack = candidate && planned != DecodeGraphPlan::four_rows;
    const bool standalone_split = splits > 1U && !candidate && width <= strix::attn_core::DecodeLaneTile::rows;
    // The per-row producer writes directly if one shard covers the window.
    // Packed queries always leave at least one partial for the merge.
    const unsigned single_shard_records = layout == cc::PreparedDecodeLanes::packed_queries ? 1U : 0U;
    const bool expect_bf16 = planned_pack && splits == 1U;
    cc::PreparedBf16DecodePlanning planning{};
    if (candidate)
        for (const auto& window : steps.front().windows) planning.requests.add(window.rows, window.position);
    const auto partial_rows = planned_pack ? planning.requests.partial_rows(width) : width;
    constexpr unsigned record_stride = kDim + 2U;
    const auto scratch_size = splits > 1U ?
        2U * width + std::size_t{partial_rows} * splits * kHeads * record_stride : 0U;
    constexpr float guard = -1234.0F;
    const std::vector<float> pristine_scratch(scratch_size + 4U, guard);
    Device<float> scratch(pristine_scratch);
    const cc::PreparedBf16StepLanes attention{view, {0U, bytes}, {1U, bytes}, cache_slots, sliding ? 1U : 0U,
        {{scratch.data() + 2U, scratch_size}, splits}};
    const std::size_t q_rows = std::size_t{width} * kHeads * kDim, kv_rows = std::size_t{width} * kKvHeads * kDim;
    constexpr std::uint16_t sentinel = 0x7f80U;
    Device<std::uint16_t> bf16_out(std::vector<std::uint16_t>(candidate ? q_rows + 2U : 1U, sentinel));
    using Tile = strix::attn::DecodeRequestTile;
    const Device<Tile> tiles(std::vector<Tile>(width + 1U, Tile{width, width}));
    if (candidate) {
        int device = 0, bytes_optin = 0;
        check(cudaGetDevice(&device), "get device");
        check(cudaDeviceGetAttribute(&bytes_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device), "get shared capacity");
        planning.tiles = {tiles.data(), width};
        planning.multiprocessors = multiprocessors;
        planning.max_shared_bytes = static_cast<unsigned>(bytes_optin);
        planning.plan_splits = splits > 1U;
        planning.one_full_window = planned == DecodeGraphPlan::full_window;
        planning.direct_bf16_output = bf16_out.data();
    }
    const auto selected = cc::lanes_detail::plan_prepared_bf16_step_lanes(dims, shape, attention, layout, planning);
    GraphChecks checks{name};
    if ((selected.matrix_rows != 0U) != planned_pack || (selected.splits > 1U) != (planned_pack && splits > 1U))
        checks.fail("plan M=%u N=%u S=%u reason=%u packed expected=%u split expected=%u", selected.matrix_rows,
                    selected.key_block, selected.splits, static_cast<unsigned>(selected.reason),
                    unsigned{planned_pack}, unsigned{planned_pack && splits > 1U});

    // Fixed-address operands: a replayed program reads them where the capture saw them.
    Device<float> lane_q(q_rows), lane_k(kv_rows), lane_v(kv_rows), lane_conv(kv_rows), lane_out(q_rows),
        lane_bias(std::size_t{width} * kHeads * kExtent), lane_sinks(std::size_t{width} * kHeads);
    const Device<unsigned> lane_fail(std::vector<unsigned>{0});
    const cc::PreparedBf16LaneImages images{lane_q.data(), lane_conv.data(), lane_v.data(), lane_bias.data(),
                                            lane_sinks.data(), lane_out.data()};
    const std::vector<float> pristine_out(q_rows, NAN);
    bool direct_bf16 = false;
    // Fused output gate (planned split merge): gate logits spanning the sigmoid range, a NaN-filled destination.
    const bool expect_gate = planned_pack && selected.matrix_rows != 0U && selected.splits > 1U;
    std::vector<float> gate_host(q_rows);
    for (std::size_t i = 0; i < q_rows; ++i)
        gate_host[i] = static_cast<float>(static_cast<int>((i * 2654435761U + seed) % 4001U) - 2000) * 0.006F;
    const Device<float> gate_logits(gate_host);
    Device<float> fused_gated(q_rows + 2U), separate_gated(q_rows);
    if (planned_pack) {
        planning.gate_logits = gate_logits.data();
        planning.gated_output = fused_gated.data();
    }
    bool used_gate = false;
    for (std::size_t step = 0; step < steps.size(); ++step) {
        checks.step = step;
        const auto& request = steps[step];
        const AttnRows rows(width, seed + 11U * static_cast<std::uint32_t>(step));
        const Device<float> dq(rows.q), dk(rows.k), dv(rows.v), db(rows.bias), ds(rows.sinks);
        lane_q.upload(rows.q);
        lane_k.upload(rows.k);
        lane_v.upload(rows.v);
        lane_bias.upload(rows.bias);
        lane_sinks.upload(rows.sinks);
        lane_out.upload(pristine_out);
        scratch.upload(pristine_scratch);
        const Device<float> ref_out(q_rows), ref_conv(kv_rows);
        const Device<unsigned> ref_fail(std::vector<unsigned>{0});
        // Reference chain: the per-lane one-row conv of K, then the per-lane append of the convolved K.
        for (std::size_t i = 0; i < request.slots.size(); ++i) {
            const conv::Args args{1U, dk.data() + i * plan.channels, d_weights.data(), nullptr,
                                  ref_hist.data() + request.slots[i] * history_floats, ref_conv.data() + i * plan.channels};
            check(conv::launch_with_store<false>(plan, args, stream), "reference conv");
        }
        reference_attention(pool, ref_image, rows, dq, ref_conv, dv, db, ds, ref_out.data(), ref_fail.data(), sliding, pipe,
                            request.slots, request.positions, cache_slots, stream);
        // Program: conv lanes then attention lanes, every per-request operand resolved from the replayed block.
        const auto block = [&] {
            if (request.windows.empty())
                return ex::make_cohort_step(lanes_of(request.slots, request.positions), width, slots, max_position);
            const std::vector<std::uint32_t> tokens(request.slots.size(), 1U);
            return ex::make_cohort_window_step(request.windows, tokens, width, slots, max_position);
        }();
        const bool launched = graphs.try_launch(stream, true, true, block, [&] {
            const conv::LaneArgs<strix::state::LaneState<float>> args{width, lane_k.data(), d_weights.data(), nullptr,
                                                                {view, {2U, 0U}}, lane_conv.data()};
            check(conv::launch_lanes<false>(plan, args, stream), "lanes conv");
            check(cc::append_attention_prepared_bf16_step_lanes(dims, shape, images, attention, stream, pipe,
                                                                lane_fail.data(), layout, planning, &direct_bf16, false,
                                                                planned_pack ? &used_gate : nullptr), "step-lanes append");
        });
        check(cudaStreamSynchronize(stream), "sync");
        if (!launched) {
            std::printf("step-lanes graph-%s FAIL (capture declined)\n", name);
            return false;
        }
        auto ro = ref_out.download(), lo = lane_out.download();
        if (planned_pack) {
            if (used_gate != expect_gate)
                checks.fail("fused gate got=%u expected=%u", unsigned{used_gate}, unsigned{expect_gate});
            if (used_gate) {
                separate_output_gate<<<static_cast<unsigned>((q_rows + 255U) / 256U), 256U, 0, stream>>>(
                    lane_out.data(), gate_logits.data(), separate_gated.data(), q_rows);
                check(cudaGetLastError(), "separate gate");
                check(cudaStreamSynchronize(stream), "sync gate");
                const auto fused = fused_gated.download(), separate = separate_gated.download();
                std::size_t mismatches = 0U;
                for (std::size_t i = 0; i < q_rows; ++i)
                    if (std::memcmp(&fused[i], &separate[i], sizeof(float)) != 0 && mismatches++ == 0U)
                        checks.fail("fused gate bitwise element=%zu got=%a expected=%a", i, fused[i], separate[i]);
                std::printf("step-lanes fused-gate-%s step=%zu %s elements=%zu mismatches=%zu\n", name, step,
                            mismatches == 0U ? "PASS" : "FAIL", q_rows, mismatches);
            }
        }
        if (direct_bf16 != expect_bf16)
            checks.fail("BF16 output got=%u expected=%u", unsigned{direct_bf16}, unsigned{expect_bf16});
        if (direct_bf16) {
            namespace sf = strix::weight::scalar_float;
            const auto image = bf16_out.download();
            for (std::size_t i = 0; i < q_rows; ++i) lo[i] = sf::u2f(std::uint32_t{image[i]} << 16U);
            for (std::size_t i = 0; i < request.slots.size() * kHeads * kDim; ++i) ro[i] = sf::bf16_round(ro[i]);
            if (image[q_rows] != sentinel || image[q_rows + 1U] != sentinel)
                checks.fail("BF16 guards got=0x%04x,0x%04x expected=0x%04x", unsigned{image[q_rows]},
                            unsigned{image[q_rows + 1U]}, unsigned{sentinel});
        }
        constexpr std::size_t row_size = std::size_t{kHeads} * kDim;
        const auto scratch_image = scratch.download();
        const auto* records = scratch_image.data() + 2U;
        if (planned == DecodeGraphPlan::compact && candidate) {
            const auto descriptors = tiles.download();
            unsigned first = 0U;
            for (unsigned i = 0U; i < width + 1U; ++i) {
                const bool live = i < request.windows.size();
                Tile expected{width, width};
                if (live) expected = {first, request.windows[i].rows};
                else if (i < selected.tiles) expected = {};
                if (descriptors[i].first_row != expected.first_row || descriptors[i].live_rows != expected.live_rows)
                    checks.fail("descriptor=%u got=(%u,%u) expected=(%u,%u)", i, descriptors[i].first_row,
                                descriptors[i].live_rows, expected.first_row, expected.live_rows);
                if (live) first += expected.live_rows;
            }
        }
        if (planned == DecodeGraphPlan::four_rows) {
            const auto descriptors = tiles.download();
            for (std::size_t i = 0; i < descriptors.size(); ++i) {
                if (descriptors[i].first_row == width && descriptors[i].live_rows == width) continue;
                checks.fail("unused descriptor=%zu got=(%u,%u) expected=(%u,%u)", i, descriptors[i].first_row,
                            descriptors[i].live_rows, width, width);
                break;
            }
        }
        if (!standalone_split && (!planned_pack || splits == 1U)) {
            const auto changed = std::find_if(records, records + scratch_size, [=](float entry) { return entry != guard; });
            if (changed != records + scratch_size)
                checks.fail("unused scratch word=%td got=%g expected=%g", changed - records, *changed, guard);
        }
        std::vector<unsigned> expected_shards = request.shards;
        if (planned_pack && splits > 1U && selected.matrix_rows != 0U) {
            for (const auto& window : request.windows) {
                const auto keys = window.position - strix::attn_core::mask::window_lo(window.position, shape.window) +
                                  window.rows;
                const auto count = strix::attn::DecodePlan::useful_splits(keys, selected.key_block, selected.splits);
                expected_shards.insert(expected_shards.end(), window.rows, count);
            }
        }
        for (std::size_t i = 0; i < request.slots.size(); ++i) {
            const auto pos = request.positions[i];
            const auto visible = pos - strix::attn_core::mask::window_lo(pos, shape.window) + 1U;
            const bool sharded = i < expected_shards.size() ? expected_shards[i] > 1U :
                                 standalone_split && visible >= Split::crossover_keys;
            if (i < expected_shards.size() && records[i] != static_cast<float>(expected_shards[i])) {
                checks.fail("shard count row=%zu slot=%u position=%u visible=%u got=%g expected=%u",
                            i, request.slots[i], pos, visible, records[i], expected_shards[i]);
            } else if (standalone_split && i >= expected_shards.size() &&
                       !(sharded ? records[i] > 1.0F && records[i] <= static_cast<float>(splits) :
                                   records[i] == static_cast<float>(single_shard_records))) {
                checks.fail("shard count row=%zu slot=%u position=%u visible=%u got=%g expected=%u..%u",
                            i, request.slots[i], pos, visible, records[i], sharded ? 2U : single_shard_records,
                            sharded ? splits : single_shard_records);
            }
            if (planned_pack && splits > 1U && planned == DecodeGraphPlan::compact &&
                records[width + i] != static_cast<float>(i))
                checks.fail("partial row map row=%zu position=%u got=%g expected=%zu", i, pos, records[width + i], i);

            if (i < expected_shards.size()) {
                for (unsigned shard = 0; shard < expected_shards[i]; ++shard) {
                    for (unsigned head = 0; head < kHeads; ++head) {
                        const auto query = (std::size_t{shard} * partial_rows + i) * kHeads + head;
                        const auto* part = records + 2U * width + query * record_stride;
                        const bool live = part[1] > 0.0F && std::isfinite(part[0]) && std::isfinite(part[1]);
                        const bool empty = planned_pack && part[1] == 0.0F && std::isinf(part[0]) && part[0] < 0.0F;
                        if ((live || empty) && std::isfinite(part[record_stride - 1U]) &&
                            part[record_stride - 1U] != guard) continue;
                        checks.fail("partial record row=%zu position=%u head=%u shard=%u max=%g sum=%g last_value=%g",
                                    i, pos, head, shard, part[0], part[1], part[record_stride - 1U]);
                        break;
                    }
                }
            }

            const auto first = i * row_size;
            if (!sharded && layout == cc::PreparedDecodeLanes::legacy) {
                if (!same_rows(ro, lo, i, row_size)) {
                    for (std::size_t col = 0; col < row_size; ++col) {
                        const auto at = first + col;
                        if (std::memcmp(&ro[at], &lo[at], sizeof(float)) == 0) continue;
                        checks.fail("EXACT output row=%zu slot=%u position=%u head=%zu component=%zu got=%a expected=%a",
                                    i, request.slots[i], pos, col / kDim, col % kDim, lo[at], ro[at]);
                        break;
                    }
                }
            } else {
                const float tolerance = planned_pack ? 0.004F : sharded ? 0.002F : 0.00002F;
                float max_error = 0.0F;
                std::size_t worst = 0;
                for (std::size_t col = 0; col < row_size; ++col) {
                    const auto error = std::abs(ro[first + col] - lo[first + col]);
                    if (!std::isfinite(error) || error > max_error) {
                        max_error = error;
                        worst = col;
                    }
                    if (!std::isfinite(error)) break;
                }
                if (!(max_error <= tolerance))
                    checks.fail("output row=%zu slot=%u position=%u head=%zu component=%zu got=%g expected=%g "
                                "max_abs=%g tolerance=%g", i, request.slots[i], pos, worst / kDim, worst % kDim,
                                lo[first + worst], ro[first + worst], max_error, tolerance);
            }
        }
        if (layout != cc::PreparedDecodeLanes::legacy) {
            for (std::size_t pad = request.slots.size() * row_size; pad < lo.size(); ++pad) {
                if (lo[pad] == 0.0F) continue;
                checks.fail("padded output row=%zu component=%zu got=%g expected=0", pad / row_size,
                            pad % row_size, lo[pad]);
                break;
            }
        }
        if (scratch_image[0] != guard || scratch_image[1] != guard ||
            records[scratch_size] != guard || records[scratch_size + 1U] != guard)
            checks.fail("scratch guards floats=%zu got=%g,%g ... %g,%g expected=%g", scratch_size,
                        scratch_image[0], scratch_image[1], records[scratch_size], records[scratch_size + 1U], guard);
        checks.image("K/V image", ref_image.download(), lane_image.download());
        checks.image("convolution history", ref_hist.download(), lane_hist.download());
        const auto actual_flag = lane_fail.download()[0], reference_flag = ref_fail.download()[0];
        if (actual_flag != 0U || reference_flag != 0U)
            checks.fail("finite flags got=%u reference=%u expected=0", actual_flag, reference_flag);
    }
    if (graphs.instantiations() != 1U || graphs.nodes(width) == 0U)
        checks.fail("graph instantiations=%u expected=1 nodes=%zu expected>0", graphs.instantiations(), graphs.nodes(width));
    std::printf("step-lanes graph-%s %s (instantiations %u nodes %zu)\n", name, checks.ok ? "PASS" : "FAIL",
                graphs.instantiations(), graphs.nodes(width));
    return checks.ok;
}

// Two different ragged layouts replay the same store. The empty plane, padding and rows past a
// slot's capacity leave their sentinel bytes intact, even when the backing allocation is longer.
bool tap_graph_case() {
    constexpr unsigned slots = 3U, width = 8U, channels = 8U, stride = 2U * channels, rows = 6U;
    const std::vector<std::uint16_t> pristine(slots * rows * stride, 0xa55aU);
    Device<std::uint16_t> output(pristine);
    Directory directory(1U, slots);
    directory.set(0U, 0U, output.data());
    directory.host[0].capacity = 4U;
    directory.set(0U, 2U, output.data() + 2U * rows * stride);
    directory.host[2].capacity = 3U;
    directory.publish();
    Values values(73U);
    const auto input = values.make<float>(width * channels, 3.0F);
    const Device<float> device_input(input);
    strix::device::native::StreamOwner owner;
    const auto stream = owner.get();
    ex::WidthStepGraphs graphs;
    const auto view = ex::step_lane_view(graphs.block(), directory.device.data(), slots, width);
    const auto store = [&] {
        check(rt::elements(input.size(), rt::StoreLaneBf16Slice{
            device_input.data(), view, 0U, channels, stride, channels}, stream), "tap store");
    };
    const auto run = [&](std::span<const ex::CohortWindow> windows, unsigned active) {
        output.upload(pristine);
        const std::vector<std::uint32_t> tokens(active, 1U);
        const auto block = ex::make_cohort_window_step(windows, tokens, width, slots, rows);
        const bool launched = graphs.try_launch(stream, true, true, block, store);
        check(cudaStreamSynchronize(stream), "tap graph sync");
        return launched;
    };
    auto expected = pristine;
    const auto expect = [&](unsigned slot, unsigned position, unsigned lane) {
        for (unsigned channel = 0; channel < channels; ++channel)
            expected[(slot * rows + position) * stride + channels + channel] =
                strix::attn::cache_rows::encode(input[lane * channels + channel]);
    };
    const ex::CohortWindow first[] = {{0U, 2U, 3U, false}, {1U, 0U, 1U, false}, {2U, 0U, 1U, false}};
    expect(0U, 2U, 0U);
    expect(0U, 3U, 1U);
    expect(2U, 0U, 4U);
    bool ok = run(first, 5U) && output.download() == expected;
    expected = pristine;
    const ex::CohortWindow second[] = {{2U, 2U, 2U, false}, {0U, 1U, 1U, false}};
    expect(2U, 2U, 0U);
    expect(0U, 1U, 2U);
    ok = run(second, 3U) && output.download() == expected && graphs.instantiations() == 1U && ok;
    std::printf("step-lanes tap graph %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// The wide graph fixture exercises descriptor publication and the validity mask only.
__global__ void table_fixture_rows(const ex::CohortTableRow* rows, std::uint64_t* output, std::uint32_t width) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width || (rows[i].flags & ex::step_valid) == 0U) return;
    output[i + 1U] = rows[i].generation + rows[i].position + rows[i].slot + rows[i].token;
}

bool table_graph_case() {
    constexpr auto capacity = ex::kCohortTableMaxRows;
    constexpr std::uint64_t guard = 0xbadbeefULL;
    const std::vector<std::uint64_t> pristine(capacity + 2U, guard);
    Device<std::uint64_t> output(pristine);
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "table graph stream");
    bool ok = true;
    {
        ex::CohortTableGraphs graphs(capacity);
        for (const auto width : {16U, 32U, 64U, 128U, 256U, 512U, capacity}) {
            std::vector<ex::CohortTableRow> rows(width);
            std::vector<std::uint32_t> tokens(width, 5U);
            const auto launch = [&] {
                table_fixture_rows<<<(width + 127U) / 128U, 128U, 0, stream>>>(graphs.block(), output.data(), width);
                check(cudaGetLastError(), "wide table fixture launch");
            };
            const auto before = graphs.instantiations();
            for (std::uint32_t pass = 0; pass < 3U; ++pass) {
                output.upload(pristine);
                const std::uint64_t generations[] = {pass + 1U, pass + 2U};
                const ex::CohortTableWindow windows[] = {
                    {pass % 2U, pass, 0U, 1U, generations[pass % 2U], ex::CohortEpilogue::picks},
                    {1U - pass % 2U, 64U, width - 2U, 2U, generations[1U - pass % 2U], ex::CohortEpilogue::picks}
                };
                const auto header = ex::fill_cohort_table(rows, windows, tokens, generations, 66U);
                const ex::CohortProgramKey key{width, ex::CohortStepClass::verify, ex::CohortEpilogue::picks,
                                               1U, 1U, 1U, pass < 2U ? 1U : 2U};
                const bool submitted = graphs.try_launch(stream, true, true, {header, rows}, launch, key);
                check(cudaStreamSynchronize(stream), "table graph fence");
                auto expected = pristine;
                for (std::size_t i = 0; i < rows.size(); ++i)
                    if ((rows[i].flags & ex::step_valid) != 0U)
                        expected[i + 1U] = rows[i].generation + rows[i].position + rows[i].slot + rows[i].token;
                ok = ok && submitted && output.download() == expected;
            }
            ok = ok && graphs.instantiations() == before + 2U && graphs.nodes(width) != 0U;
        }
        const ex::CohortProgramKey over{capacity + 1U};
        ok = ok && !graphs.try_launch(stream, true, true, {{ex::kCohortTableVersion, capacity + 1U, 1U, 1U}, {}},
                                     [] {}, over);
    }
    check(cudaStreamDestroy(stream), "destroy table graph stream");
    return ok;
}

}  // namespace

bool query_packing_cases(cc::PreparedDecodeLanes layout) {
    // An independent row ahead of a full verify window. The wrapped cache
    // crosses its physical ring edge, and the second panel writes afterward.
    const ex::CohortWindow windows[] = {{0U, 100U, 1U, false}, {2U, 1085U, 8U, true}};
    const bool wrapped = attn_case("query-pack-sliding-unaligned", true, cc::FlashPipe::pad2,
        {0, 2, 2, 2, 2, 2, 2, 2, 2}, {100, 1085, 1086, 1087, 1088, 1089, 1090, 1091, 1092}, 16, 44, windows, layout);
    const std::vector<Request> steps{
        // The left edge leaves shard 0 one row before the right edge enters shard 9.
        {{0, 0, 0, 0, 0, 0, 0, 0}, {1148, 1149, 1150, 1151, 1152, 1153, 1154, 1155},
         {{0, 1148, 8, false}}, {9, 9, 9, 8, 9, 9, 9, 9}},
        // Reuse the capture with two singleton caches and six padded rows.
        {{1, 6}, {217, 4087}, {}, {1, 9}},
        // The narrow panel follows a different singleton and starts on a new slot.
        {{3, 7, 7, 7, 7, 7}, {11, 40, 41, 42, 43, 44}, {{3, 11, 1, false}, {7, 40, 5, false}},
         {1, 1, 1, 1, 1, 1}},
    };
    const bool split = graph_case("query-pack-sliding-split", cc::FlashPipe::pad2, 8, steps, 52, 16, layout, true);
    // The compact plan uses a fixed request bound. Replay the boundary case
    // with one live window, then move it across the physical ring boundary.
    const std::vector<Request> compact{
        {steps.front().slots, steps.front().positions, steps.front().windows},
        {{6, 6, 6, 6, 6, 6, 6, 6}, {1085, 1086, 1087, 1088, 1089, 1090, 1091, 1092}, {{6, 1085, 8, false}}},
        {{1}, {217}, {{1, 217, 1, false}}},
    };
    const bool planned = graph_case("query-pack-sliding-planned-split", cc::FlashPipe::pad2, 16U, compact, 52U,
                                   layout == cc::PreparedDecodeLanes::packed_queries ? 16U : 1U,
                                   layout, true, DecodeGraphPlan::compact);
    return wrapped && split && planned;
}

Request verify_request(unsigned position) {
    Request request;
    request.windows.push_back({0U, position, 8U, false});
    for (unsigned row = 0U; row < 8U; ++row) {
        request.slots.push_back(0U);
        request.positions.push_back(position + row);
    }
    return request;
}

bool long_decode_plan_cases(cc::PreparedDecodeLanes layout) {
    const auto pipe = cc::FlashPipe::pad2;
    const unsigned splits = layout == cc::PreparedDecodeLanes::packed_queries ? 2U : 1U;
    bool ok = true;
    for (const unsigned context : {16384U, 32768U}) {
        const char* full = context == 16384U ? "decode-plan-full-16K" : "decode-plan-full-32K";
        const char* sliding = context == 16384U ? "decode-plan-sliding-16K" : "decode-plan-sliding-32K";
        const auto boundary = verify_request(context - 4U);
        constexpr unsigned ring = kWindow + 64U;
        const auto ring_edge = (1U + context / ring) * ring;
        const bool full_ok = graph_case(full, pipe, 16U, {boundary, verify_request(context + 5U)}, 91U,
                                        splits, layout, false, DecodeGraphPlan::compact, 128U, context + 16U, 1U);
        const bool sliding_ok = graph_case(sliding, pipe, 16U, {boundary, verify_request(ring_edge - 3U)}, 92U,
                                           splits, layout, true, DecodeGraphPlan::compact, 128U, ring_edge + 8U, 1U);
        ok = full_ok && sliding_ok && ok;
    }
    return ok;
}

bool decode_plan_cases(cc::PreparedDecodeLanes layout) {
    const std::vector<Request> full_window{
        {{0, 0, 0, 0, 0, 0, 0, 0}, {2045, 2046, 2047, 2048, 2049, 2050, 2051, 2052}, {{0, 2045, 8, false}}},
        {{1, 1, 1, 1, 1, 1, 1, 1}, {44, 45, 46, 47, 48, 49, 50, 51}, {{1, 44, 8, false}}},
    };
    const std::vector<Request> shortened{
        full_window.front(),
        {{1}, {44}, {{1, 44U, 1U, false}}},
    };
    const std::vector<Request> compact{
        {{0, 2, 2, 2}, {104, 1086, 1087, 1088}, {{0, 104, 1, false}, {2, 1086, 3, false}}},
        {{3, 3, 3, 1}, {2046, 2047, 2048, 131}, {{3, 2046, 3, false}, {1, 131, 1, false}}},
    };
    const std::vector<Request> direct_window{
        {{2, 2, 2}, {1086, 1087, 1088}, {{2, 1086, 3, false}}},
        {{3, 3, 3}, {2046, 2047, 2048}, {{3, 2046, 3, false}}},
    };
    const std::vector<Request> long_full_wave{
        {{0, 2, 2, 2}, {104, 8194, 8195, 8196}, {{0, 104, 1, false}, {2, 8194, 3, false}}},
    };
    std::vector<Request> eight(2U);
    for (unsigned step = 0U; step < eight.size(); ++step) {
        for (unsigned req = 0U; req < 8U; ++req) {
            const auto slot = (req + step) % 8U;
            const auto pos = req == 0U ? 37U + 17U * step : 2015U + 3U * req + 16U * step;
            eight[step].windows.push_back({slot, pos, 3U, false});
            for (unsigned row = 0U; row < 3U; ++row) {
                eight[step].slots.push_back(slot);
                eight[step].positions.push_back(pos + row);
            }
        }
    }
    const auto pipe = cc::FlashPipe::pad2;
    const unsigned splits = layout == cc::PreparedDecodeLanes::packed_queries ? 16U : 1U;
    const bool c1 = graph_case("decode-plan-C1", pipe, 8U, full_window, 81U, splits, layout, false,
                               DecodeGraphPlan::full_window);
    const bool shortened_c1 = graph_case("decode-plan-C1-shortened", pipe, 8U, shortened, 82U, splits, layout, false,
                                         DecodeGraphPlan::compact);
    const bool c8 = graph_case("decode-plan-C8", pipe, 32U, eight, 17U, splits, layout, false,
                               DecodeGraphPlan::four_rows);
    const bool direct = graph_case("decode-plan-direct-bf16", pipe, 8U, direct_window, 73U, 1U, layout, true,
                                   DecodeGraphPlan::compact);
    const bool full_wave = layout != cc::PreparedDecodeLanes::packed_queries ||
        graph_case("decode-plan-full-wave", pipe, 8U, compact, 73U, 16U, layout, true, DecodeGraphPlan::four_rows, 16U);
    const bool long_split = layout != cc::PreparedDecodeLanes::packed_queries ||
        graph_case("decode-plan-long-full-wave", pipe, 8U, long_full_wave, 74U, 2U, layout, false,
                   DecodeGraphPlan::compact, 16U, 8256U);
    const bool long_context = long_decode_plan_cases(layout);
    return c1 && shortened_c1 && c8 && direct && full_wave && long_split && long_context;
}

// Nine requests cross the eager argument block's 16 rows. Its one-request
// tail must use the same short-context band as the full visit.
bool eager_decode_band() {
    using strix::attn::DecodePlanReason;
    using strix::attn::lanes::PreparedBf16Lane;
    constexpr unsigned requests = 9U;
    std::uint16_t keys[requests]{}, values[requests]{};
    PreparedBf16Lane lanes[2U * requests]{};
    for (unsigned i = 0U; i < requests; ++i) {
        lanes[2U * i] = {&keys[i], &values[i], 2048U, 32768U, 0U};
        lanes[2U * i + 1U] = {&keys[i], &values[i], 2049U, 32768U, 0U};
    }
    const cc::AttentionDims dims{kHeads, kKvHeads, kDim, 1.0F, 32768U};
    const cc::PreparedBf16Flash shape{nullptr, nullptr, kExtent, 0U, false};
    constexpr auto packed = cc::PreparedDecodeLanes::packed_queries;
    const auto visit = cc::lanes_detail::plan_prepared_bf16_lanes(dims, shape, lanes, packed, 188U);
    const auto tail = cc::lanes_detail::plan_prepared_bf16_lanes(dims, shape, {lanes + 16U, 2U}, packed, 188U);
    const auto full_wave = cc::lanes_detail::plan_prepared_bf16_lanes(dims, shape, lanes, packed, 72U);
    const bool ok = visit.reason == DecodePlanReason::width_band && visit.tiles == requests && visit.matrix_rows == 0U &&
                    tail.reason == DecodePlanReason::packed && tail.splits == 1U && tail.matrix_rows == 16U &&
                    full_wave.reason == DecodePlanReason::full_wave && full_wave.matrix_rows == 0U;
    std::printf("step-lanes eager-decode-band %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

// A moving probe with independent short neighbours. The reference cache is
// preseeded at the probe's append positions so a packed verify and a series of
// solo appends both read the same prefix. All other cache rows are nonuniform.
class RowSplitProbe {
public:
    static constexpr unsigned max_width = 64U, context = 32784U;
    static constexpr unsigned heads = 3U, dim = 128U, extent = 128U;
    static constexpr unsigned query_width = heads * dim;
    static constexpr std::array positions{0U, 507U, 509U, 1019U, 2044U, 2080U, 16381U, 32765U, 1085U};
    using Lane = strix::attn::lanes::PreparedBf16Lane;

    explicit RowSplitProbe(unsigned window)
        : window_(window), slots_(window != 0U ? 1088U : context), dir_(2U, max_width),
          q_(repeat(heads * dim, 11U, 0.8F)), k_(repeat(dim, 12U, 0.8F)), v_(repeat(dim, 13U, 1.0F)),
          bias_(repeat(heads * extent, 14U, 0.4F)), sinks_(repeat(heads, 15U, 2.0F)),
          output_(max_width * query_width), scratch_(scratch_size + 4U), failure_(1U), scalar_position_(1U) {
        check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "row-split create stream");
        Values values(329U);
        const auto key = Values(12U).make<__nv_bfloat16>(dim, 0.8F);
        const auto val = Values(13U).make<__nv_bfloat16>(dim, 1.0F);
        for (unsigned slot = 0U; slot < max_width; ++slot) {
            keys_[slot] = std::make_unique<Device<__nv_bfloat16>>(std::size_t{slots_} * dim);
            values_[slot] = std::make_unique<Device<__nv_bfloat16>>(std::size_t{slots_} * dim);
            const unsigned rows = slot == 0U ? slots_ : 96U;
            auto seed = [&](auto* dst, const auto& append_value) {
                auto cache = values.make<__nv_bfloat16>(rows * dim, 0.9F);
                if (slot == 0U) {
                    for (unsigned start : positions)
                        for (unsigned row = 0U; row < 8U; ++row)
                            std::copy(append_value.begin(), append_value.end(), cache.data() + ((start + row) % slots_) * dim);
                }
                check(cudaMemcpy(dst, cache.data(), cache.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "row-split seed cache");
            };
            seed(keys_[slot]->data(), key);
            seed(values_[slot]->data(), val);
        }
        scratch_.upload(std::vector<float>(scratch_size + 4U, -1234.0F));
        failure_.upload({0U});
    }

    ~RowSplitProbe() { (void)cudaStreamDestroy(stream_); }

    bool run(bool smoke) {
        using Layout = cc::PreparedDecodeLanes;
        constexpr std::array layouts{Layout::four_rows, Layout::packed_queries};
        const cc::AttentionDims dims{heads, 1U, dim, 0.09F, slots_};
        const cc::PreparedBf16Flash shape{nullptr, nullptr, extent, window_, window_ != 0U};
        const cc::PreparedBf16LaneImages images{q_.data(), k_.data(), v_.data(), bias_.data(), sinks_.data(), output_.data()};
        const std::span<float> workspace{scratch_.data() + 2U, scratch_size};
        const auto poison = [&] {
            check(cudaMemsetAsync(workspace.data(), 0xff, workspace.size_bytes(), stream_), "row-split poison records");
            check(cudaMemsetAsync(images.out, 0xff, max_width * query_width * sizeof(float), stream_), "row-split poison output");
        };
        const auto eager = [&](std::span<const Lane> lanes, Layout layout, const unsigned* device_position = nullptr) {
            poison();
            check(cc::append_attention_prepared_bf16_lanes(dims, shape, images, lanes, stream_, cc::FlashPipe::pad2,
                failure_.data(), layout, 0U, {workspace, device_position}), "row-split eager");
        };
        const auto finish = [&] {
            check(cudaStreamSynchronize(stream_), "row-split finish");
            return output_.download();
        };
        const auto capture = [&](const auto& work) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t executable = nullptr;
            check(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal), "row-split begin capture");
            work();
            check(cudaStreamEndCapture(stream_, &graph), "row-split end capture");
            check(cudaGraphInstantiate(&executable, graph, 0U), "row-split instantiate");
            check(cudaGraphDestroy(graph), "row-split destroy capture");
            return executable;
        };
        std::array<std::array<std::vector<float>, 8>, positions.size()> solo;
        bool ok = true;
        for (unsigned p = 0U; p < positions.size(); ++p) {
            for (unsigned row = 0U; row < solo[p].size(); ++row) {
                const auto lane = cache_lane(0U, positions[p] + row);
                eager(std::span(&lane, 1U), layouts.front());
                auto ref = finish();
                ref.resize(query_width);
                auto ordered = shape;
                ordered.relative_bias = images.relative_bias;
                ordered.sinks = images.sinks;
                check(cc::append_attention_prepared_bf16(dims, ordered, images.q, images.k, images.v,
                    keys_[0]->data(), values_[0]->data(), lane.first_position, 1U, images.out, stream_,
                    cc::FlashPipe::pad2, failure_.data()), "row-split ordered reference");
                const auto exact = finish();
                for (unsigned i = 0; i < query_width; ++i)
                    if (!std::isfinite(ref[i]) || !std::isfinite(exact[i]) || std::abs(ref[i] - exact[i]) > 0.004F) ok = false;
                solo[p][row] = std::move(ref);
            }
        }
        if (!ok) std::fprintf(stderr, "row-split ordered reference tolerance failed window=%u\n", window_);
        const auto check_probe = [&](const std::vector<float>& result, unsigned width, unsigned first, unsigned p,
                                     unsigned rows, const char* path) {
            for (unsigned i = 0U; i < rows; ++i) {
                const auto* got = result.data() + (first + i) * query_width;
                const auto& expected = solo[p][i];
                if (std::memcmp(got, expected.data(), query_width * sizeof(float)) == 0) continue;
                const auto [a, b] = std::mismatch(got, got + query_width, expected.data(), [](float x, float y) {
                    return std::memcmp(&x, &y, sizeof(float)) == 0;
                });
                std::fprintf(stderr, "row-split %s width=%u slot=%u window=%u position=%u rows=%u col=%td got=%a expected=%a\n",
                             path, width, first, window_, positions[p] + i, rows, a - got, *a, *b);
                ok = false;
                break;
            }
        };
        const auto placeholder = cache_lane(0U, 0U);
        const auto scalar = capture([&] { eager(std::span(&placeholder, 1U), layouts.back(), scalar_position_.data()); });
        for (unsigned p = 0U; p < positions.size(); ++p) {
            scalar_position_.upload({positions[p]});
            check(cudaGraphLaunch(scalar, stream_), "row-split replay scalar position");
            check_probe(finish(), 1U, 0U, p, 1U, "scalar-replay");
        }
        check(cudaGraphExecDestroy(scalar), "row-split destroy scalar graph");

        unsigned cases = 0U;
        for (unsigned width = 1U; width <= max_width && ok; ++width) {
            if (smoke && width != 1U && width != 8U && width != 64U) continue;
            const cc::PreparedBf16StepLanes step{dir_.lanes(width), {0U, 0U}, {1U, 0U}, slots_, window_ != 0U,
                                                 {workspace, 1U}};
            const auto graph = [&](Layout layout) {
                return capture([&] {
                    check(cc::append_attention_prepared_bf16_step_lanes(dims, shape, images, step, stream_,
                        cc::FlashPipe::pad2, failure_.data(), layout, {.row_split = true}), "row-split graph");
                });
            };
            const std::array graphs{graph(layouts[0]), graph(layouts[1])};
            const auto compare = [&](unsigned first, unsigned p, unsigned rows, unsigned active) {
                // Move both the packed row and the live slot, including replays at a different frontier.
                for (unsigned slot = 0U; slot < max_width; ++slot) {
                    const unsigned cache = slot == first ? 0U : slot == 0U ? first : slot;
                    dir_.set(0U, slot, keys_[cache]->data());
                    dir_.set(1U, slot, values_[cache]->data());
                }
                dir_.publish();
                std::vector<ex::CohortWindow> windows;
                std::vector<Lane> lanes;
                for (unsigned row = 0U, slot = 0U; row < active; ++slot) {
                    const bool probe = row == first;
                    const unsigned cursor = probe ? positions[p] : 43U + slot % 31U;
                    const unsigned count = probe ? rows : 1U;
                    // Before the probe, row and slot have the same index.
                    windows.push_back({slot, cursor, count, false});
                    for (unsigned i = 0U; i < count; ++i)
                        lanes.push_back(cache_lane(probe ? 0U : slot == 0U ? first : slot, cursor + i));
                    row += count;
                }
                const std::vector<unsigned> tokens(active, 7U);
                dir_.upload_step(ex::make_cohort_window_step(windows, tokens, width, max_width, context));
                for (unsigned layout = 0U; layout < layouts.size(); ++layout) {
                    eager(lanes, layouts[layout]);
                    check_probe(finish(), width, first, p, rows, layout ? "eager-packed" : "eager-single");
                    poison();
                    check(cudaGraphLaunch(graphs[layout], stream_), "row-split replay lanes");
                    const auto result = finish();
                    check_probe(result, width, first, p, rows, layout ? "graph-packed" : "graph-single");
                    for (unsigned i = active * query_width; i < width * query_width; ++i)
                        if (result[i] != 0.0F) ok = false;
                }
                ++cases;
            };
            // Every slot of every width receives the same singleton row. Also
            // rotate boundary positions, and exercise each verify depth at
            // every anchor, with the window beginning at both edges of the pass.
            for (unsigned first = 0U; first < width && ok; ++first) {
                if (smoke && first != 0U && first != width - 1U) continue;
                compare(first, 4U, 1U, width);
                compare(first, (first + width) % static_cast<unsigned>(positions.size()), 1U, width);
            }
            if (width == 1U || width == 8U || width == 16U || width == 32U || width == 64U) {
                for (unsigned rows = 1U; rows <= std::min(width, 8U) && ok; ++rows) {
                    for (unsigned p = 0U; p < positions.size() && ok; ++p) {
                        compare(0U, p, rows, rows);        // shortened replay, including padding
                        compare(width - rows, p, rows, width);
                        if (width >= 32U) compare(width / 2U - 1U, p, rows, width);
                    }
                }
            }
            for (auto exec : graphs) check(cudaGraphExecDestroy(exec), "row-split destroy lane graph");
        }
        const auto scratch = scratch_.download();
        ok = ok && scratch[0] == -1234.0F && scratch[1] == -1234.0F && scratch[scratch_size + 2U] == -1234.0F &&
             scratch[scratch_size + 3U] == -1234.0F && failure_.download()[0] == 0U;
        std::printf("step-lanes row-split %s window=%u matrix=%s cases=%u\n", ok ? "PASS" : "FAIL", window_,
                    smoke ? "smoke" : "all-widths", cases);
        return ok;
    }

private:
    static constexpr auto scratch_size = strix::attn::DecodeRowSplit::workspace_floats(13U, 16U, heads, dim);

    static std::vector<float> repeat(unsigned cols, unsigned seed, float scale) {
        const auto row = Values(seed).make<float>(cols, scale);
        std::vector<float> image;
        image.reserve(cols * max_width);
        for (unsigned i = 0U; i < max_width; ++i) image.insert(image.end(), row.begin(), row.end());
        return image;
    }
    [[nodiscard]] Lane cache_lane(unsigned slot, unsigned position) const {
        return {reinterpret_cast<std::uint16_t*>(keys_[slot]->data()), reinterpret_cast<std::uint16_t*>(values_[slot]->data()),
                position, slots_, unsigned{window_ != 0U}};
    }

    unsigned window_, slots_;
    Directory dir_;
    std::array<std::unique_ptr<Device<__nv_bfloat16>>, max_width> keys_, values_;
    Device<float> q_, k_, v_, bias_, sinks_, output_, scratch_;
    Device<unsigned> failure_, scalar_position_;
    cudaStream_t stream_ = nullptr;
};

bool row_split_probe(bool smoke) {
    const bool linear = RowSplitProbe(0U).run(smoke);
    const bool ring = RowSplitProbe(1024U).run(smoke);
    return linear && ring;
}

// Compare the native fixed row reduction over padded M512 and M1. Replay
// after rejected suffixes, moving the records between rows and slot orders.
template <bool Paged>
bool wide_row_split() {
    namespace gpu = strix::device::native;
    constexpr unsigned width = 512U, slots = 64U, context = 2080U;
    namespace kv_rows = strix::attn::kv_grouped_rows;
    constexpr unsigned heads = Paged ? 6U : 3U, kv_heads = Paged ? 2U : 1U, dim = 128U;
    constexpr unsigned q_width = heads * dim, kv_width = kv_heads * dim, bias_extent = 64U;
    constexpr unsigned page_rows = kv_rows::prefix_page_rows;
    constexpr unsigned page_count = (context + page_rows - 1U) / page_rows;
    constexpr auto plane_elements = std::size_t{page_rows} * kv_width;
    constexpr auto cache_rows = Paged ? 2U * page_count * plane_elements : std::size_t{context} * kv_width;
    using Lane = strix::attn::lanes::PreparedBf16Lane;
    gpu::StreamOwner stream;
    Directory directory(2U, slots);
    Values values(7301U);
    const auto seed_keys = values.make<__nv_bfloat16>(slots * cache_rows, 0.9F);
    const auto seed_values = values.make<__nv_bfloat16>(Paged ? 1U : slots * cache_rows, 1.1F);
    Device<__nv_bfloat16> keys(seed_keys), vals(seed_values), solo_keys(seed_keys), solo_vals(seed_values);
    Device<std::uintptr_t> pages(Paged ? slots * page_count : 1U), solo_pages(Paged ? slots * page_count : 1U);
    if constexpr (Paged) {
        std::vector<std::uintptr_t> host_pages(slots * page_count), host_solo(host_pages.size());
        for (unsigned slot = 0U; slot < slots; ++slot) {
            directory.set(0U, slot, pages.data() + slot * page_count);
            for (unsigned page = 0U; page < page_count; ++page) {
                // Both images have the same non-affine table, including a page boundary inside a K7 window.
                const auto physical = (page * 7U + 3U) % page_count;
                const auto offset = slot * cache_rows + physical * 2U * plane_elements;
                host_pages[slot * page_count + page] = reinterpret_cast<std::uintptr_t>(keys.data() + offset);
                host_solo[slot * page_count + page] = reinterpret_cast<std::uintptr_t>(solo_keys.data() + offset);
            }
        }
        pages.upload(host_pages);
        solo_pages.upload(host_solo);
    } else {
        for (unsigned slot = 0U; slot < slots; ++slot) {
            directory.set(0U, slot, keys.data() + slot * cache_rows);
            directory.set(1U, slot, vals.data() + slot * cache_rows);
        }
    }
    directory.publish();
    Device<float> q(values.make<float>(width * q_width, 1.0F)),
        k(values.make<float>(width * kv_width, 0.9F)), v(values.make<float>(width * kv_width, 0.8F)),
        bias(values.make<float>(width * heads * bias_extent, 0.5F)), sinks(values.make<float>(width * heads, 1.5F)),
        out(width * q_width), solo(width * q_width);
    // Fused output gate on the row-split merge (contiguous step lanes): logits spanning the sigmoid range, a
    // poisoned destination, and the separate gate kernel over the same attended rows as the bitwise reference.
    std::vector<float> gate_host(std::size_t{width} * q_width);
    for (std::size_t i = 0; i < gate_host.size(); ++i)
        gate_host[i] = static_cast<float>(static_cast<int>((i * 2654435761U + 7301U) % 4001U) - 2000) * 0.006F;
    const Device<float> gate_logits(gate_host);
    Device<float> fused_gated(width * q_width), separate_gated(width * q_width);
    bool used_gate = false, gate_ok = true;
    Device<unsigned> failure(std::vector<unsigned>{0U});
    constexpr auto partials = strix::attn::DecodeRowSplit::workspace_floats(64U,
        strix::attn::DecodeRowSplit::capacity(context), heads, dim);
    Device<float> scratch(partials);
    const std::span<float> work{scratch.data(), partials};
    const cc::AttentionDims dims{heads, kv_heads, dim, 0.09F, context};
    const cc::PreparedBf16Flash shape{nullptr, nullptr, bias_extent, 0U, false};
    const cc::PreparedBf16LaneImages images{q.data(), k.data(), v.data(), bias.data(), sinks.data(), out.data()};
    const cc::PreparedBf16StepLanes step{directory.lanes(width), {0U, 0U}, {1U, 0U}, context, false, {work, 1U}};
    const kv_rows::Pages geometry{nullptr, 0U, plane_elements * sizeof(__nv_bfloat16), {}, page_rows};
    const strix::attn::PagedStepLanes paged_step{directory.lanes(width), {0U, 0U}, geometry, 0U, width};
    const auto capture = [&] {
        if constexpr (Paged)
            check(cc::append_attention_prepared_paged_step_lanes(dims, shape, images, paged_step,
                strix::kv::Form::bf16, stream.get(), failure.data(), {work, true}), "M512 paged row-split append");
        else
            check(cc::append_attention_prepared_bf16_step_lanes(dims, shape, images, step, stream.get(),
                cc::FlashPipe::pad2, failure.data(), cc::PreparedDecodeLanes::packed_queries,
                {.row_split = true, .gate_logits = gate_logits.data(), .gated_output = fused_gated.data()}, nullptr,
                false, &used_gate), "M512 row-split append");
    };
    std::array<unsigned, slots> position{};
    for (unsigned slot = 0U; slot < slots; ++slot) position[slot] = slot % 2U ? 2039U + slot % 5U : 12U + slot % 7U;
    gpu::BasicStepGraph<> graph;
    unsigned turn = 0U;
    for (unsigned live : {64U, 63U, 40U}) {
        std::vector<ex::CohortWindow> windows;
        unsigned active = 0U;
        for (unsigned lane = 0U; lane < live; ++lane) {
            const auto slot = (lane * 17U + turn * 13U) % slots;
            const auto count = turn == 0U || lane % 5U != 0U ? 8U : 1U + slot % 7U;
            windows.push_back({slot, position[slot], count, false});
            active += count;
        }
        const std::vector<unsigned> tokens(active, 7U);
        directory.upload_step(ex::make_cohort_window_step(windows, tokens, width, slots, context));
        check(cudaMemsetAsync(out.data(), 0xff, width * q_width * sizeof(float), stream.get()), "poison M512 output");
        check(cudaMemsetAsync(fused_gated.data(), 0xff, width * q_width * sizeof(float), stream.get()), "poison gate");
        if (!graph.try_launch_resident(stream.get(), width, capture, width)) return false;
        unsigned row = 0U;
        for (const auto& window : windows) {
            const auto slot = window.slot;
            auto slot_pages = geometry;
            if constexpr (Paged) slot_pages.blocks = solo_pages.data() + slot * page_count;
            for (unsigned i = 0U; i < window.rows; ++i, ++row) {
                const cc::PreparedBf16LaneImages one{q.data() + row * q_width, k.data() + row * kv_width,
                    v.data() + row * kv_width, bias.data() + row * heads * bias_extent, sinks.data() + row * heads,
                    solo.data() + row * q_width};
                if constexpr (Paged) {
                    const kv_rows::Lane lane{slot_pages, window.position + i};
                    const std::array host_lane{lane};
                    check(cc::append_attention_prepared_paged_lanes(dims, shape, one, host_lane, strix::kv::Form::bf16,
                        stream.get(), failure.data(), {},
                        {}, {work, true}), "M1 paged row-split append");
                } else {
                    auto* key = reinterpret_cast<std::uint16_t*>(solo_keys.data() + slot * cache_rows);
                    auto* value = reinterpret_cast<std::uint16_t*>(solo_vals.data() + slot * cache_rows);
                    const Lane lane{key, value, window.position + i, context, 0U};
                    check(cc::append_attention_prepared_bf16_lanes(dims, shape, one, std::span(&lane, 1U), stream.get(),
                        cc::FlashPipe::pad2, failure.data(), cc::PreparedDecodeLanes::four_rows, 0U, {work, nullptr}),
                        "M1 row-split append");
                }
            }
            // The next pass overwrites the rejected suffix before using it.
            position[slot] += std::min(window.rows, 1U + slot % 2U);
        }
        gpu::synchronize(stream.get());
        if constexpr (!Paged) {
            separate_output_gate<<<width * q_width / 256U, 256U, 0, stream.get()>>>(out.data(), gate_logits.data(),
                separate_gated.data(), std::size_t{width} * q_width);
            check(cudaGetLastError(), "separate gate");
            gpu::synchronize(stream.get());
            const bool same = used_gate && same_bytes(fused_gated.download(), separate_gated.download());
            std::printf("step-lanes fused-gate-row-split live=%u used=%u %s\n", live, unsigned{used_gate},
                        same ? "PASS" : "FAIL");
            gate_ok = gate_ok && same;
        }
        const auto actual = out.download();
        const auto reference = solo.download();
        if (failure.download().front() != 0U ||
            std::memcmp(actual.data(), reference.data(), active * q_width * sizeof(float)) != 0 ||
            !std::ranges::all_of(std::span(actual).subspan(active * q_width), [](float value) { return value == 0.0F; }))
            return false;
        ++turn;
    }
    const bool pass = gate_ok && graph.instantiations() == 1U && graph.submissions().launches == 3U &&
        same_bytes(keys.download(), solo_keys.download()) && same_bytes(vals.download(), solo_vals.download());
    std::printf("M512 vs M1 %s row-split attention and cache bytes %s, C64/C63/C40\n",
                Paged ? "paged BF16 GQA" : "contiguous BF16", pass ? "PASS" : "FAIL");
    return pass;
}

// One paged K or V row of the scaled FP8 form (kv-e4m3-e8m0-g32-token-rows-v1) from `values`, and its decoded BF16 row
// (the values the row split's tile loader reads). E8M0 scales 2^-1, 2^0 or 2^1 per 32 columns; codes are the E4M3 cast
// of value / scale (finite: the cast saturates).
template <class Row>
void make_fp8_row(Values& values, const Row& layout, float amplitude, std::uint8_t* row, __nv_bfloat16* decoded) {
    namespace kv_rows = strix::attn::kv_grouped_rows;
    for (unsigned head = 0U; head < layout.heads; ++head) {
        auto* const codes = layout.codes(row, head);
        auto* const scales = layout.scales(row, head);
        for (unsigned group = 0U; group < layout.dim / Row::group; ++group) {
            const auto bias = static_cast<int>(std::lround(values.next(1.0F)));
            scales[group] = static_cast<std::uint8_t>(127 + bias);
            const float scale = std::ldexp(1.0F, bias);
            for (unsigned c = group * Row::group; c < (group + 1U) * Row::group; ++c) {
                codes[c] = kv_rows::Fp8Unit::encode(values.next(amplitude) / scale);
                const std::uint16_t bits = kv_rows::Fp8::decode(codes[c], scales[group]);
                std::memcpy(static_cast<void*>(decoded + std::size_t{head} * layout.dim + c), &bits, sizeof(bits));
            }
        }
    }
}

// The decoded BF16 row of one stored FP8 row (the device reader's values).
template <class Row>
void decode_fp8_row(const Row& layout, const std::uint8_t* row, __nv_bfloat16* decoded) {
    namespace kv_rows = strix::attn::kv_grouped_rows;
    for (unsigned head = 0U; head < layout.heads; ++head)
        for (unsigned c = 0U; c < layout.dim; ++c) {
            const std::uint16_t bits = kv_rows::Fp8::decode(layout.codes(row, head)[c], layout.scales(row, head)[c / Row::group]);
            std::memcpy(static_cast<void*>(decoded + std::size_t{head} * layout.dim + c), &bits, sizeof(bits));
        }
}

// C1 verify window (one request, 4 rows) at the Mini GQA shape (24 query / 8 KV heads, D128): the paged row split
// equals the contiguous BF16 row split bit for bit on the same K/V values (same kernel body, GQA-packed tiles, merge;
// only the tile loader resolves pages). Sliding window 1024 on a ring (contexts 300 and 1100, the latter wraps the
// ring) and one full-attention case; unpacked and packed rows. The pages are permuted (non-affine table). Paged FP8
// (E4M3 + E8M0 / 32): the contiguous cache holds the decoded BF16 values of the same rows, so the claim is that the
// FP8 piece reader feeds the BF16 tile exactly the values the BF16 cache holds. FP8 uses the served page width
// (page_rows_for: 128 rows) and runs a second arm where the paged FP8 writer stores the window's 4 rows first
// (kv_written = false); the contiguous cache then takes the decoded bytes the writer left in the pages.
template <strix::kv::Form Form>
bool paged_c1() {
    namespace kv_rows = strix::attn::kv_grouped_rows;
    using Split = strix::attn::DecodeRowSplit;
    constexpr bool fp8 = Form == strix::kv::Form::e4m3_e8m0_g32;
    static_assert(fp8 || Form == strix::kv::Form::bf16);
    constexpr unsigned width = 4U, heads = 24U, kv_heads = 8U, dim = 128U, bias_extent = 64U, context = 4096U;
    constexpr unsigned q_width = heads * dim, kv_width = kv_heads * dim, page_rows =
        fp8 ? kv_rows::page_rows_for(Form) : kv_rows::prefix_page_rows;
    constexpr kv_rows::Row<Form> row_layout{kv_heads, dim};
    constexpr std::size_t row_bytes = row_layout.bytes();
    constexpr auto plane_bytes = std::size_t{page_rows} * row_bytes;
    static_assert(fp8 || row_bytes == std::size_t{kv_width} * sizeof(__nv_bfloat16));
    struct Case { unsigned position, window, slots; };
    constexpr std::array cases{Case{300U, 1024U, 1056U}, Case{1100U, 1024U, 1056U}, Case{1100U, 0U, 1152U}};
    strix::device::native::StreamOwner stream;
    bool ok = true;
    for (const auto& c : cases) {
        const bool wrapped = c.window != 0U;
        const unsigned page_count = (c.slots + page_rows - 1U) / page_rows;
        Values values(9157U + c.position + c.window);
        std::vector<__nv_bfloat16> keys, vals;
        std::vector<std::uint8_t> key_rows, value_rows;
        if constexpr (fp8) {
            keys.resize(std::size_t{c.slots} * kv_width);
            vals.resize(keys.size());
            key_rows.resize(std::size_t{c.slots} * row_bytes);
            value_rows.resize(key_rows.size());
            for (unsigned slot = 0U; slot < c.slots; ++slot) {
                make_fp8_row(values, row_layout, 0.9F, key_rows.data() + slot * row_bytes, keys.data() + slot * kv_width);
                make_fp8_row(values, row_layout, 1.1F, value_rows.data() + slot * row_bytes, vals.data() + slot * kv_width);
            }
        } else {
            keys = values.make<__nv_bfloat16>(std::size_t{c.slots} * kv_width, 0.9F);
            vals = values.make<__nv_bfloat16>(std::size_t{c.slots} * kv_width, 1.1F);
            const auto bytes = [](const std::vector<__nv_bfloat16>& rows) {
                std::vector<std::uint8_t> out(rows.size() * sizeof(__nv_bfloat16));
                std::memcpy(out.data(), rows.data(), out.size());
                return out;
            };
            key_rows = bytes(keys);
            value_rows = bytes(vals);
        }
        std::vector<std::uint8_t> paged(std::size_t{page_count} * 2U * plane_bytes, 0U);
        const auto physical = [&](unsigned page) { return (page * 7U + 3U) % page_count; };
        for (unsigned slot = 0U; slot < c.slots; ++slot) {
            const auto base = physical(slot / page_rows) * 2U * plane_bytes + std::size_t{slot % page_rows} * row_bytes;
            std::copy_n(key_rows.begin() + std::size_t{slot} * row_bytes, row_bytes, paged.begin() + base);
            std::copy_n(value_rows.begin() + std::size_t{slot} * row_bytes, row_bytes, paged.begin() + base + plane_bytes);
        }
        Device<__nv_bfloat16> key_cache(keys), value_cache(vals);
        Device<std::uint8_t> page_storage(paged);
        std::vector<std::uintptr_t> table(page_count);
        for (unsigned page = 0U; page < page_count; ++page)
            table[page] = reinterpret_cast<std::uintptr_t>(page_storage.data() + physical(page) * 2U * plane_bytes);
        Device<std::uintptr_t> page_table(table);
        Directory contiguous(2U, 1U), paged_directory(1U, 1U);
        contiguous.set(0U, 0U, key_cache.data());
        contiguous.set(1U, 0U, value_cache.data());
        paged_directory.set(0U, 0U, page_table.data());
        contiguous.publish();
        paged_directory.publish();
        const std::array windows{ex::CohortWindow{0U, c.position, width, false}};
        const std::vector<unsigned> tokens(width, 7U);
        const auto step = ex::make_cohort_window_step(windows, tokens, width, 1U, context);
        contiguous.upload_step(step);
        paged_directory.upload_step(step);
        Device<float> q(values.make<float>(width * q_width, 1.0F)), k(values.make<float>(width * kv_width, 0.9F)),
            v(values.make<float>(width * kv_width, 0.8F)), bias(values.make<float>(width * heads * bias_extent, 0.5F)),
            sinks(values.make<float>(width * heads, 1.5F)), out_contiguous(width * q_width), out_paged(width * q_width);
        constexpr auto partials = Split::workspace_floats(8U, Split::max_splits, heads, dim);
        Device<float> scratch(partials);
        Device<unsigned> failure(std::vector<unsigned>{0U});
        const std::span<float> work{scratch.data(), partials};
        const cc::AttentionDims dims{heads, kv_heads, dim, 0.09F, c.slots};
        const cc::PreparedBf16Flash shape{nullptr, nullptr, bias_extent, c.window, wrapped};
        const kv_rows::Pages geometry{nullptr, 0U, plane_bytes, {}, page_rows};
        const strix::attn::PagedStepLanes paged_step{paged_directory.lanes(width), {0U, 0U}, geometry, 0U, width};
        const cc::PreparedBf16StepLanes contiguous_step{contiguous.lanes(width), {0U, 0U}, {1U, 0U}, c.slots,
                                                        wrapped ? 1U : 0U, {work, 1U}};
        for (const bool written : {true, false}) {
          if (!written && !fp8) continue;
          for (const bool pack : {false, true}) {
            const auto layout = pack ? cc::PreparedDecodeLanes::packed_queries : cc::PreparedDecodeLanes::four_rows;
            for (auto* out : {&out_contiguous, &out_paged})
                check(cudaMemsetAsync(out->data(), 0xff, width * q_width * sizeof(float), stream.get()), "poison C1 output");
            // written: the K/V rows of the window are already in both caches (kv_written), the claim is the attention
            // read. Otherwise the paged writer stores them first and the contiguous cache takes their decoded bytes.
            const cc::PreparedBf16LaneImages paged_images{q.data(), k.data(), v.data(), bias.data(), sinks.data(),
                                                          out_paged.data()};
            check(cc::append_attention_prepared_paged_step_lanes(dims, shape, paged_images, paged_step,
                Form, stream.get(), failure.data(), {work, pack}, written), "C1 paged row split");
            if constexpr (fp8) {
                if (!written) {
                    check(cudaStreamSynchronize(stream.get()), "C1 paged write");
                    const auto stored = page_storage.download();
                    for (unsigned slot = 0U; slot < c.slots; ++slot) {
                        const auto base = physical(slot / page_rows) * 2U * plane_bytes + std::size_t{slot % page_rows} * row_bytes;
                        decode_fp8_row(row_layout, stored.data() + base, keys.data() + std::size_t{slot} * kv_width);
                        decode_fp8_row(row_layout, stored.data() + base + plane_bytes, vals.data() + std::size_t{slot} * kv_width);
                    }
                    key_cache.upload(keys);
                    value_cache.upload(vals);
                }
            }
            const cc::PreparedBf16LaneImages contiguous_images{q.data(), k.data(), v.data(), bias.data(), sinks.data(),
                                                               out_contiguous.data()};
            check(cc::append_attention_prepared_bf16_step_lanes(dims, shape, contiguous_images, contiguous_step,
                stream.get(), cc::FlashPipe::pad2, failure.data(), layout, {.row_split = true}, nullptr, true),
                "C1 contiguous row split");
            check(cudaStreamSynchronize(stream.get()), "C1 finish");
            const auto a = out_contiguous.download(), b = out_paged.download();
            const bool finite = std::ranges::all_of(a, [](float x) { return std::isfinite(x); });
            const bool same = failure.download().front() == 0U && finite && same_bytes(a, b);
            if (!same) std::fprintf(stderr, "C1 paged %s != contiguous position=%u window=%u pack=%d written=%d\n",
                                    fp8 ? "FP8" : "BF16", c.position, c.window, static_cast<int>(pack),
                                    static_cast<int>(written));
            ok = ok && same;
          }
        }
    }
    std::printf("C1 paged %s row split == contiguous BF16 row split (4 rows, GQA 24/8, ctx 300/1100, window 1024 and full) %s\n",
                fp8 ? "FP8 (E4M3 + E8M0/32, pre-written and writer arms)" : "BF16", ok ? "PASS" : "FAIL");
    return ok;
}

// Paged BF16 row split with the verify rows of one request packed into one tile (tokens x GQA 3 in M, each K/V tile
// loaded once per request, KV head and shard) == the same launch with one row per tile, bit for bit, per row. The
// served wide shapes: C8 (8 rows per request) and C64 (4 rows per request), a window-1024 ring and a full layer,
// contexts near 300 and 1100. Request positions step by 13 mod 64, so some runs cross a 64-key block edge and split.
// Each request reads its own permuted page table over one shared K/V image.
bool row_split_pack(unsigned timed_context = 0U, const char* output = nullptr, const char* timing_arm = nullptr) {
    namespace kv_rows = strix::attn::kv_grouped_rows;
    using Split = strix::attn::DecodeRowSplit;
    constexpr unsigned heads = 24U, kv_heads = 8U, dim = 128U, bias_extent = 64U, context = 4096U, max_width = 512U;
    constexpr unsigned q_width = heads * dim, kv_width = kv_heads * dim, page_rows = kv_rows::prefix_page_rows;
    constexpr auto plane_elements = std::size_t{page_rows} * kv_width;
    struct Case { unsigned position, window, slots; };
    struct Cohort { unsigned requests, rows; };
    constexpr std::array cases{Case{300U, 1024U, 1056U}, Case{1100U, 1024U, 1056U}, Case{300U, 0U, 1280U},
                               Case{1100U, 0U, 1280U}};
    constexpr std::array cohorts{Cohort{8U, 8U}, Cohort{64U, 4U}};
    constexpr std::array timed_cohorts{Cohort{64U, 8U}, Cohort{64U, 1U}};
    const std::array timed_cases{Case{timed_context, 0U, timed_context}};
    const bool timed_pack = !timing_arm || std::strcmp(timing_arm, "on") == 0;
    const auto selected_cases = output ? std::span<const Case>(timed_cases) : std::span<const Case>(cases);
    const auto& selected_cohorts = output ? timed_cohorts : cohorts;
    std::ofstream image;
    cudaEvent_t begin = nullptr, end = nullptr;
    if (output) {
        image.open(output, std::ios::binary);
        if (!image) return false;
        check(cudaEventCreate(&begin), "create timing begin");
        check(cudaEventCreate(&end), "create timing end");
    }
    strix::device::native::StreamOwner stream;
    constexpr auto partials = Split::workspace_floats(max_width, Split::max_splits, heads, dim);
    Device<float> scratch(partials);
    Device<unsigned> failure(std::vector<unsigned>{0U});
    const std::span<float> work{scratch.data(), partials};
    bool ok = true;
    for (const auto& c : selected_cases) {
        const unsigned page_count = (c.slots + page_rows - 1U) / page_rows;
        const auto request_elements = std::size_t{page_count} * 2U * plane_elements;
        Values values(6151U + c.position + c.window);
        const Device<__nv_bfloat16> seed(values.make<__nv_bfloat16>(request_elements, 1.0F));
        // Give every timed request its own pages so replay cannot reuse one small K/V image across C64.
        std::unique_ptr<Device<__nv_bfloat16>> distinct_storage;
        if (output) {
            const auto requests = selected_cohorts.front().requests;
            distinct_storage = std::make_unique<Device<__nv_bfloat16>>(requests * request_elements);
            for (unsigned r = 0U; r < requests; ++r)
                check(cudaMemcpyAsync(distinct_storage->data() + r * request_elements, seed.data(),
                    request_elements * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream.get()), "replicate fixture KV");
            check(cudaStreamSynchronize(stream.get()), "replicate fixture KV finish");
        }
        for (const auto& cohort : selected_cohorts) {
            const unsigned width = cohort.requests * cohort.rows;
            std::vector<std::uintptr_t> table(std::size_t{cohort.requests} * page_count);
            for (unsigned r = 0U; r < cohort.requests; ++r)
                for (unsigned page = 0U; page < page_count; ++page)
                    table[std::size_t{r} * page_count + page] = reinterpret_cast<std::uintptr_t>(
                        (distinct_storage ? distinct_storage->data() + r * request_elements : seed.data()) +
                        std::size_t{((output ? page : page * 7U) + 3U + r * 5U) % page_count} * 2U * plane_elements);
            Device<std::uintptr_t> page_table(table);
            Directory directory(1U, cohort.requests);
            std::vector<ex::CohortWindow> windows;
            for (unsigned r = 0U; r < cohort.requests; ++r) {
                directory.set(0U, r, page_table.data() + std::size_t{r} * page_count);
                const unsigned first = output ? timed_context - cohort.rows : c.position + (r * 13U) % 64U;
                windows.push_back({r, first, cohort.rows, false});
            }
            directory.publish();
            const std::vector<unsigned> tokens(width, 7U);
            directory.upload_step(ex::make_cohort_window_step(windows, tokens, width, cohort.requests, context));
            Device<float> q(values.make<float>(width * q_width, 1.0F)), k(values.make<float>(width * kv_width, 0.9F)),
                v(values.make<float>(width * kv_width, 0.8F)), bias(values.make<float>(width * heads * bias_extent, 0.5F)),
                sinks(values.make<float>(width * heads, 1.5F)), out_rows(width * q_width), out_packed(width * q_width);
            const cc::AttentionDims dims{heads, kv_heads, dim, 0.09F, c.slots};
            const cc::PreparedBf16Flash shape{nullptr, nullptr, bias_extent, c.window, c.window != 0U};
            const kv_rows::Pages geometry{nullptr, 0U, plane_elements * sizeof(__nv_bfloat16), {}, page_rows};
            const strix::attn::PagedStepLanes step{directory.lanes(width), {0U, 0U}, geometry, 0U, width};
            const auto launch = [&](bool pack, float* out) {
                // K/V rows are already written in the paged format used by the production launch.
                const cc::PreparedBf16LaneImages images{q.data(), k.data(), v.data(), bias.data(), sinks.data(), out};
                check(cc::append_attention_prepared_paged_step_lanes(dims, shape, images, step, strix::kv::Form::bf16,
                    stream.get(), failure.data(), {work, pack}, true), "paged row split pack");
            };
            for (const bool pack : {false, true}) {
                auto& out = pack ? out_packed : out_rows;
                check(cudaMemsetAsync(out.data(), 0xff, width * q_width * sizeof(float), stream.get()), "poison pack output");
                launch(pack, out.data());
            }
            check(cudaStreamSynchronize(stream.get()), "pack finish");
            const auto a = out_rows.download(), b = out_packed.download();
            const bool finite = std::ranges::all_of(a, [](float x) { return std::isfinite(x); });
            const bool same = failure.download().front() == 0U && finite && same_bytes(a, b);
            if (!same) std::fprintf(stderr, "packed != per-row position=%u window=%u requests=%u rows=%u finite=%d\n",
                                    c.position, c.window, cohort.requests, cohort.rows, static_cast<int>(finite));
            ok = ok && same;
            if (output && same) {
                image.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size() * sizeof(float)));
                // Time graph replay of the actual work and merge kernels, with startup and downloads outside the events.
                auto& replay_output = timed_pack ? out_packed : out_rows;
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t replay = nullptr;
                check(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal), "begin row-split capture");
                launch(timed_pack, replay_output.data());
                check(cudaStreamEndCapture(stream.get(), &graph), "end row-split capture");
                check(cudaGraphInstantiate(&replay, graph, 0U), "instantiate row-split capture");
                check(cudaMemsetAsync(replay_output.data(), 0xff, b.size() * sizeof(float), stream.get()), "poison replay output");
                for (unsigned warm = 0U; warm < 4U; ++warm)
                    check(cudaGraphLaunch(replay, stream.get()), "warm row-split graph");
                constexpr unsigned rounds = 32U;
                check(cudaEventRecord(begin, stream.get()), "record timing begin");
                for (unsigned i = 0U; i < rounds; ++i)
                    check(cudaGraphLaunch(replay, stream.get()), "time row-split graph");
                check(cudaEventRecord(end, stream.get()), "record timing end");
                check(cudaEventSynchronize(end), "sync timing end");
                float ms = 0.0F;
                check(cudaEventElapsedTime(&ms, begin, end), "elapsed row split");
                check(cudaGraphExecDestroy(replay), "destroy row-split replay");
                check(cudaGraphDestroy(graph), "destroy row-split graph");
                const auto split = Split::at(timed_context - 1U, c.window);
                const char* arm_field = !timing_arm ? "" : (timed_pack ? " pack=1" : " pack=0");
                std::printf("row-split-timing ctx=%u requests=%u rows=%u splits=%u blocks=%u%s us=%.3f\n",
                            timed_context, cohort.requests, cohort.rows, split.splits, split.keys.blocks, arm_field,
                            static_cast<double>(ms) * 1000.0 / rounds);
                ok = ok && failure.download().front() == 0U && same_bytes(b, replay_output.download());
            }
        }
    }
    if (output) {
        check(cudaEventDestroy(begin), "destroy timing begin");
        check(cudaEventDestroy(end), "destroy timing end");
        image.close();
        return ok && static_cast<bool>(image);
    }
    std::printf("paged BF16 row split packed == per-row (C8x8, C64x4, GQA 24/8, ctx 300/1100, window 1024 and full) %s\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--paged-c1") == 0)
        return paged_c1<strix::kv::Form::bf16>() ? 0 : 1;
    if (argc == 2 && std::strcmp(argv[1], "--paged-fp8-c1") == 0)
        return paged_c1<strix::kv::Form::e4m3_e8m0_g32>() ? 0 : 1;
    if (argc > 1 && std::strcmp(argv[1], "--row-split-pack") == 0) {
        if (argc == 2) return row_split_pack() ? 0 : 1;
        if (argc == 4 || (argc == 5 && (std::strcmp(argv[4], "on") == 0 || std::strcmp(argv[4], "off") == 0))) {
            const char* arm = argc == 5 ? argv[4] : nullptr;
            if (std::strcmp(argv[2], "256") == 0) return row_split_pack(256U, argv[3], arm) ? 0 : 1;
            if (std::strcmp(argv[2], "600") == 0) return row_split_pack(600U, argv[3], arm) ? 0 : 1;
        }
        std::fprintf(stderr, "usage: --row-split-pack [256|600 output.f32 [on|off]]\n");
        return 2;
    }
    if (argc == 2 && std::strcmp(argv[1], "--row-split-wide") == 0)
        return wide_row_split<false>() && wide_row_split<true>() ? 0 : 1;
    if (argc == 2 && std::strcmp(argv[1], "--row-split") == 0)
        return row_split_probe(false) ? 0 : 1;
    if (argc == 2 && std::strcmp(argv[1], "--row-split-smoke") == 0)
        return row_split_probe(true) ? 0 : 1;
    if (argc == 2 && std::strcmp(argv[1], "--decode-eager-band") == 0)
        return eager_decode_band() ? 0 : 1;
    if (argc == 2 && std::strcmp(argv[1], "--decode-plan-on") == 0)
        return eager_decode_band() && decode_plan_cases(cc::PreparedDecodeLanes::packed_queries) ? 0 : 1;
    if (argc == 2 && std::strcmp(argv[1], "--decode-plan-off") == 0)
        return decode_plan_cases(cc::PreparedDecodeLanes::four_rows) ? 0 : 1;
    if (argc == 2 && std::strcmp(argv[1], "--query-pack-off") == 0)
        return query_packing_cases(cc::PreparedDecodeLanes::four_rows) ? 0 : 1;
    if (argc == 2 && std::strcmp(argv[1], "--query-pack-on") == 0)
        return query_packing_cases(cc::PreparedDecodeLanes::packed_queries) ? 0 : 1;
    int cases = 0, failed = 0;
    const auto run = [&](bool ok) { ++cases; failed += ok ? 0 : 1; };
    run(table_graph_case());
    run(tap_graph_case());
    // conv: R valid lanes in a width class, padded rows repeat lane 0 and commit nothing.
    run(conv_case<false, false>("static-3of4", false, {4, 1, 2}, 4, 21));
    run(conv_case<false, false>("dynamic-5of8", true, {0, 5, 3, 2, 1}, 8, 22));
    run(conv_case<true, false>("post-2of2", false, {3, 0}, 2, 23));
    run(conv_case<true, true>("folded-6of8", true, {5, 4, 3, 2, 1, 0}, 8, 24));
    run(conv_window_case<false, false>("static-3w", false, {{4, 9, 3, true}, {1, 2, 1, false}, {2, 40, 4, true}}, 8, 31));
    run(conv_window_case<false, false>("dynamic-2w", true, {{0, 5, 5, true}, {5, 3, 2, true}}, 8, 32));
    run(conv_window_case<true, false>("post-1row", false, {{3, 7, 1, true}, {0, 1, 1, false}}, 2, 33));
    run(conv_window_case<true, true>("folded-4w", true, {{5, 2, 2, true}, {4, 8, 3, false}, {3, 1, 1, true}, {2, 6, 6, true}}, 16, 34));
    // clip: positions below / at / far past the scale floor, across a grid row each.
    run(clip_case("scaled", true, {0, 7, 8, 9, 300, 4095, 70000, 12}, 31));
    run(clip_case("plain", false, {0, 7, 8, 9}, 32));
    // attention: full / sliding (wrapped), both pipes, 1..32 lanes, pads.
    for (const auto pipe : {cc::FlashPipe::pad2, cc::FlashPipe::swz3}) {
        const bool pad = pipe == cc::FlashPipe::pad2;
        run(attn_case(pad ? "full-3of4-pad2" : "full-3of4-swz3", false, pipe, {6, 0, 3}, {311, 0, 1500}, 4, 41));
        run(attn_case(pad ? "sliding-5of8-pad2" : "sliding-5of8-swz3", true, pipe, {1, 2, 3, 4, 5},
                      {5, 1030, 2048, 4000, 77}, 8, 42));
    }
    {
        std::vector<std::uint32_t> slots, positions;
        for (std::uint32_t i = 0; i < 7; ++i) {
            slots.push_back(i);
            positions.push_back(3U + 397U * i);
        }
        run(attn_case("full-7of32-pad2", false, cc::FlashPipe::pad2, slots, positions, 32, 43));
    }
    // The eight-row verify window starts at packed row 1 and crosses two old segment edges.
    const ex::CohortWindow windows[] = {{0U, 100U, 1U, false}, {2U, 1150U, 8U, true}};
    run(attn_case("sliding-unaligned-verify8", true, cc::FlashPipe::pad2, {0, 2, 2, 2, 2, 2, 2, 2, 2},
                  {100, 1150, 1151, 1152, 1153, 1154, 1155, 1156, 1157}, 16, 44, windows));
    // graph: one capture per width, replayed for other slots and positions.
    run(graph_case("w4", cc::FlashPipe::pad2, 4,
                   {{{0, 2}, {10, 600}}, {{5, 1, 3}, {44, 3000, 1}}, {{2, 7, 6, 4}, {11, 9, 4000, 128}}}, 51));
    if (failed != 0) {
        std::printf("step-lanes EXACT FAIL failed=%d cases=%d\n", failed, cases);
        return 1;
    }
    std::printf("step-lanes EXACT PASS cases=%d\n", cases);
    const bool split4 = graph_case("split-w4", cc::FlashPipe::pad2, 4,
        {{{0, 2}, {10, 600}}, {{5, 1, 3}, {44, 3000, 1}}, {{2}, {4000}}}, 51, 16);
    const bool split8 = graph_case("split-w8", cc::FlashPipe::pad2, 8,
        {{{0, 0, 0, 0, 0, 0, 0, 0}, {2044, 2045, 2046, 2047, 2048, 2049, 2050, 2051}, {{0, 2044, 8, false}}},
         {{1, 6}, {217, 4087}}}, 52, 16);
    const bool packed = query_packing_cases(cc::PreparedDecodeLanes::packed_queries);
    const bool planned = decode_plan_cases(cc::PreparedDecodeLanes::packed_queries);
    return split4 && split8 && packed && planned ? 0 : 1;
}
