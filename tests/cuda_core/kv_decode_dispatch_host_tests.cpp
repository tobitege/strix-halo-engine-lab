#include "strix/cuda_core/attention.hpp"

#include <cstdio>

namespace cc = strix::cuda_core;

namespace {

struct Trace {
    unsigned writes = 0, reads = 0;
    cc::RowMap writer_map, reader_map;
    cudaError_t write_status = cudaSuccess;
};
Trace trace;
int failures = 0;

void check(bool condition, const char* message) {
    if (condition) return;
    std::fprintf(stderr, "FAIL: %s\n", message);
    ++failures;
}

bool same_map(const cc::RowMap& a, const cc::RowMap& b) {
    return a.pos == b.pos && a.slot == b.slot && a.slot_stride == b.slot_stride && a.self == b.self;
}

}  // namespace

// Replace the launchers with host spies. Exercise the real inline dispatch
// without linking the CUDA runtime or requiring a GPU.
namespace strix::cuda_core {

std::uint32_t attn8_capacity(const AttentionDims& d) {
    const auto plan = attn::fp8::make_plan(d.head_dim, d.heads, d.kv_heads, d.max_positions);
    return plan ? plan->padded_capacity : 0U;
}

cudaError_t kv_shadow_e4m3_rows(const AttentionDims&, const __nv_bfloat16*, const __nv_bfloat16*,
                                const KvShadowE4m3&, const std::uint32_t*, std::uint32_t, cudaStream_t, const RowMap& rm) {
    ++trace.writes;
    trace.writer_map = rm;
    return trace.write_status;
}

cudaError_t attention_decode8(const AttentionDims&, const float*, const GroupedView&, const float*, const GroupedView&,
                              const KvShadowE4m3&, const std::uint32_t*, std::uint32_t, float*, float*, cudaStream_t,
                              const RowMap& rm) {
    check(trace.writes == 1, "E4M3 reader must follow the shadow write");
    ++trace.reads;
    trace.reader_map = rm;
    return cudaSuccess;
}

cudaError_t attention_decode(const AttentionDims&, const float*, const GroupedView&, const float*, const GroupedView&,
                             const __nv_bfloat16*, const __nv_bfloat16*, const std::uint32_t*, std::uint32_t, float*,
                             float*, cudaStream_t, const RowMap& rm) {
    ++trace.reads;
    trace.reader_map = rm;
    return cudaSuccess;
}

cudaError_t kv_shadow_nvfp4_rows(const AttentionDims&, const __nv_bfloat16*, const __nv_bfloat16*,
                                 const KvShadowNvfp4&, const std::uint32_t*, std::uint32_t, cudaStream_t, const RowMap&) {
    ++trace.writes;
    return cudaSuccess;
}

cudaError_t attention_decode_nvfp4(const AttentionDims&, const float*, const GroupedView&, const float*, const GroupedView&,
                                   const __nv_bfloat16*, const __nv_bfloat16*, const KvShadowNvfp4&, const std::uint32_t*,
                                   std::uint32_t, float*, float*, cudaStream_t, const RowMap&) {
    ++trace.reads;
    return cudaSuccess;
}

}  // namespace strix::cuda_core

int main() {
    // Match kv8tree's small model shape. One sibling at logical position 8
    // stores its own K/V at physical index 10.
    const cc::AttentionDims dims{6, 2, 256, 1.0f, 1024};
    const std::uint32_t positions[] = {7, 8, 8, 9};
    const std::uint32_t self[] = {7, 8, 10, 9};
    const cc::RowMap tree{.pos = positions, .self = self};
    const cc::KvShadowE4m3 shadow8{};
    const cc::KvShadowNvfp4 shadow4{};
    const auto dispatch = [&](const auto* shadow, const cc::RowMap& rm) {
        return cc::attention_decode_kv(dims, nullptr, {}, nullptr, {}, nullptr, nullptr, shadow,
                                       nullptr, 4, nullptr, nullptr, nullptr, rm);
    };

    check(cc::attention_decode_kv_supports_tree(dims, true, false), "E4M3 tree must be advertised");
    check(dispatch(&shadow8, tree) == cudaSuccess, "advertised E4M3 tree must dispatch");
    check(trace.writes == 1 && trace.reads == 1, "E4M3 tree must write and read once");
    check(same_map(trace.writer_map, tree) && same_map(trace.reader_map, tree),
          "E4M3 tree writer and reader must receive the leaf indices");

    trace = {};
    check(dispatch(&shadow8, {}) == cudaSuccess && trace.writes == 1 && trace.reads == 1, "linear E4M3 must dispatch");

    trace = {};
    trace.write_status = cudaErrorInvalidValue;
    check(dispatch(&shadow8, tree) == cudaErrorInvalidValue && trace.writes == 1 && trace.reads == 0,
          "failed shadow write must stop before attention");

    trace = {};
    const std::uint32_t slots[] = {0, 0, 0, 0};
    const cc::RowMap slotted{.pos = positions, .slot = slots};
    check(dispatch(&shadow8, slotted) == cudaErrorNotSupported, "E4M3 slots must decline");
    check(!cc::attention_decode_kv_supports_tree(dims, false, true), "packed four-bit tree must not be advertised");
    check(dispatch(&shadow4, tree) == cudaErrorNotSupported, "packed four-bit tree must decline");
    check(trace.writes == 0 && trace.reads == 0, "unsupported row maps must decline before launches");

    trace = {};
    check(cc::attention_decode_kv_supports_tree(dims, false, false), "BF16 tree must be advertised");
    check(dispatch(static_cast<const cc::KvShadowE4m3*>(nullptr), tree) == cudaSuccess &&
          trace.writes == 0 && trace.reads == 1 && same_map(trace.reader_map, tree), "BF16 tree must dispatch directly");
    auto unsupported = dims;
    unsupported.head_dim = 128;
    check(!cc::attention_decode_kv_supports_tree(unsupported, true, false), "unsupported E4M3 geometry must decline");
    return failures != 0;
}
