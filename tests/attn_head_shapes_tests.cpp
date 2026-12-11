// strix/attn/head_shapes.hpp: the compiled head widths of the shared CUDA attention paths are read from the generated
// model_data headers. For every described model attention shape, each descriptor-derived predicate must admit or
// decline exactly as the literal gate it replaced (copied below), and each compiled member keeps its old value.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>

#include "attn_core/decode_plan.hpp"
#include "strix/attn/fp8_plan.hpp"
#include "strix/attn/head_shapes.hpp"
#include "strix/model/bind.hpp"
#include "strix/model_data/deepseek_v4_1_flash.hpp"
#include "strix/model_data/inkling2_mini.hpp"
#include "strix/model_data/minimax_m3_1_flash.hpp"
#include "strix/model_data/nemotron_3_5_bolt_e4b.hpp"
#include "strix/model_data/qwen3_8_27b.hpp"
#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"

namespace {
namespace hs = strix::attn::head_shapes;
namespace md = strix::model_data;
using strix::model::narrow;

int failures = 0;
void check(bool ok, const char* model, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s: %s\n", model, what);
    ++failures;
}

struct Row {
    const char* model;
    std::uint32_t head_dim, heads, kv_heads;
};

// The gates before the change (attn_production.cu valid_decode_shape, attn_flash.cu prepared / F16x2, the split body,
// attn_flash8.cu packed_kv::geometry_ok and kv_q_read.cuh, decode_plan.hpp dim classes, fp8_plan.hpp).
bool old_native(const Row& r) {
    return r.head_dim == 256 && r.kv_heads != 0 && r.heads % r.kv_heads == 0 && r.heads / r.kv_heads <= 8;
}
bool old_prepared(const Row& r) {
    return r.head_dim == 128 && r.kv_heads != 0 && r.heads % r.kv_heads == 0 && r.heads / r.kv_heads <= 8;
}
bool new_prepared(const Row& r) {
    return r.head_dim == hs::kPreparedHeadDim && r.kv_heads != 0 && r.heads % r.kv_heads == 0 &&
           r.heads / r.kv_heads <= hs::kPreparedGroupCapacity;
}
bool old_split(const Row& r) { return r.head_dim == 128 && r.heads % r.kv_heads == 0 && r.heads / r.kv_heads <= 4; }
bool new_split(const Row& r) {
    return r.head_dim == hs::kPreparedHeadDim && r.heads % r.kv_heads == 0 &&
           r.heads / r.kv_heads <= hs::kPreparedSplitGroupCapacity;
}
bool old_packed_query(const Row& r) { return r.head_dim == 128 && r.heads / r.kv_heads == 3; }
bool new_packed_query(const Row& r) {
    return r.head_dim == hs::kPreparedHeadDim && r.heads / r.kv_heads == hs::kPackedQueryGroup;
}
bool old_f16x2(const Row& r) {
    return (r.head_dim == 128 || r.head_dim == 256 || r.head_dim == 512) && r.heads / r.kv_heads <= 16;
}
bool new_f16x2(const Row& r) {
    return hs::f16x2_admits_head_dim(r.head_dim) && r.heads / r.kv_heads <= hs::kF16x2GroupCapacity;
}
bool old_packed_reader(const Row& r) { return r.head_dim == 128 || r.head_dim == 256; }
std::uint32_t old_dim_class(std::uint32_t d) {
    switch (d) {
        case 64: case 96: case 128: case 192: case 256: case 512: return d;
        default: return 0;
    }
}

Row row(const char* model, std::int64_t d, std::int64_t h, std::int64_t kv) {
    return {model, narrow<std::uint32_t>(d), narrow<std::uint32_t>(h), narrow<std::uint32_t>(kv)};
}
}  // namespace

// Compiled members keep their values: identical machine code for the models on these paths today.
static_assert(hs::kNativeHeadDim == 256 && hs::kNativeGroupCapacity == 8);
static_assert(hs::kPreparedHeadDim == 128 && hs::kPackedQueryGroup == 3);
static_assert(hs::kPreparedGroupCapacity == 8 && hs::kPreparedSplitGroupCapacity == 4 && hs::kF16x2GroupCapacity == 16);
static_assert(strix::attn::fp8::head_dim == 256);
static_assert(hs::kF16x2HeadDims[0] == 128 && hs::kF16x2HeadDims[1] == 256 && hs::kF16x2HeadDims[2] == 512);
static_assert(hs::kPackedReaderHeadDims[0] == 128 && hs::kPackedReaderHeadDims[1] == 256);
static_assert(std::size(hs::kDecodeDimClasses) == 6);

int main() {
    const Row rows[] = {
        row("qwen3.8-27b full", md::qwen3_8_27b::attention::full::head_dim, md::qwen3_8_27b::attention::full::heads,
            md::qwen3_8_27b::attention::full::kv_heads),
        row("qwen4-35b-a3b", md::qwen4_35b_a3b::dims::head_dim, md::qwen4_35b_a3b::dims::n_heads,
            md::qwen4_35b_a3b::dims::n_kv_heads),
        row("qwen3.8-flash-next", md::qwen3_8_flash_next::dims::head_dim, md::qwen3_8_flash_next::dims::n_heads,
            md::qwen3_8_flash_next::dims::n_kv_heads),
        row("nemotron local", md::nemotron_3_5_bolt_e4b::dims::head_dim, md::nemotron_3_5_bolt_e4b::dims::n_heads,
            md::nemotron_3_5_bolt_e4b::dims::n_kv_heads),
        row("nemotron global", md::nemotron_3_5_bolt_e4b::dims::global_head_dim, md::nemotron_3_5_bolt_e4b::dims::n_heads,
            md::nemotron_3_5_bolt_e4b::dims::n_kv_heads),
        row("inkling2-mini", md::inkling2_mini::dims::head_dim, md::inkling2_mini::dims::heads,
            md::inkling2_mini::dims::kv_heads),
        row("minimax-m3.1-flash", md::minimax_m3_1_flash::dims::head_dim, md::minimax_m3_1_flash::dims::n_heads,
            md::minimax_m3_1_flash::dims::n_kv_heads),
        row("deepseek-v4.1-flash", md::deepseek_v4_1_flash::dims::head_dim, md::deepseek_v4_1_flash::dims::n_heads,
            md::deepseek_v4_1_flash::dims::n_kv_heads),
    };
    namespace attn = strix::cuda::core::attn;
    for (const Row& r : rows) {
        check(hs::native_admits(r.head_dim, r.heads, r.kv_heads) == old_native(r), r.model, "native short-row gate");
        check(new_prepared(r) == old_prepared(r), r.model, "prepared BF16 flash gate");
        check(new_split(r) == old_split(r), r.model, "prepared decode split gate");
        check(new_packed_query(r) == old_packed_query(r), r.model, "packed-query step gate");
        check(new_f16x2(r) == old_f16x2(r), r.model, "F16x2 decode gate");
        check(hs::packed_reader_admits_head_dim(r.head_dim) == old_packed_reader(r), r.model, "packed KV reader gate");
        check(hs::decode_dim_class(r.head_dim) == old_dim_class(r.head_dim), r.model, "decode dim class");
        check(strix::attn::fp8::make_plan(r.head_dim, r.heads, r.kv_heads, 4096).has_value() == old_native(r), r.model,
              "FP8 shadow plan");
        attn::DecodeSpec spec{r.head_dim, r.heads, r.kv_heads, 1, 4096, 4096};
        const auto plan = attn::make_decode_plan(spec, hs::kNativeHeadDim);
        const bool old_plan = r.heads / r.kv_heads <= attn::kMaxGroup && r.head_dim <= attn::kMaxHeadDim;
        check(plan.has_value() == old_plan && (!plan || plan->dim_class == old_dim_class(r.head_dim)), r.model,
              "generic decode plan");
        std::printf("%-20s D%-3u G%-2u native=%d prepared=%d split=%d packed_q=%d f16x2=%d packed_reader=%d class=%u\n",
                    r.model, r.head_dim, r.heads / r.kv_heads, hs::native_admits(r.head_dim, r.heads, r.kv_heads),
                    new_prepared(r), new_split(r), new_packed_query(r), new_f16x2(r),
                    hs::packed_reader_admits_head_dim(r.head_dim), hs::decode_dim_class(r.head_dim));
    }
    // Every width outside the old member sets stays declined (no new admission).
    for (std::uint32_t d = 1; d <= 1024; ++d) {
        const Row r{"sweep", d, 8, 2};
        if (hs::native_admits(d, 8, 2) != old_native(r) || new_prepared(r) != old_prepared(r) ||
            new_f16x2(r) != old_f16x2(r) || hs::packed_reader_admits_head_dim(d) != old_packed_reader(r) ||
            hs::decode_dim_class(d) != old_dim_class(d)) {
            check(false, "sweep", "a head width changed admission");
            break;
        }
    }
    if (failures != 0) return EXIT_FAILURE;
    std::printf("attn head shapes: all gates match\n");
    return EXIT_SUCCESS;
}
