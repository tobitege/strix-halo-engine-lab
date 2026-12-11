// Pins the descriptor-generated GDN shapes the shared CUDA kernels are compiled for (ops::recur::shape::compiled), the
// per-head geometry of the window kernels (shape::compiled_heads) and the gated-norm + pack head-width trait
// (nvfp4::tile::GatedNorm), and checks that a descriptor of another geometry is declined.
#include "ops/recur/recur_decode_plan.hpp"
#include "strix/cuda/core/nvfp4_tile.hpp"
#include "strix/model_data/qwen3_8_27b.hpp"

#include <cstdio>

namespace rec = strix::ops::recur;
namespace tile = strix::cuda::core::nvfp4::tile;
namespace q27 = strix::model_data::qwen3_8_27b;

// F = Qwen3.8 Flash Next, Q4 = Qwen4-35B-A3B: the values their kernels consume (last field: A8 pitch, backend policy).
constexpr rec::GdnDecodeShape kF{2560, 16, 48, 128, 4, 256};
constexpr rec::GdnDecodeShape kQ4{2048, 16, 32, 128, 4, 256};
static_assert(rec::shape::qwen3_8_flash_next == kF && rec::shape::qwen4_35b_a3b == kQ4);
static_assert(rec::shape::compiled_count == 2 && rec::shape::compiled[0] == kF && rec::shape::compiled[1] == kQ4);
static_assert(rec::shape::gdn_2560_16x48x128 == kF && rec::shape::gdn_2048_16x32x128 == kQ4);
static_assert(kF.valid() && kQ4.valid() && rec::shape::is_compiled(kF) && rec::shape::is_compiled(kQ4));
static_assert(kF.channels() == 10240 && kF.value_width() == 6144 && kQ4.channels() == 8192 && kQ4.value_width() == 4096);

// The window / replay / parity kernels bind the shared head geometry.
static_assert(rec::shape::compiled_heads().head_dim == 128 && rec::shape::compiled_heads().taps == 4);

// Q27 (attention.gdn.*: one head_dim for keys and values) derives a valid shape, but no layout is compiled for it.
constexpr auto kQ27 = rec::shape::from_descriptor(q27::dims::hidden, q27::attention::gdn::key_heads,
                                                  q27::attention::gdn::value_heads, q27::attention::gdn::head_dim,
                                                  q27::attention::gdn::head_dim, q27::attention::gdn::conv_kernel);
static_assert(kQ27 == rec::GdnDecodeShape{5120, 16, 48, 128, 4, 256} && kQ27.valid() && !rec::shape::is_compiled(kQ27));

// Non-matching descriptors: unequal key/value head widths or a bad value give an invalid shape; another head width or tap
// count is a valid shape that is not compiled.
static_assert(!rec::shape::from_descriptor(2560, 16, 48, 128, 64, 4).valid());
static_assert(!rec::shape::from_descriptor(2560, 16, 48, 128, 128, 0).valid());
static_assert(!rec::shape::from_descriptor(-1, 16, 48, 128, 128, 4).valid());
static_assert(!rec::shape::from_descriptor(std::int64_t{1} << 40, 16, 48, 128, 128, 4).valid());
static_assert(rec::shape::from_descriptor(2560, 16, 48, 64, 64, 4).valid() &&
              !rec::shape::is_compiled(rec::shape::from_descriptor(2560, 16, 48, 64, 64, 4)));
static_assert(!rec::shape::is_compiled(rec::shape::from_descriptor(2560, 16, 48, 128, 128, 3)));
static_assert(!rec::shape::is_compiled(rec::shape::from_descriptor(2560, 16, 48, 128, 128, 4, 128)));

// Gated norm + NVFP4 pack: the compiled head width is the descriptors' value_head_dim; another width is declined.
static_assert(tile::GatedNorm::head == 128 && tile::kGatedNormHead == 128);
static_assert(tile::GatedNorm::head == strix::model_data::qwen3_8_flash_next::gdn::value_head_dim);
static_assert(tile::GatedNorm::head == strix::model_data::qwen4_35b_a3b::gdn::value_head_dim);
static_assert(tile::GatedNorm::fits(128, kF.value_width()) && tile::GatedNorm::fits(128, kQ4.value_width()));
static_assert(!tile::GatedNorm::fits(64, kF.value_width()) && !tile::GatedNorm::fits(256, kF.value_width()));
static_assert(!tile::GatedNorm::fits(128, 0) && !tile::GatedNorm::fits(128, 6144 + 64) &&
              !tile::GatedNorm::fits(128, tile::kNormQuantMaxIn + tile::kK));

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}
}  // namespace

int main() {
    // Runtime selection (recur_decode.cu with_layout walks shape::compiled in order).
    unsigned hits = 0;
    for (const auto& s : rec::shape::compiled) hits += rec::shape::is_compiled(s) ? 1U : 0U;
    check(hits == rec::shape::compiled_count, "every compiled entry selects");
    volatile unsigned head = 64;  // a runtime head width that is not compiled
    check(!tile::GatedNorm::fits(head, 6144), "gated norm declines a 64-wide head");
    check(!rec::shape::is_compiled(rec::GdnDecodeShape{2560, 16, 48, head, 4, 256}), "decode declines a 64-wide head");
    if (failures) return 1;
    std::puts("GDN compiled shapes PASS");
    return 0;
}
