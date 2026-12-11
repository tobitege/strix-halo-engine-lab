// HIP GDN head-dims trait (strix::HipGdnRowSpanDims, include/strix/hip_gdn_launcher.hpp): the prepared-window, prefill-row
// and known-window kernels and the CORE16 dense output staging are instantiated from it. Pins (1) the Flash Next values
// its compiled kernels consume (head dims 128/128, conv taps 4, dense value width 6144); (2) Qwen4-35B-A3B and
// Qwen3.8-27B descriptors resolve to the same compiled instance (Q4 value width 4096 admitted); (3) other head dims or
// tap counts are declined; (4) the bound ModelContracts agree with their descriptors through the trait.
#include "strix/hip_gdn_launcher.hpp"
#include "strix/model_contract.hpp"
#include "strix/model_data/qwen3_8_27b.hpp"
#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <type_traits>

namespace {
using Dims = strix::HipGdnRowSpanDims;
namespace f = strix::model_data::qwen3_8_flash_next::gdn;
namespace q4 = strix::model_data::qwen4_35b_a3b::gdn;
namespace q27 = strix::model_data::qwen3_8_27b::attention::gdn;
constexpr std::uint32_t u32(std::int64_t v) { return static_cast<std::uint32_t>(v); }
constexpr std::uint64_t u64(std::int64_t v) { return static_cast<std::uint64_t>(v); }

// (1) Flash Next: the compiled instance.
static_assert(Dims::key_head_dim == 128U && Dims::value_head_dim == 128U && Dims::conv_kernel == 4U);
static_assert(Dims::admits(u64(f::key_head_dim), u64(f::value_head_dim), u64(f::conv_kernel)));
static_assert(Dims::value_width(u64(f::value_heads)) == 6144U);
// (2) Same instance from the other descriptors on these routes.
static_assert(std::is_same_v<Dims, strix::HipGdnHeadDims<u32(q4::key_head_dim), u32(q4::value_head_dim), u32(q4::conv_kernel)>>);
static_assert(std::is_same_v<Dims, strix::HipGdnHeadDims<u32(q27::head_dim), u32(q27::head_dim), u32(q27::conv_kernel)>>);
static_assert(Dims::value_width(u64(q4::value_heads)) == 4096U);
static_assert(Dims::value_width(u64(q27::value_heads)) == 6144U);
// (3) Declines.
static_assert(!Dims::admits(256U, 128U, 4U) && !Dims::admits(128U, 64U, 4U) && !Dims::admits(128U, 128U, 3U) &&
              !Dims::admits(128U, 128U, 0U));

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}
void check_contract(const strix::ModelContract& m, std::uint64_t value_width, const char* name) {
    check(Dims::admits(m.gdn_key_head_dim, m.gdn_value_head_dim, m.gdn_conv_kernel), std::string(name) + " admitted");
    check(Dims::value_width(m.gdn_value_heads) == value_width, std::string(name) + " value width");
    check(static_cast<std::uint64_t>(m.gdn_value_heads) * m.gdn_value_head_dim == value_width,
        std::string(name) + " contract value width");
}
}  // namespace

int main() {
    // (4) Descriptor -> ModelContract -> trait.
    check_contract(strix::ModelContract::qwen38_flash_next(), 6144U, "qwen3.8-flash-next");
    check_contract(strix::ModelContract::qwen4_35b_a3b(), 4096U, "qwen4-35b-a3b");
    auto other = strix::ModelContract::qwen38_flash_next();
    other.gdn_key_head_dim = other.gdn_value_head_dim = 256;
    check(!Dims::admits(other.gdn_key_head_dim, other.gdn_value_head_dim, other.gdn_conv_kernel), "head dim 256 declined");
    other = strix::ModelContract::qwen38_flash_next();
    other.gdn_conv_kernel = 3;
    check(!Dims::admits(other.gdn_key_head_dim, other.gdn_value_head_dim, other.gdn_conv_kernel), "conv taps 3 declined");
    if (failures) return 1;
    std::printf("gdn dims trait: ok\n");
    return 0;
}
