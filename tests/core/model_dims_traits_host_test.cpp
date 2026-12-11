// Descriptor-driven dimension traits of the HC deferred-norm / next-tile mixers (strix/hc_tile_geometry.hpp) and of the
// fused low-rank controller (core/controller_block_plan.hpp): the traits reproduce the constants the kernels were
// written with for the models that run them today, and decline every other described shape.
#include "core/controller_block_plan.hpp"
#include "cuda/core/dense/controller_block_cuda_plan.hpp"
#include "strix/hc_projection_prefetch.hpp"
#include "strix/hc_tile_geometry.hpp"
#include "strix/model_data/inkling2_mini.hpp"
#include "strix/model_data/qwen3_8_27b.hpp"
#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"

#include <cstdint>
#include <cstdio>

namespace hc = strix::hc_tile;
namespace cb = strix::core::controller_block;
namespace fn = strix::model_data::qwen3_8_flash_next;
namespace q4 = strix::model_data::qwen4_35b_a3b;
namespace ink = strix::model_data::inkling2_mini;

// HC tile: the values the next-tile planner and deferred-norm check were written with (H2560 C4 R320 L48).
static_assert(hc::kernel.hidden == 2560U && hc::kernel.streams == 4U && hc::kernel.rank == 320U &&
              hc::kernel.layers == 48U);
static_assert(hc::kernel.width() == 10240U);
static_assert(hc::kernel.normalized_bytes() == 40960U);
static_assert(hc::kernel.low_bytes() == 320U * 4U);
static_assert(hc::kernel.down_bytes() == 320U * 320U * 34U);
static_assert(hc::kernel.inject_bytes() == 10240U * 4U * 4U);
static_assert(hc::kernel.mixers() == 97U && hc::kernel.final_key() == 96U);
static_assert(strix::hc_projection_prefetch::normalized_bytes == 10240U * 4U);
static_assert(strix::hc_projection_prefetch::low_bytes == 320U * 4U);
static_assert(strix::hc_projection_prefetch::down_bytes == 320U * 320U * 34U);
static_assert(strix::hc_projection_prefetch::inject_bytes == 10240U * 4U * 4U);
static_assert(hc::kernel_admits(hc::kernel));

constexpr hc::Geometry kFlashNext{fn::dims::hidden, fn::hc::count, fn::hc::lowrank, fn::dims::layers};
constexpr hc::Geometry kQ4{q4::dims::hidden, q4::hc::count, q4::hc::lowrank, q4::dims::layers};
static_assert(kFlashNext == hc::kernel && hc::kernel_admits(kFlashNext));
// Q4: W8192, 32768 norm bytes, 81 mixers; its tile shape is not the kernel's, so both HC paths decline it.
static_assert(kQ4.width() == 8192U && kQ4.normalized_bytes() == 32768U && kQ4.mixers() == 81U);
static_assert(!hc::kernel_admits(kQ4));
// Same flattened width with another split (H5120 C2), another rank and another layer count are declined (the
// launcher registers the prefetch variant for the kernel's layer count only).
static_assert(!hc::kernel_admits({5120U, 2U, 320U, 48U}));
static_assert(!hc::kernel_admits({2560U, 4U, 256U, 48U}));
static_assert(!hc::kernel_admits({2560U, 4U, 320U, 0U}));
static_assert(!hc::kernel_admits({2560U, 4U, 320U, 40U}) && hc::Geometry{2560U, 4U, 320U, 40U}.mixers() == 81U);

// Controller: the shape the HIP and CUDA bodies were written with (H2304 -> 9 values per thread, rank 64).
static_assert(cb::InstantiatedShape::width == 2304U && cb::InstantiatedShape::rank == 64U &&
              cb::InstantiatedShape::regs == 9U);
static_assert(cb::InstantiatedShape::width == ink::dims::hidden && cb::kRank == ink::dims::rank);
static_assert(cb::kRank == 64U && cb::kDownBlocks == 8U && cb::row_regs(2304U) == 9U);
static_assert(strix::cuda_core::kControllerWidth == 2304U && strix::cuda_core::kControllerRegs == 9U);
static_assert(cb::scratch_elements_for(16U, 2304U) == 16U * (2U * 2304U + 64U + 1U));
static_assert(cb::ticket_offset(1U, 2304U) == 2U * 2304U + 64U);
// Every other described hidden size is declined by the controller specialization.
static_assert(cb::row_regs(static_cast<unsigned>(fn::dims::hidden)) == 0U);
static_assert(cb::row_regs(static_cast<unsigned>(q4::dims::hidden)) == 0U);
static_assert(cb::row_regs(static_cast<unsigned>(strix::model_data::qwen3_8_27b::dims::hidden)) == 0U);
static_assert(cb::row_regs(0U) == 0U);

int main() {
    // The default ModelContract (the Flash Next contract) maps onto the kernel geometry.
    if (!(hc::of(strix::ModelContract{}) == hc::kernel)) {
        std::fprintf(stderr, "default model contract HC geometry differs from the described kernel geometry\n");
        return 1;
    }
    // Rank mismatches fail admission; the instantiated shape is admitted.
    alignas(16) static std::uint16_t weights[3][64];
    alignas(16) static float rows[4];
    cb::Args a{};
    a.raw = rows;
    a.message = rows;
    a.down = weights[0];
    a.forget = weights[1];
    a.gain = weights[2];
    a.scale = weights[0];
    a.output = rows;
    a.rows = 1U;
    a.width = cb::InstantiatedShape::width;
    a.rank = cb::InstantiatedShape::rank + 32U;
    a.operand_epsilon = 1e-6F;
    a.norm_epsilon = 1e-6F;
    a.round_operands = a.round_latent = true;
    if (cb::admits(a)) {
        std::fprintf(stderr, "controller admitted a rank other than the described rank\n");
        return 1;
    }
    a.rank = cb::InstantiatedShape::rank;
    a.width = static_cast<unsigned>(q4::dims::hidden);
    if (cb::admits(a)) {
        std::fprintf(stderr, "controller admitted a width other than the described hidden size\n");
        return 1;
    }
    std::puts("model dims traits: ok");
    return 0;
}
