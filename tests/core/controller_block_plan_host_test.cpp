// Host admission and row policy of the fused controller (no device access).
#include "core/controller_block_plan.hpp"
#include "cuda/core/dense/controller_block_cuda_plan.hpp"
#include "strix/serve/controller_fusion.hpp"
#include "strix/serve/resident_dense_policy.hpp"

#include <sstream>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace cb = strix::core::controller_block;

static_assert(strix::cuda_core::kControllerDownSplits == 8U);
static_assert(strix::cuda_core::kControllerDownChunk == 128U);
static_assert(strix::cuda_core::kControllerDownStride == 1024U);

static_assert(cb::row_regs(2304U) == 9U);
static_assert(cb::row_regs(2048U) == 0U);
static_assert(cb::row_regs(0U) == 0U);
// one latent per wave (8 waves x 8 blocks = rank), gate blocks of 128 outputs tile the width
static_assert(cb::kDownBlocks * (cb::kThreads / 32U) == cb::kRank);
static_assert(2304U % cb::kGateOutputs == 0U && 2304U / cb::kGateOutputs == 18U);
static_assert(cb::scratch_elements_for(1U, 2304U) == 2U * 2304U + 64U + 1U);
static_assert(cb::scratch_elements_for(16U, 2304U) == 16U * (2U * 2304U + 64U + 1U));
// its rows fit the controller scratch past its message rows (residual_mix LowRankController: 4 width + rank)
static_assert(cb::scratch_elements_for(16U, 2304U) <= 16U * (4U * 2304U + 64U) - 16U * 2304U);
// The scratch offsets the device bodies read: the layout scratch_elements_for sizes, tickets last.
static_assert(cb::controlled_offset() == 0U && cb::latent_offset(1U, 2304U) == 2U * 2304U);
static_assert(cb::ticket_offset(1U, 2304U) + 1U == cb::scratch_elements_for(1U, 2304U));
static_assert(cb::ticket_offset(16U, 2304U) + 16U == cb::scratch_elements_for(16U, 2304U));
// Supported batch heights of the fused controller.
static_assert(cb::preferred(1U) && cb::preferred(16U) && !cb::preferred(17U));

namespace serve = strix::serve;
namespace cuda = strix::cuda_core;
using Tier = strix::profile::all_on::Tier;
using DenseBand = serve::ResidentCudaDenseBand;
using ControllerBand = serve::ResidentCudaControllerBand;
using RouterBand = serve::ResidentCudaRouterBand;
using Kind = serve::ResidentAppendKind;

static_assert(serve::kCudaControllerMinRows == cb::kMaxRows + 1U);
static_assert(serve::kCudaControllerMaxRows == cuda::kControllerWideMaxRows);
constexpr auto cuda_exact = serve::ResidentDensePolicy::resolve(
    Tier::exact, false, false, true, DenseBand::off, RouterBand::all, ControllerBand::all);
constexpr auto cuda_fast = serve::ResidentDensePolicy::resolve(
    Tier::fast, false, false, false, DenseBand::off, RouterBand::rows32, ControllerBand::rows33_to64);
constexpr auto cuda_turbo = serve::ResidentDensePolicy::resolve(
    Tier::turbo, false, false, true, DenseBand::off, RouterBand::off, ControllerBand::all);
constexpr auto hip_fast = serve::ResidentDensePolicy::resolve(
    Tier::fast, true, false, true, DenseBand::off, RouterBand::all, ControllerBand::all);
constexpr auto router_all = serve::ResidentDensePolicy::resolve(
    Tier::fast, false, false, false, DenseBand::off, RouterBand::all, ControllerBand::off);
constexpr auto router_narrow = serve::ResidentDensePolicy::resolve(
    Tier::fast, false, false, false, DenseBand::off, RouterBand::rows33_to64, ControllerBand::off);
static_assert(!cuda_exact.prefers_cuda_router(32U) && !cuda_exact.prefers_cuda_controller(Kind::decode, 64U));
static_assert(!hip_fast.prefers_cuda_router(32U) && !hip_fast.prefers_cuda_controller(Kind::decode, 64U));
static_assert(hip_fast.prefers_candidate(64U));
static_assert(!cuda_fast.candidate && cuda_fast.prefers_cuda_router(32U) && !cuda_fast.prefers_cuda_router(33U));
static_assert(!cuda_fast.prefers_cuda_controller(Kind::decode, 32U));
static_assert(cuda_fast.prefers_cuda_controller(Kind::verify, 33U));
static_assert(cuda_fast.prefers_cuda_controller(Kind::decode, 64U));
static_assert(!cuda_fast.prefers_cuda_controller(Kind::prefill, 64U));
static_assert(!cuda_turbo.prefers_cuda_router(64U));
static_assert(!router_all.prefers_cuda_router(31U) && router_all.prefers_cuda_router(32U));
static_assert(router_all.prefers_cuda_router(65U) && router_all.prefers_cuda_router(1024U));
static_assert(!router_all.prefers_cuda_router(1025U));
static_assert(router_narrow.prefers_cuda_router(64U) && !router_narrow.prefers_cuda_router(65U));
static_assert(router_all.graph_width(31U, 32U) == 31U && router_all.graph_width(64U, 128U) == 128U);
static_assert(router_narrow.graph_width(64U, 128U) == 64U);
static_assert(!cuda_exact.prefers_cuda_router(512U) && !hip_fast.prefers_cuda_router(512U));
static_assert(!cuda_turbo.prefers_cuda_controller(Kind::decode, 16U));
static_assert(cuda_turbo.prefers_cuda_controller(Kind::decode, 17U));
static_assert(cuda_turbo.prefers_cuda_controller(Kind::decode, 128U));
static_assert(!cuda_turbo.prefers_cuda_controller(Kind::verify, 129U));
static_assert(cuda_turbo.graph_width(16U, 17U) == 16U);
static_assert(cuda_fast.graph_width(31U, 32U) == 31U && cuda_fast.graph_width(33U, 64U) == 64U);
static_assert(cuda_fast.graph_width(60U, 128U) == 60U);

static_assert(serve::cuda_controller_band_admits(ControllerBand::verify_to512, 129U));
static_assert(serve::cuda_controller_band_admits(ControllerBand::verify_to512, 512U));
static_assert(!serve::cuda_controller_band_admits(ControllerBand::verify_to512, 513U));

namespace {

int failures = 0;

void expect(const char* name, bool got, bool want) {
    if (got != want) {
        std::printf("controller-block-plan: FAIL %s admitted %d expected %d\n", name, got ? 1 : 0, want ? 1 : 0);
        ++failures;
    }
}

// Host oracle of the row-tile form: walks the launch grids of the per-row form (tile 1) and of the row-tile form the
// way the device bodies do (blocks in any order, rows of a block ascending) and checks that every (row, latent) and
// every (row, gate output) is produced exactly once, that a row's latents are all produced before its gate values
// (down launch first), that each row's ticket reaches gridDim.x of the gate launch exactly once (one final norm), and
// that the per-row value each schedule stores is the same. The stored value is a function of the row's operands and
// the output index only (that is what the device bodies keep), modelled by value_of.
float value_of(unsigned row, unsigned index) {
    return static_cast<float>(row * 7919U + index) * 0.5F - 3.0F;
}

struct Schedule {
    std::vector<float> latent, controlled;
    std::vector<unsigned> latent_writes, controlled_writes, tickets, norms;
    bool ordered = true;
};

Schedule walk(unsigned rows, unsigned requested) {
    constexpr unsigned width = cb::InstantiatedShape::width, groups = cb::kThreads / 32U;
    const unsigned tile = cb::resolved_row_tile(rows, requested);
    const unsigned tiles = cb::row_tiles(rows, tile), gate_blocks = width / cb::kGateOutputs;
    Schedule s;
    s.latent.assign(std::size_t{rows} * cb::kRank, 0.0F);
    s.latent_writes.assign(s.latent.size(), 0U);
    s.controlled.assign(std::size_t{rows} * width, 0.0F);
    s.controlled_writes.assign(s.controlled.size(), 0U);
    s.tickets.assign(rows, 0U);
    s.norms.assign(rows, 0U);
    // Launch 1: blocks visited y-major in reverse (the dispatch order is free), rows of a block ascending.
    for (unsigned y = tiles; y-- > 0U;)
        for (unsigned block = cb::kDownBlocks; block-- > 0U;) {
            unsigned previous = 0U;
            for (unsigned i = 0; i < cb::tile_row_count(rows, tile, y); ++i) {
                const unsigned row = cb::tile_first_row(tile, y) + i;
                if (i != 0U && row <= previous) s.ordered = false;
                previous = row;
                if (block == 0U) s.tickets[row] = 0U;
                for (unsigned wave = 0; wave < groups; ++wave) {
                    const unsigned o = block * groups + wave;
                    s.latent[std::size_t{row} * cb::kRank + o] = value_of(row, o);
                    ++s.latent_writes[std::size_t{row} * cb::kRank + o];
                }
            }
        }
    // Launch 2: every latent of a row is in place (stream order); per-row tickets.
    for (unsigned y = 0; y < tiles; ++y)
        for (unsigned block = 0; block < gate_blocks; ++block) {
            const unsigned first = cb::tile_first_row(tile, y), count = cb::tile_row_count(rows, tile, y);
            for (unsigned i = 0; i < count; ++i) {
                float sum = 0.0F;  // the row's latents (each must be in place)
                for (unsigned r = 0; r < cb::kRank; ++r) sum += s.latent[std::size_t{first + i} * cb::kRank + r];
                for (unsigned n = block * cb::kGateOutputs; n < (block + 1U) * cb::kGateOutputs; ++n) {
                    const std::size_t at = std::size_t{first + i} * width + n;
                    s.controlled[at] = value_of(first + i, n) + sum;
                    ++s.controlled_writes[at];
                }
            }
            for (unsigned i = 0; i < count; ++i)
                if (s.tickets[first + i]++ == gate_blocks - 1U) ++s.norms[first + i];
        }
    return s;
}

void row_tile_oracle() {
    static_assert(cb::resolved_row_tile(64U, 1U) == 1U && cb::resolved_row_tile(64U, 0U) == 1U);
    static_assert(cb::resolved_row_tile(1U, 8U) == 1U && cb::resolved_row_tile(3U, 8U) == 3U);
    static_assert(cb::resolved_row_tile(64U, 4U) == 4U && cb::resolved_row_tile(64U, 32U) == cb::kMaxRowTile);
    static_assert(cb::row_tiles(48U, 8U) == 6U && cb::row_tiles(49U, 8U) == 7U && cb::row_tiles(63U, 8U) == 8U);
    static_assert(cb::row_tiles(64U, 8U) == 8U && cb::row_tiles(49U, 4U) == 13U && cb::row_tiles(5U, 0U) == 0U);
    static_assert(cb::tile_row_count(49U, 8U, 6U) == 1U && cb::tile_row_count(63U, 8U, 7U) == 7U);
    static_assert(cb::tile_row_count(64U, 8U, 7U) == 8U && cb::tile_row_count(48U, 8U, 6U) == 0U);
    static_assert(cb::tile_row_count(63U, 4U, 15U) == 3U && cb::tile_first_row(4U, 15U) == 60U);
    // The lever's values: unset / "1" / unknown keep the per-row form.
    static_assert(serve::hip_controller_row_tile_of(0) == 1U && serve::hip_controller_row_tile_of(1) == 2U);
    static_assert(serve::hip_controller_row_tile_of(2) == 4U && serve::hip_controller_row_tile_of(3) == 8U);
    static_assert(serve::hip_controller_row_tile_of(-1) == 1U && serve::hip_controller_row_tile_of(4) == 1U);
    for (const unsigned rows : {1U, 2U, 3U, 16U, 17U, 48U, 49U, 63U, 64U}) {
        const Schedule reference = walk(rows, 1U);
        for (const unsigned requested : {1U, 2U, 4U, 8U}) {
            const Schedule tiled = walk(rows, requested);
            bool once = tiled.ordered;
            for (unsigned w : tiled.latent_writes) once = once && w == 1U;
            for (unsigned w : tiled.controlled_writes) once = once && w == 1U;
            for (unsigned n : tiled.norms) once = once && n == 1U;
            const bool same = tiled.latent == reference.latent && tiled.controlled == reference.controlled;
            char name[96];
            std::snprintf(name, sizeof name, "row tile %u rows %u: every output once, one norm per row", requested, rows);
            expect(name, once, true);
            std::snprintf(name, sizeof name, "row tile %u rows %u: same values as the per-row form", requested, rows);
            expect(name, same, true);
        }
        // Tail rows: the last tile of the 8-row form holds rows % 8 (or 8).
        const unsigned tile = cb::resolved_row_tile(rows, 8U), tiles = cb::row_tiles(rows, tile);
        unsigned covered = 0U;
        for (unsigned y = 0; y < tiles; ++y) covered += cb::tile_row_count(rows, tile, y);
        expect("row tiles cover the rows", covered == rows &&
               cb::tile_row_count(rows, tile, tiles - 1U) == (rows % tile == 0U ? tile : rows % tile), true);
    }
}

}  // namespace

int main() {
    for (const bool hip : {false, true}) {
        const auto narrow_rows = hip ? serve::ResidentDensePolicy::short_rows : serve::kCudaControllerMinRows - 1U;
        auto policy = serve::ResidentDensePolicy::for_resident_width(Tier::fast, hip, narrow_rows);
        std::ostringstream receipts;
        policy.bind_arithmetic(serve::ResidentArithmeticPolicy::served(strix::profile::Name::fast, hip), receipts);
        expect("narrow width preserves the bound HIP candidate and keeps CUDA bands off",
               policy.candidate == (hip && serve::ResidentDensePolicy::from_env(Tier::fast, true).candidate) &&
               policy.cuda_band == DenseBand::off &&
               policy.cuda_router == RouterBand::off && policy.cuda_controller == ControllerBand::off, true);
        expect("narrow width still receives the served mixed-round arithmetic",
               policy.arithmetic.mixed_kind(Kind::decode) == (hip ? Kind::decode : Kind::verify), true);
    }
    constexpr unsigned width = 2304U, rank = 64U, rows = 8U;
    // 64-byte aligned arena: rows [rows][width] regions, the weights and the scale, all disjoint.
    alignas(64) static unsigned char arena[16U * 1024U * 1024U];
    constexpr std::size_t row_bytes = std::size_t{rows} * width * 4U;
    const auto at = [](std::size_t offset) { return static_cast<void*>(arena + offset); };
    cb::Args base;
    base.raw = static_cast<const float*>(at(0U));
    base.bank0 = static_cast<const float*>(at(1U * 1048576U));
    base.bank1 = static_cast<const float*>(at(2U * 1048576U));
    base.query = static_cast<const float*>(at(3U * 1048576U));
    base.down = static_cast<const std::uint16_t*>(at(4U * 1048576U));
    base.forget = static_cast<const std::uint16_t*>(at(5U * 1048576U));
    base.gain = static_cast<const std::uint16_t*>(at(6U * 1048576U));
    base.scale = static_cast<const std::uint16_t*>(at(7U * 1048576U));
    base.output = static_cast<float*>(at(8U * 1048576U));
    base.rows = rows;
    base.width = width;
    base.rank = rank;
    base.operand_epsilon = 1.0e-6F;
    base.norm_epsilon = 1.0e-6F;
    base.round_operands = true;
    base.round_latent = true;
    base.scratch = static_cast<float*>(at(10U * 1048576U));
    base.scratch_elements = cb::scratch_elements_for(rows, width);
    static_assert(row_bytes < 1048576U);

    expect("banks", cb::admits(base), true);
    auto wide = base;
    wide.rows = 64U;
    wide.scratch_elements = cb::scratch_elements_for(wide.rows, width);
    expect("wide needs a row limit", cb::admits(wide), false);
    expect("wide exact", cb::admits(wide, 64U), true);
    expect("wide too few rows", cb::admits(wide, 63U), false);
    --wide.scratch_elements;
    expect("wide undersized scratch", cb::admits(wide, 64U), false);
    wide.rows = cb::kMaxGridRows + 1U;
    expect("wide grid overflow", cb::admits(wide, wide.rows), false);
    constexpr unsigned wide_rows = 512U;
    alignas(64) static float inputs[3U * wide_rows * width];
    alignas(64) static float scratch[cb::scratch_elements_for(wide_rows, width)];
    auto wide_verify = base;
    wide_verify.raw = inputs;
    wide_verify.message = inputs + wide_rows * width;
    wide_verify.output = inputs + 2U * wide_rows * width;
    wide_verify.bank0 = wide_verify.bank1 = wide_verify.query = nullptr;
    wide_verify.rows = wide_rows;
    wide_verify.scratch = scratch;
    wide_verify.scratch_elements = std::size(scratch);
    expect("M512 wide controller", cuda::controller_block_wide_admits(wide_verify), true);
    for (unsigned first = 0U; first < wide_rows; first += cuda::kControllerWideMaxRows) {
        const auto panel = cuda::controller_block_panel(wide_verify, first);
        expect("M512 partitions into disjoint M128 panels",
            panel.rows == 128U && panel.raw == wide_verify.raw + first * width &&
            panel.scratch == scratch + cb::scratch_elements_for(first, width) &&
            cuda::controller_block_wide_admits(panel), true);
    }
    --wide_verify.scratch_elements;
    expect("M512 rejects short scratch", cuda::controller_block_wide_admits(wide_verify), false);
    // decode route policy: every row count of the band, nothing outside it
    expect("preferred 0", cb::preferred(0U), false);
    expect("preferred 1", cb::preferred(1U), true);
    expect("preferred 8", cb::preferred(8U), true);
    expect("preferred 9", cb::preferred(9U), true);
    expect("preferred 16", cb::preferred(16U), true);
    expect("preferred 17", cb::preferred(17U), false);
    auto a = base;
    a.bank0 = a.bank1 = nullptr;
    a.message = static_cast<const float*>(at(9U * 1048576U));
    expect("given message", cb::admits(a), true);
    a.bank0 = base.bank0;
    expect("message and one bank", cb::admits(a), false);
    a.bank1 = base.bank1;
    expect("message and both banks", cb::admits(a), false);
    a = base;
    a.bank1 = nullptr;
    expect("one bank", cb::admits(a), false);
    a = base;
    a.bank0 = a.bank1 = nullptr;
    expect("no readout", cb::admits(a), false);
    a = base;
    a.query = nullptr;
    expect("banks without query", cb::admits(a), false);
    a = base;
    a.output = const_cast<float*>(base.raw);
    expect("in place", cb::admits(a), true);
    a = base;
    a.output = const_cast<float*>(base.raw) + width;
    expect("raw shifted by a row", cb::admits(a), false);
    a = base;
    a.output = const_cast<float*>(base.bank1);
    expect("output is a bank", cb::admits(a), false);
    a = base;
    a.scale = reinterpret_cast<const std::uint16_t*>(base.output) + 8;
    expect("scale inside output", cb::admits(a), false);
    a = base;
    a.rows = 16U;
    expect("16 rows on an 8-row scratch", cb::admits(a), false);
    a.scratch_elements = cb::scratch_elements_for(16U, width);
    expect("16 rows", cb::admits(a), true);
    a.rows = 17U;
    expect("17 rows", cb::admits(a), false);
    a.rows = 0U;
    expect("0 rows", cb::admits(a), false);
    a = base;
    a.width = 2048U;
    expect("width not instantiated", cb::admits(a), false);
    a = base;
    a.rank = 32U;
    expect("rank 32", cb::admits(a), false);
    a = base;
    a.round_latent = false;
    expect("unrounded latent", cb::admits(a), false);
    a = base;
    a.round_operands = false;
    expect("unrounded operands", cb::admits(a), false);
    a = base;
    a.norm_epsilon = 0.0F;
    expect("norm epsilon 0", cb::admits(a), false);
    a = base;
    a.operand_epsilon = -1.0F;
    expect("operand epsilon negative", cb::admits(a), false);
    a = base;
    a.down = reinterpret_cast<const std::uint16_t*>(reinterpret_cast<const unsigned char*>(base.down) + 2);
    expect("unaligned down", cb::admits(a), false);
    a = base;
    a.gain = nullptr;
    expect("null gain", cb::admits(a), false);

    // scratch rows apart from everything the launches read or write
    a = base;
    a.scratch = nullptr;
    expect("no scratch", cb::admits(a), false);
    a = base;
    a.scratch_elements -= 1U;
    expect("scratch one short", cb::admits(a), false);
    a = base;
    a.scratch = base.scratch + 1;
    expect("scratch unaligned", cb::admits(a), false);
    a = base;
    a.scratch = base.output + width;
    expect("scratch inside output", cb::admits(a), false);
    a = base;
    a.scratch = const_cast<float*>(base.bank1);
    expect("scratch is a bank", cb::admits(a), false);
    a = base;
    a.bank0 = a.bank1 = nullptr;
    a.message = base.scratch + 4U;
    expect("scratch over the message", cb::admits(a), false);
    a = base;
    a.scratch = reinterpret_cast<float*>(const_cast<std::uint16_t*>(base.gain));
    expect("scratch over gain", cb::admits(a), false);
    a = base;
    a.scratch = const_cast<float*>(base.query) - 8;
    expect("scratch over query", cb::admits(a), false);

    a = base;
    a.bank0 = a.bank1 = nullptr;
    a.query = nullptr;
    a.message = static_cast<const float*>(at(2U * 1048576U));
    a.output = const_cast<float*>(a.raw);
    for (unsigned count : {16U, 17U, 31U, 32U, 64U, 127U, 128U, 129U}) {
        a.rows = count;
        a.scratch_elements = cb::scratch_elements_for(count, width);
        expect("CUDA incumbent", cuda::controller_block_admits(a, false), count <= 16U);
        expect("CUDA Split-K geometry", cuda::controller_block_admits(a, true), count > 16U && count <= strix::exec::kWideVerifyMaxRows);
    }
    a.rows = 64U;
    a.scratch_elements = cb::scratch_elements_for(a.rows, width) - 1U;
    expect("CUDA Split-K scratch one word short", cuda::controller_block_admits(a, true), false);

    row_tile_oracle();

    if (failures == 0) std::printf("controller-block-plan: PASS\n");
    return failures == 0 ? 0 : 1;
}
