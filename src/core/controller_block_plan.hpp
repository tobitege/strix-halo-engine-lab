#pragma once
// Plan of the fused low-rank controller (decode rows): the controller's readout, the two operand norms, the down
// projection, the [forget, gain] gate pair, the controller and the final norm that enqueue_low_rank_controller issues as
// six launches, as two launches with the bits of those launches. Host-side shapes only (no device header):
// the device bodies are in core/controller_block_rows.hpp.

#include <cstddef>
#include <cstdint>
#include <limits>

namespace strix::core::controller_block {

// Default crossover for callers that allow a different projection reduction on tall rows.
inline constexpr unsigned kMaxRows = 16U;
inline constexpr unsigned kMaxGridRows = 65535U;
inline constexpr unsigned kThreads = 256U;
// The gate launch: outputs per block (two steps of eight waves x eight outputs).
inline constexpr unsigned kGateOutputs = 128U;
// The gate pair's K is one 16-value chunk per lane of a four-lane group (the chunk order of the wave-sum form).
inline constexpr unsigned kGateLaneChunk = 16U;
inline constexpr unsigned kGateGroupLanes = 4U;

// Controller shape (row width, rank) of a model description the device bodies are instantiated for. `regs` is the
// values per thread of a row; every other shape is declined by row_regs / admits.
template <std::int64_t Width, std::int64_t Rank>
struct Shape {
    static_assert(Width > 0 && Width <= std::int64_t{std::numeric_limits<unsigned>::max()} && Rank > 0 &&
                  Rank <= std::int64_t{std::numeric_limits<unsigned>::max()});
    static constexpr unsigned width = static_cast<unsigned>(Width);
    static constexpr unsigned rank = static_cast<unsigned>(Rank);
    static constexpr unsigned regs = width / kThreads;
    static_assert(width % kThreads == 0U && width % kGateOutputs == 0U,
                  "rows split into whole thread values and gate blocks");
    static_assert(rank == kGateLaneChunk * kGateGroupLanes, "the gate pair's K is one chunk per lane of a group");
};
// The compiled controller shape (width 2304, rank 64). A model binds it from its engine adapter by checking its own
// descriptor (hidden, rank) against admits_shape (bound today by src/inkling2/inkling2_mini_config.hpp).
using InstantiatedShape = Shape<2304, 64>;
inline constexpr unsigned kRank = InstantiatedShape::rank;
// The down launch: one latent per wave of a 256-thread block, so kRank / 8 blocks per row.
inline constexpr unsigned kDownBlocks = kRank / (kThreads / 32U);
// Device form: two launches. (kDownBlocks, rows) blocks each recompute the row's readout and operand norms and produce
// eight latents; (width / kGateOutputs, rows) blocks each produce kGateOutputs gate sums and their controller values, and
// the last of a row's gate blocks to finish (device-scope ticket) runs the final norm over the whole row. The weight
// bytes spread over many compute units. gfx1151 bench (96 controllers with their own weights per graph, us per
// controller, rows 1 / 2 / 4 / 8 / 9 / 12 / 16): fused 15.5 / 15.9 / 17.7 / 22.3 / 22.2 / 30.8 / 32.1 against the four
// served launches 22.4 / 25.5 / 29.8 / 39.4 / 71.3 / 72.8 / 75.6 (and a one-block-per-row launch, 41.6-42.2 at every row
// count: one compute unit streams the 1.18 MB of weights). The decode route takes it at every row count of the band.
constexpr bool preferred(unsigned rows) noexcept { return rows >= 1U && rows <= kMaxRows; }

// Row-tile form (wide verify visits, rows up to the cohort table): the same two launches with the same x geometry
// (kDownBlocks down blocks, width / kGateOutputs gate blocks) over row tiles instead of rows, grid y = row_tiles(rows,
// tile). A down block loads its eight latents' down weights once and runs the rows of its tile in ascending order
// through the per-row prologue and lane chains; a gate block loads its forget / gain chunks once and runs the rows of
// its tile. The last tile holds rows % tile rows (the tail). Every row's values are those of the per-row form (same
// chains, same order, same final-norm row); only the number of weight loads changes. Tile 1 is the per-row form, which
// keeps its own kernels (an explicit request, never chosen by row count alone).
inline constexpr unsigned kMaxRowTile = 8U;
constexpr unsigned resolved_row_tile(unsigned rows, unsigned requested) noexcept {
    if (rows < 2U || requested < 2U) return 1U;
    const unsigned tile = requested < kMaxRowTile ? requested : kMaxRowTile;
    return tile < rows ? tile : rows;
}
constexpr unsigned row_tiles(unsigned rows, unsigned tile) noexcept { return tile == 0U ? 0U : (rows + tile - 1U) / tile; }
// First row and row count of tile `index` (the tail tile is short; an index past the rows holds none).
constexpr unsigned tile_first_row(unsigned tile, unsigned index) noexcept { return tile * index; }
constexpr unsigned tile_row_count(unsigned rows, unsigned tile, unsigned index) noexcept {
    const unsigned first = tile * index;
    return first >= rows ? 0U : (rows - first < tile ? rows - first : tile);
}

// Values per thread of a row (width / kThreads) for the widths the device body instantiates; 0 = not instantiated.
constexpr unsigned row_regs(unsigned width) noexcept {
    return width == InstantiatedShape::width ? InstantiatedShape::regs : 0U;
}
// A described controller (hidden width, rank) is the compiled shape.
constexpr bool admits_shape(unsigned width, unsigned rank) noexcept { return row_regs(width) != 0U && rank == kRank; }

struct Args {
    const float* raw{};       // [rows][width] residual rows (may be the output rows: read before they are stored)
    const float* bank0{};     // [rows][width] normalized readout banks; both null where `message` is given
    const float* bank1{};
    const float* message{};   // [rows][width] readout already produced (used when the banks are null)
    const float* query{};     // [width] learned readout row (banks only)
    const std::uint16_t* down{};    // [rank][2 * width] BF16
    const std::uint16_t* forget{};  // [width][rank] BF16
    const std::uint16_t* gain{};    // [width][rank] BF16
    const std::uint16_t* scale{};   // [width] BF16 final norm scale
    float* output{};          // [rows][width]
    unsigned rows{};
    unsigned width{};
    unsigned rank{};
    float operand_epsilon{};  // epsilon of the two operand norms
    float norm_epsilon{};     // epsilon of the final norm
    bool round_operands{};    // the down operands are BF16-rounded (the only form the device body runs)
    bool round_latent{};      // the latent is BF16-rounded (likewise)
    float* scratch{};         // rows the launches write and read (scratch_elements_for); apart from every row above
    std::size_t scratch_elements{};
};

// Scratch (floats): [rows][width] controller rows, [rows][width] readout rows (banks form), [rows][kRank] latents, then
// one 32-bit ticket per row (the down launch zeroes it, the gate launch counts its blocks on it).
constexpr std::size_t scratch_elements_for(unsigned rows, unsigned width) noexcept {
    return std::size_t{rows} * (2U * std::size_t{width} + kRank + 1U);
}

// Scratch layout (float offsets; the one place the device bodies of every backend read it from): [rows][width] controller
// values, [rows][width] readout rows (banks form), [rows][kRank] latents, then the tickets.
constexpr std::size_t controlled_offset() noexcept { return 0U; }
constexpr std::size_t latent_offset(unsigned rows, unsigned width) noexcept { return 2U * std::size_t{rows} * width; }
constexpr std::size_t ticket_offset(unsigned rows, unsigned width) noexcept {
    return latent_offset(rows, width) + std::size_t{rows} * kRank;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
// Views of the shared scratch layout. Each device body applies its row offset.
struct SplitRows {
    float* controlled;  // [rows][width] controller values (input of the final norm)
    float* message;     // [rows][width] readout message (banks form)
    float* latent;      // [rows][kRank]
    unsigned* ticket;   // [rows]
};
__device__ __forceinline__ SplitRows split_rows(const Args& a) {
    const std::size_t rows = std::size_t{a.rows} * a.width;
    float* const latent = a.scratch + 2U * rows;
    return {a.scratch, a.scratch + rows, latent, reinterpret_cast<unsigned*>(latent + std::size_t{a.rows} * kRank)};
}
#endif

namespace detail {
inline bool overlaps(const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes) noexcept {
    const auto a0 = reinterpret_cast<std::uintptr_t>(a), b0 = reinterpret_cast<std::uintptr_t>(b);
    return !(a0 + a_bytes <= b0 || b0 + b_bytes <= a0);
}
}  // namespace detail

// Admission: the shape the device body is built for, 16-byte aligned weight rows, output apart from everything the
// blocks read, except that the raw rows may be the output rows (the final norm stores a row after every block of the row
// has read it), and a 16-byte aligned scratch of scratch_elements_for apart from every row and weight.
inline bool admits(const Args& a, unsigned row_limit = kMaxRows) noexcept {
    const bool banks = a.bank0 != nullptr && a.bank1 != nullptr && a.message == nullptr;
    const bool given = a.message != nullptr && a.bank0 == nullptr && a.bank1 == nullptr;
    if ((!banks && !given) || !a.raw || !a.down || !a.forget || !a.gain || !a.scale || !a.output || (banks && !a.query))
        return false;
    if (a.rows == 0U || a.rows > row_limit || a.rows > kMaxGridRows || a.rank != kRank || row_regs(a.width) == 0U ||
        !a.round_operands || !a.round_latent || !(a.operand_epsilon > 0.0F) || !(a.norm_epsilon > 0.0F) ||
        a.operand_epsilon == std::numeric_limits<float>::infinity() ||
        a.norm_epsilon == std::numeric_limits<float>::infinity())
        return false;
    const auto aligned = [](const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 16U == 0U; };
    if (!aligned(a.down) || !aligned(a.forget) || !aligned(a.gain)) return false;
    const std::size_t rows_bytes = std::size_t{a.rows} * a.width * sizeof(float);
    const std::size_t row_bytes = std::size_t{a.width} * sizeof(float);
    const std::size_t weight_bytes[] = {std::size_t{a.rank} * 2U * a.width * 2U, std::size_t{a.width} * a.rank * 2U,
                                        std::size_t{a.width} * a.rank * 2U, std::size_t{a.width} * 2U};
    const void* const weights[] = {a.down, a.forget, a.gain, a.scale};
    for (unsigned i = 0; i < 4U; ++i)
        if (detail::overlaps(a.output, rows_bytes, weights[i], weight_bytes[i])) return false;
    if (a.raw != a.output && detail::overlaps(a.output, rows_bytes, a.raw, rows_bytes)) return false;
    const float* const operands[] = {a.bank0, a.bank1, a.message};
    for (const float* p : operands)
        if (p && detail::overlaps(a.output, rows_bytes, p, rows_bytes)) return false;
    if (a.query && detail::overlaps(a.output, rows_bytes, a.query, row_bytes)) return false;
    if (a.width % kGateOutputs != 0U || !a.scratch) return false;
    const std::size_t need = scratch_elements_for(a.rows, a.width);
    if (a.scratch_elements < need || !aligned(a.scratch)) return false;
    const std::size_t scratch_bytes = need * sizeof(float);
    const float* const rows[] = {a.raw, a.bank0, a.bank1, a.message, a.output};
    for (const float* p : rows)
        if (p && detail::overlaps(a.scratch, scratch_bytes, p, rows_bytes)) return false;
    if (a.query && detail::overlaps(a.scratch, scratch_bytes, a.query, row_bytes)) return false;
    for (unsigned i = 0; i < 4U; ++i)
        if (detail::overlaps(a.scratch, scratch_bytes, weights[i], weight_bytes[i])) return false;
    return true;
}

// Controllers of one visit that share their row count (the q / k / v layer inputs): one launch, the stream in the grid's
// z dimension. Each stream keeps its own Args (weights, rows, scratch), so its stored values are those of its own
// two-launch form; the streams run concurrently, so what one writes is apart from everything another touches.
inline constexpr unsigned kMaxStreams = 3U;
struct Streams {
    Args args[kMaxStreams];
    unsigned count;
};

inline bool streams_admit(const Streams& s, unsigned row_limit = kMaxRows) noexcept {
    if (s.count == 0U || s.count > kMaxStreams) return false;
    for (unsigned i = 0; i < s.count; ++i)
        if (!admits(s.args[i], row_limit) || s.args[i].rows != s.args[0].rows || s.args[i].width != s.args[0].width)
            return false;
    const std::size_t rows_bytes = std::size_t{s.args[0].rows} * s.args[0].width * sizeof(float);
    const std::size_t scratch_bytes = scratch_elements_for(s.args[0].rows, s.args[0].width) * sizeof(float);
    for (unsigned i = 0; i < s.count; ++i)
        for (unsigned j = 0; j < s.count; ++j) {
            if (i == j) continue;
            const Args& a = s.args[i];
            const Args& b = s.args[j];
            const float* const reads[] = {b.raw, b.bank0, b.bank1, b.message, b.output};
            for (const float* p : reads)
                if (p && (detail::overlaps(a.output, rows_bytes, p, rows_bytes) ||
                          detail::overlaps(a.scratch, scratch_bytes, p, rows_bytes)))
                    return false;
            if (detail::overlaps(a.output, rows_bytes, b.scratch, scratch_bytes) ||
                detail::overlaps(a.scratch, scratch_bytes, b.scratch, scratch_bytes))
                return false;
        }
    return true;
}

// One-launch form of one row (a controller site): the down and gate blocks of every stream in one grid,
// (kDownBlocks + width / kGateOutputs, 1, count). The down blocks of a stream count themselves on the stream's counter;
// that stream's gate blocks wait for kDownBlocks, then count on, and the last one runs the final norm and returns the
// counter to zero. Every wait is on blocks of a lower linear block index (dispatched first). `counters` holds count
// device words that are zero before the launch (zero them once at allocation; every launch leaves them zero).
inline bool one_launch_admits(const Streams& s, const unsigned* counters, unsigned row_limit = kMaxRows) noexcept {
    if (!counters || reinterpret_cast<std::uintptr_t>(counters) % alignof(unsigned) != 0U) return false;
    if (!streams_admit(s, row_limit) || s.args[0].rows != 1U) return false;
    const std::size_t counter_bytes = std::size_t{s.count} * sizeof(unsigned);
    const std::size_t row_bytes = std::size_t{s.args[0].width} * sizeof(float);
    const std::size_t scratch_bytes = scratch_elements_for(1U, s.args[0].width) * sizeof(float);
    for (unsigned i = 0; i < s.count; ++i) {
        const Args& a = s.args[i];
        const float* const rows[] = {a.raw, a.bank0, a.bank1, a.message, a.output};
        for (const float* p : rows)
            if (p && detail::overlaps(counters, counter_bytes, p, row_bytes)) return false;
        if (detail::overlaps(counters, counter_bytes, a.scratch, scratch_bytes)) return false;
    }
    return true;
}

}  // namespace strix::core::controller_block
