#pragma once
// CSR binding of the rotated integer W4A4 expert class (grouped-iu4a4-rot, contract core/iu4a4_rot.hpp) for engines whose
// routed prefill plan is an expert-major CSR of (prompt row, slot) assignments and whose experts are stored in any format
// the host can dequantise (GGUF banks). No kernel of its own for the GEMMs: gate / up and down are the grouped trait of
// core/iu4a4_dense.hpp (v_wmma_i32_16x16x16_iu4), the body Inkling2 (moe_core/grouped_iu4a4.hpp) and ERNIE
// (moe_core/grouped_row_iu4.hpp) run. FAST / TURBO class only: bits differ from every FP16 form; tier by gate v2.
//
//   weights      once at load, on the host: every expert matrix is dequantised to FP32 (the format's reference
//                arithmetic), optionally smoothed (lowprec::a4 folds), and requantised per output and 128-input block by
//                iu4a4_rot::requantise_values (fwht128, then the amax or mse_clip step, codes in [-7, 7]). Gate and up
//                form ONE image of 2 x intermediate outputs in the paired column order (iu4a4_rot::paired_column), so the
//                SwiGLU epilogue meets gate and up of an output in one lane.
//   activations  iu4a4_rot::quantise_row per row: the prompt rows once per call (gate / up read them through the plan's
//                assignment -> row map), then the activated rows h in plan order (down).
//   product      iu4a4_rot::dot per output: per activation group of 32 inputs one integer multiply-add, per 128-input
//                block one convert and one FMA with the weight step, one multiply by the row base at the end.
//   passes       full: prologue (FP32 token rows, destination map), token image, gate / up (h = activation(gate, up), FP32,
//                plan order), h image, non-finite check, down (round(y) stored at the destination row of each position).
//                gate / up only (a layer whose down keeps its incumbent kernel): after gate / up one launch copies each
//                h row to its destination row and hands the max |h| of every position to the view.
#include "core/iu4a4_rot.hpp"
#include "strix/moe/grouped_iu4_g64_class.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strix::moe_core::grouped_iu4a4_csr {

namespace rot = strix::core::iu4a4_rot;
inline constexpr unsigned kTileRows = 128U;  // rows per plan tile = one CTA of the grouped GEMM

[[nodiscard]] constexpr rot::WeightRule weight_rule(lowprec::a4::WeightRule rule) noexcept {
    return rule == lowprec::a4::WeightRule::mse_clip ? rot::WeightRule::mse_clip : rot::WeightRule::amax;
}
// Widest activation row of a pass: the row quantiser the binding runs (enqueue_quantise_rows, row_schedule: one wave per
// row up to 512 inputs, one CTA per row above) keeps a row in one CTA up to core::iu4a4_dense
// kCtaInputs = 24,576 inputs (checked by a static_assert in the HIP section).
inline constexpr unsigned kMaxWidth = grouped_iu4_g64::kRotMaxWidth;
[[nodiscard]] constexpr bool supported(unsigned hidden, unsigned intermediate) noexcept {
    return rot::dense_shape(hidden, 2U * intermediate) && (2U * intermediate) % 32U == 0U && rot::dense_shape(intermediate, hidden) &&
           hidden <= kMaxWidth && intermediate <= kMaxWidth;
}
// Step of output n, block b, in the order the GEMM stages them (= core::iu4a4_dense::step_index; the device test checks it).
[[nodiscard]] constexpr std::size_t step_index(unsigned b, unsigned n, unsigned outputs) noexcept {
    return ((std::size_t{b} * (outputs / 16U) + n / 16U) * 2U + (n % 2U)) * 8U + (n % 16U) / 2U;
}
// Rotated image of one matrix of `in` inputs and n outputs. row(source_row, out): the `in` FP32 values of a stored row;
// rotated column c reads source row paired_column(c, pair_rows) (pair_rows = 0: row c). codes: in * n / 2 bytes, zeroed
// by the caller; steps: n * (in / 128) floats.
template <class Row>
inline void build_matrix(const Row& row, unsigned in, unsigned n, unsigned pair_rows, rot::WeightRule rule, std::uint8_t* codes,
                         float* steps) {
    std::vector<float> w(in);
    for (unsigned c = 0; c < n; ++c) {
        row(pair_rows != 0U ? rot::paired_column(c, pair_rows) : c, w.data());
        for (unsigned b = 0; b < in / rot::kBlock; ++b) {
            const float* block = w.data() + std::size_t{b} * rot::kBlock;
            steps[step_index(b, c, n)] = rot::requantise_values([block](unsigned i) { return block[i]; }, b, c, n, codes, rule);
        }
    }
}
// CPU reference of one output (iu4a4_rot::dot on an image in the staged step order). Compile without FP contraction.
[[nodiscard]] inline float dot(const std::int8_t* acodes, const std::uint8_t* u, float base, const std::uint8_t* codes,
                               const float* steps, unsigned in, unsigned n, unsigned col) {
    std::int32_t c = 0;
    float acc = 0.0F;
    for (unsigned b = 0; b < in / rot::kBlock; ++b) {
        const rot::BlockCoef bc = rot::block_coef(u + b * rot::kGroupsPerBlock);
        std::int32_t t = bc.lead * c;
        for (unsigned g = 0; g < rot::kGroupsPerBlock; ++g) {
            for (unsigned i = 0; i < rot::kGroupA; ++i) {
                const unsigned k = b * rot::kBlock + g * rot::kGroupA + i;
                c += int{acodes[k]} * rot::pack_code(codes, k, col, n);
            }
            t += bc.e[g] * c;
        }
        acc = ::fmaf(static_cast<float>(t), steps[step_index(b, col, n)], acc);
    }
    return acc * base;
}

// Resident image of one layer's experts (device addresses). gate_up: expert e at codes + e * code_bytes(hidden, 2 I),
// steps + e * rot_step_count(hidden, 2 I); down likewise with (I, hidden), null when the layer's down is not in the class.
struct Image {
    const std::uint8_t* gate_up_codes{};
    const float* gate_up_steps{};
    const std::uint8_t* down_codes{};
    const float* down_steps{};
    const float* gate_inv_s{};  // optional [hidden]: the 1 / s of a gate / up smoothing fold, multiplied into the token rows
    unsigned experts{}, hidden{}, intermediate{};
};

// Device workspace of one pass over `rows` prompt rows and `assignments` positions, 256-byte aligned parts.
constexpr std::size_t align256(std::size_t v) noexcept { return (v + 255U) / 256U * 256U; }
constexpr std::size_t padded(std::size_t rows) noexcept { return (rows + 15U) / 16U * 16U; }
struct Workspace {
    std::size_t x{}, token_codes{}, token_u{}, token_base{}, inner_codes{}, inner_u{}, inner_base{}, h{}, map{}, bytes{};
};
[[nodiscard]] constexpr Workspace workspace(unsigned rows, unsigned assignments, unsigned hidden, unsigned intermediate) noexcept {
    Workspace w{};
    std::size_t at = 0;
    const auto take = [&](std::size_t bytes) { const std::size_t o = at; at += align256(bytes); return o; };
    w.x = take(std::size_t{rows} * hidden * 4U);
    w.token_codes = take(padded(rows) * hidden / 2U);
    w.token_u = take(padded(rows) * (hidden / rot::kBlock) * 4U);
    w.token_base = take(padded(rows) * 4U);
    w.inner_codes = take(padded(assignments) * intermediate / 2U);
    w.inner_u = take(padded(assignments) * (intermediate / rot::kBlock) * 4U);
    w.inner_base = take(padded(assignments) * 4U);
    w.h = take(std::size_t{assignments} * intermediate * 4U);
    w.map = take(std::size_t{assignments} * 4U);
    w.bytes = at;
    return w;
}
// Streamed image (HIP section: enqueue_stream_gguf): the weight steps of a layer (one FP32 per output and 128 inputs, the
// only part of the image that needs the weight rule's search) stay resident, built at load; the 4-bit codes are encoded
// right before each pass, from the stored experts at those steps, into one layer scratch. Bitwise the resident image.
struct StreamLayout {
    std::size_t gate_up_codes{}, down_codes{}, bytes{};
};
[[nodiscard]] constexpr StreamLayout stream_layout(unsigned experts, unsigned hidden, unsigned inter, bool down) noexcept {
    StreamLayout l{};
    std::size_t at = 0;
    const auto take = [&](std::size_t bytes) { const std::size_t o = at; at += align256(bytes); return o; };
    l.gate_up_codes = take(std::size_t{experts} * grouped_iu4_g64::code_bytes(hidden, 2U * inter));
    if (down) l.down_codes = take(std::size_t{experts} * grouped_iu4_g64::code_bytes(inter, hidden));
    l.bytes = at;
    return l;
}
// Resident step table of one layer: gate / up steps (experts x rot_step_count(hidden, 2 inter)), then down steps.
[[nodiscard]] constexpr std::size_t step_table_floats(unsigned experts, unsigned hidden, unsigned inter, bool down) noexcept {
    return std::size_t{experts} *
           (grouped_iu4_g64::rot_step_count(hidden, 2U * inter) + (down ? grouped_iu4_g64::rot_step_count(inter, hidden) : 0U));
}
// The Image of a layer scratch (codes) and its resident step table.
[[nodiscard]] inline Image stream_image(std::uint8_t* scratch, const float* steps, unsigned experts, unsigned hidden, unsigned inter,
                                        bool down, const float* gate_inv_s = nullptr) {
    const StreamLayout l = stream_layout(experts, hidden, inter, down);
    const float* down_steps = steps + std::size_t{experts} * grouped_iu4_g64::rot_step_count(hidden, 2U * inter);
    return {scratch + l.gate_up_codes, steps, down ? scratch + l.down_codes : nullptr, down ? down_steps : nullptr, gate_inv_s, experts,
            hidden, inter};
}
// GGUF types the device decodes (hip_ggml block_element): X(ggml type).
#define STRIX_W4A4_STREAM_GGUF_TYPES(X) X(2) X(6) X(8) X(10) X(11) X(12) X(13) X(14) X(16) X(18) X(20) X(21) X(22) X(23) X(42)
[[nodiscard]] constexpr bool gguf_streamable(std::uint32_t type) noexcept {
    switch (type) {
#define STRIX_W4A4_STREAM_CASE(T) case T:
        STRIX_W4A4_STREAM_GGUF_TYPES(STRIX_W4A4_STREAM_CASE) return true;
#undef STRIX_W4A4_STREAM_CASE
        default: return false;
    }
}
[[nodiscard]] constexpr unsigned max_tiles(unsigned assignments, unsigned experts) noexcept {
    const unsigned whole = experts + (assignments + kTileRows - 1U) / kTileRows;
    return assignments < whole ? assignments : whole;
}

}  // namespace strix::moe_core::grouped_iu4a4_csr

#if defined(__HIPCC__)
#include "core/iu4a4_dense.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/hip_ggml_weight_formats.hpp"

// View (the model adapter; trivially copyable, device members):
//   unsigned tile_count() const                 tiles of the plan, 0 when the plan failed
//   Tile tile(unsigned t) const                 {expert, first position, rows <= kTileRows}
//   const std::uint32_t* token_rows() const     position -> prompt row
//   float input(unsigned row, unsigned k) const FP32 value of input k of prompt row `row`
//   void fail_row(unsigned row) const           a non-finite input / activation of that prompt row
//   void fail_plan() const                      a tile outside the image or the positions (nothing of it is stored)
//   float activation(float gate, float up) const
//   float round(float v) const                  the stored form of one down output
//   std::uint32_t destination(unsigned pos) const   destination row index of position pos (see Destination)
//   void slot_max(unsigned pos, float m) const  gate / up only passes: max |h| of position pos
namespace strix::moe_core::grouped_iu4a4_csr::hip {

namespace dense = core::iu4a4_dense;
// step_index equals dense::step_index (not a constant expression there): the device test compares them.
static_assert(kTileRows == dense::kCtaTilesM * 16U, "a plan tile is one CTA of the grouped GEMM");

struct Tile { std::uint32_t expert, first, rows; };

// Two sources, as the kernel keeps what a source reads live across its K loop (it sits at 256 VGPRs): the gather side
// (gate / up: activation rows through the position -> prompt row map, outputs in plan order) and the scatter side (down:
// activation rows in plan order, outputs at the destination row of each position).
template <class View>
struct Operands {
    View v;
    const std::uint8_t* codes;
    const float* steps;
    std::size_t code_stride, step_stride;
    unsigned in, n, experts, assignments;
    float* out;
    std::size_t out_row;
    __device__ __forceinline__ bool active(unsigned t) const { return t < v.tile_count(); }
    // The tile, or rows = 0 when it names an expert outside the image or positions outside the pass.
    __device__ __forceinline__ Tile admit(unsigned t) const {
        const auto tile = v.tile(t);
        if (tile.expert < experts && tile.rows != 0U && tile.rows <= kTileRows && tile.first <= assignments &&
            tile.rows <= assignments - tile.first)
            return {tile.expert, tile.first, tile.rows};
        v.fail_plan();
        return {0U, 0U, 0U};
    }
    __device__ __forceinline__ dense::Weights weights(unsigned expert) const {
        return {codes + std::size_t{expert} * code_stride, steps + std::size_t{expert} * step_stride, in, n};
    }
};
template <class View>
struct GatherSource : Operands<View> {
    __device__ __forceinline__ dense::GroupCta bind(unsigned t) const {
        const Tile tile = this->admit(t);
        if (tile.rows == 0U) return {};  // no rows: the CTA leaves before its first barrier
        return {this->weights(tile.expert), this->v.token_rows(), tile.first, tile.rows,
                this->out + std::size_t{tile.first} * this->out_row, this->out_row, nullptr};
    }
};
template <class View>
struct ScatterSource : Operands<View> {
    const std::uint32_t* out_map;  // destination row of a position
    __device__ __forceinline__ dense::GroupCta bind(unsigned t) const {
        const Tile tile = this->admit(t);
        if (tile.rows == 0U) return {};
        return {this->weights(tile.expert), nullptr, tile.first, tile.rows, this->out, this->out_row, nullptr};
    }
    __device__ __forceinline__ std::size_t output_row(const dense::GroupCta& g, unsigned r) const { return out_map[g.first + r]; }
};
template <class View>
struct Swiglu {
    static constexpr bool kPaired = true;
    View v;
    __device__ __forceinline__ float operator()(float gate, float up) const { return v.activation(gate, up); }
};
template <class View>
struct Rounded : dense::PlainOut {
    View v;
    __device__ __forceinline__ float round(float value) const { return v.round(value); }
};

// Token rows as FP32 (times the optional 1 / s of a gate / up smoothing fold) and the destination map of the positions.
template <class View>
__global__ __launch_bounds__(256) void prologue_kernel(View v, unsigned rows, unsigned hidden, unsigned assignments,
                                                       const float* inv_s, float* x, std::uint32_t* map) {
#pragma clang fp contract(off)
    const std::size_t id = std::size_t{blockIdx.x} * 256U + threadIdx.x;
    if (id < assignments) map[id] = v.destination(static_cast<unsigned>(id));
    const std::size_t quads = std::size_t{rows} * (hidden / 4U);
    for (std::size_t q = id; q < quads; q += std::size_t{gridDim.x} * 256U) {
        const unsigned r = static_cast<unsigned>(q / (hidden / 4U)), k = static_cast<unsigned>(q % (hidden / 4U)) * 4U;
        bool bad = false;
#pragma unroll
        for (unsigned j = 0; j < 4U; ++j) {
            const float value = v.input(r, k + j);
            bad = bad || !isfinite(value);
            x[std::size_t{r} * hidden + k + j] = inv_s ? value * inv_s[k + j] : value;
        }
        if (bad) v.fail_row(r);
    }
}
// A non-finite activated row has a non-finite base (iu4a4_rot::quantise_row): fail its prompt row.
template <class View>
__global__ __launch_bounds__(256) void check_kernel(View v, unsigned assignments, const float* base) {
    const unsigned a = blockIdx.x * 256U + threadIdx.x;
    if (a < assignments && !isfinite(base[a])) v.fail_row(v.token_rows()[a]);
}
// Gate / up only passes: one wave per position copies its h row (plan order) to its destination row and hands max |h|
// to the view.
template <class View>
__global__ __launch_bounds__(256) void slot_rows_kernel(View v, unsigned assignments, unsigned intermediate, const float* h,
                                                        float* dest, std::size_t unit, const std::uint32_t* map) {
    const unsigned a = blockIdx.x * 8U + threadIdx.x / 32U, lane = threadIdx.x & 31U;
    if (a >= assignments) return;
    const float* row = h + std::size_t{a} * intermediate;
    float* out = dest + std::size_t{map[a]} * unit;
    float m = 0.0F;
    bool bad = false;
    for (unsigned k = lane; k < intermediate; k += 32U) {
        const float value = row[k];
        out[k] = value;
        bad = bad || !isfinite(value);
        m = fmaxf(m, fabsf(value));
    }
#pragma unroll
    for (int delta = 16; delta > 0; delta /= 2) m = fmaxf(m, __shfl_xor(m, delta));
    if (bad) v.fail_row(v.token_rows()[a]);
    if (lane == 0U) v.slot_max(a, m);
}

struct Status {
    hipError_t status;
    const char* stage;
};
// Destination rows of a pass: row of position p at base + view.destination(p) * unit floats (unit * 4 bytes and base
// 16-byte aligned keep the 16-byte stores of the epilogue).
struct Destination {
    float* base;
    std::size_t unit;
};

// One pass on stream s (see the header). down = true: full pass, `dest` takes the down outputs (hidden values per
// position). down = false: `dest` takes h (intermediate values per position) and the view receives slot_max.
// ws: workspace(rows, assignments, hidden, intermediate).bytes, 256-byte aligned. tiles: grid bound on live tiles
// (max_tiles). between(): after the gate / up launch is enqueued (full passes).
template <class View, class Between>
inline Status launch(const View& view, const Image& image, unsigned rows, unsigned assignments, unsigned tiles, bool down,
                     Destination dest, std::uint8_t* ws, hipStream_t s, Between between) {
    const unsigned hidden = image.hidden, inter = image.intermediate;
    if (!ws || reinterpret_cast<std::uintptr_t>(ws) % 256U != 0U || rows == 0U || assignments == 0U || tiles == 0U ||
        !supported(hidden, inter) || image.experts == 0U || !image.gate_up_codes || !image.gate_up_steps ||
        (down && (!image.down_codes || !image.down_steps)) || !dest.base || dest.unit == 0U ||
        !dense::grouped_supported(hidden, 2U * inter, true, tiles, kTileRows) ||
        !dense::grouped_supported(inter, hidden, false, tiles, kTileRows))
        return {hipErrorInvalidValue, "w4a4 rot admission"};
    const Workspace w = workspace(rows, assignments, hidden, inter);
    auto* x = reinterpret_cast<float*>(ws + w.x);
    auto* h = reinterpret_cast<float*>(ws + w.h);
    auto* map = reinterpret_cast<std::uint32_t*>(ws + w.map);
    const dense::Act tokens{ws + w.token_codes, reinterpret_cast<std::uint32_t*>(ws + w.token_u),
                            reinterpret_cast<float*>(ws + w.token_base), rows, hidden};
    const dense::Act inner{ws + w.inner_codes, reinterpret_cast<std::uint32_t*>(ws + w.inner_u),
                           reinterpret_cast<float*>(ws + w.inner_base), assignments, inter};
    const std::size_t work = std::size_t{rows} * (hidden / 4U) > assignments ? std::size_t{rows} * (hidden / 4U) : assignments;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (prologue_kernel<View>), dim3(static_cast<unsigned>((work + 255U) / 256U)), dim3(256), 0, s,
                         view, rows, hidden, assignments, image.gate_inv_s, x, map);
    if (const auto e = hipGetLastError(); e != hipSuccess) return {e, "w4a4 rot prologue"};
    dense::enqueue_quantise_rows(x, hidden, tokens, s);
    if (const auto e = hipGetLastError(); e != hipSuccess) return {e, "w4a4 rot token image"};
    GatherSource<View> gate{};
    static_cast<Operands<View>&>(gate) = {view, image.gate_up_codes, image.gate_up_steps, grouped_iu4_g64::code_bytes(hidden, 2U * inter),
                                          grouped_iu4_g64::rot_step_count(hidden, 2U * inter), hidden, 2U * inter, image.experts,
                                          assignments, h, inter};
    dense::enqueue_grouped_gemm(gate, tiles, kTileRows, 2U * inter, tokens, s, Swiglu<View>{view});
    if (const auto e = hipGetLastError(); e != hipSuccess) return {e, "w4a4 rot paired gate/up"};
    if (!down) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (slot_rows_kernel<View>), dim3((assignments + 7U) / 8U), dim3(256), 0, s, view, assignments,
                             inter, static_cast<const float*>(h), dest.base, dest.unit, static_cast<const std::uint32_t*>(map));
        return {hipGetLastError(), "w4a4 rot slot rows"};
    }
    between();
    dense::enqueue_quantise_rows(h, inter, inner, s);
    if (const auto e = hipGetLastError(); e != hipSuccess) return {e, "w4a4 rot h image"};
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (check_kernel<View>), dim3((assignments + 255U) / 256U), dim3(256), 0, s, view, assignments,
                         static_cast<const float*>(inner.base));
    if (const auto e = hipGetLastError(); e != hipSuccess) return {e, "w4a4 rot h check"};
    ScatterSource<View> dn{};
    static_cast<Operands<View>&>(dn) = {view, image.down_codes, image.down_steps, grouped_iu4_g64::code_bytes(inter, hidden),
                                        grouped_iu4_g64::rot_step_count(inter, hidden), inter, hidden, image.experts, assignments,
                                        dest.base, dest.unit};
    dn.out_map = map;
    Rounded<View> rounded{};
    rounded.v = view;
    dense::enqueue_grouped_gemm(dn, tiles, kTileRows, hidden, inner, s, rounded);
    return {hipGetLastError(), "w4a4 rot down"};
}

// ---- Streamed image: the codes of the layer's rot image encoded right before its pass, from the stored experts, at the
// layer's resident steps (see stream_layout). The rule is the resident build's (build_matrix: the source row of rotated
// column c, the folds in the host order; codes = a4_code_f of the rotated value at the block's step, the codes
// requantise_values left at that step); only the element decode runs on the device (hip_ggml block_element, or the
// engine's own Source).
//
// One half-wave per (column, block) and expert, in the lane form of the rotation the activation quantisers run
// (a4_tiles::Emu<32, true>::fwht, bitwise iu4a4_rot's fwht128): lane l of the half holds inputs 8 l .. 8 l + 7 of the
// block, so a lane decodes 8 values, rotates them with its 15 partners and writes its 8 codes as the 4 adjacent bytes
// pack_byte gives them. No lane holds a whole block (no scratch); the step is read, never searched.
// Src::column(e, col, b) -> a functor f(i) = input b * kBlock + i of the source column that becomes rotated column col of
// expert e (folds applied).
static_assert(kMaxWidth <= dense::detail::kCtaInputs, "the binding's row quantiser holds a row of kMaxWidth inputs in one CTA");
// The 8 inputs i0 .. i0 + 7 of a lane: a column with run8 (the stored GGUF sources: one scale decode per run) fills them at
// once, any other column value by value; both give the same bits.
template <class Column>
__device__ __forceinline__ auto column_run8(const Column& c, unsigned i0, float (&v)[8], int) -> decltype(c.run8(i0, v), void()) {
    c.run8(i0, v);
}
template <class Column>
__device__ __forceinline__ void column_run8(const Column& c, unsigned i0, float (&v)[8], long) {
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) v[j] = c(i0 + j);
}
template <class Src>
__global__ __launch_bounds__(256) void stream_codes_kernel(Src src, unsigned in, unsigned n, std::uint8_t* __restrict__ codes,
                                                           const float* __restrict__ steps, std::size_t code_stride,
                                                           std::size_t step_stride) {
#pragma clang fp contract(off)
    // 32-bit item index: the launch holds n * (in / 128) items in a 32-bit grid (enqueue_stream_matrix).
    const unsigned item = blockIdx.x * 16U + threadIdx.x / 16U;
    const unsigned sub = threadIdx.x % 16U, blocks = in / rot::kBlock, e = blockIdx.y;
    const bool live = item < n * blocks;  // every lane runs the shuffles; a dead half stores nothing
    const unsigned col = live ? item % n : 0U, b = live ? item / n : 0U;
    float v[8];
    if (live) {
        column_run8(src.column(e, col, b), sub * 8U, v, 0);
    } else {
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) v[j] = 0.0F;
    }
    core::a4_tiles::Emu<32U, true>::fwht(v);
    if (!live) return;
    const float step = steps[std::size_t{e} * step_stride + step_index(b, col, n)];
    std::uint32_t word = 0;
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j)
        word |= (static_cast<std::uint32_t>(core::integer_math::a4_code_f(v[j], step)) & 15U) << (4U * j);
    // Inputs k .. k + 7 (k = b * 128 + 8 sub, k % 16 = 0 or 8) are bytes pack_byte(k) .. + 3 of the column: nibble k & 1.
    *reinterpret_cast<std::uint32_t*>(codes + std::size_t{e} * code_stride + rot::pack_byte(b * rot::kBlock + sub * 8U, col, n)) = word;
}
template <class Src>
inline hipError_t enqueue_stream_matrix(const Src& src, unsigned experts, unsigned in, unsigned n, std::uint8_t* codes,
                                        const float* steps, hipStream_t s) {
    if (experts == 0U || experts > 65535U || !codes || !steps || !rot::dense_shape(in, n) ||
        reinterpret_cast<std::uintptr_t>(codes) % 4U != 0U)
        return hipErrorInvalidValue;
    const std::size_t items = std::size_t(n) * (in / rot::kBlock);
    if (items > 0xFFFFFFFFULL - 15U) return hipErrorInvalidValue;  // the kernel's 32-bit item index
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (stream_codes_kernel<Src>), dim3(static_cast<unsigned>((items + 15U) / 16U), experts), dim3(256), 0, s,
                         src, in, n, codes, steps, grouped_iu4_g64::code_bytes(in, n), grouped_iu4_g64::rot_step_count(in, n));
    return hipGetLastError();
}

// Stored GGUF expert banks: expert e, row r of a matrix at base + e * expert_bytes + r * row_bytes (row = one output).
struct StoredMatrix {
    const std::uint8_t* base{};
    std::size_t expert_bytes{}, row_bytes{};
    __device__ __forceinline__ const std::uint8_t* row(unsigned e, unsigned r) const {
        return base + std::size_t{e} * expert_bytes + std::size_t{r} * row_bytes;
    }
};
// The smoothing folds of the image, in the host build's order (lowprec::a4 fold_gate_up_smoothing, then
// fold_down_smoothing): gate / up input k times gate_s[k]; up row i times down_inv[e * inter + i] (= 1 / s_i, the host's
// reciprocal); down input i times down_s[e * inter + i]. Null: no fold.
struct Folds {
    const float* gate_s{};
    const float* down_inv{};
    const float* down_s{};
};
template <std::uint32_t Type>
struct GgufPairedSource {  // rotated column c of the paired image reads source row paired_column(c, inter): gate rows, then up
    StoredMatrix gate, up;
    unsigned hidden, inter;
    Folds folds;
    struct Column {
        const std::uint8_t* p;
        const float* gs;  // gate / up input fold, or null
        float inv;        // the up row's down fold (1 / s), 1 without one
        unsigned hidden, k0;
        __device__ __forceinline__ float operator()(unsigned i) const {
            const unsigned k = k0 + i;
            float v = strix::hip_ggml::element<Type>(p, hidden, 0U, k);
            if (gs) v *= gs[k];
            return v * inv;  // times 1 is exact: the host fold order (gate / up fold, then the down fold)
        }
        __device__ __forceinline__ void run8(unsigned i0, float (&v)[8]) const {  // == operator()(i0 + j), bit for bit
            const unsigned k = k0 + i0;
            strix::hip_ggml::run8<Type>(p, hidden, 0U, k, v);
#pragma unroll
            for (unsigned j = 0; j < 8U; ++j) {
                if (gs) v[j] *= gs[k + j];
                v[j] = v[j] * inv;
            }
        }
    };
    __device__ __forceinline__ Column column(unsigned e, unsigned col, unsigned b) const {
        const unsigned r = rot::paired_column(col, inter);
        const bool is_up = r >= inter;
        const unsigned row = is_up ? r - inter : r;
        const float inv = is_up && folds.down_inv ? folds.down_inv[std::size_t{e} * inter + row] : 1.0F;
        return {is_up ? up.row(e, row) : gate.row(e, row), folds.gate_s, inv, hidden, b * rot::kBlock};
    }
};
template <std::uint32_t Type>
struct GgufDownSource {
    StoredMatrix down;
    unsigned inter;
    Folds folds;
    struct Column {
        const std::uint8_t* p;
        const float* s;  // this expert's down fold, or null
        unsigned inter, k0;
        __device__ __forceinline__ float operator()(unsigned i) const {
            const unsigned k = k0 + i;
            const float v = strix::hip_ggml::element<Type>(p, inter, 0U, k);
            return s ? v * s[k] : v;
        }
        __device__ __forceinline__ void run8(unsigned i0, float (&v)[8]) const {  // == operator()(i0 + j), bit for bit
            const unsigned k = k0 + i0;
            strix::hip_ggml::run8<Type>(p, inter, 0U, k, v);
            if (s) {
#pragma unroll
                for (unsigned j = 0; j < 8U; ++j) v[j] = v[j] * s[k + j];
            }
        }
    };
    __device__ __forceinline__ Column column(unsigned e, unsigned col, unsigned b) const {
        return {down.row(e, col), folds.down_s ? folds.down_s + std::size_t{e} * inter : nullptr, inter, b * rot::kBlock};
    }
};
// The stored routed experts of one layer and their types (gate and up share one type).
struct StoredExperts {
    StoredMatrix gate, up, down;
    std::uint32_t gate_up_type{}, down_type{};
    Folds folds{};
};
// Encode the layer's codes into `scratch` (stream_layout bytes, 256-byte aligned) at its resident steps (step_table_floats,
// the order of stream_image) on stream s; down = false: gate / up only.
inline hipError_t enqueue_stream_gguf(const StoredExperts& w, unsigned experts, unsigned hidden, unsigned inter, bool down,
                                      const float* steps, std::uint8_t* scratch, hipStream_t s) {
    if (!scratch || !steps || reinterpret_cast<std::uintptr_t>(scratch) % 256U != 0U || !supported(hidden, inter) || !w.gate.base ||
        !w.up.base || (down && !w.down.base) || !gguf_streamable(w.gate_up_type) || (down && !gguf_streamable(w.down_type)))
        return hipErrorInvalidValue;
    const StreamLayout l = stream_layout(experts, hidden, inter, down);
    const float* down_steps = steps + std::size_t{experts} * grouped_iu4_g64::rot_step_count(hidden, 2U * inter);
    hipError_t status = hipErrorInvalidValue;
    switch (w.gate_up_type) {
#define STRIX_W4A4_STREAM_CASE(T)                                                                                              \
    case T:                                                                                                                    \
        status = enqueue_stream_matrix(GgufPairedSource<T>{w.gate, w.up, hidden, inter, w.folds}, experts, hidden, 2U * inter, \
                                       scratch + l.gate_up_codes, steps, s);                                                   \
        break;
        STRIX_W4A4_STREAM_GGUF_TYPES(STRIX_W4A4_STREAM_CASE)
#undef STRIX_W4A4_STREAM_CASE
        default: break;
    }
    if (status != hipSuccess || !down) return status;
    switch (w.down_type) {
#define STRIX_W4A4_STREAM_CASE(T)                                                                                              \
    case T:                                                                                                                    \
        return enqueue_stream_matrix(GgufDownSource<T>{w.down, inter, w.folds}, experts, inter, hidden, scratch + l.down_codes, \
                                     down_steps, s);
        STRIX_W4A4_STREAM_GGUF_TYPES(STRIX_W4A4_STREAM_CASE)
#undef STRIX_W4A4_STREAM_CASE
        default: return hipErrorInvalidValue;
    }
}

}  // namespace strix::moe_core::grouped_iu4a4_csr::hip
#endif
