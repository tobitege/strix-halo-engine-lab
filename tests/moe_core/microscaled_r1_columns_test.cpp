// Host check of the microscaled R1 decode geometry: for every backend geometry, the gate_up and down_combine grids
// store each output column exactly once, from its own weight row(s), and never read past the matrix. The per-row
// arithmetic keeps one accumulator per weight row. The paired down reference also checks the staged BF16 tail and
// stable expert combination bitwise.
#include "moe_core/microscaled_r1.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

namespace r1 = strix::moe_core::microscaled_r1;

bool check_gate(unsigned intermediate, unsigned columns) {
    std::vector<unsigned> stored(intermediate, 0U);
    const unsigned blocks = r1::gate_blocks(intermediate, columns);
    for (unsigned block = 0; block < blocks; ++block) {
        for (unsigned wave = 0; wave < r1::kWavesPerBlock; ++wave) {
            const unsigned col = r1::gate_first_column(block, wave, columns);
            if (col >= intermediate) continue;
            const unsigned live = intermediate - col;
            for (unsigned i = 0; i < 2U * columns; ++i) {
                if (r1::slot_row(col, i, columns, intermediate, live) >= 2U * intermediate) return false;
            }
            for (unsigned i = 0; i < columns && i < live; ++i) {
                if (r1::slot_row(col, i, columns, intermediate, live) != col + i) return false;
                if (r1::slot_row(col, columns + i, columns, intermediate, live) != intermediate + col + i) return false;
                ++stored[col + i];
            }
        }
    }
    for (unsigned count : stored)
        if (count != 1U) return false;
    return true;
}

bool check_down(unsigned hidden, unsigned columns) {
    std::vector<unsigned> stored(hidden, 0U);
    const unsigned blocks = r1::down_blocks(hidden, columns);
    for (unsigned block = 0; block < blocks; ++block) {
        const unsigned col = block * columns;
        if (col >= hidden) return false;  // the kernel has no early exit: every CTA must own a live column
        const unsigned live = hidden - col;
        for (unsigned i = 0; i < columns; ++i) {
            const unsigned row = r1::slot_row(col, i, columns, 0U, live);
            if (row >= hidden) return false;
            if (i < live) {
                if (row != col + i) return false;
                ++stored[col + i];
            }
        }
    }
    for (unsigned count : stored)
        if (count != 1U) return false;
    return true;
}

// Rows launch layout (kMaxRows): the activation row gate_up writes for assignment a = row * TopK + slot is the one
// down_combine of that row reads for the slot; ids / weights / input / output rows are disjoint and in range; one row
// keeps every offset at zero (the one-row launch is unchanged).
bool check_rows(unsigned rows, unsigned hidden, unsigned intermediate) {
    constexpr unsigned top_k = 8U;
    std::vector<unsigned> written(std::size_t{rows} * top_k, 0U), routed(std::size_t{rows} * top_k, 0U);
    std::vector<unsigned> inputs(rows, 0U), outputs(rows, 0U);
    for (unsigned a = 0; a < rows * top_k; ++a) {
        const auto at = r1::row_offsets<top_k>(a / top_k, hidden, intermediate);
        const std::size_t write = at.activation + std::size_t{a % top_k} * intermediate;
        if (write % intermediate != 0U || write / intermediate != a) return false;
        ++written[write / intermediate];
        if (at.route + a % top_k != a) return false;  // gate_up reads ids[a]
    }
    for (unsigned row = 0; row < rows; ++row) {
        const auto at = r1::row_offsets<top_k>(row, hidden, intermediate);
        if (row == 0U && (at.input || at.route || at.activation || at.output)) return false;
        if (at.input % hidden || at.input / hidden >= rows || at.output % hidden || at.output / hidden >= rows) return false;
        ++inputs[at.input / hidden];
        ++outputs[at.output / hidden];
        for (unsigned slot = 0; slot < top_k; ++slot) {
            const std::size_t read = at.activation + std::size_t{slot} * intermediate;
            if (read / intermediate != std::size_t{row} * top_k + slot || written[read / intermediate] != 1U) return false;
            ++routed[at.route + slot];
        }
    }
    for (unsigned count : routed)
        if (count != 1U) return false;
    for (unsigned row = 0; row < rows; ++row)
        if (inputs[row] != 1U || outputs[row] != 1U) return false;
    return true;
}

bool check_row_admission() {
    namespace packed = strix::weight::microscaled;
    const strix::moe_core::device_grouped::ExpertWeights matrix{};
    const unsigned ids[1]{};
    const float weights[1]{}, input[1]{};
    std::uint16_t activation[1]{};
    float output[1]{};
    const r1::Args args{&matrix, ids, weights, nullptr, input, activation, output, 128U, 2304U, 1152U, 4.0F, 25.0F};
    for (const auto& limits : {r1::kHipGridLimits, r1::kCudaGridLimits}) {
        if (r1::fits_rows<packed::MatrixFormat::nvfp4, 8U>(args, 0U, limits) ||
            r1::fits_rows<packed::MatrixFormat::nvfp4, 8U>(args, r1::kMaxRows + 1U, limits)) return false;
        for (unsigned rows = 1; rows <= r1::kMaxRows; ++rows)
            if (!r1::fits_rows<packed::MatrixFormat::nvfp4, 8U>(args, rows, limits) ||
                !r1::fits_rows<packed::MatrixFormat::mxfp8, 8U>(args, rows, limits)) return false;
    }
    return true;
}

// Staged union inputs (union_stage_slot / union_stage_bytes, HIP gate_up_union): every lane quad of a chunk takes 4
// slots no other value takes (inside the row's slots), 8-byte aligned (one Bf16Quad load) and contiguous; the 32 lanes'
// quads at one step of the streamed body hit 32 distinct LDS bank pairs; the CTA's bytes hold 4 rows under
// kUnionStageMaxBytes, 0 when the row is not whole chunks.
using MatrixFormat = strix::weight::microscaled::MatrixFormat;
template <MatrixFormat F>
bool check_union_stage_format(unsigned chunk) {
    for (unsigned width = chunk; width <= 4096U; width += chunk) {
        const unsigned slots = r1::union_stage_slot(width, chunk);
        std::vector<bool> used(slots, false);
        for (unsigned at = 0; at < width; at += 4U) {
            const unsigned slot = r1::union_stage_slot(at, chunk);
            if (slot % 4U != 0U || slot + 3U >= slots) return false;
            for (unsigned v = 0; v < 4U; ++v) {
                if (r1::union_stage_slot(at + v, chunk) != slot + v || used[slot + v]) return false;
                used[slot + v] = true;
            }
        }
        if (width >= 32U * chunk) {
            for (unsigned quad = 0; quad < chunk / 4U; ++quad) {
                std::vector<bool> banks(64U, false);
                for (unsigned lane = 0; lane < 32U; ++lane) {
                    const unsigned bank = (2U * r1::union_stage_slot(lane * chunk + 4U * quad, chunk) / 4U) % 64U;
                    if (banks[bank] || banks[(bank + 1U) % 64U]) return false;
                    banks[bank] = banks[(bank + 1U) % 64U] = true;
                }
            }
        }
        const unsigned want = 4U * slots * 2U;
        if (r1::union_stage_bytes<F, 4U>(width) != (want <= r1::kUnionStageMaxBytes ? want : 0U)) return false;
    }
    return r1::union_stage_bytes<F, 4U>(chunk + 1U) == 0U && r1::union_stage_bytes<F, 4U>(0U) == 0U;
}

float widen(std::uint16_t bits) {
    return std::bit_cast<float>(std::uint32_t{bits} << 16U);
}

// The incumbent lane chains and butterfly. A staged tail changes only the activation address.
template <MatrixFormat F>
float project(const r1::packed::PackedOperand<F>& weights, unsigned column, const std::uint16_t* input,
              const std::uint16_t* staged, unsigned start, unsigned width) {
    using Operand = r1::packed::PackedOperand<F>;
    constexpr unsigned chunk = Operand::kLaneValues;
    std::array<float, 32> lanes{};
    const auto address = weights.tile16_address(column, 0U);
    for (unsigned lane = 0; lane < lanes.size(); ++lane) {
        for (unsigned k = lane * chunk; k < width; k += 32U * chunk) {
            for (unsigned j = k; j < k + chunk; j += 2U) {
                const auto pair = weights.decode_pair(address.codes + j / Operand::kValuesPerCodeByte,
                    Operand::decode_scale(address.scale_code[j / Operand::kBlockColumns]));
                const auto* act = staged && j >= start ? staged + r1::union_stage_slot(j - start, chunk) : input + j;
                lanes[lane] = std::fma(widen(static_cast<std::uint16_t>(pair)), widen(act[0]), lanes[lane]);
                lanes[lane] = std::fma(widen(static_cast<std::uint16_t>(pair >> 16U)), widen(act[1]), lanes[lane]);
            }
        }
    }
    for (unsigned mask = 16U; mask != 0U; mask /= 2U) {
        const auto prior = lanes;
        for (unsigned lane = 0; lane < lanes.size(); ++lane) lanes[lane] = prior[lane] + prior[lane ^ mask];
    }
    return lanes[0];
}

template <MatrixFormat F>
bool check_paired_down(unsigned width) {
    using Operand = r1::packed::PackedOperand<F>;
    constexpr unsigned chunk = Operand::kLaneValues;
    // Partial final tile and scrambled, duplicate experts with distinct activations.
    constexpr unsigned columns = 21U, top_k = 8U;
    constexpr std::array<unsigned, top_k> ids{6U, 4U, 1U, 4U, 7U, 3U, 0U, 2U};
    constexpr std::array<float, top_k> route_weights{0.01F, 0.03F, -0.13F, 0.31F, 0.19F, 0.07F, 0.13F, 0.05F};
    const auto codes_per_row = width / Operand::kValuesPerCodeByte;
    const auto scales_per_row = width / Operand::kBlockColumns;
    std::vector<std::uint8_t> codes(top_k * columns * codes_per_row);
    std::vector<std::uint8_t> scales(top_k * columns * scales_per_row);
    std::vector<std::uint16_t> activation(top_k * width);
    std::uint32_t state = 0x4bba41c9U;
    const auto next = [&] { state = 1664525U * state + 1013904223U; return state >> 16U; };
    for (auto& code : codes) {
        code = static_cast<std::uint8_t>(next());
        if constexpr (!Operand::kNvfp4) if ((code & 0x7fU) == 0x7fU) code ^= 1U;
    }
    for (auto& scale : scales) scale = static_cast<std::uint8_t>((Operand::kNvfp4 ? 0x38U : 0x7bU) + next() % 7U);
    for (auto& value : activation) value = static_cast<std::uint16_t>(0x3900U + next() % 0x640U + (next() & 0x8000U));
    activation[0] = 0x8000U;
    activation[width - 1U] = 0x0001U;
    const unsigned tail = r1::paired_down_tail_values<F>(width);
    const unsigned stride = r1::paired_down_stage_stride<F>(width);
    const unsigned start = width - tail;
    std::vector<std::uint16_t> staged(top_k * stride);
    for (unsigned slot = 0; slot < top_k; ++slot) {
        for (unsigned k = 0; k < tail; k += r1::kPairedDownVectorValues) {
            const unsigned at = r1::union_stage_slot(k, chunk);
            if (at + r1::kPairedDownVectorValues > stride) return false;
            std::memcpy(staged.data() + slot * stride + at, activation.data() + slot * width + start + k,
                        r1::kPairedDownVectorValues * sizeof(std::uint16_t));
        }
    }
    const auto term = [&](unsigned slot, unsigned column, const std::uint16_t* stage) {
        const auto expert = ids[slot];
        const r1::packed::PackedMatrix matrix{codes.data() + expert * columns * codes_per_row,
            scales.data() + expert * columns * scales_per_row, columns, width, 1.0F};
        const float dot = project<F>(Operand{matrix}, column, activation.data() + slot * width, stage, start, width);
        return route_weights[slot] * widen(strix::weight::scalar_float::bf16_encode(dot));
    };
    std::array<unsigned, top_k> order{0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U};
    std::stable_sort(order.begin(), order.end(), [&](unsigned a, unsigned b) { return ids[a] < ids[b]; });
    std::array<std::array<float, top_k>, columns> terms{};
    std::array<std::array<unsigned, top_k>, columns> stores{};
    for (unsigned block = 0; block < r1::down_blocks(columns, r1::kPairedDownColumns); ++block) {
        for (unsigned wave = 0; wave < top_k * r1::kPairedDownGroups; ++wave) {
            const unsigned slot = r1::paired_down_slot(wave);
            const unsigned first = block * r1::kPairedDownColumns +
                                   r1::paired_down_group(wave) * r1::kHipGeometry.down_columns;
            unsigned rank = 0;
            for (unsigned i = 0; i < top_k; ++i) rank += ids[i] < ids[slot] || (ids[i] == ids[slot] && i < slot);
            for (unsigned i = 0; i < r1::kHipGeometry.down_columns && first + i < columns; ++i) {
                const unsigned col = first + i;
                ++stores[col][rank];
                terms[col][rank] = term(slot, col, tail ? staged.data() + slot * stride : nullptr);
                if (std::bit_cast<std::uint32_t>(terms[col][rank]) !=
                    std::bit_cast<std::uint32_t>(term(slot, col, nullptr))) return false;
            }
        }
    }
    for (unsigned col = 0; col < columns; ++col) {
        float reference = 0.0F, paired = 0.0F;
        for (unsigned i = 0; i < top_k; ++i) {
            if (stores[col][i] != 1U) return false;
            reference += term(order[i], col, nullptr);
            paired += terms[col][i];
        }
        if (std::bit_cast<std::uint32_t>(reference) != std::bit_cast<std::uint32_t>(paired) ||
            strix::weight::scalar_float::bf16_encode(reference) != strix::weight::scalar_float::bf16_encode(paired))
            return false;
    }
    return true;
}

}  // namespace

int main() {
    if (!check_union_stage_format<MatrixFormat::nvfp4>(32U) || !check_union_stage_format<MatrixFormat::mxfp8>(16U)) {
        std::printf("FAIL union staged input layout\n");
        return 1;
    }
    // Inkling 2 Mini gate rows (hidden 2304): 4 staged inputs = 20 736 bytes of LDS per CTA.
    static_assert(r1::union_stage_bytes<MatrixFormat::nvfp4, 4U>(2304U) == 20736U);
    static_assert(r1::kUnionMinRows == 8U && r1::kUnionInputs<8U> == 4U && r1::kUnionInputs<16U> == 4U);
    static_assert(!r1::kUnionDown<MatrixFormat::nvfp4> && r1::kUnionDown<MatrixFormat::mxfp8>);
    static_assert(r1::cuda_union_stage_bytes<MatrixFormat::nvfp4>(2304U, 2U) == 20736U);
    static_assert(r1::cuda_union_stage_bytes<MatrixFormat::mxfp8>(2304U, 2U) == 38016U);
    static_assert(r1::cuda_union_stage_bytes<MatrixFormat::mxfp8>(1152U, 2U) == 19008U);
    static_assert(r1::cuda_union_stage_bytes<MatrixFormat::mxfp8>(4096U, 2U) == 0U);
    for (unsigned rows = 0; rows <= r1::kWideLaunchRows + 1U; ++rows) {
        const unsigned expected = rows == 8U ? 8U : (rows >= 9U && rows <= 16U ? 16U : 0U);
        const auto wide = rows > r1::kMaxLaunchRows && rows <= r1::kWideLaunchRows ? r1::kWideLaunchRows : expected;
        if (r1::decode_union_capacity(false, rows, true) != 0U || r1::decode_union_capacity(true, rows) != expected ||
            r1::decode_union_capacity(true, rows, true) != wide) {
            std::printf("FAIL union decode capacity %u\n", rows);
            return 1;
        }
    }
    static_assert(r1::kGeometry.gate_columns == r1::kCudaGeometry.gate_columns &&
                      r1::kGeometry.down_columns == r1::kCudaGeometry.down_columns,
                  "host / CUDA builds keep one row per wave");
    // HIP: gate_up streams 2 x gate_columns rows, down_combine down_columns rows per wave: same register shape.
    static_assert(2U * r1::kHipGeometry.gate_columns == r1::kHipGeometry.down_columns);
    // Inkling 2 Mini decode grids (hidden 2304, expert width 1152).
    static_assert(r1::gate_blocks(1152U, r1::kHipGeometry.gate_columns) == 72U);
    static_assert(r1::down_blocks(2304U, r1::kHipGeometry.down_columns) == 576U);
    static_assert(r1::gate_blocks(1152U, 1U) == 144U && r1::down_blocks(2304U, 1U) == 2304U);
    // Rows launch grid shared by decode rows and verify step rows: one gate_up CTA per (row, route slot), one
    // down_combine CTA per row, the same column blocks as one row.
    for (unsigned rows = 1U; rows <= 16U; ++rows) {
        const auto gate = r1::gate_up_grid(1152U, rows, 8U, r1::kCudaGeometry.gate_columns);
        const auto down = r1::down_combine_grid(2304U, rows, r1::kCudaGeometry.down_columns);
        if (gate.x != 72U || gate.y != rows * 8U || down.x != 576U || down.y != rows) {
            std::printf("FAIL rows grid %u\n", rows);
            return 1;
        }
    }

    const r1::Geometry geometries[] = {r1::kHipGeometry, r1::kCudaGeometry, {4U, 8U}, {3U, 3U}};
    // Model widths are multiples of the 16-column scale block (fits()); 48 is the fixture's short width.
    const unsigned widths[] = {16U, 48U, 1152U, 1536U, 2304U, 4096U, 7168U};
    unsigned failures = 0;
    for (const auto& geometry : geometries) {
        for (unsigned width : widths) {
            if (!check_gate(width, geometry.gate_columns)) {
                std::printf("FAIL gate width %u columns %u\n", width, geometry.gate_columns);
                ++failures;
            }
            if (!check_down(width, geometry.down_columns)) {
                std::printf("FAIL down width %u columns %u\n", width, geometry.down_columns);
                ++failures;
            }
        }
    }
    for (unsigned rows = 1; rows <= r1::kMaxRows; ++rows) {
        if (!check_rows(rows, 2304U, 1152U) || !check_rows(rows, 48U, 16U)) {
            std::printf("FAIL rows layout %u\n", rows);
            ++failures;
        }
    }
    if (!check_row_admission()) {
        std::printf("FAIL rows admission\n");
        ++failures;
    }
    static_assert(r1::paired_down_stage_stride<MatrixFormat::nvfp4>(1152U) == 144U);
    static_assert(r1::paired_down_stage_stride<MatrixFormat::mxfp8>(1152U) == 160U);
    static_assert(r1::paired_down_stage_stride<MatrixFormat::nvfp4>(1040U) == 0U);
    static_assert(r1::paired_down_stage_stride<MatrixFormat::nvfp4>(1312U) == 0U);
    for (unsigned width : {32U, 256U, 512U, 1024U, 1152U, 1312U}) {
        if (!check_paired_down<MatrixFormat::nvfp4>(width) || !check_paired_down<MatrixFormat::mxfp8>(width)) {
            std::printf("FAIL paired down bitwise width %u\n", width);
            ++failures;
        }
    }
    if (failures) return 1;
    std::printf("microscaled R1 geometry: every column stored once from its own rows (4 geometries x 7 widths), "
                "rows 1..%u layout and admission, paired NVFP4/MXFP8 down matches bitwise\n", r1::kMaxRows);
    return 0;
}
