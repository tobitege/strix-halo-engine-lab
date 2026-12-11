#pragma once

#include "strix/weight/formats/microscaled.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__GNUC__) || defined(__clang__)
#define STRIX_PRETILE_COPY __builtin_memcpy
#define STRIX_PRETILE_ALIGNED __builtin_assume_aligned
#else
#include <cstring>
#define STRIX_PRETILE_COPY std::memcpy
#define STRIX_PRETILE_ALIGNED(pointer, alignment) (pointer)
#endif

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRIX_PRETILE_HD __host__ __device__
#else
#define STRIX_PRETILE_HD
#endif

namespace strix::core::microscaled_pretile {

namespace packed = weight::microscaled;
using Nvfp4 = packed::PackedOperand<packed::MatrixFormat::nvfp4>;

inline constexpr unsigned kColumns = 32U;
inline constexpr unsigned kInputs = Nvfp4::kStageColumns;
inline constexpr unsigned kVectorBytes = 16U;
inline constexpr unsigned kScaleBytes = kInputs / Nvfp4::kBlockColumns;
inline constexpr unsigned kPanelBytes = kColumns * (2U * kVectorBytes + kScaleBytes);

inline constexpr unsigned kWideColumns = 128U;

constexpr std::size_t matrix_bytes(std::size_t inputs, std::size_t outputs, unsigned columns = kColumns) {
    if ((columns != kColumns && columns != kWideColumns) || inputs == 0U || outputs == 0U ||
        inputs % kInputs != 0U || outputs % columns != 0U ||
        outputs / kColumns > std::numeric_limits<std::size_t>::max() / kPanelBytes / (inputs / kInputs))
        return 0U;
    return outputs / kColumns * (inputs / kInputs) * kPanelBytes;
}

// Paired gate/up panels store gate c..c+15 followed by the matching up columns.
// Plain down panels use logical output order. Each panel keeps K64 stages
// consecutive, with two planes of 16-byte code vectors and one scale dword plane.
template<bool Paired>
STRIX_PRETILE_HD constexpr unsigned panel_column(unsigned column, unsigned outputs) {
    if constexpr (!Paired) return column;
    const unsigned half = outputs / 2U;
    const unsigned local = column % half;
    return 32U * (local / 16U) + local % 16U + (column >= half ? 16U : 0U);
}

template<bool Paired>
STRIX_PRETILE_HD constexpr unsigned logical_column(unsigned column, unsigned outputs) {
    if constexpr (!Paired) return column;
    return column / 32U * 16U + column % 16U + (column % 32U >= 16U ? outputs / 2U : 0U);
}

STRIX_PRETILE_HD constexpr std::size_t panel_offset(unsigned inputs, unsigned column, unsigned k) {
    return (std::size_t{column / kColumns} * (inputs / kInputs) + k / kInputs) * kPanelBytes;
}

template<class Byte>
struct Lane {
    Byte *lo, *hi, *scales;
};

template<class Byte>
STRIX_PRETILE_HD Lane<Byte> address(Byte* image, unsigned inputs, unsigned column, unsigned k) {
    auto* panel = image + panel_offset(inputs, column, k);
    const auto lane = column % kColumns;
    return {panel + lane * kVectorBytes, panel + (kColumns + lane) * kVectorBytes,
            panel + 2U * kColumns * kVectorBytes + lane * kScaleBytes};
}

template<class To, class From>
STRIX_PRETILE_HD void copy_vector(To* to, const From* from) {
#if defined(__HIP_DEVICE_COMPILE__)
    STRIX_PRETILE_COPY(STRIX_PRETILE_ALIGNED(to, kVectorBytes), STRIX_PRETILE_ALIGNED(from, kVectorBytes),
                     kVectorBytes);
#else
    STRIX_PRETILE_COPY(to, from, kVectorBytes);
#endif
}

template<bool Paired>
struct Operand : Nvfp4 {
    const std::uint8_t* image;

    STRIX_PRETILE_HD Tile64 load_tile64(unsigned column, unsigned k) const {
        const auto src = address(image, static_cast<unsigned>(matrix.columns),
                                 panel_column<Paired>(column, static_cast<unsigned>(matrix.rows)), k);
        Tile64 tile;
        static_assert(offsetof(Tile64::Codes64, third) == kVectorBytes);
        auto* codes = reinterpret_cast<std::uint8_t*>(&tile.codes);
        STRIX_PRETILE_COPY(codes, STRIX_PRETILE_ALIGNED(src.lo, kVectorBytes), kVectorBytes);
        STRIX_PRETILE_COPY(codes + kVectorBytes, STRIX_PRETILE_ALIGNED(src.hi, kVectorBytes), kVectorBytes);
        STRIX_PRETILE_COPY(&tile.scales, STRIX_PRETILE_ALIGNED(src.scales, kScaleBytes), kScaleBytes);
        return tile;
    }
};

template<bool Paired>
STRIX_PRETILE_HD void repack_lane(const packed::PackedMatrix& matrix, std::uint8_t* image,
                                 unsigned column, unsigned k) {
    const auto n = static_cast<unsigned>(matrix.rows);
    const auto inputs = static_cast<unsigned>(matrix.columns);
    const auto src = Nvfp4{matrix}.tile16_address(logical_column<Paired>(column, n), k);
    const auto dst = address(image, inputs, column, k);
    copy_vector(dst.lo, src.codes);
    copy_vector(dst.hi, src.codes + kVectorBytes);
    STRIX_PRETILE_COPY(STRIX_PRETILE_ALIGNED(dst.scales, kScaleBytes), src.scale_code, kScaleBytes);
}

// N128/K64 stores each row's two K32 vectors next to one another;
// the scale plane follows the complete matrix of code tiles.
STRIX_PRETILE_HD constexpr unsigned wide_logical_column(unsigned column, unsigned outputs, bool gate_up) {
    return gate_up ? column / 2U + (column % 2U) * (outputs / 2U) : column;
}

template<class Byte>
STRIX_PRETILE_HD Lane<Byte> wide_address(Byte* image, unsigned inputs, unsigned outputs,
                                       unsigned column, unsigned k) {
    const auto offset = ((std::size_t{column / kWideColumns} * (inputs / kInputs) + k / kInputs)
                         * kWideColumns + column % kWideColumns);
    auto* codes = image + offset * (2U * kVectorBytes);
    return {codes, codes + kVectorBytes,
            image + std::size_t{inputs} * outputs / 2U + offset * kScaleBytes};
}

struct WideOperand : Nvfp4 {
    const std::uint8_t* image;

    STRIX_PRETILE_HD Tile64 load_tile64(unsigned physical_column, unsigned k) const {
        const auto src = wide_address(image, static_cast<unsigned>(matrix.columns),
                                      static_cast<unsigned>(matrix.rows), physical_column, k);
        Tile64 tile;
        auto* codes = reinterpret_cast<std::uint8_t*>(&tile.codes);
        STRIX_PRETILE_COPY(codes, STRIX_PRETILE_ALIGNED(src.lo, kVectorBytes), kVectorBytes);
        STRIX_PRETILE_COPY(codes + kVectorBytes, STRIX_PRETILE_ALIGNED(src.hi, kVectorBytes), kVectorBytes);
        STRIX_PRETILE_COPY(&tile.scales, STRIX_PRETILE_ALIGNED(src.scales, kScaleBytes), kScaleBytes);
        return tile;
    }
    // One K16 tile (8 code bytes and its scale byte) of a physical column, k a multiple of 16: the reader that
    // decodes a single fragment per K32 step (register_wmma pretile_m128) loads only those bytes.
    STRIX_PRETILE_HD Tile16 load_tile16(unsigned physical_column, unsigned k) const {
        const auto src = wide_address(image, static_cast<unsigned>(matrix.columns),
                                      static_cast<unsigned>(matrix.rows), physical_column, k);
        const auto fragment = static_cast<unsigned>(k % kInputs / kTileColumns);
        Tile16 tile;
        static_assert(sizeof(tile.codes) == kVectorBytes / 2U);
        STRIX_PRETILE_COPY(tile.codes, STRIX_PRETILE_ALIGNED(src.lo + fragment * sizeof(tile.codes), sizeof(tile.codes)),
                         sizeof(tile.codes));
        tile.scale_code = src.scales[fragment];
        return tile;
    }
};

template<bool Paired>
STRIX_PRETILE_HD void repack_wide_lane(const packed::PackedMatrix& matrix, std::uint8_t* image,
                                      unsigned column, unsigned k) {
    const auto n = static_cast<unsigned>(matrix.rows);
    const auto inputs = static_cast<unsigned>(matrix.columns);
    const auto src = Nvfp4{matrix}.tile16_address(wide_logical_column(column, n, Paired), k);
    const auto dst = wide_address(image, inputs, n, column, k);
    copy_vector(dst.lo, src.codes);
    copy_vector(dst.hi, src.codes + kVectorBytes);
    STRIX_PRETILE_COPY(STRIX_PRETILE_ALIGNED(dst.scales, kScaleBytes), src.scale_code, kScaleBytes);
}

// SP3 format trait of the N128/K64 image: the same panel, stage and lane order as the NVFP4 wide image, with SP3's own
// 26 bytes per lane and K64 stage (3.25 bits per weight): a plane of 16-byte magnitude vectors (the SP3 low plane of the
// run), then a plane of 8-byte sign words, then a plane of 2-byte scale pairs. Every plane entry is naturally aligned
// for one vector load; the table and base stay in the SP3 matrix header (PackedMatrix block_scales / outer_scale).
using Sp3 = packed::PackedOperand<packed::MatrixFormat::sp3>;
inline constexpr unsigned kSp3LowBytes = 16U, kSp3SignBytes = 8U, kSp3ScaleBytes = 2U;
inline constexpr unsigned kSp3LaneBytes = kSp3LowBytes + kSp3SignBytes + kSp3ScaleBytes;

constexpr std::size_t sp3_wide_matrix_bytes(std::size_t inputs, std::size_t outputs) {
    if (inputs == 0U || outputs == 0U || inputs % kInputs != 0U || outputs % kWideColumns != 0U ||
        outputs > std::numeric_limits<std::size_t>::max() / kSp3LaneBytes / (inputs / kInputs))
        return 0U;
    return outputs * (inputs / kInputs) * kSp3LaneBytes;
}

// Bytes of one expert matrix of the wide image in the operand's format.
template<packed::MatrixFormat Format>
constexpr std::size_t wide_matrix_bytes(std::size_t inputs, std::size_t outputs) {
    static_assert(Format == packed::MatrixFormat::nvfp4 || Format == packed::MatrixFormat::sp3);
    if constexpr (Format == packed::MatrixFormat::sp3) return sp3_wide_matrix_bytes(inputs, outputs);
    else return matrix_bytes(inputs, outputs, kWideColumns);
}

template<class Byte>
struct Sp3Lane {
    Byte *low, *sign, *scales;
};

template<class Byte>
STRIX_PRETILE_HD Sp3Lane<Byte> sp3_wide_address(Byte* image, unsigned inputs, unsigned outputs,
                                              unsigned column, unsigned k) {
    const auto offset = ((std::size_t{column / kWideColumns} * (inputs / kInputs) + k / kInputs)
                         * kWideColumns + column % kWideColumns);
    const auto entries = std::size_t{outputs} * (inputs / kInputs);
    return {image + offset * kSp3LowBytes, image + entries * kSp3LowBytes + offset * kSp3SignBytes,
            image + entries * (kSp3LowBytes + kSp3SignBytes) + offset * kSp3ScaleBytes};
}

struct Sp3WideOperand : Sp3 {
    const std::uint8_t* image;

    STRIX_PRETILE_HD Tile64 load_tile64(unsigned physical_column, unsigned k) const {
        const auto src = sp3_wide_address(image, static_cast<unsigned>(matrix.columns),
                                          static_cast<unsigned>(matrix.rows), physical_column, k);
        Tile64 tile;
        std::uint16_t scales;
        STRIX_PRETILE_COPY(tile.low, STRIX_PRETILE_ALIGNED(src.low, kSp3LowBytes), kSp3LowBytes);
        STRIX_PRETILE_COPY(tile.sign, STRIX_PRETILE_ALIGNED(src.sign, kSp3SignBytes), kSp3SignBytes);
        STRIX_PRETILE_COPY(&scales, STRIX_PRETILE_ALIGNED(src.scales, kSp3ScaleBytes), kSp3ScaleBytes);
        tile.scales = scales;
        return tile;
    }
};

template<bool Paired>
STRIX_PRETILE_HD void repack_sp3_wide_lane(const packed::PackedMatrix& matrix, std::uint8_t* image,
                                          unsigned column, unsigned k) {
    const auto n = static_cast<unsigned>(matrix.rows);
    const auto inputs = static_cast<unsigned>(matrix.columns);
    const auto run = Sp3{matrix}.load_tile64(wide_logical_column(column, n, Paired), k);
    const auto dst = sp3_wide_address(image, inputs, n, column, k);
    const auto scales = static_cast<std::uint16_t>(run.scales);
    STRIX_PRETILE_COPY(STRIX_PRETILE_ALIGNED(dst.low, kSp3LowBytes), run.low, kSp3LowBytes);
    STRIX_PRETILE_COPY(STRIX_PRETILE_ALIGNED(dst.sign, kSp3SignBytes), run.sign, kSp3SignBytes);
    STRIX_PRETILE_COPY(STRIX_PRETILE_ALIGNED(dst.scales, kSp3ScaleBytes), &scales, kSp3ScaleBytes);
}

#if defined(__HIPCC__)
template<auto Matrix, bool Paired, bool Wide, class Expert,
         packed::MatrixFormat Format = packed::MatrixFormat::nvfp4>
__global__ __launch_bounds__(256) void repack(const Expert* experts, std::uint8_t* image,
                                             unsigned inputs, unsigned outputs, std::size_t bytes) {
    static_assert(Format == packed::MatrixFormat::nvfp4 || (Format == packed::MatrixFormat::sp3 && Wide));
    const unsigned expert = blockIdx.y;
    const auto matrix = experts[expert].*Matrix;
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned stages = inputs / kInputs;
    if (index >= outputs * stages) return;
    // Lanes write adjacent output columns of one K64 stage.
    constexpr unsigned columns = Wide ? kWideColumns : kColumns;
    const unsigned stage = index / columns;
    const unsigned column = stage / stages * columns + index % columns;
    auto* destination = image + std::size_t{expert} * bytes;
    const auto k = stage % stages * kInputs;
    if constexpr (Format == packed::MatrixFormat::sp3) repack_sp3_wide_lane<Paired>(matrix, destination, column, k);
    else if constexpr (Wide) repack_wide_lane<Paired>(matrix, destination, column, k);
    else repack_lane<Paired>(matrix, destination, column, k);
}

template<auto Matrix, bool Paired, bool Wide = false, class Expert,
         packed::MatrixFormat Format = packed::MatrixFormat::nvfp4>
hipError_t enqueue(const Expert* experts, unsigned count, std::uint8_t* image,
                   unsigned inputs, unsigned outputs, hipStream_t stream) {
    static_assert(Format == packed::MatrixFormat::nvfp4 || (Format == packed::MatrixFormat::sp3 && Wide));
    const auto bytes = Format == packed::MatrixFormat::sp3 ? sp3_wide_matrix_bytes(inputs, outputs)
                                                           : matrix_bytes(inputs, outputs, Wide ? kWideColumns : kColumns);
    if (!experts || !image || count == 0U || count > 65535U || bytes == 0U ||
        outputs > std::numeric_limits<unsigned>::max() / (inputs / kInputs))
        return hipErrorInvalidValue;
    const unsigned work = outputs * (inputs / kInputs);
    hipLaunchKernelGGL((repack<Matrix, Paired, Wide, Expert, Format>), dim3((work - 1U) / 256U + 1U, count), dim3(256U),
                       0U, stream, experts, image, inputs, outputs, bytes);
    return hipGetLastError();
}
#endif

}  // namespace strix::core::microscaled_pretile

#undef STRIX_PRETILE_HD
#undef STRIX_PRETILE_ALIGNED
#undef STRIX_PRETILE_COPY
