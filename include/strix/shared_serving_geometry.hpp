#pragma once
// Shared-expert serving cohort staging geometry (backend-neutral). The cohort packs the C1 rows of 2 or 4 independent
// requests into one staging allocation: per row a BF16 input (hidden), the F32 gate|up workspace (2 x intermediate) and a
// BF16 output (hidden), each region 256-byte aligned. The dimensions come from the model contract
// (hidden_size, shared_expert_intermediate_size). For the Qwen3.8 Flash Next contract (2560, 640) every byte count equals
// the former literals (5120 + 5120 + 5120 = 15360 bytes per row), so its staging, grids and launches are unchanged.
#include <cstdint>
#include <stdexcept>
namespace strix {
struct SharedServingGeometry {
    std::uint32_t hidden = 2560U, intermediate = 640U;
    [[nodiscard]] bool operator==(const SharedServingGeometry&) const = default;
    // Q8_0 operands need 32-wide blocks; the bound keeps every byte count far inside 32 bits.
    [[nodiscard]] constexpr bool admitted() const noexcept {
        return hidden && intermediate && hidden % 32U == 0U && intermediate % 32U == 0U && hidden <= 16384U &&
            intermediate <= 16384U;
    }
    [[nodiscard]] static constexpr std::uint64_t align256(std::uint64_t v) noexcept { return (v + 255U) / 256U * 256U; }
    [[nodiscard]] constexpr std::uint64_t input_bytes() const noexcept { return 2ULL * hidden; }
    [[nodiscard]] constexpr std::uint64_t workspace_bytes() const noexcept { return 8ULL * intermediate; }
    [[nodiscard]] constexpr std::uint64_t output_bytes() const noexcept { return 2ULL * hidden; }
    [[nodiscard]] constexpr std::uint64_t input_stride() const noexcept { return align256(input_bytes()); }
    [[nodiscard]] constexpr std::uint64_t workspace_stride() const noexcept { return align256(workspace_bytes()); }
    [[nodiscard]] constexpr std::uint64_t output_stride() const noexcept { return align256(output_bytes()); }
    [[nodiscard]] constexpr std::uint64_t row_bytes() const noexcept {
        return input_stride() + workspace_stride() + output_stride();
    }
    // Region offsets inside a staging of capacity_rows rows: all inputs, then all workspaces, then all outputs.
    [[nodiscard]] constexpr std::uint64_t workspace_offset(std::uint32_t capacity_rows) const noexcept {
        return input_stride() * capacity_rows;
    }
    [[nodiscard]] constexpr std::uint64_t output_offset(std::uint32_t capacity_rows) const noexcept {
        return workspace_offset(capacity_rows) + workspace_stride() * capacity_rows;
    }
    [[nodiscard]] std::uint64_t staging_bytes(std::uint32_t rows) const {
        if (rows != 2U && rows != 4U) throw std::invalid_argument("shared serving staging requires two or four rows");
        if (!admitted()) throw std::invalid_argument("shared serving staging geometry is not admitted");
        return row_bytes() * rows;
    }
};
} // namespace strix
