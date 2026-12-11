#pragma once
// Per-row rotary table override, shared by every family and position scheme (M-RoPE image prompts, any scheme whose
// rows rotate at positions other than their KV index). HipRotaryRows uploads cs[p][32] (cosine, sine) for KV positions
// p < rows, each value evaluated on the device with the native angle expression (FP32 position x
// powf(theta, -2 pair / rotary_dim), cosf, sinf) at the position of axis axis[pair] of row p. Rows whose axes are equal
// hold the native coefficients bit for bit. A family's rotary sites read it through their existing table interface
// (Qwen: with_qwen_rotary, the source the YaRN table uses). Text-only runs never open a scope.
#include <array>
#include <cstdint>
#include <span>

namespace strix {

class HipRotaryRows {
public:
    // positions: per KV index, up to three axes (unused axes repeat axis 0); axis: the axis of each of the 32 pairs.
    HipRotaryRows(std::span<const std::array<std::int64_t, 3>> positions, const std::array<std::uint8_t, 32>& axis,
                  float theta, std::uint32_t rotary_dim, void* stream);
    ~HipRotaryRows();
    HipRotaryRows(const HipRotaryRows&) = delete;
    HipRotaryRows& operator=(const HipRotaryRows&) = delete;
    const void* data() const noexcept { return cs_; }  // float2 [extent][32]
    std::uint32_t extent() const noexcept { return rows_; }

private:
    void* cs_ = nullptr;
    void* positions_ = nullptr;
    std::uint32_t rows_ = 0;
};
// While a scope lives on this thread, the rotary sites that honour it read the table instead of the native angles; a
// position at or past extent() traps. Eager only (a site under stream capture refuses it). Nests are refused.
class ScopedHipRotaryRows {
public:
    explicit ScopedHipRotaryRows(const HipRotaryRows& rows);
    ~ScopedHipRotaryRows();
    ScopedHipRotaryRows(const ScopedHipRotaryRows&) = delete;
    ScopedHipRotaryRows& operator=(const ScopedHipRotaryRows&) = delete;
};
const HipRotaryRows* active_hip_rotary_rows() noexcept;

}  // namespace strix
