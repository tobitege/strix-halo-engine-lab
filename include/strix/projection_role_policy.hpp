#pragma once

// Measured tuning policy of the dense projection kernels, keyed on the geometry of a projection role (K inputs ->
// N outputs as the site's weight view reads it), never on a bare model dimension. Every role below is derived from a
// model description (models/*.toml -> include/strix/model_data/<model>.hpp); a policy entry names the role it was
// measured on. A model whose role has another shape does not match the entry and keeps the default schedule: no
// schedule is extended to a shape it was not measured on.
// Host-only (no HIP include); the HIP launch headers and the host tests read the same entries.

#include <cstdint>

#include "strix/model/bind.hpp"
#include "strix/model_data/qwen3_8_flash_next.hpp"

namespace strix::projection_role {

// K -> N of one projection role.
struct View {
    std::uint32_t inputs = 0, outputs = 0;
    [[nodiscard]] constexpr bool operator==(const View&) const = default;
};

// The roles of a hybrid GDN / gated-attention block, from one model description.
struct Roles {
    std::uint32_t hidden, gdn_value_width, attention_width, gdn_key_width;
    [[nodiscard]] constexpr View gdn_qkv() const { return {hidden, 2U * gdn_key_width + gdn_value_width}; }
    [[nodiscard]] constexpr View gdn_decay_input() const { return {hidden, gdn_value_width}; }
    [[nodiscard]] constexpr View attention_query_gate() const { return {hidden, 2U * attention_width}; }
    // GDN output: value_heads x value_head_dim -> hidden.
    [[nodiscard]] constexpr View gdn_output() const { return {gdn_value_width, hidden}; }
    // Attention output: n_heads x head_dim -> hidden.
    [[nodiscard]] constexpr View attention_output() const { return {attention_width, hidden}; }
    // Input projections read the residual: K = hidden.
    [[nodiscard]] constexpr std::uint32_t input_width() const { return hidden; }
};

#define STRIX_PROJECTION_ROLES(NS)                                                                                    \
    ::strix::projection_role::Roles {                                                                                 \
        ::strix::model::narrow<std::uint32_t>(NS::dims::hidden),                                                      \
            ::strix::model::narrow<std::uint32_t>(NS::gdn::value_heads * NS::gdn::value_head_dim),                    \
            ::strix::model::narrow<std::uint32_t>(NS::dims::n_heads * NS::dims::head_dim), \
            ::strix::model::narrow<std::uint32_t>(NS::gdn::key_heads * NS::gdn::key_head_dim) \
    }

// The model the measured entries below were taken on (gfx1151 decode).
inline constexpr Roles kMeasuredRoles = STRIX_PROJECTION_ROLES(::strix::model_data::qwen3_8_flash_next);

// Q8 rows stepped (LDS-staged window) schedule: measured on the FP32-row output projections of kMeasuredRoles
// (cold weights) with a gain at 3, 6 and 7 rows; 4 and 8 rows keep the VOPD kernels, 5 rows and BF16 rows measured no
// gain (the row and input-type cutovers stay in stepped_span).
inline constexpr View kQ8SteppedMeasured[] = {kMeasuredRoles.gdn_output(), kMeasuredRoles.attention_output()};
[[nodiscard]] constexpr bool q8_stepped_measured(std::uint32_t inputs, std::uint32_t outputs) {
    for (const View& v : kQ8SteppedMeasured)
        if (v.inputs == inputs && v.outputs == outputs) return true;
    return false;
}

// F16 tiled default form 4 (non-lean sites): measured up to K = the input-projection width of kMeasuredRoles
// (form4/form3 0.995 there, 1.075 at the next measured K): above it the resident blocks' B tiles outgrow the MALL and
// the default becomes form 3. Same bits either way.
inline constexpr std::uint32_t kF16Form4MaxWidth = kMeasuredRoles.input_width();

} // namespace strix::projection_role
