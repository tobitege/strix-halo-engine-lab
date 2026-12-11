#pragma once

#include "moe_core/grouped_w4a4.hpp"
#include "strix/model_data/deepseek_v4_1_flash.hpp"
#include "strix/model_data/glm_5_3_flash.hpp"
#include "strix/model_data/hy4_flash.hpp"
#include "strix/model_data/minimax_m3_1_flash.hpp"
#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/profile/moe_prefill.hpp"

namespace strix::moe_core::grouped_w4a4 {

namespace prefill = profile::moe_prefill;
static_assert(prefill::identity(prefill::Operand::nvfp4) == kArithmeticId);

namespace detail {
namespace qwen = model_data::qwen3_8_flash_next::moe::prefill_operands;
namespace ds41 = model_data::deepseek_v4_1_flash::moe::prefill_operands;
namespace minimax = model_data::minimax_m3_1_flash::moe::prefill_operands;
namespace glm = model_data::glm_5_3_flash::moe::prefill_operands;
namespace hy4 = model_data::hy4_flash::moe::prefill_operands;
} // namespace detail

inline constexpr auto kQwenPrefill = prefill::bands(detail::qwen::id, detail::qwen::device, detail::qwen::operand,
                                                    detail::qwen::first, detail::qwen::last);
inline constexpr auto kDs41Prefill = prefill::bands(detail::ds41::id, detail::ds41::device, detail::ds41::operand,
                                                    detail::ds41::first, detail::ds41::last);
inline constexpr auto kMiniMaxPrefill = prefill::bands(detail::minimax::id, detail::minimax::device, detail::minimax::operand,
                                                       detail::minimax::first, detail::minimax::last);
inline constexpr auto kGlmPrefill = prefill::bands(detail::glm::id, detail::glm::device, detail::glm::operand,
                                                  detail::glm::first, detail::glm::last);
inline constexpr auto kHy4Prefill = prefill::bands(detail::hy4::id, detail::hy4::device, detail::hy4::operand,
                                                  detail::hy4::first, detail::hy4::last);

// Each entry is generated from a sealed promotion manifest receipt.
inline constexpr std::array<profile::LadderRow, 0> kSealedPrefillBands{};

} // namespace strix::moe_core::grouped_w4a4
