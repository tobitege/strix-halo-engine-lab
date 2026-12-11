#pragma once
// Qwen4 35B-A3B binding of the shared image prompt hooks (strix/vision/image_prompt.hpp, the HIP / CUDA image rows
// splice and per-row rotary table): spec values only, from the generated model header (models/qwen4-35b-a3b.toml
// [vision] and [rope]). Header only, no device code.
#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/vision/image_prompt.hpp"
#include "strix/vision/mrope.hpp"

#include <array>
#include <cstdint>

namespace strix::qwen_vision {

[[nodiscard]] inline vision::ImagePromptBinding qwen4_image_prompt_binding() {
    namespace md = model_data::qwen4_35b_a3b;
    vision::ImagePromptBinding b;
    b.width = static_cast<std::uint32_t>(md::vision::out_hidden_size);
    b.image_token = static_cast<std::uint32_t>(md::vision::image_token_id);
    b.multi_axis = true;
    return b;
}
[[nodiscard]] inline vision::MropeSections qwen4_mrope_sections() {
    namespace md = model_data::qwen4_35b_a3b;
    return {{static_cast<unsigned>(md::rope::sections[0]), static_cast<unsigned>(md::rope::sections[1]),
             static_cast<unsigned>(md::rope::sections[2])}, md::rope::interleaved};
}
// Rows of a pooled index-key group (the image overrides cover every group that starts before the plan's native rows).
[[nodiscard]] inline std::uint64_t qwen4_pool_group() {
    return static_cast<std::uint64_t>(model_data::qwen4_35b_a3b::indexer::compress_ratio);
}
// The axis of each of the 32 rotary pairs (rotary width 64).
[[nodiscard]] inline std::array<std::uint8_t, 32> qwen4_rotary_axis() { return vision::mrope_axis_table<32>(qwen4_mrope_sections()); }

}  // namespace strix::qwen_vision
