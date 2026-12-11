#pragma once
// CLI image input (shared): embed rows files (strix/session/embed_rows_file.hpp) of a family's vision tool, each with
// its merged grid beside it (FILE.grid: "rows columns"), become one vision::ImagePromptPlan for a prompt whose image
// placeholder runs are already expanded (one image token per row, files in prompt order).
#include "strix/session/embed_rows_file.hpp"
#include "strix/vision/image_prompt.hpp"

#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::vision {

[[nodiscard]] inline ImagePromptPlan plan_image_rows_files(const std::vector<std::string>& files,
                                                           std::span<const std::uint32_t> tokens,
                                                           const ImagePromptBinding& binding, std::uint64_t context) {
    std::vector<session::EmbedRows> rows;
    std::vector<ImageRowsInput> inputs;
    rows.reserve(files.size());
    for (const auto& path : files) {
        rows.push_back(session::read_embed_rows_file(path, binding.width));
        ImageRowsInput in;
        in.rows = &rows.back();
        std::ifstream g(path + ".grid");
        if (!(g >> in.grid_h >> in.grid_w)) throw std::invalid_argument("image rows: missing or unreadable " + path + ".grid");
        inputs.push_back(in);
    }
    return plan_image_prompt(tokens, inputs, binding, context);
}

}  // namespace strix::vision
