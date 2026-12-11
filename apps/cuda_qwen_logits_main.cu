// Diagnostic teacher forcing over the production CUDA engine; no sampling or draft tokens.
#include "strix/cuda/qwen_options.hpp"
#include "strix/cuda/qwen_image_prompt.hpp"
#include "qwen/vision/qwen_image_binding.hpp"
#include "strix/vision/image_rows_files.hpp"
#include "strix/device/cuda_enumerator.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace qp = strix::cuda::qwen_prefill;
static std::vector<std::uint32_t> ids(const char* path) {
    std::ifstream f(path);
    std::vector<std::uint32_t> result;
    std::uint64_t value;
    while (f >> value) {
        if (value >= 248320) throw std::invalid_argument("token outside vocabulary");
        result.push_back(static_cast<std::uint32_t>(value));
    }
    if (!f.eof() || result.size() < 2) throw std::invalid_argument("invalid token IDs file");
    return result;
}
template<class T> static void put(std::ofstream& f, T value) {
    f.write(reinterpret_cast<const char*>(&value), sizeof(value));
}
int main(int argc, char** argv) {
    try {
        strix::device::bind_cuda_main(argc, argv);
        if (argc < 9) throw std::invalid_argument("usage: strix-cuda-qwen-logits MODEL TABLES ROPE IDS POSITIONS CAP OUT BLOCK_ROWS [STEP_ROWS=1] [--profile TIER] [--turbo-save-pack PATH] [--image-rows FILE]... (text uint IDs/positions; positions predict IDS[p+1]; --image-rows: Qwen4 image rows files in prompt order, eager, every position after the last image row)");
        const auto input = ids(argv[4]);
        std::ifstream pf(argv[5]);
        std::vector<std::uint64_t> positions;
        std::uint64_t pos;
        while (pf >> pos) {
            if (pos >= input.size() - 1 || (!positions.empty() && pos <= positions.back()))
                throw std::invalid_argument("positions must ascend and have a next-token label");
            positions.push_back(pos);
        }
        if (!pf.eof() || positions.empty()) throw std::invalid_argument("invalid positions");
        // Prefill::verify requires a nonempty prefix; the frozen TURBO selections begin at >=64.
        if (positions.front() == 0) throw std::invalid_argument("position zero has no prefilled state; select positions >=1");
        const auto cap = std::stoull(argv[6]), block = std::stoull(argv[8]);
        int first_option = 9;
        const auto step_rows = argc > first_option && !std::string_view(argv[first_option]).starts_with("--")
            ? std::stoull(argv[first_option++]) : 1ULL;
        if (cap < input.size() || cap > UINT32_MAX || !block || block > UINT32_MAX)
            throw std::invalid_argument("invalid capacity/block rows");
        if (!step_rows || step_rows > 8) throw std::invalid_argument("teacher STEP_ROWS must be 1..8");
        if (std::filesystem::exists(argv[7])) throw std::invalid_argument("output already exists");
        namespace options = strix::cuda::qwen_options;
        options::Request request;
        auto& config = request.engine;
        request.blocks_typed = true;  // preserve positional BLOCK_ROWS through the resolver
        request.release_by_layer = false;
        config.model_gguf = argv[1]; config.tables_dir = argv[2]; config.rope_table = argv[3];
        config.max_positions = static_cast<std::uint32_t>(cap);
        config.block_schedule = {static_cast<std::uint32_t>(block)};
        config.decode = true; config.export_state = false; config.release_by_layer = false;
        // --turbo-save-pack PATH: write the nvfp4-a8 images of this TURBO onfly load as a converted pack, then exit
        // (strix/weight/formats/nvfp4_a8_pack.hpp; read back by --turbo-weights converted --turbo-weights-pack PATH).
        std::string save_pack;
        std::vector<std::string> image_rows;  // --image-rows FILE (repeatable): images of the prompt (strix-qwen4-vision encode)
        if (first_option < argc) {
            for (int i = first_option; i < argc; ++i) {
                if (std::string_view(argv[i]) == "--image-rows") {
                    if (i + 1 >= argc) throw std::invalid_argument("--image-rows needs a FILE");
                    image_rows.emplace_back(argv[++i]);
                    continue;
                }
                if (std::string_view(argv[i]) == "--turbo-save-pack") {
                    if (i + 1 >= argc) throw std::invalid_argument("--turbo-save-pack needs a PATH");
                    save_pack = argv[++i];
                    continue;
                }
                if (!options::take(argc, argv, i, request))
                    throw std::invalid_argument("unknown teacher option: " + std::string(argv[i]));
            }
            config = options::resolve(request, options::Entry::cli).config;
        }
        if (!save_pack.empty() && std::filesystem::exists(save_pack))
            throw std::invalid_argument("--turbo-save-pack: " + save_pack + " already exists");
        config.turbo_save_pack = save_pack;
        qp::Prefill engine(config);
        if (!save_pack.empty()) {
            std::cerr << "teacher engine: " << engine.describe() << "\nturbo pack saved to " << save_pack << '\n';
            return 0;
        }
        std::cerr << "teacher engine: " << engine.describe() << '\n';
        const auto identity = engine.numerical_identity();
        std::cerr << "teacher route: prefill=" << identity.prefill << " decode=" << identity.decode
                  << " storage=" << identity.storage << " hash=" << identity.hash << '\n';
        std::cerr << "teacher batching: step_rows=" << step_rows << " prefix_rows=" << positions.front()
                  << " context_capacity=" << cap << " block_rows=" << block << '\n';
        std::ofstream output(argv[7], std::ios::binary);
        output.exceptions(std::ios::badbit | std::ios::failbit);
        output.write("TMLLOG02", 8);
        put<std::uint64_t>(output, 248320); put<std::uint64_t>(output, positions.size());
        put<std::uint64_t>(output, input.size());
        output.write(reinterpret_cast<const char*>(input.data()), input.size() * sizeof(input[0]));
        output.write(reinterpret_cast<const char*>(positions.data()), positions.size() * sizeof(positions[0]));
        // Prefix rows before the first selection need no LM head. Every later input is still consumed.
        // Image rows: the shared image prompt plan bound to the Qwen spec; the prefix run holds every image row.
        strix::vision::ImagePromptPlan image_plan;
        if (!image_rows.empty()) {
            image_plan = strix::vision::plan_image_rows_files(image_rows, input, strix::qwen_vision::qwen4_image_prompt_binding(), cap);
            const auto& last = image_plan.spans.back();
            if (positions.front() < last.first + last.count) throw std::invalid_argument("--image-rows: select positions after the last image row");
            std::cerr << "image prompt: " << image_plan.spans.size() << " images, " << image_plan.image_rows() << " rows, rotary delta "
                      << image_plan.delta << '\n';
        }
        const strix::cuda::qwen_prefill::ScopedImagePrompt image_scope(engine, image_plan, strix::qwen_vision::qwen4_rotary_axis(),
                                                                       strix::qwen_vision::qwen4_pool_group());
        if (positions.front()) engine.run(input, positions.front(), [](const qp::Piece&) {});
        std::size_t selected = 0;
        for (std::uint64_t p = positions.front(); p <= positions.back();) {
            const auto count = static_cast<std::uint32_t>(std::min<std::uint64_t>(step_rows, positions.back() - p + 1));
            const bool save = positions[selected] < p + count;
            const auto row = engine.step(&input[p], count, p, save);
            if (!save) { p += count; continue; }
            if (row.logits.size() != std::uint64_t{248320} * count) throw std::runtime_error("unexpected logit extent");
            for (float v : row.logits) if (!std::isfinite(v)) throw std::runtime_error("nonfinite logits");
            while (selected < positions.size() && positions[selected] < p + count) {
                const auto position = positions[selected];
                put(output, input[position]); put(output, position);
                const auto* logits = row.logits.data() + (position - p) * 248320;
                output.write(reinterpret_cast<const char*>(logits), 248320 * sizeof(float));
                ++selected;
            }
            p += count;
        }
        output.write("TMLEOF01", 8); put<std::uint64_t>(output, positions.size());
        output.close();
        std::cout << "TEACHER LOGITS PASS rows=" << positions.size() << " conditioned=" << positions.back()+1
                  << " step_rows=" << step_rows << " scope=teacher-decode-full-vocabulary\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
