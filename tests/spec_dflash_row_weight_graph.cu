// Synthetic DFlash owner with an already resolved row-weight image. Two
// invocations compare the captured and eager proposals and raw head logits.
#include "spec/dflash/dflash_resident.hpp"
#include "strix/cuda_core/dense.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace dflash = strix::spec::dflash;
namespace gpu = strix::device::native;
namespace lp = strix::lowprec;
namespace cu = strix::cuda_core;

constexpr unsigned hidden = 32U, vocab = 64U, depth = 3U, capacity = 64U, dense_rows = 16U;
constexpr auto config_text = R"({
    "hidden_size": 32, "intermediate_size": 48, "head_dim": 128, "num_attention_heads": 4,
    "num_key_value_heads": 1, "num_hidden_layers": 1, "vocab_size": 64, "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0, "use_sliding_window": true, "sliding_window": 25,
    "dflash_config": {"block_size": 8, "mask_token_id": 63, "target_layer_ids": [1]}
})";

void make_asset(const std::filesystem::path& dir) {
    if (!std::filesystem::create_directory(dir)) throw std::runtime_error("fixture directory already exists");
    const auto config_path = dir / "config.json";
    std::ofstream(config_path) << config_text;
    const auto config = dflash::load_config(config_path);
    const auto weights = dflash::synthetic_weights(config, 27U);
    std::string header = "{";
    std::vector<std::uint16_t> data;
    for (const auto& [name, extents] : dflash::inventory(config)) {
        std::string shape;
        for (const auto extent : extents) shape += (shape.empty() ? "" : ",") + std::to_string(extent);
        const auto first = data.size() * sizeof(data.front());
        for (const float value : weights->tensor(name))
            data.push_back(strix::weight::scalar_float::bf16_encode(value));
        if (header.size() > 1U) header += ',';
        header += "\"" + name + "\":{\"dtype\":\"BF16\",\"shape\":[" + shape + "],\"data_offsets\":[" +
            std::to_string(first) + "," + std::to_string(data.size() * sizeof(data.front())) + "]}";
    }
    header += '}';
    while (header.size() % 8U != 0U) header += ' ';
    std::ofstream output(dir / "model.safetensors", std::ios::binary);
    const std::uint64_t size = header.size();
    output.write(reinterpret_cast<const char*>(&size), sizeof(size));
    output.write(header.data(), static_cast<std::streamsize>(header.size()));
    output.write(reinterpret_cast<const char*>(data.data()),
                 static_cast<std::streamsize>(std::span(data).size_bytes()));
    if (!output) throw std::runtime_error("write synthetic DFlash weights");
}

template <typename T>
void upload(gpu::Buffer<T>& buffer, std::span<const T> source, gpu::Stream stream) {
    gpu::copy(buffer.data(), source.data(), source.size_bytes(), gpu::host_to_device, stream);
    gpu::synchronize(stream);
}

struct Scratch {
    gpu::StreamOwner stream;
    gpu::Buffer<std::uint16_t> table{vocab * hidden}, taps{capacity * hidden};
    gpu::Buffer<float> head_logits{depth * vocab};
    strix::serve::DeviceSideStream side;
    unsigned position = 0U;
};

struct Target {
    Scratch* scratch;
    [[nodiscard]] gpu::Stream stream() const { return scratch->stream.get(); }
    [[nodiscard]] static unsigned max_rows() { return dense_rows; }
    [[nodiscard]] static unsigned graph_context_rows() { return 8U; }
    [[nodiscard]] static std::uint64_t graph_identity() { return 1U; }
    [[nodiscard]] static unsigned vocab_out() { return vocab; }
    [[nodiscard]] const std::uint16_t* embed_table() const { return scratch->table.data(); }
    [[nodiscard]] static const std::uint16_t* embed_norm() { return nullptr; }
    [[nodiscard]] static float embed_eps() { return 0.0F; }
    [[nodiscard]] strix::serve::DeviceSideStream& side_stream() const { return scratch->side; }
    [[nodiscard]] std::span<const std::uint16_t> committed_taps() const {
        return scratch->taps.span().first(scratch->position * hidden);
    }

    static void dense(const float* input, unsigned width, unsigned rows,
                      std::span<const strix::core::Bf16RowProjection> projections, gpu::Stream stream) {
        for (const auto& p : projections) {
            const cu::DenseWeight weight{p.weights, cu::WeightFormat::bf16, p.outputs, width};
            gpu::check(cu::dense_rows(weight, input, p.output, rows, nullptr, stream, cu::DenseArith::fp32),
                       "project synthetic DFlash rows");
            if (p.round_bf16)
                gpu::check(strix::core::pointwise::elements(std::size_t{rows} * p.outputs,
                    strix::core::row_transforms::Bf16Round{p.output}, stream), "round synthetic projection");
        }
    }

    void head(const float* input, unsigned rows, float* output) {
        const std::array projections{strix::core::Bf16RowProjection{embed_table(), vocab, output, false}};
        dense(input, hidden, rows, projections, stream());
        gpu::copy(scratch->head_logits.data(), output, std::size_t{rows} * vocab * sizeof(float),
                  gpu::device_to_device, stream());
    }
};

}  // namespace

int main(int argc, char** argv) try {
    if (argc != 3 || (std::string_view(argv[2]) != "context" && std::string_view(argv[2]) != "draft"))
        throw std::invalid_argument("usage: spec_dflash_row_weight_graph NEW_FIXTURE_DIR context|draft");
    const std::filesystem::path dir(argv[1]);
    const bool context = std::string_view(argv[2]) == "context";
    make_asset(dir);
    Scratch scratch;
    const auto stream = scratch.stream.get();
    std::array<std::uint16_t, capacity * hidden> values{};
    for (std::size_t i = 0U; i < values.size(); ++i)
        values[i] = strix::weight::scalar_float::bf16_encode(static_cast<float>(static_cast<int>(i % 71U) - 35) / 64.0F);
    upload(scratch.table, std::span<const std::uint16_t>(values), stream);
    upload(scratch.taps, std::span<const std::uint16_t>(values), stream);

    constexpr unsigned max_outputs = 48U;
    const unsigned outputs = context ? hidden : max_outputs;
    gpu::Buffer<std::uint8_t> codes(max_outputs * hidden);
    gpu::Buffer<float> scales(max_outputs), partials(dense_rows * max_outputs * 2U);
    gpu::Buffer<std::uint16_t> activations(dense_rows * hidden);
    std::array<std::uint8_t, max_outputs * hidden> code_values{};
    for (std::size_t i = 0U; i < code_values.size(); ++i)
        code_values[i] = static_cast<std::uint8_t>(static_cast<int>((i * 13U) % 31U) - 15);
    std::array<float, max_outputs> scale_values{};
    scale_values.fill(1.0F / 128.0F);
    upload(codes, std::span<const std::uint8_t>(code_values), stream);
    upload(scales, std::span<const float>(scale_values), stream);

    dflash::Resident drafter(Target{&scratch}, dir);
    const lp::Candidate<lp::GemmQContract> reference{{{lp::Format::bf16}, {lp::Format::bf16}},
        "fixture-bf16", lp::MatrixClass::none, lp::Tier::exact, true};
    // Fixture-only resolution. Both arms use the same synthetic packed image.
    const lp::Candidate<lp::GemmQContract> candidate{{{lp::Format::bf16}, lp::int8_row_weight},
        "fixture-int8", lp::MatrixClass::bf16, lp::Tier::fast, true, false, true};
    const std::array context_shapes{1U, 3U, 4U, 7U, 8U, dense_rows};
    constexpr std::array block_shapes{8U};
    const auto shapes = context ? std::span<const unsigned>(context_shapes) : std::span<const unsigned>(block_shapes);
    const auto tensor = context ? std::string("fc.weight") : dflash::layer_linear_name(0U, dflash::LayerLinear::up);
    for (const auto rows : shapes) {
        const auto bound = drafter.bind_row_weight(
            {.tensor = tensor, .exact = reference, .candidate = candidate,
             .pack = {codes.data(), scales.data()}, .activations = activations.span(), .partials = partials.span(),
             .plan = lp::row_weight_plan(rows, outputs, hidden, 2U), .image_generation = 1U, .fixed_storage = true},
            lp::capabilities(lp::Device::sm_120), lp::Tier::fast);
        if (bound != candidate.identity) throw std::runtime_error("could not bind synthetic row weight");
    }
    const bool expect_joint = !context && strix::envcfg::flag("STRIX_DFLASH_ROW_WEIGHT_GRAPH", false,
                                                              strix::EnvFlagMatch::exact);
    if (drafter.supports_captured_context() != expect_joint)
        throw std::runtime_error("wrong joint capture admission for bound row weight");

    constexpr std::array positions{20U, 21U, 24U, 31U, 39U, 39U, 40U, 43U, 50U, 58U, 58U};
    auto digest = strix::speculation_rng_detail::offset;
    std::ofstream reply(dir / "reply.bin", std::ios::binary);
    for (const auto position : positions) {
        scratch.position = position;
        drafter.start(position % vocab, position);
        std::vector<std::uint32_t> ids;
        drafter.draft({}, depth, ids);
        if (ids.size() != depth) throw std::runtime_error("unexpected proposal count");
        for (const auto id : ids) strix::speculation_rng_detail::hash_word(digest, id);
        std::array<float, depth * vocab> logits{};
        gpu::copy(logits.data(), scratch.head_logits.data(), sizeof(logits), gpu::device_to_host, stream);
        gpu::synchronize(stream);
        reply.write(reinterpret_cast<const char*>(ids.data()), static_cast<std::streamsize>(std::span(ids).size_bytes()));
        reply.write(reinterpret_cast<const char*>(logits.data()), sizeof(logits));
        for (const auto value : logits)
            strix::speculation_rng_detail::hash_word(digest, std::bit_cast<std::uint32_t>(value));
    }
    if (!reply) throw std::runtime_error("write synthetic DFlash reply");
    std::printf("spec_dflash_row_weight_graph: PASS tensor=%s joint=%u passes=%zu digest=%016llx\n",
                argv[2], static_cast<unsigned>(expect_joint), positions.size(), static_cast<unsigned long long>(digest));
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "spec_dflash_row_weight_graph: FAIL %s\n", error.what());
    return 1;
}
