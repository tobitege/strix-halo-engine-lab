#include "inkling2/inkling2_mini_checkpoint.hpp"
#include "inkling2/inkling2_mini_schedule.hpp"
#include "strix/weight/formats/microscaled_pack.hpp"

#include <algorithm>
#include <charconv>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace {

namespace inkling = strix::inkling2;
namespace weight = strix::weight;
namespace ms = weight::microscaled;

struct Options {
    const char* checkpoint;
    std::filesystem::path cache;
    unsigned threads = 4;
    ms::Nvfp4ScaleSearch policy = ms::Nvfp4ScaleSearch::mse_optimal21;
};

constexpr auto kUsage = "Usage: strix-inkling2-nvfp4-calibrate CHECKPOINT CACHE_DIR "
                        "[--threads N] [--policy optimal21|radius2]";

Options parse_options(int argc, char** argv) {
    if (argc < 3 || !*argv[1] || !*argv[2] || (argc - 3) % 2 != 0)
        throw std::invalid_argument(kUsage);
    Options options{argv[1], argv[2]};
    for (int i = 3; i < argc; i += 2) {
        const std::string_view key = argv[i], value = argv[i + 1];
        if (key == "--threads") {
            const auto* end = value.data() + value.size();
            const auto result = std::from_chars(value.data(), end, options.threads);
            if (result.ec != std::errc{} || result.ptr != end || options.threads == 0U)
                throw std::invalid_argument("--threads requires a positive integer");
        } else if (key == "--policy") {
            if (value == "optimal21") options.policy = ms::Nvfp4ScaleSearch::mse_optimal21;
            else if (value == "radius2") options.policy = ms::Nvfp4ScaleSearch::mse_radius2;
            else throw std::invalid_argument("--policy requires optimal21 or radius2");
        } else {
            throw std::invalid_argument(kUsage);
        }
    }
    return options;
}

void print_row(std::string_view layer, std::string_view projection, std::size_t values,
               std::size_t source_bytes, std::size_t packed_bytes, const ms::PackError& error) {
    std::cout << layer << '\t' << projection << '\t' << values << '\t' << source_bytes << '\t'
              << packed_bytes << '\t' << error.sse << '\t' << error.energy << '\t'
              << error.relative() << '\t' << error.max_abs << std::endl;
}

void calibrate(const Options& options) {
    inkling::MiniTextWeights weights;
    if (const auto status = weights.open(options.checkpoint); !status) throw std::runtime_error(status.detail);
    std::cout << "# " << ms::nvfp4_pack_identity(options.policy) << '\n'
              << "layer\tprojection\tvalues\tsource_bytes\tpacked_bytes\t"
                 "sse\tsource_energy\trelative_rms\tmax_abs\n"
              << std::setprecision(17);
    ms::PackError pooled;
    std::size_t total_values = 0, total_source_bytes = 0, total_packed_bytes = 0;
    for (unsigned layer = inkling::kMxFp8First; layer < inkling::kPhysicalLayers; ++layer) {
        for (const auto& [projection, label] : {
                 std::pair{inkling::MiniExpertProjection::gate_up, "gate-up"},
                 std::pair{inkling::MiniExpertProjection::down, "down"}}) {
            ms::ExpertSlabView source;
            if (const auto status = weights.expert_layer(layer, projection, source); !status)
                throw std::runtime_error(status.detail);
            const auto name = ms::nvfp4_slab_cache_name(options.policy, layer, label);
            ms::Nvfp4Slab slab;
            if (const auto status = ms::stage_cached_nvfp4_slab(source, options.policy, options.cache / name, slab,
                                                               true, options.threads); !status)
                throw std::runtime_error(name + ": " + status.detail);
            const auto values = slab.codes.size() * 2U;
            const auto source_bytes = source.codes.range.bytes + source.block_scales.range.bytes;
            const auto packed_bytes = slab.codes.size() + slab.scales.size() + slab.outer.size() * sizeof(float);
            print_row(std::to_string(layer), label, values, source_bytes, packed_bytes, slab.error);
            total_values += values;
            total_source_bytes += source_bytes;
            total_packed_bytes += packed_bytes;
            pooled.sse += slab.error.sse;
            pooled.energy += slab.error.energy;
            pooled.max_abs = std::max(pooled.max_abs, slab.error.max_abs);
        }
    }
    print_row("all", "all", total_values, total_source_bytes, total_packed_bytes, pooled);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << kUsage << '\n';
        return 0;
    }
    try {
        calibrate(parse_options(argc, argv));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "NVFP4 calibration: " << error.what() << '\n';
        return 1;
    }
}
