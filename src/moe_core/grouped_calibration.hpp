#pragma once

#include "strix/device/runtime.hpp"
#include "strix/weight/calib_moments.hpp"
#include "strix/weight/formats/scalar_float.hpp"

namespace strix::moe_core::grouped_dispatch {

struct ExpertCalibration {
    weight::calib::MomentSet& moments;
    std::size_t window;
    // The model supplies the consumer stem up to (and including) the separator before the expert ID.
    std::string consumer_stem;

    void record(bool down, unsigned width, std::span<const unsigned> offsets,
                std::span<const unsigned> gather, std::span<const std::uint16_t> image) const {
        if (width == 0U || offsets.size() < 2U || offsets.front() != 0U ||
            !std::ranges::is_sorted(offsets) || image.size() % width != 0U ||
            (gather.empty() ? offsets.back() != image.size() / width : offsets.back() != gather.size()))
            throw std::invalid_argument("invalid grouped expert moment geometry");
        std::vector<float> rows;
        for (std::size_t expert = 0; expert + 1U < offsets.size(); ++expert) {
            const unsigned first = offsets[expert], count = offsets[expert + 1U] - first;
            if (count == 0U) continue;
            const auto stem = consumer_stem + std::to_string(expert);
            const auto name = stem + (down ? ".down.weight" : ".gate.weight");
            const std::array consumers{name, stem + ".up.weight"};
            auto* target = &moments.declare(name, width, std::span(consumers).first(down ? 1U : 2U));
            rows.resize(std::size_t{count} * width);
            for (std::size_t row = 0; row < count; ++row) {
                const auto assignment = first + row;
                const auto source = gather.empty() ? assignment : gather[assignment];
                if (source >= image.size() / width) throw std::invalid_argument("invalid expert moment row index");
                for (std::size_t col = 0; col < width; ++col) {
                    const auto bits = image[source * width + col];
                    const float value = weight::scalar_float::u2f(std::uint32_t{bits} << 16U);
                    if (!std::isfinite(value)) throw std::runtime_error("nonfinite grouped expert calibration operand");
                    rows[row * width + col] = value;
                }
            }
            moments.add(window, std::span(&target, 1U), rows.data(), count);
        }
    }

#if defined(__CUDACC__) || defined(__HIPCC__)
    void record_device(bool down, unsigned width, unsigned experts, unsigned assignments, const unsigned* offsets,
                       const unsigned* gather, const std::uint16_t* image, unsigned image_rows,
                       const unsigned* failure, device::native::Stream stream) const {
        using namespace device::native;
        const auto read = [stream](auto* destination, const auto* source, std::size_t count) {
            copy(destination, source, count * sizeof(*destination), device_to_host, stream);
            synchronize(stream);
        };
        unsigned failure_bits = 0;
        read(&failure_bits, failure, 1U);
        if (failure_bits != 0U) throw std::runtime_error("expert plan failed while capturing calibration");
        std::vector<unsigned> expert_offsets(std::size_t{experts} + 1U);
        read(expert_offsets.data(), offsets, expert_offsets.size());
        std::vector<unsigned> indices(gather ? assignments : 0U);
        if (gather) read(indices.data(), gather, indices.size());
        std::vector<std::uint16_t> operands(std::size_t{image_rows} * width);
        read(operands.data(), image, operands.size());
        record(down, width, expert_offsets, indices, operands);
    }
#endif
};

}  // namespace strix::moe_core::grouped_dispatch
