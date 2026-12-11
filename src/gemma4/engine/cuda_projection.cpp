#include "host_backend.hpp"
#include "strix/cuda_core/chunk16_linear.hpp"
#include "strix/device/cuda_enumerator.hpp"

namespace strix::gemma4::engine {

LinearRecipe cuda_projection() {
    (void)device::bind_cuda();
    auto projection = std::make_shared<cuda_core::Chunk16Linear>();
    return [projection = std::move(projection)](LinearView view, const float* x, std::size_t rows, float* out,
                                                const ParallelOutputs&) {
        using Format = cuda_core::Chunk16Weight;
        Format format{};
        switch (view.format) {
        case WeightFormat::f32: format = Format::f32; break;
        case WeightFormat::bf16: format = Format::bf16; break;
        case WeightFormat::q8_0: format = Format::q8_0; break;
        case WeightFormat::q4_k: format = Format::q4_k; break;
        case WeightFormat::q6_k: format = Format::q6_k; break;
        case WeightFormat::exl3_mul1: return false;  // preserve the transformed reference recipe
        default: return false;
        }
        projection->project({view.data, view.inputs, view.outputs, view.row_bytes, format},
                            static_cast<std::uint32_t>(rows), {x, rows * view.inputs}, {out, rows * view.outputs});
        return true;
    };
}

void bind_cuda_cli(int& argc, char** argv) {
    (void)device::bind_cuda_main(argc, argv);
}

} // namespace strix::gemma4::engine
