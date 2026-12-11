#include "moe_core/microscaled_r1.hpp"
#include "cuda/core/moe_r1_bound.hpp"
#include "strix/device/runtime.hpp"

namespace strix::moe_core::microscaled_r1 {
namespace {

template <unsigned Rows, unsigned TopK, bool GateUp>
cudaError_t launch_width(const StepArgs& args, packed::MatrixFormat format, cudaStream_t stream) {
    switch (format) {
    case packed::MatrixFormat::nvfp4: return enqueue_step<Rows, packed::MatrixFormat::nvfp4, TopK, GateUp>(args, stream);
    case packed::MatrixFormat::mxfp8: return enqueue_step<Rows, packed::MatrixFormat::mxfp8, TopK, GateUp>(args, stream);
    case packed::MatrixFormat::affine4:
    case packed::MatrixFormat::sp3:
    default: break;
    }
    return cudaErrorInvalidValue;
}

template <unsigned TopK, bool GateUp>
cudaError_t launch_width(const StepArgs& args, packed::MatrixFormat format, unsigned rows, cudaStream_t stream) {
    switch (rows) {
    case 1U: return launch_width<1, TopK, GateUp>(args, format, stream);
    case 2U: return launch_width<2, TopK, GateUp>(args, format, stream);
    case 4U: return launch_width<4, TopK, GateUp>(args, format, stream);
    case 8U: return launch_width<8, TopK, GateUp>(args, format, stream);
    case 16U: return launch_width<16, TopK, GateUp>(args, format, stream);
    default: return cudaErrorInvalidValue;
    }
}

}  // namespace

void enqueue_cuda_step(const StepArgs& args, packed::MatrixFormat format, unsigned rows, unsigned top_k, bool gate_up,
                       void* stream) {
    const auto queue = static_cast<cudaStream_t>(stream);
    const auto status = ::strix::cuda::core::r1_bound::StepTopK::dispatch(top_k, cudaErrorInvalidValue, [&](auto k) {
        return gate_up ? launch_width<decltype(k)::value, true>(args, format, rows, queue)
                       : launch_width<decltype(k)::value, false>(args, format, rows, queue);
    });
    device::native::check(status, "enqueue WR2 packed leaf");
}

}  // namespace strix::moe_core::microscaled_r1
