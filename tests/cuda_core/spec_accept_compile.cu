// Compile-only check of the device accept kernel entry (no GPU execution in CI).
#include "strix/cuda/spec_accept.cuh"

int main(int argc, char**) {
    if (argc < 1000) return 0;
    const auto status = strix::cuda::launch_spec_accept(nullptr, nullptr, nullptr, 0U, nullptr, 0U, 0U, 1U, nullptr,
                                                        nullptr, nullptr, nullptr);
    return status == cudaSuccess ? 0 : 1;
}
