#include "mini_moe_cuda.hpp"
#include "mini_moe_device_fixture.hpp"

namespace strix::tests::mini_moe {

bool check_cuda_r1(cudaStream_t stream) {
    return verify_r1<Cuda>(stream);
}

}  // namespace strix::tests::mini_moe
