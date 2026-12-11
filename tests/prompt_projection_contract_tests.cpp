// Host contract of the shared Q8 FP16 prompt projection view (src/core/hip_prompt_projection.hpp, view_contract):
// a bias is only accepted with the BF16 publication (round_bf16); the two publication modes, the stride and
// alignment rules, and missing operands. No device: supports_q8_f16 adds the tile and device checks on top.
#include "../src/core/hip_prompt_projection.hpp"

#include <cstdint>
#include <cstdio>
#include <string>

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}
}  // namespace

int main() {
    namespace pp = strix::core::prompt_projection;
    alignas(16) static float input[4 * 256] = {};
    alignas(16) static float output[4 * 128] = {};
    alignas(16) static float bias[128] = {};
    alignas(4) static std::uint8_t weights[128 * 256 / 32 * 34] = {};

    const pp::Q8Rows plain{weights, input, output, 256U, 128U, 4U, 256U, 128U};
    check(pp::view_contract(plain), "FP32 publication without bias admitted");

    pp::Q8Rows rounded = plain;
    rounded.round_bf16 = true;
    check(pp::view_contract(rounded), "BF16 publication without bias admitted");
    rounded.bias = bias;
    check(pp::view_contract(rounded), "BF16 publication with bias admitted");

    pp::Q8Rows bias_unrounded = plain;
    bias_unrounded.bias = bias;
    check(!pp::view_contract(bias_unrounded), "bias without the BF16 publication refused");

    pp::Q8Rows v = plain;
    v.input_stride = 252U;
    check(!pp::view_contract(v), "input stride below the width refused");
    v = plain;
    v.input_stride = 258U;
    check(!pp::view_contract(v), "input stride not a multiple of four floats refused");
    v = plain;
    v.input_stride = 260U;
    check(pp::view_contract(v), "padded input stride (multiple of four floats) admitted");
    v = plain;
    v.output_stride = 127U;
    check(!pp::view_contract(v), "output stride below the outputs refused");
    v = plain;
    v.input = input + 1;
    check(!pp::view_contract(v), "input rows off a 16-byte boundary refused");
    v = plain;
    v.weights = nullptr;
    check(!pp::view_contract(v), "missing weights refused");
    v = plain;
    v.input = nullptr;
    check(!pp::view_contract(v), "missing input refused");
    v = plain;
    v.output = nullptr;
    check(!pp::view_contract(v), "missing output refused");
    v = plain;
    v.width = 0x40000000U;
    v.input_stride = 0x40000000U;
    check(!pp::view_contract(v), "input stride beyond 32-bit byte offsets refused");

    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("prompt projection contract: bias/publication pairing, strides, alignment, operands PASS\n");
    return 0;
}
