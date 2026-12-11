#include "core/lowprec_hip/iu4r_row_dot.hpp"
#include "strix/hip/legacy_launch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>

namespace {
namespace iu4r = strix::core::iu4r;
namespace a8 = strix::core::iu4r_a8;
using Storage = strix::weight::Q4G64Storage;
constexpr unsigned K = 512U, N = 17U;
constexpr auto row_bytes = Storage::row_bytes(K);

struct Image {
    float input[K];
    std::uint8_t weight[N * row_bytes];
    a8::ActivationWords codes[K / 8U];
    float scales[K / 256U], output[N];
};

__global__ void prepare(Image* image) {
    iu4r::stage_row_block([&](unsigned k) { return image->input[k]; }, threadIdx.x,
        blockIdx.x, image->codes, image->scales);
}

__global__ void evaluate(Image* image) {
    const unsigned row = blockIdx.x, lane = threadIdx.x;
    const float value = iu4r::dot_row(image->weight + row * row_bytes, image->codes, K, lane);
    if (lane == 0U) image->output[row] = value;
}

bool check(const Image& image) {
    std::array<float, K> rotated{};
    std::copy_n(image.input, K, rotated.begin());
    iu4r::rotate_rows(rotated.data(), 1U, K);
    std::array<int, K> codes{};
    for (unsigned k = 0; k < K; ++k) {
        const auto w = image.codes[k / 8U];
        codes[k] = static_cast<std::int8_t>((k % 2U ? w.odd : w.even) >> (8U * ((k / 2U) % 4U)));
        const float scale = image.scales[k / 256U];
        if (std::abs(static_cast<float>(codes[k]) * scale - rotated[k]) > scale * 0.501F + 1.0e-7F)
            return false;
    }
    for (unsigned n = 0; n < N; ++n) {
        float reference = 0.0F;
        const auto* row = image.weight + n * row_bytes;
        for (unsigned k = 0; k < K; k += Storage::group) {
            const auto* block = row + (k / Storage::elements) * Storage::bytes;
            int dot = 0;
            for (unsigned j = 0; j < Storage::group; ++j)
                dot += Storage::code(block, (k + j) % Storage::elements) * codes[k + j];
            const float scale = (k / Storage::group % 2U ? 0.5F : 1.0F) * image.scales[k / 256U];
            reference = std::fma(scale, static_cast<float>(dot), reference);
        }
        if (image.output[n] != reference) return false;
    }
    return true;
}
}  // namespace

int main() {
    Image image{};
    for (unsigned k = 0; k < K; ++k)
        image.input[k] = static_cast<float>(static_cast<int>(k * 19U % 53U) - 26) / 32.0F;
    for (unsigned n = 0; n < N; ++n) {
        for (unsigned block = 0; block < K / Storage::elements; ++block) {
            auto* p = image.weight + n * row_bytes + block * Storage::bytes;
            for (unsigned j = 0; j < Storage::low_bytes; ++j)
                p[j] = static_cast<std::uint8_t>(n * 67U + block * 53U + j * 19U);
            p[Storage::scale_offset + 1U] = 0x3cU;
            p[Storage::scale_offset + 3U] = 0x38U;
        }
    }
    Image* device = nullptr;
    const auto ok = [](hipError_t status) {
        if (status == hipSuccess) return true;
        std::cerr << hipGetErrorString(status) << '\n';
        return false;
    };
    if (!ok(hipMalloc(&device, sizeof image)) || !ok(hipMemcpy(device, &image, sizeof image, hipMemcpyHostToDevice)))
        return 1;
    STRIX_HIP_LAUNCH_GGL(Wave32, prepare, dim3(K / 256U), dim3(32), 0, nullptr, device);
    STRIX_HIP_LAUNCH_GGL(Wave32, evaluate, dim3(N), dim3(32), 0, nullptr, device);
    if (!ok(hipGetLastError()) || !ok(hipMemcpy(&image, device, sizeof image, hipMemcpyDeviceToHost)) ||
        !ok(hipFree(device)) || !check(image)) return 1;
    std::cout << "PASS H256 A8 device row trait K=512 outputs=17 K64-fold=bitwise\n";
    return 0;
}
