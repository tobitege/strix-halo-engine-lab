#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "attn_core/cache_rows.hpp"
#include "core/f16_dense_q8a8.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
namespace q8 = strix::core::f16_dense_tall::q8a8;
using Image = strix::attn_core::cache_rows::ImageEpilogue;

void check(hipError_t result) {
    if (result != hipSuccess) {
        std::fprintf(stderr, "FAIL HIP %s\n", hipGetErrorString(result));
        std::exit(1);
    }
}
template<class T> struct Buffer {
    T* pointer = nullptr;
    std::size_t count;
    explicit Buffer(std::size_t n) : count(n) { check(hipMalloc(&pointer, n * sizeof(T))); }
    ~Buffer() { (void)hipFree(pointer); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void upload(const std::vector<T>& data) {
        check(hipMemcpy(pointer, data.data(), count * sizeof(T), hipMemcpyHostToDevice));
    }
    std::vector<T> download() const {
        std::vector<T> data(count);
        check(hipMemcpy(data.data(), pointer, count * sizeof(T), hipMemcpyDeviceToHost));
        return data;
    }
};

template<class T, class Launch>
bool compare(Buffer<T>& out, const Launch& launch) {
    constexpr unsigned baseline_waves = 8;
    check(hipMemset(out.pointer, 0xa5, sizeof(T) * out.count));
    launch(baseline_waves);
    check(hipGetLastError());
    const auto expected = out.download();
    check(hipMemset(out.pointer, 0x5a, sizeof(T) * out.count));
    launch(0U);
    check(hipGetLastError());
    const auto candidate = out.download();
    return std::memcmp(expected.data(), candidate.data(), sizeof(T) * out.count) == 0;
}

bool run(unsigned outputs, unsigned rows, unsigned batch) {
    constexpr unsigned inputs = 384U;
    constexpr unsigned bytes_per_row = inputs / 32U * 34U;
    const unsigned x_stride = inputs * batch;
    const unsigned out_stride = outputs * batch;

    std::vector<std::uint8_t> weights(std::size_t{out_stride} * bytes_per_row);
    for (std::size_t p = 0; p < weights.size(); p += 34U) {
        const std::uint16_t scale = p % 3U == 0U ? 0xa580U : 0x2780U;
        std::memcpy(weights.data() + p, &scale, sizeof(scale));
        for (unsigned j = 0; j < 32; ++j) weights[p + 2U + j] = static_cast<std::uint8_t>((p * 5U + j * 57U) & 255U);
    }
    std::vector<std::int8_t> codes(std::size_t{rows} * x_stride);
    for (std::size_t j = 0; j < codes.size(); ++j) codes[j] = static_cast<std::int8_t>(int((j * 61U + j / 17U) % 255U) - 127);
    std::vector<float> deltas(codes.size() / 32U);
    for (std::size_t j = 0; j < deltas.size(); ++j) deltas[j] = static_cast<float>(1U + j % 11U) / 4096.0F;

    Buffer<std::uint8_t> dw(weights.size());
    Buffer<std::int8_t> da(codes.size());
    Buffer<float> dd(deltas.size()), out(std::size_t{rows} * out_stride);
    Buffer<std::uint16_t> image(out.count);
    dw.upload(weights);
    da.upload(codes);
    dd.upload(deltas);
    q8::View v{};
    v.weight = dw.pointer;
    v.codes = da.pointer;
    v.deltas = dd.pointer;
    v.out = out.pointer;
    v.row_bytes = bytes_per_row;
    v.in = inputs;
    v.count = outputs;
    v.rows = rows;
    v.x_stride = x_stride;
    v.out_stride = out_stride;
    v.batch = batch;
    v.batch_in = inputs;
    v.batch_out = outputs;
    v.batch_weight_bytes = std::uint64_t{outputs} * bytes_per_row;

    bool passed = true;
    for (unsigned form : {0U, q8::kWPacked}) {
        for (unsigned round : {0U, 1U}) {
            v.round_bf16 = round;
            passed &= compare(out, [&](unsigned waves) { q8::enqueue(v, nullptr, waves, form); });
        }
        v.round_bf16 = 0U;
        passed &= compare(image, [&](unsigned waves) { q8::enqueue_image<Image>(v, image.pointer, nullptr, nullptr, waves, form); });
    }
    const auto elapsed = [&](unsigned waves) {
        q8::enqueue(v, nullptr, waves);
        check(hipDeviceSynchronize());
        const auto begin = std::chrono::steady_clock::now();
        for (unsigned rep = 0; rep < 16U; ++rep) q8::enqueue(v, nullptr, waves);
        check(hipDeviceSynchronize());
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count() / 16.0;
    };
    const double base_ms = elapsed(8U);
    const double panel_ms = elapsed(0U);
    std::printf("%s dense outputs=%u rows=%u batch=%u legacy_ms=%.4f panel_ms=%.4f\n",
                passed ? "PASS" : "FAIL", outputs, rows, batch, base_ms, panel_ms);
    return passed;
}
}  // namespace

int main() {
    const bool a = run(128, 65, 1);
    const bool b = run(192, 129, 2);
    const bool c = run(256, 257, 1);
    return a && b && c ? 0 : 1;
}
