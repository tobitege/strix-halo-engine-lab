// FP16 K/V decode fixture. The GPU runs are separate from host-only CI.
#include "strix/attention_split_plan.hpp"
#include "strix/cuda_core/attention.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

void check(cudaError_t error) {
    if (error == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(error));
    std::exit(2);
}

template <typename T>
struct Buffer {
    T* data = nullptr;
    explicit Buffer(std::size_t count) { check(cudaMalloc(&data, count * sizeof(T))); }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void copy(const std::vector<T>& src) { check(cudaMemcpy(data, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice)); }
};

// Power-of-two values isolate the operands' summation order and keep the
// residual term sensitive to the original FP32 query.
bool test(unsigned width, unsigned group, unsigned keys, bool wrapped, bool bench) {
    const unsigned window = wrapped ? keys : 0U;
    const unsigned capacity = keys, pos = wrapped ? keys + 12U : keys - 1U;
    const float scale = 1.0F / std::sqrt(static_cast<float>(width));
    std::vector<__half> k(std::size_t{capacity} * width), v(k.size());
    std::vector<float> q(std::size_t{group} * width), out(q.size()), sink(group, -0.25F);
    const auto key = [](unsigned row, unsigned d) { return 0.125F * static_cast<float>(static_cast<int>((row * 5U + d) % 17U) - 8); };
    const auto value = [](unsigned row, unsigned d) { return 0.0625F * static_cast<float>(static_cast<int>((row * 7U + d) % 23U) - 11); };
    const unsigned first = pos + 1U - keys;
    for (unsigned r = first; r <= pos; ++r) {
        for (unsigned d = 0; d < width; ++d) {
            k[std::size_t{r % capacity} * width + d] = __float2half_rn(key(r, d));
            v[std::size_t{r % capacity} * width + d] = __float2half_rn(value(r, d));
        }
    }
    for (unsigned i = 0; i < q.size(); ++i)
        q[i] = 0.03125F * static_cast<float>(static_cast<int>(i % 31U) - 15) + 0.00006103515625F;
    const auto splits = strix::attn_split::decode_split_capacity(capacity, window);
    const std::size_t partial_count = std::size_t{splits} * group * (width + 2U);
    Buffer<float> dq(q.size()), dst(q.size()), ds(sink.size()), scratch(partial_count);
    Buffer<__half> dk(k.size()), dv(v.size());
    Buffer<unsigned> dp(1);
    dq.copy(q); dk.copy(k); dv.copy(v); ds.copy(sink); dp.copy({pos});
    const strix::cuda_core::AttentionDims dims{group, 1U, width, scale, capacity};
    const strix::cuda_core::PreparedBf16Flash prepared{nullptr, ds.data, 0U, window, wrapped};
    const auto launch = [&](bool split) {
        if (split)
            return strix::cuda_core::attention_decode_prepared_split_f16x2(
                dims, prepared, dq.data, dk.data, dv.data, pos, dst.data, scratch.data, partial_count, nullptr, dp.data);
        return strix::cuda_core::attention_decode_prepared_f16x2(
            dims, prepared, dq.data, dk.data, dv.data, pos, dst.data, nullptr, dp.data);
    };
    std::vector<double> reference(q.size());
    for (unsigned h = 0; h < group; ++h) {
        std::vector<double> probability(keys);
        double denominator = std::exp(static_cast<double>(sink[h]));
        for (unsigned r = first; r <= pos; ++r) {
            double dot = 0.0;
            for (unsigned d = 0; d < width; ++d)
                dot += static_cast<double>(q[std::size_t{h} * width + d]) * key(r, d);
            probability[r - first] = std::exp(dot * scale);
            denominator += probability[r - first];
        }
        for (unsigned d = 0; d < width; ++d) {
            double numerator = 0.0;
            for (unsigned r = first; r <= pos; ++r) numerator += probability[r - first] * value(r, d);
            reference[std::size_t{h} * width + d] = numerator / denominator;
        }
    }
    bool ok = true;
    for (const bool split : {false, true}) {
        check(launch(split));
        check(cudaMemcpy(out.data(), dst.data, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double max_error = 0.0;
        for (std::size_t i = 0; i < out.size(); ++i) {
            const double error = std::abs(out[i] - reference[i]);
            ok &= std::isfinite(error) && error <= 0.002;
            max_error = std::max(max_error, error);
        }
        if (bench || !ok) {
            cudaEvent_t begin{}, end{};
            check(cudaEventCreate(&begin));
            check(cudaEventCreate(&end));
            check(cudaEventRecord(begin));
            for (unsigned i = 0; i < 40U; ++i) check(launch(split));
            check(cudaEventRecord(end));
            check(cudaEventSynchronize(end));
            float ms = 0.0F;
            check(cudaEventElapsedTime(&ms, begin, end));
            check(cudaEventDestroy(begin));
            check(cudaEventDestroy(end));
            std::printf("D%u G%u K%u ring=%u split=%u us=%.3f error=%.7g\n",
                        width, group, keys, unsigned(wrapped), unsigned(split), static_cast<double>(ms) * 25.0, max_error);
        }
    }
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
    bool ok = true;
    for (const unsigned width : {128U, 256U, 512U})
        for (const unsigned group : {1U, 4U, 8U, 16U})
            for (const unsigned keys : {128U, 350U, 1024U, 8192U})
                ok &= test(width, group, keys, keys == 350U, bench);
    std::puts(ok ? "FP16 residual decode PASS" : "FP16 residual decode FAIL");
    return ok ? 0 : 1;
}
