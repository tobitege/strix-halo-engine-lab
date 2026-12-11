#include "attn_core/relu_score_screen_device.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace {
namespace score = strix::attn_core::relu_screen;
namespace ri = strix::attn_core::relu_interval;

void check(hipError_t result) {
    if (result != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(result));
        std::exit(2);
    }
}

template <class T>
struct Buffer {
    explicit Buffer(std::size_t size) {
        void* address = nullptr;
        check(hipMallocManaged(&address, sizeof(T) * size));
        data = static_cast<T*>(address);
    }
    ~Buffer() { check(hipFree(data)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    T* data = nullptr;
};

float sample(std::uint32_t i, unsigned seed) {
    i = (i + seed) * 0x85ebca6bU;
    i ^= i >> 13U;
    i *= 0xc2b2ae35U;
    i ^= i >> 16U;
    return static_cast<float>(static_cast<int>(i & 1023U) - 512) / 512.0F;
}

std::vector<unsigned> pick(const float* row, unsigned seen, unsigned top_k) {
    std::vector<unsigned> ids(seen);
    std::iota(ids.begin(), ids.end(), 0U);
    const auto order = [&](unsigned a, unsigned b) {
        return row[a] > row[b] || (row[a] == row[b] && a < b);
    };
    std::partial_sort(ids.begin(), ids.begin() + top_k, ids.end(), order);
    ids.resize(top_k);
    std::sort(ids.begin(), ids.end());
    return ids;
}

bool run(unsigned rows, unsigned context, bool adverse, bool bench) {
    constexpr unsigned ratio = 4, top_k = 512;
    const unsigned groups = context / ratio;
    const unsigned first = context - rows;
    const auto storage = std::size_t{rows} * groups;
    Buffer<float> q(std::size_t{rows} * ri::heads * ri::dimensions);
    Buffer<float> k(std::size_t{groups} * ri::dimensions);
    Buffer<float> full(storage), filtered(storage);
    const auto bytes = score::scratch_bytes(rows, groups);
    Buffer<std::byte> workspace(bytes);
    for (unsigned i = 0; i < rows * ri::heads * ri::dimensions; ++i) q.data[i] = sample(i, 44);
    for (unsigned i = 0; i < groups * ri::dimensions; ++i) k.data[i] = sample(i, 957);
    if (adverse) {
        std::fill_n(q.data, ri::heads * ri::dimensions, 0.0F);
        k.data[ri::dimensions] = std::numeric_limits<float>::infinity();
        k.data[2U * ri::dimensions] = std::numeric_limits<float>::quiet_NaN();
    }
    std::fill_n(full.data, storage, -123.0F);
    std::fill_n(filtered.data, storage, -123.0F);
    const score::Args a{q.data, k.data, full.data, groups, first, rows, groups, ratio, top_k};
    auto b = a;
    b.scores = filtered.data;

    const auto full_score = [&] {
        constexpr unsigned threads = score::detail::screen_threads;
        constexpr unsigned warps = threads / score::detail::warp_width;
        score::detail::score_tree<false><<<dim3(1U + (groups - 1U) / warps, rows), threads>>>(a, nullptr);
        check(hipGetLastError());
    };
    full_score();
    check(score::enqueue(b, workspace.data, bytes, nullptr));
    check(hipDeviceSynchronize());
    unsigned pruned = 0;
    for (unsigned r = 0; r < rows; ++r) {
        const unsigned live = (first + r + 1U) / ratio;
        const auto* reference = full.data + std::size_t{r} * groups;
        const auto* variant = filtered.data + std::size_t{r} * groups;
        for (unsigned i = 0; i < groups; ++i) {
            if (i < live && variant[i] == -std::numeric_limits<float>::infinity()) ++pruned;
            else if (std::memcmp(&reference[i], &variant[i], sizeof(float)) != 0) return false;
        }
        if (pick(reference, live, top_k) != pick(variant, live, top_k)) return false;
    }
    std::printf("rows=%u context=%u pruned=%u of %zu\n", rows, context, pruned, storage);
    if (bench) {
        hipEvent_t begin{}, end{};
        check(hipEventCreate(&begin));
        check(hipEventCreate(&end));
        std::vector<float> ms[2];
        for (unsigned pair = 0; pair < 6U; ++pair)
            for (unsigned pass = 0; pass < 2U; ++pass) {
                const unsigned arm = (pair + pass) & 1U;
                check(hipEventRecord(begin, nullptr));
                if (arm == 0U) full_score();
                else check(score::enqueue(b, workspace.data, bytes, nullptr));
                check(hipEventRecord(end, nullptr));
                check(hipEventSynchronize(end));
                float elapsed = 0;
                check(hipEventElapsedTime(&elapsed, begin, end));
                if (pair != 0U) ms[arm].push_back(elapsed);
            }
        for (auto& arm : ms) std::sort(arm.begin(), arm.end());
        std::printf("full wave/tree %.4fms screened %.4fms\n", ms[0][2], ms[1][2]);
        check(hipEventDestroy(begin));
        check(hipEventDestroy(end));
    }
    return true;
}
} // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) return 77;
    const bool bench = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
    if (!run(5U, 65539U, true, false)) return 1;
    for (const unsigned context : {65539U, 131071U, 262143U})
        if (!run(32U, context, false, bench)) return 1;
    return 0;
}
