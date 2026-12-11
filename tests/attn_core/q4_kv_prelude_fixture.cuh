#pragma once

#include "attn_core/q4_kv_prelude_device.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
namespace q4 = strix::attn_core::q4_kv;

#if defined(__HIPCC__)
#define STRIX_Q4_RT(op) hip##op
using Event = hipEvent_t;
#else
#define STRIX_Q4_RT(op) cuda##op
using Event = cudaEvent_t;
#endif

void check(q4::detail::Error e) {
    if (e != q4::detail::success) {
        std::fprintf(stderr, "%s\n", STRIX_Q4_RT(GetErrorString)(e));
        std::exit(2);
    }
}

template <class T>
class Buffer {
public:
    explicit Buffer(std::size_t n) {
        void* data = nullptr;
        check(STRIX_Q4_RT(MallocManaged)(&data, n * sizeof(T)));
        ptr = static_cast<T*>(data);
    }
    ~Buffer() { check(STRIX_Q4_RT(Free)(ptr)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    T* ptr = nullptr;
};

bool exercise(unsigned rows, unsigned width, bool timing) {
    const unsigned heads = 3, rotary = width / 4U, stride = width * heads + 16U;
    const std::size_t count = std::size_t{rows} * width * heads, blocks = count / q4::group;
    Buffer<float> input[3] = {Buffer<float>(std::size_t{rows} * stride), Buffer<float>(std::size_t{rows} * stride),
                             Buffer<float>(std::size_t{rows} * stride)};
    Buffer<float> control[3] = {Buffer<float>(count), Buffer<float>(count), Buffer<float>(count)};
    Buffer<float> fused[3] = {Buffer<float>(count), Buffer<float>(count), Buffer<float>(count)};
    Buffer<q4::Block> control_k(blocks), control_v(blocks), fused_k(blocks), fused_v(blocks);
    Buffer<float> weights(width), cs(std::size_t{rows} * rotary);
    Buffer<std::uint32_t> pos(rows);
    Buffer<unsigned> failure(1);
    *failure.ptr = 0;
    for (unsigned arm = 0; arm < 3U; ++arm)
        for (unsigned i = 0; i < rows * stride; ++i)
            input[arm].ptr[i] = static_cast<float>(static_cast<int>((i + arm * 7U) * 59U % 101U) - 50) / 16.0F;
    for (unsigned i = 0; i < width; ++i) weights.ptr[i] = 0.5F + static_cast<float>(i % 13U) / 16.0F;
    for (unsigned i = 0; i < rows; ++i) {
        pos.ptr[i] = rows - 1U - i;
        for (unsigned j = 0; j < rotary; j += 2U) {
            const float angle = static_cast<float>((i + 1U) * (j + 1U)) / 256.0F;
            cs.ptr[std::size_t{i} * rotary + j] = std::cos(angle);
            cs.ptr[std::size_t{i} * rotary + j + 1U] = std::sin(angle);
        }
    }
    q4::Args a{{{input[0].ptr, weights.ptr, control[0].ptr, nullptr, heads, stride, true},
                {input[1].ptr, weights.ptr, control[1].ptr, control_k.ptr, heads, stride, true},
                {input[2].ptr, nullptr, control[2].ptr, control_v.ptr, heads, stride, false}},
               cs.ptr, pos.ptr, 0U, rows, rows, width, rotary, 1e-6F, failure.ptr};
    auto b = a;
    for (unsigned i = 0; i < 3U; ++i) b.plane[i].transformed = fused[i].ptr;
    b.plane[1].packed = fused_k.ptr;
    b.plane[2].packed = fused_v.ptr;

    check(q4::enqueue(a, q4::Prelude::separate, nullptr));
    check(q4::enqueue(b, q4::Prelude::fused, nullptr));
    check(STRIX_Q4_RT(DeviceSynchronize)());
    bool ok = *failure.ptr == 0U && std::memcmp(control_k.ptr, fused_k.ptr, blocks * sizeof(q4::Block)) == 0 &&
        std::memcmp(control_v.ptr, fused_v.ptr, blocks * sizeof(q4::Block)) == 0;
    for (unsigned i = 0; i < 3U; ++i)
        ok &= std::memcmp(control[i].ptr, fused[i].ptr, count * sizeof(float)) == 0;

    if (timing) {
        b.plane[1].transformed = nullptr;
        b.plane[2].transformed = nullptr;
        Event begin{}, end{};
        check(STRIX_Q4_RT(EventCreate)(&begin));
        check(STRIX_Q4_RT(EventCreate)(&end));
        std::vector<float> ms[2];
        for (unsigned pair = 0; pair < 6U; ++pair)
            for (unsigned pass = 0; pass < 2U; ++pass) {
                const unsigned arm = (pair + pass) & 1U;
                check(STRIX_Q4_RT(EventRecord)(begin, nullptr));
                check(q4::enqueue(arm == 0U ? a : b, arm == 0U ? q4::Prelude::separate : q4::Prelude::fused, nullptr));
                check(STRIX_Q4_RT(EventRecord)(end, nullptr));
                check(STRIX_Q4_RT(EventSynchronize)(end));
                float elapsed = 0;
                check(STRIX_Q4_RT(EventElapsedTime)(&elapsed, begin, end));
                if (pair != 0U) ms[arm].push_back(elapsed);
            }
        for (auto& arm : ms) std::sort(arm.begin(), arm.end());
        std::printf("rows=%u width=%u separate=%.4fms fused=%.4fms %s\n", rows, width, ms[0][2], ms[1][2],
                    ok ? "EXACT" : "MISMATCH");
        check(STRIX_Q4_RT(EventDestroy)(begin));
        check(STRIX_Q4_RT(EventDestroy)(end));
    }
    pos.ptr[0] = rows;
    check(q4::enqueue(b, q4::Prelude::fused, nullptr));
    check(STRIX_Q4_RT(DeviceSynchronize)());
    return ok && *failure.ptr != 0U;
}

int run(int argc, char** argv) {
    int count = 0;
    if (STRIX_Q4_RT(GetDeviceCount)(&count) != q4::detail::success || !count) return 77;
    const bool timing = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
    for (const unsigned width : {64U, 128U, 256U, 512U})
        for (const unsigned rows : {1U, 4U, 16U, 256U})
            if (!exercise(rows, width, timing)) return 1;
    return 0;
}
} // namespace

#undef STRIX_Q4_RT
