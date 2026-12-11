// Device commit by accepted length (src/cuda/core/spec_kv_rollback.cu) == its host reference, which the session
// suite (tests/session_device_commit_tests.cpp) proves bitwise equal to commit_staged_batch. Two lanes, random keeps
// over every keep of the window (0 .. rows, and one invalid keep), histories of several widths.
#include "cuda/core/spec_kv_rollback.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <random>
#include <vector>

namespace {

void need(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "FAIL %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

int main() {
    namespace s = strix::session;
    constexpr std::uint32_t kRows = 3U, kWindow = 6U, kLanes = 2U;
    const std::uint32_t widths[] = {3U, 130U, 7U};
    std::mt19937 rng(7U);
    unsigned failures = 0U;
    for (std::uint32_t keep0 = 0U; keep0 <= kWindow + 1U; ++keep0) {
        const std::uint32_t keeps[kLanes] = {keep0, static_cast<std::uint32_t>(rng() % (kWindow + 1U))};
        std::vector<std::vector<float>> history, checkpoint, tape;
        std::vector<s::SpecKvRegion> host_regions, dev_regions;
        std::vector<float*> dev_history;
        std::vector<void*> owned;
        std::uint32_t max_elements = 0U;
        for (std::uint32_t lane = 0U; lane < kLanes; ++lane)
            for (const auto width : widths) {
                const auto n = std::size_t{kRows} * width;
                max_elements = std::max(max_elements, static_cast<std::uint32_t>(n));
                std::vector<float> h(n), c(n), t(std::size_t{kWindow} * width);
                for (auto& v : h) v = static_cast<float>(rng() % 1000U) * 0.25F;
                for (auto& v : c) v = static_cast<float>(rng() % 1000U) * 0.5F;
                for (auto& v : t) v = static_cast<float>(rng() % 1000U) * 0.125F;
                float *dh = nullptr, *dc = nullptr, *dt = nullptr;
                need(cudaMalloc(&dh, n * sizeof(float)), "malloc");
                need(cudaMalloc(&dc, n * sizeof(float)), "malloc");
                need(cudaMalloc(&dt, t.size() * sizeof(float)), "malloc");
                need(cudaMemcpy(dh, h.data(), n * sizeof(float), cudaMemcpyHostToDevice), "copy");
                need(cudaMemcpy(dc, c.data(), n * sizeof(float), cudaMemcpyHostToDevice), "copy");
                need(cudaMemcpy(dt, t.data(), t.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
                owned.insert(owned.end(), {dh, dc, dt});
                history.push_back(std::move(h));
                checkpoint.push_back(std::move(c));
                tape.push_back(std::move(t));
                dev_history.push_back(dh);
                dev_regions.push_back({dh, dc, dt, kRows, width, lane});
            }
        for (std::size_t i = 0; i < history.size(); ++i)
            host_regions.push_back({history[i].data(), checkpoint[i].data(), tape[i].data(), kRows,
                                    dev_regions[i].width, dev_regions[i].lane});
        std::uint32_t host_committed[kLanes] = {10U, 20U}, host_status[kLanes] = {};
        const s::SpecKvLane host_lanes[kLanes] = {{kWindow, &host_committed[0], &host_status[0]},
                                                  {kWindow, &host_committed[1], &host_status[1]}};
        s::spec_kv_commit_reference(host_regions, host_lanes, keeps);

        std::uint32_t* dev_counters = nullptr;  // committed[2], status[2], keeps[2]
        need(cudaMalloc(&dev_counters, 6U * sizeof(std::uint32_t)), "malloc");
        const std::uint32_t init[6] = {10U, 20U, 0U, 0U, keeps[0], keeps[1]};
        need(cudaMemcpy(dev_counters, init, sizeof(init), cudaMemcpyHostToDevice), "copy");
        const s::SpecKvLane lanes[kLanes] = {{kWindow, dev_counters + 0, dev_counters + 2},
                                             {kWindow, dev_counters + 1, dev_counters + 3}};
        s::SpecKvRegion* d_regions = nullptr;
        s::SpecKvLane* d_lanes = nullptr;
        need(cudaMalloc(&d_regions, dev_regions.size() * sizeof(s::SpecKvRegion)), "malloc");
        need(cudaMalloc(&d_lanes, sizeof(lanes)), "malloc");
        need(cudaMemcpy(d_regions, dev_regions.data(), dev_regions.size() * sizeof(s::SpecKvRegion),
                        cudaMemcpyHostToDevice), "copy");
        need(cudaMemcpy(d_lanes, lanes, sizeof(lanes), cudaMemcpyHostToDevice), "copy");
        s::enqueue_spec_kv_commit(d_regions, static_cast<std::uint32_t>(dev_regions.size()), d_lanes, kLanes,
                                  dev_counters + 4, max_elements, nullptr);
        need(cudaDeviceSynchronize(), "kernel");
        std::uint32_t got[6] = {};
        need(cudaMemcpy(got, dev_counters, sizeof(got), cudaMemcpyDeviceToHost), "copy");
        for (std::uint32_t lane = 0U; lane < kLanes; ++lane)
            if (got[lane] != host_committed[lane] || got[2U + lane] != host_status[lane]) ++failures;
        for (std::size_t i = 0; i < history.size(); ++i) {
            std::vector<float> d(history[i].size());
            need(cudaMemcpy(d.data(), dev_history[i], d.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy");
            if (std::memcmp(d.data(), history[i].data(), d.size() * sizeof(float)) != 0) ++failures;
        }
        for (auto* p : owned) need(cudaFree(p), "free");
        need(cudaFree(d_regions), "free");
        need(cudaFree(d_lanes), "free");
        need(cudaFree(dev_counters), "free");
    }
    std::printf("spec kv rollback: %s\n", failures == 0U ? "PASS bitwise == host reference" : "FAIL");
    return failures == 0U ? 0 : 1;
}
