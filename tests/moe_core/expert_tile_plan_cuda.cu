// Device vs host expert tile plan: expert_tile_plan::build (cuda/core/arch/sm120/expert_tile_plan.cuh) must write the
// bytes of moe_core::expert_tile_plan::build_host for every case (tiles words and sorted assignment list), including
// skipped ids (negative, >= experts), skew, one expert, and A not a multiple of 32. Exit 77: no CUDA device.
// Docs: wave4/merge/moeport-SPEC.md

#include "cuda/core/arch/sm120/expert_tile_plan.cuh"
#include "moe_core/expert_tile_plan.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace etp = strix::moe_core::expert_tile_plan;
namespace dev = strix::cuda::core::expert_tile_plan;

#define CK(x)                                                                                    \
    do {                                                                                         \
        const cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) {                                                                 \
            std::printf("CUDA %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("expert_tile_plan_cuda: no CUDA device, skip\n");
        return 77;
    }
    std::mt19937 rng(1205U);
    int cases = 0, failures = 0;
    for (unsigned experts : {16U, 128U, 256U}) {
        for (unsigned top_k : {1U, 8U}) {
            for (unsigned rows : {1U, 2U, 3U, 4U, 8U, 16U, 64U, 100U, 512U}) {
                for (int variant = 0; variant < 4; ++variant) {
                    // 0 uniform, 1 skewed to four experts, 2 one expert, 3 uniform with skipped ids (-1, experts)
                    std::vector<int> ids(std::size_t{rows} * top_k);
                    std::uniform_int_distribution<unsigned> any(0U, experts - 1U), few(0U, 3U), skip(0U, 7U);
                    for (auto& id : ids) {
                        if (variant == 0) id = static_cast<int>(any(rng));
                        else if (variant == 1) id = static_cast<int>(few(rng) * 3U);
                        else if (variant == 2) id = 5;
                        else {
                            const unsigned s = skip(rng);
                            id = s == 0U ? -1 : (s == 1U ? static_cast<int>(experts) : static_cast<int>(any(rng)));
                        }
                    }
                    std::vector<unsigned> per(experts, 0U);
                    for (int id : ids)
                        if (id >= 0 && static_cast<unsigned>(id) < experts) ++per[static_cast<unsigned>(id)];
                    unsigned max_count = 0U;
                    for (unsigned c : per) max_count = c > max_count ? c : max_count;
                    for (unsigned tile : {8U, 16U, 64U, 128U, etp::tile_rows(max_count)}) {
                        const etp::Plan p = etp::plan_for(rows, top_k, experts, tile);
                        std::vector<unsigned> ht(etp::tiles_len(p), 0x5a5a5a5aU), hs(p.rows, 0x5a5a5a5aU);
                        etp::build_host(ids.data(), rows, top_k, experts, p, ht.data(), hs.data());
                        int* d_ids = nullptr;
                        unsigned *d_tiles = nullptr, *d_sorted = nullptr;
                        CK(cudaMalloc(&d_ids, ids.size() * sizeof(int)));
                        CK(cudaMalloc(&d_tiles, ht.size() * sizeof(unsigned)));
                        CK(cudaMalloc(&d_sorted, hs.size() * sizeof(unsigned)));
                        CK(cudaMemcpy(d_ids, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
                        CK(cudaMemset(d_tiles, 0xa5, ht.size() * sizeof(unsigned)));
                        CK(cudaMemset(d_sorted, 0xa5, hs.size() * sizeof(unsigned)));
                        CK(dev::build(d_ids, rows, top_k, experts, p, d_tiles, d_sorted, nullptr));
                        CK(cudaDeviceSynchronize());
                        std::vector<unsigned> dt(ht.size()), ds(hs.size());
                        CK(cudaMemcpy(dt.data(), d_tiles, dt.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
                        CK(cudaMemcpy(ds.data(), d_sorted, ds.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
                        CK(cudaFree(d_ids));
                        CK(cudaFree(d_tiles));
                        CK(cudaFree(d_sorted));
                        ++cases;
                        if (dt != ht || ds != hs) {
                            ++failures;
                            std::printf("FAIL experts=%u top_k=%u rows=%u variant=%d tile=%u\n", experts, top_k, rows,
                                        variant, tile);
                        }
                    }
                }
            }
        }
    }
    std::printf("expert_tile_plan_cuda: %d cases, %d failures\n", cases, failures);
    return failures == 0 ? 0 : 1;
}
