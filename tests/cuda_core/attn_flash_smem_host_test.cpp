#include "cuda/core/attn_flash_smem.hpp"

#include <atomic>
#include <barrier>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace smem = strix::cuda_core::flash_smem;

namespace {

constexpr int kDefaultBytes = 35 * 1024;
constexpr int kBoundaryBytes = 48 * 1024;
constexpr int kOptInBytes = 64 * 1024;
thread_local unsigned long long context_id = 1U;
std::atomic<unsigned> writes = 0U;
std::atomic<unsigned> id_queries = 0U;
std::atomic<bool> fail_once = false;

void kernel_a() {}
void kernel_b() {}
void kernel_c() {}

void check(bool good, const char* message) {
    if (good) return;
    std::fprintf(stderr, "FAIL: %s\n", message);
    std::exit(1);
}

CUresult CUDAAPI mock_context_id(CUcontext context, unsigned long long* id) {
    check(context == nullptr, "query the current context");
    ++id_queries;
    if (!context_id) return CUDA_ERROR_INVALID_CONTEXT;
    *id = context_id;
    return CUDA_SUCCESS;
}

}  // namespace

extern "C" cudaError_t CUDARTAPI cudaGetDriverEntryPointByVersion(
    const char* symbol, void** entry, unsigned version, unsigned long long flags,
    cudaDriverEntryPointQueryResult* result) {
    check(std::strcmp(symbol, "cuCtxGetId") == 0 && version == 12000U && flags == cudaEnableDefault,
          "request the CUDA 12 context ID ABI");
    *entry = reinterpret_cast<void*>(&mock_context_id);
    if (result) *result = cudaDriverEntryPointSuccess;
    return cudaSuccess;
}

extern "C" cudaError_t CUDARTAPI cudaFuncSetAttribute(const void* kernel, cudaFuncAttribute attribute, int bytes) {
    check(kernel != nullptr && attribute == cudaFuncAttributeMaxDynamicSharedMemorySize &&
              (bytes == kDefaultBytes || bytes == kBoundaryBytes || bytes == kOptInBytes),
          "pass through the symbol, attribute and bytes");
    ++writes;
    return fail_once.exchange(false) ? cudaErrorInvalidValue : cudaSuccess;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--uncached") == 0) {
        check(smem::reserve<kDefaultBytes>(kernel_a) == cudaSuccess &&
                  smem::reserve<kOptInBytes>(kernel_b) == cudaSuccess &&
                  smem::reserve<kOptInBytes>(kernel_b) == cudaSuccess && writes == 3U && id_queries == 0U,
              "off switch uses the original configuration path");
        std::puts("attn-flash-smem-host: uncached PASS");
        return 0;
    }

    check(smem::reserve<kDefaultBytes>(kernel_a) == cudaSuccess && writes == 0U && id_queries == 0U,
          "default-size eager launch needs no CUDA call");
    check(smem::reserve<kDefaultBytes>(kernel_a, true) == cudaSuccess &&
              smem::reserve<kDefaultBytes>(kernel_a, true) == cudaSuccess && writes == 1U,
          "program preparation validates the default-size kernel once");

    fail_once = true;
    check(smem::reserve<kOptInBytes>(kernel_b) == cudaErrorInvalidValue &&
              smem::reserve<kOptInBytes>(kernel_b) == cudaSuccess &&
              smem::reserve<kOptInBytes>(kernel_b) == cudaSuccess && writes == 3U,
          "failed opt-in is retried and success is cached");
    context_id = 2U;
    check(smem::reserve<kOptInBytes>(kernel_b) == cudaSuccess && writes == 4U,
          "recreated context needs its own opt-in");
    check(smem::reserve<kOptInBytes>(kernel_a) == cudaSuccess && writes == 5U,
          "different kernel symbols keep separate entries");
    context_id = 1U;
    check(smem::reserve<kOptInBytes>(kernel_b) == cudaSuccess && writes == 5U,
          "switching back reuses that context's opt-in");
    context_id = 0U;
    check(smem::reserve<kOptInBytes>(kernel_b) == cudaSuccess &&
              smem::reserve<kOptInBytes>(kernel_b) == cudaSuccess && writes == 7U,
          "no current context uses the uncached path");

    std::barrier start(2);
    const auto reserve_concurrently = [&] {
        context_id = 3U;
        start.arrive_and_wait();
        check(smem::reserve<kOptInBytes>(kernel_b) == cudaSuccess, "concurrent cold reservation");
    };
    std::thread a(reserve_concurrently);
    std::thread b(reserve_concurrently);
    a.join();
    b.join();
    check(writes == 8U, "concurrent callers publish one successful configuration");

    context_id = 3U;
    int bytes = 0;
    check(smem::context_ceiling(kernel_b, [](int&) { return cudaErrorInvalidValue; }, bytes) == cudaSuccess &&
              bytes == kOptInBytes, "read the cached ceiling for projected admission");
    check(smem::reserve<kBoundaryBytes>(kernel_c) == cudaSuccess &&
              smem::reserve<kBoundaryBytes>(kernel_c) == cudaSuccess && writes == 9U,
          "cache the 48 KiB boundary instead of bypassing configuration");
    std::puts("attn-flash-smem-host: cached PASS");
    return 0;
}
