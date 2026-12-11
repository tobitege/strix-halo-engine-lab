#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdlib>
#include <iostream>

namespace strix::moe_core::grouped_dispatch {
struct CudaBackend;
}

namespace strix::tests::mini_moe {

struct Cuda {
    using MoeBackend = moe_core::grouped_dispatch::CudaBackend;
    using Stream = cudaStream_t;

    static void require(cudaError_t status) {
        if (status == cudaSuccess) return;
        std::cerr << cudaGetErrorString(status) << '\n';
        std::exit(1);
    }
    static void* allocate(std::size_t bytes) {
        void* memory = nullptr;
        require(cudaMallocManaged(&memory, bytes));
        return memory;
    }
    static Stream create_stream() {
        Stream stream{};
        require(cudaStreamCreate(&stream));
        return stream;
    }
    static void sync(Stream stream) { require(cudaStreamSynchronize(stream)); }
    static void destroy_stream(Stream stream) { require(cudaStreamDestroy(stream)); }
    static void release(void* memory) { require(cudaFree(memory)); }
};

bool check_cuda_r1(cudaStream_t stream);

}  // namespace strix::tests::mini_moe
