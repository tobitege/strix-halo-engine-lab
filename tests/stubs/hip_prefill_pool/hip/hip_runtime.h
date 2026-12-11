#pragma once
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <cstring>
using hipError_t = int;
inline constexpr hipError_t hipSuccess = 0;
inline constexpr hipError_t hipErrorOutOfMemory = 2;
using hipStream_t = void*;
enum hipStreamCaptureStatus { hipStreamCaptureStatusNone, hipStreamCaptureStatusActive };
namespace prefill_mock {
inline thread_local int device = 0;
inline thread_local bool capturing = false;
inline thread_local bool fail_alloc = false;
inline std::atomic<unsigned> allocations{0}, frees{0};
}
inline hipError_t hipStreamIsCapturing(hipStream_t, hipStreamCaptureStatus* capture) {
    *capture = prefill_mock::capturing ? hipStreamCaptureStatusActive : hipStreamCaptureStatusNone;
    return hipSuccess;
}
inline hipError_t hipDeviceSynchronize() { return hipSuccess; }
inline hipError_t hipGetDevice(int* device) { *device = prefill_mock::device; return hipSuccess; }
inline const char* hipGetErrorString(hipError_t) { return "mock allocation error"; }
inline hipError_t hipMalloc(void** ptr, std::size_t bytes) {
    if (prefill_mock::fail_alloc) return hipErrorOutOfMemory;
    *ptr = std::malloc(bytes);
    if (!*ptr) return hipErrorOutOfMemory;
    ++prefill_mock::allocations;
    return hipSuccess;
}
inline hipError_t hipFree(void* ptr) { ++prefill_mock::frees; std::free(ptr); return hipSuccess; }
inline hipError_t hipMemset(void* ptr, int value, std::size_t bytes) {
    std::memset(ptr, value, bytes); return hipSuccess;
}
