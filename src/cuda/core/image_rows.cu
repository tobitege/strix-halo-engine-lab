// CUDA image prompt hooks (strix/cuda/image_rows.hpp).
#include "strix/cuda/image_rows.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace strix::cuda_core {
namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("image rows: ") + what + ": " + cudaGetErrorString(e));
}

struct AxisMap { std::uint8_t axis[32]; };

// One block per row, one thread per 32-bit word of a pair (pair_words words per pair, 32 pairs).
__global__ void gather_rows_kernel(const std::uint32_t* native, const std::int64_t* positions, std::uint64_t rows,
                                   std::uint32_t pair_words, AxisMap map, std::uint32_t* out) {
    const std::uint64_t p = blockIdx.x;
    for (std::uint32_t t = threadIdx.x; t < 32U * pair_words; t += blockDim.x) {
        const std::uint32_t j = t / pair_words;
        const std::uint64_t q = p < rows ? static_cast<std::uint64_t>(positions[p * 3ULL + map.axis[j]]) : p;
        out[p * 32ULL * pair_words + t] = native[q * 32ULL * pair_words + t];
    }
}

}  // namespace

ImageRowSplice::~ImageRowSplice() {
    if (device_) (void)cudaFree(device_);
}

void ImageRowSplice::clear(cudaStream_t stream) {
    if (device_) {
        ck(cudaStreamSynchronize(stream), "clear");
        ck(cudaFree(device_), "free");
        device_ = nullptr;
    }
    spans_.clear();
}

void ImageRowSplice::set(const std::uint16_t* rows, std::uint64_t total_rows, std::uint32_t width, std::vector<Span> spans,
                         std::uint32_t token, std::uint64_t max_positions, cudaStream_t stream) {
    clear(stream);
    if (spans.empty()) return;
    if (rows == nullptr || width == 0 || total_rows == 0) throw std::invalid_argument("image rows: empty rows");
    std::uint64_t next = 0;
    for (const auto& s : spans) {
        if (s.count == 0 || s.first < next || s.first + s.count > max_positions || s.row + s.count > total_rows)
            throw std::invalid_argument("image rows: span outside the context or the rows, or out of order");
        next = s.first + s.count;
    }
    const std::uint64_t bytes = total_rows * width * sizeof(std::uint16_t);
    ck(cudaMalloc(&device_, bytes), "allocation");
    ck(cudaMemcpy(device_, rows, bytes, cudaMemcpyHostToDevice), "upload");
    spans_ = std::move(spans);
    width_ = width;
    token_ = token;
}

void ImageRowSplice::apply(std::uint64_t p0, std::uint32_t rows, const std::uint32_t* tokens, std::uint16_t* embeddings,
                           cudaStream_t stream) const {
    const std::uint64_t p1 = p0 + rows;
    for (const auto& s : spans_) {
        const std::uint64_t a = std::max(p0, s.first), b = std::min(p1, s.first + s.count);
        if (a >= b) continue;
        for (std::uint64_t p = a; p < b; ++p)
            if (tokens[p - p0] != token_) throw std::invalid_argument("image rows: a replaced position does not carry the image token");
        ck(cudaMemcpyAsync(embeddings + (a - p0) * width_, device_ + (s.row + a - s.first) * width_,
                           (b - a) * width_ * sizeof(std::uint16_t), cudaMemcpyDeviceToDevice, stream), "splice");
    }
}

void* gather_rotary_rows(const void* native, std::size_t pair_bytes, std::uint64_t extent,
                         std::span<const std::array<std::int64_t, 3>> positions, const std::array<std::uint8_t, 32>& axis,
                         cudaStream_t stream) {
    if (pair_bytes == 0 || pair_bytes % 4U != 0) throw std::invalid_argument("rotary rows: pair element size");
    if (positions.size() > extent || extent > 0x7fffffffULL) throw std::invalid_argument("rotary rows exceed the rotary table");
    AxisMap map{};
    for (unsigned j = 0; j < 32U; ++j) {
        if (axis[j] > 2U) throw std::invalid_argument("rotary rows: axis");
        map.axis[j] = axis[j];
    }
    for (const auto& p : positions)
        for (const auto v : p)
            if (v < 0 || static_cast<std::uint64_t>(v) >= extent) throw std::invalid_argument("rotary rows: position outside the rotary table");
    std::int64_t* dev_positions = nullptr;
    void* out = nullptr;
    const auto words = static_cast<std::uint32_t>(pair_bytes / 4U);
    if (!positions.empty()) ck(cudaMalloc(&dev_positions, positions.size_bytes()), "positions");
    try {
        ck(cudaMalloc(&out, extent * 32ULL * pair_bytes), "table");
        if (dev_positions) ck(cudaMemcpyAsync(dev_positions, positions.data(), positions.size_bytes(), cudaMemcpyHostToDevice, stream), "upload");
        gather_rows_kernel<<<static_cast<unsigned>(extent), 64, 0, stream>>>(static_cast<const std::uint32_t*>(native), dev_positions,
                                                                             positions.size(), words, map, static_cast<std::uint32_t*>(out));
        ck(cudaGetLastError(), "gather");
        ck(cudaStreamSynchronize(stream), "gather");
    } catch (...) {
        if (out) (void)cudaFree(out);
        if (dev_positions) (void)cudaFree(dev_positions);
        throw;
    }
    if (dev_positions) (void)cudaFree(dev_positions);
    return out;
}

}  // namespace strix::cuda_core
