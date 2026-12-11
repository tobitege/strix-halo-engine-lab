#pragma once

#include "strix/core/dense_prefill.hpp"

#include <cuda_runtime_api.h>
#include <span>

namespace strix::cuda_core {

struct DenseE4m3Image {
    void* codes{};
    void* scales{};
    unsigned* failure{};  // One device word owned by this image.
    std::size_t row_stride_bytes{};
    std::size_t scale_row_stride_bytes{};
    // Optional caller-owned sticky word for a sequence of activation packs.
    // The pack clears only failure, the per-image word.
    unsigned* sticky_failure{};

    [[nodiscard]] lowprec::OperandView view() const noexcept {
        return {.data = codes, .scales = scales, .row_stride_bytes = row_stride_bytes,
                .scale_row_stride_bytes = scale_row_stride_bytes};
    }
};

// Form a native tall-tile image from BF16 (including its exact FP32 widening)
// or original FP32 rows. The caller owns the storage and stream lifetimes.
// A nonfinite source sets the image failure word. Wait for completion before
// publishing a resident weight image and invalidate it when its source changes.
cudaError_t dense_big_pack_e4m3_rows(const void* source, std::size_t source_stride_bytes,
                                    lowprec::Format source_format, std::size_t rows, std::size_t k,
                                    DenseE4m3Image image, cudaStream_t stream);

// Permute an existing canonical row-weight image without changing any scale
// or code. Publish the derived image after a successful completion.
cudaError_t dense_big_repack_e4m3_weights(lowprec::OperandView source, std::size_t rows, std::size_t k,
                                        DenseE4m3Image image, cudaStream_t stream);

struct DenseE4m3Projection {
    lowprec::GemmQArgs args;  // A and B are prepared tall-tile images.
    const unsigned* activation_failure{};
    const unsigned* weight_failure{};
};

// All members are checked before launch. The same prepared A can bind several
// projections from one producer, with independently prepared B and outputs.
// A failed image suppresses the stores of its projection.
cudaError_t dense_big_e4m3_rows(const lowprec::Resolution<lowprec::GemmQContract>& route,
                               std::span<const DenseE4m3Projection> projections, cudaStream_t stream);

}  // namespace strix::cuda_core
