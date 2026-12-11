#pragma once

#include "strix/lowprec/kv_q.hpp"
#include "strix/session/kv_row_append.hpp"
#include "kv_q_pack_head.cuh"
#include "strix/session/resident_kv_pages.hpp"

#include <cuda_runtime.h>

namespace strix::cuda::core::lowprec::kv_q_pack {
namespace codec = ::strix::kv::row_codec;
namespace read = ::strix::lowprec::kv_q;
namespace lp = ::strix::lowprec;

using Lane = session::PreparedPagedKvAppend;

// Each active lane writes the page IDs of its own staged table, and the
// tables of simultaneous lanes own disjoint writable physical rows.
// Positions, selection and generation remain stable through both passes.
namespace detail {

struct Shape {
    session::ResidentKvSlabLayout slab{};
    unsigned lanes = 0, rows = 0;
};

template <kv::Form F, bool Write>
__global__ void pack_kernel(Shape shape, const Lane* lanes, const std::uint64_t* generations,
                            std::uint8_t* slab, unsigned* failure) {
    if constexpr (Write) {
        if (*failure != 0U) return;
    }
    const unsigned slot = blockIdx.z / 2U;
    const bool value = blockIdx.z % 2U != 0U;
    const auto& lane = lanes[slot];
    const unsigned row = blockIdx.y, head = blockIdx.x;
    if (lane.generation == 0U || lane.generation != generations[slot]) return;
    if (row >= lane.rows && lane.rows <= shape.rows) return;
    const auto& layout = shape.slab;
    const auto& s = lane.selection;
    if (lane.rows > shape.rows || !lane.keys || !lane.values || s.map || !s.pages || s.key_positions ||
        s.page_rows != layout.page_rows || s.physical_rows != layout.plane.rows ||
        lane.rows - 1U > UINT64_MAX - lane.first_position) {
        if constexpr (!Write) {
            if (threadIdx.x == 0U) atomicOr(failure, 1U);
        }
        return;
    }
    struct Position {
        lp::KvQRowSelection selection;
        std::uint64_t kv_position;
    };
    const auto physical = read::physical_row(Position{s, lane.first_position}, row);
    if (physical >= s.physical_rows) {
        if constexpr (!Write) {
            if (threadIdx.x == 0U) atomicOr(failure, 1U);
        }
        return;
    }
    const auto width = layout.plane.shape.head_dim;
    const auto* input = value ? lane.values : lane.keys;
    const auto start = (std::size_t{row} * layout.plane.shape.kv_heads + head) * width;
    struct Source {
        const void* data;
        std::size_t offset;
        bool fp32;
        __device__ std::uint16_t operator[](unsigned column) const {
            return fp32 ? codec::sf::bf16_encode(static_cast<const float*>(data)[offset + column])
                        : static_cast<const std::uint16_t*>(data)[offset + column];
        }
    };
    auto* output = slab + (value ? layout.value_offset : 0U);
    const auto index = std::size_t{head} * layout.plane.rows + physical;
    const auto bytes = layout.plane.row;
    pack_head<F, Write>(Source{input, start, lane.fp32_input}, width, output + index * bytes.codes,
                        output + layout.plane.scale_offset + index * bytes.scales,
                        reinterpret_cast<float*>(output + layout.plane.outer_offset + index * bytes.outer), failure);
}

static __global__ void copy_page_kernel(session::ResidentKvSlabLayout layout, std::uint8_t* slab,
                                        std::uint32_t source, std::uint32_t destination) {
    const auto& plane = layout.plane;
    auto* base = slab + (blockIdx.y == 0U ? 0U : layout.value_offset);
    const std::uint64_t sizes[] = {plane.row.codes, plane.row.scales, plane.row.outer};
    const std::uint64_t starts[] = {0U, plane.scale_offset, plane.outer_offset};
    for (unsigned section = 0; section < 3U; ++section) {
        const auto bytes = sizes[section];
        auto* head = base + starts[section] + std::uint64_t{blockIdx.x} * plane.rows * bytes;
        const auto stride = bytes * layout.page_rows;
        for (auto i = std::uint64_t{threadIdx.x}; i < stride; i += blockDim.x)
            head[destination * stride + i] = head[source * stride + i];
    }
}

} // namespace detail

class PackProgram {
public:
    [[nodiscard]] static bool prepare(session::ResidentKvSlabLayout slab, unsigned lanes, unsigned rows,
                                      PackProgram& result) {
        result = {};
        const auto canonical = session::resident_kv_slab_layout(slab.plane.form, slab.plane.shape,
                                                               slab.page_rows, slab.pages);
        if (!canonical || canonical->bytes != slab.bytes || lanes == 0U || lanes > 32767U || rows == 0U ||
            rows > 65535U || slab.plane.shape.head_dim > 256U ||
            (slab.plane.form != kv::Form::bf16 && slab.plane.form != kv::Form::int8_token &&
             slab.plane.form != kv::Form::e4m3_e8m0_g32 &&
             slab.plane.form != kv::Form::nvfp4_g16_row)) return false;
        result.shape_ = {*canonical, lanes, rows};
        return true;
    }

    // Owned failure word, cleared once per append. All K and V validate
    // before either plane writes. Observation/commit stays with the owner.
    [[nodiscard]] cudaError_t enqueue(const Lane* lanes, const std::uint64_t* generations, void* allocation,
                                      unsigned* failure, cudaStream_t stream) const {
        if (shape_.lanes == 0U || !lanes || !generations || !allocation || !failure ||
            reinterpret_cast<std::uintptr_t>(allocation) % alignof(float) != 0U)
            return cudaErrorInvalidValue;
        if (const auto err = cudaMemsetAsync(failure, 0, sizeof(*failure), stream); err != cudaSuccess) return err;
        switch (shape_.slab.plane.form) {
            case kv::Form::bf16: return launch<kv::Form::bf16>(lanes, generations, allocation, failure, stream);
            case kv::Form::int8_token: return launch<kv::Form::int8_token>(lanes, generations, allocation, failure, stream);
            case kv::Form::e4m3_e8m0_g32:
                return launch<kv::Form::e4m3_e8m0_g32>(lanes, generations, allocation, failure, stream);
            case kv::Form::nvfp4_g16_row:
                return launch<kv::Form::nvfp4_g16_row>(lanes, generations, allocation, failure, stream);
            default: return cudaErrorNotSupported;
        }
    }

    [[nodiscard]] cudaError_t copy_page(void* allocation, session::ResidentKvVisit::TailCopy copy,
                                        cudaStream_t stream) const {
        if (!allocation || copy.source >= shape_.slab.pages || copy.destination >= shape_.slab.pages ||
            copy.source == copy.destination) return cudaErrorInvalidValue;
        detail::copy_page_kernel<<<dim3(shape_.slab.plane.shape.kv_heads, 2U), 128U, 0U, stream>>>(
            shape_.slab, static_cast<std::uint8_t*>(allocation), copy.source, copy.destination);
        return cudaGetLastError();
    }

private:
    template <kv::Form F>
    [[nodiscard]] cudaError_t launch(const Lane* lanes, const std::uint64_t* generations, void* allocation,
                                     unsigned* failure, cudaStream_t stream) const {
        const dim3 grid(shape_.slab.plane.shape.kv_heads, shape_.rows, 2U * shape_.lanes);
        auto* base = static_cast<std::uint8_t*>(allocation);
        detail::pack_kernel<F, false><<<grid, 32U, 0U, stream>>>(shape_, lanes, generations, base, failure);
        if (const auto err = cudaGetLastError(); err != cudaSuccess) return err;
        detail::pack_kernel<F, true><<<grid, 32U, 0U, stream>>>(shape_, lanes, generations, base, failure);
        return cudaGetLastError();
    }
    detail::Shape shape_{};
};

} // namespace strix::cuda::core::lowprec::kv_q_pack
