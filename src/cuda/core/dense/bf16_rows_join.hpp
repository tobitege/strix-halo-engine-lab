#pragma once

// The grouped BF16 MMA3 rows launch of a decode window (the q / k / v join: every projection group of an attention
// prologue as jobs of one rows tile grid, dense_mma.cu mma_kernel over MmaGroupArgs) with the launch that produces its
// input rows bound into it (visit cut, exec/row_epilogue_plan.hpp). Two forms, both storing the bytes of the split
// chain:
//
//   norm_join       the layer-input RMSNorm (norms.cu norm_kernel<rms_bf16>) as the row prologue of the tile. Every CTA
//                   reduces each row of its job's raw input with the norm kernel's own tree (thread t adds the squares
//                   of x[t + 256 i] in ascending i, block_sum256, the correctly rounded inverse) and the tile computes
//                   the eight activation values it would have loaded as round_bf16(x * inverse * gain), the norm's
//                   store expression, from the raw row. No CTA reads another CTA's stores (multi-CTA safe); the first
//                   tile of the first job of each norm also stores the normalized rows, for the readers that follow
//                   the launch.
//   read_norm_join  persistent form: the pass-0 site's bank readout + norm (cuda/core/mix_cuda_read_norm.cuh, CTA r
//                   owns row r) as phase 0 of the join's grid, an epoch-tagged grid barrier
//                   (cuda/core/visit_barrier.cuh), then the tile as phase 1. Each phase is the text of its own launch.
//
// Host-compilable (shapes and admission only); the kernels and launches are in dense_mma.cu.
#include "../visit_barrier.cuh"
#include "core/dense_mma_group_plan.hpp"
#include "core/residual_mix.hpp"
#include "strix/core/rows.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace strix::cuda_core {

// Both forms keep the one-tile CTA (eight rows of sixteen outputs), the tile of the separate short projections.
inline constexpr unsigned kBf16JoinMaxRows = 8U;
// The norm prologue holds a row's values of one thread in registers: 256 x 16.
inline constexpr unsigned kBf16JoinNormMaxWidth = 4096U;
inline constexpr unsigned kBf16JoinMaxNorms = 3U;  // query, key, value

// One layer-input norm bound into the join: the jobs whose input is `normalized` read `raw` through the prologue.
struct Bf16JoinNorm {
    const float* raw{};           // [rows][in] rows the norm reads
    float* normalized{};          // [rows][in] rows the separate norm launch stores (still stored, by one CTA)
    const std::uint16_t* gain{};  // [in] BF16 gain, or null (unit gain)
};

struct Bf16JoinSite {
    // norm_join: count != 0.
    Bf16JoinNorm norms[kBf16JoinMaxNorms]{};
    unsigned count = 0U;
    float epsilon = 0.0F;
    // read_norm_join: read_norm != nullptr, with one barrier's words (visit_barrier::ClearingWords: two 64-bit device
    // words, 8-byte aligned, zero before the first launch).
    const core::residual_mix::TransitionArgs* read_norm{};
    unsigned long long* barrier{};
};

namespace detail {

[[nodiscard]] inline bool join_apart(const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes) noexcept {
    if (!a || !b || a_bytes == 0U || b_bytes == 0U) return true;
    const auto x = reinterpret_cast<std::uintptr_t>(a), y = reinterpret_cast<std::uintptr_t>(b);
    return x + a_bytes <= y || y + b_bytes <= x;
}

[[nodiscard]] inline bool join_aligned(const void* p, std::uintptr_t bytes) noexcept {
    return p != nullptr && reinterpret_cast<std::uintptr_t>(p) % bytes == 0U;
}

// The norm of `norms` that produces `input`, or count.
[[nodiscard]] inline unsigned join_norm_of(const Bf16JoinSite& site, const float* input) noexcept {
    for (unsigned n = 0; n < site.count && n < kBf16JoinMaxNorms; ++n)
        if (site.norms[n].normalized == input) return n;
    return site.count;
}

// Jobs of a table the one-tile BF16 rows kernel runs: whole K32 blocks, whole sixteen-output tiles, aligned operands.
[[nodiscard]] inline bool join_table_admits(const MmaGroupTable& table, unsigned rows) noexcept {
    if (rows == 0U || rows > kBf16JoinMaxRows || table.tiles.count == 0U || table.tiles.count > core::rows::kMaxJobs ||
        table.tiles.first[0] != 0U)
        return false;
    for (unsigned j = 0; j < table.tiles.count; ++j) {
        const auto& job = table.jobs[j];
        if (table.tiles.first[j + 1U] <= table.tiles.first[j] || job.in == 0U || job.in % core::rows::kBlockIn != 0U ||
            job.out == 0U || job.out % core::rows::kTileOut != 0U ||
            table.tiles.first[j + 1U] - table.tiles.first[j] != job.out / core::rows::kTileOut ||
            !join_aligned(job.w, 16U) || !join_aligned(job.x, 16U) || !join_aligned(job.y, alignof(float)) ||
            (job.residual && !join_aligned(job.residual, alignof(float))))
            return false;
    }
    return true;
}

}  // namespace detail

// Admission of the norm_join form for one grouped launch of `rows` rows. Every job reads a bound norm's rows (a job
// with any other input keeps the split chain); the norm's width is the job's K; nothing the launch stores (the jobs'
// outputs, the normalized rows) shares a byte with anything a CTA reads (raw rows, gains, weights, residuals), and
// the stores are apart from each other. The normalized rows are stored but never read inside the launch.
[[nodiscard]] inline bool bf16_norm_join_admits(const MmaGroupTable& table, unsigned rows, const Bf16JoinSite& site) noexcept {
    if (site.read_norm != nullptr || site.count == 0U || site.count > kBf16JoinMaxNorms || !(site.epsilon > 0.0F) ||
        site.epsilon == std::numeric_limits<float>::infinity() || !detail::join_table_admits(table, rows))
        return false;
    const unsigned in = table.jobs[0].in;
    if (in > kBf16JoinNormMaxWidth) return false;
    const std::size_t row_bytes = std::size_t{rows} * in * sizeof(float);
    for (unsigned n = 0; n < site.count; ++n) {
        const auto& norm = site.norms[n];
        // 16-byte loads of eight raw values and eight gains at a column that is a multiple of eight.
        if (!detail::join_aligned(norm.raw, 16U) || !detail::join_aligned(norm.normalized, alignof(float)) ||
            (norm.gain && !detail::join_aligned(norm.gain, 16U)))
            return false;
        for (unsigned m = 0; m < site.count; ++m) {
            if (!detail::join_apart(norm.normalized, row_bytes, site.norms[m].raw, row_bytes) ||
                !detail::join_apart(norm.normalized, row_bytes, site.norms[m].gain, std::size_t{in} * 2U) ||
                (m != n && !detail::join_apart(norm.normalized, row_bytes, site.norms[m].normalized, row_bytes)))
                return false;
        }
    }
    // Every bound norm feeds a tile job: its normalized rows are stored by that job's first tile (a norm no tile
    // reads would leave them unwritten for the readers after the launch).
    for (unsigned n = 0; n < site.count; ++n) {
        bool read = false;
        for (unsigned j = 0; j < table.tiles.count; ++j) read = read || table.jobs[j].x == site.norms[n].normalized;
        if (!read) return false;
    }
    for (unsigned j = 0; j < table.tiles.count; ++j) {
        const auto& job = table.jobs[j];
        if (job.in != in || detail::join_norm_of(site, job.x) == site.count) return false;
        const std::size_t out_bytes = std::size_t{rows} * job.out * sizeof(float);
        const std::size_t weight_bytes = std::size_t{job.out} * in * sizeof(std::uint16_t);
        for (unsigned n = 0; n < site.count; ++n) {
            const auto& norm = site.norms[n];
            if (!detail::join_apart(job.y, out_bytes, norm.raw, row_bytes) ||
                !detail::join_apart(job.y, out_bytes, norm.normalized, row_bytes) ||
                !detail::join_apart(job.y, out_bytes, norm.gain, std::size_t{in} * 2U) ||
                !detail::join_apart(norm.normalized, row_bytes, job.w, weight_bytes) ||
                !detail::join_apart(norm.normalized, row_bytes, job.residual, out_bytes))
                return false;
        }
        for (unsigned k = 0; k < table.tiles.count; ++k) {
            const auto& other = table.jobs[k];
            const std::size_t other_out = std::size_t{rows} * other.out * sizeof(float);
            if ((k != j && !detail::join_apart(job.y, out_bytes, other.y, other_out)) ||
                !detail::join_apart(job.y, out_bytes, other.w, std::size_t{other.out} * in * sizeof(std::uint16_t)) ||
                (other.residual != job.y && !detail::join_apart(job.y, out_bytes, other.residual, other_out)) ||
                (k != j && other.residual == job.y))
                return false;
        }
    }
    return true;
}

// Admission of the read_norm_join form: the row-grid read + norm of the same rows (CTA r owns row r, so the grid
// holds at least `rows` CTAs), one barrier's words, and the tile's jobs. Residency of the grid and the ownership of
// the barrier kernels are decided at the launch (cudaErrorNotSupported).
[[nodiscard]] inline bool bf16_read_norm_join_admits(const MmaGroupTable& table, unsigned rows, const Bf16JoinSite& site) noexcept {
    return site.read_norm != nullptr && site.count == 0U && site.barrier != nullptr &&
           reinterpret_cast<std::uintptr_t>(site.barrier) % alignof(unsigned long long) == 0U &&
           detail::join_table_admits(table, rows) && core::residual_mix::read_norm_rows_admits(*site.read_norm) &&
           site.read_norm->mix.rows == rows && rows <= table.tiles.total();
}

// Launches of a pass-0 window's attention input stage: the layer-input norm (or the site's readout + norm) and the
// joined projections; either form leaves one.
[[nodiscard]] constexpr unsigned join_site_launches(bool site) noexcept { return site ? 1U : 2U; }

#if defined(__CUDACC__)
// The one grouped launch of `plan` with `site` bound. cudaErrorNotSupported: the plan or the device does not admit
// the form (more than one launch, a striped or split grid, not BF16, the admissions above, a grid the device cannot
// hold at once, barrier kernels owned by another stream); nothing was enqueued and the caller runs the split chain.
cudaError_t dense_mma3_rows_grouped_site(const core::rows::Plan& plan, const Bf16JoinSite& site, cudaStream_t stream);
#endif

}  // namespace strix::cuda_core
