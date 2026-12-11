#pragma once
// Confidence of a drafter's greedy pick: its softmax probability over the row the pick was taken from, the per-row
// input of the shared confidence row prior (spec::ParallelBlockDrafter::bind_row_prior / price_verify). The prior is
// calibrated per confidence bin from verified rows, so this only needs to rank rows; it never changes a pick or an
// emitted id. Element-wise functors (host and device): the engines launch them through their pointwise launcher
// (count = chunks, then count = 1) on the stream that wrote the scores, after the pick.
//
//   PickConfidencePartials: element c reduces scores[c*chunk, min((c+1)*chunk, n)) to (max, sum exp(x - max)) over its
//                           finite values (an empty or non-finite chunk writes (-inf, 0)).
//   PickConfidence:         element 0 combines the chunks and writes exp(scores[pick] - M) / S, 0 for an invalid pick,
//                           a non-finite pick score or an empty row.
// Ranked softmax over a short candidate row (a selector's K options) uses candidate_confidence().
#include "strix/weight/formats/scalar_float.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_PICK_HD __host__ __device__
#else
#define STRIX_PICK_HD
#endif

namespace strix::spec::pick_confidence {

inline constexpr unsigned kChunk = 1024U;

STRIX_PICK_HD constexpr unsigned chunks(unsigned n, unsigned chunk = kChunk) { return chunk ? (n + chunk - 1U) / chunk : 0U; }

STRIX_PICK_HD inline bool finite(float x) { return x == x && x - x == 0.0F; }
// -inf from its bits: MSVC's INFINITY overflows a double constant, which nvcc rejects (#221-D) under -Werror.
STRIX_PICK_HD inline float neg_inf() {
    return ::strix::weight::scalar_float::u2f(0xFF800000U);
}

struct PickConfidencePartials {
    const float* scores;  // [n]
    unsigned n, chunk;
    float* partials;      // [chunks(n, chunk)][2] = (max, centred sum)
    STRIX_PICK_HD void operator()(std::size_t c) const {
        const std::size_t first = c * chunk, end = first + chunk < n ? first + chunk : n;
        float m = neg_inf();
        for (std::size_t i = first; i < end; ++i)
            if (finite(scores[i]) && scores[i] > m) m = scores[i];
        float s = 0.0F;
        if (m != neg_inf())
            for (std::size_t i = first; i < end; ++i)
                if (finite(scores[i])) s += ::expf(scores[i] - m);
        partials[2U * c] = m;
        partials[2U * c + 1U] = s;
    }
};

struct PickConfidence {
    const float* scores;          // [n]
    const std::uint32_t* pick;    // the drafter's pick in this row
    const float* partials;        // PickConfidencePartials over the same row
    unsigned n, count;            // count = chunks(n, chunk)
    float* out;
    STRIX_PICK_HD void operator()(std::size_t) const {
        float m = neg_inf();
        for (unsigned c = 0; c < count; ++c)
            if (partials[2U * c] > m) m = partials[2U * c];
        float s = 0.0F;
        if (m != neg_inf())
            for (unsigned c = 0; c < count; ++c)
                if (partials[2U * c] != neg_inf()) s += partials[2U * c + 1U] * ::expf(partials[2U * c] - m);
        const std::uint32_t id = *pick;
        float p = 0.0F;
        if (id < n && s > 0.0F && finite(scores[id])) p = ::expf(scores[id] - m) / s;
        *out = finite(p) ? (p > 1.0F ? 1.0F : p) : 0.0F;
    }
};

// Softmax probability of option `chosen` among `count` candidate scores (non-finite options weigh 0).
STRIX_PICK_HD inline float candidate_confidence(const float* row, unsigned count, unsigned chosen) {
    if (chosen >= count || !finite(row[chosen])) return 0.0F;
    float m = row[chosen];
    for (unsigned c = 0; c < count; ++c)
        if (finite(row[c]) && row[c] > m) m = row[c];
    float s = 0.0F;
    for (unsigned c = 0; c < count; ++c)
        if (finite(row[c])) s += ::expf(row[c] - m);
    const float p = ::expf(row[chosen] - m) / s;
    return p > 1.0F ? 1.0F : p;
}

}  // namespace strix::spec::pick_confidence
