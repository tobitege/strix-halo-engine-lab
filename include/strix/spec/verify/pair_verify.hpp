#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_PAIR_VERIFY_HD __host__ __device__
#else
#define STRIX_PAIR_VERIFY_HD
#endif

namespace strix::spec {

struct PairVerifyRow {
    float value = 0;
    std::uint32_t id = 0;
    std::uint32_t flag = 0;
};

// Rank order matters when both candidates have the same ID and logit bits
// differ only by a sign of zero. Candidate validity travels in the row flags.
[[nodiscard]] STRIX_PAIR_VERIFY_HD constexpr PairVerifyRow merge_pair_verify_row(
        PairVerifyRow local, PairVerifyRow peer, unsigned rank) {
    const auto& a = rank == 0U ? local : peer;
    const auto& b = rank == 0U ? peer : local;
    auto best = (b.value > a.value || (b.value == a.value && b.id < a.id)) ? b : a;
    best.flag = a.flag | b.flag;
    return best;
}

template <class Control>
[[nodiscard]] STRIX_PAIR_VERIFY_HD constexpr bool pair_verify_control_matches(const Control& a, const Control& b) {
    return a.cycle == b.cycle && a.step == b.step && a.kind == b.kind;
}

// Rescale both partial sums to the global maximum in rank order.
// Callers requiring bitwise parity compile the host merge without contraction.
template <class Control>
inline void merge_pair_verify_normalizer(Control& rank0, float rank1_max, float rank1_sum) {
    const float max = std::max(rank0.mtp_max, rank1_max);
    rank0.mtp_sum = rank0.mtp_sum * std::exp(rank0.mtp_max - max) + rank1_sum * std::exp(rank1_max - max);
    rank0.mtp_max = max;
}

// One control followed immediately by the target rows, as on the host path.
template <class Control>
[[nodiscard]] constexpr std::size_t pair_verify_bytes(unsigned rows) {
    static_assert(sizeof(Control) % alignof(PairVerifyRow) == 0U);
    return sizeof(Control) + std::size_t{rows} * sizeof(PairVerifyRow);
}

struct PairVerifyPick {
    std::uint32_t id;
    std::uint32_t flag;
};

template <class Control, unsigned MaxRows>
struct PairVerifyReply {
    Control control;
    unsigned mismatch;
    // The rank-1 normalizer is needed only for legacy callers that supply
    // draft scores to the target. Preserve their host exp arithmetic.
    float rank1_max, rank1_sum;
    PairVerifyPick picks[MaxRows];
};

}  // namespace strix::spec

#undef STRIX_PAIR_VERIFY_HD
