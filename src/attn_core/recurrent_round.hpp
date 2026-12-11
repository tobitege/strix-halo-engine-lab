#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_RECURRENT_ROUND_HD __host__ __device__ __forceinline__
#else
#define STRIX_RECURRENT_ROUND_HD inline
#endif

namespace strix::attn_core {

// Adapt the existing row recurrence for a retained image or a state-only replay.
// Gate arithmetic and the matrix layout still come from the existing recurrence binder.
template <class Gate>
struct CheckpointRows : Gate {
    float* checkpoints;
    std::size_t checkpoint_stride;
};

template <class Gate>
struct StateOnlyRows : Gate {
    static constexpr bool emit_output = false;
};

// Old and destination images are channel-major [channel][tap], oldest first.
// The tape holds the exact coded samples that entered the convolution, [row][channel].
// One channel has no dependencies on any other channel or on the recurrent matrix.
template <class Sample>
STRIX_RECURRENT_ROUND_HD void commit_conv_channel(const Sample* base, const Sample* samples, Sample* out,
                                                 std::uint32_t channels, std::uint32_t taps,
                                                 std::uint32_t channel, std::uint32_t keep) {
    const auto offset = std::size_t{channel} * taps;
    const auto carried = keep < taps ? keep : taps;
    const auto old = taps - carried;
    for (std::uint32_t tap = 0; tap < old; ++tap)
        out[offset + tap] = base[offset + tap + carried];
    for (std::uint32_t tap = 0; tap < carried; ++tap)
        out[offset + old + tap] = samples[std::size_t{keep - carried + tap} * channels + channel];
}

}  // namespace strix::attn_core

#undef STRIX_RECURRENT_ROUND_HD
