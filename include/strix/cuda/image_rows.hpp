#pragma once
// CUDA image prompt hooks, shared by every family on the CUDA path (the HIP forms: ScopedHipEmbedRows in
// strix/hip_embedding_launcher.hpp and HipRotaryRows in strix/hip_rotary_rows.hpp):
//   ImageRowSplice      the embedding stage's override: positions inside a span take provided BF16 rows in place of
//                       the looked-up token rows (each must carry the family's image token);
//   gather_rotary_rows  a per-row rotary table composed from the native one: out[p][j] = native[positions[p][axis[j]]][j]
//                       for p < positions.size(), native rows elsewhere (rows whose axes agree are native bit for bit).
// A family binds them from its spec (image token, sections); text-only runs open nothing and are unchanged.
// Host-includable: the stream is the runtime's CUstream_st* (cudaStream_t), forward-declared here.
struct CUstream_st;

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace strix::cuda_core {

class ImageRowSplice {
public:
    struct Span {
        std::uint64_t first = 0;  // position of the span's first row
        std::uint32_t count = 0;
        std::uint64_t row = 0;    // first row in the provided rows
    };
    ImageRowSplice() = default;
    ~ImageRowSplice();
    ImageRowSplice(const ImageRowSplice&) = delete;
    ImageRowSplice& operator=(const ImageRowSplice&) = delete;
    // rows: host BF16 [total][width] (copied to the device). Spans ascend, do not overlap, end before max_positions.
    void set(const std::uint16_t* rows, std::uint64_t total_rows, std::uint32_t width, std::vector<Span> spans,
             std::uint32_t token, std::uint64_t max_positions, CUstream_st* stream);
    void clear(CUstream_st* stream);
    [[nodiscard]] bool active() const noexcept { return !spans_.empty(); }
    // One past the last spliced position (0: inactive).
    [[nodiscard]] std::uint64_t until() const noexcept { return spans_.empty() ? 0 : spans_.back().first + spans_.back().count; }
    // A run segment: positions [p0, p0 + rows), host token ids of those rows, the device BF16 embedding rows
    // (row-major, `width` per row). Copies the provided rows over the looked-up ones; throws when a replaced position
    // does not carry the image token.
    void apply(std::uint64_t p0, std::uint32_t rows, const std::uint32_t* tokens, std::uint16_t* embeddings,
               CUstream_st* stream) const;

private:
    std::uint16_t* device_ = nullptr;
    std::vector<Span> spans_;
    std::uint32_t width_ = 0, token_ = 0;
};

// Returns a device table of `extent` rows of 32 pairs (pair_bytes each, the native element), allocated with cudaMalloc
// (the caller frees it). Throws std::invalid_argument on positions outside [0, extent).
[[nodiscard]] void* gather_rotary_rows(const void* native, std::size_t pair_bytes, std::uint64_t extent,
                                       std::span<const std::array<std::int64_t, 3>> positions,
                                       const std::array<std::uint8_t, 32>& axis, CUstream_st* stream);

}  // namespace strix::cuda_core
