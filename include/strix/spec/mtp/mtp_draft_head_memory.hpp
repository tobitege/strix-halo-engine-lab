#pragma once
// Allocation of one MTP draft head (vocabulary subset or full head), for admission charges. Host-only arithmetic;
// the device body (src/core/mtp/hip_mtp_draft_head.hip) takes its selector geometry from these constants.
#include <cstdint>

namespace strix::spec {

inline constexpr unsigned mtp_draft_selector_threads = 256;
inline constexpr std::uint32_t mtp_draft_selector_max_slots = 16;
// sizeof(mtp_draft_selector::Partial): one argmax partial per selector block.
inline constexpr std::uint64_t mtp_draft_selector_partial_bytes = 24;

struct MtpDraftHeadShape {
    bool full = false;             // reads the whole Q8_0 head in place: no compact copy, ids or seen map
    std::uint64_t capacity = 0;    // subset rows (base + context); a full head has vocabulary rows
    std::uint64_t vocabulary = 0;
    std::uint64_t row_bytes = 0;   // compact row bytes of a subset head
    bool runner_up = false;        // STRIX_MTP_DRAFT_TOP2: pinned [max_slots][capacity] runner-up logits
};

// Bytes the draft head constructor allocates: device logits/partials (+ compact rows and ids for a subset), pinned ids
// and runner-up logits, the host seen map, and a fixed allowance for the scalar words and mapped reply.
inline std::uint64_t mtp_draft_head_bytes(const MtpDraftHeadShape& s) noexcept {
    const std::uint64_t rows = s.full ? s.vocabulary : s.capacity;
    if (!rows) return 0;
    std::uint64_t bytes = 4U * rows                                                         // logits
        + ((rows - 1U) / mtp_draft_selector_threads + 1U) * mtp_draft_selector_partial_bytes  // argmax partials
        + 32768U;  // scalars, reply, schedule and the FP16 hidden copy (hidden <= 10240, 20 KiB)
    if (!s.full) bytes += rows * s.row_bytes + 8U * rows + s.vocabulary;  // compact rows, ids + pinned ids, seen map
    if (s.runner_up) bytes += static_cast<std::uint64_t>(mtp_draft_selector_max_slots) * 4U * rows;
    return bytes;
}

} // namespace strix::spec
