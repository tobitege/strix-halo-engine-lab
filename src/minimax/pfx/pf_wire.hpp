#pragma once
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "pf_crc.hpp"
#include "xport/row_slabs.hpp"

namespace strix::minimax::pfx {
inline constexpr std::uint64_t kHeaderMagic = 0x3148584650584d4dULL;   // "MMXPFXH1"
inline constexpr std::uint64_t kTrailerMagic = 0x3154584650584d4dULL;  // "MMXPFXT1"

// Width of one exchanged row (MiniMax hidden size, FP32): the unit of a consumer slab.
inline constexpr std::size_t kRowBytes = 6144 * sizeof(float);

// Identity of one exchange; the header and the trailer both carry it and both ranks must agree on every field
// except the low 16 bits of `rank`. rank[31:16] carries the slab ROWS (0 = whole message, the original bytes),
// rank[15:0] is exactly 0 or 1; slab bytes = rows * kRowBytes.
struct Header {
    std::uint64_t magic = kHeaderMagic;
    std::uint64_t epoch = 0;
    std::uint64_t plan = 0;
    std::uint64_t sequence = 0;
    std::uint64_t request = 0;   // the engine's call counter (prefill chunk group)
    std::uint64_t bytes = 0;
    std::uint32_t kind = 0;      // 1 = attention sum, 2 = FFN sum
    std::uint32_t layer = 0;
    std::uint32_t chunk = 0;     // wire chunk size | bit 31 = CRC trailer on (both ranks must agree)
    std::uint32_t rank = 0;
};
static_assert(sizeof(Header) == 64);

// Optional diagnostic storage, preallocated by the timeline, never sent on the wire. The caller keeps it alive through
// drain() AND stream synchronization. The receive side writes last_byte / flag; stream markers write post.
struct SlabTiming {
    using Clock = std::chrono::steady_clock;
    std::uint64_t sequence = 0;
    std::size_t bytes = 0;
    unsigned count = 0;
    Clock::time_point last_byte{};
    std::array<Clock::time_point, xport::kMaxRowSlabs> flag{}, post{};
};

struct Tag {
    std::uint32_t kind = 0;
    std::uint32_t layer = 0;
    std::uint64_t request = 0;
    std::size_t slab_bytes = 0;    // consumer slabs (xport::row_slab_bytes); 0 = whole message (STRIX_MM_PFX_SLABS off)
    SlabTiming* timing = nullptr;  // STRIX_MM_PF_TIMELINE only; nullptr does no clock reads or recording
};

// Both ranks agree on every field except the low rank bit; the slab rows are part of the agreement.
inline bool same_identity(const Header& a, const Header& b) {
    return a.epoch == b.epoch && a.plan == b.plan && a.sequence == b.sequence && a.request == b.request && a.bytes == b.bytes &&
           a.kind == b.kind && a.layer == b.layer && a.chunk == b.chunk && (a.rank >> 16U) == (b.rank >> 16U) &&
           (a.rank & 0xffffU) <= 1U && (b.rank & 0xffffU) <= 1U && ((a.rank ^ b.rank) & 0xffffU) == 1U;
}

// MiniMax prefill exactness is row-dependent: preserve complete FP32 rows,
// the caller's row batch, and rank-0-then-rank-1 reduction at the consumer.
struct PrefillTraits {
    using Header = pfx::Header;
    using Tag = pfx::Tag;
    using SlabTiming = pfx::SlabTiming;
    static constexpr std::uint64_t kPlan = 0x5846504dULL;  // "MPFX"
    static constexpr std::uint64_t kTrailerMagic = pfx::kTrailerMagic;
    static constexpr std::size_t kRowBytes = pfx::kRowBytes;
    static constexpr const char* kLabel = "mmpfx";
    static constexpr const char* kOwner = "minimax-prefill";
    static constexpr auto same_identity = pfx::same_identity;
    static constexpr auto crc32c = pfx::crc32c;

    static constexpr std::size_t payload_bytes(std::size_t rows, std::size_t width) {
        return rows * width * sizeof(float);
    }
    template<class OptionsType>
    static Header header(const OptionsType& options, std::uint64_t sequence,
                         std::size_t bytes, const Tag& tag) {
        Header result;
        result.epoch = options.epoch;
        result.plan = options.plan;
        result.sequence = sequence;
        result.request = tag.request;
        result.bytes = bytes;
        result.kind = tag.kind;
        result.layer = tag.layer;
        result.chunk = static_cast<std::uint32_t>(options.chunk) | (options.crc ? 0x80000000U : 0U);
        result.rank = options.rank | static_cast<std::uint32_t>(tag.slab_bytes / kRowBytes) << 16U;
        return result;
    }
    static void trailer(std::byte* destination, Header identity,
                        const std::uint32_t* crcs, std::size_t count) {
        identity.magic = kTrailerMagic;
        std::memcpy(destination, &identity, sizeof(identity));
        std::memcpy(destination + sizeof(Header), crcs, count * 4);
    }
};
} // namespace strix::minimax::pfx
