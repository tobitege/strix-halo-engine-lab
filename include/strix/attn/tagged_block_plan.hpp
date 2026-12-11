#pragma once

// Block rows over a position-tagged context ring: the plan arithmetic of the declared block-drafter attention.
// Home: shared (strix::attn), host + device, backend-neutral. The HIP bodies are attn_core/tagged_block_attention.hpp.
//
// A block of kBlock rows sits at positions anchor + r (r < kBlock). Row r attends non-causally to every block row and,
// from a ring of kWindow context positions, to the positions j with anchor + r - kWindow < j < anchor (query-relative
// left edge, strict). Partial sums follow absolute kChunk-position boundaries starting at base(anchor) (the chunk that
// holds row 0's first visible position), so where the context ends and the block starts never changes the order of
// additions. Every row's visible range ends at the last block row.

#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_TAGGED_BLOCK_HD __host__ __device__
#else
#define STRIX_TAGGED_BLOCK_HD
#endif

namespace strix::attn::tagged_block {

template <unsigned Window, unsigned Block, unsigned Chunk>
struct Plan {
    static_assert(Window > 0U && Block > 0U && Chunk > 0U, "tagged block plan: empty window, block or chunk");
    static constexpr unsigned kWindow = Window, kBlock = Block, kChunk = Chunk;

    // First visible position (ring or block) of block row `row`.
    STRIX_TAGGED_BLOCK_HD static constexpr std::uint64_t first(std::uint64_t anchor, unsigned row) {
        return anchor + row >= Window ? anchor + row - Window + 1 : 0;
    }
    // Whether block row `row` sees position `key` (a ring position below the anchor or a block row).
    STRIX_TAGGED_BLOCK_HD static constexpr bool visible(std::uint64_t anchor, unsigned row, std::uint64_t key) {
        return key >= first(anchor, row) && key < anchor + Block;
    }
    // First position of the first chunk (an absolute multiple of kChunk).
    STRIX_TAGGED_BLOCK_HD static constexpr std::uint64_t base(std::uint64_t anchor) {
        return (first(anchor, 0U) / Chunk) * Chunk;
    }
    // Chunks from base(anchor) through the last block row.
    STRIX_TAGGED_BLOCK_HD static constexpr unsigned chunks(std::uint64_t anchor) {
        return static_cast<unsigned>((anchor + Block - base(anchor) + Chunk - 1U) / Chunk);
    }
    // Bound of chunks() over every anchor (scratch sizing): Window - 1 context rows, Block rows, Chunk - 1 rows of
    // alignment before the first visible one.
    STRIX_TAGGED_BLOCK_HD static constexpr unsigned max_chunks() {
        return (Window - 1U + Block + Chunk - 1U + Chunk - 1U) / Chunk;
    }
};

}  // namespace strix::attn::tagged_block
