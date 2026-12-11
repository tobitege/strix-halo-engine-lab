#include "strix/attn/norm_rope_append.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace append = strix::attn::norm_rope_append;

static_assert(append::fits(64U, 2U, 256U, 256U, 512U));
static_assert(append::fits(128U, 3U, 128U, 128U, 384U));
static_assert(append::fits(0U, 1U, 32U, 32U, 32U));
static_assert(!append::fits(63U, 2U, 256U, 256U, 512U));
static_assert(!append::fits(32U, 2U, 256U, 256U, 512U));
static_assert(!append::fits(192U, 2U, 256U, 256U, 512U));
static_assert(!append::fits(128U, 1U, 64U, 64U, 64U));
static_assert(!append::fits(64U, 3U, 96U, 96U, 288U));
static_assert(!append::fits(64U, 0U, 256U, 256U, 0U));
static_assert(!append::fits(64U, 2U, 256U, 512U, 512U));
static_assert(!append::fits(64U, 2U, 256U, 256U, 513U));

static_assert(append::journal_row<4U>(3U) == 3U);
static_assert(append::journal_row<8U>(7U) == 7U);
static_assert(append::journal_row<64U>(55U) == append::no_journal_row);
static_assert(append::journal_row<64U>(56U) == 0U);
static_assert(append::journal_row<64U>(63U) == 7U);
static_assert(append::journal_row<64U>(64U) == append::no_journal_row);
static_assert(append::kv_row_offset(1ULL << 32U, 512U) == 1ULL << 42U);

static bool check_cache_coverage(unsigned q_heads, unsigned key_heads, unsigned dim) {
    constexpr std::array<unsigned, 3> positions{5U, 1U, 3U};
    const auto heads = q_heads + key_heads;
    const auto width = key_heads * dim;
    std::vector<unsigned> writes(7U * 2U * width);
    const auto rows = static_cast<unsigned>(positions.size());
    for (unsigned block = 0; block < append::wave_blocks(rows, heads); ++block)
        for (unsigned slot = 0; slot < append::waves_per_block; ++slot) {
            const auto wave = block * append::waves_per_block + slot;
            if (wave >= rows * heads) continue;
            const auto head = wave % heads;
            if (head < q_heads) continue;
            const auto row = static_cast<std::size_t>(append::kv_row_offset(positions[wave / heads], width));
            const auto base = row + (head - q_heads) * dim;
            for (unsigned lane = 0; lane < append::lanes; ++lane)
                for (unsigned feature = lane; feature < dim; feature += append::lanes) {
                    ++writes.at(base + feature);
                    ++writes.at(base + width + feature);
                }
        }
    for (unsigned position = 0; position < 7U; ++position) {
        const unsigned expected = position == 1U || position == 3U || position == 5U ? 1U : 0U;
        for (unsigned feature = 0; feature < 2U * width; ++feature)
            if (writes.at(position * 2U * width + feature) != expected) return false;
    }
    return true;
}

int main() {
    if (!check_cache_coverage(28U, 2U, 256U) ||
        !check_cache_coverage(7U, 3U, 128U) ||
        !check_cache_coverage(0U, 1U, 64U)) {
        std::fputs("wrong norm/RoPE append coverage\n", stderr);
        return 1;
    }
    return 0;
}
