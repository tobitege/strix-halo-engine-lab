#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_KV_PAGE_HD __host__ __device__
#else
#define STRIX_KV_PAGE_HD
#endif

namespace strix::attn::kv_pages {

// A directory covers consecutive logical pages and contains physical page IDs.
// Return physical_rows for out-of-range positions or absent pages.
STRIX_KV_PAGE_HD constexpr std::size_t row(const auto& directory, std::uint64_t position) {
    if (!directory.pages || directory.page_rows == 0U) return directory.physical_rows;
    const auto page = position / directory.page_rows;
    if (page < directory.first_page || page - directory.first_page >= directory.page_count)
        return directory.physical_rows;
    const auto id = directory.pages[page - directory.first_page];
    if (id == UINT32_MAX) return directory.physical_rows;
    const auto physical = std::uint64_t{id} * directory.page_rows + position % directory.page_rows;
    return physical < directory.physical_rows ? static_cast<std::size_t>(physical) : directory.physical_rows;
}

// Element offset in the canonical head-major BF16 slab, or SIZE_MAX for an
// absent row. The binder validates the slab geometry once.
STRIX_KV_PAGE_HD constexpr std::size_t bf16_offset(const auto& directory, std::uint64_t position,
                                                 unsigned head, unsigned dim) {
    const auto physical = row(directory, position);
    return physical < directory.physical_rows ? (std::size_t(head) * directory.physical_rows + physical) * dim
                                               : SIZE_MAX;
}

}  // namespace strix::attn::kv_pages

#undef STRIX_KV_PAGE_HD
