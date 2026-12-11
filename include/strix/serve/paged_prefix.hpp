#pragma once

#include "strix/attn/kv_grouped_rows.hpp"
#include "strix/env_flags.hpp"
#include "strix/kv_storage.hpp"

#include <algorithm>
#include <cstdint>
#include <string>

namespace strix::serve {

inline bool paged_prefix_enabled() {
    return envcfg::flag("STRIX_SERVE_PAGED_PREFIX", true, EnvFlagMatch::exact);
}

// Both sizes use the existing paged attention path. The smaller BF16 blocks
// permit prefix sharing at ordinary prefill boundaries.
constexpr unsigned resident_page_rows(bool paged, kv::Form form, bool serving) noexcept {
    if (!paged) return 0U;
    return form == kv::Form::bf16 && serving ? attn::kv_grouped_rows::prefix_page_rows
                                            : attn::kv_grouped_rows::page_rows_for(form);
}

inline std::string resident_kv_layout(unsigned page_rows) {
    return page_rows == 0U ? "linear" : "paged" + std::to_string(page_rows);
}

// Keep the full slot promises and the resident scheduler's runtime reserve.
// Charge the optional cache only to space left after those promises. The
// configured device and KV limits remain authoritative.
constexpr std::uint64_t resident_prefix_budget(
    bool shareable_prefill, unsigned page_rows, std::uint64_t free, std::uint64_t total,
    std::uint64_t device_limit, std::uint64_t kv_limit, std::uint64_t slot_bytes,
    std::uint32_t slots, std::uint64_t cache_limit) noexcept {
    if (!shareable_prefill || page_rows != attn::kv_grouped_rows::prefix_page_rows ||
        free > total || slots == 0U || slot_bytes > UINT64_MAX / slots) return 0U;
    const auto committed = slot_bytes * slots;
    if (device_limit != 0U && device_limit < total) {
        const auto used = total - free;
        free = device_limit > used ? device_limit - used : 0U;
    }
    const auto available = free - free / 8U;
    if (committed >= available || (kv_limit != 0U && committed >= kv_limit)) return 0U;
    auto bytes = (available - committed) / 8U;
    if (kv_limit != 0U) bytes = std::min(bytes, kv_limit - committed);
    if (cache_limit != 0U) bytes = std::min(bytes, cache_limit);
    return bytes;
}

}  // namespace strix::serve
