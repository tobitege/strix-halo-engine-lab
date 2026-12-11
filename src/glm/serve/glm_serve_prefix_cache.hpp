#pragma once
// Host-only lane snapshots: a thin adapter over strix::serve::ConversationKeep (index, retention, byte ledger, leases,
// pressure plans). This file only owns the payload bytes and the GLM-specific key (MTP variant). Rank 0 picks the
// victims, rank 1 replays them; both ranks make the same ledger decisions.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <cmath>
#include <stdexcept>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "glm/engine/glm_mem.hpp"
#include "strix/glm/pair_state.hpp"
#include "strix/serve/conversation_snapshot_cache.hpp"

namespace strix::glm::serve {

inline std::uint64_t prefix_budget_bytes(const std::string& v) {
    std::size_t end = 0;
    const double g = std::stod(v, &end);
    if (end != v.size() || !std::isfinite(g) || g < 0 || g >= 17179869184.0)
        throw std::invalid_argument("--prefix-cache-gib: finite GiB >= 0, less than 17179869184");
    const auto bytes = static_cast<std::uint64_t>(g * 1073741824.0);
    if (g > 0 && bytes == 0) throw std::invalid_argument("--prefix-cache-gib: budget below one byte");
    return bytes;
}
// RAM a rank keeps free beside its kept snapshots: the GLM memory model's RAM margin (engine/glm_mem.hpp
// Margins::ram, the RAM the load admission leaves to the OS, sshd, the peer link and other tenants;
// STRIX_GLM_MEM_MARGIN_GIB). The serve passes the value it resolved from the environment; this is its default.
inline constexpr std::uint64_t kPrefixMemoryMargin = strix::glm::engine::mem::Margins{}.ram;
// Store rule (per rank, before the paired vote): this rank's MemAvailable covers the snapshot bound and still leaves
// the margin. No reading refuses.
inline bool prefix_store_fits(std::optional<std::uint64_t> available, std::uint64_t snapshot_bound, std::uint64_t margin) {
    return available && *available >= snapshot_bound && *available - snapshot_bound >= margin;
}
// Pressure rule (lead): the bytes kept entries must release for MemAvailable to be back at the margin (0: none or no
// reading). A store admitted by prefix_store_fits never puts its rank under pressure by itself.
inline std::uint64_t prefix_pressure_shortfall(std::optional<std::uint64_t> available, std::uint64_t margin) {
    return available && *available < margin ? margin - *available : 0;
}
// MemAvailable in bytes; nullopt when the line is missing or malformed.
inline std::optional<std::uint64_t> prefix_memory_bytes(std::istream& f) {
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("MemAvailable:", 0) != 0) continue;
        std::istringstream in(line.substr(13));
        std::string value, unit, extra;
        in >> value >> unit;
        if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos || unit != "kB" || (in >> extra)) return std::nullopt;
        try { return std::stoull(value) * 1024ULL; }
        catch (...) { return std::nullopt; }
    }
    return std::nullopt;
}
inline std::optional<std::uint64_t> prefix_memory_bytes() {
    std::ifstream f("/proc/meminfo");
    return prefix_memory_bytes(f);
}

inline std::uint64_t prefix_snapshot_bound(std::uint64_t p) {
    // The full unsharded snapshot includes every rank's KDA slice and one copy of DSA.
    // Keep the linear upper bound for the pooled rows and include the seven-word shard header.
    constexpr auto size = [] {
        struct Geometry { std::uint64_t fixed, per_row; };
        Geometry bytes{7 * sizeof(std::uint64_t), 0};
        namespace state = ::strix::pair::state;
        for (const auto& piece : state::decl::glm.pieces) {
            const auto copies = piece.owner == state::Owner::per_rank ? state::decl::glm.world : 1U;
            const auto total = piece.bytes * piece.layers * copies;
            if (piece.extent == state::Extent::fixed) bytes.fixed += total;
            else bytes.per_row += total / piece.row_div + (total % piece.row_div != 0);
        }
        return bytes;
    }();
    if (p > (UINT64_MAX - size.fixed) / size.per_row) return UINT64_MAX;
    return size.fixed + p * size.per_row;
}

class PrefixCache : public strix::serve::ConversationSnapshotCache {
public:
    using ConversationSnapshotCache::ConversationSnapshotCache;
    using Kind = strix::serve::KeepKind;
    // What a store prepares: key ids (exactly the rows the snapshot restores, MTP or not), the frontier, bytes.
    struct Entry {
        std::uint64_t id = 0, identity = 0, frontier = 0;
        bool mtp = false;
        Kind kind = Kind::prompt_end;
        std::vector<std::uint32_t> ids;
        std::vector<std::uint8_t> state;
    };

    static strix::serve::KeepIdentity key_of(bool mtp, std::uint64_t identity) { return {identity, mtp ? 1ULL : 0ULL}; }
    const strix::serve::KeepEntry* find(std::span<const std::uint32_t> prompt, bool mtp, std::uint64_t identity) const {
        return ConversationSnapshotCache::find(key_of(mtp, identity), prompt);
    }
    const strix::serve::KeepEntry* lookup(std::span<const std::uint32_t> prompt, bool mtp, std::uint64_t identity) {
        return ConversationSnapshotCache::lookup(key_of(mtp, identity), prompt);
    }
    bool erase(std::uint64_t id, bool pressure = false) {
        return ConversationSnapshotCache::erase(id, pressure ? strix::serve::KeepEvict::pressure : strix::serve::KeepEvict::lru);
    }
    bool prepare(Entry e) {
        return ConversationSnapshotCache::prepare({e.id, key_of(e.mtp, e.identity), e.kind, std::move(e.ids), e.frontier},
                                                  std::move(e.state));
    }
};

}  // namespace strix::glm::serve
