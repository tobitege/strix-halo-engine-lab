#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::spec {

// Entry n-1 caps depth at n live lanes. The last entry also covers wider
// cohorts. An empty table leaves the existing depth limit in charge.
[[nodiscard]] inline std::uint32_t draft_depth_for_lanes(
    std::span<const std::uint32_t> limits, std::uint32_t lanes, std::uint32_t cap) noexcept {
    if (limits.empty()) return cap;
    const std::size_t index = lanes == 0U ? 0U : std::min<std::size_t>(lanes - 1U, limits.size() - 1U);
    return std::min(cap, limits[index]);
}

// Named draft depth tables by live lanes (model data: a TOML key max_draft_by_live_<name> beside the model's
// max_draft_by_live). One resolver for the command line and the server (server = command line values): the setting
// (STRIX_DEPTH_BY_LIVE, empty or "model" = the model's table) names a table; FAST and TURBO run it, EXACT keeps the
// model's table. An unknown name is an error.
inline constexpr const char* kDepthByLiveControl = "STRIX_DEPTH_BY_LIVE";

struct NamedDepthTable {
    std::string_view name;
    std::span<const std::int64_t> rows;
};

struct DepthByLiveChoice {
    std::string requested = "model";
    std::string effective = "model";
    std::string reason;  // why a requested table is not the effective one (empty when it is)
    std::vector<std::uint32_t> rows;
};

[[nodiscard]] inline std::vector<std::uint32_t> depth_table_rows(std::span<const std::int64_t> table) {
    std::vector<std::uint32_t> rows;
    rows.reserve(table.size());
    for (const auto depth : table) {
        if (depth < 0 || depth > 64) throw std::invalid_argument("depth by live: entry out of range");
        rows.push_back(static_cast<std::uint32_t>(depth));
    }
    return rows;
}

[[nodiscard]] inline DepthByLiveChoice resolve_depth_by_live(std::string_view requested, bool fast_family,
                                                             std::span<const std::int64_t> model,
                                                             std::span<const NamedDepthTable> named) {
    DepthByLiveChoice out;
    out.rows = depth_table_rows(model);
    if (requested.empty() || requested == "model") return out;
    const auto it = std::find_if(named.begin(), named.end(),
                                 [&](const NamedDepthTable& table) { return table.name == requested; });
    if (it == named.end())
        throw std::invalid_argument(std::string(kDepthByLiveControl) + ": unknown table " + std::string(requested));
    out.requested = std::string(requested);
    if (!fast_family) {
        out.reason = "exact-tier";
        return out;
    }
    out.effective = out.requested;
    out.rows = depth_table_rows(it->rows);
    return out;
}

// Depth at 1..lanes live lanes (the last entry covers the wider widths).
[[nodiscard]] inline std::vector<std::uint32_t> depth_by_live_expanded(const DepthByLiveChoice& choice,
                                                                       std::uint32_t lanes) {
    std::vector<std::uint32_t> out;
    for (std::uint32_t live = 1U; live <= lanes; ++live)
        out.push_back(draft_depth_for_lanes(choice.rows, live, UINT32_MAX));
    return out;
}

// "strix-depth-by-live/v1 requested NAME effective NAME table=A,B[ inactive REASON]": one line, no newline.
[[nodiscard]] inline std::string depth_by_live_line(const DepthByLiveChoice& choice) {
    std::string line = "strix-depth-by-live/v1 requested " + choice.requested + " effective " + choice.effective +
                       " table=";
    for (std::size_t i = 0; i < choice.rows.size(); ++i) {
        if (i != 0U) line += ',';
        line += std::to_string(choice.rows[i]);
    }
    if (!choice.reason.empty()) line += " inactive " + choice.reason;
    return line;
}

}  // namespace strix::spec
