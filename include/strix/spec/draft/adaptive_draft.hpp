#pragma once

#include "strix/spec/draft/draft_depth.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::spec {

inline constexpr char kAdaptiveDraftControl[] = "STRIX_SPEC_ADAPTIVE_DRAFT";
// Which per-live table caps the acceptance estimator: "declared" (default, the incumbent) is the model's resolved
// table; "verify" is the table the serving verify path admits (bound by the host through bind_verify_table). The
// two differ where a server widens the model's table for its rounds (a mixed round offers the solo depth on every
// lane), so the estimator would otherwise plan with a cap the verify pass does not use.
inline constexpr char kAdaptiveTableControl[] = "STRIX_SPEC_ADAPTIVE_TABLE";

enum class AdaptiveTableSource { declared, verify };

enum class DraftArmKind { other, block, sidecar };

// The counters are request-local. Weight each verified proposal equally and
// decay older rounds so a change in text can recover from a poor opening.
struct DraftAcceptance {
    void observe(std::uint32_t proposed, std::uint32_t accepted) noexcept {
        if (proposed == 0U) return;
        constexpr double decay = 0.875;
        tried = tried * decay + proposed;
        kept = kept * decay + std::min(proposed, accepted);
    }

    [[nodiscard]] double rate() const noexcept {
        constexpr double prior_weight = 4.0, prior_rate = 0.8;
        return (kept + prior_weight * prior_rate) / (tried + prior_weight);
    }

private:
    double tried = 0.0, kept = 0.0;
};

// What the acceptance cap cost on live rounds. A probe is a round held at one proposal (the estimator's floor)
// below a wider admitted cap: it pays one verify row per lane to keep measuring acceptance. A fallback is a round
// the effective table leaves without proposals (plain decode); fallback_rows counts the rows it declined.
struct AdaptiveDraftLedger {
    std::uint64_t rounds = 0U, trimmed = 0U, trimmed_rows = 0U, probes = 0U, fallbacks = 0U, fallback_rows = 0U;

    [[nodiscard]] std::string line() const {
        return "strix-adaptive-ledger/v1 rounds=" + std::to_string(rounds) + " trimmed=" + std::to_string(trimmed) +
            " trimmed_rows=" + std::to_string(trimmed_rows) + " probes=" + std::to_string(probes) +
            " probe_rows=" + std::to_string(probes) + " fallbacks=" + std::to_string(fallbacks) +
            " fallback_rows=" + std::to_string(fallback_rows);
    }
};

[[nodiscard]] inline std::string adaptive_table_text(const std::vector<std::uint32_t>& table) {
    if (table.empty()) return "cap";
    std::string out;
    for (std::size_t i = 0; i < table.size(); ++i) {
        if (i != 0U) out += ',';
        out += std::to_string(table[i]);
    }
    return out;
}

struct AdaptiveDraftPolicy {
    std::uint32_t block_rows = 0U;  // 0 keeps the incumbent policy
    std::uint64_t sidecar_from = 0U;
    std::vector<std::uint32_t> max_by_live;  // the effective table: the one depth() caps with
    AdaptiveTableSource table_source = AdaptiveTableSource::declared;
    std::vector<std::uint32_t> declared_by_live;  // the model's resolved table
    std::vector<std::uint32_t> verify_by_live;    // the table the verify path admits, once bound
    bool verify_bound = false;

    [[nodiscard]] bool enabled() const noexcept { return block_rows > 1U; }

    [[nodiscard]] std::string receipt() const {
        return enabled() ? "strix-adaptive-draft/v1 effective=auto block_rows=" + std::to_string(block_rows) +
            " sidecar_from=" + std::to_string(sidecar_from) : "strix-adaptive-draft/v1 effective=off";
    }

    [[nodiscard]] DraftArmKind arm(std::uint64_t position, bool block, bool sidecar) const noexcept {
        if (sidecar && (!block || (enabled() && position >= sidecar_from))) return DraftArmKind::sidecar;
        return block ? DraftArmKind::block : DraftArmKind::other;
    }

    [[nodiscard]] std::uint32_t depth(std::uint32_t room, std::uint32_t live, const DraftAcceptance& acceptance,
                                      AdaptiveDraftLedger* ledger = nullptr) const noexcept {
        if (!enabled() || room == 0U) return room;
        const auto cap = draft_depth_for_lanes(max_by_live, live, block_rows - 1U);
        if (cap == 0U) {
            if (ledger != nullptr) {
                ++ledger->rounds;
                ++ledger->fallbacks;
                ledger->fallback_rows += room;
            }
            return 0U;
        }
        constexpr double full_width_acceptance = 0.8;
        const auto fraction = std::min(1.0, acceptance.rate() / full_width_acceptance);
        const auto proposed = 1U + static_cast<std::uint32_t>(fraction * (cap - 1U) + 0.5);
        const auto out = std::min(room, proposed);
        if (ledger != nullptr) {
            ++ledger->rounds;
            if (out < room) {
                ++ledger->trimmed;
                ledger->trimmed_rows += room - out;
            }
            if (out == 1U && std::min(room, cap) > 1U) ++ledger->probes;
        }
        return out;
    }

    [[nodiscard]] std::uint32_t verify_rows(std::uint32_t rows, std::uint32_t live, const DraftAcceptance& acceptance,
                                            AdaptiveDraftLedger* ledger = nullptr) const noexcept {
        return rows == 0U ? 0U : 1U + depth(rows - 1U, live, acceptance, ledger);
    }

    // The host binds the per-live table its verify path admits (draft_depth_for_lanes semantics; empty = `cap` at
    // every width) and the verify cap. Under AdaptiveTableSource::verify that table becomes the effective one; the
    // declared source only records it for the receipt. A disabled policy stays off.
    void bind_verify_table(std::vector<std::uint32_t> table, std::uint32_t cap) {
        if (!enabled()) return;
        if (table.empty()) table.assign(1U, cap);
        for (auto& entry : table) entry = std::min(entry, cap);
        verify_by_live = std::move(table);
        verify_bound = true;
        if (table_source == AdaptiveTableSource::verify) max_by_live = verify_by_live;
    }

    // The first live width (1-based) where the declared and the bound verify tables give different caps, 0 = none
    // (or nothing bound). Widths past both tables repeat their last entries, so one more width settles it.
    [[nodiscard]] std::uint32_t tables_differ_from_live() const noexcept {
        if (!enabled() || !verify_bound) return 0U;
        const auto widths = static_cast<std::uint32_t>(std::max(declared_by_live.size(), verify_by_live.size()) + 1U);
        for (std::uint32_t live = 1U; live <= widths; ++live)
            if (draft_depth_for_lanes(declared_by_live, live, block_rows - 1U) !=
                draft_depth_for_lanes(verify_by_live, live, block_rows - 1U))
                return live;
        return 0U;
    }

    // "strix-adaptive-table/v1 source=S declared=A,B verify=C,D effective=E,F differs_from_live=N": one line.
    [[nodiscard]] std::string table_receipt() const {
        if (!enabled()) return "strix-adaptive-table/v1 effective=off";
        const auto differs = tables_differ_from_live();
        return std::string("strix-adaptive-table/v1 source=") +
            (table_source == AdaptiveTableSource::verify ? "verify" : "declared") +
            " declared=" + adaptive_table_text(declared_by_live) +
            " verify=" + (verify_bound ? adaptive_table_text(verify_by_live) : std::string("unbound")) +
            " effective=" + adaptive_table_text(max_by_live) +
            " differs_from_live=" + (differs == 0U ? std::string("none") : std::to_string(differs));
    }
};

// Model bindings supply geometry and the already-resolved occupancy table.
// The table setting (STRIX_SPEC_ADAPTIVE_TABLE): empty or "declared" keeps the incumbent, "verify" follows the bound
// verify table. It is validated on every tier; EXACT and an off policy ignore it (no adaptive policy runs).
[[nodiscard]] inline AdaptiveTableSource resolve_adaptive_table_source(std::string_view table_setting) {
    if (table_setting.empty() || table_setting == "declared") return AdaptiveTableSource::declared;
    if (table_setting == "verify") return AdaptiveTableSource::verify;
    throw std::invalid_argument("STRIX_SPEC_ADAPTIVE_TABLE requires declared or verify");
}

[[nodiscard]] inline AdaptiveDraftPolicy resolve_adaptive_draft(std::string_view setting, bool fast_family,
    std::int64_t block_rows, std::int64_t sidecar_from, std::vector<std::uint32_t> max_by_live,
    std::string_view table_setting = {}) {
    if (!setting.empty() && setting != "auto" && setting != "off")
        throw std::invalid_argument("STRIX_SPEC_ADAPTIVE_DRAFT requires auto or off");
    const auto source = resolve_adaptive_table_source(table_setting);
    if (!fast_family || setting == "off" || block_rows == 0) return {};
    if (block_rows < 2 || block_rows > std::numeric_limits<std::uint32_t>::max() || sidecar_from <= 0)
        throw std::invalid_argument("invalid adaptive drafter descriptor");
    AdaptiveDraftPolicy out;
    out.block_rows = static_cast<std::uint32_t>(block_rows);
    out.sidecar_from = static_cast<std::uint64_t>(sidecar_from);
    out.max_by_live = std::move(max_by_live);
    out.table_source = source;
    out.declared_by_live = out.max_by_live;
    return out;
}

}  // namespace strix::spec
