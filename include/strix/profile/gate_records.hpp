#pragma once

#include "strix/engine_profile.hpp"
#include "strix/lever.hpp"

#include <cmath>
#include <optional>
#include <string>
#include <vector>

namespace strix::profile {

enum class GateVerdict { pass, unresolved, fail, hold };

struct ClassVerdict {
    std::string_view content_class, band;
    GateVerdict verdict;
    std::uint32_t rows;
};

struct GateRecord {
    std::string_view lever, model, gate_set;
    GateVerdict verdict;
    std::span<const ClassVerdict> classes;
    Name tier = Name::fast;
};

struct GateScope {
    std::string_view model, gate_set, content_class, band;
};

// A scope without a content label needs a final verdict for every declared class and band.
[[nodiscard]] inline std::optional<GateVerdict> gate_verdict(std::string_view lever, const GateScope& scope,
                                                            Name tier, std::span<const GateRecord> gates) {
    const GateRecord* match = nullptr;
    for (const auto& record : gates) {
        if (record.lever != lever || record.model != scope.model || record.gate_set != scope.gate_set ||
            record.tier != tier) continue;
        if (match) throw std::invalid_argument("duplicate gate record for " + std::string(lever));
        match = &record;
    }
    if (!match) return std::nullopt;
    if (match->verdict != GateVerdict::pass) return match->verdict;

    const bool pooled_scope = scope.content_class.empty() && scope.band.empty();
    bool found = false;
    auto verdict = GateVerdict::pass;
    for (const auto& row : match->classes) {
        if (!pooled_scope && (row.content_class != scope.content_class || row.band != scope.band)) continue;
        if (found && !pooled_scope)
            throw std::invalid_argument("duplicate content class and band for " + std::string(lever));
        found = true;
        if (row.verdict == GateVerdict::hold || row.verdict == GateVerdict::fail) verdict = row.verdict;
        if (verdict == GateVerdict::pass && row.rows < 800U) verdict = GateVerdict::unresolved;
        if (verdict == GateVerdict::pass && row.verdict == GateVerdict::unresolved) verdict = GateVerdict::unresolved;
    }
    return found ? verdict : GateVerdict::unresolved;
}

[[nodiscard]] constexpr std::string_view verdict_name(GateVerdict v) noexcept {
    switch (v) {
    case GateVerdict::pass: return "PASS";
    case GateVerdict::unresolved: return "UNRESOLVED";
    case GateVerdict::fail: return "FAIL";
    case GateVerdict::hold: return "HOLD";
    }
    return "?";
}

// TURBO gate ledger of an engine table (gate_v2.py qual --tier turbo; AGENTS.md "Quality gate for TURBO levers"): the
// GateRecord rows of tier turbo whose `lever` is the row name or the declared identity of the TURBO value. A TURBO-only
// cell is a bit-changing TURBO cell whose value FAST does not run; the TURBO column selects it when ready or provisional.
struct TurboGateItem {
    std::string_view lever, value;
    bool provisional = false;          // selected ahead of qualification
    const GateRecord* gate = nullptr;  // nullptr: gate v2 not run
    // Compiled TURBO ladder rows of the engine that select the cell (incumbent grants, timing bands); 0: the ladder runs
    // the FAST cell in every regime unless a registered (promotion) row or an explicit setting selects it.
    std::size_t bands = 0;
};
[[nodiscard]] inline std::vector<TurboGateItem> turbo_gate_inventory(const Engine& engine, std::span<const GateRecord> gates) {
    constexpr auto fast = static_cast<unsigned>(Name::fast);
    constexpr auto turbo = static_cast<unsigned>(Name::turbo);
    std::vector<TurboGateItem> out;
    for (const auto& row : engine.table) {
        const auto t = row.value[turbo];
        if (row.kind != Kind::bit_changing || t.empty() || t == row.builtin || t == row.value[fast] ||
            (!row.off.empty() && t == row.off) || !(row.ready[turbo] || row.provisional[turbo]))
            continue;
        TurboGateItem item{row.name, t, row.provisional[turbo] || !row.ready[turbo], nullptr, 0};
        for (const auto& l : engine.ladder)
            if (l.lever == row.name && l.tier == Name::turbo && (l.value.empty() || l.value == t)) ++item.bands;
        const auto identity = declared_identity(row.identity, t);
        for (const auto& gate : gates)
            if (gate.tier == Name::turbo && (gate.lever == row.name || (!identity.empty() && gate.lever == identity)))
                item.gate = &gate;
        out.push_back(item);
    }
    return out;
}
// A TURBO-only cell selected with a FAIL / HOLD record: a failing lever stays an explicit opt-in, never silent TURBO.
// A cell without a record (provisional, or ready on a timing / promotion receipt that predates gate v2) is reported by
// the inventory as "gate not run" (the work list), not refused; a ready cell whose record is UNRESOLVED is refused.
[[nodiscard]] inline std::string turbo_gate_defect(const Engine& engine, std::span<const GateRecord> gates) {
    for (const auto& item : turbo_gate_inventory(engine, gates)) {
        const std::string where = std::string(engine.tag) + "/" + std::string(item.lever) + "=" + std::string(item.value);
        if (item.gate && (item.gate->verdict == GateVerdict::fail || item.gate->verdict == GateVerdict::hold))
            return where + ": TURBO selects a cell whose gate v2 verdict is " + std::string(verdict_name(item.gate->verdict)) +
                   " (" + std::string(item.gate->gate_set) + "); keep it an explicit opt-in";
        if (!item.provisional && item.gate && item.gate->verdict != GateVerdict::pass)
            return where + ": TURBO cell marked qualified with a gate v2 " + std::string(verdict_name(item.gate->verdict)) +
                   " record (" + std::string(item.gate->gate_set) + ")";
    }
    return {};
}

struct RegimeRecord {
    std::string_view lever, device;
    lever::Regime regime;
    double gain; // Relative to EXACT for FAST, relative to FAST for TURBO.
    std::string_view receipt;
};

[[nodiscard]] inline const RegimeRecord* measured_regime(std::string_view name, std::string_view device,
                                                        const lever::Inputs& inputs,
                                                        std::span<const RegimeRecord> regimes) {
    for (const auto& record : regimes) {
        if (record.lever != name || record.device != device || record.receipt.empty() ||
            !std::isfinite(record.gain) || record.gain <= 0) continue;
        const lever::Decl decl{.name = name, .default_on = true, .regime = record.regime};
        if (lever::automatic(decl, inputs, true).on) return &record;
    }
    return nullptr;
}

} // namespace strix::profile
