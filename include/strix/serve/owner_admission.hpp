#pragma once
// Base owner admission (backend-neutral). The single tiled owner a server starts with is admitted by ONE rule
// from the OFF terms only: weights, KV/state, workspace, metadata, staging, bridge slots, external owners and
// headroom. The prefix cache is decided after residency and can only be given what is left (late fit), so its
// bytes are reported in the receipt but never charged here: cache ON and OFF admit the same owner and slots.
//
// Two peaks are checked against the same limit, because the node OOM'd while loading, not while serving:
//   steady : every term resident at once (capture/restore and decode run here)
//   load   : weights + setup-only host owners alive while the model is mapped/packed (setup staging, sidecar
//            setup temporaries, file-RSS of a warmed file-backed table) + external owners + headroom;
//            KV, workspace and slots do not exist yet.
// A refusal names every term, so a startup refusal states needed vs available instead of a route requirement.
#include <cstdint>
#include <string>

namespace strix::serve {

struct OwnerFitTerms {
    std::uint64_t weights = 0, kv = 0, workspace = 0, metadata = 0, staging = 0, bridge = 0, external = 0, headroom = 0;
    std::uint64_t load_transient = 0;   // setup-only, freed before serving; counted in the load peak only
    std::uint64_t cache_requested = 0;  // reported, never charged
};
struct OwnerFitReceipt {
    std::uint64_t steady = 0, load = 0, limit = 0;
    bool steady_fits = false, load_fits = false;
    [[nodiscard]] bool fits() const { return steady_fits && load_fits; }
    // The peak that refuses (steady first: it is the larger in every layout where it differs).
    [[nodiscard]] const char* binding() const { return !steady_fits ? "host-available" : !load_fits ? "load-peak" : "none"; }
    [[nodiscard]] std::uint64_t needed() const { return !steady_fits ? steady : load; }
};
namespace owner_admission_detail {
inline std::uint64_t sat_add(std::uint64_t a, std::uint64_t b) { return b > UINT64_MAX - a ? UINT64_MAX : a + b; }
}
[[nodiscard]] inline OwnerFitReceipt owner_fit(const OwnerFitTerms& t, std::uint64_t limit) {
    using owner_admission_detail::sat_add;
    OwnerFitReceipt r;
    r.limit = limit;
    for (const auto v : {t.weights, t.kv, t.workspace, t.metadata, t.staging, t.bridge, t.external, t.headroom})
        r.steady = sat_add(r.steady, v);
    r.load = sat_add(sat_add(t.weights, t.load_transient), sat_add(t.external, t.headroom));
    r.steady_fits = r.steady <= limit;
    r.load_fits = r.load <= limit;
    return r;
}
[[nodiscard]] inline std::string format_owner_fit(const OwnerFitTerms& t, const OwnerFitReceipt& r) {
    return " [owner-fit weights=" + std::to_string(t.weights) + " kv=" + std::to_string(t.kv) +
        " workspace=" + std::to_string(t.workspace) + " metadata=" + std::to_string(t.metadata) +
        " staging=" + std::to_string(t.staging) + " bridge=" + std::to_string(t.bridge) +
        " external=" + std::to_string(t.external) + " headroom=" + std::to_string(t.headroom) +
        " load_transient=" + std::to_string(t.load_transient) + " cache_uncharged=" + std::to_string(t.cache_requested) +
        " steady=" + std::to_string(r.steady) + " load_peak=" + std::to_string(r.load) +
        " available=" + std::to_string(r.limit) + "]";
}
} // namespace strix::serve
