#pragma once
// The arithmetic route of every dense projection call of a prefill run, decided from the run's OWN solo geometry
// (engine-neutral, pure, host-testable).
//
// A dense call's bits depend on which arithmetic it runs (the batch kernel, the exact dense kernels, or a FAST form such
// as one FP16 WMMA chain) and on its K split (K width, K offset, independent K parts, accumulate into the previous
// part). They do NOT depend on the rows of the call, the CTA shape, the waves or the tail form: every output row is its
// own chain of products over K (the kernels document it). The only row-count dependence is the SELECTION: a selector
// that takes a form from N rows on (FAST dense from 128 rows, the dense entry from 256) gives different bits to a call
// of N - 1 rows. Work that re-shapes the rows of a call must therefore keep the route each row's solo run selected:
//   - a group pass (several prompts' rows concatenated) runs a site with the members' common route, never re-selected
//     from the summed rows; members whose solo routes differ at a site that both run cannot share the pass;
//   - a bounded replay (fewer rows than the prompt) pins the route the full prompt selected;
//   - the explicit prompt tile is not selected per call at all: its route is pinned once from the WHOLE prompt's rows
//     (prompt_route_pin) and every call of the prompt runs it, so a continuation (a cached prefix + a new piece, or any
//     other cut of the prompt into pieces) runs the route of the uncached whole prompt.
// DensePlan is that decision per (rank, layer, site); DenseRule is the selector a site applies to its rows.
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strix::prefill_plan {

enum class DenseRoute : std::uint8_t {
    none = 0,            // the site launches no call (no rows on this rank / layer)
    batch_exact = 1,     // the exact batch kernel (the site's non-dense entry)
    dense_exact = 2,     // the exact dense kernels (their tall / CTA forms: the same bits)
    dense_fast = 3,      // the FAST dense form (e.g. ds41-dense-f16-v1: one FP16 WMMA chain per output)
    // the explicit prompt tile (e.g. q8-prompt-f16-v1: Q8_0 weights x FP16 activations, one FP16 WMMA chain per output
    // in tiles of 256 rows), pinned for every call of a prompt by prompt_route_pin; it precedes the FAST dense form
    prompt_tile = 4,
};

[[nodiscard]] constexpr const char* route_name(DenseRoute r) noexcept {
    switch (r) {
    case DenseRoute::none: return "none";
    case DenseRoute::batch_exact: return "batch_exact";
    case DenseRoute::dense_exact: return "dense_exact";
    case DenseRoute::dense_fast: return "dense_q8a8_f16";
    case DenseRoute::prompt_tile: return "prompt_q8_f16_tile";
    }
    return "?";
}

// The whole-prompt pin of a route that a prompt takes from a row count (the explicit prompt tile from its tile rows):
// resolved ONCE from the rows of the whole prompt, never from the rows of a call or of a piece, so the route a prompt
// gets does not depend on how it is cut into pieces or on which prefix a cache restored. A state keeps the pin of the
// prompt that computed it (a cache records it beside the state; a continuation runs it, and a prompt whose pin differs
// from a stored state's is a miss for that state, never a mixed-route continuation). off: no call takes the route
// (the lever is off, or the prompt is below its rows); tile: every call of the prompt's admitted sites takes it.
enum class PromptRoutePin : std::uint8_t { off = 0, tile = 1 };

[[nodiscard]] constexpr PromptRoutePin prompt_route_pin(bool lever, std::uint64_t prompt_rows, std::uint32_t tile_rows) noexcept {
    return lever && prompt_rows != 0U && prompt_rows >= tile_rows ? PromptRoutePin::tile : PromptRoutePin::off;
}

// The pin bookkeeping of one prefill sequence. A caller that cuts a prompt into pieces (or resumes it from a cached
// prefix) declares the whole prompt's rows before its first piece; begin() gives the pin a run takes:
//   - a fresh sequence (start 0): the declared prompt's pin, else the run's own rows' (the run is the whole prompt);
//   - a continuation (start > 0): the sequence's pin (its first run's, or the imported state's), whatever its rows; a
//     declared prompt of another pin, or a tile pin the object can no longer run, throws std::logic_error (a cache
//     lookup with the prompt's pin never hands such a state out: this is the guard, never a silent mixed route).
// A declaration is consumed by the next begin().
class PromptRouteSequence {
public:
    void declare(std::uint64_t prompt_rows) noexcept { declared_ = prompt_rows; }
    void import(PromptRoutePin pin) noexcept { pin_ = pin; }
    [[nodiscard]] PromptRoutePin pin() const noexcept { return pin_; }
    PromptRoutePin begin(bool lever, std::uint32_t tile_rows, std::uint64_t start, std::uint64_t rows) {
        const std::uint64_t declared = std::exchange(declared_, 0U);
        if (declared != 0U && declared < start + rows)
            throw std::invalid_argument("prompt route pin: the declared prompt is shorter than its pieces");
        if (start == 0U) return pin_ = prompt_route_pin(lever, declared != 0U ? declared : rows, tile_rows);
        if (declared != 0U && prompt_route_pin(lever, declared, tile_rows) != pin_)
            throw std::logic_error("prompt route pin: the continued state was computed under another whole-prompt route");
        if (pin_ == PromptRoutePin::tile && !lever)
            throw std::logic_error("prompt route pin: the continued state took the prompt tile, which is now off");
        return pin_;
    }

private:
    std::uint64_t declared_ = 0;
    PromptRoutePin pin_ = PromptRoutePin::off;
};

// The selector of one call site and the K split of its calls (constant for a site; the rows vary).
struct DenseRule {
    bool dense = true;                 // the site has a dense entry (off: every call takes the batch kernel)
    std::uint32_t dense_min_rows = 0;  // calls of fewer rows take the batch kernel
    bool fast = false;                 // the FAST dense form is on for this site
    std::uint32_t fast_min_rows = 0;   // calls of fewer rows keep the exact dense kernels
    bool fast_supported = true;        // the site's shape is one the FAST form takes (row-independent)
    // The explicit prompt tile of this site, pinned by the whole prompt (prompt_route_pin == tile): EVERY call of the
    // site that reaches its dense entry takes it, whatever the call's own rows (a short window, a cone tail, a q_b chunk
    // under dense_min_rows, a continuation piece after a cache hit). A site whose shape the tile refuses for every row
    // count (a RoPE image, a K split, an A8 publication) may still claim it: the claim can only split a group (each
    // member refuses alike), never move a member off its solo route.
    bool prompt = false;
    std::uint32_t k = 0, k_offset = 0; // K width and K offset of the call in the weight row
    std::uint8_t k_parts = 1;          // independent K parts (each its own chain, summed in order)
    bool accumulate = false;           // the call adds to the previous part's output

    [[nodiscard]] constexpr DenseRoute route(std::uint32_t rows) const noexcept {
        if (rows == 0U) return DenseRoute::none;
        if (!dense) return DenseRoute::batch_exact;
        if (prompt) return DenseRoute::prompt_tile;
        if (rows < dense_min_rows) return DenseRoute::batch_exact;
        return fast && fast_supported && rows >= fast_min_rows ? DenseRoute::dense_fast : DenseRoute::dense_exact;
    }
};

// One site of a solo run: its route, its K split, and its solo geometry (the rows the solo call launches).
struct DenseSite {
    DenseRoute route = DenseRoute::none;
    std::uint32_t k = 0, k_offset = 0;
    std::uint8_t k_parts = 1;
    bool accumulate = false;
    std::uint32_t rows = 0;
    // the route an empty site is compared with: its rule's route of one row (an empty site never constrains a group)
    DenseRoute empty_as = DenseRoute::none;
};

struct DensePlan {
    std::uint32_t ranks = 0, layers = 0, sites = 0;
    std::vector<DenseSite> site;  // [rank][layer][site]
    [[nodiscard]] std::size_t index(std::uint32_t rank, std::uint32_t layer, std::uint32_t s) const noexcept {
        return (std::size_t{rank} * layers + layer) * sites + s;
    }
    [[nodiscard]] const DenseSite& at(std::uint32_t rank, std::uint32_t layer, std::uint32_t s) const { return site.at(index(rank, layer, s)); }
    DenseSite& at(std::uint32_t rank, std::uint32_t layer, std::uint32_t s) { return site.at(index(rank, layer, s)); }
};

// The site of a call of `rows` rows under `rule`.
[[nodiscard]] constexpr DenseSite make_site(const DenseRule& rule, std::uint32_t rows) noexcept {
    DenseSite s;
    s.route = rule.route(rows);
    s.k = rule.k, s.k_offset = rule.k_offset, s.k_parts = rule.k_parts, s.accumulate = rule.accumulate;
    s.rows = rows;
    s.empty_as = rule.route(1U);
    return s;
}

// The arithmetic signature of a plan: per site its route (an empty site as empty_as) and K split; never the rows,
// CTA shape or waves. Two runs whose signatures are equal take the same arithmetic at every site either of them runs.
[[nodiscard]] inline std::vector<std::uint32_t> signature(const DensePlan& p) {
    std::vector<std::uint32_t> out;
    out.reserve(4U + p.site.size() * 3U);
    out.push_back(p.ranks), out.push_back(p.layers), out.push_back(p.sites);
    for (const auto& s : p.site) {
        const auto r = s.route == DenseRoute::none ? s.empty_as : s.route;
        out.push_back(static_cast<std::uint32_t>(r) | (std::uint32_t{s.k_parts} << 8) | (s.accumulate ? 1U << 16 : 0U));
        out.push_back(s.k);
        out.push_back(s.k_offset);
    }
    return out;
}

// Canonical cross-owner/rank identity of ordered member plans, independent of local class-table ordinals.
// FNV-1a over explicitly ordered bytes of the arithmetic signatures (not native object representations).
[[nodiscard]] inline std::uint64_t fingerprint(std::span<const DensePlan> plans) {
    std::uint64_t h = 14695981039346656037ULL;
    const auto word = [&h](std::uint32_t v) {
        for (unsigned shift = 0; shift < 32U; shift += 8U) h = (h ^ ((v >> shift) & 0xFFU)) * 1099511628211ULL;
    };
    const auto count = static_cast<std::uint64_t>(plans.size());
    word(static_cast<std::uint32_t>(count));
    word(static_cast<std::uint32_t>(count >> 32));
    for (const auto& p : plans)
        for (const auto v : signature(p)) word(v);
    return h;
}

// The common route of the members at (rank, layer, site): `none` when no member runs it. `mismatch` is set when two
// members that both run the site took different routes or K splits (they cannot share one call of that site).
[[nodiscard]] inline DenseRoute common_route(std::span<const DensePlan* const> members, std::uint32_t rank, std::uint32_t layer,
                                             std::uint32_t s, bool& mismatch) {
    const DenseSite* first = nullptr;
    for (const auto* m : members) {
        const auto& x = m->at(rank, layer, s);
        if (x.route == DenseRoute::none) continue;
        if (first == nullptr) { first = &x; continue; }
        if (x.route != first->route || x.k != first->k || x.k_offset != first->k_offset || x.k_parts != first->k_parts ||
            x.accumulate != first->accumulate)
            mismatch = true;
    }
    return first != nullptr ? first->route : DenseRoute::none;
}

// Interns signatures: equal signatures get the same small class number (exact comparison, no hash).
struct DenseClassTable {
    std::vector<std::vector<std::uint32_t>> classes;
    [[nodiscard]] std::uint32_t intern(std::vector<std::uint32_t> sig) {
        for (std::size_t i = 0; i < classes.size(); ++i)
            if (classes[i] == sig) return static_cast<std::uint32_t>(i);
        classes.push_back(std::move(sig));
        return static_cast<std::uint32_t>(classes.size() - 1U);
    }
};

}  // namespace strix::prefill_plan
