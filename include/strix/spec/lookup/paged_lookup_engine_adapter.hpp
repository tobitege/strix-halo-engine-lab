#pragma once
// Engine binding of the paged-history trigram lookup drafter (strix/spec/lookup/device_paged_lookup.hpp, identity
// paged-trigram-lookup-v1): admission, sizing of the slot arena, the per-slot history lifecycle and the lookup round
// that runs ahead of the neural drafter. One owner for a single stream (one lane) and for a served cohort.
//
// Session contract (strix/session/engine.hpp Frontier). A slot's history is the committed model input [0, consumed):
// the prompt, then per decode round the pending token and every verified output except the last, which stays pending.
// The pending token extends the query only. Draft rows never enter the history, so
//   rollback of rejected draft rows   changes nothing here (no call),
//   rewind to a shorter prefix        is rewind(slot, consumed): the index is rebuilt from the tokens kept,
//   close                             returns the slot's token pages.
//
// Round. propose() takes the lanes of the round (slot, pending, room), fills one proposal per lane at the cohort's copy
// cap and returns the retirement: bit l of `matched` names a lane that drafts from its proposal; `neural` lists, in
// ascending lane order, the lanes the neural drafter still serves. A binding runs its drafter on exactly those lanes
// (compact() gathers their per-lane inputs) and verifies every lane as before: a proposal is a draft, the target
// decides every emitted token, so the emitted ids equal lookup off.
//
// Room of a lane (lane_room): draft rows the lane can verify this round. A verify window of `verify_rows` rows holds
// the anchor (the pending token) and verify_rows - 1 drafts; the window must fit the slot's remaining context and the
// lane's remaining output budget. The cohort copy cap (15 up to 4 lanes, 7 beyond) is applied by the query, so a
// binding gets the 15-token copy only with a 16-row window.
//
// Sizing (size()): the token arena holds ceil(capacity / 1024) pages per slot, the index 4 << sets_log2_for(capacity)
// entries per slot. Nothing is compiled in: the slot count and the slot capacity are the binding's.
//
// Host bookkeeping and the host statement only. The device images are the host images byte for byte
// (src/spec/lookup/paged_lookup_engine_hip.hpp mirrors them); the host owner is the oracle of the device kernels and
// the bulk builder after a rewind or a restore. All calls are externally serialized.
#include "strix/spec/lookup/device_paged_lookup.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::lookup::paged_engine {

// ---- admission ------------------------------------------------------------------------------------------------------
// The rule of the suffix-copy family this drafter owns (strix/spec/lookup/history_copy.hpp resolve_history_copy):
// FAST and TURBO admit it; EXACT declines it until an identity receipt covers its verify windows; a route without the
// native prefix window, a sampled selection and a controller that reschedules the forward decline it. `window`: the
// verify window has no draft row.
enum class Admission { off, tier, route, selection, controller, window, on };

[[nodiscard]] constexpr const char* admission_name(Admission admission) noexcept {
    switch (admission) {
        case Admission::off: return "off";
        case Admission::tier: return "tier";
        case Admission::route: return "route";
        case Admission::selection: return "selection";
        case Admission::controller: return "controller";
        case Admission::window: return "window";
        case Admission::on: return "on";
    }
    return "off";
}
[[nodiscard]] constexpr Admission resolve(PagedLookupMode mode, bool tier_admitted, bool native_prefix_window,
    std::uint32_t verify_rows, bool greedy = true, bool ordinary_controller = true) noexcept {
    if (mode == PagedLookupMode::off) return Admission::off;
    if (!tier_admitted) return Admission::tier;
    if (!native_prefix_window) return Admission::route;
    if (!greedy) return Admission::selection;
    if (!ordinary_controller) return Admission::controller;
    if (verify_rows < 2U) return Admission::window;
    return Admission::on;
}

// ---- sizing ---------------------------------------------------------------------------------------------------------
struct Config {
    std::uint32_t slots = 1;
    std::uint32_t slot_capacity_tokens = 0;  // context bound of one slot, 1 .. 1 Mi
    std::uint32_t verify_rows = 8;           // rows of one lane's verify window (anchor + drafts)
};
[[nodiscard]] constexpr bool valid(const Config& config) noexcept {
    return config.slots != 0U && config.slot_capacity_tokens != 0U &&
           config.slot_capacity_tokens <= paged::kMaxHistory && config.verify_rows != 0U;
}

// Device images of a cohort (the arrays of paged::hip::DeviceSlots), in elements and bytes.
struct Sizing {
    std::uint32_t sets_log2 = paged::kMinSetsLog2;
    std::uint32_t slot_pages = 0;         // token pages of one full slot
    std::uint32_t arena_pages = 0;        // token arena: slots x slot_pages
    std::uint32_t table_stride = 0;       // page table entries per slot
    std::uint32_t index_entries = 0;      // per slot
    std::uint64_t token_bytes = 0;        // token arena
    std::uint64_t table_bytes = 0;        // page tables + mapped counts + sizes
    std::uint64_t index_bytes = 0;        // every slot
    std::uint64_t slot_bytes = 0;         // persistent bytes of one slot (tokens, table, index)
    std::uint64_t total_bytes = 0;
};
[[nodiscard]] constexpr Sizing size(const Config& config) {
    if (!valid(config)) throw std::invalid_argument("paged lookup binding: slots, slot capacity (1 .. 1 Mi) and verify rows");
    Sizing s;
    s.sets_log2 = paged::sets_log2_for(config.slot_capacity_tokens);
    s.slot_pages = (config.slot_capacity_tokens + paged::kHistoryPageTokens - 1U) >> paged::kHistoryPageShift;
    const std::uint64_t arena_pages = std::uint64_t{config.slots} * s.slot_pages;
    if (arena_pages > 0xffffffffULL >> paged::kHistoryPageShift)
        throw std::invalid_argument("paged lookup binding: the token arena exceeds 2^32 tokens");
    s.arena_pages = static_cast<std::uint32_t>(arena_pages);
    s.table_stride = s.slot_pages;
    s.index_entries = paged::index_entries(s.sets_log2);
    const std::uint64_t slot_tokens = (std::uint64_t{s.slot_pages} << paged::kHistoryPageShift) * 4U;
    const std::uint64_t slot_table = (std::uint64_t{s.table_stride} + 2U) * 4U;
    const std::uint64_t slot_index = paged::index_bytes(s.sets_log2);
    s.token_bytes = slot_tokens * config.slots;
    s.table_bytes = slot_table * config.slots;
    s.index_bytes = slot_index * config.slots;
    s.slot_bytes = slot_tokens + slot_table + slot_index;
    s.total_bytes = s.slot_bytes * config.slots;
    return s;
}

// Draft rows a lane can verify this round (header comment). `context_room` is the slot capacity minus the committed
// length; `output_budget` is the lane's remaining output allowance (a window of k drafts emits up to k + 1 tokens).
[[nodiscard]] constexpr std::uint32_t lane_room(std::uint32_t verify_rows, std::uint64_t context_room,
    std::uint64_t output_budget) noexcept {
    std::uint64_t room = verify_rows != 0U ? verify_rows - 1U : 0U;
    room = std::min(room, context_room != 0U ? context_room - 1U : 0U);
    room = std::min(room, output_budget != 0U ? output_budget - 1U : 0U);
    return static_cast<std::uint32_t>(room);
}

// Cut a proposal after its first stop token (the row that proposes the stop is kept: the target has to confirm it).
inline void stop_at(paged::Proposal& proposal, std::span<const std::uint32_t> stops) noexcept {
    for (std::uint32_t row = 0; row < proposal.count; ++row)
        if (std::find(stops.begin(), stops.end(), proposal.tokens[row]) != stops.end()) {
            proposal.count = row + 1U;
            return;
        }
}

// ---- the round ------------------------------------------------------------------------------------------------------
struct Lane {
    std::uint32_t slot = 0;
    std::uint32_t pending = 0;
    std::uint32_t room = 0;                    // lane_room()
    std::span<const std::uint32_t> stops{};    // optional stop ids of the lane
};

struct Round {
    std::vector<paged::Proposal> proposals;  // [lanes]
    paged::LaneRetirement retirement{};
    std::uint32_t lanes = 0;
    std::uint32_t cap = 0;                   // copy cap of this cohort width

    [[nodiscard]] bool matched(std::uint32_t lane) const noexcept {
        return lane < lanes && ((retirement.matched >> lane) & 1U) != 0U;
    }
    // Lanes the neural drafter serves, ascending.
    [[nodiscard]] std::span<const std::uint32_t> neural() const noexcept {
        return {retirement.neural, retirement.neural_count};
    }
    [[nodiscard]] std::uint32_t matched_count() const noexcept { return lanes - retirement.neural_count; }
    // Bit l: lane l is served by the neural drafter (the complement of `matched` over the lanes of the round).
    [[nodiscard]] std::uint64_t neural_mask() const noexcept {
        const std::uint64_t all = lanes >= 64U ? ~std::uint64_t{0} : (std::uint64_t{1} << lanes) - 1U;
        return all & ~retirement.matched;
    }
    [[nodiscard]] std::span<const std::uint32_t> draft(std::uint32_t lane) const noexcept {
        return {proposals[lane].tokens, proposals[lane].count};
    }
    // The neural drafter's batch: element i is the per-lane input of lane neural()[i].
    template <class T> [[nodiscard]] std::vector<T> compact(std::span<const T> per_lane) const {
        if (per_lane.size() != lanes) throw std::invalid_argument("paged lookup binding: per-lane span");
        std::vector<T> out;
        out.reserve(retirement.neural_count);
        for (const auto lane : neural()) out.push_back(per_lane[lane]);
        return out;
    }
};

struct Stats {
    std::uint64_t rounds = 0, lane_probes = 0, lane_hits = 0;  // hits: lanes retired from the neural drafter
    std::uint64_t proposed = 0, accepted = 0;                  // draft tokens proposed / confirmed by the target
    std::uint64_t committed = 0, rewinds = 0, dropped = 0;     // history tokens; dropped: refused at the slot bound
};

class PagedLookupEngineAdapter {
public:
    explicit PagedLookupEngineAdapter(const Config& config)
        : config_(config), sizing_(size(config)), arena_(sizing_.arena_pages), slots_(config.slots),
          lossy_(config.slots, false) {}

    [[nodiscard]] const Config& config() const noexcept { return config_; }
    [[nodiscard]] const Sizing& sizing() const noexcept { return sizing_; }
    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }
    [[nodiscard]] static constexpr std::string_view identity() noexcept { return device_paged_lookup_identity; }

    // ---- slot lifecycle -------------------------------------------------------------------------------------------
    void open(std::uint32_t slot) {
        auto& owner = at(slot);
        if (owner) throw std::logic_error("paged lookup binding: slot already open");
        owner = std::make_unique<paged::Slot>(arena_, config_.slot_capacity_tokens);
        lossy_[slot] = false;
    }
    void close(std::uint32_t slot) {
        static_cast<void>(live(slot));
        slots_[slot].reset();
        lossy_[slot] = false;
    }
    [[nodiscard]] bool is_open(std::uint32_t slot) const { return at(slot) != nullptr; }

    // Committed model input of the slot, in order (a prompt chunk, or the consumed tokens of a decode round). Returns
    // the tokens appended. A token refused at the slot bound or for want of a page leaves a hole in the history: the
    // slot stops proposing (its positions would no longer be the stream's) until a rewind restores a whole prefix.
    std::size_t commit(std::uint32_t slot, std::span<const std::uint32_t> tokens) {
        auto& owner = live(slot);
        const std::size_t done = lossy_[slot] ? 0U : owner.append(tokens);
        stats_.committed += done;
        if (done != tokens.size()) {
            lossy_[slot] = true;
            stats_.dropped += tokens.size() - done;
        }
        return done;
    }
    // End of a decode round of the slot: `pending` was the anchor and `emitted` are the verified outputs. The anchor
    // and every output but the last are now consumed; the last output is the next pending token. An empty `emitted`
    // (a cancelled round) commits nothing.
    std::size_t finish(std::uint32_t slot, std::uint32_t pending, std::span<const std::uint32_t> emitted) {
        if (emitted.empty()) return 0U;
        std::size_t done = commit(slot, std::span<const std::uint32_t>(&pending, 1U));
        done += commit(slot, emitted.first(emitted.size() - 1U));
        return done;
    }
    // Keep the first `consumed` tokens (a restored shorter prefix). The index is rebuilt; a device mirror uploads the
    // slot again. A slot that had dropped tokens is whole again when the kept prefix is.
    void rewind(std::uint32_t slot, std::uint32_t consumed) {
        auto& owner = live(slot);
        const bool whole = consumed <= owner.size();
        owner.truncate(std::min(consumed, owner.size()));
        if (whole) lossy_[slot] = false;
        ++stats_.rewinds;
    }
    // Rejected draft rows were never committed: the history and the index are as they were.
    void rollback(std::uint32_t slot) const { static_cast<void>(live(slot)); }

    // ---- the round ------------------------------------------------------------------------------------------------
    // One proposal per lane and the retirement. Lanes name distinct open slots; more than paged::kMaxLanes is refused.
    // The proposal of a lane is the shared statement at min(room, copy cap): what the device query writes.
    [[nodiscard]] Round propose(std::span<const Lane> lanes) {
        check_lanes(lanes);
        const auto count = static_cast<std::uint32_t>(lanes.size());
        const std::uint32_t cap = paged::copy_cap(count);
        std::vector<paged::Proposal> proposals(count);
        for (std::uint32_t lane = 0; lane < count; ++lane)
            proposals[lane] = live(lanes[lane].slot).propose(lanes[lane].pending, std::min(lanes[lane].room, cap));
        return adopt(lanes, proposals);
    }
    // The round of proposals a device query produced for the same lanes (paged::hip::query_kernel). A slot that has
    // dropped tokens proposes nothing; stop ids cut the copy; then the retirement.
    [[nodiscard]] Round adopt(std::span<const Lane> lanes, std::span<const paged::Proposal> proposals) {
        check_lanes(lanes);
        if (proposals.size() != lanes.size()) throw std::invalid_argument("paged lookup binding: proposal span");
        Round round;
        round.lanes = static_cast<std::uint32_t>(lanes.size());
        round.cap = paged::copy_cap(round.lanes);
        round.proposals.assign(proposals.begin(), proposals.end());
        for (std::uint32_t lane = 0; lane < round.lanes; ++lane) {
            auto& proposal = round.proposals[lane];
            if (lossy_[lanes[lane].slot] || proposal.match_length == 0U) proposal = paged::Proposal{};
            proposal.count = std::min({proposal.count, lanes[lane].room, round.cap});
            stop_at(proposal, lanes[lane].stops);
            stats_.proposed += proposal.count;
        }
        round.retirement = paged::retire_matched_lanes(round.proposals.data(), round.lanes);
        ++stats_.rounds;
        stats_.lane_probes += round.lanes;
        stats_.lane_hits += round.matched_count();
        return round;
    }
    // lane_room() of an open slot at this binding's verify window: the context left is the slot capacity minus the
    // committed length.
    [[nodiscard]] std::uint32_t room(std::uint32_t slot, std::uint64_t output_budget) const {
        const auto& owner = live(slot);
        return lane_room(config_.verify_rows, std::uint64_t{owner.capacity()} - owner.size(), output_budget);
    }
    // Draft tokens of a matched lane the target confirmed (receipt accounting only).
    void note_accepted(std::uint32_t tokens) noexcept { stats_.accepted += tokens; }

    // ---- images (what a device slot holds byte for byte) ------------------------------------------------------------
    [[nodiscard]] const paged::Slot& host(std::uint32_t slot) const { return live(slot); }
    [[nodiscard]] const paged::TokenArena& arena() const noexcept { return arena_; }
    [[nodiscard]] std::uint32_t consumed(std::uint32_t slot) const { return live(slot).size(); }
    [[nodiscard]] bool proposing(std::uint32_t slot) const { return at(slot) != nullptr && !lossy_[slot]; }

private:
    void check_lanes(std::span<const Lane> lanes) const {
        if (lanes.size() > paged::kMaxLanes) throw std::invalid_argument("paged lookup binding: more than 64 lanes");
        std::vector<bool> seen(config_.slots, false);
        for (const auto& lane : lanes) {
            static_cast<void>(live(lane.slot));
            if (seen[lane.slot]) throw std::invalid_argument("paged lookup binding: a slot named by two lanes");
            seen[lane.slot] = true;
        }
    }
    [[nodiscard]] std::unique_ptr<paged::Slot>& at(std::uint32_t slot) {
        if (slot >= slots_.size()) throw std::out_of_range("paged lookup binding: slot");
        return slots_[slot];
    }
    [[nodiscard]] const std::unique_ptr<paged::Slot>& at(std::uint32_t slot) const {
        if (slot >= slots_.size()) throw std::out_of_range("paged lookup binding: slot");
        return slots_[slot];
    }
    [[nodiscard]] paged::Slot& live(std::uint32_t slot) {
        auto& owner = at(slot);
        if (!owner) throw std::logic_error("paged lookup binding: slot is not open");
        return *owner;
    }
    [[nodiscard]] const paged::Slot& live(std::uint32_t slot) const {
        const auto& owner = at(slot);
        if (!owner) throw std::logic_error("paged lookup binding: slot is not open");
        return *owner;
    }

    Config config_;
    Sizing sizing_;
    paged::TokenArena arena_;
    std::vector<std::unique_ptr<paged::Slot>> slots_;
    std::vector<bool> lossy_;
    Stats stats_;
};

}  // namespace strix::lookup::paged_engine
