#pragma once

// Shortlist LM head of the block drafter: candidate geometry, the dynamic hot-rare table and the miss-free fallback
// policy. Home: shared (strix::spec::dflash::shortlist), host, backend-neutral. The device bodies that score the
// candidates and keep the top-k are src/spec/dflash/shortlist_head_kernel.hpp.
//
// EXACT: the head only proposes. The target verifier decides every emitted token, so the head a pass runs (shortlist
// or full vocabulary) never changes the output ids.
//
// Candidates of one shortlist pass:
//   static    ids [0, static_rows)
//   control   the declared control ranges             (ids >= static_rows the model always needs: template, EOS)
//   dynamic   the hot-rare table, dynamic_rows slots
// Nothing of one model is compiled in: the static and dynamic row counts, the control ranges and the miss window are
// the model's drafter policy (the family adapter supplies them); an unset Geometry or PressureConfig is refused.
// The device image is two contiguous ranges: the static ids read the target's head table in place, and the control
// rows followed by the dynamic slots are one packed tail image (tail_rows() rows, tail index = control row, or
// control_rows() + slot).
// The hot-rare table is filled from the token stream itself: every id >= static_rows outside the control ranges that
// appears in the prompt or is committed during decode takes a slot, and the device image gathers that id's head row
// into the slot before the next shortlist pass. A slot is reused by second chance (CLOCK) when the table is full.
//
// Coverage is membership of the head's candidate set, never "the id was seen": covers(id) is true for a static or
// control id, and for a rare id only while it holds a slot whose row the device image already carries. An evicted id
// or an id whose slot is still pending is not covered. A committed id that was not covered is a miss
// (rare_miss_pressure). The next pass of a lane runs the full-vocabulary head when
//   - its anchor (the lane's last committed id) was a miss, or is not covered now, or
//   - the lane's last `window` committed ids hold window_miss_trigger or more misses, or
//   - the device image is behind the table, or
//   - the lane's committed ids since its last decided pass were not reported (Head::hold_full, FallbackReason::unfed):
//     without the feed the table and the miss window do not follow the stream, so the head cannot be trusted.
// A shortlist pass therefore never follows a miss, and a rare id the lane has seen is either scored by the head or
// routed to the full head: there is no id the policy calls known while the head cannot score it.

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_SHORTLIST_HD __host__ __device__
#else
#define STRIX_SHORTLIST_HD
#endif

namespace strix::spec::dflash::shortlist {

inline constexpr std::uint32_t kNoToken = 0xffffffffU;
inline constexpr unsigned kMaxControlRanges = 4U;

struct ControlRange {
    std::uint32_t begin = 0U, end = 0U;  // ids [begin, end)
};

// Passed by value to the device bodies.
struct Geometry {
    std::uint32_t vocab = 0U;                 // the head's output vocabulary
    std::uint32_t static_rows = 0U;           // model drafter policy; 0 = unset (refused)
    std::uint32_t dynamic_rows = 0U;          // model drafter policy; 0 = unset (refused)
    ControlRange control[kMaxControlRanges]{};  // ascending, disjoint, inside [static_rows, vocab)
    unsigned control_ranges = 0U;

    [[nodiscard]] STRIX_SHORTLIST_HD constexpr bool valid() const {
        if (static_rows == 0U || dynamic_rows == 0U || vocab <= static_rows || control_ranges > kMaxControlRanges)
            return false;
        std::uint32_t floor = static_rows;
        for (unsigned i = 0U; i < control_ranges; ++i) {
            if (control[i].begin < floor || control[i].end <= control[i].begin || control[i].end > vocab) return false;
            floor = control[i].end;
        }
        // At least one rare id, or the dynamic table has nothing to hold.
        return vocab - static_rows > control_rows();
    }
    [[nodiscard]] STRIX_SHORTLIST_HD constexpr std::uint32_t control_rows() const {
        std::uint32_t rows = 0U;
        for (unsigned i = 0U; i < control_ranges; ++i) rows += control[i].end - control[i].begin;
        return rows;
    }
    [[nodiscard]] STRIX_SHORTLIST_HD constexpr bool is_control(std::uint32_t id) const {
        for (unsigned i = 0U; i < control_ranges; ++i)
            if (id >= control[i].begin && id < control[i].end) return true;
        return false;
    }
    // In the head's candidate set without the dynamic table.
    [[nodiscard]] STRIX_SHORTLIST_HD constexpr bool is_static(std::uint32_t id) const {
        return id < static_rows || is_control(id);
    }
    // Scored only through the dynamic table.
    [[nodiscard]] STRIX_SHORTLIST_HD constexpr bool is_rare(std::uint32_t id) const {
        return id >= static_rows && id < vocab && !is_control(id);
    }
    // The id of control row `index` (index < control_rows()).
    [[nodiscard]] STRIX_SHORTLIST_HD constexpr std::uint32_t control_id(std::uint32_t index) const {
        for (unsigned i = 0U; i < control_ranges; ++i) {
            const std::uint32_t rows = control[i].end - control[i].begin;
            if (index < rows) return control[i].begin + index;
            index -= rows;
        }
        return kNoToken;
    }
    // Rows of the packed tail image: [control rows | dynamic slots].
    [[nodiscard]] STRIX_SHORTLIST_HD constexpr std::uint32_t tail_rows() const {
        return control_rows() + dynamic_rows;
    }
    // Tail row of dynamic slot `slot` (slot < dynamic_rows).
    [[nodiscard]] STRIX_SHORTLIST_HD constexpr std::uint32_t tail_index(std::uint32_t slot) const {
        return control_rows() + slot;
    }
    // Candidate indices of one pass: [static | tail], two contiguous ranges.
    [[nodiscard]] STRIX_SHORTLIST_HD constexpr std::uint32_t candidates() const { return static_rows + tail_rows(); }
};

// One slot of the device image to rewrite: gather the head row of `token` into `slot` (kNoToken: empty the slot).
struct SlotUpdate {
    std::uint32_t slot, token;
};

// The dynamic hot-rare table (host owner of the slot map; the device image follows it through drain_updates).
class HotRareTable {
public:
    struct Observation {
        bool rare = false;      // the id is scored only through this table
        bool covered = true;    // the head could score the id before this observation
        bool inserted = false;  // the id took a slot now
        std::uint32_t slot = kNoToken;
        std::uint32_t evicted = kNoToken;  // the id that lost the slot
    };

    explicit HotRareTable(const Geometry& geometry)
        : geometry_(geometry), slot_of_(checked(geometry).vocab - geometry.static_rows, kNoToken),
          ids_(geometry.dynamic_rows, kNoToken), referenced_(geometry.dynamic_rows, 0U),
          dirty_(geometry.dynamic_rows, 0U) {
        dirty_slots_.reserve(geometry.dynamic_rows);
    }

    [[nodiscard]] const Geometry& geometry() const noexcept { return geometry_; }
    [[nodiscard]] std::uint32_t capacity() const noexcept { return geometry_.dynamic_rows; }
    [[nodiscard]] std::uint32_t size() const noexcept { return size_; }
    [[nodiscard]] std::uint64_t evictions() const noexcept { return evictions_; }
    // Slot -> id (kNoToken: empty), the image the device mirrors.
    [[nodiscard]] std::span<const std::uint32_t> ids() const noexcept { return ids_; }

    [[nodiscard]] std::uint32_t slot(std::uint32_t token) const noexcept {
        return geometry_.is_rare(token) ? slot_of_[token - geometry_.static_rows] : kNoToken;
    }
    // The table holds the id (its device row may still be pending).
    [[nodiscard]] bool present(std::uint32_t token) const noexcept { return slot(token) != kNoToken; }
    // The head can score the id now: static, control, or a slot the device image already carries.
    [[nodiscard]] bool covers(std::uint32_t token) const noexcept {
        if (token >= geometry_.vocab) return false;
        if (geometry_.is_static(token)) return true;
        const std::uint32_t at = slot_of_[token - geometry_.static_rows];
        return at != kNoToken && dirty_[at] == 0U;
    }
    // No slot waits for the device image.
    [[nodiscard]] bool synced() const noexcept { return dirty_slots_.empty(); }

    // One id of the prompt or of the committed stream: a present id is marked hot, a new rare id takes a slot. An id
    // outside the head's vocabulary (a prompt-only id) is never covered and takes no slot.
    Observation observe(std::uint32_t token) {
        Observation out;
        if (token >= geometry_.vocab) {
            out.covered = false;
            return out;
        }
        if (!geometry_.is_rare(token)) return out;
        out.rare = true;
        out.covered = covers(token);
        auto& at = slot_of_[token - geometry_.static_rows];
        if (at != kNoToken) {
            referenced_[at] = 1U;
            out.slot = at;
            return out;
        }
        std::uint32_t victim;
        if (size_ < capacity()) {
            victim = size_++;
        } else {
            // Second chance: a slot referenced since the hand last passed it survives one more round.
            while (referenced_[hand_] != 0U) {
                referenced_[hand_] = 0U;
                hand_ = hand_ + 1U == capacity() ? 0U : hand_ + 1U;
            }
            victim = hand_;
            hand_ = hand_ + 1U == capacity() ? 0U : hand_ + 1U;
            out.evicted = ids_[victim];
            slot_of_[out.evicted - geometry_.static_rows] = kNoToken;
            ++evictions_;
        }
        ids_[victim] = token;
        referenced_[victim] = 1U;
        at = victim;
        mark_dirty(victim);
        out.inserted = true;
        out.slot = victim;
        return out;
    }

    // The slots whose device row is behind the table, each once with its current id. The caller gathers them into
    // the device image before the next shortlist pass; the table counts them as carried from here on.
    std::size_t drain_updates(std::vector<SlotUpdate>& out) {
        const std::size_t count = dirty_slots_.size();
        for (const std::uint32_t at : dirty_slots_) {
            out.push_back({at, ids_[at]});
            dirty_[at] = 0U;
        }
        dirty_slots_.clear();
        return count;
    }

    // Forget every id (a new conversation); the device slots are emptied by the next drain.
    void clear() {
        for (std::uint32_t at = 0U; at < capacity(); ++at) {
            if (ids_[at] == kNoToken) continue;
            slot_of_[ids_[at] - geometry_.static_rows] = kNoToken;
            ids_[at] = kNoToken;
            referenced_[at] = 0U;
            mark_dirty(at);
        }
        size_ = 0U;
        hand_ = 0U;
    }

private:
    [[nodiscard]] static const Geometry& checked(const Geometry& geometry) {
        if (!geometry.valid()) throw std::invalid_argument("shortlist head: invalid candidate geometry");
        return geometry;
    }
    void mark_dirty(std::uint32_t at) {
        if (dirty_[at] != 0U) return;
        dirty_[at] = 1U;
        dirty_slots_.push_back(at);
    }

    Geometry geometry_;
    std::vector<std::uint32_t> slot_of_;  // [id - static_rows] -> slot
    std::vector<std::uint32_t> ids_;      // [slot] -> id
    std::vector<std::uint8_t> referenced_, dirty_;
    std::vector<std::uint32_t> dirty_slots_;
    std::uint32_t size_ = 0U, hand_ = 0U;
    std::uint64_t evictions_ = 0U;
};

// The miss window of a lane, from the model's drafter policy. No field has a usable default.
struct PressureConfig {
    unsigned window = 0U;               // committed ids of a lane the miss window spans (>= 1)
    unsigned window_miss_trigger = 0U;  // misses inside the window that hold the full head (>= 1)
};

// Misses of one lane's committed stream.
class RareMissPressure {
public:
    explicit RareMissPressure(PressureConfig config) : config_(config), ring_(config.window, 0U) {
        if (config.window == 0U || config.window_miss_trigger == 0U)
            throw std::invalid_argument("shortlist head: unset or invalid miss window");
    }

    // One committed id, in stream order: `covered` is the table's answer before the id was observed.
    void commit(bool covered) noexcept {
        const std::uint8_t miss = covered ? 0U : 1U;
        window_misses_ += miss;
        window_misses_ -= ring_[next_];
        ring_[next_] = miss;
        next_ = next_ + 1U == ring_.size() ? 0U : next_ + 1U;
        anchor_missed_ = miss != 0U;
        total_ += miss;
    }
    void reset() noexcept {
        ring_.assign(ring_.size(), 0U);
        next_ = 0U;
        window_misses_ = 0U;
        anchor_missed_ = false;
    }

    [[nodiscard]] bool anchor_missed() const noexcept { return anchor_missed_; }
    [[nodiscard]] unsigned window_misses() const noexcept { return window_misses_; }
    [[nodiscard]] bool window_triggered() const noexcept { return window_misses_ >= config_.window_miss_trigger; }
    [[nodiscard]] std::uint64_t rare_miss_pressure() const noexcept { return total_; }

private:
    PressureConfig config_;
    std::vector<std::uint8_t> ring_;
    std::size_t next_ = 0U;
    unsigned window_misses_ = 0U;
    bool anchor_missed_ = false;
    std::uint64_t total_ = 0U;
};

enum class HeadKind : std::uint8_t { shortlist, full };
enum class FallbackReason : std::uint8_t { none, uncovered_anchor, window_misses, unsynced_image, unfed };

struct Decision {
    HeadKind head = HeadKind::full;
    FallbackReason reason = FallbackReason::none;
};

struct Stats {
    std::uint64_t shortlist_steps = 0U, full_steps = 0U;
    std::uint64_t fallback_anchor = 0U, fallback_window = 0U, fallback_unsynced = 0U, fallback_unfed = 0U;
    std::uint64_t committed = 0U;         // ids committed after any pass
    std::uint64_t shortlist_tokens = 0U;  // ids committed after a shortlist pass
    std::uint64_t shortlist_hits = 0U;    // of those, ids the head could score
    std::uint64_t rare_miss_pressure = 0U;  // committed ids the head could not score (any pass)

    // Share of the ids committed after shortlist passes that the head could score (1 with no such id).
    [[nodiscard]] double shortlist_hit_rate() const noexcept {
        return shortlist_tokens == 0U ? 1.0
            : static_cast<double>(shortlist_hits) / static_cast<double>(shortlist_tokens);
    }
};

// One cohort's shortlist head state: a shared hot-rare table and a miss window per lane.
class Head {
public:
    Head(const Geometry& geometry, unsigned lanes, PressureConfig config)
        : table_(geometry), lanes_(lanes == 0U ? 1U : lanes, Lane{RareMissPressure(config), HeadKind::full}) {}

    [[nodiscard]] HotRareTable& table() noexcept { return table_; }
    [[nodiscard]] const HotRareTable& table() const noexcept { return table_; }
    [[nodiscard]] const Stats& stats() const noexcept { return stats_; }
    [[nodiscard]] const RareMissPressure& pressure(unsigned lane) const { return lanes_.at(lane).pressure; }
    [[nodiscard]] unsigned lanes() const noexcept { return static_cast<unsigned>(lanes_.size()); }

    // Prompt ids of a lane: every rare id takes a slot. A prompt is context, not a head outcome: no miss is counted.
    void observe_prompt(unsigned lane, std::span<const std::uint32_t> ids) {
        (void)lanes_.at(lane);
        for (const std::uint32_t id : ids) (void)table_.observe(id);
    }

    // The head of the lane's next pass, whose anchor is the lane's last committed id. The caller applies
    // table().drain_updates() to the device image first; a pending slot routes the pass to the full head.
    [[nodiscard]] Decision decide(unsigned lane, std::uint32_t anchor) {
        auto& state = lanes_.at(lane);
        Decision out{HeadKind::shortlist, FallbackReason::none};
        if (!table_.synced()) {
            out = {HeadKind::full, FallbackReason::unsynced_image};
            ++stats_.fallback_unsynced;
        } else if (state.pressure.anchor_missed() || !table_.covers(anchor)) {
            out = {HeadKind::full, FallbackReason::uncovered_anchor};
            ++stats_.fallback_anchor;
        } else if (state.pressure.window_triggered()) {
            out = {HeadKind::full, FallbackReason::window_misses};
            ++stats_.fallback_window;
        }
        state.last = out.head;
        ++(out.head == HeadKind::shortlist ? stats_.shortlist_steps : stats_.full_steps);
        return out;
    }

    // The lane's next pass runs the full head because its committed ids were not reported since its last decided
    // pass (the caller tracks the feed). Counted as a full step; the lane's later ids are not shortlist outcomes.
    Decision hold_full(unsigned lane) {
        auto& state = lanes_.at(lane);
        state.last = HeadKind::full;
        ++stats_.full_steps;
        ++stats_.fallback_unfed;
        return {HeadKind::full, FallbackReason::unfed};
    }

    // One pass over several lanes shares its head launch: the full head when any lane needs it.
    [[nodiscard]] Decision decide_cohort(std::span<const unsigned> lanes, std::span<const std::uint32_t> anchors) {
        if (lanes.size() != anchors.size() || lanes.empty())
            throw std::invalid_argument("shortlist head: cohort lanes and anchors differ");
        Decision out{HeadKind::shortlist, FallbackReason::none};
        for (std::size_t i = 0U; i < lanes.size(); ++i)
            if (const auto lane = decide(lanes[i], anchors[i]); lane.head == HeadKind::full && out.head != HeadKind::full)
                out = lane;
        if (out.head == HeadKind::full)
            for (const unsigned lane : lanes) {
                auto& state = lanes_.at(lane);
                if (state.last == HeadKind::shortlist) {  // counted as a shortlist step above: it runs the full head
                    --stats_.shortlist_steps;
                    ++stats_.full_steps;
                    state.last = HeadKind::full;
                }
            }
        return out;
    }

    // The ids the target committed for the lane after its last decided pass, in stream order (the round's accepted
    // drafts and the target's own token). Each is scored against the head as it stood, then observed.
    void commit(unsigned lane, std::span<const std::uint32_t> ids) {
        auto& state = lanes_.at(lane);
        for (const std::uint32_t id : ids) {
            const bool covered = table_.covers(id);
            state.pressure.commit(covered);
            ++stats_.committed;
            stats_.rare_miss_pressure += covered ? 0U : 1U;
            if (state.last == HeadKind::shortlist) {
                ++stats_.shortlist_tokens;
                stats_.shortlist_hits += covered ? 1U : 0U;
            }
            (void)table_.observe(id);
        }
    }

    // A lane starts a new request: its miss window is empty (the shared table keeps its ids).
    void reset_lane(unsigned lane) {
        auto& state = lanes_.at(lane);
        state.pressure.reset();
        state.last = HeadKind::full;
    }

private:
    struct Lane {
        RareMissPressure pressure;
        HeadKind last;
    };
    HotRareTable table_;
    std::vector<Lane> lanes_;
    Stats stats_;
};

}  // namespace strix::spec::dflash::shortlist

#undef STRIX_SHORTLIST_HD
