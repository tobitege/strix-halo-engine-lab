#pragma once
// End-to-end scenario of the paged KV + paged lookup engine binding, shared by the host suite
// (tests/paged_engine_binding_tests.cpp) and the HIP device fixture (tests/hip_paged_engine_binding_tests.hip).
//
// A synthetic engine drives a cohort through the session contract with no model: every lane has a scripted token
// stream S (random spans and replays of earlier spans), the target's output after position p is S[p + 1], and the KV
// rows and pooled index keys of a position are a hash of (lane, layer, position, token at that position). So a draft row
// that holds a wrong token stores wrong K / V bytes, exactly as a real verify window would, and the rollback has to
// leave no trace of it.
//
//   prefill      prompt chunks, interleaved across the lanes: append -> store -> commit -> demote -> seal
//   decode round lookup proposals -> lane retirement -> synthetic neural drafts for the lanes left -> one verify window
//                per lane (anchor + drafts): append -> store -> greedy prefix accept -> commit (rollback of the
//                rejected rows, demote, seal) -> history commit
//   cancel       a window whose rows were stored and that is then dropped whole (rollback)
//   rewind       a restored shorter prefix: pages released, a partial int8 tail page promoted, the history rebuilt
//   close        every page back to its pool
//
// The scenario checks the binding against a flat model that knows nothing of pages: per lane and layer the canonical
// BF16 bits of every committed position, the set of demoted pages as a function of the committed length, and the reader
// value each form owes for those bits. A Mirror shadows every piece of page work on a second backend (the device) and
// compares; the host suite runs without one.
#include "attn_core/paged_kv_engine_exec.hpp"
#include "strix/spec/lookup/paged_lookup_engine_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace paged_binding {

namespace pkv = strix::session::paged_kv;
namespace eng = strix::attn_core::paged_kv_engine;
namespace lk = strix::lookup::paged_engine;
namespace paged = strix::lookup::paged;

struct Params {
    pkv::Geometry geometry{3U, 2U, 32U, 8U};
    pkv::ModePolicy policy{};
    std::uint32_t lanes = 4;
    std::uint32_t context = 1536;      // positions every lane ends with
    std::uint32_t prefill = 400;       // prompt positions
    std::uint32_t chunk = 96;          // prompt chunk rows
    std::uint32_t layer_step = 1;      // layers exercised: 0, layer_step, ...
    std::uint32_t cancel_every = 0;    // every n-th window of a lane is cancelled after its rows were stored (0: never)
    std::uint32_t check_every = 1;     // every n-th round compares the rows a round can have touched (0: never)
    std::uint32_t full_check_every = 0;  // every n-th round compares every committed row (0: only at the checkpoints)
    bool lookup = true;
    std::uint32_t seed = 1;
    // One-shot per lane: once the lane has consumed `first` positions it is rewound to `second` (prefill <= second).
    std::vector<std::pair<std::uint32_t, std::uint32_t>> rewinds;
};

struct LaneTokens {
    std::uint32_t slot = 0;
    std::vector<std::uint32_t> tokens;
};

// A second backend that repeats the scenario's page work and compares itself with the host.
struct Mirror {
    virtual ~Mirror() = default;
    virtual void store(std::uint32_t /*slot*/, std::uint32_t /*layer*/, eng::Rows /*rows*/,
        std::span<const std::uint16_t> /*k*/, std::span<const std::uint16_t> /*v*/) {}
    virtual void seal(std::uint32_t /*slot*/, std::uint32_t /*layer*/, pkv::BlockRange /*blocks*/,
        std::span<const std::uint16_t> /*keys*/) {}
    virtual void demote(const pkv::PageMove& /*move*/) {}
    virtual void promote(const pkv::PageMove& /*move*/) {}
    virtual void gathered(std::uint32_t /*slot*/, std::uint32_t /*layer*/, eng::Rows /*rows*/,
        std::span<const float> /*k*/, std::span<const float> /*v*/) {}
    virtual void lookup_upload(std::uint32_t /*slot*/) {}
    virtual void lookup_commit(std::span<const LaneTokens> /*lanes*/) {}
    virtual void lookup_round(std::span<const lk::Lane> /*lanes*/, std::span<const paged::Proposal> /*host*/) {}
    virtual void checkpoint(const char* /*what*/) {}
};

struct Result {
    std::vector<std::vector<std::uint32_t>> emitted;  // per lane: the tokens the target emitted after the prompt
    std::uint64_t digest = 0;                         // reader values and sealed keys of every lane at the end
    std::uint64_t rounds = 0, windows = 0, cancelled = 0;
    std::uint64_t neural_lane_rounds = 0, lookup_lane_rounds = 0;
    std::uint64_t drafted = 0, accepted = 0, rejected_rows = 0, lookup_accepted = 0;
    std::uint64_t demotions = 0, promotions = 0, rewinds = 0, sealed_blocks = 0;
    unsigned status = 0;
    int failures = 0;
};

[[nodiscard]] inline std::uint64_t mix(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31U);
}
[[nodiscard]] inline std::uint64_t mix(std::uint64_t a, std::uint64_t b) noexcept { return mix(a ^ mix(b)); }

class Scenario {
public:
    explicit Scenario(const Params& params, Mirror* mirror = nullptr)
        : p_(params), mirror_(mirror), kv_(kv_config(params)),
          primary_(kv_.primary_arena_bytes(), std::uint8_t{0x5aU}), middle_(kv_.middle_arena_bytes(), std::uint8_t{0x5aU}) {
        if (p_.lookup) lookup_.emplace(lk::Config{p_.lanes, p_.context, verify_rows(p_.lanes)});
        for (std::uint32_t layer = 0; layer < p_.geometry.layers; layer += p_.layer_step) layers_.push_back(layer);
        lanes_.resize(p_.lanes);
        for (std::uint32_t lane = 0; lane < p_.lanes; ++lane) build_stream(lane);
        result_.emitted.resize(p_.lanes);
    }

    // A mirror reads the scenario's adapters and arenas, so it is attached after both exist (before run()).
    void attach(Mirror* mirror) noexcept { mirror_ = mirror; }
    [[nodiscard]] const Params& params() const noexcept { return p_; }
    [[nodiscard]] const eng::PagedKvEngineAdapter& kv() const noexcept { return kv_; }
    [[nodiscard]] const lk::PagedLookupEngineAdapter* lookup() const noexcept { return lookup_ ? &*lookup_ : nullptr; }
    [[nodiscard]] eng::Arenas host_arenas() noexcept { return {primary_.data(), middle_.data()}; }
    [[nodiscard]] std::span<const std::uint8_t> host_primary() const noexcept { return primary_; }
    [[nodiscard]] std::span<const std::uint8_t> host_middle() const noexcept { return middle_; }
    [[nodiscard]] unsigned host_status() const noexcept { return result_.status; }
    [[nodiscard]] std::span<const std::uint32_t> layers() const noexcept { return layers_; }
    // Lanes are not in slot order.
    [[nodiscard]] std::uint32_t slot_of(std::uint32_t lane) const noexcept { return p_.lanes - 1U - lane; }
    // Verify window of a cohort width: 16 rows (15 drafts) up to 4 lanes, 8 beyond.
    [[nodiscard]] static constexpr std::uint32_t verify_rows(std::uint32_t lanes) noexcept { return lanes <= 4U ? 16U : 8U; }

    Result run() {
        for (std::uint32_t lane = 0; lane < p_.lanes; ++lane) {
            kv_.open(slot_of(lane));
            if (lookup_) lookup_->open(slot_of(lane));
            check(kv_.length(slot_of(lane)) == 0U && kv_.committed(slot_of(lane)) == 0U, "an opened slot is empty");
        }
        prefill();
        checkpoint("after the prompt");
        while (decode_round()) {
            ++result_.rounds;
            const bool full = p_.full_check_every != 0U && result_.rounds % p_.full_check_every == 0U;
            if (!full && (p_.check_every == 0U || result_.rounds % p_.check_every != 0U)) continue;
            for (std::uint32_t lane = 0; lane < p_.lanes; ++lane) verify_lane(lane, full);
        }
        checkpoint("at the end");
        for (std::uint32_t lane = 0; lane < p_.lanes; ++lane) {
            check(lanes_[lane].consumed == p_.context && kv_.committed(slot_of(lane)) == p_.context, "every lane ends at the context");
            digest_lane(lane);
        }
        for (std::uint32_t lane = 0; lane < p_.lanes; ++lane) {
            kv_.close(slot_of(lane));
            if (lookup_) lookup_->close(slot_of(lane));
        }
        if (const auto* pool = kv_.uniform_pool()) check(pool->used_pages() == 0U, "close returned every page");
        if (const auto* pool = kv_.hybrid_pool()) check(pool->used_pages().total() == 0U, "close returned every page of both arenas");
        if (lookup_) check(lookup_->arena().used_pages() == 0U, "close returned every token page");
        return result_;
    }

    void check(bool condition, const char* what) {
        if (condition) return;
        ++result_.failures;
        if (result_.failures <= 20) std::fprintf(stderr, "FAIL [%s%s]: %s\n", std::string(pkv::mode_name(p_.policy.mode)).c_str(),
            p_.lookup ? ", lookup" : "", what);
    }

private:
    struct LaneState {
        std::vector<std::uint32_t> stream;             // S[0 .. context]
        std::uint32_t consumed = 0;                    // committed positions; pending = stream[consumed]
        std::uint32_t windows = 0;
        std::uint32_t model_demoted_end = 0;           // flat model of the hybrid frontier
        std::vector<bool> rewound;                     // per Params::rewinds entry
        std::vector<std::vector<std::uint16_t>> k, v;  // [exercised layer][position][kv head][feature] canonical bits
    };

    static eng::Config kv_config(const Params& params) {
        eng::Config config;
        config.geometry = params.geometry;
        config.policy = params.policy;
        config.slots = params.lanes;
        config.max_slot_tokens = params.context;
        config.step_tokens = std::max(params.chunk, verify_rows(1U));
        return config;
    }
    [[nodiscard]] std::size_t row_elements() const noexcept {
        return std::size_t{p_.geometry.kv_heads} * p_.geometry.head_dim;
    }

    void build_stream(std::uint32_t lane) {
        auto& state = lanes_[lane];
        std::mt19937 random(p_.seed * 977U + lane * 131U + 7U);
        auto& s = state.stream;
        while (s.size() < std::size_t{p_.context} + 1U) {
            if (s.size() > 80U && random() % 3U != 0U) {
                const std::size_t from = random() % (s.size() - 40U);
                const std::size_t length = 12U + random() % 48U;
                for (std::size_t i = 0; i < length; ++i) s.push_back(s[from + i]);  // from + i < size: may overlap itself
            } else {
                const std::size_t length = 8U + random() % 24U;
                for (std::size_t i = 0; i < length; ++i) s.push_back(static_cast<std::uint32_t>(random() % 5000U));
            }
        }
        s.resize(std::size_t{p_.context} + 1U);
        state.rewound.assign(p_.rewinds.size(), false);
        state.model_demoted_end = pkv::hybrid(p_.policy.mode) ? p_.policy.hybrid.sink_pages : 0U;
        state.k.assign(layers_.size(), std::vector<std::uint16_t>(std::size_t{p_.context} * row_elements()));
        state.v = state.k;
    }

    // Canonical BF16 bits of one (position, kv head) row of a lane and layer, for the token the row holds.
    void row_bits(std::uint32_t lane, std::uint32_t layer, std::uint32_t plane, std::uint32_t position, std::uint32_t token,
        std::uint16_t* out) const {
        constexpr float kAmplitude[5] = {1.0F, 2.0e-5F, 3.0e3F, 1.0e-3F, 40.0F};
        const float amplitude = kAmplitude[(position / 7U + plane) % 5U];
        const std::uint64_t base = mix(mix(mix(p_.seed, lane), (std::uint64_t{layer} << 1U) | plane),
            (std::uint64_t{position} << 32U) | token);
        for (std::size_t e = 0; e < row_elements(); ++e) {
            const std::uint64_t h = mix(base, e);
            const float unit = static_cast<float>(h >> 40U) * (1.0F / 8388608.0F) - 1.0F;  // [-1, 1)
            out[e] = strix::numeric::bf16_bits::float_to_bf16(unit * amplitude);
        }
    }
    [[nodiscard]] std::uint16_t key_bits(std::uint32_t lane, std::uint32_t layer, std::uint32_t block, std::uint32_t element) const {
        const auto& s = lanes_[lane].stream;
        const std::uint64_t tokens = (std::uint64_t{s[block * 4U]} << 48U) ^ (std::uint64_t{s[block * 4U + 1U]} << 32U) ^
                                     (std::uint64_t{s[block * 4U + 2U]} << 16U) ^ s[block * 4U + 3U];
        return static_cast<std::uint16_t>(mix(mix(mix(p_.seed ^ 0x6b6579ULL, lane), (std::uint64_t{layer} << 32U) | block),
            tokens ^ (std::uint64_t{element} << 40U)));
    }

    [[nodiscard]] eng::Target target(std::uint32_t slot, std::uint32_t layer, std::uint32_t demoted_end) {
        return {host_arenas(), kv_.view(slot).page_table.data(), layer, demoted_end};
    }

    // Store rows [rows.first, rows.end()) of a lane holding `tokens` on every exercised layer.
    void store(std::uint32_t lane, eng::Rows rows, std::span<const std::uint32_t> tokens) {
        const std::uint32_t slot = slot_of(lane);
        std::vector<std::uint16_t> k(rows.count * row_elements()), v(k.size());
        for (const std::uint32_t layer : layers_) {
            for (std::uint32_t r = 0; r < rows.count; ++r) {
                row_bits(lane, layer, 0U, rows.first + r, tokens[r], k.data() + r * row_elements());
                row_bits(lane, layer, 1U, rows.first + r, tokens[r], v.data() + r * row_elements());
            }
            const unsigned status = eng::store_rows_reference(kv_, target(slot, layer, kv_.view(slot).demoted_end), rows,
                k.data(), v.data());
            check((status & strix::attn_core::paged_kv_block_tiled::kStatusPageKind) == 0U, "a store addressed a BF16 page");
            result_.status |= status;
            if (mirror_) mirror_->store(slot, layer, rows, k, v);
        }
    }

    // The page work of a commit that moved the lane's committed length from `before` to `after`, and the flat model.
    void apply_commit(std::uint32_t lane, const eng::Commit& commit, std::uint32_t before, std::uint32_t after) {
        const std::uint32_t slot = slot_of(lane);
        auto& state = lanes_[lane];
        // 1. The demotions (and the flat model of the frontier).
        if (kv_.is_hybrid()) {
            const auto wanted = static_cast<std::uint32_t>(pkv::demote_target(p_.policy.hybrid, after));
            const std::uint32_t model_end = std::max(state.model_demoted_end, wanted);
            check(commit.deferred == 0U && commit.demotions.size() == model_end - state.model_demoted_end,
                "a commit demotes exactly the pages the recent window moved past");
            for (std::size_t i = 0; i < commit.demotions.size(); ++i) {
                const auto& move = commit.demotions[i];
                check(move.logical_page == state.model_demoted_end + i && move.live_tokens == pkv::kPageTokens,
                    "demotions are whole pages in position order");
                result_.status |= eng::demote_page_reference(kv_, host_arenas(), move);
                if (mirror_) mirror_->demote(move);
            }
            state.model_demoted_end = model_end;
            result_.demotions += commit.demotions.size();
        } else {
            check(commit.demotions.empty() && commit.deferred == 0U, "a uniform mode never demotes");
        }
        // 2. The seal, through the slot's view after the commit.
        check(commit.seal.first == before / 4U && commit.seal.end == after / 4U, "a commit seals exactly the blocks it completed");
        std::vector<std::uint16_t> keys(std::size_t{commit.seal.count()} * p_.geometry.index_elements);
        for (std::size_t i = 0; i < layers_.size(); ++i) {
            const std::uint32_t layer = layers_[i];
            for (std::uint32_t b = 0; b < commit.seal.count(); ++b)
                for (std::uint32_t e = 0; e < p_.geometry.index_elements; ++e)
                    keys[std::size_t{b} * p_.geometry.index_elements + e] = key_bits(lane, layer, commit.seal.first + b, e);
            eng::seal_index_reference(kv_, target(slot, layer, kv_.view(slot).demoted_end), commit.seal, keys.data());
            if (mirror_) mirror_->seal(slot, layer, commit.seal, keys);
            // The canonical bits of the rows that are now committed (their tokens are the stream's).
            for (std::uint32_t position = before; position < after; ++position) {
                row_bits(lane, layer, 0U, position, state.stream[position], state.k[i].data() + position * row_elements());
                row_bits(lane, layer, 1U, position, state.stream[position], state.v[i].data() + position * row_elements());
            }
        }
        result_.sealed_blocks += commit.seal.count();
        const auto view = kv_.view(slot);
        check(view.length == after && view.committed == after && view.sealed_blocks == after / 4U &&
              view.demoted_end == state.model_demoted_end, "the slot state after a commit");
    }

    void prefill() {
        std::vector<std::uint32_t> done(p_.lanes, 0U);
        bool more = true;
        while (more) {
            more = false;
            for (std::uint32_t lane = 0; lane < p_.lanes; ++lane) {
                if (done[lane] == p_.prefill) continue;
                const std::uint32_t slot = slot_of(lane);
                const std::uint32_t rows = std::min(p_.chunk, p_.prefill - done[lane]);
                const auto appended = kv_.append(slot, rows);
                if (!appended) {
                    check(false, "a provisioned prompt chunk was refused");
                    return;
                }
                const std::span<const std::uint32_t> tokens(lanes_[lane].stream.data() + done[lane], rows);
                store(lane, *appended, tokens);
                apply_commit(lane, kv_.commit(slot, done[lane] + rows), done[lane], done[lane] + rows);
                if (lookup_) check(lookup_->commit(slot, tokens) == rows, "the prompt enters the lookup history");
                done[lane] += rows;
                more = more || done[lane] != p_.prefill;
            }
        }
        for (std::uint32_t lane = 0; lane < p_.lanes; ++lane) {
            lanes_[lane].consumed = p_.prefill;
            if (lookup_ && mirror_) mirror_->lookup_upload(slot_of(lane));
        }
    }

    // The synthetic neural drafter of a lane at its frontier: the stream's tokens with an error at hashed depths.
    [[nodiscard]] std::vector<std::uint32_t> neural_draft(std::uint32_t lane, std::uint32_t room) const {
        const auto& state = lanes_[lane];
        std::vector<std::uint32_t> draft(std::min(room, 7U));
        for (std::uint32_t j = 0; j < draft.size(); ++j) {
            const std::uint32_t truth = state.stream[state.consumed + 1U + j];
            const bool wrong = mix(mix(p_.seed ^ 0x6e6eULL, lane), state.consumed + j) % 5U == 0U;
            draft[j] = wrong ? truth + 1U : truth;
        }
        return draft;
    }

    bool decode_round() {
        std::vector<std::uint32_t> active;
        for (std::uint32_t lane = 0; lane < p_.lanes; ++lane)
            if (lanes_[lane].consumed < p_.context) active.push_back(lane);
        if (active.empty()) return false;
        const auto width = static_cast<std::uint32_t>(active.size());
        const std::uint32_t window = verify_rows(width);

        // Lookup first: its proposals retire lanes from the neural drafter's batch.
        std::vector<lk::Lane> lookup_lanes(width);
        for (std::uint32_t i = 0; i < width; ++i) {
            const auto& state = lanes_[active[i]];
            lookup_lanes[i] = {slot_of(active[i]), state.stream[state.consumed],
                lk::lane_room(window, std::uint64_t{p_.context} - state.consumed, ~std::uint64_t{0}), {}};
        }
        std::vector<std::vector<std::uint32_t>> drafts(width);
        std::vector<std::uint8_t> sources(width, 0U);
        std::uint64_t matched = 0;
        if (lookup_) {
            const lk::Round round = lookup_->propose(lookup_lanes);
            if (mirror_) mirror_->lookup_round(lookup_lanes, round.proposals);
            check(round.retirement.valid() && round.lanes == width && round.cap == paged::copy_cap(width), "the round of a cohort");
            check((round.retirement.matched | round.neural_mask()) == (width >= 64U ? ~std::uint64_t{0} : (std::uint64_t{1} << width) - 1U) &&
                  (round.retirement.matched & round.neural_mask()) == 0U, "matched and neural lanes partition the round");
            std::uint32_t previous = 0;
            for (std::size_t n = 0; n < round.neural().size(); ++n) {
                const std::uint32_t i = round.neural()[n];
                check(i < width && (n == 0U || i > previous) && !round.matched(i) && round.draft(i).empty(), "neural lanes ascend and carry no proposal");
                previous = i;
                drafts[i] = neural_draft(active[i], lookup_lanes[i].room);
                ++sources[i];
            }
            check(round.compact<lk::Lane>(lookup_lanes).size() == round.neural().size(), "the neural batch is the compacted lanes");
            for (std::uint32_t i = 0; i < width; ++i) {
                if (!round.matched(i)) continue;
                const auto draft = round.draft(i);
                check(!draft.empty() && draft.size() == std::min({lookup_lanes[i].room, round.cap}), "a matched lane carries a full proposal");
                drafts[i].assign(draft.begin(), draft.end());
                ++sources[i];
            }
            matched = round.retirement.matched;
            result_.lookup_lane_rounds += round.matched_count();
            result_.neural_lane_rounds += round.neural().size();
        } else {
            for (std::uint32_t i = 0; i < width; ++i) {
                drafts[i] = neural_draft(active[i], lookup_lanes[i].room);
                ++sources[i];
            }
            result_.neural_lane_rounds += width;
        }
        for (std::uint32_t i = 0; i < width; ++i) check(sources[i] == 1U, "every lane drafts from exactly one source");

        // One verify window per lane: anchor + drafts.
        std::vector<LaneTokens> history;
        for (std::uint32_t i = 0; i < width; ++i) {
            const std::uint32_t lane = active[i], slot = slot_of(lane);
            auto& state = lanes_[lane];
            const std::uint32_t consumed = state.consumed;
            const auto drafted = static_cast<std::uint32_t>(drafts[i].size());
            check(drafted + 1U <= window && consumed + drafted + 1U <= p_.context, "a window fits its rows and the context");
            std::vector<std::uint32_t> rows_tokens{state.stream[consumed]};
            rows_tokens.insert(rows_tokens.end(), drafts[i].begin(), drafts[i].end());
            const auto before = kv_.view(slot);
            const auto appended = kv_.append(slot, drafted + 1U);
            if (!appended) {
                check(false, "a provisioned verify window was refused");
                return false;
            }
            check(appended->first == consumed && kv_.tentative(slot) == drafted + 1U, "a window appends at the frontier");
            store(lane, *appended, rows_tokens);
            ++state.windows;
            ++result_.windows;
            result_.drafted += drafted;
            if (p_.cancel_every != 0U && state.windows % p_.cancel_every == 0U) {
                // The step is cancelled after its rows were stored: nothing of it remains.
                kv_.rollback(slot);
                if (lookup_) lookup_->rollback(slot);
                const auto after = kv_.view(slot);
                check(after.length == before.length && after.committed == before.committed && after.sealed_blocks == before.sealed_blocks &&
                      after.demoted_end == before.demoted_end, "a cancelled window changes no slot state");
                ++result_.cancelled;
                result_.rejected_rows += drafted + 1U;
                continue;
            }
            std::uint32_t accepted = 0;  // greedy prefix: draft j is right when it equals the target's output after row j
            while (accepted < drafted && drafts[i][accepted] == state.stream[consumed + 1U + accepted]) ++accepted;
            const std::uint32_t keep = accepted + 1U;
            const eng::Commit commit = kv_.commit(slot, consumed + keep);
            check(commit.rejected == drafted - accepted, "a commit drops exactly the rejected rows");
            apply_commit(lane, commit, consumed, consumed + keep);
            const std::span<const std::uint32_t> emitted(state.stream.data() + consumed + 1U, keep);
            result_.emitted[lane].insert(result_.emitted[lane].end(), emitted.begin(), emitted.end());
            if (lookup_) {
                check(lookup_->finish(slot, state.stream[consumed], emitted) == keep, "the consumed tokens enter the history");
                check(lookup_->consumed(slot) == consumed + keep, "the history length is the committed length");
                history.push_back({slot, std::vector<std::uint32_t>(state.stream.begin() + consumed, state.stream.begin() + consumed + keep)});
                if (((matched >> i) & 1U) != 0U) {
                    lookup_->note_accepted(accepted);
                    result_.lookup_accepted += accepted;
                }
            }
            state.consumed = consumed + keep;
            result_.accepted += accepted;
            result_.rejected_rows += drafted - accepted;
        }
        if (mirror_ && !history.empty()) mirror_->lookup_commit(history);

        for (std::uint32_t lane = 0; lane < p_.lanes; ++lane)
            for (std::size_t r = 0; r < p_.rewinds.size(); ++r)
                if (!lanes_[lane].rewound[r] && lanes_[lane].consumed >= p_.rewinds[r].first) {
                    lanes_[lane].rewound[r] = true;
                    rewind(lane, p_.rewinds[r].second);
                }
        return true;
    }

    void rewind(std::uint32_t lane, std::uint32_t length) {
        const std::uint32_t slot = slot_of(lane);
        auto& state = lanes_[lane];
        verify_lane(lane, true);
        check(!kv_.rewind_blocked(slot, length), "a provisioned rewind is never blocked");
        const eng::Rewind rewound = kv_.rewind(slot, length);
        check(rewound.below_committed && rewound.dropped == state.consumed - length, "a rewind drops the positions past the new end");
        bool promotes = false;
        if (kv_.is_hybrid()) {
            // The flat model of the frontier (the rule of strix/session/paged_kv_hybrid_pool.hpp, restated).
            const std::uint32_t sink = p_.policy.hybrid.sink_pages;
            const auto keep = static_cast<std::uint32_t>(pkv::pages_for(length));
            const bool partial = length % pkv::kPageTokens != 0U;
            if (state.model_demoted_end != sink && keep <= state.model_demoted_end && (keep != state.model_demoted_end || partial)) {
                promotes = partial && keep > sink;
                state.model_demoted_end = promotes ? keep - 1U : std::max(sink, keep);
            }
        }
        check(rewound.promotion.has_value() == promotes, "a rewind promotes exactly a partial int8 tail page");
        if (rewound.promotion) {
            const auto& move = *rewound.promotion;
            check(move.logical_page == length / pkv::kPageTokens && move.live_tokens == length % pkv::kPageTokens, "the promoted page is the tail");
            eng::promote_page_reference(kv_, host_arenas(), move);
            if (mirror_) mirror_->promote(move);
            // The promoted rows hold BF16 of the int8 reader value from now on.
            for (std::size_t i = 0; i < layers_.size(); ++i)
                for (std::uint32_t position = move.logical_page * pkv::kPageTokens; position < length; ++position)
                    for (std::uint32_t head = 0; head < p_.geometry.kv_heads; ++head) {
                        requantize(state.k[i].data() + (std::size_t{position} * p_.geometry.kv_heads + head) * p_.geometry.head_dim);
                        requantize(state.v[i].data() + (std::size_t{position} * p_.geometry.kv_heads + head) * p_.geometry.head_dim);
                    }
            ++result_.promotions;
        }
        const auto view = kv_.view(slot);
        check(view.length == length && view.committed == length && view.sealed_blocks == length / 4U &&
              view.demoted_end == state.model_demoted_end && view.page_table.size() == pkv::pages_for(length),
            "the slot state after a rewind");
        if (lookup_) {
            lookup_->rewind(slot, length);
            check(lookup_->consumed(slot) == length && lookup_->proposing(slot), "the history is the kept prefix");
            if (mirror_) mirror_->lookup_upload(slot);
        }
        state.consumed = length;
        result_.emitted[lane].resize(length - p_.prefill);
        ++result_.rewinds;
        verify_lane(lane, true);
    }

    // ---- flat model of the reader values ----------------------------------------------------------------------------
    // The int8 reader values of one canonical (position, kv head) row, by the kv-int8-tok-v1 definition.
    void int8_values(const std::uint16_t* bits, float* out) const {
        float amax = 0.0F;
        for (std::uint32_t f = 0; f < p_.geometry.head_dim; ++f)
            amax = std::max(amax, std::fabs(strix::numeric::bf16_bits::bf16_to_float(bits[f])));
        const float scale = amax / 127.0F;
        for (std::uint32_t f = 0; f < p_.geometry.head_dim; ++f) {
            int code = 0;  // an integer code: a -0.0 quotient is code 0 and reads back as +0.0
            if (scale > 0.0F)
                code = static_cast<int>(std::clamp(std::rint(strix::numeric::bf16_bits::bf16_to_float(bits[f]) / scale), -127.0F, 127.0F));
            out[f] = static_cast<float>(code) * scale;
        }
    }
    void requantize(std::uint16_t* bits) const {
        std::vector<float> values(p_.geometry.head_dim);
        int8_values(bits, values.data());
        for (std::uint32_t f = 0; f < p_.geometry.head_dim; ++f) bits[f] = strix::numeric::bf16_bits::float_to_bf16(values[f]);
    }
    void expected_row(std::uint32_t lane, std::uint32_t position, std::uint32_t plane, const std::uint16_t* bits, float* out) const {
        const bool middle = kv_.is_hybrid() && position / pkv::kPageTokens >= p_.policy.hybrid.sink_pages &&
                            position / pkv::kPageTokens < lanes_[lane].model_demoted_end;
        if (p_.policy.mode == pkv::Mode::turbo_int8 || middle) return int8_values(bits, out);
        for (std::uint32_t f = 0; f < p_.geometry.head_dim; ++f) {
            const float value = strix::numeric::bf16_bits::bf16_to_float(bits[f]);
            out[f] = p_.policy.mode == pkv::Mode::fast_f16v && plane == 1U
                ? strix::numeric::f16_bits::f16_bits_to_f32(strix::numeric::f16_bits::f32_to_f16_bits(value)) : value;
        }
    }

    // Compare the reader values of committed rows [first, end) of a lane with the flat model on every exercised layer.
    void verify_rows_range(std::uint32_t lane, std::uint32_t first, std::uint32_t end) {
        if (first >= end) return;
        const std::uint32_t slot = slot_of(lane);
        const eng::Rows rows{first, end - first};
        std::vector<float> k(rows.count * row_elements()), v(k.size()), want_k(k.size()), want_v(k.size());
        for (std::size_t i = 0; i < layers_.size(); ++i) {
            eng::gather_rows_reference(kv_, target(slot, layers_[i], kv_.view(slot).demoted_end), rows, k.data(), v.data());
            for (std::uint32_t r = 0; r < rows.count; ++r)
                for (std::uint32_t head = 0; head < p_.geometry.kv_heads; ++head) {
                    const std::size_t at = (std::size_t{first + r} * p_.geometry.kv_heads + head) * p_.geometry.head_dim;
                    const std::size_t to = (std::size_t{r} * p_.geometry.kv_heads + head) * p_.geometry.head_dim;
                    expected_row(lane, first + r, 0U, lanes_[lane].k[i].data() + at, want_k.data() + to);
                    expected_row(lane, first + r, 1U, lanes_[lane].v[i].data() + at, want_v.data() + to);
                }
            check(std::memcmp(k.data(), want_k.data(), k.size() * sizeof(float)) == 0, "gathered K values equal the flat model bit for bit");
            check(std::memcmp(v.data(), want_v.data(), v.size() * sizeof(float)) == 0, "gathered V values equal the flat model bit for bit");
            if (mirror_) mirror_->gathered(slot, layers_[i], rows, k, v);
        }
    }
    // Every committed row and every sealed key (full), or the rows a round can have touched: the sink page, the pages
    // around the demotion frontier and the tail.
    void verify_lane(std::uint32_t lane, bool full) {
        const std::uint32_t slot = slot_of(lane);
        const auto view = kv_.view(slot);
        const std::uint32_t committed = view.committed;
        check(view.length == committed && committed == lanes_[lane].consumed, "between rounds a slot holds committed rows only");
        if (full) {
            verify_rows_range(lane, 0U, committed);
            for (const std::uint32_t layer : layers_)
                for (std::uint32_t block = 0; block < view.sealed_blocks; ++block)
                    for (std::uint32_t e = 0; e < p_.geometry.index_elements; ++e)
                        if (eng::load_index_bits(kv_, target(slot, layer, view.demoted_end), block, e) != key_bits(lane, layer, block, e)) {
                            check(false, "a sealed key equals the key the commit wrote");
                            return;
                        }
            return;
        }
        const std::uint32_t page = pkv::kPageTokens;
        verify_rows_range(lane, 0U, std::min(committed, page));
        const std::uint32_t frontier = view.demoted_end * page;
        verify_rows_range(lane, frontier > page ? frontier - page : 0U, std::min(committed, frontier + page));
        verify_rows_range(lane, committed > 2U * page ? committed - 2U * page : 0U, committed);
    }

    void checkpoint(const char* what) {
        for (std::uint32_t lane = 0; lane < p_.lanes; ++lane) verify_lane(lane, true);
        if (mirror_) mirror_->checkpoint(what);
    }

    // FNV-1a over the reader values and sealed keys of a lane: equal between two runs that committed the same stream
    // through the same rewinds, whatever their rounds were.
    void digest_lane(std::uint32_t lane) {
        const std::uint32_t slot = slot_of(lane);
        const auto view = kv_.view(slot);
        const auto fold = [this](const void* data, std::size_t bytes) {
            const auto* p = static_cast<const std::uint8_t*>(data);
            for (std::size_t i = 0; i < bytes; ++i) digest_ = (digest_ ^ p[i]) * 0x100000001b3ULL;
        };
        const eng::Rows rows{0U, view.committed};
        std::vector<float> k(rows.count * row_elements()), v(k.size());
        for (const std::uint32_t layer : layers_) {
            eng::gather_rows_reference(kv_, target(slot, layer, view.demoted_end), rows, k.data(), v.data());
            fold(k.data(), k.size() * sizeof(float));
            fold(v.data(), v.size() * sizeof(float));
            for (std::uint32_t block = 0; block < view.sealed_blocks; ++block)
                for (std::uint32_t e = 0; e < p_.geometry.index_elements; ++e) {
                    const std::uint16_t bits = eng::load_index_bits(kv_, target(slot, layer, view.demoted_end), block, e);
                    fold(&bits, sizeof(bits));
                }
        }
        fold(&view.demoted_end, sizeof(view.demoted_end));
        result_.digest = digest_;
    }

    Params p_;
    Mirror* mirror_ = nullptr;
    eng::PagedKvEngineAdapter kv_;
    std::optional<lk::PagedLookupEngineAdapter> lookup_;
    std::vector<std::uint8_t> primary_, middle_;
    std::vector<std::uint32_t> layers_;
    std::vector<LaneState> lanes_;
    Result result_;
    std::uint64_t digest_ = 0xcbf29ce484222325ULL;
};

}  // namespace paged_binding
