#pragma once

#include "serve/speculative_round.hpp"
#include "spec/verify/resident_block_pass.hpp"
#include "strix/engine_profile.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"
#include "strix/serve/round_chain.hpp"
#include "strix/spec/lane/block_batch.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::serve {

// Owns the model drafter weights and the round job/reply buffers. Each
// admitted slot owns its draft KV frontier and borrows committed target taps.
// The singleton selector retains the scalar drafter state and entry points.
template <class Binding>
class RoundProposer final : public FixedKvLaneBinding, private SpeculativeRoundDraft {
    using Decoder = typename Binding::Decoder;
    using DSpark = typename Binding::DSpark;
    using DFlash = typename Binding::DFlash;
    using DFlashTarget = typename Binding::DFlashTarget;

    struct AdmittedSlot {
        bool sidecar = false;
        bool block = false;
    };
public:
    // dspark / dflash: the resolved sidecar file / block drafter directory (empty: not bound; at least one is set).
    RoundProposer(Decoder& decoder, unsigned positions, const std::string& dspark,
                         const std::string& dflash, bool block_wins_ties, profile::Name tier, unsigned lane_slots,
                         bool mixed_dspark, bool mixed_dflash, bool served_block, bool cohort_forward,
                         const profile::Lookup& draft_env = {}, spec::AdaptiveDraftPolicy adaptive_draft = {})
        : decoder_(decoder), positions_(positions), resident_lanes_(lane_slots), admitted_(cohort_forward ? lane_slots : 0U),
          block_offer_by_slot_(mixed_dflash ? lane_slots : 0U, kNoOffer),
          price_round_drafts_(serve::cohort_schedule_calibration_enabled(tier == profile::Name::standard) &&
                              serve::mixed_row_cost_enabled()),
          block_wins_ties_(block_wins_ties), mixed_dspark_(mixed_dspark), mixed_dflash_(mixed_dflash),
          tier_(tier), served_block_(served_block), adaptive_draft_(std::move(adaptive_draft)) {
        const auto cohort_rows = cohort_forward ? exec::kCohortTableMaxRows : 0U;
        if (!dspark.empty())
            dspark_.emplace(decoder, positions, dspark, mixed_dspark ? lane_slots : 1U, cohort_rows);
        const auto plan = decoder_.configured_wide_verify();
        const auto wide_lanes = cohort_forward && mixed_dflash
            ? plan.reserve(0U, lane_slots, WideVerifyPlan::lane_rows) / WideVerifyPlan::lane_rows : 0U;
        if (!dflash.empty())
            dflash_.emplace(DFlashTarget{decoder}, dflash, tier, typename Binding::BlockSplit{},
                            mixed_dflash ? lane_slots : 1U, cohort_rows, wide_lanes, draft_env);
        if (!dspark_ && !dflash_) throw std::invalid_argument("served lane binding: no drafter");
        const bool block_round = mixed_dflash_ && dflash_ && dflash_->batches_lane_drafts();
        if (block_round && wide_lanes != 0U)
            wide_round_ = dflash_->bind_wide_verify(wide_lanes);
        if ((block_round && (!mixed_dspark_ || cohort_forward)) ||
            (serve::resident_round_inputs_enabled() && (block_round || (mixed_dspark_ && dspark_))))
            decoder_.bind_speculative_round(this);
        // STRIX_SERVE_ROUND_CHAIN: only a managed cohort has the scheduler boundary the chain removes.
#if defined(__HIPCC__)
        constexpr bool chain_backend = false;  // the HIP full-step program keeps one host-fed binding per width
#else
        constexpr bool chain_backend = true;
#endif
        round_chain_ = RoundChainGate(RoundChain::requested() && !admitted_.empty() && block_round, tier_, wide_round_,
                                      FixedServeDepth::setting_band(FixedServeDepth::setting()),
                                      RoundChain::settle_rounds, chain_backend);
        if (RoundChain::requested())
            std::fprintf(stderr, "%s managed=%d block_round=%d\n", round_chain_.startup_receipt().c_str(),
                         admitted_.empty() ? 0 : 1, block_round ? 1 : 0);
    }

    ~RoundProposer() override {
        decoder_.bind_speculative_round(nullptr);
        round_chain_.settle_successor(false);
        if (dflash_ && dflash_->round_reused_drafts() != 0U)
            std::fprintf(stderr, "%s speculative round reused_drafts=%llu\n", Binding::model.data(),
                         static_cast<unsigned long long>(dflash_->round_reused_drafts()));
        resident_owner_.report(adaptive_draft_.enabled() ? "adaptive" : dflash_ && !dflash_->failed() ? "dflash" : "dspark");
        if (RoundChain::requested()) std::fprintf(stderr, "%s\n", round_chain_.final_receipt().c_str());
    }

    // Per busy window (the cohort's "serve run" line): the chain counters of that window, observable on a server
    // that is stopped by a signal (the destructor line above is never reached then).
    [[nodiscard]] std::string run_window_receipt() override {
        return RoundChain::requested() ? round_chain_.window_receipt() : std::string{};
    }

    // Every healthy model drafter is offered alongside the lookup arm.
    [[nodiscard]] std::vector<spec::ChainArm> chain_arms(std::uint32_t lane, std::uint32_t anchor,
                                                         std::uint64_t position) override {
        resident_owner_.discard_lookahead();
        if (!restart(lane, position)) return {};
        auto* sidecar = dspark_ && !dspark_->failed() ? &*dspark_ : nullptr;
        auto* block = dflash_ && !dflash_->failed() ? &*dflash_ : nullptr;
        if (sidecar) sidecar->start(anchor, static_cast<std::uint32_t>(position));
        if (block) block->start(anchor, static_cast<std::uint32_t>(position));
        return Binding::chain_arms(sidecar, block, block_wins_ties_);
    }
    // One drafter (the command line's chain_drafter: the block drafter when bound, else the sidecar).
    [[nodiscard]] spec::ChainDrafter* chain_drafter(std::uint32_t lane, std::uint32_t anchor,
                                                    std::uint64_t position) override {
        resident_owner_.discard_lookahead();
        if (!restart(lane, position)) return nullptr;
        if (dflash_ && !dflash_->failed()) {
            dflash_->start(anchor, static_cast<std::uint32_t>(position));
            return &*dflash_;
        }
        if (!dspark_ || dspark_->failed()) return nullptr;
        dspark_->start(anchor, static_cast<std::uint32_t>(position));
        return &*dspark_;
    }
    void seed(spec::BlockDrafter& drafter) const override {
        drafter.seed_verify_shape(Binding::verify_shape(decoder_.max_verify_rows()));
    }
    [[nodiscard]] bool ready(std::uint32_t lane) const override {
        return lane == 0U && decoder_.slot0_taps_complete();
    }
    [[nodiscard]] std::uint64_t round_bytes_per_slot(unsigned tap_rows) const {
        return (mixed_dflash_ && dflash_ ? dflash_->lane_context_bytes() : 0U) +
               (mixed_dspark_ && dspark_ ? Binding::sidecar_context_bytes(tap_rows) : 0U);
    }

    [[nodiscard]] bool resident_draft_available(bool sampled) const override {
        return (!sampled || Binding::resident_sampling(tier_)) && exec::resident_draft_verify_requested(sampled || served_block_);
    }

    [[nodiscard]] exec::ResidentDraftVerifyOutput resident_draft_step(std::uint32_t lane, std::uint32_t anchor,
        std::uint64_t position, std::uint32_t room, std::span<const std::uint32_t> stops, TokenSampler* sampler) override {
        if (!spec::resident_block_pass_requested(sampler, Binding::resident_sampling(tier_), served_block_) ||
            !decoder_.admits_resident_draft_verify() || !restart(lane, position)) return {};
        const auto first = static_cast<std::uint32_t>(position);
        return resident_owner_.step_with_drafters(decoder_, dflash_ && !dflash_->failed() ? &*dflash_ : nullptr,
            dspark_ && !dspark_->failed() ? &*dspark_ : nullptr, adaptive_draft_, anchor, first, room, stops, sampler,
            served_block_);
    }

    [[nodiscard]] std::optional<spec::RoundDeviceTimes> resident_round_device_times() const override {
        return resident_owner_.round_device_times();
    }

    [[nodiscard]] bool round_drafts() const override {
        return decoder_.cohort_draft_tap_rows() != 0U &&
               (block_round_available() || sidecar_round_available());
    }
    [[nodiscard]] bool proposes_in_round() const override {
        return !admitted_.empty() && round_drafts();
    }

    void prepare_round_drafts(unsigned slots) override {
        if (admitted_.empty() || !round_drafts()) return;
        slots = std::min(slots, decoder_.cohort_draft_slots());
        try {
            if (block_round_available()) dflash_->reserve_round_lanes(slots);
            if (sidecar_round_available()) dspark_->reserve_round_lanes(slots, decoder_.cohort_draft_tap_rows());
        } catch (const std::runtime_error& error) {
            // Admission keeps its per-slot reservation and decline.
            std::fprintf(stderr, "%s round draft reserve deferred to admission: %s\n", Binding::model.data(), error.what());
        }
    }

    void set_resident_lane_count(unsigned lanes) override { resident_lanes_ = lanes; }

    void report_round_draft_memory(std::string_view event) const override {
        const auto draft_slots = std::min(resident_lanes_, decoder_.cohort_draft_slots());
        const auto tap_rows = decoder_.cohort_draft_tap_rows();
        const auto singleton = (dspark_ ? Binding::sidecar_context_bytes(positions_) : 0U) +
            (dflash_ ? dflash_->lane_context_bytes() : 0U);
        const auto sidecar_bytes = mixed_dspark_ && dspark_ ? Binding::sidecar_context_bytes(tap_rows) : 0U;
        const auto sidecar_used = sidecar_bytes * (dspark_ ? dspark_->resident_round_contexts() : 0U);
        const auto block_used = dflash_ ? dflash_->resident_round_context_bytes() : 0U;
        const auto bound = (dflash_ && mixed_dflash_ ? dflash_->lane_context_bytes() * draft_slots : 0U) +
            sidecar_bytes * (draft_slots == 0U ? 0U : draft_slots - 1U);
        std::cerr << "strix-resident-draft-memory/v1 event=" << event << " draft_slots=" << draft_slots
                  << " context_reserved=" << singleton + bound
                  << " context_used=" << singleton + sidecar_used + block_used << '\n';
    }

    // STRIX_SERVE_ROUND_CHAIN: the cohort grants a managed fixed-depth round resident proposals only when the gate
    // would chain it now and the block drafter holds every lane (prepare() then binds the resident successor).
    [[nodiscard]] bool chains_resident_round(std::span<const ::strix::session::SlotRows> windows) const override {
        // Every lane must keep its K drafts through the block reservation (reserve_block_inputs caps a room at
        // max_drafts), or prepare() would see a trimmed window and refuse the granted round.
        return !admitted_.empty() && !wide_round_ && !resident_sidecar_ && round_chain_.active() &&
            block_round_available() && !block_reply_pending_ &&
            dflash_->max_drafts() + 1U >= RoundChain::fixed_lane_rows &&
            std::ranges::all_of(windows, [&](const auto& window) { return has_block_slot(window.slot); }) &&
            round_chain_.would_chain(windows);
    }

    void admit_round_draft_lane(std::uint32_t lane) override {
        if (lane >= admitted_.size() || lane >= decoder_.cohort_draft_slots()) return;
        const bool block_backed = dflash_ && dflash_->has_round_lane(lane);
        const bool sidecar_backed = dspark_ && dspark_->has_round_lane(lane);
        auto& slot = admitted_[lane];
        slot.block = block_round_available() && admit_draft_context(lane, block_backed, dflash_->lane_context_bytes(),
            [&] { dflash_->admit_round_lane(lane); });
        slot.sidecar = sidecar_round_available() && admit_draft_context(lane, sidecar_backed,
            Binding::sidecar_context_bytes(decoder_.cohort_draft_tap_rows()),
            [&] { dspark_->admit_round_lane(lane, decoder_.cohort_draft_tap_rows()); });
        if ((slot.block && !block_backed) || (slot.sidecar && !sidecar_backed))
            report_round_draft_memory("grow");
    }

    void release_round_draft_lane(std::uint32_t lane) override {
        if (lane >= decoder_.cohort_draft_slots()) return;
        resident_owner_.discard_lookahead();
        finish_block_round();
        if (dflash_) dflash_->release_round_lane(lane, round_chain_.successor_pending());
        if (dspark_) dspark_->release_round_lane(lane);
        if (lane < admitted_.size()) admitted_[lane] = {};
        if (lane < block_offer_by_slot_.size()) block_offer_by_slot_[lane] = kNoOffer;
        report_round_draft_memory("idle-release");
    }

    [[nodiscard]] bool round_draft_ready(std::uint32_t lane, std::uint64_t position) const override {
        return (!wide_round_ || position < decoder_.cohort_draft_tap_rows()) &&
               decoder_.cohort_draft_ready(lane, position) &&
               ((block_round_available() && has_block_slot(lane)) ||
                (sidecar_round_available() && has_sidecar_slot(lane)));
    }

    [[nodiscard]] bool wide_draft_eligible(std::uint64_t position) const override {
        // The wide prepared layout is the block drafter's. This predicate is
        // evaluated before lazy admission, so it only tests bound capability.
        return adaptive_draft_.arm(position, true, sidecar_round_available()) != spec::DraftArmKind::sidecar;
    }

    bool reserve_resident_round(std::span<serve::CohortProposal> lanes) override {
        discard_chained_successor();
        resident_sidecar_ = false;
        if (block_reply_pending_) return false;
        const bool sampled = std::ranges::any_of(lanes, [](const auto& lane) { return lane.sampler != nullptr; });
        const auto wants_sidecar = [&](const auto& lane) { return prefer_sidecar(lane); };
        const bool some_sidecar = std::ranges::any_of(lanes, wants_sidecar);
        if (!some_sidecar && block_round_available() && reserve_block_inputs(lanes, sampled)) return true;
        // A captured resident round binds one proposal buffer. Heterogeneous
        // rounds use the same verified eager path as other unreserved rounds.
        if (sampled || (wide_round_ && !some_sidecar) ||
            (some_sidecar && !std::ranges::all_of(lanes, wants_sidecar))) return false;
        resident_sidecar_ = sidecar_round_available() &&
            std::ranges::all_of(lanes, [&](const auto& lane) { return prepare_sidecar_slot(lane); }) &&
            dspark_->reserve_round_inputs(lanes);
        return resident_sidecar_;
    }

private:
    template <class Work>
    bool admit_draft_context(unsigned lane, bool backed, std::uint64_t bytes, Work allocate) {
        try {
            // The headroom check is the lazy budget; OFF admits as the eager incumbent (the allocation decides).
            if (!backed && device::served_kv_lazy()) {
                const auto memory = device::native::memory_info();
                if (bytes > memory.free - resident_memory_headroom(memory.free))
                    throw std::runtime_error("insufficient free memory for round draft context");
            }
            allocate();
            return true;
        } catch (const std::runtime_error& error) {
            profile::record_decline({"STRIX_SERVE_ROUND_PROPOSER", "1", "unavailable",
                profile::DeclineOrigin::backend, std::string(Binding::model) + " slot=" + std::to_string(lane),
                error.what()}, std::cerr);
            return false;
        }
    }

    [[nodiscard]] bool block_round_available() const {
        return mixed_dflash_ && dflash_ && !dflash_->failed() && !block_declined_;
    }
    [[nodiscard]] bool sidecar_round_available() const {
        return mixed_dspark_ && dspark_ && !dspark_->failed();
    }
    [[nodiscard]] bool prefer_sidecar(const CohortProposal& lane) const {
        return adaptive_draft_.enabled() && lane.output == CohortOutput::greedy && sidecar_round_available() &&
            has_sidecar_slot(lane.lane) &&
            adaptive_draft_.arm(lane.position, block_round_available() && has_block_slot(lane.lane), true) ==
                spec::DraftArmKind::sidecar;
    }
    [[nodiscard]] bool has_block_slot(std::uint32_t lane) const {
        return lane < decoder_.cohort_draft_slots() && (admitted_.empty() || admitted_.at(lane).block);
    }
    [[nodiscard]] bool has_sidecar_slot(std::uint32_t lane) const {
        return lane < decoder_.cohort_draft_slots() && (admitted_.empty() || admitted_.at(lane).sidecar);
    }
    bool prepare_legacy_block_slot(unsigned lane) {
        if (!admitted_.empty() || dflash_->has_round_lane(lane)) return true;
        const auto ready = admit_draft_context(lane, false, dflash_->lane_context_bytes(),
            [&] { dflash_->admit_round_lane(lane); });
        if (ready) report_round_draft_memory("grow");
        return ready;
    }

    bool prepare_sidecar_slot(const CohortProposal& lane) {
        if (!has_sidecar_slot(lane.lane) || !decoder_.cohort_draft_ready(lane.lane, lane.position)) return false;
        if (!admitted_.empty() || dspark_->has_round_lane(lane.lane)) return true;
        const auto tap_rows = decoder_.cohort_draft_tap_rows();
        const auto ready = admit_draft_context(lane.lane, false, Binding::sidecar_context_bytes(tap_rows),
            [&] { dspark_->admit_round_lane(lane.lane, tap_rows); });
        if (ready) report_round_draft_memory("grow");
        return ready;
    }

    bool reserve_block_inputs(std::span<serve::CohortProposal> lanes, bool sampled) {
        block_lanes_.clear();
        const DFlashTarget target{decoder_};
        for (const auto& lane : lanes) {
            if (!has_block_slot(lane.lane) || (wide_round_ && lane.position >= decoder_.cohort_draft_tap_rows()) ||
                !decoder_.cohort_draft_ready(lane.lane, lane.position) ||
                (lane.output != serve::CohortOutput::greedy && (!lane.sampler || !dflash_->samples_lane_draft(*lane.sampler))) ||
                !prepare_legacy_block_slot(lane.lane))
                return false;
            const auto position = static_cast<unsigned>(lane.position);
            block_lanes_.push_back({lane.lane, position, lane.pending, std::min(lane.room, dflash_->max_drafts()),
                                    target.lane_sequence(lane.lane), target.lane_taps(lane.lane, position), lane.sampler});
        }
        if (sampled ? !dflash_->reserve_sampled_round_inputs(block_lanes_) : !dflash_->reserve_round_inputs(block_lanes_))
            return false;
        for (std::size_t i = 0; i < lanes.size(); ++i) lanes[i].room = block_lanes_[i].count;
        return true;
    }

public:
    void propose_round(std::span<const serve::CohortProposal> lanes) override {
        resident_sidecar_ = false;
        block_grant_lanes_ = 0U;
        resident_owner_.discard_lookahead();
        finish_block_round();
        for (auto& offer : sidecar_proposals_) {
            offer.ids.clear();
            offer.probability.clear();
        }
        std::ranges::fill(block_offer_by_slot_, kNoOffer);
        if (!round_drafts()) {
            discard_chained_successor();
            return;
        }

        if (block_round_available()) {
            block_lanes_.clear();
            const DFlashTarget target{decoder_};
            for (const auto& lane : lanes) {
                if ((lane.output != serve::CohortOutput::greedy && !decoder_.samples_windows_in_round()) ||
                    lane.room == 0U || prefer_sidecar(lane) || !has_block_slot(lane.lane) ||
                    !decoder_.cohort_draft_ready(lane.lane, lane.position) ||
                    !prepare_legacy_block_slot(lane.lane)) continue;
                const auto position = static_cast<unsigned>(lane.position);
                const auto* sampler = lane.sampler && dflash_->samples_lane_draft(*lane.sampler) ? lane.sampler : nullptr;
                block_lanes_.push_back({lane.lane, position, lane.pending, std::min(lane.room, dflash_->max_drafts()),
                    target.lane_sequence(lane.lane), target.lane_taps(lane.lane, position), sampler});
            }
            block_proposals_.resize(block_lanes_.size());
            try {
                const bool has_sidecar = sidecar_round_available();
                const bool complete_batch = block_lanes_.size() == lanes.size();
                const bool split_sources = has_sidecar && !complete_batch &&
                    std::ranges::any_of(lanes, [&](const auto& lane) { return prefer_sidecar(lane); });
                if (!block_lanes_.empty() && (complete_batch || !has_sidecar || admitted_.empty() || split_sources)) {
                    std::optional<bool> chained_reuse;
                    if (round_chain_.successor_pending()) {
                        chained_reuse = dflash_->reuse_chained_round_drafts(block_lanes_, block_proposals_);
                        round_chain_.settle_successor(complete_batch && chained_reuse.value_or(false));
                    }
                    if (chained_reuse.has_value()) {
                        if (complete_batch) block_grant_lanes_ = block_lanes_.size();
                    } else if (!split_sources && (!has_sidecar || !admitted_.empty()) && dflash_->batches_lane_drafts()) {
                        const bool reused = dflash_->reuse_round_drafts(block_lanes_, block_proposals_);
                        if (complete_batch) block_grant_lanes_ = block_lanes_.size();
                        if (reused) {
                            publish_block_offers();
                            return;
                        }
                        (void)dflash_->enqueue_lane_drafts(block_lanes_);
                        block_reply_pending_ = true;
                        return;
                    } else {
                        dflash_->draft_lanes(block_lanes_, block_proposals_);
                    }
                    publish_block_offers();
                    if (!admitted_.empty() && !split_sources) return;
                }
            } catch (const std::runtime_error& error) {
                decline_block_round(error);
            }
        }

        discard_chained_successor();
        if (!sidecar_round_available()) return;
        sidecar_lanes_.clear();
        for (const auto& lane : lanes)
            if (block_offer(lane.lane) == nullptr && prepare_sidecar_slot(lane)) sidecar_lanes_.push_back(lane);
        if (sidecar_lanes_.empty()) return;
        try {
            dspark_->draft_slots(sidecar_lanes_, sidecar_proposals_, price_round_drafts_);
            if (!reported_sidecar_round_) {
                for (const auto& lane : sidecar_lanes_) {
                    if (lane.lane == 0U || lane.lane >= sidecar_proposals_.size() ||
                        sidecar_proposals_[lane.lane].ids.empty()) continue;
                    reported_sidecar_round_ = true;
                    std::fprintf(stderr, "%s %s mixed DSpark slot=%u position=%llu offered=%zu block_batch=%u\n",
                                 Binding::model.data(), Binding::backend.data(), lane.lane, static_cast<unsigned long long>(lane.position),
                                 sidecar_proposals_[lane.lane].ids.size(), dspark_->batch_lanes());
                    break;
                }
            }
        } catch (const std::runtime_error& error) {
            std::fprintf(stderr, "%s mixed DSpark stopped: %s\n", Binding::model.data(), error.what());
        }
    }

    void propose(std::uint32_t lane, std::uint32_t room, std::vector<std::uint32_t>& ids,
                 std::vector<double>& probability) override {
        finish_block_round();
        ids.clear();
        probability.clear();
        if (const auto* offer = block_offer(lane)) {
            copy_offer(*offer, room, ids, probability);
        } else if (lane < sidecar_proposals_.size()) {
            copy_offer(sidecar_proposals_[lane], room, ids, probability);
        }
    }

    // Lagged round N+1 (STRIX_SPEC_LAGGED_COMMIT): the drafter's reconciled ring (host view) and device ring, and
    // the lookahead seeded from the ring head. Without a DFlash ring (DSpark sidecar, switch off): nullopt / 0.
    [[nodiscard]] std::optional<spec::DraftRingView> reconciled_draft_ring() const override {
        if (resident_sidecar_ || !dflash_) return std::nullopt;
        return dflash_->reconciled_draft_ring();
    }
    [[nodiscard]] std::optional<spec::DraftRingView> device_draft_ring() const override {
        if (resident_sidecar_ || !dflash_) return std::nullopt;
        return dflash_->device_draft_ring();
    }
    [[nodiscard]] std::uint64_t prepare_from_draft_ring(std::span<const ::strix::session::SlotRows> windows,
                                                        std::span<const std::uint32_t> starts, bool resident,
                                                        unsigned wide_lanes = 0U) override {
        if (!admitted_.empty() && (!wide_round_ || !resident)) return 0U;
        if (resident_sidecar_ || !dflash_ || !block_round_available() || block_reply_pending_) return 0U;
        if (!wide_round_ && !std::ranges::all_of(windows, [&](const auto& window) { return has_block_slot(window.slot); }))
            return 0U;
        return dflash_->prepare_round_lookahead_from_ring(windows, starts, decoder_.cohort_draft_tap_rows(),
                                                          resident, wide_lanes);
    }

    [[nodiscard]] const char* drafters_name() const noexcept {
        return dspark_ && dflash_ ? "dspark+dflash2 (selector)" : dflash_ ? "dflash2" : "dspark";
    }

private:
    std::uint64_t prepare(std::span<const ::strix::session::SlotRows> windows,
                          std::span<const std::uint32_t> ids, bool resident, unsigned wide_lanes) override {
        // A managed cohort grants draft work at its next scheduler boundary.
        // A verify tail would draft before pricing that round's live shape.
        // STRIX_SERVE_ROUND_CHAIN: a settled fixed-depth round has no price to wait for, so its host-fed program
        // carries the successor draft (strix/serve/round_chain.hpp).
        discard_chained_successor();
        // A settled round may also take device-resident proposals (the cohort asked chains_resident_round first):
        // the drafts never come back to the host and the successor packs the next round's inputs on the device.
        chain_admitted_ = false;
        chain_slot_free_ = false;
        chain_resident_ = false;
        if (!admitted_.empty() && (!wide_round_ || !resident)) {
            // A resident round the reservation gave to the sidecar keeps the sidecar's own tail (below).
            if (!(resident && resident_sidecar_)) {
                if (wide_lanes != 0U || round_chain_.observe(windows) != RoundChain::Decision::chain) return 0U;
                chain_admitted_ = true;
            }
        }
        const auto chained = [&](std::uint64_t key) {
            if (chain_admitted_) {
                round_chain_.prepared(key != 0U);
                if (key != 0U) {
                    // An indirect replay shape binds no slot: the round program is one per lane count.
                    chain_slot_free_ = is_indirect_draft_shape(key);
                    round_chain_.bind_slot_free(chain_slot_free_);
                    chain_resident_ = resident;
                }
            }
            chain_admitted_ = chain_admitted_ && key != 0U;
            return key;
        };
        if (chain_admitted_ && resident) {
            if (!block_round_available() || block_reply_pending_ ||
                !std::ranges::all_of(windows, [&](const auto& window) { return has_block_slot(window.slot); }))
                return chained(0U);
            return chained(dflash_->prepare_round_lookahead(windows, ids, decoder_.cohort_draft_tap_rows(), true, 0U));
        }
        if (chain_admitted_) {
            // Only a round whose every lane was drafted by the block drafter at this grant seeds a successor.
            if (!block_round_available() || block_reply_pending_ || block_grant_lanes_ != windows.size() ||
                !std::ranges::all_of(windows, [&](const auto& window) { return has_block_slot(window.slot); }))
                return chained(0U);
            return chained(dflash_->prepare_round_lookahead(windows, ids, decoder_.cohort_draft_tap_rows(), false, 0U));
        }
        if (resident && resident_sidecar_) {
            dspark_->enqueue_resident_round();
            return std::uint64_t{1} << 63U;  // DSpark binds no next-draft graph tail.
        }
        if (!block_round_available() || block_reply_pending_ ||
            (!resident && mixed_dspark_ && admitted_.empty())) return 0U;
        if (!wide_round_ && !std::ranges::all_of(windows, [&](const auto& window) { return has_block_slot(window.slot); }))
            return 0U;
        return dflash_->prepare_round_lookahead(windows, ids, decoder_.cohort_draft_tap_rows(), resident, wide_lanes);
    }

    // The chained round being submitted binds no slot (indirect successor shape): the decoder stages its history
    // repair through the device view table instead of per-slot nodes, so the program key carries no slot epoch.
    [[nodiscard]] bool stages_slot_free_round() const override { return chain_admitted_ && chain_slot_free_; }

    [[nodiscard]] bool supports_wide_verify() const override {
        return wide_round_ && block_round_available();
    }

    [[nodiscard]] serve::ResidentRoundInputs resident_inputs() const override {
        return resident_sidecar_ ? dspark_->resident_round_inputs() : dflash_->resident_round_inputs();
    }
    [[nodiscard]] serve::ResidentRoundInputs enqueue_sampled_inputs() override {
        return dflash_->enqueue_sampled_round_inputs();
    }
    void finish_sampled_inputs(std::span<const ::strix::session::SlotRows> windows,
                               std::span<const std::uint32_t> usable) noexcept override {
        dflash_->finish_sampled_round_inputs(windows, usable);
    }

    void enqueue(const core::CohortGreedyPrefix& prefix, const core::ResidentGreedy& greedy, bool resident) override {
        if (!resident || !resident_sidecar_) dflash_->enqueue_round_lookahead(prefix, greedy, resident);
    }
    void enqueue_draft(bool capturing, bool resident) override {
        if (!resident || !resident_sidecar_) dflash_->enqueue_round_drafts(capturing, resident);
    }
    void submitted(bool resident) noexcept override {
        if (!resident || !resident_sidecar_) dflash_->round_drafts_submitted(resident);
        if (chain_admitted_) {
            // A resident chained round consumes its successor on the device: no grant settles it.
            if (resident) round_chain_.launched_resident();
            else round_chain_.launched();
            if (chain_resident_) round_chain_.resident_admitted();
        }
        chain_admitted_ = false;
        chain_slot_free_ = false;
    }
    void observe_wide_reply(std::span<const unsigned> top, std::span<const unsigned> keep,
                            std::span<const unsigned> usable, std::span<const std::span<const unsigned>> stops) override {
        dflash_->observe_wide_reply(top, keep, usable, stops);
    }
    unsigned reconcile_resident_inputs(std::span<const unsigned> top, std::span<const unsigned> keep,
                                       std::span<const unsigned> usable,
                                       std::span<const std::span<const unsigned>> stops) override {
        return resident_sidecar_ || !dflash_ ? 0U : dflash_->reconcile_resident_round_inputs(top, keep, usable, stops);
    }
    void finish_resident_inputs(std::span<const ::strix::session::SlotRows> windows,
                                std::span<const std::uint32_t> usable, bool consumed) override {
        if (resident_sidecar_) dspark_->finish_resident_round_inputs(windows, usable, consumed);
        else dflash_->finish_resident_round_inputs(windows, usable);
        resident_sidecar_ = false;
    }

    // A round can reach verify without a block grant (or take a resident/sidecar route).
    void discard_chained_successor() {
        if (!round_chain_.successor_pending()) return;
        round_chain_.settle_successor(false);
        block_grant_lanes_ = 0U;
        try {
            (void)dflash_->reuse_chained_round_drafts({}, {});
        } catch (const std::runtime_error& error) {
            decline_block_round(error);
        }
    }

    void finish_block_round() {
        if (!block_reply_pending_) return;
        block_reply_pending_ = false;
        try {
            dflash_->finish_lane_drafts(block_proposals_);
            publish_block_offers();
        } catch (const std::runtime_error& error) {
            decline_block_round(error);
        }
    }

    void publish_block_offers() {
        for (std::size_t i = 0; i < block_lanes_.size(); ++i)
            block_offer_by_slot_.at(block_lanes_[i].slot) = i;
        if (!reported_block_round_ && block_lanes_.size() > 1U) {
            reported_block_round_ = true;
            const auto sampled = std::ranges::count_if(block_lanes_, [](const auto& job) { return job.sampler != nullptr; });
            std::fprintf(stderr, "%s %s mixed DFlash2 lanes=%zu block_batch=%u sampled=%zu\n",
                         Binding::model.data(), Binding::backend.data(), block_lanes_.size(), dflash_->batch_lanes(),
                         static_cast<std::size_t>(sampled));
        }
    }

    void decline_block_round(const std::runtime_error& error) {
        block_declined_ = true;
        block_lanes_.clear();
        block_proposals_.clear();
        std::fprintf(stderr, "%s mixed DFlash2 stopped: %s\n", Binding::model.data(), error.what());
    }

    [[nodiscard]] const typename DFlash::LaneOffer* block_offer(unsigned lane) const {
        if (lane >= block_offer_by_slot_.size()) return nullptr;
        const auto index = block_offer_by_slot_[lane];
        return index == kNoOffer || block_proposals_[index].ids.empty() ? nullptr : &block_proposals_[index];
    }

    static void copy_offer(const spec::LaneDraftOffer& offer, std::uint32_t room, std::vector<std::uint32_t>& ids,
                           std::vector<double>& probability) {
        const auto take = std::min<std::size_t>(room, offer.ids.size());
        ids.assign(offer.ids.begin(), offer.ids.begin() + static_cast<std::ptrdiff_t>(take));
        const auto priced = std::min(take, offer.probability.size());
        probability.assign(offer.probability.begin(), offer.probability.begin() + static_cast<std::ptrdiff_t>(priced));
    }

    // The drafters' context follows slot 0's sequence; false when the lane cannot draft from the model.
    bool restart(std::uint32_t lane, std::uint64_t position) {
        if (!ready(lane) || position > std::numeric_limits<std::uint32_t>::max())
            return false;
        if (decoder_.slot0_sequence() != sequence_) {
            if (dflash_) dflash_->restart_sequence();
            sequence_ = decoder_.slot0_sequence();
        }
        return true;
    }

    Decoder& decoder_;
    unsigned positions_;
    unsigned resident_lanes_;
    std::vector<AdmittedSlot> admitted_;
    std::optional<DSpark> dspark_;
    std::optional<DFlash> dflash_;
    std::vector<typename DSpark::RoundOffer> sidecar_proposals_;
    std::vector<typename DFlash::LaneOffer> block_proposals_;
    std::vector<typename DFlash::LaneRequest> block_lanes_;
    static constexpr auto kNoOffer = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> block_offer_by_slot_;
    std::vector<serve::CohortProposal> sidecar_lanes_;
    // Measured round prices only under explicit schedule calibration.
    const bool price_round_drafts_;
    bool block_wins_ties_;
    bool mixed_dspark_;
    bool mixed_dflash_;
    profile::Name tier_;
    bool served_block_;
    spec::AdaptiveDraftPolicy adaptive_draft_;
    spec::ResidentBlockOwner resident_owner_;
    bool wide_round_ = false;
    RoundChainGate round_chain_;
    bool chain_admitted_ = false;     // prepare() bound a chained successor for the round being submitted
    bool chain_slot_free_ = false;    // that successor binds no slot (indirect replay shape)
    bool chain_resident_ = false;     // that round takes device-resident proposals
    std::size_t block_grant_lanes_ = 0U;  // lanes of the current grant when the block drafter served all of them
    bool resident_sidecar_ = false;
    bool block_reply_pending_ = false;
    bool block_declined_ = false;
    bool reported_block_round_ = false;
    bool reported_sidecar_round_ = false;
    std::uint64_t sequence_ = 0;  // the slot-0 sequence the drafters' context was projected for (0: none yet)
};

} // namespace strix::serve
