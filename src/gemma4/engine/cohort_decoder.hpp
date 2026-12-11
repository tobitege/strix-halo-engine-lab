#pragma once

// Gemma 4 / Nemotron Bolt E4B bound to the shared multi-request decoder (strix::serve::CohortDecoder) through the shared
// adapter strix::serve::FixedKvCohort. This file is the family adapter only: it turns the slot hooks FixedKvCohort detects into
// engine::Backend calls (forward_rows, prefill_rows, prefill_rows_batch) and DraftSession calls. Scheduling, draft
// pricing, prompt slicing and sampling are the shared decoder's.
//
// Invariant: every lane runs the rows of its solo run. A lane's prompt is split exactly as the Coordinator splits a
// prompt alone (prompt_chunk_rows: prefill_rows chunks ending on chunk multiples, a remainder of at most 8 rows before
// the anchor through forward_rows), its stream is bound with the solo regime (bind_request(prompt, 1): the decode
// attention form of the one-prompt command line, never the live lane count), and each decode row is one row of a
// forward_rows pass whose rows the backend computes independently. Greedy ids are the target's picks, so drafts never
// change them.
//
// The whole prompt (the chunk rule needs its length, the drafter the token after each prompt row) and the request's
// generation length reach the adapter as CohortRequest::traits (cohort_traits below), bound per slot by bind_slot.
#include "coordinator.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace strix::gemma4::engine {

// Per-request words of the cohort route: {tag, max_tokens, flags, prompt...}; flags bit 0 = sampled request, bits 1-2 =
// DraftMode (0 off, 1 on, 2 automatic).
inline constexpr std::uint32_t kCohortTraitsTag = 0x47344331U;  // "G4C1"
[[nodiscard]] std::vector<std::uint32_t> cohort_traits(std::span<const std::uint32_t> prompt, std::uint32_t max_tokens,
                                                       bool sampled, DraftMode mode);

class Gemma4CohortDecoder {
public:
    // The backend and the drafter assets outlive the decoder.
    explicit Gemma4CohortDecoder(Backend& backend, DraftFactory drafts = {}, std::uint32_t draft_k = 7U);
    ~Gemma4CohortDecoder();
    Gemma4CohortDecoder(const Gemma4CohortDecoder&) = delete;
    Gemma4CohortDecoder& operator=(const Gemma4CohortDecoder&) = delete;

    // Rows of one forward_rows pass (the backend contract: at most 8 rows, any lanes).
    static constexpr std::uint32_t kPassRows = 8;

    void allocate_slots(std::uint32_t lanes);
    void bind_slot(std::uint32_t slot, std::uint64_t request_id, std::span<const std::uint32_t> traits);
    void release_slot(std::uint32_t slot);

    // Plain prefill route: `tokens` are the next prompt rows of the slot (the last prompt token stays the first decode
    // row). first = true starts the slot's request (fresh stream, solo regime, drafter).
    void prefill_slot(std::uint32_t slot, std::span<const std::uint32_t> tokens, bool first);
    // Grouped whole prompts: members whose prompt is ONE prefill_rows chunk (route class 0) share one
    // prefill_rows_batch call; any other member runs its solo split.
    [[nodiscard]] strix::serve::PrefillGroupCapacity prefill_group_capacity() const;
    [[nodiscard]] std::uint32_t prefill_route_class(std::uint64_t rows) const;
    void prefill_slots(std::span<const strix::serve::CohortPrompt> members);
    // Bounded prompt pieces beside decoding lanes, only where a cut cannot change bits (prefill rows == decode rows).
    [[nodiscard]] strix::serve::PromptPieceRule prefill_piece_rule() const;
    [[nodiscard]] std::uint64_t prefill_call_chunk_rows(std::uint64_t rows) const { return rows; }

    // One forward_rows pass, one row per slot, every row committed before returning.
    void decode_slots(std::span<const std::uint32_t> slots, std::span<const std::uint32_t> tokens,
                      std::span<std::uint32_t> top, bool reads_scores);
    [[nodiscard]] bool final_logits_supported() const { return true; }
    [[nodiscard]] std::uint32_t logit_width() const;
    void read_slot_logits(std::uint32_t row, std::span<float> out) const;

    // Mixed verify pass: the windows of several slots in ONE forward_rows pass, each slot its own transaction.
    void stage_slot_rows(std::span<const strix::serve::SlotRows> lanes, std::span<const std::uint32_t> tokens,
                         std::span<std::uint32_t> top);
    void commit_slot_rows(std::span<const strix::serve::SlotRows> lanes, std::span<const std::uint32_t> tokens,
                          std::span<const std::uint32_t> keep);
    [[nodiscard]] std::uint32_t max_mixed_rows() const { return kPassRows; }
    [[nodiscard]] std::uint32_t max_slot_window() const { return draft_limit() + 1U; }

    // The engine drafter (DraftFactory: DFlash, EAGLE, MTP, prompt lookup) of a greedy slot.
    [[nodiscard]] bool device_drafts() const { return bool(drafts_) && draft_k_ != 0U; }
    [[nodiscard]] std::uint32_t draft_limit() const { return device_drafts() ? draft_k_ : 0U; }
    void propose_slots(std::span<const strix::serve::CohortProposal> lanes);
    [[nodiscard]] bool proposes_in_round() const { return device_drafts() && multi_stream_drafts(); }
    void propose_slot(std::uint32_t slot, std::uint32_t room, std::vector<std::uint32_t>& tokens,
                      std::vector<double>& probability);
    // true when the factory's sessions draft at more than one live stream (MTP); DFlash drafts at C1 only.
    [[nodiscard]] bool multi_stream_drafts() const { return multi_stream_; }

    // Diagnostics (host tests): backend calls this adapter issued.
    struct Calls {
        std::uint64_t forward = 0, forward_rows = 0, prefill = 0, prefill_rows = 0, prefill_batch = 0;
    };
    [[nodiscard]] const Calls& calls() const noexcept { return calls_; }

private:
    struct Slot;
    Slot& slot(std::uint32_t index);
    [[nodiscard]] std::uint32_t proposal_room(const Slot& slot, std::uint32_t room) const;
    void start(Slot& s);
    void prompt_rows(Slot& s, std::size_t count);
    void finish_chunk(Slot& s, KvTxn& tx, const PrefillRows& rows, std::uint64_t position, std::size_t n);
    void prompt_pass(Slot& s, std::size_t n);
    ForwardResult forward(std::span<const RowPlan> plans);
    std::uint32_t pick(const ForwardResult& out, std::size_t row) const;
    void stage_context(Slot& s, const ForwardResult& out, std::size_t first_row, std::size_t rows,
                       std::span<const std::uint32_t> next, std::span<const std::uint64_t> positions);

    Backend& backend_;
    DraftFactory drafts_;
    std::uint32_t draft_k_ = 0;
    bool multi_stream_ = false;
    std::size_t chunk_ = 0;
    std::vector<std::unique_ptr<Slot>> slots_;
    std::uint64_t generation_ = 0;
    // The score rows of the last decode_slots pass (read_slot_logits).
    std::vector<float> logits_;
    std::size_t logit_rows_ = 0;
    // The last mixed pass: its result and each row's greedy pick, kept until commit_slot_rows.
    ForwardResult staged_;
    std::vector<std::uint32_t> staged_picks_;
    Calls calls_;
};

using Gemma4Cohort = strix::serve::FixedKvCohort<Gemma4CohortDecoder>;

// The shared decoder's configuration for this family: drafts only from the engine drafter (no context drafts), at
// most 7 per window, DFlash only while one lane is live (as the Coordinator), prompt slices of one prefill chunk,
// bounded pieces of `decoding_rows` beside decoding lanes only when prefill rows equal decode rows, grouped prompts of
// at most one chunk.
[[nodiscard]] strix::serve::CohortConfig cohort_config(const Backend& backend, const Gemma4CohortDecoder& decoder,
                                                std::uint32_t decoding_rows = 64);

}  // namespace strix::gemma4::engine
