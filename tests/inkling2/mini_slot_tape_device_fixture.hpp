#pragma once

// Slot tape commit identity (CUDA served windows tape every slot, serve/cohort_pass_limits.hpp served_slot_tapes).
// A partial keep on a slot other than 0 rebuilt from its convolution tape must leave the committed state and the next
// logits that the replay of the kept rows leaves (STRIX_INKLING_SERVE_SLOT_TAPES=0). The slot tapes are bound when the
// slots are allocated (bind_eager_slot_tapes), so one decoder runs the replay side on slots allocated with the setting
// off, then allocates more slots with it on (every served slot then tapes) and repeats the same windows on fresh slots
// with the same prompt (one solo window, one two-lane mixed round per step). The solo window runs as a window program
// only on a taped slot (taped_window_program_limit reads the slot's tape rows), eagerly on an untaped one, as in
// serving. On each side a serial reference slot appends the solo lane's kept rows one decode row at a time: it names
// which side moved when the two differ (the tape keeps the verify pass's own rows; the replay recomputes them in a
// pass of `keep` rows), and the two serial slots must agree (slot and allocation invariance).

#include "inkling2/inkling2_mini_resident_model.hpp"
#include "strix/session/staged_commit_counters.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::inkling2::test {

inline void set_slot_tape_setting(bool on) {
#if defined(_WIN32)
    (void)_putenv_s("STRIX_INKLING_SERVE_SLOT_TAPES", on ? "1" : "0");
#else
    (void)::setenv("STRIX_INKLING_SERVE_SLOT_TAPES", on ? "1" : "0", 1);
#endif
}

struct SlotTapeTrace {
    std::vector<std::vector<std::uint8_t>> images;  // committed state after each step, per lane
    std::vector<std::uint32_t> tops;                // verify picks of every staged row
    std::vector<std::vector<float>> logits;         // next decode row per lane
    std::vector<unsigned> next;
};

// Returns the number of mismatching comparisons between the taped and the replayed side (0 = bitwise equal).
inline unsigned slot_tape_commit(const char* checkpoint, profile::Name tier) {
    constexpr unsigned prefix_rows = 2047U, prefill_chunk = 128U, width = kMiniMaxVerifyRows;
    constexpr unsigned steps = 7U;
    // Partial keeps of every length, a full keep and a discard on each lane.
    constexpr std::array<unsigned, steps> solo_keep{1U, 4U, 7U, 2U, 8U, 0U, 5U};
    constexpr std::array<unsigned, steps> lane0_keep{6U, 3U, 1U, 8U, 5U, 2U, 0U};
    constexpr std::array<unsigned, steps> lane1_keep{2U, 7U, 0U, 3U, 1U, 6U, 4U};
    constexpr unsigned stream_rows = steps * width + 2U;
    const auto token = [](unsigned stream, unsigned i) {
        return 1000U + static_cast<unsigned>((i * 173U + stream * 7919U + i / 13U) % 20000U);
    };
    std::vector<unsigned> prompt(prefix_rows);
    for (unsigned i = 0; i < prefix_rows; ++i) prompt[i] = token(0U, i);
    // Slots: replay side solo 1, lanes 2 and 3, serial 4; taped side solo 5, lanes 6 and 7, serial 8.
    constexpr unsigned slots = 9U, mixed = 2U * width;
    set_slot_tape_setting(false);
    MiniResidentDecoder decoder(checkpoint, prefix_rows + stream_rows + 2U, prefill_chunk, true,
                                MiniForwardBackend::resolve_step_graphs(), weight::kBf16WeightStorage, width, false,
                                mixed, 0U, false, false, false, {}, slots, false, false, kv::Form::bf16, 0U, false, 0U,
                                mixed);
    const char* tier_name = tier == profile::Name::turbo ? "turbo" : tier == profile::Name::fast ? "fast" : "default";
    if (tier != profile::Name::standard)
        (void)decoder.bind_dense_profile(tier, {}, {},
                                         serve::ResidentArithmeticPolicy::served(tier, MiniForwardBackend::kBackendHip));
    decoder.bind_mixed_verify_profile(tier, slots);
    if (!decoder.set_slot_windows(true) || decoder.max_slot_window() != width)
        throw std::logic_error("served verify window admission mismatch");
    if (decoder.max_mixed_round_rows() < mixed) throw std::logic_error("two-lane mixed round not admitted");

    const auto run_side = [&](unsigned solo, unsigned lane0, unsigned lane1, unsigned serial) {
        SlotTapeTrace trace;
        for (const unsigned slot : {solo, lane0, lane1}) decoder.prefill_slot(slot, prompt, true);
        if (serial != 0U) decoder.prefill_slot(serial, prompt, true);
        unsigned cs = 0U, c0 = 0U, c1 = 0U;
        const auto capture = [&](unsigned slot, unsigned cursor) {
            auto image = decoder.capture_slot_checkpoint(slot, prefix_rows + cursor);
            if (image.empty()) throw std::logic_error("slot checkpoint capture failed");
            trace.images.push_back(std::move(image));
        };
        for (unsigned step = 0; step < steps; ++step) {
            std::array<unsigned, width> ids{};
            std::array<unsigned, width> top{};
            for (unsigned r = 0; r < width; ++r) ids[r] = token(1U, cs + r);
            decoder.stage_slot_window(solo, ids, top);
            trace.tops.insert(trace.tops.end(), top.begin(), top.end());
            decoder.commit_slot_window(solo, ids, solo_keep[step]);
            if (serial != 0U)
                for (unsigned r = 0; r < solo_keep[step]; ++r) {
                    const std::array one{serial};
                    const std::array id{ids[r]};
                    std::array<unsigned, 1U> pick{};
                    decoder.decode_slots(one, id, pick, false);
                }
            cs += solo_keep[step];
            capture(solo, cs);
            if (serial != 0U) capture(serial, cs);

            std::array<unsigned, mixed> rows{};
            std::array<unsigned, mixed> picks{};
            for (unsigned r = 0; r < width; ++r) {
                rows[r] = token(2U, c0 + r);
                rows[width + r] = token(3U, c1 + r);
            }
            const std::array lanes{::strix::session::SlotRows{lane0, width}, ::strix::session::SlotRows{lane1, width}};
            decoder.stage_slot_rows(lanes, rows, picks);
            trace.tops.insert(trace.tops.end(), picks.begin(), picks.end());
            const std::array keep{lane0_keep[step], lane1_keep[step]};
            decoder.commit_slot_rows(lanes, rows, keep);
            c0 += lane0_keep[step];
            c1 += lane1_keep[step];
            capture(lane0, c0);
            capture(lane1, c1);
        }
        const auto next = [&](unsigned slot, unsigned id) {
            const std::array one{slot};
            const std::array ids{id};
            std::array<unsigned, 1U> pick{};
            decoder.decode_slots(one, ids, pick, true);
            std::vector<float> logits(kOutputVocabulary);
            decoder.read_slot_logits(0U, logits);
            trace.next.push_back(pick.front());
            trace.logits.push_back(std::move(logits));
        };
        next(solo, token(1U, cs));
        next(lane0, token(2U, c0));
        next(lane1, token(3U, c1));
        if (serial != 0U) next(serial, token(1U, cs));
        return trace;
    };

    auto& counters = ::strix::session::staged_commit_counters();
    const auto replayed0 = counters.replayed.load(), taped0 = counters.taped.load();
    decoder.allocate_slots(5U);  // slot tapes off: slots 1..4 replay a partial keep
    const auto replay = run_side(1U, 2U, 3U, 4U);
    const auto replayed1 = counters.replayed.load(), taped1 = counters.taped.load();
    set_slot_tape_setting(true);
    decoder.allocate_slots(slots);  // every served slot tapes from here on
    const auto taped = run_side(5U, 6U, 7U, 8U);
    const auto replayed2 = counters.replayed.load(), taped2 = counters.taped.load();
    std::cout << "INFO slot tape commit tier=" << tier_name << " replay side: replayed="
              << replayed1 - replayed0 << " taped=" << taped1 - taped0 << "; tape side: replayed="
              << replayed2 - replayed1 << " taped=" << taped2 - taped1 << '\n';
    // Partial keeps per side: solo 5 of 7 steps, lanes 5 + 5 (full keeps and discards neither tape nor replay).
    if (replayed1 - replayed0 == 0U || replayed2 != replayed1 || taped2 - taped1 == 0U)
        throw std::logic_error("the two sides did not take the replay and the tape paths");

    unsigned mismatches = 0U;
    const auto compare_image = [&](const char* what, unsigned step, const std::vector<std::uint8_t>& a,
                                   const std::vector<std::uint8_t>& b) {
        std::size_t first = a.size(), count = 0U;
        for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i)
            if (a[i] != b[i]) {
                if (first == a.size()) first = i;
                ++count;
            }
        const bool same = a.size() == b.size() && count == 0U;
        std::cout << (same ? "SAME " : "DIFF ") << what << " step=" << step << " bytes=" << a.size();
        if (!same) std::cout << " differing=" << count << " first=" << first;
        std::cout << '\n';
        return same;
    };
    // Per step, images on each side: solo, serial, lane0, lane1.
    for (unsigned step = 0; step < steps; ++step) {
        const auto& r = replay.images;
        const auto& t = taped.images;
        mismatches += compare_image("solo tape/replay", step, t[4U * step], r[4U * step]) ? 0U : 1U;
        mismatches += compare_image("lane0 tape/replay", step, t[4U * step + 2U], r[4U * step + 2U]) ? 0U : 1U;
        mismatches += compare_image("lane1 tape/replay", step, t[4U * step + 3U], r[4U * step + 3U]) ? 0U : 1U;
        mismatches += compare_image("serial/serial", step, t[4U * step + 1U], r[4U * step + 1U]) ? 0U : 1U;
        (void)compare_image("solo tape/serial", step, t[4U * step], t[4U * step + 1U]);
        (void)compare_image("solo replay/serial", step, r[4U * step], r[4U * step + 1U]);
    }
    const bool tops_same = replay.tops == taped.tops;
    std::cout << (tops_same ? "SAME" : "DIFF") << " verify picks (" << taped.tops.size() << " rows)\n";
    mismatches += tops_same ? 0U : 1U;
    const char* lane_names[] = {"solo", "lane0", "lane1"};
    for (unsigned lane = 0; lane < 3U; ++lane) {
        const bool same = replay.next[lane] == taped.next[lane] &&
                          std::memcmp(replay.logits[lane].data(), taped.logits[lane].data(),
                                      replay.logits[lane].size() * sizeof(float)) == 0;
        std::cout << (same ? "SAME " : "DIFF ") << lane_names[lane] << " next logits tape/replay (picks "
                  << taped.next[lane] << '/' << replay.next[lane] << ")\n";
        mismatches += same ? 0U : 1U;
    }
    const auto same_logits = [](const std::vector<float>& a, const std::vector<float>& b) {
        return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    };
    std::cout << (same_logits(taped.logits[0], taped.logits[3]) ? "SAME" : "DIFF") << " solo next logits tape/serial\n";
    std::cout << (same_logits(replay.logits[0], replay.logits[3]) ? "SAME" : "DIFF")
              << " solo next logits replay/serial\n";
    const bool serials = same_logits(replay.logits[3], taped.logits[3]);
    std::cout << (serials ? "SAME" : "DIFF") << " serial next logits replay side/taped side\n";
    mismatches += serials ? 0U : 1U;
    std::cout << (mismatches == 0U ? "PASS" : "FAIL") << " Inkling Mini slot tape commit tier="
              << tier_name << " mismatches=" << mismatches << '\n';
    return mismatches;
}

}  // namespace strix::inkling2::test
