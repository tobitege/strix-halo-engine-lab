#pragma once

#include "inkling2/inkling2_mini_resident_model.hpp"
#include "../mixed_verify_repair_device.hpp"
#include "../spec_round_reply_device_fixture.hpp"
#if !defined(__HIPCC__)
#include "mini_slot_tape_device_fixture.hpp"
#endif
#if defined(__HIPCC__)
#include "mini_window_program_device_fixture.hpp"
#include "strix/session/cli_output.hpp"
#include "strix/session/head_gate_cli.hpp"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <exception>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::inkling2::test {

#if defined(__HIPCC__)
// Reuse a single weight load for independent text scores and same-decoder state checks.
inline void qualification_boundary(const char* checkpoint, const char* manifest, const std::filesystem::path& out) {
    constexpr unsigned first_score = 1023U, score_rows = 3U, context = 2052U, chunk = 128U, width = 4U;
    const auto windows = session::read_head_gate_manifest(manifest, session::HeadGateMode::decode,
                                                         score_rows, context, kOutputVocabulary);
    if (windows.size() != 1U || windows.front().ids.size() != context)
        throw std::invalid_argument("qualification needs one 2052-token teacher sequence");
    const auto ids = std::span(windows.front().ids);
    MiniResidentDecoder decoder(checkpoint, context, chunk, true, false, weight::kBf16WeightStorage, width);
    if (decoder.max_verify_rows() != width) throw std::runtime_error("qualification verify width declined");
    const auto text = ids.first(first_score + score_rows);
    std::vector<float> logits(std::size_t{score_rows} * kOutputVocabulary);
    session::run_head_gate_window(decoder, text, session::HeadGateMode::prefill, score_rows, kOutputVocabulary, logits);
    session::write_logits(out / "prefill.f32", logits);
    session::run_head_gate_window(decoder, text, session::HeadGateMode::decode, score_rows, kOutputVocabulary, logits);
    session::write_logits(out / "decode.f32", logits);

    const auto slot = decoder.slot_view(0U);
    const auto ring = slot.plan.visit(MiniSessionStatePlan::visits().front()).kv.ring;
    if (ring <= text.size() || ring + width > ids.size()) throw std::runtime_error("qualification did not allocate a wrapping KV ring");
    const auto frontier = ring - 1U;
    (void)decoder.prefill(ids.subspan(text.size(), frontier - text.size()));
    const auto window = ids.subspan(frontier, width);
    auto image = [&](unsigned rows) {
        if (decoder.committed() != rows) throw std::runtime_error("unexpected qualification frontier");
        auto bytes = decoder.capture_slot_checkpoint(0U, rows);
        if (bytes.empty()) throw std::runtime_error("qualification checkpoint capture failed");
        return bytes;
    };
    auto restore = [&](unsigned rows, std::span<const std::uint8_t> bytes) {
        if (!decoder.restore_slot_checkpoint(0U, rows, bytes) || !std::ranges::equal(image(rows), bytes))
            throw std::runtime_error("restored KV or convolution checkpoint differs");
    };
    const auto before = image(frontier);
    std::array<unsigned, width> picks{};
    std::vector<float> expected(std::size_t{width} * kOutputVocabulary);
    const auto row = [](auto& scores, unsigned index) {
        return std::span(scores).subspan(std::size_t{index} * kOutputVocabulary, kOutputVocabulary);
    };
    for (unsigned index = 0; index < width; ++index)
        picks[index] = decoder.decode(window[index], row(expected, index));
    const auto after = image(frontier + width);
    const auto expected_state = window_state(decoder, frontier, width, {}, false);
    restore(frontier, before);
    std::vector<float> staged(expected.size());
    const auto stage = [&](const unsigned* proposals, unsigned compare_rows) {
        const auto result = decoder.forward_rows(proposals, width, MiniResidentDecoder::LogitRows::all, staged);
        std::array<unsigned, width> actual{};
        decoder.read_top(result, width, actual.data());
        if (!std::equal(actual.begin(), actual.begin() + compare_rows, picks.begin()) ||
            std::memcmp(staged.data(), expected.data(), std::size_t{compare_rows} * row(expected, 0).size_bytes()) != 0)
            throw std::runtime_error("staged IDs or logits differ across physical rollover");
    };
    stage(window.data(), width);
    decoder.commit(0U);
    if (image(frontier) != before) throw std::runtime_error("discard changed the live cache or histories");
    constexpr unsigned keep = 2U; // commit both sides of the physical wrap, discard the remaining two rows
    std::array<unsigned, width> proposals{};
    std::copy(window.begin(), window.end(), proposals.begin());
    for (unsigned index = keep; index < width; ++index)
        proposals[index] = (proposals[index] + 1U) % kOutputVocabulary;
    stage(proposals.data(), keep);
    decoder.commit(keep);
    if (decoder.committed() != frontier + keep) throw std::runtime_error("partial commit advanced the wrong frontier");
    for (unsigned index = keep; index < width; ++index) {
        const auto actual = row(staged, index);
        if (decoder.decode(window[index], actual) != picks[index] ||
            std::memcmp(actual.data(), row(expected, index).data(), actual.size_bytes()) != 0)
            throw std::runtime_error("decode diverged after partial commit across rollover");
    }
    if (image(frontier + width) != after) throw std::runtime_error("continuation left different live KV or histories");
    WindowCompare comparison;
    compare_window(expected_state, window_state(decoder, frontier, width, {}, false), "post-rollback", comparison);
    if (comparison.failed) throw std::runtime_error("continuation changed per-visit state: " + comparison.first);
    std::cout << "PASS Inkling Mini qualification positions=1023,1024,1025 ring=" << ring
              << " restore=bitwise discard=bitwise partial=bitwise continuation=bitwise\n";
}
#endif

// level / round_fold: the verify rows lever (STRIX_INK_VERIFY_ROWS) and the prepared-attention round fold, set on the
// decoder right after construction as configure_mini_decoder does. The reference is the decoder's own per-row decode
// (a one-row decode takes the same route at every level), so level 1 with the fold checks that a partial commit
// restores from the convolution tape the same BF16-rounded K/V history the replayed rows would leave.
inline void verify_rows(const char* checkpoint, weight::FormatId storage, bool packed, unsigned level = 0U,
                        bool round_fold = false, bool wide = false, bool served_window = false,
                        bool graph_replays = false, bool fixed_dense = false) {
    // Cross a local KV ring wrap and global attention key tile boundaries.
    constexpr unsigned prefix_rows = 2047U;
    constexpr unsigned prefill_chunk = 128U;
    if (wide && !packed) throw std::invalid_argument("--wide requires packed decode");
    const bool served_graphs = MiniForwardBackend::kBackendHip && served_window && graph_replays;
    constexpr unsigned graph_slots = 3U;
    const unsigned max_width = mini_verify_limit(wide, packed);
    const unsigned decode_rows = max_width * (max_width + 1U) / 2U + (wide ? 3U * max_width : 0U);
    // Include full commits, one- and multi-row prefix replay, and discard.
    constexpr std::array<unsigned, kMiniMaxVerifyRows - 1U> kept_rows{2U, 1U, 4U, 3U, 6U, 0U, 8U};
    std::vector<unsigned> tokens(prefix_rows + decode_rows);
    for (std::size_t i = 0; i < tokens.size(); ++i)
        tokens[i] = 1000U + static_cast<unsigned>((i * 173U + i / 13U) % 20000U);
    const auto ids = std::span(tokens);
    MiniResidentDecoder decoder(checkpoint, static_cast<unsigned>(ids.size()), prefill_chunk,
                                 packed, MiniForwardBackend::resolve_step_graphs(), storage, served_graphs ? 0U : max_width,
                                 false, served_graphs ? graph_slots : 1U, 0U, false, false, false, {}, 0U, wide);
    if (fixed_dense) {
        const auto tier = profile::Name::fast;
        const auto policy = decoder.bind_dense_profile(tier, {}, {},
            serve::ResidentArithmeticPolicy::served(tier, MiniForwardBackend::kBackendHip));
        if (!policy.hip_fixed_wmma())
            throw std::invalid_argument("--fixed-dense requires gfx1151 and STRIX_SERVE_WIDE_DENSE_GEMM_CANDIDATE=1");
    }
    if (decoder.max_verify_rows() != max_width) throw std::logic_error("verify width was declined");
    const bool folded = round_fold && decoder.set_prepared_round_fold(true);
    const auto admitted = decoder.set_verify_rows(level);
#if defined(__HIPCC__)
    decoder.set_window_programs(graph_replays);
#endif
    // Level 2 is admitted with the BF16 screened head (HIP); its lanes form screens up to `capacity` rows per pick.
    const unsigned capacity = decoder.lanes_pick_capacity();
    std::cout << "INFO verify rows level " << admitted << " (" << level << " selected), round fold "
              << (folded ? "on" : round_fold ? "declined" : "off") << ", lanes pick capacity " << capacity << '\n';
    // A fallback must not silently qualify the HIP verification route. CUDA deliberately declines it;
    // HIP level 2 may fall back to level 1 when the screened head cannot supply multiple lanes.
#if defined(__HIPCC__)
    const bool correct_level = level == 0U && !wide ? admitted == 0U :
                               level <= 1U ? admitted == 1U : (admitted == 1U || admitted == 2U);
#else
    const bool correct_level = admitted == 0U;
#endif
    if (!correct_level)
        throw std::logic_error("verify rows admission mismatch: selected " + std::to_string(level) +
                               ", admitted " + std::to_string(admitted));
    if ((admitted == 2U) != (capacity >= 2U)) throw std::logic_error("verify rows level 2 without its lanes capacity");
    if (served_window && (!decoder.set_slot_windows(true) || decoder.max_slot_window() != max_width))
        throw std::logic_error("served verify window admission mismatch");
    auto& programs = decoder.step_program_backend().programs();
    if (served_graphs) {
        decoder.allocate_slots(graph_slots);
        if (!programs.cohort_step_graphs())
            throw std::logic_error("served verify graph fixture needs cohort step graphs enabled");
    }
    const auto prompt = ids.first(prefix_rows);
    (void)decoder.prefill(prompt);

    std::vector<float> reference(std::size_t{decode_rows} * kOutputVocabulary);
    const auto serial_row = [&](unsigned row) {
        return std::span(reference).subspan(std::size_t{row} * kOutputVocabulary, kOutputVocabulary);
    };
    std::vector<unsigned> next(decode_rows);
    for (unsigned row = 0; row < decode_rows; ++row)
        next[row] = decoder.decode(ids[prefix_rows + row], serial_row(row));

    decoder.reset_gate_session();
    const auto graph_entries = static_cast<unsigned>(exec::kWidthGraphCacheEntries);
    const auto primary_graphs = std::min(max_width - 1U, graph_entries);
    if (served_graphs) {
        const auto prewarmed = decoder.prewarm_window_programs(true, true);
        if (prewarmed != primary_graphs + std::min((graph_slots - 1U) * primary_graphs, graph_entries))
            throw std::runtime_error("served verify prewarm did not retain the expected slot and width bindings");
    }
    const auto warm_captures = decoder.window_program_captures();
    (void)decoder.prefill(prompt);
    if (served_graphs) {
        decoder.prefill_slot(1U, prompt, true);
        const auto window = ids.subspan(prefix_rows, 2U);
        std::array<unsigned, 2U> top{};
        const auto runs = programs.window_runs();
        decoder.stage_slot_window(1U, window, top);
        if (decoder.window_program_captures() != warm_captures || programs.window_runs() != runs + 1U ||
            !std::equal(top.begin(), top.end(), next.begin()))
            throw std::runtime_error("served verify replay on slot 1 must match the eager picks");
        decoder.commit_slot_window(1U, window, 1U);
        const std::array slots{1U};
        std::array<unsigned, 1U> picked{};
        decoder.decode_slots(slots, window.last(1U), picked, true);
        std::vector<float> logits(kOutputVocabulary);
        decoder.read_slot_logits(0U, logits);
        if (picked.front() != next[1] ||
            std::memcmp(logits.data(), serial_row(1U).data(), serial_row(1U).size_bytes()) != 0)
            throw std::runtime_error("served verify replay on slot 1 changed continuation after a partial commit");

        decoder.prefill_slot(2U, prompt, true);
        const auto cold_window = ids.subspan(prefix_rows, max_width);
        std::array<unsigned, kMiniWideVerifyRows> cold_top{};
        const auto cold_picks = std::span(cold_top).first(max_width);
        decoder.stage_slot_window(2U, cold_window, cold_picks);
        if (decoder.window_program_captures() != warm_captures || programs.window_runs() != runs + 1U ||
            !std::equal(cold_picks.begin(), cold_picks.end(), next.begin()))
            throw std::runtime_error("served verify cache miss must run eagerly with identical picks");
        decoder.commit_slot_window(2U, cold_window, 0U);
        std::cout << "PASS Inkling Mini served window slot=1 replay and continuation, slot=2 eager miss\n";
    }
    std::vector<float> verified(std::size_t{max_width} * kOutputVocabulary);
    unsigned cursor = 0U;
    const auto storage_name = storage == weight::kQ8WeightStorage ? "q8_0" : "bf16";
    const auto moe = std::string(packed ? "packed" : "grouped") +
        (admitted == 2U ? " lanes-pick" : admitted != 0U ? " verify-rows" : "") + (folded ? " round-fold" : "") +
        (fixed_dense ? " fixed-dense-wmma" : "");
    unsigned lanes_windows = 0U, declined_windows = 0U;
    const auto test_window = [&](unsigned width, unsigned keep) {
        if (served_window) {
            const auto window = ids.subspan(prefix_rows + cursor, width);
            std::array<unsigned, kMiniWideVerifyRows> top{};
            const auto runs = programs.window_runs();
            decoder.stage_slot_window(0U, window, std::span(top).first(width));
            const auto expected = width - 1U <= primary_graphs ? 1U : 0U;
            if (served_graphs && (programs.window_runs() - runs != expected ||
                                  decoder.window_program_captures() != warm_captures))
                throw std::runtime_error("served verify replay mismatch at width " + std::to_string(width));
            for (unsigned row = 0; row < width; ++row)
                if (top[row] != next[cursor + row])
                    throw std::runtime_error("served verify mismatch at width " + std::to_string(width));
            decoder.commit_slot_window(0U, window, keep);
            cursor += keep;
            std::cout << "PASS Inkling Mini served window width=" << width << " keep=" << keep << '\n';
            return;
        }
        const auto window = ids.subspan(prefix_rows + cursor, width);
        // Level 2: windows 5 and 6 announce their scores (full head, bits against the serial rows); the others ask for
        // picks only (the lanes pick up to the capacity, the full head beyond it); the narrow ones commit none (2), some
        // (3) or all (4) of their rows (all three through the lanes pick on a device that screens four lanes).
        const bool picks_only = admitted == 2U && width != 5U && width != 6U && (!wide || width != max_width);
        const auto scores =
            picks_only ? std::span<float>{} : std::span(verified).first(std::size_t{width} * kOutputVocabulary);
        const bool expect_lanes = picks_only && width <= capacity;
        const auto run = [&] {
            const auto lanes_before = decoder.lanes_picks();
            const auto start = std::chrono::steady_clock::now();
            const auto result = decoder.forward_rows(window.data(), width, MiniResidentDecoder::LogitRows::all, scores);
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
            std::array<unsigned, kMiniWideVerifyRows> top{};
            decoder.read_top(result, width, top.data());
            if (decoder.lanes_picks() - lanes_before != (expect_lanes ? 1U : 0U))
                throw std::runtime_error("width " + std::to_string(width) +
                                         (expect_lanes ? ": the lanes pick did not run" : ": the lanes pick ran"));
            for (unsigned row = 0; row < width; ++row) {
                const bool bits_equal = picks_only || [&] {
                    const auto actual = scores.subspan(std::size_t{row} * kOutputVocabulary, kOutputVocabulary);
                    const auto expected = serial_row(cursor + row);
                    return std::memcmp(actual.data(), expected.data(), actual.size_bytes()) == 0;
                }();
                if (!bits_equal || top[row] != next[cursor + row])
                    throw std::runtime_error("verify mismatch: width " + std::to_string(width) +
                                             ", row " + std::to_string(row) + ", position " +
                                             std::to_string(prefix_rows + cursor + row));
            }
            return us;
        };
        const double initial = run();
        if (graph_replays) {
            std::array<double, 3> warm{};
            for (auto& elapsed : warm) {
                decoder.commit(0U);
                elapsed = run();
            }
            std::sort(warm.begin(), warm.end());
            std::cout << "WIDTH_GRAPH_VERIFY width=" << width << " initial_us=" << initial
                      << " warm_median_us=" << warm[1] << " warm_reps=" << warm.size() << '\n';
        }
        lanes_windows += expect_lanes ? 1U : 0U;
        declined_windows += picks_only && !expect_lanes ? 1U : 0U;
        decoder.commit(keep);
        cursor += keep;
        std::cout << "PASS Inkling Mini verify rows " << storage_name << ' ' << moe << " width=" << width
                  << (expect_lanes ? " lanes" : picks_only ? " picks-full-head" : "") << " keep=" << keep << '\n';
    };
    for (unsigned width = 2U; width <= max_width; ++width) {
        const auto keep = width > kMiniMaxVerifyRows ? (width == max_width ? width - 1U : width % 3U)
                        : admitted == 2U && width == 2U ? 0U : kept_rows[width - 2U];
        test_window(width, keep);
    }
    if (wide) {
        for (const unsigned keep : {0U, max_width / 2U, max_width})
            test_window(max_width, keep);
    }
    const auto actual = std::span(verified).first(kOutputVocabulary);
    if (decoder.decode(ids[prefix_rows + cursor], actual) != next[cursor] ||
        std::memcmp(actual.data(), serial_row(cursor).data(), actual.size_bytes()) != 0)
        throw std::runtime_error("decode mismatch after verify commits");
    std::cout << "PASS Inkling Mini verify continuation " << storage_name << ' ' << moe << '\n';
    if (admitted == 2U)
        std::cout << "INFO lanes pick windows " << lanes_windows << ", above capacity " << declined_windows << '\n';
}

}  // namespace strix::inkling2::test

int main(int argc, char** argv) {
    using namespace strix;
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--mixed-repair") {
            serve::test::mixed_verify_repair(8U);
            serve::test::mixed_verify_repair(64U);
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--chained-reply") {
            spec::test::chained_round_reply();
            return 0;
        }
#if !defined(__HIPCC__)
        // MODEL --slot-tape [--fast|--turbo]: taped partial commit on slots 1.. against the replay of the kept rows.
        if (argc >= 3 && std::string_view(argv[2]) == "--slot-tape") {
            const std::string_view arm = argc == 4 ? std::string_view(argv[3]) : std::string_view{};
            if (argc > 4 || (argc == 4 && arm != "--fast" && arm != "--turbo"))
                throw std::invalid_argument("expected MODEL --slot-tape [--fast|--turbo]");
            const auto tier = arm == "--turbo" ? profile::Name::turbo : arm == "--fast" ? profile::Name::fast
                                                                                        : profile::Name::standard;
            return inkling2::test::slot_tape_commit(argv[1], tier) == 0U ? 0 : 2;
        }
#endif
#if defined(__HIPCC__)
        if (argc == 5 && std::string_view(argv[2]) == "--qualification-boundary") {
            inkling2::test::qualification_boundary(argv[1], argv[3], argv[4]);
            return 0;
        }
        if (argc > 2 && std::string_view(argv[2]) == "--window-program")
            return inkling2::test::window_program_command(argv[1],
                std::span(argv + 3, static_cast<std::size_t>(argc - 3)));
#endif
        if (argc < 2)
            throw std::invalid_argument(
                "expected MODEL.safetensors [--qualify-q8] [--expert-batch-decode] [--verify-rows] [--lanes-pick] [--round-fold] [--wide] [--served-window] [--graph-replays] [--fixed-dense]");
        auto storage = weight::kBf16WeightStorage;
        bool packed = true, round_fold = false, wide = false, served_window = false;
        bool graph_replays = false, fixed_dense = false;
        unsigned level = 0U;
        for (int i = 2; i < argc; ++i) {
            const std::string_view option{argv[i]};
            if (option == "--qualify-q8") storage = weight::kQ8WeightStorage;
            else if (option == "--expert-batch-decode") packed = false;
            else if (option == "--verify-rows") level = 1U;
            else if (option == "--lanes-pick") level = 2U;
            else if (option == "--round-fold") round_fold = true;
            else if (option == "--wide") wide = true;
            else if (option == "--served-window") served_window = true;
            else if (option == "--graph-replays") graph_replays = true;
            else if (option == "--fixed-dense") fixed_dense = true;
            else throw std::invalid_argument("unknown option: " + std::string(option));
        }
        if (graph_replays && served_window && !inkling2::MiniForwardBackend::kBackendHip)
            throw std::invalid_argument("--served-window --graph-replays requires HIP");
        inkling2::test::verify_rows(argv[1], storage, packed, level, round_fold, wide, served_window, graph_replays, fixed_dense);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL Inkling Mini verify rows: " << error.what() << '\n';
        return 1;
    }
}
