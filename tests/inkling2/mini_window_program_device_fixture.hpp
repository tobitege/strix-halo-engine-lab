#pragma once

// Verify window program vs the eager verify pass on the same loaded weight and KV formats.
//
// Two decoders built alike step in lock step through the same windows: A runs every staged verify window eagerly
// (set_window_programs(false)), B through programs prewarmed at an empty frontier and replayed at later positions.
// After every window the fixture compares, in forward order, per visit: the convolution histories of
// each stream and the K/V rows the window wrote at its positions; then the final hidden rows, the DSpark tap rows and
// the picks. The FIRST differing item names the stage (visit = layer, stream or K/V, window row). Each window is
// compared three times: as staged, replayed at the same position after a discard (commit 0), and
// after the partial / full commit both decoders then make (a rollback rebuilds histories from the checkpoint and the
// window's convolution tape, so a tape the program recorded wrongly shows there). Widths 1..8 each appear several
// times at different positions (capture, then replays), with kept rows 0..K. Exit 0 PASS, 1 FIRST DIFF, 2 error.
//
// With a drafter (--dspark FILE, else the MTP block beside the checkpoint) each decoder also carries the command
// line's resident DSpark drafter, run between windows as in a drafting decode: after every commit (and after the
// prefill) both drafters start at the new anchor and propose one block, and the fixture compares what the drafter
// derives from the committed DSpark tap rows [0, committed): the Markov feature row and the proposals.
// The fixture compares the committed taps as well, including positions outside the current window.

#include "inkling2/inkling2_mini_resident_model.hpp"
#include "inkling2/inkling2_mini_draft_model.hpp"
#include "strix/model_data/inkling2_mini.hpp"
#include "strix/spec/draft/drafter_source.hpp"
#if defined(STRIX_INKLING2_STEP_PROGRAM)
#include "inkling2/inkling2_mini_program_cuda.hpp"
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::inkling2::test {

struct WindowItem {
    std::string what;
    std::vector<unsigned char> bytes;
};

template <class T>
inline std::vector<unsigned char> window_device_bytes(const T* device, std::size_t elements) {
    std::vector<unsigned char> bytes(elements * sizeof(T));
    if (!bytes.empty()) {
        mini_gpu::copy(bytes.data(), device, bytes.size(), mini_gpu::device_to_host, nullptr);
        mini_gpu::synchronize(nullptr);
    }
    return bytes;
}

// The state a window of `rows` rows at `first` leaves on slot 0 (staged or committed), in forward order.
inline std::vector<WindowItem> window_state(MiniResidentDecoder& decoder, unsigned first, unsigned rows,
                                            std::span<const unsigned> picks, bool with_hidden) {
    std::vector<WindowItem> items;
    const auto view = decoder.slot_view(0U);
    const auto history = window_device_bytes(view.history.data(), view.history.size());
    for (const auto visit : MiniSessionStatePlan::visits()) {
        const auto& layout = view.plan.visit(visit);
        const auto layer = std::to_string(visit.logical_layer);
        for (std::size_t stream = 0; stream < layout.convolution_offsets.size(); ++stream) {
            const auto elements = static_cast<std::size_t>(layout.convolution_elements(stream));
            if (elements == 0U) continue;
            const auto begin = history.begin() + static_cast<std::ptrdiff_t>(layout.convolution_offsets[stream] * sizeof(float));
            items.push_back({"visit " + layer + " convolution history stream " + std::to_string(stream),
                             std::vector<unsigned char>(begin, begin + static_cast<std::ptrdiff_t>(elements * sizeof(float)))});
        }
        if (layout.kv_rows == 0U) continue;
        const auto cache = session::slice_kv_visit(view.plan, visit, view.kv);
        for (unsigned row = 0; row < rows; ++row) {
            const unsigned position = first + row;
            for (const bool value : {false, true}) {
                std::vector<unsigned char> bytes;
                if (cache.host_pages) {
                    const auto slot = attn::kv_grouped_rows::physical_slot(position, layout.kv.ring);
                    const auto stride = layout.kv_row_words() * sizeof(std::uint16_t);
                    const auto payload = static_cast<std::size_t>(kv::bytes_per_token(cache.form,
                        {layout.kv.width / layout.head_dim, layout.head_dim}) / 2U);
                    bytes = window_device_bytes(cache.host_pages.row(slot, value, stride), payload);
                } else {
                    const auto* base = value ? cache.values : cache.keys;
                    bytes = window_device_bytes(base + attn::cache_rows::row_offset(layout.kv, position),
                                                layout.kv.width);
                }
                items.push_back({"visit " + layer + (value ? " V row " : " K row ") + std::to_string(row),
                                 std::move(bytes)});
            }
        }
    }
    if (with_hidden) {
        const auto hidden = decoder.last_hidden_rows(rows);
        for (unsigned row = 0; row < rows; ++row)
            items.push_back({"final hidden row " + std::to_string(row),
                             window_device_bytes(hidden.data() + std::size_t{row} * kHiddenWidth, kHiddenWidth)});
    }
    const auto taps = decoder.draft_tap_plane();
    const auto tap_row = static_cast<std::size_t>(MiniDSparkTapPlan::elements(1U));
    for (unsigned row = 0; row < rows && !taps.empty(); ++row) {
        const auto at = static_cast<std::size_t>(MiniDSparkTapPlan::elements(first + row));
        if (at + tap_row > taps.size()) break;
        items.push_back({"DSpark tap row " + std::to_string(row), window_device_bytes(taps.data() + at, tap_row)});
    }
    for (std::size_t row = 0; row < picks.size(); ++row) {
        WindowItem pick{"pick row " + std::to_string(row), std::vector<unsigned char>(sizeof(unsigned))};
        std::memcpy(pick.bytes.data(), &picks[row], sizeof(unsigned));
        items.push_back(std::move(pick));
    }
    return items;
}

struct WindowCompare {
    bool failed = false;
    std::string first;
    unsigned items = 0U, differing = 0U;
};

// Compares item by item; the first difference (forward order) is the reported stage.
inline void compare_window(const std::vector<WindowItem>& eager, const std::vector<WindowItem>& program,
                           const std::string& where, WindowCompare& result) {
    if (eager.size() != program.size()) throw std::logic_error("window state shapes differ: " + where);
    unsigned differing = 0U;
    std::string first, names;
    for (std::size_t i = 0; i < eager.size(); ++i) {
        ++result.items;
        if (eager[i].what != program[i].what || eager[i].bytes.size() != program[i].bytes.size())
            throw std::logic_error("window state layouts differ: " + where);
        if (eager[i].bytes == program[i].bytes) continue;
        if (differing++ == 0U) {
            const auto& a = eager[i].bytes;
            const auto& b = program[i].bytes;
            std::size_t byte = 0;
            while (byte < a.size() && a[byte] == b[byte]) ++byte;
            char detail[160];
            std::snprintf(detail, sizeof(detail), " (byte %zu of %zu: eager 0x%02x program 0x%02x)", byte, a.size(),
                          static_cast<unsigned>(a[byte]), static_cast<unsigned>(b[byte]));
            first = eager[i].what + detail;
        }
        if (differing <= 6U) names += (names.empty() ? "" : "; ") + eager[i].what;
    }
    if (differing == 0U) return;
    result.differing += differing;
    std::cout << "WINFIX DIFF " << where << ": " << differing << " of " << eager.size() << " items; first: " << first
              << "; items: " << names << (differing > 6U ? "; ..." : "") << '\n';
    if (!result.failed) {
        result.failed = true;
        result.first = where + ": " + first;
    }
}

inline unsigned window_token(unsigned trial, unsigned index) {
    return 1000U + (trial * 7919U + index * 173U + index / 13U) % 20000U;
}

// The windows: every width 1..8 several times at advancing positions, kept rows from discard (0) to full (K).
struct WindowTrial {
    unsigned width, keep;
};
inline constexpr std::array<WindowTrial, 22> kWindowTrials{{
    {2, 1}, {3, 2}, {4, 4}, {5, 1}, {6, 3}, {7, 7}, {8, 2}, {8, 8}, {2, 2}, {5, 0}, {5, 5}, {8, 1},
    {3, 3}, {1, 1}, {8, 5}, {4, 2}, {6, 6}, {7, 3}, {2, 0}, {8, 8}, {8, 4}, {6, 1},
}};
inline constexpr unsigned kWindowPromptRows = 658U;  // the q51 code prompt length
inline constexpr unsigned kWindowContext = 2048U;
inline constexpr unsigned kWindowChunk = 512U;

struct WindowFixtureOptions {
    bool screened = true;
    bool hybrid = false;
    bool paged = false;
    bool switch_expert_banks = false;
    std::string_view dspark;
    kv::Form kv_form = kv::Form::bf16;
    profile::Name tier = profile::Name::standard;
};

inline std::unique_ptr<MiniResidentDecoder> window_decoder(const char* checkpoint, bool programs, bool wide,
                                                          const WindowFixtureOptions& options) {
    MiniWeightOptions weight_options;
    weight_options.tier.profile = options.tier;
    constexpr bool hip = MiniForwardBackend::kBackendHip;
    weight_options.tier.backend = hip ? "hip" : "cuda";
    const auto tier = resolve_mini_profile(weight_options, true);
    const auto experts = mini_expert_nvfp4_policy(tier);
    require_mini_expert_consumer(tier, true, hip);
    const bool alternate = mini_expert_width_trial(tier);
    if (alternate != options.switch_expert_banks)
        throw std::invalid_argument("--switch-expert-banks requires STRIX_MOE_EXPERTS_NVFP4=optimal21-width");

    const auto tensor = mini_tensor_weights(tier, hip);
    const unsigned max_rows = mini_verify_limit(wide, true);
    auto decoder = std::make_unique<MiniResidentDecoder>(checkpoint, kWindowContext, kWindowChunk, true,
        true, weight::RoleStorage{}, max_rows, true, 1U, 0U, experts.has_value(), false,
        false, MiniLowBitRows{}, 0U, wide, false, options.kv_form, 0U, false, 0U, 0U, options.paged,
        tensor, experts.value_or(weight::microscaled::Nvfp4ScaleSearch::mse_radius2), std::filesystem::path{}, false, false, alternate);
    decoder->set_attention_projected_bias(true);
    (void)decoder->set_screened_head(options.screened);
    if constexpr (hip) (void)decoder->set_verify_rows(options.screened ? 2U : 1U);
    decoder->set_window_programs(programs);
    return decoder;
}

inline constexpr std::uint32_t kWindowDrafts = 7U;  // the command line's deepest model draft (8-row window)

// A drafting decode's committed taps, Markov feature row and proposals for `anchor` at the committed frontier.
inline std::vector<WindowItem> drafter_state(MiniResidentDecoder& decoder, MiniResidentDSpark& drafter,
                                             unsigned anchor, std::vector<std::uint32_t>& proposals) {
    std::vector<WindowItem> items;
    const auto taps = decoder.committed_taps();
    const auto tap_row = static_cast<std::size_t>(MiniDSparkTapPlan::elements(1U));
    const auto bytes = window_device_bytes(taps.data(), taps.size());
    const auto row_bytes = tap_row * sizeof(std::uint16_t);
    for (std::size_t row = 0; row * row_bytes < bytes.size(); ++row) {
        const auto begin = bytes.begin() + static_cast<std::ptrdiff_t>(row * row_bytes);
        items.push_back({"committed DSpark tap row at position " + std::to_string(row),
                         std::vector<unsigned char>(begin, begin + static_cast<std::ptrdiff_t>(row_bytes))});
    }
    const auto committed = static_cast<std::uint32_t>(taps.size() / tap_row);
    drafter.start(anchor, committed);
    drafter.draft({}, kWindowDrafts, proposals);
    if (proposals.empty()) throw std::logic_error("DSpark fixture did not run a draft");
    const auto markov = drafter.markov_feature_row();
    items.push_back({"DSpark Markov feature row", window_device_bytes(markov.data(), markov.size())});
    // Fixed size (a shorter block pads with ~0) so the two sides always compare item by item.
    std::array<std::uint32_t, kWindowDrafts> padded{};
    padded.fill(~0U);
    std::copy_n(proposals.begin(), std::min<std::size_t>(proposals.size(), padded.size()), padded.begin());
    WindowItem block{"drafter proposals", std::vector<unsigned char>(sizeof(padded))};
    std::memcpy(block.bytes.data(), padded.data(), block.bytes.size());
    items.push_back(std::move(block));
    return items;
}

inline std::string window_ids(const std::vector<std::uint32_t>& ids) {
    std::string text;
    for (const auto id : ids) text += (text.empty() ? "" : ",") + std::to_string(id);
    return "[" + text + "]";
}

inline int window_program_identity(const char* checkpoint, const WindowFixtureOptions& options) {
    const bool wide = mini_verify_limit(true) == kMiniWideVerifyRows;
    if (options.hybrid && (options.paged || options.tier != profile::Name::standard))
        throw std::invalid_argument("--hybrid requires the exact linear-KV fixture");
    auto eager_owner = window_decoder(checkpoint, false, wide, options);
    auto program_owner = window_decoder(checkpoint, true, wide, options);
    auto& eager = *eager_owner;
    auto& program = *program_owner;
#if defined(STRIX_INKLING2_STEP_PROGRAM)
    // --hybrid: both decoders bind the command line's plain-row route (the CUDA step program over the decoder's state,
    // its default forms, recording the DSpark taps); a plain row then runs between windows (q53 ran this way).
    std::optional<MiniCudaProgramDecoder> eager_plain, program_plain;
    if (options.hybrid) {
        eager_plain.emplace(eager, true, mini_latency_forms(kMiniDefaultForms));
        program_plain.emplace(program, true, mini_latency_forms(kMiniDefaultForms));
        eager.set_plain_row_route([&](unsigned id, std::span<float> logits) { return eager_plain->decode(id, logits); });
        program.set_plain_row_route([&](unsigned id, std::span<float> logits) { return program_plain->decode(id, logits); });
    }
    std::cout << "WINFIX plain rows " << (options.hybrid ? "step program between windows" : "none") << '\n';
#else
    if (options.hybrid) throw std::invalid_argument("--hybrid needs the CUDA step program build");
#endif
    // The command line's drafter: an explicit file, else the MTP block beside the checkpoint when present.
    const auto drafter_file = spec::resolve_drafter_file({.file = options.dspark, .off = false, .speculating = true},
                                                         checkpoint, model_data::inkling2_mini::drafter::policy::drafter);
    std::optional<MiniResidentDSpark> eager_drafter, program_drafter;
    if (!drafter_file.path.empty()) {
        eager_drafter.emplace(eager, kWindowContext, drafter_file.path);
        program_drafter.emplace(program, kWindowContext, drafter_file.path);
    }
    std::cout << "WINFIX drafter " << (drafter_file.path.empty() ? std::string("none") : drafter_file.path) << '\n';
    unsigned drafts_compared = 0U, drafts_differing = 0U;
    std::vector<std::uint32_t> proposals_eager, proposals_program;
    const auto max_rows = program.max_verify_rows();
    const auto prewarmed = program.prewarm_window_programs();
    if (prewarmed != max_rows - 1U) throw std::runtime_error("verify prewarm did not capture every taped width");
    std::cout << "WINFIX profile " << profile::name(options.tier) << " KV " << kv::name(options.kv_form)
              << " page_rows " << program.paged_kv_block_rows() << " prewarmed " << prewarmed << '\n';
    const unsigned prompt_rows = wide ? 1022U : (options.paged ? 638U : kWindowPromptRows);
    std::vector<unsigned> prompt(prompt_rows);
    for (unsigned i = 0; i < prompt.size(); ++i) prompt[i] = window_token(0U, i);
    unsigned token = eager.prefill(prompt);
    if (program.prefill(prompt) != token) {
        std::cout << "WINFIX FIRST DIFF prefill pick (both eager: the decoders differ before any window)\n";
        return 1;
    }
    WindowCompare result;
    compare_window(window_state(eager, 0U, 0U, {}, false), window_state(program, 0U, 0U, {}, false), "after prefill",
                   result);
    const auto compare_drafters = [&](unsigned anchor, const std::string& where) {
        if (!eager_drafter || !program_drafter) return;
        const auto drafted_eager = drafter_state(eager, *eager_drafter, anchor, proposals_eager);
        const auto drafted_program = drafter_state(program, *program_drafter, anchor, proposals_program);
        compare_window(drafted_eager, drafted_program, where + " drafter", result);
        ++drafts_compared;
        const bool same = proposals_eager == proposals_program;
        drafts_differing += same ? 0U : 1U;
        std::cout << "WINFIX DRAFT " << where << " anchor " << anchor << " eager " << window_ids(proposals_eager)
                  << (same ? " == " : " != ") << "program " << window_ids(proposals_program) << '\n';
    };
    compare_drafters(token, "after prefill");
    const auto plain_input = token;
    token = eager.decode(plain_input, {});
    if (program.decode(plain_input, {}) != token)
        throw std::runtime_error("initial plain decode differs");
    compare_window(window_state(eager, prompt_rows, 1U, {}, true),
                   window_state(program, prompt_rows, 1U, {}, true), "after initial plain decode", result);
    auto& graphs = program.step_program_backend().programs().window_graphs();
    std::vector<WindowTrial> trials(kWindowTrials.begin(), kWindowTrials.end());
    if (wide) {
        for (unsigned width = kMiniMaxVerifyRows + 1U; width < max_rows; ++width) trials.push_back({width, width - 1U});
        for (unsigned keep = 0U; keep <= max_rows; ++keep) trials.push_back({max_rows, keep});
    }
    std::vector<unsigned> replays(max_rows + 1U);
    unsigned position = prompt_rows + 1U;
    std::vector<unsigned> ids;
    for (std::size_t trial = 0; trial < trials.size(); ++trial) {
        const bool alternate = options.switch_expert_banks && (trial / 4U) % 2U != 0U;
        eager.set_request_expert_weights(alternate);
        program.set_request_expert_weights(alternate);
        const auto [width, keep] = trials[trial];
        ids.assign(width, 0U);
        ids[0] = token;
        for (unsigned row = 1; row < width; ++row) ids[row] = window_token(static_cast<unsigned>(trial) + 1U, row);
        const auto tag = "trial " + std::to_string(trial) + " K=" + std::to_string(width) + " pos=" +
                         std::to_string(position) + (alternate ? " coda" : "");
        std::array<unsigned, kMiniWideVerifyRows> top_eager{}, top_program{};
        const auto run = [&](MiniResidentDecoder& decoder, std::span<unsigned> top) {
            const auto rows = decoder.forward_rows(ids.data(), width, MiniResidentDecoder::LogitRows::all);
            decoder.read_top(rows, width, top.data());
            return window_state(decoder, position, width, std::span<const unsigned>(top.data(), width), true);
        };
        const auto staged = run(eager, top_eager);
        const auto before = graphs.instantiations();
        // window_replayed() is cleared when the append ends: count runs through the monotonic counter.
        const auto runs_before = program.step_program_backend().programs().window_runs();
        const auto first_run = run(program, top_program);
        const bool replayed = program.step_program_backend().programs().window_runs() != runs_before;
        if (width > 1U && (!replayed || (!options.switch_expert_banks && graphs.instantiations() != before)))
            throw std::runtime_error("width " + std::to_string(width) + " did not run its graph");
        compare_window(staged, first_run, tag + (graphs.instantiations() != before ? " captured" : " staged"), result);
        // The same window again at the same position after a discard: the second replay of this width's program.
        program.commit(0U);
        const auto captures_after_first = graphs.instantiations();
        const auto runs_second = program.step_program_backend().programs().window_runs();
        const auto second_run = run(program, top_program);
        compare_window(staged, second_run, tag + " replay at the same position", result);
        const bool replayed_again = program.step_program_backend().programs().window_runs() != runs_second;
        if (width > 1U && (!replayed_again || graphs.instantiations() != captures_after_first))
            throw std::runtime_error("width " + std::to_string(width) + " lost its graph after discard");
        replays[width] += (replayed ? 1U : 0U) + (replayed_again ? 1U : 0U);
        eager.commit(keep);
        program.commit(keep);
        compare_window(window_state(eager, position, keep, {}, false), window_state(program, position, keep, {}, false),
                       tag + " after commit keep=" + std::to_string(keep), result);
        compare_drafters(keep != 0U ? top_eager[keep - 1U] : token, tag + " after commit keep=" + std::to_string(keep));
        std::cout << "WINFIX " << tag << " keep=" << keep << " program " << (replayed ? "ran" : "declined")
                  << " picks " << top_eager[0] << (top_eager[0] == top_program[0] ? " == " : " != ") << top_program[0]
                  << '\n';
        position += keep;
        if (keep != 0U) token = top_eager[keep - 1U];
#if defined(STRIX_INKLING2_STEP_PROGRAM)
        // The hybrid route of the command line: the speculator's plain row between drafting passes runs on the step
        // program over each decoder's own state (decode_committed_row), then the drafter reads and proposes again.
        if (eager_plain) {
            const auto next_eager = eager.decode_committed_row(token, {});
            const auto next_program = program.decode_committed_row(token, {});
            std::cout << "WINFIX " << tag << " plain row pos=" << position << " picks " << next_eager
                      << (next_eager == next_program ? " == " : " != ") << next_program << '\n';
            if (next_eager != next_program && !result.failed) {
                result.failed = true;
                result.first = tag + " plain row pick";
            }
            position += 1U;
            token = next_eager;
            compare_drafters(token, tag + " after plain row");
        }
#endif
    }
    std::vector<float> logits_eager(kOutputVocabulary), logits_program(kOutputVocabulary);
    const auto next_eager = eager.decode(token, logits_eager);
    const auto next_program = program.decode(token, logits_program);
    if (next_eager != next_program ||
        std::memcmp(logits_eager.data(), logits_program.data(), logits_eager.size() * sizeof(float)) != 0) {
        std::cout << "WINFIX DIFF continuation decode at pos=" << position << ": picks " << next_eager << " / "
                  << next_program << '\n';
        if (!result.failed) {
            result.failed = true;
            result.first = "continuation decode logits";
        }
    }
    for (unsigned width = 2U; width < replays.size(); ++width) {
        std::cout << "WINFIX width " << width << " program runs " << replays[width] << " nodes " << graphs.nodes(width)
                  << '\n';
        if (replays[width] == 0U) {
            std::cout << "WINFIX RESULT INVALID: window program declined at width " << width << '\n';
            return 2;
        }
    }
    std::cout << "WINFIX instantiations " << graphs.instantiations() << " compared items " << result.items
              << " differing " << result.differing << '\n';
    std::cout << "WINFIX drafts compared " << drafts_compared << " proposals differing " << drafts_differing << '\n';
    if (result.failed) {
        std::cout << "WINFIX RESULT FAIL FIRST DIFF " << result.first << '\n';
        return 1;
    }
    std::cout << "WINFIX RESULT PASS: every window (captured, replayed at the same and at other positions, after "
                 "commits 0..K) equals the eager verify pass bit for bit\n";
    return 0;
}

inline int window_program_command(const char* checkpoint, std::span<char*> args) {
    WindowFixtureOptions options;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string_view option{args[i]};
        if (option == "--full-head") options.screened = false;
        else if (option == "--hybrid") options.hybrid = true;
        else if (option == "--switch-expert-banks") options.switch_expert_banks = true;
        else if (option == "--dspark" && i + 1U < args.size()) options.dspark = args[++i];
        else if (option == "--profile" && i + 1U < args.size()) options.tier = profile::parse(args[++i]);
        else if (option == "--paged-kv" && i + 1U < args.size()) {
            const std::string_view form{args[++i]};
            using enum kv::Form;
            constexpr std::array formats{bf16, int8_token, int4_g16, e4m3_e8m0_g32, nvfp4_g16_row, nvfp4_g16_paged};
            const auto match = std::ranges::find_if(formats, [&](auto candidate) { return kv::name(candidate) == form; });
            if (match == formats.end()) throw std::invalid_argument("unsupported paged KV form: " + std::string(form));
            options.paged = true;
            options.kv_form = *match;
        } else throw std::invalid_argument("unknown option: " + std::string(option));
    }
    if (options.kv_form != kv::Form::bf16 && options.tier != profile::Name::fast && options.tier != profile::Name::turbo)
        throw std::invalid_argument("quantized KV requires --profile fast or turbo");
    return window_program_identity(checkpoint, options);
}

}  // namespace strix::inkling2::test
