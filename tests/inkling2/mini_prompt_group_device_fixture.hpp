#pragma once

// Grouped prompt prefill (serve::FixedKvCohort::prefill_group over MiniResidentDecoder::prefill_group_first) against each
// member's solo prefill (prefill_slot_first through the same adapter), bit for bit: first id, the last row's scores,
// committed frontier, the live K/V rows of every visit and the recurrent histories of the member's slot, then two decode
// steps (ids and scores) of every lane. The prompt list may end with (or contain) a member of at most
// kMiniGroupSoloRows rows: the scheduler's plan refuses it into a solo prefill and the decoder refuses it when a group
// carries it. Needs the model checkpoint; HIP and CUDA (one shared decoder rule).
//
//   strix-{hip,cuda}-inkling2-mini-prompt-group-test MODEL.safetensors [--chunk N] [--context N] [--prompts LIST]
//       [--screened] [--sliced | --co-forward [--sp4-head] | --stage-programs [--sp4-head] | --packed-chunks] [--paged] [--nvfp4 | --coda] [--iu4-fallback] [--tensor-attention] [--prefill-replay] [--taps | --slot0-taps | --dflash PATH]
//
// --sp4-head (HIP, with --co-forward or --stage-programs): parity on the served FAST decode-only SP4 head arm
// (STRIX_INK_LOWBIT_HEAD=sp4t through the shared loader; BF16 prompt image, fixed SP4 decode image).
//
// Defaults: the served route's 8192-row chunk clamped to the context (4096), prompts 666,1885,40,10 (one pass of 2591
// rows, the 10-row prompt alone). With --chunk 2048 the same prompts run as two passes (666 + ... never splitting a
// member). --sliced exercises the experimental shared projection passes with the same BF16 operands and checks
// whether their state and scores are bitwise identical to the solo reference.

#include "inkling2/inkling2_mini_resident_cohort.hpp"
#include "inkling2/inkling2_mini_draft_model.hpp"
#include "inkling2/inkling2_mini_serve_options.hpp"
#include "inkling2/inkling2_mini_serve_preset.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/prefill_group.hpp"
#include "strix/serve/resident_plan.hpp"
#if defined(__HIPCC__)
#include "inkling2/inkling2_mini_weight_device.hpp"
#include "strix/serve/fixed_weight_image.hpp"
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::inkling2::test {

using GroupFixtureCohort = serve::FixedKvCohort<MiniResidentDecoder>;
enum class ExpertImage { checkpoint, nvfp4, coda };

// What one slot holds after its prompt: everything the next steps read.
struct MemberImage {
    unsigned top = 0;
    unsigned committed = 0;
    std::vector<float> scores;
    std::vector<std::uint16_t> kv;  // the live K / V rows of every visit, keys then values
    std::vector<float> history;
    std::vector<std::uint16_t> taps;
    std::vector<std::uint32_t> draft;
};

inline unsigned group_token(unsigned member, unsigned index) {
    return 1000U + (index * 173U + member * 7919U + index / 13U) % 20000U;
}

inline std::vector<unsigned> group_prompt(unsigned member, unsigned rows) {
    std::vector<unsigned> ids(rows);
    for (unsigned i = 0; i < rows; ++i) ids[i] = group_token(member, i);
    return ids;
}

inline void copy_image(MiniResidentDecoder& decoder, unsigned slot, MemberImage& image) {
    const auto view = decoder.slot_view(slot);
    image.committed = view.committed;
    image.kv.clear();
    const auto copy_kv = [&](const void* input, std::size_t bytes) {
        const auto start = image.kv.size();
        image.kv.resize(start + bytes / sizeof(std::uint16_t));
        mini_gpu::copy(image.kv.data() + start, input, bytes, mini_gpu::device_to_host, decoder.stream());
        decoder.synchronize();
    };
    for (const auto visit : MiniSessionStatePlan::visits()) {
        const auto& layout = view.plan.visit(visit);
        const auto kv = session::slice_kv_visit(view.plan, visit, view.kv);
        const auto spans = attn::cache_rows::checkpoint_spans(layout.kv, view.committed, layout.window);
        const auto words = layout.kv_row_words();
        for (const bool value : {false, true}) {
            for (unsigned i = 0; i < spans.count; ++i) {
                const auto [start, rows] = spans.span[i];
                if (kv.host_pages) {
                    session::visit_page_regions(kv.host_pages, static_cast<unsigned>(start), rows,
                        value, words * sizeof(std::uint16_t), [&](auto region) {
                            copy_kv(region.data(), region.size_bytes());
                        });
                } else {
                    const auto* plane = value ? kv.values : kv.keys;
                    if (!plane) throw std::logic_error("missing slot KV");
                    copy_kv(plane + start * words, rows * words * sizeof(std::uint16_t));
                }
            }
        }
    }
    image.history.resize(view.history.size());
    mini_gpu::copy(image.history.data(), view.history.data(), view.history.size_bytes(), mini_gpu::device_to_host, nullptr);
    mini_gpu::synchronize(nullptr);
}

inline MemberImage image_of(GroupFixtureCohort& cohort, MiniResidentDecoder& decoder, unsigned slot) {
    MemberImage image;
    image.top = cohort.prefill_top(slot);
    const auto scores = cohort.read_final_logits(slot);
    image.scores.assign(scores.begin(), scores.end());
    copy_image(decoder, slot, image);
    return image;
}

inline std::vector<std::uint16_t> copy_taps(MiniResidentDecoder& decoder, std::span<const std::uint16_t> taps,
                                            unsigned rows) {
    if (taps.size() != MiniDSparkTapPlan::elements(rows)) throw std::logic_error("missing committed tap rows");
    std::vector<std::uint16_t> host(taps.size());
    mini_gpu::copy(host.data(), taps.data(), taps.size_bytes(), mini_gpu::device_to_host, decoder.stream());
    decoder.synchronize();
    return host;
}

// Empty: identical; else the first difference.
inline std::string difference(const MemberImage& a, const MemberImage& b) {
    if (a.top != b.top) return "first id " + std::to_string(a.top) + " vs " + std::to_string(b.top);
    if (a.committed != b.committed) return "committed rows";
    if (a.scores.size() != b.scores.size() ||
        std::memcmp(a.scores.data(), b.scores.data(), a.scores.size() * sizeof(float)) != 0)
        return "last-row scores";
    if (a.kv.size() != b.kv.size() || std::memcmp(a.kv.data(), b.kv.data(), a.kv.size() * sizeof(std::uint16_t)) != 0)
        return "K/V rows";
    if (a.history.size() != b.history.size() ||
        std::memcmp(a.history.data(), b.history.data(), a.history.size() * sizeof(float)) != 0)
        return "convolution histories";
    if (a.taps != b.taps) return "draft tap bytes";
    if (a.draft != b.draft) return "DFlash proposed IDs";
    return {};
}

inline std::uint64_t prefill_digest(const MemberImage& image) {
    auto digest = serve::resident::kFnv64Offset;
    const auto add = [&](auto values) {
        const auto bytes = std::as_bytes(values);
        if (!bytes.empty())
            digest = serve::resident::fnv1a64({reinterpret_cast<const char*>(bytes.data()), bytes.size()}, digest);
    };
    add(std::span(&image.top, 1U));
    add(std::span(&image.committed, 1U));
    add(std::span(image.scores));
    add(std::span(image.kv));
    add(std::span(image.history));
    add(std::span(image.taps));
    add(std::span(image.draft));
    return digest;
}

inline std::vector<unsigned> parse_prompt_list(std::string_view list) {
    std::vector<unsigned> rows;
    unsigned value = 0;
    bool digits = false;
    for (const char c : list) {
        if (c >= '0' && c <= '9') {
            value = value * 10U + static_cast<unsigned>(c - '0');
            digits = true;
        } else if (c == ',' && digits) {
            rows.push_back(value);
            value = 0;
            digits = false;
        } else {
            throw std::invalid_argument("bad --prompts list");
        }
    }
    if (!digits) throw std::invalid_argument("bad --prompts list");
    rows.push_back(value);
    for (const auto n : rows)
        if (n == 0U) throw std::invalid_argument("bad --prompts length");
    return rows;
}

inline int phase_program_parity(GroupFixtureCohort& cohort, MiniResidentDecoder& decoder,
                                const std::vector<std::vector<unsigned>>& prompts, bool lane_taps, bool sp4_head,
                                bool packed_only, bool stages) {
    if (!packed_only) {
        decoder.set_co_forward(true, stages);
        const auto limits = cohort.forward_prompt_rows();
        if (!limits.phase_programs) throw std::logic_error("phase programs refused");
        if (sp4_head && (!limits.decode_compact || limits.prefill_compact))
            throw std::logic_error("the SP4 head arm must prefill on the incumbent image and decode on the compact image");
    }
    const auto members = static_cast<unsigned>(prompts.size());
    std::vector<std::uint64_t> cuts(members);
    for (unsigned i = 1U; i < members; ++i)
        cuts[i] = serve::co_forward_piece_rows(prompts[i].size(), 96U, decoder.prefill_piece_rule());
    const auto run = [&](bool mixed, bool discard) {
        const unsigned base = mixed ? members : 0U;
        cohort.prefill(base, prompts.front(), true);
        unsigned pending = cohort.prefill_top(base);
        std::vector<MemberImage> images(members + 1U);
        bool grouped = false;
        const auto read_prompt = [&](unsigned slot) {
            auto image = image_of(cohort, decoder, slot);
            if (lane_taps) {
                const MiniDFlashTarget target{decoder};
                image.taps = copy_taps(decoder, target.lane_taps(slot, image.committed), image.committed);
            }
            images[slot - base] = std::move(image);
        };
        for (const bool first : {true, false}) {
            std::vector<serve::CohortPrompt> chunks;
            for (unsigned i = 1U; i < members; ++i) {
                const auto ids = std::span(prompts[i]);
                const auto tokens = first ? ids.first(cuts[i]) : ids.subspan(cuts[i]);
                if (!tokens.empty())
                    chunks.push_back({base + i, tokens, first, 0U, !first || tokens.size() == ids.size(), ids.size(), true});
            }
            auto& anchor = images[first ? 0U : members];
            const unsigned window = stages && !first ? 3U : 1U;
            const serve::CohortGroup groups[] = {{base, window, true}};
            const std::array ids{pending, 37U, 55U};
            const auto tokens = std::span(ids).first(window);
            const unsigned keep[] = {discard && window > 1U ? 0U : 1U};
            std::array<unsigned, 3U> picks{};
            const auto top = std::span(picks).first(window);
            if (mixed && !packed_only && !chunks.empty()) {
                std::ranges::reverse(chunks);
                if (stages && !cohort.admits_staged_programs(chunks, groups, tokens.size()))
                    throw std::logic_error("stage programs declined for fixture packet");
                cohort.verify_with_prompts(chunks, groups, tokens, top);
                if (stages && cohort.verify_work().passes != 1U)
                    throw std::logic_error("stage program fixture used phase fallback");
                grouped = grouped || cohort.verify_work().passes < chunks.size() + 1U;
                for (const auto& member : chunks)
                    if (member.final) read_prompt(member.lane);
            } else {
                std::span<const serve::CohortPrompt> remaining(chunks);
                while (mixed && packed_only && remaining.size() > 1U) {
                    const auto count = cohort.packable_prompt_prefix(remaining);
                    if (count < 2U) break;
                    const auto packed = remaining.first(count);
                    cohort.prefill_packed_prompts(packed);
                    if (cohort.verify_work().passes != 1U) throw std::logic_error("packed chunks split into multiple passes");
                    grouped = true;
                    for (const auto& member : packed)
                        if (member.final) read_prompt(member.lane);
                    remaining = remaining.subspan(count);
                }
                for (const auto& member : remaining) {
                    cohort.prefill_request(member.lane, member.tokens, member.first,
                                           {member.prompt_rows, member.positions, member.final});
                    if (member.final) read_prompt(member.lane);
                }
                cohort.verify(groups, tokens, top);
            }
            anchor.top = pending = top[0];
            for (unsigned row = 0U; row < window; ++row) {
                const auto scores = window == 1U ? cohort.read_final_logits(base) : cohort.read_row_logits(base, row);
                anchor.scores.insert(anchor.scores.end(), scores.begin(), scores.end());
            }
            cohort.commit(keep);
            copy_image(decoder, base, anchor);
            if (stages && lane_taps) {
                const MiniDFlashTarget target{decoder};
                anchor.taps = copy_taps(decoder, target.lane_taps(base, anchor.committed), anchor.committed);
            }
        }
        if (mixed && !grouped) throw std::logic_error("test did not share prompt launches");
        return images;
    };
    for (const bool discard : {false, true}) {
        if (discard && !stages) break;
        const auto separate = run(false, discard);
        const auto together = run(true, discard);
        for (unsigned i = 0U; i <= members; ++i) {
            if (const auto why = difference(separate[i], together[i]); !why.empty()) {
                std::cerr << "FAIL co-forward member " << i << ": " << why << '\n';
                return 1;
            }
        }
    }
    std::cout << (packed_only ? "packed chunks" : stages ? "stage programs" : "phase programs")
              << ": identical picks, logits, KV, histories and bound prompt taps"
              << (sp4_head ? " (images prefill=incumbent decode=compact)" : "") << '\n';
    return 0;
}

inline int prompt_group(const char* checkpoint, unsigned context, unsigned chunk, const std::vector<unsigned>& lengths,
                         bool screened_head, bool sliced, bool paged, bool lane_taps, bool slot0_taps,
                         const std::string& dflash, ExpertImage expert_image, bool iu4_fallback, bool tensor_attention,
                         bool phase_programs, bool prefill_replay, bool sp4_head, bool packed_chunks, bool stages) {
    const unsigned n = static_cast<unsigned>(lengths.size());
    if (n < 2U || 2U * n > 16U) throw std::invalid_argument("expected 2..8 prompts");
    if (prefill_replay && !serve::resident_prefill_graph())
        throw std::invalid_argument("--prefill-replay requires STRIX_RESIDENT_PREFILL_GRAPH=1");
    chunk = std::min(chunk, context);
#if defined(__HIPCC__)
    constexpr bool hip = true;
#else
    constexpr bool hip = false;
#endif
    if (stages && !hip) throw std::invalid_argument("--stage-programs requires HIP");
    const bool narrow = expert_image != ExpertImage::checkpoint;
    if (narrow && (!hip || sliced))
        throw std::invalid_argument("the narrow fixture needs HIP whole-prompt grouping");
    if (iu4_fallback && !narrow) throw std::invalid_argument("IU4 fallback requires --nvfp4 or --coda");
    if (sp4_head && (!hip || !phase_programs || iu4_fallback || tensor_attention))
        throw std::invalid_argument("--sp4-head requires HIP and --co-forward without IU4 or tensor attention");
    using enum weight::microscaled::Nvfp4ScaleSearch;
    const auto pack = expert_image == ExpertImage::coda ? mse_optimal21 : mse_radius2;
    const auto schedule = mini_prefill_schedule(hip, profile::Name::standard);
    const unsigned tail = mini_prefill_tail_capacity(chunk, schedule.tail_divisor, context);
    const unsigned lanes = 2U * n;  // solo arm on slots 0..n-1, group arm on slots n..2n-1
    const auto load = [&](MiniTensorWeights formats, weight::RoleStorage roles = weight::kBf16WeightStorage,
                          MiniResidentDecoder::LowBitRows lowbit = {}) {
        auto decoder_owner = std::make_unique<MiniResidentDecoder>(checkpoint, context, chunk, kMiniPackedDecodeDefault,
            MiniForwardBackend::default_step_graphs, roles, stages ? 3U : 0U, lane_taps || slot0_taps,
            lanes, tail, narrow, false, true, std::move(lowbit), 0U, false, false,
            kv::Form::bf16, 0U, false, 0U, 0U, paged, formats, pack);
        auto& decoder = *decoder_owner;
#if defined(__HIPCC__)
        if (narrow && moe_core::grouped_microscaled::register_wmma::wide_pretile_enabled()) {
            const auto& device = strix::hip::arch::detail::current_device_caps();
            decoder.set_wide_expert_batch_decode(lowprec::expert_batch_decode_capability(
                lowprec::capabilities(lowprec::device_for_gfx(device.arch))));
        }
#endif
        if (iu4_fallback) {
            using enum moe_core::grouped_w4a4::Activations;
            decoder.set_moe_w4a4(iu4_rot);
            if (decoder.prefill_group_expert_operands(iu4_rot) != bf16)
                throw std::logic_error("IU4 request did not retain the narrow BF16 operands");
        }
        if (stages) {
            decoder.step_program_backend().programs().set_cohort_step_graphs(false);
            decoder.set_window_programs(false);
            if (!decoder.set_slot_windows(true)) throw std::logic_error("stage fixture verify windows declined");
        }
        if (lane_taps) decoder.set_cohort_draft_taps(context);
        // CUDA: the screened greedy head is a lever (HIP builds its own); the served pick runs it when selected.
        if (screened_head) (void)decoder.set_screened_head(true);
        decoder.set_sliced_prefill_group(sliced);
        return decoder_owner;
    };

    std::vector<std::vector<unsigned>> prompts;
    for (unsigned i = 0; i < n; ++i) prompts.push_back(group_prompt(i, lengths[i]));

    MiniTensorWeights formats;
    std::vector<MemberImage> bf16;
    if (tensor_attention && hip) {
        // HIP: the turbo-wide attention image (TURBO + the preset's W6 tiled / register-B members). Prefill runs the
        // tensor projections too (tensor-all-phases), so there is no BF16 prefill to compare: the group arm below
        // must give every member its solo bits (grouped calls are taller than the solo ones and cross the split height).
        if (!narrow) throw std::invalid_argument("--tensor-attention on HIP is the narrow (--nvfp4/--coda) group");
        profile::Inputs inputs;
        inputs.profile = profile::Name::turbo;
        inputs.env = [](const char* name) -> const char* {
            for (const auto& member : mini_serve_preset::kTurboWideMembers)
                if (member.env == name) return member.value.data();
            return nullptr;
        };
        formats = mini_tensor_weights(profile::resolve(kMiniProfile, inputs), hip);
        if (!formats.attention() || !formats.w6_tiled_attention || !formats.w6_register_b)
            throw std::logic_error("the turbo-wide fixture requires the W6 tiled register-B attention image");
    } else if (tensor_attention) {
        profile::Inputs inputs;
        inputs.profile = profile::Name::fast;
        inputs.env = [](const char* name) -> const char* {
            return std::string_view{name} == "STRIX_INK_TENSOR_ATTENTION" ? "1" : nullptr;
        };
        formats = mini_tensor_weights(profile::resolve(kMiniProfile, inputs), hip);
        if (!formats.attention()) throw std::logic_error("E4M3 attention fixture requires its tensor image");
        auto reference = load({});
        auto& reference_decoder = *reference;
        GroupFixtureCohort baseline(std::move(reference), context, lanes, lanes);
        bf16.reserve(n);
        for (unsigned i = 0; i < n; ++i) {
            baseline.prefill(i, prompts[i], true);
            bf16.push_back(image_of(baseline, reference_decoder, i));
        }
    }

    std::unique_ptr<MiniResidentDecoder> owned;
#if defined(__HIPCC__)
    if (sp4_head) {
        // The served FAST decode-only SP4 head arm: the serve options' lever rule, the shared plan and loader, then the
        // decode-only routes (and, head-only, the fixed decode image) the served decoder binds. The served lane extent
        // and FAST attention profile are not reproduced: the check is the decoder's phase-program state.
        constexpr auto tier = profile::Name::fast;
        MiniWeightOptions options;
        options.tier.profile = tier;
        const auto resolution = profile::resolve(kMiniProfile, options.tier);
        apply_mini_lowbit_head(options, resolution, true);
        // sp4t: the head-only fixed image; sp4t-attn: SP4 attention + head (the turbo-wide image), decode-only routes.
        const bool head_only = options.qualify == &kMiniSp4HeadPolicy;
        if ((!head_only && options.qualify != &weight::kAttentionHeadSP4TPolicy) || !options.qualify_decode_only)
            throw std::invalid_argument("--sp4-head requires STRIX_INK_LOWBIT_HEAD=sp4t or sp4t-attn");
        options.require_decode_pack |= mini_lowbit_head_explicit(*resolution.find(kMiniLowBitHead));
        const weight::WeightLoadExtent extent{context, lanes};
        const auto scope = mini_weight_scope(checkpoint, tier, options, extent);
        auto plan = resolve_mini_resident_weight_load(tier, options, scope.view(), extent);
        owned = load_mini_weights(checkpoint, plan, tier, options, scope.view(), extent, "fixture",
            [&](MiniResidentDecoder::LowBitRows lowbit) {
                const bool fixed = serve::FixedWeightImagePack{true, lowbit.admitted != nullptr, lowbit.decode_only,
                    plan.head_storage == weight::kSP4TWeightStorage, plan.storage == weight::kBf16WeightStorage,
                    plan.gate_storage == weight::kBf16WeightStorage}.binds(serve::fixed_weight_image_requested());
                if (lowbit.admitted == nullptr || !lowbit.decode_only || plan.head_storage != weight::kSP4TWeightStorage)
                    throw std::invalid_argument("the loaded pack is not a decode-only SP4 head pack");
                if (head_only && !fixed)
                    throw std::invalid_argument("the head-only pack did not bind the fixed image "
                                                "(STRIX_SERVE_SP4_HEAD_FIXED_IMAGE=0?)");
                auto decoder_owner = load(formats, plan.roles(), std::move(lowbit));
                if (head_only && !decoder_owner->bind_fixed_decode_weight_image())
                    throw std::logic_error("the decoder refused the fixed SP4 decode image");
                decoder_owner->bind_decode_only_weight_routes();
                return decoder_owner;
            });
    }
#endif
    if (!owned) owned = load(formats);
    auto& decoder = *owned;
    GroupFixtureCohort cohort(std::move(owned), context, lanes, lanes);
    if (!cohort.prefill_emits_first()) throw std::logic_error("the served route is not admitted");
    if (phase_programs || packed_chunks) {
        if (sliced || slot0_taps || !dflash.empty() || n < 3U)
            throw std::invalid_argument("phase programs need at least three prompts and optional lane taps");
        std::vector<std::vector<unsigned>> phase_prompts;
        for (unsigned i = 0U; i < n; ++i) phase_prompts.push_back(group_prompt(i, lengths[i]));
        return phase_program_parity(cohort, decoder, phase_prompts, lane_taps, sp4_head, packed_chunks, stages);
    }
    const auto policy = mini_serve_prompt_group(chunk, sliced ? n : 0U);
    const auto capacity = cohort.prompt_group_capacity().for_schedule(false, true, policy.requested_grouping(),
                                                                       policy.max_rows);
    std::cout << "ROUTE prompt_group experts " << (narrow ? weight::microscaled::nvfp4_pack_identity(pack) : "checkpoint")
              << " chunk " << chunk << " tail " << tail << " capacity members " << capacity.members
              << " rows " << capacity.rows << " member_rows " << capacity.member_rows << " passes " << capacity.passes
              << " reason " << capacity.reason << '\n';
    if (capacity.members < 2U) throw std::logic_error(std::string("grouped prefill refused: ") + capacity.reason);
    const MiniDFlashTarget target{decoder};
    std::optional<MiniResidentDFlash> drafter;
    if (!dflash.empty())
        drafter.emplace(target, dflash, profile::Name::standard, spec::dflash::BlockSplitQualification{}, lanes);
    const auto read_member = [&](unsigned slot) {
        auto image = image_of(cohort, decoder, slot);
        if (lane_taps) {
            const auto taps = target.lane_taps(slot, image.committed);
            image.taps = copy_taps(decoder, taps, image.committed);
            if (drafter) {
                const MiniResidentDFlash::LaneRequest request{slot, image.committed, image.top,
                    std::min(2U, drafter->max_drafts()), target.lane_sequence(slot), taps};
                MiniResidentDFlash::LaneOffer offer;
                drafter->draft_lanes(std::span(&request, 1U), std::span(&offer, 1U));
                if (offer.ids.size() != request.count || offer.ids.empty())
                    throw std::logic_error("DFlash provided no complete proposal");
                image.draft = std::move(offer.ids);
            }
        }
        return image;
    };

    std::vector<std::vector<unsigned>> capture_prompts;
    if (prefill_replay)
        for (unsigned i = 0; i < n; ++i) capture_prompts.push_back(group_prompt(i + n, lengths[i]));

    // Solo arm: every prompt alone through the adapter.
    std::vector<MemberImage> solo(n);
    for (unsigned i = 0; i < n; ++i) {
        cohort.prefill(i, prompts[i], true);
        solo[i] = read_member(i);
        if (tensor_attention && !hip) {
            if (const auto why = difference(bf16[i], solo[i]); !why.empty())
                throw std::runtime_error("E4M3 attention changed prefill rows " + std::to_string(lengths[i]) + ": " + why);
        }
        if (!prefill_replay) continue;
        const auto before = decoder.prefill_graph_replays();
        cohort.prefill(i, capture_prompts[i], true);
        cohort.prefill(i, prompts[i], true);
        const auto replays = decoder.prefill_graph_replays() - before;
        if (lengths[i] > 1U && lengths[i] <= serve::kResidentPrefillGraphMaxRows && replays == 0U)
            throw std::runtime_error("no singleton prefill graph replay for rows " + std::to_string(lengths[i]));
        if (const auto why = difference(solo[i], read_member(i)); !why.empty())
            throw std::runtime_error("singleton prefill replay differs in " + why);
        std::cout << "prefill graph solo rows " << lengths[i] << " replays " << replays << ": identical\n";
    }
    std::vector<std::uint16_t> solo0;
    if (slot0_taps) {
        if (!decoder.slot0_taps_complete()) throw std::logic_error("solo slot zero did not capture taps");
        solo0 = copy_taps(decoder, decoder.committed_taps(), lengths.front());
    }

    if (tensor_attention && !hip) std::cout << "PASS BF16 prefill with E4M3 decode weights resident\n";

    // The scheduler's plan over the arrival-ordered prompts: the oldest candidate is the head; what it refuses runs alone.
    std::vector<serve::GroupCandidate> candidates;
    for (unsigned i = 0; i < n; ++i) {
        serve::GroupCandidate c;
        c.id = i;
        c.rows = lengths[i];
        c.arrival_seq = i;
        c.route_class = cohort.prompt_route_class(lengths[i]);
        candidates.push_back(c);
    }
    const auto grouped = serve::plan_prefill_group(candidates, policy, serve::PrefillGroupCost{},
                                                    std::numeric_limits<double>::infinity(), capacity);
    std::vector<serve::CohortPrompt> members;
    for (const auto id : grouped) members.push_back({static_cast<std::uint32_t>(n + id), prompts[id], true});
    std::cout << "PLAN group members " << grouped.size() << " of " << n << " prompts, rows";
    std::uint64_t rows = 0;
    for (const auto id : grouped) {
        std::cout << ' ' << lengths[id];
        rows += lengths[id];
    }
    std::cout << " (total " << rows << ")\n";
    if (grouped.size() < 2U) throw std::logic_error("the plan grouped fewer than two prompts");

    // The decoder refuses a member the plan would never send (tight rows) before any write.
    for (unsigned i = 0; i < n; ++i) {
        if (lengths[i] > kMiniGroupSoloRows) continue;
        bool refused = false;
        const serve::CohortPrompt pair[] = {{n + i, prompts[i], true}, {n + (i + 1U) % n, prompts[(i + 1U) % n], true}};
        try {
            cohort.prefill_group(pair);
        } catch (const std::logic_error&) {
            refused = true;
        }
        if (!refused) throw std::logic_error("a tight-rows member was not refused by the decoder");
        std::cout << "prompt-group member rows " << lengths[i] << ": refused into solo\n";
    }

    // Group arm.
    cohort.prefill_group(members);
    std::vector<MemberImage> group(n);
    for (const auto id : grouped) group[id] = read_member(static_cast<unsigned>(n + id));
    if (prefill_replay) {
        std::vector<serve::CohortPrompt> capture_members;
        for (const auto id : grouped)
            capture_members.push_back({static_cast<std::uint32_t>(n + id), capture_prompts[id], true});
        const auto before = decoder.prefill_graph_replays();
        cohort.prefill_group(capture_members);
        cohort.prefill_group(members);
        const auto replays = decoder.prefill_graph_replays() - before;
        if (replays == 0U) throw std::runtime_error("no grouped prefill graph replay");
        for (const auto id : grouped)
            if (const auto why = difference(group[id], read_member(static_cast<unsigned>(n + id))); !why.empty())
                throw std::runtime_error("grouped prefill replay differs in " + why);
        std::cout << "prefill graph grouped members " << members.size() << " replays " << replays << ": identical\n";
    }
    // The refused prompts run alone on the group arm's slots (the scheduler's solo prefill).
    for (unsigned i = 0; i < n; ++i) {
        if (std::ranges::find(grouped, i) != grouped.end()) continue;
        cohort.prefill(n + i, prompts[i], true);
        group[i] = read_member(n + i);
    }
    int failures = 0;
    for (unsigned i = 0; i < n; ++i) {
        if (const auto why = difference(solo[i], group[i]); !why.empty()) {
            std::cout << "FAIL prompt-group member " << i << " rows " << lengths[i] << ": " << why << '\n';
            ++failures;
        }
    }

    // Two decode steps of every lane (ids and scores): the state a group left is the state the next steps read.
    struct Step {
        std::vector<unsigned> top;
        std::vector<std::vector<float>> scores;
    };
    const auto steps = [&](unsigned arm, const std::vector<MemberImage>& images) {
        std::vector<unsigned> slots(n), ids(n), top(n);
        for (unsigned i = 0; i < n; ++i) {
            slots[i] = arm * n + i;
            ids[i] = images[i].top;
        }
        std::vector<Step> out(2U);
        for (auto& step : out) {
            decoder.decode_slots(slots, ids, top, true);
            step.top = top;
            step.scores.assign(n, std::vector<float>(decoder.logit_width()));
            for (unsigned i = 0; i < n; ++i) decoder.read_slot_logits(i, step.scores[i]);
            ids = top;
        }
        return out;
    };
    const auto solo_steps = steps(0U, solo);
    const auto group_steps = steps(1U, group);
    for (unsigned step = 0; step < 2U; ++step) {
        for (unsigned i = 0; i < n; ++i) {
            const auto& a = solo_steps[step].scores[i];
            const auto& b = group_steps[step].scores[i];
            if (solo_steps[step].top[i] != group_steps[step].top[i] ||
                std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
                std::cout << "FAIL prompt-group decode step " << step << " lane " << i << ": ids or scores differ" << std::endl;
                ++failures;
            }
        }
    }
    if (drafter) {
        const auto accepted = [](const auto& draft, const auto& continuation, unsigned lane) {
            std::size_t kept = 0U;
            while (kept < draft.size() && draft[kept] == continuation[kept].top[lane]) ++kept;
            return kept;
        };
        for (unsigned i = 0; i < n; ++i) {
            const auto a = accepted(solo[i].draft, solo_steps, i);
            const auto b = accepted(group[i].draft, group_steps, i);
            std::cout << "DFlash member " << i << " proposed " << group[i].draft.size()
                      << " accepted " << a << " solo, " << b << " grouped\n";
            if (a != b) ++failures;
        }
    }
    if (slot0_taps) {
        // Reuse slot zero after decode, with its prompt placed after another member.
        members.front().lane = 0U;
        std::rotate(members.begin(), members.begin() + 1U, members.end());
        cohort.prefill_group(members);
        if (decoder.cohort_draft_ready(members.front().lane, members.front().tokens.size()))
            throw std::logic_error("an unbound slot exposes draft taps");
        const auto actual = copy_taps(decoder, decoder.committed_taps(), lengths.front());
        if (!decoder.slot0_taps_complete() || actual != solo0)
            throw std::logic_error("grouped slot-zero taps differ from solo taps");
        std::cout << "slot-zero-only capture: identical tap bytes\n";
    }

    if (prefill_replay && paged && serve::resident_prefill_live_positions()) {
        constexpr unsigned continuation_rows = 192U;
        if (context < 256U || chunk < continuation_rows)
            throw std::invalid_argument("the live-position fixture needs at least 256 context and a 192-row chunk");
        const auto continuation = [&](unsigned slot, unsigned prefix_rows, unsigned variant) {
            const auto prefix = group_prompt(variant, prefix_rows);
            const auto suffix = group_prompt(variant + 1U, continuation_rows);
            (void)decoder.prefill_slot_piece(slot, prefix, true, false);
            MemberImage image;
            image.top = decoder.prefill_slot_piece(slot, suffix, false, true);
            image.scores.resize(decoder.logit_width());
            decoder.read_slot_logits(0U, image.scores);
            copy_image(decoder, slot, image);
            if (lane_taps) image.taps = copy_taps(decoder, target.lane_taps(slot, image.committed), image.committed);
            return image;
        };
        // The shape repeats while the device's live position and IDs change.
        // Another slot runs the same split through a cold, eager binding.
        const auto reference = continuation(n, 37U, n);
        (void)continuation(0U, 11U, n + 1U);
        (void)continuation(0U, 23U, n + 2U);
        const auto before = decoder.prefill_graph_replays();
        const auto replay = continuation(0U, 37U, n);
        if (decoder.prefill_graph_replays() == before)
            throw std::runtime_error("no replay across changed absolute prefill positions");
        if (const auto why = difference(reference, replay); !why.empty())
            throw std::runtime_error("live-position paged prefill differs in " + why);
        std::cout << "prefill graph paged continuation at a changed position: identical\n";
    }

    if (failures != 0) return 1;
    for (unsigned i = 0; i < n; ++i) {
        std::cout << "prefill graph identity member " << i << " rows " << lengths[i] << " top " << solo[i].top
                  << " next " << solo_steps[0].top[i] << ' ' << solo_steps[1].top[i]
                  << " digest " << std::hex << prefill_digest(solo[i]) << std::dec << '\n';
    }
    std::cout << "prompt-group members " << grouped.size() << ": identical (first ids, last-row scores, K/V rows, "
              << "histories; " << n << " prompts, " << (n - grouped.size()) << " refused into solo)\n";
    return 0;
}

}  // namespace strix::inkling2::test

int main(int argc, char** argv) {
    try {
        if (argc < 2)
            throw std::invalid_argument("expected MODEL.safetensors [--chunk N] [--context N] [--prompts LIST]"
                                        " [--screened] [--sliced | --co-forward [--sp4-head] | --stage-programs [--sp4-head] | --packed-chunks] [--paged] [--nvfp4 | --coda] [--iu4-fallback] [--tensor-attention]"
                                        " [--prefill-replay] [--taps | --slot0-taps | --dflash PATH]");
        unsigned chunk = 8192U, context = 4096U;
        std::vector<unsigned> lengths{666U, 1885U, 40U, 10U};
        bool screened = false, sliced = false, tensor_attention = false, phase_programs = false, sp4_head = false;
        bool packed_chunks = false, stages = false;
        bool paged = false, lane_taps = false, slot0_taps = false, iu4_fallback = false, prefill_replay = false;
        using strix::inkling2::test::ExpertImage;
        auto image = ExpertImage::checkpoint;
        std::string dflash;
        for (int i = 2; i < argc; ++i) {
            const std::string_view option{argv[i]};
            if (option == "--chunk" && i + 1 < argc) chunk = static_cast<unsigned>(std::stoul(argv[++i]));
            else if (option == "--context" && i + 1 < argc) context = static_cast<unsigned>(std::stoul(argv[++i]));
            else if (option == "--screened") screened = true;
            else if (option == "--sliced") sliced = true;
            else if (option == "--tensor-attention") tensor_attention = true;
            else if (option == "--co-forward" || option == "--stage-programs") {
                phase_programs = true;
                stages = option == "--stage-programs";
            }
            else if (option == "--sp4-head") sp4_head = true;
            else if (option == "--packed-chunks") packed_chunks = true;
            else if (option == "--paged") paged = true;
            else if (option == "--nvfp4" || option == "--coda") {
                if (image != ExpertImage::checkpoint) throw std::invalid_argument("choose one expert image");
                image = option == "--nvfp4" ? ExpertImage::nvfp4 : ExpertImage::coda;
            }
            else if (option == "--iu4-fallback") iu4_fallback = true;
            else if (option == "--prefill-replay") prefill_replay = true;
            else if (option == "--taps") lane_taps = true;
            else if (option == "--slot0-taps") slot0_taps = true;
            else if (option == "--dflash" && i + 1 < argc) { dflash = argv[++i]; lane_taps = true; }
            else if (option == "--prompts" && i + 1 < argc)
                lengths = strix::inkling2::test::parse_prompt_list(argv[++i]);
            else throw std::invalid_argument("unknown option: " + std::string(option));
        }
        if (lane_taps && slot0_taps) throw std::invalid_argument("use one tap allocation mode");
        if (phase_programs && packed_chunks) throw std::invalid_argument("choose --co-forward or --packed-chunks");
        return strix::inkling2::test::prompt_group(argv[1], context, chunk, lengths, screened, sliced,
                                                  paged, lane_taps, slot0_taps, dflash, image, iu4_fallback, tensor_attention,
                                                  phase_programs, prefill_replay, sp4_head, packed_chunks, stages);
    } catch (const std::exception& error) {
        std::cerr << "FAIL Inkling Mini prompt group: " << error.what() << '\n';
        return 1;
    }
}
