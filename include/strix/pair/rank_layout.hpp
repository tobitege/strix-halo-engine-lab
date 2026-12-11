#pragma once

#include "strix/pair/handshake.hpp"

#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace strix::pair {

// Select one resident layout before loading any model weights. A request can decline TP on either rank.
enum class RankLayout : std::uint64_t { automatic, layer_cut, tensor };

struct RankOptions {
    RankLayout layout = RankLayout::automatic;
    bool tensor_supported = true;
    bool wide_prefill = true;
    bool channel = true;
    bool speculate = false;
    bool split_head = true;
    std::uint32_t context = 0;
    // Identity word of the rank's prompt arithmetic (prompt_program_word): 0 is the incumbent program. Either layout
    // joins the two ranks' rows into one prompt, so a pair whose words differ runs no declared program and is refused.
    std::uint64_t prompt_program = 0;
};

// The word of a declared prompt implementation identity (a lever's identity string, e.g. "e4m3-prompt-f16-v1"):
// FNV-1a 64 of its bytes. The empty identity is the incumbent program, 0.
[[nodiscard]] constexpr std::uint64_t prompt_program_word(std::string_view identity) noexcept {
    if (identity.empty()) return 0U;
    std::uint64_t word = 0xcbf29ce484222325ULL;
    for (const char c : identity) word = (word ^ static_cast<unsigned char>(c)) * 0x100000001b3ULL;
    return word == 0U ? 1U : word;
}

inline constexpr std::string_view rank_layout_name(RankLayout layout) {
    switch (layout) {
    case RankLayout::layer_cut: return "layer-cut";
    case RankLayout::tensor: return "tensor";
    case RankLayout::automatic: return "auto";
    }
    return "invalid";
}

[[nodiscard]] inline RankOptions resolve_rank_layout(const RankOptions& lead, const RankOptions& follow) {
    if (lead.layout != RankLayout::automatic && follow.layout != RankLayout::automatic && lead.layout != follow.layout)
        throw std::invalid_argument("pair layout: conflicting layouts on the pair");
    if (lead.prompt_program != follow.prompt_program)
        throw std::invalid_argument("pair layout: the ranks declare different prompt programs");
    const auto requested = lead.layout != RankLayout::automatic ? lead.layout : follow.layout;
    const bool eligible = lead.tensor_supported && follow.tensor_supported && lead.context >= 2U && lead.context == follow.context;
    if (requested == RankLayout::tensor && !eligible)
        throw std::invalid_argument("pair layout: TP needs matching contexts and TP-compatible options on both ranks");
    RankOptions resolved = lead;
    resolved.layout = requested != RankLayout::layer_cut && eligible ? RankLayout::tensor : RankLayout::layer_cut;
    resolved.wide_prefill = lead.wide_prefill && follow.wide_prefill;
    resolved.channel = lead.channel && follow.channel;
    resolved.split_head = lead.split_head && follow.split_head && !lead.speculate;
    return resolved;
}

// The shared PairHello envelope keeps the choice and wire geometry in lockstep. Only the lead selects speculation.
// offers[3] carries the prompt program word (0 for the incumbent, so a pair at the defaults sends the same bytes as before).
template <class Link>
RankOptions agree_rank_layout(Link& link, unsigned rank, const RankOptions& options,
                              std::uint32_t protocol, std::uint32_t max_context) {
    PairHello local;
    local.protocol = protocol;
    local.rank = rank;
    local.offers = {static_cast<std::uint64_t>(options.layout), options.context,
                    (options.tensor_supported ? 1U : 0U) | (options.wide_prefill ? 2U : 0U) |
                    (options.channel ? 4U : 0U) | (options.speculate ? 8U : 0U) | (options.split_head ? 16U : 0U),
                    options.prompt_program};
    const auto peer = exchange_hello(local, [&](auto out, auto in) { link.exchange(out, in); });
    const auto flags = peer.offers[2];
    const auto valid_layout = [](const PairHello& hello, std::uint32_t limit) {
        return hello.offers[0] <= static_cast<std::uint64_t>(RankLayout::tensor) &&
               hello.offers[1] >= 2U && hello.offers[1] <= limit && hello.offers[2] <= 31U;
    };
    if (!valid_layout(local, max_context) || !valid_layout(peer, max_context))
        throw std::invalid_argument("pair layout: invalid rank offer");
    const RankOptions other{static_cast<RankLayout>(peer.offers[0]), (flags & 1U) != 0U, (flags & 2U) != 0U,
                            (flags & 4U) != 0U, (flags & 8U) != 0U, (flags & 16U) != 0U,
                            static_cast<std::uint32_t>(peer.offers[1]), peer.offers[3]};
    return rank == 0U ? resolve_rank_layout(options, other) : resolve_rank_layout(other, options);
}

}  // namespace strix::pair
