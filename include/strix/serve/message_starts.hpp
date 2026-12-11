#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string_view>

namespace strix::serve {

// The adapter binds the renderer version and cache namespace used for a
// candidate. A cut proved for another template or salt is unusable.
struct MessageStartIdentity {
    std::string_view chat_template;
    std::string_view cache_salt;
    bool operator==(const MessageStartIdentity&) const = default;
};

// `head` is the same template rendered with only the messages before the
// candidate and with its generation suffix disabled. Prove the byte seam and
// both sides' IDs using the production encoding (including special tokens).
// Retokenizing just the head would accept a context-dependent suffix split.
template<class Encode>
[[nodiscard]] std::optional<std::uint32_t> message_start(
    std::string_view rendered, std::span<const std::uint32_t> ids, std::string_view head,
    MessageStartIdentity identity, MessageStartIdentity head_identity, const Encode& encode) {
    if (identity.chat_template.empty() || identity != head_identity || head.empty() ||
        head.size() >= rendered.size() || !rendered.starts_with(head)) return {};
    const auto left = encode(head);
    if (left.empty() || left.size() >= ids.size() || left.size() > std::numeric_limits<std::uint32_t>::max() ||
        !std::ranges::equal(left, ids.first(left.size()))) return {};
    const auto right = encode(rendered.substr(head.size()));
    if (!std::ranges::equal(right, ids.subspan(left.size()))) return {};
    return static_cast<std::uint32_t>(left.size());
}

} // namespace strix::serve
