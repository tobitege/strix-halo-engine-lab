#include "strix/spec/lookup/context_proposer.hpp"

#include "strix/env_flags.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace strix::spec {

std::uint32_t Proposal::bucket() const {
    // Resumed copy runs: two classes only (run < 16, >= 16), so a growing run keeps its evidence.
    if (resumed) return match_length < 16 ? 4U : 5U;
    return match_length < 4 ? 0 : match_length < 8 ? 1 : match_length < 16 ? 2 : 3;
}

ContextProposer::ContextProposer(const ProposerConfig& config)
    : config_(config), index_(strix::lookup::make_ngram_index(config.index)) {
    if (config_.min_match == 0) throw std::invalid_argument("lookup min_match must be >= 1");
    constexpr std::uint32_t max_edit_scan = 4096;
    if (config_.edit_copy_scan > max_edit_scan) throw std::invalid_argument("lookup edit_copy_scan exceeds 4096");
    config_.edit_copy_scan = envcfg::number<std::uint32_t>("STRIX_SPEC_EDIT_COPY_SCAN", config_.edit_copy_scan,
                                                         0U, max_edit_scan);
}

void ContextProposer::commit(std::span<const std::uint32_t> tokens) {
    for (const auto token : tokens) {
        if (cursor_valid_) {
            const auto next = cursor_ + 1;
            // The successor must be an older committed token (not the one being appended) still in the ring.
            if (next < index_->tokens() && next >= index_->oldest() && index_->at(next) == token) {
                cursor_ = next;
                ++run_;
            } else {
                cursor_valid_ = false;
                run_ = 0;
            }
        }
        index_->append(token);
    }
}

Proposal ContextProposer::propose(std::span<const std::uint32_t> extra, std::uint32_t max_len) {
    Proposal p;
    propose(p, extra, max_len);
    return p;
}

// A record starts with two literal tokens and one varying field. Two older records with distinct field values must
// agree on the continuation. At a differing position each must repeat its own field, which the proposal replaces
// with the current field. All examples are disjoint, and the proposal stops at the first unexplained difference.
void ContextProposer::propose_edit(Proposal& out, std::size_t max_len) const {
    constexpr std::uint32_t literal_anchors = 2;
    if (config_.edit_copy_scan == 0U || config_.min_match > literal_anchors || max_len < 2U) return;
    const auto end = index_->tokens();
    const auto first = end - std::min<std::uint64_t>(config_.edit_copy_scan, end - index_->oldest());
    constexpr std::uint64_t header = 3;
    constexpr std::uint64_t min_record = header + 2;
    if (end - first < 2U * min_record + header) return;
    const auto current = end - header;
    const auto head0 = index_->at(current);
    const auto head1 = index_->at(current + 1U);
    const auto field = index_->at(current + 2U);

    std::uint64_t recent = current;
    std::uint32_t recent_field = field;
    for (auto pos = current - min_record + 1U; pos > first;) {
        --pos;
        if (index_->at(pos) != head0 || index_->at(pos + 1U) != head1) continue;
        const auto older_field = index_->at(pos + 2U);
        if (recent == current) {
            recent = pos;
            recent_field = older_field;
            continue;
        }
        if (recent - pos < min_record || older_field == recent_field) continue;
        const auto room = std::min({std::uint64_t{max_len}, current - recent - header, recent - pos - header});
        std::array<std::uint32_t, max_proposal> continuation{};
        std::size_t n = 0;
        bool substituted = false;
        for (; n < room; ++n) {
            const auto a = index_->at(pos + header + n);
            const auto b = index_->at(recent + header + n);
            if (a == b) continuation[n] = a;
            else if (a == older_field && b == recent_field) {
                continuation[n] = field;
                substituted = true;
            } else break;
        }
        if (n >= 2U && substituted) {
            out.tokens.assign(continuation.begin(), continuation.begin() + static_cast<std::ptrdiff_t>(n));
            out.match_length = literal_anchors;
            out.distance = current - recent;
            return;
        }
    }
}

void ContextProposer::propose(Proposal& p, std::span<const std::uint32_t> extra, std::uint32_t max_len) {
    p.tokens.clear();
    p.match_length = 0; p.distance = 0; p.resumed = false; p.run = 0;
    max_len = std::min(max_len, max_proposal);
    if (max_len == 0 || index_->tokens() < 2) return;
    std::array<std::uint32_t, max_proposal> buffer{};
    const std::span<std::uint32_t> out(buffer.data(), max_len);
    if (cursor_valid_) {
        // The cursor predicts stream positions after the last committed token; extra must follow the same source.
        bool follows = true;
        for (std::size_t i = 0; i < extra.size() && follows; ++i) {
            const auto source = cursor_ + 1 + i;
            follows = source < index_->tokens() && index_->at(source) == extra[i];
        }
        if (follows) {
            const auto n = index_->continuation(cursor_ + extra.size(), extra, out);
            if (n > 0) {
                p.tokens.assign(buffer.begin(), buffer.begin() + std::ptrdiff_t(n));
                p.match_length = run_ + std::uint32_t(extra.size());
                p.distance = index_->tokens() - 1 - cursor_;
                p.resumed = true;
                p.run = run_id_;
                return;
            }
        }
    }
    const auto m = index_->longest(extra, config_.min_match, strix::lookup::max_draft);
    if (m.length == 0) {
        if (extra.empty()) propose_edit(p, max_len);
        return;
    }
    const auto n = index_->continuation(m.source_end, extra, out);
    if (n == 0) return;
    p.tokens.assign(buffer.begin(), buffer.begin() + std::ptrdiff_t(n));
    p.match_length = m.length;
    p.distance = m.distance;
    if (extra.empty()) {  // a fresh source for the committed stream: follow it from now on
        cursor_valid_ = true;
        cursor_ = m.source_end;
        run_ = m.length;
        p.run = ++run_id_;
    }
}

}  // namespace strix::spec
