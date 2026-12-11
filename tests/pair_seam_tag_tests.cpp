// Pair seam tags (include/strix/pair/seam_tag.hpp): both peers derive the same tag for every piece in either direction,
// the forward (link rank 0 -> 1) direction keeps the single-sequence tags of the one-way pipe, and interleaving the two
// directions never shifts the numbers of either.
#include "strix/pair/seam_tag.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {
void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}
bool same(const strix::dist::Tag& a, const strix::dist::Tag& b) {
    return a.kind == b.kind && a.layer == b.layer && a.request == b.request;
}
}  // namespace

int main() {
    using strix::pair::SeamTags;
    // Forward only: tags equal the old single-sequence form {raw_slots, 0, n}.
    {
        SeamTags low(0U), high(1U);
        for (std::uint64_t n = 0; n < 5U; ++n) {
            const auto sent = low.next(true);
            const auto got = high.next(false);
            check(same(sent, got), "forward peers agree");
            check(sent.kind == static_cast<std::uint32_t>(strix::dist::TagKind::raw_slots) && sent.layer == 0U &&
                  sent.request == n, "forward keeps the one-way tags");
        }
    }
    // Interleaved directions: each endpoint consumes its pieces in its own order, every pair of ends still matches.
    {
        SeamTags low(0U), high(1U);
        const std::vector<bool> low_sends{true, false, true, true, false, false, true, false};
        std::vector<strix::dist::Tag> forward_sent, reverse_got, forward_got, reverse_sent;
        for (bool s : low_sends) (s ? forward_sent : reverse_got).push_back(low.next(s));
        // The high end issues all its receives first, then its sends: another valid local order.
        for (std::size_t i = 0; i < forward_sent.size(); ++i) forward_got.push_back(high.next(false));
        for (std::size_t i = 0; i < reverse_got.size(); ++i) reverse_sent.push_back(high.next(true));
        check(forward_sent.size() == 4U && reverse_got.size() == 4U, "fixture shape");
        for (std::size_t i = 0; i < 4U; ++i) {
            check(same(forward_sent[i], forward_got[i]), "forward pieces match across peers");
            check(same(reverse_sent[i], reverse_got[i]), "reverse pieces match across peers");
            check(forward_sent[i].layer == 0U && forward_sent[i].request == i, "forward numbering is unshifted");
            check(reverse_sent[i].layer == 1U && reverse_sent[i].request == i, "reverse numbering counts from zero");
        }
        check(low.count(0U) == 4U && low.count(1U) == 4U && high.count(0U) == 4U && high.count(1U) == 4U, "counts");
    }
    bool refused = false;
    try {
        SeamTags bad(2U);
        (void)bad;
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, "link rank 2 is refused");
    std::puts("pair seam tags: forward identity, interleaved directions, refusal passed");
    return 0;
}
