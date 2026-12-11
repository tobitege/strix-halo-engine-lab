// Host tests of the fixed WMMA determinism trace (core/bf16_fixed_trace.hpp): digest partition invariance, file
// round trip, and the analyser's race / nondet / width verdicts, including two runs whose weights ordinals differ.
#include "core/bf16_fixed_trace.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

namespace ft = strix::core::fixed_trace;
int failures = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
}

ft::Record record(std::uint64_t weights, std::uint32_t M, std::uint32_t row, std::uint64_t input, std::uint64_t out) {
    ft::Record r{};
    r.magic = ft::kRecordMagic;
    r.weights = static_cast<std::uint32_t>(weights);
    r.weights_digest = 0xA000U + weights;
    r.K = 2048U;
    r.N = 512U;
    r.M = M;
    r.row = row;
    r.pitch = 4096U;
    r.in_pre = r.in_post = input;
    r.out = out;
    return r;
}

void digest_tests() {
    std::array<std::uint32_t, 37> words{};
    for (std::uint32_t i = 0; i < words.size(); ++i) words[i] = 0x3F800000U + i * 977U;
    const auto whole = ft::row_digest(words);
    // Any partition into strided partial sums (the device block reduction) adds to the same digest.
    for (const std::size_t threads : {1U, 2U, 5U, 16U, 256U}) {
        std::vector<std::uint64_t> partial(threads, 0U);
        for (std::size_t i = 0; i < words.size(); ++i) partial[i % threads] += ft::mix(words[i], i);
        std::uint64_t sum = 0U;
        for (const auto p : partial) sum += p;
        check(sum == whole, "strided partial sums equal the row digest");
    }
    auto swapped = words;
    std::swap(swapped[3], swapped[4]);
    check(ft::row_digest(swapped) != whole, "digest depends on positions");
    auto flipped = words;
    flipped[36] ^= 1U;
    check(ft::row_digest(flipped) != whole, "digest sees one low bit");
    static_assert(ft::mix(0U, 0U) != ft::mix(0U, 1U));
}

void file_tests() {
    const std::vector records{record(1U, 8U, 0U, 11U, 21U), record(2U, 8U, 1U, 12U, 22U)};
    const auto bytes = ft::serialize(records);
    const auto parsed = ft::parse(bytes);
    check(parsed && parsed->size() == 2U && (*parsed)[1].out == 22U && (*parsed)[0].weights_digest == 0xA001U,
          "serialize/parse round trip");
    auto bad = bytes;
    bad[0] = 'X';
    check(!ft::parse(bad), "parse refuses a wrong magic");
    auto truncated = bytes;
    truncated.pop_back();
    check(!ft::parse(truncated), "parse refuses a truncated file");
    check(ft::parse(ft::serialize({})).has_value(), "empty trace parses");
}

void analyse_tests() {
    // Clean: the same weights and input row at widths 1, 8 and 64 store the same bits; another projection of the
    // same input (k beside v, same N) stores other bits without a finding.
    {
        const std::vector records{record(1U, 1U, 0U, 100U, 200U), record(1U, 8U, 3U, 100U, 200U),
                                  record(1U, 64U, 40U, 100U, 200U), record(2U, 8U, 3U, 100U, 999U)};
        const auto v = ft::analyze(records);
        check(v.clean() && v.records == 4U && v.keys == 2U, "clean trace");
    }
    // Race: the input row changed during the call.
    {
        auto r = record(1U, 8U, 0U, 100U, 200U);
        r.in_post = 101U;
        const std::vector records{r};
        const auto v = ft::analyze(records);
        check(v.race == 1U && v.findings.size() == 1U && v.findings[0].kind == ft::FindingKind::race,
              "race when the input digest changes during the call");
    }
    // Nondet: same width, same input, other output.
    {
        const std::vector records{record(1U, 8U, 2U, 100U, 200U), record(1U, 8U, 5U, 100U, 201U)};
        const auto v = ft::analyze(records);
        check(v.nondet == 1U && v.width == 0U && v.findings[0].first_index == 0U && v.findings[0].second_index == 1U,
              "nondet at equal width");
    }
    // Width: other width, same input, other output.
    {
        const std::vector records{record(1U, 8U, 2U, 100U, 200U), record(1U, 9U, 2U, 100U, 201U)};
        const auto v = ft::analyze(records);
        check(v.width == 1U && v.nondet == 0U && v.findings[0].kind == ft::FindingKind::width, "width at other width");
    }
    // Two runs whose first-seen weights ordinals differ: matched on the weights digest, no false finding; a real
    // run-to-run difference is still found.
    {
        auto a = record(1U, 8U, 0U, 100U, 200U);
        auto b = record(1U, 8U, 0U, 100U, 200U);
        b.weights = 7U;
        auto c = record(2U, 8U, 0U, 100U, 300U);
        c.weights = 1U;  // run 2 gave ordinal 1 to the other projection
        const std::vector records{a, b, c};
        check(ft::analyze(records).clean(), "runs matched on weights digest, not ordinal");
        auto d = record(1U, 8U, 0U, 100U, 201U);
        const std::vector mismatch{a, d};
        check(ft::analyze(mismatch).nondet == 1U, "run-to-run difference found");
    }
    // Incomplete records (output digest not landed) are counted, never compared.
    {
        auto r = record(1U, 8U, 0U, 100U, 0U);
        r.magic = 0U;
        const std::vector records{record(1U, 8U, 0U, 100U, 200U), r};
        const auto v = ft::analyze(records);
        check(v.clean() && v.incomplete == 1U && v.records == 1U, "incomplete records skipped");
    }
    // Findings are capped, counts are not.
    {
        std::vector<ft::Record> records;
        for (std::uint32_t i = 0; i < 50U; ++i) {
            auto r = record(1U, 8U, 0U, 100U + i, 200U);
            r.in_post = r.in_pre + 1U;
            records.push_back(r);
        }
        const auto v = ft::analyze(records, 4U);
        check(v.race == 50U && v.findings.size() == 4U, "findings capped, counts complete");
    }
}

// One forward of P projections over `tokens` (one row each) on `stream`: projection k's input row of token t is
// input_of(t, k); member counts per projection from `members` (default 1).
struct Run {
    std::vector<ft::Record> records;
    std::uint32_t call = 0U;

    void forward(std::uint32_t stream, const std::vector<std::uint64_t>& tokens, unsigned projections,
                 std::uint64_t (*input_of)(std::uint64_t, unsigned), unsigned two_member_at = 99U) {
        const auto M = static_cast<std::uint32_t>(tokens.size());
        for (unsigned k = 0; k < projections; ++k) {
            const unsigned members = k == two_member_at ? 2U : 1U;
            for (unsigned m = 0; m < members; ++m)
                for (std::uint32_t row = 0; row < M; ++row) {
                    auto r = record(10U * k + m, M, row, input_of(tokens[row], k), 0x5000U + input_of(tokens[row], k));
                    r.call = call;
                    r.stream = stream;
                    r.member = m;
                    records.push_back(r);
                }
            ++call;
        }
    }
};

std::uint64_t clean_input(std::uint64_t token, unsigned k) { return token * 1000U + k; }
// Token 3's input at projection 2 differs: the op between projection 1 and 2 stored other bits for that row.
std::uint64_t broken_input(std::uint64_t token, unsigned k) { return token == 3U && k >= 2U ? 777000U + k : token * 1000U + k; }

void divergence_tests() {
    // Same rows in other batches, streams and call ordinals: clean.
    Run a, b;
    a.forward(0U, {1U, 2U, 3U, 4U}, 5U, clean_input);
    b.call = 40U;
    b.forward(1U, {3U, 4U}, 5U, clean_input);
    b.forward(1U, {1U, 2U}, 5U, clean_input);
    auto result = ft::first_divergence(a.records, b.records);
    check(result.clean(), "divergence: rebatched identical rows are clean");
    check(result.a.rows == 4U && result.a.matched == 4U && result.b.rows == 4U && result.b.matched == 4U,
          "divergence: every chain matched");

    // Token 3 breaks between projection 1 and 2; B also computes a token A never saw (fresh, not a break).
    Run c;
    c.forward(2U, {1U, 2U}, 5U, clean_input);
    c.forward(2U, {3U, 4U, 9U}, 5U, broken_input);
    result = ft::first_divergence(a.records, c.records);
    check(!result.clean(), "divergence: a broken row is reported");
    check(result.a.breaks == 1U && result.a.matched == 3U && result.a.fresh == 0U, "divergence: A->B one break");
    check(result.b.breaks == 1U && result.b.fresh == 1U && result.b.matched == 3U, "divergence: B->A one break, one fresh");
    check(result.a.first && result.a.first->position == 2U && result.a.first->M == 4U && result.a.first->other_M == 3U,
          "divergence: break position 2, widths 4 vs 3");
    check(result.a.first && a.records[result.a.first->record].row == 2U &&
              a.records[result.a.first->record].weights_digest == 0xA000U + 20U,
          "divergence: missing link is token 3's projection 2 record");
    check(result.a.first && c.records[result.a.first->other_record].weights_digest == 0xA000U + 10U &&
              c.records[result.a.first->other_record].row == 0U,
          "divergence: matched link is the other run's projection 1 of token 3");
    check(result.a.boundaries.size() == 1U && result.a.boundaries.front().count == 1U &&
              result.a.boundaries.front().position == 2U,
          "divergence: one boundary counted");

    check(result.a.anchored == result.a.breaks && result.a.first_anchored &&
              result.a.first_anchored->record == result.a.first->record,
          "divergence: anchor 0 counts every break as anchored");

    // Anchor: token 3 in another history matches the token-only links 0..1 and breaks at 2 (unanchored); a real op
    // change after the first history-mixing op (token 1 at projection 4) is the first anchored break although the
    // unanchored one comes earlier in the run.
    {
        Run other;
        other.forward(2U, {1U, 2U, 3U, 4U}, 5U, clean_input);
        Run own;
        own.forward(0U, {3U}, 5U, [](std::uint64_t token, unsigned k) -> std::uint64_t {
            return k >= 2U ? 555000U + token * 10U + k : token * 1000U + k;  // same token, other history
        });
        own.forward(0U, {1U, 2U}, 5U, [](std::uint64_t token, unsigned k) -> std::uint64_t {
            return token == 1U && k >= 4U ? 888000U + k : token * 1000U + k;  // the op between 3 and 4
        });
        result = ft::first_divergence(own.records, other.records, ft::kDefaultAnchor);
        check(result.a.breaks == 2U && result.a.anchored == 1U, "divergence: one anchored, one unanchored break");
        check(result.a.first && result.a.first->position == 2U, "divergence: first break is the unanchored one");
        check(result.a.first_anchored && result.a.first_anchored->position == 4U &&
                  own.records[result.a.first_anchored->record].weights_digest == 0xA000U + 40U,
              "divergence: first anchored break names projection 4 of token 1");
        result = ft::first_divergence(own.records, other.records, 5U);
        check(result.a.breaks == 2U && result.a.anchored == 0U && !result.a.first_anchored,
              "divergence: anchor past every break leaves none anchored");
    }

    // Two forwards on one stream at the same M split at the repeated projection; a two-member call is one link.
    Run d, e;
    d.forward(0U, {1U, 2U}, 4U, clean_input, 1U);
    d.forward(0U, {5U, 6U}, 4U, clean_input, 1U);
    e.forward(3U, {6U, 5U, 2U, 1U}, 4U, clean_input, 1U);
    result = ft::first_divergence(d.records, e.records);
    check(result.clean() && result.a.rows == 4U && result.a.matched == 4U, "divergence: repeated projection splits");
    // The same member-0 weights without the second member is another projection: every chain breaks at position 1.
    Run f;
    f.forward(0U, {1U, 2U}, 4U, clean_input);
    result = ft::first_divergence(f.records, d.records);
    check(result.a.breaks == 2U && result.a.first && result.a.first->position == 1U,
          "divergence: member set is part of the projection");

    // An incomplete record splits the forward instead of linking past it; no break is invented.
    Run g = a;
    g.records[4U * 2U + 1U].magic = 0U;  // projection 2, row 1
    result = ft::first_divergence(g.records, a.records);
    check(result.a.breaks == 0U, "divergence: incomplete call is not a break");
}

}  // namespace

int main() {
    digest_tests();
    file_tests();
    analyse_tests();
    divergence_tests();
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return EXIT_FAILURE;
    }
    std::puts("bf16_fixed_trace_tests: PASS");
    return EXIT_SUCCESS;
}
