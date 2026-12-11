// strix-bf16-fixed-trace-check <trace.bin>... : analyse STRIX_HIP_BF16_FIXED_TRACE files together (one file per run;
// several runs = run-to-run). Prints one line per finding (the exact call shape for the replay fixture) and a
// verdict line; exit 0 = clean, 1 = findings, 2 = unreadable input.
#include "core/bf16_fixed_trace.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <optional>
#include <string_view>
#include <vector>

namespace {

void print_record(const char* label, const strix::core::fixed_trace::Record& r, unsigned run) {
    std::printf("  %s run=%u call=%u stream=%u weights=%u member=%u M=%u N=%u K=%u pitch=%u align=%u placement=%u "
                "row=%u in_pre=%016llx in_post=%016llx out=%016llx\n",
                label, run, r.call, r.stream, r.weights, r.member, r.M, r.N, r.K, r.pitch, r.align, r.placement,
                r.row, static_cast<unsigned long long>(r.in_pre), static_cast<unsigned long long>(r.in_post),
                static_cast<unsigned long long>(r.out));
}

std::optional<std::vector<strix::core::fixed_trace::Record>> load(const char* path) {
    std::ifstream in(path, std::ios::binary);
    const std::vector<unsigned char> bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    return strix::core::fixed_trace::parse(bytes);
}

void print_side(const char* name, unsigned run, const strix::core::fixed_trace::DivergenceSide& side,
                const std::vector<strix::core::fixed_trace::Record>& own,
                const std::vector<strix::core::fixed_trace::Record>& other) {
    std::printf("%s rows=%zu matched=%zu fresh=%zu breaks=%zu\n", name, side.rows, side.matched, side.fresh, side.breaks);
    if (side.first) {
        const auto& b = *side.first;
        std::printf("  first-break position=%u before=%016llx after=%016llx M=%u other_M=%u\n", b.position,
                    static_cast<unsigned long long>(b.before), static_cast<unsigned long long>(b.after), b.M, b.other_M);
        print_record("missing", own[b.record], run);
        print_record("matched", other[b.other_record], 1U - run);
    }
    std::printf("  anchored=%zu unanchored=%zu\n", side.anchored, side.breaks - side.anchored);
    if (side.first_anchored) {
        const auto& b = *side.first_anchored;
        std::printf("  first-anchored position=%u before=%016llx after=%016llx M=%u other_M=%u\n", b.position,
                    static_cast<unsigned long long>(b.before), static_cast<unsigned long long>(b.after), b.M, b.other_M);
        print_record("missing", own[b.record], run);
        print_record("matched", other[b.other_record], 1U - run);
    }
    std::size_t shown = 0U;
    for (const auto& boundary : side.boundaries) {
        if (shown++ == 8U) break;
        std::printf("  boundary position=%u before=%016llx after=%016llx count=%zu\n", boundary.position,
                    static_cast<unsigned long long>(boundary.before), static_cast<unsigned long long>(boundary.after),
                    boundary.count);
    }
}

// --first-divergence A B [--anchor N]: the op between two projections where the runs' row inputs first differ. Breaks
// below the anchor are a count only: a token seen in another history breaks there with no op at all.
int first_divergence(const char* path_a, const char* path_b, std::uint32_t anchor) {
    namespace ft = strix::core::fixed_trace;
    const auto a = load(path_a), b = load(path_b);
    if (!a || !b) {
        std::fprintf(stderr, "unreadable trace: %s\n", !a ? path_a : path_b);
        return 2;
    }
    std::printf("run 0 %s records=%zu\nrun 1 %s records=%zu anchor=%u\n", path_a, a->size(), path_b, b->size(),
                anchor);
    const auto result = ft::first_divergence(*a, *b, anchor);
    print_side("A->B", 0U, result.a, *a, *b);
    print_side("B->A", 1U, result.b, *b, *a);
    std::printf("strix-bf16-fixed-trace-check/v1 first-divergence breaks=%zu/%zu %s\n", result.a.breaks, result.b.breaks,
                result.clean() ? "CLEAN" : "BREAKS");
    return result.clean() ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    namespace ft = strix::core::fixed_trace;
    if ((argc == 4 || argc == 6) && std::string_view(argv[1]) == "--first-divergence") {
        auto anchor = ft::kDefaultAnchor;
        if (argc == 6) {
            if (std::string_view(argv[4]) != "--anchor") return 2;
            anchor = static_cast<std::uint32_t>(std::strtoul(argv[5], nullptr, 10));
        }
        return first_divergence(argv[2], argv[3], anchor);
    }
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <trace.bin>... | --first-divergence <A.bin> <B.bin> [--anchor N]\n", argv[0]);
        return 2;
    }
    std::vector<ft::Record> all;
    std::vector<std::size_t> run_end;
    for (int i = 1; i < argc; ++i) {
        std::ifstream in(argv[i], std::ios::binary);
        const std::vector<unsigned char> bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
        const auto records = ft::parse(bytes);
        if (!records) {
            std::fprintf(stderr, "unreadable trace: %s\n", argv[i]);
            return 2;
        }
        all.insert(all.end(), records->begin(), records->end());
        run_end.push_back(all.size());
        std::printf("run %d %s records=%zu\n", i - 1, argv[i], records->size());
    }
    const auto verdict = ft::analyze(all);
    const auto run_of = [&](std::size_t index) {
        unsigned run = 0U;
        while (run + 1U < run_end.size() && index >= run_end[run]) ++run;
        return run;
    };
    for (const auto& finding : verdict.findings) {
        std::printf("%s\n", ft::kind_name(finding.kind));
        print_record("first ", finding.first, run_of(finding.first_index));
        if (finding.kind != ft::FindingKind::race) print_record("second", finding.second, run_of(finding.second_index));
    }
    std::printf("strix-bf16-fixed-trace-check/v1 records=%zu incomplete=%zu keys=%zu race=%zu nondet=%zu width=%zu %s\n",
                verdict.records, verdict.incomplete, verdict.keys, verdict.race, verdict.nondet, verdict.width,
                verdict.clean() ? "CLEAN" : "FINDINGS");
    return verdict.clean() ? 0 : 1;
}
