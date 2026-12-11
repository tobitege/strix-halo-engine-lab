#pragma once
// Case selection of the shared pre byte fixtures (tests/hip_shared_known_window_rows_tests.hip, STRIX_SHARED_PRE_FIXTURES_ONLY=1).
// The full row matrix ran past the ctest budget as one test; it is split into named subsets whose union is exactly the
// matrix (checked at compile time and by strix-shared-pre-case-select-tests), each registered as its own ctest with a
// TIMEOUT. The fixture prints one progress line per (rows, kind, stream) case with its elapsed time, so a case that
// blocks is named by the last line before the timeout. A subset can also be a comma list of rows from the matrix.
// Host only, no HIP include.
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::test::shared_pre_cases {

inline constexpr std::array<unsigned, 11> kRows{32U, 40U, 48U, 56U, 64U, 256U, 288U, 512U, 1000U, 1024U, 8192U};
inline constexpr unsigned kKinds = 9U;  // gate_up_values kinds 0..8
inline constexpr unsigned kStreams = 2U;  // owner stream, side stream

struct Subset {
    std::string_view name;
    std::array<unsigned, 5> rows;  // 0 = unused slot
    unsigned timeout_seconds;      // ctest TIMEOUT of the subset (CMakeLists.txt uses the same values)
};
// Names are registered as strix-hip-shared-pre-fixtures-<name>.
inline constexpr std::array<Subset, 4> kSubsets{{
    {"short", {32U, 40U, 48U, 56U, 64U}, 150U},
    {"mid", {256U, 288U, 512U, 0U, 0U}, 150U},
    {"wide", {1000U, 1024U, 0U, 0U, 0U}, 150U},
    {"r8192", {8192U, 0U, 0U, 0U, 0U}, 300U},
}};

// Every matrix row is in exactly one subset and every subset row is in the matrix.
consteval bool subsets_partition_rows() {
    for (const auto r : kRows) {
        unsigned seen = 0U;
        for (const auto& s : kSubsets)
            for (const auto v : s.rows) seen += v == r ? 1U : 0U;
        if (seen != 1U) return false;
    }
    for (const auto& s : kSubsets)
        for (const auto v : s.rows) {
            if (v == 0U) continue;
            bool known = false;
            for (const auto r : kRows) known = known || r == v;
            if (!known) return false;
        }
    return true;
}
static_assert(subsets_partition_rows(), "shared pre subsets must partition the row matrix");

// "" or "all" = the whole matrix in matrix order; a subset name; or a comma list of matrix rows (kept in matrix order,
// duplicates removed). Anything else throws std::invalid_argument naming the spec.
inline std::vector<unsigned> select_rows(std::string_view spec) {
    std::vector<unsigned> out;
    if (spec.empty() || spec == "all") return {kRows.begin(), kRows.end()};
    for (const auto& s : kSubsets)
        if (spec == s.name) {
            for (const auto v : s.rows)
                if (v != 0U) out.push_back(v);
            return out;
        }
    std::array<bool, kRows.size()> want{};
    std::size_t at = 0U;
    while (at <= spec.size()) {
        const auto comma = spec.find(',', at);
        const auto item = spec.substr(at, comma == std::string_view::npos ? std::string_view::npos : comma - at);
        unsigned value = 0U;
        bool digits = !item.empty() && item.size() <= 6U;
        for (const char c : item) {
            digits = digits && c >= '0' && c <= '9';
            if (digits) value = value * 10U + static_cast<unsigned>(c - '0');
        }
        bool known = false;
        for (std::size_t i = 0; digits && i < kRows.size(); ++i)
            if (kRows[i] == value) { want[i] = true; known = true; }
        if (!known) throw std::invalid_argument("shared pre case selection '" + std::string(spec) + "' is not all, a subset name or a list of matrix rows");
        if (comma == std::string_view::npos) break;
        at = comma + 1U;
    }
    for (std::size_t i = 0; i < kRows.size(); ++i)
        if (want[i]) out.push_back(kRows[i]);
    return out;
}

}  // namespace strix::test::shared_pre_cases
