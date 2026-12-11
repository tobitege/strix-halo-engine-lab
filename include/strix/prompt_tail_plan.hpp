#pragma once
// Prompt row ladder of the dense prompt projections (GDN in/out, shared expert gate|up and down) and its tail policy.
// Backend-neutral: the launchers walk the prompt rows with next(), the host tests check the plan.
//
// The ladder takes, for the rows left (a multiple of kTileRows), the widest launch the configuration admits:
// 256 / 128 rows (dense_wide), 64, 32, 16 (wide), else 8. With the FP16 WMMA prompt family (f16), launches of 32..256
// rows run the WMMA kernel; the 8/16-row launches of the tail run exact rows (the incumbent, Policy::exact_rows).
//
// Policy::masked32 ("tail-mask32-v1", TURBO, explicit opt-in): a tail of 8, 16 or 24 rows (fewer than kNominalRows
// left) runs as ONE WMMA launch on the nominal 32-row layout. Rows valid..31 of that launch read the last valid row
// again and are never stored (the row mask), so every stored row keeps its own dot products and no row outside the
// launch is written. It changes the arithmetic of the tail rows (FP16 WMMA instead of exact rows) and therefore has
// its own numerical identity; every launch of 32 or more rows is unchanged.
#include <cstdint>
#include <string_view>
#include <vector>

namespace strix::prompt_tail {

enum class Policy : std::uint8_t { exact_rows = 0U, masked32 = 1U };

inline constexpr std::uint32_t kTileRows = 8U;
inline constexpr std::uint32_t kNominalRows = 32U;
inline constexpr std::string_view kMasked32Identity = "tail-mask32-v1";

[[nodiscard]] constexpr std::string_view identity(Policy policy) noexcept {
    return policy == Policy::masked32 ? kMasked32Identity : std::string_view{"exact-rows"};
}

// Rows a masked tail launch may carry (a multiple of kTileRows below kNominalRows).
[[nodiscard]] constexpr bool masked_rows(std::uint32_t rows) noexcept {
    return rows != 0U && rows < kNominalRows && rows % kTileRows == 0U;
}
// Row counts no exact-rows launch takes: they exist only as masked tails.
[[nodiscard]] constexpr bool masked_only_rows(std::uint32_t rows) noexcept {
    return masked_rows(rows) && rows != 8U && rows != 16U;
}

// Ladder configuration of one launcher family (values as the launcher resolved them).
struct Ladder {
    std::uint32_t dense_wide = 0U;  // 256 / 128: widest dense launch, 0 = none
    std::uint32_t wide = 64U;       // 64 / 32 / 16 / 8: widest narrow launch
    bool f16 = false;               // launches of 32..256 rows run the FP16 WMMA kernel
};

struct Launch {
    std::uint32_t first = 0U;    // first prompt row of the launch
    std::uint32_t nominal = 0U;  // rows of the kernel layout
    std::uint32_t valid = 0U;    // rows read and stored (valid <= nominal)
    bool wmma = false;           // runs the FP16 WMMA kernel
    [[nodiscard]] constexpr bool masked() const noexcept { return valid != nominal; }
    friend constexpr bool operator==(const Launch&, const Launch&) = default;
};

// The masked tail applies only where the incumbent ladder would split the tail into exact-row launches.
[[nodiscard]] constexpr bool masked_admitted(const Ladder& ladder, Policy policy) noexcept {
    return policy == Policy::masked32 && ladder.f16 && ladder.wide >= kNominalRows;
}

// Next launch for `left` rows (a positive multiple of kTileRows) starting at row `first`.
[[nodiscard]] constexpr Launch next(std::uint32_t first, std::uint32_t left, const Ladder& ladder, Policy policy) noexcept {
    std::uint32_t rows = 8U;
    if (ladder.dense_wide >= 256U && left >= 256U) rows = 256U;
    else if (ladder.dense_wide >= 128U && left >= 128U) rows = 128U;
    else if (ladder.wide >= 64U && left >= 64U) rows = 64U;
    else if (ladder.wide >= 32U && left >= 32U) rows = 32U;
    else if (masked_admitted(ladder, policy) && masked_rows(left)) return {first, kNominalRows, left, true};
    else if (ladder.wide >= 16U && left >= 16U) rows = 16U;
    return {first, rows, rows, ladder.f16 && rows >= kNominalRows};
}

// Prompt rows padded to whole tiles (the launchers walk tiles of kTileRows rows).
[[nodiscard]] constexpr std::uint32_t tile_rows(std::uint32_t rows) noexcept {
    return (rows + kTileRows - 1U) / kTileRows * kTileRows;
}

// Whole plan of a prompt of `rows` rows (rounded up to tiles).
[[nodiscard]] inline std::vector<Launch> plan(std::uint32_t rows, const Ladder& ladder, Policy policy) {
    std::vector<Launch> launches;
    const std::uint32_t total = tile_rows(rows);
    for (std::uint32_t first = 0U; first < total;) {
        const auto launch = next(first, total - first, ladder, policy);
        launches.push_back(launch);
        first += launch.valid;
    }
    return launches;
}

// Leading rows of the plan of `rows` rows whose launches are full FP16 WMMA launches (wmma and not masked), up to the
// first launch of another form. A whole-call form with the same per-row arithmetic as those launches may take exactly
// these rows and leave the rest to the plan: next() depends only on the rows left, so the walk resumed at the prefix
// gives the same remaining launches. Never more than `rows` (a launch padding a partial last tile ends the prefix).
[[nodiscard]] constexpr std::uint32_t wmma_prefix_rows(std::uint32_t rows, const Ladder& ladder, Policy policy) noexcept {
    const std::uint32_t total = tile_rows(rows);
    std::uint32_t first = 0U;
    while (first < total) {
        const auto launch = next(first, total - first, ladder, policy);
        if (!launch.wmma || launch.masked() || first + launch.valid > rows) break;
        first += launch.valid;
    }
    return first;
}

// Row r of a launch's nominal layout: the row it reads (the last valid row for r >= valid) and whether it is stored.
[[nodiscard]] constexpr std::uint32_t source_row(const Launch& launch, std::uint32_t r) noexcept {
    return r < launch.valid ? r : launch.valid - 1U;
}
[[nodiscard]] constexpr bool stored_row(const Launch& launch, std::uint32_t r) noexcept { return r < launch.valid; }

} // namespace strix::prompt_tail
