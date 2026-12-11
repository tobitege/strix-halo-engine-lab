// Target tap contract (include/strix/spec/target_tap.hpp): the post-mix stream-0 tap point, its plane geometry and
// the one-stream BF16 row copy, and the drafter's side of the contract (ResidentPlan::tap_contract).
#include "spec/dflash/resident_plan.hpp"
#include "strix/spec/target_tap.hpp"

#include <array>
#include <cstdint>
#include <algorithm>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using strix::spec::TargetTapContract;
using strix::spec::TargetTapPoint;
namespace tap = strix::spec::target_tap;
namespace rows = strix::attn::cache_rows;

int failures = 0;
void expect(bool ok, const char* what, std::uint64_t a = 0U, std::uint64_t b = 0U) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL %s (%llu %llu)\n", what, static_cast<unsigned long long>(a),
                     static_cast<unsigned long long>(b));
    }
}

template <class Fn>
bool throws(Fn&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

void contract_cases() {
    // A 4-stream target tapped at five layers, hidden 2,048.
    const std::array<std::uint32_t, 5U> layers{19U, 23U, 27U, 31U, 35U};
    const auto contract = TargetTapContract::post_mix_stream0(2048U, 4U, layers);
    expect(contract.point == TargetTapPoint::post_mix_stream0 && contract.tap_count() == 5U &&
           contract.tap_width() == 10240U, "five taps of one 2,048-wide stream");
    expect(contract.bytes_per_token() == 5U * 4096U, "4 KiB per token and tap, whatever the stream count");
    expect(contract.tap_index(19U) == 0U && contract.tap_index(27U) == 2U && contract.tap_index(35U) == 4U &&
           !contract.tap_index(20U).has_value(), "a layer's column block");
    contract.validate(36U);
    expect(throws([&] { contract.validate(35U); }), "a tap past the target's layers is refused");
    auto bad = contract;
    bad.layers[1] = 19U;
    expect(throws([&] { bad.validate(64U); }), "a layer tapped twice is refused");
    bad = contract;
    bad.layers.clear();
    expect(throws([&] { bad.validate(64U); }), "an empty tap list is refused");
    bad = contract;
    bad.hidden = 0U;
    expect(throws([&] { bad.validate(64U); }), "an empty row is refused");

    // The drafter's side comes from its config: same layers, same order, same row width.
    strix::spec::dflash::Config c;
    c.hidden = 2048U;
    c.target_layers = {19U, 23U, 27U, 31U, 35U};
    const auto mine = strix::spec::dflash::ResidentPlan::tap_contract(c, TargetTapPoint::post_mix_stream0);
    expect(mine.tap_width() == c.tap_width() && contract.serves(mine), "the target's contract serves the drafter");
    expect(!contract.serves(strix::spec::dflash::ResidentPlan::tap_contract(c)),
           "an adapter-plane drafter is not served by a post-mix tap");
    c.target_layers = {19U, 27U, 23U, 31U, 35U};
    expect(!contract.serves(strix::spec::dflash::ResidentPlan::tap_contract(c, TargetTapPoint::post_mix_stream0)),
           "the concatenation order is part of the contract");
    c.target_layers = {19U, 23U, 27U, 31U, 35U};
    c.hidden = 1024U;
    expect(!contract.serves(strix::spec::dflash::ResidentPlan::tap_contract(c, TargetTapPoint::post_mix_stream0)),
           "the row width is part of the contract");
}

void copy_cases() {
    constexpr unsigned hidden = 24U, streams = 4U, taps = 5U, rows_n = 6U, slots = 16U;
    constexpr std::uint16_t untouched = 0xbeefU;
    std::mt19937 rng(3U);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    const std::array<std::uint32_t, taps> layers{19U, 23U, 27U, 31U, 35U};
    const auto contract = TargetTapContract::post_mix_stream0(hidden, streams, layers);
    constexpr std::uint32_t target_layers = 36U;

    // Each tapped layer has its own post-mix rows [row][stream][hidden].
    std::vector<std::vector<std::uint16_t>> mixed(taps, std::vector<std::uint16_t>(std::size_t{rows_n} * streams * hidden));
    for (auto& layer : mixed)
        for (auto& x : layer) x = rows::encode(normal(rng));

    for (const unsigned ring : {0U, slots}) {
        const std::uint64_t first = ring == 0U ? 3U : 29U;  // the ring case wraps: slots 13, 14, 15, 0, 1, 2
        std::vector<std::uint16_t> plane(std::size_t{ring == 0U ? first + rows_n : slots} * taps * hidden, untouched);
        unsigned failure = 0U;
        // Layers 23 and 31 (taps 1 and 3) are copied; the others' column blocks must stay as they were.
        for (const unsigned index : {1U, 3U}) {
            const auto launch = tap::copy_post_mix_stream0(contract, target_layers, layers[index], mixed[index].data(),
                                                           rows_n, plane.data(), first, ring, &failure);
            expect(launch.elements == std::size_t{rows_n} * hidden, "one element per BF16 of stream 0");
            for (std::size_t i = 0U; i < launch.elements; ++i) launch.copy(i);
        }
        bool exact = true, others = true;
        std::size_t written = 0U;
        for (std::size_t at = 0U; at < plane.size(); ++at) {
            const auto slot = at / (taps * hidden), index = at / hidden % taps, column = at % hidden;
            // The position this slot holds, if any.
            std::uint64_t row = rows_n;
            for (std::uint64_t r = 0U; r < rows_n; ++r)
                if (rows::slot({taps * hidden, ring}, first + r) == slot) row = r;
            if (row < rows_n && (index == 1U || index == 3U)) {
                exact = exact && plane[at] == mixed[index][row * streams * hidden + column];  // stream 0 only
                ++written;
            } else {
                others = others && plane[at] == untouched;
            }
        }
        expect(exact, "the tap is stream 0 of the post-mix row, bit for bit", ring);
        expect(others && written == std::size_t{2U} * rows_n * hidden, "no other stream, tap or slot is written", ring);
        expect(failure == 0U, "finite rows raise no failure", ring);
    }

    // FP32 post-mix rows round to nearest even (the cache-row encoding).
    std::vector<float> wide(std::size_t{rows_n} * streams * hidden);
    for (auto& x : wide) x = normal(rng);
    std::vector<std::uint16_t> plane(std::size_t{rows_n} * taps * hidden, untouched);
    unsigned failure = 0U;
    const auto launch = tap::copy_post_mix_stream0(contract, target_layers, 35U, wide.data(), rows_n, plane.data(), 0U,
                                                   0U, &failure);
    for (std::size_t i = 0U; i < launch.elements; ++i) launch.copy(i);
    bool rounded = true;
    for (unsigned row = 0U; row < rows_n; ++row)
        for (unsigned column = 0U; column < hidden; ++column)
            rounded = rounded && plane[(std::size_t{row} * taps + 4U) * hidden + column] ==
                                     rows::encode(wide[std::size_t{row} * streams * hidden + column]);
    expect(rounded && failure == 0U, "FP32 rows are stored BF16 round-to-nearest-even");

    // FP32 values that do not store finite raise the failure word, each alone: a NaN, an infinity and a finite value
    // that rounds to a BF16 infinity. A value in another stream never does. The stored bits are still the encoding.
    const float huge = std::numeric_limits<float>::max();
    expect(!rows::finite(rows::encode(huge)), "the largest float rounds to a BF16 infinity");
    for (const float poison : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                               -std::numeric_limits<float>::infinity(), huge, -huge}) {
        auto bad = wide;
        bad[std::size_t{2U} * streams * hidden + 5U] = poison;  // row 2, stream 0
        failure = 0U;
        const auto flagged = tap::copy_post_mix_stream0(contract, target_layers, 35U, bad.data(), rows_n, plane.data(),
                                                        0U, 0U, &failure);
        for (std::size_t i = 0U; i < flagged.elements; ++i) flagged.copy(i);
        expect(failure == 1U, "a value that does not store finite raises the failure word");
        expect(plane[(std::size_t{2U} * taps + 4U) * hidden + 5U] == rows::encode(poison),
               "the stored bits are the value's encoding");
        bad = wide;
        bad[std::size_t{2U} * streams * hidden + hidden + 5U] = poison;  // row 2, stream 1: not tapped
        failure = 0U;
        const auto clean = tap::copy_post_mix_stream0(contract, target_layers, 35U, bad.data(), rows_n, plane.data(), 0U,
                                                      0U, &failure);
        for (std::size_t i = 0U; i < clean.elements; ++i) clean.copy(i);
        expect(failure == 0U, "a value of another stream is not read");
    }
    // A non-finite BF16 source is flagged under the same rule.
    {
        auto bad = mixed[0];
        bad[7U] = 0x7f80U;  // +Inf, row 0 stream 0
        failure = 0U;
        const auto flagged = tap::copy_post_mix_stream0(contract, target_layers, 19U, bad.data(), rows_n, plane.data(),
                                                        0U, 0U, &failure);
        for (std::size_t i = 0U; i < flagged.elements; ++i) flagged.copy(i);
        expect(failure == 1U, "a non-finite BF16 row raises the failure word");
    }

    // The factory is the only way to build the copy: it refuses what the contract does not cover.
    std::vector<std::uint16_t> ring_plane(std::size_t{slots} * taps * hidden, untouched);
    expect(tap::launch_rows_fit(slots, slots) && !tap::launch_rows_fit(slots + 1U, slots) &&
           tap::launch_rows_fit(1000U, 0U) && !tap::launch_rows_fit(0U, slots), "a launch fits its ring");
    std::vector<std::uint16_t> many(std::size_t{slots + 1U} * streams * hidden, std::uint16_t{0});
    expect(throws([&] {
               (void)tap::copy_post_mix_stream0(contract, target_layers, 19U, many.data(), slots + 1U,
                                                ring_plane.data(), 0U, slots, &failure);
           }), "a launch over more rows than the ring holds is refused");
    (void)tap::copy_post_mix_stream0(contract, target_layers, 19U, many.data(), slots, ring_plane.data(), 5U, slots,
                                     &failure);  // exactly one ring of rows: every slot once
    expect(std::ranges::all_of(ring_plane, [&](std::uint16_t x) { return x == untouched; }),
           "building a launch writes nothing");
    expect(throws([&] {
               (void)tap::copy_post_mix_stream0(contract, target_layers, 20U, many.data(), 1U, ring_plane.data(), 0U,
                                                slots, &failure);
           }), "a layer the contract does not tap is refused");
    expect(throws([&] {
               (void)tap::copy_post_mix_stream0(contract, 35U, 19U, many.data(), 1U, ring_plane.data(), 0U, slots,
                                                &failure);
           }), "a contract that names a layer the target does not have is refused");
    expect(throws([&] {
               (void)tap::copy_post_mix_stream0(contract, target_layers, 19U, many.data(), 0U, ring_plane.data(), 0U,
                                                slots, &failure);
           }) && throws([&] {
               (void)tap::copy_post_mix_stream0(contract, target_layers, 19U, many.data(), 1U, ring_plane.data(), 0U,
                                                slots, static_cast<unsigned*>(nullptr));
           }), "an empty launch or a missing failure word is refused");
    auto adapter = contract;
    adapter.point = TargetTapPoint::adapter_plane;
    expect(throws([&] {
               (void)tap::copy_post_mix_stream0(adapter, target_layers, 19U, many.data(), 1U, ring_plane.data(), 0U,
                                                slots, &failure);
           }), "an adapter-plane contract has no post-mix copy");
}

}  // namespace

int main() {
    contract_cases();
    copy_cases();
    if (failures == 0) {
        std::puts("spec target tap: PASS");
        return 0;
    }
    std::fprintf(stderr, "spec target tap: %d failure(s)\n", failures);
    return 1;
}
