#pragma once

#include "attn_core/paged_prepared_kv.hpp"
#include "strix/attn/paged_step_lanes.hpp"
#include "kv_q_read_cases.hpp"

#include <limits>

namespace paged_store_fixture {

namespace store = strix::attn_core::paged_kv;
namespace grouped = strix::attn::kv_grouped_rows;
using strix::kv::Form;

template <class Runtime, Form F>
bool exercise() {
    using kv_q_cases::Buffer;
    constexpr unsigned heads = 2U, dim = 128U, block_rows = grouped::page_rows_for(F);
    constexpr unsigned slots = 2U * block_rows - 3U, count = 3U;
    constexpr grouped::Row<F> layout{heads, dim};
    constexpr auto plane_bytes = block_rows * layout.bytes();
    constexpr auto bytes = 4U * plane_bytes;
    constexpr std::uint8_t sentinel = 0xA5U;

    Buffer<Runtime, std::uint8_t> reference(bytes), candidate(bytes);
    Buffer<Runtime, std::uintptr_t> table(2U);
    Buffer<Runtime, float> keys(count * heads * dim), values(count * heads * dim);
    Buffer<Runtime, unsigned> descriptor(3U * count), failure(1U);
    Buffer<Runtime, strix::state::SlotEntry> entry(1U);
    auto* const positions = descriptor.get();
    auto* const slots_by_lane = positions + count;
    auto* const flags = slots_by_lane + count;
    positions[0] = slots - 1U;
    positions[1] = slots;
    positions[2] = slots_by_lane[2] = UINT32_MAX;
    slots_by_lane[0] = slots_by_lane[1] = flags[2] = 0U;
    flags[0] = flags[1] = strix::state::kLaneWrites;
    entry[0] = {reinterpret_cast<std::uintptr_t>(table.get()), 0U, 0U, 2U, 0U};
    const grouped::Pages pages{table.get(), 0U, plane_bytes, {}, block_rows};
    const strix::attn::PagedStepLanes lanes{{positions, slots_by_lane, flags, entry.get(), 1U, 1U, count},
                                           {0U, 0U}, pages, 0U, count};
    const store::Append append{{}, keys.get(), values.get(), 0U, count, heads, dim, slots, true, failure.get()};
    for (unsigned i = 0U; i < count * heads * dim; ++i) {
        keys[i] = static_cast<float>(static_cast<int>(i % 181U) - 90) * 0.03125F;
        values[i] = static_cast<float>(static_cast<int>(i % 73U) - 36) * 0.015625F;
    }
    keys[2U * heads * dim] = std::numeric_limits<float>::quiet_NaN();

    const auto run = [&](auto& image, bool fused, unsigned initial_failure) {
        std::fill_n(image.get(), bytes, sentinel);
        // Reverse the pages so wraparound resolves two different blocks.
        table[0] = reinterpret_cast<std::uintptr_t>(image.get() + 2U * plane_bytes);
        table[1] = reinterpret_cast<std::uintptr_t>(image.get());
        failure[0] = initial_failure;
        Runtime::check(store::enqueue_quantized<F>(append, lanes, nullptr, fused));
        Runtime::synchronize();
        return failure[0];
    };
    const auto untouched = [](const std::uint8_t* p, std::size_t n) {
        return std::all_of(p, p + n, [](std::uint8_t byte) { return byte == sentinel; });
    };
    if (run(reference, false, 0U) != 0U || run(candidate, true, 0U) != 0U ||
        std::memcmp(reference.get(), candidate.get(), bytes) != 0 || untouched(candidate.get(), bytes)) return false;
    if (run(candidate, true, 4U) != 4U || !untouched(candidate.get(), bytes)) return false;

    const auto rejects_head = [&](float bad) {
        keys[dim - 1U] = bad;
        if (run(candidate, true, 0U) != 1U) return false;
        const auto* key = pages.row(slots - 1U, false, layout.bytes());
        return untouched(layout.codes(key, 0U), layout.codes_per_head()) &&
               untouched(layout.scales(key, 0U), layout.scales_per_head()) &&
               untouched(pages.row(1U, false, layout.bytes()), layout.bytes());
    };
    if (!rejects_head(std::numeric_limits<float>::quiet_NaN())) return false;
    if constexpr (F == Form::int4_g16) {
        if (!rejects_head(1.0e8F)) return false;
    }
    return true;
}

template <class Runtime>
bool run() {
    const bool pass = exercise<Runtime, Form::int8_token>() &&
                      exercise<Runtime, Form::int4_g16>() &&
                      exercise<Runtime, Form::nvfp4_g16_paged>();
    std::fprintf(pass ? stdout : stderr, "paged KV fused store byte and failure checks %s\n", pass ? "PASS" : "FAIL");
    return pass;
}

} // namespace paged_store_fixture
