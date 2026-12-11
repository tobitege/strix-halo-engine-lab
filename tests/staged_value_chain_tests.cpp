// Staged selected-slot value chain (include/strix/attn/staged_value_chain.hpp; HIP body attention_value_draft_kernel):
// a host emulation of the kernel's block schedule (two LDS buffers by block parity, value loads one block ahead,
// staging two blocks ahead, masked tail) gives the bits of the plain ascending fma chain for every count 0 .. 2051,
// Depth 16 / 32 / 64 and 1 / 4 heads per value load.
#include "strix/attn/staged_value_chain.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace sv = strix::attn::staged_value;

float bf16_to_float(std::uint16_t bits) {
    const std::uint32_t word = static_cast<std::uint32_t>(bits) << 16U;
    float f;
    std::memcpy(&f, &word, sizeof f);
    return f;
}
std::uint32_t float_bits(float f) {
    std::uint32_t w;
    std::memcpy(&w, &f, sizeof w);
    return w;
}

struct Case {
    std::uint32_t count = 0, maximum = 0, heads = 0;
    std::vector<std::uint32_t> selected;    // [maximum]
    std::vector<float> probability;         // [heads][maximum]
    std::vector<std::uint16_t> value;       // value row per token
};

// The reference chain (attention_output_body): sum = fma(p, v, sum) for slot 0 .. count - 1.
std::vector<float> reference(const Case& c) {
    std::vector<float> sum(c.heads, 0.0F);
    for (std::uint32_t slot = 0; slot < c.count; ++slot)
        for (std::uint32_t h = 0; h < c.heads; ++h)
            sum[h] = std::fma(c.probability[h * c.maximum + slot], bf16_to_float(c.value[c.selected[slot]]), sum[h]);
    return sum;
}

// Host statement of the kernel's schedule for one lane (one feature): same staging, buffers, loads and masking.
std::vector<float> staged(const Case& c, std::uint32_t depth, bool pack = false) {
    const std::uint32_t items = sv::stage_items(c.heads, depth);
    std::vector<std::uint32_t> index_lds(2U * depth, 0xFFFFFFFFU), pending(items);
    std::vector<float> probability_lds(2U * c.heads * depth, NAN);
    std::vector<std::uint32_t> raw(2U * depth, 0xFFFFFFFFU);
    const auto load_stage = [&](std::uint32_t first) {
        for (std::uint32_t item = 0; item < items; ++item) {
            const auto at = sv::stage_item(item, depth);
            const auto slot = sv::read_slot(first, at.offset, c.count);
            pending[item] = at.row == 0U ? c.selected[slot] : float_bits(c.probability[(at.row - 1U) * c.maximum + slot]);
        }
    };
    const auto store_stage = [&](std::uint32_t b) {
        for (std::uint32_t item = 0; item < items; ++item) {
            const auto at = sv::stage_item(item, depth);
            if (at.row == 0U) index_lds[b * depth + at.offset] = pending[item];
            else {
                float f;
                std::memcpy(&f, &pending[item], sizeof f);
                probability_lds[(b * c.heads + at.row - 1U) * depth + at.offset] = f;
            }
        }
    };
    const auto load_values = [&](std::uint32_t r, std::uint32_t b) {
        if (pack) {  // trait Pack: offsets 2i and 2i + 1 in word i (even offset low)
            for (std::uint32_t i = 0; i < depth / 2U; ++i)
                raw[r * depth + i] = sv::pack_pair(c.value[index_lds[b * depth + 2U * i]], c.value[index_lds[b * depth + 2U * i + 1U]]);
        } else
            for (std::uint32_t i = 0; i < depth; ++i) raw[r * depth + i] = c.value[index_lds[b * depth + i]];
    };
    std::vector<float> sum(c.heads, 0.0F);
    const auto accumulate = [&](std::uint32_t r, std::uint32_t b, std::uint32_t first) {
        for (std::uint32_t i = 0; i < depth; ++i) {
            float v;
            if (pack) {
                const auto bits = sv::unpack_bits(raw[r * depth + i / 2U], i);
                std::memcpy(&v, &bits, sizeof v);
            } else v = bf16_to_float(static_cast<std::uint16_t>(raw[r * depth + i]));
            const bool on = sv::active(first, i, c.count);
            for (std::uint32_t h = 0; h < c.heads; ++h) {
                const float product_sum = std::fma(probability_lds[(b * c.heads + h) * depth + i], v, sum[h]);
                sum[h] = on ? product_sum : sum[h];
            }
        }
    };
    const auto block_count = sv::blocks(c.count, depth);
    const auto step = [&](std::uint32_t parity, std::uint32_t block) {
        if (sv::buffer(block) != parity) std::abort();
        if (block + 1U < block_count) load_values(parity ^ 1U, parity ^ 1U);
        const bool stage_next = block + 2U < block_count;
        if (stage_next) load_stage((block + 2U) * depth);
        accumulate(parity, parity, block * depth);
        if (stage_next) store_stage(parity);
    };
    load_stage(0U);
    store_stage(0U);
    if (block_count > 1U) {
        load_stage(depth);
        store_stage(1U);
    }
    load_values(0U, 0U);
    for (std::uint32_t block = 0;; block += 2U) {
        step(0U, block);
        if (block + 1U >= block_count) break;
        step(1U, block + 1U);
        if (block + 2U >= block_count) break;
    }
    return sum;
}

} // namespace

int main() {
    std::mt19937 rng(20261130U);
    std::uniform_real_distribution<float> unit(0.0F, 1.0F);
    std::uniform_int_distribution<int> bf16(0, 0xFFFF);
    constexpr std::uint32_t tokens = 4096, maximum = 2051;
    Case c;
    c.maximum = maximum;
    c.value.resize(tokens);
    for (auto& v : c.value) {
        auto bits = static_cast<std::uint16_t>(bf16(rng));
        if ((bits & 0x7F80U) == 0x7F80U) bits = static_cast<std::uint16_t>(bits & 0xBFFFU);  // finite values only
        v = bits;
    }
    c.selected.resize(maximum);
    std::uint64_t checked = 0;
    for (const std::uint32_t heads : {1U, 4U}) {
        c.heads = heads;
        c.probability.resize(static_cast<std::size_t>(heads) * maximum);
        for (auto& p : c.probability) p = unit(rng);
        for (std::uint32_t count = 0; count <= maximum; ++count) {
            c.count = count;
            for (auto& s : c.selected) s = static_cast<std::uint32_t>(rng() % tokens);
            const auto want = reference(c);
            for (const std::uint32_t depth : {16U, 32U, 64U, 128U})
            for (const bool pack : {false, true}) {
                const auto got = staged(c, depth, pack);
                for (std::uint32_t h = 0; h < heads; ++h)
                    if (float_bits(got[h]) != float_bits(want[h])) {
                        std::fprintf(stderr, "FAIL heads %u count %u depth %u/pack %d head %u: %08x != %08x\n", heads, count, depth, static_cast<int>(pack), h,
                            float_bits(got[h]), float_bits(want[h]));
                        return 1;
                    }
                ++checked;
            }
        }
    }
    if (sv::blocks(0U, 64U) != 0U || sv::blocks(1U, 64U) != 1U || sv::blocks(64U, 64U) != 1U || sv::blocks(65U, 64U) != 2U ||
        sv::read_slot(64U, 3U, 66U) != 0U || sv::read_slot(64U, 1U, 66U) != 65U || sv::buffer(3U) != 1U) {
        std::fprintf(stderr, "FAIL schedule constants\n");
        return 1;
    }
    for (std::uint32_t even = 0; even <= 0xFFFFU; even += 0x0101U)
        for (std::uint32_t odd = 0; odd <= 0xFFFFU; ++odd) {
            const auto word = sv::pack_pair(static_cast<std::uint16_t>(even), static_cast<std::uint16_t>(odd));
            if (sv::unpack_bits(word, 0U) != even << 16U || sv::unpack_bits(word, 1U) != odd << 16U ||
                sv::unpack_bits(word, 6U) != even << 16U || sv::unpack_bits(word, 63U) != odd << 16U) {
                std::fprintf(stderr, "FAIL packed pair %04x %04x\n", even, odd);
                return 1;
            }
        }
    std::printf("staged value chain: %llu (heads, count, depth, pack) cases bit-identical to the ascending fma chain\n",
        static_cast<unsigned long long>(checked));
    return 0;
}
