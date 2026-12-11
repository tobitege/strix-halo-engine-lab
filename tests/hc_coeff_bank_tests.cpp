// Resident FP16 coefficient bank of the hyper-connection prompt projection (strix/hc/hc_coeff_bank.hpp), host side:
// narrowed bytes, slot tails and guard bytes, the projection's read pattern (the second column tile and the last
// K stage), sharing and caching, and every decline that keeps the FP32 narrowing source.
#include "strix/hc/hc_coeff_bank.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

namespace {

namespace cb = strix::hc::coeff_bank;

int failures = 0;
int checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL %s\n", what);
    }
}

float from_bits(std::uint32_t b) { return std::bit_cast<float>(b); }

void narrowed_bytes() {
    struct Case {
        float in;
        std::uint16_t out;
        const char* what;
    };
    const Case cases[] = {
        {1.0F, 0x3c00, "one"},
        {-2.5F, 0xc100, "negative"},
        {0.0F, 0x0000, "zero"},
        {-0.0F, 0x8000, "negative zero"},
        {65504.0F, 0x7bff, "largest finite"},
        {65519.0F, 0x7bff, "below the overflow tie"},
        {65520.0F, 0x7c00, "overflow tie rounds to infinity"},
        {1.0e9F, 0x7c00, "overflow"},
        {std::numeric_limits<float>::infinity(), 0x7c00, "infinity"},
        {from_bits(0x3f801000U), 0x3c00, "tie to even (down)"},
        {from_bits(0x3f803000U), 0x3c02, "tie to even (up)"},
        {from_bits(0x3f801001U), 0x3c01, "above the tie"},
        {0x1p-24F, 0x0001, "smallest subnormal"},
        {0x1p-25F, 0x0000, "half the smallest subnormal ties to zero"},
        {0x3p-25F, 0x0002, "subnormal tie to even"},
        {0x1p-14F, 0x0400, "smallest normal"},
        {0x1p-30F, 0x0000, "underflow"},
    };
    for (const Case& c : cases) {
        std::uint16_t out = 0xffff;
        cb::narrow(std::span<const float>(&c.in, 1), &out);
        check(out == c.out, c.what);
    }
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::uint16_t out = 0;
    cb::narrow(std::span<const float>(&nan, 1), &out);
    check((out & 0x7c00U) == 0x7c00U && (out & 0x03ffU) != 0, "NaN stays NaN");
}

// Host emulation of Columns::stage of src/core/hc_prompt_wmma.hpp: output = 16 t + col, 8 x 8 values from
// output * Inputs + unit * 16 + i * 8 (unit = first of the stage's four 16-element k units, a multiple of 4);
// outputs >= Outputs stage zeros. Host side this checks the slot addressing of the index under the kernel's read
// pattern; the device conversion itself is compared with these bits by hip_glm_prefill_tests (hc-wmma).
template <unsigned Inputs, unsigned Outputs>
bool stage_equal(const std::vector<float>& f32, const std::uint16_t* f16, unsigned t, unsigned col, unsigned unit) {
    const unsigned output = 16U * t + col;
    for (unsigned i = 0; i < 8U; ++i)
        for (unsigned j = 0; j < 8U; ++j) {
            std::uint16_t narrowed = 0, resident = 0;
            if (output < Outputs) {
                const std::size_t at = std::size_t{output} * Inputs + unit * 16U + i * 8U + j;
                narrowed = strix::numeric::f16_bits::f32_to_f16_bits(f32[at]);
                resident = f16[at];
            }
            if (narrowed != resident) return false;
        }
    return true;
}

void glm_geometry() {
    constexpr unsigned kInputs = 4U * 4096U, kOutputs = 24U;
    constexpr std::uint64_t kElems = std::uint64_t{kInputs} * kOutputs;
    std::vector<float> a(kElems), b(kElems);
    std::uint32_t state = 0x1234567U;
    for (std::size_t i = 0; i < kElems; ++i) {
        state = state * 1664525U + 1013904223U;
        // Mixed magnitudes with exact ties (low 13 mantissa bits 0x1000) every 7th value.
        std::uint32_t bits = 0x38000000U + (state >> 6);
        if (i % 7 == 0) bits = (bits & ~0x1fffU) | 0x1000U;
        a[i] = from_bits(bits | ((state & 1U) << 31));
        b[i] = -a[i] * 0.5F;
    }
    const std::array<cb::Source, 3> sources{{{a.data(), kElems}, {b.data(), kElems}, {a.data(), kElems}}};
    const cb::Plan p = cb::plan(sources);
    check(p.ok() && p.slots.size() == 2, "GLM: two unique sites of three requests");
    check(p.slot_of.size() == 3 && p.slot_of[0] == 0 && p.slot_of[1] == 1 && p.slot_of[2] == 0, "GLM: repeated site shares its slot");
    check(p.bytes == 2U * 786432U && p.slots[1].offset == 786432U, "GLM: 24 x 16384 FP16 = 786432 bytes per slot");
    check(p.source_bytes == 2U * kElems * 4U, "GLM: FP32 bytes of the unique sources");
    check(p.bytes * 2U == p.source_bytes, "GLM: the image reads half the coefficient bytes");

    std::vector<unsigned char> arena(p.bytes, 0xa5);
    cb::Index index;
    std::size_t narrowed = 0;
    const auto host_narrow = [&](const void* f32, void* f16, std::uint64_t n) {
        ++narrowed;
        cb::narrow(std::span<const float>(static_cast<const float*>(f32), n), static_cast<std::uint16_t*>(f16));
    };
    check(index.find(a.data(), kElems) == nullptr, "GLM: nothing resolves before preparation");
    check(index.prepare(p, arena.data(), host_narrow) == 2 && narrowed == 2, "GLM: one narrowing per unique slot");
    check(index.prepare(p, arena.data(), host_narrow) == 0 && narrowed == 2, "GLM: a second preparation is cached");
    const std::uint16_t* fa = index.find(a.data(), kElems);
    const std::uint16_t* fb = index.find(b.data(), kElems);
    check(fa != nullptr && fb != nullptr && fa != fb, "GLM: both sites resolve to their slots");
    check(reinterpret_cast<std::uintptr_t>(fb) - reinterpret_cast<std::uintptr_t>(arena.data()) == 786432U,
          "GLM: second slot offset");
    check(index.find(a.data(), kElems - 8U) == nullptr, "GLM: a different element count falls back");
    bool all = true;
    for (std::uint64_t i = 0; i < kElems && all; ++i) all = fa[i] == strix::numeric::f16_bits::f32_to_f16_bits(a[i]);
    check(all, "GLM: every narrowed coefficient equals the reference bits");
    // The projection's read pattern: both column tiles (the second one has 8 live outputs), first and last K unit.
    bool staged = true;
    for (unsigned t = 0; t < 2U; ++t)
        for (unsigned col = 0; col < 16U; ++col)
            for (unsigned unit : {0U, 4U, kInputs / 16U - 4U}) staged = staged && stage_equal<kInputs, kOutputs>(a, fa, t, col, unit);
    check(staged, "GLM: resident staging equals per-CTA narrowing (tile 2 tail, last K stage)");
}

void tails_and_guards() {
    // 24 elements: 48 bytes in a 256-byte slot; the 208 tail bytes stay untouched.
    std::vector<float> a(24), b(40);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = static_cast<float>(i) + 0.5F;
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = -static_cast<float>(i);
    const std::array<cb::Source, 2> sources{{{a.data(), a.size()}, {b.data(), b.size()}}};
    const cb::Plan p = cb::plan(sources);
    check(p.ok() && p.slots[0].offset == 0 && p.slots[1].offset == 256 && p.bytes == 512, "tails: slots aligned to 256 bytes");
    std::vector<unsigned char> arena(p.bytes, 0xa5);
    cb::Index index;
    index.prepare(p, arena.data(), [](const void* f32, void* f16, std::uint64_t n) {
        cb::narrow(std::span<const float>(static_cast<const float*>(f32), n), static_cast<std::uint16_t*>(f16));
    });
    bool guard = true;
    for (std::size_t i = 48; i < 256; ++i) guard = guard && arena[i] == 0xa5;
    for (std::size_t i = 256 + 80; i < 512; ++i) guard = guard && arena[i] == 0xa5;
    check(guard, "tails: alignment padding is never written");
    const std::uint16_t* fb = index.find(b.data(), b.size());
    check(fb != nullptr && fb[39] == strix::numeric::f16_bits::f32_to_f16_bits(-39.0F), "tails: last element of a slot");

    const std::array<cb::Source, 1> odd{{{a.data(), 20}}};
    const cb::Plan po = cb::plan(odd);
    check(!po.ok() && po.slots.empty() && po.bytes == 0, "tails: a count that is not a multiple of 8 is refused");
    check(cb::admit(true, true, po, std::uint64_t{1} << 40) == cb::Outcome::shape, "tails: shape refusal declines");
    const std::array<cb::Source, 2> twice{{{a.data(), 24}, {a.data(), 16}}};
    check(!cb::plan(twice).ok(), "tails: one source with two counts is refused");
    const std::array<cb::Source, 1> empty{{{nullptr, 8}}};
    check(!cb::plan(empty).ok(), "tails: a null source is refused");
}

void declines() {
    std::vector<float> a(16, 1.0F);
    const std::array<cb::Source, 1> s{{{a.data(), a.size()}}};
    const cb::Plan p = cb::plan(s);
    check(cb::admit(false, true, p, std::uint64_t{1} << 40) == cb::Outcome::off, "decline: off unless requested");
    check(cb::admit(true, false, p, std::uint64_t{1} << 40) == cb::Outcome::projection_off, "decline: needs the FP16 projection");
    check(cb::admit(true, true, p, p.bytes * 16U) == cb::Outcome::on, "admit: bytes at free / 16");
    check(cb::admit(true, true, p, p.bytes * 16U - 1U) == cb::Outcome::budget, "decline: bytes above free / 16");
    check(cb::admit(true, true, p, 0) == cb::Outcome::budget, "decline: unknown free memory");
    check(cb::admit(true, true, cb::plan({}), std::uint64_t{1} << 40) == cb::Outcome::no_sites, "decline: no sites");
    cb::Index index;
    check(index.prepare(p, nullptr, [](const void*, void*, std::uint64_t) {}) == 0 && !index.prepared(),
          "decline: no arena prepares nothing");
    check(index.find(a.data(), a.size()) == nullptr, "fallback: an unprepared bank resolves nothing");
    std::vector<unsigned char> arena(p.bytes);
    check(index.prepare(p, arena.data(), [](const void*, void*, std::uint64_t) {}) == 1, "prepare after a decline");
    float other = 0.0F;
    check(index.find(&other, 16) == nullptr, "fallback: an unplanned source resolves nothing");
    check(cb::outcome_text(cb::Outcome::budget).find("declined") == 0 && cb::outcome_text(cb::Outcome::on) == "on",
          "receipt text");
}

}  // namespace

int main() {
    narrowed_bytes();
    glm_geometry();
    tails_and_guards();
    declines();
    std::printf("hc coeff bank: %d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
