#pragma once
// Resident FP16 image of hyper-connection projection coefficients (backend-neutral plan, admission and index).
//
// The prompt WMMA projection (src/core/hc_prompt_wmma.hpp) reads FP32 coefficients and narrows them to FP16 inside
// every CTA on every K step. The bank narrows each coefficient matrix once at load with the same conversion
// (round to nearest even, subnormals kept, overflow to infinity) into a separate device image with the same
// [outputs][inputs] layout, so the banked projection reads half the coefficient bytes and does no conversion work.
// Both sources give the same FP16 operands, so the banked arm has the same numerical identity as the narrowing arm.
// The FP32 tensors stay resident and unchanged: the exact and incumbent paths keep reading them.
//
// Sharing: sources are keyed by (FP32 address, element count). Equal keys share one slot. One address with two
// element counts is a shape error. A declined bank (request off, projection off, shape, budget, allocation)
// leaves every lookup empty and the caller keeps the FP32 narrowing source.
#include "strix/numeric/f16_bits.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strix::hc::coeff_bank {

inline constexpr std::string_view kResidencyIdentity = "hc-coeff-bank-f16-v1";
inline constexpr std::uint64_t kSlotAlign = 256;    // byte alignment of every slot in the arena
inline constexpr std::uint64_t kVectorElems = 8;    // the projection reads 8 FP16 coefficients (16 bytes) per load
inline constexpr std::uint64_t kBudgetFraction = 16;  // admit at most free device bytes / 16

struct Source {
    const void* f32 = nullptr;
    std::uint64_t elements = 0;
};

struct Slot {
    const void* f32 = nullptr;
    std::uint64_t elements = 0;
    std::uint64_t offset = 0;  // bytes from the arena base
};

struct Plan {
    std::vector<Slot> slots;              // unique sources in first-seen order
    std::vector<std::size_t> slot_of;     // per requested source
    std::uint64_t bytes = 0;              // arena bytes (aligned slots)
    std::uint64_t source_bytes = 0;       // FP32 bytes of the unique sources
    std::string error;                    // non-empty: shape refusal
    bool ok() const { return error.empty(); }
};

inline std::uint64_t align_up(std::uint64_t v) { return (v + kSlotAlign - 1U) / kSlotAlign * kSlotAlign; }

inline Plan plan(std::span<const Source> sources) {
    Plan p;
    p.slot_of.reserve(sources.size());
    for (const Source& s : sources) {
        if (s.f32 == nullptr || s.elements == 0) {
            p.error = "empty coefficient source";
            break;
        }
        if (s.elements % kVectorElems != 0) {
            p.error = "coefficient count " + std::to_string(s.elements) + " is not a multiple of " + std::to_string(kVectorElems);
            break;
        }
        const auto it = std::find_if(p.slots.begin(), p.slots.end(), [&](const Slot& slot) { return slot.f32 == s.f32; });
        if (it != p.slots.end()) {
            if (it->elements != s.elements) {
                p.error = "one coefficient source requested with two element counts";
                break;
            }
            p.slot_of.push_back(static_cast<std::size_t>(it - p.slots.begin()));
            continue;
        }
        p.slot_of.push_back(p.slots.size());
        p.slots.push_back({s.f32, s.elements, p.bytes});
        p.bytes += align_up(s.elements * 2U);
        p.source_bytes += s.elements * 4U;
    }
    if (!p.ok()) {
        p.slots.clear();
        p.slot_of.clear();
        p.bytes = p.source_bytes = 0;
    }
    return p;
}

enum class Outcome { off, projection_off, no_sites, shape, budget, allocation, on };

inline std::string_view outcome_text(Outcome o) {
    switch (o) {
        case Outcome::off: return "off";
        case Outcome::projection_off: return "declined: the FP16 projection is not selected";
        case Outcome::no_sites: return "declined: no coefficient sites";
        case Outcome::shape: return "declined: coefficient shape";
        case Outcome::budget: return "declined: over budget (free device bytes / 16)";
        case Outcome::allocation: return "declined: device allocation failed";
        case Outcome::on: return "on";
    }
    return "unknown";
}

// Admission before allocation. The bank is a later owner (after the planned load), so it admits its own bytes
// against the device memory free at that point; whatever it takes is then visible to the owners admitted after it.
// Row and capacity admission that already ran before it priced its margin without the bank: the free / 16 cap bounds
// what the bank can take from that margin. Each rank admits on its own memory (the bits do not depend on it).
inline Outcome admit(bool requested, bool projection_on, const Plan& p, std::uint64_t free_bytes) {
    if (!requested) return Outcome::off;
    if (!projection_on) return Outcome::projection_off;
    if (!p.ok()) return Outcome::shape;
    if (p.slots.empty()) return Outcome::no_sites;
    if (p.bytes > free_bytes / kBudgetFraction) return Outcome::budget;
    return Outcome::on;
}

// Host reference of the narrowing (also the device contract: a hardware float -> half conversion).
inline void narrow(std::span<const float> src, std::uint16_t* dst) {
    for (std::size_t i = 0; i < src.size(); ++i) dst[i] = numeric::f16_bits::f32_to_f16_bits(src[i]);
}

// Lookup of prepared slots. prepare() runs the narrowing once per unique slot; a second call is a no-op (cached).
class Index {
public:
    Index() = default;

    // narrow_fn(const void* f32, void* f16, std::uint64_t elements) narrows one slot (device kernel or host loop).
    template <class NarrowFn>
    std::size_t prepare(const Plan& p, void* base, NarrowFn&& narrow_fn) {
        if (prepared_ || !p.ok() || base == nullptr) return 0;
        slots_ = p.slots;
        base_ = static_cast<unsigned char*>(base);
        for (const Slot& s : slots_) narrow_fn(s.f32, base_ + s.offset, s.elements);
        prepared_ = true;
        bytes_ = p.bytes;
        return slots_.size();
    }

    // FP16 image of one FP32 source, or nullptr (the caller keeps the FP32 narrowing source).
    const std::uint16_t* find(const void* f32, std::uint64_t elements) const {
        if (!prepared_) return nullptr;
        for (const Slot& s : slots_)
            if (s.f32 == f32) return s.elements == elements ? reinterpret_cast<const std::uint16_t*>(base_ + s.offset) : nullptr;
        return nullptr;
    }

    bool prepared() const { return prepared_; }
    std::size_t slots() const { return slots_.size(); }
    std::uint64_t bytes() const { return bytes_; }

private:
    std::vector<Slot> slots_;
    unsigned char* base_ = nullptr;
    std::uint64_t bytes_ = 0;
    bool prepared_ = false;
};

}  // namespace strix::hc::coeff_bank
