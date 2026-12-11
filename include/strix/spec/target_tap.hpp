#pragma once

// Target tap contract of a block drafter: where the target's hidden rows are taken and how they reach the committed
// tap plane the drafter projects its context from. Home: shared (strix::spec), host + device, backend-neutral: no
// engine, model or container types. A family adapter declares the contract; the drafter checks it against its own
// config (the tap layers and the row width) before it reads a tap.
//
// TargetTapPoint::post_mix_stream0: the tap of layer L is stream 0 of the layer's post-mix hidden rows (after the
// layer's residual / hyper-connection mix, before the next layer), one BF16 row of `hidden` elements per position:
// 2 * hidden bytes per token and tap (4 KiB at hidden 2,048), whatever the number of residual streams the target
// carries. The copy is bit-preserving for BF16 sources and round-to-nearest-even for FP32 sources (the cache-row
// encoding, strix/attn/cache_rows.hpp).
//
// EXACT: a tap is read-only on the target. Taking it changes no target row.

#include "strix/attn/cache_rows.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_TARGET_TAP_HD __host__ __device__
#else
#define STRIX_TARGET_TAP_HD
#endif

namespace strix::spec {

enum class TargetTapPoint : std::uint8_t {
    adapter_plane,     // the adapter's own committed plane; the adapter defines the tap point (incumbent bindings)
    post_mix_stream0,  // stream 0 of the layer's post-mix hidden rows
};

struct TargetTapContract {
    TargetTapPoint point = TargetTapPoint::adapter_plane;
    std::uint32_t hidden = 0U;           // BF16 elements of one tap row
    std::uint32_t streams = 1U;          // residual streams of the target at the tap point
    std::vector<std::uint32_t> layers;   // target layers, in the plane's concatenation order

    [[nodiscard]] static TargetTapContract post_mix_stream0(std::uint32_t hidden, std::uint32_t streams,
                                                            std::span<const std::uint32_t> layers) {
        return {TargetTapPoint::post_mix_stream0, hidden, streams, {layers.begin(), layers.end()}};
    }

    [[nodiscard]] std::uint32_t tap_count() const noexcept { return static_cast<std::uint32_t>(layers.size()); }
    // BF16 elements of one position's row of the plane.
    [[nodiscard]] std::uint32_t tap_width() const noexcept { return hidden * tap_count(); }
    [[nodiscard]] std::uint64_t bytes_per_token() const noexcept {
        return std::uint64_t{tap_width()} * sizeof(std::uint16_t);
    }
    // Column block of `layer` in the plane (nullopt: the layer is not tapped).
    [[nodiscard]] std::optional<std::uint32_t> tap_index(std::uint32_t layer) const noexcept {
        for (std::uint32_t i = 0U; i < tap_count(); ++i)
            if (layers[i] == layer) return i;
        return std::nullopt;
    }

    // Throws unless every tap names a distinct layer of a target with `target_layers` layers.
    void validate(std::uint32_t target_layers) const {
        if (hidden == 0U || streams == 0U || layers.empty())
            throw std::invalid_argument("target tap contract: empty row, stream or layer list");
        if (layers.size() > 0xffffffffU / hidden)
            throw std::invalid_argument("target tap contract: the tap plane row is too wide");
        for (std::size_t i = 0U; i < layers.size(); ++i) {
            if (layers[i] >= target_layers)
                throw std::invalid_argument("target tap contract: a tap names a layer the target does not have");
            for (std::size_t j = 0U; j < i; ++j)
                if (layers[j] == layers[i])
                    throw std::invalid_argument("target tap contract: a layer is tapped twice");
        }
    }

    // The drafter's side: the same point, row width and layers in the same order. The stream count is the target's
    // own fact and is not compared.
    [[nodiscard]] bool serves(const TargetTapContract& drafter) const noexcept {
        return point == drafter.point && hidden == drafter.hidden && layers == drafter.layers;
    }
};

namespace target_tap {

[[nodiscard]] STRIX_TARGET_TAP_HD inline std::uint16_t bits(std::uint16_t bf16) { return bf16; }
[[nodiscard]] STRIX_TARGET_TAP_HD inline std::uint16_t bits(float value) { return attn::cache_rows::encode(value); }

// The cache-row writers' flag rule (attn::cache_rows::encodes_finite): the source value and its BF16 encoding are
// finite. A large finite FP32 value that rounds to a BF16 infinity, an infinity and a NaN all fail it.
[[nodiscard]] STRIX_TARGET_TAP_HD inline bool stores_finite(std::uint16_t bf16) {
    return attn::cache_rows::finite(bf16);
}
[[nodiscard]] STRIX_TARGET_TAP_HD inline bool stores_finite(float value) {
    return attn::cache_rows::encodes_finite(value);
}

STRIX_TARGET_TAP_HD inline void raise(unsigned* failure) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    atomicOr(failure, 1U);
#else
    *failure |= 1U;
#endif
}

// Rows one launch may copy: with a ring, more rows than slots would make two elements store different data to one
// slot (a race on the device, an order-dependent result on the host), so such a launch is refused, never clipped.
[[nodiscard]] constexpr bool launch_rows_fit(std::size_t rows, unsigned ring) noexcept {
    return rows != 0U && (ring == 0U || rows <= ring);
}

template <class Source>
struct PostMixStream0Launch;

// Element i copies one BF16 of stream 0 of one post-mix row into its tap's column block of the plane. Source is
// std::uint16_t (BF16 rows, bit copy) or float (FP32 rows, RNE). A value that fails stores_finite raises the failure
// word; the stored bits are the encoding either way (the cache-row writers' behaviour).
// Built only by copy_post_mix_stream0 below, which ties the geometry to a validated TargetTapContract and refuses a
// launch that would wrap its ring.
template <class Source>
struct CopyPostMixStream0 {
    STRIX_TARGET_TAP_HD void operator()(std::size_t i) const {
        const auto row = i / hidden, column = i % hidden;
        const attn::cache_rows::Rows layout{tap_count * hidden, ring};
        const Source value = mixed[row * streams * hidden + column];
        if (!stores_finite(value)) raise(failure);
        plane[attn::cache_rows::row_offset(layout, first_position + row) + std::size_t{tap_index} * hidden + column] =
            bits(value);
    }

private:
    CopyPostMixStream0(const Source* mixed_rows, std::uint16_t* tap_plane, unsigned row_width, unsigned stream_count,
                       unsigned index, unsigned count, std::uint64_t first, unsigned ring_slots, unsigned* flag)
        : mixed(mixed_rows), plane(tap_plane), hidden(row_width), streams(stream_count), tap_index(index),
          tap_count(count), first_position(first), ring(ring_slots), failure(flag) {}

    const Source* mixed;            // [row][streams][hidden]: the tapped layer's post-mix rows
    std::uint16_t* plane;           // BF16 [slot][tap_count * hidden]
    unsigned hidden, streams;
    unsigned tap_index, tap_count;
    std::uint64_t first_position;   // position of row 0
    unsigned ring;                  // 0: slot = position; otherwise slot = position % ring
    unsigned* failure;              // one word, or-ed with 1 on a value that does not store finite

    template <class S>
    friend PostMixStream0Launch<S> copy_post_mix_stream0(const TargetTapContract&, std::uint32_t, std::uint32_t,
                                                         const S*, std::size_t, std::uint16_t*, std::uint64_t,
                                                         unsigned, unsigned*);
};

// One launch: run `copy` over `elements` elements (rows * hidden).
template <class Source>
struct PostMixStream0Launch {
    CopyPostMixStream0<Source> copy;
    std::size_t elements;
};

// The copy of `rows` post-mix rows of `layer` (positions first_position .. first_position + rows - 1) into the plane
// of a post_mix_stream0 contract. Throws unless the contract is valid for a target of `target_layers` layers, taps
// `layer`, and the launch fits the ring (ring 0: a flat plane of at least first_position + rows slots).
template <class Source>
[[nodiscard]] PostMixStream0Launch<Source> copy_post_mix_stream0(const TargetTapContract& contract,
                                                                 std::uint32_t target_layers, std::uint32_t layer,
                                                                 const Source* mixed, std::size_t rows,
                                                                 std::uint16_t* plane, std::uint64_t first_position,
                                                                 unsigned ring, unsigned* failure) {
    contract.validate(target_layers);
    if (contract.point != TargetTapPoint::post_mix_stream0)
        throw std::invalid_argument("target tap copy: the contract's tap point is not post_mix_stream0");
    const auto index = contract.tap_index(layer);
    if (!index) throw std::invalid_argument("target tap copy: the layer is not tapped by the contract");
    if (mixed == nullptr || plane == nullptr || failure == nullptr)
        throw std::invalid_argument("target tap copy: null rows, plane or failure word");
    if (!launch_rows_fit(rows, ring))
        throw std::invalid_argument("target tap copy: a launch of no rows, or of more rows than the ring holds");
    return {CopyPostMixStream0<Source>(mixed, plane, contract.hidden, contract.streams, *index, contract.tap_count(),
                                       first_position, ring, failure),
            rows * contract.hidden};
}

}  // namespace target_tap

}  // namespace strix::spec

#undef STRIX_TARGET_TAP_HD
