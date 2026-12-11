#pragma once
// F9 `recur`, kind gated_delta: plan of the multi-layer, multi-span persistent commit (host and device, no runtime
// include; the kernel is gated_delta_commit_span.hpp).
//
// A span is one (recurrent layer, session) pair with pending rows to commit: its state matrix, its conv history, its
// saved rows and its control word. The per-layer commit (window::commit_kernel) launches once per span; this form
// puts up to kMaxSpans spans of several layers and every active session in one launch.
//
// Units. A span has `tiles` recurrence units (one wave per (value head, 8-column tile), exactly the block of
// commit_kernel) followed by `conv_groups` conv-history units (32 channels each, exactly its trailing blocks). The
// launch's units are numbered span-minor: unit i is unit (i / spans) of span (i % spans), so consecutive waves touch
// different spans' memory.
//
// Persistent schedule. The grid is a number of work groups of kWaves waves; wave w of W runs units w, w + W,
// w + 2 W, ... Every unit is run by exactly one wave (tests/recur_gdn_commit_span_tests.cpp), and a unit reads and
// writes only its own state tile or conv group, so the result does not depend on W or on the order of the waves.
// The group count is not compiled in: an explicit request (STRIX_GDN_COMMIT_SPANS_GROUPS) wins, else one work group
// per compute unit the runtime reports for the device the launch runs on, else (count unknown) one group per kWaves
// units, i.e. the plain grid. It is never more than the units need.
//
// Launch plan. Items are ordered layer-major (item = layer * sessions + session). A launch takes whole layers while
// they fit the table: every session of as many layers as fit kMaxSpans, or of the requested number of layers
// (STRIX_GDN_COMMIT_SPANS_LAYERS) when that is fewer; more than kMaxSpans sessions fall back to consecutive runs of
// kMaxSpans items.
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_GDN_COMMIT_HD __host__ __device__
#else
#define STRIX_GDN_COMMIT_HD
#endif

namespace strix::ops::recur::commit_span {

inline constexpr std::uint32_t kMaxSpans = 48U;       // table rows of one launch: the by-value kernel argument is 48 x 32 B
inline constexpr std::uint32_t kWaves = 4U;           // waves per work group
inline constexpr std::uint32_t kMaxGroups = 1024U;    // bound of an explicit request
inline constexpr std::uint32_t kColumns = 8U;         // value columns per recurrence unit (window::kWindowColumns)
inline constexpr std::uint32_t kConvGroup = 32U;      // conv channels per conv unit

// One span's addresses (device pointers as integers: the table is a by-value kernel argument).
struct Span {
    std::uintptr_t state = 0;       // recurrent matrix, config storage order, element type of the launch
    std::uintptr_t conv_state = 0;  // [conv channels][taps] conv history
    std::uintptr_t saved = 0;       // saved rows base of this (layer, session)
    std::uintptr_t control = 0;     // control word (pending_rows, pending_slot)
};
struct Table { Span span[kMaxSpans]; };

struct Geometry {
    std::uint32_t tiles = 0;        // value_heads * head_dim / kColumns
    std::uint32_t conv_groups = 0;  // conv_width / kConvGroup
    STRIX_GDN_COMMIT_HD constexpr std::uint32_t units() const { return tiles + conv_groups; }
};
STRIX_GDN_COMMIT_HD constexpr Geometry geometry(std::uint32_t value_heads, std::uint32_t head_dim, std::uint32_t conv_width) {
    return {value_heads * (head_dim / kColumns), conv_width / kConvGroup};
}
// Geometry the kernel admits: whole tiles and whole conv groups, and a 32-bit unit count for a full table.
STRIX_GDN_COMMIT_HD constexpr bool admits(std::uint32_t value_heads, std::uint32_t head_dim, std::uint32_t conv_width) {
    if (value_heads == 0U || head_dim == 0U || head_dim % kColumns != 0U || conv_width % kConvGroup != 0U) return false;
    const std::uint64_t units = static_cast<std::uint64_t>(value_heads) * (head_dim / kColumns) + conv_width / kConvGroup;
    return units * kMaxSpans <= 0x7fffffffULL;
}

struct Unit { std::uint32_t span, local; };
STRIX_GDN_COMMIT_HD constexpr Unit unit(std::uint32_t index, std::uint32_t spans) { return {index % spans, index / spans}; }
STRIX_GDN_COMMIT_HD constexpr std::uint32_t total_units(const Geometry& g, std::uint32_t spans) { return g.units() * spans; }
// Units wave `wave` of `waves` runs: wave, wave + waves, ... below total.
STRIX_GDN_COMMIT_HD constexpr std::uint32_t wave_units(std::uint32_t wave, std::uint32_t waves, std::uint32_t total) {
    return wave >= total ? 0U : (total - wave + waves - 1U) / waves;
}

// Work groups of one launch over `total` units. requested: an explicit count (0 = none). compute_units: what the
// runtime reports for the launch's device (0 = unknown). Never more than the units need, at least one.
constexpr std::uint32_t groups(std::uint32_t total, std::uint32_t compute_units, std::uint32_t requested = 0U) {
    const std::uint32_t needed = (total + kWaves - 1U) / kWaves;
    if (needed == 0U) return 1U;
    const std::uint32_t wanted = requested != 0U ? (requested > kMaxGroups ? kMaxGroups : requested)
                               : compute_units != 0U ? compute_units : needed;
    return wanted < needed ? wanted : needed;
}

// Items of one launch for `sessions` sessions (layer-major item order): whole layers while they fit the table.
// requested_layers: an explicit number of layers per launch (0 = as many as fit).
constexpr std::uint32_t launch_items(std::uint32_t sessions, std::uint32_t requested_layers = 0U) {
    if (sessions == 0U) return 0U;
    if (sessions > kMaxSpans) return kMaxSpans;
    const std::uint32_t fit = kMaxSpans / sessions;
    return (requested_layers != 0U && requested_layers < fit ? requested_layers : fit) * sessions;
}
constexpr std::uint32_t launches(std::uint64_t items, std::uint32_t per_launch) {
    return per_launch == 0U ? 0U : static_cast<std::uint32_t>((items + per_launch - 1U) / per_launch);
}

}  // namespace strix::ops::recur::commit_span

#undef STRIX_GDN_COMMIT_HD
