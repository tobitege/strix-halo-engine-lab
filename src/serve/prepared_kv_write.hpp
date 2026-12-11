#pragma once

#include "attn_core/paged_kv_policy.hpp"
#include "strix/attn/cache_rows.hpp"
#include "strix/attn/kv_grouped_rows.hpp"
#include "strix/env_flags.hpp"
#include "strix/kv_storage.hpp"
#include "strix/profile/decline.hpp"
#include "strix/serve/resident_append_kind.hpp"
#include "strix/serve/resident_lanes.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iostream>

namespace strix::attn_core {

struct PreparedKvDestination {
    std::uint16_t* keys{};
    std::uint16_t* values{};
    unsigned slots{};
    bool wrapped{};
    unsigned* failure{};

    [[nodiscard]] bool admits(unsigned position) const noexcept {
        return keys && values && keys != values && slots != 0U && (wrapped || position < slots);
    }
};

struct PreparedPagedKvDestination {
    attn::kv_grouped_rows::Pages pages{};
    kv::Form form = kv::Form::bf16;

    [[nodiscard]] explicit operator bool() const noexcept { return bool(pages); }
};

// A window whose complete range can be stored before its attention reads.
struct PreparedGqaCache {
    PreparedKvDestination destination{};
    attn::kv_grouped_rows::Pages pages{};
    kv::Form form = kv::Form::bf16;
    kv::Writer writer = kv::Writer::standard;  // writer variant of `form` (VisitKvRows::writer)

    explicit operator bool() const noexcept { return destination.keys || bool(pages); }
};

struct PreparedGqaCacheLanes {
    state::LanePlane keys{};
    state::LanePlane values{};
    attn::kv_grouped_rows::Pages pages{};
    state::LanePlane table{state::kNoLanePlane, 0U};
    unsigned slots{};
    bool wrapped{};
    unsigned* failure{};
    kv::Form form = kv::Form::bf16;
    kv::Writer writer = kv::Writer::standard;
};

// The fused GQA prologue (clip, relative, K/V convolution, RMS and the KV append as one launch instead of 11-13 per
// visit) keeps the separate leaves' bits. Default ON where it was measured (CUDA: ids equal EXACT and FAST at every
// width, both orders; HIP: the multi-row and lane prologue of a folding backend, ids and speculation counters equal at
// C1 and C8 on gfx1151, the cache append staying with the attention stage). STRIX_SERVE_PREPARED_GQA_PROLOGUE=0
// disables, =1 enables (exact match); any other value keeps the backend default.
#if defined(__HIPCC__)
inline constexpr bool kPreparedGqaPrologueDefault = true;
inline constexpr const char* kPreparedGqaPrologueBackend = "hip";
#else
inline constexpr bool kPreparedGqaPrologueDefault = true;
inline constexpr const char* kPreparedGqaPrologueBackend = "cuda";
#endif

struct PreparedGqaPrologueSwitch {
    bool on = false;
    bool from_env = false;
};

[[nodiscard]] inline PreparedGqaPrologueSwitch prepared_gqa_prologue_resolve(const char* raw, bool default_on) {
    const bool set = ::strix::detail::env_flag_matches(raw, "1", EnvFlagMatch::exact) ||
                     ::strix::detail::env_flag_matches(raw, "0", EnvFlagMatch::exact);
    return {envcfg::parse_flag(raw, default_on, EnvFlagMatch::exact), set};
}

inline bool prepared_gqa_prologue_enabled() {
    static const bool enabled = [] {
        constexpr const char* name = "STRIX_SERVE_PREPARED_GQA_PROLOGUE";
        const char* raw = envcfg::lookup_unrecorded(name);
        const auto resolved = prepared_gqa_prologue_resolve(raw, kPreparedGqaPrologueDefault);
        envcfg::record(name, raw, resolved.on ? "1" : "0");
        std::fprintf(stderr, "strix-gqa-prologue/v1 state=%s source=%s backend=%s class=exact\n",
                     resolved.on ? "on" : "off", resolved.from_env ? "env" : "default", kPreparedGqaPrologueBackend);
        return resolved.on;
    }();
    return enabled;
}

// Opt-in levers next to the prologue switch (class exact: same bits, other launches or edges). Both stay OFF by
// default until their device receipt; =1 enables (exact match), any other value keeps OFF.
//  STRIX_SERVE_PREPARED_GQA_WINDOW_APPEND: a replayed verify window (window lanes) runs the prologue in lane mode and
//    its epilogue appends K/V through the slot-directory planes, as a replayed cohort does; OFF keeps the window
//    prologue without a store and the attention's own append.
//  STRIX_SERVE_PREPARED_GQA_PROLOGUE_PDL: the compiled-program prologue leaf declares the grid dependency wait its
//    body already has (pdl_wait at entry) so the recipe takes a programmatic edge; OFF keeps the completion edge.
enum class PreparedGqaPrologueLever : std::uint8_t { window_append, program_pdl };

[[nodiscard]] constexpr const char* prepared_gqa_prologue_lever_name(PreparedGqaPrologueLever lever) noexcept {
    return lever == PreparedGqaPrologueLever::window_append ? "STRIX_SERVE_PREPARED_GQA_WINDOW_APPEND"
                                                            : "STRIX_SERVE_PREPARED_GQA_PROLOGUE_PDL";
}

[[nodiscard]] inline bool prepared_gqa_prologue_lever_resolve(const char* raw) {
    return envcfg::parse_flag(raw, false, EnvFlagMatch::exact);
}

inline bool prepared_gqa_prologue_lever(PreparedGqaPrologueLever lever) {
    const auto resolve = [](PreparedGqaPrologueLever which) {
        const char* name = prepared_gqa_prologue_lever_name(which);
        const char* raw = envcfg::lookup_unrecorded(name);
        const bool on = prepared_gqa_prologue_lever_resolve(raw);
        envcfg::record(name, raw, on ? "1" : "0");
        std::fprintf(stderr, "strix-gqa-prologue-lever/v1 lever=%s state=%s class=exact\n", name, on ? "on" : "off");
        return on;
    };
    static const bool window_append = resolve(PreparedGqaPrologueLever::window_append);
    static const bool program_pdl = resolve(PreparedGqaPrologueLever::program_pdl);
    return lever == PreparedGqaPrologueLever::window_append ? window_append : program_pdl;
}

// Who stores a replayed verify window's K/V rows. One owner per row: the prologue (window lanes bound, the
// attention then sees PreparedKvWrite::written) or the attention's append (every other answer).
enum class PreparedGqaWindowAppend : std::uint8_t {
    prologue,      // admitted: prologue lane mode with cache lanes
    lever_off,     // STRIX_SERVE_PREPARED_GQA_WINDOW_APPEND not 1
    prologue_off,  // the fused prologue is off (STRIX_SERVE_PREPARED_GQA_PROLOGUE=0 or a backend default)
    not_window,    // no window replay, or the replay is the cohort (already bound by the cohort route)
    backend,       // a backend without the lane-mode prologue store (HIP keeps the attention append)
    one_row,       // the one-row projection group does not bind window lanes
    cache_unbound, // the cache lanes declined (host keys, no slots, packed form not fusable, aliasing planes)
    tape_unbound,  // a taped window whose tape planes are not in the slot directory
    count
};

struct PreparedGqaWindowAppendFacts {
    bool lever = false;
    bool prologue = false;
    bool window_replay = false;     // ResidentForwardPrograms::active_window_lanes() is set
    bool cohort_replay = false;     // the replay is the active cohort lanes
    bool lane_store_backend = false;
    bool multiple_rows = false;
    bool cache_lanes_bound = false; // bind_prepared_gqa_cache_lanes answered slots != 0
    bool taped = false;             // some visit binds a convolution tape
    bool tape_planes_bound = false; // both tape planes resolve through the slot directory
};

[[nodiscard]] constexpr PreparedGqaWindowAppend prepared_gqa_window_append(
    const PreparedGqaWindowAppendFacts& facts) noexcept {
    if (!facts.lever) return PreparedGqaWindowAppend::lever_off;
    if (!facts.prologue) return PreparedGqaWindowAppend::prologue_off;
    if (!facts.window_replay || facts.cohort_replay) return PreparedGqaWindowAppend::not_window;
    if (!facts.lane_store_backend) return PreparedGqaWindowAppend::backend;
    if (!facts.multiple_rows) return PreparedGqaWindowAppend::one_row;
    if (!facts.cache_lanes_bound) return PreparedGqaWindowAppend::cache_unbound;
    if (facts.taped && !facts.tape_planes_bound) return PreparedGqaWindowAppend::tape_unbound;
    return PreparedGqaWindowAppend::prologue;
}

[[nodiscard]] constexpr const char* prepared_gqa_window_append_name(PreparedGqaWindowAppend value) noexcept {
    switch (value) {
        case PreparedGqaWindowAppend::prologue: return "prologue";
        case PreparedGqaWindowAppend::lever_off: return "lever_off";
        case PreparedGqaWindowAppend::prologue_off: return "prologue_off";
        case PreparedGqaWindowAppend::not_window: return "not_window";
        case PreparedGqaWindowAppend::backend: return "backend";
        case PreparedGqaWindowAppend::one_row: return "one_row";
        case PreparedGqaWindowAppend::cache_unbound: return "cache_unbound";
        case PreparedGqaWindowAppend::tape_unbound: return "tape_unbound";
        case PreparedGqaWindowAppend::count: break;
    }
    return "unknown";
}

inline void report_prepared_gqa_window_append_decline(PreparedGqaWindowAppend decision) {
    using Decision = PreparedGqaWindowAppend;
    if (decision == Decision::prologue || decision == Decision::lever_off || decision == Decision::count) return;
    static std::array<std::atomic<bool>, static_cast<std::size_t>(Decision::count)> reported{};
    if (!reported[static_cast<std::size_t>(decision)].exchange(true, std::memory_order_relaxed)) {
        profile::record_decline({prepared_gqa_prologue_lever_name(PreparedGqaPrologueLever::window_append),
            "1", "0", profile::DeclineOrigin::backend, "prepared GQA verify window",
            prepared_gqa_window_append_name(decision)}, std::cerr);
    }
}

inline bool prepared_gqa_paged_store_admits(attn::kv_grouped_rows::Pages pages, kv::Form form,
                                             const unsigned* failure) {
    return failure && pages.block_rows == attn::kv_grouped_rows::page_rows_for(form) &&
        (form == kv::Form::bf16 || (paged_kv::can_fuse_store(form) && paged_kv::fused_store_enabled()));
}

// The store is ahead of the flash. Retain the earliest query's oldest
// visible row even when later queries in the same pass wrap the ring.
[[nodiscard]] constexpr bool prepared_gqa_cache_window_admits(unsigned slots, bool wrapped, unsigned rows,
    unsigned position, unsigned window, bool device_position) {
    if (rows == 0U || rows > slots || (device_position && rows != 1U)) return false;
    if (!wrapped) return position <= slots - rows;
    return window != 0U &&
        (device_position ? window - 1U : std::min(position, window - 1U)) <= slots - rows;
}

template <class VisitCache>
[[nodiscard]] constexpr kv::Writer writer_of(const VisitCache& cache) noexcept {
    if constexpr (requires { cache.writer; }) return kv::effective_writer(cache.form, cache.writer);
    else return kv::Writer::standard;
}

template <class VisitCache>
[[nodiscard]] PreparedGqaCache bind_prepared_gqa_cache(const VisitCache& cache, unsigned rows,
    unsigned position, unsigned window, unsigned* failure, bool device_position) {
    if (!prepared_gqa_prologue_enabled() || cache.host_keys ||
        !prepared_gqa_cache_window_admits(cache.slots, cache.wrapped, rows, position, window, device_position))
        return {};
    const PreparedKvDestination destination{cache.keys, cache.values, cache.slots, cache.wrapped, failure};
    if (cache.pages) {
        if (!prepared_gqa_paged_store_admits(cache.pages, cache.form, failure)) return {};
        return {destination, cache.pages, cache.form, writer_of(cache)};
    }
    return cache.form == kv::Form::bf16 && destination.admits(position) ? PreparedGqaCache{destination}
                                                                       : PreparedGqaCache{};
}

template <class VisitCache>
[[nodiscard]] PreparedGqaCacheLanes bind_prepared_gqa_cache_lanes(const VisitCache& cache,
    const serve::ResidentCohortLanes& replay, unsigned* failure) {
    if (!prepared_gqa_prologue_enabled() || cache.host_keys || cache.slots == 0U)
        return {};
    if (cache.pages) {
        if (!prepared_gqa_paged_store_admits(cache.pages, cache.form, failure)) return {};
        return {{}, {}, cache.pages, replay.plane(serve::kResidentLaneKeys, cache.pages.blocks),
            cache.slots, cache.wrapped, failure, cache.form, writer_of(cache)};
    }
    if (cache.form != kv::Form::bf16 || !cache.keys || !cache.values || cache.keys == cache.values) return {};
    return {replay.plane(serve::kResidentLaneKeys, cache.keys), replay.plane(serve::kResidentLaneValues, cache.values),
        {}, {state::kNoLanePlane, 0U}, cache.slots, cache.wrapped, nullptr};
}

// HIP lane append: the multi-row prologue of a folding backend stores the BF16 K/V rows of replayed step lanes
// (encode + finite flag of cache_rows::store_lanes_kernel, same plane, position, ring and writes() rule), and the
// step-lane attention then skips its store launch (one launch per visit less). Opt-in until the same-build device
// check shows equal ids at C1 and C8: STRIX_SERVE_PREPARED_GQA_HIP_LANE_APPEND=1 enables (exact match), anything else
// keeps the attention-stage store. Only with the prologue itself on.
inline constexpr bool kPreparedGqaHipLaneAppendDefault = false;

[[nodiscard]] inline bool prepared_gqa_hip_lane_append_resolve(const char* raw) {
    return envcfg::parse_flag(raw, kPreparedGqaHipLaneAppendDefault, EnvFlagMatch::exact);
}

inline bool prepared_gqa_hip_lane_append_enabled() {
    static const bool enabled = [] {
        constexpr const char* name = "STRIX_SERVE_PREPARED_GQA_HIP_LANE_APPEND";
        const char* raw = envcfg::lookup_unrecorded(name);
        const bool on = prepared_gqa_hip_lane_append_resolve(raw);
        envcfg::record(name, raw, on ? "1" : "0");
        std::fprintf(stderr, "strix-gqa-lane-append/v1 state=%s source=%s class=exact\n", on ? "on" : "off",
                     raw && *raw ? "env" : "default");
        return on;
    }();
    return enabled;
}

// The incumbent stores a launch chunk of lanes, then attends it; the prologue stores every lane of the visit before
// the first attention launch. Both give the same visible rows when no store of a later row of a window can overwrite
// a ring slot that an earlier query of the same window still reads: a linear cache, or a ring that holds the window
// plus every row of the pass (`rows` bounds the rows of one window: lane positions are on the device).
[[nodiscard]] constexpr bool prepared_gqa_lane_store_admits(unsigned slots, bool wrapped, unsigned window,
                                                            unsigned rows) {
    if (slots == 0U || rows == 0U) return false;
    if (!wrapped) return true;
    return window != 0U && rows <= slots && window - 1U <= slots - rows;
}

// The HIP binding: contiguous BF16 lane planes only (paged and packed visits keep their own visit store), distinct key
// and value planes, the visit's failure flag (the store_lanes flag rule), and the ring admission above.
template <class VisitCache>
[[nodiscard]] PreparedGqaCacheLanes bind_prepared_gqa_hip_cache_lanes(const VisitCache& cache,
    const serve::ResidentCohortLanes& replay, unsigned rows, unsigned window, unsigned* failure, bool enabled) {
    if (!enabled || cache.host_keys || cache.pages || cache.form != kv::Form::bf16 || !cache.keys || !cache.values ||
        cache.keys == cache.values || !failure || !prepared_gqa_lane_store_admits(cache.slots, cache.wrapped, window, rows))
        return {};
    return {replay.plane(serve::kResidentLaneKeys, cache.keys), replay.plane(serve::kResidentLaneValues, cache.values),
        {}, {state::kNoLanePlane, 0U}, cache.slots, cache.wrapped, failure};
}

// Owned by the caller of prepare and consumed by the corresponding append on
// the same stream. A declined producer leaves the regular KV store in place.
struct PreparedGqaGlueDeferral;  // prepared_gqa_glue.hpp

struct PreparedKvWrite {
    PreparedKvDestination destination{};
    bool written{};
    PreparedPagedKvDestination paged{};
    PreparedGqaCache prologue_cache{};
    PreparedGqaCacheLanes prologue_lanes{};
    bool prologue_prepared{};
    // Non-null: the caller's attention step runs the one-row glue (PreparedGqaGlueDeferral); the preparation binds it
    // there instead of enqueuing it, when it would run the grouped glue with this cache store.
    PreparedGqaGlueDeferral* glue_deferral{};
};

// head_width = the cache's per-KV-head width (the model's head dimension); it selects the paged packed store.
template <class VisitCache>
[[nodiscard]] PreparedKvWrite bind_prepared_kv_write(
    const VisitCache& cache, unsigned head_width, serve::ResidentAppendKind kind, unsigned rows, unsigned position,
    unsigned* failure, bool indirect = false) {
    static const bool enabled = envcfg::flag("STRIX_SERVE_SHORT_CONV_KV_WRITE", true, EnvFlagMatch::exact);
    if (!enabled || kind == serve::ResidentAppendKind::prefill || rows != 1U || indirect || cache.host_keys) return {};
#if defined(__HIPCC__)
    if (cache.pages && failure && cache.slots != 0U && (cache.wrapped || position < cache.slots) &&
        cache.pages.block_rows == attn::kv_grouped_rows::page_rows_for(cache.form) &&
        paged_kv::hip_glue_store_enabled(cache.form, head_width,
                                         attn::kv_grouped_rows::is_contiguous_ring(cache.pages, cache.keys))) {
        return {{nullptr, nullptr, cache.slots, cache.wrapped, failure}, false, {cache.pages, cache.form}};
    }
#else
    static_cast<void>(head_width);
#endif
    if (cache.pages || cache.form != kv::Form::bf16) return {};
    const PreparedKvDestination destination{cache.keys, cache.values, cache.slots, cache.wrapped, failure};
    if (!destination.admits(position)) return {};
    return {destination};
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ __forceinline__ std::size_t prepared_kv_offset(const PreparedKvDestination& a, unsigned width,
                                                         unsigned position) {
    return attn::cache_rows::row_offset({width, a.wrapped ? a.slots : 0U}, position);
}

__device__ __forceinline__ bool prepared_kv_position_valid(const PreparedKvDestination& a, unsigned position) {
    if (a.wrapped || position < a.slots) return true;
    if (threadIdx.x == 0U && a.failure) atomicOr(a.failure, 1U);
    return false;
}
#endif

}  // namespace strix::attn_core
