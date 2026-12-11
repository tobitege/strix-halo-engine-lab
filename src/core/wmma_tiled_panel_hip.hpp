#pragma once

#include "wmma_tiled_panel_plan.hpp"
#include "strix/env_flags.hpp"

#include <hip/hip_runtime.h>

#include <cstdio>

namespace strix::core::wmma_panel::hip {
inline Width requested() {
    static const int option = envcfg::choice("STRIX_WMMA_PREFILL_PANEL", {"off", "64", "128"}, 0);
    return option == 2 ? Width::rows128 : option == 1 ? Width::rows64 : Width::legacy;
}

inline bool trace_enabled() {
    static const bool trace = envcfg::flag("STRIX_WMMA_PREFILL_PANEL_TRACE", false);
    return trace;
}

template <auto Kernel, unsigned Threads>
Resources resources(const char* site, Width width) {
    const auto* kernel = reinterpret_cast<const void*>(Kernel);
    hipFuncAttributes attr{};
    int blocks = 0;
    if (hipFuncGetAttributes(&attr, kernel) != hipSuccess ||
        hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, static_cast<int>(Threads), 0) != hipSuccess) {
        (void)hipGetLastError(); // failed probe, before dispatch; caller's earlier error was checked below
        return {};
    }
    if (trace_enabled())
        std::fprintf(stderr, "wmma-panel-resource site=%s panel=%u threads=%u vgpr=%d lds=%zu scratch=%zu resident_blocks=%d\n",
                     site, static_cast<unsigned>(width), Threads, attr.numRegs, attr.sharedSizeBytes, attr.localSizeBytes, blocks);
    if (attr.numRegs <= 0 || blocks <= 0 || attr.sharedSizeBytes > kMaxLds || attr.localSizeBytes != 0U)
        return {};
    return {static_cast<unsigned>(attr.sharedSizeBytes), static_cast<unsigned>(attr.numRegs), 0U,
            static_cast<unsigned>(blocks)};
}

template <WeightClass Weight, auto Small, auto Wide>
Width select(const char* site, unsigned outputs, unsigned k, unsigned rows) {
    constexpr auto w64 = Width::rows64, w128 = Width::rows128;
    using SmallTile = Tile<Weight, w64>;
    using WideTile = Tile<Weight, w128>;
    const auto width = requested();
    if (width == Width::legacy || !supported<Weight>(outputs, k, rows) || hipPeekAtLastError() != hipSuccess)
        return Width::legacy;
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) {
        (void)hipGetLastError();
        return Width::legacy;
    }
    // Keep the fast path local to the host thread and invalidate on device
    // changes. Kernels differ by store/decoder trait and template instance.
    struct Cache {
        int device = -1;
        Resources small{}, wide{};
        bool tried_wide = false;
        unsigned traced = 0;
    };
    static thread_local Cache cache;
    if (cache.device != device) {
        cache = {};
        cache.device = device;
        cache.small = resources<Small, SmallTile::threads>(site, w64);
    }
    if (!cache.tried_wide && width == w128 && outputs % WideTile::outputs == 0U) {
        cache.wide = resources<Wide, WideTile::threads>(site, w128);
        cache.tried_wide = true;
    }
    const auto selected = select_panel<Weight>(width, outputs, k, rows, cache.small, cache.wide);
    const unsigned flag = 1U << (static_cast<unsigned>(selected) / 64U);
    if (trace_enabled() && !(cache.traced & flag)) {
        std::fprintf(stderr, "wmma-panel-selected site=%s requested=%u panel=%u\n",
                     site, static_cast<unsigned>(width), static_cast<unsigned>(selected));
        cache.traced |= flag;
    }
    return selected;
}
}  // namespace strix::core::wmma_panel::hip
