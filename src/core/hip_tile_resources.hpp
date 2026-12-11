#pragma once

#include "strix/profile/decline.hpp"

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdio>
#include <iostream>
#include <string>

namespace strix::core {

// Inspect a requested kernel before enqueuing it. Call sites cache the result
// per compiled specialization and use their existing route on a decline.
template <auto Kernel>
inline bool hip_tile_resources(const char* name, std::size_t max_lds, int max_vgpr = 128) {
    hipFuncAttributes a{};
    const auto status = hipFuncGetAttributes(&a, reinterpret_cast<const void*>(Kernel));
    const bool admit = status == hipSuccess && a.numRegs > 0 && a.numRegs <= max_vgpr &&
        a.sharedSizeBytes <= max_lds && a.localSizeBytes == 0;
    std::fprintf(stderr, "%s %s vgpr=%d lds=%zu local=%zu status=%d\n",
        name, admit ? "ADMIT" : "DECLINE", a.numRegs, a.sharedSizeBytes, a.localSizeBytes, static_cast<int>(status));
    if (!admit) {
        const auto reason = "HIP resource admission failed, status=" + std::to_string(static_cast<int>(status));
        profile::record_decline({name, "tile", "incumbent", profile::DeclineOrigin::backend, {}, reason}, std::cerr);
    }
    return admit;
}

} // namespace strix::core
