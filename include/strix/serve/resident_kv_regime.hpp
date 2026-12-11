#pragma once

#include "strix/device_allocation_error.hpp"
#include "strix/env_flags.hpp"
#include "strix/profile/decline.hpp"
#include "strix/serve/row_budget.hpp"
#include "strix/session/kv_precision.hpp"

#include <cstdint>
#include <exception>
#include <iostream>
#include <optional>
#include <string>
#include <utility>

namespace strix::serve {

struct ResidentKvMode {
    session::kv_precision::Resolution precision;
    bool paged = false;
};

enum class ResidentKvPressure { compact, fewer_slots };

inline constexpr char kServeKvAllowInt8[] = "STRIX_SERVE_KV_ALLOW_INT8";

// Lazy OFF keeps the incumbent INT8 capacity fallback; lazy ON prefers fewer native slots unless INT8 is allowed.
[[nodiscard]] inline ResidentKvPressure served_kv_pressure(bool lazy = device::served_kv_lazy()) {
    return !lazy || envcfg::flag(kServeKvAllowInt8, false, EnvFlagMatch::exact) ? ResidentKvPressure::compact
                                                                                : ResidentKvPressure::fewer_slots;
}

inline void record_resident_kv_pressure(std::string effective, std::string reason) {
    profile::record_decline({kServeKvAllowInt8, "native-capacity", std::move(effective),
        profile::DeclineOrigin::backend, "resident KV admission", std::move(reason)}, std::cerr);
}

// Each load uses the same slot/chunk admission and owns its allocations. Destroy
// the incumbent before loading a candidate so both see the full device budget.
// The probe may report zero slots. A final load preserves normal load errors.
template <class Load>
auto load_resident_kv_regime(ResidentKvMode& selected, const std::optional<ResidentKvMode>& compact,
                            std::uint32_t requested, std::uint32_t context, Load load,
                            ResidentKvPressure pressure = ResidentKvPressure::compact) {
    if (!compact) return load(selected, false);
    if (pressure == ResidentKvPressure::fewer_slots) {
        auto native = load(selected, false);
        if (native.slots < requested) {
            selected.precision.note = "native KV memory limits slots; INT8 capacity fallback disabled";
            record_resident_kv_pressure("fewer-slots", selected.precision.note + ", admitted=" +
                std::to_string(native.slots) + ", requested=" + std::to_string(requested));
        }
        return native;
    }

    std::uint32_t native_slots = 0;
    std::exception_ptr native_allocation;
    const auto request = " requested_slots=" + std::to_string(requested) + " context=" + std::to_string(context);
    try {
        auto native = load(selected, true);
        native_slots = native.slots;
        if (native_slots >= requested) {
            selected.precision.note = "native KV meets slot target," + request;
            return native;
        }
    } catch (const DeviceAllocationError&) {
        native_allocation = std::current_exception();
    } catch (const ResidentKvCapacityError&) {
        native_allocation = std::current_exception();
    }

    try {
        auto candidate = load(*compact, true);
        if (candidate.slots > native_slots) {
            selected = *compact;
            selected.precision.note = (native_allocation ? "native resident load exhausted device memory"
                                                         : "native KV memory limits slots") +
                std::string(", native_slots=") + std::to_string(native_slots) +
                " effective_slots=" + std::to_string(candidate.slots) + request;
            record_resident_kv_pressure("int8", selected.precision.note + "; token IDs may change");
            return candidate;
        }
    } catch (const DeviceAllocationError&) {
        // The compact load may itself exhaust device memory.
    } catch (const ResidentKvCapacityError&) {
        // Its own resident memory budget can also refuse the compact load.
    }
    if (native_allocation) std::rethrow_exception(native_allocation);
    auto native = load(selected, false);
    selected.precision.note = "compact KV admits no additional slots, native_slots=" +
                              std::to_string(native.slots) + request;
    return native;
}

}  // namespace strix::serve
