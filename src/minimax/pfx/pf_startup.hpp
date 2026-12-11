#pragma once

#include "minimax/engine/mm_defaults.hpp"
#include "minimax/pfx/pf_exchange.hpp"
#include "minimax/xfer/minimax_traits.hpp"
#include "strix/env_flags.hpp"

#include <memory>
#include <string_view>

namespace strix::minimax::pfx {

struct Startup {
    std::unique_ptr<Exchanger> exchanger;
    bool enabled = false;
};

inline Startup open(dist::Transport& transport, std::uint32_t rank, unsigned rows,
                    bool load_by_default, bool enable_by_default) {
    const char* requested = envcfg::text("STRIX_MM_PFX");
    const std::string_view mode = requested ? requested : "";
    if (defaults::prefill_wire_request(envcfg::text) != nullptr) {  // either switch of the prefill wire format
        const auto format = defaults::prefill_policy(envcfg::text).exchange_fmt;
        if (xport::exchange_block_bits(format) != 0) load_by_default = enable_by_default = true;
    }
    if (requested ? mode == "off" : !load_by_default) return {};
    Options options;
    options.rank = rank;
    options.capacity = xfer::MmSchedule::row_bytes(rows);
    options.from_env();
    return {std::make_unique<Exchanger>(transport, options), requested ? mode == "on" : enable_by_default};
}

}  // namespace strix::minimax::pfx
