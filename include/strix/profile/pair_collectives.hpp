#pragma once

#include "strix/engine_profile.hpp"
#include "strix/pair/tensor_collectives.hpp"

#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::profile {

enum class PairCollectiveMode { off, on, automatic };

[[nodiscard]] inline PairCollectiveMode pair_collective_mode(const DefaultItem& lever, std::string_view value,
                                                            bool allow_auto = false) {
    if (value == "0") return PairCollectiveMode::off;
    if (value == "1") return PairCollectiveMode::on;
    if (allow_auto && value == "auto") return PairCollectiveMode::automatic;
    throw std::invalid_argument(std::string(lever.env) + (allow_auto ? " must be 0, 1 or auto" : " must be 0 or 1"));
}

// Both entry points use the profile default precedence. Execution admission is
// separate because topology, memory and rank agreement are known only after load.
[[nodiscard]] inline PairCollectiveMode resolve_pair_collective(const DefaultItem& lever, bool allow_auto,
                                                               bool baseline, const Lookup& env = {}) {
    return pair_collective_mode(lever, resolve_default(lever, baseline, env).value, allow_auto);
}

[[nodiscard]] inline bool admit_pair_collective(PairCollectiveMode mode, bool eligible, const char* reason) {
    if (mode == PairCollectiveMode::on && !eligible) throw std::invalid_argument(reason);
    return mode != PairCollectiveMode::off && eligible;
}

inline constexpr DefaultItem kPackDecodeCollectives{
    "tp2-pack-decode", "STRIX_TP2_PACK_DECODE", "0", "0",
    "Pack ready independent TP2 decode windows into one message per layer site", false, true,
    DefaultEvidence::pending};

[[nodiscard]] inline unsigned resolve_tp2_decode_capacity(const pair::TensorCollectives& desc, unsigned ranks,
                                                          unsigned incumbent, unsigned capacity, bool baseline,
                                                          const Lookup& env = {}) {
    const auto requested = resolve_pair_collective(kPackDecodeCollectives, false, baseline, env);
    const bool pack = admit_pair_collective(requested, ranks == 2 && desc.packed_decode,
                                           "STRIX_TP2_PACK_DECODE requires a packed TP2 binding");
    return pair::decode_collective_capacity(desc, pack, incumbent, capacity);
}

}  // namespace strix::profile
