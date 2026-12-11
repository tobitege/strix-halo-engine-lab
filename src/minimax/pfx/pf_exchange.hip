#include "pf_exchange.hpp"
#include "strix/env_flags.hpp"
#include "xport/hip_bulk_channel_impl.hpp"

#include <cstdlib>
#include <sstream>

namespace strix::minimax::pfx {

void Options::from_env() {
    depth = static_cast<unsigned>(strix::env_number<std::uint64_t>("STRIX_MM_PFX_DEPTH", depth));
    chunk = static_cast<std::size_t>(strix::env_number<std::uint64_t>("STRIX_MM_PFX_CHUNK", chunk));
    if (const char* v = strix::envcfg::lookup_unrecorded("STRIX_MM_PFX_CRC"); v != nullptr && v[0] == '0') crc = false;
    joined = strix::envcfg::flag("STRIX_MM_PFX_JOINED", joined);
    if (const char* v = strix::envcfg::lookup_unrecorded("STRIX_MM_PFX_PROGRESS_CPU"); v != nullptr && *v != '\0') progress_cpu = std::atoi(v);
    if (const char* v = strix::envcfg::lookup_unrecorded("STRIX_MM_PFX_CRC_CPUS"); v != nullptr && *v != '\0') {
        std::stringstream in(v);
        std::string a, b;
        std::getline(in, a, ',');
        std::getline(in, b, ',');
        if (a.empty() || b.empty()) throw std::invalid_argument("STRIX_MM_PFX_CRC_CPUS must be TX_CPU,RX_CPU");
        crc_tx_cpu = std::stoi(a);
        crc_rx_cpu = std::stoi(b);
    }
    timeout = std::chrono::milliseconds(strix::env_number<std::uint64_t>("STRIX_MM_PFX_TIMEOUT_MS", static_cast<std::uint64_t>(timeout.count())));
}

}  // namespace strix::minimax::pfx

template class strix::xport::HipBulkChannel<strix::minimax::pfx::PrefillTraits, strix::minimax::pfx::Options>;
