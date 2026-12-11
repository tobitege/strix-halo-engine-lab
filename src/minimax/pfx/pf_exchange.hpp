#pragma once
// MiniMax binds its wire identity and route defaults to the shared bulk channel.
#include "minimax/pfx/pf_wire.hpp"
#include "xport/hip_bulk_channel.hpp"

namespace strix::minimax::pfx {

struct Options {
    std::uint32_t rank = 0;
    std::uint64_t epoch = 1;
    std::uint64_t plan = PrefillTraits::kPlan;
    std::size_t capacity = 0;            // largest payload in bytes
    unsigned depth = 4;                  // TX / RX slots (one per chunk of the prefill group: strix/pair/prefill_group.hpp)
    std::size_t chunk = std::size_t{1} << 22;  // 4 MiB: TTFT -1.5 % at 4K, -1.9 % at 1K vs 1 MiB, bytes identical
    hipStream_t stream = nullptr;
    bool crc = true;
    // Joined framing (xport/framed_exchange.hpp): the identity rides behind the last chunk, and with CRC and two or
    // more chunks so does the CRC list; offered in a one-time hello and used when the peer offers it too.
    // STRIX_MM_PFX_JOINED=0 (both ranks): the original header / chunks / CRC-list rendezvous, no hello.
    bool joined = true;
    bool tx_uncached = false;
    int progress_cpu = -1, crc_tx_cpu = -1, crc_rx_cpu = -1;
    unsigned idle_spin_us = 3000;
    std::chrono::milliseconds timeout{120000};
    void from_env();  // STRIX_MM_PFX_* over these values
};

using Stats = xport::BulkChannelStats;
class Exchanger final : public xport::HipBulkChannel<PrefillTraits, Options> {
    using Base = xport::HipBulkChannel<PrefillTraits, pfx::Options>;
public:
    using Base::Base;
};

}  // namespace strix::minimax::pfx
