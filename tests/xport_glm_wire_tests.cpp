// Compare the original GLM progress serializer with the production shared serializer.
// Transport::exchange sees payload + trailer: GLM adds no separate wire header.
#include "glm/xfer/glm_traits.hpp"
#include "xport/busy_telemetry.hpp"
#include "xport/wire.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using namespace strix::glm::xfer;
using Bytes = std::vector<std::byte>;

// Independent scalar CRC-32C oracle for the transport mock (same polynomial as dist::crc32c).
std::uint32_t crc32c(const Bytes& bytes) {
    std::uint32_t crc = 0xFFFFFFFFU;
    for (const auto b : bytes) {
        crc ^= static_cast<std::uint32_t>(b);
        for (unsigned bit = 0; bit < 8; ++bit)
            crc = (crc >> 1U) ^ ((crc & 1U) != 0U ? 0x82F63B78U : 0U);
    }
    return ~crc;
}
// Original call shape retained so the frozen process() region needs no edits.
namespace dist {
struct View { const std::byte* data; std::size_t size; };
std::uint32_t crc32c(View v) { return ::crc32c(Bytes(v.data, v.data + v.size)); }
}
// The fixture's std::span is replaced only at its call site during extraction.
struct Job { Tag tag; std::uint64_t sequence; std::size_t bytes; };
struct Options { std::uint64_t epoch = 7, plan = 0x584d4c47ULL; std::uint32_t rank = 0; bool crc = true; };
struct Legacy {
    Options options_;
    bool prev_deferred_ = false;
    std::uint32_t prev_tx_crc_ = 0;
    Trailer trailer(const Job& job, const Bytes& payload, bool deferred) const {
        const auto* tx = payload.data();
#include "fixtures/glm_xfer_legacy_trailer.inc"
    }
};

struct MockTransport {
    std::array<std::deque<Bytes>, 2> pending;
    std::uint64_t messages = 0, bytes = 0;
    void exchange(std::uint32_t rank, Bytes message) {
        bytes += static_cast<std::uint64_t>(message.size());
        ++messages;
        pending.at(rank).push_back(std::move(message));
    }
    struct Endpoint {
        MockTransport& owner;
        std::uint32_t rank;
        void exchange(std::span<const std::byte> out, std::span<std::byte> in) {
            require_size(out.size() == in.size());
            owner.exchange(rank, Bytes(out.begin(), out.end()));
        }
        static void require_size(bool ok) {
            if (!ok) throw std::runtime_error("mock transport frame size differs");
        }
    };
};

void require(bool ok) { if (!ok) throw std::runtime_error("GLM wire mismatch"); }
void run(unsigned rows, bool prefill, unsigned crc_mode) {
    MockTransport old_transport, new_transport;
    std::array<Legacy, 2> old{};
    std::array<bool, 2> previous{};
    std::array<std::uint32_t, 2> previous_crc{};
    std::uint64_t sequence = 0;
    unsigned compared = 0;
    const auto flush = [&] {
        for (std::size_t rank = 0; rank < 2; ++rank) {
            auto& a = old_transport.pending[rank];
            auto& b = new_transport.pending[rank];
            require(a.size() == b.size() && a.size() <= 8);
            while (!a.empty()) {
                require(a.front() == b.front()); // includes every payload and trailer/header byte
                a.pop_front(); b.pop_front(); ++compared;
            }
        }
    };
    const auto post = [&](Tag tag, std::size_t bytes, bool seal) {
        if (!seal) ++sequence;
        for (std::uint32_t rank = 0; rank < 2; ++rank) {
            Bytes payload(bytes);
            for (std::size_t i = 0; i < bytes; ++i)
                payload[i] = static_cast<std::byte>((i + sequence * 13U + rank * 71U) & 255U);
            const bool deferred = crc_mode == 2 && bytes > kInlineCrcMax;
            old[rank].options_.rank = rank;
            old[rank].options_.crc = crc_mode != 0;
            const Job job{tag, sequence, bytes};
            const auto a = old[rank].trailer(job, payload, deferred);
            const auto site = static_cast<unsigned>(sequence - 1);
            const auto new_tag = seal ? Tag{Kind::control, 0xFFFFFFFFU, 0} : GlmTraits::tag_at(site, 11);
            const auto new_bytes = seal ? std::size_t{0} : GlmTraits::payload_bytes(site, rows);
            require(new_bytes == bytes);
            const auto b = strix::xport::make_trailer<GlmTraits>(new_tag, 7, GlmTraits::kPlan,
                sequence, new_bytes, rank, deferred, crc_mode != 0 ? crc32c(payload) : 0U,
                previous[rank], previous_crc[rank]);
            const auto pack = [&](const Trailer& t) {
                Bytes result = payload;
                result.resize(bytes + sizeof(t));
                std::memcpy(result.data() + bytes, &t, sizeof(t));
                return result;
            };
            old_transport.exchange(rank, pack(a));
            Bytes tx = payload, rx(bytes + sizeof(Trailer));
            tx.resize(bytes + sizeof(Trailer));
            MockTransport::Endpoint endpoint{new_transport, rank};
            strix::xport::exchange_frame(endpoint, tx.data(), rx.data(), bytes, b);
            old[rank].prev_deferred_ = deferred;
            previous[rank] = deferred;
            if (deferred) {
                old[rank].prev_tx_crc_ = crc32c(payload);
                previous_crc[rank] = crc32c(payload);
            }
        }
        if (old_transport.pending[0].size() == 8) flush();
    };
    // Frozen old schedule is literal; the new schedule's sizes/counts must agree independently.
    require(GlmTraits::Schedule::kLayers == 45 && GlmTraits::Schedule::kPerStep == 91);
    require(GlmTraits::Schedule::row_bytes(rows) == std::size_t{rows} * 4096U * sizeof(float));
    for (std::uint32_t layer = 0; layer < 45; ++layer) {
        post(Tag{Kind::attn_sum, layer, 11}, std::size_t{rows} * 4096U * sizeof(float), false);
        post(Tag{Kind::ffn_sum, layer, 11}, std::size_t{rows} * 4096U * sizeof(float), false);
    }
    // A prefill reduction block ends before head selection; drain carries the deferred tail CRC.
    if (!prefill) post(Tag{Kind::argmax, 45, 11}, std::size_t{rows} * 8U, false);
    if (previous[0]) post(Tag{Kind::control, 0xFFFFFFFFU, 0}, 0, true);
    flush();
    require(old_transport.messages == new_transport.messages && old_transport.bytes == new_transport.bytes);
    require(compared == (prefill && crc_mode != 2 ? 180U : 182U));
}

// ---- Busy telemetry in the trailer (xport/busy_telemetry.hpp) ----
// Both ranks run the progress thread's message sequence (BusyLink) over whole decode steps on a virtual clock. Rank r
// needs work_us[r] of device time between two joins; a join releases both ranks when the slower producer and the link
// are done.
struct TelemetryResult {
    std::array<strix::xport::BusyTelemetry, 2> rank;
    bool identity = true;          // every trailer pair passed the channel's identity comparison
    bool legacy_bytes = true;      // every trailer without the busy flag is byte for byte the plain make_trailer one
    std::uint64_t carried = 0, frames = 0;
};
TelemetryResult telemetry(unsigned crc_mode, std::array<bool, 2> enabled, std::array<std::uint64_t, 2> work_us, unsigned steps) {
    namespace x = strix::xport;
    constexpr unsigned rows = 4;
    constexpr std::uint64_t wire_ns = 12500;
    std::array<x::BusyLink, 2> link{x::BusyLink(enabled[0]), x::BusyLink(enabled[1])};
    std::array<bool, 2> previous{};
    TelemetryResult result;
    std::uint64_t now_ns = 1000000, sequence = 0;
    for (unsigned step = 1; step <= steps; ++step) {
        for (unsigned site = 0; site < GlmTraits::Schedule::kPerStep; ++site) {
            ++sequence;
            const Tag tag = GlmTraits::tag_at(site, step);
            const std::size_t bytes = GlmTraits::payload_bytes(site, rows);
            const bool deferred = crc_mode == 2 && bytes > kInlineCrcMax;
            std::array<Trailer, 2> t;
            std::uint64_t produced_ns = 0;
            for (std::uint32_t rank = 0; rank < 2; ++rank) {
                const std::uint64_t seen = now_ns + work_us[rank] * 1000U;
                produced_ns = std::max(produced_ns, seen);
                link[rank].producer_seen(tag.step, seen);
                const auto plain = strix::xport::make_trailer<GlmTraits>(tag, 7, GlmTraits::kPlan, sequence, bytes, rank, deferred,
                    crc_mode != 0 ? 0x1234U + rank : 0U, previous[rank], 0x77U);
                t[rank] = plain;
                const bool carries = link[rank].stamp(t[rank], crc_mode != 0, deferred);
                require(carries == x::has_busy(t[rank]));
                if (carries) {
                    ++result.carried;
                    Trailer cleared = t[rank];  // only the flag and the unused CRC word differ from the plain trailer
                    cleared.flags = static_cast<std::uint16_t>(cleared.flags & ~x::kTrailerBusy);
                    cleared.crc32c = plain.crc32c;
                    require(std::memcmp(&cleared, &plain, sizeof(plain)) == 0);
                    require(deferred || crc_mode == 0);  // never a frame whose CRC word is in use
                } else if (std::memcmp(&t[rank], &plain, sizeof(plain)) != 0) {
                    result.legacy_bytes = false;
                }
                previous[rank] = deferred;
            }
            ++result.frames;
            // Channel::process identity comparison (rank is the peer's; the flags must be equal).
            const bool same = t[0].magic == t[1].magic && t[0].epoch == t[1].epoch && t[0].plan == t[1].plan &&
                              t[0].sequence == t[1].sequence && t[0].step == t[1].step && t[0].bytes == t[1].bytes &&
                              t[0].kind == t[1].kind && t[0].layer == t[1].layer && t[0].rank == 1U - t[1].rank &&
                              t[0].flags == t[1].flags;
            if (!same) {
                result.identity = false;
                break;
            }
            now_ns = produced_ns + wire_ns;
            for (std::uint32_t rank = 0; rank < 2; ++rank) {
                link[rank].received(t[rank], t[1U - rank], rank, tag.step);
                link[rank].consumer_released(now_ns);
            }
        }
        if (!result.identity) break;
    }
    result.rank = {link[0].telemetry(), link[1].telemetry()};
    return result;
}

void busy_telemetry() {
    namespace x = strix::xport;
    using Share = x::BusyShare;
    static_assert((x::kTrailerBusy & (GlmTraits::kDeferred | GlmTraits::kPrevious | 0x8000U)) == 0);
    static_assert(x::trailer_carries_busy(true, true, true) && x::trailer_carries_busy(true, false, false));
    static_assert(!x::trailer_carries_busy(true, true, false) && !x::trailer_carries_busy(false, false, false));
    constexpr unsigned gaps = GlmTraits::Schedule::kPerStep - 1U;  // intervals between two joins of one step

    // Off (the default): no frame changes, in every CRC mode.
    for (unsigned mode = 0; mode < 3; ++mode) {
        const auto off = telemetry(mode, {false, false}, {100, 80}, 3);
        require(off.identity && off.legacy_bytes && off.carried == 0 && off.rank[0].frames == 0 && !off.rank[0].enabled);
        require(off.rank[0].share.samples() == 0 && off.rank[0].share.rank0_share() == Share::kHalf);
    }
    // Inline CRC on every frame: the CRC word is in use, nothing is carried, no byte changes.
    {
        const auto inline_crc = telemetry(1, {true, true}, {100, 80}, 3);
        require(inline_crc.identity && inline_crc.legacy_bytes && inline_crc.carried == 0 && inline_crc.rank[1].frames == 0);
    }
    // Deferred CRC (the decode default): the 90 partial sums of a step carry, the inline-CRC argmax frame does not.
    // Rank 0 needs 100 us per interval, rank 1 80 us: both ranks hold the same share, rank 0's = 80 / 180.
    for (const unsigned mode : {2U, 0U}) {
        constexpr unsigned steps = 2U * Share::kWindow + 2U;
        const auto on = telemetry(mode, {true, true}, {100, 80}, steps);
        const std::uint64_t per_step = mode == 2 ? gaps : gaps + 1U;
        require(on.identity && on.legacy_bytes && on.carried == 2U * per_step * steps);
        for (unsigned rank = 0; rank < 2; ++rank) {
            require(on.rank[rank].enabled && on.rank[rank].frames == per_step * steps);
            require(on.rank[rank].share.samples() == steps && on.rank[rank].share.updates() == 2);
        }
        require(on.rank[0].share == on.rank[1].share);  // bit for bit: same pairs, same order, integer filter
        require(on.rank[0].local_us == 100U * gaps && on.rank[0].peer_us == 80U * gaps);
        require(on.rank[1].local_us == 80U * gaps && on.rank[1].peer_us == 100U * gaps);
        const auto& share = on.rank[0].share;
        // The first step has no completed predecessor (0 us) and step 2 reports step 1: 63 of the first window's 64
        // samples hold a step; from the second window on every sample does.
        require(share.rank0_share() == (std::uint64_t{80} << 16U) / 180U && share.share(1) == Share::kOne - share.rank0_share());
        require(share.rank0_rows(8192) == 3641 && share.rank0_rows(0) == 0);
    }
    // The share stays inside its bounds, and without a signal it is one half.
    {
        const auto skewed = telemetry(2, {true, true}, {900, 100}, Share::kWindow);
        require(skewed.identity && skewed.rank[0].share == skewed.rank[1].share);
        require(skewed.rank[0].share.rank0_share() == Share::kMinShare && skewed.rank[0].share.share(1) == Share::kOne - Share::kMinShare);
        const auto other = telemetry(2, {true, true}, {100, 900}, Share::kWindow);
        require(other.rank[1].share.rank0_share() == Share::kMaxShare);
        const auto early = telemetry(2, {true, true}, {100, 80}, Share::kWindow - 1U);
        require(early.rank[0].share.updates() == 0 && early.rank[0].share.rank0_share() == Share::kHalf);
        static_assert(Share::kMinShare == 22938U && Share::kMaxShare == 42598U);  // 0.35 and 0.65 in Q16.16
    }
    // One rank without the switch: the first carrying frame fails the identity comparison (flags differ).
    {
        const auto mixed = telemetry(2, {true, false}, {100, 80}, 2);
        require(!mixed.identity && mixed.frames == 1);
    }
    // The meter: a step is the run of messages with one tag step; a one-message step reports nothing.
    {
        x::BusyMeter meter;
        meter.producer_seen(5, 1000);         // first message of step 5: no interval yet
        meter.consumer_released(2000);
        meter.producer_seen(5, 2000 + 250000);
        meter.consumer_released(300000);
        meter.producer_seen(5, 300000 + 750499);
        require(meter.last_us() == 0);        // step 5 is still open
        meter.consumer_released(2000000);
        meter.producer_seen(6, 2100000);      // step 6 opens: step 5 = 250.000 + 750.499 us, rounded
        require(meter.last_us() == 1000);
        meter.consumer_released(2200000);
        meter.producer_seen(9, 2300000);      // step 6 had one message: the last complete value stays
        require(meter.last_us() == 1000);
        meter.consumer_released(2400000);
        meter.producer_seen(9, 2400000 + 5000000000000ULL);
        meter.consumer_released(5000002500000ULL);
        meter.producer_seen(10, 5000002600000ULL);
        require(meter.last_us() == 0xFFFFFFFFU);  // saturates
    }
}
}
int main() {
    try {
        require(crc32c(Bytes{std::byte{'1'}, std::byte{'2'}, std::byte{'3'}, std::byte{'4'},
            std::byte{'5'}, std::byte{'6'}, std::byte{'7'}, std::byte{'8'}, std::byte{'9'}}) == 0xE3069283U);
        for (unsigned mode = 0; mode < 3; ++mode) {
            run(1, false, mode); run(8, false, mode); run(32, true, mode);
        }
        std::cout << "PASS: GLM decode R=1/R=8, prefill block R=32; both ranks; N=8; CRC off/inline/deferred; all bytes/counts equal\n";
        busy_telemetry();
        std::cout << "PASS: trailer busy telemetry: off keeps every byte, deferred/CRC-off frames carry, both ranks hold the same share\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
