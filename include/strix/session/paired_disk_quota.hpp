#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace strix::session {

// Scanners keep file validation and eligibility with their owner. All use
// the same ordering, including when a filesystem rounds timestamps.
template<class Time, class Id> class OldestDiskEntry {
public:
    void offer(Time time, Id id) {
        auto candidate = std::pair(std::move(time), std::move(id));
        if (!oldest_ || candidate < *oldest_) oldest_ = std::move(candidate);
    }
    std::optional<Id> victim() && {
        if (!oldest_) return {};
        return std::move(oldest_->second);
    }
private:
    std::optional<std::pair<Time, Id>> oldest_;
};

struct LocalDiskQuota {
    template<class Fits, class Scan>
    auto operator()(Fits& fits, Scan& scan) const {
        using Victim = decltype(scan());
        if (fits()) return std::pair(true, Victim{});
        return std::pair(false, scan());
    }
};

template<class Fits, class Scan, class Remove, class Exchange = LocalDiskQuota>
bool paired_disk_reserve(Fits fits, Scan scan_local, Remove remove, Exchange exchange = {}) {
    for (;;) {
        const auto [fits_everywhere, victim] = exchange(fits, scan_local);
        if (fits_everywhere) return true;
        if (!victim) return false;
        remove(*victim);
    }
}

// Both established wire protocols select one id and replay its removal. Their
// votes bracket different work, and one repeats the selection from the lead.
enum class DiskQuotaWire { scan_after_fit, lead_scan_before_fit };
struct DiskQuotaPhases {
    const char* inspect;
    const char* scan;
    const char* selected = nullptr;
};

template<class Exchange, class Agree>
auto disk_quota_peer(bool lead, DiskQuotaWire wire, DiskQuotaPhases phases, Exchange exchange, Agree agree) {
    return [=](auto& fits_local, auto& scan_local) {
        using Bytes = std::vector<std::uint8_t>;
        using Choice = std::pair<bool, std::optional<std::string>>;
        const bool early = wire == DiskQuotaWire::lead_scan_before_fit;
        bool fits = false, ok = true;
        std::optional<std::string> local;
        try {
            fits = fits_local();
            if (early && lead && !fits) local = scan_local();
        } catch (...) { ok = false; }
        agree(ok, phases.inspect);
        const auto peer_fit = exchange(Bytes{static_cast<std::uint8_t>(fits)});
        const bool peer_fits = early ? !peer_fit.empty() && peer_fit[0] :
            peer_fit.size() == 1 && peer_fit[0] == 1;
        if (fits && peer_fits) return Choice{true, {}};

        try {
            if (!early || (!lead && !fits)) local = scan_local();
        } catch (...) { ok = false; }
        agree(ok, phases.scan);
        const auto pack = [](const std::optional<std::string>& id) {
            return id ? Bytes(id->begin(), id->end()) : Bytes{};
        };
        const auto unpack = [](const Bytes& message) -> std::optional<std::string> {
            if (message.empty()) return {};
            return std::string(message.begin(), message.end());
        };
        auto peer = unpack(exchange(pack(local)));
        auto chosen = lead ? (local ? std::move(local) : std::move(peer)) :
                             (peer ? std::move(peer) : std::move(local));
        if (early) {
            auto confirmed = exchange(lead ? pack(chosen) : Bytes{});
            if (!lead) chosen = unpack(confirmed);
        }
        if (phases.selected) agree(chosen.has_value(), phases.selected);
        return Choice{false, std::move(chosen)};
    };
}

} // namespace strix::session
