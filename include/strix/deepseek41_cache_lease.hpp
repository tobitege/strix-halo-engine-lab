#pragma once

#include "strix/session/host_cache_lease.hpp"

#include <limits>

namespace strix::deepseek41 {

// The host cache reservation of one serving rank (--prefix-cache-mb), shared by every server of this user on the host.
//
// Ceiling (--prefix-cache-ceiling-mb): the sum those servers may reserve. Unset (0), it is default_ceiling_mb or the
// request itself when that is larger, so a configured size is granted in full when no other server holds a lease and
// refused by name otherwise; it is never reduced to a smaller cache. Set, it is the operator's bound: two ranks on one
// host that each want M MiB name a ceiling of at least 2 M.
//
// A lease that is not granted in full holds nothing; status() / describe() say why and require() makes it a startup
// error (strix/session/host_cache_lease.hpp).
class PrefixHostLease : public ::strix::session::HostCacheLease {
public:
    static constexpr std::uint64_t default_ceiling_mb = 1024;
    explicit PrefixHostLease(std::uint64_t requested_mb, const std::filesystem::path& root = {}, std::uint64_t ceiling_mb = 0)
        : HostCacheLease(requested_mb, root.empty() ? default_root() : root, slots(requested_mb, ceiling_mb)) {}

    // Lock units of the ceiling in effect (whole units: a ceiling that is not a multiple of the unit rounds up).
    [[nodiscard]] static unsigned slots(std::uint64_t requested_mb, std::uint64_t ceiling_mb) noexcept {
        const auto ceiling = ceiling_mb != 0U ? ceiling_mb : std::max(default_ceiling_mb, requested_mb);
        const auto units = ceiling / unit_mb + (ceiling % unit_mb != 0U ? 1U : 0U);
        constexpr std::uint64_t most = std::numeric_limits<unsigned>::max();
        return static_cast<unsigned>(std::min(units, most));
    }

private:
    static std::filesystem::path default_root() {
#if defined(__unix__)
        return std::filesystem::path("/tmp") / ("strix-ds41-cache-" + std::to_string(::getuid()));
#else
        return {};
#endif
    }
};

}  // namespace strix::deepseek41
