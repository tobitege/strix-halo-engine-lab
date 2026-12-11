#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__unix__)
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strix::session {

// Nonblocking, process-owned ceiling reservations. Kernel locks are released on crash.
// Instances that use the same root share a ceiling. Each lock reserves 64 MiB of the ceiling without allocating memory.
//
// The outcome is never silent: a lease is either granted in full (budget_mb() == requested_mb()) or it holds nothing
// and status() / describe() say why (request above the ceiling, units held by other processes with their pids, an
// unusable root, no reservation mechanism). require() turns anything but a grant into an error for services that
// must not run with another capacity than the configured one. A lock file left by a dead process is not a lease
// (the kernel dropped its lock): it is taken over and its recorded pid replaced.
class HostCacheLease {
public:
    static constexpr std::uint64_t unit_mb = 64;
    enum class Status {
        off,            // nothing requested
        granted,        // every unit of the request is held by this process
        over_ceiling,   // the request does not fit the ceiling of this root (slots * unit_mb)
        busy,           // other live processes hold units the request needs
        root_unusable,  // the root is missing, not a private directory of this user, or its lock files cannot be opened
        unsupported     // no reservation mechanism on this platform
    };

    HostCacheLease(std::uint64_t requested_mb, const std::filesystem::path& root, unsigned slots)
        : requested_mb_(requested_mb), ceiling_mb_(std::uint64_t{slots} * unit_mb), root_(root) {
        if (requested_mb == 0U) return;
        if (requested_mb > ceiling_mb_) {
            // Refuse rather than serve a smaller cache than the one configured.
            status_ = Status::over_ceiling;
            return;
        }
#if defined(__unix__)
        std::error_code ec;
        if (::mkdir(root.c_str(), 0700) != 0) {
            const int made = errno;
            if (!std::filesystem::is_directory(root, ec)) {
                fail_root("cannot create the lease directory", made);
                return;
            }
        }
        struct stat st{};
        if (::lstat(root.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) {
            fail_root("the lease root is not a directory");
            return;
        }
        if (st.st_uid != ::getuid() || (st.st_mode & 0077) != 0) {
            fail_root("the lease root must belong to this user with mode 0700");
            return;
        }
        const auto count = (requested_mb + unit_mb - 1U) / unit_mb;
        fds_.reserve(static_cast<std::size_t>(count));
        unsigned unopened = 0;
        int open_error = 0;
        for (unsigned i = 0; i < slots && fds_.size() < count; ++i) {
            const auto file = root / ("host-" + std::to_string(i));
            const int fd = ::open(file.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
            if (fd < 0) {
                open_error = errno;
                ++unopened;
                continue;
            }
            if (::flock(fd, LOCK_EX | LOCK_NB) == 0) {
                record_owner(fd);
                fds_.push_back(fd);
            } else {
                ++busy_units_;
                note_holder(fd);
                ::close(fd);
            }
        }
        // Refuse rather than vary a service's capacity with a partial reservation.
        if (fds_.size() != count) {
            release();
            if (busy_units_ != 0U) status_ = Status::busy;
            else fail_root(std::to_string(unopened) + " lock files cannot be opened", open_error);
            return;
        }
        budget_mb_ = requested_mb;
        status_ = Status::granted;
#else
        status_ = Status::unsupported;  // unsupported reservation mechanism: retention fails closed
#endif
    }
    ~HostCacheLease() { release(); }
    HostCacheLease(const HostCacheLease&) = delete;
    HostCacheLease& operator=(const HostCacheLease&) = delete;

    [[nodiscard]] std::uint64_t budget_mb() const noexcept { return budget_mb_; }
    [[nodiscard]] std::uint64_t requested_mb() const noexcept { return requested_mb_; }
    [[nodiscard]] std::uint64_t ceiling_mb() const noexcept { return ceiling_mb_; }
    [[nodiscard]] Status status() const noexcept { return status_; }
    [[nodiscard]] bool granted() const noexcept { return status_ == Status::granted; }
    // Units of the ceiling held by other processes that this request ran into, and the pids they recorded (sorted,
    // unique; a holder that recorded none is counted in busy_units() only).
    [[nodiscard]] unsigned busy_units() const noexcept { return busy_units_; }
    [[nodiscard]] const std::vector<long>& holders() const noexcept { return holders_; }

    // One line for a log or an error: what was asked, what is held and, when nothing is, why and what to do.
    [[nodiscard]] std::string describe() const {
        const auto mb = [](std::uint64_t v) { return std::to_string(v) + " MiB"; };
        const std::string where = " (lease root " + root_.string() + ", ceiling " + mb(ceiling_mb_) + ")";
        switch (status_) {
        case Status::off: return "host cache lease: nothing requested";
        case Status::granted: return "host cache lease: " + mb(budget_mb_) + " granted" + where;
        case Status::over_ceiling:
            return "host cache lease refused: " + mb(requested_mb_) + " requested exceeds the host ceiling" + where +
                   "; raise the ceiling or request less";
        case Status::busy: {
            std::string pids;
            for (const auto pid : holders_) pids += (pids.empty() ? "" : ", ") + std::to_string(pid);
            return "host cache lease refused: " + mb(requested_mb_) + " requested, " + std::to_string(busy_units_) + " units of " +
                   mb(unit_mb) + " are held by " + (pids.empty() ? std::string("another process") : "pid " + pids) + where +
                   "; stop that server, raise the ceiling, or request less";
        }
        case Status::root_unusable: return "host cache lease refused: " + reason_ + where;
        case Status::unsupported: return "host cache lease refused: this platform has no reservation mechanism";
        }
        return "host cache lease: unknown state";
    }
    // For a service whose capacity must be the configured one: anything but a full grant is an error, never a
    // smaller or empty cache. `what` names the option the operator set.
    void require(const std::string& what) const {
        if (status_ != Status::granted) throw std::runtime_error(what + ": " + describe());
    }

private:
    void fail_root(const std::string& why, int error = 0) {
        status_ = Status::root_unusable;
        reason_ = why;
#if defined(__unix__)
        if (error != 0) reason_ += std::string(" (") + std::strerror(error) + ")";
#else
        (void)error;
#endif
    }
#if defined(__unix__)
    // The lock is the lease; the pid in the file only names the holder for another process's refusal message.
    static void record_owner(int fd) noexcept {
        const auto text = std::to_string(static_cast<long>(::getpid())) + "\n";
        if (::ftruncate(fd, 0) != 0) return;
        const auto n = ::pwrite(fd, text.data(), text.size(), 0);
        (void)n;
    }
    void note_holder(int fd) {
        char text[32] = {};
        const auto n = ::pread(fd, text, sizeof(text) - 1U, 0);
        if (n <= 0) return;
        char* end = nullptr;
        const long pid = std::strtol(text, &end, 10);
        if (end == text || pid <= 0) return;
        if (std::find(holders_.begin(), holders_.end(), pid) == holders_.end())
            holders_.insert(std::upper_bound(holders_.begin(), holders_.end(), pid), pid);
    }
#endif
    void release() {
#if defined(__unix__)
        for (const auto fd : fds_) ::close(fd);
#endif
        fds_.clear();
        budget_mb_ = 0;
    }
    std::vector<int> fds_;
    std::uint64_t budget_mb_ = 0, requested_mb_ = 0, ceiling_mb_ = 0;
    std::filesystem::path root_;
    Status status_ = Status::off;
    unsigned busy_units_ = 0;
    std::vector<long> holders_;
    std::string reason_;
};

}  // namespace strix::session
