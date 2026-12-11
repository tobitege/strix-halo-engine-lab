#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strix::session {

// One row-scaled scratch reservation for a cohort. The owner supplies the
// storage and its completion fence. Keep the storage alive through the fence,
// and serialize arena calls with submission to that storage. KV, tapes and
// other lane state stay with their lane owners.
class PrefillArena {
public:
    // Queried after the borrower has stopped submitting. True proves every
    // submitted access to the scratch and the borrowed lane has finished.
    // May poll or drain. False or an exception leaves the reservation fenced.
    using Fence = std::function<bool()>;

    PrefillArena(std::size_t capacity_rows, std::size_t lanes, Fence fence)
        : capacity_rows_(capacity_rows), fence_(std::move(fence)), pinned_(lanes) {
        if (capacity_rows_ == 0U || pinned_.empty() || !fence_) throw std::invalid_argument("invalid prefill arena");
    }
    PrefillArena(const PrefillArena&) = delete;
    PrefillArena& operator=(const PrefillArena&) = delete;

    class Lease {
    public:
        Lease(Lease&& other) noexcept : arena_(std::exchange(other.arena_, nullptr)) {}
        ~Lease() {
            if (arena_) arena_->phase_ = Phase::fenced;
        }

        // For synchronous callers that already proved all accesses completed.
        // Every other exit, including stack unwinding, leaves the fence armed.
        void complete() noexcept {
            if (auto* arena = std::exchange(arena_, nullptr)) arena->phase_ = Phase::idle;
        }

    private:
        friend class PrefillArena;
        explicit Lease(PrefillArena& arena) noexcept : arena_(&arena) {}
        PrefillArena* arena_;
    };

    // A rejected size leaves the current lease and fence untouched. A lease
    // must end before its arena is destroyed or the owner's storage is freed.
    template <std::ranges::forward_range Lanes>
    [[nodiscard]] std::optional<Lease> try_acquire(Lanes&& lanes, std::size_t rows) {
        if (rows == 0U || rows > capacity_rows_ || std::ranges::empty(lanes) ||
            std::ranges::any_of(lanes, [this](std::uint32_t lane) { return lane >= pinned_.size(); }) || !available())
            return std::nullopt;
        std::ranges::fill(pinned_, std::uint8_t{0});
        for (const std::uint32_t lane : lanes) pinned_[lane] = 1U;
        phase_ = Phase::borrowed;
        return Lease(*this);
    }

    // Also guard any other user of the same storage, such as decode.
    [[nodiscard]] bool available() {
        if (phase_ == Phase::fenced && fence_()) phase_ = Phase::idle;
        return phase_ == Phase::idle;
    }

    // Pin only the lanes touched by the prefill, including all members of a
    // grouped prefill. Their state can be retired after the fence.
    [[nodiscard]] bool can_retire(std::uint32_t lane) {
        return pinned_.at(lane) == 0U || available();
    }

private:
    enum class Phase { idle, borrowed, fenced };
    std::size_t capacity_rows_;
    Fence fence_;
    Phase phase_ = Phase::idle;
    std::vector<std::uint8_t> pinned_;
};

} // namespace strix::session
