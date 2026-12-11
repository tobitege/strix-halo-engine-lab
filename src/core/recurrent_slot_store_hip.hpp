#pragma once
// HIP buffers of the shared recurrent slot state (strix/session/recurrent_slot_state.hpp): one zeroed allocation per present
// piece for every slot and layer of the layout. Owns the memory; engines hold the per-slot lane views it hands out.
// Home: shared HIP core (header only; host code, no kernel).
#include "strix/session/recurrent_slot_state.hpp"

#include <hip/hip_runtime.h>

#include <stdexcept>
#include <string>
#include <utility>

namespace strix::core {

class RecurrentSlotStoreHip {
public:
    RecurrentSlotStoreHip() = default;
    explicit RecurrentSlotStoreHip(const session::RecurrentSlotLayout& layout) : layout_(layout) {
        try {
            for (std::size_t p = 0; p < session::kRecurrentPieces; ++p) {
                const std::size_t bytes = layout_.bytes(static_cast<session::RecurrentPiece>(p));
                if (bytes == 0U) continue;
                check(hipMalloc(&base_[p], bytes), "hipMalloc");
                check(hipMemset(base_[p], 0, bytes), "hipMemset");
            }
        } catch (...) {
            release();
            throw;
        }
    }
    RecurrentSlotStoreHip(const RecurrentSlotStoreHip&) = delete;
    RecurrentSlotStoreHip& operator=(const RecurrentSlotStoreHip&) = delete;
    RecurrentSlotStoreHip(RecurrentSlotStoreHip&& o) noexcept : layout_(o.layout_), base_(std::exchange(o.base_, {})) {}
    RecurrentSlotStoreHip& operator=(RecurrentSlotStoreHip&& o) noexcept {
        if (this != &o) {
            release();
            layout_ = o.layout_;
            base_ = std::exchange(o.base_, {});
        }
        return *this;
    }
    ~RecurrentSlotStoreHip() { release(); }

    const session::RecurrentSlotLayout& layout() const noexcept { return layout_; }
    void* base(session::RecurrentPiece p) const noexcept { return base_[static_cast<std::size_t>(p)]; }
    template <class M, class C, class R> session::RecurrentLane<M, C, R> lane(std::uint32_t slot) const {
        return session::recurrent_lane<M, C, R>(layout_, base_, slot);
    }

private:
    static void check(hipError_t e, const char* what) {
        if (e != hipSuccess) throw std::runtime_error(std::string("recurrent slot store: ") + what + ": " + hipGetErrorString(e));
    }
    void release() noexcept {
        for (auto& p : base_)
            if (p) {
                (void)hipFree(p);
                p = nullptr;
            }
    }

    session::RecurrentSlotLayout layout_;
    session::RecurrentBases base_{};
};

}  // namespace strix::core
