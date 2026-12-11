#pragma once

#include <cstdint>
#include <stdexcept>

namespace strix::exec {

// A linear workspace can back several cached programs. A successful image
// change (including releasing it before a failed allocation) invalidates them.
class LinearWorkspace {
public:
    enum class Replacement { release_first, allocate_first };

    LinearWorkspace() = default;
    LinearWorkspace(const LinearWorkspace&) = delete;
    LinearWorkspace& operator=(const LinearWorkspace&) = delete;

    [[nodiscard]] void* data() const noexcept { return data_; }
    [[nodiscard]] std::uint64_t bytes() const noexcept { return bytes_; }
    [[nodiscard]] std::uint64_t generation() const noexcept { return generation_; }

    void recording(bool active) noexcept { recording_ = active; }

    static void require_eager_growth(bool recording) {
        if (recording) throw std::runtime_error("forward graph needs a larger linear workspace");
    }

    template <class Prepare, class Allocate, class Release>
    void grow(std::uint64_t bytes, Replacement order, Prepare&& prepare, Allocate&& allocate, Release&& release) {
        if (bytes <= bytes_) return;
        require_eager_growth(recording_);
        prepare();
        if (order == Replacement::release_first && data_) {
            release(data_);
            data_ = nullptr;
            bytes_ = 0;
            ++generation_;
            data_ = allocate();
        } else {
            void* fresh = allocate();
            if (data_) {
                try {
                    release(data_);
                } catch (...) {
                    try { release(fresh); } catch (...) {}
                    throw;
                }
            }
            data_ = fresh;
            ++generation_;
        }
        bytes_ = bytes;
    }

private:
    void* data_ = nullptr;
    std::uint64_t bytes_ = 0;
    std::uint64_t generation_ = 0;
    bool recording_ = false;
};

} // namespace strix::exec
