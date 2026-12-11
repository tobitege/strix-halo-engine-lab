#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace strix::serve {

// Identity of a prefill CSR binding. The full block keeps the routed
// generation with the prefill bit; each partial row count also mixes in its
// rows. Views of the shared slab and eager per-row allocations use this rule.
[[nodiscard]] constexpr std::uint64_t prefill_csr_generation(std::uint64_t routed_generation, std::uint32_t rows,
                                                            std::uint32_t full_rows) noexcept {
    const auto full = routed_generation ^ (std::uint64_t{1} << 63U);
    return rows == full_rows ? full : full ^ (std::uint64_t{rows} << 40U);
}

// A shaped binding of the slab: same base, its own bytes and identity.
struct PrefillScratchView {
    std::uintptr_t base{};
    std::uint64_t bytes{};
    std::uint64_t generation{};
};

// One slab for an eager, serial prefill owner. Subranges are reused in stream
// order, including the readback of a preceding block's completion record.
// The slab's address is stable until the drained owner and its leases die.
class PrefillScratchArena {
public:
    PrefillScratchArena() = default;
    PrefillScratchArena(const PrefillScratchArena&) = delete;
    PrefillScratchArena& operator=(const PrefillScratchArena&) = delete;

    [[nodiscard]] std::shared_ptr<void> reserve(hipStream_t stream, std::uint64_t bytes) {
        if (bytes == 0U || bytes > std::numeric_limits<std::size_t>::max())
            throw std::invalid_argument("invalid prefill scratch arena size");
        if (storage_) {
            if (stream != stream_ || bytes > capacity_)
                throw std::logic_error("prefill scratch arena exceeds its stream or capacity");
            return storage_;
        }
        hipStreamCaptureStatus capture{};
        check(hipStreamIsCapturing(stream, &capture));
        if (capture != hipStreamCaptureStatusNone)
            throw std::logic_error("prefill scratch arena requires a stream outside capture");
        void* address = nullptr;
        check(hipMalloc(&address, static_cast<std::size_t>(bytes)));
        storage_ = {address, [](void* allocation) { (void)hipFree(allocation); }};
        stream_ = stream;
        capacity_ = bytes;
        return storage_;
    }

    // A view for `rows` of a block of `full_rows`, valid while the slab lives.
    [[nodiscard]] PrefillScratchView view(std::uint64_t routed_generation, std::uint32_t rows, std::uint32_t full_rows,
                                          std::uint64_t bytes) const {
        if (!storage_) throw std::logic_error("prefill scratch view before its reservation");
        // Row counts stay below bit 63 once shifted into the generation.
        if (rows == 0U || rows > full_rows || rows >= (1U << 23U) || bytes == 0U || bytes > capacity_)
            throw std::logic_error("prefill scratch view exceeds its arena");
        return {reinterpret_cast<std::uintptr_t>(storage_.get()), bytes,
                prefill_csr_generation(routed_generation, rows, full_rows)};
    }

private:
    static void check(hipError_t status) {
        if (status != hipSuccess)
            throw std::runtime_error(std::string("prefill scratch arena: ") + hipGetErrorString(status));
    }

    hipStream_t stream_{};
    std::uint64_t capacity_{};
    std::shared_ptr<void> storage_;
};

}  // namespace strix::serve
