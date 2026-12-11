#pragma once

#include "core/pointwise.hpp"
#include "core/resident_greedy.hpp"
#include "strix/exec/step_lanes.hpp"
#include "strix/session/slot_rows.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>

namespace strix::core {

// Flattened launch metadata. Large custom stop lists can use the same host
// decisions on the ordinary readback.
struct GreedyPrefixPass {
    static constexpr unsigned max_rows = ResidentGreedy::max_device_pick_rows, max_stops = max_rows * 4U;
    std::uint32_t active_lanes = 0U, active_rows = 0U;
    std::uint32_t tokens[max_rows]{};
    std::uint32_t rows[max_rows + 1U]{};
    std::uint32_t stop_offsets[max_rows + 1U]{};
    std::uint32_t stops[max_stops]{};

    bool pack(std::span<const session::SlotRows> groups, std::span<const std::uint32_t> ids,
              std::span<const std::span<const std::uint32_t>> stop_sets) {
        if (ids.size() > max_rows || groups.size() > max_rows) return false;
        active_lanes = static_cast<std::uint32_t>(groups.size());
        active_rows = static_cast<std::uint32_t>(ids.size());
        std::ranges::copy(ids, tokens);
        for (std::size_t i = 0; i < groups.size(); ++i) {
            const auto stop = stop_sets[i];
            if (stop.size() > max_stops - stop_offsets[i]) return false;
            std::ranges::copy(stop, stops + stop_offsets[i]);
            stop_offsets[i + 1U] = stop_offsets[i] + static_cast<std::uint32_t>(stop.size());
            rows[i + 1U] = rows[i] + groups[i].rows;
        }
        return true;
    }
};

struct GreedyPrefixTransform {
    const GreedyPrefixPass* batch;
    ResidentGreedy::DevicePicks picks;
    std::uint32_t* keep;
    const exec::CohortTableRow* resident;
    const std::uint32_t* usable;

    __device__ void operator()(std::size_t lane) const {
        if (lane >= batch->active_lanes) {
            keep[lane] = 0U;
            return;
        }
        const auto start = batch->rows[lane];
        auto row = start + 1U;
        const auto stop_begin = batch->stop_offsets[lane], stop_end = batch->stop_offsets[lane + 1U];
        const auto end = usable ? start + usable[lane] : batch->rows[lane + 1U];
        for (; row < end; ++row) {
            const auto pick = picks(row - 1U);
            if ((resident ? resident[row].token : batch->tokens[row]) != pick) break;
            bool stop = false;
            for (auto s = stop_begin; s < stop_end; ++s) stop = stop || batch->stops[s] == pick;
            if (stop) break;
        }
        keep[lane] = row - start;
    }
};

// Shared mapped storage avoids a synchronous metadata upload or a new
// readback fence. The staged-forward fence retires both views before reuse.
class CohortGreedyPrefix {
    struct Staging {
        GreedyPrefixPass batch;
        std::uint32_t keep[GreedyPrefixPass::max_rows];
        std::uint32_t usable[GreedyPrefixPass::max_rows];
    };
public:
    CohortGreedyPrefix() {
        void* host{};
        void* mapped{};
#if defined(__HIPCC__)
        device::native::check(hipHostMalloc(&host, sizeof(Staging), hipHostMallocMapped | hipHostMallocCoherent),
                              "allocate cohort greedy prefixes");
#else
        device::native::check(cudaHostAlloc(&host, sizeof(Staging), cudaHostAllocMapped), "allocate cohort greedy prefixes");
#endif
        host_ = std::construct_at(static_cast<Staging*>(host));
        try {
#if defined(__HIPCC__)
            device::native::check(hipHostGetDevicePointer(&mapped, host, 0), "map cohort greedy prefixes");
#else
            device::native::check(cudaHostGetDevicePointer(&mapped, host, 0), "map cohort greedy prefixes");
#endif
        } catch (...) {
            free_host();
            throw;
        }
        device_ = static_cast<Staging*>(mapped);
    }
    ~CohortGreedyPrefix() { free_host(); }
    CohortGreedyPrefix(const CohortGreedyPrefix&) = delete;
    CohortGreedyPrefix& operator=(const CohortGreedyPrefix&) = delete;

    bool prepare(std::span<const session::SlotRows> groups, std::span<const std::uint32_t> ids,
                 std::span<const std::span<const std::uint32_t>> stops) {
        return host_->batch.pack(groups, ids, stops);
    }
    void enqueue(std::size_t lanes, const ResidentGreedy& picks, device::native::Stream stream,
                 const exec::CohortTableRow* resident = nullptr) {
        const GreedyPrefixTransform transform{&device_->batch, picks.device_picks(), device_->keep,
            resident, resident ? device_->usable : nullptr};
        device::native::check(pointwise::resident_elements(lanes, transform, stream),
                              "decide cohort greedy prefixes");
    }
    void read(std::span<std::uint32_t> keep) const { std::copy_n(host_->keep, keep.size(), keep.begin()); }
    void read_resident(std::span<const session::SlotRows> groups, std::span<const std::uint32_t> top,
                       std::span<std::uint32_t> accepted, std::span<std::uint32_t> keep,
                       std::span<std::uint32_t> usable) const {
        read(keep);
        read_usable(usable.first(groups.size()));
        restore_resident_inputs(groups, top, accepted, keep, usable);
    }

    static void restore_resident_inputs(std::span<const session::SlotRows> groups, std::span<const std::uint32_t> top,
                                        std::span<std::uint32_t> accepted, std::span<const std::uint32_t> keep,
                                        std::span<const std::uint32_t> usable) {
        std::size_t offset = 0U;
        for (std::size_t i = 0; i < groups.size(); ++i) {
            if (keep[i] == 0U || keep[i] > usable[i] || usable[i] > groups[i].rows)
                throw std::logic_error("invalid resident draft prefix");
            // Every kept draft equals the target's previous pick. Restore
            // only those inputs beyond the already-known anchor for replay.
            std::copy_n(top.data() + offset, keep[i] - 1U, accepted.data() + offset + 1U);
            offset += groups[i].rows;
        }
    }
    void read_usable(std::span<std::uint32_t> usable) const {
        std::copy_n(host_->usable, usable.size(), usable.begin());
    }
    [[nodiscard]] std::uint32_t* device_usable() const noexcept { return device_->usable; }
    [[nodiscard]] const GreedyPrefixPass& host_batch() const noexcept { return host_->batch; }
    [[nodiscard]] const GreedyPrefixPass* device_batch() const noexcept { return &device_->batch; }
    [[nodiscard]] const std::uint32_t* device_keeps() const noexcept { return device_->keep; }


private:
    void free_host() noexcept {
#if defined(__HIPCC__)
        (void)hipHostFree(host_);
#else
        (void)cudaFreeHost(host_);
#endif
    }
    Staging* host_{};
    Staging* device_{};
};

}  // namespace strix::core
