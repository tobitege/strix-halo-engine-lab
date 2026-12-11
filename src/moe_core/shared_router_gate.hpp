#pragma once

#include <algorithm>
#include <atomic>
#include <functional>
#include <memory>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <unordered_map>
#include <vector>

namespace strix::moe_core {
// Only the scalar gate row is resident. The router keeps reading its
// selected coefficient storage (F32 original or registered BF16 copy).
struct SharedRouterGateLayout {
    std::uint64_t bytes = 0;

    static constexpr SharedRouterGateLayout make(std::uint64_t hidden) noexcept {
        if (!hidden || hidden > UINT32_MAX) return {};
        return {hidden * sizeof(float)};
    }
};

// The multi-row (verify window) form of the same extra row. Each row's sigmoid
// goes to the F32 slot after that row's top-k weights; the router kernel's last
// blocks take one row each, and the shared-expert rows epilogue reads the slot
// instead of the scalar gate dot of its activation launch.
struct SharedRouterGateRows {
    // Router forms that stage every row's activations in LDS and have a consumer: the one-row
    // decode and the four-row window (two-row windows keep their own scalar gate; eight rows
    // are not staged).
    static constexpr bool admits_rows(std::uint32_t rows) noexcept {
        return rows == 1U || rows == 4U;
    }
    static constexpr std::uint64_t slot_offset(std::uint32_t top_k) noexcept {
        return std::uint64_t{top_k} * sizeof(float);
    }
    // The buffer plan reserves exactly one float after the weights (logical_rows 1).
    static constexpr bool admits_route_bytes(std::uint64_t route_weight_bytes, std::uint32_t top_k) noexcept {
        return top_k != 0U && route_weight_bytes == slot_offset(top_k) + sizeof(float);
    }
    // First row block b of a grid of g blocks computes; later rows step by g. Returns
    // >= rows when the block computes none.
    static constexpr std::uint32_t block_row(std::uint32_t grid, std::uint32_t block) noexcept {
        return grid - 1U - block;
    }
    // A row's record is consumed only by the shared-expert step right after its
    // router, on the same hidden row and behind the router's stream.
    template <typename Record>
    static constexpr bool consumes(const Record* record, std::uintptr_t hidden, std::uint32_t step,
        const void* stream) noexcept {
        return record && record->gate && record->hidden == hidden && record->route_step + 1U == step &&
            record->stream == stream;
    }
};

// Gate rows of one resident owner, bound to the route launchers of the load that built them. The launcher
// configuration carries the binding from registration on (before the model is mapped); the owner publishes its rows
// into it once, after its rows are resident and before the first launch. A reload builds new launchers with a new
// binding, so two loads never answer for each other and no process-wide index exists. The table is immutable after
// publication (lookups take no lock), and the binding keeps the owner, and so its device rows, alive while any
// launcher holds it.
class SharedRouterGateBinding {
public:
    struct Row {
        const void* router = nullptr;  // original router tensor address the launcher sees
        const float* gate = nullptr;   // F32 scalar gate row of the owner
        std::uint32_t hidden = 0;      // row width
    };

    // False (nothing published) when already published, or for an empty row, a null owner or a router listed twice.
    bool publish(std::shared_ptr<const void> owner, std::vector<Row> rows) {
        if (!owner || published_.load(std::memory_order_acquire)) return false;
        for (const auto& row : rows)
            if (!row.router || !row.gate || !row.hidden) return false;
        std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return std::less<>{}(a.router, b.router); });
        if (std::adjacent_find(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.router == b.router; }) !=
            rows.end())
            return false;
        auto table = std::make_unique<Table>(Table{std::move(owner), std::move(rows)});
        const Table* expected = nullptr;
        if (!published_.compare_exchange_strong(expected, table.get(), std::memory_order_acq_rel)) return false;
        table_ = std::move(table);
        return true;
    }

    // The row of `router` at width `hidden`, or nullptr (unpublished, unknown router or another width).
    [[nodiscard]] const float* find(const void* router, std::uint32_t hidden) const noexcept {
        const Table* table = published_.load(std::memory_order_acquire);
        if (!table) return nullptr;
        const auto it = std::lower_bound(table->rows.begin(), table->rows.end(), router,
            [](const Row& row, const void* key) { return std::less<>{}(row.router, key); });
        return it != table->rows.end() && it->router == router && it->hidden == hidden ? it->gate : nullptr;
    }

    [[nodiscard]] std::size_t size() const noexcept {
        const Table* table = published_.load(std::memory_order_acquire);
        return table ? table->rows.size() : 0U;
    }

private:
    struct Table {
        std::shared_ptr<const void> owner;
        std::vector<Row> rows;  // sorted by router address
    };
    std::atomic<const Table*> published_{nullptr};
    std::unique_ptr<const Table> table_;
};
}
