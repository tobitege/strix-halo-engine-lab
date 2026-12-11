#pragma once

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <list>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace strix::serve {

// Owns suspended model workers within a configured RAM budget. The model router
// serializes these operations with admission, suspend and restore. Worker
// destruction must dispose of the suspended process and its backing state.
template <class Worker>
class ParkedModels {
public:
    explicit ParkedModels(std::uint64_t budget_bytes = 0, std::uint64_t reserve_bytes = 0)
        : budget_(budget_bytes), reserve_(reserve_bytes) {}
    ParkedModels(const ParkedModels&) = delete;
    ParkedModels& operator=(const ParkedModels&) = delete;

    // Check before paying the suspend copy. Memory availability may change
    // during suspend, so store checks the actual charge and available RAM again.
    [[nodiscard]] bool can_suspend(std::uint64_t estimated_bytes,
                                   std::optional<std::uint64_t> free_before) const noexcept {
        return estimated_bytes && estimated_bytes <= budget_ && free_before &&
               *free_before >= reserve_ && estimated_bytes <= *free_before - reserve_;
    }

    // Takes ownership only on success. On failure the caller still owns its
    // worker and can retry, restore it, or terminate it.
    bool store(std::string key, std::unique_ptr<Worker>& worker, std::uint64_t bytes,
               std::optional<std::uint64_t> free_after) {
        if (key.empty() || !worker || !bytes || bytes > budget_ || !free_after || *free_after < reserve_)
            return false;
        const auto existing = find(key);
        entries_.push_front({std::move(key), nullptr, bytes});
        entries_.front().worker = std::move(worker);
        if (existing != entries_.end()) remove(existing);
        while (retained_ > budget_ - bytes) remove(std::prev(entries_.end()));
        retained_ += bytes;
        return true;
    }

    [[nodiscard]] std::unique_ptr<Worker> take(std::string_view key) noexcept {
        const auto found = find(key);
        if (found == entries_.end()) return {};
        auto worker = std::move(found->worker);
        remove(found);
        return worker;
    }

    // Probe again after each eviction. Charges describe ownership and can
    // differ from the bytes the OS reports as immediately available.
    template <class Probe>
    std::size_t reclaim(Probe&& available) {
        std::size_t evicted = 0;
        while (!entries_.empty()) {
            const auto free = available();
            if (!free || *free >= reserve_) break;
            remove(std::prev(entries_.end()));
            ++evicted;
        }
        return evicted;
    }

    [[nodiscard]] std::uint64_t retained_bytes() const noexcept { return retained_; }
    [[nodiscard]] std::size_t size() const noexcept { return entries_.size(); }

private:
    struct Entry {
        std::string key;
        std::unique_ptr<Worker> worker;
        std::uint64_t bytes;
    };
    using Iterator = typename std::list<Entry>::iterator;

    Iterator find(std::string_view key) noexcept {
        for (auto item = entries_.begin(); item != entries_.end(); ++item)
            if (item->key == key) return item;
        return entries_.end();
    }
    void remove(Iterator item) noexcept {
        retained_ -= item->bytes;
        entries_.erase(item);
    }

    std::list<Entry> entries_;
    const std::uint64_t budget_, reserve_;
    std::uint64_t retained_ = 0;
};

}  // namespace strix::serve
