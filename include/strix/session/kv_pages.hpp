#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strix::session {

// The two contiguous page ranges of a dense visit. Their union is the
// logical position range. Rings keep every physical row on the device.
struct KvTailRows {
    unsigned device = 0;
    unsigned host = 0;
};

[[nodiscard]]
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr unsigned kv_tail_local_row(unsigned position, unsigned device_rows) noexcept {
    return position < device_rows ? position : position - device_rows;
}

// Device-neutral owner table; Page may own a backend allocation/descriptor.
// Allocation and cloning stay in backend callbacks. No byte layout, kernels or
// numerical decisions live here. All accesses are externally serialized and
// quiescent; a backend must finish readers/writers before capture or teardown.
// Callbacks must not retain mutable aliases, mutate their const source, or expose
// aliases to page subresources. A clone owns physically independent writable
// storage, not merely a copy of a descriptor pointing at the same allocation.
template<class Page> class KvPages {
public:
  using Clone = std::function<std::unique_ptr<Page>(const Page&)>;
  class Snapshot {
  public:
    [[nodiscard]] std::size_t size() const noexcept { return pages_.size(); }
    [[nodiscard]] const Page& read(std::size_t i) const { return *pages_.at(i); }
    [[nodiscard]] const void* owner(std::size_t i) const { return pages_.at(i).get(); }
  private:
    std::vector<std::shared_ptr<Page>> pages_;
    friend class KvPages;
  };

  explicit KvPages(Clone clone) : clone_(std::move(clone)) {
    if (!clone_) throw std::invalid_argument("page clone callback required");
  }
  KvPages(const Snapshot& snapshot, Clone clone) : KvPages(std::move(clone)) {
    restore(snapshot);
  }
  void restore(const Snapshot& snapshot) {
    pages_ = snapshot.pages_; // owners only; zero prefix bytes cloned
  }
  [[nodiscard]] Snapshot capture() const { return capture(pages_.size()); }
  [[nodiscard]] Snapshot capture(std::size_t count) const {
    if (count > pages_.size()) throw std::out_of_range("KV page snapshot range");
    Snapshot snapshot;
    snapshot.pages_.assign(pages_.begin(), pages_.begin() + static_cast<std::ptrdiff_t>(count));
    return snapshot;
  }
  // Fork with the same allocator (including its capacity domain).
  [[nodiscard]] KvPages fork() const { return KvPages(capture(), clone_); }
  [[nodiscard]] std::size_t size() const noexcept { return pages_.size(); }
  [[nodiscard]] const Page& read(std::size_t i) const { return *pages_.at(i); }
  [[nodiscard]] const void* owner(std::size_t i) const { return pages_.at(i).get(); }
  void clear() noexcept { pages_.clear(); }
  // Transfer exclusive ownership; no externally retained writable alias allowed.
  void append(std::unique_ptr<Page> page) {
    if (!page) throw std::invalid_argument("null page");
    pages_.emplace_back(std::move(page));
  }
  template<class... Args> void emplace(Args&&... args) {
    pages_.push_back(std::make_shared<Page>(std::forward<Args>(args)...));
  }
  // A transaction can pre-reserve a replacement before issuing a backend
  // clone. Only its private table changes; published snapshots retain owners.
  void replace(std::size_t i, std::unique_ptr<Page> page) {
    if (!page) throw std::invalid_argument("null replacement page");
    pages_.at(i) = std::move(page);
  }
  void retain(std::size_t first, std::size_t count) {
    if (first > pages_.size() || count > pages_.size() - first)
      throw std::out_of_range("KV page retention range");
    pages_.resize(first + count);
    pages_.erase(pages_.begin(), pages_.begin() + static_cast<std::ptrdiff_t>(first));
  }
  // A live snapshot ALWAYS counts as an owner, even after source/siblings die.
  // No mutable shared_ptr escapes. First write detaches exactly this page; later
  // lane-local writes reuse it until another snapshot/fork shares it again.
  // Clone/allocation failure leaves owners unchanged. A throwing writer may
  // partially modify this lane's detached page: Engine must roll back/invalidate.
  template<class Writer> void write(std::size_t i, Writer&& writer) {
    auto& page = pages_.at(i);
    if (page.use_count() != 1) {
      auto detached = clone_(*page);
      if (!detached) throw std::runtime_error("page clone failed");
      std::shared_ptr<Page> owner(std::move(detached));
      page.swap(owner);
    }
    std::forward<Writer>(writer)(*page);
  }
private:
  Clone clone_;
  std::vector<std::shared_ptr<Page>> pages_;
};

} // namespace strix::session
