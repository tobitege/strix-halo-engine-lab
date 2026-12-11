#pragma once

#include "strix/kv_storage.hpp"
#include "strix/session/kv_capacity.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace strix::session {

// Each physical page covers page_rows consecutive rows in every section of
// both operands. The allocation is charged once, including tail and padding.
struct ResidentKvSlabLayout {
    kv::PlaneLayout plane;
    std::uint32_t page_rows;
    std::uint32_t pages;
    std::uint64_t value_offset;
    std::uint64_t bytes;

    // The directory must be in the same address space as the resulting
    // operand views. A pinned table owns the physical pages during use.
    void bind_read(lowprec::KvQReadArgs& read, const void* allocation, const std::uint32_t* directory,
                   std::uint64_t first_page, std::size_t page_count) const noexcept {
        const auto* base = static_cast<const std::uint8_t*>(allocation);
        read.k = plane.view(base);
        read.v = plane.view(base ? base + value_offset : nullptr);
        read.kv_heads = plane.shape.kv_heads;
        read.head_dim = plane.shape.head_dim;
        read.value_dim = plane.shape.head_dim;
        read.selection.map = nullptr;
        read.selection.pages = directory;
        read.selection.physical_rows = plane.rows;
        read.selection.page_rows = page_rows;
        read.selection.first_page = first_page;
        read.selection.page_count = page_count;
    }
};

// The committed window stays resident while a full chunk is staged. Whole
// pages are charged, including a replacement tail until the append retires.
[[nodiscard]] constexpr std::uint64_t resident_kv_visit_page_bound(
    std::uint64_t context, std::uint64_t window, std::uint32_t max_chunk, std::uint32_t page_rows) noexcept {
    if (context == 0U || page_rows == 0U || max_chunk == 0U || max_chunk > context) return 0U;
    const auto dense = 1U + (context - 1U) / page_rows;
    const auto committed = window == 0U || window > context - max_chunk ? context - max_chunk : window;
    const auto touched = committed + max_chunk;
    // Any alignment of an interval of length n touches at most
    // floor((n - 2) / page_rows) + 2 pages when n > 1.
    const auto live = touched <= 1U ? touched : (touched - 2U) / page_rows + 2U;
    const auto pages = std::min(dense, live);
    return page_rows == 1U || context == 1U ? pages : pages + 1U;
}

[[nodiscard]] constexpr std::optional<ResidentKvSlabLayout> resident_kv_slab_layout(
    kv::Form form, kv::Shape shape, std::uint32_t page_rows, std::uint32_t pages) noexcept {
    if (page_rows == 0U || pages == 0U || pages > UINT32_MAX / page_rows) return std::nullopt;
    const auto plane = kv::plane_layout(form, shape, pages * page_rows);
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    constexpr auto alignment = alignof(float);
    if (!plane || plane->bytes > (limit - (alignment - 1U)) / 2U) return std::nullopt;
    const auto value_offset = (plane->bytes + alignment - 1U) / alignment * alignment;
    return ResidentKvSlabLayout{*plane, page_rows, pages, value_offset, value_offset + plane->bytes};
}

class ResidentKvPool {
    struct State {
        State(KvCapacity::Credit extent, std::shared_ptr<const void> allocation, std::uint32_t pages)
            : credit(std::move(extent)), slab(std::move(allocation)) {
            free.reserve(pages);
            for (std::uint32_t i = pages; i != 0U; --i) free.push_back(i - 1U);
        }
        KvCapacity::Credit credit;
        std::shared_ptr<const void> slab;
        std::mutex mutex;
        std::vector<std::uint32_t> free;
        std::size_t high_water = 0;
    };

public:
    using Allocate = std::function<std::shared_ptr<const void>(const ResidentKvSlabLayout&)>;
    class Page {
    public:
        Page(const Page&) = delete;
        Page& operator=(const Page&) = delete;
        ~Page() {
            if (id_ != UINT32_MAX) {
                std::lock_guard lock(state_->mutex);
                state_->free.push_back(id_);
            }
        }
        [[nodiscard]] std::uint32_t id() const noexcept { return id_; }
    private:
        friend class ResidentKvPool;
        explicit Page(std::shared_ptr<State> state) : state_(std::move(state)) {}
        std::shared_ptr<State> state_;
        std::uint32_t id_ = UINT32_MAX;
    };

    ResidentKvPool(KvCapacity& capacity, ResidentKvSlabLayout layout, const Allocate& allocate) : layout_(layout) {
        const auto expected = resident_kv_slab_layout(layout.plane.form, layout.plane.shape,
                                                      layout.page_rows, layout.pages);
        if (!allocate || !expected || layout.bytes != expected->bytes || layout.value_offset != expected->value_offset)
            throw std::invalid_argument("invalid resident KV slab");
        layout_ = *expected;
        auto credit = capacity.reserve_bytes(layout_.bytes);
        if (!credit) throw std::length_error("resident KV slab exceeds capacity");
        auto slab = allocate(layout_);
        if (!slab) throw std::runtime_error("resident KV slab allocation failed");
        state_ = std::make_shared<State>(std::move(credit), std::move(slab), layout_.pages);
    }

    [[nodiscard]] const ResidentKvSlabLayout& layout() const noexcept { return layout_; }
    [[nodiscard]] const void* data() const noexcept { return state_->slab.get(); }
    [[nodiscard]] const void* domain() const noexcept { return state_.get(); }
    [[nodiscard]] std::size_t used_pages() const {
        std::lock_guard lock(state_->mutex);
        return layout_.pages - state_->free.size();
    }
    [[nodiscard]] std::size_t high_water() const {
        std::lock_guard lock(state_->mutex);
        return state_->high_water;
    }

    using Batch = std::vector<std::unique_ptr<Page>>;
    // Reserve the entire append, including an independent writable tail for
    // any in-page update. Empty optional is backpressure.
    [[nodiscard]] std::optional<Batch> acquire(std::uint32_t count) const {
        std::lock_guard lock(state_->mutex);
        if (count > state_->free.size()) return std::nullopt;
        Batch batch;
        batch.reserve(count);
        for (std::uint32_t i = 0; i < count; ++i) batch.emplace_back(new Page(state_));
        for (const auto& page : batch) {
            page->id_ = state_->free.back();
            state_->free.pop_back();
        }
        state_->high_water = std::max(state_->high_water, layout_.pages - state_->free.size());
        return std::optional<Batch>{std::move(batch)};
    }

private:
    ResidentKvSlabLayout layout_;
    std::shared_ptr<State> state_;
};

// One visit of an externally serialized session. Enqueue readers/writers
// against a pinned Table and retain that pin until stream completion.
// Distinct visits/slots may share the same concurrent physical pool.
class ResidentKvVisit {
    using Pages = KvPages<ResidentKvPool::Page>;

public:
    struct Table {
        Pages::Snapshot owners;
        std::uint64_t first_page = 0;
        std::uint64_t end = 0;

        void copy_ids(std::span<std::uint32_t> ids) const {
            if (ids.size() < owners.size()) throw std::length_error("resident KV directory too small");
            for (std::size_t i = 0; i < owners.size(); ++i) ids[i] = owners.read(i).id();
            std::fill(ids.subspan(owners.size()).begin(), ids.end(), UINT32_MAX);
        }
    };

    struct Snapshot {
        Table table;
        const void* domain;
        std::uint64_t context, window;
        kv::Role role;
        std::uint32_t visit;
        std::uint64_t arithmetic_identity;
    };
    struct TailCopy {
        std::uint32_t source, destination;
    };

    ResidentKvVisit(ResidentKvPool pool, std::uint64_t context, std::uint64_t window, std::uint32_t max_chunk,
                    kv::Role role = kv::Role::target, std::uint32_t visit = 0, std::uint64_t arithmetic_identity = 0)
        : pool_(std::move(pool)), context_(context), window_(window), max_chunk_(max_chunk), role_(role),
          visit_(visit), arithmetic_identity_(arithmetic_identity), committed_(no_clone) {
        if (context == 0U || max_chunk == 0U || max_chunk > context)
            throw std::invalid_argument("invalid resident KV visit");
    }

    [[nodiscard]] Table snapshot() const { return {committed_.capture(), first_page_, end_}; }
    [[nodiscard]] Snapshot capture() const {
        return {snapshot(), pool_.domain(), context_, window_, role_, visit_, arithmetic_identity_};
    }

    void restore(const Snapshot& saved) {
        if (pending_ || saved.domain != pool_.domain() || saved.context != context_ ||
            saved.window != window_ || saved.role != role_ || saved.visit != visit_ ||
            saved.arithmetic_identity != arithmetic_identity_ || saved.table.end > context_)
            throw std::invalid_argument("incompatible resident KV checkpoint");
        committed_ = Pages(saved.table.owners, no_clone);
        first_page_ = saved.table.first_page;
        end_ = saved.table.end;
    }
    [[nodiscard]] Table staged() const {
        if (!pending_) throw std::logic_error("no staged KV append");
        return {pending_->capture(), first_page_, end_ + staged_rows_};
    }

    // Stage allocates all pages and updates only the private table. The
    // backend orders tail_copy() before writes to that table. It keeps both
    // table pins alive until all enqueued operations (including abort) retire.
    [[nodiscard]] bool stage(std::uint32_t count, std::uint32_t lookahead = 0U) {
        if (pending_ || count == 0U || count > max_chunk_ || count > context_ - end_)
            throw std::invalid_argument("invalid resident KV append");
        const auto rows = pool_.layout().page_rows;
        const auto first = end_ / rows;
        const auto last = (end_ + count - 1U) / rows;
        const auto next_end = end_ + count;
        const auto reserved_end = next_end + std::min<std::uint64_t>(lookahead, context_ - next_end);
        const auto reserved_last = (reserved_end - 1U) / rows;
        const auto written_pages = static_cast<std::size_t>(last - first + 1U);
        // A credit covers both the writable table and the lookahead before
        // modifying either. A failed stage can be retried on the same frontier.
        const auto reserved_pages = reserved_last - first + 1U;
        if (reserved_pages > pool_.layout().pages) return false;
        auto allocated = pool_.acquire(static_cast<std::uint32_t>(reserved_pages));
        if (!allocated) return false;
        auto next = committed_.fork();
        const auto tail = static_cast<std::size_t>(first - first_page_);
        for (std::size_t i = 0; i < written_pages; ++i)
            if (i == 0U && end_ % rows != 0U) next.replace(tail, std::move((*allocated)[i]));
            else next.append(std::move((*allocated)[i]));
        pending_.emplace(std::move(next));
        allocated->erase(allocated->begin(), allocated->begin() + static_cast<std::ptrdiff_t>(written_pages));
        lookahead_ = std::move(*allocated);
        staged_rows_ = count;
        return true;
    }

    [[nodiscard]] std::optional<TailCopy> tail_copy() const {
        if (!pending_ || end_ % pool_.layout().page_rows == 0U) return std::nullopt;
        const auto tail = committed_.size() - 1U;
        return TailCopy{committed_.read(tail).id(), pending_->read(tail).id()};
    }

    void commit(std::uint32_t keep) {
        if (!pending_ || keep > staged_rows_) throw std::invalid_argument("invalid resident KV commit");
        if (keep != 0U) {
            const auto rows = pool_.layout().page_rows;
            const auto end = end_ + keep;
            const auto first_visible = window_ != 0U && end > window_ ? end - window_ : 0U;
            const auto first = first_visible / rows;
            const auto last = (end - 1U) / rows;
            pending_->retain(static_cast<std::size_t>(first - first_page_),
                             static_cast<std::size_t>(last - first + 1U));
            committed_ = std::move(*pending_);
            first_page_ = first;
            end_ = end;
        }
        pending_.reset();
        lookahead_.clear();
        staged_rows_ = 0U;
    }

private:
    static std::unique_ptr<ResidentKvPool::Page> no_clone(const ResidentKvPool::Page&) {
        throw std::logic_error("resident KV detaches through stage");
    }
    ResidentKvPool pool_;
    std::uint64_t context_, window_, first_page_ = 0, end_ = 0;
    std::uint32_t max_chunk_, staged_rows_ = 0;
    kv::Role role_;
    std::uint32_t visit_;
    std::uint64_t arithmetic_identity_;
    Pages committed_;
    std::optional<Pages> pending_;
    ResidentKvPool::Batch lookahead_;
};

} // namespace strix::session
