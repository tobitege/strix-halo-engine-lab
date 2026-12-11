#pragma once
// HIP mirror of the paged lookup engine binding (strix/spec/lookup/paged_lookup_engine_adapter.hpp): the device images
// of a cohort (paged::hip::DeviceSlots), sized by the binding's Sizing, and the launches of one round on one stream.
// The host adapter stays the owner of the bookkeeping (it maps token pages, and it is the oracle); the device images
// equal its images byte for byte:
//
//   open / rewind / restore / prompt   upload_slot(): the host built the slot (bulk path); its token pages, index image,
//                                      page table and size are uploaded whole
//   decode round, after the verify     adapter.finish() on the host, then enqueue_commit() of the same tokens: the
//                                      append kernel writes and indexes them in order
//   decode round, before the drafter   enqueue_query() + download(): one proposal per lane at min(room, copy cap);
//                                      adapter.adopt() turns them into the round (stop ids, lane retirement)
//
// Every copy is hipMemcpyWithStream on the round's stream: it is ordered after the launches before it and returns when
// it is done, so a staging buffer is never rewritten under a queued kernel. A resident-graph binding replaces the
// staging copies with its device columns; the images and the kernels are the same.
#include "spec/lookup/device_paged_lookup_hip.hpp"
#include "strix/spec/lookup/paged_lookup_engine_adapter.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace strix::lookup::paged_engine::hip {

// Tokens one lane commits in one launch (a verify window's worth).
inline constexpr std::uint32_t kCommitStride = 16U;

struct LaneCommit {
    std::uint32_t slot = 0;
    std::span<const std::uint32_t> tokens{};  // the tokens the host adapter appended, in order (<= kCommitStride)
};

class DeviceMirror {
public:
    DeviceMirror(const Sizing& sizing, std::uint32_t slots) : sizing_(sizing), slots_(slots) {
        const std::size_t words = sizeof(std::uint32_t);
        allocate(tokens_, (std::size_t{sizing.arena_pages} << paged::kHistoryPageShift) * words);
        allocate(tables_, std::size_t{slots} * sizing.table_stride * words);
        allocate(mapped_, std::size_t{slots} * words);
        allocate(indexes_, std::size_t{slots} * sizing.index_entries * words);
        allocate(sizes_, std::size_t{slots} * words);
        allocate(lane_slot_, paged::kMaxLanes * words);
        allocate(counts_, paged::kMaxLanes * words);
        allocate(fresh_, std::size_t{paged::kMaxLanes} * kCommitStride * words);
        allocate(pending_, paged::kMaxLanes * words);
        allocate(room_, paged::kMaxLanes * words);
        allocate(proposals_, paged::kMaxLanes * sizeof(paged::Proposal));
    }
    DeviceMirror(const DeviceMirror&) = delete;
    DeviceMirror& operator=(const DeviceMirror&) = delete;
    ~DeviceMirror() {
        for (void* buffer : {tokens_, tables_, mapped_, indexes_, sizes_, lane_slot_, counts_, fresh_, pending_, room_,
                 proposals_})
            if (buffer != nullptr) static_cast<void>(hipFree(buffer));
    }

    // First allocation or clear error of the constructor (hipSuccess: the mirror is usable).
    [[nodiscard]] hipError_t status() const noexcept { return status_; }
    [[nodiscard]] paged::hip::DeviceSlots device() const noexcept {
        return {words(tokens_), words(tables_), words(mapped_), words(indexes_), words(sizes_), sizing_.table_stride,
                sizing_.sets_log2};
    }

    // The host images of one open slot, whole.
    [[nodiscard]] hipError_t upload_slot(const PagedLookupEngineAdapter& adapter, std::uint32_t slot, hipStream_t stream) {
        if (slot >= slots_) return hipErrorInvalidValue;
        const paged::Slot& host = adapter.host(slot);
        if (const hipError_t error = upload_table(host, slot, stream); error != hipSuccess) return error;
        const auto table = host.page_table();
        for (std::size_t page = 0; page < table.size(); ++page) {
            const std::size_t at = std::size_t{table[page]} << paged::kHistoryPageShift;
            if (const hipError_t error = copy_in(words(tokens_) + at, adapter.arena().data() + at, paged::kHistoryPageTokens, stream);
                error != hipSuccess)
                return error;
        }
        if (const hipError_t error = copy_in(words(indexes_) + std::size_t{slot} * sizing_.index_entries, host.index().data(),
                sizing_.index_entries, stream);
            error != hipSuccess)
            return error;
        const std::uint32_t size = host.size();
        return copy_in(words(sizes_) + slot, &size, 1U, stream);
    }

    // The tokens the host adapter committed this round, per lane (distinct slots). The page tables of the named slots
    // are uploaded first: the host mapped any page the tokens need.
    [[nodiscard]] hipError_t enqueue_commit(const PagedLookupEngineAdapter& adapter, std::span<const LaneCommit> lanes,
        hipStream_t stream) {
        if (lanes.empty()) return hipSuccess;
        if (lanes.size() > paged::kMaxLanes) return hipErrorInvalidValue;
        stage_slot_.assign(lanes.size(), 0U);
        stage_count_.assign(lanes.size(), 0U);
        stage_fresh_.assign(lanes.size() * kCommitStride, 0U);
        for (std::size_t lane = 0; lane < lanes.size(); ++lane) {
            if (lanes[lane].slot >= slots_ || lanes[lane].tokens.size() > kCommitStride) return hipErrorInvalidValue;
            stage_slot_[lane] = lanes[lane].slot;
            stage_count_[lane] = static_cast<std::uint32_t>(lanes[lane].tokens.size());
            for (std::size_t i = 0; i < lanes[lane].tokens.size(); ++i)
                stage_fresh_[lane * kCommitStride + i] = lanes[lane].tokens[i];
            if (const hipError_t error = upload_table(adapter.host(lanes[lane].slot), lanes[lane].slot, stream);
                error != hipSuccess)
                return error;
        }
        if (const hipError_t error = copy_in(words(lane_slot_), stage_slot_.data(), lanes.size(), stream); error != hipSuccess) return error;
        if (const hipError_t error = copy_in(words(counts_), stage_count_.data(), lanes.size(), stream); error != hipSuccess) return error;
        if (const hipError_t error = copy_in(words(fresh_), stage_fresh_.data(), stage_fresh_.size(), stream); error != hipSuccess) return error;
        const paged::hip::AppendArgs args{device(), words(lane_slot_), words(fresh_), words(counts_), kCommitStride};
        return paged::hip::enqueue_append(args, static_cast<std::uint32_t>(lanes.size()), stream);
    }

    // The lookup query of a round: lanes name distinct slots; the proposals stay on the device until download().
    [[nodiscard]] hipError_t enqueue_query(std::span<const Lane> lanes, hipStream_t stream) {
        queried_ = 0U;
        if (lanes.empty()) return hipSuccess;
        if (lanes.size() > paged::kMaxLanes) return hipErrorInvalidValue;
        stage_slot_.assign(lanes.size(), 0U);
        stage_pending_.assign(lanes.size(), 0U);
        stage_room_.assign(lanes.size(), 0U);
        for (std::size_t lane = 0; lane < lanes.size(); ++lane) {
            if (lanes[lane].slot >= slots_) return hipErrorInvalidValue;
            stage_slot_[lane] = lanes[lane].slot;
            stage_pending_[lane] = lanes[lane].pending;
            stage_room_[lane] = lanes[lane].room;
        }
        if (const hipError_t error = copy_in(words(lane_slot_), stage_slot_.data(), lanes.size(), stream); error != hipSuccess) return error;
        if (const hipError_t error = copy_in(words(pending_), stage_pending_.data(), lanes.size(), stream); error != hipSuccess) return error;
        if (const hipError_t error = copy_in(words(room_), stage_room_.data(), lanes.size(), stream); error != hipSuccess) return error;
        const paged::hip::QueryArgs args{device(), words(lane_slot_), words(pending_), words(room_),
            static_cast<paged::Proposal*>(proposals_), static_cast<std::uint32_t>(lanes.size())};
        const hipError_t error = paged::hip::enqueue_query(args, stream);
        if (error == hipSuccess) queried_ = static_cast<std::uint32_t>(lanes.size());
        return error;
    }
    // The proposals of the last query (waits for it on `stream`).
    [[nodiscard]] hipError_t download(std::span<paged::Proposal> proposals, hipStream_t stream) {
        if (proposals.size() != queried_) return hipErrorInvalidValue;
        if (queried_ == 0U) return hipSuccess;
        return hipMemcpyWithStream(proposals.data(), proposals_, proposals.size_bytes(), hipMemcpyDeviceToHost, stream);
    }

    // Raw device images for a byte comparison with the host (fixtures).
    [[nodiscard]] const std::uint32_t* device_tokens() const noexcept { return words(tokens_); }
    [[nodiscard]] const std::uint32_t* device_indexes() const noexcept { return words(indexes_); }
    [[nodiscard]] const std::uint32_t* device_sizes() const noexcept { return words(sizes_); }

private:
    static std::uint32_t* words(void* buffer) noexcept { return static_cast<std::uint32_t*>(buffer); }
    void allocate(void*& buffer, std::size_t bytes) {
        if (status_ != hipSuccess) return;
        const std::size_t size = bytes != 0U ? bytes : sizeof(std::uint32_t);
        status_ = hipMalloc(&buffer, size);
        if (status_ == hipSuccess) status_ = hipMemset(buffer, 0, size);
    }
    static hipError_t copy_in(std::uint32_t* device, const std::uint32_t* host, std::size_t count, hipStream_t stream) {
        if (count == 0U) return hipSuccess;
        return hipMemcpyWithStream(device, host, count * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream);
    }
    hipError_t upload_table(const paged::Slot& host, std::uint32_t slot, hipStream_t stream) {
        const auto table = host.page_table();
        if (table.size() > sizing_.table_stride) return hipErrorInvalidValue;
        if (const hipError_t error = copy_in(words(tables_) + std::size_t{slot} * sizing_.table_stride, table.data(),
                table.size(), stream);
            error != hipSuccess)
            return error;
        const auto mapped = static_cast<std::uint32_t>(table.size());
        return copy_in(words(mapped_) + slot, &mapped, 1U, stream);
    }

    Sizing sizing_;
    std::uint32_t slots_ = 0, queried_ = 0;
    hipError_t status_ = hipSuccess;
    void* tokens_ = nullptr;
    void* tables_ = nullptr;
    void* mapped_ = nullptr;
    void* indexes_ = nullptr;
    void* sizes_ = nullptr;
    void* lane_slot_ = nullptr;
    void* counts_ = nullptr;
    void* fresh_ = nullptr;
    void* pending_ = nullptr;
    void* room_ = nullptr;
    void* proposals_ = nullptr;
    std::vector<std::uint32_t> stage_slot_, stage_count_, stage_fresh_, stage_pending_, stage_room_;
};

}  // namespace strix::lookup::paged_engine::hip
