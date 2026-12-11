#include "strix/residency/async_refill.hpp"

#include <algorithm>
#include <stdexcept>

namespace strix::residency {

AsyncRefill::~AsyncRefill() { device_.drain(); }

bool AsyncRefill::reserved(const Move& move) const {
    return std::ranges::any_of(batches_, [&](const auto& batch) {
        return std::ranges::any_of(batch.moves, [&](const auto& staged) {
            const auto& other = staged.move;
            return other.layer == move.layer &&
                   (other.slot == move.slot || other.expert == move.expert ||
                    other.evict == move.expert || other.expert == move.evict);
        });
    });
}

void AsyncRefill::submit(std::span<const Move> moves,
                         std::span<const std::uint64_t> layer_bytes, const Source& source) {
    for (const auto& move : moves) {
        if (move.layer >= layer_bytes.size() || layer_bytes[move.layer] == 0)
            throw std::invalid_argument("invalid expert promotion size");
    }
    std::size_t next = 0;
    for (std::size_t i = 0; i < batches_.size() && next < moves.size(); ++i) {
        auto& batch = batches_[i];
        if (!batch.moves.empty()) continue;
        const auto buffer = device_.host_buffer(i);
        try {
            for (; next < moves.size(); ++next) {
                const auto& move = moves[next];
                const auto bytes = layer_bytes[move.layer];
                if (bytes > buffer.size() || reserved(move)) continue;
                if (bytes > buffer.size() - batch.bytes) break;
                const auto count = static_cast<std::size_t>(bytes);
                if (!source(move, buffer.subspan(batch.bytes, count))) continue;
                batch.moves.push_back({move, batch.bytes, count});
                batch.bytes += count;
            }
        } catch (...) {
            batch = {};
            throw;
        }
        if (batch.moves.empty()) continue;
        try {
            device_.upload(i, batch.bytes);
            stats_.submitted_bytes += batch.bytes;
        } catch (...) {
            // The backend may have queued part of this upload before it threw.
            // Drain all uploads before making their buffers reusable.
            device_.drain();
            ++stats_.failed_batches;
            batch = {};
            throw;
        }
    }
}

void AsyncRefill::poll(bool consumers_retired, const Publish& publish) {
    for (std::size_t i = 0; i < batches_.size(); ++i) {
        auto& batch = batches_[i];
        if (batch.moves.empty()) continue;
        const auto completion = device_.query(i);
        if (completion == CopyState::copying) continue;
        if (batch.cancelled) {
            ++stats_.cancelled_batches;
        } else if (completion == CopyState::failed) {
            ++stats_.failed_batches;
        } else {
            if (!consumers_retired) continue;
            publish(i, batch.moves);
            stats_.published_bytes += batch.bytes;
        }
        batch = {};
    }
}

void AsyncRefill::cancel() noexcept {
    for (auto& batch : batches_)
        if (!batch.moves.empty()) batch.cancelled = true;
}

}  // namespace strix::residency
