#pragma once

#include "strix/dist/transport.hpp"
#include "strix/pair/layer_pipeline.hpp"
#include "strix/pair/lockstep.hpp"
#include "strix/session/slot_book.hpp"

#include <utility>

namespace strix::pair::layers {

// Layer-split payloads inside a replicated cohort call. The cohort protocol
// already establishes the row order and geometry. Transfers preserve every
// input byte and reuse the layer pipeline's bounded, verified bulk framing.
class CohortLayers {
public:
    explicit CohortLayers(dist::Transport& transport)
        : CohortLayers(link_of(transport), transport.verifies_delivery()) {}

    CohortLayers(Link link, bool verifies_delivery)
        : link_(std::move(link)), verifies_delivery_(verifies_delivery) {}

    void send(std::span<const std::byte> bytes) {
        if (verifies_delivery_) {
            send_chunked(link_, bytes);
            return;
        }
        const std::uint64_t header[5] = {kMagic, ++message_, bytes.size(), checksum(bytes), 0};
        (void)send_verified(link_, header, bytes, link_chunk_bytes);
    }

    // A send does not wait for the peer's acknowledgement (the transport verifies delivery), so a second payload may
    // be sent while the peer's reply to the first is still unread (the cross-cohort rotation of strix/pair/lane_overlap.hpp).
    [[nodiscard]] bool one_way() const noexcept { return verifies_delivery_; }

    void receive(std::span<std::byte> bytes) {
        if (verifies_delivery_) {
            receive_chunked(link_, bytes);
            return;
        }
        const auto message = ++message_;
        std::uint64_t header[5]{};
        (void)receive_verified(link_, header, staging_, kMagic, checksum, link_chunk_bytes, "cohort layer seam",
                               [&](const auto& h) {
                                   if (h[1] != message || h[2] != bytes.size())
                                       throw ProtocolError("cohort layer seam: unexpected round or size");
                               });
        std::ranges::copy(staging_, bytes.begin());
    }

    // The first stage exports the residual. The final stage returns the
    // packed picks, and sends raw logits only when the scheduler asks.
    template <class Forward, class Export, class Import>
    void forward(bool head, std::span<float> hidden, std::span<std::uint32_t> picks,
                 Forward&& run, Export&& save, Import&& load) {
        if (!head) {
            run();
            save(hidden.data());
            send(std::as_bytes(hidden));
            receive(std::as_writable_bytes(picks));
        } else {
            receive(std::as_writable_bytes(hidden));
            load(hidden.data());
            run();
            send(std::as_bytes(picks));
        }
    }

    // A lone prompt piece that a stage runs unit by unit over its layer range (prompt windows): `run` moves each unit's
    // rows itself through send / receive (in unit order: the first stage sends after a unit, the head stage receives
    // before it), so the head stage's unit k overlaps the first stage's unit k + 1 on a one-way link. The packed picks
    // then return as in forward().
    template <class Run>
    void forward_units(bool head, std::span<std::uint32_t> picks, Run&& run) {
        run();
        if (!head) receive(std::as_writable_bytes(picks));
        else send(std::as_bytes(picks));
    }
    template <class Read>
    void read_scores(bool head, std::span<float> scores, Read&& read) {
        if (head) {
            read();
            send(std::as_bytes(scores));
        } else {
            receive(std::as_writable_bytes(scores));
        }
    }

private:
    static constexpr std::uint64_t kMagic = 0x434f484f52544c59ULL;
    static std::uint32_t checksum(std::span<const std::byte> bytes) {
        SeamCrc crc;
        crc.update(bytes);
        return crc.value();
    }

    Link link_;
    bool verifies_delivery_;
    std::uint64_t message_ = 0;
    std::vector<std::byte> staging_;
};

// Plan one eager row per live sequence in wire order. Both stages use the
// same layout and validate it before touching resident lane state. The caller
// supplies its protocol's live frontier, which may also include solo advances.
class LayerDecodeRound {
public:
    LayerDecodeRound(std::uint32_t slots, std::uint32_t context) {
        book_.configure(slots, context, slots);
        extents_.reserve(slots);
    }

    template <class Frontier>
    std::span<const session::SlotBook::Group> plan(std::span<const std::uint32_t> lanes, Frontier&& frontier) {
        if (lanes.size() < 2U || lanes.size() > book_.slots())
            throw std::invalid_argument("cohort layer seam: invalid decode round width");
        extents_.clear();
        for (const auto lane : lanes) {
            if (lane >= book_.slots()) throw std::invalid_argument("cohort layer seam: invalid decode lane");
            book_.set_committed(lane, frontier(lane));
            extents_.push_back({lane, 1U});
        }
        return book_.plan(extents_);
    }

private:
    session::SlotBook book_;
    std::vector<session::SlotRows> extents_;
};

}  // namespace strix::pair::layers
