// Prefill/decode hand-off as a state machine (include/strix/pair/prefill_decode.hpp): layer-ordered frames that
// travel while the window still computes, the landing lease, cancellation on either side and the outcome of a lost
// final acknowledgement. Host only: two threads over a loopback transport.

#include "strix/pair/prefill_decode.hpp"
#include "strix/pair/state_decls.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <thread>

namespace {
namespace pd = strix::pair::prefill_decode;
namespace state = strix::pair::state;
using namespace std::chrono_literals;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Mailboxes {
    std::mutex mutex;
    std::condition_variable cv;
    std::array<std::vector<std::byte>, 2> queue;
    bool closed = false;
};

// One end of an ordered duplex byte link. `drop_send` (1-based, counted over sends of `drop_size` bytes) fails that
// send, as a link that dies under it.
class End final : public strix::dist::Transport {
public:
    End(Mailboxes& boxes, std::size_t rank, std::size_t drop_size = 0, std::size_t drop_send = 0)
        : boxes_(boxes), rank_(rank), drop_size_(drop_size), drop_send_(drop_send) {}
    void send(std::span<const std::byte> bytes) override {
        if (drop_send_ != 0U && bytes.size() == drop_size_ && ++sized_sends_ == drop_send_)
            throw std::runtime_error("loopback: injected link failure");
        std::unique_lock lock(boxes_.mutex);
        auto& pending = boxes_.queue[rank_];
        boxes_.cv.wait(lock, [&] { return boxes_.closed || pending.empty(); });
        require(!boxes_.closed, "loopback closed during send");
        pending.assign(bytes.begin(), bytes.end());
        boxes_.cv.notify_all();
    }
    void receive(std::span<std::byte> bytes) override {
        std::unique_lock lock(boxes_.mutex);
        auto& pending = boxes_.queue[1U - rank_];
        boxes_.cv.wait(lock, [&] { return boxes_.closed || !pending.empty(); });
        require(!boxes_.closed && pending.size() == bytes.size(), "loopback closed or message size mismatch");
        std::ranges::copy(pending, bytes.begin());
        pending.clear();
        boxes_.cv.notify_all();
    }
    void exchange(std::span<const std::byte> out, std::span<std::byte> in) override { send(out); receive(in); }
    [[nodiscard]] std::string name() const override { return "loopback"; }
    [[nodiscard]] bool supports_peer_abort() const noexcept override { return true; }
    void abort(const std::string&) noexcept override {
        std::lock_guard lock(boxes_.mutex);
        boxes_.closed = true;
        boxes_.cv.notify_all();
    }

private:
    Mailboxes& boxes_;
    std::size_t rank_;
    std::size_t drop_size_, drop_send_, sized_sends_ = 0;
};

// A five-layer hybrid: attention state on layers 1 and 3 (append-only rows), recurrent state on layers 0, 2 and 4
// (fixed size, final only after the last window).
constexpr std::array<state::Piece, 4> pieces{{
    {"kv", 0, state::Owner::stage, state::Extent::rows, 2, 2, 1, 2, 1, 0, ""},
    {"index", 1, state::Owner::shared, state::Extent::rows, 1, 2, 1, 2, 2, 0, ""},
    {"recurrent", 2, state::Owner::per_rank, state::Extent::fixed, 18, 3, 0, 2, 1, 0, ""},
    {"history", 3, state::Owner::shared, state::Extent::fixed, 5, 3, 0, 2, 1, 0, ""},
}};
constexpr state::Family hybrid{"synthetic-hybrid", "N", pieces, 1};
constexpr std::array<std::uint64_t, 3> windows{4, 8, 12};
constexpr std::array<std::size_t, 2> append_only{0, 1};
constexpr std::array<std::byte, 4> logits{std::byte{1}, std::byte{27}, std::byte{12}, std::byte{18}};
constexpr std::size_t kFrameBytes = 16;
constexpr pd::Request kRequest{42, {3, 6, 9}};

// Row pieces have their final bits once written; fixed pieces change with every window.
unsigned char native_byte(std::size_t piece, std::uint32_t layer, std::uint64_t offset, std::uint64_t frontier) {
    const auto revision = pieces[piece].extent == state::Extent::rows ? 0U : frontier;
    return static_cast<unsigned char>(1U + 17U * piece + 5U * layer + 3U * offset + revision);
}

using Image = std::map<std::pair<std::size_t, std::uint32_t>, std::vector<std::byte>>;

Image reference(bool zeroed = false) {
    Image native;
    for (std::size_t i = 0; i < pieces.size(); ++i) {
        const auto& p = pieces[i];
        for (std::uint32_t entry = 0; entry < p.layers; ++entry) {
            const auto layer = p.layer0 + entry * p.layer_stride;
            auto& data = native[{i, layer}];
            data.resize(static_cast<std::size_t>(state::piece_bytes(p, 0, windows.back())));
            if (!zeroed)
                for (std::size_t b = 0; b < data.size(); ++b) data[b] = std::byte{native_byte(i, layer, b, windows.back())};
        }
    }
    return native;
}

pd::Plan plan_in(pd::Order order) { return pd::Plan(hybrid, windows, append_only, logits.size(), kFrameBytes, order); }

// Bytes every (piece, layer) receives, whatever the frame order.
std::map<std::pair<std::size_t, std::uint32_t>, std::set<std::uint64_t>> coverage(const pd::Plan& plan) {
    std::map<std::pair<std::size_t, std::uint32_t>, std::set<std::uint64_t>> seen;
    for (const auto& frame : plan.frames())
        for (const auto& r : frame.ranges)
            for (std::uint64_t b = 0; b < r.bytes; ++b)
                require(seen[{r.piece, r.layer}].insert(r.offset + b).second, "a state byte is scheduled twice");
    return seen;
}

// Total bytes per (piece, layer): the same check for a plan too large to enumerate byte by byte.
std::map<std::pair<std::size_t, std::uint32_t>, std::uint64_t> coverage_bytes(const pd::Plan& plan) {
    std::map<std::pair<std::size_t, std::uint32_t>, std::uint64_t> total;
    for (const auto& frame : plan.frames())
        for (const auto& r : frame.ranges) total[{r.piece, r.layer}] += r.bytes;
    return total;
}

void plan_orders() {
    const auto by_piece = plan_in(pd::Order::pieces), by_layer = plan_in(pd::Order::layers);
    require(by_piece.layers() == 5 && by_layer.layers() == 5, "layer bound is one past the last state layer");
    require(by_piece.order() == pd::Order::pieces && by_layer.order() == pd::Order::layers, "order is recorded");
    require(coverage(by_piece) == coverage(by_layer), "both orders carry exactly the same state bytes");
    require(by_piece.hash() != by_layer.hash(), "the order is part of the wire identity");
    std::size_t bytes_piece = 0, bytes_layer = 0;
    for (const auto& f : by_piece.frames()) bytes_piece += f.bytes;
    for (const auto& f : by_layer.frames()) bytes_layer += f.bytes;
    require(bytes_piece == bytes_layer, "same payload");
    // 12 rows: kv 2 x 24, index 2 x 6, recurrent 3 x 18, history 3 x 5, continuation 4.
    require(bytes_layer == 48U + 12U + 54U + 15U + 4U, "payload is the native state and the continuation");

    for (std::size_t win = 0; win < windows.size(); ++win) {
        std::uint32_t last = 0;
        for (std::size_t i = by_layer.first_frame(win); i < by_layer.first_frame(win + 1U); ++i) {
            const auto& frame = by_layer.frames()[i];
            require(frame.frontier == windows[win], "frame belongs to its window");
            for (const auto& r : frame.ranges) {
                require(r.layer >= last, "layer order: ranges never step back to an earlier layer");
                last = r.layer;
                require(r.layer <= frame.ready_layer, "a frame is ready only after its last layer");
                require(pieces[r.piece].extent == state::Extent::rows || win + 1U == windows.size(),
                    "recurrent state is scheduled in the final window only");
            }
            if (!frame.ranges.empty()) require(frame.ready_layer == frame.ranges.back().layer, "ready layer is the last carried");
        }
    }
    const auto& tail = by_layer.frames().back();
    require(tail.ranges.empty() && tail.bytes == logits.size() && tail.ready_layer == 4U,
        "the continuation closes the schedule after the whole final window");
    // The first final-window frame holds layer 0 only: it can leave four layers before the window ends.
    const auto& first_final = by_layer.frames()[by_layer.first_frame(2)];
    require(first_final.ready_layer == 0U, "layer 0 state leads the final window");

    // The piece order is the schedule this header always produced: its identity must not move (same-build wire
    // agreement of deployed pairs). Regenerate the two values only together with the state declaration.
    static constexpr std::array<state::Piece, 4> legacy{{
        {"kv", 0, state::Owner::stage, state::Extent::rows, 2, 2, 1, 2, 1, 0, ""},
        {"pooled", 1, state::Owner::shared, state::Extent::rows, 1, 1, 2, 1, 2, 1, ""},
        {"carry", 2, state::Owner::per_rank, state::Extent::fixed, 18, 1, 0, 1, 1, 0, ""},
        {"rewritten", 3, state::Owner::shared, state::Extent::rows, 1, 1, 0, 1, 1, 0, ""},
    }};
    static constexpr state::Family legacy_family{"synthetic", "N", legacy, 1};
    constexpr std::array<std::uint64_t, 3> legacy_windows{3, 6, 9};
    const pd::Plan pinned(legacy_family, legacy_windows, append_only, logits.size(), 13);
    require(pinned.hash() == 0xa207dc5487246e79ULL && pinned.frames().size() == 7U, "piece-order plan identity moved");
    constexpr std::array<std::uint64_t, 2> qwen_windows{30'720, 32'768};
    constexpr std::array<std::size_t, 4> qwen_rows{0, 1, 9, 10};
    const pd::Plan qwen(state::decl::qwen_single, qwen_windows, qwen_rows, logits.size());
    require(qwen.hash() == 0x866656e55581cbf0ULL && qwen.frames().size() == 67U, "Qwen piece-order plan identity moved");
    const pd::Plan qwen_layers(state::decl::qwen_single, qwen_windows, qwen_rows, logits.size(),
                               strix::pair::seam_piece_bytes, pd::Order::layers);
    require(coverage_bytes(qwen) == coverage_bytes(qwen_layers), "Qwen: the layer order moves the same bytes");
}

void budget_overlap() {
    // A link slow enough that the final-window state matters: 40 us per message, 20 us per byte.
    const strix::dist::LinkCost link{40.0, 20.0, 0.0};
    constexpr std::array timings{20'000.0, 20'000.0, 20'000.0};
    const auto by_piece = plan_in(pd::Order::pieces), by_layer = plan_in(pd::Order::layers);
    const auto stop_and_send = pd::budget(by_piece, link, timings);
    const auto repeated = pd::budget(by_piece, link, timings, false, false);
    require(stop_and_send.extra_us == repeated.extra_us && stop_and_send.wire_us == repeated.wire_us,
        "the default budget is the window-granular one");
    const auto overlapped = pd::budget(by_layer, link, timings, false, true);
    require(overlapped.payload_bytes == stop_and_send.payload_bytes &&
            std::abs(overlapped.wire_us - stop_and_send.wire_us) < 1e-6 * stop_and_send.wire_us,
        "overlap changes when bytes move, not how many (frame packing aside)");
    require(overlapped.extra_us < stop_and_send.extra_us, "layer overlap hides final-window state under compute");
    // What can never hide: the frames that are ready only after the last layer, here the last state frame and the
    // continuation.
    const auto& frames = by_layer.frames();
    double tail = 0.0;
    for (const auto& frame : frames)
        if (frame.frontier == windows.back() && frame.ready_layer == 4U)
            tail += link.exchange_us(frame.bytes + sizeof(strix::pair::PipeHeader) + 24U) + 4.0 * link.latency_us;
    require(overlapped.extra_us >= tail - 1e-6, "the exposed tail is at least the frames of the last layer");
    // Overlap never costs time on the same plan.
    require(pd::budget(by_piece, link, timings, false, true).extra_us <= stop_and_send.extra_us + 1e-9,
        "overlap on the piece order is no slower than stop-and-send");
    // D1 of the review: in piece order ready_layer is not monotone across the frames of a window (the frames of the
    // second piece's first layers follow the frame that closed the first piece at the last layer). Two pieces on
    // every layer, one frame per (piece, layer): a0 .. a4, b0 .. b4, continuation.
    static constexpr std::array<state::Piece, 2> two_pieces{{
        {"a", 0, state::Owner::per_rank, state::Extent::fixed, kFrameBytes, 5, 0, 1, 1, 0, ""},
        {"b", 1, state::Owner::per_rank, state::Extent::fixed, kFrameBytes, 5, 0, 1, 1, 0, ""},
    }};
    static constexpr state::Family two_family{"synthetic-two-pieces", "N", two_pieces, 1};
    constexpr std::array<std::uint64_t, 1> one_window{4};
    constexpr std::array one_time{20'000.0};
    const auto two = [&](pd::Order order) {
        return pd::Plan(two_family, one_window, std::span<const std::size_t>{}, logits.size(), kFrameBytes, order);
    };
    const auto two_piece = two(pd::Order::pieces), two_layer = two(pd::Order::layers);
    require(two_piece.frames().size() == 11U && two_piece.layers() == 5U && two_piece.frames()[4].ready_layer == 4U &&
            two_piece.frames()[5].ready_layer == 0U, "piece order: the second piece restarts at layer 0");
    // A link fast enough that the wire idles between layers: when a frame is ready decides the price.
    const strix::dist::LinkCost fast{40.0, 1.0, 0.0};
    const auto frame_us = [&](const pd::Frame& frame) {
        return fast.exchange_us(frame.bytes + sizeof(strix::pair::PipeHeader) + 24U) + 4.0 * fast.latency_us;
    };
    // Independent price of the same schedule: a frame is ready when its window has run through the highest layer
    // of any frame up to it (compute already spent is not returned), the producer stages frame i only once frame
    // i - 1 left the wire (two slots), and the wire sends in order.
    const auto reference_extra = [&](const pd::Plan& plan) {
        double producer = fast.exchange_us(sizeof(pd::detail::Hello)), wire = producer;
        double through = 0.0;
        for (std::size_t i = 0; i < plan.frames().size(); ++i) {
            const double reached = std::max(through, (static_cast<double>(plan.frames()[i].ready_layer) + 1.0) /
                                                         static_cast<double>(plan.layers()));
            producer += one_time[0] * (reached - through);
            through = reached;
            if (i >= 2U) producer = std::max(producer, wire);
            wire = std::max(wire, producer) + frame_us(plan.frames()[i]);
        }
        return wire - one_time[0];
    };
    const auto two_stop = pd::budget(two_piece, fast, one_time);
    const auto two_piece_overlap = pd::budget(two_piece, fast, one_time, false, true);
    const auto two_layer_overlap = pd::budget(two_layer, fast, one_time, false, true);
    // The frames from b0 on (six of them) all wait for the whole window: that is the least the piece order exposes.
    double behind = 0.0;
    for (std::size_t i = 5; i < two_piece.frames().size(); ++i) behind += frame_us(two_piece.frames()[i]);
    const auto report = [&](const char* what) {
        return std::string(what) + ": piece order with overlap " + std::to_string(two_piece_overlap.extra_us) +
               " us, reference " + std::to_string(reference_extra(two_piece)) + " us, exposed tail " + std::to_string(behind) +
               " us, stop-and-send " + std::to_string(two_stop.extra_us) + " us, layer order " +
               std::to_string(two_layer_overlap.extra_us) + " us";
    };
    if (std::abs(two_piece_overlap.extra_us - reference_extra(two_piece)) > 1e-6 * reference_extra(two_piece))
        throw std::runtime_error(report("layer overlap misprices a piece-ordered plan"));
    if (two_piece_overlap.extra_us < behind - 1e-6) throw std::runtime_error(report("priced below the exposed tail"));
    if (two_piece_overlap.extra_us > two_stop.extra_us + 1e-6) throw std::runtime_error(report("overlap slower than stop-and-send"));
    if (two_piece_overlap.extra_us < two_layer_overlap.extra_us - 1e-6)
        throw std::runtime_error(report("the piece order hides more than the layer order"));
    require(std::abs(two_layer_overlap.extra_us - reference_extra(two_layer)) <= 1e-6 * reference_extra(two_layer),
        "the layer order is priced by the same rule");
    if (std::getenv("STRIX_PAIR_TEST_VERBOSE"))
        std::cout << "synthetic exposed tail: window-granular " << stop_and_send.extra_us << " us, layer-overlapped "
                  << overlapped.extra_us << " us" << std::endl;
}

struct Outcome {
    std::optional<pd::TransferResult> result;
    std::exception_ptr error;
    [[nodiscard]] bool threw() const { return static_cast<bool>(error); }
    [[nodiscard]] bool is(pd::TransferResult r) const { return result && *result == r; }
};

template <class F> Outcome capture(F&& call) {
    Outcome out;
    try { out.result = call(); } catch (...) { out.error = std::current_exception(); }
    return out;
}

// Frames of layer 0 in the final window reach the decoder before the producer has run the last layer.
void layered_loopback(pd::Order order) {
    const auto plan = plan_in(order);
    const auto native = reference();
    Image staged = reference(true);
    Mailboxes boxes;
    End source(boxes, 0), dest(boxes, 1);
    pd::Progress sent, received;
    std::mutex mutex;
    std::condition_variable cv;
    bool final_layer0_landed = false;
    unsigned publications = 0;
    Outcome decoder;
    std::thread consumer([&] {
        decoder = capture([&] {
            return pd::receive(dest, plan, kRequest, [&](const pd::Range& r, std::span<const std::byte> data) {
                require(publications == 0, "restore after publication");
                auto bytes = std::span(staged.at({r.piece, r.layer})).subspan(static_cast<std::size_t>(r.offset), r.bytes);
                require(std::ranges::all_of(bytes, [](auto b) { return b == std::byte{0}; }), "overlapping restore");
                std::ranges::copy(data, bytes.begin());
                if (pieces[r.piece].extent == state::Extent::fixed && r.layer == 0U) {
                    std::lock_guard lock(mutex);
                    final_layer0_landed = true;
                    cv.notify_all();
                }
            }, [&](std::span<const std::byte> continuation) {
                require(staged == native && std::ranges::equal(continuation, logits), "published state differs from native");
                ++publications;
            }, {}, {}, pd::Control{{}, &received});
        });
    });
    std::uint64_t frontier = 0, bound = 0;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> steps;
    const auto producer = capture([&] {
        return pd::send(source, plan, kRequest, [&](std::uint64_t end, std::uint64_t layers) {
            if (end != frontier) { require(end > frontier, "windows advance"); frontier = end; bound = 0; }
            require(layers > bound && layers <= plan.layers(), "each step runs further layers of the same window");
            if (order == pd::Order::layers && end == windows.back() && layers == plan.layers()) {
                // The last layer of the final window has not run yet; layer 0's final state is already across.
                std::unique_lock lock(mutex);
                require(cv.wait_for(lock, 5s, [&] { return final_layer0_landed; }),
                        "final-window state of an early layer did not overlap the remaining layers");
            }
            bound = layers;
            steps.emplace_back(end, layers);
        }, [&](const pd::Range& r, std::span<std::byte> data) {
            require(r.layer < bound, "state saved before its layer ran the window");
            require(pieces[r.piece].extent == state::Extent::rows || frontier == windows.back(),
                "recurrent state saved before the final window");
            for (std::size_t b = 0; b < data.size(); ++b)
                data[b] = std::byte{native_byte(r.piece, r.layer, r.offset + b, frontier)};
        }, [&](std::span<std::byte> continuation) {
            require(bound == plan.layers() && frontier == windows.back(), "continuation before the final window completed");
            std::ranges::copy(logits, continuation.begin());
        }, {}, pd::Control{{}, &sent});
    });
    consumer.join();
    if (producer.error) std::rethrow_exception(producer.error);
    if (decoder.error) std::rethrow_exception(decoder.error);
    require(producer.is(pd::TransferResult::committed) && decoder.is(pd::TransferResult::committed) && publications == 1,
        "layered transfer commits once");
    for (const auto frontier_end : windows)
        require(std::ranges::find(steps, std::pair{frontier_end, plan.layers()}) != steps.end(),
            "every window is run to its last layer");
    std::size_t payload = 0;
    for (const auto& f : plan.frames()) payload += f.bytes;
    for (const auto* progress : {&sent, &received})
        require(progress->stage == pd::Stage::committed && progress->frames == plan.frames().size() &&
                progress->bytes == payload && !progress->ack_uncertain, "progress of a committed transfer");
    require(sent.windows == windows.size() && pd::terminal(sent.stage) && !pd::terminal(pd::Stage::continuation),
        "terminal stages");
}

struct Lease {
    std::weak_ptr<void> watch;
    unsigned reservations = 0;
    pd::ReserveLanding hook() {
        return [this](std::uint64_t rows) -> std::shared_ptr<void> {
            require(rows == windows.back() + 3U, "landing covers the prompt and its lookahead");
            ++reservations;
            auto lease = std::make_shared<std::uint64_t>(rows);
            watch = lease;
            return lease;
        };
    }
    [[nodiscard]] bool released() const { return reservations != 0 && watch.expired(); }
};

pd::Request leased_request() {
    auto request = kRequest;
    request.lookahead_rows = 3U;
    return request;
}

const auto fill = [](const pd::Range& r, std::span<std::byte> data) {
    for (std::size_t b = 0; b < data.size(); ++b) data[b] = std::byte{native_byte(r.piece, r.layer, r.offset + b, windows.back())};
};
const auto write_logits = [](std::span<std::byte> continuation) { std::ranges::copy(logits, continuation.begin()); };

// The producer's request is cancelled between two windows: nothing is published, the reserved slot returns.
void cancel_producer() {
    const auto plan = plan_in(pd::Order::layers);
    Mailboxes boxes;
    End source(boxes, 0), dest(boxes, 1);
    Lease lease;
    pd::Progress sent, received;
    std::atomic<bool> cancel{false};
    unsigned publications = 0, windows_run = 0;
    Outcome decoder;
    std::thread consumer([&] {
        decoder = capture([&] {
            return pd::receive(dest, plan, leased_request(), [](const pd::Range&, std::span<const std::byte>) {},
                [&](std::span<const std::byte>, std::shared_ptr<void>) { ++publications; }, {}, lease.hook(),
                pd::Control{{}, &received});
        });
    });
    const auto producer = capture([&] {
        return pd::send(source, plan, leased_request(), [&](std::uint64_t end) {
            ++windows_run;
            if (end == windows[0]) cancel = true;   // the client left during the first window
        }, fill, write_logits, {}, pd::Control{[&] { return cancel.load(); }, &sent});
    });
    consumer.join();
    require(producer.is(pd::TransferResult::cancelled) && sent.stage == pd::Stage::cancelled,
        "a cancelled producer reports cancelled, not an error");
    require(windows_run == 1, "no window runs after the cancellation");
    require(decoder.threw() && received.stage == pd::Stage::failed, "the decoder sees the transfer fail");
    require(publications == 0 && lease.released(), "nothing was published and the landing lease was released");
}

// The decode side cancels (its scheduler dropped the request) while state is streaming.
void cancel_decoder(bool at_continuation) {
    const auto plan = plan_in(pd::Order::layers);
    Mailboxes boxes;
    End source(boxes, 0), dest(boxes, 1);
    Lease lease;
    pd::Progress received;
    std::atomic<bool> cancel{false};
    unsigned publications = 0, restores = 0;
    const auto state_ranges = [&] {
        unsigned n = 0;
        for (const auto& f : plan.frames()) n += static_cast<unsigned>(f.ranges.size());
        return n;
    }();
    Outcome decoder;
    std::thread consumer([&] {
        decoder = capture([&] {
            return pd::receive(dest, plan, leased_request(), [&](const pd::Range&, std::span<const std::byte>) {
                ++restores;
                if (at_continuation ? restores == state_ranges : restores == 1U) cancel = true;
            }, [&](std::span<const std::byte>, std::shared_ptr<void>) { ++publications; }, {}, lease.hook(),
                pd::Control{[&] { return cancel.load(); }, &received});
        });
    });
    const auto producer = capture([&] {
        return pd::send(source, plan, leased_request(), [](std::uint64_t) {}, fill, write_logits);
    });
    consumer.join();
    require(decoder.is(pd::TransferResult::cancelled) && received.stage == pd::Stage::cancelled,
        "a cancelled decoder reports cancelled");
    require(received.absorbed_error().empty(), "a stop at a polling point absorbed no error");
    require(publications == 0 && lease.released(), "a cancelled import is never published and frees its slot");
    require(producer.threw(), "the producer learns that the hand-off did not commit");
    if (at_continuation) require(restores == state_ranges, "every state byte had landed: only publication was withheld");
    else require(restores < state_ranges, "the stream stopped early");
}

// The decoder waits for a frame while the producer computes a long window; the canceller aborts the link to
// interrupt that wait. The wait's failure is reported as the cancellation.
void cancel_blocked_wait() {
    const auto plan = plan_in(pd::Order::pieces);
    Mailboxes boxes;
    End source(boxes, 0), dest(boxes, 1);
    Lease lease;
    pd::Progress received;
    std::atomic<bool> cancel{false}, computing{false}, release{false};
    Outcome decoder, producer;
    std::thread consumer([&] {
        decoder = capture([&] {
            return pd::receive(dest, plan, leased_request(), [](const pd::Range&, std::span<const std::byte>) {},
                [](std::span<const std::byte>, std::shared_ptr<void>) {}, {}, lease.hook(),
                pd::Control{[&] { return cancel.load(); }, &received});
        });
    });
    std::thread source_thread([&] {
        producer = capture([&] {
            return pd::send(source, plan, leased_request(), [&](std::uint64_t) {
                computing = true;
                const auto deadline = std::chrono::steady_clock::now() + 10s;
                while (!release && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(1ms);
            }, fill, write_logits);
        });
    });
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (!(computing && received.stage == pd::Stage::streaming) && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(1ms);
    require(computing && received.stage == pd::Stage::streaming, "decoder waits on the first window");
    cancel = true;
    dest.abort("scheduler dropped the request");
    consumer.join();
    release = true;
    source_thread.join();
    require(decoder.is(pd::TransferResult::cancelled) && lease.released(), "an interrupted wait is a cancellation");
    require(!received.absorbed_error().empty(), "the error that ended the interrupted wait is kept in the progress");
    require(producer.threw(), "the producer's transfer fails");
}

// D3 of the review: a real fault that happens while the cancel flag is set is still reported as cancelled (nothing
// is published either way), and its text is not lost.
void cancel_keeps_fault_text() {
    const auto plan = plan_in(pd::Order::layers);
    Mailboxes boxes;
    End source(boxes, 0), dest(boxes, 1);
    Lease lease;
    pd::Progress received;
    std::atomic<bool> cancel{false};
    unsigned publications = 0;
    Outcome decoder;
    std::thread consumer([&] {
        decoder = capture([&] {
            return pd::receive(dest, plan, leased_request(), [&](const pd::Range&, std::span<const std::byte>) {
                cancel = true;
                throw std::runtime_error("restore failed: device lost");
            }, [&](std::span<const std::byte>, std::shared_ptr<void>) { ++publications; }, {}, lease.hook(),
                pd::Control{[&] { return cancel.load(); }, &received});
        });
    });
    const auto producer = capture([&] {
        return pd::send(source, plan, leased_request(), [](std::uint64_t) {}, fill, write_logits);
    });
    consumer.join();
    require(decoder.is(pd::TransferResult::cancelled) && received.stage == pd::Stage::cancelled && publications == 0 &&
            lease.released(), "a fault under a set cancel flag is a cancellation: nothing published, the lease released");
    require(received.absorbed_error() == "restore failed: device lost", "the fault's own text is kept");
    require(producer.threw(), "the producer learns that the hand-off did not commit");
}

// The decoder publishes, then the link dies under its final acknowledgement. The request is visible exactly once on
// the decode side; the producer cannot know and reports a failure.
void ack_lost_after_publish() {
    const auto plan = plan_in(pd::Order::layers);
    Mailboxes boxes;
    // Decoder sends of 16 bytes: the landing vote, then one consumption acknowledgement per frame.
    End source(boxes, 0), dest(boxes, 1, 16U, 1U + plan.frames().size());
    Lease lease;
    pd::Progress sent, received;
    unsigned publications = 0;
    std::shared_ptr<void> held;
    Outcome decoder;
    std::thread consumer([&] {
        decoder = capture([&] {
            return pd::receive(dest, plan, leased_request(), [](const pd::Range&, std::span<const std::byte>) {},
                [&](std::span<const std::byte> continuation, std::shared_ptr<void> landing) {
                    require(std::ranges::equal(continuation, logits) && landing, "publication carries the lease");
                    held = std::move(landing);
                    ++publications;
                }, {}, lease.hook(), pd::Control{{}, &received});
        });
    });
    const auto producer = capture([&] {
        return pd::send(source, plan, leased_request(), [](std::uint64_t) {}, fill, write_logits, {},
                        pd::Control{{}, &sent});
    });
    consumer.join();
    require(decoder.is(pd::TransferResult::committed) && publications == 1 && received.stage == pd::Stage::committed &&
            received.ack_uncertain, "a published request stays committed when its acknowledgement is lost");
    require(held && !lease.watch.expired(), "the published request keeps its landing lease");
    require(producer.threw() && sent.stage == pd::Stage::failed,
        "the producer reports the unknown outcome as a failure and deduplicates by request id");
}

// No landing slot: both ends return retry before any window runs. A reservation hook that throws fails both.
void reservation_refused() {
    const auto plan = plan_in(pd::Order::layers);
    for (const bool throws : {false, true}) {
        Mailboxes boxes;
        End source(boxes, 0), dest(boxes, 1);
        pd::Progress sent, received;
        unsigned windows_run = 0, publications = 0;
        Outcome decoder;
        std::thread consumer([&] {
            decoder = capture([&] {
                return pd::receive(dest, plan, leased_request(), [](const pd::Range&, std::span<const std::byte>) {},
                    [&](std::span<const std::byte>, std::shared_ptr<void>) { ++publications; }, {},
                    [&](std::uint64_t) -> std::shared_ptr<void> {
                        if (throws) throw std::runtime_error("slot table unavailable");
                        return {};
                    }, pd::Control{{}, &received});
            });
        });
        const auto producer = capture([&] {
            return pd::send(source, plan, leased_request(), [&](std::uint64_t) { ++windows_run; }, fill, write_logits, {},
                            pd::Control{{}, &sent});
        });
        consumer.join();
        require(windows_run == 0 && publications == 0, "no prefill window runs without a landing slot");
        if (throws) {
            require(producer.threw() && decoder.threw() && received.stage == pd::Stage::failed, "reservation failure fails both ends");
        } else {
            require(producer.is(pd::TransferResult::retry) && decoder.is(pd::TransferResult::retry) &&
                    sent.stage == pd::Stage::retry && received.stage == pd::Stage::retry && sent.frames == 0,
                "a refused landing is a retry on both ends");
        }
    }
    // A lookahead request needs the reservation hook and a publication that takes the lease.
    Mailboxes boxes;
    End dest(boxes, 1);
    const auto misuse = capture([&] {
        return pd::receive(dest, plan, leased_request(), [](const pd::Range&, std::span<const std::byte>) {},
                           [](std::span<const std::byte>) {});
    });
    require(misuse.threw(), "a lease request without hooks is refused");
}

// A cancellation that arrives before the transfer starts streaming costs no prefill work.
void cancel_before_streaming() {
    const auto plan = plan_in(pd::Order::layers);
    Mailboxes boxes;
    End source(boxes, 0), dest(boxes, 1);
    Lease lease;
    unsigned windows_run = 0;
    Outcome decoder;
    std::thread consumer([&] {
        decoder = capture([&] {
            return pd::receive(dest, plan, leased_request(), [](const pd::Range&, std::span<const std::byte>) {},
                [](std::span<const std::byte>, std::shared_ptr<void>) {}, {}, lease.hook());
        });
    });
    const auto producer = capture([&] {
        return pd::send(source, plan, leased_request(), [&](std::uint64_t) { ++windows_run; }, fill, write_logits, {},
                        pd::Control{[] { return true; }, nullptr});
    });
    consumer.join();
    require(producer.is(pd::TransferResult::cancelled) && windows_run == 0 && decoder.threw() && lease.released(),
        "an already cancelled request runs no window and returns the slot");
}

} // namespace

int main() {
    try {
        plan_orders();
        budget_overlap();
        layered_loopback(pd::Order::layers);
        layered_loopback(pd::Order::pieces);
        cancel_producer();
        cancel_decoder(false);
        cancel_decoder(true);
        cancel_blocked_wait();
        cancel_keeps_fault_text();
        cancel_before_streaming();
        ack_lost_after_publish();
        reservation_refused();
    } catch (const std::exception& e) {
        std::cerr << "pair_disaggregate_tests: " << e.what() << '\n';
        return 1;
    }
    std::cout << "pair disaggregate: layer order, overlap budget, lease, cancellation and lost acknowledgement passed\n";
    return 0;
}
