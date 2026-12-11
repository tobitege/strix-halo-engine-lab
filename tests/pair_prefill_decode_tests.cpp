#include "strix/pair/prefill_decode.hpp"
#include "strix/pair/state_decls.hpp"

#include <cmath>
#include <condition_variable>
#include <iostream>
#include <map>
#include <mutex>
#include <thread>

namespace {
namespace pd = strix::pair::prefill_decode;
namespace state = strix::pair::state;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Mailboxes {
    std::mutex mutex;
    std::condition_variable cv;
    std::array<std::vector<std::byte>, 2> queue;
    bool closed = false;
};

class End final : public strix::dist::Transport {
public:
    End(Mailboxes& boxes, std::size_t rank, std::size_t corrupt_size = 0)
        : boxes_(boxes), rank_(rank), corrupt_size_(corrupt_size) {}
    void send(std::span<const std::byte> bytes) override {
        std::unique_lock lock(boxes_.mutex);
        auto& pending = boxes_.queue[rank_];
        boxes_.cv.wait(lock, [&] { return boxes_.closed || pending.empty(); });
        require(!boxes_.closed, "loopback closed during send");
        pending.assign(bytes.begin(), bytes.end());
        if (pending.size() == corrupt_size_) {
            pending.front() ^= std::byte{1};
            corrupt_size_ = 0;
        }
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
    std::size_t corrupt_size_;
};

constexpr std::array<state::Piece, 4> pieces{{
    {"kv", 0, state::Owner::stage, state::Extent::rows, 2, 2, 1, 2, 1, 0, ""},
    {"pooled", 1, state::Owner::shared, state::Extent::rows, 1, 1, 2, 1, 2, 1, ""},
    {"carry", 2, state::Owner::per_rank, state::Extent::fixed, 18, 1, 0, 1, 1, 0, ""},
    {"rewritten", 3, state::Owner::shared, state::Extent::rows, 1, 1, 0, 1, 1, 0, ""},
}};
constexpr state::Family whole{"synthetic", "N", pieces, 1};
constexpr std::array<std::uint64_t, 3> windows{3, 6, 9};
constexpr std::array<std::size_t, 2> early{0, 1};
constexpr pd::Request kRequest{42, {3, 6, 9}};

unsigned char native_byte(std::size_t piece, std::uint32_t layer, std::uint64_t offset, std::uint64_t frontier) {
    const auto revision = piece < 2U ? 0U : frontier;
    return static_cast<unsigned char>(1U + 17U * piece + 5U * layer + 3U * offset + revision);
}

using Image = std::map<std::pair<std::size_t, std::uint32_t>, std::vector<std::byte>>;
constexpr std::array<std::byte, 4> logits{std::byte{1}, std::byte{27}, std::byte{12}, std::byte{18}};

Image reference() {
    Image native;
    for (std::size_t i = 0; i < pieces.size(); ++i) {
        const auto& p = pieces[i];
        for (std::uint32_t i_layer = 0; i_layer < p.layers; ++i_layer) {
            const auto layer = p.layer0 + i_layer * p.layer_stride;
            auto& data = native[{i, layer}];
            data.resize(static_cast<std::size_t>(state::piece_bytes(p, 0, windows.back())));
            for (std::size_t b = 0; b < data.size(); ++b) data[b] = std::byte{native_byte(i, layer, b, windows.back())};
        }
    }
    return native;
}

std::vector<unsigned> continue_decode(const Image& image, std::span<const std::byte> first_logits) {
    const auto best = std::ranges::max_element(first_logits);
    unsigned next = static_cast<unsigned>(best - first_logits.begin());
    std::vector<unsigned> out{next};
    for (const auto& entry : image) {
        for (const auto byte : entry.second) next = (next * 17U + std::to_integer<unsigned>(byte)) % 101U;
        out.push_back(next);
    }
    return out;
}

enum class Fault { none, request_fault, layout, crc, producer, restore, publish };

void loopback(Fault fault) {
    const pd::Plan producer(whole, windows, early, logits.size(), 13);
    const pd::Plan decoder(whole, windows, early, logits.size(), fault == Fault::layout ? 12 : 13);
    const auto native = reference();
    Image staged = native;
    for (auto& entry : staged) std::ranges::fill(entry.second, std::byte{0});
    Mailboxes boxes;
    End source(boxes, 0, fault == Fault::crc ? producer.frames().front().bytes : 0U), dest(boxes, 1);
    std::mutex progress_mutex;
    std::condition_variable progress_cv;
    bool streamed = false;
    std::vector<unsigned> ids;
    std::exception_ptr send_error, receive_error;
    unsigned windows_run = 0, commits = 0;
    std::thread consumer([&] {
        try {
            auto remote = kRequest;
            if (fault == Fault::request_fault) ++remote.id;
            pd::receive(dest, decoder, remote, [&](const pd::Range& r, std::span<const std::byte> data) {
                require(commits == 0, "restore after publication");
                if (fault == Fault::restore) throw std::runtime_error("injected restore failure");
                auto bytes = std::span(staged.at({r.piece, r.layer})).subspan(static_cast<std::size_t>(r.offset), r.bytes);
                require(std::ranges::all_of(bytes, [](auto b) { return b == std::byte{0}; }), "overlapping restore");
                std::ranges::copy(data, bytes.begin());
                if (r.piece == 0U) {
                    std::lock_guard lock(progress_mutex);
                    streamed = true;
                    progress_cv.notify_all();
                }
            }, [&](std::span<const std::byte> continuation) {
                if (fault == Fault::publish) throw std::runtime_error("injected commit refusal");
                require(staged == native, "published bytes differ from serial native state");
                require(std::ranges::equal(continuation, logits), "prompt logits differ");
                ids = continue_decode(staged, continuation);
                ++commits;
            });
        } catch (...) {
            receive_error = std::current_exception();
        }
    });
    try {
        std::uint64_t frontier = 0;
        pd::send(source, producer, kRequest, [&](std::uint64_t end) {
            ++windows_run;
            frontier = end;
            if (end == windows[1] && fault == Fault::none) {
                std::unique_lock lock(progress_mutex);
                require(progress_cv.wait_for(lock, std::chrono::seconds(3), [&] { return streamed; }),
                        "early KV did not reach decode before the next prefill window");
            }
            if (end == windows[1] && fault == Fault::producer) throw std::runtime_error("injected partial prefill");
        }, [&](const pd::Range& r, std::span<std::byte> data) {
            require(r.piece < 2U || frontier == windows.back(), "mutable state published before final frontier");
            for (std::size_t b = 0; b < data.size(); ++b)
                data[b] = std::byte{native_byte(r.piece, r.layer, r.offset + b, frontier)};
        }, [&](std::span<std::byte> continuation) { std::ranges::copy(logits, continuation.begin()); });
    } catch (...) {
        send_error = std::current_exception();
    }
    consumer.join();
    if (fault == Fault::none) {
        if (send_error) std::rethrow_exception(send_error);
        if (receive_error) std::rethrow_exception(receive_error);
        require(commits == 1 && windows_run == windows.size() && ids == continue_decode(native, logits),
                "resumed tokens differ from serial decode");
    } else {
        require(send_error && receive_error && commits == 0 && ids.empty(), "failed transfer became visible or blocked peer");
        if (fault == Fault::request_fault || fault == Fault::layout)
            require(windows_run == 0, "mismatched transaction reached prefill");
        if (fault == Fault::crc) require(!streamed, "unchecked bytes reached the private slot");
    }
}

void plan_and_budget() {
    const pd::Plan plan(whole, windows, early, logits.size(), 13);
    const strix::dist::LinkCost link{35.0, 1.0 / 3500.0, 0.0};
    constexpr std::array timings{5000.0, 5000.0, 5000.0};
    const auto price = pd::budget(plan, link, timings);
    const auto admitted = pd::budget(plan, link, timings, true);
    require(admitted.payload_bytes == price.payload_bytes &&
            std::abs(admitted.wire_us - price.wire_us - link.exchange_us(16U)) < 1e-8,
            "landing control is priced separately from state bytes");
    const pd::Plan deferred(whole, windows, {}, logits.size(), 13);
    const auto stop_and_send = pd::budget(deferred, link, timings);
    require(price.payload_bytes == 71 && stop_and_send.payload_bytes == price.payload_bytes &&
            price.extra_us < stop_and_send.extra_us && price.wire_requests_per_s > 0.0, "unexpected timing or traffic");
    const pd::Plan one_window(whole, std::span(windows).last(1), early, logits.size(), 13);
    constexpr std::array single_time{15'000.0};
    const auto one = pd::budget(one_window, link, single_time);
    require(std::abs(one.wire_us - one.extra_us) < 1e-8, "one window cannot overlap state transfer");

    constexpr std::array<std::uint64_t, 2> qwen_windows{30'720, 32'768};
    constexpr std::array<std::size_t, 4> qwen_rows{0, 1, 9, 10};
    const pd::Plan qwen(state::decl::qwen_single, qwen_windows, qwen_rows, logits.size());
    const auto price_qwen = pd::budget(qwen, link, std::span(timings).first(2));
    require(price_qwen.payload_bytes == 1'097'864'980U && qwen.first_frame(1) > 0, "Qwen whole-model state budget drift");

    const auto refuses = [](auto&& make) {
        try { make(); } catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("invalid plan or link admitted");
    };
    refuses([&] { (void)pd::Plan(state::decl::qwen_pair, windows, {}, 4); });
    constexpr std::array<std::size_t, 1> fixed{2};
    refuses([&] { (void)pd::Plan(whole, windows, fixed, 4); });
    constexpr std::array<std::uint64_t, 2> reversed{9, 3};
    refuses([&] { (void)pd::Plan(whole, reversed, early, 4); });
    refuses([&] { (void)pd::budget(plan, {}, timings); });
}

void landing_pause_and_retry() {
    const pd::Plan plan(whole, windows, early, logits.size(), 13);
    auto incoming = kRequest;
    incoming.lookahead_rows = 5U;
    Mailboxes boxes;
    End producer(boxes, 0U), decoder(boxes, 1U);
    std::array<pd::TransferResult, 2> sent{}, received{};
    std::array<std::exception_ptr, 2> errors{};
    unsigned windows_run = 0U, reservations = 0U;
    std::shared_ptr<void> publication;
    {
        std::jthread consumer([&] {
            try {
                for (auto& result : received) {
                    result = pd::receive(decoder, plan, incoming, [](const auto&, auto) {},
                        [&](auto continuation, std::shared_ptr<void> landing) {
                            require(std::ranges::equal(continuation, logits) && landing, "publish requires the intact lease");
                            publication = std::move(landing);
                        }, {}, [&](std::uint64_t rows) -> std::shared_ptr<void> {
                            require(rows == windows.back() + 5U, "landing includes lookahead");
                            if (++reservations == 1U) return {};
                            return std::make_shared<std::uint64_t>(rows);
                        });
                }
            } catch (...) { errors[1] = std::current_exception(); }
        });
        std::jthread source([&] {
            try {
                for (auto& result : sent) {
                    result = pd::send(producer, plan, incoming, [&](auto) { ++windows_run; },
                        [](const auto&, auto bytes) { std::ranges::fill(bytes, std::byte{0}); },
                        [&](auto continuation) { std::ranges::copy(logits, continuation.begin()); });
                }
            } catch (...) { errors[0] = std::current_exception(); }
        });
    }
    for (const auto& error : errors) if (error) std::rethrow_exception(error);
    require(sent == received && sent == std::array{pd::TransferResult::retry, pd::TransferResult::committed} &&
            windows_run == windows.size() && publication, "refusal pauses work and lets the same request retry");
}
} // namespace

int main() {
    try {
        plan_and_budget();
        landing_pause_and_retry();
        for (const auto fault : {Fault::request_fault, Fault::layout, Fault::crc, Fault::producer, Fault::restore, Fault::publish,
                                 Fault::none}) loopback(fault);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    std::cout << "pair prefill/decode: loopback, continuation identity, faults and link budget passed\n";
}
