// Host control messages on the shared channel (xport::Channel::exchange_host): one GPU, two ranks in one process over
// the in-process memory pair, no model.
//   1. interleaved with device messages (send_copy + recv), host messages of 1, 120 and an above-inline-CRC size (the
//      deferred CRC sealed before return) deliver exactly the peer's bytes, and the device messages after them still
//      deliver exactly (the sequence and slot ring stay aligned on both ranks);
//   2. exchange_host() with an earlier send() not received is refused before anything is published;
//   3. a host message corrupted on receipt fails its own exchange_host() and the peer sees the same cause;
//   4. stream-ordered aliases exchange directly and preserve the sequence before the next caller-ordered message.
//   5. captured rounds wrap the real ring, and eager and replay ranks can exchange the same wire frames.
// Every wait is bounded by the channel timeout (5 s here), so a hang fails the test instead of blocking it.
#include <hip/hip_runtime.h>

#include "glm/spec/glm_spec_merge.hpp"
#include "glm/xfer/glm_traits.hpp"
#include "xport/channel_device.hpp"
#include "xport/channel_impl.hip"
#include "strix/dist/communicator.hpp"
#include "strix/serve/pair_forward_exchange.hpp"
#include "strix/serve/pair_forward_graph.hpp"
#include "serve/pair_verify_device.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace strix::xport {
template struct ChannelOptions<glm::xfer::GlmTraits>;
template class Channel<glm::xfer::GlmTraits>;
}  // namespace strix::xport

namespace {
using namespace strix;
using Traits = glm::xfer::GlmTraits;
using Chan = xport::Channel<Traits>;
using Tag = Traits::Tag;
using Kind = Traits::Kind;

void hip_ok(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

std::uint8_t pattern(unsigned rank, unsigned msg, std::size_t i) {
    return static_cast<std::uint8_t>((rank * 151U + msg * 37U + static_cast<unsigned>(i) * 13U + 1U) & 0xFFU);
}

Chan::Options options(unsigned rank, hipStream_t s, std::uint64_t corrupt = 0) {
    Chan::Options o;
    o.rank = rank;
    o.capacity = 64U * 1024U;
    o.stream = s;
    o.publish = xport::Publish::producer;
    o.timeout = std::chrono::milliseconds(5000);
    o.test_corrupt_sequence = corrupt;
    return o;
}

std::atomic<int> failures{0};

void expect(bool ok, unsigned rank, const std::string& what) {
    if (ok) return;
    std::printf("FAIL rank %u: %s\n", rank, what.c_str());
    failures.fetch_add(1);
}

// Device message `msg` of `bytes`: the rank's pattern copied from a device buffer, the peer's checked on the host.
void device_message(Chan& x, hipStream_t s, unsigned rank, unsigned msg, std::size_t bytes, void* dbuf, std::uint64_t step) {
    std::vector<std::uint8_t> mine(bytes), got(bytes);
    for (std::size_t i = 0; i < bytes; ++i) mine[i] = pattern(rank, msg, i);
    hip_ok(hipMemcpyAsync(dbuf, mine.data(), bytes, hipMemcpyHostToDevice, s), "device message upload");
    x.send_copy(dbuf, bytes, Tag{Kind::control, 1U, step});
    const void* peer = x.recv();
    hip_ok(hipMemcpyAsync(got.data(), peer, bytes, hipMemcpyDeviceToHost, s), "device message read");
    hip_ok(hipStreamSynchronize(s), "device message sync");
    bool same = true;
    for (std::size_t i = 0; i < bytes; ++i) same = same && got[i] == pattern(1U - rank, msg, i);
    expect(same, rank, "device message " + std::to_string(msg) + " bytes differ");
}

void host_message(Chan& x, unsigned rank, unsigned msg, std::size_t bytes, std::uint64_t step) {
    std::vector<std::uint8_t> mine(bytes), got(bytes, 0);
    for (std::size_t i = 0; i < bytes; ++i) mine[i] = pattern(rank, msg, i);
    x.exchange_host(mine.data(), got.data(), bytes, Tag{Kind::control, 2U, step});
    bool same = true;
    for (std::size_t i = 0; i < bytes; ++i) same = same && got[i] == pattern(1U - rank, msg, i);
    expect(same, rank, "host message " + std::to_string(msg) + " (" + std::to_string(bytes) + " B) bytes differ");
}

template<class Side>
void pair_run(Side side, std::uint64_t corrupt1 = 0) {
    auto [ta, tb] = dist::memory_pair();
    auto run = [&](unsigned rank, std::unique_ptr<dist::Transport> t) {
        hipStream_t s = nullptr;
        void* dbuf = nullptr;
        try {
            hip_ok(hipStreamCreateWithFlags(&s, hipStreamNonBlocking), "stream");
            hip_ok(hipMalloc(&dbuf, 64U * 1024U), "device buffer");
            Chan x(std::move(t), options(rank, s, rank == 1U ? corrupt1 : 0U));
            side(x, s, rank, dbuf);
        } catch (const std::exception& e) {
            std::printf("FAIL rank %u: unexpected exception: %s\n", rank, e.what());
            failures.fetch_add(1);
        }
        if (dbuf) (void)hipFree(dbuf);
        if (s) (void)hipStreamDestroy(s);
    };
    std::thread b([&] { run(1U, std::move(tb)); });
    run(0U, std::move(ta));
    b.join();
}

void test_interleaved() {
    const std::size_t deferred = Chan::kInlineCrcMax + 4096U;
    pair_run([&](Chan& x, hipStream_t s, unsigned rank, void* dbuf) {
        unsigned msg = 0;
        std::uint64_t step = 0;
        for (int round = 0; round < 6; ++round) {  // more rounds than slots: the ring wraps under both message kinds
            device_message(x, s, rank, msg++, 4096U, dbuf, step++);
            host_message(x, rank, msg++, 1U, step++);
            host_message(x, rank, msg++, 120U, step++);
            device_message(x, s, rank, msg++, 20000U, dbuf, step++);
            host_message(x, rank, msg++, deferred, step++);
        }
        x.drain();
        expect(x.sent() == 30U, rank, "sequence count " + std::to_string(x.sent()) + " != 30");
        expect(x.stats().exchanges == 30U, rank, "channel exchanges " + std::to_string(x.stats().exchanges) + " != 30");
    });
    std::printf("interleaved device / host messages: %s\n", failures.load() ? "FAIL" : "PASS");
}

void test_refused_with_pending_send() {
    const int before = failures.load();
    pair_run([&](Chan& x, hipStream_t s, unsigned rank, void* dbuf) {
        std::vector<std::uint8_t> mine(64, 1), got(64, 0);
        hip_ok(hipMemsetAsync(dbuf, 7, 64, s), "fill");
        x.send_copy(dbuf, 64, Tag{Kind::control, 1U, 0});
        bool refused = false;
        try {
            x.exchange_host(mine.data(), got.data(), 64, Tag{Kind::control, 2U, 1});
        } catch (const std::logic_error&) {
            refused = true;
        }
        expect(refused, rank, "exchange_host() with a pending send() was not refused");
        expect(x.sent() == 1U, rank, "refused exchange_host() changed the sequence");
        (void)x.recv();
        hip_ok(hipStreamSynchronize(s), "sync");
        host_message(x, rank, 0U, 64U, 2U);  // the channel is still aligned after the refusal
        x.drain();
    });
    std::printf("refusal with an unreceived send: %s\n", failures.load() != before ? "FAIL" : "PASS");
}

void test_corrupt_fails() {
    const int before = failures.load();
    // Sequence 2 is a host message; rank 1 flips one received byte of it: its exchange_host() must throw.
    pair_run([&](Chan& x, hipStream_t s, unsigned rank, void* dbuf) {
        device_message(x, s, rank, 0U, 256U, dbuf, 0U);
        std::vector<std::uint8_t> mine(96), got(96, 0);
        for (std::size_t i = 0; i < mine.size(); ++i) mine[i] = pattern(rank, 1U, i);
        bool threw = false;
        try {
            x.exchange_host(mine.data(), got.data(), mine.size(), Tag{Kind::control, 2U, 1U});
        } catch (const std::runtime_error&) {
            threw = true;
        }
        if (rank == 0U && !threw) {
            std::fill(got.begin(), got.end(), 0);
            try {
                x.exchange_host(mine.data(), got.data(), mine.size(), Tag{Kind::control, 2U, 2U});
            } catch (const std::runtime_error&) {
                threw = true;
            }
        }
        expect(threw, rank, "the pair did not fail on the bad frame");
        expect(x.pair_failure() == pair::Failure{1U, pair::FailureReason::protocol}, rank, "the originating rank or reason differs");
        expect(std::all_of(got.begin(), got.end(), [](auto byte) { return byte == 0; }), rank, "failed exchange published bytes");
    }, 2U);
    std::printf("corrupted host message fails its exchange: %s\n", failures.load() != before ? "FAIL" : "PASS");
}

void test_stream_ordered_host() {
    pair_run([](Chan& x, hipStream_t s, unsigned rank, void*) {
        constexpr std::size_t bytes = 256;
        void* mapped = nullptr;
        hip_ok(hipHostMalloc(&mapped, bytes * 2, hipHostMallocMapped | hipHostMallocCoherent), "coherent aliases");
        auto* tx = static_cast<std::uint8_t*>(mapped);
        auto* rx = tx + bytes;
        try {
            std::memset(tx, static_cast<int>(rank + 1U), bytes);
            x.exchange_host(tx, rx, bytes, Tag{Kind::control, 3U, 0U}, Chan::HostOrdering::stream);
            hip_ok(hipStreamSynchronize(s), "coherent exchange");
            x.drain();
            expect(std::all_of(rx, rx + bytes, [&](auto byte) { return byte == 2U - rank; }), rank, "direct alias received wrong bytes");
            host_message(x, rank, 0U, 120U, 1U);
            expect(x.sent() == 2U, rank, "coherent alias changed the host sequence");
        } catch (...) {
            try {
                x.drain();
                if (hipStreamSynchronize(s) == hipSuccess) (void)hipHostFree(mapped);
            } catch (...) {}
            throw;
        }
        hip_ok(hipHostFree(mapped), "free coherent aliases");
    });
}
__global__ void send_segment(std::uint8_t* tx, std::size_t bytes, unsigned value, xport::ProducerTarget target) {
    for (std::size_t i = threadIdx.x; i < bytes; i += blockDim.x) tx[i] = static_cast<std::uint8_t>(value);
    xport::publish(target, gridDim.x);
}

__global__ void capture_peer(const void* payload, std::uint8_t* result, std::size_t offset) {
    result[0] = static_cast<const std::uint8_t*>(payload)[offset];
}

void test_replay_round() {
    pair_run([](Chan& x, hipStream_t stream, unsigned rank, void* dbuf) {
        constexpr std::size_t short_bytes = 16, head = 64, long_bytes = Chan::kInlineCrcMax + 4096U;
        constexpr unsigned messages = 2;
        constexpr unsigned rounds = 7;
        auto* source = static_cast<std::uint8_t*>(dbuf);
        auto* result = source + short_bytes;
        serve::PairForwardGraph<unsigned, Chan::Replay, 4> graphs;
        const auto enqueue = [&](std::uint64_t step) {
            x.send_copy(source, short_bytes, Tag{Kind::attn_sum, 1U, step});
            const void* first = x.recv();
            capture_peer<<<1, 1, 0, stream>>>(first, result, 0U);
            auto* tx = static_cast<std::uint8_t*>(x.tx());
            send_segment<<<1, 64, 0, stream>>>(tx, head, rank + 32U, x.head_target());
            x.split_head(head, xport::Publish::producer);
            send_segment<<<1, 64, 0, stream>>>(tx + head, long_bytes - head, rank + 64U, x.producer_target());
            x.send(long_bytes, Tag{Kind::ffn_sum, 1U, step}, xport::Publish::producer);
            const void* peer = x.recv();
            capture_peer<<<1, 1, 0, stream>>>(peer, result + 1U, 0U);
            capture_peer<<<1, 1, 0, stream>>>(peer, result + 2U, head);
            hip_ok(hipGetLastError(), "check graph payload");
        };
        for (unsigned round = 0; round < rounds; ++round) {
            const unsigned data = 1U + round * 3U + rank;
            const std::uint64_t step = 100U + round;
            hip_ok(hipMemsetAsync(source, static_cast<int>(data), short_bytes, stream), "new graph input");
            const unsigned phase = x.replay_phase();
            // Deliberately decline a partial recording on one rank. The peer
            // runs the complete graph, and both must still see matching tags.
            const bool decline = rank == 0U && round == 0U;
            const bool ran = graphs.try_run(phase + (decline ? x.options().depth : 0U), stream,
                [&](Chan::Replay& replay) {
                    x.record_replay(replay, messages, [&] {
                        if (decline) {
                            x.send_copy(source, short_bytes, Tag{Kind::attn_sum, 1U, step});
                            throw std::runtime_error("decline partial graph");
                        }
                        enqueue(step);
                    });
                }, [&](const Chan::Replay& replay) {
                    expect(x.sent() == round * messages, rank, "recording posted a real exchange");
                    return x.prepare_replay(replay, messages);
                }, [&](const Chan::Replay& replay) {
                    x.submit_replay(replay, step);
                });
            expect(ran != decline, rank, "unexpected replay admission");
            if (!ran) {
                expect(x.sent() == round * messages, rank, "declined recording advanced the sequence");
                enqueue(step);
            }
            std::uint8_t reply[3]{};
            hip_ok(hipMemcpyAsync(reply, result, sizeof(reply), hipMemcpyDeviceToHost, stream), "graph reply");
            hip_ok(hipStreamSynchronize(stream), "retire graph replay");
            x.drain();  // seals the large split frame before relying on its contents
            expect(reply[0] == 1U + round * 3U + (1U - rank) && reply[1] == 33U - rank && reply[2] == 65U - rank,
                   rank, "graph replay returned stale payload data");
        }
        expect(x.sent() == rounds * messages, rank, "replay sequence after wrapping");
        expect(x.stats().exchanges == rounds * messages && x.stats().splits == rounds, rank, "replay wire counters");
        expect(graphs.instantiations() == 2U && graphs.runs() == rounds - (rank == 0U ? 1U : 0U),
               rank, "both fixed ring phases should replay");
    });
}
void test_wide_verify_round() {
    pair_run([](Chan& x, hipStream_t stream, unsigned rank, void* dbuf) {
        using Control = glm::spec::MergeCtl;
        using Row = spec::PairVerifyRow;
        constexpr unsigned capacity = 512;
        constexpr unsigned slab = serve::pair_forward_frame_rows(capacity, glm::xfer::kRowF32);
        static_assert(slab == 256);
        static_assert(2U * Traits::Schedule::kLayers * serve::PairForwardChunks{capacity, slab}.count() + 1U
                      < xport::kChannelHostJobs);
        struct Inputs {
            float values[capacity];
            std::uint32_t ids[capacity];
            unsigned flags[capacity];
            unsigned replay;
        } host{};
        auto* const device = static_cast<Inputs*>(dbuf);
        serve::PairVerifyIo<Control, capacity> reply;
        serve::PairForwardGraph<unsigned, Chan::Replay, 16> graphs;
        const auto candidate = [](unsigned side, unsigned row, unsigned round) -> Row {
            return {static_cast<float>((row + round + side * (row % 3U)) % 5U),
                    1000U * round + 2U * row + (1U - side),
                    ((row + round + side) % 4U == 0U) ? (1U << side) : 0U};
        };

        // Odd-sized final slabs, full capacity, and already-hot replay phases.
        constexpr unsigned widths[] = {9, 32, 64, 256, 257, 512, 257, 512, 257, 512, 257, 512, 257, 512};
        std::uint64_t total_messages = 0;
        for (unsigned round = 0; round < std::size(widths); ++round) {
            const unsigned rows = widths[round];
            const serve::PairForwardChunks chunks{rows, slab};
            constexpr unsigned layers = Traits::Schedule::kLayers;
            const unsigned messages = 2U * layers * chunks.count() + 1U;
            const std::uint64_t step = 200U + round;
            Control control{};
            control.cycle = round;
            control.step = 2U * round + 1U;
            control.kind = 1U;
            const bool mismatch = round + 1U == std::size(widths);
            if (mismatch && rank == 1U) ++control.step;
            control.table_version = 3U * round + rank;
            host.replay = 2U << rank;
            for (unsigned r = 0; r < rows; ++r) {
                const auto c = candidate(rank, r, round);
                host.values[r] = c.value;
                host.ids[r] = c.id;
                host.flags[r] = c.flag;
            }
            hip_ok(hipMemcpyAsync(device, &host, sizeof(host), hipMemcpyHostToDevice, stream), "verify inputs");
            reply.stage(control);
            const auto body = [&] {
                for (unsigned reduction = 0; reduction < 2U * layers; ++reduction) {
                    const Tag tag{(reduction % 2U == 0U) ? Kind::attn_sum : Kind::ffn_sum, reduction / 2U, step};
                    chunks.each([&](unsigned first, unsigned count) {
                        x.send_copy(device->ids + first, std::size_t{count} * sizeof(std::uint32_t), tag);
                        (void)x.recv();
                    });
                }
            };
            const Tag tag{Kind::control, layers, step};
            const auto enqueue = [&] {
                body();
                auto* frame = static_cast<std::byte*>(x.tx());
                reply.enqueue(frame, device->values, device->ids, device->flags, &device->replay, rows, rank,
                              stream, serve::PairVerifyPublish{x.producer_target()}, [&](std::size_t bytes) {
                    x.send(bytes, tag, xport::Publish::producer);
                    return static_cast<const std::byte*>(x.recv());
                });
            };
            // A wide host-control fallback must match an already replaying
            // peer, including the deferred CRC seal for the last frame.
            const bool host_fallback = rank == 0U && round == 5U;
            const auto key = (rows + (host_fallback ? capacity : 0U)) * x.options().depth + x.replay_phase();
            const bool ran = graphs.try_run(key, stream,
                [&](Chan::Replay& replay) {
                    x.record_replay(replay, messages, [&] {
                        if (host_fallback) throw std::runtime_error("decline wide verify recording");
                        enqueue();
                    });
                }, [&](const Chan::Replay& replay) {
                    expect(x.sent() == total_messages, rank, "wide recording posted an exchange");
                    return x.prepare_replay(replay, messages);
                }, [&](const Chan::Replay& replay) {
                    x.submit_replay(replay, step);
                });
            expect(ran != host_fallback, rank, "unexpected wide verify admission");
            if (host_fallback) {
                body();
                std::array<std::byte, spec::pair_verify_bytes<Control>(capacity)> mine{}, peer{};
                control.replay_flag = host.replay;
                std::memcpy(mine.data(), &control, sizeof(control));
                for (unsigned r = 0; r < rows; ++r) {
                    const auto row = candidate(rank, r, round);
                    std::memcpy(mine.data() + sizeof(control) + r * sizeof(row), &row, sizeof(row));
                }
                x.exchange_host(mine.data(), peer.data(), spec::pair_verify_bytes<Control>(rows), tag);
                Control peer_control{};
                std::memcpy(&peer_control, peer.data(), sizeof(peer_control));
                expect(spec::pair_verify_control_matches(control, peer_control) && peer_control.replay_flag == 4U,
                       rank, "device verify frame differs from host control ABI");
                Row last{};
                std::memcpy(&last, peer.data() + sizeof(control) + (rows - 1U) * sizeof(last), sizeof(last));
                expect(last.id == candidate(1U, rows - 1U, round).id, rank, "wide verify frame lost its last row");
            } else {
                if (!ran) enqueue();
                x.drain();
                hip_ok(hipStreamSynchronize(stream), "wide verify reply");
                const auto& got = reply.reply();
                expect(got.mismatch == (mismatch ? 1U : 0U) && got.control.cycle == round &&
                           got.control.step == 2U * round + 1U && got.control.replay_flag == 6U &&
                           got.control.table_version == 3U * round,
                       rank, "wide verify control changed");
                bool picks = true;
                for (unsigned r = 0; r < rows; ++r) {
                    const auto wanted = spec::merge_pair_verify_row(candidate(0U, r, round), candidate(1U, r, round), 0U);
                    picks = picks && got.picks[r].id == wanted.id && got.picks[r].flag == wanted.flag;
                }
                expect(picks, rank, "wide verify picks or flags changed");
            }
            total_messages += messages;
            expect(x.sent() == total_messages, rank, "wide verify sequence drifted");
        }
        expect(graphs.runs() > graphs.instantiations(), rank, "wide verify graphs did not replay");
    });
}

}  // namespace

int main() {
    try {
        test_interleaved();
        test_refused_with_pending_send();
        test_corrupt_fails();
        test_stream_ordered_host();
        test_replay_round();
        test_wide_verify_round();
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("%s host exchange tests\n", failures.load() ? "FAIL" : "PASS");
    return failures.load() ? 1 : 0;
}
