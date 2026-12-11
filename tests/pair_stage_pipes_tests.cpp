// Interleaved virtual-stage seam (include/strix/pair/stage_map.hpp): StageMap, balance_map and StagePipes over
// loopback transports with random delays (no deadlock with two slots per direction, order and CRC kept, ACK =
// consumption), and wire v3 byte identity with a plain Pipe at v = 1.
#include "strix/pair/stage_map.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace {
static_assert(!std::is_move_constructible_v<strix::pair::StagePipes>, "receive validator requires a stable owner");
static_assert(!std::is_move_assignable_v<strix::pair::StagePipes>, "receive validator requires a stable owner");

void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }
// One ordered byte stream (one direction of a loopback transport).
class Stream {
public:
    void send(std::span<const std::byte> data) {
        std::lock_guard lock(mutex_);
        bytes_.insert(bytes_.end(), data.begin(), data.end());
        if (record_) log_.insert(log_.end(), data.begin(), data.end());
        cv_.notify_all();
    }
    void receive(std::span<std::byte> data) {
        std::unique_lock lock(mutex_);
        cv_.wait(lock, [&] { return aborted_ || bytes_.size() >= data.size(); });
        if (aborted_) throw std::runtime_error("loopback aborted");
        std::copy_n(bytes_.begin(), data.size(), data.begin());
        bytes_.erase(bytes_.begin(), bytes_.begin() + static_cast<std::ptrdiff_t>(data.size()));
    }
    void abort() { std::lock_guard lock(mutex_); aborted_ = true; cv_.notify_all(); }
    void record() { record_ = true; }
    std::vector<std::byte> log() { std::lock_guard lock(mutex_); return log_; }
private:
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<std::byte> bytes_;
    std::vector<std::byte> log_;
    bool aborted_ = false, record_ = false;
};
// A full-duplex channel: a -> b and b -> a.
struct Channel {
    Stream ab, ba;
    void abort() { ab.abort(); ba.abort(); }
    strix::pair::PipeLink end(unsigned side) {
        auto& out = side == 0U ? ab : ba;
        auto& in = side == 0U ? ba : ab;
        return {[&out](std::span<const std::byte> d) { out.send(d); }, [&in](std::span<std::byte> d) { in.receive(d); },
            [this] { abort(); }};
    }
};
std::byte pattern(std::uint64_t chunk, std::uint32_t boundary, std::size_t i) {
    return static_cast<std::byte>((chunk * 131U + boundary * 17U + i * 7U) & 0xffU);
}
std::size_t payload_bytes(std::uint64_t chunk, std::uint32_t boundary) { return 64U + chunk * 3U + boundary; }
strix::pair::PipeOptions options() {
    strix::pair::PipeOptions out;
    out.validate = [](const strix::pair::PipeHeader& header, std::uint64_t sequence) {
        if (header[0] != 0x5345414dULL || header[1] != sequence) throw std::runtime_error("engine header mismatch");
        return static_cast<std::size_t>(header[3]);
    };
    return out;
}
// How a rank orders its frames: the shared form (load, release at the load fence, then save) or a wrong form that
// StagePipes must refuse with a logic_error instead of hanging.
enum class Form { release_at_load, hold_input, hold_output, throw_in_load };
// Runs all ranks through the shared order; returns the last stage's chunk order.
std::vector<std::uint64_t> run(const strix::pair::StageMap& map, std::uint64_t chunks, unsigned seed,
    Channel* forward_log = nullptr, std::size_t extra_bytes = 0, Form form = Form::release_at_load) {
    Channel forward, reverse;
    Channel& fwd = forward_log ? *forward_log : forward;
    std::vector<std::unique_ptr<Channel>> links;
    for (unsigned rank = 0; rank < map.world; ++rank) links.push_back(std::make_unique<Channel>());
    std::vector<std::uint64_t> finished;
    std::atomic<bool> failed{false};
    std::string error;
    std::mutex error_mutex;
    const auto size = [&](std::uint64_t chunk, std::uint32_t boundary) {
        return payload_bytes(chunk, boundary) + (boundary == 0U ? extra_bytes : 0U);
    };
    const auto rank_body = [&](unsigned rank) {
        using strix::pair::StagePipes;
        std::unique_ptr<StagePipes> owner;  // outlives the catch: the failing rank names its cause before its pipes abort the links
        try {
            std::mt19937 rng(seed * 2U + rank);
            if (map.world == 2U) {
                owner = std::make_unique<StagePipes>(rank, map, chunks, fwd.end(rank), reverse.end(rank), options());
            } else {
                const auto previous = rank == 0U ? map.world - 1U : rank - 1U;
                owner = std::make_unique<StagePipes>(rank, map, chunks,
                    strix::pair::StagePipeLinks{links[rank]->end(0U), links[previous]->end(1U)}, options());
            }
            auto& pipes = *owner;
            for (const auto step : pipes.order()) {
                if (rng() % 4U == 0U) {  // short random delay (sleep_for rounds up to a scheduler tick on some hosts)
                    const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(rng() % 60U);
                    while (std::chrono::steady_clock::now() < until) std::this_thread::yield();
                }
                const bool has_out = step.stage + 1U < map.stages();
                if (form == Form::hold_output && has_out && step.stage > 0U)
                    (void)pipes.acquire_out(step.chunk, step.stage);  // output held while waiting for the input
                if (form == Form::throw_in_load && step.stage > 0U) {
                    try {  // the engine's load fails with the frame in scope: no ACK, the pipes refuse from now on
                        auto in = pipes.load_in(step.chunk, step.stage - 1U);
                        throw std::runtime_error("injected load failure");
                    } catch (const std::runtime_error&) {}
                    require(!pipes.holds_input(), "abandoned frame is not held");
                }
                std::optional<StagePipes::InFrame> held;
                if (step.stage > 0U) {
                    const auto b = step.stage - 1U;
                    auto in = pipes.load_in(step.chunk, b);
                    require(pipes.holds_input() && in.held(), "input frame held in scope");
                    require(in.frame().payload.size() == size(step.chunk, b), "payload size kept");
                    for (std::size_t i = 0; i < in.frame().payload.size(); ++i)
                        require(in.frame().payload[i] == pattern(step.chunk, b, i), "payload bytes kept");
                    if (form == Form::hold_input) held.emplace(std::move(in));
                    else if (step.chunk % 2U == 0U) in.release();  // explicit at the fence; odd chunks: scope exit
                }
                require(form == Form::hold_input || !pipes.holds_input(), "input released before the output acquire");
                if (has_out) {
                    auto& out = pipes.acquire_out(step.chunk, step.stage);
                    out.header[0] = 0x5345414dULL;
                    out.header[3] = size(step.chunk, step.stage);
                    out.resize(size(step.chunk, step.stage));
                    for (std::size_t i = 0; i < out.payload.size(); ++i) out.payload[i] = pattern(step.chunk, step.stage, i);
                    pipes.release_out(step.chunk, step.stage);
                } else {
                    finished.push_back(step.chunk);
                }
                if (held) held->release();  // release at step end: the k-pf2xd v=3 form
            }
            pipes.finish();
        } catch (const std::exception& e) {
            std::lock_guard lock(error_mutex);
            if (!failed.exchange(true)) error = e.what();
            fwd.abort(); reverse.abort();
            for (const auto& link : links) link->abort();
        }
    };
    std::vector<std::thread> ranks;
    for (unsigned rank = 0; rank < map.world; ++rank) ranks.emplace_back(rank_body, rank);
    for (auto& rank : ranks) rank.join();
    if (failed) throw std::runtime_error("stage pipes run failed: " + error);
    return finished;
}
} // namespace

int main() try {
    using strix::pair::StageMap;
    using strix::pair::StageCut;
    {  // StageMap text / parse / ownership
        const auto map = StageMap::parse("0,8,15,23,30,38,45,53,60", 60U);
        require(map.stages() == 8U && map.virtual_stages() == 4U && map.text() == "0,8,15,23,30,38,45,53,60", "parse/text");
        require(map.owns(0U, 0U) && map.owns(1U, 8U) && map.owns(0U, 15U) && map.owns(1U, 59U), "ownership alternates");
        const auto single = StageMap::single(StageCut(22U, true), 48U);
        require(single.text() == "0,22.5,48" && single.stage_of(22U) == 0U && single.stage_of(23U) == 1U, "half cut keeps the cut layer's state on A");
        using Runs = std::vector<std::pair<std::uint32_t, std::uint32_t>>;
        const auto q4 = StageMap::parse("0,6,12,19,26,33,40", 40U);  // Qwen4 40L, v = 3
        require(q4.state_runs(1U) == Runs{{6U, 12U}, {19U, 26U}, {33U, 40U}}, "state runs: one per owned stage (rank 1)");
        require(q4.state_runs(0U) == Runs{{0U, 6U}, {12U, 19U}, {26U, 33U}}, "state runs: one per owned stage (rank 0)");
        require(single.state_runs(1U) == Runs{{23U, 48U}} && single.state_runs(0U) == Runs{{0U, 23U}},
            "state runs follow state_begin at a half cut");
        const auto halves = StageMap::parse("0,10.5,20,30.5,40", 40U);
        require(halves.state_runs(1U) == Runs{{11U, 20U}, {31U, 40U}}, "state runs at half cuts inside a v = 2 map");
        bool threw = false;
        try { (void)StageMap::parse("0,10,20,30", 30U); } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "odd stage count rejected");
        threw = false;
        try { (void)StageMap::parse("0,10,20", 30U); } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "wrong endpoint rejected");
        require(StageMap::parse("0,24,48", 48U).fnv() != StageMap::parse("0,23,48", 48U).fnv(), "map FNV differs");
    }
    {  // balance_map: uniform MiniMax-like 60 layers (v = 5) and a Qwen-like 48 layers with a head tail
        const std::vector<double> mm(60U, 81.0);
        require(strix::pair::balance_map(mm, 0.0, 5U, [](std::uint32_t) { return true; }).text() == "0,6,12,18,24,30,36,42,48,54,60",
            "uniform 60 layers in 10 stages");
        std::vector<double> qwen(48U, 50.0);
        for (std::uint32_t l = 3; l < 48U; l += 4U) qwen[l] = 80.0;  // every 4th layer full attention, rest GDN
        const auto q = strix::pair::balance_map(qwen, 120.0, 2U, [](std::uint32_t) { return true; });
        require(q.stages() == 4U && q.cuts.back().layer == 48U && q.cuts[3].layer > 36U, "head tail shortens the last stage");
        const auto odd = strix::pair::balance_map(qwen, 0.0, 2U, [](std::uint32_t l) { return l % 2U == 0U; });
        for (const auto& cut : odd.cuts) require(cut.layer % 2U == 0U, "legal cuts only");
    }
    {  // v = 1: frames stay wire v3, byte-identical to a plain Pipe
        const auto map = StageMap::single(StageCut(24U), 48U);
        Channel staged;
        staged.ab.record();
        staged.ba.record();
        (void)run(map, 3U, 7U, &staged);
        Channel plain;
        plain.ab.record();
        plain.ba.record();
        const auto rank_body = [&](unsigned rank) {
            strix::pair::Pipe pipe(rank, 3U, plain.end(rank).send, plain.end(rank).receive, [&] { plain.abort(); }, options());
            for (std::uint64_t c = 0; c < 3U; ++c) {
                auto& frame = pipe.acquire(c);
                if (rank == 0U) {
                    frame.header[0] = 0x5345414dULL; frame.header[1] = c; frame.header[41] = 3U;
                    frame.header[3] = payload_bytes(c, 0U);
                    frame.resize(payload_bytes(c, 0U));
                    for (std::size_t i = 0; i < frame.payload.size(); ++i) frame.payload[i] = pattern(c, 0U, i);
                }
                pipe.release(c);
            }
            pipe.finish(3U);
        };
        std::thread r0(rank_body, 0U), r1(rank_body, 1U);
        r0.join(); r1.join();
        require(staged.ab.log() == plain.ab.log(), "v=1 forward bytes identical to a plain pipe (wire v3)");
        require(staged.ba.log() == plain.ba.log(), "v=1 ACK bytes identical to a plain pipe (wire v3)");
    }
    {  // At least 1,000 random schedules, including partial groups after a full group.
        const std::array<const char*, 4> maps{"0,24,48", "0,12,24,36,48", "0,8,16,24,32,40,48", "0,5,10,15,20,25,30,35,40,45,48"};
        const std::array<std::uint64_t, 6> chunk_counts{2U, 3U, 4U, 5U, 7U, 8U};
        unsigned runs = 0;
        for (unsigned seed = 0; runs < 1000U; ++seed)
            for (const auto* text : maps)
                for (const auto chunks : chunk_counts) {
                    const auto map = StageMap::parse(text, 48U);
                    const auto done = run(map, chunks, seed);
                    require(done.size() == chunks, "every chunk finished");
                    for (std::uint64_t c = 0; c < chunks; ++c) require(done[c] == c, "last stage in chunk order");
                    ++runs;
                }
        std::printf("stage pipes: %u schedules\n", runs);
    }
    {  // A full piece followed by a partial piece, with payload and CRC checks through both ranks.
        const auto done = run(StageMap::parse("0,12,24,36,48", 48U), 1U, 0U, nullptr, strix::pair::seam_piece_bytes);
        require(done == std::vector<std::uint64_t>{0U}, "multi-piece frame consumed");
    }
    {
        const auto line = StageMap::parse("0,8,16,24", 24U, 3U);
        const auto ring = StageMap::parse("0,4,8,12,16,20,24", 24U, 3U);
        require(line.virtual_stages() == 1U && line.wire_version() == 4U, "three-stage line uses direction headers");
        require(ring.owns(0U, 12U) && ring.owns(1U, 16U) && ring.owns(2U, 23U), "stages wrap from rank 2 to rank 0");
        require(ring.fnv() != StageMap::parse(ring.text(), 24U).fnv(), "same cuts with a different world have different wire identities");
        require(strix::pair::default_stage_map(24U, 5U, 2U, 4U, 3U).cuts == ring.cuts, "balanced three-rank ring");
        for (const auto& map : {line, ring})
            for (unsigned seed = 0; seed < 12U; ++seed)
                require(run(map, 7U, seed) == std::vector<std::uint64_t>{0, 1, 2, 3, 4, 5, 6}, "three ranks preserve every seam and chunk");
        strix::pair::PipelineCost cost;
        cost.fixed_ms = 6.0;
        cost.hop_latency_ms = 1.0;
        require(strix::pair::interleaved_wall_ms(4U, 1U, 1U, cost, 4U, 3U) == 14.0, "three-stage line wall");
        require(std::isfinite(strix::pair::interleaved_wall_ms(7U, 1U, 2U, cost, 4U, 3U)), "three-rank ring wall");
    }
    for (const std::size_t word : {42U, 43U, 44U}) {  // Reject malformed v4 headers before engine validation.
        const auto map = StageMap::parse("0,12,24,36,48", 48U);
        Channel f, r;
        std::atomic<unsigned> engine_calls{0U};
        auto opts = options();
        opts.validate = [&](const strix::pair::PipeHeader&, std::uint64_t) -> std::size_t {
            ++engine_calls;
            throw std::runtime_error("engine validator reached");
        };
        strix::pair::StagePipes pipes(1U, map, 1U, f.end(1U), r.end(1U), opts);
        strix::pair::PipeHeader header{};
        header[42] = 4U;
        header[44] = map.fnv();
        header[word] ^= 1U;
        f.ab.send(std::as_bytes(std::span(header)));
        bool threw = false;
        try { (void)pipes.load_in(0U, 0U); } catch (const std::runtime_error&) { threw = true; }
        require(threw && engine_calls == 0U, "malformed v4 header rejected before engine validation");
    }
    {  // k-pf2run regression: holding the input across the output acquire (release at step end, the Qwen v=3 form
       // that deadlocked over usb4 in k-tkc4 t1r: a circular wait, two slots per direction) is refused immediately
       // with the named cause instead of hanging; the release-at-load form of the same map and chunk count completes.
        const auto map = StageMap::parse("0,6,12,19,26,33,40", 40U);
        require(run(map, 4U, 7U).size() == 4U, "v=3 4 chunks release-at-load completes");
        std::string what;
        try { (void)run(map, 4U, 7U, nullptr, 0U, Form::hold_input); } catch (const std::runtime_error& e) { what = e.what(); }
        require(what.find("release the step's input frame before acquiring its output") != std::string::npos,
            "hold-and-wait refused with its cause");
    }
    {  // pi-pairguard: the mirror order (output held while waiting for an input) and an exception inside the load
       // scope both fail at once with their cause, on v = 2 and v = 3 maps; neither waits for the peer.
        for (const auto& [text, layers] : {std::pair{"0,12,24,36,48", 48U}, std::pair{"0,6,12,19,26,33,40", 40U}}) {
            const auto map = StageMap::parse(text, layers);
            for (const auto& [form, cause] : {std::pair{Form::hold_output, "release the output frame before waiting for an input"},
                                              std::pair{Form::throw_in_load, "an input frame was abandoned by an exception"}}) {
                std::string what;
                try { (void)run(map, 4U, 3U, nullptr, 0U, form); } catch (const std::runtime_error& e) { what = e.what(); }
                if (what.find(cause) == std::string::npos)
                    throw std::runtime_error(std::string("wrong frame order not refused with its cause: ") + text + " got [" + what + "]");
            }
        }
    }
    {  // out-of-order use is refused
        const auto map = StageMap::parse("0,12,24,36,48", 48U);
        Channel f, r;
        strix::pair::StagePipes pipes(0U, map, 4U, f.end(0U), r.end(0U), options());
        bool threw = false;
        try { (void)pipes.acquire_out(1U, 0U); } catch (const std::logic_error&) { threw = true; }
        require(threw && pipes.sequence(1U, 2U) == 5U && pipes.count(0U) == 8U && pipes.count(1U) == 4U, "order enforced");
        f.abort(); r.abort();
    }
    {  // A release without its acquire, and finish() before the shared order completed (no frame held, no traffic
       // that could end a wait), fail at once with their cause instead of publishing or waiting.
        const auto map = StageMap::parse("0,12,24,36,48", 48U);
        Channel f, r;
        strix::pair::StagePipes pipes(0U, map, 4U, f.end(0U), r.end(0U), options());
        std::string what;
        try { pipes.release_out(0U, 0U); } catch (const std::logic_error& e) { what = e.what(); }
        require(what.find("not acquired") != std::string::npos, "release without acquire refused");
        what.clear();
        try { pipes.finish(); } catch (const std::logic_error& e) { what = e.what(); }
        require(what.find("finish before every frame") != std::string::npos, "finish of an incomplete order refused");
        f.abort(); r.abort();
    }
    std::puts("PASS: pair interleaved stage pipes");
    return 0;
} catch (const std::exception& error) { std::fprintf(stderr, "FAIL: %s\n", error.what()); return 1; }
