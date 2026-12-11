#pragma once

#include <hip/hip_runtime.h>
#include "minimax/pfx/pf_wire.hpp"
#include "strix/hip_check.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace strix::minimax::engine {

// Diagnostic only. All storage (including host records) is allocated at engine
// startup. Never synchronize or allocate while recording the production stream.
struct PrefillTimeline {
    using Clock = std::chrono::steady_clock;
    struct Span {
        const char* category = nullptr;
        std::size_t chunk = 0;
        unsigned layer = 0;
        bool exposed = false;
        std::size_t bytes = 0;  // exposed spans after exchange_received: the message size
    };
    struct HostSpan {
        Clock::time_point before{}, after{};
        const char* category = nullptr;
        std::size_t chunk = 0;
        unsigned layer = 0;
    };
    std::vector<hipEvent_t> events;
    std::vector<Span> spans;
    std::vector<HostSpan> host;
    std::vector<pfx::SlabTiming> slab_messages;  // STRIX_MM_PFX_SLABS only
    std::vector<hipEvent_t> slab_events;
    std::size_t slab_used = 0;
    std::size_t used = 0, host_used = 0, chunk = 0;
    unsigned layer = 0;
    bool full = false, received = false;
    std::size_t received_bytes = 0;
    Clock::time_point start{};
    double pipeline_reuse_wait = 0, host_reuse_wait = 0;

    static void check(hipError_t e) {
        ::strix::hip_check_message(e, "prefill timeline HIP event failure");
    }
    PrefillTimeline(const PrefillTimeline&) = delete;
    PrefillTimeline& operator=(const PrefillTimeline&) = delete;

    PrefillTimeline(std::size_t capacity, std::size_t max_rows, unsigned layers, unsigned scratch_windows, unsigned slabs = 0) {
        const std::size_t chunks = (capacity + max_rows - 1) / max_rows;
        // Enough even with one-window scratch batching (two categories/window),
        // plus linears, posts, MoE calls and exchanges.
        const std::size_t per_layer = 64 + 4 * (((max_rows + 15) / 16 + scratch_windows - 1) / scratch_windows);
        spans.resize(chunks * layers * per_layer + 32);
        host.resize(chunks * layers * 8 + 32);
        if (slabs > 1) {
            slab_messages.resize(chunks * layers * 2 + 32);
            slab_events.resize(slab_messages.size() * strix::xport::kMaxRowSlabs, nullptr);
        }
        events.resize(spans.size() * 2, nullptr);
        try {
            for (auto& e : events) check(hipEventCreate(&e));
            for (auto& e : slab_events) check(hipEventCreate(&e));
        } catch (...) {
            for (const auto e : events) if (e != nullptr) (void)hipEventDestroy(e);
            for (const auto e : slab_events) if (e != nullptr) (void)hipEventDestroy(e);
            throw;
        }
    }
    ~PrefillTimeline() {
        for (const auto e : events) (void)hipEventDestroy(e);
        for (const auto e : slab_events) (void)hipEventDestroy(e);
    }
    void begin() {
        used = host_used = slab_used = 0;
        pipeline_reuse_wait = host_reuse_wait = 0;
        full = received = false;
        start = Clock::now();
    }
    void context(std::size_t c, unsigned l) { chunk = c; layer = l; }
    void mark(const char* category, bool before, hipStream_t stream = nullptr) {
        if (full) return;
        if (used == spans.size()) { full = true; return; }
        if (before) {
            spans[used] = {category, chunk, layer, received, received ? received_bytes : 0};
            received = false;
            received_bytes = 0;
        }
        check(hipEventRecord(events[2 * used + (before ? 0U : 1U)], stream));
        if (!before) ++used;
    }
    std::size_t host_begin(const char* category) {
        return host_begin(category, chunk);
    }
    std::size_t host_begin(const char* category, std::size_t member) {
        if (full || host_used == host.size()) { full = true; return host.size(); }
        const std::size_t i = host_used++;
        host[i] = {Clock::now(), {}, category, member, layer};
        return i;
    }
    void host_end(std::size_t i, bool recv) {
        if (i < host.size()) host[i].after = Clock::now();
        if (recv) received = true;
    }
    // The next span's stream gap is the exposed wait of a module exchange of `bytes` (single-member prefill path).
    void exchange_received(std::size_t bytes) {
        received = true;
        received_bytes = bytes;
    }
    pfx::SlabTiming* slab_message(std::uint64_t sequence, std::size_t bytes, std::size_t slab_bytes) {
        if (slab_bytes == 0 || slab_messages.empty()) return nullptr;
        if (slab_used == slab_messages.size()) { full = true; return nullptr; }
        auto& message = slab_messages[slab_used++];
        message = {};
        message.sequence = sequence;
        message.bytes = bytes;
        message.count = strix::xport::row_slab_count(bytes, slab_bytes);
        return &message;
    }
    static void post_reached(void* user) {
        *static_cast<Clock::time_point*>(user) = Clock::now();
    }
    // The consumer of slab `slab` is about to be enqueued: a GPU event and a host-clock upper bound on its stream arrival.
    void slab_post(pfx::SlabTiming* message, unsigned slab, hipStream_t stream = nullptr) {
        if (message == nullptr) return;
        const auto index = static_cast<std::size_t>(message - slab_messages.data()) * strix::xport::kMaxRowSlabs + slab;
        check(hipEventRecord(slab_events[index], stream));
        // This callback only reads the clock, never calls HIP. It marks stream arrival at the post boundary, not a
        // kernel's first instruction; callback scheduling overhead makes a positive early-post lead conservative.
        check(hipLaunchHostFunc(stream, post_reached, &message->post[slab]));
    }
    static void msa_mark(void* user, const char* label, bool before) {
        static_cast<PrefillTimeline*>(user)->mark(label, before);
    }
    // The existing MoE markers are host callbacks, not timing events. Use
    // just start/combine for one GPU interval per call, after host planning.
    static void moe_mark(const char* label, hipStream_t stream, void* user) {
        auto& t = *static_cast<PrefillTimeline*>(user);
        if (std::strcmp(label, "start") == 0) t.mark("moe", true, stream);
        else if (std::strcmp(label, "combine") == 0) t.mark("moe", false, stream);
    }
    void report(unsigned rank) const {
        const double wall = std::chrono::duration<double>(Clock::now() - start).count();
        struct Total { const char* category = nullptr; double seconds = 0; std::size_t count = 0; };
        std::array<Total, 64> totals{};
        double busy = 0, idle = 0, exposed = 0, recv_host = 0, send_host = 0;
        std::vector<double> msg_gap;  // per module exchange (bytes known): exposed wait in seconds
        std::size_t msg_bytes = 0;
        const auto elapsed = [&](std::size_t a, std::size_t b) {
            float ms = 0;
            check(hipEventElapsedTime(&ms, events[a], events[b]));
            return static_cast<double>(ms) * 0.001;
        };
        for (std::size_t i = 0; i < used; ++i) {
            const double seconds = elapsed(2 * i, 2 * i + 1);
            busy += seconds;
            for (auto& t : totals) {
                if (t.category == nullptr) t.category = spans[i].category;
                if (std::strcmp(t.category, spans[i].category) == 0) {
                    t.seconds += seconds;
                    ++t.count;
                    break;
                }
            }
            if (i != 0) {
                const double gap = std::max(0.0, elapsed(2 * i - 1, 2 * i));
                idle += gap;
                if (spans[i].exposed) exposed += gap;
                if (spans[i].exposed && spans[i].bytes != 0) {
                    msg_gap.push_back(gap);
                    msg_bytes += spans[i].bytes;
                }
            }
        }
        for (std::size_t i = 0; i < host_used; ++i) {
            const double s = std::chrono::duration<double>(host[i].after - host[i].before).count();
            if (std::strcmp(host[i].category, "recv") == 0) recv_host += s;
            else send_host += s;
        }
        std::printf("pftimeline rank %u: wall %.6f s | gpu-busy %.6f s | gpu-idle (gaps between consecutive recorded intervals on the stream) %.6f s\n", rank, wall, busy, idle);
        for (const auto& t : totals) if (t.category != nullptr)
            std::printf("pftimeline rank %u: %s %.6f s count %zu\n", rank, t.category, t.seconds, t.count);
        std::printf("pftimeline rank %u: exposed-exchange-wait %.6f s | host recv-wait %.6f s | host send %.6f s%s\n",
                    rank, exposed, recv_host, send_host, full ? " | POOL EXHAUSTED: recording stopped (partial totals)" : "");
        if (!msg_gap.empty()) {
            std::vector<double> g = msg_gap;
            std::sort(g.begin(), g.end());
            double sum = 0;
            for (const double x : g) sum += x;
            const double mb = static_cast<double>(msg_bytes) / static_cast<double>(g.size()) / 1e6;
            const double med = (g[(g.size() - 1) / 2] + g[g.size() / 2]) * 0.5;
            std::printf("pftimeline rank %u: exchanges %zu, %.1f MB each: exposed wait sum %.6f s, median %.3f ms, p90 %.3f ms, "
                        "max %.3f ms; bytes / median wait = %.2f GB/s per direction\n",
                        rank, g.size(), mb, sum, med * 1e3, g[g.size() * 9 / 10] * 1e3, g.back() * 1e3,
                        mb / 1e3 / std::max(med, 1e-9));
        }
        // report() follows the module drain() and a device synchronization: receive-side records and stream callbacks are done.
        std::vector<double> early_leads;
        const auto ms = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        for (std::size_t i = 0; i < slab_used; ++i) {
            const auto& message = slab_messages[i];
            const auto last_flag = message.flag[message.count - 1];
            early_leads.push_back(ms(message.post[0], last_flag));
            std::printf("pftimeline rank %u: slab-message sequence %llu bytes %zu slabs %u last-byte-ms %.6f last-flag-ms %.6f "
                        "early-post-lead-ms %.6f\n",
                        rank, static_cast<unsigned long long>(message.sequence), message.bytes, message.count,
                        ms(start, message.last_byte), ms(start, last_flag), ms(message.post[0], last_flag));
            for (unsigned k = 0; k < message.count; ++k) {
                float event_ms = 0;
                check(hipEventElapsedTime(&event_ms, slab_events[i * strix::xport::kMaxRowSlabs], slab_events[i * strix::xport::kMaxRowSlabs + k]));
                std::printf("pftimeline rank %u: slab-message sequence %llu slab %u flag-ms %.6f post-start-offset-ms %.6f "
                            "post-start-from-last-byte-ms %.6f post-event-from-slab0-ms %.6f\n",
                            rank, static_cast<unsigned long long>(message.sequence), k, ms(start, message.flag[k]),
                            ms(last_flag, message.post[k]), ms(message.last_byte, message.post[k]), static_cast<double>(event_ms));
            }
        }
        if (!early_leads.empty()) {
            std::sort(early_leads.begin(), early_leads.end());
            const std::size_t mid = early_leads.size() / 2;
            const double median = early_leads.size() % 2 != 0 ? early_leads[mid] : (early_leads[mid - 1] + early_leads[mid]) * 0.5;
            std::printf("pftimeline rank %u: slab-messages %zu early-post-lead-ms median %.6f "
                        "(last slab flag minus slab-0 post marker; conservative host-callback bound on the GPU event)\n",
                        rank, early_leads.size(), median);
        }
        std::printf("pftimeline rank %u: pipeline reuse-wait %.6f s | ordinary host reuse-wait %.6f s (grouped units only; worker time may overlap compute)\n",
                    rank, pipeline_reuse_wait, host_reuse_wait);
        std::fflush(stdout);
    }
};

}  // namespace strix::minimax::engine
