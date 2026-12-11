#pragma once
// Device side of the fixed WMMA determinism trace (core/bf16_fixed_trace.hpp). STRIX_HIP_BF16_FIXED_TRACE=<prefix>
// turns it on (default off: one static bool per fixed call, no launch, no allocation). Every traced call enqueues on
// its own stream: reserve (device atomic slot, graph-capture safe) -> input digest -> the unchanged GEMM -> input and
// output digests. The records live in coherent host memory and are written to <prefix>.<pid>.bin at exit;
// STRIX_HIP_BF16_FIXED_TRACE_RECORDS sets the capacity (default 2M records, 160 MB). Call bf16_fixed_trace_receipt
// before any graph capture: it allocates the buffers (no allocation happens inside a capture). The file is written at
// exit or on SIGTERM / SIGINT (runners stop servers with a signal).

#include "core/bf16_fixed_trace.hpp"
#include "core/dense_row_plan.hpp"
#include "strix/env_flags.hpp"

#include <hip/hip_runtime.h>

#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <ostream>
#include <string_view>
#include <span>
#include <string>
#include <unordered_map>

#if defined(_WIN32)
#include <process.h>
#define STRIX_FIXED_TRACE_PID _getpid()
#else
#include <unistd.h>
#define STRIX_FIXED_TRACE_PID getpid()
#endif

namespace strix::core::fixed_trace {

inline constexpr unsigned kDigestThreads = 256U;
inline constexpr unsigned kNoSlot = 0xFFFFFFFFU;
inline constexpr unsigned kCells = 1U << 22U;  // per-call slot cells (16 MiB); a captured call keeps its cell

struct Meta {
    std::uint32_t call, stream, K, M, members, pitch, align, placement;
    std::uint32_t weights[kMaxMembers];
    std::uint32_t N[kMaxMembers];
};

struct DigestArgs {
    const std::uint32_t* input;
    const std::uint32_t* output[kMaxMembers];
    const std::uint32_t* weights[kMaxMembers];  // row 0 of each member (pre pass only)
    std::uint32_t N[kMaxMembers];
    std::uint32_t K, M, members;
    bool post;  // false: input digest before the call; true: input after + every member's output
};

static __global__ __launch_bounds__(kDigestThreads)
void reserve_kernel(Record* records, unsigned long long* cursor, unsigned* cell, std::uint32_t capacity, Meta meta) {
    __shared__ unsigned base;
    const unsigned count = meta.M * meta.members;
    if (threadIdx.x == 0U) {
        const auto start = atomicAdd(cursor, static_cast<unsigned long long>(count));
        base = start + count <= capacity ? static_cast<unsigned>(start) : kNoSlot;
        *cell = base;
    }
    __syncthreads();
    if (base == kNoSlot) return;
    for (unsigned i = threadIdx.x; i < count; i += kDigestThreads) {
        const unsigned member = i / meta.M, row = i % meta.M;
        Record& r = records[base + i];
        r.magic = 0U;
        r.call = meta.call;
        r.weights = meta.weights[member];
        r.stream = meta.stream;
        r.K = meta.K;
        r.N = meta.N[member];
        r.M = meta.M;
        r.row = row;
        r.member = member;
        r.pitch = meta.pitch;
        r.align = meta.align;
        r.placement = meta.placement;
        r.in_pre = r.in_post = r.out = r.weights_digest = 0U;
    }
}

// grid (M, 1 + members): y = 0 digests input row x; y = 1 + m digests member m's output row x (post) or, before the
// call, member m's weight row 0 (block x = 0 only; stored in every row record of the member).
static __global__ __launch_bounds__(kDigestThreads)
void digest_kernel(Record* records, const unsigned* cell, DigestArgs args) {
    __shared__ std::uint64_t partial[kDigestThreads];
    const unsigned base = *cell;
    if (base == kNoSlot) return;
    const unsigned row = blockIdx.x, which = blockIdx.y;
    if (which != 0U && !args.post && row != 0U) return;
    const std::uint32_t* data = which == 0U ? args.input + static_cast<std::size_t>(row) * args.K :
        args.post ? args.output[which - 1U] + static_cast<std::size_t>(row) * args.N[which - 1U] :
        args.weights[which - 1U];
    const unsigned words = which == 0U ? args.K : args.post ? args.N[which - 1U] : args.K / 2U;
    std::uint64_t sum = 0U;
    for (unsigned i = threadIdx.x; i < words; i += kDigestThreads) sum += mix(data[i], i);
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned stride = kDigestThreads / 2U; stride != 0U; stride /= 2U) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x != 0U) return;
    if (which == 0U) {
        for (unsigned m = 0; m < args.members; ++m) {
            Record& r = records[base + m * args.M + row];
            (args.post ? r.in_post : r.in_pre) = partial[0];
        }
        return;
    }
    if (!args.post) {
        for (unsigned r = 0; r < args.M; ++r) records[base + (which - 1U) * args.M + r].weights_digest = partial[0];
        return;
    }
    Record& r = records[base + (which - 1U) * args.M + row];
    r.out = partial[0];
    __threadfence_system();
    r.magic = kRecordMagic;
}

class State {
public:
    static State& get() {
        static State* state = new State();  // never destroyed: the exit hook reads it
        return *state;
    }

    [[nodiscard]] bool on() const noexcept { return on_; }
    // STRIX_HIP_BF16_FIXED_TRACE_SCOPE=all: every dense rows call is recorded (path code in Record::placement), not
    // only the fixed identity's calls. Default (unset / "fixed"): the v1 records.
    [[nodiscard]] bool all() const noexcept { return on_ && all_; }
    // Nesting depth of a traced wrapper on this thread: a call made inside a traced call is not recorded again.
    [[nodiscard]] static unsigned& depth() noexcept {
        thread_local unsigned nested = 0U;
        return nested;
    }

    // One traced call: reserve + input digest before the GEMM; returns the cell end() must use.
    [[nodiscard]] unsigned* begin(const float* input, unsigned K, unsigned rows,
                                  std::span<const Bf16RowProjection> projections, std::size_t pitch,
                                  unsigned placement, hipStream_t stream) {
        if (!on_ || projections.size() > kMaxMembers || rows == 0U) return nullptr;
        Meta meta{};
        meta.call = calls_.fetch_add(1U, std::memory_order_relaxed);
        meta.K = K;
        meta.M = rows;
        meta.members = static_cast<std::uint32_t>(projections.size());
        meta.pitch = static_cast<std::uint32_t>(pitch);
        meta.align = static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(input) % 256U);
        meta.placement = placement;
        {
            std::lock_guard lock(mutex_);
            meta.stream = ordinal(streams_, stream);
            for (std::size_t m = 0; m < projections.size(); ++m) {
                meta.weights[m] = ordinal(weights_, projections[m].weights);
                meta.N[m] = projections[m].outputs;
            }
        }
        unsigned* cell = cells_ + next_cell_.fetch_add(1U, std::memory_order_relaxed) % kCells;
        hipLaunchKernelGGL(reserve_kernel, dim3(1U), dim3(kDigestThreads), 0, stream, records_device_, cursor_, cell,
                           capacity_, meta);
        launch_digest(cell, input, K, rows, projections, false, stream);
        return cell;
    }

    void end(unsigned* cell, const float* input, unsigned K, unsigned rows,
             std::span<const Bf16RowProjection> projections, hipStream_t stream) {
        if (cell) launch_digest(cell, input, K, rows, projections, true, stream);
    }

    void receipt(std::ostream& out) const {
        out << "strix-hip-bf16-fixed-trace/v1 " << (on_ ? "on" : "off");
        if (on_) out << " capacity=" << capacity_ << " scope=" << (all_ ? "all" : "fixed") << " path=" << path_;
        out << '\n';
    }

private:
    State() {
        const char* prefix = envcfg::text("STRIX_HIP_BF16_FIXED_TRACE");
        if (!prefix || !*prefix) return;
        if (const char* raw = envcfg::text("STRIX_HIP_BF16_FIXED_TRACE_RECORDS"); raw && *raw)
            capacity_ = static_cast<std::uint32_t>(std::strtoul(raw, nullptr, 10));
        if (capacity_ == 0U) return;
        if (const char* scope = envcfg::text("STRIX_HIP_BF16_FIXED_TRACE_SCOPE"); scope && std::string_view(scope) == "all")
            all_ = true;
        path_ = std::string(prefix) + "." + std::to_string(STRIX_FIXED_TRACE_PID) + ".bin";
        void* host = nullptr;
        if (hipHostMalloc(&host, std::size_t{capacity_} * sizeof(Record),
                          hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess)
            return;
        records_host_ = static_cast<Record*>(host);
        std::memset(records_host_, 0, std::size_t{capacity_} * sizeof(Record));
        void* device_records = nullptr;
        if (hipHostGetDevicePointer(&device_records, host, 0U) != hipSuccess) return;
        records_device_ = static_cast<Record*>(device_records);
        if (hipMalloc(reinterpret_cast<void**>(&cursor_), sizeof(unsigned long long)) != hipSuccess ||
            hipMemset(cursor_, 0, sizeof(unsigned long long)) != hipSuccess ||
            hipMalloc(reinterpret_cast<void**>(&cells_), sizeof(unsigned) * kCells) != hipSuccess ||
            hipDeviceSynchronize() != hipSuccess)
            return;
        on_ = true;
        std::atexit([] { State::get().dump(true); });
        // A runner that stops the server with SIGTERM / SIGINT skips atexit: write what has landed (a record is
        // complete once its magic is set, after the output digest), then the previous disposition runs. Diagnostic
        // only (not async-signal-safe; no device synchronisation in the handler).
        for (const int sig : {SIGTERM, SIGINT}) {
            const auto previous = std::signal(sig, [](int raised) {
                State::get().dump(false);
                const auto chained = State::get().previous(raised);
                std::signal(raised, chained == SIG_ERR ? SIG_DFL : chained);
                std::raise(raised);
            });
            (sig == SIGTERM ? previous_term_ : previous_int_) = previous;
        }
    }

    using Handler = void (*)(int);
    [[nodiscard]] Handler previous(int sig) const noexcept { return sig == SIGTERM ? previous_term_ : previous_int_; }

    template <class Key>
    static std::uint32_t ordinal(std::unordered_map<Key, std::uint32_t>& map, Key key) {
        return map.try_emplace(key, static_cast<std::uint32_t>(map.size())).first->second;
    }

    void launch_digest(const unsigned* cell, const float* input, unsigned K, unsigned rows,
                       std::span<const Bf16RowProjection> projections, bool post, hipStream_t stream) const {
        DigestArgs args{};
        args.input = reinterpret_cast<const std::uint32_t*>(input);
        args.K = K;
        args.M = rows;
        args.members = static_cast<std::uint32_t>(projections.size());
        args.post = post;
        for (std::size_t m = 0; m < projections.size(); ++m) {
            args.output[m] = reinterpret_cast<const std::uint32_t*>(projections[m].output);
            args.weights[m] = reinterpret_cast<const std::uint32_t*>(projections[m].weights);
            args.N[m] = projections[m].outputs;
        }
        const dim3 grid(rows, 1U + args.members);
        hipLaunchKernelGGL(digest_kernel, grid, dim3(kDigestThreads), 0, stream, records_device_, cell, args);
    }

    void dump(bool synchronize) {
        if (!on_ || dumped_.exchange(true)) return;
        if (synchronize) (void)hipDeviceSynchronize();
        std::vector<Record> kept;
        std::size_t incomplete = 0U;
        for (std::uint32_t i = 0; i < capacity_; ++i) {
            const Record& r = records_host_[i];
            if (r.magic == kRecordMagic) kept.push_back(r);
            else if (r.M != 0U) ++incomplete;
        }
        unsigned long long reserved = 0U;
        (void)hipMemcpy(&reserved, cursor_, sizeof(reserved), hipMemcpyDeviceToHost);
        const auto bytes = serialize(kept);
        if (std::FILE* file = std::fopen(path_.c_str(), "wb")) {
            std::fwrite(bytes.data(), 1U, bytes.size(), file);
            std::fclose(file);
        }
        std::fprintf(stderr, "strix-hip-bf16-fixed-trace/v1 written=%zu incomplete=%zu reserved=%llu capacity=%u "
                     "calls=%u cells_wrapped=%d path=%s\n", kept.size(), incomplete, reserved, capacity_,
                     calls_.load(), next_cell_.load() > kCells ? 1 : 0, path_.c_str());
    }

    bool on_ = false;
    bool all_ = false;
    std::atomic<bool> dumped_{false};
    Handler previous_term_ = SIG_DFL;
    Handler previous_int_ = SIG_DFL;
    std::uint32_t capacity_ = 2U << 20U;
    std::string path_;
    Record* records_host_ = nullptr;
    Record* records_device_ = nullptr;
    unsigned long long* cursor_ = nullptr;
    unsigned* cells_ = nullptr;
    std::atomic<std::uint32_t> calls_{0U};
    std::atomic<std::uint32_t> next_cell_{0U};
    std::mutex mutex_;
    std::unordered_map<hipStream_t, std::uint32_t> streams_;
    std::unordered_map<const std::uint16_t*, std::uint32_t> weights_;
};

// Startup receipt; allocates the trace buffers when the switch is set (call before any capture).
inline void bf16_fixed_trace_receipt(std::ostream& out) { State::get().receipt(out); }

}  // namespace strix::core::fixed_trace
