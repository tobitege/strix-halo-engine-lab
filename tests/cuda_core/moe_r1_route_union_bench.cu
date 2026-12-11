// No-model identity fixture and bench of the R1 MoE decode route + plan forms (moe_core/r1_route.hpp):
//   ROUTED  gate_up with an inline checked route (no route launch) vs the route launch + gate_up + down_combine:
//           ids, weights, status, activations and outputs bitwise, rows 1 and 3, two route policies (selection order /
//           float keys, ascending ids / ordered keys), a failed row (non-finite logit).
//   UNION   expert-union gate_up / down vs the rows launches: activations and outputs bitwise for 2..16 rows, routes with
//           distinct, shared and repeated experts, a failed row, an invalid id and a row the step block marks invalid;
//           the inline-routed union vs route launch + union.
//   TIME    (unless --check-only) graph-captured decode visits on synthetic top-8 experts (hidden 2304, intermediate
//           1152, 128 experts; 16 rotating route sets so expert bytes come from DRAM):
//           r1: route launch + gate_up + down (no PDL) | the same with PDL R1 entries | routed gate_up + down (PDL);
//           union: direct rows vs both union projections (PDL); plan: rows vs the shared decode plan (same scratch).
//           Both cover R = 4, 8 and 16 on uniform and correlated routes.
//   REPLAY  optional --routes FILE (repeatable), strix-route-file/v1 from a route tap. Replay ids and FP32 weights with
//           synthetic activations and experts. Timing is enabled unless --check-only. RESULT PASS requires every identity
//           line to be EQUAL and every requested file to provide compatible records.
//   --verify-window-only compares the prepared small-window union with serial one-row identity,
//   then times R=1..8 against the incumbent decode plan on the same routes. R=1 is a control.
//   --expert-batch-decode-only compares grouped gate/up and down against packed rows at R=8/17/32/33/64.
//   --small-union-only checks the compact CUDA window against serial packed rows, then times it against
//   the incumbent packed dispatch with the same route trace (uniform, correlated, or --routes FILE).

#include "cuda/core/common.cuh"
#include "moe_core/microscaled_expert_batch_decode.hpp"
#include "moe_core/route_wave_kernel.hpp"
#include "../moe_core/route_replay.hpp"
#include "../moe_core/verify_union_reference.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

namespace packed = strix::weight::microscaled;
namespace r1 = strix::moe_core::microscaled_r1;
namespace route = strix::moe_core::r1_route;
namespace grouped = strix::moe_core::device_grouped;
namespace moe = strix::moe;
using packed::MatrixFormat;
using strix::test::RouteSample;

constexpr unsigned kHidden = 2304, kInter = 1152, kExperts = 128, kTop = 8, kSets = 16, kMax = route::kMaxUnionRows;

// Two checked route policies of the R1 decode shape (data of this bench, not a model).
struct SelectionPolicy {
    static constexpr moe::RoutePolicy value{moe::RouteScore::sigmoid, true, moe::RouteKey::float_serial,
                                            moe::RouteOrder::selection, kExperts, kTop, 1U, 1U, true, true, 1e-20F, 2.5F};
};
struct AscendingPolicy {
    static constexpr moe::RoutePolicy value{moe::RouteScore::sigmoid, true, moe::RouteKey::ordered_bits,
                                            moe::RouteOrder::ascending_id, kExperts, kTop, 1U, 1U, true, true, 1e-20F, 1.0F};
};
struct Math {
    __host__ __device__ static float exp(float v) { return ::expf(v); }
};
using Traits = moe::RouteWaveTraits<true>;

bool g_fail = false;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA error %s: %s\nRESULT FAIL\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Rng {
    std::uint64_t s;
    std::uint32_t operator()() {
        s ^= s << 13U;
        s ^= s >> 7U;
        s ^= s << 17U;
        return static_cast<std::uint32_t>(s >> 11U);
    }
    float uniform(float lo, float hi) { return lo + (hi - lo) * static_cast<float>((*this)() & 0xffffffU) / 16777216.0F; }
};

template <class T>
T* device(std::size_t n) {
    T* p = nullptr;
    check(cudaMalloc(&p, std::max<std::size_t>(n, 1U) * sizeof(T)), "malloc");
    return p;
}
template <class T>
T* upload(const std::vector<T>& host) {
    T* p = device<T>(host.size());
    check(cudaMemcpy(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
}
template <class T>
std::vector<T> download(const T* p, std::size_t n) {
    std::vector<T> host(n);
    check(cudaMemcpy(host.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return host;
}
template <class T>
void fill(T* p, std::size_t n, T value) {
    check(cudaMemcpy(p, std::vector<T>(n, value).data(), n * sizeof(T), cudaMemcpyHostToDevice), "fill");
}
template <class T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

template <MatrixFormat F>
struct Pack {
    static constexpr unsigned ratio = F == MatrixFormat::nvfp4 ? 2U : 1U, block = F == MatrixFormat::nvfp4 ? 16U : 32U;
    static packed::PackedMatrix matrix(Rng& rng, unsigned rows, unsigned cols, packed::RowOrder order) {
        std::vector<std::uint8_t> codes(std::size_t{rows} * cols / ratio), scales(std::size_t{rows} * cols / block);
        for (auto& c : codes) {
            c = static_cast<std::uint8_t>(rng());
            if constexpr (F == MatrixFormat::mxfp8) {
                if ((c & 0x7fU) == 0x7fU) c = static_cast<std::uint8_t>(c & 0xf0U);  // no E4M3 NaN
            }
        }
        for (auto& s : scales) {
            s = F == MatrixFormat::nvfp4 ? static_cast<std::uint8_t>(0x30U + rng() % 16U)
                                         : static_cast<std::uint8_t>(120U + rng() % 12U);
        }
        return {upload(codes), upload(scales), rows, cols, F == MatrixFormat::nvfp4 ? 1.0F / 64.0F : 1.0F, order};
    }
};

// Device state of one format: experts, inputs and two independent sets of route / output buffers (arms A and B).
struct Arm {
    unsigned *ids, *status;
    float *weights, *output;
    std::uint16_t* activation;
};

struct Bench {
    grouped::ExpertWeights* matrices;
    std::uint64_t expert_bytes;
    float *input, *logits, *bias;  // input [kMax][hidden]; logits [kSets][kMax][experts]
    Arm a, b;
    strix::exec::StepBlock* step;
};

template <MatrixFormat F>
Bench make(unsigned capacity = kMax) {
    Rng rng{F == MatrixFormat::nvfp4 ? 0x5eed41ULL : 0x5eed43ULL};
    std::vector<grouped::ExpertWeights> experts(kExperts);
    for (auto& e : experts) {
        e.gate_up = Pack<F>::matrix(rng, 2U * kInter, kHidden, packed::RowOrder::interleaved_halves);
        e.down = Pack<F>::matrix(rng, kHidden, kInter, packed::RowOrder::contiguous);
    }
    Bench b{};
    b.matrices = upload(experts);
    b.expert_bytes = (3ULL * kInter * kHidden) / Pack<F>::ratio + (3ULL * kInter * kHidden) / Pack<F>::block;
    std::vector<float> input(std::size_t{capacity} * kHidden), logits(std::size_t{kSets} * capacity * kExperts), bias(kExperts);
    for (auto& x : input) x = rng.uniform(-1.0F, 1.0F);
    for (auto& x : bias) x = rng.uniform(-0.25F, 0.25F);
    // Even sets: independent rows (uniform routes). Odd sets: one base row plus small per-row noise (rows of a verify
    // window share most experts).
    for (unsigned set = 0; set < kSets; ++set) {
        std::vector<float> base(kExperts);
        for (auto& x : base) x = rng.uniform(-4.0F, 4.0F);
        for (unsigned row = 0; row < capacity; ++row) {
            for (unsigned e = 0; e < kExperts; ++e) {
                logits[(std::size_t{set} * capacity + row) * kExperts + e] =
                    set % 2U == 0U ? rng.uniform(-4.0F, 4.0F) : base[e] + rng.uniform(-0.35F, 0.35F);
            }
        }
    }
    b.input = upload(input);
    b.logits = upload(logits);
    b.bias = upload(bias);
    for (Arm* arm : {&b.a, &b.b}) {
        arm->ids = device<unsigned>(capacity * kTop);
        arm->status = device<unsigned>(capacity);
        arm->weights = device<float>(capacity * kTop);
        arm->output = device<float>(std::size_t{capacity} * kHidden);
        arm->activation = device<std::uint16_t>(std::size_t{capacity} * kTop * kInter);
    }
    b.step = device<strix::exec::StepBlock>(1U);
    return b;
}

r1::Args args_of(const Bench& b, const Arm& arm) {
    return {b.matrices, arm.ids, arm.weights, arm.status, b.input, arm.activation, arm.output, kExperts, kHidden, kInter,
            30.0F, 30.0F};
}

// The rows launches of `rows` routed rows, in launches of at most r1::kMaxRows rows (row_offsets layout).
template <MatrixFormat F, class Entry = r1::EntryComplete>
void rows_launches(r1::Args args, unsigned rows, cudaStream_t stream) {
    for (unsigned first = 0; first < rows; first += r1::kMaxRows) {
        const unsigned n = std::min(rows - first, r1::kMaxRows);
        const auto at = r1::row_offsets<kTop>(first, kHidden, kInter);
        r1::Args part = args;
        part.ids += at.route;
        part.weights += at.route;
        part.failure += first;
        part.input += at.input;
        part.activation += at.activation;
        part.output += at.output;
        check(r1::launch_gate_up<F, kTop, Entry>(part, stream, n), "rows gate_up");
        check(r1::launch_down_combine<F, kTop, Entry>(part, stream, n), "rows down");
    }
}

template <class Policy>
route::Inline<Policy, Math, Traits> source(const Bench& b, const Arm& arm, unsigned set) {
    return {b.logits + std::size_t{set} * kMax * kExperts, b.bias, arm.ids, arm.weights, arm.status};
}

void clear(const Arm& arm) {
    fill(arm.ids, kMax * kTop, 0x7777U);
    fill(arm.status, kMax, 0x5555U);
    fill(arm.weights, kMax * kTop, -1.0F);
    fill(arm.output, std::size_t{kMax} * kHidden, -0x1p+120F);
    fill(arm.activation, std::size_t{kMax} * kTop * kInter, std::uint16_t{0x7654U});
}

struct Snapshot {
    std::vector<unsigned> ids, status;
    std::vector<float> weights, output;
    std::vector<std::uint16_t> activation;
};
Snapshot snap(const Arm& arm) {
    check(cudaDeviceSynchronize(), "sync");
    return {download(arm.ids, kMax * kTop), download(arm.status, kMax), download(arm.weights, kMax * kTop),
            download(arm.output, std::size_t{kMax} * kHidden),
            download(arm.activation, std::size_t{kMax} * kTop * kInter)};
}

void verdict(const char* what, bool equal, const char* detail) {
    std::printf("ID %s %s %s\n", what, detail, equal ? "EQUAL" : "DIFF");
    if (!equal) g_fail = true;
}

template <MatrixFormat F>
const char* name() { return F == MatrixFormat::nvfp4 ? "nvfp4" : "mxfp8"; }

// ROUTED: inline-routed gate_up + down_combine vs route launch + gate_up + down_combine.
template <MatrixFormat F, class Policy>
void check_routed(Bench& b, unsigned rows, bool poison, const char* policy) {
    const unsigned set = 3U;
    float* poisoned = b.logits + (std::size_t{set} * kMax + 1U) * kExperts + 17U;
    float original = 0.0F;
    check(cudaMemcpy(&original, poisoned, sizeof(original), cudaMemcpyDeviceToHost), "read logit");
    if (poison) {  // row 1 routes on a NaN logit: checked status 1, no expert, the row's output untouched
        const float nan = std::numeric_limits<float>::quiet_NaN();
        check(cudaMemcpy(poisoned, &nan, sizeof(nan), cudaMemcpyHostToDevice), "poison");
    }
    clear(b.a);
    clear(b.b);
    const auto la = args_of(b, b.a), lb = args_of(b, b.b);
    check(strix::moe_core::enqueue_route_wave<Policy, Math, Traits>(b.logits + std::size_t{set} * kMax * kExperts,
                                                                    b.bias, b.a.ids, b.a.weights, b.a.status, rows, nullptr),
          "route launch");
    check(r1::launch_gate_up<F, kTop>(la, nullptr, rows), "gate_up");
    check(r1::launch_down_combine<F, kTop>(la, nullptr, rows), "down");
    check(r1::launch_gate_up_routed<F, kTop, r1::EntryPdl>(lb, source<Policy>(b, b.b, set), nullptr, rows), "routed");
    check(r1::launch_down_combine<F, kTop, r1::EntryPdl>(lb, nullptr, rows), "down pdl");
    const auto x = snap(b.a), y = snap(b.b);
    char detail[96];
    std::snprintf(detail, sizeof(detail), "%s policy=%s rows=%u%s status0=%u status1=%u", name<F>(), policy, rows,
                  poison ? " poisoned" : "", x.status[0], rows > 1U ? x.status[1] : 0U);
    const bool equal = same(x.ids, y.ids) && same(x.status, y.status) && same(x.weights, y.weights) &&
                       same(x.activation, y.activation) && same(x.output, y.output) && (!poison || x.status[1] == 1U);
    verdict("ROUTED", equal, detail);
    check(cudaMemcpy(poisoned, &original, sizeof(original), cudaMemcpyHostToDevice), "restore logit");
}

// Explicit route sets for the union identity (ids written directly, not routed).
enum class Shape { distinct, shared, repeated, hot };
std::vector<unsigned> ids_of(Shape shape, unsigned rows, Rng& rng) {
    std::vector<unsigned> ids(kMax * kTop, 0U), pool(kExperts);
    std::iota(pool.begin(), pool.end(), 0U);
    for (unsigned row = 0; row < rows; ++row) {
        const unsigned span = shape == Shape::shared ? 12U : kExperts;
        for (unsigned i = 0; i < kTop; ++i) std::swap(pool[i], pool[i + rng() % (span - i)]);
        std::copy_n(pool.begin(), kTop, ids.begin() + row * kTop);
        if (shape == Shape::repeated) {
            ids[row * kTop + 7U] = ids[row * kTop];  // the same expert twice in one row (two assignments)
            if (row == 1U) ids[row * kTop + 3U] = kExperts;  // an invalid id: the row is not stored
        }
        if (shape == Shape::hot) {
            // Every row uses the same expert, including when fanout exceeds the register input cap.
            for (unsigned slot = 0; slot < kTop; ++slot) ids[row * kTop + slot] = slot;
        }
    }
    return ids;
}

template <MatrixFormat F, unsigned MaxRows>
void check_union(Bench& b, unsigned rows, Shape shape, Rng& rng, bool failed_row, bool step_row) {
    const auto ids = ids_of(shape, rows, rng);
    std::vector<float> weights(kMax * kTop);
    for (auto& w : weights) w = rng.uniform(0.02F, 0.4F);
    std::vector<unsigned> status(kMax, 0U), status_rows = status;
    if (failed_row) status[rows - 1U] = status_rows[rows - 1U] = 1U;
    strix::exec::StepBlock block{};
    const strix::exec::StepBlock* step = nullptr;
    if (step_row) {  // the step block marks row 0 invalid: the rows arm models it as a failed row
        block.h.rows = rows;
        block.h.valid_mask = ((1U << rows) - 1U) & ~1U;
        for (unsigned r = 0; r < rows; ++r) block.row[r].flags = strix::exec::step_valid;
        check(cudaMemcpy(b.step, &block, sizeof(block), cudaMemcpyHostToDevice), "step");
        step = b.step;
        status_rows[0] = 1U;
    }
    clear(b.a);
    clear(b.b);
    for (const Arm* arm : {&b.a, &b.b}) {
        check(cudaMemcpy(arm->ids, ids.data(), ids.size() * sizeof(unsigned), cudaMemcpyHostToDevice), "ids");
        check(cudaMemcpy(arm->weights, weights.data(), weights.size() * sizeof(float), cudaMemcpyHostToDevice), "w");
    }
    check(cudaMemcpy(b.a.status, status_rows.data(), kMax * sizeof(unsigned), cudaMemcpyHostToDevice), "status");
    check(cudaMemcpy(b.b.status, status.data(), kMax * sizeof(unsigned), cudaMemcpyHostToDevice), "status");
    rows_launches<F>(args_of(b, b.a), rows, nullptr);
    check(r1::launch_gate_up_union<F, kTop, MaxRows, r1::EntryPdl>(args_of(b, b.b), rows, nullptr, step), "union gate_up");
    check(r1::launch_down_union<F, kTop, MaxRows, r1::EntryPdl>(args_of(b, b.b), rows, nullptr, step), "union down");
    const auto x = snap(b.a), y = snap(b.b);
    const auto groups = route::expert_union(ids, status_rows, {}, rows, kTop, kExperts);
    char detail[128];
    static const char* shapes[] = {"distinct", "shared", "repeated", "hot"};
    std::snprintf(detail, sizeof(detail), "%s max=%u rows=%u %s%s%s distinct=%zu", name<F>(), MaxRows, rows,
                  shapes[static_cast<unsigned>(shape)], failed_row ? " failed-row" : "", step_row ? " step-row" : "",
                  groups.size());
    verdict("UNION", same(x.activation, y.activation) && same(x.output, y.output), detail);
    if (!step_row) {
        fill(b.b.output, std::size_t{kMax} * kHidden, -0x1p+120F);
        fill(b.b.activation, std::size_t{kMax} * kTop * kInter, std::uint16_t{0x7654U});
        check(r1::launch_rows<F, kTop>(args_of(b, b.b), nullptr, rows, kMax, true), "union plan");
        const auto plan = snap(b.b);
        verdict("PLAN", same(x.activation, plan.activation) && same(x.output, plan.output), detail);
    }
}

// The inline-routed union vs route launch + union (routes from correlated logits).
template <MatrixFormat F, unsigned MaxRows, class Policy>
void check_routed_union(Bench& b, unsigned rows, unsigned set) {
    clear(b.a);
    clear(b.b);
    check(strix::moe_core::enqueue_route_wave<Policy, Math, Traits>(b.logits + std::size_t{set} * kMax * kExperts,
                                                                    b.bias, b.a.ids, b.a.weights, b.a.status, rows, nullptr),
          "route launch");
    check(r1::launch_gate_up_union<F, kTop, MaxRows>(args_of(b, b.a), rows, nullptr), "union gate_up");
    check(r1::launch_down_union<F, kTop, MaxRows>(args_of(b, b.a), rows, nullptr), "union down");
    check(r1::launch_gate_up_union_routed<F, kTop, MaxRows, r1::EntryPdl>(args_of(b, b.b), source<Policy>(b, b.b, set),
                                                                         rows, nullptr), "routed union");
    check(r1::launch_down_union<F, kTop, MaxRows, r1::EntryPdl>(args_of(b, b.b), rows, nullptr), "union down");
    const auto x = snap(b.a), y = snap(b.b);
    char detail[96];
    std::snprintf(detail, sizeof(detail), "%s max=%u rows=%u set=%u", name<F>(), MaxRows, rows, set);
    verdict("ROUTED-UNION", same(x.ids, y.ids) && same(x.status, y.status) && same(x.weights, y.weights) &&
                                same(x.activation, y.activation) && same(x.output, y.output), detail);
}

// ---- timing ----
float graph_us(cudaStream_t stream, cudaGraphExec_t exec, int iters) {
    cudaEvent_t e0, e1;
    check(cudaEventCreate(&e0), "event");
    check(cudaEventCreate(&e1), "event");
    for (int i = 0; i < 3; ++i) check(cudaGraphLaunch(exec, stream), "warm");
    check(cudaEventRecord(e0, stream), "record");
    for (int i = 0; i < iters; ++i) check(cudaGraphLaunch(exec, stream), "launch");
    check(cudaEventRecord(e1, stream), "record");
    check(cudaEventSynchronize(e1), "sync");
    float ms = 0.0F;
    check(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return 1000.0F * ms / static_cast<float>(iters);
}

template <class Body>
cudaGraphExec_t capture(cudaStream_t stream, const Body& body) {
    cudaGraph_t graph;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "capture");
    body();
    check(cudaStreamEndCapture(stream, &graph), "end capture");
    cudaGraphExec_t exec;
    check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    check(cudaGraphDestroy(graph), "graph");
    return exec;
}

// R1 decode visits per graph: one per route set (kSets distinct expert sets, DRAM-resident experts).
template <MatrixFormat F>
void time_r1(Bench& b, int iters) {
    using Policy = SelectionPolicy;
    using Route = route::Inline<Policy, Math, Traits>;
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    const auto threads = dim3(r1::detail::kThreads);
    const dim3 gate_grid(r1::gate_blocks(kInter, r1::detail::kGateColumns), kTop);
    const dim3 down_grid(r1::down_blocks(kHidden, r1::detail::kDownColumns), 1U);
    const auto args = args_of(b, b.a);
    const auto routed = [&](unsigned set) { return source<Policy>(b, b.a, set); };
    const auto logits = [&](unsigned set) { return b.logits + std::size_t{set} * kMax * kExperts; };
    namespace cc = strix::cuda_core;
    const auto incumbent = capture(stream, [&] {
        for (unsigned set = 0; set < kSets; ++set) {
            check(strix::moe_core::enqueue_route_wave<Policy, Math, Traits>(logits(set), b.bias, b.a.ids, b.a.weights,
                                                                            b.a.status, 1U, stream), "route");
            r1::detail::gate_up<F, kTop><<<gate_grid, threads, 0, stream>>>(args);
            r1::detail::down_combine<F, kTop><<<down_grid, threads, 0, stream>>>(args);
        }
    });
    const auto pdl = capture(stream, [&] {
        for (unsigned set = 0; set < kSets; ++set) {
            check(strix::moe_core::enqueue_route_wave<Policy, Math, Traits>(logits(set), b.bias, b.a.ids, b.a.weights,
                                                                            b.a.status, 1U, stream), "route");
            check(cc::launch_pdl(r1::detail::gate_up<F, kTop, r1::detail::kGateColumns, r1::EntryPdl>, gate_grid,
                                 threads, stream, args), "gate pdl");
            check(cc::launch_pdl(r1::detail::down_combine<F, kTop, r1::detail::kDownColumns, r1::EntryPdl>, down_grid,
                                 threads, stream, args), "down pdl");
        }
    });
    const auto inline_route = capture(stream, [&] {
        for (unsigned set = 0; set < kSets; ++set) {
            check(cc::launch_pdl(r1::detail::gate_up<F, kTop, r1::detail::kGateColumns, r1::EntryPdl, Route>, gate_grid,
                                 threads, stream, args, routed(set)), "routed pdl");
            check(cc::launch_pdl(r1::detail::down_combine<F, kTop, r1::detail::kDownColumns, r1::EntryPdl>, down_grid,
                                 threads, stream, args), "down pdl");
        }
    });
    // interleaved A/B/C rounds, median of the rounds
    std::vector<float> t0, t1, t2;
    for (int round = 0; round < 5; ++round) {
        t0.push_back(graph_us(stream, incumbent, iters) / kSets);
        t1.push_back(graph_us(stream, pdl, iters) / kSets);
        t2.push_back(graph_us(stream, inline_route, iters) / kSets);
    }
    const auto median = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    const double bytes = 8.0 * static_cast<double>(b.expert_bytes);
    const float m0 = median(t0), m1 = median(t1), m2 = median(t2);
    std::printf("TIME r1 %s us_per_visit route+gate+down=%.2f pdl=%.2f routed_pdl=%.2f (saved %.2f vs pdl, %.2f vs "
                "incumbent) routed_GBs=%.0f\n", name<F>(), m0, m1, m2, m1 - m2, m0 - m2, bytes / (m2 * 1e3));
    for (auto exec : {incumbent, pdl, inline_route}) cudaGraphExecDestroy(exec);
    cudaStreamDestroy(stream);
}

std::pair<float, float> time_pair(cudaStream_t stream, cudaGraphExec_t off, cudaGraphExec_t on,
                                  std::size_t visits, int iters) {
    std::array<float, 5> ta{}, tb{};
    const auto time = [&](cudaGraphExec_t graph) { return graph_us(stream, graph, iters) / static_cast<float>(visits); };
    for (unsigned round = 0; round < ta.size(); ++round) {
        if (round % 2U == 0U) {
            ta[round] = time(off);
            tb[round] = time(on);
        } else {
            tb[round] = time(on);
            ta[round] = time(off);
        }
    }
    std::sort(ta.begin(), ta.end());
    std::sort(tb.begin(), tb.end());
    check(cudaGraphExecDestroy(off), "destroy rows graph");
    check(cudaGraphExecDestroy(on), "destroy union graph");
    return {ta[2], tb[2]};
}

// The same plan/rows arms for both synthetic and recorded route sets. The scratch capacity is held constant.
template <MatrixFormat F>
void time_plans(cudaStream_t stream, const std::vector<r1::Args>& visits, unsigned rows, const char* route_kind,
                double groups, int iters) {
    const auto record = [&](bool expert_union) {
        return capture(stream, [&] {
            for (const auto& args : visits)
                check(r1::launch_rows<F, kTop>(args, stream, rows, kMax, expert_union), "decode plan");
        });
    };
    const auto off = record(false), on = record(true);
    const auto [rows_us, plan_us] = time_pair(stream, off, on, visits.size(), iters);
    std::printf("TIME plan %s R=%u routes=%s distinct=%.1f/%u visits=%zu rows_us=%.2f plan_us=%.2f ratio=%.3f\n",
                name<F>(), rows, route_kind, groups, rows * kTop, visits.size(), rows_us, plan_us, plan_us / rows_us);
}

// Even sets are uniform, odd sets correlated. Route selection occurs before capture.
template <MatrixFormat F, unsigned MaxRows>
void time_union(Bench& b, unsigned rows, int iters) {
    using Policy = SelectionPolicy;
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    // one route buffer per set (graphs replay the routes, so the timed visits touch kSets distinct expert sets)
    std::vector<unsigned*> ids(kSets), status(kSets);
    std::vector<float*> weights(kSets);
    std::vector<double> distinct(2, 0.0);
    for (unsigned set = 0; set < kSets; ++set) {
        ids[set] = device<unsigned>(kMax * kTop);
        status[set] = device<unsigned>(kMax);
        weights[set] = device<float>(kMax * kTop);
        check(strix::moe_core::enqueue_route_wave<Policy, Math, Traits>(b.logits + std::size_t{set} * kMax * kExperts,
                                                                        b.bias, ids[set], weights[set], status[set], rows,
                                                                        stream), "route");
        check(cudaStreamSynchronize(stream), "route sync");
        const auto host_ids = download(ids[set], std::size_t{rows} * kTop);
        distinct[set % 2U] += static_cast<double>(route::expert_union(host_ids, {}, {}, rows, kTop, kExperts).size());
    }
    const auto args = [&](unsigned set) {
        return r1::Args{b.matrices, ids[set], weights[set], status[set], b.input, b.a.activation, b.a.output,
                        kExperts, kHidden, kInter, 30.0F, 30.0F};
    };
    for (unsigned parity = 0; parity < 2U; ++parity) {
        std::vector<r1::Args> visits;
        for (unsigned set = parity; set < kSets; set += 2U) visits.push_back(args(set));
        const auto rows_form = capture(stream, [&] {
            for (const auto& visit : visits) rows_launches<F, r1::EntryPdl>(visit, rows, stream);
        });
        const auto union_form = capture(stream, [&] {
            for (const auto& visit : visits) {
                check(r1::launch_gate_up_union<F, kTop, MaxRows, r1::EntryPdl>(visit, rows, stream), "union gate");
                check(r1::launch_down_union<F, kTop, MaxRows, r1::EntryPdl>(visit, rows, stream), "union down");
            }
        });
        const auto [rows_us, union_us] = time_pair(stream, rows_form, union_form, visits.size(), iters);
        const auto* route_kind = parity == 0U ? "uniform" : "correlated";
        const double groups = distinct[parity] / static_cast<double>(visits.size());
        std::printf("TIME union %s R=%u routes=%s distinct=%.1f/%u rows_us=%.2f union_us=%.2f ratio=%.3f union_GBs=%.0f\n",
                    name<F>(), rows, route_kind, groups, rows * kTop, rows_us, union_us, union_us / rows_us,
                    groups * static_cast<double>(b.expert_bytes) / (union_us * 1e3));
        time_plans<F>(stream, visits, rows, route_kind, groups, iters);
    }
    for (unsigned set = 0; set < kSets; ++set) {
        cudaFree(ids[set]);
        cudaFree(status[set]);
        cudaFree(weights[set]);
    }
    cudaStreamDestroy(stream);
}

template <MatrixFormat F>
void check_recorded(Bench& b, const std::vector<RouteSample>& samples, int iters, bool check_only) {
    std::array<std::vector<r1::Args>, kMax + 1U> by_width;
    std::array<double, kMax + 1U> distinct{};
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    for (const auto& sample : samples) {
        auto a = args_of(b, b.a), c = args_of(b, b.b);
        auto* ids = upload(sample.ids);
        auto* weights = upload(sample.weights);
        auto* status = upload(std::vector<unsigned>(sample.rows, 0U));
        clear(b.a);
        clear(b.b);
        a.ids = c.ids = ids;
        a.weights = c.weights = weights;
        a.failure = c.failure = status;
        check(r1::launch_rows<F, kTop>(a, stream, sample.rows, kMax, false), "recorded rows");
        check(r1::launch_rows<F, kTop>(c, stream, sample.rows, kMax, true), "recorded union plan");
        const auto x = snap(b.a), y = snap(b.b);
        const auto groups = route::expert_union(sample.ids, {}, {}, sample.rows, kTop, kExperts).size();
        char detail[112];
        std::snprintf(detail, sizeof(detail), "%s layer=%u rows=%u distinct=%zu", name<F>(), sample.layer, sample.rows,
                      groups);
        verdict("REPLAY", same(x.activation, y.activation) && same(x.output, y.output), detail);
        by_width[sample.rows].push_back(a);
        distinct[sample.rows] += static_cast<double>(groups);
    }
    for (unsigned rows = 1U; rows <= kMax; ++rows) {
        const auto& visits = by_width[rows];
        if (visits.empty()) continue;
        if (!check_only && !g_fail)
            time_plans<F>(stream, visits, rows, "recorded", distinct[rows] / static_cast<double>(visits.size()), iters);
        for (const auto& args : visits) {
            check(cudaFree(const_cast<unsigned*>(args.ids)), "free recorded ids");
            check(cudaFree(const_cast<float*>(args.weights)), "free recorded weights");
            check(cudaFree(const_cast<unsigned*>(args.failure)), "free recorded status");
        }
    }
    check(cudaStreamDestroy(stream), "destroy replay stream");
}

template <MatrixFormat F>
void verify_single_rows(const r1::Args& args, unsigned rows, cudaStream_t stream) {
    for (unsigned row = 0; row < rows; ++row)
        check(r1::launch<F, kTop>(strix::test::verify_reference_row<kTop>(args, row), stream), "single-row reference");
}

template <MatrixFormat F>
void verify_planned(const r1::Args& args, unsigned rows, r1::verify_union::Plan* plan, cudaStream_t stream) {
    if (rows == 1U)
        check(r1::launch<F, kTop>(args, stream), "single-row control");
    else
        check(r1::launch_verify_union<F, kTop>(args, stream, rows, plan), "verify union");
}

template <MatrixFormat F>
void check_verify_window(Bench& b, r1::Args route_args, unsigned rows, r1::verify_union::Plan* plan,
                         const char* routes, std::span<const unsigned> ids = {}) {
    clear(b.a);
    clear(b.b);
    route_args.output = b.a.output;
    route_args.activation = b.a.activation;
    verify_single_rows<F>(route_args, rows, nullptr);
    route_args.output = b.b.output;
    route_args.activation = b.b.activation;
    verify_planned<F>(route_args, rows, plan, nullptr);
    const auto a = snap(b.a), c = snap(b.b);
    const bool compare_plan = rows > 1U && !ids.empty();
    bool plan_equal = true;
    if (compare_plan) {
        const auto host = r1::verify_union::build(ids, rows, kTop, kExperts);
        const auto native = download(plan, 1U).front();
        plan_equal = native.header.count == host.size() && native.header.rows == rows &&
                     native.header.top_k == kTop && native.header.reserved == 0U &&
                     std::memcmp(native.entries, host.data(), host.size() * sizeof(host.front())) == 0;
    }
    char detail[100];
    std::snprintf(detail, sizeof(detail), "%s R=%u routes=%s", name<F>(), rows, routes);
    const bool activation_equal = same(a.activation, c.activation);
    const bool output_equal = same(a.output, c.output);
    const bool equal = plan_equal && activation_equal && output_equal;
    if (!equal) {
        std::printf("VERIFY_WINDOW_DETAIL %s plan=%s activation=%s output=%s\n", detail,
                    compare_plan ? (plan_equal ? "EQUAL" : "DIFF") : "SKIP",
                    activation_equal ? "EQUAL" : "DIFF", output_equal ? "EQUAL" : "DIFF");
    }
    verdict("VERIFY_WINDOW", equal, detail);
}

template <MatrixFormat F>
void run_verify_windows(Bench& b, int iters, bool check_only, const std::vector<std::vector<RouteSample>>& recorded) {
    using r1::verify_union::max_rows;
    auto* plan = device<r1::verify_union::Plan>(1U);
    auto* zero_status = upload(std::vector<unsigned>(max_rows, 0U));
    auto* weights = upload(std::vector<float>(max_rows * kTop, 0.125F));
    auto args = args_of(b, b.b);
    args.failure = zero_status;
    args.weights = weights;
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "verify stream");
    Rng rng{0x413983ULL};
    for (unsigned rows = 1; rows <= max_rows; ++rows) {
        std::vector<r1::Args> visits;
        double panels = 0.0;
        for (unsigned set = 0; set < kSets; ++set) {
            const auto ids = ids_of(Shape::distinct, rows, rng);
            const auto current = std::span(ids).first(rows * kTop);
            args.ids = upload(ids);
            visits.push_back(args);
            panels += static_cast<double>(r1::verify_union::build(current, rows, kTop, kExperts).size());
            if (set == 0U) check_verify_window<F>(b, args, rows, plan, "uniform", current);
        }
        // All rows choose all eight of the same experts. This exercises the CUDA weight tile across passes.
        const auto hot = ids_of(Shape::hot, rows, rng);
        args.ids = upload(hot);
        check_verify_window<F>(b, args, rows, plan, "shared", std::span(hot).first(rows * kTop));
        check(cudaFree(const_cast<unsigned*>(args.ids)), "free shared ids");
        if (!check_only && !g_fail) {
            const auto incumbent = capture(stream, [&] {
                for (const auto& visit : visits)
                    check(r1::launch_rows<F, kTop>(visit, stream, rows, kMax), "incumbent");
            });
            const auto candidate = capture(stream, [&] {
                for (const auto& visit : visits) verify_planned<F>(visit, rows, plan, stream);
            });
            const auto [rows_us, union_us] = time_pair(stream, incumbent, candidate, visits.size(), iters);
            panels /= static_cast<double>(visits.size());
            const double expected = kExperts * (1.0 - std::pow(15.0 / 16.0, static_cast<double>(rows)));
            const double bytes = panels * static_cast<double>(b.expert_bytes);
            std::printf("TIME VERIFY_WINDOW %s R=%u distinct=%.2f/%u expected=%.2f rows_us=%.2f union_us=%.2f "
                        "rows_unique_GBs=%.1f union_unique_GBs=%.1f\n",
                        name<F>(), rows, panels, rows * kTop, expected, rows_us, union_us,
                        bytes / (rows_us * 1e3), bytes / (union_us * 1e3));
        }
        for (const auto& visit : visits) check(cudaFree(const_cast<unsigned*>(visit.ids)), "free verify ids");
    }

    const auto repeated = ids_of(Shape::repeated, max_rows, rng);
    args.ids = upload(repeated);
    std::vector<unsigned> failed(max_rows, 0U);
    failed.back() = 1U;
    auto* status = upload(failed);
    args.failure = status;
    check_verify_window<F>(b, args, max_rows, plan, "failed-and-invalid");
    check(cudaFree(const_cast<unsigned*>(args.ids)), "free repeated ids");
    check(cudaFree(status), "free failed status");

    args.failure = zero_status;
    for (const auto& file : recorded) {
        bool checked = false;
        for (const auto& sample : file) {
            if (sample.rows <= 1U || sample.rows > max_rows) continue;
            auto* sample_ids = upload(sample.ids);
            auto* sample_weights = upload(sample.weights);
            args.ids = sample_ids;
            args.weights = sample_weights;
            check_verify_window<F>(b, args, sample.rows, plan, "recorded", sample.ids);
            check(cudaFree(sample_ids), "free recorded ids");
            check(cudaFree(sample_weights), "free recorded weights");
            checked = true;
        }
        if (!checked) throw std::runtime_error("no recorded verification windows");
    }
    check(cudaStreamDestroy(stream), "destroy verify stream");
    check(cudaFree(weights), "free verify weights");
    check(cudaFree(zero_status), "free verify status");
    check(cudaFree(plan), "free verify plan");
}

template <MatrixFormat F>
void run_small_union(int iters, bool check_only, const std::vector<std::vector<RouteSample>>& recorded) {
    namespace decode = strix::moe_core::expert_batch_decode;
    constexpr unsigned max_rows = r1::verify_union::max_rows;
    constexpr auto route_words = decode::compact_tile_bytes(max_rows, kTop, kExperts) / sizeof(unsigned);
    constexpr auto projections = std::size_t{max_rows} * kTop * kHidden;
    const auto b = make<F>();
    constexpr unsigned waves = r1::detail::kStagedDecodeWaves<true>;
    constexpr unsigned threads = waves * r1::detail::kWarp;
    constexpr auto geometry = r1::detail::kStagedDecodeGeometry<kTop, true>;
    const auto resources = [&]<bool Gate>() {
        const auto kernel = r1::detail::project_decode_tiles<F, kTop, Gate, 0U, true, r1::EntryComplete>;
        const unsigned smem = Gate ? r1::cuda_union_stage_bytes<F>(kHidden, 2U * geometry.gate_columns, waves)
                                   : r1::cuda_union_stage_bytes<F>(kInter, geometry.down_columns, waves);
        cudaFuncAttributes attrs{};
        int blocks = 0;
        check(cudaFuncGetAttributes(&attrs, kernel), "small union attributes");
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, smem), "small union occupancy");
        std::printf("RESOURCES SMALL_UNION %s %s regs=%d local=%zu shared=%zu+%u max_warps_per_sm=%d\n",
                    name<F>(), Gate ? "gate_up" : "down", attrs.numRegs, attrs.localSizeBytes,
                    attrs.sharedSizeBytes, smem, blocks * static_cast<int>(waves));
    };
    resources.template operator()<true>();
    resources.template operator()<false>();
    auto* route_scratch = device<unsigned>(route_words);
    auto* projection_scratch = device<float>((projections + 1U) / 2U);
    const r1::ExpertBatchDecodeWorkspace scratch{std::size_t{max_rows} * kTop * kInter,
                                             {route_scratch, route_words},
                                             {projection_scratch, (projections + 1U) / 2U}};
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "small union stream");
    const auto launch = [&](r1::Args args, unsigned rows, bool selected) {
        const auto status = decode::try_launch<kExperts, kTop>(F, rows, args, scratch, stream, true, selected);
        if (status) check(*status, "packed dispatch");
        else check(r1::launch_rows<F, kTop>(args, stream, rows, max_rows, false, false), "packed rows fallback");
    };
    const auto compare = [&](r1::Args a, r1::Args c, unsigned rows, const char* routes) {
        fill(route_scratch, route_words, 0x77777777U);
        verify_single_rows<F>(a, rows, stream);
        launch(c, rows, true);
        const auto x = snap(b.a), y = snap(b.b);
        const auto ids = download(c.ids, rows * kTop), status = download(c.failure, rows);
        const auto expected = route::expert_union(ids, status, {}, rows, kTop, kExperts);
        const auto plan = decode::compact_tile_output(route_scratch, rows, kTop, kExperts, rows * kTop);
        bool plan_equal = download(plan.count, 1U)[0] == (rows == 1U ? 0x77777777U : expected.size());
        if (rows > 1U && plan_equal) {
            const auto experts = download(plan.experts, expected.size());
            const auto begins = download(plan.begins, expected.size() + 1U);
            const auto slots = download(plan.slots, rows * kTop);
            unsigned first = 0U;
            for (std::size_t e = 0U; e < expected.size(); ++e) {
                const auto& group = expected[e];
                plan_equal &= experts[e] == group.expert && begins[e] == first &&
                              begins[e + 1U] - begins[e] == group.assignments.size() &&
                              std::equal(group.assignments.begin(), group.assignments.end(), slots.begin() + first);
                first += static_cast<unsigned>(group.assignments.size());
            }
            plan_equal &= begins.back() == first;
        }
        const bool route_equal = same(x.ids, y.ids) && same(x.weights, y.weights) && same(x.status, y.status);
        const bool activation_equal = same(x.activation, y.activation);
        const bool output_equal = same(x.output, y.output);
        char detail[180];
        std::snprintf(detail, sizeof(detail), "%s R=%u routes=%s distinct=%zu/%u plan=%d route=%d act=%d out=%d",
                      name<F>(), rows, routes, expected.size(), rows * kTop, plan_equal, route_equal,
                      activation_equal, output_equal);
        verdict("SMALL_UNION", plan_equal && route_equal && activation_equal && output_equal, detail);
    };
    const auto time = [&](const std::vector<r1::Args>& visits, unsigned rows, const char* route_kind) {
        if (check_only || g_fail || visits.empty()) return;
        std::size_t unique = 0U;
        for (const auto& args : visits) {
            const auto ids = download(args.ids, rows * kTop);
            unique += route::expert_union(ids, {}, {}, rows, kTop, kExperts).size();
        }
        const auto graph = [&](bool selected) {
            return capture(stream, [&] { for (const auto& args : visits) launch(args, rows, selected); });
        };
        const auto off = graph(false);
        const auto on = graph(true);
        const auto [off_us, on_us] = time_pair(stream, off, on, visits.size(), iters);
        std::printf("TIME SMALL_UNION %s R=%u routes=%s visits=%zu distinct=%.2f/%u off_us=%.2f on_us=%.2f ratio=%.3f\n",
                    name<F>(), rows, route_kind, visits.size(), static_cast<double>(unique) / static_cast<double>(visits.size()),
                    rows * kTop, off_us, on_us, on_us / off_us);
    };
    const auto put_routes = [&](std::span<const unsigned> ids, std::span<const float> weights,
                                std::span<const unsigned> status) {
        clear(b.a);
        clear(b.b);
        const std::array arms{b.a, b.b};
        for (const auto& arm : arms) {
            check(cudaMemcpy(arm.ids, ids.data(), ids.size_bytes(), cudaMemcpyHostToDevice), "small union ids");
            check(cudaMemcpy(arm.weights, weights.data(), weights.size_bytes(), cudaMemcpyHostToDevice), "small union weights");
            check(cudaMemcpy(arm.status, status.data(), status.size_bytes(), cudaMemcpyHostToDevice), "small union status");
        }
    };
    const auto release_routes = [](const r1::Args& args) {
        check(cudaFree(const_cast<unsigned*>(args.ids)), "free small union ids");
        check(cudaFree(const_cast<float*>(args.weights)), "free small union weights");
        check(cudaFree(const_cast<unsigned*>(args.failure)), "free small union status");
    };
    for (unsigned rows = 1U; rows <= max_rows; ++rows) {
        for (unsigned set = 0U; set < 2U; ++set) {
            clear(b.a);
            clear(b.b);
            const auto a = source<SelectionPolicy>(b, b.a, set), c = source<SelectionPolicy>(b, b.b, set);
            for (unsigned row = 0U; row < rows; ++row)
                check(strix::moe_core::enqueue_route_wave<SelectionPolicy, Math, Traits>(
                    a.logits + row * kExperts, a.bias, a.ids + row * kTop, a.weights + row * kTop,
                    a.failure + row, 1U, stream), "serial route");
            check(strix::moe_core::enqueue_route_wave<SelectionPolicy, Math, Traits>(
                c.logits, c.bias, c.ids, c.weights, c.failure, rows, stream), "window route");
            check(cudaStreamSynchronize(stream), "window route sync");
            compare(args_of(b, b.a), args_of(b, b.b), rows, set == 0U ? "uniform" : "correlated");
        }
        if (rows == 8U) {
            // Replayed duplicates exercise more than eight assignments to one expert.
            std::vector<unsigned> ids(rows * kTop, 7U), status(rows, 0U);
            std::vector<float> weights(rows * kTop);
            for (unsigned i = 0; i < weights.size(); ++i) weights[i] = static_cast<float>(i + 1U) / 512.0F;
            ids[kTop] = kExperts;
            status.back() = 1U;
            put_routes(ids, weights, status);
            compare(args_of(b, b.a), args_of(b, b.b), rows, "duplicate-failed-invalid");
            std::fill(status.begin(), status.end(), 1U);
            put_routes(ids, weights, status);
            compare(args_of(b, b.a), args_of(b, b.b), rows, "all-failed");
        }
        if (!check_only && !g_fail && std::has_single_bit(rows)) {
            for (unsigned parity = 0U; parity < 2U; ++parity) {
                std::vector<r1::Args> visits;
                for (unsigned set = parity; set < kSets; set += 2U) {
                    auto args = args_of(b, b.b);
                    auto* ids = device<unsigned>(rows * kTop);
                    auto* weights = device<float>(rows * kTop);
                    auto* status = device<unsigned>(rows);
                    check(strix::moe_core::enqueue_route_wave<SelectionPolicy, Math, Traits>(
                        source<SelectionPolicy>(b, b.b, set).logits, b.bias, ids, weights, status, rows, stream),
                        "time route");
                    args.ids = ids;
                    args.weights = weights;
                    args.failure = status;
                    visits.push_back(args);
                }
                check(cudaStreamSynchronize(stream), "time routes sync");
                time(visits, rows, parity == 0U ? "uniform" : "correlated");
                for (const auto& args : visits) release_routes(args);
            }
        }
    }
    for (const auto& file : recorded) {
        std::array<std::vector<r1::Args>, max_rows + 1U> by_width;
        bool checked = false;
        for (const auto& sample : file) {
            if (sample.rows > max_rows) continue;
            const std::vector<unsigned> status(sample.rows, 0U);
            put_routes(sample.ids, sample.weights, status);
            compare(args_of(b, b.a), args_of(b, b.b), sample.rows, "recorded");
            checked = true;
            if (!check_only && !g_fail) {
                auto args = args_of(b, b.b);
                args.ids = upload(sample.ids);
                args.weights = upload(sample.weights);
                args.failure = upload(status);
                by_width[sample.rows].push_back(args);
            }
        }
        if (!checked) throw std::runtime_error("no recorded small union windows");
        for (unsigned rows = 1U; rows <= max_rows; ++rows) {
            time(by_width[rows], rows, "recorded");
            for (const auto& args : by_width[rows]) release_routes(args);
        }
    }
    check(cudaStreamDestroy(stream), "destroy small union stream");
    check(cudaFree(projection_scratch), "free small union projections");
    check(cudaFree(route_scratch), "free small union plan");
}

template <MatrixFormat F>
void run_expert_batch_decode(int iters, bool check_only) {
    constexpr unsigned capacity = 64U;
    const auto b = make<F>(capacity);
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cohort stream");
    const auto incumbent = [&](r1::Args args, unsigned rows) {
        check(r1::launch_rows<F, kTop>(args, stream, rows, capacity, false, false), "packed rows");
    };
    const auto candidate = [&](r1::Args args, unsigned rows) {
        check(r1::launch_expert_batch_decode<F, kTop>(args, rows, std::size_t{capacity} * kTop * kInter, stream),
              "grouped decode");
    };
    const auto activation_count = std::size_t{capacity} * kTop * kInter;
    const auto output_count = std::size_t{capacity} * kHidden;
    for (const unsigned rows : {2U, 4U, 7U, 8U, 17U, 32U, 33U, capacity}) {
        std::vector<r1::Args> visits;
        for (unsigned set = 0; set < kSets; ++set) {
            auto args = args_of(b, b.b);
            auto* ids = device<unsigned>(rows * kTop);
            auto* status = device<unsigned>(rows);
            auto* weights = device<float>(rows * kTop);
            args.ids = ids;
            args.failure = status;
            args.weights = weights;
            check(strix::moe_core::enqueue_route_wave<SelectionPolicy, Math, Traits>(
                b.logits + std::size_t{set} * capacity * kExperts, b.bias, ids, weights, status, rows, stream), "cohort route");
            visits.push_back(args);
        }
        check(cudaStreamSynchronize(stream), "cohort route sync");
        const auto compare = [&](r1::Args args, const char* routes) {
            const std::array<Arm, 2> arms{b.a, b.b};
            for (const auto& arm : arms) {
                fill(arm.activation, activation_count, std::uint16_t{0x7654U});
                fill(arm.output, output_count, -0x1p+120F);
            }
            args.activation = b.a.activation;
            args.output = b.a.output;
            incumbent(args, rows);
            args.activation = b.b.activation;
            args.output = b.b.output;
            candidate(args, rows);
            check(cudaStreamSynchronize(stream), "cohort identity sync");
            const bool equal = same(download(b.a.activation, activation_count), download(b.b.activation, activation_count)) &&
                               same(download(b.a.output, output_count), download(b.b.output, output_count));
            char detail[128];
            std::snprintf(detail, sizeof(detail), "%s R=%u routes=%s", name<F>(), rows, routes);
            verdict("EXPERT_BATCH_DECODE", equal, detail);
        };
        compare(visits[0], "uniform");
        compare(visits[1], "correlated");
        // Force one full-width expert run, a duplicate slot, a rejected row,
        // and an invalid expert. The guarded stores must match packed rows.
        std::vector<unsigned> ids(rows * kTop), status(rows, 0U);
        for (unsigned a = 0; a < ids.size(); ++a) ids[a] = a % kTop;
        ids[1] = ids[0];
        if (rows > 2U) ids[2U * kTop] = kExperts;
        status[1] = 1U;
        auto faults = visits[0];
        faults.ids = upload(ids);
        faults.failure = upload(status);
        compare(faults, "shared-failed-invalid-duplicate");
        check(cudaFree(const_cast<unsigned*>(faults.ids)), "free fault ids");
        check(cudaFree(const_cast<unsigned*>(faults.failure)), "free fault status");
        if (!check_only && !g_fail) {
            const auto record = [&](const auto& submit) {
                return capture(stream, [&] { for (const auto& arg : visits) submit(arg, rows); });
            };
            const auto a = record(incumbent), c = record(candidate);
            const auto [rows_us, grouped_us] = time_pair(stream, a, c, visits.size(), iters);
            std::printf("TIME EXPERT_BATCH_DECODE %s R=%u rows_us=%.2f grouped_us=%.2f\n", name<F>(), rows, rows_us, grouped_us);
        }
        for (const auto& visit : visits) {
            check(cudaFree(const_cast<unsigned*>(visit.ids)), "free cohort ids");
            check(cudaFree(const_cast<unsigned*>(visit.failure)), "free cohort status");
            check(cudaFree(const_cast<float*>(visit.weights)), "free cohort weights");
        }
    }
    check(cudaStreamDestroy(stream), "destroy cohort stream");
}

template <MatrixFormat F>
void run(int iters, bool check_only, bool verify_only, const std::vector<std::vector<RouteSample>>& recorded) {
    Bench b = make<F>();
    if (verify_only) {
        run_verify_windows<F>(b, iters, check_only, recorded);
        return;
    }
    for (const unsigned rows : {1U, 3U}) {
        check_routed<F, SelectionPolicy>(b, rows, false, "selection");
        check_routed<F, AscendingPolicy>(b, rows, false, "ascending");
    }
    check_routed<F, SelectionPolicy>(b, 3U, true, "selection");
    Rng rng{0x1234ULL};
    check_union<F, 4U>(b, 1U, Shape::distinct, rng, false, false);
    for (const auto shape : {Shape::distinct, Shape::shared, Shape::repeated}) {
        check_union<F, 4U>(b, 2U, shape, rng, false, false);
        check_union<F, 4U>(b, 4U, shape, rng, shape == Shape::shared, shape == Shape::repeated);
        check_union<F, 8U>(b, 5U, shape, rng, false, shape == Shape::distinct);
        check_union<F, 8U>(b, 8U, shape, rng, shape != Shape::distinct, false);
        check_union<F, 16U>(b, 16U, shape, rng, shape == Shape::shared, shape == Shape::repeated);
    }
    check_union<F, 16U>(b, 16U, Shape::hot, rng, false, false);
    check_routed_union<F, 4U, SelectionPolicy>(b, 4U, 1U);
    check_routed_union<F, 8U, SelectionPolicy>(b, 8U, 1U);
    check_routed_union<F, 8U, AscendingPolicy>(b, 8U, 2U);
    for (const auto& samples : recorded) check_recorded<F>(b, samples, iters, check_only);
    if (check_only || g_fail) return;  // timings only after every identity line is EQUAL
    time_r1<F>(b, iters);
    time_union<F, 4U>(b, 4U, iters);
    time_union<F, 8U>(b, 8U, iters);
    time_union<F, 16U>(b, 16U, iters);
}

}  // namespace

int main(int argc, char** argv) try {
    int iters = 50;
    bool check_only = false, verify_only = false, cohort_only = false, small_union_only = false;
    std::vector<std::vector<RouteSample>> recorded;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
        else if (!std::strcmp(argv[i], "--check-only")) check_only = true;
        else if (!std::strcmp(argv[i], "--verify-window-only")) verify_only = true;
        else if (!std::strcmp(argv[i], "--small-union-only")) small_union_only = true;
        else if (!std::strcmp(argv[i], "--expert-batch-decode-only") || !std::strcmp(argv[i], "--cohort-gate-only")) cohort_only = true;
        else if (!std::strcmp(argv[i], "--routes") && i + 1 < argc) recorded.push_back(strix::test::read_routes(argv[++i], kExperts, kTop, kMax, kSets));
        else throw std::invalid_argument("usage: [--iters N] [--check-only] [--verify-window-only | --expert-batch-decode-only | --small-union-only] [--routes FILE]...");
    }
    if (small_union_only) {
        if (verify_only || cohort_only) throw std::invalid_argument("--small-union-only is a standalone mode");
        run_small_union<MatrixFormat::nvfp4>(iters, check_only, recorded);
        run_small_union<MatrixFormat::mxfp8>(iters, check_only, recorded);
    } else if (cohort_only) {
        if (verify_only || !recorded.empty()) throw std::invalid_argument("--expert-batch-decode-only takes synthetic routes");
        run_expert_batch_decode<MatrixFormat::nvfp4>(iters, check_only);
        run_expert_batch_decode<MatrixFormat::mxfp8>(iters, check_only);
    } else {
        run<MatrixFormat::nvfp4>(iters, check_only, verify_only, recorded);
        run<MatrixFormat::mxfp8>(iters, check_only, verify_only, recorded);
    }
    std::printf("RESULT %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\nRESULT FAIL\n", e.what());
    return 1;
}
