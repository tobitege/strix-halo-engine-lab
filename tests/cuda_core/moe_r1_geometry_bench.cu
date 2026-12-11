// No-model bench of the shared R1 MoE decode kernels (microscaled_r1 gate_up + down_combine) over launch geometries:
// columns per warp (microscaled_r1.hpp Geometry). Synthetic experts of a top-8 MoE shape
// (hidden 2304, intermediate 1152, 128 experts) in NVFP4 and MXFP8; 16 routed id sets rotate so the expert bytes come
// from DRAM, not L2. Every geometry must give the activation and output bytes of the one-column geometry (bitwise);
// then us per launch, registers and local memory per variant. --check-only = identity only.
// --grouped measures the complete grouped decode schedule at serving widths.
// --grouped --format mxfp8|nvfp4 selects one process arm for interleaved timing.

#include "moe_core/microscaled_expert_batch_decode.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string_view>
#include <vector>

namespace {

namespace packed = strix::weight::microscaled;
namespace r1 = strix::moe_core::microscaled_r1;
namespace grouped = strix::moe_core::device_grouped;
namespace decode = strix::moe_core::expert_batch_decode;
using packed::MatrixFormat;

constexpr unsigned kHidden = 2304, kInter = 1152, kExperts = 128, kTop = 8, kSets = 16;
bool g_fail = false;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA error %s: %s\nRESULT FAIL\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <class T>
T* upload(const std::vector<T>& host) {
    T* p = nullptr;
    check(cudaMalloc(&p, host.size() * sizeof(T)), "malloc");
    check(cudaMemcpy(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
}

template <MatrixFormat F>
struct Pack {
    static constexpr unsigned ratio = F == MatrixFormat::nvfp4 ? 2U : 1U, block = F == MatrixFormat::nvfp4 ? 16U : 32U;
    static std::uint8_t code(std::mt19937& rng) {
        if constexpr (F == MatrixFormat::nvfp4) return static_cast<std::uint8_t>(rng());
        std::uint8_t c = static_cast<std::uint8_t>(rng());
        return (c & 0x7fU) == 0x7fU ? static_cast<std::uint8_t>(c & 0xf0U) : c;  // no E4M3 NaN
    }
    static std::uint8_t scale(std::mt19937& rng) {  // E4M3 0x30..0x3f (NVFP4), E8M0 120..131 (MXFP8)
        return F == MatrixFormat::nvfp4 ? static_cast<std::uint8_t>(0x30U + rng() % 16U) : static_cast<std::uint8_t>(120U + rng() % 12U);
    }
    static packed::PackedMatrix matrix(std::mt19937& rng, unsigned rows, unsigned cols, packed::RowOrder order) {
        std::vector<std::uint8_t> codes(std::size_t{rows} * cols / ratio), scales(std::size_t{rows} * cols / block);
        for (auto& c : codes) c = code(rng);
        for (auto& s : scales) s = scale(rng);
        return {upload(codes), upload(scales), rows, cols, F == MatrixFormat::nvfp4 ? 1.0F / 64.0F : 1.0F, order};
    }
};

struct Buffers {
    grouped::ExpertWeights* matrices;
    unsigned* ids[kSets];
    float *weights, *input, *output;
    std::uint16_t* activation;
};

template <MatrixFormat F>
Buffers make(std::uint64_t& expert_bytes, unsigned rows = r1::kMaxRows, bool shared_routes = false) {
    std::mt19937 rng(F == MatrixFormat::nvfp4 ? 41U : 43U);
    std::vector<grouped::ExpertWeights> experts(kExperts);
    for (auto& e : experts) {
        e.gate_up = Pack<F>::matrix(rng, 2U * kInter, kHidden, packed::RowOrder::interleaved_halves);
        e.down = Pack<F>::matrix(rng, kHidden, kInter, packed::RowOrder::contiguous);
    }
    expert_bytes = (3ULL * kInter * kHidden) / Pack<F>::ratio + (3ULL * kInter * kHidden) / Pack<F>::block;
    Buffers b{};
    b.matrices = upload(experts);
    std::vector<unsigned> all(kExperts);
    for (unsigned i = 0; i < kExperts; ++i) all[i] = i;
    std::mt19937 route_rng(19937U);
    auto& routes = rows == r1::kMaxRows ? rng : route_rng;
    for (unsigned s = 0; s < kSets; ++s) {
        std::vector<unsigned> ids;
        for (unsigned row = 0; row < rows; ++row) {
            std::shuffle(all.begin(), all.end(), routes);
            if (shared_routes) {
                // Keep two routed experts shared within the round, rotating
                // them between rounds. Leave the other six slots spread out.
                const auto hot = (2U * s) % kExperts;
                std::iter_swap(all.begin(), std::find(all.begin(), all.end(), hot));
                std::iter_swap(all.begin() + 1U, std::find(all.begin() + 1U, all.end(), hot + 1U));
            }
            ids.insert(ids.end(), all.cbegin(), all.cbegin() + kTop);
        }
        b.ids[s] = upload(ids);
    }
    std::uniform_real_distribution<float> u(-1.0F, 1.0F), w(0.05F, 0.3F);
    std::vector<float> weights(rows * kTop), input(std::size_t{rows} * kHidden);
    std::mt19937 input_rng(19937U);
    auto& activations = rows == r1::kMaxRows ? rng : input_rng;
    for (auto& x : weights) x = w(activations);
    for (auto& x : input) x = u(activations);
    b.weights = upload(weights);
    b.input = upload(input);
    check(cudaMalloc(&b.output, sizeof(float) * rows * kHidden), "malloc");
    check(cudaMalloc(&b.activation, sizeof(std::uint16_t) * rows * kTop * kInter), "malloc");
    return b;
}

void release(const Buffers& b) {
    std::vector<grouped::ExpertWeights> experts(kExperts);
    check(cudaMemcpy(experts.data(), b.matrices, experts.size() * sizeof(experts[0]), cudaMemcpyDeviceToHost), "copy");
    for (const auto& e : experts) {
        for (const auto& matrix : {e.gate_up, e.down}) {
            check(cudaFree(const_cast<std::uint8_t*>(matrix.codes)), "free codes");
            check(cudaFree(const_cast<std::uint8_t*>(matrix.block_scales)), "free scales");
        }
    }
    for (auto* ids : b.ids) check(cudaFree(ids), "free routes");
    check(cudaFree(b.matrices), "free experts");
    check(cudaFree(b.weights), "free route weights");
    check(cudaFree(b.input), "free inputs");
    check(cudaFree(b.output), "free outputs");
    check(cudaFree(b.activation), "free activations");
}

r1::Args args_of(const Buffers& b, unsigned set) {
    return {b.matrices, b.ids[set], b.weights, nullptr, b.input, b.activation, b.output, kExperts, kHidden, kInter,
            30.0F, 30.0F};
}

std::uint64_t fnv(const void* p, std::size_t n) {
    std::uint64_t h = 1469598103934665603ULL;
    for (std::size_t i = 0; i < n; ++i) h = (h ^ static_cast<const unsigned char*>(p)[i]) * 1099511628211ULL;
    return h;
}

struct Reference {
    std::vector<std::uint16_t> activation;
    std::vector<float> output;
};

Reference read_output(const Buffers& b, unsigned rows) {
    Reference data{std::vector<std::uint16_t>(std::size_t{rows} * kTop * kInter),
                   std::vector<float>(std::size_t{rows} * kHidden)};
    check(cudaMemcpy(data.activation.data(), b.activation, data.activation.size() * sizeof(std::uint16_t),
                     cudaMemcpyDeviceToHost), "copy activations");
    check(cudaMemcpy(data.output.data(), b.output, data.output.size() * sizeof(float), cudaMemcpyDeviceToHost),
          "copy output");
    return data;
}

bool same_output(const Reference& a, const Reference& b) {
    return a.activation == b.activation &&
           std::memcmp(a.output.data(), b.output.data(), a.output.size() * sizeof(float)) == 0;
}

template <MatrixFormat F, unsigned GC, unsigned DC>
void variant(const Buffers& b, std::uint64_t expert_bytes, unsigned rows, int iters, bool check_only, Reference& ref) {
    const auto gate = r1::detail::gate_up<F, kTop, GC>;
    const auto down = r1::detail::down_combine<F, kTop, DC>;
    const dim3 gate_grid(r1::gate_blocks(kInter, GC), rows * kTop), down_grid(r1::down_blocks(kHidden, DC), rows);
    const unsigned threads = r1::detail::kThreads;
    check(cudaMemset(b.output, 0, sizeof(float) * rows * kHidden), "memset");
    gate<<<gate_grid, threads>>>(args_of(b, 0));
    down<<<down_grid, threads>>>(args_of(b, 0));
    check(cudaDeviceSynchronize(), "identity run");
    const auto data = read_output(b, rows);
    const bool first = ref.activation.empty();
    if (first) ref = data;
    const bool equal = same_output(data, ref);
    cudaFuncAttributes ga{}, da{};
    check(cudaFuncGetAttributes(&ga, gate), "attr");
    check(cudaFuncGetAttributes(&da, down), "attr");
    const bool ok = equal && ga.localSizeBytes == 0 && da.localSizeBytes == 0;
    if (!ok) g_fail = true;
    const char* fmt = F == MatrixFormat::nvfp4 ? "nvfp4" : "mxfp8";
    std::printf("BITS %s rows=%u g%u d%u regs gate=%d down=%d local=%zu/%zu out=%016llx %s %s\n", fmt, rows, GC, DC,
                ga.numRegs, da.numRegs, ga.localSizeBytes, da.localSizeBytes,
                static_cast<unsigned long long>(fnv(data.output.data(), data.output.size() * sizeof(float))),
                first ? "REF" : (equal ? "EQUAL" : "DIFF"), ok ? "PASS" : "FAIL");
    if (check_only) return;
    cudaEvent_t e0, e1, e2;
    check(cudaEventCreate(&e0), "event");
    check(cudaEventCreate(&e1), "event");
    check(cudaEventCreate(&e2), "event");
    for (int i = 0; i < 20; ++i) gate<<<gate_grid, threads>>>(args_of(b, static_cast<unsigned>(i) % kSets));
    check(cudaEventRecord(e0), "record");
    for (int i = 0; i < iters; ++i) gate<<<gate_grid, threads>>>(args_of(b, static_cast<unsigned>(i) % kSets));
    check(cudaEventRecord(e1), "record");
    for (int i = 0; i < iters; ++i) down<<<down_grid, threads>>>(args_of(b, static_cast<unsigned>(i) % kSets));
    check(cudaEventRecord(e2), "record");
    check(cudaEventSynchronize(e2), "sync");
    float g_ms = 0.0F, d_ms = 0.0F;
    check(cudaEventElapsedTime(&g_ms, e0, e1), "elapsed");
    check(cudaEventElapsedTime(&d_ms, e1, e2), "elapsed");
    const double g_us = 1000.0 * g_ms / iters, d_us = 1000.0 * d_ms / iters;
    // expert bytes per launch counted per routed assignment (rows > 1 may share experts: then L2 serves some of them)
    const double gate_mb = rows * kTop * expert_bytes * (2.0 / 3.0) / 1e6, down_mb = rows * kTop * expert_bytes / 3.0 / 1e6;
    std::printf("TIME %s rows=%u g%u d%u gate_us=%.2f down_us=%.2f sum_us=%.2f gate_GBs=%.0f down_GBs=%.0f\n", fmt, rows,
                GC, DC, g_us, d_us, g_us + d_us, gate_mb * 1e3 / g_us, down_mb * 1e3 / d_us);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaEventDestroy(e2);
}

template <MatrixFormat F>
void run_format(int iters, bool check_only) {
    std::uint64_t expert_bytes = 0;
    const Buffers b = make<F>(expert_bytes);
    for (const unsigned rows : {1U, 4U}) {
    Reference ref;
    variant<F, 1, 1>(b, expert_bytes, rows, iters, check_only, ref);  // reference geometry: first
    variant<F, 2, 2>(b, expert_bytes, rows, iters, check_only, ref);
    variant<F, 2, 4>(b, expert_bytes, rows, iters, check_only, ref);
    variant<F, 4, 4>(b, expert_bytes, rows, iters, check_only, ref);
    // the backend default geometry of this build must also match
    variant<F, r1::detail::kGateColumns, r1::detail::kDownColumns>(b, expert_bytes, rows, iters, check_only, ref);
    }
    release(b);
}

template <MatrixFormat F>
void run_grouped_format(int iters, bool check_only, bool shared_routes) {
    constexpr unsigned max_rows = 64U;
    constexpr auto route_words = decode::compact_tile_bytes(max_rows, kTop, kExperts) / sizeof(unsigned);
    constexpr auto projection_words = std::size_t{max_rows} * kTop * kHidden / 2U;
    unsigned* routes = nullptr;
    float* projections = nullptr;
    check(cudaMalloc(&routes, route_words * sizeof(unsigned)), "malloc routes");
    check(cudaMalloc(&projections, projection_words * sizeof(float)), "malloc projections");
    std::uint64_t expert_bytes = 0U;
    const auto b = make<F>(expert_bytes, max_rows, shared_routes);
    const r1::ExpertBatchDecodeWorkspace scratch{std::size_t{max_rows} * kTop * kInter,
                                             {routes, route_words}, {projections, projection_words}};
    const char* format = F == MatrixFormat::nvfp4 ? "nvfp4" : "mxfp8";
    const char* distribution = shared_routes ? "shared" : "spread";
    cudaEvent_t start{}, stop{};
    check(cudaEventCreate(&start), "event");
    check(cudaEventCreate(&stop), "event");
    for (const unsigned rows : {1U, 8U, 32U, 64U}) {
        const auto launch = [&](bool compact, unsigned set) {
            const auto args = args_of(b, set);
            if (rows == 1U) {
                check(r1::launch<F, kTop>(args, nullptr), "single");
                return;
            }
            if constexpr (F == MatrixFormat::nvfp4) {
                if (compact) {
                    const auto status = r1::try_launch_staged_expert_batch_decode<F, kExperts, kTop>(
                        args, rows, scratch, nullptr);
                    check(status.value_or(cudaErrorInvalidValue), "compact");
                    return;
                }
            }
            check(r1::launch_expert_batch_decode<F, kTop>(args, rows, scratch.activations, nullptr), "grouped");
        };
        const bool compare = F == MatrixFormat::nvfp4 && rows > 1U;
        if (compare || check_only) {
            const auto poison = [&] {
                check(cudaMemset(b.activation, 0xff, std::size_t{rows} * kTop * kInter * sizeof(std::uint16_t)),
                      "poison activations");
                check(cudaMemset(b.output, 0xff, std::size_t{rows} * kHidden * sizeof(float)), "poison output");
            };
            poison();
            launch(false, 0U);
            const auto reference = read_output(b, rows);
            poison();
            launch(compare, 0U);
            const auto candidate = read_output(b, rows);
            const bool equal = std::all_of(reference.output.begin(), reference.output.end(),
                                           [](float value) { return std::isfinite(value); }) &&
                               std::find(reference.activation.begin(), reference.activation.end(), 0xffffU) ==
                                   reference.activation.end() &&
                               same_output(reference, candidate);
            std::printf("BITS grouped %s rows=%u routes=%s %s\n", format, rows, distribution, equal ? "EQUAL" : "DIFF");
            g_fail |= !equal;
        }
        if (check_only) continue;
        constexpr bool order[] = {false, true, true, false};
        for (const bool compact : order) {
            if (compact && !compare) continue;
            for (unsigned i = 0; i < kSets; ++i) launch(compact, i);
            check(cudaEventRecord(start), "record");
            for (int i = 0; i < iters; ++i) launch(compact, static_cast<unsigned>(i) % kSets);
            check(cudaEventRecord(stop), "record");
            check(cudaEventSynchronize(stop), "sync");
            float ms = 0.0F;
            check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
            std::printf("TIME grouped %s rows=%u routes=%s compact=%u us=%.2f\n", format, rows, distribution,
                        static_cast<unsigned>(compact), 1000.0 * ms / iters);
        }
    }
    check(cudaEventDestroy(start), "destroy event");
    check(cudaEventDestroy(stop), "destroy event");
    check(cudaFree(routes), "free compact routes");
    check(cudaFree(projections), "free projections");
    release(b);
}

}  // namespace

int main(int argc, char** argv) {
    int iters = 200;
    bool check_only = false;
    bool grouped = false;
    std::string_view format;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
        else if (!std::strcmp(argv[i], "--check-only")) check_only = true;
        else if (!std::strcmp(argv[i], "--grouped")) grouped = true;
        else if (!std::strcmp(argv[i], "--format") && i + 1 < argc) format = argv[++i];
        else {
            std::fprintf(stderr, "expected --iters N, --check-only, --grouped or --format mxfp8|nvfp4\n");
            return 2;
        }
    }
    if (!format.empty() && (!grouped || (format != "mxfp8" && format != "nvfp4"))) {
        std::fprintf(stderr, "--format mxfp8|nvfp4 requires --grouped\n");
        return 2;
    }
    if (grouped) {
        for (const bool shared_routes : {false, true}) {
            if (format.empty() || format == "nvfp4")
                run_grouped_format<MatrixFormat::nvfp4>(iters, check_only, shared_routes);
            if (format == "mxfp8" || (format.empty() && !check_only))
                run_grouped_format<MatrixFormat::mxfp8>(iters, check_only, shared_routes);
        }
    } else {
        std::printf("GEOMETRY default g%u d%u\n", r1::detail::kGateColumns, r1::detail::kDownColumns);
        run_format<MatrixFormat::nvfp4>(iters, check_only);
        run_format<MatrixFormat::mxfp8>(iters, check_only);
    }
    std::printf("RESULT %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
