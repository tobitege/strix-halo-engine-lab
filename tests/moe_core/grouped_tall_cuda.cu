// Device fixture and no-model bench of the tall slab schedule of the grouped BF16 expert projection
// (plan: moe_core/grouped_tall_plan.hpp; body: mma::microscaled::detail::projection_tall).
//  fixture: every tall form against the incumbent staged schedule, bitwise (memcmp of the whole output, sentinels included):
//           NVFP4 (reference and shift decode) and MXFP8, contiguous and interleaved rows, K in {32, 96, 1152, 2304},
//           N in {128, 256, 2304}, ragged expert runs of 1 .. 300 rows cut into 128-row tiles, special operand values
//           (signed zeros, subnormals, infinities, NaN, NaN block scales), a device tile count below the launch count, and a
//           raised failure word (no store). The automatic schedule is checked to equal both.
//  --bench [T...]: one Inkling-class grouped projection pair per format per chunk of T tokens (default 2048 and 8192; 8 of
//           128 experts per token, random routes),
//           the incumbent staged schedule against each tall form, interleaved, medians of 15; bitwise check of every arm.
#include "cuda/core/mma_tile.cuh"
#include "attn_core/prepared_gqa.hpp"
#include "core/residual_mix.hpp"
#include "moe_core/device_grouped_plan.hpp"
#include "moe_core/grouped_tall_plan.hpp"
#include "moe_core/expert_activation.hpp"
#include "moe_core/grouped_rows.hpp"
#include "../cuda_core/pdl_harness.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

namespace {

namespace tile = strix::cuda::core::mma::microscaled;
namespace tall = strix::moe_core::grouped_tall;
namespace view = strix::moe_core::grouped_microscaled;
namespace packed = strix::weight::microscaled;
using Format = packed::MatrixFormat;

#define CK(x)                                                                                              \
    do {                                                                                                   \
        const cudaError_t e_ = (x);                                                                        \
        if (e_ != cudaSuccess) {                                                                           \
            std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);         \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)

int failures = 0;

// Explicit device buffers and copies only: the host never touches device-visible memory (managed memory
// faults on a host access while a kernel runs when the driver has no concurrent managed access, e.g. WDDM).
template <class T>
T* device_buffer(std::size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, std::max<std::size_t>(n, 1U) * sizeof(T)));
    return p;
}
template <class T>
void to_device(T* dst, const std::vector<T>& src) {
    CK(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
}
template <class T>
std::vector<T> to_host(const T* src, std::size_t n) {
    std::vector<T> out(n);
    CK(cudaMemcpy(out.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
}

std::uint16_t bf16_bits(float v) { return strix::weight::scalar_float::bf16_encode(v); }

// Schedules under test: the incumbent, the default resolution, explicit tall, and every instantiated form.
// r16_pdl / r64_pdl: the same forms launched with a programmatic dependency (entry wait), run on created streams only.
// r64_k64 / r16_k64: the deep-K forms (shapes with K % 64 != 0 or MXFP8 over the shared budget refuse; the arm is skipped).
enum class Arm { staged, automatic, tall, r128_s4, r128_s3, r128_w16, r64, r128_n4, r128_direct, r256, r16, r16_pdl, r64_pdl,
                 plan, plan_pdl, r64_k64, r16_k64 };
constexpr Arm kArms[] = {Arm::staged, Arm::automatic, Arm::tall, Arm::r128_s4, Arm::r128_s3, Arm::r128_w16, Arm::r64,
                         Arm::r128_n4, Arm::r128_direct, Arm::r16, Arm::r64_k64, Arm::r16_k64};
const char* arm_name(Arm a) {
    switch (a) {
    case Arm::staged: return "staged";
    case Arm::automatic: return "automatic";
    case Arm::tall: return "tall";
    case Arm::r128_s4: return tall::name(tall::FormId::r128_k32_s4);
    case Arm::r128_s3: return tall::name(tall::FormId::r128_k32_s3);
    case Arm::r128_w16: return tall::name(tall::FormId::r128_w16_k32_s4);
    case Arm::r64: return tall::name(tall::FormId::r64_k32_s4);
    case Arm::r128_n4: return tall::name(tall::FormId::r128_n4_k32_s4);
    case Arm::r128_direct: return tall::name(tall::FormId::r128_k32_s4_direct);
    case Arm::r256: return tall::name(tall::FormId::r256_k32_s3);
    case Arm::r16: return tall::name(tall::FormId::r16_k32_s6);
    case Arm::r16_pdl: return "r16.k32.s6+pdl";
    case Arm::r64_pdl: return "r64.k32.s4+pdl";
    case Arm::plan: return "plan64.auto";
    case Arm::plan_pdl: return "plan64.r64+pdl";
    case Arm::r64_k64: return tall::name(tall::FormId::r64_k64_s4);
    case Arm::r16_k64: return tall::name(tall::FormId::r16_k64_s8);
    }
    return "?";
}

template <Format F>
cudaError_t run(Arm arm, view::Args args, cudaStream_t stream) {
    switch (arm) {
    case Arm::staged: args.schedule = view::Schedule::staged; return tile::launch<F>(args, stream);
    case Arm::automatic: args.schedule = view::Schedule::automatic; return tile::launch<F>(args, stream);
    case Arm::tall: args.schedule = view::Schedule::tall; return tile::launch<F>(args, stream);
    case Arm::r128_s4: return tile::detail::launch_tall_form<F, tall::FormId::r128_k32_s4>(args, stream);
    case Arm::r128_s3: return tile::detail::launch_tall_form<F, tall::FormId::r128_k32_s3>(args, stream);
    case Arm::r128_w16: return tile::detail::launch_tall_form<F, tall::FormId::r128_w16_k32_s4>(args, stream);
    case Arm::r64: return tile::detail::launch_tall_form<F, tall::FormId::r64_k32_s4>(args, stream);
    case Arm::r128_n4: return tile::detail::launch_tall_form<F, tall::FormId::r128_n4_k32_s4>(args, stream);
    case Arm::r128_direct: return tile::detail::launch_tall_form<F, tall::FormId::r128_k32_s4_direct>(args, stream);
    case Arm::r256: return tile::detail::launch_tall_form<F, tall::FormId::r256_k32_s3>(args, stream);
    case Arm::r16: return tile::detail::launch_tall_form<F, tall::FormId::r16_k32_s6>(args, stream);
    case Arm::r16_pdl: return tile::detail::launch_tall_form<F, tall::FormId::r16_k32_s6, true>(args, stream);
    case Arm::r64_pdl: return tile::detail::launch_tall_form<F, tall::FormId::r64_k32_s4, true>(args, stream);
    // Plan tile (grouped_plan_tile.hpp): the caller passes the runs cut at 64 rows (max_tile_rows 64).
    case Arm::plan: args.schedule = view::Schedule::automatic; return tile::launch<F>(args, stream);
    case Arm::plan_pdl: return tile::detail::launch_tall_form<F, tall::FormId::r64_k32_s4, true>(args, stream);
    case Arm::r64_k64: return tile::detail::launch_tall_form<F, tall::FormId::r64_k64_s4>(args, stream);
    case Arm::r16_k64: return tile::detail::launch_tall_form<F, tall::FormId::r16_k64_s8>(args, stream);
    }
    return cudaErrorInvalidValue;
}

// A deep-K arm runs only where its form admits the launch (K % 64, the device's opt-in shared memory); the explicit form
// launch does not check the shape, the selection does (tall::fits).
template <Format F>
bool arm_admits(Arm arm, const view::Args& args) {
    if (arm != Arm::r64_k64 && arm != Arm::r16_k64) return true;
    int optin = 0;
    if (tile::detail::query_shared_budget(optin) != cudaSuccess || optin <= 0) return false;
    const tall::FormId id = arm == Arm::r64_k64 ? tall::FormId::r64_k64_s4 : tall::FormId::r16_k64_s8;
    return tall::fits(args, id, packed::PackedOperand<F>::kNvfp4, static_cast<std::size_t>(optin));
}

// A 64-row form takes a 128-row plan as two row slices; every arm sees the same tiles.
struct Case {
    unsigned inputs, outputs;
    packed::RowOrder order;
    unsigned scale_skew = 0;  // bytes the scale array starts past a 4-byte boundary (the byte-copy path of chunked scales)
};

template <Format F>
void fixture_case(const Case& c, view::Decode decode, std::mt19937& rng) {
    using Operand = packed::PackedOperand<F>;
    const std::vector<unsigned> runs = {1U, 15U, 16U, 17U, 63U, 64U, 65U, 100U, 127U, 128U, 129U, 200U, 300U};
    const unsigned experts = static_cast<unsigned>(runs.size());
    const unsigned rows = std::accumulate(runs.begin(), runs.end(), 0U);
    const std::size_t w_codes = std::size_t{c.outputs} * c.inputs / (Operand::kNvfp4 ? 2U : 1U);
    const std::size_t w_scales = std::size_t{c.outputs} * c.inputs / Operand::kBlockColumns;
    std::vector<std::uint8_t> h_codes(w_codes * experts), h_scales(w_scales * experts);
    std::vector<std::uint16_t> h_input(std::size_t{rows} * c.inputs);
    for (auto& code : h_codes) {
        const auto bits = static_cast<std::uint8_t>(rng() & 0xffU);
        code = !Operand::kNvfp4 && (bits & 0x7fU) == 0x7fU ? static_cast<std::uint8_t>(bits - 1U) : bits;
    }
    for (auto& scale : h_scales) {
        const auto r = rng() % 1000U;
        if constexpr (Operand::kNvfp4)  // mostly normal E4M3, some zero, maximum, NaN (0x7f) and subnormal scales
            scale = static_cast<std::uint8_t>(r < 3U ? 0x00U : r < 6U ? 0x7eU : r < 8U ? 0x7fU : r < 12U ? 0x03U
                                                                                : 0x28U + rng() % 24U);
        else
            scale = static_cast<std::uint8_t>(r < 4U ? 0x7fU : 120U + rng() % 14U);
    }
    for (auto& in : h_input) {
        const auto r = rng() % 4000U;
        float v = static_cast<float>(static_cast<int>(rng() % 4097U) - 2048) / 1024.0F;
        if (r == 0U) v = -0.0F;
        else if (r == 1U) v = 1.0e-39F;  // BF16 subnormal
        else if (r == 2U) v = (rng() & 1U) != 0U ? std::numeric_limits<float>::infinity()
                                                   : -std::numeric_limits<float>::infinity();
        else if (r == 3U) v = std::numeric_limits<float>::quiet_NaN();
        in = bf16_bits(v);
    }
    auto* codes = device_buffer<std::uint8_t>(h_codes.size());
    auto* scales_base = device_buffer<std::uint8_t>(h_scales.size() + 4U);
    auto* scales = scales_base + c.scale_skew;
    auto* input = device_buffer<std::uint16_t>(h_input.size());
    to_device(codes, h_codes);
    to_device(scales, h_scales);
    to_device(input, h_input);
    // Expert-major runs cut into tiles of at most 128 rows (the plan's CSR cut). Descriptors hold device pointers.
    std::vector<view::TileRows> host_tiles, host_tiles256;  // the 128-row cut and the wide cut of the same runs
    unsigned first = 0, max_rows = 0, max_rows256 = 0;
    for (unsigned e = 0; e < experts; ++e) {
        const packed::PackedMatrix w{codes + w_codes * e, scales + w_scales * e, c.outputs, c.inputs, 0.375F, c.order};
        for (unsigned r = 0; r < runs[e]; r += tile::kRowsPerTile) {
            const unsigned live = std::min(tile::kRowsPerTile, runs[e] - r);
            max_rows = std::max(max_rows, live);
            host_tiles.push_back({w, input + std::size_t{first + r} * c.inputs, nullptr, c.inputs, c.outputs, live});
        }
        for (unsigned r = 0; r < runs[e]; r += tall::kWideRows) {
            const unsigned live = std::min(tall::kWideRows, runs[e] - r);
            max_rows256 = std::max(max_rows256, live);
            host_tiles256.push_back({w, input + std::size_t{first + r} * c.inputs, nullptr, c.inputs, c.outputs, live});
        }
        first += runs[e];
    }
    const unsigned count = static_cast<unsigned>(host_tiles.size());
    const std::size_t out_elems = std::size_t{rows} * c.outputs;
    auto* tiles = device_buffer<view::TileRows>(count);
    auto* reference = device_buffer<float>(out_elems);
    auto* actual = device_buffer<float>(out_elems);
    auto* tile_count = device_buffer<unsigned>(1);
    auto* failure = device_buffer<unsigned>(1);
    // Descriptor and output rewrites happen only after a device synchronize and before the next launch.
    const auto bind_tiles = [&](view::TileRows* d_tiles, const std::vector<view::TileRows>& src, float* out) {
        std::vector<view::TileRows> bound = src;
        for (auto& t : bound) t.output = out + static_cast<std::size_t>(t.input - input) / c.inputs * c.outputs;
        to_device(d_tiles, bound);
    };
    const auto bind = [&](float* out) { bind_tiles(tiles, host_tiles, out); };
    const std::vector<float> sentinel(out_elems, -1.0e30F);
    const auto fill = [&](float* out) { to_device(out, sentinel); };
    const auto same = [&](const char* label) {
        const auto ref = to_host(reference, out_elems);
        const auto act = to_host(actual, out_elems);
        if (std::memcmp(ref.data(), act.data(), out_elems * sizeof(float)) == 0) return true;
        std::size_t i = 0;
        while (std::memcmp(&ref[i], &act[i], sizeof(float)) == 0) ++i;
        std::printf("FAIL %s: first difference at row %zu output %zu (%a vs %a)\n", label, i / c.outputs,
                    i % c.outputs, static_cast<double>(ref[i]), static_cast<double>(act[i]));
        return false;
    };
    view::Args args{tiles, count, c.inputs, c.outputs, nullptr, nullptr, max_rows};
    args.decode = decode;
    char what[256], label[320];
    std::snprintf(what, sizeof what, "%s K=%u N=%u %s %s", Operand::kNvfp4 ? "nvfp4" : "mxfp8", c.inputs, c.outputs,
                  c.order == packed::RowOrder::contiguous ? "contiguous" : "interleaved",
                  decode == view::Decode::shift ? "shift" : "reference");

    fill(reference);
    bind(reference);
    CK(run<F>(Arm::staged, args, nullptr));
    CK(cudaDeviceSynchronize());
    {  // The incumbent plan (runs cut at 64 rows, one 64-row CTA per tile) gives the same bits as the 128-row plan.
        std::vector<view::TileRows> cut64;
        for (const auto& t : host_tiles)
            for (unsigned r = 0; r < t.rows; r += 64U)
                cut64.push_back({t.weights, t.input + std::size_t{r} * c.inputs, nullptr, c.inputs, c.outputs,
                                 std::min(64U, t.rows - r)});
        auto* tiles64 = device_buffer<view::TileRows>(cut64.size());
        fill(actual);
        bind_tiles(tiles64, cut64, actual);
        view::Args args64{tiles64, static_cast<unsigned>(cut64.size()), c.inputs, c.outputs, nullptr, nullptr,
                          std::min(64U, max_rows)};
        args64.decode = decode;
        CK(run<F>(Arm::staged, args64, nullptr));
        CK(cudaDeviceSynchronize());
        std::snprintf(label, sizeof label, "%s: 128-row plan vs 64-row plan (staged)", what);
        if (!same(label)) ++failures;
        CK(cudaFree(tiles64));
    }
    for (const Arm arm : kArms) {
        if (arm == Arm::staged || !arm_admits<F>(arm, args)) continue;
        fill(actual);
        bind(actual);
        CK(run<F>(arm, args, nullptr));
        CK(cudaDeviceSynchronize());
        std::snprintf(label, sizeof label, "%s arm %s", what, arm_name(arm));
        if (!same(label)) ++failures;
        if (arm == Arm::r128_s4) {
            // All fixture K values (including the narrow calls after wider calls) must
            // leave the same function-wide ceiling. A per-launch K-sized attribute
            // can invalidate a concurrent wider launch on another host thread.
            auto* kernel = tile::detail::projection_tall<F, tall::FormId::r128_k32_s4, false>;
            if constexpr (Operand::kNvfp4)
                if (decode == view::Decode::shift)
                    kernel = tile::detail::projection_tall<F, tall::FormId::r128_k32_s4, true>;
            int device = 0, optin = 0;
            cudaFuncAttributes attributes{};
            CK(cudaGetDevice(&device));
            CK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
            CK(cudaFuncGetAttributes(&attributes, kernel));
            if (optin <= 0 || attributes.sharedSizeBytes >= static_cast<std::size_t>(optin) ||
                attributes.maxDynamicSharedSizeBytes != optin - static_cast<int>(attributes.sharedSizeBytes)) {
                std::printf("FAIL %s: K-dependent tall shared-memory ceiling (%d)\n", what,
                            attributes.maxDynamicSharedSizeBytes);
                ++failures;
            }
        }
    }
    {  // The wide cut (runs cut at 256 rows): the 256-row form (where the shape fits it), the 128-row form over two row
       // slices, the automatic choice (the 256-row form, else the 128-row fallback) and explicit tall store the staged bits;
       // a staged request is refused and stores nothing (a 256-row tile is never truncated to 128 rows).
        const unsigned count256 = static_cast<unsigned>(host_tiles256.size());
        auto* tiles256 = device_buffer<view::TileRows>(count256);
        view::Args wide{tiles256, count256, c.inputs, c.outputs, nullptr, nullptr, max_rows256};
        wide.decode = decode;
        const auto run_wide = [&](Arm arm) {
            fill(actual);
            bind_tiles(tiles256, host_tiles256, actual);
            CK(run<F>(arm, wide, nullptr));
            CK(cudaDeviceSynchronize());
            std::snprintf(label, sizeof label, "%s wide cut arm %s", what, arm_name(arm));
            if (!same(label)) ++failures;
        };
        if (tall::fits_shape(tall::form(tall::FormId::r256_k32_s3), c.inputs, c.outputs, Operand::kNvfp4)) run_wide(Arm::r256);
        run_wide(Arm::r128_s4);
        run_wide(Arm::automatic);
        run_wide(Arm::tall);
        fill(actual);
        bind_tiles(tiles256, host_tiles256, actual);
        wide.schedule = view::Schedule::staged;
        if (tile::launch<F>(wide, nullptr) != cudaErrorInvalidValue) {
            std::printf("FAIL %s: staged accepted a wide-cut tile\n", what);
            ++failures;
        }
        (void)cudaGetLastError();
        CK(cudaDeviceSynchronize());
        const auto kept = to_host(actual, out_elems);
        if (std::memcmp(kept.data(), sentinel.data(), out_elems * sizeof(float)) != 0) {
            std::printf("FAIL %s: refused staged launch stored\n", what);
            ++failures;
        }
        CK(cudaFree(tiles256));
    }
    // A device tile count below the launch count: tiles past it are not touched (same in both schedules).
    to_device(tile_count, std::vector<unsigned>{count / 2U});
    view::Args bounded = args;
    bounded.tile_count = tile_count;
    fill(reference);
    bind(reference);
    CK(run<F>(Arm::staged, bounded, nullptr));
    CK(cudaDeviceSynchronize());
    fill(actual);
    bind(actual);
    CK(run<F>(Arm::tall, bounded, nullptr));
    CK(cudaDeviceSynchronize());
    std::snprintf(label, sizeof label, "%s: device tile count bound", what);
    if (!same(label)) ++failures;
    // A raised failure word: nothing stored.
    to_device(failure, std::vector<unsigned>{1U});
    view::Args failed = args;
    failed.failure = failure;
    fill(actual);
    bind(actual);
    CK(run<F>(Arm::tall, failed, nullptr));
    CK(cudaDeviceSynchronize());
    const auto stored = to_host(actual, out_elems);
    if (std::memcmp(stored.data(), sentinel.data(), out_elems * sizeof(float)) != 0) {
        std::printf("FAIL %s: tall stored under a raised failure word\n", what);
        ++failures;
    }
    CK(cudaFree(codes));
    CK(cudaFree(scales_base));
    CK(cudaFree(input));
    CK(cudaFree(tiles));
    CK(cudaFree(reference));
    CK(cudaFree(actual));
    CK(cudaFree(tile_count));
    CK(cudaFree(failure));
}

// ---- Narrow policy (tall::NarrowMode, r16_k32_s6): bits, ordered-vs-PDL in a poisoned captured graph, R8 timing ----
// Visits of one-request verify windows: every expert holds 1..16 rows (Inkling R8: 12 experts with 2 rows, 40 with 1 =
// 64 assignments; R1, R2 and R16 draws as well). The decode body (staged schedule at <= 16 rows) is the reference.

__global__ void poison_words(std::uint32_t* p, std::size_t words) {
    for (std::size_t i = blockIdx.x * std::size_t{blockDim.x} + threadIdx.x; i < words; i += std::size_t{gridDim.x} * blockDim.x)
        p[i] = 0xffffffffU;  // BF16 / FP32 NaN in every lane
}

// Producer of the projection's input rows. It signals its dependents FIRST and then spins, so a PDL dependent launches while
// the rows still hold the poison: only the dependent's entry wait makes it read the copied rows (seeded hazard).
__global__ void slow_copy(const std::uint16_t* src, std::uint16_t* dst, std::size_t n, long long spin) {
    strix::cuda_core::pdl_trigger();
    if (threadIdx.x == 0U) {
        const long long t0 = clock64();
        while (clock64() - t0 < spin) {}
    }
    __syncthreads();
    for (std::size_t i = blockIdx.x * std::size_t{blockDim.x} + threadIdx.x; i < n; i += std::size_t{gridDim.x} * blockDim.x)
        dst[i] = src[i];
}

std::vector<unsigned> narrow_runs(unsigned rows) {
    switch (rows) {
    case 1U: return std::vector<unsigned>(8U, 1U);
    case 2U: return {2U, 2U, 1U, 1U, 1U, 1U, 1U, 1U, 1U, 1U, 1U, 1U, 1U, 1U};
    case 8U: {
        std::vector<unsigned> runs(12U, 2U);
        runs.resize(52U, 1U);
        return runs;
    }
    default: {  // 16 rows: 128 assignments, one expert at the 16-row ceiling
        std::vector<unsigned> runs = {16U, 5U, 4U, 4U, 3U, 3U, 3U, 2U, 2U, 2U, 2U, 2U, 2U, 2U, 2U, 2U};
        unsigned sum = std::accumulate(runs.begin(), runs.end(), 0U);
        while (sum < 128U) { runs.push_back(1U); ++sum; }
        return runs;
    }
    }
}

// One projection of a narrow visit: distinct weights per expert (sets x experts matrices, so a timing loop can rotate past
// the L2), input rows in expert-major order, tiles bound to an output buffer.
template <Format F>
struct NarrowVisit {
    using Operand = packed::PackedOperand<F>;
    unsigned inputs, outputs, rows, experts, sets;
    std::vector<unsigned> runs;
    std::size_t w_codes, w_scales;
    std::uint8_t *codes = nullptr, *scales = nullptr;
    std::uint16_t *pristine = nullptr, *input = nullptr;
    float* output = nullptr;
    view::TileRows* tiles = nullptr;  // sets x experts descriptors
    unsigned max_rows = 0;

    NarrowVisit(unsigned k, unsigned n, std::vector<unsigned> r, unsigned weight_sets, std::mt19937& rng)
        : inputs(k), outputs(n), rows(std::accumulate(r.begin(), r.end(), 0U)), experts(static_cast<unsigned>(r.size())),
          sets(weight_sets), runs(std::move(r)) {
        w_codes = std::size_t{outputs} * inputs / (Operand::kNvfp4 ? 2U : 1U);
        w_scales = std::size_t{outputs} * inputs / Operand::kBlockColumns;
        const std::size_t matrices = std::size_t{experts} * sets;
        std::vector<std::uint8_t> h_codes(w_codes * matrices), h_scales(w_scales * matrices);
        for (auto& code : h_codes) {
            const auto bits = static_cast<std::uint8_t>(rng() & 0xffU);
            code = !Operand::kNvfp4 && (bits & 0x7fU) == 0x7fU ? static_cast<std::uint8_t>(bits - 1U) : bits;
        }
        for (auto& scale : h_scales) {
            const auto v = rng() % 1000U;
            if constexpr (Operand::kNvfp4)
                scale = static_cast<std::uint8_t>(v < 3U ? 0x00U : v < 6U ? 0x7eU : v < 8U ? 0x7fU : 0x28U + rng() % 24U);
            else
                scale = static_cast<std::uint8_t>(v < 4U ? 0x7fU : 120U + rng() % 14U);
        }
        std::vector<std::uint16_t> h_input(std::size_t{rows} * inputs);
        for (auto& in : h_input) {
            const auto v = rng() % 4000U;
            float x = static_cast<float>(static_cast<int>(rng() % 4097U) - 2048) / 1024.0F;
            if (v == 0U) x = -0.0F;
            else if (v == 1U) x = 1.0e-39F;
            else if (v == 2U) x = std::numeric_limits<float>::quiet_NaN();
            in = bf16_bits(x);
        }
        codes = device_buffer<std::uint8_t>(h_codes.size());
        scales = device_buffer<std::uint8_t>(h_scales.size());
        pristine = device_buffer<std::uint16_t>(h_input.size());
        input = device_buffer<std::uint16_t>(h_input.size());
        output = device_buffer<float>(std::size_t{rows} * outputs);
        tiles = device_buffer<view::TileRows>(matrices);
        to_device(codes, h_codes);
        to_device(scales, h_scales);
        to_device(pristine, h_input);
        to_device(input, h_input);
        std::vector<view::TileRows> host;
        for (unsigned s = 0; s < sets; ++s) {
            unsigned first = 0;
            for (unsigned e = 0; e < experts; ++e) {
                const std::size_t m = std::size_t{s} * experts + e;
                const packed::PackedMatrix w{codes + w_codes * m, scales + w_scales * m, outputs, inputs, 0.375F,
                                             packed::RowOrder::contiguous};
                host.push_back({w, input + std::size_t{first} * inputs, output + std::size_t{first} * outputs, inputs,
                                outputs, runs[e]});
                max_rows = std::max(max_rows, runs[e]);
                first += runs[e];
            }
        }
        to_device(tiles, host);
    }
    ~NarrowVisit() {
        for (void* p : {static_cast<void*>(codes), static_cast<void*>(scales), static_cast<void*>(pristine),
                        static_cast<void*>(input), static_cast<void*>(output), static_cast<void*>(tiles)})
            CK(cudaFree(p));
    }
    view::Args args(unsigned set, view::Decode decode) const {
        view::Args a{tiles + std::size_t{set} * experts, experts, inputs, outputs, nullptr, nullptr, max_rows};
        a.decode = decode;
        return a;
    }
    std::size_t out_elems() const { return std::size_t{rows} * outputs; }
    std::size_t weight_bytes() const { return std::size_t{experts} * (w_codes + w_scales); }
};

template <Format F>
std::vector<float> narrow_run(NarrowVisit<F>& v, Arm arm, view::Decode decode, cudaStream_t stream) {
    poison_words<<<64, 256, 0, stream>>>(reinterpret_cast<std::uint32_t*>(v.output), v.out_elems());
    CK(cudaGetLastError());
    CK(run<F>(arm, v.args(0U, decode), stream));
    CK(cudaStreamSynchronize(stream));
    return to_host(v.output, v.out_elems());
}

bool narrow_same(const std::vector<float>& a, const std::vector<float>& b, const char* label) {
    if (a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0) return true;
    std::size_t i = 0;
    while (i < a.size() && std::memcmp(&a[i], &b[i], sizeof(float)) == 0) ++i;
    std::printf("FAIL %s: first difference at element %zu (%a vs %a)\n", label, i, static_cast<double>(a[i]),
                static_cast<double>(b[i]));
    return false;
}

// Bits of every narrow arm against the decode body, R1 / R2 / R8 / R16, Inkling gate-up and down shapes.
template <Format F>
void narrow_bits(std::mt19937& rng, cudaStream_t stream) {
    for (const unsigned r : {1U, 2U, 8U, 16U}) {
        for (const auto& [k, n] : {std::pair{2304U, 2304U}, std::pair{1152U, 2304U}}) {
            NarrowVisit<F> v(k, n, narrow_runs(r), 1U, rng);
            for (const auto decode : {view::Decode::reference, view::Decode::shift}) {
                if constexpr (F != Format::nvfp4)
                    if (decode == view::Decode::shift) continue;
                const auto ref = narrow_run(v, Arm::staged, decode, stream);
                for (const Arm arm : {Arm::r16, Arm::r16_pdl, Arm::tall, Arm::r64_pdl}) {
                    char label[160];
                    std::snprintf(label, sizeof label, "narrow %s R%u K=%u N=%u %s arm %s vs decode body",
                                  F == Format::nvfp4 ? "nvfp4" : "mxfp8", r, k, n,
                                  decode == view::Decode::shift ? "shift" : "reference", arm_name(arm));
                    if (!narrow_same(ref, narrow_run(v, arm, decode, stream), label)) ++failures;
                }
            }
        }
    }
}

// Narrow smoke (--narrow-smoke, ctest ...-narrow-smoke; engine default STRIX_MOE_CUDA_NARROW=1): the r16 form alone,
// ordered launches only (no graph, no PDL, no timing), R1 / R2 / R8 / R16 at the served Inkling gate-up shape (NVFP4
// K = N = 2304, R1 = 8 experts x 1 row), both decodes, bits against the decode body. Small enough for compute-sanitizer
// (memcheck / racecheck) in seconds; it is the first launch of every r16 instance the engine binds.
void narrow_smoke() {
    std::mt19937 rng(0x16a1U);
    cudaStream_t stream{};
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (const unsigned r : {1U, 2U, 8U, 16U}) {
        NarrowVisit<Format::nvfp4> v(2304U, 2304U, narrow_runs(r), 1U, rng);
        for (const auto decode : {view::Decode::shift, view::Decode::reference}) {
            const auto ref = narrow_run(v, Arm::staged, decode, stream);
            char label[128];
            std::snprintf(label, sizeof label, "narrow-smoke nvfp4 R%u K=2304 N=2304 %s r16 vs decode body", r,
                          decode == view::Decode::shift ? "shift" : "reference");
            const bool same = narrow_same(ref, narrow_run(v, Arm::r16, decode, stream), label);
            if (!same) ++failures;
            std::printf("%s %s\n", same ? "PASS" : "FAIL", label);
        }
    }
    CK(cudaStreamDestroy(stream));
}

// Ordered vs PDL in a captured graph with poisoned scratch: graph = poison(input rows, output) -> slow producer (copies the
// pristine rows into the input rows, triggering its dependents first) -> projection (PDL arm) ; replayed twice, each replay's
// output memcmp against the ordered stream run. R8 binds r16 (narrow), R64 (one expert, 64 rows) binds r64.
template <Format F>
void pdl_replay(std::mt19937& rng, cudaStream_t stream) {
    struct Shape { unsigned rows; std::vector<unsigned> runs; Arm ordered, pdl; };
    const Shape shapes[] = {{8U, narrow_runs(8U), Arm::r16, Arm::r16_pdl},
                            {64U, std::vector<unsigned>{64U, 33U, 17U, 9U, 1U}, Arm::r64, Arm::r64_pdl}};
    for (const auto& s : shapes) {
        NarrowVisit<F> v(2304U, 2304U, s.runs, 1U, rng);
        const auto ref = narrow_run(v, s.ordered, view::Decode::reference, stream);
        const std::size_t in_words = std::size_t{v.rows} * v.inputs / 2U;
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        poison_words<<<64, 256, 0, stream>>>(reinterpret_cast<std::uint32_t*>(v.input), in_words);
        poison_words<<<64, 256, 0, stream>>>(reinterpret_cast<std::uint32_t*>(v.output), v.out_elems());
        slow_copy<<<32, 256, 0, stream>>>(v.pristine, v.input, std::size_t{v.rows} * v.inputs, 2000000LL);
        CK(run<F>(s.pdl, v.args(0U, view::Decode::reference), stream));
        CK(cudaStreamEndCapture(stream, &graph));
        CK(cudaGraphInstantiate(&exec, graph, 0));
        for (unsigned replay = 0; replay < 2U; ++replay) {
            CK(cudaGraphLaunch(exec, stream));
            CK(cudaStreamSynchronize(stream));
            char label[160];
            std::snprintf(label, sizeof label, "pdl replay %s R%u arm %s replay %u vs ordered %s",
                          F == Format::nvfp4 ? "nvfp4" : "mxfp8", s.rows, arm_name(s.pdl), replay, arm_name(s.ordered));
            if (!narrow_same(ref, to_host(v.output, v.out_elems()), label)) ++failures;
        }
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));
        std::printf("pdl-replay %s R%u %s: %s\n", F == Format::nvfp4 ? "nvfp4" : "mxfp8", s.rows, arm_name(s.pdl),
                    failures == 0 ? "EQUAL" : "DIFFER");
    }
}

void narrow_fixture() {
    std::mt19937 rng(0x16a0U);
    cudaStream_t stream{};
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    narrow_bits<Format::nvfp4>(rng, stream);
    narrow_bits<Format::mxfp8>(rng, stream);
    pdl_replay<Format::nvfp4>(rng, stream);
    pdl_replay<Format::mxfp8>(rng, stream);
    CK(cudaStreamDestroy(stream));
}

// R8 visit timing (no model): gate-up 2304 -> 2304 then down 1152 -> 2304, 52 live experts; three weight sets rotate so
// each visit streams its weights from DRAM (3 x 233 MB > L2). Graph of `visits` visits per arm, replayed `reps` times;
// us per visit and weight GB/s. Arms alternate A B B A to cancel drift. Cases (narrow_bench): NVFP4 shift = the served
// decode (moe_cuda.hpp), NVFP4 reference, MXFP8 (r16 holds 52.7 KB shared: one CTA per SM).
template <Format F>
void narrow_bench_format(unsigned reps, view::Decode decode) {
    std::mt19937 rng(0x8b8U);
    cudaStream_t stream{};
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    constexpr unsigned kSets = 3U, kVisits = 24U;
    NarrowVisit<F> gate(2304U, 2304U, narrow_runs(8U), kSets, rng);
    NarrowVisit<F> down(1152U, 2304U, narrow_runs(8U), kSets, rng);
    const double bytes = static_cast<double>(gate.weight_bytes() + down.weight_bytes());
    const Arm arms[] = {Arm::staged, Arm::tall, Arm::r16, Arm::r16_pdl};
    cudaGraphExec_t execs[4]{};
    for (unsigned a = 0; a < 4U; ++a) {
        cudaGraph_t graph{};
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (unsigned i = 0; i < kVisits; ++i) {
            CK(run<F>(arms[a], gate.args(i % kSets, decode), stream));
            CK(run<F>(arms[a], down.args(i % kSets, decode), stream));
        }
        CK(cudaStreamEndCapture(stream, &graph));
        CK(cudaGraphInstantiate(&execs[a], graph, 0));
        CK(cudaGraphDestroy(graph));
        CK(cudaGraphLaunch(execs[a], stream));  // warm-up (smem ceilings, first-touch)
    }
    CK(cudaStreamSynchronize(stream));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    double total[4]{};
    for (unsigned rep = 0; rep < reps; ++rep) {
        for (const unsigned order : {0U, 1U}) {
            for (unsigned j = 0; j < 4U; ++j) {
                const unsigned a = order == 0U ? j : 3U - j;
                CK(cudaEventRecord(e0, stream));
                CK(cudaGraphLaunch(execs[a], stream));
                CK(cudaEventRecord(e1, stream));
                CK(cudaEventSynchronize(e1));
                float ms = 0.0F;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                total[a] += static_cast<double>(ms);
            }
        }
    }
    for (unsigned a = 0; a < 4U; ++a) {
        const double us = total[a] * 1000.0 / (2.0 * reps * kVisits);
        std::printf("narrow-bench R8 %s %s arm=%s us_per_visit=%.1f weight_GBps=%.0f (gate-up+down, 52 experts, %.1f MB)\n",
                    F == Format::nvfp4 ? "nvfp4" : "mxfp8", decode == view::Decode::shift ? "shift" : "reference",
                    arm_name(arms[a]), us, bytes / (us * 1.0e3), bytes / 1.0e6);
        CK(cudaGraphExecDestroy(execs[a]));
    }
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    CK(cudaStreamDestroy(stream));
}

void narrow_bench(unsigned reps) {
    narrow_bench_format<Format::nvfp4>(reps, view::Decode::shift);  // the served incumbent: the abort rule reads this case
    narrow_bench_format<Format::nvfp4>(reps, view::Decode::reference);
    narrow_bench_format<Format::mxfp8>(reps, view::Decode::reference);
}

void fixture() {
    std::mt19937 rng(0x7a11U);
    const Case cases[] = {{2304U, 2304U, packed::RowOrder::interleaved_halves},
                          {1152U, 2304U, packed::RowOrder::contiguous},
                          {96U, 256U, packed::RowOrder::interleaved_halves},
                          {32U, 128U, packed::RowOrder::contiguous},
                          // chunked scales: a partial last chunk (K = 192: 3 of 4 words; K = 320: second chunk 1 word) and a
                          // scale array off a 4-byte boundary (byte copies); K = 96 / 32 take the 128-row fallback
                          {192U, 256U, packed::RowOrder::contiguous},
                          {320U, 384U, packed::RowOrder::interleaved_halves},
                          {1152U, 256U, packed::RowOrder::contiguous, 2U}};
    for (const auto& c : cases) {
        fixture_case<Format::nvfp4>(c, view::Decode::reference, rng);
        fixture_case<Format::nvfp4>(c, view::Decode::shift, rng);
        fixture_case<Format::mxfp8>(c, view::Decode::reference, rng);
    }
    // Admission: explicit tall refuses a shape no form takes (outputs % 128 != 0), staged still runs it.
    view::TileRows dummy{};
    view::Args ragged{&dummy, 1U, 64U, 160U, nullptr, nullptr, 64U};
    ragged.schedule = view::Schedule::tall;
    if (tile::launch<Format::nvfp4>(ragged, nullptr) != cudaErrorInvalidValue) {
        std::printf("FAIL explicit tall accepted outputs %% 128 != 0\n");
        ++failures;
    }
    (void)cudaGetLastError();
}

// ---- bench ----
__global__ void fill_bytes(std::uint8_t* p, std::size_t n, std::uint32_t seed, unsigned base, unsigned span) {
    for (std::size_t i = blockIdx.x * std::size_t{blockDim.x} + threadIdx.x; i < n; i += std::size_t{gridDim.x} * blockDim.x) {
        std::uint32_t h = static_cast<std::uint32_t>(i) * 2654435761U ^ seed;
        h ^= h >> 15;
        h *= 2246822519U;
        h ^= h >> 13;
        const unsigned v = span ? base + h % span : h & 0xffU;
        p[i] = static_cast<std::uint8_t>(span == 0U && (v & 0x7fU) == 0x7fU ? v - 1U : v);
    }
}
__global__ void fill_bf16(std::uint16_t* p, std::size_t n, std::uint32_t seed) {
    for (std::size_t i = blockIdx.x * std::size_t{blockDim.x} + threadIdx.x; i < n; i += std::size_t{gridDim.x} * blockDim.x) {
        std::uint32_t h = static_cast<std::uint32_t>(i) * 2246822519U ^ seed;
        h ^= h >> 16;
        h *= 2654435761U;
        const float v = (static_cast<float>(h & 0xffffU) - 32768.F) / 16384.F;
        p[i] = static_cast<std::uint16_t>(__float_as_uint(v) >> 16);
    }
}
__global__ void count_diff(const float* a, const float* b, std::size_t n, unsigned long long* diff) {
    unsigned long long local = 0;
    for (std::size_t i = blockIdx.x * std::size_t{blockDim.x} + threadIdx.x; i < n; i += std::size_t{gridDim.x} * blockDim.x)
        local += __float_as_uint(a[i]) != __float_as_uint(b[i]);
    if (local) atomicAdd(diff, local);
}

template <Format F>
void bench_format(unsigned tokens, view::Decode decode, const std::vector<unsigned>& counts) {
    using Operand = packed::PackedOperand<F>;
    constexpr unsigned kExperts = 128U, kHidden = 2304U, kInter = 1152U;
    const unsigned assignments = std::accumulate(counts.begin(), counts.end(), 0U);
    const struct {
        const char* name;
        unsigned inputs, outputs;
        packed::RowOrder order;
    } projections[] = {{"gate_up", kHidden, 2U * kInter, packed::RowOrder::interleaved_halves},
                       {"down", kInter, kHidden, packed::RowOrder::contiguous}};
    for (const auto& p : projections) {
        const std::size_t w_codes = std::size_t{p.outputs} * p.inputs / (Operand::kNvfp4 ? 2U : 1U);
        const std::size_t w_scales = std::size_t{p.outputs} * p.inputs / Operand::kBlockColumns;
        std::uint8_t *codes = nullptr, *scales = nullptr;
        std::uint16_t* input = nullptr;
        float *out_ref = nullptr, *out = nullptr;
        unsigned long long* diff = nullptr;
        CK(cudaMalloc(&codes, w_codes * kExperts));
        CK(cudaMalloc(&scales, w_scales * kExperts));
        CK(cudaMalloc(&input, std::size_t{assignments} * p.inputs * 2U));
        CK(cudaMalloc(&out_ref, std::size_t{assignments} * p.outputs * 4U));
        CK(cudaMalloc(&out, std::size_t{assignments} * p.outputs * 4U));
        CK(cudaMalloc(&diff, sizeof(unsigned long long)));
        fill_bytes<<<1024, 256>>>(codes, w_codes * kExperts, 7U, 0U, 0U);
        if constexpr (Operand::kNvfp4) fill_bytes<<<1024, 256>>>(scales, w_scales * kExperts, 9U, 0x28U, 0x18U);
        else fill_bytes<<<1024, 256>>>(scales, w_scales * kExperts, 9U, 120U, 14U);
        fill_bf16<<<1024, 256>>>(input, std::size_t{assignments} * p.inputs, 3U);
        // Two descriptor sets over the same rows (one per output buffer), expert-major, cut at 128 rows.
        std::vector<view::TileRows> ref_tiles, arm_tiles, tiles256_h, tiles64_h;
        unsigned first = 0;
        for (unsigned e = 0; e < kExperts; ++e) {
            const packed::PackedMatrix w{codes + w_codes * e, scales + w_scales * e, p.outputs, p.inputs, 0.01F, p.order};
            for (unsigned r = 0; r < counts[e]; r += tile::kRowsPerTile) {
                const unsigned live = std::min(tile::kRowsPerTile, counts[e] - r);
                const std::size_t row = first + r;
                ref_tiles.push_back({w, input + row * p.inputs, out_ref + row * p.outputs, p.inputs, p.outputs, live});
                arm_tiles.push_back({w, input + row * p.inputs, out + row * p.outputs, p.inputs, p.outputs, live});
            }
            for (unsigned r = 0; r < counts[e]; r += tall::kWideRows) {  // the same runs cut at 256 rows (the wide cut)
                const unsigned live = std::min(tall::kWideRows, counts[e] - r);
                const std::size_t row = first + r;
                tiles256_h.push_back({w, input + row * p.inputs, out + row * p.outputs, p.inputs, p.outputs, live});
            }
            for (unsigned r = 0; r < counts[e]; r += 64U) {  // the same runs cut at 64 rows (the plan tile)
                const unsigned live = std::min(64U, counts[e] - r);
                const std::size_t row = first + r;
                tiles64_h.push_back({w, input + row * p.inputs, out + row * p.outputs, p.inputs, p.outputs, live});
            }
            first += counts[e];
        }
        const auto count = static_cast<unsigned>(ref_tiles.size());
        const auto count64 = static_cast<unsigned>(tiles64_h.size());
        view::TileRows* d_plan = nullptr;
        CK(cudaMalloc(&d_plan, count64 * sizeof(view::TileRows)));
        CK(cudaMemcpy(d_plan, tiles64_h.data(), count64 * sizeof(view::TileRows), cudaMemcpyHostToDevice));
        view::Args plan_args{d_plan, count64, p.inputs, p.outputs, nullptr, nullptr, 64U};
        plan_args.decode = decode;
        const auto count256 = static_cast<unsigned>(tiles256_h.size());
        view::TileRows *d_ref = nullptr, *d_arm = nullptr, *d_wide = nullptr;
        CK(cudaMalloc(&d_wide, count256 * sizeof(view::TileRows)));
        CK(cudaMemcpy(d_wide, tiles256_h.data(), count256 * sizeof(view::TileRows), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_ref, count * sizeof(view::TileRows)));
        CK(cudaMalloc(&d_arm, count * sizeof(view::TileRows)));
        CK(cudaMemcpy(d_ref, ref_tiles.data(), count * sizeof(view::TileRows), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_arm, arm_tiles.data(), count * sizeof(view::TileRows), cudaMemcpyHostToDevice));
        view::Args ref_args{d_ref, count, p.inputs, p.outputs, nullptr, nullptr, tile::kRowsPerTile};
        view::Args arm_args{d_arm, count, p.inputs, p.outputs, nullptr, nullptr, tile::kRowsPerTile};
        ref_args.decode = arm_args.decode = decode;
        // The shipped selection: the tile cut follows the mean rows per expert (tall::tile_cut), the launch then resolves the
        // form from the cut (r256 for the wide cut, else r128). Arm "automatic" runs it; r256 always runs the wide plan.
        const unsigned mean_rows = (assignments + kExperts - 1U) / kExperts;
        const bool wide_cut = tall::tile_cut(mean_rows) == tall::kWideRows;
        view::Args wide_args{d_wide, count256, p.inputs, p.outputs, nullptr, nullptr, tall::kWideRows};
        wide_args.decode = decode;
        const auto args_of = [&](Arm a) {
            if (a == Arm::plan || a == Arm::plan_pdl || a == Arm::r64_k64) return plan_args;
            return a == Arm::r256 || (a == Arm::automatic && wide_cut) ? wide_args : arm_args;
        };
        CK(run<F>(Arm::staged, ref_args, nullptr));
        CK(cudaDeviceSynchronize());

        std::vector<Arm> timed = {Arm::staged, Arm::r128_s4, Arm::r128_s3, Arm::r128_w16, Arm::r64, Arm::r128_n4};
        if (tall::fits_shape(tall::form(tall::FormId::r256_k32_s3), p.inputs, p.outputs, Operand::kNvfp4))
            timed.push_back(Arm::r256);
        timed.push_back(Arm::automatic);
        timed.push_back(Arm::plan);
        timed.push_back(Arm::plan_pdl);
        timed.push_back(Arm::r16);
        for (const Arm deep : {Arm::r64_k64, Arm::r16_k64})
            if (arm_admits<F>(deep, deep == Arm::r64_k64 ? plan_args : arm_args)) timed.push_back(deep);
        const auto kArmsTimed = static_cast<unsigned>(timed.size());
        std::vector<std::vector<float>> ms(kArmsTimed);
        std::vector<unsigned long long> mismatch(kArmsTimed, 0ULL);
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
        // A created (blocking) stream: the PDL arms run on created streams only; it still orders with the memsets.
        cudaStream_t timed_stream = nullptr;
        CK(cudaStreamCreate(&timed_stream));
        for (unsigned i = 0; i < kArmsTimed; ++i) CK(run<F>(timed[i], args_of(timed[i]), timed_stream));  // warm-up
        CK(cudaDeviceSynchronize());
        for (unsigned rep = 0; rep < 15U; ++rep) {
            for (unsigned i = 0; i < kArmsTimed; ++i) {
                const unsigned arm = (i + rep) % kArmsTimed;  // rotate the order between repetitions
                CK(cudaEventRecord(a, timed_stream));
                CK(run<F>(timed[arm], args_of(timed[arm]), timed_stream));
                CK(cudaEventRecord(b, timed_stream));
                CK(cudaEventSynchronize(b));
                float t = 0.F;
                CK(cudaEventElapsedTime(&t, a, b));
                ms[arm].push_back(t);
            }
        }
        for (unsigned i = 0; i < kArmsTimed; ++i) {
            CK(cudaMemset(out, 0xff, std::size_t{assignments} * p.outputs * 4U));
            CK(run<F>(timed[i], args_of(timed[i]), timed_stream));
            CK(cudaMemset(diff, 0, sizeof(unsigned long long)));
            count_diff<<<1024, 256>>>(out_ref, out, std::size_t{assignments} * p.outputs, diff);
            CK(cudaMemcpy(&mismatch[i], diff, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        }
        const double flops = 2.0 * assignments * p.outputs * p.inputs;
        float base = 0.F;
        for (unsigned i = 0; i < kArmsTimed; ++i) {
            std::sort(ms[i].begin(), ms[i].end());
            const float med = ms[i][ms[i].size() / 2U];
            if (i == 0) base = med;
            char name[32];
            if (timed[i] == Arm::automatic)
                std::snprintf(name, sizeof name, "auto.%s", wide_cut ? "r256" : "r128");
            else
                std::snprintf(name, sizeof name, "%s", arm_name(timed[i]));
            std::printf("BENCH T=%u %s %s.%s rows %u mean %u tiles %u %-16s %.3f ms %6.1f TFLOPS x%.2f %s\n", tokens, p.name,
                        Operand::kNvfp4 ? "nvfp4" : "mxfp8", decode == view::Decode::shift ? "shift" : "ref", assignments,
                        mean_rows,
                        timed[i] == Arm::plan || timed[i] == Arm::plan_pdl || timed[i] == Arm::r64_k64 ? count64
                        : timed[i] == Arm::r256 || (timed[i] == Arm::automatic && wide_cut) ? count256 : count, name,
                        med, flops / med / 1e9, base / med,
                        mismatch[i] == 0 ? "bitwise EQUAL" : "BITS DIFFER");
            if (mismatch[i] != 0) ++failures;
        }
        CK(cudaEventDestroy(a));
        CK(cudaEventDestroy(b));
        CK(cudaStreamDestroy(timed_stream));
        CK(cudaFree(codes));
        CK(cudaFree(scales));
        CK(cudaFree(input));
        CK(cudaFree(out_ref));
        CK(cudaFree(out));
        CK(cudaFree(diff));
        CK(cudaFree(d_ref));
        CK(cudaFree(d_arm));
        CK(cudaFree(d_wide));
        CK(cudaFree(d_plan));
    }
}

void bench(unsigned tokens) {
    // Random routes: each token picks 8 distinct experts of 128.
    std::mt19937 rng(0x8b0aU + tokens);
    std::vector<unsigned> counts(128U, 0U), pool(128U);
    std::iota(pool.begin(), pool.end(), 0U);
    for (unsigned t = 0; t < tokens; ++t) {
        for (unsigned k = 0; k < 8U; ++k) std::swap(pool[k], pool[k + rng() % (128U - k)]);
        for (unsigned k = 0; k < 8U; ++k) ++counts[pool[k]];
    }
    bench_format<Format::nvfp4>(tokens, view::Decode::shift, counts);
    bench_format<Format::nvfp4>(tokens, view::Decode::reference, counts);
    bench_format<Format::mxfp8>(tokens, view::Decode::reference, counts);
}

void csr_case(unsigned rows, bool skew, bool timing) {
    namespace csr = strix::moe_core::device_grouped;
    constexpr unsigned experts = 128U, top_k = 8U, panel = 128U;
    constexpr unsigned hidden = 32U, intermediate = 32U;
    const unsigned assignments = rows * top_k;
    const unsigned capacity = csr::tile_bound(rows, top_k, experts, panel);
    std::vector<unsigned> ids(assignments), status(rows);
    std::vector<float> weights(assignments);
    std::vector<csr::ExpertWeights> matrices(experts);
    for (unsigned expert = 0; expert < experts; ++expert) {
        matrices[expert].gate_up.outer_scale = float(expert + 1U);
        matrices[expert].down.outer_scale = float(expert + 1U) * 0.125F;
    }
    for (unsigned row = 0; row < rows; ++row)
        for (unsigned slot = 0; slot < top_k; ++slot) {
            const auto at = row * top_k + slot;
            ids[at] = skew ? (row + slot * 3U) % 8U : (row * 37U + slot * 11U) % experts;
            weights[at] = float(at) * 0.03125F;
        }
    auto* const route_ids = device_buffer<unsigned>(assignments);
    auto* const route_weights = device_buffer<float>(assignments);
    auto* const route_status = device_buffer<unsigned>(rows);
    auto* const banks = device_buffer<csr::ExpertWeights>(experts);
    const auto words = 2U * experts + 2U * capacity + 3U * assignments + 4U;
    auto* const tables = device_buffer<unsigned>(words);
    auto* const output_weights = device_buffer<float>(assignments);
    auto* const descriptors = device_buffer<view::TileRows>(2U * capacity);
    auto* const bf16 = device_buffer<std::uint16_t>(assignments * hidden);
    auto* const fp32 = device_buffer<float>(assignments * (2U * intermediate));
    const auto scratch_words = csr::Planner<experts, top_k>::scratch_bytes(rows) / sizeof(unsigned);
    auto* const scratch = device_buffer<unsigned>(scratch_words);
    auto* next = tables;
    const auto take = [&](unsigned count) {
        auto* const result = next;
        next += count;
        return result;
    };
    csr::Args args{route_ids, route_weights, route_status, rows, top_k, experts, panel, banks,
        {take(experts + 1U), take(experts), take(capacity), take(capacity + 1U), take(assignments), take(assignments)},
        {output_weights, take(assignments), descriptors, descriptors + capacity, take(1U), take(1U), capacity},
        {bf16, fp32, hidden, intermediate}};
    to_device(banks, matrices);
    const auto enqueue = [&](csr::Publication publication) {
        args.out.publication = publication;
        CK((csr::enqueue<experts, top_k>(args, {scratch, scratch_words}, nullptr)));
    };
    const auto snapshot = [&](csr::Publication publication) {
        CK(cudaMemset(tables, 0xff, words * sizeof(unsigned)));
        CK(cudaMemset(output_weights, 0xff, assignments * sizeof(float)));
        CK(cudaMemset(descriptors, 0, 2U * capacity * sizeof(view::TileRows)));
        enqueue(publication);
        auto image = to_host(tables, words);
        for (const float value : to_host(output_weights, assignments)) image.push_back(std::bit_cast<unsigned>(value));
        return std::pair{std::move(image), to_host(descriptors, 2U * capacity)};
    };
    const auto same_tile = [](const view::TileRows& a, const view::TileRows& b) {
        return a.rows == b.rows && a.input == b.input && a.output == b.output && a.input_row == b.input_row &&
               a.output_row == b.output_row && a.weights.outer_scale == b.weights.outer_scale;
    };
    const auto verify = [&](const char* name, bool valid) {
        to_device(route_ids, ids);
        to_device(route_weights, weights);
        to_device(route_status, status);
        const auto [legacy, legacy_tiles] = snapshot(csr::Publication::separate);
        const auto [fused, fused_tiles] = snapshot(csr::Publication::scatter);
        const auto live = legacy[words - 2U], error = legacy[words - 1U];
        bool ok = legacy == fused && std::equal(legacy_tiles.begin(), legacy_tiles.end(), fused_tiles.begin(), same_tile) &&
                  (valid ? live != 0U && error == 0U : live == 0U && error != 0U);
        if (!valid)
            ok = ok && std::all_of(legacy_tiles.begin(), legacy_tiles.end(), [](const auto& descriptor) {
                return descriptor.rows == 0U && descriptor.input == nullptr && descriptor.output == nullptr;
            }) && std::all_of(legacy.begin() + words, legacy.end(), [](unsigned value) { return value == ~0U; });
        std::printf("CSR %u rows %s %s %s tiles %u flags %u\n", rows, skew ? "skew" : "uniform", name,
                    ok ? "PASS" : "FAIL", live, error);
        if (!ok) ++failures;
    };
    verify("valid", true);
    if (timing) {
        const std::array arms{csr::Publication::separate, csr::Publication::scatter};
        std::array<std::array<float, 10>, arms.size()> ms{};
        cudaEvent_t begin{}, end{};
        CK(cudaEventCreate(&begin));
        CK(cudaEventCreate(&end));
        constexpr unsigned iterations = 48U;
        for (unsigned rep = 0; rep < ms.front().size(); ++rep)
            for (unsigned i = 0; i < arms.size(); ++i) {
                const unsigned arm = (i + rep) % arms.size();
                CK(cudaEventRecord(begin));
                for (unsigned n = 0; n < iterations; ++n) enqueue(arms[arm]);
                CK(cudaEventRecord(end));
                CK(cudaEventSynchronize(end));
                CK(cudaEventElapsedTime(&ms[arm][rep], begin, end));
            }
        for (auto& arm : ms) std::sort(arm.begin(), arm.end());
        std::printf("CSR %u rows %s separate %.3f us scatter %.3f us per visit\n", rows, skew ? "skew" : "uniform",
                    double(ms[0][5]) * 1000.0 / iterations, double(ms[1][5]) * 1000.0 / iterations);
        CK(cudaEventDestroy(begin));
        CK(cudaEventDestroy(end));
    }
    const auto last_id = ids.back();
    ids.back() = ids[assignments - 2U];
    verify("duplicate", false);
    ids.back() = experts;
    verify("invalid-id", false);
    ids.back() = last_id;
    status.back() = 0x10U;
    verify("router-status", false);
    status.back() = 0U;
    weights.back() = std::numeric_limits<float>::infinity();
    verify("invalid-weight", false);
    CK(cudaFree(scratch));
    CK(cudaFree(fp32));
    CK(cudaFree(bf16));
    CK(cudaFree(descriptors));
    CK(cudaFree(output_weights));
    CK(cudaFree(tables));
    CK(cudaFree(banks));
    CK(cudaFree(route_status));
    CK(cudaFree(route_weights));
    CK(cudaFree(route_ids));
}

void shared_memory_cache() {
    namespace smem = strix::cuda_core::launch_smem;
    const unsigned symbol = 0U;
    auto calls = 0U;
    const auto setup = [&](int& size) {
        ++calls;
        size = 80000;
        return calls == 1U ? cudaErrorInvalidValue : cudaSuccess;
    };
    int bytes = 0;
    bool ok = smem::context_value(1U, &symbol, setup, bytes) == cudaErrorInvalidValue &&
              smem::context_value(1U, &symbol, setup, bytes) == cudaSuccess &&
              smem::context_value(1U, &symbol, setup, bytes) == cudaSuccess && calls == 2U && bytes == 80000 &&
              smem::context_value(2U, &symbol, setup, bytes) == cudaSuccess && calls == 3U &&
              smem::context_value(1U, nullptr, setup, bytes) == cudaSuccess && calls == 4U &&
              smem::context_value({}, &symbol, setup, bytes) == cudaSuccess && calls == 5U;
    unsigned configurations = 0U;
    std::atomic<unsigned> hits{0U};
    const auto reserve = [&] {
        int limit = 0;
        const auto status = smem::context_value(3U, &symbol, [&](int& size) {
            ++configurations;
            size = 90000;
            return cudaSuccess;
        }, limit);
        if (status == cudaSuccess && limit == 90000) ++hits;
    };
    std::thread a(reserve), b(reserve);
    a.join();
    b.join();
    ok = ok && hits == 2U && configurations == 1U;
    view::Args args{};
    args.count = 135U;
    args.inputs = args.outputs = 2304U;
    args.max_tile_rows = 128U;
    constexpr int optin = 99 * 1024;
    const auto limits = tile::detail::SharedBudget{1U, optin};
    const auto choice = tile::detail::resolve_projection(args, true, limits);
    args.count = 184U;  // same CTA form, next prompt's descriptor bound
    const auto replay = tile::detail::resolve_projection(args, true, limits);
    const auto reference = tile::choose_projection(args, true, [] { return std::size_t{optin}; });
    ok = ok && choice.kind == tile::ProjectionKind::tall && replay.kind == reference.kind &&
         replay.tall_id == reference.tall_id && replay.geometry == reference.geometry;
    const auto lower = tile::detail::resolve_projection(args, true, {2U, 48 * 1024});
    ok = ok && lower.kind == tile::ProjectionKind::tile;
    args.max_tile_rows = 64U;
    const auto narrow = tile::detail::resolve_projection(args, false, limits);
    ok = ok && narrow.kind == tile::ProjectionKind::tall && narrow.tall_id == tall::FormId::r64_k32_s4;
    std::printf("SMEM context and symbol cache %s\n", ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
}

struct PostConvolutionShape {
    static constexpr unsigned kHiddenWidth = 2304U, kConvTaps = 4U, kMaxContext = 4096U;
    static constexpr float kLocalConvDivisor = 2.2360679774997898F;
};

void post_convolution_case(unsigned rows, bool convolution_first, bool round_sum, bool inplace) {
    using Shape = PostConvolutionShape;
    namespace conv = strix::core::causal_conv;
    namespace gqa = strix::attn_core;
    namespace residual = strix::core::residual_mix;
    constexpr auto plan = gqa::prepared_gqa_post_convolution_plan<Shape>();
    constexpr auto channels = Shape::kHiddenWidth;
    const auto elements = std::size_t{rows} * channels;
    constexpr auto history_elements = std::size_t{Shape::kConvTaps - 1U} * channels;
    const auto sequence = [](std::size_t count, unsigned step) {
        std::vector<float> values(count);
        for (std::size_t index = 0; index < count; ++index)
            values[index] = float(static_cast<int>((index * step) % 625U) - 312) / 128.F;
        values[0] = -0.F;
        values[1] = std::numeric_limits<float>::infinity();
        values[2] = std::bit_cast<float>(std::uint32_t{0x7f801234U + step});
        values[3] = std::numeric_limits<float>::denorm_min();
        return values;
    };
    const auto input_rows = sequence(elements, 19U), carry_rows = sequence(elements, 23U);
    const auto taps = sequence(Shape::kConvTaps * channels, 13U), history = sequence(history_elements, 7U);
    auto* const input = device_buffer<float>(elements);
    auto* const carry = device_buffer<float>(elements);
    auto* const output = device_buffer<float>(elements);
    auto* const lag = device_buffer<float>(taps.size());
    auto* const prior = device_buffer<float>(history_elements);
    auto* const reference = device_buffer<float>(elements);
    to_device(input, input_rows);
    to_device(lag, taps);
    to_device(prior, history);
    to_device(carry, carry_rows);
    CK((conv::launch_with_store<gqa::kPreparedGqaPostConvolutionRound, false, conv::OrderedOps>(
        plan, {rows, input, lag, nullptr, prior, reference}, nullptr)));
    CK(residual::launch_add(residual::ordered_add(reference, carry, reference, elements, convolution_first, round_sum),
                            nullptr));
    const auto expected = to_host(reference, elements);
    const auto expected_history = to_host(prior, history_elements);
    to_device(prior, history);
    auto* const sum = inplace ? carry : output;
    const auto status = gqa::try_prepared_gqa_prefill_post_residual<Shape>(true, lag, {input, elements},
        {prior, history_elements}, {carry, elements}, {sum, elements}, convolution_first, round_sum, nullptr);
    if (status) CK(*status);
    const auto actual = to_host(sum, elements);
    const auto actual_history = to_host(prior, history_elements);
    const bool ok = status && std::memcmp(expected.data(), actual.data(), elements * sizeof(float)) == 0 &&
                    std::memcmp(expected_history.data(), actual_history.data(), history_elements * sizeof(float)) == 0;
    std::printf("POST CONV %u rows order=%s round=%u inplace=%u %s\n", rows, convolution_first ? "conv" : "carry",
                static_cast<unsigned>(round_sum), static_cast<unsigned>(inplace), ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
    CK(cudaFree(reference));
    CK(cudaFree(prior));
    CK(cudaFree(lag));
    CK(cudaFree(output));
    CK(cudaFree(carry));
    CK(cudaFree(input));
}

}  // namespace

// Early-release PDL case (--pdl-release): the gather (grouped_rows::gather) and the expert activation
// (expert_activation::launch) with release_dependents, each followed by a PDL reader that stamps its entry, waits
// (griddepcontrol.wait), stamps again and copies the producer's BF16 rows. The producer output is poisoned before every
// repetition. Every arm (release off/on x attribute off/on x stream/graph) must equal the serial arm bit for bit; with
// release on and the attribute on (graph form) the reader must be seen resident before the producer finished (entry stamp
// more than 1 us before the wait returns) in at least one repetition, else the release is not proven to act.
__global__ void release_reader(const std::uint16_t* src, std::uint16_t* dst, std::size_t n, unsigned long long* ts) {
    if (blockIdx.x == 0 && threadIdx.x == 0) ts[0] = pdlh::now();
    pdlh::wait();
    if (blockIdx.x == 0 && threadIdx.x == 0) ts[1] = pdlh::now();
    for (std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x; i < n; i += std::size_t{gridDim.x} * blockDim.x)
        dst[i] = src[i];
}

void pdl_release_case(bool activation) {
    namespace gr = strix::moe_core::grouped_rows;
    namespace ea = strix::moe_core::expert_activation;
    constexpr unsigned kTokens = 512U, kRows = 4096U, kWidth = 2048U;
    constexpr int kReps = 8;
    std::mt19937 rng(activation ? 77U : 76U);
    std::uniform_real_distribution<float> ud(-4.F, 4.F);
    const std::size_t in_n = activation ? std::size_t{kRows} * 2U * kWidth : std::size_t{kTokens} * kWidth;
    const std::size_t out_n = std::size_t{kRows} * kWidth;
    std::vector<float> h_in(in_n);
    for (auto& v : h_in) v = ud(rng);
    std::vector<std::uint32_t> h_rows(kRows);
    for (auto& r : h_rows) r = rng() % kTokens;
    float* d_in = device_buffer<float>(in_n);
    std::uint32_t* d_rows = device_buffer<std::uint32_t>(kRows);
    std::uint16_t* d_mid = device_buffer<std::uint16_t>(out_n);
    std::uint16_t* d_out = device_buffer<std::uint16_t>(out_n);
    unsigned long long* d_ts = device_buffer<unsigned long long>(2);
    CK(cudaMemcpy(d_in, h_in.data(), in_n * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rows, h_rows.data(), kRows * sizeof(std::uint32_t), cudaMemcpyHostToDevice));
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    const auto enqueue = [&](bool release, bool pdl) {
        CK(cudaMemsetAsync(d_mid, 0xFF, out_n * sizeof(std::uint16_t), s));
        CK(cudaMemsetAsync(d_out, 0xFF, out_n * sizeof(std::uint16_t), s));
        CK(cudaMemsetAsync(d_ts, 0, 2 * sizeof(unsigned long long), s));
        if (activation) {
            ea::Args a{d_in, d_mid, kRows, kWidth, 2U * kWidth, kWidth, nullptr, ea::Form::softcapped_swiglu, release};
            CK(ea::launch(a, 30.F, 30.F, s));
        } else {
            gr::GatherArgs g{d_in, kWidth, d_rows, kRows, kWidth, d_mid, kWidth, nullptr, release};
            CK(gr::gather(g, s));
        }
        CK(pdlh::launch(pdl, dim3(1), dim3(256), s, release_reader, static_cast<const std::uint16_t*>(d_mid), d_out, out_n,
                        d_ts));
    };
    std::vector<std::uint16_t> ref(out_n), got(out_n);
    enqueue(false, false);
    CK(cudaStreamSynchronize(s));
    CK(cudaMemcpy(ref.data(), d_out, out_n * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
    const char* name = activation ? "activate" : "gather";
    for (const bool graph : {false, true})
        for (const bool release : {false, true})
            for (const bool pdl : {false, true}) {
                cudaGraphExec_t ge = nullptr;
                if (graph) {
                    cudaGraph_t g;
                    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                    enqueue(release, pdl);
                    CK(cudaStreamEndCapture(s, &g));
                    CK(cudaGraphInstantiate(&ge, g, 0));
                    CK(cudaGraphDestroy(g));
                }
                int same = 0, early = 0;
                for (int r = 0; r < kReps; ++r) {
                    if (graph) CK(cudaGraphLaunch(ge, s));
                    else enqueue(release, pdl);
                    CK(cudaStreamSynchronize(s));
                    unsigned long long ts[2];
                    CK(cudaMemcpy(ts, d_ts, sizeof(ts), cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(got.data(), d_out, out_n * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
                    same += std::memcmp(got.data(), ref.data(), out_n * sizeof(std::uint16_t)) == 0 ? 1 : 0;
                    early += ts[1] > ts[0] + 1000ULL ? 1 : 0;
                }
                if (ge) CK(cudaGraphExecDestroy(ge));
                const bool want_early = release && pdl && graph;
                const bool ok = same == kReps && (!want_early || early > 0);
                if (!ok) ++failures;
                std::printf("pdl-release %-8s %-6s release=%d attr=%d bits=%d/%d reader-early=%d/%d %s\n", name,
                            graph ? "graph" : "stream", release, pdl, same, kReps, early, kReps, ok ? "PASS" : "FAIL");
            }
    CK(cudaStreamDestroy(s));
    CK(cudaFree(d_in));
    CK(cudaFree(d_rows));
    CK(cudaFree(d_mid));
    CK(cudaFree(d_out));
    CK(cudaFree(d_ts));
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);  // a crash keeps every line already printed
    if (argc > 1 && std::strcmp(argv[1], "--host-cache") == 0) {
        shared_memory_cache();
        return failures != 0 ? 1 : 0;
    }
    int device = 0, optin = 0;
    CK(cudaGetDevice(&device));
    CK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    if (argc > 1 && std::strcmp(argv[1], "--pdl-release") == 0) {
        pdl_release_case(false);
        pdl_release_case(true);
        std::printf("grouped_tall_cuda --pdl-release: %s (%d)\n", failures == 0 ? "PASS" : "FAIL", failures);
        return failures != 0 ? 1 : 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "--prefill-csr") == 0) {
        for (const unsigned rows : {127U, 128U, 129U, 400U, 900U, 2048U, 4096U})
            for (const bool skew : {false, true}) csr_case(rows, skew, argc > 2 && std::strcmp(argv[2], "--bench") == 0);
        return failures != 0 ? 1 : 0;
    }
    // Narrow policy: bits (R1/R2/R8/R16 vs the decode body), ordered-vs-PDL poisoned graph replay (R8 r16, R64 r64), and the
    // R8 visit timing (--narrow-bench [reps], default 20).
    if (argc > 1 && std::strcmp(argv[1], "--narrow") == 0) {
        narrow_fixture();
        std::printf("grouped_tall_cuda --narrow: %s (%d)\n", failures == 0 ? "PASS" : "FAIL", failures);
        return failures != 0 ? 1 : 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "--narrow-smoke") == 0) {
        narrow_smoke();
        std::printf("grouped_tall_cuda --narrow-smoke: %s (%d)\n", failures == 0 ? "PASS" : "FAIL", failures);
        return failures != 0 ? 1 : 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "--narrow-bench") == 0) {
        narrow_bench(argc > 2 ? static_cast<unsigned>(std::strtoul(argv[2], nullptr, 10)) : 20U);
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "--prefill-conv") == 0) {
        for (const unsigned rows : {2U, 128U, 400U, 4096U}) {
            post_convolution_case(rows, true, false, false);
            post_convolution_case(rows, false, true, true);
        }
        return failures != 0 ? 1 : 0;
    }
    const bool bench_only = argc > 1 && std::strcmp(argv[1], "--bench-only") == 0;
    if (bench_only) argv[1] = const_cast<char*>("--bench");  // the bench alone (no model, no fixture)
    if (!bench_only) fixture();
    if (failures != 0) {
        std::printf("grouped_tall_cuda: FAIL (%d)\n", failures);
        return 1;
    }
    std::printf("grouped_tall_cuda: PASS (8 tall forms + automatic, 128-row and wide cut = staged bitwise; nvfp4 ref/shift, "
                "mxfp8; K 32..2304; runs 1..300; tile count, failure word; opt-in shared %d B)\n", optin);
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        std::vector<unsigned> tokens;
        for (int i = 2; i < argc; ++i) tokens.push_back(static_cast<unsigned>(std::strtoul(argv[i], nullptr, 10)));
        if (tokens.empty()) tokens = {2048U, 4096U, 6144U, 8192U, 12288U};  // mean rows per expert 128 .. 768
        for (const unsigned t : tokens) bench(t);
        if (failures != 0) {
            std::printf("grouped_tall_cuda: BENCH BITS DIFFER (%d)\n", failures);
            return 1;
        }
    }
    return 0;
}
