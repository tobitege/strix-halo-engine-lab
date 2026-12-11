#include "cuda/core/lowprec/row_weight.cuh"

#include "../lowprec_tensor_projection_device.hpp"
#include "attn_core/prepared_gqa.hpp"
#include "strix/model_data/inkling2_mini.hpp"
#include "strix/serve/resident_head_policy.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace lp = strix::lowprec;
namespace gpu = strix::cuda::core::lowprec;
namespace scalar = strix::weight::scalar_float;
namespace half = strix::weight::ieee_half;

void require(bool pass, const char* text) {
    if (!pass) throw std::runtime_error(text);
}

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <class T>
class Device {
public:
    explicit Device(std::size_t count) { check(cudaMalloc(&data, count * sizeof(T))); }
    ~Device() { (void)cudaFree(data); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    // A pageable H2D cudaMemcpy may return before its DMA lands, and the test streams are non-blocking (no implicit
    // order with the legacy stream): wait for the copy so the next launch reads the new bytes.
    void put(std::span<const T> values) const {
        check(cudaMemcpy(data, values.data(), values.size_bytes(), cudaMemcpyHostToDevice));
        check(cudaDeviceSynchronize());
    }
    void get(std::span<T> values) const {
        check(cudaMemcpy(values.data(), data, values.size_bytes(), cudaMemcpyDeviceToHost));
    }
    T* data{};
};

struct Graph {
    cudaStream_t stream{};
    cudaGraph_t capture{};
    cudaGraphExec_t execution{};
    Graph() { check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
    ~Graph() {
        if (execution) (void)cudaGraphExecDestroy(execution);
        if (capture) (void)cudaGraphDestroy(capture);
        (void)cudaStreamDestroy(stream);
    }
};

template <std::size_t m = 3U>
void exercise(lp::Format a_format, lp::Operand b_operand, bool exercise_graph) {
    constexpr std::size_t n = 11U, k = m > 16U ? 96U : 35U;
    constexpr std::size_t a_pitch = k + (m > 16U ? 4U : 3U), b_pitch = k + (m > 16U ? 2U : 1U), out_pitch = n + 6U;
    constexpr float untouched = -1234.0F, cap = 7.0F;
    std::array<std::uint16_t, m * a_pitch> activation{};
    std::array<std::uint8_t, n * b_pitch> codes{};
    std::array<float, n * 2U> scales{};
    const bool fp8 = b_operand.format == lp::Format::fp8_e4m3;
    for (std::size_t row = 0; row < m; ++row)
        for (std::size_t col = 0; col < k; ++col) {
            const auto x = static_cast<float>(static_cast<int>((3U * row + col) % 7U) - 3) * 0.125F;
            if (a_format == lp::Format::bf16) activation[row * a_pitch + col] = scalar::bf16_encode(x);
            else require(half::encode_finite(x, activation[row * a_pitch + col]), "encode FP16 fixture");
        }
    for (std::size_t row = 0; row < n; ++row) {
        scales[row * 2U] = row == 0U ? 1.0F : std::ldexp(1.0F, -static_cast<int>(row % 3U + 3U));
        for (std::size_t col = 0; col < k; ++col)
            if (row != 0U)
                codes[row * b_pitch + col] = fp8
                    ? static_cast<std::uint8_t>((row * 17U + col * 13U) % 127U)
                    : static_cast<std::uint8_t>((row * 29U + col * 11U) % 256U);
    }
    if (!fp8) codes[k + 1U] = 0x80U;
    std::array<float, m * out_pitch> initial{};
    initial.fill(untouched);
    Device<std::uint16_t> da(activation.size());
    Device<std::uint8_t> db(codes.size());
    Device<float> ds(scales.size()), dy(initial.size()), scratch(m * n * 3U);
    da.put(activation);
    db.put(codes);
    ds.put(scales);
    Graph graph;
    const lp::GemmQContract contract{lp::Operand{a_format}, b_operand};
    const lp::GemmQArgs args{{da.data, nullptr, nullptr, nullptr, a_pitch * 2U},
        {db.data, ds.data, nullptr, nullptr, b_pitch, 0U, 2U * sizeof(float)},
        {dy.data, out_pitch * sizeof(float)}, m, n, k};

    const auto launch = [&](std::size_t splits, bool pdl, lp::RowWeightEpilogue epilogue, bool captured, bool reuse = false) {
        gpu::RowWeightLaunch binding;
        check(gpu::prepare_row_weight(contract, lp::row_weight_plan(m, n, k, splits), pdl, binding, reuse ? 1U : 0U));
        if (reuse) require(binding.reuse_producer != nullptr, "bind the paired warp producer");
        const auto identity = gpu::row_weight_execution_identity(binding, epilogue);
        const lp::Resolution<lp::GemmQContract> resolution{{contract, identity, lp::row_weight_matrix(contract),
            lp::Tier::fast, true, false, true}, lp::Body::native};
        const auto enqueue = [&] {
            return gpu::gemm_q_enqueue(resolution, args, graph.stream, binding,
                {scratch.data, binding.plan.scratch_bytes / sizeof(float)}, epilogue, cap);
        };
        dy.put(initial);
        if (splits > 1U && !captured)
            require(gpu::gemm_q_enqueue(resolution, args, graph.stream, binding, {}, epilogue, cap) ==
                    cudaErrorInvalidValue, "short split scratch");
        if (captured) {
            check(cudaStreamBeginCapture(graph.stream, cudaStreamCaptureModeThreadLocal));
            const auto status = enqueue();
            const auto end_status = cudaStreamEndCapture(graph.stream, &graph.capture);
            check(status);
            check(end_status);
            check(cudaGraphInstantiate(&graph.execution, graph.capture, 0U));
            check(cudaGraphLaunch(graph.execution, graph.stream));
        } else {
            check(enqueue());
        }
        check(cudaStreamSynchronize(graph.stream));
        std::array<float, m * out_pitch> actual{};
        dy.get(actual);
        return actual;
    };

    const auto a = launch(1U, false, lp::RowWeightEpilogue::raw, false);
    const auto b = launch(3U, false, lp::RowWeightEpilogue::raw, false);
    const auto c = launch(3U, true, lp::RowWeightEpilogue::raw, false);
    const auto soft = launch(3U, false, lp::RowWeightEpilogue::bf16_softcap, false);
    const auto replay = exercise_graph ? launch(3U, true, lp::RowWeightEpilogue::raw, true, m > 16U) : c;
    require(b == c && c == replay, "split reduction PDL and capture parity");
    if constexpr (m > 16U) {
        require(a == launch(1U, false, lp::RowWeightEpilogue::raw, false, true), "paired warp parity");
        require(b == launch(3U, false, lp::RowWeightEpilogue::raw, false, true), "paired warp split-K parity");
        require(soft == launch(3U, false, lp::RowWeightEpilogue::bf16_softcap, false, true), "paired warp epilogue parity");
    }
    const lp::Resolution<lp::GemmQContract> fallback{{contract, "mixed-test", lp::row_weight_matrix(contract),
        lp::Tier::fast, false, true, false, 0U, "bf16-widen-test", true}, lp::Body::dequant_bf16};
    dy.put(initial);
    check(gpu::gemm_q_enqueue(fallback, args, graph.stream, {}, {}));
    check(cudaStreamSynchronize(graph.stream));
    std::array<float, m * out_pitch> widened{};
    dy.get(widened);
    for (std::size_t row = 0; row < m; ++row) {
        for (std::size_t out = 0; out < out_pitch; ++out) {
            const auto i = row * out_pitch + out;
            if (out >= n) {
                require(a[i] == untouched && b[i] == untouched && soft[i] == untouched && widened[i] == untouched,
                        "pitched output tail");
                continue;
            }
            double dot = 0.0;
            for (std::size_t col = 0; col < k; ++col) {
                const auto bits = activation[row * a_pitch + col];
                const auto x = a_format == lp::Format::bf16 ? scalar::u2f(std::uint32_t{bits} << 16U) : half::decode(bits);
                const auto code = static_cast<int>(codes[out * b_pitch + col]);
                const float y = fp8 ? scalar::e4m3(static_cast<std::uint8_t>(code))
                                    : static_cast<float>(code < 128 ? code : code - 256);
                dot += double{x} * y;
            }
            const auto expected = static_cast<float>(dot * scales[out * 2U]);
            const auto capped = cap * std::tanh(scalar::bf16_round(expected) / cap);
            require(std::fabs(a[i] - expected) <= 0.0001F && std::fabs(b[i] - expected) <= 0.0001F &&
                    std::fabs(widened[i] - expected) <= 0.0001F && std::fabs(soft[i] - capped) <= 0.0001F,
                    "mixed row dot, widened fallback or epilogue");
        }
    }
}

// Exercise single-K, local split-K and global split-K with source values
// on both sides of BF16 rounding ties and an unaligned live output width.
// k = 128 runs one fused stage; k = 2304 (the head width) runs the full cp.async ring: 9 stages at splits 1, three with a
// 64-byte last stage at splits 4, three at splits 3.
template <unsigned k>
void exercise_fused_a16(lp::Operand weights, lp::DeviceCaps caps) {
    constexpr unsigned max_rows = 16U, n = 37U, pitch = n + 3U;
    constexpr float canary = -999.0F, softcap = 7.0F;
    std::array<float, max_rows * k> fp32{};
    std::array<std::uint16_t, max_rows * k> bf16{};
    std::array<float, n * k> matrix{};
    for (std::size_t i = 0U; i < fp32.size(); ++i) {
        const auto bits = static_cast<std::uint32_t>(((i & 1U) << 31U) | 0x3e000000U |
            ((i % 71U) << 16U) | (0x7fffU + i % 3U));
        fp32[i] = std::bit_cast<float>(bits);
        bf16[i] = strix::attn::cache_rows::encode(fp32[i]);
    }
    for (std::size_t i = 0U; i < matrix.size(); ++i)
        matrix[i] = static_cast<float>(static_cast<int>(i % 229U) - 114) * 0.001F;
    const auto packed = lp::pack_row_weights(weights, std::span<const float>(matrix), n, k);
    Device<float> x(fp32.size()), scales(packed.scales.size()), out(max_rows * pitch), scratch(max_rows * n * 4U);
    Device<std::uint16_t> rounded(bf16.size());
    Device<std::uint8_t> codes(packed.codes.size());
    x.put(fp32);
    rounded.put(bf16);
    scales.put(packed.scales);
    codes.put(packed.codes);
    const lp::GemmQContract staged{.a = {lp::Format::bf16}, .b = weights};
    const lp::GemmQContract fused{.a = {lp::Format::fp32}, .b = weights};
    const lp::Resolution<lp::GemmQContract> resolution{{staged, "w8a16-staged-test", lp::MatrixClass::bf16,
                                                       lp::Tier::fast, true}, lp::Body::native};
    for (unsigned rows : {1U, 8U, 16U}) {
        constexpr std::array short_k{std::pair{1U, 0U}, std::pair{4U, 0U}, std::pair{4U, 1U}};
        constexpr std::array head_k{std::pair{1U, 0U}, std::pair{3U, 0U}, std::pair{4U, 0U}};
        for (const auto& [splits, local_min] : k == 128U ? short_k : head_k) {
            const auto plan = lp::row_weight_plan(rows, n, k, splits);
            gpu::RowWeightLaunch a, b;
            check(gpu::prepare_tight_row_weight(staged, plan, caps, false, a, local_min));
            check(gpu::prepare_tight_row_weight(fused, plan, caps, true, b, local_min));
            Graph graph;
            const lp::GemmQArgs args{{.data = rounded.data}, {.data = codes.data, .scales = scales.data},
                {.data = out.data, .row_stride_bytes = pitch * sizeof(float)}, rows, n, k};
            auto fused_args = args;
            fused_args.a = {.data = x.data};
            const std::span partials(scratch.data, plan.scratch_bytes / sizeof(float));
            std::array<float, max_rows * pitch> initial, expected, actual;
            initial.fill(canary);
            out.put(initial);
            const auto tail = rows == max_rows ? lp::RowWeightEpilogue::bf16_softcap : lp::RowWeightEpilogue::raw;
            check(gpu::enqueue_row_weight(a, resolution, args, partials, graph.stream, tail, softcap));
            check(cudaStreamSynchronize(graph.stream));
            out.get(expected);
            out.put(initial);
            gpu::RowWeightLaunch incumbent;
            check(gpu::prepare_row_weight(staged, plan, false, incumbent));
            check(gpu::enqueue_row_weight(incumbent, resolution, args, partials, graph.stream, tail, softcap));
            check(cudaStreamSynchronize(graph.stream));
            out.get(actual);
            for (std::size_t i = 0U; i < actual.size(); ++i) {
                if (std::bit_cast<std::uint32_t>(actual[i]) == std::bit_cast<std::uint32_t>(expected[i])) continue;
                std::fprintf(stderr, "tight A16 mismatch: k %u rows %u splits %u local_min %u cell %zu tight %a staged %a\n",
                             k, rows, splits, local_min, i, static_cast<double>(expected[i]),
                             static_cast<double>(actual[i]));
                require(false, "tight A16 matches the original staged producer");
            }
            out.put(initial);
            check(cudaStreamBeginCapture(graph.stream, cudaStreamCaptureModeThreadLocal));
            const auto status = gpu::enqueue_fused_a16_row_weight(b, fused_args, partials, graph.stream, tail, softcap);
            check(cudaStreamEndCapture(graph.stream, &graph.capture));
            check(status);
            check(cudaGraphInstantiate(&graph.execution, graph.capture, 0U));
            check(cudaGraphLaunch(graph.execution, graph.stream));
            check(cudaStreamSynchronize(graph.stream));
            out.get(actual);
            for (std::size_t i = 0U; i < actual.size(); ++i) {
                require(std::bit_cast<std::uint32_t>(actual[i]) == std::bit_cast<std::uint32_t>(expected[i]),
                        "fused W8A16 staged, PDL and graph parity");
                if (i / pitch >= rows || i % pitch >= n) require(actual[i] == canary, "fused W8A16 output tail");
            }
        }
    }
    // 17..48 rows: the tight TilesM = 2 sharing producer equals the one-tile tight body bitwise (raw and softcap tails;
    // 40 rows end on an unpaired M tile).
    constexpr unsigned wide_rows = 48U;
    std::array<std::uint16_t, wide_rows * k> wide{};
    for (std::size_t i = 0U; i < wide.size(); ++i)
        wide[i] = static_cast<std::uint16_t>(bf16[i % bf16.size()] ^ ((i / bf16.size()) << 3U));
    Device<std::uint16_t> wide_x(wide.size());
    Device<float> wide_out(wide_rows * pitch), wide_scratch(wide_rows * n * 4U);
    wide_x.put(wide);
    Graph graph;
    for (unsigned rows : {17U, 32U, 40U}) {
        for (unsigned splits : {1U, 4U}) {
            const auto plan = lp::row_weight_plan(rows, n, k, splits);
            gpu::RowWeightLaunch single, paired;
            check(gpu::prepare_tight_row_weight(staged, plan, caps, false, single, 0U));
            check(gpu::prepare_tight_row_weight(staged, plan, caps, true, paired, 0U, 1U));
            require(single.reuse_producer == nullptr && paired.reuse_producer != nullptr,
                    "tight A16 binds the TilesM=2 producer only on request");
            const lp::GemmQArgs args{{.data = wide_x.data}, {.data = codes.data, .scales = scales.data},
                {.data = wide_out.data, .row_stride_bytes = pitch * sizeof(float)}, rows, n, k};
            const std::span partials(wide_scratch.data, plan.scratch_bytes / sizeof(float));
            const auto tail = rows == 32U ? lp::RowWeightEpilogue::bf16_softcap : lp::RowWeightEpilogue::raw;
            std::array<float, wide_rows * pitch> initial, expected, actual;
            initial.fill(canary);
            wide_out.put(initial);
            check(gpu::enqueue_row_weight(single, resolution, args, partials, graph.stream, tail, softcap));
            check(cudaStreamSynchronize(graph.stream));
            wide_out.get(expected);
            wide_out.put(initial);
            check(gpu::enqueue_row_weight(paired, resolution, args, partials, graph.stream, tail, softcap));
            check(cudaStreamSynchronize(graph.stream));
            wide_out.get(actual);
            require(std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)) == 0,
                    "tight A16 TilesM=2 matches the one-tile body");
        }
    }
}

// Compare the staged W8A8 tile to the incumbent warp tile with the same
// quantized operands. M=33 and N=71 cover both live tails, K=96 the K32 tail.
void exercise_wide_tile(lp::Operand weights, const Graph& graph, bool full_negative = false) {
    constexpr std::size_t m = 33U, n = 71U, pitch = n + 5U;
    const unsigned k = full_negative ? 2304U : 96U;
    const bool int8 = weights == lp::int8_row_weight;
    const auto fill = [int8](auto& bytes, unsigned salt) {
        for (std::size_t i = 0U; i < bytes.size(); ++i) {
            auto code = static_cast<std::uint8_t>(i * 13U + i / 7U + salt);
            if (!int8 && (code & 0x7fU) == 0x7fU) --code;
            bytes[i] = code;
        }
    };
    std::vector<std::uint8_t> a(m * k, 0x80U), b(n * k, 0x80U);
    if (!full_negative) {
        fill(a, 29U);
        fill(b, 61U);
    }
    std::array<float, m> a_scales;
    std::array<float, n> b_scales;
    for (std::size_t i = 0U; i < a_scales.size(); ++i) a_scales[i] = full_negative ? 1.0F : 0.001F * static_cast<float>(i + 1U);
    for (std::size_t i = 0U; i < b_scales.size(); ++i) b_scales[i] = full_negative ? 1.0F : 0.002F * static_cast<float>(i + 1U);
    Device<std::uint8_t> da(a.size()), db(b.size());
    Device<float> sa(a_scales.size()), sb(b_scales.size()), dy(m * pitch);
    da.put(a);
    db.put(b);
    sa.put(a_scales);
    sb.put(b_scales);
    const lp::GemmQArgs args{{.data = da.data, .scales = sa.data}, {.data = db.data, .scales = sb.data},
        {.data = dy.data, .row_stride_bytes = pitch * sizeof(float)}, m, n, k};
    gpu::RowWeightA8Launch tiled;
    check(gpu::prepare_row_weight_a8(weights, k, true, tiled));
    require(tiled.tiled != nullptr, "bind staged W8A8 tile");
    auto warp = tiled;
    warp.tiled = nullptr;
    constexpr float canary = -999.0F;
    const auto run = [&](const gpu::RowWeightA8Launch& launch, lp::RowWeightEpilogue epilogue) {
        std::array<float, m * pitch> actual;
        actual.fill(canary);
        dy.put(actual);
        check(gpu::enqueue_row_weight_a8(launch, args, graph.stream, epilogue, 7.0F));
        check(cudaStreamSynchronize(graph.stream));
        dy.get(actual);
        return actual;
    };
    for (const auto epilogue : {lp::RowWeightEpilogue::raw, lp::RowWeightEpilogue::bf16_softcap}) {
        const auto expected = run(warp, epilogue);
        const auto actual = run(tiled, epilogue);
        for (std::size_t row = 0U; row < m; ++row)
            for (std::size_t col = 0U; col < pitch; ++col) {
                const auto cell = row * pitch + col;
                require(std::bit_cast<std::uint32_t>(actual[cell]) == std::bit_cast<std::uint32_t>(expected[cell]),
                        "staged and warp W8A8 dot parity");
                if (col >= n) require(actual[cell] == canary, "staged W8A8 wrote beyond live vocabulary");
                else if (full_negative && epilogue == lp::RowWeightEpilogue::raw)
                    require(actual[cell] == static_cast<float>(k * 128U * 128U), "full-negative K2304 INT32 dot");
            }
    }
}

constexpr unsigned kFixtureWidth = 2304U;
constexpr unsigned kFixedFixtureOutputs = 71U;
constexpr unsigned kFixedFixtureRows = lp::kTensorW8A8MaxRows + 1U;
constexpr std::array kFixedWidths{1U, 2U, 8U, 16U, 17U, 33U, 64U, 65U, 512U, 513U};
constexpr unsigned kCanaryBits = 0xa5a5a5a5U;

template <class Visit>
void move_fixed_row(unsigned rows, std::span<float> input, std::span<const float> anchor, Visit visit) {
    constexpr std::array wide_positions{0U, 7U, 15U, 16U, 31U, 32U};
    const auto width = static_cast<unsigned>(anchor.size());
    std::uint32_t seed = 0x7f4a7c15U + rows;
    for (unsigned pos = 0U; pos < rows; ++pos) {
        if (rows > 64U && pos + 1U != rows && std::ranges::find(wide_positions, pos) == wide_positions.end())
            continue;
        for (auto& value : input.first(std::size_t{rows} * width)) {
            seed = seed * 1664525U + 1013904223U;
            value = static_cast<float>(static_cast<int>(seed >> 16U) - 32768) / 16384.0F;
        }
        const unsigned poison = rows == 1U ? rows : (pos + 1U) % rows;
        if (rows > 1U) input[std::size_t{poison} * width] = std::numeric_limits<float>::quiet_NaN();
        if (rows > 2U) std::ranges::fill(input.subspan(std::size_t{(pos + 2U) % rows} * width, width), 0.0F);
        if (rows > 3U) input[std::size_t{(pos + 3U) % rows} * width] = 0x1p20F;
        std::ranges::copy(anchor, input.data() + std::size_t{pos} * width);
        // The extra row always contains NaNs and must not enter the launch.
        std::ranges::fill(input.subspan(std::size_t{rows} * width, width), std::numeric_limits<float>::quiet_NaN());
        visit(pos, poison);
    }
}

std::unique_ptr<lp::resident_projection::Image> fixed_image(lp::TensorWeight format, lp::TensorActivationPolicy policy,
    lp::resident_projection::Device device, unsigned k, unsigned n, unsigned salt, cudaStream_t stream) {
    const std::size_t cells = std::size_t{k} * n;
    std::vector<strix::weight::Byte> packed_source(2U * cells);
    for (std::size_t i = 0U; i < cells; ++i) {
        const auto code = static_cast<int>((i * 13U + i / k * 17U + salt * 29U) % 97U) - 48;
        const auto bits = scalar::bf16_encode(static_cast<float>(code) / 512.0F);
        packed_source[2U * i] = static_cast<strix::weight::Byte>(bits & 0xffU);
        packed_source[2U * i + 1U] = static_cast<strix::weight::Byte>(bits >> 8U);
    }
    const auto schedule = format == lp::TensorWeight::e4m3_row ? lp::TensorSchedule::attention :
                                                              lp::TensorSchedule::incumbent;
    return lp::resident_projection::Image::load(format, device,
        {strix::weight::memory_source(packed_source), {0U, packed_source.size()}},
        n, k, stream, false, schedule, std::nullopt, false, policy);
}

std::vector<float> projection_anchor(unsigned width) {
    std::vector<float> anchor(width);
    for (unsigned j = 0U; j < width; ++j)
        anchor[j] = static_cast<float>(static_cast<int>((j * 171U + j / 3U) % 2729U) - 1403) / 1487.0F;
    return anchor;
}

void fixed_heads(cudaStream_t stream, lp::resident_projection::Device device) {
    namespace rp = lp::resident_projection;
    namespace native = strix::device::native;
    constexpr unsigned n = kFixedFixtureOutputs, k = kFixtureWidth;
    constexpr auto vocab = static_cast<unsigned>(strix::model_data::inkling2_mini::dims::vocab_out);
    constexpr auto served_pitch = static_cast<unsigned>(strix::serve::resident_logit_pitch(false, k, vocab,
        static_cast<unsigned>(strix::model_data::inkling2_mini::dims::vocab)));
    device.units = 1U; // The served vocabulary already has enough CTAs to use S=1.
    const auto anchor = projection_anchor(k);
    std::vector<float> input(std::size_t{kFixedFixtureRows + 1U} * k);
    native::Buffer<float> x(input.size()), output(std::size_t{kFixedFixtureRows + 1U} * served_pitch);
    native::Buffer<float> alone(n);
    std::vector<float> expected(n), actual(n);
    for (const auto policy : {lp::TensorActivationPolicy::fixed_bf16, lp::TensorActivationPolicy::fixed_int8}) {
        auto image = fixed_image(lp::TensorWeight::int8_row, policy, device, k, n, 0U, stream);
        rp::WorkspaceShape shape;
        image->include_workspace(shape, kFixedFixtureRows);
        if (policy == lp::TensorActivationPolicy::fixed_bf16)
            require(image->fused_w8a16() == strix::envcfg::flag("STRIX_CUDA_ROW_WEIGHT_FUSE_A16", true,
                                                               strix::EnvFlagMatch::exact),
                    "fixed A16 binds its selected fused producer");
        if (policy == lp::TensorActivationPolicy::fixed_int8)
            require(shape.activations == 0U && shape.partials == 0U && shape.a8_scales == 512U,
                    "fixed INT8 uses only row codes and scales");
        rp::Workspace work(shape);
        for (const auto tail : {lp::TensorEpilogue::raw, lp::TensorEpilogue::bf16_softcap}) {
            check(cudaMemcpyAsync(x.data(), anchor.data(), k * sizeof(float), cudaMemcpyHostToDevice, stream));
            check(image->project(x.data(), 1U, alone.data(), n, tail, work, stream, 7.0F));
            check(cudaMemcpyAsync(expected.data(), alone.data(), n * sizeof(float), cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            for (const auto rows : kFixedWidths) {
                for (const auto pitch : {n, n + 5U, served_pitch}) {
                    native::BasicStepGraph<> graph;
                    check(cudaMemsetAsync(output.data(), 0xa5, std::size_t{rows + 1U} * pitch * sizeof(float), stream));
                    const auto project = [&] { check(image->project(x.data(), rows, output.data(), pitch, tail, work, stream, 7.0F)); };
                    move_fixed_row(rows, input, anchor, [&](unsigned pos, unsigned poison) {
                        auto* row = output.data() + std::size_t{pos} * pitch;
                        check(cudaMemcpyAsync(x.data(), input.data(), std::size_t{rows + 1U} * k * sizeof(float),
                                              cudaMemcpyHostToDevice, stream));
                        const auto compare = [&] {
                            std::uint32_t padding = kCanaryBits;
                            std::uint32_t after_rows{};
                            float poisoned = std::numeric_limits<float>::quiet_NaN();
                            check(cudaMemcpyAsync(actual.data(), row, n * sizeof(float), cudaMemcpyDeviceToHost, stream));
                            if (pitch > n)
                                check(cudaMemcpyAsync(&padding, row + n, sizeof(padding), cudaMemcpyDeviceToHost, stream));
                            check(cudaMemcpyAsync(&after_rows, output.data() + std::size_t{rows} * pitch,
                                                  sizeof(after_rows), cudaMemcpyDeviceToHost, stream));
                            if (poison != rows)
                                check(cudaMemcpyAsync(&poisoned, output.data() + std::size_t{poison} * pitch,
                                                      sizeof(poisoned), cudaMemcpyDeviceToHost, stream));
                            check(cudaStreamSynchronize(stream));
                            require(std::memcmp(actual.data(), expected.data(), n * sizeof(float)) == 0,
                                    "fixed head changed bytes with width, position or neighbours");
                            require(padding == kCanaryBits && after_rows == kCanaryBits, "head wrote into padding");
                            require(std::isnan(poisoned), "fixed head failed to propagate a NaN within its row");
                        };
                        project();
                        compare();
                        check(cudaMemsetAsync(row, 0xa5, n * sizeof(float), stream));
                        if (!graph.try_launch_resident(stream, rows, project, kFixedFixtureRows))
                            throw std::runtime_error("capture fixed head rows=" + std::to_string(rows));
                        compare();
                    });
                    require(graph.instantiations() == 1U && graph.submissions().nodes != 0U &&
                            graph.submissions().launches >= (rows > 1U ? 2U : 1U), "fixed head graph reuse");
                }
            }
        }
    }
}

void fixed_attention(cudaStream_t stream, lp::resident_projection::Device device) {
    namespace rp = lp::resident_projection;
    namespace native = strix::device::native;
    constexpr unsigned n = kFixedFixtureOutputs;
    using Role = strix::attn_core::PreparedGqaProjection;
    constexpr std::array roles{Role::query, Role::key, Role::value, Role::relative, Role::sink, Role::output_gate};
    device.units = 8U; // Exercise the fixed split-K fold and a local Q/K/V/rel/sink/gate batch.
    const auto test_group = [&]<std::size_t Count>(const std::array<Role, Count>& group, unsigned k) {
        const auto anchor = projection_anchor(k);
        std::vector<float> input(std::size_t{kFixedFixtureRows + 1U} * k);
        native::Buffer<float> x(input.size()), out(std::size_t{Count} * (kFixedFixtureRows + 1U) * n);
        rp::WorkspaceShape shape;
        std::array<std::unique_ptr<rp::Image>, Count> images;
        std::array<const rp::Image*, Count> pointers{};
        std::array<strix::core::ResidentRowProjection, Count> projections{};
        for (unsigned i = 0U; i < Count; ++i) {
            images[i] = fixed_image(lp::TensorWeight::e4m3_row, lp::TensorActivationPolicy::fixed_bf16, device,
                                    k, n, static_cast<unsigned>(group[i]) + 1U, stream);
            images[i]->include_workspace(shape, lp::kTensorProjectionMaxRows);
            pointers[i] = images[i].get();
            projections[i] = {images[i]->matrix(), n, out.data() + std::size_t{i} * (kFixedFixtureRows + 1U) * n};
        }
        rp::Workspace work(shape);
        check(cudaMemcpyAsync(x.data(), anchor.data(), k * sizeof(float), cudaMemcpyHostToDevice, stream));
        std::array<std::array<float, kFixedFixtureOutputs>, Count> expected{}, actual{};
        for (unsigned i = 0U; i < Count; ++i) {
            check(images[i]->project(x.data(), 1U, projections[i].output, n, lp::TensorEpilogue::raw, work, stream));
            check(cudaMemcpyAsync(expected[i].data(), projections[i].output, n * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
        }
        check(cudaStreamSynchronize(stream));
        bool launched_local = false;
        for (const auto rows : kFixedWidths) {
            native::BasicStepGraph<> graph;
            const auto group_project = [&] {
                for (unsigned first = 0U; first < rows;) {
                    const auto live = std::min(rows - first, lp::kTensorProjectionMaxRows);
                    const auto* batch = x.data() + std::size_t{first} * k;
                    const auto local = rp::Image::project_group(batch, first, live, pointers, projections,
                        lp::TensorEpilogue::raw, work, stream, rows);
                    if (local) {
                        check(*local);
                        launched_local = true;
                    } else {
                        for (unsigned i = 0U; i < Count; ++i)
                            check(images[i]->project(batch, live, projections[i].output + std::size_t{first} * n,
                                                     n, lp::TensorEpilogue::raw, work, stream));
                    }
                    first += live;
                }
            };
            move_fixed_row(rows, input, anchor, [&](unsigned pos, unsigned poison) {
                check(cudaMemcpyAsync(x.data(), input.data(), std::size_t{rows + 1U} * k * sizeof(float),
                                      cudaMemcpyHostToDevice, stream));
                const auto compare = [&] {
                    std::array<std::uint32_t, Count> canaries{};
                    std::array<float, Count> poison_values;
                    poison_values.fill(std::numeric_limits<float>::quiet_NaN());
                    for (unsigned i = 0U; i < Count; ++i) {
                        const auto* y = projections[i].output;
                        check(cudaMemcpyAsync(actual[i].data(), y + std::size_t{pos} * n, n * sizeof(float),
                                              cudaMemcpyDeviceToHost, stream));
                        check(cudaMemcpyAsync(&canaries[i], y + std::size_t{rows} * n, sizeof(std::uint32_t),
                                              cudaMemcpyDeviceToHost, stream));
                        if (poison != rows)
                            check(cudaMemcpyAsync(&poison_values[i], y + std::size_t{poison} * n, sizeof(float),
                                                  cudaMemcpyDeviceToHost, stream));
                    }
                    check(cudaStreamSynchronize(stream));
                    for (unsigned i = 0U; i < Count; ++i) {
                        require(std::memcmp(actual[i].data(), expected[i].data(), n * sizeof(float)) == 0,
                                "fixed attention changed bits across widths or projection placement");
                        require(canaries[i] == kCanaryBits && std::isnan(poison_values[i]),
                                "attention wrote padding or failed to isolate a NaN");
                    }
                };
                for (unsigned i = 0U; i < Count; ++i) {
                    auto* y = projections[i].output;
                    check(cudaMemsetAsync(y + std::size_t{rows} * n, 0xa5, n * sizeof(float), stream));
                    check(images[i]->project(x.data(), rows, y, n, lp::TensorEpilogue::raw, work, stream));
                }
                compare();
                for (const auto& projection : projections)
                    check(cudaMemsetAsync(projection.output + std::size_t{pos} * n, 0xa5, n * sizeof(float), stream));
                if (!graph.try_launch_resident(stream, rows, group_project, kFixedFixtureRows))
                    throw std::runtime_error("capture fixed attention group rows=" + std::to_string(rows));
                compare();
            });
            require(graph.instantiations() == 1U && graph.submissions().nodes != 0U &&
                    graph.submissions().launches >= (rows > 1U ? 2U : 1U), "fixed attention graph reuse");
        }
        if constexpr (Count > 1U) require(launched_local, "fixture did not admit a local attention batch");
    };
    test_group(roles, kFixtureWidth);
    test_group(std::array{Role::output}, 3072U);
}

void fixed_policy_matrix(const Graph& graph) {
    const auto device = lp::resident_projection::Device::current();
    auto& pdl = strix::cuda_core::pdl_enabled();
    const auto saved = pdl;
    for (const bool enabled : {false, true}) {
        pdl = enabled;
        exercise_wide_tile(lp::int8_row_weight, graph, true);
        fixed_heads(graph.stream, device);
        fixed_attention(graph.stream, device);
    }
    pdl = saved;
    std::cout << "PASS CUDA fixed head and attention bytes (PDL off/on)\n";
}

} // namespace

int main(int argc, char** argv) try {
    int devices{};
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    lp::DeviceCaps caps{};
    check(gpu::gemm_q_device(caps));
    if (!caps.supports(lp::MatrixClass::bf16)) return 77;
    if (argc > 1 && caps.device != lp::Device::sm_120) return 77;  // the fixture modes are sm_120 forms
    if (caps.device == lp::Device::sm_120) {
        const Graph fixture;
        if (argc > 1) {
            const std::string_view mode(argv[1]);
            if (mode == "--fixed-policy-matrix") {
                fixed_policy_matrix(fixture);
                return 0;
            }
            const bool row_w8 = mode == "--projection-bench-w8";
            if ((mode == "--projection-bench" || row_w8) && argc == 3) {
                strix::test::projection_bench(argv[2], fixture.stream, row_w8);
                return 0;
            }
            const bool q6 = mode == "--packed-head-q6";
            const bool w8a8_head = mode == "--packed-head-w8a8-bench";
            const bool bench = mode == "--packed-head-bench" || w8a8_head;
            if (!q6 && !bench && mode != "--packed-head")
                throw std::invalid_argument("expected --packed-head[-q6|-bench|-w8a8-bench] or "
                                            "--projection-bench[-w8] smoke|ab|ba or --fixed-policy-matrix");
            const auto format = q6 ? lp::TensorWeight::w6_group32 : lp::TensorWeight::int8_row;
            strix::test::packed_head_fixture(format, fixture.stream, bench, w8a8_head);
            return 0;
        }
        for (const auto weights : {lp::int8_row_weight, lp::e4m3_row_weight}) {
            exercise_fused_a16<128U>(weights, caps);
            exercise_fused_a16<2304U>(weights, caps);
        }
        exercise_wide_tile(lp::int8_row_weight, fixture);
        exercise_wide_tile(lp::e4m3_row_weight, fixture);
        strix::test::resident_projection_composition_fixture(fixture.stream);
        std::cout << "TENSOR_PROJECTION RESIDENT W8 COMPOSITION CUDA PASS\n";
        strix::test::tensor_projection_fixture(lp::TensorWeight::e4m3_row, fixture.stream, false,
                                               lp::TensorSchedule::attention);
        strix::test::tensor_projection_fixture(lp::TensorWeight::e4m3_row, fixture.stream, false,
                                               lp::TensorSchedule::attention, 1152U, false, true);
        strix::test::tensor_projection_fixture(lp::TensorWeight::e4m3_row, fixture.stream, true,
                                               lp::TensorSchedule::attention, 1152U, true, true);
        strix::test::tensor_projection_fixture(lp::TensorWeight::w6_group32, fixture.stream, false,
                                               lp::TensorSchedule::w6_attention_output, 1152U, true, true);
        strix::test::tensor_projection_fixture(lp::TensorWeight::w6_group32, fixture.stream, false,
                                               lp::TensorSchedule::w6_attention_output, 1184U, true);
        for (const auto policy : {lp::TensorActivationPolicy::fixed_bf16, lp::TensorActivationPolicy::by_rows})
            strix::test::tensor_projection_fixture(lp::TensorWeight::e4m3_row, fixture.stream, false,
                lp::TensorSchedule::attention, 2304U, false, true, policy, true);
        std::cout << "TENSOR_PROJECTION ATTENTION CANDIDATE CUDA PASS\n";
        strix::test::local_group_fixture(fixture.stream);
        std::cout << "TENSOR_PROJECTION INT8 LOCAL GROUP CUDA PASS\n";
        strix::test::tensor_projection_fixture(lp::TensorWeight::int8_row, fixture.stream);
        strix::test::tensor_projection_fixture(lp::TensorWeight::e4m3_row, fixture.stream);
        strix::test::tensor_projection_fixture(lp::TensorWeight::int8_row, fixture.stream, true);
        strix::test::tensor_projection_fixture(lp::TensorWeight::e4m3_row, fixture.stream, true);
        strix::test::tensor_projection_fixture(lp::TensorWeight::int8_row, fixture.stream, true,
            lp::TensorSchedule::incumbent, 2304U, false, false, lp::TensorActivationPolicy::fixed_bf16);
        strix::test::tensor_projection_fixture(lp::TensorWeight::int8_row, fixture.stream, true,
            lp::TensorSchedule::incumbent, 2304U, false, false, lp::TensorActivationPolicy::fixed_int8);
        strix::test::tensor_projection_fixture(lp::TensorWeight::e4m3_row, fixture.stream, true,
            lp::TensorSchedule::attention, 2304U, true, true, lp::TensorActivationPolicy::fixed_bf16);
        strix::test::tensor_projection_fixture(lp::TensorWeight::w6_group32, fixture.stream, false,
                                               lp::TensorSchedule::w6_attention_output);
        strix::test::tensor_projection_fixture(lp::TensorWeight::w6_group32, fixture.stream, false,
                                               lp::TensorSchedule::w6_attention_output, 1184U);
        std::cout << "TENSOR_PROJECTION CUDA PASS\n";
    }
    exercise(lp::Format::bf16, lp::int8_row_weight, true);
    exercise(lp::Format::bf16, lp::e4m3_row_weight, false);
    exercise(lp::Format::fp16, lp::int8_row_weight, false);
    exercise(lp::Format::fp16, lp::e4m3_row_weight, false);
    exercise<33U>(lp::Format::bf16, lp::int8_row_weight, true);
    exercise<33U>(lp::Format::bf16, lp::e4m3_row_weight, false);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
