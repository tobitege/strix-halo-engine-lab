// Row-band W8A8 tensor-core body (cuda/core/lowprec/row_weight_mma.cuh) on sm_120: the per-row activation quantiser
// feeding it is checked byte for byte against the host rule, the band output against an FP64 host reference of the
// same quantised operands (INT8: FP32 epilogue rounding only; e4m3: 2^-20 |ref| + 2^-21 sum |terms|, about 8x the
// measured worst ratio 6.3e-8 on the RTX PRO 6000), and every band height, PDL setting and
// epilogue bitwise against the 32 x 32 staged W8A8 tile. Skips (77) without an sm_120 device.
#include "core/row_weight_activations.hpp"
#include "cuda/core/lowprec/row_weight.cuh"
#include "cuda/core/lowprec/row_weight_mma.cuh"
#include "cuda/core/head_argmax.cuh"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace lp = strix::lowprec;
namespace gpu = strix::cuda::core::lowprec;
namespace scalar = strix::weight::scalar_float;
namespace act = strix::lowprec::row_weight_activations;

void require(bool pass, const std::string& text) {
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
    // A pageable H2D cudaMemcpy may return before its DMA lands, and the test stream is non-blocking (no implicit
    // order with the legacy stream): wait for the copy so the next launch reads the new bytes and the canary refill
    // cannot land after the kernel's stores.
    void put(std::span<const T> values) const {
        check(cudaMemcpy(data, values.data(), values.size_bytes(), cudaMemcpyHostToDevice));
        check(cudaDeviceSynchronize());
    }
    void get(std::span<T> values) const {
        check(cudaMemcpy(values.data(), data, values.size_bytes(), cudaMemcpyDeviceToHost));
    }
    T* data{};
};

// Deterministic values in [-1, 1) with a per-row magnitude spread, one all-zero row and one outlier per row.
float sample(std::size_t row, std::size_t col, unsigned salt) {
    std::uint32_t h = static_cast<std::uint32_t>(row * 0x9e3779b1U + col * 0x85ebca6bU + salt * 0xc2b2ae35U);
    h ^= h >> 15U;
    h *= 0x2c1b3c6dU;
    h ^= h >> 12U;
    const float unit = static_cast<float>(h & 0xffffU) / 32768.0F - 1.0F;
    return unit * std::ldexp(1.0F, -static_cast<int>(row % 5U)) * (col == (row * 7U) % 61U ? 6.0F : 1.0F);
}

// The host form of row_weight_activations::quantize (same IEEE operations, same saturating E4M3 conversion).
void host_quantize(lp::TensorActivation format, std::span<const float> input, std::size_t rows, std::size_t width,
                   std::vector<std::uint8_t>& codes, std::vector<float>& scales) {
    const float max_code = format == lp::TensorActivation::int8_row ? 127.0F : 448.0F;
    codes.assign(rows * width, 0U);
    scales.assign(rows, 0.0F);
    for (std::size_t row = 0U; row < rows; ++row) {
        float peak = 0.0F;
        for (std::size_t k = 0U; k < width; ++k) peak = std::fmax(peak, std::fabs(input[row * width + k]));
        const float scale = peak == 0.0F ? 1.0F : std::fmax(peak / max_code, std::numeric_limits<float>::min());
        scales[row] = scale;
        const float inv = 1.0F / scale;
        for (std::size_t k = 0U; k < width; ++k) {
            const float x = input[row * width + k] * inv;
            codes[row * width + k] = format == lp::TensorActivation::int8_row
                ? static_cast<std::uint8_t>(static_cast<int>(std::nearbyint(std::fmin(max_code, std::fmax(-max_code, x)))))
                : static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
        }
    }
}

struct EmitPick {
    strix::head_argmax::Pick* out;
    __device__ void operator()(std::uint32_t row, const strix::head_argmax::Pick& pick) const { out[row] = pick; }
};

double decode(bool int8, std::uint8_t code) {
    return int8 ? static_cast<double>(static_cast<std::int8_t>(code)) : static_cast<double>(scalar::e4m3(code));
}

void exercise(lp::Operand weights, unsigned k, lp::DeviceCaps caps, cudaStream_t stream) {
    constexpr std::size_t max_rows = lp::kTensorW8A8MaxRows, n = 200U, pitch = n + 5U;
    constexpr float canary = -999.0F, softcap = 30.0F;
    const bool int8 = weights == lp::int8_row_weight;
    const auto format = int8 ? lp::TensorActivation::int8_row : lp::TensorActivation::e4m3_row;
    const std::string name = std::string(int8 ? "int8" : "e4m3") + " K" + std::to_string(k);

    std::vector<float> x(max_rows * k), w(n * k);
    for (std::size_t r = 0U; r < max_rows; ++r)
        for (std::size_t c = 0U; c < k; ++c) x[r * k + c] = r == 5U ? 0.0F : sample(r, c, 3U);
    for (std::size_t r = 0U; r < n; ++r)
        for (std::size_t c = 0U; c < k; ++c) w[r * k + c] = 0.05F * sample(r, c, 11U);
    const auto pack = lp::pack_row_weights(weights, std::span<const float>(w), n, k);

    Device<float> dx(x.size()), da_scales(max_rows), dw_scales(pack.scales.size()), dy(max_rows * pitch);
    Device<std::uint8_t> da(max_rows * k), dw(pack.codes.size());
    dx.put(x);
    dw.put(pack.codes);
    dw_scales.put(pack.scales);
    check(act::enqueue(format, dx.data, static_cast<unsigned>(max_rows), k, {da.data, da_scales.data}, stream));
    check(cudaStreamSynchronize(stream));

    std::vector<std::uint8_t> codes, device_codes(max_rows * k);
    std::vector<float> scales, device_scales(max_rows);
    host_quantize(format, x, max_rows, k, codes, scales);
    da.get(device_codes);
    da_scales.get(device_scales);
    require(codes == device_codes && std::memcmp(scales.data(), device_scales.data(), scales.size() * sizeof(float)) == 0,
            name + ": device per-row quantiser matches the host rule");

    gpu::RowWeightA8Launch staged;
    check(gpu::prepare_row_weight_a8(weights, k, false, staged));
    require(staged.tiled != nullptr, name + ": bind the staged W8A8 tile");
    const auto args_for = [&](std::size_t rows) {
        return lp::GemmQArgs{{.data = da.data, .scales = da_scales.data}, {.data = dw.data, .scales = dw_scales.data},
                             {.data = dy.data, .row_stride_bytes = pitch * sizeof(float)}, rows, n, k};
    };
    const auto run = [&](auto&& enqueue) {
        std::vector<float> out(max_rows * pitch, canary);
        dy.put(out);
        check(enqueue());
        check(cudaStreamSynchronize(stream));
        dy.get(out);
        return out;
    };

    if (!int8 && k == 2304U) {
        constexpr unsigned rows = 512U, second_outputs = 123U;
        const auto first_plan = lp::row_weight_plan(rows, n, k, 4U);
        const auto second_plan = lp::row_weight_plan(rows, second_outputs, k, 3U);
        gpu::RowWeightLaunch launch;
        check(gpu::prepare_fp8_attention(first_plan, caps, false, launch, 0U, 1U));
        auto second_launch = launch;
        second_launch.plan = second_plan;
        Device<float> scratch(std::max(first_plan.scratch_bytes, second_plan.scratch_bytes) / sizeof(float));
        auto first = args_for(rows), second = args_for(rows);
        second.n = second_outputs;
        constexpr auto epilogue = lp::RowWeightEpilogue::bf16;
        const std::span<float> work{scratch.data, std::max(first_plan.scratch_bytes, second_plan.scratch_bytes) /
                                                   sizeof(float)};
        const auto reference_first = run([&] {
            return gpu::enqueue_fp8_attention(launch, first, work, stream, epilogue, 0.0F);
        });
        const auto reference_second = run([&] {
            return gpu::enqueue_fp8_attention(second_launch, second, work, stream, epilogue, 0.0F);
        });
        Device<float> other(max_rows * pitch);
        std::vector<float> actual_second(max_rows * pitch, canary);
        other.put(actual_second);
        second.output.data = other.data;
        require(gpu::bind_fp8_attention_args(launch, first_plan, first) &&
                gpu::bind_fp8_attention_args(launch, second_plan, second), "wide FP8 split batch descriptors");
        constexpr unsigned second_tile = (n + gpu::detail::kTileN - 1U) / gpu::detail::kTileN;
        constexpr unsigned tiles = second_tile + (second_outputs + gpu::detail::kTileN - 1U) / gpu::detail::kTileN;
        constexpr unsigned row_tiles = (rows + gpu::detail::kTileM - 1U) / gpu::detail::kTileM;
        const gpu::LocalRowWeightBatch batch{{{first, 0U, 4U}, {second, second_tile, 3U}}, 2U};
        const auto actual_first = run([&] {
            return gpu::enqueue_local_row_weight_batch(launch, batch, tiles, 4U, stream, epilogue, row_tiles);
        });
        other.get(actual_second);
        require(std::memcmp(reference_first.data(), actual_first.data(), actual_first.size() * sizeof(float)) == 0 &&
                std::memcmp(reference_second.data(), actual_second.data(), actual_second.size() * sizeof(float)) == 0,
                "wide FP8 split batch matches staged output and padding bitwise");
        std::cout << "FP8_SPLIT_BATCH rows=512 members=2 splits=4,3 bitwise=PASS\n";
    }

    double worst = 0.0;
    // units 0: the widest band of the row count; 1 << 30: always the 32-row band; 188: a full RTX PRO 6000 grid.
    for (const unsigned rows : {17U, 33U, 64U, 65U, 129U, 300U, 512U}) {
        const auto args = args_for(rows);
        for (const auto epilogue : {lp::RowWeightEpilogue::raw, lp::RowWeightEpilogue::bf16_softcap}) {
            const auto expected = run([&] { return gpu::enqueue_row_weight_a8(staged, args, stream, epilogue, softcap); });
            for (const unsigned units : {0U, 188U, 1U << 30U}) {
                for (const bool pdl : {false, true}) {
                    gpu::RowWeightBandLaunch band;
                    check(gpu::prepare_row_weight_band(weights, k, units, pdl, band));
                    require(static_cast<bool>(band) && gpu::row_weight_band_identity(band) == lp::kTensorW8A8BandIdentity,
                            name + ": bind the row band");
                    const auto actual = run([&] { return gpu::enqueue_row_weight_band(band, args, stream, epilogue, softcap); });
                    const auto where = name + " rows " + std::to_string(rows) + " band " +
                        std::to_string(lp::tensor_w8a8_band_rows(rows, n, units)) + (pdl ? " pdl" : "");
                    if (int8 && epilogue == lp::RowWeightEpilogue::bf16_softcap) {
                        namespace ha = strix::head_argmax;
                        namespace pick = strix::cuda::core::head_argmax;
                        constexpr auto tiles = static_cast<unsigned>(lp::tensor_w8a8_band_pick_chunks(n));
                        Device<ha::Pick> out(rows);
                        std::vector<ha::Pick> replies(rows);
                        std::vector<float> guard(max_rows * pitch, canary);
                        dy.put(guard);
                        check(gpu::enqueue_row_weight_band(band, args, stream, lp::RowWeightEpilogue::pick, softcap));
                        check(pick::pick_tile_partials(reinterpret_cast<ha::Pick*>(dy.data), rows, tiles,
                                                      EmitPick{out.data}, stream));
                        check(cudaStreamSynchronize(stream));
                        out.get(replies);
                        dy.get(guard);
                        for (std::size_t r = 0; r < rows; ++r) {
                            const auto reference = ha::reference(std::span(actual).subspan(r * pitch, n));
                            const auto& got = replies[r];
                            require(reference.index == got.index && reference.nonfinite == got.nonfinite &&
                                    std::bit_cast<std::uint32_t>(reference.value) == std::bit_cast<std::uint32_t>(got.value),
                                    where + ": fused pick differs from materialized BF16-softcap scores");
                        }
                        const auto live = std::size_t{rows} * tiles * sizeof(ha::Pick) / sizeof(float);
                        require(std::ranges::all_of(std::span(guard).subspan(live), [](float value) { return value == canary; }),
                                where + ": fused picks wrote outside their scratch");
                    }
                    for (std::size_t r = 0U; r < max_rows; ++r)
                        for (std::size_t c = 0U; c < pitch; ++c) {
                            const auto cell = r * pitch + c;
                            if (r >= rows || c >= n) {
                                require(std::bit_cast<std::uint32_t>(actual[cell]) == std::bit_cast<std::uint32_t>(canary),
                                        where + ": wrote outside the live rows or columns");
                                continue;
                            }
                            require(std::bit_cast<std::uint32_t>(expected[cell]) != std::bit_cast<std::uint32_t>(canary),
                                    where + ": the staged tile left a live cell unwritten");
                            require(std::bit_cast<std::uint32_t>(actual[cell]) == std::bit_cast<std::uint32_t>(expected[cell]),
                                    where + ": band and staged tile bits differ");
                            if (epilogue != lp::RowWeightEpilogue::raw || pdl || units != 0U) continue;
                            double dot = 0.0, magnitude = 0.0;
                            for (std::size_t i = 0U; i < k; ++i) {
                                const double term = decode(int8, codes[r * k + i]) * decode(int8, pack.codes[c * k + i]);
                                dot += term;
                                magnitude += std::fabs(term);
                            }
                            const double scale = double{scales[r]} * double{pack.scales[c]};
                            const double ref = dot * scale;
                            // INT8 sums exactly in INT32, so only the FP32 scale epilogue rounds. The e4m3 m16n8k32
                            // chain measured a worst |y - ref| / sum |terms| of 6.3e-8 (K96) and 3.5e-8 (K2304) on the
                            // RTX PRO 6000, i.e. FP32-like; the bound is about 8x that. It catches a wrong fragment
                            // layout or operand type (error ~ sum |terms| / sqrt(K) or worse), and the bitwise check
                            // against the staged tile above pins the bits. The worst ratio is printed as the receipt.
                            const double error = std::fabs(double{actual[cell]} - ref);
                            const double sum = magnitude * scale;
                            if (sum > 0.0) worst = std::fmax(worst, error / sum);
                            const double tolerance = int8 ? std::ldexp(std::fabs(ref), -20) + std::ldexp(sum, -24)
                                                          : std::ldexp(std::fabs(ref), -20) + std::ldexp(sum, -21);
                            if (error > tolerance) {
                                std::ostringstream text;
                                text << std::scientific << where << ": host reference of the quantised operands (cell "
                                     << r << ',' << c << " error " << error << ", sum |terms| " << sum << ')';
                                throw std::runtime_error(text.str());
                            }
                        }
                }
            }
        }
    }
    std::cout << name << ": worst |y - ref| / sum |terms| = " << worst << '\n';
    gpu::RowWeightBandLaunch band;
    check(gpu::prepare_row_weight_band(weights, k, 0U, false, band));
    auto misaligned = args_for(33U);
    misaligned.a.data = da.data + 4U;
    require(!gpu::bind_row_weight_band_args(band, misaligned) &&
            gpu::enqueue_row_weight_band(band, misaligned, stream, lp::RowWeightEpilogue::raw, 0.0F) ==
                cudaErrorInvalidValue, name + ": refuses an unaligned activation image");
    require(gpu::enqueue_row_weight_band(band, args_for(33U), stream, lp::RowWeightEpilogue::bf16_softcap, 0.0F) ==
            cudaErrorInvalidValue, name + ": refuses a softcap epilogue without a cap");

    if (!int8) {
        for (const bool pdl : {false, true}) {
            check(gpu::prepare_row_weight_band(weights, k, 0U, pdl, band));
            for (const unsigned rows : {33U, 65U, 511U}) {
                auto first = args_for(rows);
                auto second = first;
                second.a.data = da.data + k;
                second.a.scales = da_scales.data + 1U;
                second.n -= 11U;
                const auto expected_first = run([&] {
                    return gpu::enqueue_row_weight_band(band, first, stream, lp::RowWeightEpilogue::raw, 0.0F);
                });
                const auto expected_second = run([&] {
                    return gpu::enqueue_row_weight_band(band, second, stream, lp::RowWeightEpilogue::raw, 0.0F);
                });
                require(expected_first != expected_second, name + ": batch negative control");
                Device<float> second_output(max_rows * pitch);
                std::vector<float> actual_second(max_rows * pitch, canary);
                second_output.put(actual_second);
                second.output.data = second_output.data;
                require(gpu::bind_row_weight_band_args(band, first) && gpu::bind_row_weight_band_args(band, second),
                        name + ": bind e4m3 batch members");
                const auto bm = lp::tensor_w8a8_band_rows(rows, n, 0U);
                const auto m_tiles = (rows + bm - 1U) / bm;
                const auto blocks = [m_tiles](std::size_t cols) {
                    return m_tiles * static_cast<unsigned>((cols + lp::kTensorW8A8BandCols - 1U) /
                                                           lp::kTensorW8A8BandCols);
                };
                const auto first_end = blocks(first.n), total = first_end + blocks(second.n);
                const gpu::detail::RowBandBatch batch{{{first, first_end, m_tiles}, {second, total, m_tiles}}};
                const auto actual_first = run([&] { return gpu::enqueue_fp8_row_band_batch(batch, total, bm, band.pdl, stream); });
                second_output.get(actual_second);
                require(std::memcmp(actual_first.data(), expected_first.data(), actual_first.size() * sizeof(float)) == 0 &&
                        std::memcmp(actual_second.data(), expected_second.data(), actual_second.size() * sizeof(float)) == 0,
                        name + ": grouped E4M3 projections preserve both input routes and all output bits and canaries");
            }
        }
        std::cout << name << ": ROW_WEIGHT_BAND_BATCH PASS\n";
    }
}

} // namespace

int main() try {
    int devices{};
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    lp::DeviceCaps caps{};
    check(gpu::gemm_q_device(caps));
    if (caps.device != lp::Device::sm_120 || !caps.supports(lp::MatrixClass::fp8_e4m3) ||
        !caps.supports(lp::MatrixClass::int8)) return 77;
    static_assert(lp::tensor_w8a8_band_rows(17U, 4096U, 0U) == 32U && lp::tensor_w8a8_band_rows(64U, 4096U, 0U) == 64U &&
                  lp::tensor_w8a8_band_rows(512U, 4096U, 0U) == 128U && lp::tensor_w8a8_band_rows(64U, 4096U, 188U) == 32U &&
                  lp::tensor_w8a8_band_rows(512U, 4096U, 188U) == 128U && lp::tensor_w8a8_band_rows(512U, 4096U, 1U << 30U) == 32U);
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (const unsigned k : {96U, 2304U}) {
        exercise(lp::e4m3_row_weight, k, caps, stream);
        exercise(lp::int8_row_weight, k, caps, stream);
    }
    (void)cudaStreamDestroy(stream);
    std::cout << "ROW_WEIGHT_BAND W8A8 CUDA PASS (" << lp::kTensorW8A8BandIdentity << ", e4m3 + int8, rows 17..512)\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
