#include "strix/lowprec/integer_projection.hpp"
#include <hip/hip_runtime.h>
#include "strix/levers.hpp"

#include "strix/hip/legacy_intrinsics.hpp"
#include "core/bf16_lm_head.hpp"
#include "core/fma_bf16_rows.hpp"
#include "core/lowprec_hip/gemm_q.hpp"
#include "strix/hip_check.hpp"
#include "strix/lowprec/reference.hpp"

#include "lowprec_tensor_projection_device.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {
namespace lp = strix::lowprec;
namespace backend = lp::hip_backend;
using strix::hip_check;

template <class T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) : count_(count) {
        if (count != 0U) hip_check(hipMalloc(&data_, count * sizeof(T)), "allocate fixture buffer");
    }
    explicit DeviceBuffer(std::span<const T> host) : DeviceBuffer(host.size()) {
        if (count_ != 0U) hip_check(hipMemcpy(data_, host.data(), count_ * sizeof(T), hipMemcpyHostToDevice), "upload fixture");
    }
    ~DeviceBuffer() { if (data_) (void)hipFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    [[nodiscard]] T* data() const { return data_; }
    [[nodiscard]] std::size_t size() const { return count_; }
    [[nodiscard]] std::vector<T> download() const {
        std::vector<T> host(count_);
        hip_check(hipMemcpy(host.data(), data_, count_ * sizeof(T), hipMemcpyDeviceToHost), "read back fixture");
        return host;
    }

private:
    T* data_ = nullptr;
    std::size_t count_;
};

struct DeviceMatrix {
    explicit DeviceMatrix(const lp::ReferenceMatrix& host)
        : codes(host.codes), scales(host.scales), outer(host.outer_scales),
          metadata(host.view().metadata ? std::span<const std::uint8_t>{host.metadata} : std::span<const std::uint8_t>{}),
          view(host.view()) {
        view.data = codes.data();
        view.scales = scales.data();
        view.outer_scales = outer.data();
        view.metadata = metadata.data();
    }

    DeviceBuffer<std::uint8_t> codes, scales;
    DeviceBuffer<float> outer;
    DeviceBuffer<std::uint8_t> metadata;
    lp::OperandView view;
};

std::vector<float> values(unsigned rows, unsigned inner, unsigned salt) {
    std::vector<float> result(std::size_t{rows} * inner);
    for (unsigned r = 0U; r < rows; ++r)
        for (unsigned k = 0U; k < inner; ++k) {
            const int code = static_cast<int>((r * 71U + k * 19U + r * k * 13U + salt) % 197U) - 98;
            result[std::size_t{r} * inner + k] = static_cast<float>(code) * (1.0F + static_cast<float>(r % 7U)) / 127.0F;
        }
    return result;
}

void pad(std::vector<std::uint8_t>& data, std::size_t& stride, std::size_t rows, unsigned padding) {
    if (stride == 0U) return;
    std::vector<std::uint8_t> pitched(rows * (stride + padding), 0xA5U);
    for (std::size_t row = 0U; row < rows; ++row)
        std::copy_n(data.data() + row * stride, stride, pitched.data() + row * (stride + padding));
    data.swap(pitched);
    stride += padding;
}

struct Stream {
    Stream() { hip_check(hipStreamCreateWithFlags(&handle, hipStreamNonBlocking), "create fixture stream"); }
    ~Stream() { (void)hipStreamDestroy(handle); }
    hipStream_t handle = nullptr;
};

template <class T>
void verify(const std::vector<T>& expected, const std::vector<T>& actual, unsigned rows, unsigned cols,
            std::size_t stride, bool float_tolerance) {
    for (std::size_t i = 0U; i < expected.size(); ++i) {
        bool equal = expected[i] == actual[i];
        if constexpr (std::is_same_v<T, float>) {
            const bool live = i / stride < rows && i % stride < cols;
            if (float_tolerance && live) {
                equal = std::isfinite(actual[i]) &&
                    std::fabs(expected[i] - actual[i]) <= 2e-4F * (1.0F + std::fabs(expected[i]));
            } else {
                equal = std::bit_cast<std::uint32_t>(expected[i]) == std::bit_cast<std::uint32_t>(actual[i]);
            }
        }
        if (!equal) {
            std::cerr << "output " << i / stride << ',' << i % stride << " expected " << expected[i]
                      << " got " << actual[i] << '\n';
            throw std::runtime_error("low-precision HIP output mismatch");
        }
    }
}

void w6_schedule_identity(hipStream_t stream) {
    namespace w6 = lp::w6;
    namespace body = backend::w6;
    constexpr unsigned columns = 131U, inner = 288U, pitch = 136U, max_rows = 64U;
    std::vector<std::uint16_t> weights, activations;
    for (const float v : values(columns, inner, 17U))
        weights.push_back(strix::weight::scalar_float::bf16_encode(v));
    for (const float v : values(max_rows, inner, 71U))
        activations.push_back(strix::weight::scalar_float::bf16_encode(v));
    std::vector<std::uint8_t> canonical(w6::storage_bytes(columns, inner));
    std::vector<std::uint8_t> tiled(w6::storage_bytes(w6::tiled_outputs(columns), inner));
    if (!strix::q6p::quantize_bf16_q6p32(weights, columns, inner, canonical) ||
        !w6::tile_rows(canonical, tiled, columns, inner))
        throw std::runtime_error("make W6 layout fixture");
    const DeviceBuffer<std::uint8_t> a{canonical}, b{tiled};
    const DeviceBuffer<std::uint16_t> x{activations};
    const std::vector<float> initial(std::size_t{max_rows + 1U} * pitch, -999.0F);
    DeviceBuffer<float> y0{initial}, y1{initial};
    DeviceBuffer<float> partial(std::size_t{max_rows} * columns * 3U);
    for (const unsigned rows : {1U, 15U, 16U, 17U, 32U, 33U, 64U}) {
        for (const unsigned splits : {1U, 3U}) {
            const auto project = [&](const std::uint8_t* image, float* out, bool is_tiled) {
                hip_check(body::project_packed({image, columns, inner, out, pitch, lp::TensorEpilogue::raw, 0.0F},
                    x.data(), rows, splits, lp::TensorWeight::w6_group32, {partial.data(), partial.size()},
                    stream, true, is_tiled), "launch W6 layout identity");
            };
            project(a.data(), y0.data(), false);
            project(b.data(), y1.data(), true);
            hip_check(hipStreamSynchronize(stream), "synchronize W6 layout identity");
            const auto base = y0.download(), candidate = y1.download();
            verify(base, candidate, rows, columns, pitch, false);
            for (std::size_t i = 0U; i < candidate.size(); ++i)
                if ((i / pitch >= rows || i % pitch >= columns) && candidate[i] != initial[i])
                    throw std::runtime_error("W6 layout wrote outside its destination");
        }
    }
    std::cout << "W6_LAYOUT_BITWISE PASS\n";
}

void w6_selector_identity(hipStream_t stream) {
    namespace w6 = lp::w6;
    namespace body = backend::w6;
    namespace q6p = strix::q6p;
    using Image = body::ResidentImage;
    constexpr unsigned columns = 515U, live = 513U, inner = 96U, max_rows = 64U;
    std::vector<std::uint16_t> weights;
    for (const float v : values(columns, inner, 17U))
        weights.push_back(strix::weight::scalar_float::bf16_encode(v));
    const DeviceBuffer<std::uint16_t> device_weights{weights};
    const std::span<const std::uint16_t> bf16(device_weights.data(), device_weights.size());
    const auto canonical = Image::from_device_bf16(bf16, columns, inner, stream);
    const auto panels = Image::from_device_bf16(bf16, columns, inner, stream, q6p::Kind::q6p32_tiled);
    if (!canonical || !panels) throw std::runtime_error("stage W6 selector from BF16");
    const auto repacked = Image::tile_device_q6p32(canonical->view(), stream);
    if (!repacked) throw std::runtime_error("stage W6 selector from canonical W6");

    std::vector<std::uint8_t> host_canonical(w6::storage_bytes(columns, inner));
    if (!q6p::quantize_bf16_q6p32(weights, columns, inner, host_canonical))
        throw std::runtime_error("pack W6 selector reference");
    std::vector<std::uint8_t> q8(std::size_t{columns} * (inner / 32U) * 34U);
    q6p::to_q8_0(host_canonical.data(), columns, inner, q8.data());
    const DeviceBuffer<std::uint8_t> device_q8{q8};
    const std::span<const std::uint8_t> q8_view(device_q8.data(), device_q8.size());
    const auto q8_canonical = Image::from_device_q8(q8_view, columns, inner, stream);
    const auto q8_panels = Image::from_device_q8(q8_view, columns, inner, stream, q6p::Kind::q6p32_tiled);
    if (!q8_canonical || !q8_panels) throw std::runtime_error("stage W6 selector from Q8");

    const DeviceBuffer<float> x{values(max_rows, inner, 71U)};
    DeviceBuffer<std::uint16_t> scratch(std::size_t{max_rows} * inner);
    const std::vector<float> initial(std::size_t{max_rows + 1U} * live, -999.0F);
    for (const unsigned rows : {1U, 8U, 16U, 17U, 32U, 33U, 64U}) {
        const auto project = [&](const Image& image) {
            DeviceBuffer<float> y{initial};
            const auto view = w6::output_prefix(image.view(), live, inner);
            const body::Projection projection{view, y.data(), true};
            hip_check(body::project(x.data(), rows, inner, {&projection, 1U}, {scratch.data(), scratch.size()}, stream),
                "launch W6 BF16 selector");
            hip_check(hipStreamSynchronize(stream), "synchronize W6 selector identity");
            auto result = y.download();
            const auto tail = std::span(result).subspan(std::size_t{rows} * live);
            if (!std::ranges::equal(tail, std::span(initial).subspan(std::size_t{rows} * live)))
                throw std::runtime_error("W6 selector wrote outside its destination");
            return result;
        };
        const auto base = project(*canonical);
        verify(base, project(*panels), rows, live, live, false);
        verify(base, project(*repacked), rows, live, live, false);
        verify(project(*q8_canonical), project(*q8_panels), rows, live, live, false);
    }
    std::cout << "W6_SELECTOR_LAYOUT_BITWISE PASS\n";
}

// Test arm of the TURBO register-B W6 kernel (the engine binds it through the profile lever only).
bool register_b_arm() {
    const char* value = ::strix::levers::raw("STRIX_W6_REGISTER_B");
    return value != nullptr && std::string_view(value) == "1";
}

// Register-B row bits across call heights on off-grid weights (random BF16 exponents, so the per-block scales are not
// powers of two and the register-B operand differs from the incumbent BF16(d x code) operand): the first 64 rows of a
// 65-row and a 130-row call equal a 64-row call, and repeating the 130-row call repeats its bits. A served round's
// height depends on request timing, so any height-dependent operand makes two identical runs disagree.
void w6_register_b_height_replay(hipStream_t stream) {
    namespace rp = lp::resident_projection;
    constexpr unsigned n = 1024U, k = 2304U, tall = 130U;
    std::vector<std::uint16_t> weights(std::size_t{n} * k);
    std::uint32_t state = 0x2b7e1516U;
    for (auto& bits : weights) {
        state = state * 1664525U + 1013904223U;
        bits = static_cast<std::uint16_t>(0x3800U | ((state >> 12U) & 0x87ffU));
    }
    const auto bytes = std::as_bytes(std::span(weights));
    const strix::weight::Slice source{strix::weight::memory_source(bytes), {0U, bytes.size()}};
    const auto image = rp::Image::load(lp::TensorWeight::w6_group32, rp::Device::current(), source, n, k, stream,
        false, lp::TensorSchedule::w6_tiled_attention, std::nullopt, false, lp::TensorActivationPolicy::by_rows, false,
        false, strix::weight::W6PostScale::off, true);
    if (!image->register_b_bound()) throw std::runtime_error("register-B did not bind");
    const auto input = values(tall, k, 29U);
    const DeviceBuffer<float> x{input}, y(std::size_t{tall} * n);
    rp::WorkspaceShape scratch;
    image->include_workspace(scratch, tall);
    rp::Workspace work(scratch);
    const auto run = [&](unsigned rows) {
        hip_check(image->project(x.data(), rows, y.data(), n, lp::TensorEpilogue::raw, work, stream), "register-B rows");
        std::vector<std::uint32_t> out(std::size_t{rows} * n);
        hip_check(hipStreamSynchronize(stream), "finish register-B rows");
        hip_check(hipMemcpy(out.data(), y.data(), out.size() * sizeof(float), hipMemcpyDeviceToHost), "read rows");
        return out;
    };
    const auto base = run(64U);
    const auto tall1 = run(tall), tall2 = run(tall), mid = run(65U);
    if (!std::equal(base.begin(), base.end(), tall1.begin()) || !std::equal(base.begin(), base.end(), mid.begin()))
        throw std::runtime_error("register-B row bits changed with the call height (64 vs 65/130 rows)");
    if (tall1 != tall2) throw std::runtime_error("register-B repeated call changed bits");
}

void w6_projection_bench(hipStream_t stream, lp::TensorSchedule override_schedule) {
    namespace rp = lp::resident_projection;
    namespace core = strix::core;
    struct Shape { const char* name; unsigned n, k; lp::TensorSchedule schedule; };
    using enum lp::TensorSchedule;
    constexpr Shape shapes[]{{"head", 200058U, 2304U, w6_decode}, {"q", 3072U, 2304U, attention},
        {"kv", 1024U, 2304U, attention}, {"relative", 384U, 2304U, attention},
        {"sink", 24U, 2304U, attention}, {"wo", 2304U, 3072U, w6_attention_output}};
    struct Event {
        hipEvent_t handle{};
        Event() { hip_check(hipEventCreate(&handle), "create projection event"); }
        ~Event() { (void)hipEventDestroy(handle); }
    };
    Event start, end;
    const auto sample = [&](const auto& operation) {
        constexpr unsigned repeat = 5U;
        hip_check(hipEventRecord(start.handle, stream), "start projection timing");
        for (unsigned i = 0U; i < repeat; ++i) operation();
        hip_check(hipEventRecord(end.handle, stream), "end projection timing");
        hip_check(hipEventSynchronize(end.handle), "wait for projection timing");
        float ms = 0.0F;
        hip_check(hipEventElapsedTime(&ms, start.handle, end.handle), "read projection timing");
        return ms / repeat;
    };
    // Cold-weight arm: one call after overwriting a buffer larger than every GPU cache level (L2 + MALL), so the
    // weights stream from DRAM as in a decode step that walks all layers; the flush is outside the timed range.
    const DeviceBuffer<std::uint8_t> flush(std::size_t{256} << 20U);
    const auto cold = [&](const auto& operation) {
        constexpr unsigned repeat = 5U;
        float total = 0.0F;
        for (unsigned i = 0U; i < repeat; ++i) {
            hip_check(hipMemsetAsync(flush.data(), static_cast<int>(i), flush.size(), stream), "flush caches");
            hip_check(hipEventRecord(start.handle, stream), "start cold timing");
            operation();
            hip_check(hipEventRecord(end.handle, stream), "end cold timing");
            hip_check(hipEventSynchronize(end.handle), "wait for cold timing");
            float ms = 0.0F;
            hip_check(hipEventElapsedTime(&ms, start.handle, end.handle), "read cold timing");
            total += ms;
        }
        return total / repeat;
    };
    constexpr unsigned max_rows = 64U;
    for (const auto& shape : shapes) {
        const auto [name, n, k, schedule] = shape;
        const bool head = schedule == w6_decode;
        if (head && override_schedule != incumbent) continue;
        const auto selected = override_schedule == incumbent ? schedule : override_schedule;
        constexpr float cap = 30.0F;
        std::vector<std::uint16_t> weights(std::size_t{n} * k);
        std::uint32_t state = 0xf5962a40U;
        for (auto& bits : weights) {
            state = state * 1664525U + 1013904223U;
            bits = static_cast<std::uint16_t>(0x3c00U | ((state >> 16U) & 0x80ffU));
        }
        const auto bytes = std::as_bytes(std::span(weights));
        const strix::weight::Slice source{strix::weight::memory_source(bytes), {0U, bytes.size()}};
        const auto image = rp::Image::load(lp::TensorWeight::w6_group32, rp::Device::current(), source, n, k, stream,
            false, selected, std::nullopt, !head && override_schedule == incumbent, lp::TensorActivationPolicy::by_rows,
            false, false, strix::weight::W6PostScale::off,
            selected == lp::TensorSchedule::w6_tiled_attention && register_b_arm());
        const DeviceBuffer<std::uint16_t> bf16{weights};
        const auto input = values(max_rows, k, 17U);
        const DeviceBuffer<float> x{input}, y(std::size_t{max_rows} * n);
        rp::WorkspaceShape scratch;
        image->include_workspace(scratch, max_rows);
        rp::Workspace work(scratch);
        for (const unsigned rows : {1U, 2U, 4U, 8U, 16U, 32U, 64U}) {
            const core::Bf16RowProjection projection{bf16.data(), n, y.data()};
            const auto plain = [&] {
                const auto launch = [&](std::span<const core::Bf16RowProjection> list) {
                    return core::fma_rows::enqueue_bf16_rows(x.data(), k, rows, list, n, stream);
                };
                const auto status = head ? core::enqueue_bf16_softcap_head(rows, projection, cap, stream, launch)
                                         : launch({&projection, 1U});
                hip_check(status, "BF16 projection bench");
            };
            const auto packed = [&] {
                const auto tail = head ? lp::TensorEpilogue::bf16_softcap : lp::TensorEpilogue::raw;
                hip_check(image->project(x.data(), rows, y.data(), n, tail, work, stream, cap), "W6 projection bench");
            };
            plain();
            packed();
            // W6 output digest (A/B of schedules).
            std::vector<std::uint32_t> out(std::size_t{rows} * n);
            hip_check(hipStreamSynchronize(stream), "finish W6 projection");
            hip_check(hipMemcpy(out.data(), y.data(), out.size() * sizeof(float), hipMemcpyDeviceToHost), "read W6 output");
            std::uint64_t digest = 1469598103934665603ULL;
            if (const char* dump = ::strix::levers::raw("STRIX_W6_DUMP")) {
                // Raw FP32 outputs for an offline A/B of operand classes (e.g. STRIX_W6_REGISTER_B vs incumbent).
                const auto path = std::string(dump) + "/" + name + "_r" + std::to_string(rows) + ".f32";
                if (std::FILE* file = std::fopen(path.c_str(), "wb")) {
                    (void)std::fwrite(out.data(), sizeof(float), out.size(), file);
                    (void)std::fclose(file);
                }
            }
            for (const auto bits : out) digest = (digest ^ bits) * 1099511628211ULL;
            // Warm both paths at this height first (clock ramp after the previous shape's cold arm and image load).
            for (unsigned i = 0U; i < 20U; ++i) {
                plain();
                packed();
            }
            const float a = sample(plain), b = sample(packed), b2 = sample(packed), a2 = sample(plain);
            const float a_cold = cold(plain), b_cold = cold(packed);
            const auto layout = image->matrix().storage.name;
            std::cout << "W6_PROJECTION " << name << " rows=" << rows << " layout=" << layout
                      << " splits=" << image->splits(rows)
                      << " bf16_ms=" << a << ',' << a2 << " w6_ms=" << b << ',' << b2
                      << " cold_bf16_ms=" << a_cold << " cold_w6_ms=" << b_cold
                      << " ratio=" << (b + b2) / (a + a2) << " digest=" << std::hex << digest << std::dec << '\n';
        }
    }
}

template <class T>
void run_case(lp::GemmQContract contract, lp::MatrixClass matrix, lp::Body body,
              unsigned rows, unsigned cols, unsigned inner, hipStream_t stream, bool pitched = false) {
    auto a = lp::pack_reference(contract.a, values(rows, inner, 71U), rows, inner);
    auto b = lp::pack_reference(contract.b, values(cols, inner, 17U), cols, inner);
    if (contract.accumulate == lp::Accumulate::i32) {
        // Include the signed code endpoints absent from the symmetric packer.
        if (contract.a.format == lp::Format::int4) a.codes[0] = b.codes[0] = 0x78U;
        else a.codes[0] = b.codes[0] = 0x80U;
    }
    if (pitched) {
        pad(a.codes, a.code_stride, rows, 3U);
        pad(b.codes, b.code_stride, cols, 5U);
        pad(a.scales, a.scale_stride, rows, 9U);
        pad(b.scales, b.scale_stride, cols, 7U);
    }
    const DeviceMatrix d_a(a), d_b(b);
    const std::size_t stride = cols + 3U;
    constexpr T canary = static_cast<T>(31337);
    const std::vector<T> initial((rows + 1U) * stride, canary);
    auto expected = initial;
    DeviceBuffer<T> out{std::span<const T>{initial}};
    const lp::GemmQArgs gpu{d_a.view, d_b.view, {out.data(), stride * sizeof(T)}, rows, cols, inner};
    auto host = lp::GemmQArgs{a.view(), b.view(), {expected.data(), stride * sizeof(T)}, rows, cols, inner};

    const lp::Resolution<lp::GemmQContract> resolved{{contract, "device-fixture", matrix, lp::Tier::fast}, body};
    const bool fallback = body == lp::Body::dequant_bf16;
    if (fallback) {
        if (backend::launch_gemm_q(resolved, gpu, stream) != hipErrorInvalidValue)
            throw std::runtime_error("BF16 fallback accepted missing workspace");
        verify(initial, out.download(), rows, cols, stride, false);
        constexpr lp::Operand bf16{lp::Format::bf16};
        const auto qa = lp::pack_reference(bf16, lp::unpack_reference(contract.a, a.view(), rows, inner), rows, inner);
        const auto qb = lp::pack_reference(bf16, lp::unpack_reference(contract.b, b.view(), cols, inner), cols, inner);
        host.a = qa.view();
        host.b = qb.view();
        lp::gemm_q_reference({bf16, bf16, lp::Accumulate::fp32, lp::Rounding::none, contract.output}, host);
    } else {
        lp::gemm_q_reference(contract, host);
    }

    const DeviceBuffer<std::uint16_t> scratch(fallback ? backend::bf16_workspace_elements(rows, cols, inner) : 0U);
    hip_check(backend::launch_gemm_q(resolved, gpu, stream, {scratch.data(), scratch.size()}), "launch low-precision GEMM");
    hip_check(hipStreamSynchronize(stream), "complete low-precision GEMM");
    verify(expected, out.download(), rows, cols, stride, fallback);
}

}  // namespace

int main(int argc, char** argv) try {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) return 77;
    int device = 0;
    hip_check(hipGetDevice(&device), "get fixture device");
    hipDeviceProp_t properties{};
    hip_check(hipGetDeviceProperties(&properties, device), "read fixture device properties");
    if (strix::hip::arch::base_name(properties.gcnArchName) != "gfx1151" || properties.warpSize != 32) return 77;
    const Stream stream;
    if (argc > 1) {
        const std::string_view mode(argv[1]);
        if (mode == "--projection-bench" && argc == 3) {
            strix::test::projection_bench(argv[2], stream.handle);
            return 0;
        }
        if (mode == "--w6-register-b") {
            // TURBO register-B arm (ctest sets STRIX_W6_REGISTER_B=1): value contract and row-bit replay across
            // heights 1..65 and repeated calls (served-round height must not change a row's bits).
            if (!register_b_arm()) throw std::runtime_error("--w6-register-b needs STRIX_W6_REGISTER_B=1");
            for (const unsigned k : {1152U, 2304U})
                strix::test::tensor_projection_fixture(lp::TensorWeight::w6_group32, stream.handle, false,
                                                       lp::TensorSchedule::w6_tiled_attention, k);
            w6_register_b_height_replay(stream.handle);
            std::cout << "TENSOR_PROJECTION W6 REGISTER-B HEIGHT REPLAY HIP PASS\n";
            return 0;
        }
        if (mode == "--w6-layout-identity") {
            w6_schedule_identity(stream.handle);
            w6_selector_identity(stream.handle);
            return 0;
        }
        if (mode == "--w6-projection-bench") {
            using enum lp::TensorSchedule;
            const std::string_view schedule = argc == 3 ? argv[2] : "incumbent";
            if (argc > 3 || (schedule != "incumbent" && schedule != "tiled-attention" && schedule != "draft-split-k4"))
                throw std::invalid_argument("expected --w6-projection-bench [tiled-attention|draft-split-k4]");
            const auto selected = schedule == "tiled-attention" ? w6_tiled_attention :
                schedule == "draft-split-k4" ? w6_draft_split_k4 : incumbent;
            w6_projection_bench(stream.handle, selected);
            return 0;
        }
        if (mode != "--packed-head" && mode != "--packed-head-bench")
            throw std::invalid_argument("expected --packed-head, --packed-head-bench, --w6-layout-identity, --w6-projection-bench or --projection-bench smoke|ab|ba");
        strix::test::packed_head_fixture(lp::TensorWeight::w6_group32, stream.handle, mode == "--packed-head-bench");
        return 0;
    }
    strix::test::resident_projection_composition_fixture(stream.handle);
    std::cout << "TENSOR_PROJECTION RESIDENT W8 COMPOSITION HIP PASS\n";
    strix::test::tensor_projection_fixture(lp::TensorWeight::w6_group32, stream.handle, false,
                                           lp::TensorSchedule::w6_attention_output, 1152U, true);
    strix::test::tensor_projection_fixture(lp::TensorWeight::w6_group32, stream.handle, false,
                                           lp::TensorSchedule::w6_attention_output, 1184U, true);
    strix::test::tensor_projection_fixture(lp::TensorWeight::e4m3_row, stream.handle, false,
                                           lp::TensorSchedule::attention, 1152U, true);
    strix::test::tensor_projection_fixture(lp::TensorWeight::w6_group32, stream.handle, false,
                                           lp::TensorSchedule::w6_tiled_attention, 1152U);
    strix::test::tensor_projection_fixture(lp::TensorWeight::w6_group32, stream.handle, false,
                                           lp::TensorSchedule::w6_draft_split_k4, 1152U);
    strix::test::tensor_projection_fixture(lp::TensorWeight::w6_group32, stream.handle, false,
                                           lp::TensorSchedule::w6_draft_split_k4, 1184U);
    std::cout << "TENSOR_PROJECTION W6 TILED ATTENTION AND DRAFT SPLIT-K4 HIP PASS\n";
    std::cout << "TENSOR_PROJECTION ATTENTION CANDIDATE HIP PASS\n";
    strix::test::tensor_projection_fixture(lp::TensorWeight::w6_group32, stream.handle);
    strix::test::tensor_projection_fixture(lp::TensorWeight::w6_group32, stream.handle, false,
                                           lp::TensorSchedule::w6_attention_output);
    strix::test::tensor_projection_fixture(lp::TensorWeight::w6_group32, stream.handle, false,
                                           lp::TensorSchedule::w6_attention_output, 1184U);
    strix::test::tensor_projection_fixture(lp::TensorWeight::w8_group32, stream.handle);
    strix::test::tensor_projection_fixture(lp::TensorWeight::int8_row, stream.handle);
    strix::test::tensor_projection_fixture(lp::TensorWeight::int8_row, stream.handle, true);
    strix::test::tensor_projection_fixture(lp::TensorWeight::e4m3_row, stream.handle);
    strix::test::tensor_projection_fixture(lp::TensorWeight::e4m3_row, stream.handle, false,
                                           lp::TensorSchedule::incumbent, 256U);
    std::cout << "TENSOR_PROJECTION HIP PASS\n";


    using lp::Accumulate;
    using lp::Format;
    using lp::ScaleEncoding;
    using lp::ScaleGranularity;
    for (const auto format : {Format::int8, Format::int4}) {
        const auto matrix = format == Format::int8 ? lp::MatrixClass::iu8 : lp::MatrixClass::iu4;
        const lp::Operand row{format, {ScaleGranularity::row, ScaleEncoding::fp32}};
        const lp::Operand a{format, {ScaleGranularity::group, ScaleEncoding::fp32, 32U}};
        const lp::Operand b{format, {ScaleGranularity::group, ScaleEncoding::fp16, 48U}};
        run_case<float>({row, b, Accumulate::i32_then_fp32}, matrix, lp::Body::native, 1U, 33U, 96U, stream.handle);
        run_case<float>({a, b, Accumulate::i32_then_fp32}, matrix, lp::Body::native, 65U, 67U, 79U, stream.handle, true);
        run_case<std::int32_t>({a, b, Accumulate::i32, lp::Rounding::none, Format::int32}, matrix,
                               lp::Body::native, 7U, 15U, 65U, stream.handle, true);
        run_case<std::uint16_t>({a, b, Accumulate::i32_then_fp32, lp::Rounding::none, Format::bf16}, matrix,
                                lp::Body::native, 19U, 23U, 64U, stream.handle);
    }

    const auto mixed = lp::integer_projection_route(lp::capabilities(lp::Device::gfx1151), lp::Tier::fast,
                                                     lp::IntegerProjection::w4a8);
    run_case<float>(mixed.candidate.contract, mixed.candidate.matrix, mixed.body, 1U, 33U, 96U, stream.handle);
    run_case<float>(mixed.candidate.contract, mixed.candidate.matrix, mixed.body, 65U, 67U, 79U, stream.handle, true);

    const lp::Operand fp8{Format::fp8_e4m3, {ScaleGranularity::row, ScaleEncoding::fp32}};
    const lp::Operand a8{Format::int8, {ScaleGranularity::group, ScaleEncoding::fp32, 32U}};
    run_case<float>({fp8, fp8}, lp::MatrixClass::fp8_e4m3, lp::Body::dequant_bf16, 3U, 17U, 37U, stream.handle, true);
    run_case<float>({{Format::bf16}, {Format::nvfp4}}, lp::MatrixClass::nvfp4,
                    lp::Body::dequant_bf16, 33U, 129U, 64U, stream.handle);
    run_case<float>({{Format::fp16}, {Format::sp4}}, lp::MatrixClass::none,
                    lp::Body::dequant_bf16, 2U, 9U, lp::format_info(Format::sp4).block_elements, stream.handle);
    run_case<float>({a8, {Format::q4k_a8}, Accumulate::i32_then_fp32}, lp::MatrixClass::iu8,
                    lp::Body::dequant_bf16, 2U, 5U, lp::format_info(Format::q4k_a8).block_elements, stream.handle);
    std::cout << "low-precision HIP GEMM fixtures passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "low-precision HIP GEMM fixture failed: " << error.what() << '\n';
    return 1;
}
