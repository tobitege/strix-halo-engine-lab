#include "core/hip_weight_uploader.hpp"
#include "hip/weight/arch/gfx1151_q4_texture.hpp"
#include "moe_core/grouped_microscaled.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

using strix::hip_check;
namespace core = strix::core;
namespace decode = core::weight_decode;
namespace moe = strix::moe_core::grouped_microscaled;

template <class T>
class DeviceBuffer {
    T* data_{};

public:
    explicit DeviceBuffer(std::size_t n) { hip_check(hipMalloc(&data_, n * sizeof(T)), "allocate"); }
    ~DeviceBuffer() { (void)hipFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* get() const { return data_; }
    void upload(std::span<const T> data) const {
        hip_check(hipMemcpy(data_, data.data(), data.size_bytes(), hipMemcpyHostToDevice), "upload");
    }
    void download(std::span<T> data) const {
        hip_check(hipStreamSynchronize(nullptr), "wait for output");
        hip_check(hipMemcpy(data.data(), data_, data.size_bytes(), hipMemcpyDeviceToHost), "download");
    }
};

class Event {
    hipEvent_t event_{};

public:
    Event() { hip_check(hipEventCreate(&event_), "create timer"); }
    ~Event() { (void)hipEventDestroy(event_); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;

    void record() const { hip_check(hipEventRecord(event_, nullptr), "record timer"); }
    float elapsed(const Event& start) const {
        hip_check(hipEventSynchronize(event_), "wait timer");
        float ms = 0.0F;
        hip_check(hipEventElapsedTime(&ms, start.event_, event_), "read timer");
        return ms;
    }
};

template <class Launch>
float measure(Launch launch, unsigned repeats) {
    Event start, stop;
    start.record();
    for (unsigned i = 0; i < repeats; ++i) launch();
    stop.record();
    return stop.elapsed(start) / static_cast<float>(repeats);
}

template <decode::Q4Source Source>
__global__ void q4_decode(decode::Q4TextureLayout layout, const std::uint8_t* packed, const std::uint32_t* image,
                          hipTextureObject_t texture, float* output) {
    using Storage = decode::Q4TextureLayout::Storage;
    using Chunk = decode::Chunk<decode::Format::q4_g64, false, decode::HalfScale::hardware, Source>;
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned chunks_per_row = layout.inputs / 16U;
    const unsigned row = index / chunks_per_row;
    if (row >= layout.rows) return;
    const unsigned k = (index % chunks_per_row) * 16U;
    const auto* p = packed + std::size_t{row} * (layout.inputs / Storage::elements) * Storage::bytes;
    const auto chunk = [&] {
        if constexpr (Source == decode::Q4Source::packed_alu) return Chunk(p, k);
        else return Chunk(p, k, layout, row, image, texture);
    }();
#pragma unroll
    for (unsigned i = 0; i < 16U; ++i) output[std::size_t{index} * 16U + i] = chunk.at(i);
}

void q4_bench(bool check_only) {
    using Source = decode::Q4Source;
    using Storage = decode::Q4TextureLayout::Storage;
    const decode::Q4TextureLayout layout{4096U, check_only ? 32U : 4096U};
    const auto values = std::size_t{layout.rows} * layout.inputs;
    std::vector<std::uint8_t> packed(layout.rows * layout.packed_row_bytes());
    constexpr std::array<std::uint16_t, 8> scales{0x3c00U, 0xbc00U, 0U, 0x8000U, 1U, 0x8001U, 0x7bffU, 0x3555U};
    for (std::size_t b = 0; b < packed.size() / Storage::bytes; ++b) {
        auto* block = packed.data() + b * Storage::bytes;
        for (unsigned i = 0; i < Storage::low_bytes; ++i)
            block[i] = static_cast<std::uint8_t>(i * 11U + b * 89U + b / 17U);
        for (unsigned j = 0; j < Storage::groups; ++j) {
            const auto h = scales[(b + j) % scales.size()];
            block[Storage::scale_offset + 2U * j] = static_cast<std::uint8_t>(h);
            block[Storage::scale_offset + 2U * j + 1U] = static_cast<std::uint8_t>(h >> 8U);
        }
    }
    std::vector<std::uint32_t> image(layout.words());
    if (!decode::pack_q4_texture(layout, packed, image)) throw std::runtime_error("Q4 image packing");
    DeviceBuffer<std::uint8_t> d_packed(packed.size());
    DeviceBuffer<std::uint32_t> d_image(image.size());
    DeviceBuffer<float> output(values);
    d_packed.upload(packed);
    d_image.upload(image);
    const auto setup_start = std::chrono::steady_clock::now();
    const decode::HipQ4Texture texture(layout, image);
    const auto setup_end = std::chrono::steady_clock::now();
    const auto setup_ms = std::chrono::duration<double, std::milli>(setup_end - setup_start).count();
    const auto launch = [&]<Source S>() {
        constexpr unsigned threads = 256U;
        const auto grid = static_cast<unsigned>((values / 16U + threads - 1U) / threads);
        q4_decode<S><<<grid, threads>>>(layout, d_packed.get(), d_image.get(), texture.get(), output.get());
        hip_check(hipGetLastError(), "Q4 decode");
    };
    const auto alu = [&] { launch.template operator()<Source::packed_alu>(); };
    const auto global = [&] { launch.template operator()<Source::expanded_global>(); };
    const auto sampler = [&] { launch.template operator()<Source::expanded_texture>(); };
    std::vector<float> reference(values), candidate(values);
    alu();
    output.download(reference);
    const auto check = [&](auto arm) {
        arm();
        output.download(candidate);
        if (std::memcmp(reference.data(), candidate.data(), values * sizeof(float)) != 0)
            throw std::runtime_error("Q4 float bits differ");
    };
    check(global);
    check(sampler);
    std::printf("Q4 identity=PASS values=%zu texture_setup_ms=%.3f\n", values, setup_ms);
    if (!check_only) {
        for (unsigned i = 0; i < 6U; ++i) {
            const bool forward = i % 2U == 0U;
            const float first = forward ? measure(alu, 24U) : measure(sampler, 24U);
            const float g = measure(global, 24U);
            const float last = forward ? measure(sampler, 24U) : measure(alu, 24U);
            const float a = forward ? first : last;
            const float t = forward ? last : first;
            std::printf("Q4 trial=%u alu_ms=%.4f global_ms=%.4f texture_ms=%.4f\n", i + 1U, a, g, t);
        }
    }
}

void copy_bench(bool check_only) {
    constexpr unsigned tickets = 8U;
    const std::size_t bytes = std::size_t{1} << (check_only ? 20U : 24U);
    const std::size_t total = bytes * tickets;
    std::uint8_t* raw{};
    hip_check(hipHostMalloc(&raw, total), "copy pinned staging");
    const auto release = [](std::uint8_t* ptr) { (void)hipHostFree(ptr); };
    const std::unique_ptr<std::uint8_t, decltype(release)> host(raw, release);
    for (unsigned i = 0; i < tickets; ++i)
        std::memset(raw + i * bytes, static_cast<int>(0x31U + i), bytes);
    DeviceBuffer<std::uint8_t> device(total);
    core::HipWeightUploader single(false), candidate(true);
    const auto submit = [&](core::HipWeightUploader& uploader, bool overlap) {
        std::array<core::WeightUploader::Token, tickets> tokens{};
        for (unsigned i = 0; i < tickets; ++i) {
            const core::WeightUploader::Copy copy{device.get() + (overlap ? 0U : i * bytes), i * bytes, bytes};
            tokens[i] = uploader.submit(raw, &copy, 1);
        }
        for (auto token : tokens) {
            uploader.wait(token);
            uploader.retire(token);
        }
        uploader.drain();
    };
    if (candidate.queues() != core::WeightCopyQueues::dual) {
        std::puts("COPY identity=SKIP reason=dual_queue_not_admitted");
        return;
    }
    std::vector<std::uint8_t> result(total);
    for (auto* uploader : {&single, &candidate}) {
        submit(*uploader, false);
        device.download(result);
        if (std::memcmp(result.data(), raw, total) != 0) throw std::runtime_error("copy payload differs");
        submit(*uploader, true);
        device.download(result);
        if (std::memcmp(result.data(), raw + (tickets - 1U) * bytes, bytes) != 0)
            throw std::runtime_error("out of order overlapping weight uploads");
    }
    std::printf("COPY identity=PASS queues=1,2 bytes=%zu overlap=PASS\n", total);
    if (check_only) return;
    for (unsigned i = 0; i < 6U; ++i) {
        const auto time = [&](core::HipWeightUploader& uploader) {
            const auto start = std::chrono::steady_clock::now();
            submit(uploader, false);
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        };
        const auto single_ms = time(single);
        const auto dual_ms = time(candidate);
        std::printf("COPY trial=%u single_ms=%.4f dual_ms=%.4f\n", i + 1U, single_ms, dual_ms);
    }
}

__global__ void publish_count(unsigned* count, unsigned* failure, unsigned live, unsigned status) {
    *count = live;
    *failure = status;
}

void moe_bench(bool check_only, unsigned compute_units) {
    constexpr auto format = moe::packed::MatrixFormat::nvfp4;
    constexpr unsigned k = 128U, n = 512U, rows = 33U, capacity = 128U;
    constexpr unsigned slices = 2U;
    const unsigned grid_tiles = core::bounded_tile_grid(capacity, n / moe::gemm::kBN, slices, 4U * compute_units);
    if (grid_tiles >= capacity) throw std::runtime_error("no compact grid for the MoE fixture");
    DeviceBuffer<std::uint8_t> codes(n * k / 2U), scales(n * k / 16U);
    codes.upload(std::vector<std::uint8_t>(n * k / 2U, 0x22U));
    scales.upload(std::vector<std::uint8_t>(n * k / 16U, 0x38U));
    DeviceBuffer<std::uint16_t> input(rows * k);
    input.upload(std::vector<std::uint16_t>(rows * k, 0x3f80U));
    constexpr std::size_t words = std::size_t{capacity} * rows * n;
    DeviceBuffer<float> output(words);
    DeviceBuffer<moe::TileRows> descriptors(capacity);
    DeviceBuffer<unsigned> plan(2U);
    std::vector<moe::TileRows> tiles(capacity);
    for (unsigned t = 0; t < capacity; ++t) {
        const moe::packed::PackedMatrix weight{codes.get(), scales.get(), n, k, 1.0F + static_cast<float>(t) / 128.0F};
        tiles[t] = {weight, input.get(), output.get() + std::size_t{t} * rows * n, k, n, t % 2U == 0U ? rows : 1U};
    }
    descriptors.upload(tiles);
    moe::Args op{};
    op.tiles = descriptors.get();
    op.count = capacity;
    op.inputs = k;
    op.outputs = n;
    op.tile_count = plan.get();
    op.failure = plan.get() + 1U;
    op.max_tile_rows = rows;
    op.schedule = moe::Schedule::narrow;
    const auto launch = [&](unsigned grid) {
        hip_check((moe::gemm::gemm_packed_bf16<moe::TileBinding<format>, moe::NarrowSchedule, true>(
                      op, k, n, capacity, nullptr, slices, grid)), "grouped expert launch");
    };

    std::vector<float> reference(words), candidate(words);
    constexpr unsigned sentinel = 0xfefefefeU;
    for (unsigned live : {0U, 1U, grid_tiles + 1U, capacity, capacity + 1U}) {
        for (unsigned status : {0U, 1U}) {
            publish_count<<<1, 1>>>(plan.get(), plan.get() + 1U, live, status);
            hip_check(hipGetLastError(), "publish device count");
            hip_check(hipMemsetAsync(output.get(), 0xfe, words * sizeof(float), nullptr), "clear reference");
            launch(0U);
            output.download(reference);
            hip_check(hipMemsetAsync(output.get(), 0xfe, words * sizeof(float), nullptr), "clear candidate");
            launch(grid_tiles);
            output.download(candidate);
            if (std::memcmp(reference.data(), candidate.data(), words * sizeof(float)) != 0)
                throw std::runtime_error("MoE output bits differ");
            for (unsigned t = 0; t < capacity; ++t) {
                const std::size_t offset = std::size_t{t} * rows * n;
                for (unsigned r = 0; r < rows; ++r) {
                    const bool wrote = std::bit_cast<unsigned>(candidate[offset + r * n]) != sentinel;
                    if (wrote != (status == 0U && t < live && r < tiles[t].rows))
                        throw std::runtime_error("MoE wrote wrong tile or row");
                }
            }
        }
    }
    std::printf("MOE identity=PASS grid_z=%u,%u capacity=%u\n", capacity, grid_tiles, capacity);
    if (check_only) return;
    for (unsigned live : {4U, grid_tiles, capacity}) {
        publish_count<<<1, 1>>>(plan.get(), plan.get() + 1U, live, 0U);
        hip_check(hipGetLastError(), "publish timing count");
        for (unsigned i = 0; i < 6U; ++i) {
            const auto full = measure([&] { launch(0U); }, 12U);
            const auto compact = measure([&] { launch(grid_tiles); }, 12U);
            std::printf("MOE live=%u trial=%u full_ms=%.4f compact_ms=%.4f\n", live, i + 1U, full, compact);
        }
    }
}

int main(int argc, char** argv) {
    try {
        const std::string_view mode = argc >= 2 ? argv[1] : "all";
        const bool check_only = argc == 3 && std::string_view(argv[2]) == "--check-only";
        if ((mode != "all" && mode != "q4" && mode != "copy" && mode != "moe") || (argc > 2 && !check_only))
            throw std::invalid_argument("usage: hip-hw-bench [all|q4|copy|moe] [--check-only]");
        int ordinal = 0;
        hip_check(hipGetDevice(&ordinal), "current device");
        hipDeviceProp_t device{};
        hip_check(hipGetDeviceProperties(&device, ordinal), "device properties");
        if (strix::hip::arch::target_from_name(device.gcnArchName) != strix::hip::arch::Target::Gfx1151)
            throw std::runtime_error("fixture requires gfx1151");
        std::printf("DEVICE name=%s arch=%s compute_units=%d async_engines=%d\n",
                    device.name, device.gcnArchName, device.multiProcessorCount, device.asyncEngineCount);
        if (mode == "q4" || mode == "all") q4_bench(check_only);
        if (mode == "copy" || mode == "all") copy_bench(check_only);
        if (mode == "moe" || mode == "all") moe_bench(check_only, static_cast<unsigned>(device.multiProcessorCount));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "HIP hardware benchmark FAILED: %s\n", error.what());
        return 1;
    }
}
