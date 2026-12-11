// Device fixture of the block-tiled paged KV kernels (src/attn_core/paged_kv_block_tiled.hpp): append_kernel,
// gather_kernel and seal_index_kernel against the host reference of the same header, for the three forms
// (kv-bf16-block64-v1, kv-f16v-block64-v1, kv-int8-block64-v1), through interleaved (non-contiguous) page tables of two
// slots at the Qwen4 sparse-attention shape, with rows from 1e-6 to 1e7 in amplitude (the range where the int8 scale
// statement is compared). The device arena must equal the host arena byte for byte, the gathered reader values bit for
// bit, and the status words must agree. No model, no timing.
// Prints one PASS / FAIL line; exit 0 only on PASS (exit 77: no device (ctest skip); exit 2: runtime error).
#include "attn_core/paged_kv_block_tiled.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

namespace pkv = strix::session::paged_kv;
namespace bt = strix::attn_core::paged_kv_block_tiled;
using pkv::LayoutKind;

int g_failures = 0;

void hok(hipError_t error, const char* what) {
    if (error == hipSuccess) return;
    std::fprintf(stderr, "hip_paged_kv_block_tiled_tests: %s: %s\n", what, hipGetErrorString(error));
    std::exit(2);
}
void check(bool condition, const char* what, const char* form) {
    if (condition) return;
    ++g_failures;
    std::fprintf(stderr, "FAIL %s: %s\n", form, what);
}

template <class T> struct DeviceBuffer {
    T* data = nullptr;
    std::size_t count = 0;
    explicit DeviceBuffer(std::size_t n) : count(n) { hok(hipMalloc(&data, n * sizeof(T)), "hipMalloc"); }
    explicit DeviceBuffer(const std::vector<T>& host) : DeviceBuffer(host.size()) {
        hok(hipMemcpy(data, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice), "upload");
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { static_cast<void>(hipFree(data)); }
    std::vector<T> download() const {
        std::vector<T> host(count);
        hok(hipMemcpy(host.data(), data, count * sizeof(T), hipMemcpyDeviceToHost), "download");
        return host;
    }
};

template <LayoutKind Kind>
void run(const char* form, std::uint32_t seed) {
    constexpr pkv::Geometry geometry{10U, 2U, 256U, 128U};
    constexpr std::uint32_t kPages = 12U, kSlots = 2U;
    const auto layout = pkv::make_layout(Kind, geometry);
    pkv::PagedKvIndexPool pool(pkv::PoolConfig{layout, kPages, kSlots});
    std::vector<std::uint8_t> host_arena(std::size_t{kPages} * layout.page_bytes, std::uint8_t{0x5aU});
    DeviceBuffer<std::uint8_t> device_arena(host_arena);
    std::mt19937 random(seed);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    pool.open(0U);
    pool.open(1U);
    unsigned host_status = 0U;
    DeviceBuffer<unsigned> device_status(std::vector<unsigned>(1U, 0U));
    const std::size_t row_elements = std::size_t{geometry.kv_heads} * geometry.head_dim;

    for (std::uint32_t step = 0; step < 14U; ++step) {
        const std::uint32_t slot = step % kSlots, rows = 1U + static_cast<std::uint32_t>(random() % 70U);
        const std::uint32_t first = pool.length(slot);
        if (!pool.append(slot, rows)) break;
        // The table of a slot may have moved: upload the current one for this launch.
        const auto table = pool.page_table(slot);
        DeviceBuffer<std::uint32_t> device_table(std::vector<std::uint32_t>(table.begin(), table.end()));
        const auto sealable = pool.seal_pending(slot);
        for (std::uint32_t layer = 0; layer < geometry.layers; layer += 3U) {
            std::vector<std::uint16_t> k(rows * row_elements), v(rows * row_elements);
            // Row amplitudes by step: 1, and the small (1e-6, 2e-5) and large (1e7) ends where the int8 FP32 scale
            // (amax / 127) is far outside the binary16 range. K and V take different amplitudes in a step.
            constexpr float kAmplitude[5] = {1.0F, 2.0e-5F, 1.0e7F, 1.0F, 1.0e-6F};
            const float k_amplitude = kAmplitude[(step + 2U) % 5U], v_amplitude = kAmplitude[step % 5U];
            for (auto& x : k) x = strix::numeric::bf16_bits::float_to_bf16(normal(random) * k_amplitude);
            for (auto& x : v) x = strix::numeric::bf16_bits::float_to_bf16(normal(random) * v_amplitude);
            if (step == 9U && layer == 0U) v[3] = strix::numeric::bf16_bits::float_to_bf16(std::numeric_limits<float>::infinity());
            const bt::LayerView host_view{host_arena.data(), table.data(), layout, layer};
            const bt::LayerView device_view{device_arena.data, device_table.data, layout, layer};
            host_status |= bt::append_rows_reference<Kind>(host_view, first, rows, k.data(), v.data());
            DeviceBuffer<std::uint16_t> dk(k), dv(v);
            bt::AppendArgs append;
            append.view = device_view;
            append.k = dk.data;
            append.v = dv.data;
            append.status = device_status.data;
            append.first = first;
            append.rows = rows;
            hok(bt::enqueue_append<Kind>(append, nullptr), "append launch");
            // Sealed keys of the blocks that completed (any bits: the trailer stores what the indexer pool hands it).
            std::vector<std::uint16_t> keys(std::size_t{sealable.count()} * geometry.index_elements);
            for (auto& key : keys) key = static_cast<std::uint16_t>(random());
            bt::seal_index_reference(host_view, sealable, keys.data());
            if (sealable.count() != 0U) {
                DeviceBuffer<std::uint16_t> device_keys(keys);
                bt::SealArgs seal;
                seal.view = device_view;
                seal.keys = device_keys.data;
                seal.first_block = sealable.first;
                seal.blocks = sealable.count();
                hok(bt::enqueue_seal_index(seal, nullptr), "seal launch");
                hok(hipDeviceSynchronize(), "seal sync");
            }
            // Gather the rows of this step on both sides.
            std::vector<float> hk(rows * row_elements), hv(rows * row_elements);
            bt::gather_rows_reference<Kind>(host_view, first, rows, hk.data(), hv.data());
            DeviceBuffer<float> gk(hk.size()), gv(hv.size());
            bt::GatherArgs gather;
            gather.view = device_view;
            gather.k = gk.data;
            gather.v = gv.data;
            gather.first = first;
            gather.rows = rows;
            hok(bt::enqueue_gather<Kind>(gather, nullptr), "gather launch");
            hok(hipDeviceSynchronize(), "gather sync");
            const auto device_k = gk.download(), device_v = gv.download();
            check(std::memcmp(device_k.data(), hk.data(), hk.size() * sizeof(float)) == 0, "gathered K values", form);
            check(std::memcmp(device_v.data(), hv.data(), hv.size() * sizeof(float)) == 0, "gathered V values", form);
        }
        pool.seal(slot, sealable.end);
        if (step == 6U) pool.truncate(slot, pool.length(slot) - 5U);  // rejected draft rows: later rows overwrite them
    }
    hok(hipDeviceSynchronize(), "final sync");
    check(device_arena.download() == host_arena, "device arena equals the host reference byte for byte", form);
    check(device_status.download()[0] == host_status, "status words agree", form);
    check(!pool.contiguous(0U) || !pool.contiguous(1U), "the fixture used interleaved page tables", form);
    std::printf("hip_paged_kv_block_tiled_tests: %s (%s), %u + %u rows, status 0x%x\n", form,
        std::string(pkv::identity(Kind)).c_str(), pool.length(0U), pool.length(1U), host_status);
}

}  // namespace

int main() {
    int devices = 0;
    hok(hipGetDeviceCount(&devices), "hipGetDeviceCount");
    if (devices < 1) {
        std::fprintf(stderr, "hip_paged_kv_block_tiled_tests: no device\n");
        return 77;
    }
    run<LayoutKind::exact_bf16>("exact", 1U);
    run<LayoutKind::fast_f16v>("fast", 2U);
    run<LayoutKind::turbo_int8>("turbo-int8", 3U);
    if (g_failures != 0) {
        std::printf("hip_paged_kv_block_tiled_tests: FAIL (%d)\n", g_failures);
        return 1;
    }
    std::printf("hip_paged_kv_block_tiled_tests: PASS\n");
    return 0;
}
