// Device fixture of the hybrid sink + recent BF16 / int8-middle paged KV kernels (src/attn_core/paged_kv_hybrid.hpp,
// identity kv-int8-hybrid-s<sink>-r<recent>-v1): BF16 append, per-page-kind gather, index seal, page demotion (BF16 ->
// int8) and promotion of a partial tail page (int8 -> BF16) against the host reference of the same header, through the
// interleaved page tables of two slots at the Qwen4 sparse-attention shape. Rows run from 2e-38 (a subnormal FP32 int8
// scale) to 1e7 in amplitude, with one infinite row; one step appends draft rows across a page boundary and rejects
// them, one rewinds a slot into its middle. Both device arenas must equal the host arenas byte for byte, every gathered
// reader value bit for bit, and the status words must agree. No model, no timing.
// Prints one PASS / FAIL line; exit 0 only on PASS (exit 77: no device (ctest skip); exit 2: runtime error).
#include "attn_core/paged_kv_hybrid.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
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

int g_failures = 0;

void hok(hipError_t error, const char* what) {
    if (error == hipSuccess) return;
    std::fprintf(stderr, "hip_paged_kv_hybrid_tests: %s: %s\n", what, hipGetErrorString(error));
    std::exit(2);
}
void check(bool condition, const char* what) {
    if (condition) return;
    ++g_failures;
    std::fprintf(stderr, "FAIL: %s\n", what);
}

template <class T> struct DeviceBuffer {
    T* data = nullptr;
    std::size_t count = 0;
    explicit DeviceBuffer(std::size_t n) : count(n) { hok(hipMalloc(&data, std::max<std::size_t>(n, 1U) * sizeof(T)), "hipMalloc"); }
    explicit DeviceBuffer(const std::vector<T>& host) : DeviceBuffer(host.size()) {
        if (!host.empty()) hok(hipMemcpy(data, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice), "upload");
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { static_cast<void>(hipFree(data)); }
    std::vector<T> download() const {
        std::vector<T> host(count);
        if (count != 0U) hok(hipMemcpy(host.data(), data, count * sizeof(T), hipMemcpyDeviceToHost), "download");
        return host;
    }
};

struct Fixture {
    static constexpr pkv::Geometry kGeometry{10U, 2U, 256U, 128U};
    static constexpr pkv::HybridPagePolicy kPolicy{1U, 2U};
    static constexpr std::uint32_t kSlots = 2U, kMaxTokens = 12U * pkv::kPageTokens, kStepRows = 90U, kDraftRows = 10U;

    pkv::HybridLayout layout = pkv::make_hybrid_layout(kPolicy, kGeometry);
    pkv::HybridPages slot_pages = pkv::provision_pages(kPolicy, kMaxTokens, kStepRows + kDraftRows);
    pkv::HybridPagedKvPool pool{pkv::HybridPoolConfig{layout, static_cast<std::uint32_t>(kSlots * slot_pages.bf16),
        static_cast<std::uint32_t>(kSlots * slot_pages.int8), kSlots, kMaxTokens}};
    std::vector<std::uint8_t> host_bf16 = std::vector<std::uint8_t>(kSlots * slot_pages.bf16 * layout.bf16.page_bytes, std::uint8_t{0x5aU});
    std::vector<std::uint8_t> host_int8 = std::vector<std::uint8_t>(kSlots * slot_pages.int8 * layout.int8.page_bytes, std::uint8_t{0x5aU});
    DeviceBuffer<std::uint8_t> device_bf16{host_bf16};
    DeviceBuffer<std::uint8_t> device_int8{host_int8};
    DeviceBuffer<unsigned> device_status{std::vector<unsigned>(1U, 0U)};
    unsigned host_status = 0U;
    std::mt19937 flow{11U}, random{12U};  // row counts of the steps; row and key data
    std::uint32_t demotions = 0U, promotions = 0U, rejected_rows = 0U;

    bt::HybridLayerView host_view(std::uint32_t slot, std::uint32_t layer) {
        return bt::make_hybrid_view(host_bf16.data(), host_int8.data(), pool.page_table(slot).data(), layout, layer,
            pool.demoted_end(slot));
    }
    bt::HybridLayerView device_view(std::uint32_t slot, std::uint32_t layer, const std::uint32_t* device_table) {
        return bt::make_hybrid_view(device_bf16.data, device_int8.data, device_table, layout, layer, pool.demoted_end(slot));
    }

    // Append `rows` rows to every third layer on both sides and seal the blocks that completed.
    void append(std::uint32_t slot, std::uint32_t rows, std::uint32_t step) {
        const std::size_t row_elements = std::size_t{kGeometry.kv_heads} * kGeometry.head_dim;
        const std::uint32_t first = pool.length(slot);
        if (!pool.append(slot, rows)) {
            check(false, "a provisioned append was refused");
            return;
        }
        const auto table = pool.page_table(slot);
        DeviceBuffer<std::uint32_t> device_table(std::vector<std::uint32_t>(table.begin(), table.end()));
        const auto sealable = pool.seal_pending(slot);
        std::normal_distribution<float> normal(0.0F, 1.0F);
        for (std::uint32_t layer = 0; layer < kGeometry.layers; layer += 3U) {
            // Row amplitudes by step: 1, the small (2e-5, 1e-6) and large (1e7) ends, and 2e-38, whose int8 scale
            // (amax / 127) is a subnormal FP32 number. K and V take different amplitudes in a step.
            constexpr float kAmplitude[6] = {1.0F, 2.0e-5F, 1.0e7F, 2.0e-38F, 1.0F, 1.0e-6F};
            const float k_amplitude = kAmplitude[(step + 2U) % 6U], v_amplitude = kAmplitude[step % 6U];
            std::vector<std::uint16_t> k(rows * row_elements), v(rows * row_elements);
            for (auto& x : k) x = strix::numeric::bf16_bits::float_to_bf16(normal(random) * k_amplitude);
            for (auto& x : v) x = strix::numeric::bf16_bits::float_to_bf16(normal(random) * v_amplitude);
            if (step == 4U && layer == 0U) v[3] = strix::numeric::bf16_bits::float_to_bf16(std::numeric_limits<float>::infinity());
            const auto host = host_view(slot, layer);
            check(bt::append_rows_reference(host, first, rows, k.data(), v.data()) == 0U, "host append");
            DeviceBuffer<std::uint16_t> dk(k), dv(v);
            bt::HybridAppendArgs append_args;
            append_args.view = device_view(slot, layer, device_table.data);
            append_args.k = dk.data;
            append_args.v = dv.data;
            append_args.first = first;
            append_args.rows = rows;
            hok(bt::enqueue_hybrid_append(append_args, nullptr), "append launch");
            std::vector<std::uint16_t> keys(std::size_t{sealable.count()} * kGeometry.index_elements);
            for (auto& key : keys) key = static_cast<std::uint16_t>(random());
            bt::seal_index_reference(host, sealable, keys.data());
            DeviceBuffer<std::uint16_t> device_keys(keys);
            bt::HybridSealArgs seal;
            seal.view = append_args.view;
            seal.keys = device_keys.data;
            seal.first_block = sealable.first;
            seal.blocks = sealable.count();
            hok(bt::enqueue_hybrid_seal_index(seal, nullptr), "seal launch");
            hok(hipDeviceSynchronize(), "append sync");
        }
        pool.seal(slot, sealable.end);
    }
    // Commit the whole slot and run every pending demotion on both sides.
    void commit(std::uint32_t slot) {
        pool.commit(slot, pool.length(slot));
        while (const auto move = pool.demote_next(slot)) {
            host_status |= bt::demote_page_reference(bt::demote_view(host_bf16.data(), host_int8.data(), layout, *move));
            bt::PageMoveArgs args;
            args.move = bt::demote_view(device_bf16.data, device_int8.data, layout, *move);
            args.status = device_status.data;
            hok(bt::enqueue_demote_page(args, nullptr), "demote launch");
            ++demotions;
        }
        check(pool.demote_pending(slot).count() == 0U, "a provisioned demotion was refused");
        hok(hipDeviceSynchronize(), "demote sync");
    }
    void rewind(std::uint32_t slot, std::uint32_t length) {
        const auto move = pool.truncate(slot, length);
        if (!move) return;
        bt::promote_page_reference(bt::promote_view(host_int8.data(), host_bf16.data(), layout, *move));
        bt::PageMoveArgs args;
        args.move = bt::promote_view(device_int8.data, device_bf16.data, layout, *move);
        hok(bt::enqueue_promote_page(args, nullptr), "promote launch");
        hok(hipDeviceSynchronize(), "promote sync");
        ++promotions;
    }
    // Every live row of the slot, every third layer: device reader values against the host reference.
    void gather(std::uint32_t slot) {
        const std::size_t row_elements = std::size_t{kGeometry.kv_heads} * kGeometry.head_dim;
        const std::uint32_t rows = pool.length(slot);
        const auto table = pool.page_table(slot);
        DeviceBuffer<std::uint32_t> device_table(std::vector<std::uint32_t>(table.begin(), table.end()));
        for (std::uint32_t layer = 0; layer < kGeometry.layers; layer += 3U) {
            std::vector<float> hk(rows * row_elements), hv(rows * row_elements);
            bt::gather_rows_reference(host_view(slot, layer), 0U, rows, hk.data(), hv.data());
            DeviceBuffer<float> gk(hk.size()), gv(hv.size());
            bt::HybridGatherArgs args;
            args.view = device_view(slot, layer, device_table.data);
            args.k = gk.data;
            args.v = gv.data;
            args.rows = rows;
            hok(bt::enqueue_hybrid_gather(args, nullptr), "gather launch");
            hok(hipDeviceSynchronize(), "gather sync");
            const auto device_k = gk.download(), device_v = gv.download();
            check(std::memcmp(device_k.data(), hk.data(), hk.size() * sizeof(float)) == 0, "gathered K values");
            check(std::memcmp(device_v.data(), hv.data(), hv.size() * sizeof(float)) == 0, "gathered V values");
        }
    }

    void run() {
        for (std::uint32_t slot = 0; slot < kSlots; ++slot) pool.open(slot);
        bool mixed = false;
        for (std::uint32_t step = 0; step < 26U; ++step) {
            const std::uint32_t slot = step % kSlots;
            const std::uint32_t room = kMaxTokens - pool.length(slot);
            if (room <= kDraftRows) continue;
            const std::uint32_t rows = std::min(room - kDraftRows, 1U + static_cast<std::uint32_t>(flow() % kStepRows));
            append(slot, rows, step);
            commit(slot);
            if (step == 9U || step == 14U) {
                // Draft rows up to and across the next page boundary, then rejected: no page changes kind.
                const std::uint32_t committed = pool.length(slot);
                const std::uint32_t draft = std::min(kDraftRows, pkv::kPageTokens - committed % pkv::kPageTokens + 3U);
                append(slot, draft, step + 1U);
                check(pool.demote_pending(slot).count() == 0U && !pool.truncate(slot, committed), "draft rollback moves no page");
                rejected_rows += draft;
            }
            if (step == 17U && pool.demoted_end(slot) > kPolicy.sink_pages) {
                // Rewind into the middle of the last int8 page: it is promoted on both sides.
                rewind(slot, (pool.demoted_end(slot) - 1U) * pkv::kPageTokens + 21U);
            }
            mixed = mixed || (pool.demoted_end(0U) > kPolicy.sink_pages && pool.demoted_end(1U) > kPolicy.sink_pages);
            gather(slot);
        }
        hok(hipDeviceSynchronize(), "final sync");
        // An append that addresses a middle page is refused before any launch.
        {
            bt::HybridAppendArgs refused;
            refused.view = device_view(1U, 0U, nullptr);
            refused.first = kPolicy.sink_pages * pkv::kPageTokens;
            refused.rows = 1U;
            check(pool.demoted_end(1U) > kPolicy.sink_pages && bt::enqueue_hybrid_append(refused, nullptr) == hipErrorInvalidValue,
                "append into a middle page is refused");
        }
        check(device_bf16.download() == host_bf16, "device BF16 arena equals the host reference byte for byte");
        check(device_int8.download() == host_int8, "device int8 arena equals the host reference byte for byte");
        check(device_status.download()[0] == host_status, "status words agree");
        check(host_status == strix::attn::kv_int8_token::status_nonfinite, "the infinite row was demoted and flagged");
        check(demotions >= 6U && promotions == 1U && rejected_rows != 0U && mixed, "the run demoted, promoted and rolled back");
        std::printf("hip_paged_kv_hybrid_tests: %s, %u + %u rows, %u demotions, %u promotion, %u rejected draft rows, status 0x%x\n",
            pkv::identity(kPolicy).c_str(), pool.length(0U), pool.length(1U), demotions, promotions, rejected_rows,
            host_status);
    }
};

}  // namespace

int main() {
    int devices = 0;
    hok(hipGetDeviceCount(&devices), "hipGetDeviceCount");
    if (devices < 1) {
        std::fprintf(stderr, "hip_paged_kv_hybrid_tests: no device\n");
        return 77;
    }
    {
        Fixture fixture;
        fixture.run();
    }
    if (g_failures != 0) {
        std::printf("hip_paged_kv_hybrid_tests: FAIL (%d)\n", g_failures);
        return 1;
    }
    std::printf("hip_paged_kv_hybrid_tests: PASS\n");
    return 0;
}
