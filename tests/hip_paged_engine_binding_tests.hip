// Device fixture of the paged KV + paged lookup engine binding (strix/attn_core/paged_kv_engine_adapter.hpp,
// src/attn_core/paged_kv_engine_exec.hpp, strix/spec/lookup/paged_lookup_engine_adapter.hpp,
// src/spec/lookup/paged_lookup_engine_hip.hpp). The end-to-end scenario of the host suite
// (tests/attn_core/paged_engine_binding_scenario.hpp: prompt chunks, verify windows with rejected draft rows, cancelled
// windows, rewinds, lookup rounds with lane retirement) runs on the host; a mirror repeats every piece of its page work
// and every lookup launch on the device through the binding's HIP entries:
//   store / demote / seal / promote   the device arenas equal the host arenas byte for byte at every checkpoint
//   gather                            every gathered reader value equals the host value bit for bit
//   lookup commit / query             every device proposal equals the host proposal; the device token arena, index
//                                     images and sizes equal the host images
// Runs: exact_bf16 and fast_hybrid_int8 at 4 lanes, fast_f16v at 1 lane, turbo_int8 at 8 lanes, at the Qwen4
// sparse-attention shape (10 layers, 2 kv heads of 256, 128-element index key). No model, no timing.
// Prints one PASS / FAIL line; exit 0 only on PASS (exit 77: no device (ctest skip); exit 2: runtime error).
#include "attn_core/paged_engine_binding_scenario.hpp"
#include "spec/lookup/paged_lookup_engine_hip.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace {

namespace pkv = strix::session::paged_kv;
namespace eng = strix::attn_core::paged_kv_engine;
namespace lk = strix::lookup::paged_engine;
namespace paged = strix::lookup::paged;

int g_failures = 0;

void hok(hipError_t error, const char* what) {
    if (error == hipSuccess) return;
    std::fprintf(stderr, "hip_paged_engine_binding_tests: %s: %s\n", what, hipGetErrorString(error));
    std::exit(2);
}
void check(bool condition, const char* what) {
    if (condition) return;
    ++g_failures;
    if (g_failures <= 40) std::fprintf(stderr, "FAIL: %s\n", what);
}

// Device memory that grows on demand and is reused between launches (every launch that reads it is synchronized
// before the next upload).
template <class T> struct DeviceBuffer {
    T* data = nullptr;
    std::size_t capacity = 0;
    DeviceBuffer() = default;
    explicit DeviceBuffer(std::size_t n) { reserve(n); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { static_cast<void>(hipFree(data)); }
    void reserve(std::size_t n) {
        if (n <= capacity && data != nullptr) return;
        static_cast<void>(hipFree(data));
        data = nullptr;
        capacity = n != 0U ? n : 1U;
        hok(hipMalloc(&data, capacity * sizeof(T)), "hipMalloc");
    }
    void upload(std::span<const T> host) {
        reserve(host.size());
        if (!host.empty()) hok(hipMemcpy(data, host.data(), host.size_bytes(), hipMemcpyHostToDevice), "upload");
    }
    void download(std::span<T> host) const {
        if (!host.empty()) hok(hipMemcpy(host.data(), data, host.size_bytes(), hipMemcpyDeviceToHost), "download");
    }
};

bool same(const paged::Proposal& a, const paged::Proposal& b) {
    return a.count == b.count && a.match_length == b.match_length && (a.match_length == 0U || a.source_end == b.source_end) &&
           std::memcmp(a.tokens, b.tokens, a.count * sizeof(std::uint32_t)) == 0;
}

class DeviceMirror final : public paged_binding::Mirror {
public:
    explicit DeviceMirror(paged_binding::Scenario& scenario)
        : scenario_(scenario), kv_(scenario.kv()), tables_(kv_.slots()), epochs_(kv_.slots(), ~std::uint64_t{0}) {
        // The device arenas start as the host arenas do (the same filler bytes).
        primary_.upload(scenario.host_primary());
        middle_.upload(scenario.host_middle());
        const unsigned zero = 0U;
        status_.upload(std::span<const unsigned>(&zero, 1U));
        if (const auto* lookup = scenario.lookup()) {
            lookup_ = std::make_unique<lk::hip::DeviceMirror>(lookup->sizing(), lookup->config().slots);
            hok(lookup_->status(), "lookup mirror");
        }
    }

    void store(std::uint32_t slot, std::uint32_t layer, eng::Rows rows, std::span<const std::uint16_t> k,
        std::span<const std::uint16_t> v) override {
        k_.upload(k);
        v_.upload(v);
        hok(eng::enqueue_store_rows(kv_, target(slot, layer), rows, k_.data, v_.data, status_.data, nullptr), "store launch");
        hok(hipDeviceSynchronize(), "store sync");
        ++launches_;
    }
    void demote(const pkv::PageMove& move) override {
        hok(eng::enqueue_demote_page(kv_, arenas(), move, status_.data, nullptr), "demote launch");
        hok(hipDeviceSynchronize(), "demote sync");
        ++launches_;
    }
    void seal(std::uint32_t slot, std::uint32_t layer, pkv::BlockRange blocks, std::span<const std::uint16_t> keys) override {
        keys_.upload(keys);
        hok(eng::enqueue_seal_index(kv_, target(slot, layer), blocks, keys_.data, nullptr), "seal launch");
        hok(hipDeviceSynchronize(), "seal sync");
        ++launches_;
    }
    void promote(const pkv::PageMove& move) override {
        hok(eng::enqueue_promote_page(kv_, arenas(), move, nullptr), "promote launch");
        hok(hipDeviceSynchronize(), "promote sync");
        ++launches_;
    }
    void gathered(std::uint32_t slot, std::uint32_t layer, eng::Rows rows, std::span<const float> k,
        std::span<const float> v) override {
        gather_k_.reserve(k.size());
        gather_v_.reserve(v.size());
        hok(eng::enqueue_gather_rows(kv_, target(slot, layer), rows, gather_k_.data, gather_v_.data, nullptr), "gather launch");
        hok(hipDeviceSynchronize(), "gather sync");
        ++launches_;
        std::vector<float> device_k(k.size()), device_v(v.size());
        gather_k_.download(device_k);
        gather_v_.download(device_v);
        check(std::memcmp(device_k.data(), k.data(), k.size_bytes()) == 0, "device gathered K values equal the host bit for bit");
        check(std::memcmp(device_v.data(), v.data(), v.size_bytes()) == 0, "device gathered V values equal the host bit for bit");
        gathered_values_ += k.size() + v.size();
    }
    void lookup_upload(std::uint32_t slot) override {
        hok(lookup_->upload_slot(*scenario_.lookup(), slot, nullptr), "lookup slot upload");
    }
    void lookup_commit(std::span<const paged_binding::LaneTokens> lanes) override {
        std::vector<lk::hip::LaneCommit> commits;
        for (const auto& lane : lanes) commits.push_back({lane.slot, lane.tokens});
        hok(lookup_->enqueue_commit(*scenario_.lookup(), commits, nullptr), "lookup commit launch");
        ++launches_;
    }
    void lookup_round(std::span<const lk::Lane> lanes, std::span<const paged::Proposal> host) override {
        hok(lookup_->enqueue_query(lanes, nullptr), "lookup query launch");
        std::vector<paged::Proposal> device(lanes.size());
        hok(lookup_->download(device, nullptr), "lookup proposals");
        ++launches_;
        for (std::size_t lane = 0; lane < lanes.size(); ++lane) {
            check(same(device[lane], host[lane]), "device lookup proposal equals the host proposal");
            hits_ += host[lane].match_length != 0U;
        }
        queries_ += lanes.size();
    }
    void checkpoint(const char* what) override {
        hok(hipDeviceSynchronize(), "checkpoint sync");
        std::vector<std::uint8_t> device(scenario_.host_primary().size());
        primary_.download(device);
        check(std::memcmp(device.data(), scenario_.host_primary().data(), device.size()) == 0, "device primary arena equals the host arena byte for byte");
        device.resize(scenario_.host_middle().size());
        middle_.download(device);
        check(device.empty() || std::memcmp(device.data(), scenario_.host_middle().data(), device.size()) == 0,
            "device int8 arena equals the host arena byte for byte");
        unsigned status = 0U;
        status_.download(std::span<unsigned>(&status, 1U));
        check(status == scenario_.host_status(), "device status word equals the host's");
        if (lookup_) compare_lookup();
        ++checkpoints_;
        if (g_failures != 0) std::fprintf(stderr, "  (checkpoint %s)\n", what);
    }

    std::uint64_t launches() const noexcept { return launches_; }
    std::uint64_t gathered_values() const noexcept { return gathered_values_; }
    std::uint64_t queries() const noexcept { return queries_; }
    std::uint64_t hits() const noexcept { return hits_; }
    std::uint32_t checkpoints() const noexcept { return checkpoints_; }
    std::uint32_t table_uploads() const noexcept { return table_uploads_; }

private:
    eng::Arenas arenas() const noexcept { return {primary_.data, middle_.data}; }
    // The device copy of the slot's page table, uploaded again only when the table epoch moved.
    eng::Target target(std::uint32_t slot, std::uint32_t layer) {
        const auto view = kv_.view(slot);
        if (epochs_[slot] != view.table_epoch) {
            tables_[slot].upload(view.page_table);
            epochs_[slot] = view.table_epoch;
            ++table_uploads_;
        }
        return {arenas(), tables_[slot].data, layer, view.demoted_end};
    }
    void compare_lookup() {
        const auto& host = *scenario_.lookup();
        const auto& sizing = host.sizing();
        const std::uint32_t slots = host.config().slots;
        std::vector<std::uint32_t> sizes(slots), indexes(std::size_t{slots} * sizing.index_entries),
            tokens(std::size_t{sizing.arena_pages} << paged::kHistoryPageShift);
        hok(hipMemcpy(sizes.data(), lookup_->device_sizes(), sizes.size() * sizeof(std::uint32_t), hipMemcpyDeviceToHost), "sizes");
        hok(hipMemcpy(indexes.data(), lookup_->device_indexes(), indexes.size() * sizeof(std::uint32_t), hipMemcpyDeviceToHost), "indexes");
        hok(hipMemcpy(tokens.data(), lookup_->device_tokens(), tokens.size() * sizeof(std::uint32_t), hipMemcpyDeviceToHost), "tokens");
        for (std::uint32_t slot = 0; slot < slots; ++slot) {
            if (!host.is_open(slot)) continue;
            const auto& owner = host.host(slot);
            check(sizes[slot] == owner.size(), "device history size equals the host's");
            check(std::memcmp(indexes.data() + std::size_t{slot} * sizing.index_entries, owner.index().data(),
                      std::size_t{sizing.index_entries} * sizeof(std::uint32_t)) == 0, "device index image equals the host image");
            const auto view = owner.view();
            const auto table = owner.page_table();
            for (std::uint32_t p = 0; p < owner.size(); ++p)
                if (tokens[(std::size_t{table[p >> paged::kHistoryPageShift]} << paged::kHistoryPageShift) +
                           (p & (paged::kHistoryPageTokens - 1U))] != view.at(p)) {
                    check(false, "device token arena equals the host history");
                    break;
                }
        }
    }

    paged_binding::Scenario& scenario_;
    const eng::PagedKvEngineAdapter& kv_;
    DeviceBuffer<std::uint8_t> primary_, middle_;
    DeviceBuffer<unsigned> status_;
    std::vector<DeviceBuffer<std::uint32_t>> tables_;
    std::vector<std::uint64_t> epochs_;
    DeviceBuffer<std::uint16_t> k_, v_, keys_;
    DeviceBuffer<float> gather_k_, gather_v_;
    std::unique_ptr<lk::hip::DeviceMirror> lookup_;
    std::uint64_t launches_ = 0, gathered_values_ = 0, queries_ = 0, hits_ = 0;
    std::uint32_t checkpoints_ = 0, table_uploads_ = 0;
};

void run(pkv::Mode mode, std::uint32_t lanes, pkv::HybridPagePolicy hybrid, bool cancel) {
    paged_binding::Params params;
    params.geometry = {10U, 2U, 256U, 128U};
    params.policy.mode = mode;
    params.policy.hybrid = hybrid;
    params.lanes = lanes;
    params.context = 768U;   // 12 pages
    params.prefill = 256U;
    params.chunk = lanes == 1U ? 256U : 96U;
    params.layer_step = 3U;  // layers 0, 3, 6, 9
    params.cancel_every = cancel ? 7U : 0U;
    params.check_every = 8U;  // gathers between the checkpoints: every 8th round (every rewind gathers the whole lane)
    params.lookup = true;
    params.seed = 20U + lanes;
    // Into a middle page (a promotion under the hybrid), then to a page boundary.
    params.rewinds = {{560U, 300U}, {700U, 448U}};
    paged_binding::Scenario scenario(params);
    DeviceMirror mirror(scenario);
    scenario.attach(&mirror);
    const auto result = scenario.run();
    g_failures += result.failures;
    check(result.failures == 0, "the scenario's host checks");
    check(result.rejected_rows != 0U && result.rewinds == 2U * lanes && result.lookup_lane_rounds != 0U && result.lookup_accepted != 0U,
        "the run rejected draft rows, rewound and retired lanes through the lookup");
    check(mirror.checkpoints() == 2U && mirror.queries() != 0U && mirror.hits() != 0U, "the device ran the lookup rounds and both checkpoints");
    if (mode == pkv::Mode::fast_hybrid_int8)
        check(result.demotions != 0U && result.promotions == lanes, "the hybrid run demoted pages and promoted each lane's rewind tail");
    std::printf("hip_paged_engine_binding_tests: %s, %u lanes: %llu rounds, %llu device launches, %u table uploads, %llu gathered values, "
                "%llu lookup queries (%llu hits, %llu draft tokens accepted), %llu demotions, %llu promotions, %llu rejected rows, %llu cancelled\n",
        scenario.kv().identity().c_str(), lanes, static_cast<unsigned long long>(result.rounds),
        static_cast<unsigned long long>(mirror.launches()), mirror.table_uploads(),
        static_cast<unsigned long long>(mirror.gathered_values()), static_cast<unsigned long long>(mirror.queries()),
        static_cast<unsigned long long>(mirror.hits()), static_cast<unsigned long long>(result.lookup_accepted),
        static_cast<unsigned long long>(result.demotions), static_cast<unsigned long long>(result.promotions),
        static_cast<unsigned long long>(result.rejected_rows), static_cast<unsigned long long>(result.cancelled));
}

}  // namespace

int main() {
    int devices = 0;
    hok(hipGetDeviceCount(&devices), "hipGetDeviceCount");
    if (devices < 1) {
        std::fprintf(stderr, "hip_paged_engine_binding_tests: no device\n");
        return 77;
    }
    run(pkv::Mode::exact_bf16, 4U, {}, true);
    run(pkv::Mode::fast_hybrid_int8, 4U, {1U, 2U}, true);
    run(pkv::Mode::fast_hybrid_int8, 2U, {}, false);  // the default policy: kv-int8-hybrid-s4-r4-v1
    run(pkv::Mode::fast_f16v, 1U, {}, false);
    run(pkv::Mode::turbo_int8, 8U, {}, true);
    if (g_failures != 0) {
        std::printf("hip_paged_engine_binding_tests: FAIL (%d)\n", g_failures);
        return 1;
    }
    std::printf("hip_paged_engine_binding_tests: PASS\n");
    return 0;
}
