// DS41 prefill routed experts on the shared integer W4A4 body (STRIX_MOE_EXPERT_GEMM=w4a4; FAST / TURBO only, default off).
// Included inside strix::deepseek41 (anonymous namespace) by hip_deepseek41_prefill.hip. The body, the planner, the streamed GGUF
// encoder and the routed entry are shared (moe_core/routed_iu4a4.hpp, moe_core/grouped_iu4a4_csr.hpp); this file only binds
// DS41's storage (IQ2_XXS gate / up, Q2_K down: hip_ggml block_element), its clamped SwiGLU and its A8 rows, and builds the
// resident step table of a layer on the host (strix::ds41::decode_* + grouped_iu4a4_csr::build_matrix, the policy's weight
// rule). The routed pass writes the raw slot rows into PrefillMoe's own raw buffer (same layout as its down products); the
// existing combine (shared expert + low / high halves, route weights, order) then runs unchanged.

namespace w4a4 {

namespace csr = ::strix::moe_core::grouped_iu4a4_csr;
namespace routed = ::strix::moe_core::routed_iu4a4;

inline constexpr unsigned kExperts = 384U, kTopK = 6U, kHidden = 5120U, kInter = 2304U;
inline constexpr auto kPolicy = STRIX_A4_POLICY(::strix::model_data::deepseek_v4_1_flash::moe);

// The model's own switches (policy per layer: both projections at A4, no calibrated smoothing; this binding has no fold).
[[nodiscard]] constexpr bool policy_layer(std::uint32_t layer) noexcept {
    namespace a4 = ::strix::lowprec::a4;
    return kPolicy.act_class(layer, a4::Projection::gate_up) == a4::ActClass::a4 &&
           kPolicy.act_class(layer, a4::Projection::down) == a4::ActClass::a4 && kPolicy.gate_up.smooth == a4::Smooth::off &&
           kPolicy.down.smooth == a4::Smooth::off && kPolicy.gate_up.rotation == 128U && kPolicy.down.rotation == 128U &&
           kPolicy.gate_up.group == 32U && kPolicy.down.group == 32U;
}
static_assert(csr::supported(kHidden, kInter), "DS41 routed geometry is a W4A4 shape");

// FAST / TURBO class and the explicit opt-in. nullptr: selected; else the decline reason (printed once per reason).
[[nodiscard]] inline const char* decline_reason(bool fast_moe, bool fast_i4_on, bool distributed, bool expert_tp, bool row_split) {
    if (::strix::moe_core::expert_gemm::override_from_env() != ::strix::moe_core::expert_gemm::Override::w4a4) return "";
    if (!fast_moe) return "needs the FAST MoE profile (ds41-moe-relaxed-v1)";
    if (fast_i4_on) return "the DS41 iu4 routed lever is on";
    if (expert_tp) return "expert tensor parallel runs a half expert set";
    if (distributed || row_split) return "two-rank runs keep the half-sum combine";
    return nullptr;
}
// Per layer: nullptr = this layer runs on the shared body; "" = the policy keeps it at A8 (not a decline); else the reason.
[[nodiscard]] inline const char* layer_reason(std::uint32_t layer, std::uint32_t top_k, std::uint32_t experts, std::uint32_t hidden,
                                              std::uint32_t inter) {
    if (top_k != kTopK || experts != kExperts || hidden != kHidden || inter != kInter) return "geometry is not the DS41 routed shape";
    return policy_layer(layer) ? nullptr : "";
}
inline void decline_once(const char* reason) {
    if (reason == nullptr || reason[0] == 0) return;
    static std::mutex m;
    static std::set<std::string> seen;
    const std::lock_guard lock(m);
    if (seen.insert(reason).second)
        ::strix::profile::record_decline({"STRIX_MOE_EXPERT_GEMM", "w4a4", "incumbent routed experts",
                                          ::strix::profile::DeclineOrigin::backend, {}, std::string("ds41 prefill: ") + reason},
                                         std::cerr);
}

// DS41's clamped SwiGLU, the FP path's own expression (strix::ds41::swiglu_clamped).
struct Act {
    float limit;
    __device__ __forceinline__ float operator()(float gate, float up) const { return ::strix::ds41::swiglu_clamped(gate, up, limit); }
};

template <class Work>
void run_parallel(unsigned items, const Work& work) {
    std::atomic<unsigned> next{0};
    std::exception_ptr failure;
    std::mutex failure_mutex;
    const auto loop = [&] {
        try {
            for (unsigned e = next.fetch_add(1U); e < items; e = next.fetch_add(1U)) work(e);
        } catch (...) {
            const std::lock_guard lock(failure_mutex);
            if (!failure) failure = std::current_exception();
            next.store(items);
        }
    };
    const unsigned threads = std::clamp(std::thread::hardware_concurrency(), 1U, 32U);
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < threads; ++t) pool.emplace_back(loop);
    loop();
    for (auto& t : pool) t.join();
    if (failure) std::rethrow_exception(failure);
}

class Routed {
public:
    // The resident step table of one layer (host build, then kept on the device); the expert tensors are device pointers
    // (resident, or this layer's streamed slot) of the GGUF bytes. Built on the first pass of the layer.
    void ensure_layer(std::uint32_t layer, const std::uint8_t* gate, const std::uint8_t* up, const std::uint8_t* down, hipStream_t st) {
        if (layer >= layers_.size()) layers_.resize(layer + 1U);
        if (layers_[layer].n != 0U) return;
        const auto t0 = std::chrono::steady_clock::now();
        const std::size_t gate_row = ds41::block_bytes(ds41::WeightFormat::iq2_xxs) * (kHidden / ds41::super_block_elements);
        const std::size_t down_row = ds41::block_bytes(ds41::WeightFormat::q2_k) * (kInter / ds41::super_block_elements);
        const std::size_t gate_bytes = std::size_t{kExperts} * kInter * gate_row, down_bytes = std::size_t{kExperts} * kHidden * down_row;
        std::vector<std::uint8_t> host_gate(gate_bytes), host_up(gate_bytes), host_down(down_bytes);
        check(hipStreamSynchronize(st), "w4a4 layer wait");
        check(hipMemcpyAsync(host_gate.data(), gate, gate_bytes, hipMemcpyDeviceToHost, st), "w4a4 gate copy");
        check(hipMemcpyAsync(host_up.data(), up, gate_bytes, hipMemcpyDeviceToHost, st), "w4a4 up copy");
        check(hipMemcpyAsync(host_down.data(), down, down_bytes, hipMemcpyDeviceToHost, st), "w4a4 down copy");
        check(hipStreamSynchronize(st), "w4a4 layer copy");
        const std::size_t gate_steps = ::strix::moe_core::grouped_iu4_g64::rot_step_count(kHidden, 2U * kInter),
                          down_steps = ::strix::moe_core::grouped_iu4_g64::rot_step_count(kInter, kHidden);
        std::vector<float> steps(csr::step_table_floats(kExperts, kHidden, kInter, true));
        const auto gate_rule = csr::weight_rule(kPolicy.gate_up.weight), down_rule = csr::weight_rule(kPolicy.down.weight);
        run_parallel(kExperts, [&](unsigned e) {
            std::vector<std::uint8_t> codes(::strix::moe_core::grouped_iu4_g64::code_bytes(kHidden, 2U * kInter));
            const auto matrix_row = [&](const std::uint8_t* base, std::size_t row_bytes, std::size_t width, unsigned row, float* out,
                                        bool iq2) {
                const std::uint8_t* p = base + std::size_t{row} * row_bytes;
                for (std::size_t b = 0; b < width / ds41::super_block_elements; ++b) {
                    if (iq2)
                        ds41::decode_iq2_xxs(std::span<const std::uint8_t, ds41::iq2_xxs_block_bytes>(p + b * ds41::iq2_xxs_block_bytes,
                                                                                                   ds41::iq2_xxs_block_bytes),
                                             std::span<float, ds41::super_block_elements>(out + b * ds41::super_block_elements,
                                                                                          ds41::super_block_elements));
                    else
                        ds41::decode_q2_k(std::span<const std::uint8_t, ds41::q2_k_block_bytes>(p + b * ds41::q2_k_block_bytes,
                                                                                              ds41::q2_k_block_bytes),
                                          std::span<float, ds41::super_block_elements>(out + b * ds41::super_block_elements,
                                                                                       ds41::super_block_elements));
                }
            };
            const std::uint8_t* g = host_gate.data() + std::size_t{e} * kInter * gate_row;
            const std::uint8_t* u = host_up.data() + std::size_t{e} * kInter * gate_row;
            csr::build_matrix(
                [&](unsigned r, float* out) {
                    if (r >= kInter) matrix_row(u, gate_row, kHidden, r - kInter, out, true);
                    else matrix_row(g, gate_row, kHidden, r, out, true);
                },
                kHidden, 2U * kInter, kInter, gate_rule, codes.data(), steps.data() + std::size_t{e} * gate_steps);
            std::fill(codes.begin(), codes.end(), std::uint8_t{0});
            const std::uint8_t* d = host_down.data() + std::size_t{e} * kHidden * down_row;
            csr::build_matrix([&](unsigned r, float* out) { matrix_row(d, down_row, kInter, r, out, false); }, kInter, kHidden, 0U,
                              down_rule, codes.data(), steps.data() + std::size_t{kExperts} * gate_steps + std::size_t{e} * down_steps);
        });
        layers_[layer] = Dev<float>(steps.size());
        layers_[layer].upload(steps, st);
        check(hipStreamSynchronize(st), "w4a4 steps upload");
        std::fprintf(stderr, "ds41 prefill: W4A4 step table of layer %u built (%.1f s, %.0f MiB resident)\n", layer, seconds_since(t0),
                     static_cast<double>(steps.size() * 4U) / 1048576.0);
    }

    // One routed pass over `rows` <= capacity rows of this layer into `slots` (raw slot rows [row * K + slot][hidden]).
    void run(std::uint32_t layer, const std::uint8_t* gate, const std::uint8_t* up, const std::uint8_t* down, const std::uint32_t* ids,
             unsigned rows, unsigned capacity, const std::int8_t* codes, const float* deltas, float limit, float* slots, hipStream_t st) {
        reserve(capacity);
        const csr::hip::StoredExperts w = stored(gate, up, down);
        check(csr::hip::enqueue_stream_gguf(w, kExperts, kHidden, kInter, true, layers_[layer].p, scratch_.p, st), "w4a4 stream codes");
        const csr::Image image = csr::stream_image(scratch_.p, layers_[layer].p, kExperts, kHidden, kInter, true);
        const routed::Buffers b{plan_.p, workspace_.p, slots, status_.p};
        check(routed::enqueue<kExperts, kTopK>(ids, rows, capacity, routed::A8Rows{codes, deltas, kHidden}, Act{limit}, image, b, st),
              "w4a4 routed pass");
    }
    void clear_status(hipStream_t st) { check(hipMemsetAsync(status_.p, 0, 4U, st), "w4a4 status clear"); }
    // After the layer's passes: a failed plan leaves the slot rows unwritten (refuse), a non-finite row is reported.
    void finish(std::uint32_t layer, hipStream_t st) {
        unsigned word = 0;
        check(hipMemcpyAsync(&word, status_.p, 4U, hipMemcpyDeviceToHost, st), "w4a4 status read");
        check(hipStreamSynchronize(st), "w4a4 status wait");
        if ((word & routed::kPlanFailed) != 0U) throw std::runtime_error("deepseek41 prefill: W4A4 routed plan failed (expert id out of range) at layer " + std::to_string(layer));
        if ((word & routed::kNonFinite) != 0U)
            std::fprintf(stderr, "ds41 prefill: W4A4 routed pass saw a non-finite value at layer %u\n", layer);
    }

private:
    static csr::hip::StoredExperts stored(const std::uint8_t* gate, const std::uint8_t* up, const std::uint8_t* down) {
        const std::size_t gate_row = ds41::block_bytes(ds41::WeightFormat::iq2_xxs) * (kHidden / ds41::super_block_elements);
        const std::size_t down_row = ds41::block_bytes(ds41::WeightFormat::q2_k) * (kInter / ds41::super_block_elements);
        csr::hip::StoredExperts w{};
        w.gate = {gate, std::size_t{kInter} * gate_row, gate_row};
        w.up = {up, std::size_t{kInter} * gate_row, gate_row};
        w.down = {down, std::size_t{kHidden} * down_row, down_row};
        w.gate_up_type = ::strix::hip_ggml::type_iq2_xxs;
        w.down_type = ::strix::hip_ggml::type_q2_k;
        return w;
    }
    void reserve(unsigned capacity) {
        if (capacity <= capacity_) return;
        using S = routed::Sizes<kExperts, kTopK>;
        scratch_ = Dev<std::uint8_t>(csr::stream_layout(kExperts, kHidden, kInter, true).bytes + 256U);
        plan_ = Dev<unsigned>(S::plan(capacity) / 4U);
        workspace_ = Dev<std::uint8_t>(S::workspace(capacity, kHidden, kInter));
        if (status_.p == nullptr) status_ = Dev<unsigned>(1U);
        capacity_ = capacity;
    }
    std::vector<Dev<float>> layers_;
    Dev<std::uint8_t> scratch_, workspace_;
    Dev<unsigned> plan_, status_;
    unsigned capacity_ = 0;
};

}  // namespace w4a4
