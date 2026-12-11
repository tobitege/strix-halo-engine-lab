// Loader of the integer W4A4 expert images (forms: strix/moe/grouped_iu4_g64_class.hpp; admission:
// strix/moe_w4a4_images.hpp). Setup only: each admitted layer's stored gate / up / down tensors are dequantised on the
// host from the mapped file (strix::ggml_dequant, the format's reference arithmetic), one expert at a time; the
// calibrated smoothing folds of the recipe are applied to those FP32 rows (lowprec::a4::fold_down_smoothing /
// fold_gate_up_smoothing, factors from the calibration moments); the rows are requantised by the form's rule
// (grouped_iu4a4_csr::build_matrix for rot, grouped_iu4_g64::build_matrix for the chain forms) and uploaded to one device
// allocation per matrix. The stored tensors stay resident and remain the source of every other path (decode, the
// layers the policy keeps on their incumbent kernels, short prompts).
#include "strix/hip_model_residency.hpp"
#include "strix/ggml_dequant.hpp"
#include "strix/hip_check.hpp"
#include "strix/moe_w4a4_images.hpp"
#include "strix/q6p_registry.hpp"
#include "strix/weight/calib_moments.hpp"
#include "moe_core/grouped_iu4_g64.hpp"
#include "moe_core/grouped_iu4a4_csr.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <mutex>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

namespace strix {
namespace {
namespace i4 = moe_core::grouped_iu4_g64;
namespace rot = moe_core::grouped_iu4a4_csr;

struct DeviceBuffer {
    std::shared_ptr<void> owner;
    const std::uint8_t* base = nullptr;
};
DeviceBuffer upload(const std::vector<std::uint8_t>& host, const char* what) {
    void* device = nullptr;
    hip_check(hipMalloc(&device, host.size()), what);
    std::shared_ptr<void> owner(device, [](void* p) { (void)hipFree(p); });
    hip_check(hipMemcpy(device, host.data(), host.size(), hipMemcpyHostToDevice), what);
    return {std::move(owner), static_cast<const std::uint8_t*>(device)};
}
// Host image of one matrix slot of a layer: experts x codes, then (256-byte aligned) experts x side values.
struct HostMatrix {
    std::size_t codes = 0, side = 0, code_region = 0;  // per expert bytes
    std::vector<std::uint8_t> bytes;
    HostMatrix() = default;
    HostMatrix(unsigned experts, std::size_t code_bytes, std::size_t side_bytes)
        : codes(code_bytes), side(side_bytes), code_region(i4::align256(std::size_t{experts} * code_bytes)),
          bytes(code_region + std::size_t{experts} * side_bytes, 0) {}
    [[nodiscard]] std::uint8_t* code(unsigned e) { return bytes.data() + std::size_t{e} * codes; }
    [[nodiscard]] std::uint8_t* sides(unsigned e) { return bytes.data() + code_region + std::size_t{e} * side; }
};
// Per-channel RMS of the calibration rows that feed `consumer` (a tensor name), or empty.
std::vector<float> channel_rms(const weight::calib::MomentSet* set, const std::string& consumer, unsigned width) {
    const auto* input = set ? set->find_consumer(consumer) : nullptr;
    if (!input || input->width != width || input->rows == 0U) return {};
    std::vector<float> rms(width);
    for (unsigned i = 0; i < width; ++i)
        rms[i] = static_cast<float>(std::sqrt(input->diagonal(i) / static_cast<double>(input->rows)));
    return rms;
}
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
}  // namespace

void HipModelResidency::prepare_moe_w4a4(const MappedModelFile& mapped, const ModelManifest& manifest,
                                         moe_core::expert_gemm::W4a4Arm arm, bool activation_given,
                                         moe_core::expert_gemm::W4a4Activation requested, const std::string& smooth_prefix, bool stream) {
    if (binding_.moe_w4a4) throw std::logic_error("W4A4 expert images already installed");
    if (binding_.model_content_identity != mapped.content_identity())
        throw std::invalid_argument("W4A4 expert images: model hash differs");
    mapped.validate_unchanged();
    const auto started = std::chrono::steady_clock::now();
    const auto plan = moe_w4a4::plan(manifest, {arm, activation_given, requested, !smooth_prefix.empty(), stream});
    const auto activation = plan.recipe.activation;
    const bool rotated = activation == i4::Activation::rot;
    auto model = std::make_shared<i4::Model>();
    model->activation = activation;
    model->weight = plan.recipe.weight;
    model->arm = arm;
    const auto* file = reinterpret_cast<const std::byte*>(mapped.base_address());
    std::uint32_t smooth_missing = 0;
    std::vector<std::size_t> streamed;  // indices into model->layers whose stream scratch is set below
    for (const auto& layer : plan.layers) {
        const std::uint32_t index[3] = {layer.gate, layer.up, layer.down};
        const RuntimeTensorBinding* runtime[3]{};
        bool resident = true;
        for (unsigned m = 0; m < 3U; ++m) {
            const auto& t = manifest.tensors[index[m]];
            runtime[m] = find_runtime_tensor_binding(binding_, index[m]);
            resident = resident && runtime[m] && runtime[m]->address && runtime[m]->bytes == t.byte_size &&
                       t.absolute_offset <= mapped.bytes() && t.byte_size <= mapped.bytes() - t.absolute_offset;
        }
        if (!resident) continue;  // the launcher finds no image of this layer and keeps its incumbent kernels
        const bool full = layer.mode == i4::LayerMode::full;
        const unsigned H = layer.hidden, I = layer.intermediate, E = layer.experts;
        const std::byte* source[3]{};
        std::uint32_t type[3]{};
        std::size_t row_bytes[3]{};
        for (unsigned m = 0; m < 3U; ++m) {
            const auto& t = manifest.tensors[index[m]];
            source[m] = file + t.absolute_offset;
            type[m] = t.ggml_type;
            row_bytes[m] = ggml_dequant::row_bytes(t.ggml_type, m == 2U ? I : H);
        }
        // Calibration statistics of the layer's smoothing folds (PREFIX.L<layer>.moments); without them the layer keeps
        // its unsmoothed image.
        std::vector<float> down_rms, gate_rms, gate_s;
        if (plan.recipe.smooth_down || plan.recipe.smooth_gate_up) {
            const std::string path = smooth_prefix + ".L" + std::to_string(layer.layer) + ".moments";
            if (std::filesystem::exists(path)) {
                const auto set = weight::calib::MomentSet::read(path);
                if (plan.recipe.smooth_down && full)
                    down_rms = channel_rms(&set, manifest.tensors[layer.down].name, I);
                if (plan.recipe.smooth_gate_up) gate_rms = channel_rms(&set, manifest.tensors[layer.gate].name, H);
            }
            if ((plan.recipe.smooth_down && full && down_rms.empty()) || (plan.recipe.smooth_gate_up && gate_rms.empty()))
                ++smooth_missing;
        }
        const auto dequant = [&](unsigned m, unsigned e, std::vector<float>& out) {
            const unsigned k = m == 2U ? I : H, n = m == 2U ? H : I;
            out.resize(std::size_t{k} * n);
            const std::byte* rows = source[m] + std::size_t{e} * n * row_bytes[m];
            for (unsigned c = 0; c < n; ++c)
                ggml_dequant::dequantize_row(type[m], std::span<const std::byte>(rows + std::size_t{c} * row_bytes[m], row_bytes[m]),
                                             std::span<float>(out.data() + std::size_t{c} * k, k));
        };
        if (!gate_rms.empty()) {
            // The gate / up input is shared by every expert of the layer (and by the router): one factor per input
            // channel, from the largest |w| of that channel over the layer's gate and up rows.
            std::vector<float> wmax(H, 0.0F);
            std::mutex merge;
            run_parallel(E, [&](unsigned e) {
                std::vector<float> rows, local(H, 0.0F);
                for (unsigned m = 0; m < 2U; ++m) {
                    dequant(m, e, rows);
                    for (unsigned c = 0; c < I; ++c)
                        for (unsigned j = 0; j < H; ++j) local[j] = std::max(local[j], std::fabs(rows[std::size_t{c} * H + j]));
                }
                const std::lock_guard lock(merge);
                for (unsigned j = 0; j < H; ++j) wmax[j] = std::max(wmax[j], local[j]);
            });
            gate_s.resize(H);
            for (unsigned j = 0; j < H; ++j) gate_s[j] = lowprec::a4::smooth_factor(gate_rms[j], wmax[j], plan.smooth_alpha);
        }
        const bool streaming = layer.streamed;
        std::vector<float> down_s_all;  // [E][I] the down fold s of every expert (streamed layers keep it resident)
        if (streaming && !down_rms.empty()) down_s_all.resize(std::size_t{E} * I);
        HostMatrix host[3];
        if (rotated) {
            host[0] = HostMatrix(E, i4::code_bytes(H, 2U * I), i4::rot_step_count(H, 2U * I) * 4U);
            if (full) host[2] = HostMatrix(E, i4::code_bytes(I, H), i4::rot_step_count(I, H) * 4U);
        } else {
            for (unsigned m = 0; m < (full ? 3U : 2U); ++m) {
                const unsigned k = m == 2U ? I : H, n = m == 2U ? H : I;
                host[m] = HostMatrix(E, i4::code_bytes(k, n), i4::scale_count(k, n) * 2U);
            }
        }
        run_parallel(E, [&](unsigned e) {
            std::vector<float> w[3];
            for (unsigned m = 0; m < (full ? 3U : 2U); ++m) dequant(m, e, w[m]);
            if (!gate_s.empty()) {
                lowprec::a4::fold_gate_up_smoothing(w[0], gate_s);
                lowprec::a4::fold_gate_up_smoothing(w[1], gate_s);
            }
            if (!down_rms.empty()) {
                std::vector<float> s(I);
                for (unsigned i = 0; i < I; ++i) {
                    float wmax = 0.0F;
                    for (unsigned n = 0; n < H; ++n) wmax = std::max(wmax, std::fabs(w[2][std::size_t{n} * I + i]));
                    s[i] = lowprec::a4::smooth_factor(down_rms[i], wmax, plan.smooth_alpha);
                }
                if (!down_s_all.empty()) std::copy(s.begin(), s.end(), down_s_all.begin() + static_cast<std::ptrdiff_t>(std::size_t{e} * I));
                lowprec::a4::fold_down_smoothing(w[1], w[2], s, H);
            }
            if (rotated) {
                const auto rule = rot::weight_rule(plan.recipe.weight);
                // Paired image: source row r < I is gate row r, else up row r - I.
                rot::build_matrix([&](unsigned r, float* out) {
                    const float* from = (r < I ? w[0].data() : w[1].data()) + std::size_t{r < I ? r : r - I} * H;
                    std::copy_n(from, H, out);
                }, H, 2U * I, I, rule, host[0].code(e), reinterpret_cast<float*>(host[0].sides(e)));
                if (full)
                    rot::build_matrix([&](unsigned r, float* out) { std::copy_n(w[2].data() + std::size_t{r} * I, I, out); }, I, H, 0U,
                                      rule, host[2].code(e), reinterpret_cast<float*>(host[2].sides(e)));
            } else {
                for (unsigned m = 0; m < (full ? 3U : 2U); ++m) {
                    const unsigned k = m == 2U ? I : H, n = m == 2U ? H : I;
                    i4::build_matrix([&](unsigned c, float* out) { std::copy_n(w[m].data() + std::size_t{c} * k, k, out); }, k, n,
                                     activation, plan.recipe.weight, host[m].code(e),
                                     reinterpret_cast<std::uint16_t*>(host[m].sides(e)));
                }
            }
        });
        i4::Model::Layer out{runtime[0]->address, runtime[1]->address, runtime[2]->address, {}};
        out.image.experts = E;
        out.image.hidden = H;
        out.image.intermediate = I;
        out.image.activation = activation;
        out.image.down_a4 = full;
        out.image.smooth_down = !down_rms.empty();
        if (streaming) {
            // Resident: the step table only (gate / up steps, then down steps: the order of grouped_iu4a4_csr::stream_image).
            std::vector<std::uint8_t> table(rot::step_table_floats(E, H, I, full) * 4U);
            const std::size_t gu = std::size_t{E} * i4::rot_step_count(H, 2U * I) * 4U;
            std::copy_n(host[0].bytes.data() + host[0].code_region, gu, table.data());
            if (full) std::copy_n(host[2].bytes.data() + host[2].code_region, table.size() - gu, table.data() + gu);
            host[0].bytes = {};
            host[2].bytes = {};
            auto device = upload(table, "W4A4 expert step table");
            out.image.steps[0] = reinterpret_cast<const float*>(device.base);
            if (full) out.image.steps[1] = reinterpret_cast<const float*>(device.base + gu);
            model->owners.push_back(std::move(device.owner));
            auto& st = out.image.stream;
            st.gate = reinterpret_cast<const std::uint8_t*>(runtime[0]->address);
            st.up = reinterpret_cast<const std::uint8_t*>(runtime[1]->address);
            st.down = full ? reinterpret_cast<const std::uint8_t*>(runtime[2]->address) : nullptr;
            st.gate_up_type = type[0];
            st.down_type = type[2];
            st.gate_up_row_bytes = row_bytes[0];
            st.gate_up_expert_bytes = std::size_t{I} * row_bytes[0];
            st.down_row_bytes = row_bytes[2];
            st.down_expert_bytes = std::size_t{H} * row_bytes[2];
            const auto keep = [&](const std::vector<float>& v, const char* what) {
                std::vector<std::uint8_t> bytes(v.size() * 4U);
                std::copy_n(reinterpret_cast<const std::uint8_t*>(v.data()), bytes.size(), bytes.data());
                auto d = upload(bytes, what);
                model->owners.push_back(std::move(d.owner));
                return reinterpret_cast<const float*>(d.base);
            };
            if (!gate_s.empty()) st.gate_s = keep(gate_s, "W4A4 gate/up smoothing factors (s)");
            if (!down_s_all.empty()) {
                std::vector<float> inv(down_s_all.size());
                for (std::size_t i = 0; i < inv.size(); ++i) inv[i] = 1.0F / down_s_all[i];
                st.down_s = keep(down_s_all, "W4A4 down smoothing factors (s)");
                st.down_inv = keep(inv, "W4A4 down smoothing factors (1/s)");
            }
            model->scratch_bytes = std::max<std::uint64_t>(model->scratch_bytes, rot::stream_layout(E, H, I, full).bytes);
            ++model->streamed_layers;
            streamed.push_back(model->layers.size());
            model->bytes += rot::step_table_floats(E, H, I, full) * 4U;
        } else {
            for (unsigned m = 0; m < 3U; ++m) {
                if (host[m].bytes.empty()) continue;
                auto device = upload(host[m].bytes, "W4A4 expert image");
                host[m].bytes = {};
                out.image.codes[m] = device.base;
                if (rotated) out.image.steps[m == 2U ? 1U : 0U] = reinterpret_cast<const float*>(device.base + host[m].code_region);
                else out.image.scales[m] = reinterpret_cast<const std::uint16_t*>(device.base + host[m].code_region);
                model->owners.push_back(std::move(device.owner));
            }
            model->bytes += i4::layer_bytes(H, I, E, layer.mode, activation);
        }
        if (!gate_s.empty()) {
            std::vector<std::uint8_t> inv(std::size_t{H} * 4U);
            auto* values = reinterpret_cast<float*>(inv.data());
            for (unsigned j = 0; j < H; ++j) values[j] = 1.0F / gate_s[j];
            auto device = upload(inv, "W4A4 gate/up smoothing factors");
            out.image.gate_inv_s = reinterpret_cast<const float*>(device.base);
            model->owners.push_back(std::move(device.owner));
            ++model->smoothed_gate_up;
        }
        if (out.image.smooth_down) ++model->smoothed_down;
        model->layers.push_back(out);
    }
    if (!streamed.empty()) {
        // ONE layer scratch (codes only) for every streamed layer, 256-byte aligned (hipMalloc).
        void* device = nullptr;
        hip_check(hipMalloc(&device, static_cast<std::size_t>(model->scratch_bytes)), "W4A4 stream scratch");
        model->owners.push_back(std::shared_ptr<void>(device, [](void* p) { (void)hipFree(p); }));
        for (const auto at : streamed) model->layers[at].image.stream.scratch = static_cast<std::uint8_t*>(device);
        model->bytes += model->scratch_bytes;
    }
    mapped.validate_unchanged();
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    const auto gate_recipe = lowprec::a4::identity(i4::effective(plan.recipe, lowprec::a4::Projection::gate_up));
    const auto down_recipe = lowprec::a4::identity(i4::effective(plan.recipe, lowprec::a4::Projection::down));
    std::string smooth;
    if (plan.recipe.smooth_down || plan.recipe.smooth_gate_up)
        smooth = "; smoothing folded: down " + std::to_string(model->smoothed_down) + ", gate/up " +
                 std::to_string(model->smoothed_gate_up) + " layers (" + std::to_string(smooth_missing) +
                 " without calibration moments keep the unsmoothed image)";
    std::fprintf(stderr, "MoE W4A4 expert images: arm %s, %zu layers (%u kept on their incumbent kernels by the a4_policy), "
                         "%.2f GiB, recipe gate/up %s down %s (%s)%s%s, built in %.1f s\n",
                 std::string(i4::word(arm)).c_str(), model->layers.size(), plan.policy_layers,
                 static_cast<double>(model->bytes) / (1024.0 * 1024.0 * 1024.0), gate_recipe.data(), down_recipe.data(),
                 std::string(i4::identity(activation, plan.recipe.weight)).c_str(),
                 plan.recipe.group_differs ? "; the policy's activation group differs from the form's" : "", smooth.c_str(), seconds);
    binding_.moe_w4a4 = std::move(model);
}

// Calibration tap of the routed experts (STRIX_IU4_TAP_DIR; capture: moe_q4k_a8::known_rows, the grouped WMMA prompt
// MoE): opens the shared tap and names the gate, up and down tensors of every layer of a class geometry by their
// resident addresses, so the prompt step can record the rows that feed them.
std::uint32_t HipModelResidency::prepare_moe_tap(const ModelManifest& manifest, const std::string& dir) {
    if (dir.empty()) return 0U;
    if (!q6p::iu4::tap_active()) q6p::iu4::tap_open(dir);
    const auto plan = moe_w4a4::plan(manifest, {i4::Arm::p1, true, i4::Activation::plain, true}, true);
    std::uint32_t layers = 0;
    for (const auto& layer : plan.layers) {
        const std::uint32_t index[3] = {layer.gate, layer.up, layer.down};
        const RuntimeTensorBinding* runtime[3]{};
        bool resident = true;
        for (unsigned m = 0; m < 3U; ++m) {
            runtime[m] = find_runtime_tensor_binding(binding_, index[m]);
            resident = resident && runtime[m] && runtime[m]->address;
        }
        if (!resident) continue;
        for (unsigned m = 0; m < 3U; ++m) {
            const unsigned k = m == 2U ? layer.intermediate : layer.hidden, n = m == 2U ? layer.hidden : layer.intermediate;
            static_cast<void>(q6p::iu4::tap_name(reinterpret_cast<const void*>(runtime[m]->address), manifest.tensors[index[m]].name, n, k));
        }
        ++layers;
    }
    std::fprintf(stderr, "MoE calibration tap open at %s: %u routed-expert layers named (gate/up input rows and SwiGLU output "
                         "rows of the grouped WMMA prompt MoE are recorded; the W4A4 body does not run)\n", dir.c_str(), layers);
    return layers;
}
}  // namespace strix
