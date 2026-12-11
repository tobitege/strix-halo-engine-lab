// Loader of the H32 IQ4_NL images of the routed experts (TURBO lever prompt_moe_h32; model strix/moe/h32_image.hpp,
// rule strix/moe/h32_repack.hpp). Setup only: each layer's stored gate / up / down tensors are dequantized on the host from
// the mapped file (strix::ggml_dequant, the format's reference arithmetic), every K32 block is encoded in the H32 basis
// (moe_core::h32::encode_block, the converter's rule), one expert per worker, and each matrix is uploaded to one device
// allocation. The stored tensors stay resident and remain the source of decode and of every layer without an image.
#include "strix/hip_model_residency.hpp"
#include "strix/hip_check.hpp"
#include "strix/moe/h32_image.hpp"
#include "strix/moe/h32_repack.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <exception>
#include <mutex>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

namespace strix {

std::uint32_t HipModelResidency::prepare_moe_h32(const MappedModelFile& mapped, const ModelManifest& manifest) {
    namespace h32 = moe_core::h32;
    if (binding_.moe_h32) throw std::logic_error("H32 expert images already installed");
    if (binding_.model_content_identity != mapped.content_identity())
        throw std::invalid_argument("H32 expert images: model hash differs");
    mapped.validate_unchanged();
    const auto started = std::chrono::steady_clock::now();
    const auto layers = h32::image_layers(manifest);
    auto model = std::make_shared<h32::ImageModel>();
    const auto* file = reinterpret_cast<const std::byte*>(mapped.base_address());
    std::vector<std::uint8_t> host;
    for (const auto& layer : layers) {
        const std::uint32_t index[3] = {layer.gate, layer.up, layer.down};
        const RuntimeTensorBinding* runtime[3]{};
        bool resident = true;
        for (unsigned m = 0; m < 3U; ++m) {
            const auto& t = manifest.tensors[index[m]];
            runtime[m] = find_runtime_tensor_binding(binding_, index[m]);
            resident = resident && runtime[m] && runtime[m]->address && runtime[m]->bytes == t.byte_size &&
                       t.absolute_offset <= mapped.bytes() && t.byte_size <= mapped.bytes() - t.absolute_offset;
        }
        if (!resident) continue;  // the launcher finds no image of this layer and keeps the stored tensors
        h32::ImageModel::Layer out;
        out.gate = runtime[0]->address;
        out.up = runtime[1]->address;
        out.down = runtime[2]->address;
        out.experts = layer.experts;
        out.hidden = layer.hidden;
        out.intermediate = layer.intermediate;
        for (unsigned m = 0; m < 3U; ++m) {
            const auto& t = manifest.tensors[index[m]];
            const std::size_t k = m == 2U ? layer.intermediate : layer.hidden, n = m == 2U ? layer.hidden : layer.intermediate;
            const std::size_t in_expert = n * ggml_dequant::row_bytes(t.ggml_type, k), out_expert = n * h32::image_row_bytes(k);
            host.assign(out_expert * layer.experts, 0U);
            const std::span<const std::byte> source(file + t.absolute_offset, static_cast<std::size_t>(t.byte_size));
            std::atomic<unsigned> next{0};
            std::exception_ptr failure;
            std::mutex failure_mutex;
            const auto work = [&] {
                try {
                    for (unsigned e = next.fetch_add(1U); e < layer.experts; e = next.fetch_add(1U))
                        h32::repack_rows(t.ggml_type, source.subspan(e * in_expert, in_expert), n, k,
                                         std::span<std::uint8_t>(host.data() + e * out_expert, out_expert));
                } catch (...) {
                    const std::lock_guard lock(failure_mutex);
                    if (!failure) failure = std::current_exception();
                    next.store(layer.experts);
                }
            };
            const unsigned threads = std::clamp(std::thread::hardware_concurrency(), 1U, 32U);
            std::vector<std::thread> pool;
            for (unsigned i = 1; i < threads; ++i) pool.emplace_back(work);
            work();
            for (auto& th : pool) th.join();
            if (failure) std::rethrow_exception(failure);
            void* device = nullptr;
            hip_check(hipMalloc(&device, host.size()), "H32 expert image");
            model->owners.push_back(std::shared_ptr<void>(device, [](void* p) { (void)hipFree(p); }));
            hip_check(hipMemcpy(device, host.data(), host.size(), hipMemcpyHostToDevice), "H32 expert image upload");
            out.image[m] = static_cast<const std::uint8_t*>(device);
            model->bytes += host.size();
        }
        model->layers.push_back(out);
    }
    std::vector<std::uint8_t>().swap(host);
    mapped.validate_unchanged();
    model->seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::fprintf(stderr, "MoE H32 expert images (%s, prompt MoE only; stored experts keep decode): %zu of %zu layers, "
                         "%.2f GiB, built in %.1f s\n",
                 std::string(h32::version).c_str(), model->layers.size(), layers.size(),
                 static_cast<double>(model->bytes) / (1024.0 * 1024.0 * 1024.0), model->seconds);
    const auto imaged = static_cast<std::uint32_t>(model->layers.size());
    binding_.moe_h32 = std::move(model);
    return imaged;
}

}  // namespace strix
