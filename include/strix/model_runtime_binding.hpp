#pragma once

#include "strix/model_manifest.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <memory>
#include <string_view>
#include <vector>

namespace strix {
namespace qwen_moe_prepared { struct Model; }
namespace moe_core::grouped_iu4_g64 { struct Model; }
namespace moe_core::h32 { struct ImageModel; }

struct ModelContentIdentity {
    std::array<std::uint8_t, 32> bytes{};

    [[nodiscard]] bool valid() const noexcept;

    friend constexpr bool operator==(
        const ModelContentIdentity&,
        const ModelContentIdentity&) = default;
};

enum class RuntimeTensorStorage {
    resident,
    file_mapped,
    registered_file_mapped,
    repacked_cache,
    remote,
};

struct RuntimeTensorBinding {
    std::uint32_t tensor_index = 0;
    RuntimeTensorStorage storage =
        RuntimeTensorStorage::resident;
    std::uintptr_t address = 0;
    std::uint64_t bytes = 0;
    std::uint64_t allocation_generation = 0;
    std::uint32_t owner_node = 0;
    // Optional resident view of the same matrix and extent, valid for the
    // lifetime of this binding's allocation generation.
    std::uintptr_t q8_planes4_address = 0;
};

struct ModelRuntimeBinding {
    std::uint64_t manifest_layout_identity = 0;

    // Content identity is supplied by the loader after hashing all
    // execution-relevant model files. This is deliberately separate from the
    // manifest layout identity.
    ModelContentIdentity model_content_identity;

    std::vector<RuntimeTensorBinding> tensors;
    // Optional setup-owned prepared operands; original bindings remain the decode source.
    std::shared_ptr<const qwen_moe_prepared::Model> qwen_moe_prepared;
    // Optional setup-owned integer W4A4 g64 images of the routed experts (moe_core/grouped_iu4_g64.hpp), keyed by the
    // resident addresses of the stored tensors; the stored tensors remain the source of every other path.
    std::shared_ptr<const moe_core::grouped_iu4_g64::Model> moe_w4a4;
    // Optional setup-owned H32 IQ4_NL images of the routed experts (strix/moe/h32_image.hpp, TURBO prompt_moe_h32), keyed
    // the same way; prompt MoE only, the stored tensors stay the decode source.
    std::shared_ptr<const moe_core::h32::ImageModel> moe_h32;
};

[[nodiscard]] bool runtime_tensor_gpu_visible(
    RuntimeTensorStorage storage) noexcept;

[[nodiscard]] bool runtime_tensor_file_backed(
    RuntimeTensorStorage storage) noexcept;

void validate_model_runtime_binding(
    const ModelManifest& manifest,
    const ModelRuntimeBinding& binding);

[[nodiscard]] const RuntimeTensorBinding*
find_runtime_tensor_binding(
    const ModelRuntimeBinding& binding,
    std::uint32_t tensor_index) noexcept;

[[nodiscard]] const RuntimeTensorBinding*
find_runtime_tensor_binding(
    const ModelManifest& manifest,
    const ModelRuntimeBinding& binding,
    std::string_view tensor_name);

}  // namespace strix
