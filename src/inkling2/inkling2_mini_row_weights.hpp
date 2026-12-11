#pragma once

#include "core/lowprec_resident_projection.hpp"
#include "strix/env_flags.hpp"
#include "strix/serve/prefill_group.hpp"
#include "inkling2_mini_attention_prepare.hpp"
#include "inkling2_mini_checkpoint.hpp"
#include "inkling2_mini_resident_weights.hpp"
#include "inkling2_mini_weight_options.hpp"

#include <array>
#include <iostream>

namespace strix::inkling2 {

namespace tensor_projection = lowprec::resident_projection;

// The model's qkvr is stored as six separate tensors. Both logical visits
// share each physical layer's image.
[[nodiscard]] inline lowprec::TensorWeight mini_projection_format(MiniTensorWeights formats,
    MiniAttentionProjection role) {
    using Role = MiniAttentionProjection;
    if (role == Role::query || role == Role::key || role == Role::value || role == Role::relative ||
        role == Role::sink || role == Role::output_gate) return formats.qkvr;
    return role == Role::output ? formats.wo : lowprec::TensorWeight::bf16;
}

[[nodiscard]] inline std::vector<std::string> mini_replaced_tensor_weights(MiniTensorWeights formats,
    const serve::ResidentHeadPolicy& head_policy) {
    std::vector<std::string> names;
    if (head_policy.weight != lowprec::TensorWeight::bf16 && !head_policy.retain_bf16())
        names.emplace_back("unembed.weight");
    if (!formats.attention_policy().replaces_bf16()) return names;
    for (unsigned layer = 0U; layer < kPhysicalLayers; ++layer) {
        const auto prefix = "layers." + std::to_string(layer) + ".";
        for (unsigned i = 0U; i < attn_core::ResidentPreparedGqaWeights::role_count; ++i) {
            const auto role = static_cast<MiniAttentionProjection>(i);
            if (mini_projection_format(formats, role) != lowprec::TensorWeight::bf16)
                names.push_back(prefix + std::string(mini_attention_projection_spec(role).tensor_suffix));
        }
    }
    return names;
}

class MiniTargetTensorWeights {
    using Image = tensor_projection::Image;

public:
    using Layer = std::array<std::unique_ptr<Image>, attn_core::ResidentPreparedGqaWeights::role_count>;

    MiniTargetTensorWeights(const std::string& checkpoint, MiniTensorWeights formats,
        const serve::ResidentHeadPolicy& head_policy,
        unsigned max_rows, unsigned head_rows, tensor_projection::gpu::Stream stream)
        : head_fixed_(head_policy.fixed_int8()),
          attention_prompt_bf16_(!formats.attention_policy().use_tensor(serve::ResidentAppendKind::prefill, max_rows)) {
        MiniTextWeights source;
        if (const auto status = source.open(checkpoint); !status) throw std::runtime_error(status.detail);
        const auto device = tensor_projection::Device::current();
        tensor_projection::TargetWorkspaceShapes scratch;
        lowprec::w6::Pack w6_pack(formats.w6_head || formats.w6_attention
            ? envcfg::text("STRIX_TENSOR_W6_TARGET_PACK") : nullptr);
        std::size_t packed_bytes = 0U, source_bytes = 0U;
        unsigned band_images = 0U;
        const auto load = [&](std::string_view name, lowprec::TensorWeight format, unsigned n, unsigned k,
                              unsigned projection_rows, lowprec::TensorSchedule schedule, bool activation8,
                              bool attention_candidate, lowprec::TensorActivationPolicy activation_policy,
                              tensor_projection::WorkspaceShape& workspace_shape, unsigned short_w8a8_rows = 0U) {
            const auto full_name = std::string(kMiniTextTensorPrefix) + std::string(name);
            const auto* tensor = source.find(full_name);
            if (!tensor || tensor->wire_dtype != "BF16" || tensor->shape.rank != 2U ||
                tensor->shape.dims[1] != k || tensor->shape.dims[0] < n)
                throw std::invalid_argument("invalid BF16 source for tensor format " + std::string(name));
            weight::Slice rows;
            if (const auto status = weight::subslice(tensor->payload, {0U, std::uint64_t{n} * k * sizeof(std::uint16_t)},
                                                     rows); !status)
                throw std::runtime_error(status.detail);
            const auto packed = format == lowprec::TensorWeight::w6_group32
                ? w6_pack.find(full_name, *tensor, n, k) : std::nullopt;
            // W6 scale policy from the shared resolver (profile::apply_tensor_w6 -> weight::cuda_w6_post_scale).
            auto image = Image::load(format, device, rows, n, k, stream, activation8, schedule, packed,
                                     attention_candidate, activation_policy, false, false, formats.w6_post_scale,
                                     formats.w6_register_b && schedule == lowprec::TensorSchedule::w6_tiled_attention, short_w8a8_rows);
            image->include_workspace(workspace_shape, projection_rows);
            band_images += static_cast<unsigned>(formats.w8a8_band && image->bind_w8a8_band(device));
            packed_bytes += image->bytes();
            source_bytes += tensor->payload.range.bytes;
            return image;
        };
        using enum lowprec::TensorSchedule;
        if (formats.head != lowprec::TensorWeight::bf16)
            head = load("unembed.weight", formats.head, kOutputVocabulary, kHiddenWidth,
                        head_policy.workspace_rows(head_rows),
                        formats.w6_head ? w6_decode : incumbent, formats.head_activation8(),
                        false, head_policy.activation, scratch.head, head_policy.short_w8a8_rows());
        bool native_fp8_attention = false;
        [[maybe_unused]] unsigned register_b_images = 0U;
#if !defined(__HIPCC__)
        unsigned fused_attention_images = 0U;
#endif
        if (formats.attention()) {
            for (unsigned layer = 0U; layer < kPhysicalLayers; ++layer) {
                const auto prefix = "layers." + std::to_string(layer) + ".";
                auto& bindings = layers[layer];
                for (std::size_t i = 0U; i < bindings.size(); ++i) {
                    const auto role = static_cast<MiniAttentionProjection>(i);
                    const auto format = mini_projection_format(formats, role);
                    if (format == lowprec::TensorWeight::bf16) continue;
                    const auto spec = mini_attention_projection_spec(role);
                    const auto schedule = formats.w6_tiled_attention ? w6_tiled_attention :
                        formats.w6_attention && role == MiniAttentionProjection::output ? w6_attention_output : attention;
                    bindings[i] = load(prefix + std::string(spec.tensor_suffix), format,
                                       spec.output_width, spec.input_width, max_rows, schedule, formats.activation8,
                                       formats.attention_native_candidate(), formats.attention_activation_policy(),
                                       scratch.attention);
                    native_fp8_attention |= bindings[i]->activation(1U) == lowprec::TensorActivation::e4m3_row;
#if defined(__HIPCC__)
                    register_b_images += static_cast<unsigned>(bindings[i]->register_b_bound());
#endif
#if !defined(__HIPCC__)
                    fused_attention_images += static_cast<unsigned>(bindings[i]->fused_w8a16());
#endif
                }
#if defined(__HIPCC__)
                using Role = MiniAttentionProjection;
                const auto image = [&](Role role) { return bindings[static_cast<std::size_t>(role)].get(); };
                const std::array<const Image*, 6> qkvr{image(Role::query), image(Role::relative), image(Role::sink),
                    image(Role::output_gate), image(Role::key), image(Role::value)};
                Image::include_group_workspace(scratch.attention, max_rows, qkvr);
#endif
            }
        }
        // TURBO row band: when every attention image binds it, the attention codes cover the full shared chunk, so a
        // wide verify pass (up to 512 rows) runs each same-input projection call as one quantiser plus one band launch
        // per projection instead of one such set per 64-row slice. Any unbound image keeps the planned 64-row chunk.
        unsigned attention_w8a8_rows = 0U;
        if (formats.w8a8_band && formats.attention()) {
            bool every = true, any = false;
            for (const auto& bindings : layers)
                for (const auto& image : bindings)
                    if (image) {
                        any = true;
                        every = every && image->band_bound();
                    }
            if (every && any) {
                for (const auto& bindings : layers)
                    for (const auto& image : bindings)
                        if (image) image->include_band_workspace(scratch.attention);
                attention_w8a8_rows = lowprec::tensor_w8a8_workspace_rows(true, max_rows);
            }
        }
#if defined(__HIPCC__)
        workspaces = std::make_unique<tensor_projection::TargetWorkspaces>(scratch);
#else
        const bool wide_batch = attention_w8a8_rows != 0U && tensor_projection::wide_attention_batch_requested();
        workspaces = std::make_unique<tensor_projection::TargetWorkspaces>(scratch, wide_batch);
#endif
        std::cerr << "strix-tensor-formats/v1 head " << tensor_projection::storage_id(formats.head).name
                  << " qkvr " << tensor_projection::storage_id(formats.qkvr).name
                  << " wo " << tensor_projection::storage_id(formats.wo).name << " packed_bytes " << packed_bytes
                  << " source_bytes " << source_bytes
                  << " workspace_bytes " << scratch.bytes()
                  << " activation " << (formats.activation8 ? lowprec::kTensorW8A8Identity : "bf16")
                  << " head_activation " << (head && head->activation(lowprec::kTensorW8A16MaxRows + 1U) !=
                      lowprec::TensorActivation::bf16 ? lowprec::kTensorW8A8Identity : "bf16")
                  << " attention_schedule " << (formats.w6_tiled_attention ? lowprec::kW6TiledAttentionIdentity :
                      formats.attention_candidate ? lowprec::kTensorAttentionIdentity : "incumbent")
                  << " attention_single_activation " << (native_fp8_attention ? "e4m3" : "bf16");
        if (formats.w8a8_band)
            std::cerr << " wide_rows_body " << lowprec::kTensorW8A8BandIdentity << " band_images " << band_images
                      << " attention_w8a8_rows " << attention_w8a8_rows;
        // Only tensors actually bound to the register-B kernel are named (count of bound attention images).
        if (register_b_images != 0U)
            std::cerr << " attention_kernel " << lowprec::w6::kRegisterBIdentity << " bound " << register_b_images;
#if !defined(__HIPCC__)
        // Fixed INT8 head: the body of its rows above kTensorW8A16MaxRows (row band when bound, else the staged tile).
        if (head && head_policy.fixed_int8() &&
            head_policy.activation == lowprec::TensorActivationPolicy::fixed_int8)
            std::cerr << " head_wide_body " << (head->band_bound() ? lowprec::kTensorW8A8BandIdentity : "tile-32x32");
        if (head_policy.banded_cuda()) {
            if (head_policy.retain_bf16() && !head_policy.all_rows)
                std::cerr << " head_w8a8_rows " << lowprec::kTensorW8A16MaxRows + 1U << '-'
                          << lowprec::kTensorCudaHeadW8A8MaxRows;
            else
                std::cerr << " head_w8a8_rows " << lowprec::kTensorW8A16MaxRows + 1U << "+ head_short "
                          << (head_policy.wide_rows_only() ? "bf16"
                              : head->fused_w8a16() ? "w8a16-fused@1" : "w8a16-staged@1");
        }
        std::cerr << " attention_fused_w8a16_images " << fused_attention_images;
        if (wide_batch)
            std::cerr << " attention_wide_batch_extra_bytes " <<
                (tensor_projection::kWideProjectionInputs - 1U) *
                (scratch.attention.a8_codes + scratch.attention.a8_scales * sizeof(float));
        if (formats.attention_policy().retain_bf16())
            std::cerr << " attention_prefill bf16 attention_decode " << lowprec::kTensorCudaW8AttentionIdentity
                      << " attention_decode_activation " << (native_fp8_attention ? "e4m3" : "bf16");
        if (head_policy.short_w8a8_rows() != 0U)
            std::cerr << " head_identity " << serve::kResidentShortInt8HeadIdentity
                      << " head_short_w8a8_rows 1-" << head_policy.short_w8a8_rows();
        else if (const auto identity = head_policy.fixed_identity(); !identity.empty())
            std::cerr << " head_identity " << identity
                      << " head_fused_a16 " << (head && head->fused_w8a16());
#endif
        std::cerr << '\n';
    }

    [[nodiscard]] static const Image* find(const Layer& layer, const weight::ResidentMatrixView& view) {
        for (const auto& member : layer)
            if (member && member->matrix().bytes.data() == view.bytes.data()) return member.get();
        return nullptr;
    }

    [[nodiscard]] attn_core::ResidentPreparedGqaWeights attention(
        const MiniResidentWeights& weights, LayerVisit visit, const float* lag) const {
        attn_core::ResidentPreparedGqaWeights bound{};
        const auto prefix = "layers." + std::to_string(visit.physical_layer) + ".";
        const bool full = is_full_attention(visit.physical_layer);
        for (std::size_t i = 0U; i < bound.matrix.size(); ++i) {
            const auto role = static_cast<MiniAttentionProjection>(i);
            if (!full && (role == MiniAttentionProjection::key_taps || role == MiniAttentionProjection::value_taps))
                continue;
            const auto& image = layers[visit.physical_layer][i];
            if (image) {
                bound.matrix[i] = image->matrix();
                continue;
            }
            const auto name = prefix + std::string(mini_attention_projection_spec(role).tensor_suffix);
            if (role == MiniAttentionProjection::output) {
                const auto view = weights.bf16_rows(name);
                const auto bytes = static_cast<std::size_t>(view.rows * view.row_bytes);
                bound.matrix[i] = weight::ResidentMatrixView{
                    {reinterpret_cast<const std::uint8_t*>(view.data), bytes}, weight::kBf16WeightStorage,
                    view.rows, view.columns, view.row_bytes};
            } else {
                bound.matrix[i] = weights.bf16(name).data();
            }
        }
        bound.query_gain = weights.bf16(prefix + "attn.q_l2_clip.scale").data();
        bound.relative_gain = weights.bf16(prefix + "attn.rel_l2_clip.scale").data();
        bound.key_convolution = lag;
        bound.value_convolution = lag + kKvWidth * kConvTaps;
        return bound;
    }

    // Grouped prefill may bind these images only when every image a prompt pass reads gives a row the same bits at
    // every call height up to max_rows (serve::prompt_group_tensor_rows_invariant).
    [[nodiscard]] bool prompt_group_rows_invariant(unsigned max_rows) const noexcept {
        serve::PromptGroupTensorImages images{.head_bound = head != nullptr, .head_fixed = head_fixed_,
                                              .attention_prompt_bf16 = attention_prompt_bf16_};
        images.head_rows_invariant = head && head->rows_invariant(max_rows);
        bool every = true;
        for (const auto& layer : layers)
            for (const auto& image : layer)
                if (image) {
                    images.attention_bound = true;
                    every = every && image->rows_invariant(max_rows);
                }
        images.attention_rows_invariant = every;
        return serve::prompt_group_tensor_rows_invariant(images);
    }

    std::array<Layer, kPhysicalLayers> layers;
    std::unique_ptr<Image> head;
    std::unique_ptr<tensor_projection::TargetWorkspaces> workspaces;

private:
    bool head_fixed_{};
    bool attention_prompt_bf16_{};
};

} // namespace strix::inkling2
