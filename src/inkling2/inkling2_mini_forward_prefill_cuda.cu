#include "inkling2_mini_forward_backend.hpp"

namespace strix::inkling2 {

void MiniForwardBackend::build_prompt_fp8(bool full_attention) {
    namespace fp8 = core::dense_prefill;
    const std::span<const MiniAttentionProjection> roles = full_attention
        ? std::span<const MiniAttentionProjection>(attn_core::kPromptFp8AttentionRoles)
        : std::span<const MiniAttentionProjection>(attn_core::kPromptFp8Roles);
    std::size_t code_count = 0U, scale_count = 0U;
    unsigned widest = 0U;
    for (const auto role : roles) {
        const auto spec = mini_attention_projection_spec(role);
        const auto pitch = fp8::row_e4m3_padded_k(spec.input_width);
        code_count += pitch * spec.output_width;
        scale_count += spec.output_width;
        widest = std::max(widest, static_cast<unsigned>(pitch));
    }
    auto packed = std::make_unique<PromptFp8Weights>(code_count * kPhysicalLayers, scale_count * kPhysicalLayers,
                                                     max_rows_, widest, roles.size(), full_attention);
    auto* codes = packed->weight_codes.data();
    auto* scales = packed->weight_scales.data();
    auto* weight_failure = packed->weight_failures.data();
    for (unsigned layer = 0; layer < kPhysicalLayers; ++layer) {
        const auto prefix = "layers." + std::to_string(layer) + ".";
        auto& bindings = packed->bindings[layer];
        for (std::size_t i = 0; i < roles.size(); ++i) {
            const auto spec = mini_attention_projection_spec(roles[i]);
            const auto matrix = weights_.bf16(prefix + std::string(spec.tensor_suffix));
            if (matrix.size() != std::size_t{spec.input_width} * spec.output_width)
                throw std::invalid_argument("Inkling 2 Mini: invalid FP8 attention source extent");
            const auto pitch = fp8::row_e4m3_padded_k(spec.input_width);
            const cuda_core::DenseE4m3Image image{codes, scales, weight_failure++, pitch, sizeof(float)};
            check(cuda_core::dense_big_pack_e4m3_rows(matrix.data(), std::size_t{spec.input_width} * sizeof(std::uint16_t),
                lowprec::Format::bf16, spec.output_width, spec.input_width, image, stream_));
            bindings[i] = {matrix.data(), spec.output_width, spec.input_width, image};
            codes += pitch * spec.output_width;
            scales += spec.output_width;
        }
    }
    std::vector<unsigned> failures(packed->weight_failures.span().size());
    mini_gpu::copy(failures.data(), packed->weight_failures.data(), failures.size() * sizeof(unsigned),
                   mini_gpu::device_to_host, stream_);
    mini_gpu::synchronize(stream_);
    if (std::ranges::any_of(failures, [](unsigned flag) { return flag != 0U; }))
        throw std::invalid_argument("Inkling 2 Mini: nonfinite FP8 attention weights");
    prompt_fp8_ = std::move(packed);
}

}  // namespace strix::inkling2
