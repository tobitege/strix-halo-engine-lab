#pragma once

#include "inkling2_mini_forward_backend.hpp"
#include "weight/resident_expert_stager.hpp"

#include <array>
#include <filesystem>

namespace strix::inkling2 {

// The resident upload of the Mini text weights into `storage` (plan.bytes() long) and the views bound over it: the one
// the decoder runs, shared with the operand-class fixture so that nothing in it is a second copy. On CUDA the staged
// attention tensors are then certified (the declaration the attention linears read) through the shared bounded scan:
// in chunks, no host copy of a whole tensor; no scan scratch leaves the certificate empty (three planes) and the load
// complete. The HIP load path is unchanged.
[[nodiscard]] inline MiniResidentWeights upload_mini_resident_weights(const MiniResidentWeightPlan& plan,
                                                                      std::span<std::uint8_t> storage,
                                                                      [[maybe_unused]] mini_gpu::Stream stream,
                                                                      std::span<const std::uint8_t> cold = {},
                                                                      [[maybe_unused]] bool packed_attention = false) {
    weight::ResidentWeightUploader uploader;
    core::WeightSliceLoader loader(uploader, {});
    auto weights = MiniResidentWeights::bind(plan, storage, {}, cold);
    loader.load_resident(plan.slices(), storage);
#if !defined(__HIPCC__)
    core::Bf16StagedScan scan;
    if (!packed_attention) weights.certify_attention(scan, [&](std::span<const std::uint16_t> staged, std::span<std::uint16_t> host) {
        mini_gpu::copy(host.data(), staged.data(), staged.size_bytes(), mini_gpu::device_to_host, stream);
        mini_gpu::synchronize(stream);
    });
#endif
    return weights;
}
class MiniResidentWeightStorage {
public:
    explicit MiniResidentWeightStorage(const MiniResidentWeightPlan& plan)
        : weight_plan_(plan), weight_storage_(plan.bytes()), experts_(plan.narrow_bytes(), plan.cold_bytes()) {}

    [[nodiscard]] static MiniResidentWeightPlan read_plan(const std::string& path, weight::RoleStorage storage,
                                                          const MiniLowBitRows& lowbit, bool narrow_experts,
                                                          bool sp3_experts, unsigned cold_layers,
                                                          MiniTensorWeights tensor_formats,
                                                          const serve::ResidentHeadPolicy& head_policy,
                                                          weight::microscaled::Nvfp4ScaleSearch narrow_policy,
                                                          const std::filesystem::path& affine_dir, bool keep_checkpoint_experts = false) {
        const auto roles = profile::resolve_resident_weight_roles(tensor_formats, storage, lowbit.inherited_pack);
        const bool pack_replaced = roles.head_replaced || roles.attention_replaced || roles.gate_replaced;
        if (pack_replaced) {
            std::cerr << "strix-weight-roles/v1 tensor_over_compact head=" << roles.head_replaced
                      << " attention=" << roles.attention_replaced << " gate=" << roles.gate_replaced << '\n';
        }
#if !defined(__HIPCC__)
        if (sp3_experts || !affine_dir.empty()) throw std::invalid_argument("Inkling 2 Mini: SP3/affine4 expert decode requires HIP");
#else
        if (!affine_dir.empty() && !lowprec::supports_moe_projection(mini_integer::device_caps(),
                {weight::microscaled::MatrixFormat::affine4, lowprec::MoeProjectionBody::packed_bf16}))
            throw std::invalid_argument("Inkling 2 Mini: affine4 expert decode requires an RDNA WMMA device");
#endif
        MiniTextWeights source;
        const auto status = source.open(path);
        if (!status) throw std::runtime_error(status.detail);
        const auto* pack = pack_replaced && !roles.has_compact() ? nullptr : lowbit.admitted.get();
        auto plan = MiniResidentWeightPlan::make(source, roles.compact, MiniForwardBackend::resident_row_pitch_rule(),
                                                 narrow_experts, pack, lowbit.decode_only,
                                                 narrow_policy, sp3_experts, cold_layers,
                                                 mini_replaced_tensor_weights(tensor_formats, head_policy), affine_dir,
                                                 keep_checkpoint_experts);
        if (pack) {
            std::cerr << "strix-lowbit-pack/v2 calibrated identity " << hex_prefix(pack->identity(), 32U)
                      << " matrices " << plan.prepacked() << '/' << pack->entries().size();
            // An SP4T head beside the BF16 image is a fixed decode image (resident_compact_weight_pass): every decode
            // and verify width reads it; other decode-only packs keep the 1..kMiniLowBitStepBand row band.
            if (lowbit.decode_only)
                std::cerr << (roles.compact.head == weight::kSP4TWeightStorage
                    ? " image bf16+lowbit decode+verify every width (prefill bf16)"
                    : " image bf16+lowbit decode widths 1.." + std::to_string(kMiniLowBitStepBand) + " (prefill bf16)");
            std::cerr << '\n';
        }
        return plan;
    }

private:
    [[nodiscard]] static std::string hex_prefix(const weight::Digest256& digest, std::size_t bytes = 8U) {
        std::string out;
        for (std::size_t i = 0; i < bytes && i < digest.bytes.size(); ++i) {
            out += "0123456789abcdef"[digest.bytes[i] >> 4U];
            out += "0123456789abcdef"[digest.bytes[i] & 15U];
        }
        return out;
    }

public:
    void load_cold_experts(mini_gpu::Stream stream, unsigned layer) {
        experts_.load_cold(weight_plan_, stream, layer);
    }

    [[nodiscard]] MiniResidentWeights upload(mini_gpu::Stream stream, bool controller_one_plane, [[maybe_unused]] const MiniLowBitRows& lowbit,
                                                     bool packed_attention) {
        auto weights = upload_mini_resident_weights(weight_plan_, weight_storage_.span(), stream, experts_.cold_storage(), packed_attention);
#if defined(__HIPCC__)
        static_cast<void>(controller_one_plane);
        weights.bind_sp4_split_k(lowbit.sp4_split_k_units);
        weight::certify_resident_folded_scale(weights, lowbit.arithmetic, lowbit.timing.has_value(), kMiniProfile.ladder,
            stream, [](unsigned layer, unsigned role) {
                return layer == kPhysicalLayers ? "head" : "layer=" + std::to_string(layer) +
                    " projection=" + std::to_string(role);
            }, std::cerr);
#else
        // CUDA certifies the staged controller weights rather than re-reading the checkpoint.
        if (controller_one_plane)
            weights.certify_controller([&](std::span<const std::uint16_t> staged, std::span<std::uint16_t> host) {
                mini_gpu::copy(host.data(), staged.data(), staged.size_bytes(), mini_gpu::device_to_host, stream);
                mini_gpu::synchronize(stream);
            });
#endif
        experts_.upload(weight_plan_, weights, kExpertLayout, stream, std::cerr);
        return weights;
    }

private:
    static constexpr std::array kExpertProjections{MiniExpertProjection::gate_up, MiniExpertProjection::down};
    static constexpr weight::ResidentExpertLayout<MiniExpertProjection> kExpertLayout{
        kPhysicalLayers, kExpertProjections, MiniResidentWeightPlan::narrowed, "Inkling 2 Mini"};
    const MiniResidentWeightPlan& weight_plan_;
    mini_gpu::Buffer<std::uint8_t> weight_storage_;
    weight::ResidentExpertStager experts_;
};

}  // namespace strix::inkling2
