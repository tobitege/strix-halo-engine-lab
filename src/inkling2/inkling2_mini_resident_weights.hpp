#pragma once

#include <filesystem>
#include "strix/weight/formats/affine4_slab.hpp"
#include "inkling2_mini_checkpoint.hpp"
#include "inkling2_mini_moe_dispatch.hpp"
#include "inkling2_mini_attention_operands.hpp"
#include "inkling2_mini_controller_operands.hpp"
#include "attn_core/prepared_gqa.hpp"
#include "moe_core/grouped_sp3_repack.hpp"

#include "strix/weight/formats/microscaled_encode.hpp"
#include "strix/weight/levers.hpp"
#include "strix/weight/lowbit_pack.hpp"
#include "strix/weight/resident_slices.hpp"
#include "strix/weight/row_pitch.hpp"

#include <functional>
#include <iosfwd>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace strix::inkling2 {

using MiniResidentRange = weight::ResidentSliceRange;
using MiniReadControllerBits = std::function<void(std::span<const std::uint16_t>, std::span<std::uint16_t>)>;

inline void mini_require_calibrated_pack_matrix_count(unsigned observed, unsigned expected) {
    if (expected == 0U || observed != expected)
        throw std::runtime_error("calibrated pack matrix count mismatch: observed " + std::to_string(observed) +
                                 ", expected " + std::to_string(expected));
}

// The certificate describes the exact BF16 bytes of these resident slices. The reader transfers those slices to host.
[[nodiscard]] MiniControllerCertificate read_mini_controller_certificate(const weight::ResidentSlices& slices,
                                                                         const MiniReadControllerBits& read);

// The staged BF16 tensor of a text tensor (name without the text prefix), and the copy of a slice of it into host
// scratch (a device copy on CUDA).
using MiniStagedLookup = std::function<std::span<const std::uint16_t>(std::string_view name)>;
using MiniStagedRead = std::function<void(std::span<const std::uint16_t> staged, std::span<std::uint16_t> host)>;

// The attention certificate over staged tensors: the shared scan (core/weight_certificate.hpp) over every attention
// projection and layer norm gain the schema lists; empty (refusing) when the scan has no scratch.
[[nodiscard]] MiniAttentionCertificate certify_mini_attention(core::Bf16StagedScan& scan, const MiniStagedLookup& staged,
                                                              const MiniStagedRead& read);

class MiniResidentWeightPlan {
public:
    static constexpr std::size_t kAlignment = 256U;

    // The input has already passed the Mini text schema. NVFP4 host-only
    // sidecars are fetched separately when the resident expert views bind.
    // rule: channel-safe pitch for the BF16 attention-output rows (0 = packed); compact rows stay packed.
    // storage: per role class (attention q / k / v / o, output head): BF16, Q8_0, q4_g64 or q6_g64.
    // pack: optional calibrated low-bit sidecar (strix/weight/lowbit_pack.hpp); a q4_g64 / q6_g64 matrix it holds is
    // loaded from it instead of the load-time conversion (same format and bytes count, other codes).
    // keep_bf16: the compact roles are added beside their BF16 rows (kMiniLowBitImage names) instead of replacing them,
    // so a step can read either (a decision row's decode band); false: one image, the compact rows replace BF16.
    [[nodiscard]] static MiniResidentWeightPlan make(
        const MiniTextWeights& weights, weight::RoleStorage storage = {}, weight::RowPitchRule rule = {},
        bool narrow_experts = false, const weight::LowbitPack* pack = nullptr, bool keep_bf16 = false,
        weight::microscaled::Nvfp4ScaleSearch narrow_policy = weight::microscaled::Nvfp4ScaleSearch::mse_radius2,
        bool sp3_experts = false, unsigned cold_layers = 0U,
        std::span<const std::string> replaced = {}, const std::filesystem::path& affine_dir = {},
        bool keep_checkpoint_experts = false);
    [[nodiscard]] unsigned prepacked() const noexcept { return prepacked_; }
    [[nodiscard]] const weight::ResidentSlicePlan& slices() const { return slices_; }
    [[nodiscard]] std::size_t bytes() const { return slices_.bytes(); }
    [[nodiscard]] std::span<const MiniResidentRange> ranges() const { return slices_.ranges(); }

    // Narrow expert image (lever moe.experts.mxfp8-nvfp4@1): the checkpoint's MXFP8 expert slabs stay out of the resident
    // slices; the load transcodes each one to NVFP4 (expert_slab is its source) into one separate device allocation of
    // narrow_bytes(), at narrow_range(). EXACT and every load without the lever keep the checkpoint slabs.
    struct NarrowRange {
        std::size_t codes{}, scales{};
    };
    [[nodiscard]] bool narrow_experts() const { return narrow_experts_; }
    [[nodiscard]] bool sp3_experts() const { return sp3_experts_; }
    [[nodiscard]] bool affine_experts() const { return !affine_banks_.empty(); }
    [[nodiscard]] bool repacks_experts(unsigned physical) const {
        return sp3_experts_ || ((narrow_experts_ || affine_experts()) && narrowed(physical));
    }
    [[nodiscard]] bool replaces_experts(unsigned physical) const {
        return !keep_checkpoint_experts_ && repacks_experts(physical);
    }
    [[nodiscard]] static bool narrowed(unsigned physical) {
        return mini_expert_format(physical) != weight::microscaled::MatrixFormat::nvfp4;
    }
    [[nodiscard]] const MiniExpertLayerView& expert_slab(unsigned physical, MiniExpertProjection projection) const {
        return slabs_.at(physical).at(projection == MiniExpertProjection::gate_up ? 0U : 1U);
    }
    [[nodiscard]] NarrowRange narrow_range(unsigned physical, MiniExpertProjection projection) const {
        return narrow_ranges_.at(physical).at(projection == MiniExpertProjection::gate_up ? 0U : 1U);
    }
    [[nodiscard]] std::size_t narrow_bytes() const { return narrow_bytes_; }
    [[nodiscard]] bool repacked_prompt_experts() const { return narrow_bytes_ != 0U && !keep_checkpoint_experts_; }
    [[nodiscard]] weight::microscaled::Affine4SlabLayout affine_layout(unsigned physical, MiniExpertProjection projection) const;
    [[nodiscard]] weight::Status stage_affine(unsigned physical, MiniExpertProjection projection,
                                              weight::microscaled::Affine4Slab& slab) const;
    [[nodiscard]] std::string_view narrow_pack_identity() const {
        return narrow_experts_ ? weight::microscaled::nvfp4_pack_identity(narrow_policy_) : std::string_view{};
    }
    [[nodiscard]] weight::Status stage_narrow(unsigned physical, MiniExpertProjection projection,
                                              weight::microscaled::Nvfp4Slab& slab, unsigned threads = 0U,
                                              std::istream* cached = nullptr, std::ostream* output = nullptr,
                                              weight::Digest256* fingerprint = nullptr) const;
    [[nodiscard]] weight::Status stage_narrow_cached(unsigned physical, MiniExpertProjection projection,
                                                     weight::microscaled::Nvfp4Slab& slab,
                                                     const std::filesystem::path& directory,
                                                     bool require_cache = false) const;
    [[nodiscard]] std::size_t cold_bytes() const { return cold_bytes_; }
    [[nodiscard]] const auto& cold_layer(unsigned layer) const { return cold_layers_.at(layer); }

private:
    friend class MiniResidentWeights;
    weight::ResidentSlicePlan slices_;
    weight::RoleStorage storage_;
    bool keep_bf16_{};
    unsigned prepacked_{};
    std::array<std::array<MiniExpertLayerView, 2>, kPhysicalLayers> slabs_;
    bool narrow_experts_ = false, sp3_experts_ = false, keep_checkpoint_experts_ = false;
    weight::microscaled::Nvfp4ScaleSearch narrow_policy_ = weight::microscaled::Nvfp4ScaleSearch::mse_radius2;
    std::vector<std::array<weight::microscaled::Affine4SlabSource, 2>> affine_banks_;
    std::array<std::array<NarrowRange, 2>, kPhysicalLayers> narrow_ranges_{};
    std::size_t narrow_bytes_ = 0;
    std::array<std::optional<weight::ResidentSlicePlan>, kPhysicalLayers> cold_layers_;
    std::size_t cold_bytes_ = 0;
};

// Name prefix of the compact copy of a role kept beside its BF16 rows.
inline constexpr std::string_view kMiniLowBitImage = "lowbit:";

// Borrow immutable resident bytes. Once bound, the views are independent of
// the checkpoint file and valid for as long as the storage is allocated.
class MiniResidentWeights {
public:
    [[nodiscard]] static MiniResidentWeights bind(const MiniResidentWeightPlan& plan,
                                                  std::span<const std::uint8_t> storage,
                                                  const MiniReadControllerBits& read_controller_bits = {},
                                                  std::span<const std::uint8_t> cold_storage = {});
    [[nodiscard]] std::span<const std::uint16_t> bf16(std::string_view name) const;
    [[nodiscard]] weight::ResidentBf16Rows bf16_rows(std::string_view name) const;
    [[nodiscard]] std::span<const float> f32(std::string_view name) const;
    [[nodiscard]] std::span<const MiniMoeExpert> experts(unsigned physical, bool alternate = false) const;
    // Compact (non-BF16) attention projections and head are bound independently (a policy may keep either BF16).
    // bf16_bound(): the BF16 rows of the compact roles stay resident too (two images; the caller picks per step).
    [[nodiscard]] bool compact() const { return compact_attention_; }
    [[nodiscard]] bool bf16_bound() const { return bf16_kept_; }
    [[nodiscard]] bool compact_head_bound() const { return head_.has_value(); }
    void bind_sp4_split_k(unsigned compute_units) noexcept { sp4_split_k_units_ = compute_units; }
    [[nodiscard]] unsigned sp4_split_k_units() const noexcept { return sp4_split_k_units_; }
    // Certifies the attention operand class from the attention tensors this object holds (BF16 storage only; compact
    // storage keeps the empty, refusing certificate), through the shared bounded scan (core::Bf16StagedScan): `read`
    // copies a slice of a staged BF16 tensor into the scan's scratch (a device copy on CUDA; its exceptions
    // propagate). Without scratch the certificate stays empty. The certificate is a function of these bytes only.
    void certify_attention(core::Bf16StagedScan& scan, const MiniStagedRead& read);
    [[nodiscard]] const MiniAttentionCertificate& attention_certificate() const { return attention_certificate_; }
    // True when the expert bank is the narrow image: every physical layer is NVFP4 (expert_format) and the MXFP8
    // layers are bound by attach_narrow, never from the resident slices.
    [[nodiscard]] bool narrow_experts(bool alternate = false) const { return narrow_ && (alternate || alternate_.empty()); }
    [[nodiscard]] bool has_alternate_experts() const { return !alternate_.empty(); }
    [[nodiscard]] bool sp3_experts() const { return sp3_; }
    [[nodiscard]] bool affine_experts() const { return affine_; }
    [[nodiscard]] weight::microscaled::MatrixFormat expert_format(unsigned physical, bool alternate = false) const {
        using weight::microscaled::MatrixFormat;
        if (sp3_) return MatrixFormat::sp3;
        if (affine_ && MiniResidentWeightPlan::narrowed(physical)) return MatrixFormat::affine4;
        return narrow_experts(alternate) ? MatrixFormat::nvfp4 : mini_expert_format(physical);
    }
    // Binds the device copy (`codes`, `scales`: the bytes of `slab`) of a narrowed layer's projection.
    void attach_narrow(unsigned physical, MiniExpertProjection projection, const weight::microscaled::Nvfp4Slab& slab,
                       std::span<const std::uint8_t> codes, std::span<const std::uint8_t> scales);
    void attach_affine(unsigned physical, MiniExpertProjection projection,
                       const weight::microscaled::Affine4SlabLayout& layout,
                       std::span<const std::uint8_t> codes, std::span<const std::uint8_t> aux);
    void attach_sp3(unsigned physical, MiniExpertProjection projection,
                    const moe_core::grouped_strixpack::Sp3Site& site, std::span<const std::int8_t> bases,
                    std::span<const std::uint8_t> resident);
    void certify_controller(const MiniReadControllerBits& read);
    [[nodiscard]] const MiniControllerCertificate& controller_certificate() const { return controller_certificate_; }
    // Bind admission to the compact views that dispatch will use. BF16 and Q8_0 have no folded operand.
    template <class Read, class Decline>
    void certify_folded_scale(const Read& read, const Decline& decline) {
        const auto certify = [&](weight::ResidentMatrixView& matrix, unsigned layer, unsigned projection) {
            if (matrix.storage != weight::kQ4G64WeightStorage && matrix.storage != weight::kQ6G64WeightStorage) return;
            if (const auto reason = core::certify_folded_scale(matrix, read); !reason.empty())
                decline(layer, projection, reason);
        };
        if (head_) certify(*head_, kPhysicalLayers, 0U);
        if (compact_attention_)
            for (unsigned layer = 0U; layer < kPhysicalLayers; ++layer)
                for (unsigned role = 0U; role < attention_[layer].role_count; ++role)
                    if (auto* matrix = std::get_if<weight::ResidentMatrixView>(&attention_[layer].matrix[role]))
                        certify(*matrix, layer, role);
    }
    [[nodiscard]] const weight::ResidentMatrixView& compact_head() const { return head_.value(); }
    [[nodiscard]] const attn_core::ResidentPreparedGqaWeights& compact_attention(unsigned physical) const {
        return attention_.at(physical);
    }

private:
    explicit MiniResidentWeights(weight::ResidentSlices slices) : slices_(std::move(slices)) {}

    weight::ResidentSlices slices_;
    std::vector<MiniMoeExpert> experts_, alternate_;
    std::optional<weight::ResidentMatrixView> head_;
    bool narrow_ = false, sp3_ = false, affine_ = false;
    weight::microscaled::Nvfp4ScaleSearch narrow_policy_ = weight::microscaled::Nvfp4ScaleSearch::mse_radius2;
    bool compact_attention_ = false, bf16_kept_ = false;
    unsigned sp4_split_k_units_{};
    std::array<attn_core::ResidentPreparedGqaWeights, kPhysicalLayers> attention_{};
    MiniAttentionCertificate attention_certificate_;
    MiniControllerCertificate controller_certificate_;
};

}  // namespace strix::inkling2
