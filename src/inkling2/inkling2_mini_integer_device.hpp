#pragma once

#include "inkling2_mini_forward.hpp"
#include "inkling2_mini_integer_policy.hpp"
#include "inkling2_mini_resident_weights.hpp"
#include "moe_core/grouped_integer_projection.hpp"

#include <cstdio>
#include <deque>
#include <optional>

namespace strix::inkling2 {

namespace mini_integer = core::integer_projection;
namespace mini_integer_moe = moe_core::grouped_integer_projection;

struct MiniIntegerDenseImage {
    const std::uint16_t* reference{};
    mini_integer::Image image{};
    unsigned outputs{};
};

struct MiniIntegerDenseBinding {
    lowprec::Resolution<lowprec::GemmQContract> route{};
    std::span<const MiniIntegerDenseImage> images{};
    mini_integer::Image scratch{};

    explicit operator bool() const { return route.body == lowprec::Body::native; }

    [[nodiscard]] const MiniIntegerDenseImage* find(const core::Bf16RowProjection& projection, unsigned width) const {
        for (const auto& image : images)
            if (image.reference == projection.weights && image.outputs == projection.outputs && image.image.columns == width)
                return &image;
        return nullptr;
    }
};

class MiniIntegerBindings {
public:
    MiniIntegerBindings(MiniIntegerSelection selection, lowprec::Tier tier, const MiniResidentWeights& weights,
                        const MiniMoeExpert* experts, unsigned max_rows, mini_integer::gpu::Stream stream) {
        const auto caps = mini_integer::device_caps();
        for (const auto kind : {MiniAppendKind::prefill, MiniAppendKind::decode}) {
            const auto slot = phase(kind);
            const auto acquire = [&](MiniIntegerMode mode) {
                if (mode == MiniIntegerMode::off) return lowprec::Resolution<lowprec::GemmQContract>{};
                const auto route = lowprec::integer_projection_route(caps, tier, mode);
                if (!route) throw std::invalid_argument("Inkling 2 Mini integer projection unsupported on this device or tier");
                return route;
            };
            dense_[slot] = acquire(selection.dense(kind));
            moe_[slot] = acquire(selection.moe(kind));
        }
        const bool experts_requested = moe_[0] || moe_[1];
        const bool dense_requested = dense_[0] || dense_[1];
        if (dense_requested && weights.compact() && !weights.bf16_bound())
            throw std::invalid_argument("Inkling 2 Mini integer dense measurement requires resident BF16 attention weights");
        const auto scratch_rows = std::size_t{max_rows} * (experts_requested ? kExpertsPerToken : 1U);
        scratch_.emplace(scratch_rows, dense_requested ? kQueryWidth : kHiddenWidth, lowprec::Format::int8);

        for (unsigned bank = 0; bank < banks_.size(); ++bank) {
            const auto uses = [bank](const auto& route) {
                return route && index(route.candidate.contract.b.format) == bank;
            };
            const auto format = bank == 0U ? lowprec::Format::int8 : lowprec::Format::int4;
            if (uses(dense_[0]) || uses(dense_[1])) prepare_dense(banks_[bank], weights, format, stream);
            if (uses(moe_[0]) || uses(moe_[1])) prepare_moe(banks_[bank], weights, experts, format, stream);
        }
        mini_integer::gpu::synchronize(stream);
        for (const auto kind : {MiniAppendKind::prefill, MiniAppendKind::decode}) {
            const auto slot = phase(kind);
            if (!dense_[slot] && !moe_[slot]) continue;
            std::fprintf(stderr, "strix-ink-integer/v1 phase=%s dense=%.*s moe=%.*s qualification=pending\n",
                         slot == 0U ? "prefill" : "decode",
                         static_cast<int>(dense_[slot].identity().size()), dense_[slot] ? dense_[slot].identity().data() : "",
                         static_cast<int>(moe_[slot].identity().size()), moe_[slot] ? moe_[slot].identity().data() : "");
        }
    }

    [[nodiscard]] bool dense_active(MiniAppendKind kind) const { return static_cast<bool>(dense_[phase(kind)]); }
    [[nodiscard]] bool moe_active(MiniAppendKind kind) const { return static_cast<bool>(moe_[phase(kind)]); }

    [[nodiscard]] MiniIntegerDenseBinding dense(MiniAppendKind kind, unsigned layer) const {
        const auto& route = dense_[phase(kind)];
        if (!route) return {};
        const auto& contract = route.candidate.contract;
        const auto images = std::span(banks_[index(contract.b.format)].dense_images);
        constexpr auto count = kMiniIntegerDenseRoles.size();
        return {route, images.subspan(layer * count, count), scratch(contract.a.format, kQueryWidth)};
    }

    template <class Config>
    [[nodiscard]] mini_integer_moe::Override<Config> moe(MiniAppendKind kind, unsigned layer) const {
        const auto& route = moe_[phase(kind)];
        if (!route) return {};
        const auto& contract = route.candidate.contract;
        return {route, banks_[index(contract.b.format)].moe_images[layer], scratch(contract.a.format, kHiddenWidth)};
    }

private:
    struct Bank {
        std::deque<mini_integer::Storage> storage;
        std::vector<MiniIntegerDenseImage> dense_images;
        std::array<mini_integer_moe::LayerImages, kPhysicalLayers> moe_images{};
    };

    static constexpr unsigned index(lowprec::Format format) { return format == lowprec::Format::int8 ? 0U : 1U; }
    static constexpr unsigned phase(MiniAppendKind kind) { return kind == MiniAppendKind::prefill ? 0U : 1U; }

    [[nodiscard]] mini_integer::Image scratch(lowprec::Format format, unsigned width) const {
        auto view = scratch_->view(width);
        view.format = format;
        return view;
    }

    static void prepare_dense(Bank& bank, const MiniResidentWeights& weights, lowprec::Format format,
                              mini_integer::gpu::Stream stream) {
        for (unsigned layer = 0; layer < kPhysicalLayers; ++layer) {
            for (const auto role : kMiniIntegerDenseRoles) {
                if (!is_full_attention(layer) &&
                    (role == MiniAttentionProjection::key_taps || role == MiniAttentionProjection::value_taps)) {
                    bank.dense_images.emplace_back();
                    continue;
                }
                const auto spec = mini_attention_projection_spec(role);
                const auto source = weights.bf16_rows(mini_layer_parameter(layer, spec.tensor_suffix));
                if (!source.data || source.rows != spec.output_width || source.columns != spec.input_width ||
                    source.row_bytes % sizeof(std::uint16_t) != 0U)
                    throw std::invalid_argument("Inkling 2 Mini integer dense source has incompatible shape");
                const auto image = bank.storage.emplace_back(spec.output_width, spec.input_width, format).view();
                mini_integer::gpu::check(mini_integer::prepare(
                    mini_integer::Bf16Rows{source.data, source.row_bytes / sizeof(std::uint16_t)},
                    image, spec.output_width, stream), "prepare integer attention weights");
                bank.dense_images.push_back({source.data, image, spec.output_width});
            }
        }
    }

    static void prepare_moe(Bank& bank, const MiniResidentWeights& weights, const MiniMoeExpert* experts,
                            lowprec::Format format, mini_integer::gpu::Stream stream) {
        using MatrixFormat = weight::microscaled::MatrixFormat;
        for (unsigned layer = 0; layer < kPhysicalLayers; ++layer) {
            auto& images = bank.moe_images[layer];
            const auto* block = experts + std::size_t{layer} * kExperts;
            const auto prepare = [&](MiniExpertProjection projection) {
                const auto [inputs, outputs] = mini_expert_geometry(projection);
                const auto image = bank.storage.emplace_back(std::size_t{kExperts} * outputs, inputs, format).view();
                const bool gate_up = projection == MiniExpertProjection::gate_up;
                const auto launch = [&]<MatrixFormat F>() {
                    return mini_integer::prepare(mini_integer_moe::ExpertRows<F>{block, outputs, gate_up},
                                                 image, kExperts * outputs, stream);
                };
                const auto status = weights.expert_format(layer) == MatrixFormat::nvfp4
                    ? launch.template operator()<MatrixFormat::nvfp4>() : launch.template operator()<MatrixFormat::mxfp8>();
                mini_integer::gpu::check(status, "prepare integer expert weights");
                return image;
            };
            images.gate_up = prepare(MiniExpertProjection::gate_up);
            images.down = prepare(MiniExpertProjection::down);
        }
    }

    std::array<lowprec::Resolution<lowprec::GemmQContract>, 2> dense_{}, moe_{};
    std::array<Bank, 2> banks_{};
    std::optional<mini_integer::Storage> scratch_;
};

}  // namespace strix::inkling2
