#pragma once

#include "core/resident_row_plan.hpp"
#include "core/weight_slice_loader.hpp"
#include "moe_core/grouped_sp3_repack.hpp"
#include "strix/device/runtime.hpp"
#include "strix/env_flags.hpp"
#include "strix/profile/decline.hpp"
#include "strix/weight/formats/affine4_slab.hpp"
#include "strix/weight/formats/microscaled_encode.hpp"
#include "strix/weight/lowbit_folded_scale_profile.hpp"

#if defined(__HIPCC__)
#include "core/hip_weight_uploader.hpp"
#else
#include "cuda/core/weight_uploader.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace strix::weight {

#if defined(__HIPCC__)
using ResidentWeightUploader = core::HipWeightUploader;
#else
using ResidentWeightUploader = cuda::core::WeightUploader;
#endif

template <class Projection>
struct ResidentExpertLayout {
    unsigned layers;
    std::span<const Projection> projections;
    bool (*narrow_layer)(unsigned);
    const char* model;
};

// The plan identifies tensors, source slabs and arena offsets. The stager
// owns the arenas and keeps each host slab alive through its device upload.
class ResidentExpertStager {
    using Stream = device::native::Stream;

public:
    ResidentExpertStager(std::size_t narrow_bytes, std::size_t cold_bytes)
        : narrow_(narrow_bytes), cold_(cold_bytes) {}

    [[nodiscard]] std::span<std::uint8_t> cold_storage() { return cold_.span(); }

    template <class Plan>
    void load_cold(const Plan& plan, Stream stream, unsigned layer) {
#if !defined(__HIPCC__)
        const auto& image = plan.cold_layer(layer);
        if (!image || cold_loaded_ == layer) return;
        // The shared arena may still be read by the previous layer.
        device::native::synchronize(stream);
        cold_loaded_.reset();
        ResidentWeightUploader uploader;
        core::WeightSliceLoader loader(uploader, {});
        loader.load_resident(*image, cold_.span());
        cold_loaded_ = layer;
#else
        static_cast<void>(plan);
        static_cast<void>(stream);
        static_cast<void>(layer);
#endif
    }

    template <class Plan, class Weights, class Projection>
    void upload(const Plan& plan, Weights& weights, ResidentExpertLayout<Projection> layout,
                Stream stream, std::ostream& receipt) {
        if (plan.narrow_experts()) upload_narrow(plan, weights, layout, stream, receipt);
        if (plan.sp3_experts()) upload_sp3(plan, weights, layout, stream, receipt);
        if (plan.affine_experts()) upload_affine(plan, weights, layout, stream, receipt);
    }

private:
    template <class Projection, class Stage>
    static unsigned for_sites(ResidentExpertLayout<Projection> layout, bool narrowed_only, Stage stage) {
        unsigned sites = 0U;
        for (unsigned layer = 0U; layer < layout.layers; ++layer) {
            if (narrowed_only && !layout.narrow_layer(layer)) continue;
            for (auto projection : layout.projections) {
                stage(layer, projection);
                ++sites;
            }
        }
        return sites;
    }

    [[nodiscard]] std::span<std::uint8_t> plane(std::size_t offset, std::size_t bytes) {
        auto arena = narrow_.span();
        if (offset > arena.size() || bytes > arena.size() - offset)
            throw std::logic_error("resident expert image exceeds its arena");
        return arena.subspan(offset, bytes);
    }

    static void enqueue_plane(std::span<std::uint8_t> dest, std::span<const std::uint8_t> source, Stream stream) {
        device::native::copy(dest.data(), source.data(), source.size_bytes(), device::native::host_to_device, stream);
    }

    template <class Range>
    auto upload_planes(Range range, std::span<const std::uint8_t> codes, std::span<const std::uint8_t> aux,
                       Stream stream) {
        const auto device_codes = plane(range.codes, codes.size());
        const auto device_aux = plane(range.scales, aux.size());
        enqueue_plane(device_codes, codes, stream);
        try {
            enqueue_plane(device_aux, aux, stream);
        } catch (...) {
            // The first host plane must outlive any pending upload.
            device::native::synchronize(stream);
            throw;
        }
        device::native::synchronize(stream);
        return std::pair{device_codes, device_aux};
    }

    template <class Plan, class Weights, class Projection>
    void upload_narrow(const Plan& plan, Weights& weights, ResidentExpertLayout<Projection> layout,
                       Stream stream, std::ostream& receipt) {
        const auto start = std::chrono::steady_clock::now();
        const char* cache = envcfg::text("STRIX_MOE_EXPERTS_NVFP4_CACHE_DIR");
        const std::filesystem::path cache_dir = cache ? cache : "";
        microscaled::PackError total;
        const auto slabs = for_sites(layout, true, [&](unsigned layer, Projection projection) {
            microscaled::Nvfp4Slab slab;
            if (const auto status = plan.stage_narrow_cached(layer, projection, slab, cache_dir); !status)
                throw std::runtime_error(std::string(layout.model) + ": narrow expert transcode: " + status.detail);
            const auto [codes, scales] = upload_planes(plan.narrow_range(layer, projection), slab.codes, slab.scales, stream);
            weights.attach_narrow(layer, projection, slab, codes, scales);
            total.sse += slab.error.sse;
            total.energy += slab.error.energy;
            total.max_abs = std::max(total.max_abs, slab.error.max_abs);
        });
        const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        receipt << "strix-experts-nvfp4 slabs " << slabs << " relative_rms " << total.relative() << " max_abs "
                << total.max_abs << " bytes " << plan.narrow_bytes() << " pack " << plan.narrow_pack_identity()
                << " transcode_ms " << elapsed << '\n';
    }

    template <class Plan, class Weights, class Projection>
    void upload_affine(const Plan& plan, Weights& weights, ResidentExpertLayout<Projection> layout,
                       Stream stream, std::ostream& receipt) {
        const auto slabs = for_sites(layout, true, [&](unsigned layer, Projection projection) {
            microscaled::Affine4Slab slab;
            if (const auto status = plan.stage_affine(layer, projection, slab); !status)
                throw std::runtime_error(std::string(layout.model) + ": affine4 expert bank: " + status.detail);
            const auto [codes, aux] = upload_planes(plan.narrow_range(layer, projection), slab.codes, slab.aux, stream);
            weights.attach_affine(layer, projection, plan.affine_layout(layer, projection), codes, aux);
        });
        receipt << "strix-experts-affine4 slabs " << slabs << " bytes " << plan.narrow_bytes()
                << " pack " << microscaled::kAffine4PackedIdentity << '\n';
    }

    template <class Plan, class Weights, class Projection>
    void upload_sp3(const Plan& plan, Weights& weights, ResidentExpertLayout<Projection> layout,
                    Stream stream, std::ostream& receipt) {
        const auto start = std::chrono::steady_clock::now();
        const auto sites = for_sites(layout, false, [&](unsigned layer, Projection projection) {
            const auto slab = moe_core::grouped_strixpack::repack_sp3_site(plan.expert_slab(layer, projection));
            const auto resident = plane(plan.narrow_range(layer, projection).codes, slab.site.bytes);
            enqueue_plane(resident, slab.bytes, stream);
            device::native::synchronize(stream);
            weights.attach_sp3(layer, projection, slab.site, slab.bases, resident);
        });
        const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        receipt << "strix-experts-sp3/v1 sites " << sites << " bytes " << plan.narrow_bytes()
                << " transcode_ms " << elapsed << '\n';
    }

    device::native::Buffer<std::uint8_t> narrow_, cold_;
    std::optional<unsigned> cold_loaded_;
};

template <class Weights, class SiteName>
void certify_resident_folded_scale(Weights& weights, core::LowBitArithmetic arithmetic, bool timing,
    std::span<const profile::LadderRow> ladder, device::native::Stream stream, SiteName site_name,
    std::ostream& receipt) {
    const bool ladder_candidate = timing && std::ranges::any_of(ladder, [](const auto& row) {
        return row.lever == kLowBitFoldedScaleLever.name && row.value == kLowBitFoldedScaleLever.target;
    });
    if (arithmetic != core::LowBitArithmetic::f16_folded_scale && !ladder_candidate) return;
    weights.certify_folded_scale([&](std::span<const std::uint8_t> staged, std::span<std::uint8_t> host) {
        device::native::copy(host.data(), staged.data(), staged.size_bytes(), device::native::device_to_host, stream);
        device::native::synchronize(stream);
    }, [&](unsigned layer, unsigned role, std::string_view reason) {
        const auto site = site_name(layer, role);
        profile::record_decline({std::string(kLowBitFoldedScaleLever.name), "f16_folded_scale",
            "f16_group_scale", profile::DeclineOrigin::load, site, std::string(reason)}, receipt);
        receipt << "strix-lowbit-folded-scale/v1 " << site << " declined: " << reason << "; f16_group_scale\n";
    });
}

}  // namespace strix::weight
