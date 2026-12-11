#include "strix/env_flags.hpp"
#include "strix/model_content_hash.hpp"
#include "strix/hip_lowbit_iu4_copies.hpp"
#include "strix/weight/host_lowbit.hpp"
#include "strix/weight/host_q8.hpp"
#include "strix/weight/registry.hpp"
#include "strix/hip_check.hpp"
#include "strix/hip_qwen_onfly_i4.hpp"
#include "strix/qwen_onfly_i4.hpp"
#include "strix/q6p_registry.hpp"
#include "core/iu4_onfly.hpp"
#include "core/wmma_tiled.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>
#include <optional>
#include <ranges>
#include <span>
#include <vector>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace strix {
namespace {
using strix::hip_check;
unsigned group_index(unsigned group) { return group == 1U ? 0U : group == 2U ? 1U : group == 4U ? 2U : 3U; }
}  // namespace
HipQwenOnflyI4::~HipQwenOnflyI4() {
    if (!copies.empty())
        std::fprintf(stderr, "turbo-weights onfly: INT4 kernel launches %llu, registry hits %llu\n",
                     static_cast<unsigned long long>(q6p::iu4::launches.load()), static_cast<unsigned long long>(q6p::iu4::hits()));
    if (decode_q4_bytes)
        std::fprintf(stderr, "decode Q4 dispatch: dense=%llu head=%llu hc_down=%llu\n",
            static_cast<unsigned long long>(q6p::iu4::decode_dense_launches.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(q6p::iu4::decode_head_launches.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(q6p::iu4::decode_hc_launches.load(std::memory_order_relaxed)));
    for (const auto& c : copies) {
        q6p::iu4::unregister_tensor(c.original, static_cast<const unsigned char*>(c.device));
    }
}
UmaOwnerInventory HipQwenOnflyI4::owner_inventory(std::shared_ptr<const HipQwenOnflyI4> owner) const {
    if (owner.get() != this) throw std::invalid_argument("onfly INT4 inventory requires its actual owner");
    std::vector<UmaOwnerView> views;
    for (const auto& c : copies) {
        UmaOwnerView view;
        view.view_identity = next_uma_owner_view_identity();
        view.backing = {0x5157524f4e464c59ULL, c.lease, 1U};
        view.category = "qwen_onfly_i4";
        view.allocation_bytes = view.view_bytes = c.bytes;
        view.allocation_pin = owner;
        view.address_space = UmaAddressSpace::device;
        view.address = reinterpret_cast<std::uintptr_t>(c.device);
        views.push_back(std::move(view));
    }
    return build_uma_owner_inventory(views);
}
std::string HipQwenOnflyI4::receipt_json() const {
    auto identity = resolved.json();
    identity.pop_back();
    std::string out = "  \"qwen_onfly_i4\":" + identity + ",\"tensors\":" +
        std::to_string(copies.size() - decode_q4_dense - decode_q4_head - decode_q4_hc - head_q4) +
        ",\"source_q8_bytes\":" + std::to_string(source_bytes - decode_q4_source_bytes) + ",\"copy_bytes\":" +
        std::to_string(copy_bytes - decode_q4_bytes) + ",\"skipped\":" + std::to_string(skipped) + ",\"convert_seconds\":" +
        std::to_string(convert_seconds) + ",\"source_resident\":true,";
    if (resolved.converted()) {
        static constexpr char hex[] = "0123456789abcdef";
        std::string id;
        for (const auto b : pack_identity) { id += hex[b >> 4U]; id += hex[b & 15U]; }
        out += "\"pack_identity\":\"" + id + "\",\"kept_q8\":" + std::to_string(kept_q8) + ",";
        out += "\"rotated_h256\":" + std::to_string(rotated_h256) + ",";
    }
    out += "\"groups\":{";
    for (unsigned i = 0; i < 4U; ++i)
        out += std::string(i ? "," : "") + "\"" + std::string(onfly_i4::group_name(1U << i)) + "\":{\"tensors\":" +
            std::to_string(group_tensors[i]) + ",\"bytes\":" + std::to_string(group_copy_bytes[i]) + "}";
    return out + "}},\n";
}
using lowbit_iu4::converted_copy;
QwenDecodeQ4Plan plan_qwen_decode_q4(const ModelManifest& manifest, const onfly_i4::Resolved& incumbent,
    const lowbit_iu4::ConvertedPack& pack) {
    QwenDecodeQ4Plan plan;
    if (pack.pack.entries().empty()) throw std::invalid_argument("decode Q4 pack is empty");
    for (const auto& entry : pack.pack.entries()) {
        const auto tensor = std::ranges::find(manifest.tensors, entry.tensor, &ManifestTensor::name);
        if (tensor == manifest.tensors.end()) throw std::invalid_argument("unknown decode Q4 tensor " + entry.tensor);
        const auto layout = qwen_decode_q4_layout(*tensor);
        if (!layout || entry.storage != weight::kQ4G64WeightStorage ||
            entry.rows != tensor->dimensions[1] || entry.columns != tensor->dimensions[0] ||
            (incumbent.active() && qwen_onfly_i4_candidate(*tensor, incumbent)))
            throw std::invalid_argument("decode Q4 tensor conflicts with the admitted layout or GDN overlay: " + entry.tensor);
        const auto bytes = *layout == q6p::iu4::Layout::tiled ? core::onfly::copy_bytes(entry.rows, entry.columns) : entry.bytes;
        plan.device_bytes += bytes;
        plan.staging_bytes = std::max(plan.staging_bytes, bytes + (*layout == q6p::iu4::Layout::tiled ? entry.bytes : 0U));
    }
    return plan;
}
using lowbit_iu4::open_converted_pack;
std::shared_ptr<const HipQwenOnflyI4> load_hip_qwen_onfly_i4(const ModelManifest& manifest, const ModelRuntimeBinding& binding,
    const onfly_i4::Resolved& resolved, const std::string& model_path, const lowbit_iu4::ConvertedPack* decode_q4,
    const std::string& decode_q4_tap, bool head_q4, const MappedModelFile* mapped) {
    auto owner = std::make_shared<HipQwenOnflyI4>(resolved);
    if (!resolved.active() && !decode_q4 && decode_q4_tap.empty() && !head_q4) return owner;
    if (binding.tensors.size() != manifest.tensors.size() || binding.manifest_layout_identity != manifest.layout_identity)
        throw std::invalid_argument("onfly INT4 binding differs from manifest");
    const auto begin = std::chrono::steady_clock::now();
    const auto converted = resolved.converted() ? open_converted_pack(resolved.pack, model_path) : nullptr;
    if (converted) owner->pack_identity = converted->pack.identity().bytes;
    std::vector<std::uint8_t> host_copy;
    // Calibration capture (diagnostic): the copies are named, the run computes with Q8_0 and records the rows.
    if (const char* tap = envcfg::text("STRIX_IU4_TAP_DIR"); tap && *tap) {
        if (!q6p::iu4::tap_active()) q6p::iu4::tap_open(tap);  // the MoE expert tap may have opened it (prepare_moe_tap)
        std::fprintf(stderr, "onfly INT4: calibration tap open at %s (rows recorded, Q8_0 arithmetic)\n", tap);
    }
    if (!decode_q4_tap.empty()) {
        q6p::iu4::tap_open(decode_q4_tap);
        std::fprintf(stderr, "decode Q4 calibration tap open at %s\n", decode_q4_tap.c_str());
    }
    int allocation_device = 0;
    hip_check(hipGetDevice(&allocation_device), "onfly INT4 allocation device");
    if (resolved.rotated_a8) {
        hipDeviceProp_t properties{};
        hip_check(hipGetDeviceProperties(&properties, allocation_device), "rotated IU4 A8 device");
        if (!core::iu4_rows::gfx1151_wave32(properties.gcnArchName, static_cast<unsigned>(properties.warpSize)))
            throw std::invalid_argument("STRIX_IU4R_A8 requires gfx1151 wave32");
    }
    bool rotated_bound = false;
    std::map<std::string, unsigned> rotated_banks;
    for (std::size_t i = 0; i < manifest.tensors.size(); ++i) {
        const auto& t = manifest.tensors[i];
        if (converted && resolved.rotated_a8_experts && qwen_expert_h256_a8_candidate(t)) {
            std::vector<std::uint8_t> bank;
            const auto k = static_cast<std::uint32_t>(t.dimensions[0]), n = static_cast<std::uint32_t>(t.dimensions[1]);
            const auto experts = static_cast<std::uint32_t>(t.dimensions[2]);
            if (!lowbit_iu4::converted_h256_bank(*converted, t.name, experts, n, k, bank)) continue;
            const auto* runtime = find_runtime_tensor_binding(binding, static_cast<std::uint32_t>(i));
            if (!runtime || !runtime->address || runtime->bytes < t.byte_size)
                throw std::invalid_argument("H256 expert source binding is incomplete: " + t.name);
            const auto* original = reinterpret_cast<const void*>(runtime->address);
            void* device = nullptr;
            hip_check(hipMalloc(&device, bank.size()), "H256 expert allocation");
            const auto backing = lowbit_iu4::device_copy_backing(device, allocation_device);
            owner->copies.push_back({original, device, bank.size(), next_uma_owner_view_identity(), backing});
            hip_check(hipMemcpy(device, bank.data(), bank.size(), hipMemcpyHostToDevice), "H256 expert upload");
            q6p::iu4::register_tensor(original, {static_cast<const unsigned char*>(device), n, k, backing,
                q6p::iu4::Layout::q4_g64_h256, true, false, experts});
            ++rotated_banks[t.name.substr(0, t.name.find(".ffn_"))];
            ++owner->rotated_h256;
            owner->copy_bytes += bank.size();
            owner->source_bytes += t.byte_size;
            rotated_bound = true;
            continue;
        }
        const bool extra = decode_q4 && decode_q4->pack.entry(t.name);
        const bool incumbent = resolved.active() && qwen_onfly_i4_candidate(t, resolved);
        const bool rotated_head = converted && converted->pack.entry(t.name) && qwen_head_h256_a8_candidate(t, resolved);
        const bool capture = (!decode_q4_tap.empty() && qwen_decode_q4_layout(t).has_value()) ||
            (q6p::iu4::tap_active() && qwen_decode_q4_head(t));
        // TURBO head (row head_q4): a load-time q4_g64 copy of a Q8_0 head no pack supplies; a calibration tap reads Q8_0.
        const bool head = head_q4 && !extra && !incumbent && !capture && !rotated_head && qwen_decode_q4_head(t);
        if (!extra && !incumbent && !capture && !head && !rotated_head) continue;
        if (extra && rotated_head) throw std::invalid_argument("two decode packs supply the LM head");
        const auto* runtime = find_runtime_tensor_binding(binding, static_cast<std::uint32_t>(i));
        if (!runtime || !runtime->address || runtime->bytes < t.byte_size) throw std::invalid_argument("onfly INT4 source binding is incomplete");
        const auto* original = reinterpret_cast<const void*>(runtime->address);
        const auto k = static_cast<std::uint32_t>(t.dimensions[0]), n = static_cast<std::uint32_t>(t.dimensions[1]);
        if (capture) static_cast<void>(q6p::iu4::tap_name(original, t.name, n, k));
        if (head) {
            if (q6p::iu4::find(original, q6p::iu4::Layout::q4_g64)) { ++owner->skipped; continue; }
            const auto head_begin = std::chrono::steady_clock::now();
            if (!mapped) throw std::invalid_argument("head Q4 requires the host model mapping");
            const auto encoded = qwen_head_q4_from_file(*mapped, t);
            void* device = nullptr;
            hip_check(hipMalloc(&device, encoded.size()), "head Q4 allocation");
            const std::shared_ptr<void> backing = lowbit_iu4::device_copy_backing(device, allocation_device);
            owner->copies.push_back({original, device, encoded.size(), next_uma_owner_view_identity(), backing});
            hip_check(hipMemcpy(device, encoded.data(), encoded.size(), hipMemcpyHostToDevice), "head Q4 upload");
            q6p::iu4::register_tensor(original, {static_cast<unsigned char*>(device), n, k, backing,
                q6p::iu4::Layout::q4_g64, true});
            ++owner->head_q4;
            owner->head_q4_bytes += encoded.size();
            owner->head_q4_source_bytes += t.byte_size;
            owner->head_q4_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - head_begin).count();
            continue;
        }
        if (!extra && !incumbent && !rotated_head) continue;
        const auto* pack = extra ? decode_q4 : converted.get();
        // A pack entry coded in the rotated basis (iu4r-h256-v1) is served as tiled_h256 to the rotating rows kernel.
        const auto requested = rotated_head ? q6p::iu4::Layout::q4_g64_h256 :
            (extra ? qwen_decode_q4_layout(t).value() : q6p::iu4::Layout::tiled);
        const auto layout = pack ? lowbit_iu4::copy_layout(*pack, t.name, requested) : requested;
        if (q6p::iu4::find(original, layout)) {
            if (extra) throw std::invalid_argument("decode Q4 tensor is already registered: " + t.name);
            rotated_bound |= layout == q6p::iu4::Layout::tiled_h256 || rotated_head;
            ++owner->skipped;
            continue;
        }
        if (pack && !converted_copy(*pack, t.name, n, k, host_copy, layout)) { ++owner->kept_q8; continue; }
        const auto padded = core::onfly::padded_outputs(n);
        const auto bytes = pack ? host_copy.size() : core::onfly::copy_bytes(n, k);
        void* device = nullptr;
        hip_check(hipMalloc(&device, bytes), "onfly INT4 allocation");
        const std::shared_ptr<void> backing = lowbit_iu4::device_copy_backing(device, allocation_device);
        auto* base = static_cast<unsigned char*>(device);
        owner->copies.push_back({original, device, bytes, next_uma_owner_view_identity(), backing});
        if (pack) {
            hip_check(hipMemcpy(base, host_copy.data(), bytes, hipMemcpyHostToDevice), "converted INT4 upload");
        } else {
            hip_check(strix::core::convert_q8_0_iu4(static_cast<const std::uint8_t*>(original), static_cast<int>(k), static_cast<int>(n),
                                                    base, reinterpret_cast<std::uint16_t*>(base + core::onfly::packed_bytes(padded, k)), nullptr,
                                                    resolved.scale_rule), "onfly INT4 convert");
            hip_check(hipStreamSynchronize(nullptr), "onfly INT4 convert sync");
        }
        q6p::iu4::register_tensor(original, {base, n, k, backing, layout, extra, !extra && resolved.single_row});
        if (layout == q6p::iu4::Layout::tiled_h256 || rotated_head) {
            ++owner->rotated_h256;
            rotated_bound |= !extra;
        }
        if (q6p::iu4::tap_active()) static_cast<void>(q6p::iu4::tap_name(original, t.name, n, k));
        owner->copy_bytes += bytes;
        owner->source_bytes += t.byte_size;
        if (extra || rotated_head) {
            owner->decode_q4_bytes += bytes;
            owner->decode_q4_source_bytes += t.byte_size;
            if (q6p::iu4::rows_layout(layout)) ++owner->decode_q4_dense;
            else if (t.name == "output.weight") ++owner->decode_q4_head;
            else ++owner->decode_q4_hc;
            continue;
        }
        const auto g = group_index(onfly_i4::classify(t.name));
        ++owner->group_tensors[g];
        owner->group_copy_bytes[g] += bytes;
    }
    if (resolved.rotated_a8 && !rotated_bound)
        throw std::invalid_argument("STRIX_IU4R_A8 requires an admitted rotated IU4 matrix in the calibrated pack");
    if (resolved.rotated_a8_experts && (rotated_banks.empty() ||
        std::ranges::any_of(rotated_banks, [](const auto& layer) { return layer.second != 3U; })))
        throw std::invalid_argument("STRIX_IU4R_A8_EXPERTS requires complete gate/up/down H256 expert banks");
    owner->convert_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    return owner;
}
} // namespace strix
