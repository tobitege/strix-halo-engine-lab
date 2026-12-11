#pragma once
// Reads a loop adapter sidecar (safetensors, strix::weights::read_safetensors) and folds it for one depth
// (strix/core/loop_adapter.hpp build_loop_adapter_pack) with the adapter data of the [loop] spec. Host only; an
// engine uploads the returned pack (one reader for every engine that binds the adapter).
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "strix/core/loop_adapter.hpp"
#include "strix/core/loop_plan.hpp"
#include "strix/weight_archive.hpp"

namespace strix::core {

[[nodiscard]] inline LoopAdapterDepth loop_adapter_depth(const LoopPlan& plan, const LoopSpec& spec) {
    LoopAdapterDepth d;
    d.passes = plan.passes;
    d.trained_passes = spec.adapter_trained_passes ? spec.adapter_trained_passes : spec.passes_max;
    d.omega_min_passes = spec.adapter_omega_min_passes;
    d.lora_alpha = static_cast<float>(spec.adapter_lora_alpha);
    d.omega = static_cast<float>(spec.adapter_omega);
    return d;
}

[[nodiscard]] inline LoopAdapterPack load_loop_adapter_pack(const std::string& path, const LoopPlan& plan,
                                                            const LoopSpec& spec, unsigned hidden,
                                                            const ValueHeadOrder& order) {
    const auto file = weights::read_safetensors(path);
    std::vector<AdapterTensorInfo> infos;
    infos.reserve(file.tensors.size());
    for (const auto& t : file.tensors) infos.push_back(AdapterTensorInfo{t.name, t.dtype, t.shape, t.offset, t.bytes});
    const auto map = map_loop_adapter(std::move(infos), plan, hidden);
    return build_loop_adapter_pack(map, reinterpret_cast<const std::byte*>(file.storage->data()),
                                   loop_adapter_depth(plan, spec), order);
}

}  // namespace strix::core
