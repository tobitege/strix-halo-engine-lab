#pragma once
// Opt-in admission of a described (unqualified) model: STRIX_QWEN_DESCRIBED_MODELS is a comma list of model names; a
// described model loads only when its name is listed. One rule for every engine (HIP contract resolver
// src/model_contract.cpp admit_described_qwen_contract, CUDA Qwen exp shaped builds qwen_prefill_driver.cu).
#include <string_view>

namespace strix {

inline constexpr const char* kDescribedModelsSwitch = "STRIX_QWEN_DESCRIBED_MODELS";

[[nodiscard]] constexpr bool described_model_admitted(std::string_view name, const char* switch_value) {
    std::string_view list = switch_value ? std::string_view(switch_value) : std::string_view{};
    while (!list.empty()) {
        const auto comma = list.find(',');
        if (list.substr(0, comma) == name) return true;
        list = comma == std::string_view::npos ? std::string_view{} : list.substr(comma + 1);
    }
    return false;
}

}  // namespace strix
