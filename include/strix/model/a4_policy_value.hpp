#pragma once
// The [moe.a4_policy] table (strix/lowprec/a4_policy.hpp) rebuilt from a model's generated constants, so every
// engine description check compares the file with the compiled copy through ONE helper:
//   STRIX_A4_POLICY_VALUE(strix::model_data::<model>::moe)  ->  model_description::Value (a table)
#include "strix/model_description.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace strix::model {

template<std::size_t N>
[[nodiscard]] model_description::Value a4_policy_value(const std::int64_t (&rotation)[2], const std::int64_t (&group)[2],
                                                       std::string_view weight, std::string_view smooth_gate_up,
                                                       std::string_view smooth_down, double smooth_alpha,
                                                       std::string_view evidence,
                                                       const std::string_view (&a8_layers)[N]) {
    using Value = model_description::Value;
    const auto pair = [](const std::int64_t (&v)[2]) { return Value{Value::Array{Value{v[0]}, Value{v[1]}}}; };
    Value::Array layers;
    for (const auto word : a8_layers) layers.push_back(Value{std::string(word)});
    return Value{Value::Table{
        {"rotation", pair(rotation)},
        {"group", pair(group)},
        {"weight", Value{std::string(weight)}},
        {"smooth_gate_up", Value{std::string(smooth_gate_up)}},
        {"smooth_down", Value{std::string(smooth_down)}},
        {"smooth_alpha", Value{smooth_alpha}},
        {"evidence", Value{std::string(evidence)}},
        {"a8_layers", Value{std::move(layers)}},
    }};
}

}  // namespace strix::model

#define STRIX_A4_POLICY_VALUE(moe_ns)                                                                              \
    ::strix::model::a4_policy_value(moe_ns::a4_policy::rotation, moe_ns::a4_policy::group, moe_ns::a4_policy::weight, \
                                    moe_ns::a4_policy::smooth_gate_up, moe_ns::a4_policy::smooth_down,               \
                                    moe_ns::a4_policy::smooth_alpha, moe_ns::a4_policy::evidence,                    \
                                    moe_ns::a4_policy::a8_layers)
