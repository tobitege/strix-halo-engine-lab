#include "strix/model_description.hpp"
#include "strix/serve/json.hpp"
#include "strix/weight/levers.hpp"
#include "strix/weight/pack_plan.hpp"
#include "strix/weight/scale_pair_dictionary.hpp"

#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace strix::weight;

void require(bool condition, std::string_view message) {
    if (!condition) throw std::runtime_error(std::string(message));
}

RoleFormats read_roles(std::string_view toml) {
    const auto model = strix::model_description::parse(toml);
    const auto* table = model.find("weights.role");
    require(table != nullptr, "expected [weights.role]");
    return role_formats(*table);
}

void model_role_round_trip() {
    const auto roles = read_roles(R"toml(
[weights.role]
attention = "bf16"
attention_v = "gguf.q8_0@1"
head = "strix.q6_g64"
experts = ["q5_k", "q4_k"]
)toml");
    require(roles == read_roles(roles.to_toml()), "[weights.role] round trip");
    require(roles.for_role(Role::attention_q).front() == "bf16", "attention family fallback");
    require(roles.for_role(Role::attention_v).front() == "gguf.q8_0@1", "precise role takes precedence");
    require(roles.for_role(Role::head).front() == "strix.q6_g64", "head declaration");
    const auto experts = roles.for_role(Role::expert_down);
    require(experts.size() == 2 && experts[0] == "q5_k" && experts[1] == "q4_k", "ordered expert alternatives");
    require(roles.for_role(Role::router).empty(), "undeclared role");
}

void dictionary_contract() {
    // BF16 bit patterns for negative zero, positive zero and distinct NaN payloads.
    constexpr RawScalePair negative{0x8000, 0x7fc1};
    constexpr RawScalePair positive{0x0000, 0x7fc1};
    constexpr RawScalePair other_nan{0x8000, 0x7fc2};
    constexpr RawScalePair pairs[]{negative, positive, other_nan, negative, other_nan, positive, positive, negative};
    const auto dictionary = build_scale_pair_dictionary(pairs, 28);
    require(dictionary && dictionary->payload_bytes() == 28, "admit the exact byte grant");
    require(dictionary->table == std::vector<RawScalePair>{negative, positive, other_nan},
            "raw pairs in first occurrence order");
    for (std::size_t group = 0; group < std::size(pairs); ++group)
        require(dictionary->pair_at(group) == pairs[group], "raw negative zero and NaN payloads round trip");
    require(!build_scale_pair_dictionary(pairs, 27), "refuse over grant");
    require(!build_scale_pair_dictionary(std::span(pairs).first(6), 28), "refuse equal-size payload");

    constexpr auto capacity = std::size_t{1} + std::numeric_limits<std::uint16_t>::max();
    constexpr auto unlimited = std::numeric_limits<std::size_t>::max();
    std::vector<RawScalePair> many;
    many.reserve(capacity * 3 + 1);
    for (unsigned repeat = 0; repeat < 3; ++repeat)
        for (std::size_t i = 0; i < capacity; ++i) many.push_back({static_cast<std::uint16_t>(i), 0});
    const auto full = build_scale_pair_dictionary(many, unlimited);
    require(full && full->table.size() == capacity && full->pair_at(capacity - 1) == many[capacity - 1],
            "all uint16 indices including 65535 are usable");
    many.push_back({0, 1});
    require(!build_scale_pair_dictionary(many, unlimited), "refuse 65537 distinct pairs even with a byte gain");
}

PackPlan plan(std::string_view json, std::uint64_t hot = 0) {
    return plan_strix_pack(strix::serve::parse_json_unique(json), kSP2WeightStorage, hot, 1024, 0);
}

void refused_site(std::string_view json, std::string_view tensor) {
    try {
        (void)plan(json);
    } catch (const std::invalid_argument& error) {
        require(std::string_view(error.what()).starts_with("pack site " + std::string(tensor) + " needs "), error.what());
        return;
    }
    throw std::runtime_error("expected site byte refusal for " + std::string(tensor));
}

void site_byte_contract() {
    const auto retained = plan(R"json({"schema":"strix-pack-model/v1", "retained":[
        {"name":"router", "bytes":10, "max_bytes":18446744073709551615}
    ]})json");
    require(retained.tensors.size() == 1 && retained.tensors[0].max_bytes == std::numeric_limits<std::uint64_t>::max(),
            "preserve the full site limit precision");
    refused_site(R"json({"schema":"strix-pack-model/v1", "matrices":[
        {"name":"head", "format":"sp4", "rows":1, "columns":128, "max_bytes":1}
    ]})json", "head");
    refused_site(R"json({"schema":"strix-pack-model/v1", "matrices":[
        {"name":"head", "format":"keep", "source_bytes":10, "max_bytes":9}
    ]})json", "head");
    refused_site(R"json({"schema":"strix-pack-model/v1", "retained":[
        {"name":"router", "bytes":10, "max_bytes":9}
    ]})json", "router");

    const auto cold_bytes = strixpack_matrix_bytes(kSP2WeightStorage, 1, 128);
    const auto hot_bytes = strixpack_matrix_bytes(kSP3WeightStorage, 1, 128);
    const auto result = plan(R"json({"schema":"strix-pack-model/v1", "routes":[[0,0,100],[1,0,20]],
        "expert_groups":[
            {"first_layer":0,"layers":1,"experts":1,"projections":[
                {"name":"up.{layer}.{expert}","rows":1,"columns":128},
                {"name":"down.{layer}.{expert}","rows":1,"columns":128,"max_bytes":)json" +
                std::to_string(cold_bytes) + R"json(}]},
            {"first_layer":1,"layers":1,"experts":1,"projections":[
                {"name":"up.{layer}.{expert}","rows":1,"columns":128},
                {"name":"down.{layer}.{expert}","rows":1,"columns":128,"max_bytes":)json" +
                std::to_string(hot_bytes) + R"json(}]}]})json", 1);
    require(result.fits() && result.hot_experts == 1 && result.tensors.size() == 4, "one complete expert promoted");
    require(result.tensors[0].storage == kSP2WeightStorage && result.tensors[1].bytes == cold_bytes,
            "blocked expert stays cold across both sites");
    require(result.tensors[2].storage == kSP3WeightStorage && result.tensors[3].bytes == hot_bytes,
            "lower-priority expert admitted at the site ceiling");
    require(result.bytes == 2 * (cold_bytes + hot_bytes), "byte total uses only admitted promotions");
}
}  // namespace

int main() {
    try {
        model_role_round_trip();
        dictionary_contract();
        site_byte_contract();
        std::cout << "strix-weight-data-tests: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "strix-weight-data-tests: " << error.what() << '\n';
        return 1;
    }
}
