// Replay a route tap recording through the host MoE tile planner.
#include "strix/model_description.hpp"
#include "strix/moe/route_file.hpp"
#include "strix/moe_plan.hpp"

#include <charconv>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

namespace {

using Model = strix::model_description::ModelDescription;
using Value = strix::model_description::Value;

std::uint32_t positive_u32(const Value* field, std::string_view name) {
    const auto* value = field ? std::get_if<std::int64_t>(&field->data) : nullptr;
    if (!value || *value <= 0 || *value > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument(std::string(name) + " must be a positive 32-bit integer");
    return static_cast<std::uint32_t>(*value);
}

std::vector<std::uint32_t> tile_capacities(const Model& model) {
    constexpr std::string_view name = "moe.expert_tile_capacities";
    const auto* field = model.find(name);
    const auto* array = field ? std::get_if<Value::Array>(&field->data) : nullptr;
    if (!array || array->empty())
        throw std::invalid_argument(std::string(name) + " must list physical tile heights");
    std::vector<std::uint32_t> capacities;
    for (const auto& value : *array) {
        const auto capacity = positive_u32(&value, name);
        if (!capacities.empty() && capacities.back() >= capacity)
            throw std::invalid_argument(std::string(name) + " must be strictly increasing");
        capacities.push_back(capacity);
    }
    return capacities;
}

std::uint64_t decimal(const std::string& token) {
    std::uint64_t value = 0;
    const auto* end = token.data() + token.size();
    const auto parsed = std::from_chars(token.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::invalid_argument("invalid unsigned integer in expert bytes: " + token);
    return value;
}

std::map<std::uint32_t, std::vector<std::uint64_t>> layer_bytes(
    const char* path, std::uint32_t experts) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error(std::string("cannot open expert bytes ") + path);
    std::map<std::uint32_t, std::vector<std::uint64_t>> layers;
    for (std::string line; std::getline(file, line);) {
        std::istringstream row(line);
        std::string token;
        if (!(row >> token)) continue;
        const auto layer = decimal(token);
        if (layer > std::numeric_limits<std::uint32_t>::max())
            throw std::invalid_argument("expert bytes layer is out of range");
        std::vector<std::uint64_t> bytes;
        while (row >> token) bytes.push_back(decimal(token));
        if (bytes.size() == 1) bytes.resize(experts, bytes.front());
        if (bytes.size() != experts)
            throw std::invalid_argument("each expert bytes row needs one byte count or one per expert");
        if (!layers.emplace(static_cast<std::uint32_t>(layer), std::move(bytes)).second)
            throw std::invalid_argument("duplicate layer in expert bytes");
    }
    if (!file.eof()) throw std::runtime_error(std::string("cannot read expert bytes ") + path);
    return layers;
}

void print_plan(const strix::moe::RouteRecordHeader& record, std::uint64_t call,
                const strix::moe::RouteCallStats& stats,
                std::uint32_t capacity, const strix::MoeExpertExecutionPlan& plan) {
    std::uint64_t padding = 0;
    for (const auto& tile : plan.batches) padding += tile.tile_rows - tile.logical_rows;
    std::cout << call << '\t' << record.layer << '\t' << record.rows << '\t' << record.top_k
              << '\t' << plan.assignments << '\t' << stats.u << '\t' << capacity << '\t' << plan.expert_batches
              << '\t' << padding << '\t' << plan.grouped_weight_bytes << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: strix-moe-tile-replay ROUTES MODEL.toml EXPERT_BYTES.tsv\n"
                     "EXPERT_BYTES.tsv: one line per recorded layer, with the layer ID followed by one uniform\n"
                     "packed byte count or one count per expert in expert ID order. Include every operand read per tile.\n";
        return 2;
    }

    try {
        const auto model = strix::model_description::load(argv[2]);
        const auto experts = positive_u32(model.find("dims.experts"), "dims.experts");
        const auto capacities = tile_capacities(model);
        const auto bytes = layer_bytes(argv[3], experts);

        std::cout << "call\tlayer\trows\ttop_k\tassignments\tdistinct_experts\tmax_capacity"
                     "\ttiles\tpadding_rows\tlogical_weight_bytes\n";
        std::uint64_t call = 0;
        std::vector<std::uint32_t> scratch;
        strix::moe::RouteTap::for_each_record_ids(argv[1], [&](const auto& record, const auto ids) {
            const auto layer = bytes.find(record.layer);
            if (layer == bytes.end())
                throw std::invalid_argument("missing expert bytes for layer " + std::to_string(record.layer));
            const auto csr = strix::build_moe_grouping_plan({record.rows, record.top_k, experts, 0, ids});
            const auto stats = strix::moe::route_call_stats(ids.data(), record.rows, record.top_k, scratch);
            print_plan(record, call, stats, 0,
                       strix::plan_tiles(csr, {}, layer->second, strix::MoeTileSchedule::legacy));
            const std::span<const std::uint32_t> choices(capacities);
            for (std::size_t i = 0; i < choices.size(); ++i) {
                print_plan(record, call, stats, choices[i],
                           strix::plan_tiles(csr, choices.first(i + 1), layer->second));
            }
            ++call;
        });
        if (!std::cout) throw std::runtime_error("failed to write tile replay output");
    } catch (const std::exception& e) {
        std::cerr << "strix-moe-tile-replay: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
