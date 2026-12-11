#pragma once

#include "strix/moe/route_file.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strix::test {

struct RouteSample {
    unsigned rows, layer;
    std::vector<unsigned> ids;
    std::vector<float> weights;
};

inline std::vector<RouteSample> read_routes(const char* path, unsigned experts, unsigned top_k, unsigned max_rows,
                                            unsigned samples_per_width) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const auto end = in.tellg();
    in.seekg(0);
    char magic[sizeof(moe::kRouteFileMagic)]{};
    std::uint32_t version{}, reserved{};
    in.read(magic, sizeof(magic));
    in.read(reinterpret_cast<char*>(&version), sizeof(version));
    in.read(reinterpret_cast<char*>(&reserved), sizeof(reserved));
    if (!in || std::memcmp(magic, moe::kRouteFileMagic, sizeof(magic)) != 0 ||
        version != moe::kRouteFileVersion || reserved != 0U)
        throw std::runtime_error("invalid route file header");

    std::vector<unsigned> sampled(std::size_t{max_rows} + 1U);
    std::vector<RouteSample> result;
    while (in.tellg() < end) {
        moe::RouteRecordHeader h{};
        in.read(reinterpret_cast<char*>(&h), sizeof(h));
        if (!in || h.rows == 0U || h.top_k == 0U || h.top_k > moe::kRouteMaxTopK || h.flags != 0U)
            throw std::runtime_error("invalid route record header");
        const auto bytes = static_cast<std::streamoff>(std::uint64_t{h.rows} * h.top_k * 8U);
        if (bytes > end - in.tellg()) throw std::runtime_error("truncated route record");
        if (h.top_k != top_k || h.rows > max_rows || sampled[h.rows] == samples_per_width) {
            in.seekg(bytes, std::ios::cur);
            continue;
        }
        const auto entries = h.rows * top_k;
        RouteSample sample{h.rows, h.layer, std::vector<unsigned>(entries), std::vector<float>(entries)};
        in.read(reinterpret_cast<char*>(sample.ids.data()), static_cast<std::streamsize>(entries * sizeof(unsigned)));
        in.read(reinterpret_cast<char*>(sample.weights.data()), static_cast<std::streamsize>(entries * sizeof(float)));
        if (!in || std::any_of(sample.ids.begin(), sample.ids.end(), [experts](unsigned id) { return id >= experts; }) ||
            std::any_of(sample.weights.begin(), sample.weights.end(), [](float w) { return !std::isfinite(w); }))
            throw std::runtime_error("invalid expert id or weight in route record");
        result.push_back(std::move(sample));
        ++sampled[h.rows];
    }
    if (!in || result.empty()) throw std::runtime_error("no compatible route records");
    return result;
}

}  // namespace strix::test
