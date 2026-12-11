#include "strix/ds41_dense_geometry.hpp"
#include "strix/model_data/glm_5_3_flash.hpp"
#include "strix/model_data/minimax_m3_1_flash.hpp"
#include "strix/pair/tp_binding.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

namespace {

using namespace strix::pair;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <class Fn>
void rejects(Fn fn) {
    try { fn(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid TP binding was accepted");
}

void model(std::uint32_t layers, std::uint32_t world, std::uint32_t width) {
    require(world == 2U, "reference TP world changed");
    partition::Partition tensor;
    tensor.admissible = true;
    tensor.form = partition::Form::tensor;
    tensor.groups = {{0U, layers, {0U, 1U}}};
    for (std::uint32_t rank = 0; rank < world; ++rank) {
        const auto bound = bind_tp(tensor, rank, layers, world);
        require(bound.rank == rank && bound.world == world && bound.head && !bound.grouped &&
                bound.layer_begin == 0U && bound.layer_end == layers, "two-rank mapping changed");
        check_tp_step(nullptr, bound, 1U, width, 0U);
        rejects([&] { check_tp_stage(bound, layers, world); });
        rejects([&] { check_tp_step(&bound, bound, 1U, width, width); });
    }

    const auto cut = layers / 2U;
    const auto launch = tp_cut(cut, layers, world);
    require(bind_tp(launch, 2U, layers, world).rank == 0U, "explicit cut did not bind the tail leader");
    auto grouped = launch;
    grouped.groups[0].ranks = {3U, 1U};
    grouped.groups[1].ranks = {2U, 0U};
    const std::array<std::uint32_t, 4> ranks{3U, 1U, 2U, 0U};
    for (const auto rows : {1U, 8U}) {
        const auto elements = std::size_t{rows} * width;
        for (std::size_t i = 0; i < ranks.size(); ++i) {
            const auto stage = bind_tp(grouped, ranks[i], layers, world);
            const bool head = i >= world;
            require(stage.rank == i % world && stage.world == world && stage.grouped && stage.head == head,
                    "global rank leaked into a local pair");
            require(stage.layer_begin == (head ? cut : 0U) && stage.layer_end == (head ? layers : cut),
                    "incorrect local layer range");
            check_tp_stage(stage, layers, world);
            check_tp_step(&stage, stage, rows, width, elements);
            rejects([&] { check_tp_step(&stage, stage, rows, width, elements - 1U); });
            rejects([&] { check_tp_step(nullptr, stage, rows, width, elements); });
            auto other = bind_tp(grouped, ranks[(i + world) % ranks.size()], layers, world);
            rejects([&] { check_tp_step(&other, stage, rows, width, elements); });
            other = stage;
            ++other.rank;
            rejects([&] { check_tp_step(&other, stage, rows, width, elements); });
            other = stage;
            other.layer_end = other.layer_begin;
            rejects([&] { check_tp_stage(other, layers, world); });
        }
    }

    // Distinct rank shards with a cancellation across the seam. A four-way
    // fold or restarting the residual at the tail produces different bits.
    const auto layer = [](float residual, std::uint32_t l) {
        const float local0 = l % 2U == 0U ? 0x1p24F : -0x1p24F;
        const float local1 = l % 2U == 0U ? -0x1.fffffep23F : 0x1p24F;
        return (residual + local0) + local1;
    };
    const auto whole = bind_tp(tensor, 0U, layers, world);
    const auto front = bind_tp(grouped, 3U, layers, world);
    const auto tail = bind_tp(grouped, 2U, layers, world);
    const auto run = [&](float residual, const TpBinding& b) {
        for (auto l = b.layer_begin; l < b.layer_end; ++l) residual = layer(residual, l);
        return residual;
    };
    require(std::bit_cast<std::uint32_t>(run(0.0F, whole)) ==
            std::bit_cast<std::uint32_t>(run(run(0.0F, front), tail)), "seam changed the ordered fold");

    rejects([&] { (void)bind_tp(grouped, 4U, layers, world); });
    auto bad = grouped;
    bad.groups[0].ranks[0] = bad.groups[1].ranks[0];
    rejects([&] { (void)bind_tp(bad, 1U, layers, world); });
    bad = grouped;
    ++bad.groups[1].layer_begin;
    rejects([&] { (void)bind_tp(bad, 1U, layers, world); });
    bad = tensor;
    bad.groups[0].ranks = {0U, 1U, 2U, 3U};
    rejects([&] { (void)bind_tp(bad, 1U, layers, world); });
    bad = grouped;
    bad.head_rank = 0U;
    rejects([&] { (void)bind_tp(bad, 1U, layers, world); });
    bad = grouped;
    bad.exact = false;
    rejects([&] { (void)bind_tp(bad, 1U, layers, world); });
}

}  // namespace

int main() try {
    namespace mm = strix::model_data::minimax_m3_1_flash;
    namespace glm = strix::model_data::glm_5_3_flash;
    namespace ds = strix::ds41::dense_geometry;
    model(static_cast<std::uint32_t>(mm::dims::layers), static_cast<std::uint32_t>(mm::pair::world),
          static_cast<std::uint32_t>(2 * mm::dims::hidden));
    model(static_cast<std::uint32_t>(glm::dims::layers), static_cast<std::uint32_t>(glm::pair::world),
          static_cast<std::uint32_t>(glm::dims::hidden * glm::extras::hyper_connections::rank));
    model(static_cast<std::uint32_t>(ds::m::dims::layers), ds::kTpWorld,
          static_cast<std::uint32_t>(ds::m::dims::hidden));
    std::puts("TP binding PASS: MiniMax, GLM and DeepSeek reference widths and grouped rank order");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
