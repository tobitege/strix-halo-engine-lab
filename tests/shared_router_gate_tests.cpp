#include "moe_core/shared_router_gate.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
constexpr std::size_t width = 2048U, lanes = 256U;
using strix::moe_core::SharedRouterGateBinding;
using strix::moe_core::SharedRouterGateLayout;

void require(bool ok) {
    if (!ok) throw std::runtime_error("shared router gate contract");
}

float widen(std::uint16_t x) {
    return std::bit_cast<float>(std::uint32_t{x} << 16U);
}

// Order of core/gemv_tree.inc with 256 lanes: strided lane sums, then the halving tree.
float tree_sum(const std::array<std::uint16_t, width>& x, const std::array<float, width>& gate) {
    std::array<float, lanes> partial{};
    for (std::size_t lane = 0; lane < lanes; ++lane)
        for (std::size_t f = lane; f < width; f += lanes)
            partial[lane] += widen(x[f]) * gate[f];
    for (std::size_t stride = lanes / 2; stride > 0; stride /= 2)
        for (std::size_t lane = 0; lane < stride; ++lane)
            partial[lane] += partial[lane + stride];
    return partial.front();
}

// Independent oracle: double accumulation in feature order plus the float
// error bound of the tree (width / lanes serial adds, log2(lanes) tree levels).
void require_near_oracle(const std::array<std::uint16_t, width>& x, const std::array<float, width>& gate) {
    double exact = 0.0, magnitude = 0.0;
    for (std::size_t f = 0; f < width; ++f) {
        const double term = static_cast<double>(widen(x[f])) * static_cast<double>(gate[f]);
        exact += term;
        magnitude += std::fabs(term);
    }
    constexpr double depth = static_cast<double>(width / lanes + 8U + 1U);
    const double bound = depth * 0x1p-24 * magnitude * 1.01;
    const float tree = tree_sum(x, gate);
    require(std::fabs(static_cast<double>(tree) - exact) <= bound);
    const double sigmoid = 1.0 / (1.0 + std::exp(-exact));
    const float gated = 1.0F / (1.0F + std::exp(-tree));
    require(std::fabs(static_cast<double>(gated) - sigmoid) <= 0.25 * bound + 4.0 * 0x1p-24);
}

void layout_contract() {
    require(SharedRouterGateLayout::make(0).bytes == 0U);
    require(SharedRouterGateLayout::make(std::uint64_t{UINT32_MAX} + 1U).bytes == 0U);
    require(SharedRouterGateLayout::make(3).bytes == 12U);
    // One F32 row per layer: 8 KiB at width 2048, not the router's 2 MiB (F32) or 1 MiB (BF16).
    require(SharedRouterGateLayout::make(width).bytes == width * sizeof(float));
    std::uint64_t reserve = 0;
    for (std::uint32_t layer = 0; layer < 48U; ++layer) reserve += SharedRouterGateLayout::make(width).bytes;
    require(reserve == 48U * 8192U);
}

struct Owner {
    std::vector<float> rows;
};

// The launchers of one load read the rows published into their own binding; another load (reload) has its own.
void binding_contract() {
    constexpr std::uint32_t hidden = 2048U;
    const int routers[3]{};
    auto first = std::make_shared<Owner>(Owner{std::vector<float>(hidden, 1.0F)});
    auto second = std::make_shared<Owner>(Owner{std::vector<float>(hidden, 2.0F)});
    SharedRouterGateBinding load_a, load_b;
    // Registered launchers see nothing until the owner publishes.
    require(!load_a.find(&routers[0], hidden) && load_a.size() == 0U);
    // Invalid rows, a null owner and a repeated router publish nothing (the binding stays open).
    require(!load_a.publish(first, {{nullptr, first->rows.data(), hidden}}));
    require(!load_a.publish(first, {{&routers[0], nullptr, hidden}}));
    require(!load_a.publish(first, {{&routers[0], first->rows.data(), 0U}}));
    require(!load_a.publish(nullptr, {{&routers[0], first->rows.data(), hidden}}));
    require(!load_a.publish(first, {{&routers[0], first->rows.data(), hidden}, {&routers[0], first->rows.data(), hidden}}));
    require(load_a.size() == 0U);
    // Publication order of rows does not matter; lookups answer only at the row's own width.
    require(load_a.publish(first, {{&routers[2], first->rows.data() + 2, hidden}, {&routers[0], first->rows.data(), hidden}}));
    require(load_a.size() == 2U);
    require(load_a.find(&routers[0], hidden) == first->rows.data());
    require(load_a.find(&routers[2], hidden) == first->rows.data() + 2);
    require(!load_a.find(&routers[1], hidden));
    require(!load_a.find(&routers[0], hidden / 2U));
    // Published once: a second owner cannot take over this load's launchers.
    require(!load_a.publish(second, {{&routers[0], second->rows.data(), hidden}}));
    require(load_a.find(&routers[0], hidden) == first->rows.data());
    // A reload on the same router addresses has its own binding; neither load answers for the other.
    require(!load_b.find(&routers[0], hidden));
    require(load_b.publish(second, {{&routers[0], second->rows.data(), hidden}}));
    require(load_b.find(&routers[0], hidden) == second->rows.data());
    require(load_a.find(&routers[0], hidden) == first->rows.data());
    // The binding keeps its owner (and so its rows) alive after the loader drops it.
    const std::weak_ptr<Owner> watch = first;
    const float* const kept = first->rows.data();
    first.reset();
    require(!watch.expired() && load_a.find(&routers[0], hidden) == kept);
    // ...and releases it with the last launcher that holds the binding.
    std::weak_ptr<Owner> released;
    {
        SharedRouterGateBinding scoped;
        auto third = std::make_shared<Owner>(Owner{std::vector<float>(hidden, 3.0F)});
        released = third;
        const float* const row = third->rows.data();
        require(scoped.publish(std::move(third), {{&routers[1], row, hidden}}));
        require(!released.expired() && scoped.find(&routers[1], hidden) == row);
    }
    require(released.expired());
}

void chain_contract() {
    std::array<std::uint16_t, width> x{};
    std::array<float, width> gate{};
    // Exact case: integer products, the tree and the oracle agree exactly.
    x.fill(0x3f80U);
    for (std::size_t f = 0; f < width; ++f) gate[f] = static_cast<float>(static_cast<int>(f % 7U) - 3);
    double exact = 0.0;
    for (std::size_t f = 0; f < width; ++f) exact += gate[f];
    require(static_cast<double>(tree_sum(x, gate)) == exact);
    // Order sensitive case: the tree is not the serial FMA chain of the router logits.
    gate.fill(0.0F);
    gate[0] = 0x1p24F;
    gate[1] = -0x1p24F;
    gate[lanes] = 1.0F;
    float sequential = 0.0F;
    for (std::size_t f = 0; f < width; ++f) sequential = std::fma(widen(x[f]), gate[f], sequential);
    require(tree_sum(x, gate) != sequential);
    constexpr auto mask = std::uint32_t{0xffff0000U};
    for (std::uint32_t token = 0; token < 64U; ++token) {
        for (std::size_t f = 0; f < width; ++f) {
            const float v = static_cast<float>(static_cast<int>((f * 13U + token) % 97U) - 48) / 32.0F;
            x[f] = static_cast<std::uint16_t>((std::bit_cast<std::uint32_t>(v) & mask) >> 16U);
            gate[f] = std::sin(v + static_cast<float>(f % 9U)) / 64.0F;
        }
        require_near_oracle(x, gate);
    }
}
}

int main() {
    layout_contract();
    binding_contract();
    chain_contract();
}
