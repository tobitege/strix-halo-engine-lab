// The lever registry table (strix/levers.hpp registry() and find()): the only translation unit that compiles the
// generated rows of strix/levers_registry.inc, so adding or removing a switch rebuilds this file and relinks.

#include "strix/levers.hpp"

#include <algorithm>
#include <iterator>
#include <span>
#include <string_view>

namespace strix::levers {
namespace {

constexpr Desc kRegistry[] = {
#include "strix/levers_registry.inc"
};

}  // namespace

std::span<const Desc> registry() noexcept { return kRegistry; }

const Desc* find(std::string_view name) noexcept {
    const auto it = std::lower_bound(std::begin(kRegistry), std::end(kRegistry), name,
                                     [](const Desc& d, std::string_view n) { return d.name < n; });
    return it != std::end(kRegistry) && it->name == name ? &*it : nullptr;
}

}  // namespace strix::levers
