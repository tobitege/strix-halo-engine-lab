#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::session {

// The order identity is a project-declared string without JSON escapes.
inline std::string gate_order_null_receipt(std::string routes, std::string_view order,
                                           std::uint64_t applications, std::string_view window) {
    if (applications == 0U)
        throw std::runtime_error("--gate-order-null was not applied in gate window " + std::string(window));
    if (routes.empty() || routes.back() != '}')
        throw std::runtime_error("gate route receipt is not a JSON object");
    routes.pop_back();
    routes += ",\"null\":{\"order\":\"" + std::string(order) + "\",\"applications\":" +
              std::to_string(applications) + "}}";
    return routes;
}

}  // namespace strix::session
