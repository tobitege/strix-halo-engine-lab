#pragma once

#include "strix/profiles/hy4.hpp"

#include <charconv>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::hy4 {

struct ProfileOverrides {
    std::optional<std::uint32_t> prompt_rows;
    std::optional<bool> head_q8;
};

// The shared profile parser records both spellings of each lever. Consume those same options at the
// application boundary and validate their typed execution values once for rank and serve.
inline ProfileOverrides take_profile_options(std::vector<std::string>& args, ::strix::profile::Inputs& inputs) {
    ::strix::profile::take_options(profile::engine(), args, inputs);
    ProfileOverrides out;
    std::vector<std::string> kept;
    kept.reserve(args.size());
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string_view word = args[i];
        const auto equal = word.find('=');
        const auto name = word.substr(0, equal);
        if (name != "--prompt-rows" && name != "--head-q8") {
            kept.push_back(args[i]);
            continue;
        }
        if (equal == std::string_view::npos && i + 1 == args.size())
            throw std::invalid_argument(std::string(name) + " needs a value");
        const auto value = equal == std::string_view::npos ? std::string_view(args[++i]) : word.substr(equal + 1);
        if (name == "--head-q8") {
            if (value != "0" && value != "1") throw std::invalid_argument("--head-q8 expects 0 or 1");
            out.head_q8 = value == "1";
        } else {
            std::uint32_t rows = 0U;
            const auto* end = value.data() + value.size();
            const auto [ptr, error] = std::from_chars(value.data(), end, rows);
            if (error != std::errc{} || ptr != end)
                throw std::invalid_argument("--prompt-rows needs a non-negative 32-bit integer");
            out.prompt_rows = rows;
        }
    }
    args = std::move(kept);
    return out;
}

// Typed load choices consumed by both native HIP entry points after resolving the profile.
struct ForwardProfile {
    std::optional<std::uint32_t> prompt_rows;
    std::optional<bool> head_q8;
    std::string decode_iu4;  // TURBO decode_iu4 classes: calibrated packs beside the parts
    bool moe_route_bf16 = false;
    bool prompt_q8_f16 = false;
    std::string decode_q6;   // FAST decode_q6 classes: lossy 6-bit copies made at load
};

inline ForwardProfile forward_profile(const ::strix::profile::Resolution& resolved) {
    namespace sp = ::strix::profile;
    ForwardProfile out;
    if (const auto* e = resolved.find("head_q8"); e && sp::applied(e->status))
        out.head_q8 = e->value == "1";
    // A decode copy lever's classes: "" when off or not applied; a value named explicitly (environment or CLI) runs
    // while its cell is pending.
    const auto copy_classes = [&](std::string_view lever) -> std::string {
        const auto* e = resolved.find(lever);
        if (e == nullptr || e->value == "off" || e->value.empty()) return {};
        return sp::applied(e->status) || e->status == sp::Status::explicit_env || e->status == sp::Status::explicit_cli
                   ? e->value : std::string{};
    };
    out.decode_iu4 = copy_classes("decode_iu4");
    out.decode_q6 = copy_classes("decode_q6");
    out.moe_route_bf16 = (resolved.profile == sp::Name::fast || resolved.profile == sp::Name::turbo) &&
        copy_classes("moe_route_bf16") == "1";
    out.prompt_q8_f16 = copy_classes("prompt_q8_f16") == "1";
    if (const auto* e = resolved.find("prompt_rows");
        e && (sp::applied(e->status) || (out.prompt_q8_f16 && e->status == sp::Status::explicit_cli)))
        out.prompt_rows = static_cast<std::uint32_t>(std::stoul(e->value));
    return out;
}

}  // namespace strix::hy4
