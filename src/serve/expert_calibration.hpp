#pragma once

#include "strix/session/head_gate_cli.hpp"
#include "strix/weight/calib_moments.hpp"

#include <optional>

namespace strix::serve {

// Teacher-force prompt windows on a single resident load and publish a
// diagonal moment set only after every window has completed.
template<class Decoder>
void capture_expert_windows(Decoder& decoder, std::span<const session::HeadGateWindow> windows,
                            const std::string& path, std::ostream& log) {
    if (std::filesystem::exists(path))
        throw std::invalid_argument("expert calibration output already exists: " + path);
    weight::calib::MomentSet moments(1U, weight::calib::MomentLayout::diagonal, 192U * 1024U * 1024U);
    decoder.set_expert_calibration(&moments);
    try {
        for (const auto& window : windows) {
            decoder.reset_gate_session();
            decoder.set_calibration_window(moments.add_window(window.ids));
            (void)decoder.prefill(window.ids, {});
            decoder.set_calibration_window(std::nullopt);
            log << "strix-expert-calibration/v1 " << window.name << " rows " << window.ids.size() << '\n';
        }
    } catch (...) {
        decoder.set_expert_calibration(nullptr);
        throw;
    }
    decoder.set_expert_calibration(nullptr);
    if (moments.inputs().empty()) throw std::runtime_error("engine captured no routed expert inputs");
    moments.write(path);
    log << weight::calib::kMomentFileTag << " expert_inputs " << moments.inputs().size()
        << " file " << path << '\n';
}

}  // namespace strix::serve
