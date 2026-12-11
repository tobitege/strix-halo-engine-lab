#pragma once

#include <algorithm>
#include <cstddef>
#include <exception>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strix::device {

// Longest exception text a capture receipt carries (one stderr line).
inline constexpr std::size_t kCaptureDetailMax = 160U;

// The text of a body that threw while a graph was recorded, made safe for a
// quoted receipt field: quotes and backslashes become apostrophes, control
// characters become spaces, and the text is cut at kCaptureDetailMax.
[[nodiscard]] inline std::string capture_detail_text(std::string_view text) {
    std::string out;
    out.reserve(std::min(text.size(), kCaptureDetailMax));
    for (const char c : text) {
        if (out.size() == kCaptureDetailMax) break;
        const auto byte = static_cast<unsigned char>(c);
        out.push_back(c == '"' || c == '\\' ? '\'' : byte < 0x20U || byte == 0x7FU ? ' ' : c);
    }
    return out;
}

// The receipt text of a captured exception (empty for none).
[[nodiscard]] inline std::string capture_exception_text(const std::exception_ptr& error) {
    if (!error) return {};
    try {
        std::rethrow_exception(error);
    } catch (const std::exception& e) {
        return capture_detail_text(e.what());
    } catch (...) {
        return "non-standard exception";
    }
}

// The dense input widths a capture body may present to a row-scaled dense
// context whose split tables are staged before any capture: zero and widths
// that are not a multiple of 32 (no split table exists for them) are dropped,
// the rest sorted and unique.
[[nodiscard]] inline std::vector<unsigned> capture_dense_widths(std::span<const unsigned> widths) {
    std::vector<unsigned> out;
    for (const auto width : widths)
        if (width != 0U && width % 32U == 0U) out.push_back(width);
    std::ranges::sort(out);
    const auto [first, last] = std::ranges::unique(out);
    out.erase(first, last);
    return out;
}

} // namespace strix::device
