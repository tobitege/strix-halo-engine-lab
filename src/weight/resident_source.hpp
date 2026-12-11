#pragma once

#include "strix/weight/source.hpp"

namespace strix::weight {

// Position-independent staging reads use the original indexed handle where
// supported. Other source types keep their own read contract.
[[nodiscard]] Status read_for_resident_load(const Source& source, ByteRange range, std::span<Byte> out);

}  // namespace strix::weight
