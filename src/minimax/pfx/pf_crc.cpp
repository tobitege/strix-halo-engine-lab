#include "minimax/pfx/pf_crc.hpp"
#include "xport/bulk_crc32c.hpp"

namespace strix::minimax::pfx {

std::uint32_t crc32c(const std::byte* data, std::size_t bytes) noexcept {
    return xport::bulk_crc32c({data, bytes});
}

}  // namespace strix::minimax::pfx
