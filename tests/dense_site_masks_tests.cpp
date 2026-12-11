// Site masks of the tiled dense projection (strix/dense_site_masks.hpp): the defaults (VEC 69, LEAN 40), explicit
// values, explicit 0 = off, and STRIX_QPF2K_GDN_VEC_EPILOGUE=0 clearing only the GDN input bit.
#include "strix/dense_site_masks.hpp"

#include <cstdio>

namespace {
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
}  // namespace

int main() {
    namespace m = strix::dense_site_masks;
    static_assert(m::resolve_vec(-1, true) == 69U && m::resolve_lean(-1) == 40U);
    expect(m::resolve_vec(-1, true) == 69U, "unset VEC_SITES = 69 (GDN in, QSA q|k|v, GDN in BF16 rows)");
    expect(m::resolve_lean(-1) == 40U, "unset LEAN_SITES = 40 (QSA out, shared down)");
    expect(m::resolve_vec(-7, true) == 69U && m::resolve_lean(-7) == 40U, "a negative spelling keeps the default");
    expect(m::resolve_vec(0, true) == 0U && m::resolve_lean(0) == 0U, "explicit 0 disables every site");
    expect(m::resolve_vec(1, true) == 1U && m::resolve_vec(79, true) == 79U && m::resolve_lean(8) == 8U,
        "explicit masks are taken as spelled (1 = the former VEC default, 0 = the former LEAN default)");
    expect(m::resolve_vec(-1, false) == 68U && m::resolve_vec(79, false) == 78U && m::resolve_vec(1, false) == 0U,
        "GDN_VEC_EPILOGUE=0 clears bit 1 only");
    if (failures) return 1;
    std::puts("dense site masks: ok");
    return 0;
}
