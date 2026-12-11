// The routed-expert body a decode cohort union binds (moe_core::decode_cohort_float_union_body).
#include "moe_core/decode_schedule.hpp"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

namespace {
using strix::moe_core::DecodeCohortUnionBody;
using strix::moe_core::decode_cohort_float_union_body;

int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

constexpr std::size_t kCsr = 32U;  // the A8 CSR row tables of the HIP body
static_assert(decode_cohort_float_union_body(32U, kCsr, false, true) == DecodeCohortUnionBody::csr);
static_assert(decode_cohort_float_union_body(32U, kCsr, true, true) == DecodeCohortUnionBody::wmma_window);
static_assert(decode_cohort_float_union_body(32U, kCsr, false, false) == DecodeCohortUnionBody::none);
static_assert(decode_cohort_float_union_body(33U, kCsr, false, true) == DecodeCohortUnionBody::none);
static_assert(decode_cohort_float_union_body(3U, kCsr, true, true) == DecodeCohortUnionBody::none);
}  // namespace

int main() {
    // Every union width a C2..C16 cohort can form: the CSR body binds exactly the widths its
    // row tables hold, the WMMA form keeps precedence where the backend admits it, the off
    // switch restores per-chunk rows, and no width beyond the tables ever binds the CSR body.
    for (std::size_t rows = 0; rows <= 128U; ++rows) {
        const bool fits = rows >= 4U && rows <= kCsr;
        for (const bool wmma : {false, true}) {
            for (const bool csr : {false, true}) {
                const auto body = decode_cohort_float_union_body(rows, kCsr, wmma, csr);
                const auto want = !fits ? DecodeCohortUnionBody::none
                    : wmma ? DecodeCohortUnionBody::wmma_window
                    : csr ? DecodeCohortUnionBody::csr : DecodeCohortUnionBody::none;
                expect(body == want, "union body selection");
                expect(!(body == DecodeCohortUnionBody::csr && rows > kCsr), "CSR body beyond its row tables");
                expect(!(body == DecodeCohortUnionBody::csr && !csr), "CSR body with the off switch");
            }
        }
    }
    // The C8 rounds of the served route: 8 lanes x R2 = 16 rows, 8 x R4 = 32 rows bind the CSR body.
    expect(decode_cohort_float_union_body(16U, kCsr, false, true) == DecodeCohortUnionBody::csr, "C8 R2 union");
    expect(decode_cohort_float_union_body(32U, kCsr, false, true) == DecodeCohortUnionBody::csr, "C8 R4 union");
    if (failures) return EXIT_FAILURE;
    std::puts("moe cohort union body: CSR binds 4..32 rows, WMMA first, off switch per chunk");
    return EXIT_SUCCESS;
}
