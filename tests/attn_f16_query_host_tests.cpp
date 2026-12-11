#include "attn_core/two_term_model.hpp"

#include <cmath>
#include <cstdio>

namespace {
namespace model = strix::attn_core::model;

bool verify_score() {
    double exact = 0.0;
    double single = 0.0;
    double compensated = 0.0;
    double bound = 0.0;
    for (unsigned d = 0; d < 128U; ++d) {
        const float q = 0.75F + static_cast<float>(d % 13U) * 0.000172F;
        const float k = model::round_to_f16(0.125F + static_cast<float>(d % 5U) * 0.0167F);
        const auto terms = model::split(q, model::Format::f16, 2U);
        exact += double(q) * k;
        single += double(terms.hi) * k;
        compensated += model::device_product(terms, {k, 0.0F});
        bound += model::operand_bound(q, model::Format::f16, 2U) * std::fabs(k);
    }
    return std::fabs(exact - compensated) <= bound &&
           std::fabs(exact - compensated) < std::fabs(exact - single) / 100.0;
}
}  // namespace

int main() {
    if (!verify_score()) {
        std::fputs("FP16 residual score fell outside the operand bound\n", stderr);
        return 1;
    }
    const auto small = model::split(0x1.04p-20F, model::Format::f16, 2U);
    const auto large = model::split(65520.0F, model::Format::f16, 2U);
    if (small.lo != 0 || !std::isinf(large.hi) || large.lo != 0) return 1;
    return 0;
}
