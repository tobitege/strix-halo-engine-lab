#include "strix/spec/verify/speculation_rng.hpp"

#include <stdexcept>

namespace strix {
namespace {

std::uint64_t validated_key(const SpeculationRngIdentity& identity) {
    if (identity.request_identity == 0 || identity.sampling_policy_identity == 0)
        throw std::invalid_argument("speculation RNG requires non-zero request and sampling-policy identities");
    return speculation_rng_detail::identity_key(identity);
}

}  // namespace

std::uint64_t speculation_rng_identity(const SpeculationRngIdentity& identity) {
    const auto key = validated_key(identity);
    // Zero is reserved in receipts. The draw stream uses the original key.
    return key == 0 ? 1U : key;
}

std::uint64_t speculation_random_u64(const SpeculationRngIdentity& identity, std::uint64_t position,
                                     SpeculationRandomDrawClass draw, std::uint32_t index) {
    return speculation_rng_detail::draw_bits(validated_key(identity), position, draw, index);
}

double speculation_uniform01(const SpeculationRngIdentity& identity, std::uint64_t position,
                              SpeculationRandomDrawClass draw, std::uint32_t index) {
    return speculation_rng_detail::uniform(validated_key(identity), position, draw, index);
}

}  // namespace strix
