#pragma once

#include <cstdint>

namespace strix {

enum class SpeculationRandomDrawClass : std::uint8_t {
    serial_target = 0,
    draft_acceptance = 1,
    residual_fallback = 2,
    draft_proposal = 3,
    keyed_token_race = 4,
};

struct SpeculationRngIdentity {
    std::uint64_t seed = 0;
    std::uint64_t request_identity = 0;
    std::uint64_t sampling_policy_identity = 0;
};

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRIX_SPEC_RNG_HD __host__ __device__
#else
#define STRIX_SPEC_RNG_HD
#endif

namespace speculation_rng_detail {

inline constexpr std::uint64_t offset = 14695981039346656037ULL;

STRIX_SPEC_RNG_HD constexpr void hash_word(std::uint64_t& hash, std::uint64_t word) noexcept {
    for (unsigned shift = 0; shift < 64; shift += 8) {
        hash ^= (word >> shift) & 0xffULL;
        hash *= 1099511628211ULL;
    }
}

[[nodiscard]] STRIX_SPEC_RNG_HD constexpr std::uint64_t identity_key(
    const SpeculationRngIdentity& identity) noexcept {
    auto hash = offset;
    hash_word(hash, identity.seed);
    hash_word(hash, identity.request_identity);
    hash_word(hash, identity.sampling_policy_identity);
    return hash;
}

[[nodiscard]] STRIX_SPEC_RNG_HD constexpr std::uint64_t draw_bits(
    std::uint64_t identity_key, std::uint64_t position, SpeculationRandomDrawClass draw,
    std::uint32_t index = 0) noexcept {
    hash_word(identity_key, position);
    hash_word(identity_key, static_cast<std::uint64_t>(draw));
    hash_word(identity_key, index);
    auto value = identity_key + 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31U);
}

[[nodiscard]] STRIX_SPEC_RNG_HD constexpr double uniform(
    std::uint64_t key, std::uint64_t position, SpeculationRandomDrawClass draw,
    std::uint32_t index = 0) noexcept {
    return static_cast<double>(draw_bits(key, position, draw, index) >> 11U) * (1.0 / 9007199254740992.0);
}

}  // namespace speculation_rng_detail
#undef STRIX_SPEC_RNG_HD

[[nodiscard]] std::uint64_t speculation_rng_identity(
    const SpeculationRngIdentity& identity);

[[nodiscard]] std::uint64_t speculation_random_u64(
    const SpeculationRngIdentity& identity,
    std::uint64_t absolute_position,
    SpeculationRandomDrawClass draw_class,
    std::uint32_t draw_index = 0);

[[nodiscard]] double speculation_uniform01(
    const SpeculationRngIdentity& identity,
    std::uint64_t absolute_position,
    SpeculationRandomDrawClass draw_class,
    std::uint32_t draw_index = 0);

}  // namespace strix
