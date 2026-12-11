#pragma once
// RoutePrune (FAST, default off): host declaration of the shared route-pruning policy (device side:
// src/moe_core/route_prune.hpp). Governed by the profile table row "moe_route_prune"
// (STRIX_QPF2K_MOE_ROUTE_PRUNE / --prefill-moe-route-prune). Spec grammar:
//   ""  | "off" | "0"      no pruning (the default; identity bytes unchanged)
//   rel<f>[n]              keep assignments whose weight is >= f * the row's weight sum      (0 < f < 1)
//   topp<f>[n]             keep the best assignments until their mass reaches f * the sum     (0 < f < 1)
//   cap<k>[n]              keep the k best assignments of each row                           (1 <= k <= 31)
// A trailing "n" renormalises the kept weights to the row's original sum. The best assignment is always kept.
#include "strix/env_flags.hpp"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace strix::moe_core {

#if defined(__HIPCC__)
#define STRIX_ROUTE_PRUNE_HD __host__ __device__
#define STRIX_ROUTE_PRUNE_INLINE __host__ __device__ inline __attribute__((always_inline))  // = __forceinline__, no runtime header
#elif defined(__CUDACC__)
// nvcc always provides __forceinline__ (host_defines.h): GNU always_inline on GCC/Clang hosts, __forceinline on MSVC.
#define STRIX_ROUTE_PRUNE_HD __host__ __device__
#define STRIX_ROUTE_PRUNE_INLINE __host__ __device__ __forceinline__
#else
#define STRIX_ROUTE_PRUNE_HD
#define STRIX_ROUTE_PRUNE_INLINE inline
#endif

struct RoutePrune {
    enum Mode : unsigned { off = 0U, relative = 1U, top_p = 2U, cap = 3U };
    unsigned mode = off;
    float value = 0.0F;
    unsigned renorm = 0U;
    STRIX_ROUTE_PRUNE_HD constexpr bool active() const { return mode != off; }
};

// Keep mask of one row (bit s = slot s stays). k <= 32. A row with a non-finite or non-positive weight sum is left whole
// (the validity checks of the planner decide). sum = ordered sum of the k weights, kept = ordered sum of the kept ones.
STRIX_ROUTE_PRUNE_INLINE unsigned route_prune_keep(const float* w, unsigned k, RoutePrune p,
                                                       float& sum, float& kept) {
    const unsigned all = k >= 32U ? 0xffffffffU : (1U << k) - 1U;
    sum = 0.0F;
    for (unsigned s = 0; s < k; ++s) sum = sum + w[s];
    kept = sum;
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    const bool finite = isfinite(sum);
#else
    const bool finite = std::isfinite(sum);
#endif
    if (!p.active() || !(sum > 0.0F) || !finite) return all;
    const float bound = p.value * sum;
    unsigned mask = 0U;
    for (unsigned s = 0; s < k; ++s) {
        unsigned rank = 0U;
        float before = 0.0F;  // mass of the slots ranked ahead of s
        for (unsigned q = 0; q < k; ++q)
            if (w[q] > w[s] || (w[q] == w[s] && q < s)) { ++rank; before = before + w[q]; }
        const bool keep = rank == 0U || (p.mode == RoutePrune::relative ? w[s] >= bound
                                         : p.mode == RoutePrune::top_p ? before < bound
                                         : static_cast<float>(rank) < p.value);
        if (keep) mask |= 1U << s;
    }
    kept = 0.0F;
    for (unsigned s = 0; s < k; ++s) if (mask >> s & 1U) kept = kept + w[s];
    return mask;
}

STRIX_ROUTE_PRUNE_INLINE float route_prune_scale(RoutePrune p, float sum, float kept) {
    return p.renorm && kept > 0.0F ? sum / kept : 1.0F;
}

// Pack a fixed cap in original slot order into disjoint rows. The caller consumes
// exactly cap slots when this succeeds and marks invalid routes as failed.
STRIX_ROUTE_PRUNE_INLINE bool route_prune_pack_cap(const unsigned* ids, const float* weights, unsigned top_k,
                                                     unsigned cap, RoutePrune p, unsigned* packed_ids,
                                                     float* packed_weights) {
    float sum, kept;
    const auto mask = route_prune_keep(weights, top_k, p, sum, kept);
    const float scale = route_prune_scale(p, sum, kept);
    unsigned count = 0U;
    for (unsigned slot = 0; slot < top_k; ++slot) {
        if ((mask >> slot & 1U) == 0U) continue;
        if (count == cap) return false;
        packed_ids[count] = ids[slot];
        packed_weights[count] = p.renorm ? weights[slot] * scale : weights[slot];
        ++count;
    }
    return count == cap;
}

#undef STRIX_ROUTE_PRUNE_HD
#undef STRIX_ROUTE_PRUNE_INLINE

// Effective policy for a model with top_k routed slots. The best slot of a row is always kept, so a cap at or
// above top_k (cap9 on a top-8 model) or any spec on a top-1 model keeps every slot: such a request is inert and
// resolves off, so it neither declines other routes nor changes the plan. top_k == 0 (unknown) keeps the request.
inline constexpr RoutePrune route_prune_for_top_k(RoutePrune p, unsigned top_k) {
    if (!p.active() || top_k == 0U) return p;
    if (top_k == 1U || (p.mode == RoutePrune::cap && p.value >= static_cast<float>(top_k))) return {};
    return p;
}

inline RoutePrune parse_route_prune(std::string_view text) {
    if (text.empty() || text == "off" || text == "0") return {};
    RoutePrune p{};
    const auto take = [&](std::string_view head, unsigned mode) {
        if (text.substr(0, head.size()) != head) return false;
        text.remove_prefix(head.size());
        p.mode = mode;
        return true;
    };
    if (!take("rel", RoutePrune::relative) && !take("topp", RoutePrune::top_p) && !take("cap", RoutePrune::cap))
        throw std::invalid_argument("MoE route prune spec must be off, rel<f>[n], topp<f>[n] or cap<k>[n]");
    if (!text.empty() && text.back() == 'n') { p.renorm = 1U; text.remove_suffix(1); }
    // Decimal, locale-independent input only: no whitespace, controls, hex or nonfinite spellings.
    if (text.empty() || text.find_first_not_of("0123456789.eE+-") != std::string_view::npos)
        throw std::invalid_argument("MoE route prune spec has an invalid value");
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), p.value);
    const bool whole = parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size();
    const bool range = p.mode == RoutePrune::cap ? p.value >= 1.0F && p.value <= 31.0F && p.value == static_cast<float>(static_cast<unsigned>(p.value))
                                                 : p.value > 0.0F && p.value < 1.0F;
    if (!whole || !range)
        throw std::invalid_argument("MoE route prune spec has an invalid value");
    return p;
}

// Canonical, JSON-safe identity tag, derived from the actual float policy (not input spelling).
inline std::string route_prune_tag(RoutePrune p) {
    if (!p.active()) return {};
    char number[64];
    const auto result = std::to_chars(number, number + sizeof(number), p.value);
    if (result.ec != std::errc{}) throw std::runtime_error("cannot format MoE route prune value");
    std::string tag = p.mode == RoutePrune::cap ? "cap" : p.mode == RoutePrune::relative ? "rel" : "topp";
    tag.append(number, result.ptr);
    if (p.renorm) tag += 'n';
    return tag;
}
inline std::string route_prune_tag(std::string_view text) { return route_prune_tag(parse_route_prune(text)); }

// Process-wide request. Startup may bind the final environment after admission;
// execution uses the cached policy for the lifetime of the run.
inline const std::string& route_prune_active_tag(bool bind = false) {
    const auto read = [] {
        const char* value = strix::envcfg::text("STRIX_QPF2K_MOE_ROUTE_PRUNE");
        return route_prune_tag(value ? value : "");
    };
    static std::string tag = read();
    if (bind) tag = read();
    return tag;
}
inline RoutePrune route_prune_active() { return parse_route_prune(route_prune_active_tag()); }

// Host-only diagnostic sink. A failed record poisons the sink permanently; never append
// behind a partial record. The lock covers the whole record and flush for all callers
// sharing this writer. Separate processes must use separate census destinations.
struct RouteCensusFileIo {
    static std::FILE* open(const char* path) { return std::fopen(path, "ab"); }
    static std::size_t write(const void* data, std::size_t size, std::size_t count, std::FILE* file) {
        return std::fwrite(data, size, count, file);
    }
    static int flush(std::FILE* file) { return std::fflush(file); }
    static void close(std::FILE* file) { std::fclose(file); }
};
template<class Io = RouteCensusFileIo>
class RouteCensusWriter {
public:
    explicit RouteCensusWriter(std::string path) : path_(std::move(path)) {}
    ~RouteCensusWriter() { if (file_) Io::close(file_); }
    void append(std::uint32_t rows, std::uint32_t top_k, std::uint32_t experts,
                const float* weights, const std::uint32_t* ids) {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (failed_) throw std::runtime_error("route census '" + path_ + "': disabled after record failure");
        if (!file_) file_ = Io::open(path_.c_str());
        if (!file_) fail("cannot open file");
        const std::uint32_t head[4]{0x52434e53U, rows, top_k, experts};
        const auto count = std::size_t{rows} * top_k;
        if (Io::write(head, sizeof(head[0]), 4U, file_) != 4U ||
            Io::write(weights, sizeof(float), count, file_) != count ||
            Io::write(ids, sizeof(std::uint32_t), count, file_) != count)
            fail("incomplete record write");
        if (Io::flush(file_) != 0) fail("record flush failed");
    }
private:
    [[noreturn]] void fail(const char* reason) {
        failed_ = true;
        throw std::runtime_error("route census '" + path_ + "': " + reason);
    }
    std::string path_;
    std::FILE* file_ = nullptr;
    bool failed_ = false;
    std::mutex mutex_;
};

}  // namespace strix::moe_core
