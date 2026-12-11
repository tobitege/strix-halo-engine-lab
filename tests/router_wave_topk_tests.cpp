#include "strix/wave_router_contract.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <vector>

namespace {
// Pre-descriptor staged router contract (fc3fa04233: literal 2560 / 512 / 20 gates), kept only as this fixture's
// oracle: the descriptor-driven contract must select the same forms with the same template parameters.
struct BeforeContract {
    static constexpr bool logits(std::uint64_t h, std::uint64_t e, std::uint32_t t, std::uintptr_t w) {
        return h == 2560 && e == 512 && t == 0 && w != 0 && w % 16U == 0;
    }
    static constexpr std::uint32_t lds(std::uint64_t, std::uint64_t) { return 30720U; }
    static constexpr bool one_row(std::uint64_t h, std::uint64_t e, std::uintptr_t a, std::uintptr_t w) {
        return h == 2560 && e != 0 && a != 0 && a % 16U == 0 && w != 0 && w % 16U == 0;
    }
    static constexpr std::uint32_t steps(std::uint64_t h, std::uint64_t e, std::uintptr_t a, std::uintptr_t w, bool s16) {
        if (one_row(h, e, a, w)) return static_cast<std::uint32_t>(h / 128U);
        if (s16 && h == 2048 && e != 0 && a != 0 && a % 16U == 0 && w != 0 && w % 16U == 0) return static_cast<std::uint32_t>(h / 128U);
        return 0U;
    }
    static constexpr std::uint32_t rows(std::uint64_t h) { return h == 20U * 128U ? 20U : 0U; }
};
struct AfterContract {
    static constexpr bool logits(std::uint64_t h, std::uint64_t e, std::uint32_t t, std::uintptr_t w) {
        return strix::staged_router_logits_eligible(h, e, t, w);
    }
    static constexpr std::uint32_t lds(std::uint64_t h, std::uint64_t e) { return strix::staged_router_logits_lds_bytes(h, e); }
    static constexpr bool one_row(std::uint64_t h, std::uint64_t e, std::uintptr_t a, std::uintptr_t w) {
        return strix::staged_router_one_row_eligible(h, e, a, w);
    }
    static constexpr std::uint32_t steps(std::uint64_t h, std::uint64_t e, std::uintptr_t a, std::uintptr_t w, bool s16) {
        return strix::staged_router_one_row_steps(h, e, a, w, s16);
    }
    static constexpr std::uint32_t rows(std::uint64_t h) { return strix::staged_router_rows_steps(h); }
};
// The contract under the staged router opt-in levers (StagedRouterOptIn: STRIX_ROUTER_STAGED_PAIR_OPTIN,
// STRIX_ROUTER_STAGED_ROWS_OPTIN), one template argument per lever.
template <bool Pair, bool Rows>
struct LeverContract : AfterContract {
    static constexpr bool logits(std::uint64_t h, std::uint64_t e, std::uint32_t t, std::uintptr_t w) {
        return strix::staged_router_logits_eligible(h, e, t, w, Pair);
    }
    static constexpr std::uint32_t lds(std::uint64_t h, std::uint64_t e) { return strix::staged_router_logits_lds_bytes(h, e, Pair); }
    static constexpr std::uint32_t rows(std::uint64_t h) { return strix::staged_router_rows_steps(h, Rows); }
};
// The launcher's selected forms and kernel template parameters (src/hip_moe_route_launcher.hip) for one shape, as
// words: pair-logits <Hidden, Experts> (items per thread, grid x, block, LDS); one-row <1, Steps, 8 loaders, 16 experts,
// StageAct, Chunk>; window rows R = 2/4/8 <R, Steps, loaders, experts, StageAct>; MTP one-row forms (+ chunk 256).
template <class C>
void plan_words(std::vector<std::uint64_t>& out, std::uint64_t h, std::uint64_t e, std::uint32_t t, std::uintptr_t a,
                std::uintptr_t w, bool s16) {
    const bool pair = C::logits(h, e, t, w);
    out.push_back(pair);
    out.push_back(C::lds(h, e));
    if (pair) out.insert(out.end(), {h, e, 2U * h / 4U / 256U, e / 2U, 256U});
    out.push_back(C::one_row(h, e, a, w));
    const std::uint64_t steps = C::steps(h, e, a, w, s16);
    out.push_back(steps);
    if (steps != 0U) out.insert(out.end(), {1U, steps, 8U, 16U, 1U, 128U});
    const std::uint64_t rows = C::rows(h);
    out.push_back(rows);
    if (rows != 0U) {
        for (const std::uint64_t r : {2U, 4U, 8U})
            out.insert(out.end(), {r, rows, 4U, 8U, r, rows, 8U, 16U, 1U, r, rows, 8U, 16U, 0U});
        out.insert(out.end(), {1U, rows, 16U, 16U, 1U, 1U, rows * 128U / 256U, 8U, 256U, 1U, rows, 8U, 1U, rows, 8U, 0U});
    }
}
// Identity strings of the staged variants (hip-gfx1151 moe route registration), part of the digest.
constexpr const char* kStagedIdentity[] = {"hip-gfx1151-moe-route-v7-staged-logits", "hip-gfx1151-moe-route-v6-wave-parallel"};
std::uint64_t fnv(const std::vector<std::uint64_t>& words) {
    std::uint64_t x = 0xcbf29ce484222325ULL;
    const auto byte = [&](unsigned char c) { x = (x ^ c) * 0x100000001b3ULL; };
    for (const auto v : words)
        for (unsigned i = 0; i < 8U; ++i) byte(static_cast<unsigned char>(v >> (8U * i)));
    for (const char* id : kStagedIdentity)
        for (const char* c = id; *c; ++c) byte(static_cast<unsigned char>(*c));
    return x;
}
// Plan words of one hidden width over the sweep of expert counts, weight formats, addresses and the opt-out flag.
template <class C> void width_words(std::vector<std::uint64_t>& words, std::uint64_t h) {
    for (const std::uint64_t e : {0U, 128U, 256U, 511U, 512U, 1024U})
        for (const std::uint32_t t : {0U, 1U, 8U, 30U})
            for (const std::uintptr_t addr : {std::uintptr_t{0}, std::uintptr_t{0x1000}, std::uintptr_t{0x1004}, std::uintptr_t{0x1008}})
                for (const bool s16 : {false, true}) {
                    plan_words<C>(words, h, e, t, 0x2000U, addr, s16);
                    plan_words<C>(words, h, e, t, addr, 0x1000U, s16);
                }
}
template <class C> std::uint64_t sweep_digest() {
    std::vector<std::uint64_t> words;
    for (const std::uint64_t h : {0U, 128U, 2048U, 2559U, 2560U, 2688U, 4096U}) width_words<C>(words, h);
    return fnv(words);
}
// Every width but `only` selects the same plan under contract C as under the default contract.
template <class C> bool same_plan_except(std::uint64_t only) {
    for (const std::uint64_t h : {0U, 128U, 1920U, 2047U, 2049U, 2176U, 2304U, 2559U, 2560U, 2688U, 4096U}) {
        if (h == only) continue;
        std::vector<std::uint64_t> a, b;
        width_words<AfterContract>(a, h);
        width_words<C>(b, h);
        if (a != b) return false;
    }
    return true;
}
template <class C> std::uint64_t geometry_digest(const strix::RouterGeometry& g) {
    std::vector<std::uint64_t> words{g.hidden, g.experts, g.top_k};
    for (const bool s16 : {false, true}) plan_words<C>(words, g.hidden, g.experts, 0U, 0x2000U, 0x1000U, s16);
    return fnv(words);
}
bool better(float a, std::uint32_t ai, float b, std::uint32_t bi) { return a > b || (a == b && ai < bi); }
struct Result { std::vector<std::uint32_t> indices; std::vector<float> values; };
void check_slots(const Result& r, const std::vector<float>& p) {
    const auto count = static_cast<std::uint32_t>(p.size());
    const auto valid = static_cast<std::size_t>(std::count_if(p.begin(), p.end(), [](float x) { return x == x; }));
    const auto occupied = std::min(valid, r.indices.size());
    std::set<std::uint32_t> seen;
    for (std::size_t s = 0; s < r.indices.size(); ++s) {
        const auto i = r.indices[s];
        if (s < occupied) {
            if (i >= count || p[i] != p[i] || !seen.insert(i).second)
                throw std::runtime_error("duplicate or hole in selected slots");
            if (std::bit_cast<std::uint32_t>(r.values[s]) != std::bit_cast<std::uint32_t>(p[i]))
                throw std::runtime_error("selected value bits changed");
        } else if (i != count || r.values[s] != -INFINITY) {
            throw std::runtime_error("missing sentinel after valid candidates");
        }
    }
}
Result insertion(const std::vector<float>& p, std::uint32_t k) {
    const auto count = static_cast<std::uint32_t>(p.size());
    Result r{std::vector<std::uint32_t>(k, count), std::vector<float>(k, -INFINITY)};
    for (std::uint32_t e = 0; e < count; ++e) for (std::uint32_t s = 0; s < k; ++s) {
        if (!better(p[e], e, r.values[s], r.indices[s])) continue;
        for (auto move = k - 1U; move > s; --move) { r.values[move] = r.values[move-1]; r.indices[move] = r.indices[move-1]; }
        r.values[s] = p[e]; r.indices[s] = e; break;
    }
    return r;
}
// Simulates synchronous XOR shuffles from snapshots, not in-place host updates.
Result wave(const std::vector<float>& p, std::uint32_t k) {
    const auto count = static_cast<std::uint32_t>(p.size());
    std::array<std::uint32_t,32> available{};
    for (std::uint32_t lane = 0; lane < 32; ++lane)
        for (std::uint32_t i = 0; i < 16; ++i) {
            const auto e = lane + 32U*i;
            if (e < count && p[e] == p[e]) available[lane] |= 1U<<i;
        }
    Result r;
    for (std::uint32_t s = 0; s < k; ++s) {
        std::array<bool,32> has{}; std::array<float,32> values{}; std::array<std::uint32_t,32> indices{};
        values.fill(-INFINITY); indices.fill(count);
        for (std::uint32_t lane = 0; lane < 32; ++lane)
            for (std::uint32_t i = 0; i < 16; ++i) if ((available[lane] & (1U<<i)) != 0) {
                const auto e = lane + 32U*i;
                if (!has[lane] || better(p[e],e,values[lane],indices[lane])) {
                    has[lane]=true; values[lane]=p[e]; indices[lane]=e;
                }
            }
        for (std::uint32_t mask = 16; mask > 0; mask >>= 1U) {
            const auto old_has=has; const auto old_values=values; const auto old_indices=indices;
            for (std::uint32_t lane = 0; lane < 32; ++lane) {
                const auto other=lane^mask;
                if (old_has[other] && (!old_has[lane] || better(old_values[other],old_indices[other],old_values[lane],old_indices[lane]))) {
                    has[lane]=true; values[lane]=old_values[other]; indices[lane]=old_indices[other];
                }
            }
        }
        for (std::uint32_t lane = 1; lane < 32; ++lane)
            if (has[lane]!=has[0] || indices[lane]!=indices[0] ||
                std::bit_cast<std::uint32_t>(values[lane])!=std::bit_cast<std::uint32_t>(values[0]))
                throw std::runtime_error("wave result not lane-uniform");
        r.indices.push_back(has[0]?indices[0]:count); r.values.push_back(has[0]?values[0]:-INFINITY);
        if (has[0]) available[indices[0]%32U] &= ~(1U<<(indices[0]/32U));
    }
    return r;
}
void epilogue(Result& r, bool normalize) {
    float sum=0.0F; for (float x:r.values) sum+=x;
    if (!normalize) sum=1.0F;
    for (float& x:r.values) x/=sum;
}
template<class F> void rejects(F f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid wave contract admitted");
}
}

int main() try {
    std::size_t cases=0; std::uint32_t state=0x1743a251U;
    for (const auto count:{1U,8U,31U,33U,64U,255U,257U,500U,511U,512U})
        for (unsigned pattern=0;pattern<13;++pattern) {
            std::vector<float> p(count);
            for (std::uint32_t e=0;e<count;++e) {
                state^=state<<13U;state^=state>>17U;state^=state<<5U;
                switch(pattern) {
                case 0:p[e]=0.25F;break;
                case 1:p[e]=e%2U?-0.0F:0.0F;break;
                case 2:p[e]=std::bit_cast<float>(0x7fc00001U+(e%127U));break;
                case 3:p[e]=e==0?1.0F:std::numeric_limits<float>::quiet_NaN();break;
                case 4:p[e]=e%3U==0?std::numeric_limits<float>::quiet_NaN():-INFINITY;break;
                case 5:p[e]=e%2U?INFINITY:-INFINITY;break;
                case 6:p[e]=static_cast<float>(e);break;
                case 7:p[e]=static_cast<float>(count-e);break;
                case 8:p[e]=std::bit_cast<float>((e%2U?0x80000000U:0U)|(e+1U));break;
                case 9:p[e]=e%32U==0?1.0F:0.0F;break;
                case 10:p[e]=e<64?1.0F:0.0F;break;
                case 11:p[e]=e<3?0.5F:0.0F;break;
                default:p[e]=static_cast<float>(static_cast<int>(state%13U)-6);break;
                }
            }
            for (std::uint32_t k=1;k<=std::min(count,32U);++k) for (bool normalize:{false,true}) {
                auto reference=insertion(p,k),candidate=wave(p,k);check_slots(candidate,p);
                if(reference.indices!=candidate.indices)throw std::runtime_error("wave index order differs");
                epilogue(reference,normalize);epilogue(candidate,normalize);
                for(std::uint32_t s=0;s<k;++s)
                    if(std::bit_cast<std::uint32_t>(reference.values[s])!=std::bit_cast<std::uint32_t>(candidate.values[s]))
                        throw std::runtime_error("wave weight bits differ including NaN payloads");
                ++cases;
            }
        }
    const std::vector<float> p{1.0F,0.5F,0.25F};
    auto duplicate=wave(p,3);duplicate.indices[1]=duplicate.indices[0];
    bool caught=false;try{check_slots(duplicate,p);}catch(const std::runtime_error&){caught=true;}
    if(!caught)throw std::runtime_error("duplicate mutant survived");
    auto hole=wave(p,3);hole.indices[0]=3;hole.values[0]=-INFINITY;
    caught=false;try{check_slots(hole,p);}catch(const std::runtime_error&){caught=true;}
    if(!caught)throw std::runtime_error("hole mutant survived");
    if (!strix::staged_router_logits_eligible(2560,512,0,0x1000U) ||
        strix::staged_router_logits_lds_bytes(2560,512) != 30720U)
        throw std::runtime_error("staged router canonical resource contract");
    for (const auto type : {1U,8U,30U})
        if (strix::staged_router_logits_eligible(2560,512,type,0x1000U))
            throw std::runtime_error("staged router accepted non-F32 weights");
    for (const auto address : {std::uintptr_t{0},std::uintptr_t{0x1004},std::uintptr_t{0x1008}})
        if (strix::staged_router_logits_eligible(2560,512,0,address))
            throw std::runtime_error("staged router accepted missing or misaligned weights");
    if (strix::staged_router_logits_eligible(2559,512,0,0x1000U) ||
        strix::staged_router_logits_eligible(2560,511,0,0x1000U))
        throw std::runtime_error("staged router accepted fallback geometry");
    // One-row staged rows form: 2560 features, any expert count, both addresses 16-byte aligned.
    for (const auto experts : {std::uint64_t{128},std::uint64_t{256},std::uint64_t{512}})
        if (!strix::staged_router_one_row_eligible(2560,experts,0x2000U,0x1000U))
            throw std::runtime_error("one-row staged router refused its canonical geometry");
    if (strix::staged_router_one_row_eligible(2560,0,0x2000U,0x1000U) ||
        strix::staged_router_one_row_eligible(2048,512,0x2000U,0x1000U) ||
        strix::staged_router_one_row_eligible(2688,512,0x2000U,0x1000U))
        throw std::runtime_error("one-row staged router accepted a foreign geometry");
    for (const auto address : {std::uintptr_t{0},std::uintptr_t{0x1004},std::uintptr_t{0x1008}})
        if (strix::staged_router_one_row_eligible(2560,512,address,0x1000U) ||
            strix::staged_router_one_row_eligible(2560,512,0x2000U,address))
            throw std::runtime_error("one-row staged router accepted a missing or misaligned address");
    // Steps trait = hidden / 128: 2560 -> 20 always; 2048 -> 16 by default (steps16 = true, the launcher default),
    // 0 when opted out (STRIX_ROUTER_STAGED_STEPS16=0); every other width or a bad address -> 0.
    for (const auto hidden : {std::uint64_t{2048},std::uint64_t{2560}})
        if (strix::staged_router_one_row_steps(hidden,512,0x2000U,0x1000U,true) != hidden / 128U)
            throw std::runtime_error("one-row staged router Steps is not hidden / 128");
    if (strix::staged_router_one_row_steps(2048,512,0x2000U,0x1008U,true) != 0U ||
        strix::staged_router_one_row_steps(2048,512,0U,0x1000U,true) != 0U ||
        strix::staged_router_one_row_steps(2048,512,0x2000U,0x1000U,false) != 0U)
        throw std::runtime_error("one-row staged router 2048 default/opt-out mismatch");
    if (strix::staged_router_one_row_steps(2560,512,0x2000U,0x1000U,false) != 20U ||
        strix::staged_router_one_row_steps(2560,512,0x2000U,0x1000U,true) != 20U ||
        strix::staged_router_one_row_steps(2048,256,0x2000U,0x1000U,true) != 16U ||
        strix::staged_router_one_row_steps(2048,256,0x2000U,0x1000U,false) != 0U ||
        strix::staged_router_one_row_steps(2048,0,0x2000U,0x1000U,true) != 0U ||
        strix::staged_router_one_row_steps(2048,256,0x2004U,0x1000U,true) != 0U ||
        strix::staged_router_one_row_steps(2688,256,0x2000U,0x1000U,true) != 0U)
        throw std::runtime_error("one-row staged router Steps trait mismatch");
    // staged_router_flash_next_fixture: the descriptor-driven contract selects, over a sweep of widths, expert counts,
    // weight formats, addresses and the opt-out flag, the same forms, template parameters and identity strings as the
    // pre-descriptor contract (digest before == after == pinned).
    constexpr std::uint64_t kSweepDigest = 0x16f8c669d6e3c894ULL;
    const auto before = sweep_digest<BeforeContract>(), after = sweep_digest<AfterContract>();
    if (before != after || after != kSweepDigest) {
        std::cerr << std::hex << "staged router sweep digest before 0x" << before << " after 0x" << after << std::dec << '\n';
        throw std::runtime_error("staged router descriptor contract changed a selected form");
    }
    namespace fn = strix::model_data::qwen3_8_flash_next;
    namespace q4 = strix::model_data::qwen4_35b_a3b;
    constexpr auto flash = strix::router_geometry::qwen3_8_flash_next;
    static_assert(flash.hidden == fn::dims::hidden && flash.experts == fn::moe::experts && flash.top_k == fn::moe::top_k);
    constexpr std::uint64_t kFlashDigest = 0xab6bb47b17ecc082ULL;
    if (geometry_digest<BeforeContract>(flash) != geometry_digest<AfterContract>(flash) ||
        geometry_digest<AfterContract>(flash) != kFlashDigest) {
        std::cerr << std::hex << "flash next digest 0x" << geometry_digest<AfterContract>(flash) << std::dec << '\n';
        throw std::runtime_error("Qwen3.8 Flash Next staged router plan changed");
    }
    if (!strix::staged_router_logits_eligible(flash.hidden, flash.experts, strix::staged_router_f32_ggml_type, 0x1000U) ||
        strix::staged_router_logits_lds_bytes(flash.hidden, flash.experts) != 3U * flash.hidden * 4U ||
        strix::staged_router_one_row_steps(flash.hidden, flash.experts, 0x2000U, 0x1000U, false) != flash.hidden / 128U ||
        strix::staged_router_rows_steps(flash.hidden) != flash.hidden / 128U)
        throw std::runtime_error("Qwen3.8 Flash Next staged router forms");
    // staged_router_qwen4_35b_a3b_fixture: the newly described geometry (H2048 E256 K8) takes the one-row staged form
    // (Steps 16, withdrawn by STRIX_ROUTER_STAGED_STEPS16=0) and, without the opt-in levers (the default), declines the
    // pair-logits and window-rows forms (the caller keeps the parallel / lanes forms); its declared LDS stays the
    // admitted one.
    constexpr auto qwen4 = strix::router_geometry::qwen4_35b_a3b;
    static_assert(qwen4.hidden == q4::dims::hidden && qwen4.experts == q4::moe::experts && qwen4.top_k == q4::moe::top_k);
    if (strix::staged_router_one_row_steps(qwen4.hidden, qwen4.experts, 0x2000U, 0x1000U, true) != qwen4.hidden / 128U ||
        strix::staged_router_one_row_steps(qwen4.hidden, qwen4.experts, 0x2000U, 0x1000U, false) != 0U ||
        strix::staged_router_one_row_eligible(qwen4.hidden, qwen4.experts, 0x2000U, 0x1000U) ||
        strix::staged_router_logits_eligible(qwen4.hidden, qwen4.experts, strix::staged_router_f32_ggml_type, 0x1000U) ||
        strix::staged_router_rows_steps(qwen4.hidden) != 0U ||
        strix::staged_router_logits_lds_bytes(qwen4.hidden, qwen4.experts) !=
            strix::staged_router_logits_lds_bytes(flash.hidden, flash.experts))
        throw std::runtime_error("Qwen4-35B-A3B staged router forms");
    constexpr std::uint64_t kQwen4Digest = 0xd1b68b0526e93bbfULL;
    if (geometry_digest<BeforeContract>(qwen4) != geometry_digest<AfterContract>(qwen4) ||
        geometry_digest<AfterContract>(qwen4) != kQwen4Digest) {
        std::cerr << std::hex << "qwen4 digest 0x" << geometry_digest<AfterContract>(qwen4) << std::dec << '\n';
        throw std::runtime_error("Qwen4-35B-A3B staged router plan changed");
    }
    // staged_router_qwen4_opt_in_fixture: the pair-logits and window-rows forms of the Qwen4-35B-A3B geometry are admitted
    // only by their own lever (pair <2048, 256>: items 4, grid x 128, LDS 3 x 2048 x 4; rows: Steps 16, chunk-256 Steps 8).
    // Default levers keep the incumbent plan of every width; a lever changes the plan of width 2048 only, and only its form.
    if (sweep_digest<LeverContract<false, false>>() != kSweepDigest ||
        geometry_digest<LeverContract<false, false>>(qwen4) != kQwen4Digest)
        throw std::runtime_error("staged router opt-in levers off changed the incumbent plan");
    if (!same_plan_except<LeverContract<true, false>>(qwen4.hidden) ||
        !same_plan_except<LeverContract<false, true>>(qwen4.hidden) ||
        !same_plan_except<LeverContract<true, true>>(qwen4.hidden) ||
        geometry_digest<LeverContract<true, true>>(flash) != kFlashDigest)
        throw std::runtime_error("staged router opt-in changed the plan of another width");
    constexpr std::uint32_t qwen4_pair_lds = 3U * qwen4.hidden * 4U, flash_pair_lds = 3U * flash.hidden * 4U;
    // Pair lever alone: pair-logits admitted (F32, 16-byte aligned, exactly E256), window rows still declined.
    if (!strix::staged_router_logits_eligible(qwen4.hidden, qwen4.experts, strix::staged_router_f32_ggml_type, 0x1000U, true) ||
        strix::staged_router_logits_lds_bytes(qwen4.hidden, qwen4.experts, true) != qwen4_pair_lds ||
        strix::staged_router_rows_steps(qwen4.hidden, false) != 0U ||
        strix::staged_router_logits_eligible(qwen4.hidden, qwen4.experts, 1U, 0x1000U, true) ||
        strix::staged_router_logits_eligible(qwen4.hidden, qwen4.experts, strix::staged_router_f32_ggml_type, 0x1008U, true) ||
        strix::staged_router_logits_eligible(qwen4.hidden, qwen4.experts, strix::staged_router_f32_ggml_type, 0U, true) ||
        strix::staged_router_logits_eligible(qwen4.hidden, 512U, strix::staged_router_f32_ggml_type, 0x1000U, true) ||
        strix::staged_router_logits_eligible(qwen4.hidden, 255U, strix::staged_router_f32_ggml_type, 0x1000U, true) ||
        strix::staged_router_logits_lds_bytes(flash.hidden, flash.experts, true) != flash_pair_lds ||
        strix::staged_router_logits_lds_bytes(qwen4.hidden, 512U, true) != flash_pair_lds)
        throw std::runtime_error("Qwen4-35B-A3B pair-logits opt-in");
    // Rows lever alone: window / MTP rows on Steps 16, pair-logits still declined.
    if (strix::staged_router_rows_steps(qwen4.hidden, true) != qwen4.hidden / 128U ||
        strix::staged_router_logits_eligible(qwen4.hidden, qwen4.experts, strix::staged_router_f32_ggml_type, 0x1000U, false) ||
        strix::staged_router_logits_lds_bytes(qwen4.hidden, qwen4.experts, false) != flash_pair_lds ||
        strix::staged_router_rows_steps(flash.hidden, true) != flash.hidden / 128U)
        throw std::runtime_error("Qwen4-35B-A3B window rows opt-in");
    // Unsupported widths stay declined under both levers.
    for (const std::uint64_t h : {std::uint64_t{1920}, std::uint64_t{2047}, std::uint64_t{2049}, std::uint64_t{2176}, std::uint64_t{4096}})
        for (const std::uint64_t e : {std::uint64_t{256}, std::uint64_t{512}})
            if (strix::staged_router_logits_eligible(h, e, strix::staged_router_f32_ggml_type, 0x1000U, true) ||
                strix::staged_router_rows_steps(h, true) != 0U)
                throw std::runtime_error("staged router opt-in admitted an unsupported width");
    constexpr std::uint64_t kQwen4PairDigest = 0xd927cc323b78e1c7ULL, kQwen4RowsDigest = 0x4222fc2084ee05d3ULL,
                            kQwen4BothDigest = 0x7880d737472fd70fULL;
    const auto pair_digest = geometry_digest<LeverContract<true, false>>(qwen4);
    const auto rows_digest = geometry_digest<LeverContract<false, true>>(qwen4);
    const auto both_digest = geometry_digest<LeverContract<true, true>>(qwen4);
    if (pair_digest != kQwen4PairDigest || rows_digest != kQwen4RowsDigest || both_digest != kQwen4BothDigest) {
        std::cerr << std::hex << "qwen4 opt-in digests pair 0x" << pair_digest << " rows 0x" << rows_digest << " both 0x"
                  << both_digest << std::dec << '\n';
        throw std::runtime_error("Qwen4-35B-A3B opt-in staged router plan changed");
    }
    // Decode receipt of the pair-logits admission: the incumbent string without the lever, the admitted geometries with it.
    if (strix::staged_router_logits_admission(false) != "runtime-F32-H2560-E512-weight16B-otherwise-original-logits" ||
        strix::staged_router_logits_admission(true) !=
            "runtime-F32-H2560-E512+H2048-E256-weight16B-otherwise-original-logits")
        throw std::runtime_error("staged router admission receipt");
    strix::validate_wave_router_selection_contract(512,32,true,false);
    rejects([]{strix::validate_wave_router_selection_contract(512,33,true,false);});
    rejects([]{strix::validate_wave_router_selection_contract(512,10,false,false);});
    rejects([]{strix::validate_wave_router_selection_contract(512,10,true,true);});
    rejects([]{strix::validate_wave_router_selection_contract(513,10,true,false);});
    rejects([]{strix::validate_wave_router_selection_contract(8,10,true,false);});
    strix::gguf::FileInfo info;strix::validate_wave_router_model_inputs(info);
    strix::gguf::MetadataEntry group;group.key="qwen.expert_group_count";info.metadata.push_back(group);
    rejects([&]{strix::validate_wave_router_model_inputs(info);});
    info.metadata.front().key="qwen.expert_group_used_count";
    rejects([&]{strix::validate_wave_router_model_inputs(info);});
    info.metadata.clear();strix::gguf::TensorInfo tensor;tensor.name="blk.0.exp_probs_b.bias";info.tensors.push_back(tensor);
    rejects([&]{strix::validate_wave_router_model_inputs(info);});
    strix::ModelManifest manifest;strix::ManifestTensor bias;bias.name=tensor.name;manifest.tensors.push_back(bias);
    rejects([&]{strix::validate_wave_router_manifest(manifest);});
    rejects([&]{(void)strix::WaveRouterManifestAdmission::create(manifest);});
    manifest.tensors.clear();manifest.layout_identity=strix::model_manifest_layout_identity(manifest);
    const auto admission=strix::WaveRouterManifestAdmission::create(manifest);
    if(admission->manifest().layout_identity!=manifest.layout_identity)throw std::runtime_error("admitted manifest changed");
    manifest.tensors.push_back(bias); // Mutate caller's names while retaining its declared identity.
    if(!admission->manifest().tensors.empty())throw std::runtime_error("admission aliases mutable caller state");
    rejects([&]{(void)strix::WaveRouterManifestAdmission::create(manifest);});
    manifest.tensors.front().name="blk.0.other.weight";
    rejects([&]{(void)strix::WaveRouterManifestAdmission::create(manifest);});
    std::cout<<cases<<" wave/insertion bit-exact cases, slot mutants and admission negatives passed\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
