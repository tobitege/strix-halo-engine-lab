// Device fixture of the small-M grouped MXFP8 expert tile (moeport phase 2 part F, wave4/merge/moeport-SPEC.md; sm_120a only).
// Rows 1, 2, 3, 8, 16, 17, 64, 65, 512 tokens x TopK 8 over 16 experts, K 1152 and 2304, 256 outputs, E4M3 weights with UE8M0
// scales per 32 inputs. Per row count: the expert-sorted plan (moe_core::expert_tile_plan::build_host), the token image
// quantised once on the device, launch_small_m with the policy select_small_m_tile picks. Checks:
// 0. the device activation quantiser bitwise the host rule (act_block_exponent / act_block_inverse, E4M3 RN satfinite);
// 1. against the exact MXFP8 product sum (each 32-input block's exact E4M3 product sum x 2^(sw + sx - 254), summed in
//    double, then * fl(expert scale * row scale)): every output within 2^-14 of its absolute product sum. Bitwise against
//    a host FP32 chain is not the contract: PTX defines mma.sync ... kind::mxf8f6f4.block_scale as D = (A x scale_A) *
//    (B x scale_B) + C with FP32 C/D but leaves the internal accumulation precision and the order in which products, block
//    scales and C are combined unspecified, and the RTX PRO (12-05 10:10) differs from a per-block FP32 chain even where
//    every block sum is exact in FP32. The bound is far below any operand, scale or fragment layout error (those give
//    errors of the order of the result; measured worst err/bound 0.0645). Bitwise stays the contract of checks 0, 2, 3.
//    Even experts hold E4M3 codes of FP4 values, odd experts random non-NaN bytes (wide block sums);
// 2. row-r invariance across M: every (token r, slot k) output bitwise equal to the 512-row run;
// 3. every policy (16x32, 16x64, 64x64, 128x64) bitwise the selected one; BF16 store = RNE of FP32 store; padding rows never
//    stored.
#include "cuda/core/arch/sm120/grouped_mxfp8.cuh"
#include "moe_core/expert_tile_plan.hpp"
#include "strix/weight/formats/scalar_float.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <vector>

namespace {

namespace sm = strix::cuda::core::grouped_mxfp8::sm120;
namespace sf = strix::weight::scalar_float;

#define CK(x)                                                                                    \
    do {                                                                                         \
        const cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) {                                                                 \
            std::printf("CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);     \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

int failures = 0;
void check(bool ok, const char* what, unsigned rows, unsigned k) {
    if (!ok) {
        ++failures;
        std::printf("FAIL rows %u K %u: %s\n", rows, k, what);
    }
}

constexpr unsigned kExperts = 16U, kTopK = 8U, kOut = 256U, kMaxTokens = 512U;

double e4m3_value(unsigned c) {
    const unsigned e = (c >> 3U) & 15U, m = c & 7U;
    const double v = e == 0U ? std::ldexp(static_cast<double>(m), -9) : std::ldexp(1.0 + m / 8.0, static_cast<int>(e) - 7);
    return (c & 0x80U) ? -v : v;
}
std::uint16_t bf16_rne(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7fffffffU) > 0x7f800000U) return static_cast<std::uint16_t>((u >> 16U) | 0x40U);
    u += 0x7fffU + ((u >> 16U) & 1U);
    return static_cast<std::uint16_t>(u >> 16U);
}
template <class T>
T* upload(const std::vector<T>& h) {
    T* d = nullptr;
    CK(cudaMalloc(&d, h.size() * sizeof(T) + 256));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

std::vector<unsigned> route(unsigned token) {
    std::vector<unsigned> ids;
    std::uint32_t h = 2166136261U ^ (token * 16777619U);
    while (ids.size() < kTopK) {
        h = h * 1664525U + 1013904223U;
        const unsigned e = (h >> 11U) % kExperts;
        if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e);
    }
    return ids;
}

struct Plan {
    unsigned tile_rows{}, max_ctas{}, live{}, padded{};
    std::vector<std::uint32_t> words, sorted;
    std::vector<unsigned> expert_of_row;
};
Plan build_plan(unsigned tokens) {
    namespace etp = strix::moe_core::expert_tile_plan;
    std::vector<int> ids(std::size_t{tokens} * kTopK);
    std::vector<unsigned> per_expert(kExperts, 0U);
    for (unsigned t = 0; t < tokens; ++t) {
        const auto r = route(t);
        for (unsigned k = 0; k < kTopK; ++k) {
            ids[std::size_t{t} * kTopK + k] = static_cast<int>(r[k]);
            ++per_expert[r[k]];
        }
    }
    const unsigned max_rows = *std::max_element(per_expert.begin(), per_expert.end());
    const etp::Plan shape = etp::plan_for(tokens, kTopK, kExperts, etp::tile_rows(max_rows));
    Plan p;
    p.tile_rows = shape.tile;
    p.max_ctas = shape.max_ctas;
    p.words.assign(etp::tiles_len(shape), 0U);
    std::vector<unsigned> sorted(shape.rows);
    etp::build_host(ids.data(), tokens, kTopK, kExperts, shape, p.words.data(), sorted.data());
    p.live = p.words[sm::plan_live_word(p.max_ctas)];
    p.padded = p.live * p.tile_rows;
    p.sorted.assign(sorted.begin(), sorted.begin() + p.padded);
    for (unsigned t = 0; t < p.live; ++t) p.expert_of_row.insert(p.expert_of_row.end(), p.tile_rows, p.words[sm::plan_expert_word(t)]);
    return p;
}

template <class P, bool Bf16>
void run_policy(const sm::Args& args, const Plan& p) {
    CK((sm::launch_small_m<P, Bf16>(args, p.max_ctas, p.tile_rows, nullptr)));
}
template <bool Bf16>
void run_tile(sm::SmallMTile tile, const sm::Args& args, const Plan& p) {
    namespace w4 = strix::cuda::core::grouped_w4a4::sm120;
    if (tile == w4::small_m_tile_of<sm::SmallM16N32>()) run_policy<sm::SmallM16N32, Bf16>(args, p);
    else if (tile == w4::small_m_tile_of<sm::SmallM16N64>()) run_policy<sm::SmallM16N64, Bf16>(args, p);
    else if (tile == w4::small_m_tile_of<sm::SmallM64N64>()) run_policy<sm::SmallM64N64, Bf16>(args, p);
    else run_policy<sm::SmallM128N64, Bf16>(args, p);
}

struct Bank {
    std::vector<std::vector<std::uint8_t>> codes, scales;
    std::vector<float> scale;
};

// Host quantiser (the rule of grouped_mxfp8_layout.hpp).
void host_quantize(const float* x, unsigned width, std::uint8_t* codes, std::uint8_t* scales) {
    for (unsigned b = 0; b < width / sm::kBlock; ++b) {
        float amax = 0.F;
        for (unsigned i = 0; i < sm::kBlock; ++i) amax = std::max(amax, std::fabs(x[b * sm::kBlock + i]));
        const std::uint8_t e = sm::act_block_exponent(amax);
        scales[b] = e;
        for (unsigned i = 0; i < sm::kBlock; ++i)
            codes[b * sm::kBlock + i] = sf::e4m3_encode(x[b * sm::kBlock + i] * sm::act_block_inverse(e));
    }
}

std::map<std::uint32_t, std::vector<float>> run(unsigned tokens, unsigned K, const Bank& bank, const sm::Expert* dexperts,
                                                const std::vector<float>& master, const std::vector<float>& row_scale) {
    const Plan p = build_plan(tokens);
    float* dtokens = upload(std::vector<float>(master.begin(), master.begin() + std::ptrdiff_t(std::size_t{tokens} * K)));
    float* drs = upload(std::vector<float>(row_scale.begin(), row_scale.begin() + tokens));
    std::uint8_t *dcodes = nullptr, *dscales = nullptr;
    CK(cudaMalloc(&dcodes, std::size_t{tokens} * K));
    CK(cudaMalloc(&dscales, std::size_t{tokens} * K / sm::kBlock));
    CK(sm::quantize(sm::QuantizeArgs<float>{dtokens, K, nullptr, tokens, K, dcodes, dscales}, nullptr));
    std::vector<std::uint8_t> qc(std::size_t{tokens} * K), qs(std::size_t{tokens} * K / sm::kBlock);
    CK(cudaMemcpy(qc.data(), dcodes, qc.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(qs.data(), dscales, qs.size(), cudaMemcpyDeviceToHost));
    {
        std::vector<std::uint8_t> hc(qc.size()), hs(qs.size());
        for (unsigned t = 0; t < tokens; ++t)
            host_quantize(master.data() + std::size_t{t} * K, K, hc.data() + std::size_t{t} * K,
                          hs.data() + std::size_t{t} * K / sm::kBlock);
        check(hc == qc && hs == qs, "activation quantiser bitwise the host rule", tokens, K);
    }

    std::vector<std::uint32_t> row_index(p.padded);
    for (unsigned s = 0; s < p.padded; ++s) row_index[s] = p.sorted[s] == sm::kPlanPadding ? sm::kPlanPadding : p.sorted[s] / kTopK;
    std::uint32_t* dindex = upload(row_index);
    std::uint32_t* dplan = upload(p.words);
    const std::size_t out_elems = std::size_t{p.padded} * kOut;
    float* dout = nullptr;
    CK(cudaMalloc(&dout, out_elems * 4U));
    sm::Args args{};
    args.plan = dplan;
    args.experts = dexperts;
    args.act_codes = dcodes;
    args.act_scales = dscales;
    args.row_index = dindex;
    args.row_scale = drs;
    args.output = dout;
    args.output_row = kOut;
    args.inputs = K;
    args.outputs = kOut;

    const auto selected = sm::select_small_m_tile(p.tile_rows, K);
    std::vector<float> got(out_elems), other(out_elems);
    CK(cudaMemset(dout, 0xff, out_elems * 4U));
    run_tile<false>(selected, args, p);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(got.data(), dout, out_elems * 4U, cudaMemcpyDeviceToHost));

    namespace w4 = strix::cuda::core::grouped_w4a4::sm120;
    const sm::SmallMTile all[] = {w4::small_m_tile_of<sm::SmallM16N32>(), w4::small_m_tile_of<sm::SmallM16N64>(),
                                  w4::small_m_tile_of<sm::SmallM64N64>(), w4::small_m_tile_of<sm::SmallM128N64>()};
    for (const auto tile : all) {
        CK(cudaMemset(dout, 0xff, out_elems * 4U));
        run_tile<false>(tile, args, p);
        CK(cudaMemcpy(other.data(), dout, out_elems * 4U, cudaMemcpyDeviceToHost));
        check(std::memcmp(got.data(), other.data(), out_elems * 4U) == 0, "every small-M policy bitwise the selected one", tokens, K);
    }
    bool pad_ok = true;
    for (unsigned s = 0; s < p.padded; ++s) {
        if (p.sorted[s] != sm::kPlanPadding) continue;
        for (unsigned o = 0; o < kOut; ++o) {
            std::uint32_t bits;
            std::memcpy(&bits, &got[std::size_t{s} * kOut + o], 4U);
            pad_ok = pad_ok && bits == 0xffffffffU;
        }
    }
    check(pad_ok, "padding rows never stored", tokens, K);

    CK(cudaMemset(dout, 0xff, out_elems * 4U));
    run_tile<true>(selected, args, p);
    std::vector<std::uint16_t> bf(out_elems);
    CK(cudaMemcpy(bf.data(), dout, out_elems * 2U, cudaMemcpyDeviceToHost));
    bool bf_ok = true;
    for (unsigned s = 0; s < p.padded; ++s) {
        if (p.sorted[s] == sm::kPlanPadding) continue;
        for (unsigned o = 0; o < kOut; ++o) bf_ok = bf_ok && bf[std::size_t{s} * kOut + o] == bf16_rne(got[std::size_t{s} * kOut + o]);
    }
    check(bf_ok, "BF16 store bitwise RNE of the FP32 store", tokens, K);

    unsigned checked = 0, out_of_bound = 0;
    double worst = 0.0;
    std::map<std::uint32_t, std::vector<float>> result;
    const unsigned G = K / sm::kBlock;
    for (unsigned s = 0; s < p.padded; ++s) {
        const auto a = p.sorted[s];
        if (a == sm::kPlanPadding) continue;
        const unsigned t = a / kTopK, e = p.expert_of_row[s];
        const auto& wc = bank.codes[e];
        const auto& ws = bank.scales[e];
        auto& row = result[a];
        row.assign(got.begin() + std::ptrdiff_t(std::size_t{s} * kOut), got.begin() + std::ptrdiff_t((std::size_t{s} + 1U) * kOut));
        const double md = static_cast<double>(bank.scale[e] * row_scale[t]);
        for (unsigned o = 0; o < kOut; ++o) {
            double sum = 0.0, magnitude = 0.0;
            for (unsigned b = 0; b < G; ++b) {
                double block = 0.0, abs_block = 0.0;  // 32 products of E4M3 pairs: exact in double
                for (unsigned k = 32U * b; k < 32U * (b + 1U); ++k) {
                    const double product = e4m3_value(wc[std::size_t{o} * K + k]) * e4m3_value(qc[std::size_t{t} * K + k]);
                    block += product;
                    abs_block += std::fabs(product);
                }
                const int shift = static_cast<int>(ws[std::size_t{o} * G + b]) + static_cast<int>(qs[std::size_t{t} * G + b]) - 254;
                sum += std::ldexp(block, shift);
                magnitude += std::ldexp(abs_block, shift);
            }
            ++checked;
            const double err = std::fabs(static_cast<double>(row[o]) - sum * md);
            const double bound = std::ldexp(magnitude * md, -14);
            if (!(err <= bound)) ++out_of_bound;
            if (bound > 0.0) worst = std::max(worst, err / bound);
        }
    }
    std::printf("rows %u K %u tile_rows %u policy BM %u BN %u: out of bound %u of %u outputs (worst err/bound %.3g)\n", tokens,
                K, p.tile_rows, selected.rows, selected.outputs, out_of_bound, checked, worst);
    check(out_of_bound == 0U, "every output within 2^-14 of the absolute product sum (block-scaled MMA contract)", tokens, K);

    CK(cudaFree(dtokens)); CK(cudaFree(drs)); CK(cudaFree(dcodes)); CK(cudaFree(dscales)); CK(cudaFree(dindex));
    CK(cudaFree(dplan)); CK(cudaFree(dout));
    return result;
}

}  // namespace

int main() {
    int device = 0;
    cudaDeviceProp prop{};
    CK(cudaGetDevice(&device));
    CK(cudaGetDeviceProperties(&prop, device));
    if (prop.major != 12) {
        std::printf("SKIP: grouped MXFP8 needs sm_120 (found sm_%d%d)\n", prop.major, prop.minor);
        return 0;
    }
    std::mt19937 rng(20261204U);
    std::uniform_int_distribution<int> byte(0, 255), sc(118, 134);
    std::normal_distribution<float> normal(0.F, 1.F);
    for (const unsigned K : {1152U, 2304U}) {
        Bank bank;
        std::vector<sm::Expert> host_experts;
        std::vector<std::uint8_t*> device_buffers;
        for (unsigned e = 0; e < kExperts; ++e) {
            bank.codes.emplace_back(std::size_t{kOut} * K);
            bank.scales.emplace_back(std::size_t{kOut} * K / sm::kBlock);
            static constexpr std::uint8_t kFp4Codes[8] = {0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C};  // E4M3 of 0 .. 6
            for (auto& b : bank.codes.back()) {
                b = static_cast<std::uint8_t>(byte(rng));
                if (e % 2U == 0U) b = static_cast<std::uint8_t>(kFp4Codes[b & 7U] | (b & 0x80U));  // exact block sums
                else if ((b & 0x7FU) == 0x7FU) b = static_cast<std::uint8_t>(b ^ 1U);              // no NaN codes
            }
            for (auto& b : bank.scales.back()) b = static_cast<std::uint8_t>(sc(rng));
            bank.scale.push_back(0.0123F * static_cast<float>(1U + e % 3U));
            auto* c = upload(bank.codes.back());
            auto* s = upload(bank.scales.back());
            device_buffers.push_back(c);
            device_buffers.push_back(s);
            host_experts.push_back({c, s, bank.scale.back()});
        }
        sm::Expert* dexperts = upload(host_experts);
        std::vector<float> master(std::size_t{kMaxTokens} * K), row_scale(kMaxTokens);
        for (auto& v : master) v = normal(rng) * (1.F + static_cast<float>(byte(rng) % 7));
        for (std::size_t i = 0; i < master.size(); i += 997U) master[i] = 0.F;                 // zeros inside blocks
        for (std::size_t i = 0; i < 64U; ++i) master[std::size_t{3U} * K + i] = 0.F;           // two all-zero blocks
        for (std::size_t i = 0; i < master.size(); i += 4099U) master[i] *= 1.0e4F;           // wide-range blocks
        for (auto& r : row_scale) r = 0.5F + static_cast<float>(byte(rng)) / 256.F;
        const auto full = run(kMaxTokens, K, bank, dexperts, master, row_scale);
        for (const unsigned rows : {1U, 2U, 3U, 8U, 16U, 17U, 64U, 65U}) {
            const auto part = run(rows, K, bank, dexperts, master, row_scale);
            bool same = part.size() == std::size_t{rows} * kTopK;
            for (const auto& [a, row] : part) same = same && std::memcmp(row.data(), full.at(a).data(), kOut * 4U) == 0;
            check(same, "row-r invariance across M (bitwise the 512-row run)", rows, K);
        }
        CK(cudaFree(dexperts));
        for (auto* b : device_buffers) CK(cudaFree(b));
    }
    std::printf("%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
