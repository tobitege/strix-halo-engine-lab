// Device fixture of the small-M grouped W4A4 expert tile (moeport B, wave4/merge/moeport-SPEC.md; sm_120a only).
// Rows 1, 2, 4, 8, 16, 64, 512 tokens x TopK 8 over 16 experts, K 1152 and 2304, 256 outputs. Per row count: an expert-sorted
// plan in the expert_tile_assignment form (moe_core::expert_tile_plan::build_host, the shared host plan), the
// token image quantised once, plan_descriptor + launch_small_m with the policy select_small_m_tile picks, FP32 and BF16
// stores. Checks:
// 1. bitwise against a host W4A4 reference with FP32 accumulation in m16n8k64 k order (each 64-input block's exact product
//    sum rounded to FP32, blocks added in ascending order, then * (expert global scale * row scale));
// 2. within 1e-4 of the absolute product sum (diagnostic bound, as tests/moe_core/grouped_w4a4_cuda.cu);
// 3. row-r invariance across M: every (token r, slot k) output bitwise equal to the 512-row run;
// 4. every policy (16x32, 16x64, 64x64, 128x64) bitwise the selected one on the same plan; BF16 store = RNE of FP32 store;
//    padding rows never stored.
#include "cuda/core/grouped_w4a4.hpp"
#include "cuda/core/arch/sm120/grouped_w4a4.cuh"
#include "moe_core/expert_tile_plan.hpp"
#include "strix/env_flags.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <vector>

namespace {

namespace gw = strix::moe_core::grouped_w4a4;
namespace packed = strix::weight::microscaled;
namespace sm = strix::cuda::core::grouped_w4a4::sm120;

// The descriptor body of the production small-M prologue (one thread per plan tile).
__global__ void plan_descriptors(const sm::PlanDescriptorArgs a, bool overlap) {
    strix::cuda_core::resident_tail::enter_if(overlap);
    sm::plan_descriptor(a, blockIdx.x * blockDim.x + threadIdx.x);
}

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
    return e == 0U ? std::ldexp(static_cast<double>(m), -9) : std::ldexp(1.0 + m / 8.0, static_cast<int>(e) - 7);
}
double e2m1_value(unsigned n) {
    static constexpr double mag[8] = {0., .5, 1., 1.5, 2., 3., 4., 6.};
    return (n & 8U) ? -mag[n & 7U] : mag[n & 7U];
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

// Routing of token t: TopK distinct experts, a function of t only (so token r routes alike at every M).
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
    std::vector<std::uint32_t> words, sorted;  // sorted: assignment id (token * TopK + k) or kPlanPadding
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

template <class Policy, bool Bf16>
void run_policy(const gw::Args& args, const Plan& p, cudaStream_t s) {
    CK((sm::launch_small_m<Policy, Bf16>(args, p.max_ctas, p.tile_rows, s)));
}
template <bool Bf16>
void run_tile(sm::SmallMTile tile, const gw::Args& args, const Plan& p) {
    if (tile == sm::small_m_tile_of<sm::SmallM16N32>()) run_policy<sm::SmallM16N32, Bf16>(args, p, nullptr);
    else if (tile == sm::small_m_tile_of<sm::SmallM16N64>()) run_policy<sm::SmallM16N64, Bf16>(args, p, nullptr);
    else if (tile == sm::small_m_tile_of<sm::SmallM64N64>()) run_policy<sm::SmallM64N64, Bf16>(args, p, nullptr);
    else run_policy<sm::SmallM128N64, Bf16>(args, p, nullptr);
}

struct Bank {
    std::vector<std::vector<std::uint8_t>> codes, scales;
    std::vector<packed::PackedMatrix> matrices;
    std::vector<float> outer;
};

// Returns output[assignment][o] (FP32) of the run with `tokens` rows.
std::map<std::uint32_t, std::vector<float>> run(unsigned tokens, unsigned K, const Bank& bank, packed::PackedMatrix* dexperts,
                                                const std::vector<float>& master) {
    const Plan p = build_plan(tokens);
    float* dtokens = upload(std::vector<float>(master.begin(), master.begin() + std::size_t{tokens} * K));
    std::uint8_t* dimg = nullptr;
    CK(cudaMalloc(&dimg, gw::image_layout(tokens, K).bytes));
    const auto image = gw::make_image(dimg, tokens, K);
    CK(strix::cuda::core::grouped_w4a4::quantize(gw::QuantizeArgs<float>{dtokens, K, nullptr, tokens, K, image, nullptr}, nullptr));
    std::vector<std::uint8_t> qc(std::size_t{tokens} * K / 2U), qs(std::size_t{tokens} * K / 16U);
    std::vector<float> qr(tokens);
    CK(cudaMemcpy(qc.data(), image.codes, qc.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(qs.data(), image.scales, qs.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(qr.data(), image.row_scale, qr.size() * 4U, cudaMemcpyDeviceToHost));

    std::vector<std::uint32_t> row_index(p.padded);
    for (unsigned s = 0; s < p.padded; ++s) row_index[s] = p.sorted[s] == sm::kPlanPadding ? sm::kPlanPadding : p.sorted[s] / kTopK;
    std::uint32_t* dindex = upload(row_index);
    std::uint32_t* dplan = upload(p.words);
    std::uint16_t* dbase = nullptr;
    CK(cudaMalloc(&dbase, std::size_t{p.padded} * K * 2U));
    const std::size_t out_elems = std::size_t{p.padded} * kOut;
    float* dout = nullptr;
    CK(cudaMalloc(&dout, out_elems * 4U));
    std::uint16_t* dout_bf16 = nullptr;  // BF16 rows: own typed buffer (Args::bf16_output)
    CK(cudaMalloc(&dout_bf16, out_elems * 2U));
    gw::TileRows* dtiles = nullptr;
    unsigned* dcount = nullptr;
    CK(cudaMalloc(&dtiles, sizeof(gw::TileRows) * p.max_ctas));
    CK(cudaMalloc(&dcount, sizeof(unsigned)));

    const auto describe = [&](bool bf16) {
        sm::PlanDescriptorArgs d{dplan, p.max_ctas, p.tile_rows, dexperts, dbase, bf16 ? nullptr : dout, K, kOut, dtiles, dcount};
        CK(strix::cuda_core::resident_tail::launch_step(plan_descriptors, dim3(sm::cdiv(p.max_ctas, 128U)), dim3(128U), 0U,
                                                        nullptr, d));
    };
    gw::Args args{{dtiles, p.max_ctas, K, kOut, dcount, nullptr, p.tile_rows}, dbase, image};
    args.row_index = dindex;
    args.adaptive_decode_rows = true;

    const auto selected = sm::select_small_m_tile(p.tile_rows, K);
    std::vector<float> got(out_elems), other(out_elems);
    describe(false);
    CK(cudaMemset(dout, 0xff, out_elems * 4U));
    run_tile<false>(selected, args, p);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(got.data(), dout, out_elems * 4U, cudaMemcpyDeviceToHost));

    // 4. every policy on the same plan, bitwise; padding rows never stored (NaN poison 0xffffffff stays).
    const sm::SmallMTile all[] = {sm::small_m_tile_of<sm::SmallM16N32>(), sm::small_m_tile_of<sm::SmallM16N64>(),
                                  sm::small_m_tile_of<sm::SmallM64N64>(), sm::small_m_tile_of<sm::SmallM128N64>()};
    for (const auto tile : all) {
        CK(cudaMemset(dout, 0xff, out_elems * 4U));
        run_tile<false>(tile, args, p);
        CK(cudaMemcpy(other.data(), dout, out_elems * 4U, cudaMemcpyDeviceToHost));
        check(std::memcmp(got.data(), other.data(), out_elems * 4U) == 0, "every small-M policy bitwise the selected one", tokens, K);
    }
    bool pad_ok = true;
    for (unsigned s = 0; s < p.padded; ++s) {
        if (p.sorted[s] != sm::kPlanPadding) continue;
        std::uint32_t bits;
        std::memcpy(&bits, &got[std::size_t{s} * kOut], 4U);
        pad_ok = pad_ok && bits == 0xffffffffU;
    }
    check(pad_ok, "padding rows never stored", tokens, K);

    // BF16 store = RNE of the FP32 store.
    describe(true);
    CK(cudaMemset(dout, 0xff, out_elems * 4U));
    args.bf16_output = dout_bf16;
    CK(cudaMemset(dout_bf16, 0xff, out_elems * 2U));
    run_tile<true>(selected, args, p);
    std::vector<std::uint16_t> bf(out_elems);
    CK(cudaMemcpy(bf.data(), dout_bf16, out_elems * 2U, cudaMemcpyDeviceToHost));
    bool bf_ok = true;
    for (unsigned s = 0; s < p.padded; ++s) {
        if (p.sorted[s] == sm::kPlanPadding) continue;
        for (unsigned o = 0; o < kOut; ++o) bf_ok = bf_ok && bf[std::size_t{s} * kOut + o] == bf16_rne(got[std::size_t{s} * kOut + o]);
    }
    check(bf_ok, "BF16 store bitwise RNE of the FP32 store", tokens, K);

    // 1 + 2. host reference.
    unsigned mismatched = 0;
    bool bound_ok = true;
    std::map<std::uint32_t, std::vector<float>> result;
    for (unsigned s = 0; s < p.padded; ++s) {
        const auto a = p.sorted[s];
        if (a == sm::kPlanPadding) continue;
        const unsigned t = a / kTopK, e = p.expert_of_row[s];
        const auto& wc = bank.codes[e];
        const auto& ws = bank.scales[e];
        auto& row = result[a];
        row.assign(got.begin() + std::ptrdiff_t(std::size_t{s} * kOut), got.begin() + std::ptrdiff_t(std::size_t{s} + 1U) * kOut);
        const float scale = bank.outer[e] * qr[t];
        for (unsigned o = 0; o < kOut; ++o) {
            const auto prow = packed::physical_row(bank.matrices[e].row_order, kOut, o);
            float acc = 0.F;
            double exact = 0.0, mag = 0.0;
            for (unsigned b = 0; b < K / 64U; ++b) {
                double block = 0.0;  // 64 products of E2M1 x E4M3 pairs: exact in double
                for (unsigned k = 64U * b; k < 64U * (b + 1U); ++k) {
                    const double wv = e2m1_value((wc[prow * (K / 2U) + k / 2U] >> (4U * (k & 1U))) & 15U) *
                                      e4m3_value(ws[prow * (K / 16U) + k / 16U]);
                    const double xv = e2m1_value((qc[std::size_t{t} * K / 2U + k / 2U] >> (4U * (k & 1U))) & 15U) *
                                      e4m3_value(qs[std::size_t{t} * K / 16U + k / 16U]);
                    block += wv * xv;
                    mag += std::fabs(wv * xv);
                }
                acc = acc + static_cast<float>(block);
                exact += block;
            }
            const float want = acc * scale;
            const float have = row[o];
            if (std::memcmp(&want, &have, 4U) != 0) ++mismatched;
            const double err = std::fabs(static_cast<double>(have) - exact * scale);
            bound_ok = bound_ok && err <= 1e-4 * mag * scale + 1e-30;
        }
    }
    std::printf("rows %u K %u tile_rows %u policy BM %u BN %u: host-reference bit mismatches %u of %zu\n", tokens, K,
                p.tile_rows, selected.rows, selected.outputs, mismatched, result.size() * kOut);
    check(mismatched == 0U, "bitwise the host W4A4 reference (FP32 accumulate, m16n8k64 k order)", tokens, K);
    check(bound_ok, "within 1e-4 of the product magnitude", tokens, K);

    CK(cudaFree(dtokens)); CK(cudaFree(dimg)); CK(cudaFree(dindex)); CK(cudaFree(dplan)); CK(cudaFree(dbase));
    CK(cudaFree(dout)); CK(cudaFree(dout_bf16)); CK(cudaFree(dtiles)); CK(cudaFree(dcount));
    return result;
}

// Run the shipped split body and both fused halves from their production APIs.
// hidden: the gate-up K. With MXFP8, a plan tile of <= 16 rows at K <= 1152 takes the 32-output gate tile (separate activation
// and quantizer launches); K 2304 takes the 64-output tile at every row count (the gate-up stores the quantized image).
void fused_comparison(bool mx, std::mt19937& rng, unsigned hidden = 256U) {
    namespace cuda_moe = strix::cuda::core::grouped_w4a4;
    namespace small = strix::moe_core::expert_small_m;
    namespace activation = strix::moe_core::expert_activation;
    namespace grouped = strix::moe_core::grouped_rows;
    constexpr unsigned intermediate = 128U;
    constexpr float gate_cap = 4.F, up_cap = 25.F;
    std::vector<packed::PackedMatrix> matrices;
    std::vector<std::uint8_t*> weights;
    std::uniform_int_distribution<unsigned> random_byte(0U, 255U), mx_magnitude(0x20U, 0x40U);
    for (unsigned e = 0U; e < kExperts; ++e) {
        for (const bool gate : {true, false}) {
            const unsigned inputs = gate ? hidden : intermediate;
            const unsigned outputs = gate ? 2U * intermediate : hidden;
            const std::size_t elements = std::size_t{inputs} * outputs;
            std::vector<std::uint8_t> codes(elements / (mx ? 1U : 2U));
            std::vector<std::uint8_t> scales(elements / (mx ? 32U : 16U));
            for (auto& code : codes)
                code = static_cast<std::uint8_t>(mx ? mx_magnitude(rng) | (random_byte(rng) & 0x80U) : random_byte(rng));
            for (auto& scale : scales)
                scale = static_cast<std::uint8_t>((mx ? 120U : 38U) + random_byte(rng) % 4U);
            auto* const dc = upload(codes);
            auto* const ds = upload(scales);
            weights.push_back(dc);
            weights.push_back(ds);
            matrices.push_back({dc, ds, outputs, inputs, mx ? 0.75F : 0.06F,
                !mx && (e & 1U) ? packed::RowOrder::interleaved_halves : packed::RowOrder::contiguous});
        }
    }
    auto* const bank = upload(matrices);
    cudaStream_t stream{};
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::normal_distribution<float> normal(0.F, 1.F);
    for (const unsigned rows : {1U, 8U, 64U}) {
        const auto l = small::layout(rows, kTopK, kExperts, hidden, intermediate, true);
        std::vector<unsigned> ids, slots;
        std::vector<float> route_weight, tokens(std::size_t{rows} * hidden);
        for (unsigned row = 0U; row < rows; ++row) {
            const auto one = route(row);
            ids.insert(ids.end(), one.begin(), one.end());
            // Identity CSR indices suffice here: the source weights are already in expert order per token.
            for (unsigned slot = 0U; slot < kTopK; ++slot) {
                slots.push_back(row * kTopK + slot);
                route_weight.push_back(static_cast<float>(slot + 1U) / 36.F);
            }
            const float amplitude = row == 1U ? 0.F : 1.F + static_cast<float>(row % 8U);
            for (unsigned j = 0U; j < hidden; ++j) tokens[row * hidden + j] = amplitude * normal(rng);
        }
        auto* const dev_ids = upload(ids);
        auto* const dev_slots = upload(slots);
        auto* const dev_weights = upload(route_weight);
        auto* const input = upload(tokens);
        std::uint8_t *arena{}, *image{};
        float* output{};
        const auto output_bytes = tokens.size() * sizeof(float);
        CK(cudaMalloc(&arena, l.bytes));
        CK(cudaMalloc(&image, gw::image_layout(rows, hidden).bytes));
        CK(cudaMalloc(&output, output_bytes));
        const cuda_moe::SmallMArgs a{mx, dev_ids, rows, kTopK, kExperts, hidden, intermediate,
                                   dev_slots, dev_weights, nullptr, bank, arena, input, image,
                                   gw::ScaleRule::nearest, gate_cap, up_cap};
        auto* const fp32 = reinterpret_cast<float*>(arena + l.fp32);
        auto* const bf16 = reinterpret_cast<std::uint16_t*>(arena + l.bf16);
        // MXFP8 oracle arm: the split body without caps runs the separate activation launch and the row quantizer over the
        // padded sorted rows. The split body with caps below stores the image from its 64-output gate-up tile instead
        // (grouped_w4a4.cu mx_gate_quantizes). The inner image (codes and UE8M0 scales, padding rows included: the arena
        // starts at zero in both arms) and the combined output must match bitwise.
        const std::size_t image_bytes = l.token_image - l.image;
        std::vector<std::uint8_t> separate_image(mx ? image_bytes : 0U), gate_image(separate_image.size());
        std::vector<float> separate(mx ? tokens.size() : 0U);
        if (mx) {
            auto bare = a;
            bare.gate_cap = 0.F;
            bare.up_cap = 0.F;
            CK(cudaMemsetAsync(arena, 0, l.bytes, stream));
            bool stored = true;
            CK(cuda_moe::small_m_gate(bare, &stored, stream));
            check(!stored, "MXFP8 split gate without caps keeps the activation launch", rows, hidden);
            CK(activation::launch({fp32, bf16, l.plan.rows, intermediate, 2U * intermediate, intermediate},
                                  gate_cap, up_cap, stream));
            CK(cuda_moe::small_m_down(bare, stream));
            CK(grouped::combine({fp32, hidden, reinterpret_cast<const unsigned*>(arena + l.combine_rows),
                                 reinterpret_cast<const float*>(arena + l.weights), rows, kTopK, hidden,
                                 output, hidden}, stream));
            CK(cudaStreamSynchronize(stream));
            CK(cudaMemcpy(separate_image.data(), arena + l.image, image_bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(separate.data(), output, output_bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemsetAsync(output, 0xff, output_bytes, stream));
        }
        CK(cudaMemsetAsync(arena, 0, l.bytes, stream));
        bool activated = false;
        CK(cuda_moe::small_m_gate(a, &activated, stream));
        if (!activated)
            CK(activation::launch({fp32, bf16, l.plan.rows, intermediate, 2U * intermediate, intermediate},
                                  gate_cap, up_cap, stream));
        CK(cuda_moe::small_m_down(a, stream));
        CK(grouped::combine({fp32, hidden, reinterpret_cast<const unsigned*>(arena + l.combine_rows),
                             reinterpret_cast<const float*>(arena + l.weights), rows, kTopK, hidden,
                             output, hidden}, stream));
        CK(cudaStreamSynchronize(stream));
        std::vector<float> ref(tokens.size()), got(tokens.size()), replay(tokens.size());
        CK(cudaMemcpy(ref.data(), output, output_bytes, cudaMemcpyDeviceToHost));
        if (mx) {
            const bool enabled = strix::env_flag_default_off(cuda_moe::kMxfp8GateQuantizeEnv);
            const bool eligible = sm::select_small_m_tile(l.plan.tile, hidden).outputs == 64U;
            check(activated == (enabled && eligible), "MXFP8 split gate-up epilogue admission", rows, hidden);
            CK(cudaMemcpy(gate_image.data(), arena + l.image, image_bytes, cudaMemcpyDeviceToHost));
            std::size_t first = image_bytes;
            for (std::size_t i = 0U; i < image_bytes && first == image_bytes; ++i)
                if (gate_image[i] != separate_image[i]) first = i;
            std::printf("MXFP8 GATE-QUANTIZE hidden=%u rows=%u tile=%u stored=%d image_bytes=%zu first_diff=%td\n", hidden,
                        rows, l.plan.tile, activated ? 1 : 0, image_bytes,
                        first == image_bytes ? static_cast<std::ptrdiff_t>(-1) : static_cast<std::ptrdiff_t>(first));
            check(first == image_bytes, "MXFP8 gate-up image vs separate activation + quantizer", rows, hidden);
            check(std::memcmp(separate.data(), ref.data(), output_bytes) == 0, "MXFP8 gate-up output vs separate", rows,
                  hidden);
        }

        // Poison before the first run, then reuse the dirty arena without clearing counters in the test.
        CK(cudaMemsetAsync(arena, 0xff, l.bytes, stream));
        CK(cudaMemsetAsync(output, 0xff, output_bytes, stream));
        CK(cuda_moe::small_m_fused(a, output, stream));
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemcpy(got.data(), output, output_bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemsetAsync(output, 0xff, output_bytes, stream));
        CK(cuda_moe::small_m_fused(a, output, stream));
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemcpy(replay.data(), output, output_bytes, cudaMemcpyDeviceToHost));

        double energy = 0.0, error = 0.0, worst = 0.0;
        bool finite = true;
        for (unsigned row = 0U; row < rows; ++row) {
            double row_energy = 0.0, row_error = 0.0;
            for (unsigned j = 0U; j < hidden; ++j) {
                const auto i = std::size_t{row} * hidden + j;
                finite = finite && std::isfinite(ref[i]) && std::isfinite(got[i]);
                const double r = ref[i], d = static_cast<double>(got[i]) - r;
                row_energy += r * r;
                row_error += d * d;
            }
            if (row_energy == 0.0) finite = finite && row_error == 0.0;
            else worst = std::max(worst, std::sqrt(row_error / row_energy));
            energy += row_energy;
            error += row_error;
        }
        const double nrmse = std::sqrt(error / energy);
        std::printf("FUSED %s rows=%u NRMSE=%.6f worst_row=%.6f\n", mx ? "MXFP8" : "NVFP4", rows, nrmse, worst);
        check(finite && energy > 0.0 &&
              (mx ? std::memcmp(ref.data(), got.data(), output_bytes) == 0 : nrmse <= 0.20 && worst <= 0.30),
              "fused vs split MoE", rows, hidden);
        check(std::memcmp(got.data(), replay.data(), output_bytes) == 0, "fused repeat on dirty arena", rows, hidden);
        CK(cudaFree(output)); CK(cudaFree(image)); CK(cudaFree(arena)); CK(cudaFree(input));
        CK(cudaFree(dev_weights)); CK(cudaFree(dev_slots)); CK(cudaFree(dev_ids));
    }
    CK(cudaStreamDestroy(stream));
    CK(cudaFree(bank));
    for (auto* const weight : weights) CK(cudaFree(weight));
}

}  // namespace

int main(int argc, char** argv) {
    int device = 0;
    cudaDeviceProp prop{};
    CK(cudaGetDevice(&device));
    CK(cudaGetDeviceProperties(&prop, device));
    if (prop.major != 12) {
        std::printf("SKIP: small-M grouped W4A4 needs sm_120 (found sm_%d%d)\n", prop.major, prop.minor);
        return argc > 1 ? 77 : 0;
    }
    std::mt19937 rng(20261205U);
    if (argc == 2 && std::strcmp(argv[1], "--fused-only") == 0) {
        fused_comparison(false, rng);
        fused_comparison(true, rng);
        fused_comparison(true, rng, 2304U);
        std::printf("%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
        return failures ? 1 : 0;
    }
    std::uniform_int_distribution<int> byte(0, 255), sc(0x28, 0x48);
    std::normal_distribution<float> normal(0.F, 1.F);
    for (const unsigned K : {1152U, 2304U}) {
        Bank bank;
        for (unsigned e = 0; e < kExperts; ++e) {
            bank.codes.emplace_back(std::size_t{kOut} * K / 2U);
            bank.scales.emplace_back(std::size_t{kOut} * K / 16U);
            for (auto& b : bank.codes.back()) b = static_cast<std::uint8_t>(byte(rng));
            for (auto& b : bank.scales.back()) b = static_cast<std::uint8_t>(sc(rng));
            bank.outer.push_back(0.0123F * static_cast<float>(1U + e % 3U));
        }
        std::vector<packed::PackedMatrix> host_matrices;
        std::vector<std::uint8_t*> device_buffers;
        for (unsigned e = 0; e < kExperts; ++e) {
            auto* c = upload(bank.codes[e]);
            auto* s = upload(bank.scales[e]);
            device_buffers.push_back(c);
            device_buffers.push_back(s);
            const auto order = (e & 1U) ? packed::RowOrder::interleaved_halves : packed::RowOrder::contiguous;
            bank.matrices.push_back({c, s, kOut, K, bank.outer[e], order});
        }
        packed::PackedMatrix* dexperts = upload(bank.matrices);
        std::vector<float> master(std::size_t{kMaxTokens} * K);
        for (auto& v : master) {
            const float n = normal(rng);
            v = n * (1.F + static_cast<float>(byte(rng) % 7));
        }
        const auto full = run(kMaxTokens, K, bank, dexperts, master);
        for (const unsigned rows : {1U, 2U, 4U, 8U, 16U, 64U}) {
            const auto part = run(rows, K, bank, dexperts, master);
            bool same = part.size() == std::size_t{rows} * kTopK;
            for (const auto& [a, row] : part) same = same && std::memcmp(row.data(), full.at(a).data(), kOut * 4U) == 0;
            check(same, "row-r invariance across M (bitwise the 512-row run)", rows, K);
        }
        CK(cudaFree(dexperts));
        for (auto* b : device_buffers) CK(cudaFree(b));
    }
    fused_comparison(false, rng);
    fused_comparison(true, rng);
    fused_comparison(true, rng, 2304U);
    std::printf("%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
