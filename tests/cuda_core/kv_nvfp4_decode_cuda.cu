// Device test of the NVFP4 K/V shadow (cuda_core kv_shadow_nvfp4 / kv_shadow_nvfp4_rows / attention_decode_nvfp4 and the
// attention_decode_kv trait): (1) the device writer's bytes == the host row codec's bytes for BF16 master rows, (2) the decode
// read == a double-precision reference over the same values (shadow values for the shadow tiles, BF16 for the sink / recent
// tiles of strix/attn/kv_nvfp4_decode.hpp), (3) verify rows == serial one-row calls bitwise, (4) the attention_decode_kv trait
// == the direct entry. Dense Qwen 27B geometry (24 heads, 4 kv heads, 256 dims). Exit 77 when no device.
// Both traits of the shadow: NVFP4 (row codec bytes) and Int4G16 (KvShadowNvfp4::int4; cache_shadow::encode_group4 bytes).
#include "strix/attn/kv_nvfp4_decode.hpp"
#include "strix/cuda_core/attention.hpp"
#include "strix/session/kv_row_codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace cc = strix::cuda_core;
namespace kn = strix::attn::kv_nvfp4;
namespace sf = strix::weight::scalar_float;
namespace rc = strix::kv::row_codec;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); return 1; } } while (0)

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
template <class T> T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    if (cudaMalloc(&p, h.size() * sizeof(T)) != cudaSuccess) return nullptr;
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
float bf16_value(std::uint16_t b) { return sf::u2f(std::uint32_t{b} << 16U); }

int run(bool int4, bool rne) {
    std::puts(int4 ? "[int4]" : rne ? "[nvfp4-rne]" : "[nvfp4]");
    cc::AttentionDims d;
    d.heads = 24, d.kv_heads = 4, d.head_dim = 256, d.scale = 1.0f / 16.0f, d.max_positions = 1280;
    const unsigned D = d.head_dim, P = d.max_positions, G = d.heads / d.kv_heads, last = 1099, rows_total = last + 1;
    std::mt19937 g(5);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<std::uint16_t> kc(std::size_t{d.kv_heads} * P * D, 0), vc(kc.size(), 0);
    for (unsigned h = 0; h < d.kv_heads; ++h)
        for (unsigned p = 0; p < rows_total; ++p)
            for (unsigned i = 0; i < D; ++i) {
                kc[(std::size_t{h} * P + p) * D + i] = sf::bf16_encode(normal(g) * (1.0f + float(i % 16 == 0)));
                vc[(std::size_t{h} * P + p) * D + i] = sf::bf16_encode(normal(g));
            }
    const std::size_t plane = cc::kv_shadow_nvfp4_plane_bytes(d, int4);
    check(plane == std::size_t{d.kv_heads} * P * (int4 ? 160U : 148U), "plane bytes = kv_heads * max_positions * (148 nvfp4 | 160 int4)");
    std::uint8_t *kb = nullptr, *vb = nullptr;
    unsigned* failure = nullptr;
    CK(cudaMalloc(&kb, plane));
    CK(cudaMalloc(&vb, plane));
    CK(cudaMalloc(&failure, 4));
    CK(cudaMemset(kb, 0, plane));
    CK(cudaMemset(vb, 0, plane));
    CK(cudaMemset(failure, 0, 4));
    const cc::KvShadowNvfp4 sh{kb, vb, failure, int4, rne};
    auto* dk = reinterpret_cast<__nv_bfloat16*>(dev(kc));
    auto* dv = reinterpret_cast<__nv_bfloat16*>(dev(vc));
    // (1) writer: positions [0, 1000) by count, [1000, 1100) by the decode-row entry (device positions)
    CK(cc::kv_shadow_nvfp4(d, dk, dv, sh, 0, 1000, nullptr));
    std::vector<std::uint32_t> pos(100);
    for (unsigned i = 0; i < 100; ++i) pos[i] = 1000 + i;
    auto* dpos = dev(pos);
    cc::RowMap rm{dpos, nullptr, 0, nullptr};
    CK(cc::kv_shadow_nvfp4_rows(d, dk, dv, sh, nullptr, 100, nullptr, rm));
    CK(cudaDeviceSynchronize());
    std::vector<std::uint8_t> hk(plane), hv(plane);
    CK(cudaMemcpy(hk.data(), kb, plane, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hv.data(), vb, plane, cudaMemcpyDeviceToHost));
    unsigned fail_word = 1;
    CK(cudaMemcpy(&fail_word, failure, 4, cudaMemcpyDeviceToHost));
    check(fail_word == 0, "no failure word for finite rows");
    const auto lay = int4 ? kn::int4_layout(d.kv_heads, D, P) : *strix::kv::plane_layout(kn::form, {d.kv_heads, D}, P);
    std::size_t bad = 0;
    std::vector<float> dk_val(kc.size(), 0.0f), dv_val(kc.size(), 0.0f);  // decoded shadow values [kvh][P][D]
    for (int plane_id = 0; plane_id < 2; ++plane_id) {
        const auto& src = plane_id == 0 ? kc : vc;
        const auto& out = plane_id == 0 ? hk : hv;
        auto& values = plane_id == 0 ? dk_val : dv_val;
        for (unsigned h = 0; h < d.kv_heads; ++h)
            for (unsigned p = 0; p < rows_total; ++p) {
                const std::size_t row = std::size_t{h} * P + p;
                if (int4) {  // Int4G16: the shared encode_group4 per 16 features of the BF16 row
                    namespace cs = strix::attn::cache_shadow;
                    for (unsigned gi = 0; gi < D / kn::group; ++gi) {
                        float x[kn::group];
                        for (unsigned j = 0; j < kn::group; ++j) x[j] = bf16_value(src[row * D + gi * kn::group + j]);
                        std::uint8_t codes[kn::group / 2];
                        std::uint16_t scale = 0;
                        bad += cs::encode_group4(x, codes, scale) != 0U;
                        std::uint16_t got_scale = 0;
                        std::memcpy(&got_scale, out.data() + lay.scale_offset + row * lay.row.scales + gi * 2U, 2);
                        bad += std::memcmp(codes, out.data() + row * lay.row.codes + gi * (kn::group / 2U), sizeof(codes)) != 0;
                        bad += got_scale != scale;
                        for (unsigned j = 0; j < kn::group; ++j)
                            values[row * D + gi * kn::group + j] = kn::int4_value((codes[j / 2U] >> (4U * (j & 1U))) & 15U, cs::f16_decode(scale));
                    }
                    continue;
                }
                std::vector<std::uint8_t> codes(D / 2), scales(D / kn::group);
                float outer = 0.0f;
                const auto input = std::span(src).subspan(row * D, D);
                if (rne) {
                    unsigned amax = 0;
                    for (auto bits : input) amax = std::max(amax, rc::magnitude(bits));
                    const int exp = kn::rne_outer_exponent(amax);
                    outer = sf::pow2f(exp);
                    for (unsigned gidx = 0; gidx < scales.size(); ++gidx) {
                        const auto block = input.subspan(gidx * kn::group, kn::group);
                        unsigned gmax = 0;
                        for (auto bits : block) gmax = std::max(gmax, rc::magnitude(bits));
                        auto& sc = scales[gidx];
                        sc = kn::rne_scale_code(gmax, exp);
                        const float inner = sf::e4m3(sc);
                        for (unsigned i = 0; i < block.size(); i += 2)
                            codes[(gidx * kn::group + i) / 2U] =
                                static_cast<std::uint8_t>(kn::rne_code(block[i], exp, inner) | (kn::rne_code(block[i + 1], exp, inner) << 4U));
                    }
                } else {
                    rc::detail::pack_head<strix::kv::Form::nvfp4_g16_row, true>(input, codes.data(), scales.data(), &outer);
                }
                const float got_outer = reinterpret_cast<const float*>(out.data() + lay.outer_offset)[row];
                bad += std::memcmp(codes.data(), out.data() + row * lay.row.codes, codes.size()) != 0;
                bad += std::memcmp(scales.data(), out.data() + lay.scale_offset + row * lay.row.scales, scales.size()) != 0;
                bad += std::memcmp(&outer, &got_outer, 4) != 0;
                for (unsigned i = 0; i < D; ++i)
                    values[row * D + i] = kn::value((codes[i / 2U] >> (4U * (i & 1U))) & 15U, kn::group_multiplier(scales[i / kn::group], outer));
            }
    }
    check(bad == 0, int4 ? "device writer bytes == host encode_group4 bytes (codes, half scales; K and V)"
                         : "device writer bytes == host row codec bytes (codes, multipliers, outer; K and V)");
    // (2) decode read vs the double reference; rows at last positions 1099, 700, 300 (mixed BF16 / shadow tiles)
    const std::vector<std::uint32_t> row_pos{1099, 700, 300};
    const unsigned R = 3;
    std::vector<float> q(std::size_t{R} * d.heads * D), gate(q.size());
    for (auto& x : q) x = normal(g) * 0.4f;
    for (auto& x : gate) x = normal(g);
    std::vector<std::uint32_t> pos_rows(row_pos.begin(), row_pos.end());
    auto *dq = dev(q), *dgate = dev(gate);
    auto* dpr = dev(pos_rows);
    float *dout = nullptr, *dout_ser = nullptr, *dscr = nullptr;
    CK(cudaMalloc(&dout, q.size() * 4));
    CK(cudaMalloc(&dout_ser, q.size() * 4));
    CK(cudaMalloc(&dscr, cc::attention_decode_nvfp4_scratch_floats(d, cc::kMaxRows) * 4));
    cc::GroupedView qv{R, d.heads, D, d.heads * D, D};
    const cc::RowMap rmr{dpr, nullptr, 0, nullptr};
    CK(cc::attention_decode_nvfp4(d, dq, qv, dgate, qv, dk, dv, sh, nullptr, R, dout, dscr, nullptr, rmr));
    CK(cudaDeviceSynchronize());
    std::vector<float> out(q.size());
    CK(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost));
    double worst = 0;
    for (unsigned r = 0; r < R; ++r)
        for (unsigned head = 0; head < d.heads; ++head) {
            const unsigned h = head / G, lastk = row_pos[r];
            std::vector<double> s(lastk + 1U);
            const auto key = [&](unsigned k, unsigned i) {
                const std::size_t e = (std::size_t{h} * P + k) * D + i;
                return kn::tile_from_bf16((k / kn::tile) * std::uint64_t{kn::tile}, lastk) ? double(bf16_value(kc[e])) : double(dk_val[e]);
            };
            const auto val = [&](unsigned k, unsigned i) {
                const std::size_t e = (std::size_t{h} * P + k) * D + i;
                return kn::tile_from_bf16((k / kn::tile) * std::uint64_t{kn::tile}, lastk) ? double(bf16_value(vc[e])) : double(dv_val[e]);
            };
            double m = -1e300;
            for (unsigned k = 0; k <= lastk; ++k) {
                double a = 0;
                for (unsigned i = 0; i < D; ++i) a += double(q[(std::size_t{r} * d.heads + head) * D + i]) * key(k, i);
                s[k] = a * d.scale, m = std::max(m, s[k]);
            }
            std::vector<double> o(D, 0.0);
            double l = 0;
            for (unsigned k = 0; k <= lastk; ++k) {
                const double w = std::exp(s[k] - m);
                l += w;
                for (unsigned i = 0; i < D; ++i) o[i] += w * val(k, i);
            }
            for (unsigned i = 0; i < D; ++i) {
                const double gt = gate[(std::size_t{r} * d.heads + head) * D + i];
                const double want = o[i] / l / (1.0 + std::exp(-gt));
                worst = std::max(worst, std::fabs(double(out[(std::size_t{r} * d.heads + head) * D + i]) - want));
            }
        }
    std::printf("decode read vs reference: worst abs error %.3e\n", worst);
    check(worst < 5e-4, "attention_decode_nvfp4 == double reference over the same values");
    // (3) verify rows == serial one-row calls, bitwise
    std::vector<float> serial(q.size());
    for (unsigned r = 0; r < R; ++r) {
        const cc::GroupedView one{1, d.heads, D, d.heads * D, D};
        const cc::RowMap rm1{dpr + r, nullptr, 0, nullptr};
        CK(cc::attention_decode_nvfp4(d, dq + std::size_t{r} * d.heads * D, one, dgate + std::size_t{r} * d.heads * D, one, dk, dv, sh, nullptr, 1,
                                      dout_ser + std::size_t{r} * d.heads * D, dscr, nullptr, rm1));
        CK(cudaDeviceSynchronize());
    }
    CK(cudaMemcpy(serial.data(), dout_ser, serial.size() * 4, cudaMemcpyDeviceToHost));
    check(std::memcmp(serial.data(), out.data(), out.size() * 4) == 0, "verify rows == serial one-row calls (bitwise)");
    // (4) the trait entry: attention_decode_kv(kv4) == the direct entry
    CK(cudaMemset(dout_ser, 0, q.size() * 4));
    CK(cc::attention_decode_kv(d, dq, qv, dgate, qv, dk, dv, &sh, nullptr, R, dout_ser, dscr, nullptr, rmr));
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(serial.data(), dout_ser, serial.size() * 4, cudaMemcpyDeviceToHost));
    check(std::memcmp(serial.data(), out.data(), out.size() * 4) == 0, "attention_decode_kv(NVFP4 trait) == attention_decode_nvfp4");
    // refusals
    const cc::RowMap slot{dpr, dpr, 0, nullptr};
    check(cc::attention_decode_nvfp4(d, dq, qv, dgate, qv, dk, dv, sh, nullptr, R, dout, dscr, nullptr, slot) == cudaErrorNotSupported, "slot rows refused");
    return 0;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    for (const auto& [use_int4, rne] : {std::pair{false, false}, std::pair{true, false}, std::pair{false, true}})
        if (const int rc = run(use_int4, rne); rc != 0) return rc;
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::puts("kv_nvfp4_decode_cuda: ok");
    return 0;
}
