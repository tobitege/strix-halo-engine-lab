// Shared exact sink attend on the row-share plan (attn_core/dense_decode.hpp attend_sink_planned): every compiled form
// attend_kernel<Dim, P, U, Sink, Math, Cache, Keys, CacheWidth> must give the bits of the main schedule
// (attend_main_kernel, one block per (row, q head)) for
//   mla   64 q / 1 kv, Dim 768, packed rows 576 (+0 past the width), linear walk and a key list per row;
//   hca   64 q / 1 kv, Dim 512, linear walk;
// the forms (pairs, positions per step) = (1, 2), (2, 2), (2, 1), (3, 1); a key list takes only forms whose pairs
// divide the group (attn_row_share::per_row_keys). Synthetic BF16 K/V and queries (hash fill), learned sinks,
// the declared exp. Pass = memcmp of ctx for every arm.
// --bench: ms per call of every form and the main schedule (3 warm-up + 20 timed calls each) for the mla shape, rows
// 1-16, linear walks 512 / 2176 and key lists of 2176 at positions 8K / 64K; prints TABLE lines (fastest bitwise form per
// cell) for a gfx1151 device table in strix/attn_row_share.hpp. No model, no files.
#include "attn_core/dense_decode.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace dd = strix::attn_core::dense_decode;
namespace rs = strix::attn_row_share;

namespace {

int failures = 0;

bool ok(hipError_t e, const char* what) {
    if (e == hipSuccess) return true;
    std::fprintf(stderr, "HIP error %s: %s\n", what, hipGetErrorString(e));
    ++failures;
    return false;
}

std::uint32_t mix(std::uint32_t x) {
    x ^= x >> 16U; x *= 0x7feb352dU; x ^= x >> 15U; x *= 0x846ca68bU; x ^= x >> 16U;
    return x;
}
float unit(std::uint32_t seed) { return float(mix(seed) >> 8U) / float(1U << 24U) * 2.0F - 1.0F; }
std::uint16_t bf16_bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return std::uint16_t(u >> 16U);
}

// Per-row key list (RowListKeys Sel): ids [row][stride], counts [row] >= 1.
struct List {
    const unsigned* ids;
    const unsigned* counts;
    unsigned stride;
    __device__ unsigned bound(unsigned row) const { return counts[row] - 1U; }
    __device__ unsigned at(unsigned row, unsigned k) const { return ids[std::size_t(row) * stride + k]; }
};
using ListKeys = dd::RowListKeys<List>;

template <class T>
struct Dev {
    T* p = nullptr;
    explicit Dev(std::size_t n) { ok(hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(T) + 16U), "malloc"); }
    ~Dev() { (void)hipFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
};

constexpr int kForms[] = {11, 12, 22, 21, 31};  // pairs * 10 + positions per step; 11 = the main schedule

template <unsigned Dim, unsigned CW, class Keys>
bool launch(int form, const dd::Params& p, const float* q, const std::uint16_t* cache, float* ctx, const float* sinks,
            const Keys& keys) {
    using M = dd::DeclaredExpMath;
    using C = const std::uint16_t*;
    const unsigned group = p.heads / p.kv_heads;
    if constexpr (!std::is_same_v<Keys, dd::LinearKeys>)
        if (!rs::pairs_share_row(group, unsigned(form / 10))) return false;
    const dim3 block(32U * dd::waves);
    const auto grid = [&](unsigned pairs) { return dim3(rs::blocks_for(p.rows, group, pairs), p.kv_heads); };
    switch (form) {
    case 11: dd::attend_main_kernel<Dim, true, M, Keys, CW><<<dim3(p.rows, p.heads), block>>>(p, q, q, cache, cache, ctx, sinks, keys); break;
    case 12: dd::attend_kernel<Dim, 1U, 2U, true, M, C, Keys, CW><<<grid(1U), block>>>(p, q, q, cache, cache, ctx, sinks, keys); break;
    case 22: dd::attend_kernel<Dim, 2U, 2U, true, M, C, Keys, CW><<<grid(2U), block>>>(p, q, q, cache, cache, ctx, sinks, keys); break;
    case 21: dd::attend_kernel<Dim, 2U, 1U, true, M, C, Keys, CW><<<grid(2U), block>>>(p, q, q, cache, cache, ctx, sinks, keys); break;
    case 31: dd::attend_kernel<Dim, 3U, 1U, true, M, C, Keys, CW><<<grid(3U), block>>>(p, q, q, cache, cache, ctx, sinks, keys); break;
    default: return false;
    }
    return ok(hipGetLastError(), "launch");
}

// One shape: q [16][64][Dim] (zero tail past CW), cache [positions][CW], sinks [64], lists [16][2176].
template <unsigned Dim, unsigned CW>
struct Case {
    static constexpr unsigned kHeads = 64U, kRowsMax = 16U, kListMax = 2176U;
    unsigned positions;
    Dev<float> q{std::size_t{kRowsMax} * kHeads * Dim}, sinks{kHeads}, ctx_ref{std::size_t{kRowsMax} * kHeads * Dim},
        ctx{std::size_t{kRowsMax} * kHeads * Dim};
    Dev<std::uint16_t> cache;
    Dev<unsigned> ids{std::size_t{kRowsMax} * kListMax}, counts{kRowsMax};
    explicit Case(unsigned n_positions) : positions(n_positions), cache(std::size_t{n_positions} * CW) {
        std::vector<float> hq(std::size_t{kRowsMax} * kHeads * Dim), hs(kHeads);
        for (std::size_t i = 0; i < hq.size(); ++i) hq[i] = i % Dim < CW ? unit(std::uint32_t(i) * 3U + 1U) : 0.0F;
        for (unsigned h = 0; h < kHeads; ++h) hs[h] = unit(h + 77U) * 4.0F;
        std::vector<std::uint16_t> hc(std::size_t{n_positions} * CW);
        for (std::size_t i = 0; i < hc.size(); ++i) hc[i] = bf16_bits(unit(std::uint32_t(i) * 7U + 5U) * 2.0F);
        ok(hipMemcpy(q.p, hq.data(), hq.size() * 4U, hipMemcpyHostToDevice), "q");
        ok(hipMemcpy(sinks.p, hs.data(), hs.size() * 4U, hipMemcpyHostToDevice), "sinks");
        ok(hipMemcpy(cache.p, hc.data(), hc.size() * 2U, hipMemcpyHostToDevice), "cache");
    }
    // Lists of row r at position pos0 + r: min(kListMax, pos + 1) increasing positions <= pos, row-dependent spread.
    List lists(unsigned pos0, unsigned rows) {
        std::vector<unsigned> hi(std::size_t{kRowsMax} * kListMax, 0U), hn(kRowsMax, 1U);
        for (unsigned r = 0; r < rows; ++r) {
            const unsigned pos = pos0 + r, span = pos + 1U, c = std::min(kListMax, span);
            hn[r] = c;
            for (unsigned k = 0; k < c; ++k) {
                const unsigned lo = unsigned(std::uint64_t(k) * span / c), up = unsigned(std::uint64_t(k + 1U) * span / c);
                hi[std::size_t{r} * kListMax + k] = lo + mix(r * 131U + k) % (up - lo);
            }
        }
        ok(hipMemcpy(ids.p, hi.data(), hi.size() * 4U, hipMemcpyHostToDevice), "ids");
        ok(hipMemcpy(counts.p, hn.data(), hn.size() * 4U, hipMemcpyHostToDevice), "counts");
        return List{ids.p, counts.p, kListMax};
    }
    dd::Params params(unsigned rows, unsigned pos0) const {
        return dd::Params{rows, kHeads, 1U, Dim, 0U, pos0, 1e-6F, 0.0625F, 0.0, false};
    }
    // Every form vs the main schedule, bitwise. Returns the number of arms compared.
    template <class Keys>
    unsigned identity(const char* name, unsigned rows, unsigned pos0, const Keys& keys) {
        const auto p = params(rows, pos0);
        const std::size_t bytes = std::size_t{rows} * kHeads * Dim * 4U;
        launch<Dim, CW>(11, p, q.p, cache.p, ctx_ref.p, sinks.p, keys);
        std::vector<unsigned char> ref(bytes), got(bytes);
        ok(hipMemcpy(ref.data(), ctx_ref.p, bytes, hipMemcpyDeviceToHost), "ref");
        unsigned arms = 0;
        for (const int form : kForms) {
            if (form == 11) continue;
            ok(hipMemset(ctx.p, 0xff, bytes), "memset");
            if (!launch<Dim, CW>(form, p, q.p, cache.p, ctx.p, sinks.p, keys)) continue;
            ok(hipMemcpy(got.data(), ctx.p, bytes, hipMemcpyDeviceToHost), "got");
            ++arms;
            if (std::memcmp(ref.data(), got.data(), bytes) != 0) {
                std::printf("FAIL %s Dim=%u rows=%u pos0=%u form=%d: not bitwise\n", name, Dim, rows, pos0, form);
                ++failures;
            }
        }
        return arms;
    }
    template <class Keys>
    float time_form(int form, unsigned rows, unsigned pos0, const Keys& keys) {
        const auto p = params(rows, pos0);
        for (int i = 0; i < 3; ++i)
            if (!launch<Dim, CW>(form, p, q.p, cache.p, ctx.p, sinks.p, keys)) return -1.0F;
        hipEvent_t a, b;
        ok(hipEventCreate(&a), "event");
        ok(hipEventCreate(&b), "event");
        ok(hipEventRecord(a, nullptr), "record");
        for (int i = 0; i < 20; ++i) launch<Dim, CW>(form, p, q.p, cache.p, ctx.p, sinks.p, keys);
        ok(hipEventRecord(b, nullptr), "record");
        ok(hipEventSynchronize(b), "sync");
        float ms = 0.0F;
        ok(hipEventElapsedTime(&ms, a, b), "elapsed");
        (void)hipEventDestroy(a);
        (void)hipEventDestroy(b);
        return ms / 20.0F;
    }
};

template <class C, class Keys>
void bench_cell(C& c, const char* mode, unsigned len, unsigned rows, unsigned pos0, const Keys& keys) {
    float main_ms = 0.0F, best_ms = 0.0F;
    int best = 11;
    std::string line;
    for (const int form : kForms) {
        const float ms = c.time_form(form, rows, pos0, keys);
        if (ms < 0.0F) continue;
        char t[48];
        std::snprintf(t, sizeof t, " %d:%.3f", form, double(ms));
        line += t;
        if (form == 11) main_ms = best_ms = ms;
        else if (ms < best_ms) { best_ms = ms; best = form; }
    }
    std::printf("BENCH mla mode=%s len=%u rows=%u ms%s\n", mode, len, rows, line.c_str());
    std::printf("TABLE mla mode=%s len=%u rows=%u best=%d ms=%.3f main=%.3f x=%.2f\n", mode, len, rows, best,
                double(best_ms), double(main_ms), double(main_ms / best_ms));
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    unsigned arms = 0;
    {
        Case<768U, 576U> mla(65536U + 16U);
        for (const unsigned rows : {1U, 2U, 3U, 4U, 5U, 8U, 13U, 16U})
            for (const unsigned len : {1U, 9U, 577U, 2176U, 8191U}) {
                if (len < rows) continue;
                arms += mla.identity("mla-linear", rows, len - rows, dd::LinearKeys{});
            }
        for (const unsigned rows : {1U, 2U, 4U, 7U, 16U})
            for (const unsigned pos0 : {2200U, 8192U, 40000U}) {
                const List l = mla.lists(pos0, rows);
                arms += mla.identity("mla-list", rows, pos0, ListKeys{l, pos0});
            }
        if (bench) {
            for (const unsigned len : {512U, 2176U})
                for (unsigned rows = 1U; rows <= 16U; ++rows) bench_cell(mla, "linear", len, rows, len - rows, dd::LinearKeys{});
            for (const unsigned pos0 : {8192U, 65536U})
                for (unsigned rows = 1U; rows <= 16U; ++rows) {
                    const List l = mla.lists(pos0, rows);
                    bench_cell(mla, pos0 == 8192U ? "list8k" : "list64k", 2176U, rows, pos0, ListKeys{l, pos0});
                }
        }
    }
    {
        Case<512U, 512U> hca(4096U + 16U);
        for (const unsigned rows : {1U, 3U, 8U, 16U})
            for (const unsigned len : {16U, 200U, 4096U})
                arms += hca.identity("hca-linear", rows, len - rows, dd::LinearKeys{});
    }
    std::printf("%s: sink row-share forms bitwise vs the main schedule (%u arms, %d failure(s))\n", failures ? "FAIL" : "PASS",
                arms, failures);
    return failures ? 1 : 0;
}
