// Split-KV window block attention (src/attn_core/split_kv_window_decode.hpp). Host: the segment layout covers exactly the window's tiles
// and every row's keys, and the partitioned host statement matches a direct softmax within bf16-P tolerance.
// Built with hipcc -x hip (gfx1151) it also runs the device kernels: tolerance vs the host statement, run-to-run
// bitwise identity, graph-style device anchor == host anchor bitwise, the incumbent block attention within the TURBO
// tolerance, and the lane launch (C > 1) == each lane's solo launch bitwise.
#include "attn_core/split_kv_window_decode.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <vector>

namespace skw = strix::attn_core::split_kv_window;
namespace mask = strix::attn_core::mask;
namespace rows = strix::attn::cache_rows;

namespace {

int failures = 0;
void expect(bool ok, const char* what, unsigned a = 0U, unsigned b = 0U, unsigned c = 0U) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL %s (%u %u %u)\n", what, a, b, c);
    }
}

void layout_cases() {
    for (unsigned window = 1U; window <= 1100U; window += (window < 64U ? 1U : 37U))
        for (unsigned rows_n = 1U; rows_n <= skw::kMax3dQueryLen; ++rows_n)
            for (unsigned anchor = 0U; anchor <= 2300U; anchor += (anchor < 80U ? 1U : 53U)) {
                const unsigned seq_len = anchor + rows_n;
                const auto l = skw::segment_layout(seq_len, window);
                const unsigned end_tile = skw::cdiv(seq_len, skw::kTile);
                expect(l.active >= 1U && l.active <= skw::kSegments, "active segments", window, rows_n, anchor);
                expect(l.base_tile + (l.active - 1U) * l.tiles_per_segment < end_tile &&
                       l.base_tile + l.active * l.tiles_per_segment >= end_tile, "segments cover the tiles",
                       window, rows_n, anchor);
                for (bool row_window : {false, true})
                    for (unsigned row = 0U; row < rows_n; ++row) {
                        const auto keys = skw::row_keys(anchor, rows_n, row, window, row_window);
                        expect(keys.begin / skw::kTile >= l.base_tile && keys.end == seq_len, "keys inside layout",
                               window, rows_n, anchor);
                        // Every key of the row is walked by exactly one segment of its q-block.
                        const unsigned block_q = skw::kBlockM / 4U, first = row / block_q * block_q;
                        for (unsigned key = keys.begin; key < keys.end; key += 7U) {
                            unsigned owners = 0U;
                            for (unsigned s = 0U; s < l.active; ++s) {
                                const auto loop = skw::tile_loop(anchor, rows_n, window, row_window, first, s);
                                owners += key / skw::kTile >= loop.lo && key / skw::kTile < loop.hi ? 1U : 0U;
                            }
                            expect(owners == 1U, "one segment per key", window, anchor, key);
                        }
                    }
            }
    expect(skw::admits(8U, 1024U, 4U) && skw::admits(8U, 1024U, 3U) == false, "admission: the group packs the 16 rows");
    expect(skw::admits(16U, 1024U, 4U) && !skw::admits(17U, 1024U, 4U) && !skw::admits(8U, 0U, 4U),
           "admission: to 16 rows, windowed");
}

std::uint32_t rng_state = 12345U;
float uniform() {
    rng_state = rng_state * 1664525U + 1013904223U;
    return static_cast<float>(rng_state >> 8U) / 16777216.0F * 2.0F - 1.0F;
}

struct Case {
    unsigned rows, kv_heads, anchor, window, slots;
    bool row_window;
};
constexpr unsigned kDim = 128U, kGroup = 4U;
constexpr float kScaleLog2 = 0.08838834764831845F * 1.4426950408889634F;

struct Data {
    std::vector<float> q;
    std::vector<std::uint16_t> k, v;
};

Data make_data(const Case& c) {
    const unsigned heads = c.kv_heads * kGroup, width = c.kv_heads * kDim;
    Data d{std::vector<float>(std::size_t{c.rows} * heads * kDim), std::vector<std::uint16_t>(std::size_t{c.slots} * width),
           std::vector<std::uint16_t>(std::size_t{c.slots} * width)};
    for (auto& x : d.q) x = 3.0F * uniform();
    for (auto& x : d.k) x = rows::encode(uniform());
    for (auto& x : d.v) x = rows::encode(uniform());
    return d;
}

skw::HostProblem host_problem(const Case& c, const Data& d, float* out) {
    return {d.q.data(), d.k.data(), d.v.data(), out, c.rows, c.kv_heads, kGroup, kDim, c.anchor, c.window, c.slots,
            c.row_window, kScaleLog2};
}

// Direct softmax over each row's keys in double precision (no partition, no bf16 P).
void direct(const Case& c, const Data& d, std::vector<double>& out) {
    const unsigned heads = c.kv_heads * kGroup, width = c.kv_heads * kDim;
    out.assign(std::size_t{c.rows} * heads * kDim, 0.0);
    for (unsigned r = 0; r < c.rows; ++r)
        for (unsigned h = 0; h < heads; ++h) {
            const auto keys = skw::row_keys(c.anchor, c.rows, r, c.window, c.row_window);
            std::vector<double> s;
            double mx = -1e300;
            for (unsigned key = keys.begin; key < keys.end; ++key) {
                double dot = 0.0;
                for (unsigned e = 0; e < kDim; ++e)
                    dot += static_cast<double>(skw::bf16_round(d.q[(std::size_t{r} * heads + h) * kDim + e])) *
                        rows::decode(d.k[std::size_t{key % c.slots} * width + h / kGroup * kDim + e]);
                s.push_back(dot * kScaleLog2);
                mx = std::fmax(mx, s.back());
            }
            double den = 0.0;
            for (auto& x : s) den += (x = std::exp2(x - mx));
            for (unsigned e = 0; e < kDim; ++e) {
                double num = 0.0;
                for (unsigned i = 0; i < s.size(); ++i)
                    num += s[i] * rows::decode(d.v[std::size_t{(keys.begin + i) % c.slots} * width + h / kGroup * kDim + e]);
                out[(std::size_t{r} * heads + h) * kDim + e] = num / den;
            }
        }
}

const Case kCases[] = {
    {8U, 2U, 0U, 1024U, 1040U, false},  {8U, 2U, 5U, 1024U, 1040U, true},   {8U, 1U, 1500U, 1024U, 1040U, false},
    {8U, 1U, 3001U, 1024U, 1040U, true}, {7U, 2U, 200U, 128U, 144U, false},  {3U, 1U, 977U, 64U, 80U, true},
    {1U, 1U, 4095U, 1024U, 1040U, false}, {8U, 2U, 1017U, 1024U, 1040U, true},
    // ring wrap near the slot count: window + rows == slots, anchors past several wraps
    {8U, 1U, 5191U, 1032U, 1040U, true}, {8U, 2U, 2079U, 1031U, 1040U, false}, {2U, 1U, 1038U, 1038U, 1040U, true},
    {4U, 2U, 3333U, 1024U, 1040U, false}, {5U, 1U, 777U, 512U, 528U, true}, {6U, 2U, 9001U, 1024U, 1040U, true},
    // blocks of 9..16 rows (up to four q-blocks), ring wrap with window + rows == slots
    {9U, 2U, 2031U, 1031U, 1040U, false}, {12U, 1U, 5000U, 1028U, 1040U, true}, {13U, 2U, 0U, 1024U, 1040U, true},
    {16U, 2U, 7777U, 1024U, 1040U, false}, {16U, 1U, 3119U, 1024U, 1040U, true},
};

void reference_cases() {
    for (const auto& c : kCases) {
        const auto d = make_data(c);
        std::vector<float> out(d.q.size());
        skw::host_reference(host_problem(c, d, out.data()));
        std::vector<double> want;
        direct(c, d, want);
        double worst = 0.0;
        for (std::size_t i = 0; i < out.size(); ++i) worst = std::fmax(worst, std::fabs(out[i] - want[i]));
        expect(worst < 1e-2, "partitioned host statement vs direct softmax", c.rows, c.anchor, c.window);
        std::printf("host case rows=%u anchor=%u window=%u row_window=%u max_abs=%.3g\n", c.rows, c.anchor,
                    c.window, c.row_window ? 1U : 0U, worst);
    }
}

#if defined(__HIPCC__)
struct Policy : strix::attn_core::dense::PreparedBf16Policy<kDim, kGroup, false, false, 1U, 16U, true, false, true> {
    static constexpr float kScaleLog2 = ::kScaleLog2;
};
struct PolicyBlock : strix::attn_core::dense::PreparedBf16Policy<kDim, kGroup, false, false, 1U, 16U, true, false, false> {
    static constexpr float kScaleLog2 = ::kScaleLog2;
};

template <class T> T* upload(const std::vector<T>& h) {
    T* p = nullptr;
    if (hipMalloc(&p, h.size() * sizeof(T)) != hipSuccess) std::exit(2);
    if (hipMemcpy(p, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice) != hipSuccess) std::exit(2);
    return p;
}

template <class P, bool RowWindow>
std::vector<float> run_device(const Case& c, const Data& d, bool device_anchor) {
    const unsigned heads = c.kv_heads * kGroup;
    auto* q = upload(d.q);
    auto* k = upload(d.k);
    auto* v = upload(d.v);
    auto* zero = upload(std::vector<std::uint16_t>(kDim, 0U));
    auto* failure = upload(std::vector<unsigned>(1U, 0U));
    auto* anchor = upload(std::vector<std::uint32_t>(1U, c.anchor));
    auto* out = upload(std::vector<float>(d.q.size(), std::nanf("")));
    auto* ws = upload(std::vector<float>(skw::workspace_floats(c.rows, heads, kDim), std::nanf("")));
    const strix::attn_core::PreparedGqaAttentionRows block{q, nullptr, nullptr, nullptr, nullptr, out,
        device_anchor ? 0U : c.anchor, c.rows};
    const strix::attn_core::dense::PreparedBf16Cache cache{k, v, zero, c.slots, true};
    const auto a = strix::attn_core::dense::bind_prepared_bf16<P>(c.kv_heads, c.window, 0U, block, cache, failure);
    const auto status = skw::launch<P, RowWindow>(a, device_anchor ? anchor : nullptr,
        std::span<float>(ws, skw::workspace_floats(c.rows, heads, kDim)), nullptr);
    expect(status == hipSuccess, "device launch", c.rows, c.anchor);
    std::vector<float> h(d.q.size());
    (void)hipDeviceSynchronize();
    (void)hipMemcpy(h.data(), out, h.size() * sizeof(float), hipMemcpyDeviceToHost);
    for (void* p : {static_cast<void*>(q), static_cast<void*>(k), static_cast<void*>(v), static_cast<void*>(zero),
                    static_cast<void*>(failure), static_cast<void*>(anchor), static_cast<void*>(out),
                    static_cast<void*>(ws)})
        (void)hipFree(p);
    return h;
}

// The incumbent drafter attention (dense::append_prepared_bf16, the solo attend() path with no workspace) on the same
// ring: the block rows' K/V are passed as FP32 and re-stored to the same BF16 slots.
template <class P>
std::vector<float> run_incumbent(const Case& c, const Data& d) {
    const unsigned heads = c.kv_heads * kGroup, width = c.kv_heads * kDim;
    std::vector<float> kb(std::size_t{c.rows} * width), vb(kb.size());
    for (unsigned r = 0; r < c.rows; ++r)
        for (unsigned e = 0; e < width; ++e) {
            const std::size_t at = std::size_t{(c.anchor + r) % c.slots} * width + e;
            kb[std::size_t{r} * width + e] = rows::decode(d.k[at]);
            vb[std::size_t{r} * width + e] = rows::decode(d.v[at]);
        }
    auto* q = upload(d.q);
    auto* kf = upload(kb);
    auto* vf = upload(vb);
    auto* k = upload(d.k);
    auto* v = upload(d.v);
    auto* zero = upload(std::vector<std::uint16_t>(kDim, 0U));
    auto* failure = upload(std::vector<unsigned>(1U, 0U));
    auto* out = upload(std::vector<float>(d.q.size(), std::nanf("")));
    const strix::attn_core::PreparedGqaAttentionRows block{q, kf, vf, nullptr, nullptr, out, c.anchor, c.rows};
    const strix::attn_core::dense::PreparedBf16Cache cache{k, v, zero, c.slots, true};
    const auto status = strix::attn_core::dense::append_prepared_bf16<P, true>(c.kv_heads, c.window, 0U, block, cache,
                                                                              failure, nullptr, {}, 1U);
    expect(status == hipSuccess, "incumbent launch", c.rows, c.anchor);
    std::vector<float> h(d.q.size());
    unsigned fail = 0U;
    (void)hipDeviceSynchronize();
    (void)hipMemcpy(h.data(), out, h.size() * sizeof(float), hipMemcpyDeviceToHost);
    (void)hipMemcpy(&fail, failure, sizeof fail, hipMemcpyDeviceToHost);
    expect(fail == 0U, "incumbent failure flag", c.rows, c.anchor);
    for (void* p : {static_cast<void*>(q), static_cast<void*>(kf), static_cast<void*>(vf), static_cast<void*>(k),
                    static_cast<void*>(v), static_cast<void*>(zero), static_cast<void*>(failure), static_cast<void*>(out)})
        (void)hipFree(p);
    (void)heads;
    return h;
}

// Lanes (C > 1): blocks of `rows` query rows, each lane on its own ring at its own anchor, through launch_lanes; every
// lane's output must equal its solo launch bitwise (same bodies, same operands). `resident` reads the anchors from a
// device row image (graph replay form) instead of the lane descriptors.
template <class P, bool RowWindow>
void lane_case(unsigned rows_n, unsigned kv_heads, unsigned window, unsigned slots, std::span<const unsigned> anchors,
               bool resident) {
    namespace lanes = strix::attn::lanes;
    const unsigned heads = kv_heads * kGroup, n = static_cast<unsigned>(anchors.size());
    std::vector<Data> data;
    std::vector<float> q_all;
    for (unsigned i = 0; i < n; ++i) {
        data.push_back(make_data({rows_n, kv_heads, anchors[i], window, slots, RowWindow}));
        q_all.insert(q_all.end(), data.back().q.begin(), data.back().q.end());
    }
    auto* q = upload(q_all);
    auto* out = upload(std::vector<float>(q_all.size(), std::nanf("")));
    auto* zero = upload(std::vector<std::uint16_t>(kDim, 0U));
    auto* failure = upload(std::vector<unsigned>(1U, 0U));
    const std::size_t per = skw::workspace_floats(rows_n, heads, kDim);
    auto* ws = upload(std::vector<float>(per * n, std::nanf("")));
    std::vector<unsigned> positions_host;
    std::vector<lanes::PreparedBf16Lane> lane_list;
    std::vector<void*> owned;
    for (unsigned i = 0; i < n; ++i) {
        auto* k = upload(data[i].k);
        auto* v = upload(data[i].v);
        owned.push_back(k);
        owned.push_back(v);
        lane_list.push_back({k, v, resident ? 0U : anchors[i], slots, 1U});
        positions_host.push_back(anchors[i]);
    }
    auto* positions = upload(positions_host);
    const lanes::DeviceLanePositions device_positions = resident
        ? lanes::DeviceLanePositions{reinterpret_cast<const unsigned char*>(positions), sizeof(unsigned), 0U}
        : lanes::DeviceLanePositions{};
    const strix::attn_core::dense::PreparedBf16Args image{q, out, nullptr, nullptr, zero, failure, rows_n, kv_heads,
        0U, window, 0U, true, {}, {}, 0U};
    const auto status = skw::launch_lanes<P, RowWindow>(image, lane_list, std::span<float>(ws, per * n), nullptr,
                                                         device_positions);
    expect(status == hipSuccess, "lanes launch", rows_n, n);
    std::vector<float> h(q_all.size());
    (void)hipDeviceSynchronize();
    (void)hipMemcpy(h.data(), out, h.size() * sizeof(float), hipMemcpyDeviceToHost);
    bool same = true;
    for (unsigned i = 0; i < n; ++i) {
        const auto solo = run_device<P, RowWindow>({rows_n, kv_heads, anchors[i], window, slots, RowWindow}, data[i],
                                                   false);
        same = same && std::memcmp(solo.data(), h.data() + std::size_t{i} * solo.size(), solo.size() * 4U) == 0;
    }
    expect(same, "lanes == solo bitwise", rows_n, n, resident ? 1U : 0U);
    std::printf("lane case rows=%u lanes=%u window=%u row_window=%u resident=%u lanes_eq_solo=%u\n", rows_n, n, window,
                RowWindow ? 1U : 0U, resident ? 1U : 0U, same ? 1U : 0U);
    for (void* p : owned) (void)hipFree(p);
    for (void* p : {static_cast<void*>(q), static_cast<void*>(out), static_cast<void*>(zero),
                    static_cast<void*>(failure), static_cast<void*>(ws), static_cast<void*>(positions)})
        (void)hipFree(p);
}

// Split-half over a clean ring (launch_half: 8-query half tiles, the block's K / V staged) == the stored form
// (launch: the block rows in the ring) bit for bit. The clean ring's block slots hold NaN: they must not be read.
template <class P, class PStored, bool RowWindow>
void half_case(const Case& c) {
    constexpr unsigned G = P::Shape::group;
    const unsigned heads = c.kv_heads * G, width = c.kv_heads * kDim;
    std::vector<float> hq(std::size_t{c.rows} * heads * kDim), bk(std::size_t{c.rows} * width), bv(bk.size());
    std::vector<std::uint16_t> hk(std::size_t{c.slots} * width), hv(hk.size());
    for (auto& x : hq) x = 3.0F * uniform();
    for (auto& x : hk) x = rows::encode(uniform());
    for (auto& x : hv) x = rows::encode(uniform());
    auto ck = hk, cv = hv;
    for (unsigned r = 0; r < c.rows; ++r)
        for (unsigned i = 0; i < width; ++i) {
            const auto at = std::size_t{(c.anchor + r) % c.slots} * width + i;
            bk[std::size_t{r} * width + i] = rows::decode(hk[at]);
            bv[std::size_t{r} * width + i] = rows::decode(hv[at]);
            ck[at] = cv[at] = std::uint16_t{0x7fc0U};
        }
    const auto records = skw::workspace_floats(c.rows, heads, kDim);
    auto* q = upload(hq);
    auto* k = upload(hk);
    auto* v = upload(hv);
    auto* clean_k = upload(ck);
    auto* clean_v = upload(cv);
    auto* staged_k = upload(bk);
    auto* staged_v = upload(bv);
    auto* zero = upload(std::vector<std::uint16_t>(kDim, 0U));
    auto* failure = upload(std::vector<unsigned>(1U, 0U));
    auto* out_stored = upload(std::vector<float>(hq.size(), std::nanf("")));
    auto* out_half = upload(std::vector<float>(hq.size(), std::nanf("")));
    auto* ws = upload(std::vector<float>(records, std::nanf("")));
    namespace dense = strix::attn_core::dense;
    const strix::attn_core::PreparedGqaAttentionRows stored_rows{q, nullptr, nullptr, nullptr, nullptr, out_stored,
                                                                c.anchor, c.rows};
    const strix::attn_core::PreparedGqaAttentionRows half_rows{q, nullptr, nullptr, nullptr, nullptr, out_half,
                                                              c.anchor, c.rows};
    const auto stored = dense::bind_prepared_bf16<PStored>(c.kv_heads, c.window, 0U, stored_rows,
        dense::PreparedBf16Cache{k, v, zero, c.slots, true}, failure);
    const auto half = dense::bind_prepared_bf16<P>(c.kv_heads, c.window, 0U, half_rows,
        dense::PreparedBf16Cache{clean_k, clean_v, zero, c.slots, true}, failure);
    expect(skw::launch<PStored, RowWindow>(stored, nullptr, std::span<float>(ws, records), nullptr) == hipSuccess,
           "stored launch", c.rows, c.anchor, G);
    (void)hipDeviceSynchronize();
    expect(skw::launch_half<P, RowWindow>(half, nullptr, skw::StagedBlock{staged_k, staged_v},
                                          std::span<float>(ws, records), nullptr) == hipSuccess,
           "split-half launch", c.rows, c.anchor, G);
    (void)hipDeviceSynchronize();
    std::vector<float> a(hq.size()), b(hq.size());
    std::vector<std::uint16_t> ring_after(ck.size());
    (void)hipMemcpy(a.data(), out_stored, a.size() * sizeof(float), hipMemcpyDeviceToHost);
    (void)hipMemcpy(b.data(), out_half, b.size() * sizeof(float), hipMemcpyDeviceToHost);
    (void)hipMemcpy(ring_after.data(), clean_k, ring_after.size() * sizeof(std::uint16_t), hipMemcpyDeviceToHost);
    const bool same = std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    expect(same, "split-half over the clean ring == stored form, bitwise", c.rows, c.anchor, G);
    expect(ring_after == ck, "split-half leaves the ring untouched", c.rows, c.anchor, G);
    std::printf("split-half device case rows=%u group=%u anchor=%u window=%u row_window=%u bitwise=%u\n", c.rows, G,
                c.anchor, c.window, RowWindow ? 1U : 0U, same ? 1U : 0U);
    for (void* p : {static_cast<void*>(q), static_cast<void*>(k), static_cast<void*>(v), static_cast<void*>(clean_k),
                    static_cast<void*>(clean_v), static_cast<void*>(staged_k), static_cast<void*>(staged_v),
                    static_cast<void*>(zero), static_cast<void*>(failure), static_cast<void*>(out_stored),
                    static_cast<void*>(out_half), static_cast<void*>(ws)})
        (void)hipFree(p);
}

// Group 8 (16 query heads over 2 KV heads): the half tile holds four 16-row WMMA tiles.
struct Policy8 : strix::attn_core::dense::PreparedBf16Policy<kDim, 8U, false, false, 1U, 16U, true, false, true> {
    static constexpr float kScaleLog2 = ::kScaleLog2;
};
struct PolicyBlock8 : strix::attn_core::dense::PreparedBf16Policy<kDim, 8U, false, false, 1U, 16U, true, false, false> {
    static constexpr float kScaleLog2 = ::kScaleLog2;
};

void device_cases() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {
        std::printf("no HIP device: device cases skipped\n");
        return;
    }
    for (const auto& c : kCases) {
        const auto d = make_data(c);
        std::vector<float> want(d.q.size());
        skw::host_reference(host_problem(c, d, want.data()));
        const auto first = c.row_window ? run_device<Policy, true>(c, d, false) : run_device<PolicyBlock, false>(c, d, false);
        const auto again = c.row_window ? run_device<Policy, true>(c, d, false) : run_device<PolicyBlock, false>(c, d, false);
        const auto replay = c.row_window ? run_device<Policy, true>(c, d, true) : run_device<PolicyBlock, false>(c, d, true);
        const auto incumbent = c.row_window ? run_incumbent<Policy>(c, d) : run_incumbent<PolicyBlock>(c, d);
        double worst = 0.0, vs_incumbent = 0.0;
        bool same = true, same_replay = true;
        for (std::size_t i = 0; i < want.size(); ++i) {
            worst = std::fmax(worst, std::fabs(static_cast<double>(first[i]) - want[i]));
            vs_incumbent = std::fmax(vs_incumbent, std::fabs(static_cast<double>(first[i]) - incumbent[i]));
            same = same && std::memcmp(&first[i], &again[i], 4U) == 0;
            same_replay = same_replay && std::memcmp(&first[i], &replay[i], 4U) == 0;
        }
        expect(worst < 1e-4, "device vs host statement", c.rows, c.anchor, c.window);
        expect(same, "device run-to-run bitwise", c.rows, c.anchor);
        expect(vs_incumbent < 2e-2, "device vs incumbent drafter attention", c.rows, c.anchor, c.window);
        expect(same_replay, "device anchor == host anchor bitwise", c.rows, c.anchor);
        std::printf("device case rows=%u anchor=%u window=%u row_window=%u max_abs_vs_host=%.3g "
                    "vs_incumbent=%.3g rerun=%u bitwise_device_anchor=%u\n", c.rows, c.anchor, c.window,
                    c.row_window ? 1U : 0U, worst, vs_incumbent, same ? 1U : 0U, same_replay ? 1U : 0U);
    }
    // C8: eight lanes, ring wrap (anchors past several wraps, window + rows == slots), both mask forms.
    const unsigned c8[] = {0U, 5U, 1017U, 1500U, 2079U, 3001U, 5191U, 9001U};
    lane_case<PolicyBlock, false>(8U, 2U, 1032U, 1040U, c8, false);
    lane_case<Policy, true>(8U, 1U, 1032U, 1040U, c8, true);
    const unsigned c3[] = {777U, 778U, 4095U};
    lane_case<Policy, true>(5U, 2U, 512U, 528U, c3, false);
    lane_case<Policy, true>(16U, 2U, 1024U, 1040U, c3, true);
    // Split-half (dynamic B in {4, 8, 16} and ragged rows), groups 4 and 8, both mask forms.
    for (const auto& c : kCases) {
        if (c.row_window) half_case<Policy, Policy, true>(c);
        else half_case<PolicyBlock, PolicyBlock, false>(c);
    }
    const Case g8[] = {{16U, 2U, 7777U, 2047U, 2064U, false}, {16U, 2U, 3119U, 2048U, 2064U, true},
                       {8U, 2U, 1500U, 2047U, 2064U, false},  {4U, 2U, 3333U, 2047U, 2064U, false},
                       {16U, 1U, 5U, 1024U, 1040U, true},     {13U, 2U, 0U, 1024U, 1040U, false}};
    for (const auto& c : g8) {
        if (c.row_window) half_case<Policy8, Policy8, true>(c);
        else half_case<PolicyBlock8, PolicyBlock8, false>(c);
    }
}
#endif

}  // namespace

int main() {
    layout_cases();
    reference_cases();
#if defined(__HIPCC__)
    device_cases();
#endif
    if (failures) {
        std::fprintf(stderr, "split_kv_window_decode_tests: %d failures\n", failures);
        return 1;
    }
    std::printf("split_kv_window_decode_tests: PASS\n");
    return 0;
}
