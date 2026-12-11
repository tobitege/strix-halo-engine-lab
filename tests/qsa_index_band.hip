// Synthetic arithmetic/selection gate, not model qualification. Standalone:
// amdclang++ -O3 -std=gnu++20 --offload-arch=gfx1151 -Iinclude -Isrc -fno-fast-math
// -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt -fdenormal-fp-math=ieee
// -x hip tests/qsa_index_band.hip -o qsa_index_band
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "qsa_flash_prod.inc"
#include <bit>
#include <array>
namespace strix { namespace {
#include "../src/hip_qsa_stage_score.inc"
} }
using namespace strix;
namespace {
void check(hipError_t e) { if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
void require(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }
template <class T> struct Device {
    T* p = nullptr;
    std::size_t n;
    explicit Device(std::size_t count) : n(count) { check(hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(T))); }
    ~Device() { if (p) (void)hipFree(p); }
    Device(const Device&) = delete;
    void put(const std::vector<T>& v) { require(v.size() == n, "upload size"); check(hipMemcpy(p, v.data(), n * sizeof(T), hipMemcpyHostToDevice)); }
    std::vector<T> get() const { std::vector<T> v(n); check(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost)); return v; }
};
float bf(float x) {
    auto u = std::bit_cast<unsigned>(x);
    u = (u + 0x7fffU + ((u >> 16U) & 1U)) & 0xffff0000U;
    return std::bit_cast<float>(u);
}
template <unsigned Rows, class Key>
void pooled_decode_tile() {
    constexpr unsigned blocks = 8195U, dim = 128U, heads = 4U, stride = blocks + 8U, reps = 8U;
    constexpr unsigned waves = (Rows / (Rows < 4U ? Rows : 4U)) * ((blocks + 31U) / 32U);
    constexpr float poison = std::bit_cast<float>(0x7fc12345U);
    std::vector<Key> hk(std::size_t{blocks} * dim);
    std::vector<float> hq(Rows * dim * heads);
    for (unsigned i = 0; i < hk.size(); ++i) {
        const float x = bf(static_cast<float>(static_cast<int>((i * 77623U) % 1021U) - 512) / 1024.0F);
        if constexpr (std::is_same_v<Key, float>) hk[i] = x;
        else hk[i] = static_cast<std::uint16_t>(std::bit_cast<unsigned>(x) >> 16U);
    }
    for (unsigned i = 0; i < hq.size(); ++i)
        hq[i] = static_cast<float>(static_cast<int>((i * 24419U) % 521U) - 260) / 1024.0F;
    Device<Key> keys(hk.size()); keys.put(hk);
    Device<float> query(hq.size()); query.put(hq);
    Device<float> scores(std::size_t{Rows} * stride), maxima((blocks + 3U) / 4U + 4U);
    QsaRowsScoreViews<Rows> views{};
    for (unsigned row = 0; row < Rows; ++row) {
        views.index_query[row] = query.p + row * dim * heads;
        views.block_scores[row] = scores.p + row * stride;
        // Empty rows, a partial final group, and an entirely empty last CTA on verify.
        views.blocks[row] = Rows == 1U ? blocks : row == 0U ? 0U : blocks - 32U - (Rows - 1U - row) * 7U;
    }
    const auto clear = [&] {
        scores.put(std::vector<float>(scores.n, poison));
        maxima.put(std::vector<float>(maxima.n, poison));
    };
    const auto launch = [&](bool tiled) {
        if (tiled) {
            require(launch_qsa_decode_score_tile(views, keys.p, blocks, dim, nullptr, Rows == 1U ? maxima.p : nullptr),
                    "pooled decode tile exceeds a kernel budget");
        } else if constexpr (Rows == 1U) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(block_score_pooled_decode_maxima_kernel<Key>),
                dim3((waves + 7U) / 8U), dim3(256), 0, nullptr, views, keys.p, blocks, dim, maxima.p);
        } else {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(block_score_pooled_rows_kernel<Rows, 4U, Key>),
                dim3((waves + 7U) / 8U), dim3(256), 0, nullptr, views, keys.p, blocks, dim);
        }
        check(hipGetLastError());
    };
    clear(); launch(false);
    const auto expected = scores.get(), expected_maxima = maxima.get();
    clear(); launch(true);
    const auto actual = scores.get(), actual_maxima = maxima.get();
    require(std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)) == 0 &&
            std::memcmp(expected_maxima.data(), actual_maxima.data(), expected_maxima.size() * sizeof(float)) == 0,
            "pooled decode score/maxima canary or value bytes");
    hipEvent_t start{}, end{};
    check(hipEventCreate(&start)); check(hipEventCreate(&end));
    const auto time = [&](bool tiled) {
        check(hipEventRecord(start, nullptr));
        for (unsigned i = 0; i < reps; ++i) launch(tiled);
        check(hipEventRecord(end, nullptr)); check(hipEventSynchronize(end));
        float ms = 0.0F;
        check(hipEventElapsedTime(&ms, start, end));
        return static_cast<double>(ms) * 1000.0 / reps;
    };
    const auto a0 = time(false), b0 = time(true), b1 = time(true), a1 = time(false);
    check(hipEventDestroy(start)); check(hipEventDestroy(end));
    std::printf("PASS pooled decode Rows=%u packed=%u blocks=%u base_us=%.3f,%.3f candidate_us=%.3f,%.3f\n",
        Rows, unsigned{std::is_same_v<Key, std::uint16_t>}, blocks, a0, a1, b0, b1);
}

template <unsigned Rows, bool Batch>
void run(unsigned blocks, unsigned topk, bool packed, unsigned edge, bool preserve, bool double_buffer = false) {
    constexpr unsigned groups = Batch ? 2U : 1U, rows = groups * Rows, dim = 128U, heads = 4U;
    constexpr unsigned guard = 8U, poison = 0x4e123456U;
    const unsigned stride = blocks + guard, ms = (blocks + 3U) / 4U + guard, ss = topk * 4U + 3U + guard;
    std::uint64_t seed = 17U;
    const auto sample = [&] {
        seed ^= seed << 13U; seed ^= seed >> 7U; seed ^= seed << 17U;
        return bf(static_cast<float>(static_cast<int>(seed % 4097U) - 2048) * 0.0009765625F);
    };
    std::vector<float> hk(std::size_t{blocks} * dim), hq(std::size_t{rows} * heads * dim);
    for (auto& x : hk) x = edge == 1U ? 0.0F : sample();
    for (auto& x : hq) x = sample();
    // Repeated keys, zero queries and subnormal query elements exercise ties and
    // the separate tree. Row visibility and group score prefixes differ at tails.
    for (unsigned b = 1U; b < blocks; b += 127U) std::copy_n(hk.data(), dim, hk.data() + std::size_t{b} * dim);
    std::fill_n(hq.data() + heads * dim, heads * dim, 0.0F);
    hq[2U * heads * dim] = 0x1p-127F;
    if (edge == 2U) hq[3U * heads * dim] = 65536.0F;
    if (edge == 3U) hk[(std::size_t{blocks} - 1U) * dim] = INFINITY;
    Device<float> keys(hk.size()), query(hq.size()), norms(blocks), bound(1U);
    keys.put(hk); query.put(hq);
    std::vector<std::uint16_t> hp(hk.size());
    for (std::size_t i = 0; i < hk.size(); ++i) hp[i] = static_cast<std::uint16_t>(std::bit_cast<unsigned>(hk[i]) >> 16U);
    Device<std::uint16_t> pk(hp.size()); pk.put(hp);
    Device<uint2> ranges(blocks);
    // Incremental range/norm publication must produce the same complete bound.
    const unsigned first = blocks / 2U;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(qsa_flash::key_range_kernel<>), dim3((first + 255U) / 256U), dim3(256), 0, nullptr,
        keys.p, 0U, first, ranges.p, nullptr, 0U, norms.p);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(qsa_flash::key_range_kernel<>), dim3((blocks - first + 255U) / 256U), dim3(256), 0, nullptr,
        keys.p, first, blocks - first, ranges.p, nullptr, 0U, norms.p);
    // The bound folds appended blocks into the previous one (qpf2k_band_reduce): [0, first) then [first, blocks) on
    // grids of 1 and 2 work-groups must give the bits of one pass over [0, blocks) on 3.
    Device<float> whole(1U);
    check(hipMemset(bound.p, 0, sizeof(float))); check(hipMemset(whole.p, 0, sizeof(float)));
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, qsa_flash::key_norm_max_kernel, dim3(1), dim3(1024), 0, nullptr, static_cast<const void*>(keys.p), false, 0U, first, bound.p);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, qsa_flash::key_norm_max_kernel, dim3(2), dim3(1024), 0, nullptr, static_cast<const void*>(keys.p), false, first, blocks, bound.p);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, qsa_flash::key_norm_max_kernel, dim3(3), dim3(1024), 0, nullptr, static_cast<const void*>(keys.p), false, 0U, blocks, whole.p);
    check(hipDeviceSynchronize());
    require(std::bit_cast<unsigned>(bound.get()[0]) == std::bit_cast<unsigned>(whole.get()[0]), "incremental key norm bound differs from one pass");
    using Group = qsa_flash::ScoreGroup<Rows>;
    std::array<Device<float>, 2> scores{Device<float>(std::size_t{rows} * stride), Device<float>(std::size_t{rows} * stride)};
    std::array<Device<float>, 2> maxima{Device<float>(std::size_t{rows} * ms), Device<float>(std::size_t{rows} * ms)};
    std::array<Device<unsigned>, 2> selected{Device<unsigned>(std::size_t{rows} * ss), Device<unsigned>(std::size_t{rows} * ss)};
    std::array<Device<Group>, 2> desc{Device<Group>(groups), Device<Group>(groups)};
    std::array<Device<qsa_flash::SelectRow>, 2> sr{Device<qsa_flash::SelectRow>(rows), Device<qsa_flash::SelectRow>(rows)};
    Device<qsa_flash::BandRow> bands(rows);
    Device<unsigned> stats(qsa_flash::kStats); stats.put(std::vector<unsigned>(qsa_flash::kStats, 0U));
    std::vector<qsa_flash::BandRow> hb(rows);
    std::array<std::vector<Group>, 2> hg;
    const void* operand = packed ? static_cast<const void*>(pk.p) : keys.p;
    for (unsigned arm = 0; arm < 2U; ++arm) {
        scores[arm].put(std::vector<float>(scores[arm].n, std::bit_cast<float>(poison)));
        maxima[arm].put(std::vector<float>(maxima[arm].n, std::bit_cast<float>(poison)));
        selected[arm].put(std::vector<unsigned>(selected[arm].n, poison));
        hg[arm].resize(groups);
        std::vector<qsa_flash::SelectRow> hs(rows);
        for (unsigned g = 0; g < groups; ++g) {
            auto& sc = hg[arm][g];
            sc.blocks = blocks - (g + 1U == groups ? 0U : 37U);
            sc.maxima = maxima[arm].p + std::size_t{g * Rows} * ms; sc.maxima_stride = ms;
            for (unsigned r = 0; r < Rows; ++r) {
                const unsigned row = g * Rows + r, complete = r ? sc.blocks - (Rows - 1U - r) % 19U : topk;
                sc.views.index_query[r] = query.p + std::size_t{row} * heads * dim;
                sc.views.block_scores[r] = scores[arm].p + std::size_t{row} * stride;
                sc.views.blocks[r] = complete > topk ? complete : 0U;
                hs[row] = {sc.views.block_scores[r], selected[arm].p + std::size_t{row} * ss,
                    sc.maxima + std::size_t{r} * ms, complete * 4U + row % 4U, preserve ? 1U : 0U};
                hb[row] = {sc.views.index_query[r], operand, ranges.p, bound.p, sc.blocks, dim, packed};
                if (arm && !sc.views.blocks[r]) sc.views.index_query[r] = nullptr;
            }
        }
        desc[arm].put(hg[arm]); sr[arm].put(hs);
    }
    bands.put(hb);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(qsa_flash::score_kernel<Rows, 16U, 8U, false, false, true, 1U, true>),
        dim3(((blocks + 31U) / 32U + 7U) / 8U, Rows / 16U, groups), dim3(256), 0, nullptr,
        QsaRowsScoreViews<Rows>{}, keys.p, blocks, dim, nullptr, 0U, ranges.p, nullptr, desc[0].p);
    if constexpr (Batch) {
        // One descriptor per slice tests shared-core group addressing as well as
        // score tiles clipped to each descriptor's scored prefix.
        for (unsigned g = 0; g < groups; ++g)
            qpf2k_stage_score_launch(desc[1].p, operand, packed, ranges.p, dim, blocks, g, 1U, nullptr);
    } else {
        qsa_flash::launch_index_band<Rows, false>(hg[1][0].views, operand, packed, blocks, dim,
            maxima[1].p, ms, nullptr, 1U, nullptr);
    }
    check(hipGetLastError()); check(hipDeviceSynchronize());
    const auto exact = scores[0].get(), approximate = scores[1].get(), hm = maxima[1].get();
    if (double_buffer) {
        namespace idx = attn_core::idx;
        using P = qsa_flash::BandScorePolicy<Rows, Batch>;
        require(idx::wmma_use_double_buffer(true, blocks), "double buffer context bound");
        const auto split = idx::wmma_split((blocks + idx::kKeys - 1U) / idx::kKeys);
        const auto launches = [&](bool candidate) {
            for (unsigned g = 0; g < groups; ++g) {
                const typename P::Args a{Batch ? QsaRowsScoreViews<Rows>{} : hg[1][g].views, operand, blocks, dim,
                    Batch ? 0U : ms, Batch ? nullptr : maxima[1].p, Batch ? desc[1].p + g : nullptr, packed};
                const auto row_groups = (Rows + 31U) / 32U;
                if (candidate) idx::launch<P, true>(a, split, row_groups, nullptr);
                else idx::launch<P>(a, split, row_groups, nullptr);
            }
            check(hipGetLastError());
        };
        scores[1].put(std::vector<float>(scores[1].n, std::bit_cast<float>(poison)));
        maxima[1].put(std::vector<float>(maxima[1].n, std::bit_cast<float>(poison)));
        launches(false);
        const auto serial = scores[1].get(), serial_maxima = maxima[1].get();
        require(std::memcmp(serial.data(), approximate.data(), serial.size() * sizeof(float)) == 0 &&
                std::memcmp(serial_maxima.data(), hm.data(), serial_maxima.size() * sizeof(float)) == 0,
                "double buffer materialized score/maxima bytes differ");
        // The fixture also drives the candidate explicitly. A declined kernel
        // is a qualification failure, even if the product route fell back.
        require(core::hip_tile_resources<idx::score_buffered_kernel<P>>("qsa-index-double-buffer-fixture", idx::kTileBytes),
                "double buffer exceeds a kernel budget");
        hipEvent_t begin{}, end{};
        check(hipEventCreate(&begin)); check(hipEventCreate(&end));
        const auto time = [&](bool candidate) {
            check(hipEventRecord(begin, nullptr));
            for (unsigned i = 0; i < 5U; ++i) launches(candidate);
            check(hipEventRecord(end, nullptr)); check(hipEventSynchronize(end));
            float ms_elapsed = 0.0F;
            check(hipEventElapsedTime(&ms_elapsed, begin, end));
            return static_cast<double>(ms_elapsed) * 200.0;
        };
        const auto a0 = time(false), b0 = time(true), b1 = time(true), a1 = time(false);
        check(hipEventDestroy(begin)); check(hipEventDestroy(end));
        scores[1].put(std::vector<float>(scores[1].n, std::bit_cast<float>(poison)));
        maxima[1].put(std::vector<float>(maxima[1].n, std::bit_cast<float>(poison)));
        launches(true);
        const auto timed_scores = scores[1].get(), timed_maxima = maxima[1].get();
        require(std::memcmp(timed_scores.data(), serial.data(), serial.size() * sizeof(float)) == 0 &&
                std::memcmp(timed_maxima.data(), serial_maxima.data(), serial_maxima.size() * sizeof(float)) == 0,
                "double buffer repeat changed score/maxima bytes");
        std::printf("PASS double buffer Rows=%u blocks=%u packed=%u base_us=%.3f,%.3f candidate_us=%.3f,%.3f\n",
            Rows, blocks, unsigned{packed}, a0, a1, b0, b1);
    }
    const float kn = bound.get()[0];
    for (unsigned row = 0; row < rows; ++row) {
        float error = 0.0F;
        bool safe = std::isfinite(kn);
        for (unsigned h = 0; h < heads; ++h) {
            double q2 = 0.0;
            for (unsigned d = 0; d < dim; ++d) {
                const float x = hq[(std::size_t{row} * heads + h) * dim + d];
                safe = safe && std::fabs(x) < attn_core::idx::kF16Safe;
                q2 += double{x} * double{x};
            }
            error += attn_core::idx::f16_dot_error(static_cast<float>(std::sqrt(q2)), kn);
        }
        const float delta = 1.01F * error / std::sqrt(float{dim});
        const unsigned n = hg[1][row / Rows].views.blocks[row % Rows];
        if (safe) for (unsigned b = 0; b < n; ++b) {
            const auto at = std::size_t{row} * stride + b;
            require(std::fabs(approximate[at] - exact[at]) <= delta, "f16 score error exceeds row bound");
        }
        for (unsigned b = n; b < stride; ++b)
            require(std::bit_cast<unsigned>(approximate[std::size_t{row} * stride + b]) == poison, "score tail overwrite");
        for (unsigned g = 0; g < ms; ++g) {
            const float m = hm[std::size_t{row} * ms + g];
            if (g * 4U >= n) require(std::bit_cast<unsigned>(m) == poison, "maxima tail overwrite");
            else {
                float want = -INFINITY;
                for (unsigned b = g * 4U; b < std::min(n, g * 4U + 4U); ++b) want = std::fmax(want, approximate[std::size_t{row} * stride + b]);
                require(m == want, "WMMA group maximum mapping");
            }
        }
    }
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, qsa_flash::select_batch_kernel, dim3(rows), dim3(kSelectThreads), 0, nullptr, sr[0].p, 4U, topk);
    if constexpr (Batch) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, qsa_flash::select_band_batch_kernel, dim3(rows), dim3(kSelectThreads), 0, nullptr, sr[1].p, bands.p, 4U, topk);
    } else {
        QsaRowsSelectViews<Rows> v{}; v.preserve_scores = preserve;
        for (unsigned r = 0; r < Rows; ++r) {
            v.block_scores[r] = hg[1][0].views.block_scores[r];
            v.selected[r] = selected[1].p + std::size_t{r} * ss;
            const unsigned complete = r ? blocks - (Rows - 1U - r) % 19U : topk;
            v.visible[r] = complete * 4U + r % 4U;
        }
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(qsa_flash::select_band_kernel<Rows, true>), dim3(Rows), dim3(kSelectThreads), 0, nullptr,
            v, hg[1][0].views, maxima[1].p, ms, 4U, topk, hb[0], stats.p);
    }
    check(hipGetLastError()); check(hipDeviceSynchronize());
    if constexpr (!Batch) if (blocks > 4U * topk && edge != 3U)
        require(stats.get()[qsa_flash::kBandSize] != 0U, "band refinement path was not exercised");
    const auto want = selected[0].get(), got = selected[1].get();
    const auto post = scores[1].get();
    require(want == got, "band selected tokens/ties/tails/canaries differ from exact");
    for (unsigned row = 0; row < rows; ++row) {
        const unsigned n = hg[1][row / Rows].views.blocks[row % Rows];
        for (unsigned j = 0; n && j < topk; ++j) {
            const unsigned b = got[std::size_t{row} * ss + j * 4U] / 4U;
            const auto at = std::size_t{row} * stride + b;
            require(preserve ? std::bit_cast<unsigned>(post[at]) == std::bit_cast<unsigned>(exact[at]) : post[at] == -INFINITY,
                "selected score preservation/-inf write differs");
        }
    }
    const auto counters = stats.get();
    std::printf("PASS band Rows=%u batch=%u blocks=%u topk=%u packed=%u edge=%u preserve=%u band=%u cut=%u\n",
        Rows, unsigned{Batch}, blocks, topk, unsigned{packed}, edge, unsigned{preserve},
        counters[qsa_flash::kBandSize], counters[qsa_flash::kBandCut]);
}

// No-model bench (--bench BLOCKS GROUPS): the production stage-batch routes of one call, groups x 64 rows that all see
// BLOCKS complete blocks, packed BF16 keys. exact = qpf2k_stage_score_launch without the band + select_batch_kernel;
// band = the same launch with the band (double buffer per STRIX_QSA_INDEX_DOUBLE_BUFFER) + select_band_batch_kernel;
// bound = one full-prefix key_norm_max_kernel grid pass (the band route now runs one per prefill part plus appends). The selected
// tokens of both arms must be equal. Timing order A B B A, median-free mean of 3 repetitions each.
void bench(unsigned blocks, unsigned groups, unsigned topk) {
    constexpr unsigned Rows = 64U, dim = 128U, heads = 4U;
    const unsigned rows = Rows * groups, stride = blocks, ms = (blocks + 3U) / 4U, ss = topk * 4U + 3U;
    std::uint64_t seed = 29U;
    const auto sample = [&] {
        seed ^= seed << 13U; seed ^= seed >> 7U; seed ^= seed << 17U;
        return bf(static_cast<float>(static_cast<int>(seed % 4097U) - 2048) * 0.0009765625F);
    };
    std::vector<float> hk(std::size_t{blocks} * dim), hq(std::size_t{rows} * heads * dim);
    for (auto& x : hk) x = sample();
    for (auto& x : hq) x = sample();
    std::vector<std::uint16_t> hp(hk.size());
    for (std::size_t i = 0; i < hk.size(); ++i) hp[i] = static_cast<std::uint16_t>(std::bit_cast<unsigned>(hk[i]) >> 16U);
    Device<std::uint16_t> pk(hp.size()); pk.put(hp);
    Device<float> query(hq.size()), norms(blocks), bound(1U);
    query.put(hq);
    Device<uint2> ranges(blocks);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(qsa_flash::key_range_kernel<false, std::uint16_t>), dim3((blocks + 255U) / 256U),
        dim3(256), 0, nullptr, pk.p, 0U, blocks, ranges.p, nullptr, 0U, norms.p);
    check(hipMemset(bound.p, 0, sizeof(float)));
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, qsa_flash::key_norm_max_kernel, dim3(1), dim3(1024), 0, nullptr, static_cast<const void*>(pk.p), true, 0U, blocks, bound.p);
    using Group = qsa_flash::ScoreGroup<Rows>;
    std::array<Device<float>, 2> scores{Device<float>(std::size_t{rows} * stride), Device<float>(std::size_t{rows} * stride)};
    std::array<Device<float>, 2> maxima{Device<float>(std::size_t{rows} * ms), Device<float>(std::size_t{rows} * ms)};
    std::array<Device<unsigned>, 2> selected{Device<unsigned>(std::size_t{rows} * ss), Device<unsigned>(std::size_t{rows} * ss)};
    std::array<Device<Group>, 2> desc{Device<Group>(groups), Device<Group>(groups)};
    std::array<Device<qsa_flash::SelectRow>, 2> sr{Device<qsa_flash::SelectRow>(rows), Device<qsa_flash::SelectRow>(rows)};
    Device<qsa_flash::BandRow> bands(rows);
    std::vector<qsa_flash::BandRow> hb(rows);
    for (unsigned arm = 0; arm < 2U; ++arm) {
        std::vector<Group> hg(groups);
        std::vector<qsa_flash::SelectRow> hs(rows);
        for (unsigned g = 0; g < groups; ++g) {
            auto& sc = hg[g];
            sc.blocks = blocks; sc.maxima = maxima[arm].p + std::size_t{g} * Rows * ms; sc.maxima_stride = ms;
            for (unsigned r = 0; r < Rows; ++r) {
                const unsigned row = g * Rows + r;
                sc.views.index_query[r] = query.p + std::size_t{row} * heads * dim;
                sc.views.block_scores[r] = scores[arm].p + std::size_t{row} * stride;
                sc.views.blocks[r] = blocks;
                hs[row] = {sc.views.block_scores[r], selected[arm].p + std::size_t{row} * ss, sc.maxima + std::size_t{r} * ms,
                    blocks * 4U, 0U};
                hb[row] = {sc.views.index_query[r], pk.p, ranges.p, bound.p, blocks, dim, true};
            }
        }
        desc[arm].put(hg); sr[arm].put(hs);
    }
    bands.put(hb);
    const auto launch = [&](unsigned arm) {
        qpf2k_stage_score_launch(desc[arm].p, pk.p, true, ranges.p, dim, blocks, 0U, groups, nullptr, arm == 1U);
        if (arm == 0U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, qsa_flash::select_batch_kernel, dim3(rows), dim3(kSelectThreads), 0, nullptr, sr[0].p, 4U, topk);
        else if (arm == 1U) STRIX_HIP_LAUNCH_GGL(Rdna3Layout, qsa_flash::select_band_batch_kernel, dim3(rows), dim3(kSelectThreads), 0, nullptr, sr[1].p, bands.p, 4U, topk);
        check(hipGetLastError());
    };
    launch(0U); launch(1U); check(hipDeviceSynchronize());
    require(selected[0].get() == selected[1].get(), "bench: band selected tokens differ from exact");
    hipEvent_t start{}, end{};
    check(hipEventCreate(&start)); check(hipEventCreate(&end));
    const auto time = [&](auto&& body) {
        check(hipEventRecord(start, nullptr));
        for (unsigned i = 0; i < 3U; ++i) body();
        check(hipEventRecord(end, nullptr)); check(hipEventSynchronize(end));
        float elapsed = 0.0F;
        check(hipEventElapsedTime(&elapsed, start, end));
        return static_cast<double>(elapsed) * 1000.0 / 3.0;
    };
    const auto norm = [&] {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, qsa_flash::key_norm_max_kernel, dim3(std::min(64U, (blocks + 1023U) / 1024U)), dim3(1024), 0, nullptr,
            static_cast<const void*>(pk.p), true, 0U, blocks, bound.p);
    };
    const auto a0 = time([&] { launch(0U); }), b0 = time([&] { launch(1U); }), b1 = time([&] { launch(1U); }), a1 = time([&] { launch(0U); });
    const auto n0 = time(norm);
    check(hipEventDestroy(start)); check(hipEventDestroy(end));
    require(selected[0].get() == selected[1].get(), "bench: repeated band selection differs from exact");
    std::printf("BENCH blocks=%u rows=%u topk=%u exact_us=%.1f,%.1f band_us=%.1f,%.1f bound_us=%.1f double_buffer=%u\n",
        blocks, rows, topk, a0, a1, b0, b1, n0, unsigned{attn_core::idx::wmma_use_double_buffer(
            strix::envcfg::flag("STRIX_QSA_INDEX_DOUBLE_BUFFER", false), blocks)});
}
} // namespace
int main(int argc, char** argv) try {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || !count) return 77;
    if (argc == 2 && std::string_view(argv[1]) == "--decode") {
        require(qsa_decode_score_tile_enabled(), "enable STRIX_QSA_DECODE_SCORE_TILE for qualification");
        pooled_decode_tile<1U, std::uint16_t>();
        pooled_decode_tile<8U, std::uint16_t>();
        pooled_decode_tile<8U, float>();
        return 0;
    }
    if (!qsa_flash::index_band()) return 77;
    if (argc == 2 && std::string_view(argv[1]) == "--long") {
        run<16U, false>(32768U, 384U, false, 0U, true, true);
        run<64U, true>(32771U, 512U, true, 0U, false, true);
        return 0;
    }
    if (argc == 4 && std::string_view(argv[1]) == "--bench") {
        bench(static_cast<unsigned>(std::stoul(argv[2])), static_cast<unsigned>(std::stoul(argv[3])), 512U);
        return 0;
    }
    require(argc == 1, "usage: index band fixture [--long|--decode|--bench BLOCKS GROUPS]");
    for (bool packed : {false, true}) for (bool preserve : {false, true}) {
        run<16U, false>(4099U, 384U, packed, 0U, preserve);
        run<32U, false>(4099U, 512U, packed, 0U, preserve);
        run<64U, true>(4099U, 384U, packed, 0U, preserve);
        run<64U, true>(8193U, 512U, packed, 1U, preserve); // capacity overflow
        run<16U, false>(1537U, 512U, packed, 0U, preserve); // fewer group maxima
        run<16U, false>(4099U, 384U, packed, 2U, preserve); // unsafe query
        run<64U, true>(4099U, 512U, packed, 3U, preserve); // unsafe key in final tile
    }
    return 0;
} catch (const std::exception& e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
