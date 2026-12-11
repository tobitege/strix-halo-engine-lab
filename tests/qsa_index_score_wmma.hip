// Standalone index scorer/selector diagnostic; no model or full engine linkage.
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/qsa_threshold_plan.hpp"
#include "strix/qsa_index_score_form.hpp"
#include "qsa_flash_prod.inc"
#include "qsa_index_score_fixture.hpp"
#include <array>
#include <cstring>
#include <iostream>
#include <iomanip>
#include "row_fixture_stride.hpp"
namespace strix { namespace {
#include "../src/attn_core/sparse_block_indexer_wmma.hpp"
#include "../src/attn_core/qsa_threshold_select.hpp"
#include "../src/hip_qsa_stage_score.inc"
} }

namespace {
using namespace strix;
using namespace index_fixture;
void check(hipError_t e) { if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
template <class T> struct Device {
    T* p = nullptr;
    std::size_t n;
    explicit Device(std::size_t size) : n(size) { check(hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(T))); }
    ~Device() { if (p) (void)hipFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void put(const std::vector<T>& h) { require(h.size() == n, "upload extent"); check(hipMemcpy(p, h.data(), n * sizeof(T), hipMemcpyHostToDevice)); }
    std::vector<T> get() const { std::vector<T> h(n); check(hipMemcpy(h.data(), p, n * sizeof(T), hipMemcpyDeviceToHost)); return h; }
};
constexpr unsigned T = 16384U, Guard = 16U;
constexpr std::uint32_t Poison = 0x4e123456U;
template <unsigned Rows> void tails() {
    constexpr unsigned blocks = 67U, stride = blocks + Guard;
    Device<float> keys(blocks * dim), query(Rows * heads * dim), maxima(Rows * 32U);
    Device<std::uint16_t> packed(keys.n);
    Device<uint2> ranges(blocks), packed_ranges(blocks);
    Device<float> norms(blocks), packed_norms(blocks);
    std::vector<float> hk(keys.n), hq(query.n);
    std::vector<std::uint16_t> hp(keys.n);
    for (unsigned i = 0U; i < hk.size(); ++i) { hk[i] = sample(i + 7U); hp[i] = static_cast<std::uint16_t>(std::bit_cast<unsigned>(hk[i]) >> 16U); }
    for (unsigned i = 0U; i < hq.size(); ++i) hq[i] = sample(i + 977U);
    keys.put(hk); packed.put(hp); query.put(hq);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(qsa_flash::key_range_kernel<>),
        dim3(1), dim3(256), 0, nullptr, keys.p, 0U, blocks, ranges.p, nullptr, 0U, norms.p);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(qsa_flash::key_range_kernel<false, std::uint16_t>),
        dim3(1), dim3(256), 0, nullptr, packed.p, 0U, blocks, packed_ranges.p, nullptr, 0U, packed_norms.p);
    check(hipGetLastError()); check(hipDeviceSynchronize());
    const auto full_ranges = ranges.get(), compact_ranges = packed_ranges.get();
    const auto full_norms = norms.get(), compact_norms = packed_norms.get();
    require(std::memcmp(full_ranges.data(), compact_ranges.data(), blocks * sizeof(uint2)) == 0, "packed key-range bits");
    require(std::memcmp(full_norms.data(), compact_norms.data(), blocks * sizeof(float)) == 0, "packed key-norm bits");
    std::vector<float> reference, wmma_reference;
    for (unsigned arm = 0U; arm < 4U; ++arm) {
        Device<float> out(Rows * stride);
        out.put(std::vector<float>(out.n, std::bit_cast<float>(Poison)));
        QsaRowsScoreViews<Rows> v{};
        for (unsigned r = 0U; r < Rows; ++r) {
            v.index_query[r] = query.p + r * heads * dim;
            v.block_scores[r] = out.p + r * stride;
            v.blocks[r] = r ? 51U + r % 17U : 0U;
        }
        if (!arm)
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(qsa_flash::score_kernel<Rows, 16U, 8U>), dim3(1, Rows / 16U),
                dim3(256), 0, nullptr, v, keys.p, blocks, dim, maxima.p, 32U, ranges.p);
        else if (arm == 3U)
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout,
                HIP_KERNEL_NAME(qsa_flash::score_kernel<Rows, 16U, 8U, false, false, true, 1U, false, true>),
                dim3(1, Rows / 16U), dim3(256), 0, nullptr, v, packed.p, blocks, dim, maxima.p, 32U, packed_ranges.p);
        else {
            v.index_query[0] = nullptr; // skipped query must not be consumed
            qsa_flash::launch_index_score_wmma<Rows, false>(v, arm == 2U ? static_cast<const void*>(packed.p) : keys.p,
                arm == 2U, blocks, maxima.p, 32U, nullptr, 1U, nullptr);
        }
        check(hipGetLastError()); check(hipDeviceSynchronize());
        const auto got = out.get();
        if (!arm) reference = got;
        if (arm == 1U) wmma_reference = got;
        if (arm == 2U || arm == 3U) {
            const auto& want = arm == 2U ? wmma_reference : reference;
            require(std::memcmp(want.data(), got.data(), out.n * sizeof(float)) == 0, "packed score bytes and guards");
        }
        if (arm == 1U || arm == 2U) for (unsigned r = 0U; r < Rows; ++r) for (unsigned b = 0U; b < stride; ++b) {
            const auto at = r * stride + b;
            if (b >= v.blocks[r]) require(std::bit_cast<unsigned>(got[at]) == Poison, "small-tail guard");
            else require(std::fabs(got[at] - reference[at]) < 1e-3F, "single-group score mismatch");
        }
    }
    // Forms (strix/qsa_index_score_form.hpp): a schedule keeps the bits of its accumulate form, guards and maxima
    // included; chained is its own identity (deterministic, schedule-independent, close to K16-sum).
    using Form = qsa_flash::score_form::Form;
    using S = qsa_flash::score_form::Schedule;
    using A = qsa_flash::score_form::Accumulate;
    const auto form_arm = [&](Form form, bool use_packed) {
        Device<float> out(Rows * stride), fm(Rows * 32U);
        out.put(std::vector<float>(out.n, std::bit_cast<float>(Poison)));
        fm.put(std::vector<float>(fm.n, std::bit_cast<float>(Poison)));
        QsaRowsScoreViews<Rows> v{};
        for (unsigned r = 0U; r < Rows; ++r) {
            v.index_query[r] = r ? query.p + r * heads * dim : nullptr; // row 0 is a skipped dense row
            v.block_scores[r] = out.p + r * stride;
            v.blocks[r] = r ? 51U + r % 17U : 0U;
        }
        qsa_flash::launch_index_score_wmma<Rows, false>(v, use_packed ? static_cast<const void*>(packed.p) : keys.p,
            use_packed, blocks, fm.p, 32U, nullptr, 1U, nullptr, form);
        check(hipGetLastError()); check(hipDeviceSynchronize());
        auto all = out.get();
        const auto m = fm.get();
        all.insert(all.end(), m.begin(), m.end());
        return all;
    };
    const auto same_bits = [](const std::vector<float>& x, const std::vector<float>& y) {
        return x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0;
    };
    for (const bool use_packed : {false, true}) {
        const auto k16 = form_arm(Form{S::single, A::k16_sum}, use_packed);
        require(std::memcmp(k16.data(), wmma_reference.data(), Rows * stride * sizeof(float)) == 0, "form-arm K16 reference");
        require(same_bits(form_arm(Form{S::paired, A::k16_sum}, use_packed), k16), "paired schedule changed idxscore16 bits");
        const auto chained = form_arm(Form{S::single, A::chained}, use_packed);
        require(same_bits(form_arm(Form{S::single, A::chained}, use_packed), chained), "chained nondeterminism");
        require(same_bits(form_arm(Form{S::paired, A::chained}, use_packed), chained), "paired schedule changed idxscore16c bits");
        for (unsigned r = 0U; r < Rows; ++r) for (unsigned b = 0U; b < stride; ++b) {
            const auto at = r * stride + b;
            const unsigned visible = r ? 51U + r % 17U : 0U;
            if (b >= visible) require(std::bit_cast<unsigned>(chained[at]) == Poison, "chained small-tail guard");
            else require(std::fabs(chained[at] - k16[at]) < 1e-3F * (1.0F + std::fabs(k16[at])), "chained score bound");
        }
    }
    std::cout << "INDEX_TAIL_PASS rows=" << Rows << " blocks=67 packed_and_fp32_keys=1 skipped_query=1"
              << " paired=idxscore16-bits chained=idxscore16c-deterministic\n";
}
void run(unsigned position, bool timing, bool packed) {
    const unsigned blocks = (position + T) / ratio, tight_stride = blocks + Guard;
    const unsigned stride = static_cast<unsigned>(fixture_row_stride_bytes(tight_stride * 4ULL) / 4U);
    std::cout << "INDEX_ROWS P=" << position << " T=" << T << " tight_bytes=" << tight_stride * 4U << " stride_bytes=" << stride * 4U << '\n';
    const unsigned max_stride = (blocks + 3U) / 4U + Guard, selected_stride = budget + 3U + Guard;
    const std::size_t elements = static_cast<std::size_t>(T) * stride;
    Device<float> keys(static_cast<std::size_t>(blocks) * dim), query(T * heads * dim);
    Device<std::uint16_t> packed_keys(keys.n);
    std::vector<float> hk(keys.n), hq(query.n);
    for (unsigned i = 0U; i < hk.size(); ++i) hk[i] = sample(i + 889U);
    // Repeated keys exercise score ties. Zero query rows exercise dense zero ties.
    for (unsigned b = 1U; b < blocks; b += 128U) std::copy_n(hk.data(), dim, hk.data() + b * dim);
    for (unsigned i = 0U; i < hq.size(); ++i) hq[i] = sample(i + 1234567U + position);
    for (unsigned r = 0U; r < T; r += 997U) std::fill_n(hq.data() + r * heads * dim, heads * dim, 0.0F);
    keys.put(hk); query.put(hq);
    std::vector<std::uint16_t> hp(keys.n);
    for (unsigned i = 0U; i < hp.size(); ++i) hp[i] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(hk[i]) >> 16U);
    packed_keys.put(hp);
    Device<uint2> ranges(blocks);
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, HIP_KERNEL_NAME(qsa_flash::key_range_kernel<>), dim3((blocks + 255U) / 256U),
        dim3(256), 0, nullptr, keys.p, 0U, blocks, ranges.p);
    check(hipGetLastError());
    std::array<Device<float>, 2> scores{Device<float>(elements), Device<float>(elements)};
    std::array<Device<float>, 2> maxima{Device<float>(static_cast<std::size_t>(T) * max_stride), Device<float>(static_cast<std::size_t>(T) * max_stride)};
    std::array<Device<unsigned>, 2> selected{Device<unsigned>(static_cast<std::size_t>(T) * selected_stride), Device<unsigned>(static_cast<std::size_t>(T) * selected_stride)};
    using Group = qsa_flash::ScoreGroup<64U>;
    std::array<Device<Group>, 2> descriptors{Device<Group>(T / 64U), Device<Group>(T / 64U)};
    std::array<Device<qsa_flash::SelectRow>, 2> selections{Device<qsa_flash::SelectRow>(T), Device<qsa_flash::SelectRow>(T)};
    for (unsigned arm = 0U; arm < 2U; ++arm) {
        std::vector<Group> groups(T / 64U);
        std::vector<qsa_flash::SelectRow> sr(T);
        std::vector<float> poison(elements, std::bit_cast<float>(Poison)); scores[arm].put(poison);
        poison.assign(maxima[arm].n, std::bit_cast<float>(Poison)); maxima[arm].put(poison);
        check(hipMemset(selected[arm].p, 0xa5, selected[arm].n * sizeof(unsigned)));
        for (unsigned r = 0U; r < T; ++r) {
            auto& g = groups[r / 64U]; const auto i = r % 64U;
            const unsigned complete = (position + r + 1U) / ratio;
            // The exact range prologue reads every row in an active group.
            // Only the candidate may use null for skipped dense queries.
            g.views.index_query[i] = query_for_arm(arm, complete, query.p + r * heads * dim);
            g.views.block_scores[i] = scores[arm].p + static_cast<std::size_t>(r) * stride;
            g.views.blocks[i] = complete > topk ? complete : 0U;
            g.blocks = std::max(g.blocks, g.views.blocks[i]);
            g.maxima = maxima[arm].p + static_cast<std::size_t>(r / 64U * 64U) * max_stride;
            g.maxima_stride = max_stride;
            sr[r] = {g.views.block_scores[i], selected[arm].p + static_cast<std::size_t>(r) * selected_stride,
                maxima[arm].p + static_cast<std::size_t>(r) * max_stride, position + r + 1U, 0U};
        }
        descriptors[arm].put(groups); selections[arm].put(sr);
    }
    const void* operand = packed ? static_cast<const void*>(packed_keys.p) : keys.p;
    const auto score = [&](unsigned arm) {
        if (arm == 0U) qpf2k_stage_score_launch(descriptors[arm].p, operand, packed, ranges.p, dim, blocks, 0U, T / 64U, nullptr, false);
        else qsa_flash::launch_index_score_wmma<64U, true>(QsaRowsScoreViews<64U>{}, operand, packed, blocks,
            nullptr, 0U, descriptors[arm].p, T / 64U, nullptr);
        check(hipGetLastError());
    };
    const auto select = [&](unsigned arm) {
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, qsa_flash::select_batch_kernel, dim3(T), dim3(kSelectThreads), 0, nullptr,
            selections[arm].p, ratio, topk);
        check(hipGetLastError());
    };
    score(0U); score(1U); check(hipDeviceSynchronize());
    auto a = scores[0].get(), b = scores[1].get();
    score(1U); score(1U); check(hipDeviceSynchronize());
    require(scores[1].get() == b, "candidate score nondeterminism");
    {
        // Batched 64-row route (two panels per CTA when paired): scores and maxima of every form against single.
        using Form = qsa_flash::score_form::Form;
        using S = qsa_flash::score_form::Schedule;
        using A = qsa_flash::score_form::Accumulate;
        const auto bm = maxima[1].get();
        const auto form_run = [&](Form form) {
            std::vector<float> poison(elements, std::bit_cast<float>(Poison)); scores[1].put(poison);
            poison.assign(maxima[1].n, std::bit_cast<float>(Poison)); maxima[1].put(poison);
            qsa_flash::launch_index_score_wmma<64U, true>(QsaRowsScoreViews<64U>{}, operand, packed, blocks,
                nullptr, 0U, descriptors[1].p, T / 64U, nullptr, form);
            check(hipGetLastError()); check(hipDeviceSynchronize());
            return std::pair{scores[1].get(), maxima[1].get()};
        };
        const auto bitwise = [](const std::vector<float>& x, const std::vector<float>& y) {
            return x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0;
        };
        const auto paired = form_run(Form{S::paired, A::k16_sum});
        require(bitwise(paired.first, b) && bitwise(paired.second, bm), "paired 64-row schedule changed idxscore16 bits");
        const auto chained = form_run(Form{S::single, A::chained});
        const auto chained_paired = form_run(Form{S::paired, A::chained});
        require(bitwise(chained.first, chained_paired.first) && bitwise(chained.second, chained_paired.second),
            "paired 64-row schedule changed idxscore16c bits");
        float chain_error = 0.0F;
        for (std::size_t i = 0U; i < b.size(); ++i) {
            if (std::bit_cast<unsigned>(b[i]) == Poison) {
                require(std::bit_cast<unsigned>(chained.first[i]) == Poison, "chained score canary overwritten");
                continue;
            }
            chain_error = std::max(chain_error, std::fabs(chained.first[i] - b[i]) / (1.0F + std::fabs(b[i])));
        }
        require(chain_error < 1e-3F, "chained 64-row score bound");
        std::cout << "INDEX_FORMS P=" << position << " packed=" << packed << " paired_k16=bitwise paired_chained=bitwise"
                  << " max_rel_chained_vs_k16=" << chain_error << '\n';
        // Restore the single K16 image the checks below read.
        std::vector<float> poison(elements, std::bit_cast<float>(Poison)); scores[1].put(poison);
        poison.assign(maxima[1].n, std::bit_cast<float>(Poison)); maxima[1].put(poison);
        score(1U); check(hipDeviceSynchronize());
        require(bitwise(scores[1].get(), b) && bitwise(maxima[1].get(), bm), "restored single image");
    }
    // Cover a 256-row CTA plus a partial CTA, from an interior descriptor
    // address. The shallow call straddles the dense/unscored prefix boundary.
    constexpr unsigned first_group = topk * ratio / 64U - 2U, tall_count = 5U;
    const auto short_maxima = maxima[1].get();
    struct ScoreSlice {
        float* device;
        const float* reference;
        std::size_t length;
    };
    const auto slice = [&](unsigned row_stride, float* device, const std::vector<float>& reference) {
        const auto offset = static_cast<std::size_t>(first_group) * 64U * row_stride;
        return ScoreSlice{device + offset, reference.data() + offset, static_cast<std::size_t>(tall_count) * 64U * row_stride};
    };
    const std::array slices{slice(stride, scores[1].p, b), slice(max_stride, maxima[1].p, short_maxima)};
    std::vector<float> tall_result(std::max(slices[0].length, slices[1].length), std::bit_cast<float>(Poison));
    for (const auto& image : slices)
        check(hipMemcpy(image.device, tall_result.data(), image.length * sizeof(float), hipMemcpyHostToDevice));
    qsa_flash::launch_index_score_wmma_tall(descriptors[1].p + first_group, tall_count, packed_keys.p, blocks, nullptr);
    check(hipGetLastError());
    check(hipDeviceSynchronize());
    for (const auto& image : slices) {
        check(hipMemcpy(tall_result.data(), image.device, image.length * sizeof(float), hipMemcpyDeviceToHost));
        require(std::memcmp(tall_result.data(), image.reference, image.length * sizeof(float)) == 0,
            "tall score/maxima differs from short WMMA or touched a canary");
    }
    SelectionChanges changes;
    float maximum = 0.0F, scale = 0.0F, oracle_error = 0.0F;
    std::array<std::vector<unsigned>, 2> want;
    for (auto& w : want) w.resize(static_cast<std::size_t>(T) * topk);
    for (unsigned r = 0U; r < T; ++r) {
        const unsigned complete = (position + r + 1U) / ratio, n = complete > topk ? complete : 0U;
        const auto at = static_cast<std::size_t>(r) * stride;
        for (unsigned j = 0U; j < stride; ++j) {
            if (j >= n) require(std::bit_cast<unsigned>(a[at + j]) == Poison && std::bit_cast<unsigned>(b[at + j]) == Poison, "score canary overwritten");
            else {
                require(std::isfinite(a[at + j]) && std::isfinite(b[at + j]), "nonfinite score");
                maximum = std::max(maximum, std::fabs(a[at + j] - b[at + j]));
                scale = std::max(scale, std::fabs(a[at + j]));
            }
        }
        // Independent sampled CPU trees/panels at both column ends and across K16.
        if (n && r % 257U == 0U) for (unsigned j : {0U, n / 2U, n - 1U}) {
            const auto* q = hq.data() + r * heads * dim; const auto* k = hk.data() + j * dim;
            require(std::fabs(fp32_score(q, k) - a[at + j]) < 1e-4F, "CPU FP32 oracle mismatch");
            oracle_error = std::max(oracle_error, std::fabs(panel_score(q, k) - b[at + j]));
        }
        auto x = selected_blocks(a.data() + at, complete), y = selected_blocks(b.data() + at, complete);
        changes.add(x, y);
        for (unsigned arm = 0U; arm < 2U; ++arm) {
            const auto& ids = arm ? y : x;
            std::copy(ids.begin(), ids.end(), want[arm].begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(r) * topk));
        }
    }
    require(maximum < 1e-3F * (1.0F + scale) && oracle_error < 1e-3F, "WMMA arithmetic/mapping sanity bound");
    // Validate every maxima value and untouched tail before the selector consumes it.
    for (unsigned arm = 0U; arm < 2U; ++arm) {
        const auto hm = maxima[arm].get(); const auto& raw = arm ? b : a;
        for (unsigned r = 0U; r < T; ++r) {
            const unsigned complete = (position + r + 1U) / ratio, n = complete > topk ? complete : 0U;
            for (unsigned g = 0U; g < max_stride; ++g) {
                const auto value = hm[static_cast<std::size_t>(r) * max_stride + g];
                if (g * 4U >= n) require(std::bit_cast<unsigned>(value) == Poison, "maxima canary overwritten");
                else {
                    float m = -INFINITY;
                    for (unsigned j = g * 4U; j < std::min(n, g * 4U + 4U); ++j) m = std::fmax(m, raw[static_cast<std::size_t>(r) * stride + j]);
                    require(value == m, "maxima mismatch");
                }
            }
        }
        select(arm); check(hipDeviceSynchronize());
        const auto got = selected[arm].get();
        for (unsigned r = 0U; r < T; ++r) {
            const unsigned visible = position + r + 1U, complete = visible / ratio;
            const unsigned count = std::min(complete, topk) * ratio + visible % ratio;
            for (unsigned j = 0U; j < selected_stride; ++j) {
                unsigned expected = 0xa5a5a5a5U;
                if (j < std::min(complete, topk) * ratio)
                    expected = want[arm][static_cast<std::size_t>(r) * topk + j / ratio] * ratio + j % ratio;
                else if (j < count) expected = complete * ratio + j - std::min(complete, topk) * ratio;
                require(got[static_cast<std::size_t>(r) * selected_stride + j] == expected, "selector set/tie/tail/canary mismatch");
            }
        }
    }
    std::cout << "INDEX_SCORE T=" << T << " P=" << position << " budget=" << budget << " packed=" << packed
        << " fp32_rows_per_cta=" << qsa_flash::score_rows(blocks)
        << " max_abs_score_diff=" << maximum << " max_panel_oracle_diff=" << oracle_error
        << " rows=" << changes.rows << " rows_with_selection_change=" << changes.changed
        << " mean_symmetric_difference_blocks=" << changes.mean() << " max_symmetric_difference_blocks=" << changes.maximum
        << " mean_symmetric_difference_tokens=" << ratio * changes.mean()
        << " max_symmetric_difference_tokens=" << ratio * changes.maximum << '\n';
    if (!timing) return;
    hipEvent_t begin{}, end{}; check(hipEventCreate(&begin)); check(hipEventCreate(&end));
    for (bool with_select : {false, true}) {
        // Two warmups of each arm, then four complete ABBA quartets.
        for (unsigned i = 0U; i < 2U; ++i) for (unsigned arm = 0U; arm < 2U; ++arm) { score(arm); if (with_select) select(arm); }
        check(hipDeviceSynchronize());
        std::array<std::vector<float>, 2> ms;
        for (unsigned pair = 0U; pair < 8U; ++pair) for (unsigned j = 0U; j < 2U; ++j) {
            const unsigned arm = (pair + j) % 2U;
            check(hipEventRecord(begin)); score(arm); if (with_select) select(arm);
            check(hipEventRecord(end)); check(hipEventSynchronize(end));
            float value = 0.0F; check(hipEventElapsedTime(&value, begin, end)); ms[arm].push_back(value);
            std::cout << "INDEX_PAIR P=" << position << " packed=" << packed << " select=" << with_select
                << " pair=" << pair << " order=" << j << " arm=" << arm << " ms=" << value << '\n';
        }
        std::cout << "INDEX_TIME P=" << position << " packed=" << packed << " select=" << with_select
            << " warmups=2 pairs=8 fp32_ms=" << median(ms[0]) << " wmma_ms=" << median(ms[1])
            << " saving_ms=" << median(ms[0]) - median(ms[1]) << '\n';
    }
    check(hipEventDestroy(begin)); check(hipEventDestroy(end));
}
void run_threshold(unsigned position, bool packed) {
    constexpr unsigned rows = 256U, group_rows = 64U, groups = rows / group_rows;
    const unsigned blocks = (position + rows) / ratio, max_stride = (blocks + 3U) / 4U;
    const unsigned selected_stride = budget + 3U + Guard;
    require(qsa_flash::threshold_plan::admitted((position + 1U) / ratio, topk) &&
        qsa_flash::threshold_plan::admitted(blocks, topk), "threshold position outside probe regime");
    Device<float> keys(static_cast<std::size_t>(blocks) * dim), query(rows * heads * dim);
    Device<std::uint16_t> packed_keys(keys.n);
    std::vector<float> hk(keys.n), hq(query.n);
    std::vector<std::uint16_t> hp(keys.n);
    for (unsigned i = 0U; i < hk.size(); ++i) {
        hk[i] = sample(i + 889U);
        hp[i] = static_cast<std::uint16_t>(std::bit_cast<unsigned>(hk[i]) >> 16U);
    }
    for (unsigned i = 0U; i < hq.size(); ++i) hq[i] = sample(i + 1234567U + position);
    keys.put(hk); packed_keys.put(hp);
    const void* operand = packed ? static_cast<const void*>(packed_keys.p) : keys.p;
    Device<float> scores(static_cast<std::size_t>(rows) * blocks), maxima(static_cast<std::size_t>(rows) * max_stride);
    Device<unsigned> output(static_cast<std::size_t>(rows) * selected_stride);
    using Group = qsa_flash::ScoreGroup<group_rows>;
    Device<Group> descriptors(groups);
    Device<qsa_flash::SelectRow> selections(rows);
    Device<qsa_flash::ThresholdScoreOutput> outputs(rows);
    Device<qsa_flash::ThresholdScoreState> states(rows);
    std::vector<Group> desc(groups);
    std::vector<qsa_flash::SelectRow> select_rows(rows);
    std::vector<qsa_flash::ThresholdScoreOutput> output_rows(rows);
    for (unsigned r = 0U; r < rows; ++r) {
        auto& g = desc[r / group_rows];
        const unsigned i = r % group_rows, visible = position + r + 1U;
        g.views.index_query[i] = query.p + r * heads * dim;
        g.views.block_scores[i] = scores.p + static_cast<std::size_t>(r) * blocks;
        g.views.blocks[i] = visible / ratio;
        g.blocks = std::max(g.blocks, g.views.blocks[i]);
        g.maxima = maxima.p + static_cast<std::size_t>(r / group_rows * group_rows) * max_stride;
        g.maxima_stride = max_stride;
        auto* const selected = output.p + static_cast<std::size_t>(r) * selected_stride;
        select_rows[r] = {g.views.block_scores[i], selected, g.maxima + i * max_stride, visible, 0U};
        output_rows[r] = {selected, visible};
    }
    descriptors.put(desc); selections.put(select_rows); outputs.put(output_rows);
    qsa_flash::score_form::Form form{};
    const auto run_arm = [&](bool threshold) {
        if (threshold) {
            qsa_flash::launch_index_score_threshold(descriptors.p, operand, packed, groups, blocks, states.p, outputs.p,
                ratio, topk, nullptr, form);
        } else {
            qsa_flash::launch_index_score_wmma<group_rows, true>({}, operand, packed, blocks, nullptr, 0U,
                descriptors.p, groups, nullptr, form);
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, qsa_flash::select_batch_kernel, dim3(rows), dim3(kSelectThreads), 0, nullptr,
                selections.p, ratio, topk);
        }
        check(hipGetLastError());
    };
    const auto check_identity = [&] {
        check(hipMemset(output.p, 0xa5, output.n * sizeof(unsigned)));
        run_arm(false); const auto want = output.get();
        check(hipMemset(output.p, 0xa5, output.n * sizeof(unsigned)));
        run_arm(true); const auto got = output.get();
        require(want == got, "threshold selected IDs or canary changed");
        const auto all_states = states.get();
        return static_cast<unsigned>(std::count_if(all_states.begin(), all_states.end(), [](const auto& state) {
            return qsa_flash::threshold_plan::accepted(state.count, topk);
        }));
    };
    std::vector<float> edge = hq;
    std::fill_n(edge.data(), heads * dim, 0.0F); // zero ties overflow the bounded list
    query.put(edge);
    const unsigned edge_accepted = check_identity();
    require(edge_accepted < rows && states.get().front().count > qsa_flash::threshold_plan::capacity,
        "overflow replay missing");
    query.put(hq);
    const unsigned accepted = check_identity();
    require(accepted > 0U, "no successful threshold row");
    // Every scorer form: the threshold route selects what the dense route of the same form selects.
    for (const auto f : {qsa_flash::score_form::resolve(false, true), qsa_flash::score_form::resolve(true, false),
             qsa_flash::score_form::resolve(true, true)}) {
        form = f;
        require(check_identity() > 0U, "no successful threshold row (form)");
    }
    form = {};
    std::cout << "QSA_THRESHOLD_IDENTITY PASS P=" << position << " packed=" << packed << " rows=" << rows
              << " accepted=" << accepted << " fallback=" << rows - accepted << " forced_overflow=1\n";
    hipEvent_t begin{}, end{};
    check(hipEventCreate(&begin)); check(hipEventCreate(&end));
    std::array<std::vector<float>, 2> ms;
    for (unsigned pair = 0U; pair < 8U; ++pair) {
        for (unsigned j = 0U; j < 2U; ++j) {
            const unsigned arm = (pair + j) % 2U;
            check(hipEventRecord(begin)); run_arm(arm != 0U); check(hipEventRecord(end)); check(hipEventSynchronize(end));
            float value = 0.0F;
            check(hipEventElapsedTime(&value, begin, end)); ms[arm].push_back(value);
        }
    }
    check(hipEventDestroy(begin)); check(hipEventDestroy(end));
    std::cout << "QSA_THRESHOLD_TIME P=" << position << " packed=" << packed << " pairs=8 panel_ms=" << median(ms[0])
              << " threshold_ms=" << median(ms[1]) << '\n';
}
// Mixed band (qsa-threshold-mixed-v1): one slice straddles the admission band. Admitted rows take the sampled
// threshold; the other rows (long rows below the band, and short rows whose complete blocks fit the budget) are
// rejected by the cut, scored densely by the fallback pass and selected exactly. Selected IDs and canaries must equal
// the dense route's for every row and scorer form.
void run_mixed(bool packed) {
    namespace plan = qsa_flash::threshold_plan;
    constexpr unsigned rows = 256U, group_rows = 64U, groups = rows / group_rows;
    const unsigned position = plan::minimum_blocks * ratio - 128U; // rows 0..126 below the band, 127.. above
    const unsigned blocks = (position + rows) / ratio, max_stride = (blocks + 3U) / 4U;
    const unsigned selected_stride = budget + 3U + Guard;
    const auto visible_of = [&](unsigned r) {
        return r % group_rows == 5U ? 1000U : r % group_rows == 9U ? 8000U : position + r + 1U;
    };
    Device<float> keys(static_cast<std::size_t>(blocks) * dim), query(rows * heads * dim);
    Device<std::uint16_t> packed_keys(keys.n);
    std::vector<float> hk(keys.n), hq(query.n);
    std::vector<std::uint16_t> hp(keys.n);
    for (unsigned i = 0U; i < hk.size(); ++i) {
        hk[i] = sample(i + 4441U);
        hp[i] = static_cast<std::uint16_t>(std::bit_cast<unsigned>(hk[i]) >> 16U);
    }
    for (unsigned i = 0U; i < hq.size(); ++i) hq[i] = sample(i + 7654321U);
    keys.put(hk); packed_keys.put(hp); query.put(hq);
    const void* operand = packed ? static_cast<const void*>(packed_keys.p) : keys.p;
    Device<float> scores(static_cast<std::size_t>(rows) * blocks), maxima(static_cast<std::size_t>(rows) * max_stride);
    Device<unsigned> output(static_cast<std::size_t>(rows) * selected_stride);
    using Group = qsa_flash::ScoreGroup<group_rows>;
    Device<Group> descriptors(groups);
    Device<qsa_flash::SelectRow> selections(rows);
    Device<qsa_flash::ThresholdScoreOutput> outputs(rows);
    Device<qsa_flash::ThresholdScoreState> states(rows);
    std::vector<Group> desc(groups);
    std::vector<qsa_flash::SelectRow> select_rows(rows);
    std::vector<qsa_flash::ThresholdScoreOutput> output_rows(rows);
    unsigned admitted = 0U, below = 0U, short_rows = 0U;
    for (unsigned r = 0U; r < rows; ++r) {
        auto& g = desc[r / group_rows];
        const unsigned i = r % group_rows, visible = visible_of(r), complete = visible / ratio;
        g.views.index_query[i] = query.p + r * heads * dim;
        g.views.block_scores[i] = scores.p + static_cast<std::size_t>(r) * blocks;
        g.views.blocks[i] = complete > topk ? complete : 0U;
        g.blocks = std::max(g.blocks, g.views.blocks[i]);
        g.maxima = maxima.p + static_cast<std::size_t>(r / group_rows * group_rows) * max_stride;
        g.maxima_stride = max_stride;
        auto* const selected = output.p + static_cast<std::size_t>(r) * selected_stride;
        select_rows[r] = {g.views.block_scores[i], selected, g.maxima + i * max_stride, visible, 0U};
        output_rows[r] = {selected, visible};
        if (plan::admitted(g.views.blocks[i], topk)) ++admitted;
        else if (g.views.blocks[i]) ++below;
        else ++short_rows;
    }
    bool any = false, all = true;
    for (const auto& g : desc) {
        any = any || plan::mixed_slice_admitted(blocks, topk, g.views.blocks);
        for (const unsigned n : g.views.blocks) all = all && plan::admitted(n, topk);
    }
    require(any && !all && admitted && below && short_rows, "mixed slice outside its regime");
    descriptors.put(desc); selections.put(select_rows); outputs.put(output_rows);
    for (const auto form : {qsa_flash::score_form::resolve(false, false), qsa_flash::score_form::resolve(false, true),
             qsa_flash::score_form::resolve(true, false), qsa_flash::score_form::resolve(true, true)}) {
        check(hipMemset(output.p, 0xa5, output.n * sizeof(unsigned)));
        qsa_flash::launch_index_score_wmma<group_rows, true>({}, operand, packed, blocks, nullptr, 0U,
            descriptors.p, groups, nullptr, form);
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, qsa_flash::select_batch_kernel, dim3(rows), dim3(kSelectThreads), 0, nullptr,
            selections.p, ratio, topk);
        check(hipGetLastError());
        const auto want = output.get();
        check(hipMemset(output.p, 0xa5, output.n * sizeof(unsigned)));
        check(hipMemset(states.p, 0xff, states.n * sizeof(qsa_flash::ThresholdScoreState)));
        qsa_flash::launch_index_score_threshold(descriptors.p, operand, packed, groups, blocks, states.p, outputs.p,
            ratio, topk, nullptr, form);
        check(hipGetLastError());
        const auto got = output.get();
        require(want == got, "mixed threshold selected IDs or canary changed");
        const auto st = states.get();
        unsigned accepted = 0U;
        for (unsigned r = 0U; r < rows; ++r) {
            const unsigned n = desc[r / group_rows].views.blocks[r % group_rows];
            if (!plan::admitted(n, topk))
                require(st[r].count == 0U && st[r].prefix == ~0U, "unadmitted row not rejected by the cut");
            accepted += plan::accepted(st[r].count, topk) ? 1U : 0U;
        }
        require(accepted > 0U, "no successful mixed threshold row");
    }
    std::cout << "QSA_THRESHOLD_MIXED PASS packed=" << packed << " rows=" << rows << " admitted=" << admitted
              << " below_band=" << below << " short=" << short_rows << " forms=4\n";
}
} // namespace
int main(int argc, char** argv) try {
    bool timing = false, packed = false, threshold = false;
    long position = -1; // --position P: one long-context call (P prior tokens) instead of the two default calls
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--time") timing = true;
        else if (arg == "--threshold") threshold = true;
        else if (arg == "--packed") packed = true;
        else if (arg == "--position" && i + 1 < argc) position = std::stol(argv[++i]);
        else throw std::invalid_argument("usage: qsa-index-score-wmma [--time|--threshold] [--packed] [--position P]");
    }
    if (position > 0 && (position % 64 != 0 || position > (1L << 20)))
        throw std::invalid_argument("--position must be a positive multiple of 64 up to 1048576");
    hipDeviceProp_t p{}; check(hipGetDeviceProperties(&p, 0));
    const std::string arch(p.gcnArchName);
    require((arch == "gfx1151" || arch.starts_with("gfx1151:")) && p.warpSize == 32, "requires gfx1151 wave32");
    if (threshold) {
        require(position > 0, "--threshold requires --position");
        run_threshold(static_cast<unsigned>(position), packed);
        return 0;
    }
    std::cout << std::setprecision(9) << "synthetic score-only arithmetic screen; model qualification pending\n";
    tails<16U>(); tails<32U>();
    run_mixed(false); run_mixed(true);
    if (position > 0) run(static_cast<unsigned>(position), timing, packed);
    else { run(0U, timing, packed); run(16384U, timing, packed); }
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
