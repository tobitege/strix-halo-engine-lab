#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "attn_core/prepared_bf16_long_context.hpp"
#include "inkling2/inkling2_mini_attention_hip.hpp"
#include "strix/weight/formats/scalar_float.hpp"
#include "strix/exec/step_lanes.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace dense = strix::attn_core::dense;
namespace ink = strix::inkling2;
namespace sp = strix::attn_split;

namespace {

constexpr unsigned kHeads = ink::kQueryHeads;
constexpr unsigned kKvHeads = ink::kKvHeads;
constexpr unsigned kDim = ink::kHeadWidth;
constexpr unsigned kKvWidth = kKvHeads * kDim;
constexpr unsigned kQWidth = kHeads * kDim;
constexpr unsigned kRows = 64U;
constexpr unsigned kDecodeRows = 4U;
constexpr unsigned kPageKeys = 64U;
constexpr unsigned kIters = 12U;

using Decode = ink::detail::MiniHipAttentionPolicy;
using SingleQuery = dense::SingleQueryAccumulatorPolicy<Decode>;
using Canonical = dense::PreparedBf16Canonical<Decode>;
using Paged = dense::PreparedBf16Paged<Decode>;
using PagedCanonical = dense::PreparedBf16Paged<Canonical>;
using Prefill = ink::detail::MiniHipAttentionProjectedPolicy;
using FarNear = dense::PreparedBf16FarNear<Prefill>;

void check(hipError_t error) {
    if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
}

template <class T>
using Device = std::unique_ptr<T, void (*)(T*)>;

template <class T>
Device<T> allocate(std::size_t count) {
    T* data = nullptr;
    check(hipMalloc(&data, count * sizeof(T)));
    return Device<T>(data, [](T* p) { static_cast<void>(hipFree(p)); });
}

template <class T>
Device<T> upload(const std::vector<T>& data) {
    auto device = allocate<T>(data.size());
    check(hipMemcpy(device.get(), data.data(), data.size() * sizeof(T), hipMemcpyHostToDevice));
    return device;
}

float sample(std::uint32_t seed) {
    seed ^= seed >> 16U;
    seed *= 0x7feb352dU;
    seed ^= seed >> 15U;
    seed *= 0x846ca68bU;
    seed ^= seed >> 16U;
    return static_cast<float>(static_cast<int>(seed & 255U) - 128) / 128.0F;
}

std::uint16_t encode(float value) {
    return static_cast<std::uint16_t>(strix::weight::scalar_float::f2u(value) >> 16U);
}

std::vector<std::uint16_t> kv_plane(unsigned slots, const sp::KvHeadPages* pages, unsigned salt) {
    const std::size_t count = pages ? std::size_t{pages->physical_pages} * kPageKeys : slots;
    std::vector<std::uint16_t> data(count * kKvWidth);
    for (unsigned p = 0; p < slots; ++p) {
        const auto physical = pages ? pages->page(p) : 0U;
        for (unsigned h = 0; h < kKvHeads; ++h) {
            const auto linear = (std::size_t{p} * kKvHeads + h) * kDim;
            const auto offset = pages ? pages->offset(physical, p, h, kKvHeads, kDim) : linear;
            for (unsigned d = 0; d < kDim; ++d) {
                const auto seed = static_cast<std::uint32_t>(linear + d) ^ salt;
                data[offset + d] = encode(sample(seed));
            }
        }
    }
    return data;
}

std::vector<float> samples(std::size_t count, unsigned salt) {
    std::vector<float> data(count);
    for (std::size_t i = 0; i < count; ++i) data[i] = sample(static_cast<std::uint32_t>(i) ^ salt);
    return data;
}

struct Fixture {
    const unsigned slots;
    const unsigned page_count;
    const std::size_t scratch_floats = std::max(
        dense::workspace_floats(kRows, kHeads, kDim, 2U),
        dense::workspace_floats(kDecodeRows, kHeads, kDim, dense::kKeySplitMaxChunks));
    Device<float> queries = upload(samples(kRows * kQWidth, 15U));
    Device<float> sinks = upload(samples(kRows * kHeads, 81U));
    Device<float> bias = upload(samples(kDecodeRows * kHeads * ink::kRelativeExtent, 32U));
    Device<float> features = upload(samples(kRows * kHeads * ink::kRelativeWidth, 44U));
    Device<float> output = allocate<float>(kRows * kQWidth);
    Device<float> scratch = allocate<float>(scratch_floats);
    Device<unsigned> failure = allocate<unsigned>(1U);
    Device<std::uint16_t> padding = upload(std::vector<std::uint16_t>(kDim));
    Device<std::uint16_t> keys, values, paged_keys, paged_values, weights;
    Device<std::uint32_t> table;

    explicit Fixture(unsigned n)
        : slots(n), page_count((n + kPageKeys - 1U) / kPageKeys),
          keys(upload(kv_plane(n, nullptr, 11U))), values(upload(kv_plane(n, nullptr, 63U))),
          paged_keys(nullptr, nullptr), paged_values(nullptr, nullptr),
          weights(nullptr, nullptr), table(nullptr, nullptr) {
        std::vector<std::uint32_t> ids(page_count);
        for (unsigned i = 0; i < page_count; ++i) ids[i] = page_count - 1U - i;
        const sp::KvHeadPages pages{ids.data(), page_count, page_count, kPageKeys};
        paged_keys = upload(kv_plane(slots, &pages, 11U));
        paged_values = upload(kv_plane(slots, &pages, 63U));
        table = upload(ids);
        const auto bias_weights = samples(ink::kRelativeWidth * ink::kRelativeExtent, 29U);
        std::vector<std::uint16_t> packed(bias_weights.size());
        std::ranges::transform(bias_weights, packed.begin(), [](float x) { return encode(x * 0.25F); });
        weights = upload(packed);
    }

    dense::PreparedBf16Args args(unsigned first, unsigned rows) const {
        return {queries.get(), output.get(), keys.get(), values.get(), padding.get(), failure.get(), rows,
                kKvHeads, first, 0U, slots, false, {bias.get(), kHeads, ink::kRelativeExtent}, {sinks.get(), kHeads}};
    }

    template <class Policy>
    typename Policy::Args paged(dense::PreparedBf16Args a) const {
        a.keys = paged_keys.get();
        a.values = paged_values.get();
        return {a, {table.get(), page_count, page_count, kPageKeys}};
    }

    std::span<float> workspace() const { return {scratch.get(), scratch_floats}; }

    template <class Launch>
    std::vector<float> run(unsigned rows, const Launch& launch) const {
        check(hipMemset(failure.get(), 0, sizeof(unsigned)));
        check(hipMemset(output.get(), 0xff, std::size_t{rows} * kQWidth * sizeof(float)));
        check(launch());
        check(hipDeviceSynchronize());
        unsigned failed = 0U;
        check(hipMemcpy(&failed, failure.get(), sizeof(failed), hipMemcpyDeviceToHost));
        if (failed != 0U) throw std::runtime_error("attention failure word is set");
        std::vector<float> result(std::size_t{rows} * kQWidth);
        check(hipMemcpy(result.data(), output.get(), result.size() * sizeof(float), hipMemcpyDeviceToHost));
        if (!std::ranges::all_of(result, [](float x) { return std::isfinite(x); })) {
            throw std::runtime_error("non-finite output");
        }
        return result;
    }
};

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

template <class Launch>
float time_ms(const Launch& launch) {
    hipEvent_t start = nullptr, end = nullptr;
    check(hipEventCreate(&start));
    check(hipEventCreate(&end));
    check(hipEventRecord(start, nullptr));
    for (unsigned i = 0; i < kIters; ++i) check(launch());
    check(hipEventRecord(end, nullptr));
    check(hipEventSynchronize(end));
    float elapsed = 0.0F;
    check(hipEventElapsedTime(&elapsed, start, end));
    check(hipEventDestroy(start));
    check(hipEventDestroy(end));
    return elapsed / static_cast<float>(kIters);
}

template <class Control, class Candidate>
std::pair<float, float> time_pair(const Control& control, const Candidate& candidate) {
    const float a = time_ms(control);
    const float b = time_ms(candidate);
    const float c = time_ms(candidate);
    const float d = time_ms(control);
    return {(a + d) * 0.5F, (b + c) * 0.5F};
}

template <class Policy>
void print_flash_resources(const char* arm) {
    hipFuncAttributes a{};
    check(hipFuncGetAttributes(&a, reinterpret_cast<const void*>(dense::flash_prefill<Policy>)));
    std::printf("SINGLE_QUERY_ISA arm=%s vgpr=%d lds=%zu local=%zu\n", arm, a.numRegs, a.sharedSizeBytes, a.localSizeBytes);
}

void test_single_query(const Fixture& f, const char* name, dense::PreparedBf16Args a, unsigned splits, bool bench,
                       bool nonfinite_query = false) {
    const auto control = [&] { return dense::launch_prepared_bf16<Decode>(a, nullptr, f.workspace(), splits); };
    const auto candidate = [&] {
        using Shape = Decode::Shape;
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, dense::flash_prefill<SingleQuery>, dim3(1U, kKvHeads, splits),
                             dim3(Shape::threads), 0, nullptr, a, f.scratch.get(), splits, 0U);
        if (const auto status = hipGetLastError(); status != hipSuccess) return status;
        STRIX_HIP_LAUNCH_GGL(Rdna3Layout, dense::combine<Decode>, dim3(1U, kHeads), dim3(kDim / 4U),
                             0, nullptr, a, f.scratch.get(), splits);
        return hipGetLastError();
    };
    const auto partial_count = dense::workspace_floats(1U, kHeads, kDim, splits);
    struct Result {
        std::vector<float> output;
        std::vector<float> partials;
        unsigned flags;
    };
    const auto capture = [&](const auto& launch) {
        std::vector<float> output(kQWidth + 1U), partials(partial_count + 1U);
        check(hipMemset(f.failure.get(), 0, sizeof(unsigned)));
        check(hipMemset(f.output.get(), 0xff, output.size() * sizeof(float)));
        check(hipMemset(f.scratch.get(), 0xff, partials.size() * sizeof(float)));
        check(launch());
        check(hipDeviceSynchronize());
        unsigned failed = 0U;
        check(hipMemcpy(&failed, f.failure.get(), sizeof(failed), hipMemcpyDeviceToHost));
        check(hipMemcpy(output.data(), f.output.get(), output.size() * sizeof(float), hipMemcpyDeviceToHost));
        check(hipMemcpy(partials.data(), f.scratch.get(), partials.size() * sizeof(float), hipMemcpyDeviceToHost));
        if ((nonfinite_query ? (failed & 4U) == 0U : failed != 0U) ||
            std::bit_cast<std::uint32_t>(output.back()) != 0xffffffffU ||
            std::bit_cast<std::uint32_t>(partials.back()) != 0xffffffffU) {
            throw std::runtime_error("unexpected single-query failure word or write beyond output");
        }
        if (!nonfinite_query && !std::ranges::all_of(std::span(output).first(kQWidth),
                                                   [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("single-query output missing or non-finite");
        return Result{std::move(output), std::move(partials), failed};
    };
    const auto base = capture(control);
    const auto got = capture(candidate);
    if (!same_bits(base.output, got.output) || !same_bits(base.partials, got.partials) || base.flags != got.flags)
        throw std::runtime_error("single-query output or split partial differs");
    std::printf("SINGLE_QUERY_PARITY case=%s output=PASS partials=PASS flags=PASS sentinels=PASS\n", name);
    if (bench) {
        const auto [base_ms, candidate_ms] = time_pair(control, candidate);
        std::printf("SINGLE_QUERY_TIME case=%s order=ABBA base_ms=%.6f candidate_ms=%.6f\n", name,
                    static_cast<double>(base_ms), static_cast<double>(candidate_ms));
    }
}

void single_query_fixture(bool bench) {
    if (strix::env_flag_default_off("STRIX_HIP_FLASH_SINGLE_QUERY_ACCUMULATOR"))
        throw std::runtime_error("single-query fixture needs the production switch off for its control arm");
    const Fixture f(bench ? 32768U : 768U);
    print_flash_resources<Decode>("A");
    print_flash_resources<SingleQuery>("B");
    test_single_query(f, "partial-tile", f.args(128U, 1U), 2U, bench);
    test_single_query(f, "empty-splits", f.args(128U, 1U), 16U, false);
    test_single_query(f, "global-760", f.args(759U, 1U), 6U, bench);
    auto ring = f.args(759U, 1U);
    ring.window = 257U;
    ring.wrapped = true;
    ring.cache_slots = 257U;
    test_single_query(f, "wrapped-257", ring, 3U, bench);
    if (bench) test_single_query(f, "global-32768", f.args(32767U, 1U), 16U, true);
    // A non-finite Q is separately reported by the producer. Comparing bytes
    // also covers the surviving PV cell when other rows are masked off.
    const float bad = std::bit_cast<float>(std::uint32_t{0x7fc40000U});
    check(hipMemcpy(f.queries.get(), &bad, sizeof(bad), hipMemcpyHostToDevice));
    test_single_query(f, "nonfinite-query", f.args(128U, 1U), 2U, false, true);
    std::puts("SINGLE_QUERY_RESULT PASS");
}

void test_canonical(const Fixture& f, unsigned first) {
    const auto a = f.args(first, kDecodeRows);
    const auto p = f.paged<PagedCanonical>(a);
    const auto control = f.run(kDecodeRows, [&] {
        return dense::launch_prepared_bf16_canonical<Canonical>(a, nullptr, f.workspace());
    });
    const auto candidate = f.run(kDecodeRows, [&] {
        return dense::launch_prepared_bf16_canonical<PagedCanonical>(p, nullptr, f.workspace());
    });
    if (!same_bits(control, candidate)) throw std::runtime_error("canonical paged versus contiguous bytes");
    const auto serial = f.run(kDecodeRows, [&] {
        for (unsigned r = 0; r < kDecodeRows; ++r) {
            auto row = p;
            row.rows = 1U;
            row.first_position += r;
            row.queries += r * kQWidth;
            row.output += r * kQWidth;
            row.sinks.logits += r * kHeads;
            row.relative_bias.logits += r * kHeads * ink::kRelativeExtent;
            const auto status = dense::launch_prepared_bf16_canonical<PagedCanonical>(row, nullptr, f.workspace());
            if (status != hipSuccess) return status;
        }
        return hipSuccess;
    });
    if (!same_bits(candidate, serial)) throw std::runtime_error("canonical batched versus individual bytes");
    std::printf("LONGKV_HIP_POSITION first=%u rows=%u paged_bitwise=PASS width_bitwise=PASS\n", first, kDecodeRows);
}

void test_wmma_row_bytes() {
    namespace grouped = strix::attn::kv_grouped_rows;
    constexpr unsigned context = 8320U, max_rows = 11U, cut = 8U, max_prefix = cut + 1U;
    const auto wmma = dense::packed_decode::resolve_hip_decode_wmma(strix::profile::Name::fast).for_decode(true);
    if (!wmma.enabled || !dense::packed_hip_decode_attention_enabled())
        throw std::runtime_error("WMMA row fixture needs packed attention and an explicit WMMA arm");
    const auto q = upload(samples(max_rows * kQWidth, 15U));
    const auto k = upload(samples(max_rows * kKvWidth, 11U));
    const auto v = upload(samples(max_rows * kKvWidth, 63U));
    const auto bias = upload(samples(max_rows * kHeads * ink::kRelativeExtent, 32U));
    const auto sinks = upload(samples(max_rows * kHeads, 81U));
    const auto failure = allocate<unsigned>(1U);
    const auto zero = upload(std::vector<std::uint16_t>(kDim));
    const auto out = allocate<float>((max_rows + max_prefix) * kQWidth);
    const auto replay_q = allocate<float>((max_rows + max_prefix) * kQWidth);
    const auto replay_k = allocate<float>((max_rows + max_prefix) * kKvWidth);
    const auto replay_v = allocate<float>((max_rows + max_prefix) * kKvWidth);
    const auto replay_bias = allocate<float>((max_rows + max_prefix) * kHeads * ink::kRelativeExtent);
    const auto replay_sinks = allocate<float>((max_rows + max_prefix) * kHeads);
    const auto lane_ws = dense::lane_workspace_floats(kHeads, kDim);
    const auto scratch = allocate<float>(max_rows * lane_ws);
    const std::span<float> workspace(scratch.get(), max_rows * lane_ws);
    for (const bool paged : {false, true}) {
        constexpr auto form = strix::kv::Form::bf16;
        constexpr unsigned page_rows = grouped::page_rows_for(form);
        static_assert(context % page_rows == 0U);
        const auto initial_k = kv_plane(context, nullptr, 33U);
        const auto initial_v = kv_plane(context, nullptr, 55U);
        std::vector<std::uint16_t> initial;
        if (paged) {
            for (unsigned first = 0U; first < context; first += page_rows) {
                const auto offset = std::size_t{first} * kKvWidth;
                const auto end = offset + page_rows * kKvWidth;
                initial.insert(initial.end(), initial_k.begin() + static_cast<std::ptrdiff_t>(offset),
                               initial_k.begin() + static_cast<std::ptrdiff_t>(end));
                initial.insert(initial.end(), initial_v.begin() + static_cast<std::ptrdiff_t>(offset),
                               initial_v.begin() + static_cast<std::ptrdiff_t>(end));
            }
        } else {
            initial = initial_k;
            initial.insert(initial.end(), initial_v.begin(), initial_v.end());
        }
        const auto kv = allocate<std::uint16_t>(initial.size());
        const std::size_t plane = page_rows * kKvWidth;
        std::vector<std::uintptr_t> addresses(context / page_rows);
        for (std::size_t p = 0U; p < addresses.size(); ++p)
            addresses[p] = reinterpret_cast<std::uintptr_t>(kv.get() + 2U * p * plane);
        const auto directory = upload(addresses);
        const grouped::Pages pages{directory.get(), 0U, plane * sizeof(std::uint16_t), {}, page_rows};
        const dense::PreparedBf16Cache cache{paged ? nullptr : kv.get(),
            paged ? nullptr : kv.get() + initial_k.size(), zero.get(), context, false};
        constexpr unsigned slots = max_prefix + 1U;
        const auto other_kv = allocate<std::uint16_t>(max_prefix * initial.size());
        check(hipMemset(other_kv.get(), 0, max_prefix * initial.size() * sizeof(std::uint16_t)));
        std::vector<std::uintptr_t> other_pages(max_prefix * addresses.size());
        for (std::size_t p = 0U; p < other_pages.size(); ++p)
            other_pages[p] = reinterpret_cast<std::uintptr_t>(other_kv.get() + 2U * p * plane);
        const auto other_tables = upload(other_pages);
        std::vector<strix::state::SlotEntry> entries(2U * slots);
        const auto bind = [&](unsigned slot, const void* key, const void* value) {
            entries[slot].base = reinterpret_cast<std::uintptr_t>(key);
            entries[slots + slot].base = reinterpret_cast<std::uintptr_t>(value);
        };
        bind(0U, paged ? static_cast<const void*>(directory.get()) : cache.keys, cache.values);
        for (unsigned slot = 1U; slot < slots; ++slot) {
            const auto idx = std::size_t{slot - 1U};
            const auto* key = other_kv.get() + idx * initial.size();
            bind(slot, paged ? static_cast<const void*>(other_tables.get() + idx * addresses.size()) : key,
                 key + initial_k.size());
        }
        const auto slot_table = upload(entries);
        const auto reset = [&] {
            check(hipMemcpy(kv.get(), initial.data(), initial.size() * sizeof(std::uint16_t), hipMemcpyHostToDevice));
            check(hipMemset(failure.get(), 0, sizeof(unsigned)));
            check(hipMemset(out.get(), 0xff, (max_rows + max_prefix) * kQWidth * sizeof(float)));
        };
        const auto append = [&](unsigned first, unsigned at, unsigned count) {
            const strix::attn_core::PreparedGqaAttentionRows image{q.get() + at * kQWidth, k.get() + at * kKvWidth,
                v.get() + at * kKvWidth, bias.get() + at * kHeads * ink::kRelativeExtent, sinks.get() + at * kHeads,
                out.get() + at * kQWidth, first + at, count};
            const auto splits = dense::lane_key_splits(first + at + count - 1U, 0U);
            if (paged) return dense::append_prepared_paged_rows<Decode, true>(kKvHeads, 0U, ink::kRelativeExtent,
                image, cache, pages, form, failure.get(), nullptr, workspace, splits, nullptr, {}, false, wmma);
            return dense::append_prepared_bf16<Decode, true>(kKvHeads, 0U, ink::kRelativeExtent,
                image, cache, failure.get(), nullptr, workspace, splits, nullptr, false, wmma);
        };
        const auto replay = [&](unsigned first, unsigned count, unsigned prefix) {
            std::vector<strix::exec::CohortWindow> windows;
            for (unsigned i = 0U; i < prefix; ++i)
                windows.push_back({i + 1U, i % 2U == 0U ? 17U + i : 4123U + i, 1U, false});
            windows.push_back({0U, first, count, true});
            const unsigned total = prefix + count;
            const auto block = upload(std::vector{strix::exec::make_cohort_window_step(windows,
                std::vector<std::uint32_t>(total, 1U), total, slots, context)});
            const auto view = strix::exec::step_lane_view(block.get(), slot_table.get(), slots, total);
            const auto move_rows = [&](float* target, const float* source, unsigned width) {
                check(hipMemset(target, 0, prefix * width * sizeof(float)));
                check(hipMemcpy(target + prefix * width, source, count * width * sizeof(float), hipMemcpyDeviceToDevice));
            };
            move_rows(replay_q.get(), q.get(), kQWidth);
            move_rows(replay_k.get(), k.get(), kKvWidth);
            move_rows(replay_v.get(), v.get(), kKvWidth);
            move_rows(replay_bias.get(), bias.get(), kHeads * ink::kRelativeExtent);
            move_rows(replay_sinks.get(), sinks.get(), kHeads);
            const strix::attn_core::PreparedGqaAttentionRows image{replay_q.get(), replay_k.get(), replay_v.get(),
                replay_bias.get(), replay_sinks.get(), out.get(), 0U, total};
            if (paged) {
                check(dense::append_prepared_paged_step_lanes<Decode>(kKvHeads, 0U, ink::kRelativeExtent, image,
                    {view, {0U, 0U}, pages, context, false}, form, zero.get(), failure.get(), nullptr,
                    workspace.first(cut * lane_ws), 0U, wmma));
            } else {
                check(dense::append_prepared_bf16_step_lanes<Decode>(kKvHeads, 0U, ink::kRelativeExtent, image,
                    {view, {0U, 0U}, {1U, 0U}, context, false}, zero.get(), failure.get(), nullptr,
                    workspace.first(cut * lane_ws), 0U, wmma));
            }
            check(hipDeviceSynchronize());
        };
        const auto capture = [&](unsigned count, unsigned offset = 0U) {
            unsigned failed = 0U;
            std::vector<float> output(count * kQWidth);
            std::vector<std::uint16_t> bytes(initial.size());
            check(hipMemcpy(&failed, failure.get(), sizeof(failed), hipMemcpyDeviceToHost));
            check(hipMemcpy(output.data(), out.get() + offset * kQWidth, output.size() * sizeof(float), hipMemcpyDeviceToHost));
            check(hipMemcpy(bytes.data(), kv.get(), bytes.size() * sizeof(std::uint16_t), hipMemcpyDeviceToHost));
            if (failed || !std::ranges::all_of(output, [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("WMMA row fixture: bad flags or unwritten output");
            return std::pair{std::move(output), std::move(bytes)};
        };
        for (const unsigned first : {2046U, 2047U, 2048U, 8190U}) {
            for (const unsigned count : {1U, 2U, 5U, 6U, 8U, 10U, 11U}) {
                reset();
                for (unsigned at = 0U; at < count; ++at) check(append(first, at, 1U));
                const auto [solo, solo_kv] = capture(count);
                reset();
                check(append(first, 0U, count));
                const auto [batch, batch_kv] = capture(count);
                if (!same_bits(solo, batch) || solo_kv != batch_kv) {
                    std::fprintf(stderr, "WMMA_ROW_DIFF paged=%d first=%u rows=%u output=%d kv=%d\n",
                        paged, first, count, !same_bits(solo, batch), solo_kv != batch_kv);
                    throw std::runtime_error("WMMA verify differs from scalar-row submission");
                }
                for (const unsigned offset : {0U, 1U, cut - 1U, cut, cut + 1U}) {
                    reset();
                    replay(first, count, offset);
                    const auto [replayed, replayed_kv] = capture(count, offset);
                    if (!same_bits(solo, replayed) || solo_kv != replayed_kv) {
                        std::fprintf(stderr, "WMMA_ROW_REPLAY_DIFF paged=%d first=%u rows=%u offset=%u\n",
                            paged, first, count, offset);
                        throw std::runtime_error("WMMA device-lane chunk differs from scalar-row submission");
                    }
                }
            }
        }
    }
    std::puts("WMMA_ROW_BYTES eager and replay, linear and paged, output+KV PASS");
}

void test_paged_million() {
    namespace grouped = strix::attn::kv_grouped_rows;
    constexpr auto form = strix::kv::Form::bf16;
    static_assert(dense::packed_decode::supported<dense::PreparedPagedRowPolicy<Decode, form>>);
    constexpr unsigned context = 1U << 20U, rows = 3U, first = context - rows;
    constexpr unsigned page_rows = grouped::page_rows_for(form);
    constexpr unsigned page_count = context / page_rows;
    constexpr std::size_t plane_elements = std::size_t{page_rows} * kKvWidth;
    constexpr std::size_t plane_bytes = plane_elements * sizeof(std::uint16_t);
    constexpr std::size_t output_elements = std::size_t{rows} * kQWidth;
    const auto splits = dense::lane_key_splits(context - 1U, 0U);
    if (splits != dense::kKeySplitMaxChunks) throw std::runtime_error("1M fixture must exercise the split limit");

    // Publish a full logical directory. Two read-only prefix pages are aliased
    // throughout it, and the final page is private to the three appended rows.
    std::vector<std::uint16_t> image(6U * plane_elements);
    for (std::size_t i = 0U; i < image.size(); ++i) image[i] = encode(sample(static_cast<std::uint32_t>(i) ^ 53U));
    const auto storage = upload(image);
    std::vector<std::uintptr_t> addresses(page_count);
    for (unsigned p = 0U; p + 1U < page_count; ++p) {
        addresses[p] = reinterpret_cast<std::uintptr_t>(storage.get() + 2U * (p % 2U) * plane_elements);
    }
    addresses.back() = reinterpret_cast<std::uintptr_t>(storage.get() + 4U * plane_elements);
    const auto table = upload(addresses);
    const grouped::Pages pages{table.get(), 0U, plane_bytes, {}, page_rows};
    std::array<grouped::Lane, rows> lanes{};
    for (unsigned r = 0U; r < rows; ++r) lanes[r] = {pages, first + r};

    const auto q = upload(samples(output_elements, 15U));
    const auto k = upload(samples(rows * kKvWidth, 11U));
    const auto v = upload(samples(rows * kKvWidth, 63U));
    const auto bias = upload(samples(rows * kHeads * ink::kRelativeExtent, 32U));
    const auto sinks = upload(samples(rows * kHeads, 81U));
    const auto zero = upload(std::vector<std::uint16_t>(kDim));
    const auto failure = upload(std::vector<unsigned>{0U});
    const auto expected = allocate<float>(output_elements);
    const auto output = allocate<float>(output_elements);
    const auto scratch_size = rows * dense::lane_workspace_floats(kHeads, kDim);
    const auto scratch = allocate<float>(scratch_size);
    const std::span<float> workspace(scratch.get(), scratch_size);
    const dense::PreparedBf16Cache cache{nullptr, nullptr, zero.get(), context, false};
    const auto input = [&](unsigned r, unsigned count, float* dst) {
        return strix::attn_core::PreparedGqaAttentionRows{q.get() + r * kQWidth, k.get() + r * kKvWidth,
            v.get() + r * kKvWidth, bias.get() + r * kHeads * ink::kRelativeExtent, sinks.get() + r * kHeads,
            dst + r * kQWidth, first + r, count};
    };
    check(hipMemset(expected.get(), 0xff, output_elements * sizeof(float)));
    check(hipMemset(output.get(), 0xff, output_elements * sizeof(float)));
    for (unsigned r = 0U; r < rows; ++r) {
        check(dense::append_prepared_paged_rows<Decode, true>(kKvHeads, 0U, ink::kRelativeExtent,
            input(r, 1U, expected.get()), cache, pages, form, failure.get(), nullptr, workspace, splits));
    }
    check(dense::append_prepared_paged_lanes<Decode, true>(kKvHeads, 0U, ink::kRelativeExtent,
        input(0U, rows, output.get()), cache, lanes, form, failure.get(), nullptr, workspace));
    check(hipDeviceSynchronize());

    unsigned failed = 0U;
    std::vector<float> a(output_elements), b(output_elements);
    check(hipMemcpy(&failed, failure.get(), sizeof(failed), hipMemcpyDeviceToHost));
    check(hipMemcpy(a.data(), expected.get(), a.size() * sizeof(float), hipMemcpyDeviceToHost));
    check(hipMemcpy(b.data(), output.get(), b.size() * sizeof(float), hipMemcpyDeviceToHost));
    if (failed || !std::ranges::all_of(a, [](float x) { return std::isfinite(x); }) || !same_bits(a, b))
        throw std::runtime_error("1M paged BF16 cohort differs from serial Split-KV");
    std::printf("LONGKV_HIP_1M context=%u rows=%u splits=%u packed=%u serial_bitwise=PASS\n",
                context, rows, splits, static_cast<unsigned>(dense::packed_hip_decode_attention_enabled()));
}

void test_decode(const Fixture& f, unsigned context) {
    const auto a = f.args(context - 1U, 1U);
    const auto p = f.paged<Paged>(a);
    const auto c = f.paged<PagedCanonical>(a);
    const unsigned splits = dense::small_row_key_splits(a.first_position, a.rows, a.window);
    const auto baseline = [&] { return dense::launch_prepared_bf16<Decode>(a, nullptr, f.workspace(), splits); };
    const auto paged = [&] { return dense::launch_prepared_bf16<Paged>(p, nullptr, f.workspace(), splits); };
    const auto canonical = [&] {
        return dense::launch_prepared_bf16_canonical<PagedCanonical>(c, nullptr, f.workspace());
    };
    const auto expect = f.run(1U, baseline);
    if (!same_bits(expect, f.run(1U, paged))) throw std::runtime_error("paged versus baseline decode bytes");
    const bool canonical_equal = same_bits(expect, f.run(1U, canonical));
    const auto [base_ms, paged_ms] = time_pair(baseline, paged);
    const auto [base_repeat_ms, canonical_ms] = time_pair(baseline, canonical);
    std::printf("LONGKV_HIP_DECODE context=%u paged_bitwise=PASS canonical_vs_base=%s base_ms=%.4f "
                "paged_ms=%.4f base_repeat_ms=%.4f canonical_ms=%.4f\n",
                context, canonical_equal ? "equal" : "different",
                static_cast<double>(base_ms), static_cast<double>(paged_ms), static_cast<double>(base_repeat_ms),
                static_cast<double>(canonical_ms));
}

void test_prefill(const Fixture& f, unsigned context) {
    auto a = f.args(context - 1U, kRows);
    a.relative_bias = {nullptr, kHeads, 0U};
    const dense::PreparedBf16ProjectedArgs args{a, {f.features.get(), f.weights.get(), kHeads, ink::kRelativeExtent}};
    const auto baseline = [&] { return dense::launch_prepared_bf16<Prefill>(args, nullptr); };
    const auto far_near = [&] {
        return dense::launch_prepared_bf16_far_near<FarNear>(args, nullptr, f.workspace(), 2048U);
    };
    const auto expect = f.run(kRows, baseline);
    const auto got = f.run(kRows, far_near);
    float max_abs = 0.0F;
    for (std::size_t i = 0; i < got.size(); ++i) max_abs = std::max(max_abs, std::abs(got[i] - expect[i]));
    const auto [base_ms, far_near_ms] = time_pair(baseline, far_near);
    std::printf("LONGKV_HIP_PREFILL context=%u rows=%u max_abs=%.7g baseline_ms=%.4f far_near_ms=%.4f\n",
                context, kRows, static_cast<double>(max_abs), static_cast<double>(base_ms),
                static_cast<double>(far_near_ms));
    if (max_abs > 0.005F) throw std::runtime_error("far/near fixture error exceeds 0.005");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        int devices = 0;
        if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) return 77;
        if (argc == 2) {
            const std::string_view mode(argv[1]);
            if (mode == "--single-query-smoke" || mode == "--single-query-bench") {
                single_query_fixture(mode == "--single-query-bench");
                return 0;
            }
            if (mode == "--wmma-row-bytes") {
                test_wmma_row_bytes();
                return 0;
            }
            if (mode == "--paged-1m-smoke") {
                test_paged_million();
                return 0;
            }
            throw std::runtime_error("unknown attention fixture mode");
        }
        if (argc != 1) throw std::runtime_error("expected at most one attention fixture mode");
        const Fixture fixture(131072U + kRows);
        test_canonical(fixture, sp::kUnit - 1U);  // The batch crosses the one-split boundary.
        for (const unsigned context : {8192U, 32768U, 131072U}) {
            test_canonical(fixture, context - 1U);
            test_decode(fixture, context);
            test_prefill(fixture, context);
        }
        std::puts("LONGKV_HIP_RESULT PASS");
    } catch (const std::exception& failure) {
        std::fprintf(stderr, "LONGKV_HIP_FAIL %s\n", failure.what());
        return 1;
    }
}
