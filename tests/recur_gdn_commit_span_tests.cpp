// F9 gated delta multi-layer, multi-span persistent commit (src/ops/recur/gated_delta_commit_plan.hpp and the kernel
// gated_delta_commit_span.hpp): host oracle.
// 1. Plan: the persistent schedule (wave w of W runs units w, w + W, ...) runs every unit of every span exactly once
//    for any wave count; the unit decode is a bijection onto (span, local unit); work groups never exceed the request
//    or the need, follow the reported compute units when nothing is requested, and no count is assumed for an
//    unreported device.
// 2. Launch plan: layer-major items in launches of whole layers x every session, never above the table (8 sessions:
//    6 layers = 48 spans per launch unless fewer layers are requested).
// 3. Oracle: a host model of the kernel (unit -> state tile or conv group, lane l holding keys l, l + 32, l + 64,
//    l + 96, the window step per pending row, one load and one store per tile) applied to several spans in a shuffled
//    wave order leaves every span's state matrix and conv history bitwise equal to the per-layer serial commit
//    (gated_delta_step_ref row by row, ring shifted per row), for f32, bf16 and f16 states under the row cadence, and
//    equal to one narrowing of the FP32 trajectory under the window cadence. Spans with no pending rows are untouched.
// Build: -ffp-contract=off -fno-fast-math.
#include "attn_core/recurrent_state.hpp"
#include "ops/recur/gated_delta_commit_plan.hpp"
#include "ops/recur/gated_delta_policy.hpp"
#include "strix/recurrent_state_type.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

namespace recur = strix::ops::recur;
namespace plan = strix::ops::recur::commit_span;
namespace rstate = strix::attn_core::rstate;
using strix::RecurrentStateCadence;
using strix::RecurrentStateType;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

void check_schedule() {
    bool once = true, decode = true, sums = true, groups_ok = true, derived = true;
    for (const std::uint32_t heads : {4U, 16U, 32U, 48U}) {
        const auto g = plan::geometry(heads, 128U, (2U * (heads / 2U) + heads) * 128U);
        for (const std::uint32_t spans : {1U, 2U, 7U, 8U, 40U, plan::kMaxSpans}) {
            const auto total = plan::total_units(g, spans);
            const std::uint32_t needed = (total + plan::kWaves - 1U) / plan::kWaves;
            // No explicit request: the reported compute units, whatever the device; unreported: the plain grid.
            for (const std::uint32_t units : {1U, 8U, 20U, 40U, 304U})
                derived = derived && plan::groups(total, units) == std::min(units, needed) &&
                    plan::groups(total, units, 3U) == std::min(3U, needed);
            derived = derived && plan::groups(total, 0U) == needed && plan::groups(total, 0U, 5000U) == std::min(plan::kMaxGroups, needed);
            for (const std::uint32_t groups : {1U, 3U, 160U, 1024U}) {
                const std::uint32_t waves = plan::groups(total, 40U, groups) * plan::kWaves;
                groups_ok = groups_ok && plan::groups(total, 40U, groups) <= groups && plan::groups(total, 40U, groups) <= needed;
                std::vector<unsigned> seen(total);
                std::uint64_t counted = 0;
                for (std::uint32_t wave = 0; wave < waves; ++wave) {
                    std::uint32_t ran = 0;
                    for (std::uint32_t index = wave; index < total; index += waves) { ++seen[index]; ++ran; }
                    sums = sums && ran == plan::wave_units(wave, waves, total);
                    counted += ran;
                }
                sums = sums && counted == total;
                for (const auto n : seen) once = once && n == 1U;
            }
            std::vector<unsigned> pairs(static_cast<std::size_t>(spans) * g.units());
            for (std::uint32_t index = 0; index < total; ++index) {
                const auto u = plan::unit(index, spans);
                decode = decode && u.span < spans && u.local < g.units();
                if (u.span < spans && u.local < g.units()) ++pairs[static_cast<std::size_t>(u.span) * g.units() + u.local];
            }
            for (const auto n : pairs) decode = decode && n == 1U;
        }
    }
    check(once, "the persistent schedule runs every unit exactly once");
    check(sums, "wave_units matches the schedule");
    check(decode, "unit decode is a bijection onto (span, local unit)");
    check(groups_ok, "work groups stay within the request and the need");
    check(derived, "without a request the work groups follow the reported compute units (none assumed when unreported)");
    check(plan::groups(0U, 40U) == 1U && plan::groups(0U, 0U) == 1U, "an empty launch still has one work group");
    check(plan::admits(32U, 128U, 6144U) && !plan::admits(32U, 100U, 6144U) && !plan::admits(32U, 128U, 6100U) &&
        !plan::admits(0U, 128U, 6144U), "geometry admission");
}

void check_launch_plan() {
    check(plan::launch_items(8U, 5U) == 40U && plan::launches(30U * 8U, 40U) == 6U, "30 layers x 8 sessions at 5 requested layers: 6 launches of 40");
    check(plan::launch_items(8U) == 48U && plan::launch_items(8U, 6U) == 48U && plan::launch_items(8U, 9U) == 48U &&
        plan::launches(30U * 8U, 48U) == 5U, "8 sessions without a request: the 6 layers that fit, 5 launches of 48");
    check(plan::launch_items(1U) == plan::kMaxSpans && plan::launch_items(1U, 5U) == 5U && plan::launches(30U, 5U) == 6U,
        "one session: a full table, or the requested layers");
    check(plan::launch_items(32U, 5U) == 32U && plan::launch_items(64U, 5U) == plan::kMaxSpans && plan::launch_items(0U) == 0U,
        "wide cohorts keep whole layers while they fit, then full tables");
    bool bounded = true, whole = true, covered = true;
    for (std::uint32_t sessions = 1; sessions <= 64U; ++sessions)
        for (std::uint32_t layers = 0; layers <= 8U; ++layers) {
            const auto per = plan::launch_items(sessions, layers);
            bounded = bounded && per >= 1U && per <= plan::kMaxSpans;
            if (sessions <= plan::kMaxSpans) whole = whole && per % sessions == 0U;
            const std::uint64_t items = 30ULL * sessions;
            std::uint64_t taken = 0;
            for (std::uint32_t l = 0; l < plan::launches(items, per); ++l) taken += std::min<std::uint64_t>(per, items - taken);
            covered = covered && taken == items;
        }
    check(bounded, "a launch never exceeds the span table");
    check(whole, "a launch holds whole layers of every session");
    check(covered, "the launches cover every (layer, session) item once");
}

// ---- oracle ----------------------------------------------------------------------------------------------------
constexpr std::uint32_t kD = 128, kTaps = 4, kMaxRows = 8;
struct Shape { std::uint32_t key_heads, value_heads; };
struct SpanData {
    std::vector<float> state;              // [value head][key][value], key-value storage, FP32 view of the stored bits
    std::vector<std::uint16_t> conv;       // [channel][taps]
    std::vector<float> k, v, beta, gate;   // saved rows: [row][...]
    std::vector<std::uint16_t> input;      // saved conv inputs [row][channel]
    std::uint32_t pending = 0;
};
template <RecurrentStateType S> float narrow(float value) {
    return rstate::Codec<S>::load(rstate::Codec<S>::store(value));
}
SpanData make_span(const Shape& shape, std::uint32_t pending, std::mt19937& rng, RecurrentStateType type) {
    std::uniform_real_distribution<float> unit(-1.0F, 1.0F);
    const std::uint32_t conv_width = (2U * shape.key_heads + shape.value_heads) * kD;
    SpanData s;
    s.pending = pending;
    s.state.resize(static_cast<std::size_t>(shape.value_heads) * kD * kD);
    for (auto& x : s.state) {
        x = unit(rng) * 0.25F;
        if (type == RecurrentStateType::bf16) x = narrow<RecurrentStateType::bf16>(x);
        if (type == RecurrentStateType::f16) x = narrow<RecurrentStateType::f16>(x);
    }
    s.conv.resize(static_cast<std::size_t>(conv_width) * kTaps);
    for (auto& x : s.conv) x = static_cast<std::uint16_t>(rng());
    s.k.resize(static_cast<std::size_t>(kMaxRows) * shape.key_heads * kD);
    s.v.resize(static_cast<std::size_t>(kMaxRows) * shape.value_heads * kD);
    s.beta.resize(static_cast<std::size_t>(kMaxRows) * shape.value_heads);
    s.gate.resize(s.beta.size());
    s.input.resize(static_cast<std::size_t>(kMaxRows) * conv_width);
    for (auto& x : s.k) x = unit(rng) * 0.09F;
    for (auto& x : s.v) x = unit(rng);
    for (auto& x : s.beta) x = 0.5F + unit(rng) * 0.45F;
    for (auto& x : s.gate) x = -std::fabs(unit(rng)) * 0.3F;
    for (auto& x : s.input) x = static_cast<std::uint16_t>(rng());
    return s;
}
// Per-layer serial commit: gated_delta_step_ref per pending row and value head; the conv ring shifts once per row.
template <RecurrentStateType S>
void serial_commit(const Shape& shape, SpanData& s, RecurrentStateCadence cadence) {
    const recur::ScalarGate policy{};
    std::vector<float> head(static_cast<std::size_t>(kD) * kD), q(kD, 0.0F), out(kD);
    for (std::uint32_t vh = 0; vh < shape.value_heads; ++vh) {
        float* state = s.state.data() + static_cast<std::size_t>(vh) * kD * kD;
        std::copy(state, state + head.size(), head.begin());
        for (std::uint32_t row = 0; row < s.pending; ++row) {
            const float* k = s.k.data() + (static_cast<std::size_t>(row) * shape.key_heads + vh % shape.key_heads) * kD;
            const float* v = s.v.data() + (static_cast<std::size_t>(row) * shape.value_heads + vh) * kD;
            recur::gated_delta_step_ref(policy, q.data(), k, v, s.beta[static_cast<std::size_t>(row) * shape.value_heads + vh],
                s.gate.data() + static_cast<std::size_t>(row) * shape.value_heads, vh, kD, head.data(), out.data());
            if (cadence == RecurrentStateCadence::row)
                for (auto& x : head) x = narrow<S>(x);
        }
        if (s.pending)
            for (std::size_t i = 0; i < head.size(); ++i) state[i] = narrow<S>(head[i]);
    }
    const std::uint32_t conv_width = (2U * shape.key_heads + shape.value_heads) * kD;
    for (std::uint32_t ch = 0; ch < conv_width; ++ch)
        for (std::uint32_t row = 0; row < s.pending; ++row) {
            std::uint16_t* ring = s.conv.data() + static_cast<std::size_t>(ch) * kTaps;
            for (std::uint32_t t = 0; t + 1U < kTaps; ++t) ring[t] = ring[t + 1U];
            ring[kTaps - 1U] = s.input[static_cast<std::size_t>(row) * conv_width + ch];
        }
}
// The kernel's key tree for one value column: lane l holds keys l + 32 p; (p0 + p2) + (p1 + p3), then strides 16 .. 1.
float key_tree(const float* term) {
    float lane[32];
    for (std::uint32_t l = 0; l < 32U; ++l) lane[l] = (term[l] + term[l + 64U]) + (term[l + 32U] + term[l + 96U]);
    for (std::uint32_t h = 16U; h > 0U; h >>= 1U)
        for (std::uint32_t l = 0; l < h; ++l) lane[l] = lane[l] + lane[l + h];
    return lane[0];
}
// One unit of the kernel on one span (commit_tile / commit_conv_channel over the wave's 32 lanes).
template <RecurrentStateType S>
void kernel_unit(const Shape& shape, SpanData& s, std::uint32_t local, RecurrentStateCadence cadence) {
    if (s.pending == 0U) return;  // the kernel skips a span with no pending rows
    const auto g = plan::geometry(shape.value_heads, kD, (2U * shape.key_heads + shape.value_heads) * kD);
    if (local >= g.tiles) {
        const std::uint32_t conv_width = (2U * shape.key_heads + shape.value_heads) * kD;
        for (std::uint32_t lane = 0; lane < plan::kConvGroup; ++lane) {
            const std::uint32_t ch = (local - g.tiles) * plan::kConvGroup + lane;
            std::uint16_t ring[kTaps];
            for (std::uint32_t t = 0; t < kTaps; ++t) ring[t] = s.conv[static_cast<std::size_t>(ch) * kTaps + t];
            for (std::uint32_t row = 0; row < s.pending; ++row) {
                for (std::uint32_t t = 0; t + 1U < kTaps; ++t) ring[t] = ring[t + 1U];
                ring[kTaps - 1U] = s.input[static_cast<std::size_t>(row) * conv_width + ch];
            }
            for (std::uint32_t t = 0; t < kTaps; ++t) s.conv[static_cast<std::size_t>(ch) * kTaps + t] = ring[t];
        }
        return;
    }
    const std::uint32_t tiles = kD / plan::kColumns, vh = local / tiles, base = local % tiles * plan::kColumns;
    float* state = s.state.data() + static_cast<std::size_t>(vh) * kD * kD;
    float retained[kD][plan::kColumns];  // [key][column]: lane l owns keys l, l + 32, l + 64, l + 96
    for (std::uint32_t key = 0; key < kD; ++key)
        for (std::uint32_t c = 0; c < plan::kColumns; ++c) retained[key][c] = state[static_cast<std::size_t>(key) * kD + base + c];
    for (std::uint32_t row = 0; row < s.pending; ++row) {
        const float* k = s.k.data() + (static_cast<std::size_t>(row) * shape.key_heads + vh % shape.key_heads) * kD;
        const float* v = s.v.data() + (static_cast<std::size_t>(row) * shape.value_heads + vh) * kD + base;
        const float beta = s.beta[static_cast<std::size_t>(row) * shape.value_heads + vh];
        const float decay = std::exp(s.gate[static_cast<std::size_t>(row) * shape.value_heads + vh]);
        for (std::uint32_t c = 0; c < plan::kColumns; ++c) {
            float term[kD];
            for (std::uint32_t key = 0; key < kD; ++key) {
                retained[key][c] = retained[key][c] * decay;
                term[key] = retained[key][c] * k[key];
            }
            const float delta = (v[c] - key_tree(term)) * beta;
            for (std::uint32_t key = 0; key < kD; ++key) retained[key][c] = retained[key][c] + k[key] * delta;
        }
        if (cadence == RecurrentStateCadence::row)
            for (std::uint32_t key = 0; key < kD; ++key)
                for (std::uint32_t c = 0; c < plan::kColumns; ++c) retained[key][c] = narrow<S>(retained[key][c]);
    }
    for (std::uint32_t key = 0; key < kD; ++key)
        for (std::uint32_t c = 0; c < plan::kColumns; ++c)
            state[static_cast<std::size_t>(key) * kD + base + c] = narrow<S>(retained[key][c]);
}
template <RecurrentStateType S>
void check_oracle(RecurrentStateCadence cadence, const char* what) {
    const Shape shape{2U, 4U};
    std::mt19937 rng(0xc0ffee11U + static_cast<unsigned>(S) * 7U + static_cast<unsigned>(cadence));
    const std::uint32_t pending[] = {3U, 0U, 8U, 1U, 5U, 2U, 0U, 7U, 4U, 6U};
    std::vector<SpanData> reference, candidate;
    for (const auto n : pending) reference.push_back(make_span(shape, n, rng, S));
    candidate = reference;
    for (auto& s : reference) serial_commit<S>(shape, s, cadence);
    const auto spans = static_cast<std::uint32_t>(candidate.size());
    const auto g = plan::geometry(shape.value_heads, kD, (2U * shape.key_heads + shape.value_heads) * kD);
    const auto total = plan::total_units(g, spans);
    const std::uint32_t waves = plan::groups(total, 0U, 7U) * plan::kWaves;
    std::vector<std::uint32_t> order(waves);
    std::iota(order.begin(), order.end(), 0U);
    std::shuffle(order.begin(), order.end(), rng);
    for (const auto wave : order)
        for (std::uint32_t index = wave; index < total; index += waves) {
            const auto u = plan::unit(index, spans);
            kernel_unit<S>(shape, candidate[u.span], u.local, cadence);
        }
    bool state = true, conv = true;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        state = state && std::memcmp(reference[i].state.data(), candidate[i].state.data(), reference[i].state.size() * sizeof(float)) == 0;
        conv = conv && reference[i].conv == candidate[i].conv;
    }
    check(state, what);
    check(conv, "conv history equals the per-layer commit");
}

}  // namespace

int main() {
    check_schedule();
    check_launch_plan();
    check_oracle<RecurrentStateType::f32>(RecurrentStateCadence::row, "f32 multi-span commit equals the per-layer commit bit for bit");
    check_oracle<RecurrentStateType::bf16>(RecurrentStateCadence::row, "bf16 (row cadence) multi-span commit equals the per-layer commit");
    check_oracle<RecurrentStateType::f16>(RecurrentStateCadence::row, "f16 (row cadence) multi-span commit equals the per-layer commit");
    check_oracle<RecurrentStateType::bf16>(RecurrentStateCadence::window, "bf16 (window cadence) multi-span commit narrows the FP32 trajectory once");
    check_oracle<RecurrentStateType::f16>(RecurrentStateCadence::window, "f16 (window cadence) multi-span commit narrows the FP32 trajectory once");
    if (failures) return 1;
    std::printf("recur_gdn_commit_span_tests: ok\n");
    return 0;
}
