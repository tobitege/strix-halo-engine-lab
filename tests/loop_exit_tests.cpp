// Selective exit of the shared LoopPlan (strix/core/loop_plan.hpp) and its adapter roles / host reference
// (strix/core/loop_adapter.hpp): the exit schedule, the logit-space threshold, the sidecar map of an Inkling 2 Mini
// shaped checkpoint (exit passes 1, 2 of 3) and the FP32 references against an independent double transcription of
// the training arithmetic.
#include "strix/core/loop_adapter.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

namespace {
using strix::core::AdapterTensorInfo;
using strix::core::LoopPlan;

void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}
bool refuses(const std::function<void()>& f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}
// Inkling 2 Mini: 24 layers, core 6..17 x3, exit heads after passes 1 and 2.
LoopPlan inkling(double threshold) {
    LoopPlan p{24, 6, 18, 3};
    p.exit_threshold = threshold;
    p.exit_min_passes = 1;
    return p;
}
std::vector<AdapterTensorInfo> inkling_layout() {
    constexpr std::uint64_t H = 2304, R = 64, L = 16;
    const std::pair<const char*, std::pair<std::uint64_t, std::uint64_t>> sites[] = {
        {"wq", {H, 4096}}, {"wk", {H, 512}}, {"wv", {H, 512}}, {"wo", {4096, H}}, {"router", {H, 64}}};
    std::vector<AdapterTensorInfo> v;
    const auto add = [&v](std::string n, std::vector<std::uint64_t> s) { v.push_back({std::move(n), "BF16", std::move(s), 0, 0}); };
    for (int p = 1; p <= 2; ++p) {
        const std::string e = "loop.exit.p" + std::to_string(p), b = "loop.bridge.p" + std::to_string(p);
        add(e + ".norm", {H}); add(e + ".w1", {R, H + 1}); add(e + ".b1", {R}); add(e + ".w2", {1, R}); add(e + ".b2", {1});
        add(b + ".norm", {H}); add(b + ".down", {R, H}); add(b + ".gate", {R, H}); add(b + ".up", {H, R}); add(b + ".alpha", {1});
        for (int l = 18; l < 24; ++l)
            for (const auto& [site, io] : sites) {
                const std::string c = "loop.coda_lora.p" + std::to_string(p) + ".layers." + std::to_string(l) + "." + site;
                add(c + ".A", {L, io.first});
                add(c + ".B", {io.second, L});
            }
    }
    return v;
}
// Deterministic values in [-scale, scale) (the training init scales: 1/sqrt(fan-in)).
std::vector<float> fill(std::size_t n, unsigned seed, float scale = 1.0F) {
    std::vector<float> v(n);
    unsigned x = seed * 2654435761U + 12345U;
    for (auto& f : v) { x = x * 1664525U + 1013904223U; f = scale * (static_cast<float>((x >> 8) & 0xFFFFU) / 32768.0F - 1.0F); }
    return v;
}
double rms_inv(const std::vector<float>& h) {
    double ms = 0;
    for (const float x : h) ms += static_cast<double>(x) * x;
    return 1.0 / std::sqrt(ms / static_cast<double>(h.size()) + 1e-6);
}
double silu(double x) { return x / (1.0 + std::exp(-x)); }
// Transcription of the training exit_logit: cat([rms(h)*g, |h-prev| / (|h| + 1e-6)]) -> w1,b1 -> silu -> w2,b2.
double train_exit_logit(const std::vector<float>& h, const std::vector<float>& prev, const std::vector<float>& g,
                        const std::vector<float>& w1, const std::vector<float>& b1, const std::vector<float>& w2, double b2) {
    const std::size_t H = h.size(), R = b1.size();
    const double r = rms_inv(h);
    double dd = 0, hh = 0;
    for (std::size_t i = 0; i < H; ++i) { dd += (static_cast<double>(h[i]) - prev[i]) * (static_cast<double>(h[i]) - prev[i]); hh += static_cast<double>(h[i]) * h[i]; }
    std::vector<double> x(H + 1);
    for (std::size_t i = 0; i < H; ++i) x[i] = h[i] * r * g[i];
    x[H] = std::sqrt(dd) / (std::sqrt(hh) + 1e-6);
    double out = b2;
    for (std::size_t j = 0; j < R; ++j) {
        double a = b1[j];
        for (std::size_t i = 0; i <= H; ++i) a += static_cast<double>(w1[j * (H + 1) + i]) * x[i];
        out += w2[j] * silu(a);
    }
    return out;
}
// Transcription of the training bridge: h + tanh(alpha) * up(silu(gate n) * down n), n = rms(h) * norm.
std::vector<double> train_bridge(const std::vector<float>& h, const std::vector<float>& g, const std::vector<float>& down,
                                 const std::vector<float>& gate, const std::vector<float>& up, double alpha) {
    const std::size_t H = h.size(), R = down.size() / H;
    const double r = rms_inv(h);
    std::vector<double> n(H), z(R), out(H);
    for (std::size_t i = 0; i < H; ++i) n[i] = h[i] * r * g[i];
    for (std::size_t j = 0; j < R; ++j) {
        double a = 0, d = 0;
        for (std::size_t i = 0; i < H; ++i) { a += gate[j * H + i] * n[i]; d += down[j * H + i] * n[i]; }
        z[j] = silu(a) * d;
    }
    for (std::size_t i = 0; i < H; ++i) {
        double a = 0;
        for (std::size_t j = 0; j < R; ++j) a += up[i * R + j] * z[j];
        out[i] = h[i] + std::tanh(alpha) * a;
    }
    return out;
}
}  // namespace

int main() {
    using namespace strix::core;

    // ---- plan ----
    const LoopPlan off = inkling(0.0);
    check(!off.selective() && !off.exit_head_after(1) && !off.exits(1, 100.0), "threshold 0 = off");
    const LoopPlan on = inkling(0.5);
    check(on.selective() && on.exit_head_after(1) && on.exit_head_after(2) && !on.exit_head_after(3) &&
              !on.exit_head_after(0), "heads after passes 1, 2 only (never after the last)");
    check(on.exit_logit_threshold() == 0.0 && on.exits(1, 1e-6) && !on.exits(1, 0.0) && !on.exits(1, -1.0),
          "t = 0.5: logit > 0 (the training el > 0)");
    const LoopPlan t8 = inkling(0.8);
    check(std::fabs(t8.exit_logit_threshold() - std::log(4.0)) < 1e-12 && !t8.exits(2, 1.38) && t8.exits(2, 1.39),
          "t = 0.8: logit > log 4");
    check(!LoopPlan{24, 6, 18, 1, LoopKv::per_pass, LoopState::per_pass, LoopExit::fixed, 0.0, 0.5, 1}.selective(),
          "one pass never exits");
    check(on.schedule_exiting_after(3).size() == on.visits() && on.visits() == 48, "full schedule = 48 visits");
    const auto e1 = on.schedule_exiting_after(1);
    check(e1.size() == 24, "exit after pass 1 = the 24 stock visits");
    for (unsigned i = 0; i < 24; ++i) check(e1[i].physical_layer == i && e1[i].pass == 0, "exit 1 = layers 0..23 pass 0");
    check(e1[18].logical_layer == 42 && on.valid_visit(e1[18]), "coda keeps its full-plan slot (logical 42)");
    const auto e2 = on.schedule_exiting_after(2);
    check(e2.size() == 36 && e2[18].physical_layer == 6 && e2[18].pass == 1 && e2[30].physical_layer == 18 &&
              e2[30].logical_layer == 42, "exit after pass 2 = 6 + 12*2 + 6 visits");
    check(refuses([&] { (void)on.schedule_exiting_after(0); }) && refuses([&] { (void)on.schedule_exiting_after(4); }) &&
              refuses([&] { (void)off.schedule_exiting_after(1); }), "invalid exit pass refused");

    // ---- spec ----
    LoopSpec spec;
    spec.declared = true; spec.layers = 24; spec.first = 6; spec.last = 17;
    spec.passes_native = spec.passes_max = spec.passes_default = 3;
    check(refuses([&] { (void)spec.plan(3, true); }), "no [loop.exit]: --loop-exit on refused");
    check(!spec.plan(3, false).selective(), "off keeps the stock plan");
    spec.adapter = "loop_adapter.safetensors"; spec.exit_threshold = 0.5; spec.exit_min_passes = 1;
    const LoopPlan armed = spec.plan(3, true);
    check(armed.selective() && armed.exit_threshold == 0.5 && armed.exit_min_passes == 1, "recorded threshold armed");
    check(!spec.plan(3).selective(), "declared threshold alone does not arm (default off)");
    check(refuses([&] { (void)spec.plan(1, true); }), "unlooped depth refused");

    // ---- sidecar map ----
    const auto layout = inkling_layout();
    const auto m = map_exit_adapter(layout, on, 2304);
    check(m.passes.size() == 2 && m.find(1) && m.find(2) && !m.find(3), "exit passes 1, 2");
    check(m.head_rank == 64 && m.bridge_rank == 64 && m.lora_rank == 16, "ranks from data");
    check(m.find(1)->coda.size() == 30 && m.find(2)->coda.front().layer == 18 && m.find(2)->coda.back().layer == 23,
          "coda LoRA 18..23 x 5 sites per pass");
    check(map_exit_adapter(layout, off, 2304).passes.size() == 2, "mapping does not need the exit armed");
    check(refuses([&] { (void)map_exit_adapter(layout, on, 4096); }), "wrong hidden refused");
    check(refuses([&] { auto v = layout; v.push_back({"loop.exit.p3.b2", "BF16", {1}, 0, 0}); (void)map_exit_adapter(v, on, 2304); }),
          "head after the last pass refused");
    check(refuses([&] { auto v = layout; v.push_back({"loop.coda_lora.p1.layers.17.wq.A", "BF16", {16, 2304}, 0, 0}); (void)map_exit_adapter(v, on, 2304); }),
          "coda LoRA on a core layer refused");
    check(refuses([&] { auto v = layout; v.pop_back(); (void)map_exit_adapter(v, on, 2304); }), "half LoRA pair refused");
    check(refuses([&] { auto v = layout; v.erase(v.begin() + 3); (void)map_exit_adapter(v, on, 2304); }), "head without w2 refused");
    check(refuses([&] { auto v = layout; v[1].shape = {64, 2304}; (void)map_exit_adapter(v, on, 2304); }), "w1 without the delta column refused");
    check(refuses([&] { auto v = layout; v.push_back({"lm_head.weight", "BF16", {1}, 0, 0}); (void)map_exit_adapter(v, on, 2304); }),
          "unknown tensor refused");

    // ---- host reference vs the training arithmetic ----
    for (const std::size_t H : {std::size_t{2}, std::size_t{2304}}) {
        const std::size_t R = H == 2 ? 1 : 64;
        const auto fan = [](std::size_t n) { return static_cast<float>(1.0 / std::sqrt(static_cast<double>(n))); };
        const auto h = fill(H, 1), prev = fill(H, 2), g = fill(H, 3), w1 = fill(R * (H + 1), 4, fan(H)), b1 = fill(R, 5),
                   w2 = fill(R, 6, fan(R)), down = fill(R * H, 7, fan(H)), gate = fill(R * H, 8, fan(H)),
                   up = fill(H * R, 9, fan(R));
        std::vector<float> scratch(H + 1 + R);
        const float got = exit_head_logit_reference(h, prev, g, w1, b1, w2, 2.0F, scratch);
        const double want = train_exit_logit(h, prev, g, w1, b1, w2, 2.0);
        check(std::fabs(got - want) <= 1e-4 * (1.0 + std::fabs(want)), "exit head = training exit_logit");
        std::vector<float> out(H), sb(H + R);
        exit_bridge_row_reference(h, g, down, gate, up, 0.3F, out, sb);
        const auto ref = train_bridge(h, g, down, gate, up, 0.3);
        double worst = 0;
        for (std::size_t i = 0; i < H; ++i) worst = std::fmax(worst, std::fabs(out[i] - ref[i]) / (1.0 + std::fabs(ref[i])));
        check(worst <= 1e-4, "bridge = training bridge");
        exit_bridge_row_reference(h, g, down, gate, up, 0.0F, out, sb);
        bool same = true;
        for (std::size_t i = 0; i < H; ++i) same &= out[i] == h[i];
        check(same, "alpha 0 (bridge init) passes h through bit for bit");
    }
    {   // hand case H = 2, R = 1: h = (3, 4), prev = (3, 0): delta = 4 / 5; norm 1, w1 = (0, 0, 1), b1 = 0, w2 = 1, b2 = 0
        std::vector<float> h{3, 4}, prev{3, 0}, g{1, 1}, w1{0, 0, 1}, b1{0}, w2{1}, s(4);
        const float logit = exit_head_logit_reference(h, prev, g, w1, b1, w2, 0.0F, s);
        const double d = 4.0 / (5.0 + 1e-6);
        check(std::fabs(logit - silu(d)) < 1e-6, "hand case: logit = silu(|h - prev| / |h|)");
    }
    std::puts("loop exit tests passed");
    return 0;
}
