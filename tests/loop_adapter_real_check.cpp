// Real-row check of the loop adapter host reference (strix/core/loop_adapter.hpp) on a sidecar file:
//   strix-loop-adapter-real-check <adapter.safetensors> [hidden=5120] [first=24] [last=39] [layers=64] [T=4]
// Maps the header, reads the FP32 payload, folds every pass of a T-pass run and pushes deterministic rows through
// entry -> mixer (all core steps) -> conditioned LoRA (every core site) -> coda LoRA -> extrapolation. Checks: all
// finite, norm weights near 1 (payload offsets right), per-pass gates distinct (conditioning live), the per-rank
// LoRA scale equals folding the scale into B, entry RMS within [0.25, 4] of the anchor. Prints one line per pass.
#include "strix/core/loop_adapter.hpp"
#include "strix/weight_archive.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
using namespace strix::core;
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) { std::fprintf(stderr, "FAIL %s\n", what.c_str()); ++failures; }
}
struct Payload {
    const std::byte* base = nullptr;
    std::span<const float> operator()(const AdapterTensorInfo* t) const {
        if (!t) return {};
        return {reinterpret_cast<const float*>(base + t->offset), static_cast<std::size_t>(t->bytes / 4U)};
    }
};
std::vector<float> row(std::size_t n, unsigned seed, float amp) {
    std::vector<float> v(n);
    std::uint32_t s = seed * 2654435761U + 12345U;
    for (auto& x : v) { s = s * 1664525U + 1013904223U; x = amp * (static_cast<float>(s >> 8) / 8388608.0F - 1.0F); }
    return v;
}
bool finite(std::span<const float> v) {
    for (const float x : v) if (!std::isfinite(x)) return false;
    return true;
}
float rms(std::span<const float> v) { return std::sqrt(mean_square(v)); }
unsigned arg(int argc, char** argv, int i, unsigned def) {
    return argc > i ? static_cast<unsigned>(std::strtoul(argv[i], nullptr, 10)) : def;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::puts("usage: strix-loop-adapter-real-check <adapter.safetensors> [hidden first last layers T]"); return 2; }
    const unsigned hidden = arg(argc, argv, 2, 5120), first = arg(argc, argv, 3, 24), last = arg(argc, argv, 4, 39),
                   layers = arg(argc, argv, 5, 64), T = arg(argc, argv, 6, 4);
    const auto file = strix::weights::read_safetensors(argv[1]);
    std::vector<AdapterTensorInfo> infos;
    for (const auto& t : file.tensors) {
        if (t.dtype != "F32") { std::fprintf(stderr, "only F32 sidecars are checked here (%s)\n", t.name.c_str()); return 2; }
        infos.push_back(AdapterTensorInfo{t.name, t.dtype, t.shape, t.offset, t.bytes});
    }
    LoopSpec spec;
    spec.declared = true; spec.layers = layers; spec.first = first; spec.last = last; spec.passes_max = 8;
    const auto plan = spec.plan(T);
    const auto m = map_loop_adapter(std::move(infos), plan, hidden);
    const Payload P{reinterpret_cast<const std::byte*>(file.storage->data())};
    std::printf("adapter: %zu tensors, %llu params, ranks entry %u mixer %u lora %u, rows %u, anchor %u\n",
                m.tensors.size(), static_cast<unsigned long long>(m.parameters), m.entry_rank, m.mixer_rank,
                m.lora_rank, m.conditioning_rows, m.anchor_layer);
    const auto mean = [](std::span<const float> v) { double s = 0; for (const float x : v) s += x; return s / static_cast<double>(v.size()); };
    check(std::fabs(mean(P(m.entry.norm_a)) - 1.0) < 0.5 && std::fabs(mean(P(m.entry.norm_s)) - 1.0) < 0.5,
          "entry norm weights near 1 (payload offsets)");
    const std::size_t H = hidden;
    const auto anchor = row(H, 1, 1.0F);
    auto m_prev = row(H, 2, 1.2F);
    std::vector<float> gs(H), gm(H), g(H), dk(H), x(H), scratch(4 * H + 256), prev_gs;
    const unsigned trained = 4;  // T_max of the checkpoint json
    std::vector<float> m_penult;
    AdapterSlots prev_slot{99, 99};
    for (unsigned p = 1; p < T; ++p) {
        const auto slot = adapter_slots(p, T, m.conditioning_rows, trained);
        fold_gate(P(m.entry.g_state_base), P(m.entry.g_state_pass), P(m.entry.g_state_rem), slot, true, gs);
        fold_gate(P(m.entry.g_mix_base), P(m.entry.g_mix_pass), P(m.entry.g_mix_rem), slot, false, gm);
        if (!prev_gs.empty() && (slot.pass != prev_slot.pass || slot.remaining != prev_slot.remaining))
            check(gs != prev_gs, "pass gates differ between distinct slots");
        prev_slot = slot;
        prev_gs = gs;
        entry_row_reference(anchor, m_prev, {P(m.entry.norm_a), P(m.entry.norm_s), P(m.entry.entry_a),
                                             P(m.entry.entry_b), gs, gm}, x, scratch);
        const float entry_ratio = rms(x) / rms(anchor);
        check(finite(x) && entry_ratio > 0.25F && entry_ratio < 4.0F, "entry row finite, RMS near anchor");
        double lora_rel = 0, fold_err = 0;
        for (const auto& l : m.layers) {
            if (!l.core) continue;
            const auto& mx = *l.mixer;
            fold_gate(P(mx.gamma), P(mx.gamma_pass), P(mx.gamma_rem), slot, false, g);
            fold_gate(P(mx.delta_kappa), P(mx.dkappa_pass), P(mx.dkappa_rem), slot, false, dk);
            mixer_row_reference(x, m_prev, {P(mx.norm), P(mx.mix_a), P(mx.mix_b), g, dk}, scratch);
            check(finite(x), "mixer row finite at layer " + std::to_string(l.layer));
            for (const auto& [site, lora] : l.lora) {
                const auto in = row(lora.in, l.layer * 16U + static_cast<unsigned>(site), 1.0F);
                std::vector<float> sc(lora.rank), y(lora.out), y2(lora.out), bf(lora.out * lora.rank), ones(lora.rank, 1.F);
                lora_rank_scale(32.0F, P(lora.pass_delta), P(lora.rem_delta), slot, sc);
                low_rank_row(in, P(lora.a), P(lora.b), sc, y, scratch, false);
                const auto b = P(lora.b);
                for (std::size_t o = 0; o < lora.out; ++o)
                    for (std::size_t r = 0; r < lora.rank; ++r) bf[o * lora.rank + r] = b[o * lora.rank + r] * sc[r];
                low_rank_row(in, P(lora.a), bf, ones, y2, scratch, false);
                double e = 0;
                for (std::size_t o = 0; o < lora.out; ++o) e = std::max(e, double(std::fabs(y[o] - y2[o])) / (rms(y) + 1e-12));
                fold_err = std::max(fold_err, e);
                lora_rel = std::max(lora_rel, double(rms(y)));
                check(finite(y), "core LoRA finite");
            }
        }
        check(fold_err < 1e-4, "per-rank scale == scale folded into B");
        std::printf("pass %u slots (%u,%u): tanh(g_state) mean %.4f, g_mix rms %.4f, entry rms/anchor %.4f, "
                    "after mixers rms %.4f, max core-LoRA rms %.4f, fold err %.2e\n",
                    p, slot.pass, slot.remaining, mean(gs), double(rms(gm)), double(entry_ratio), double(rms(x)),
                    lora_rel, fold_err);
        m_penult = m_prev;
        m_prev = x;  // stand-in for the core layers (not run here)
    }
    std::vector<float> out(H);
    loopcd_row_reference(m_prev, m_penult, T >= 3 ? 0.15F : 0.0F, true, out);
    check(finite(out) && std::fabs(rms(out) - rms(m_prev)) < 1e-3F * rms(m_prev), "extrapolation keeps the RMS");
    for (const auto& l : m.layers) {
        if (l.core) continue;
        for (const auto& [site, lora] : l.lora) {
            const auto in = row(lora.in, 7U + l.layer, 1.0F);
            std::vector<float> sc(lora.rank), y(lora.out);
            lora_rank_scale(32.0F, {}, {}, {}, sc);
            low_rank_row(in, P(lora.a), P(lora.b), sc, y, scratch, false);
            check(finite(y), "coda LoRA finite at layer " + std::to_string(l.layer));
        }
    }
    std::puts(failures == 0 ? "strix-loop-adapter-real-check PASS" : "strix-loop-adapter-real-check FAIL");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
