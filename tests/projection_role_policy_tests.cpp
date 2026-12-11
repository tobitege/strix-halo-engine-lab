// Descriptor-derived projection policies (strix/projection_role_policy.hpp) and the dense Trellis pack geometry
// (strix/dense_trellis_geometry.hpp), checked over every described Qwen contract:
// (1) the Q8 rows stepped-window admission equals the previous literal (K 6144 -> N 2560) for every K/N and for the
//     output roles of every described model; (2) the F16 tiled form-4 cutover equals the previous K 2560 for the input
//     and output roles of every described model; (3) the pack validator reproduces the previous G1 binding for
//     Flash Next (tensor names, shapes, triple count, workspace bytes, staged load) and records the other models.
#include "strix/dense_trellis_geometry.hpp"
#include "strix/model_contract.hpp"
#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/projection_role_policy.hpp"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>

#if defined(_MSC_VER)
#include <crtdbg.h>
#endif

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

namespace role = strix::projection_role;
using strix::DenseTrellisPackGeometry;
using strix::ModelContract;

// The literals the policies held before they were keyed on the described roles.
constexpr bool old_q8_stepped(std::uint32_t k, std::uint32_t n) { return k == 6144U && n == 2560U; }
constexpr bool old_f16_form3(std::uint32_t k) { return k > 2560U; }

static_assert(role::kMeasuredRoles.gdn_output() == role::View{6144U, 2560U});
static_assert(role::kMeasuredRoles.attention_output() == role::View{6144U, 2560U});
static_assert(role::kF16Form4MaxWidth == 2560U);
static_assert(strix::kDenseTrellisStagedInputs == 2560U);

role::Roles roles_of(const ModelContract& m) {
    return {static_cast<std::uint32_t>(m.hidden_size), static_cast<std::uint32_t>(m.gdn_value_heads * m.gdn_value_head_dim),
        static_cast<std::uint32_t>(m.attention_heads * m.head_dim),
        static_cast<std::uint32_t>(m.gdn_key_heads * m.gdn_key_head_dim)};
}

void q8_stepped_policy() {
    for (std::uint32_t k = 256U; k <= 16384U; k += 256U)
        for (std::uint32_t n = 256U; n <= 16384U; n += 256U)
            if (role::q8_stepped_measured(k, n) != old_q8_stepped(k, n))
                check(false, "q8 stepped admission differs at K " + std::to_string(k) + " N " + std::to_string(n));
    constexpr auto q4 = STRIX_PROJECTION_ROLES(::strix::model_data::qwen4_35b_a3b);
    for (const auto& m : ModelContract::described_qwen_contracts()) {
        const auto r = roles_of(m);
        for (const auto v : {r.gdn_output(), r.attention_output()}) {
            const bool now = role::q8_stepped_measured(v.inputs, v.outputs);
            check(now == old_q8_stepped(v.inputs, v.outputs), std::string(m.name) + " q8 stepped admission changed");
            std::printf("q8-stepped %.*s K %u N %u admitted %d\n", static_cast<int>(m.name.size()), m.name.data(), v.inputs,
                v.outputs, now ? 1 : 0);
        }
        if (m.name == ::strix::model_data::qwen4_35b_a3b::name)
            check(r.gdn_output() == q4.gdn_output() && r.attention_output() == q4.attention_output(),
                "qwen4 contract roles = its description");
    }
    check(!role::q8_stepped_measured(q4.gdn_output().inputs, q4.gdn_output().outputs), "qwen4 keeps the VOPD schedule");
}

void f16_form_policy() {
    for (std::uint32_t k = 32U; k <= 16384U; k += 32U)
        check((k > role::kF16Form4MaxWidth) == old_f16_form3(k), "f16 form cutover differs at K " + std::to_string(k));
    for (const auto& m : ModelContract::described_qwen_contracts()) {
        const auto r = roles_of(m);
        for (const std::uint32_t k : {r.input_width(), r.gdn_output().inputs, r.attention_output().inputs}) {
            const bool form3 = k > role::kF16Form4MaxWidth;
            check(form3 == old_f16_form3(k), std::string(m.name) + " f16 form cutover changed");
            std::printf("f16-form %.*s K %u default-form %u\n", static_cast<int>(m.name.size()), m.name.data(), k, form3 ? 3U : 4U);
        }
    }
}

void trellis_pack_geometry() {
    const auto f = DenseTrellisPackGeometry::of(ModelContract::qwen38_flash_next());
    check(f.refusal() == nullptr, "flash next pack geometry admitted");
    check(f.hidden == 2560U && f.layers == 48U && f.pack_tensors() == 144U, "flash next pack H / blocks / triples");
    for (std::uint64_t l = 0; l < f.layers; ++l) {
        const bool old_q = l % 4U == 3U;
        check(f.attention_layer(l) == old_q && f.outputs(l) == (old_q ? 12288U : 6144U) &&
              std::string(f.tensor(l)) == (old_q ? ".attn_q.weight" : ".attn_gate.weight"),
              "flash next pack layer " + std::to_string(l));
    }
    check(f.transform_bytes() == 8ULL * 2560U * 4U && f.partial_bytes() == 4ULL * 8U * 12288U * 4U, "flash next workspace bytes");
    check(strix::dense_trellis_staged_member(static_cast<std::uint32_t>(f.hidden)), "flash next keeps the staged load");
    for (const auto& m : ModelContract::described_qwen_contracts()) {
        const auto g = DenseTrellisPackGeometry::of(m);
        const char* refusal = g.refusal();
        std::printf("trellis-pack %.*s H %llu blocks %llu N gdn %llu attn %llu triples %llu staged %d geometry %s\n",
            static_cast<int>(m.name.size()), m.name.data(), static_cast<unsigned long long>(g.hidden),
            static_cast<unsigned long long>(g.layers), static_cast<unsigned long long>(g.gdn_outputs),
            static_cast<unsigned long long>(g.attention_outputs), static_cast<unsigned long long>(g.pack_tensors()),
            strix::dense_trellis_staged_member(static_cast<std::uint32_t>(g.hidden)) ? 1 : 0, refusal ? refusal : "admitted");
        if (m.name == ::strix::model_data::qwen4_35b_a3b::name)
            check(refusal == nullptr && g.hidden == 2048U && g.gdn_outputs == 4096U && g.attention_outputs == 8192U &&
                  !strix::dense_trellis_staged_member(static_cast<std::uint32_t>(g.hidden)),
                  "qwen4 pack geometry (generic projection kernel)");
    }
    DenseTrellisPackGeometry odd = f;
    odd.hidden = 2600U;
    check(odd.refusal() != nullptr, "a width off the 128 tiles is refused");
    odd = f;
    odd.layers = 65U;
    check(odd.refusal() != nullptr, "more blocks than the used-layer mask are refused");
}
} // namespace

int main() {
#if defined(_MSC_VER)
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
    _CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ASSERT, _CRTDBG_FILE_STDERR);
#endif
    try {
        q8_stepped_policy();
        f16_form_policy();
        trellis_pack_geometry();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    if (failures) return 1;
    std::puts("projection role policy tests passed");
    return 0;
}
