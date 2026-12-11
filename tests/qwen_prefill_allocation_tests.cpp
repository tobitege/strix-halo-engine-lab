#include "strix/lowprec/capability.hpp"
#include "strix/qwen/prefill_allocation.hpp"

#include "moe_core/grouped_iu4a4_contract.hpp"
#include "strix/qwen35/config.hpp"

#include <cstdlib>
#include <sstream>

namespace {

void check(bool condition) {
    if (!condition) std::abort();
}

using strix::weight::PrefillAllocation;
using strix::profile::Name;
using namespace strix::qwen::prefill_lowbit;
using Width = PrefillAllocation::Width;

constexpr std::string_view header = "tensor\tformat\tbytes\tcoder\n";

PrefillAllocation allocation(std::string_view rows) {
    std::istringstream input(std::string(header) + std::string(rows));
    return PrefillAllocation::read(input);
}

void rejects(std::string_view rows) {
    try {
        (void)allocation(rows);
    } catch (const std::invalid_argument&) {
        return;
    }
    std::abort();
}

}  // namespace

int main() {
    static_assert(!PrefillAllocation::eligible(Name::standard));
    static_assert(!PrefillAllocation::eligible(Name::quality));
    static_assert(PrefillAllocation::eligible(Name::fast));
    static_assert(PrefillAllocation::eligible(Name::turbo));
    // An exact request never opens the experimental plan, even when the
    // runner supplied the environment used for its FAST/TURBO arms.
    check(!from_environment(PrefillAllocation::eligible(Name::standard)));
    check(strix::envcfg::registered().empty());
    static_assert(cuda_dense_rows(false, 64U) && !cuda_dense_rows(false, 63U));
    static_assert(!cuda_dense_rows(true, 512U));
    static_assert(cuda_expert_rows(512U) && !cuda_expert_rows(511U));

    const auto plan = allocation(
        "blk.1.attn_qkv.weight\tq4\t4096\timportance\r\n"
        "blk.1.attn_gate.weight\tq4\t4096\trtn\n"
        "blk.1.ssm_out.weight\tkeep\t8192\t\n"
        "blk.1.ffn_gate_shexp.weight\tq4\t4096\trtn\n"
        "blk.1.ffn_up_shexp.weight\tq4\t4096\trtn\n"
        "blk.1.ffn_down_shexp.weight\tq4\t4096\tfeedback\n"
        "blk.1.ffn_gate_exps.weight\tsp3\t4096\trtn\n"
        "blk.1.ffn_up_exps.weight\tsp3\t4096\trtn\n"
        "blk.1.ffn_down_exps.weight\tsp2\t4096\trtn\n"
        "blk.3.attn_q.weight\tq4\t4096\trtn\n"
        "blk.3.attn_k.weight\tkeep\t8192\t\n"
        "blk.3.attn_v.weight\tq4\t4096\trtn\n"
        "blk.3.attn_output.weight\tq6\t6144\trtn\n");

    const auto gdn = bind(plan, 1, Width::four);
    check(gdn.gdn_in && !gdn.gdn_out && !gdn.attention_in && !gdn.attention_out);
    check(gdn.shared_expert && gdn.routed_experts);
    const auto qsa = bind(plan, 3, Width::four);
    check(!qsa.attention_in && !qsa.attention_out && !qsa.routed_experts);
    // The A8 candidate keeps weight storage and can use a q6 allocation
    // entry. The CUDA FP4 candidate requires a four-bit allocation.
    check(bind(plan, 3).attention_out);
    check(!bind(plan, 2).gdn_in);
    check(plan.identity() != allocation("blk.1.attn_qkv.weight\tkeep\t4096\t\n").identity());

    // Real Qwen 27B shapes through the shared IU4A4 shape contract. 27B is
    // dense. Its FFN does not require a routed-expert bank.
    namespace iu4 = strix::moe_core::grouped_iu4a4;
    const strix::qwen35::Config dense;
    check(iu4::supported(dense.hidden, dense.gdn_conv_channels(), false));
    check(iu4::supported(dense.gdn_v_width(), dense.hidden, false));
    check(iu4::supported(dense.hidden, dense.q_gate_width(), false));
    check(iu4::supported(dense.hidden, dense.kv_width(), false));
    check(iu4::supported(dense.hidden, dense.intermediate, true));
    check(iu4::supported(dense.intermediate, dense.hidden, false));
    check(!iu4::supported(dense.hidden - 1U, dense.kv_width(), false));
    check(!iu4::supported(dense.hidden, dense.kv_width() + 1U, false));
    using namespace strix::lowprec;
    static_assert(capabilities(device_for_gfx("gfx1151:xnack-")).supports(MatrixClass::iu4));
    static_assert(capabilities(device_for_sm(12U, 0U)).supports(MatrixClass::nvfp4));
    static_assert(!capabilities(device_for_sm(8U, 9U)).supports(MatrixClass::nvfp4));

    std::istringstream receipt(
        "layer\tclass\tformat\tbytes\tmax_rel_error\tselected\n"
        "1\trouted_experts\tkeep\t8192\t0\t0\n"
        "1\trouted_experts\tsp3\t4096\t0.2\t1\n"
        "1\tgdn_in\tkeep\t8192\t0\t1\n"
        "1\tgdn_in\tq4\t4096\t0.3\t0\n"
        "3\tattention_out\tq4\t4096\t0.2\t1\n"
        "FIT bytes=16384 native_bytes=24576 budget_bytes=16384\n");
    const auto classes = PrefillAllocation::read(receipt);
    check(bind(classes, 1, Width::four).routed_experts);
    check(!bind(classes, 1, Width::four).gdn_in);
    check(bind(classes, 3, Width::four).attention_out);
    check(!bind(classes, 3, Width::six).attention_out);

    rejects("");
    rejects("blk.1.attn_q.weight\tq5\t4\trtn\n");
    rejects("blk.1.attn_q.weight\tq4\t4\n");
    rejects("blk.1.attn_q.weight\tq4\t0\trtn\n");
    rejects("blk.1.attn_q.weight\tq4\t4\trtn\nblk.1.attn_q.weight\tkeep\t5\t\n");
}
