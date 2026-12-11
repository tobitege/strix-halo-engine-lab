#include "strix/attn/rounded_stage_image.hpp"
#include "strix/compact_stage_images.hpp"
#include "strix/execution_arena.hpp"
#include "strix/indexed_attention_workspace.hpp"
#include "strix/numeric/bf16_bits.hpp"
#include "strix/q8_weight_projection_organization.hpp"

#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void check(bool value, const char* why) { if (!value) throw std::runtime_error(why); }
}
int main() {
    using namespace strix;
    check(compact_stage_images_requested(nullptr), "default on");
    check(!compact_stage_images_requested("0"), "explicit off");
    for (const char* value : {"", "1", "false"})
        check(compact_stage_images_requested(value), "nonzero policy enables");
    for (const char* value : {"0", "00", "0x0"})
        check(!compact_stage_images_requested(value), "zero-leading values disable consistently");
    check(compact_qsa_inputs_requested(nullptr, true) && !compact_qsa_inputs_requested(nullptr, false) &&
        !compact_qsa_inputs_requested("0") && compact_qsa_inputs_requested("1"),
        "inputs are on unless switched off with 0; unset follows the storage build");
    // Every BF16 bit pattern: both zero signs, subnormals, infinities, signaling
    // and quiet NaNs, both signs and every payload. No floating arithmetic.
    float legacy_values[4]{};
    std::uint16_t compact_values[4]{};
    const RoundedStageImage legacy_writer(legacy_values);
    const RoundedStageImage compact_writer(compact_values);
    const ConstRoundedStageImage legacy_reader(legacy_values);
    const ConstRoundedStageImage compact_reader(compact_values);
    for (unsigned upper=0;upper<65536U;++upper) {
        const auto word=static_cast<std::uint16_t>(upper);
        check(widen_compact_bits(compact_rounded_bits(widen_compact_bits(word))) == (upper<<16U), "all BF16 bits round-trip");
        for (unsigned lower : {0U,1U,0x7fffU,0x8000U,0xffffU}) {
            const auto raw=(upper<<16U)|lower;
            // Exactly the incumbent integer RNE, including its wrap/payload
            // behavior for NaNs. Compaction must not substitute canonical NaNs.
            const auto rounded=(raw+0x7fffU+((raw>>16U)&1U))&0xffff0000U;
            check(widen_compact_bits(compact_rounded_bits(rounded))==rounded, "producer rounding bits survive storage");
            const auto value = numeric::bf16_bits::round_bf16(std::bit_cast<float>(raw));
            const auto lane = upper % 4U;
            legacy_writer[lane] = value;
            compact_writer[lane] = value;
            const auto incumbent = std::bit_cast<std::uint32_t>(legacy_reader[lane]);
            check(incumbent == rounded && std::bit_cast<std::uint32_t>((compact_reader + lane)[0]) == incumbent,
                "QSA reader gets the incumbent projected or normalized bits");
            check(numeric::bf16_bits::float_to_bf16(compact_reader[lane]) ==
                numeric::bf16_bits::float_to_bf16(legacy_reader[lane]), "KV append sees identical inputs");
        }
    }
    const auto model=ModelContract::qwen38_flash_next();
    const auto fp32=build_indexed_attention_workspace_layout(model,256,false,1,true);
    const auto compact=build_indexed_attention_workspace_layout(model,256,false,1,true,true);
    check(compact.compact_attention_output && !fp32.compact_attention_output, "explicit physical layout policy");
    check(compact.attention_output_bytes*2U==fp32.attention_output_bytes, "half-size image");
    check(compact.attention_output_offset==fp32.attention_output_offset &&
        compact.attention_scores_offset==fp32.attention_scores_offset && compact.q_gate_offset==fp32.q_gate_offset,
        "raw projections and scores keep their FP32 layout");
    const auto inputs_only = build_indexed_attention_workspace_layout(model, 256, false, 1, true, false, true);
    const auto inputs_output = build_indexed_attention_workspace_layout(model, 256, false, 1, true, true, true);
    for (const auto* input_layout : {&inputs_only, &inputs_output}) {
        check(input_layout->compact_qsa_inputs &&
            input_layout->q_gate_bytes * 2U == fp32.q_gate_bytes &&
            input_layout->current_k_bytes * 2U == fp32.current_k_bytes &&
            input_layout->current_v_bytes * 2U == fp32.current_v_bytes, "q+gate, k and v occupy half the bytes");
        check(input_layout->index_query_offset == fp32.index_query_offset &&
            input_layout->current_index_key_offset == fp32.current_index_key_offset &&
            input_layout->attention_scores_bytes == fp32.attention_scores_bytes, "indexer and score retain their ABI");
    }
    const auto input_savings = fp32.total_bytes - inputs_only.total_bytes;
    check(input_savings == 26624U && compact.total_bytes - inputs_output.total_bytes == input_savings,
        "QKV savings compose with compact output");

    const auto dim = model.head_dim;
    const auto width = model.attention_heads * dim * 2U;
    std::vector<std::uint16_t> q_gate(width);
    const RoundedStageImage q_gate_write(q_gate.data());
    const ConstRoundedStageImage q_gate_read(q_gate.data());
    for (std::uint64_t i = 0; i < width; ++i)
        q_gate_write[i] = numeric::bf16_bits::bf16_to_float(static_cast<std::uint16_t>(i));
    for (std::uint64_t head = 0; head < model.attention_heads; ++head) {
        const auto base = head * dim * 2U;
        const auto q = q_gate_write + base;
        for (std::uint64_t feature = 0; feature < dim; ++feature)
            q[feature] = -1.0F; // rounded norm/RoPE image, gate is interleaved but untouched
        const auto gate = q_gate_read + base + dim;
        for (std::uint64_t feature = 0; feature < dim; ++feature) {
            check((q_gate_read + base)[feature] == -1.0F, "query reads in-place norm stores");
            check(std::bit_cast<std::uint32_t>(gate[feature]) == (base + dim + feature) << 16U,
                "gate reader uses the correct element stride after in-place query norm");
        }
    }
    auto invalid=model;invalid.bytes_fp32=1U;
    bool bad_container=false;
    try { (void)build_indexed_attention_workspace_layout(invalid,256,false,1,true,true); }
    catch(const std::invalid_argument&) { bad_container=true; }
    check(bad_container,"compact layout refuses non-FP32 containers");
    const auto savings=fp32.total_bytes-compact.total_bytes;
    check(savings==12288U, "pinned per-row savings");
    check(savings*32768U==402653184U,"32K logical output-image bytes saved");
    ExecutionArenaPlan serial;serial.alignment=256;serial.total_bytes=fp32.total_bytes;
    ExecutionArenaAllocation a{};a.bytes=fp32.total_bytes;
    a.use.buffer.buffer_class=ExecutionBufferClass::indexed_attention_workspace;
    serial.allocations.push_back(a);
    for (unsigned rows : {40U,8192U}) {
        const auto old=build_known_prefill_arena(serial,256,rows);
        const auto small=build_known_prefill_arena(serial,256,rows,0,false,true,savings);
        check(old.physical.total_bytes-small.physical.total_bytes==savings*rows, "arena removes actual storage");
        check(small.row_view.back().allocations[0].offset+compact.total_bytes==small.physical.total_bytes,
            "last row ends at the compact arena boundary");
        check(small.row_stride[0]==compact.total_bytes && small.row_view[0].allocations[0].bytes==compact.total_bytes,
            "physical price and row view agree");
    }
    bool rejected=false;
    try { (void)build_known_prefill_arena(serial,256,40,0,false,true,UINT64_MAX); }
    catch (const std::exception&) { rejected=true; }
    check(rejected,"invalid savings cannot underflow");
    using namespace q8_weight_projection_organization;
    const View input{0x10000U,6144U*2U}, weights{0x100000U,6144U/32U*34U*256U}, output{0x400000U,512U};
    validate_fp32_bf16_views(6144,256,input,weights,output,true);
    rejected=false;
    try { validate_fp32_bf16_views(6144,256,input,weights,output); }
    catch (const std::invalid_argument&) { rejected=true; }
    check(rejected,"legacy validator retains FP32 extent checks");
    rejected=false;
    try { validate_fp32_bf16_views(6144,256,input,weights,{input.address,512U},true); }
    catch (const std::invalid_argument&) { rejected=true; }
    check(rejected,"compact validator retains alias checks");
    std::cout << "compact stage-image parsing, special bits and layouts passed\n";
}
