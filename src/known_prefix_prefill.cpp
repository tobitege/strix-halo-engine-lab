#include "strix/known_prefix_prefill.hpp"
#include "strix/q51_known_rows.hpp"
#include "strix/compact_stage_images.hpp"
#include "strix/known_prefill_limits.hpp"
#include "strix/ctx_exact_memory.hpp"
#include "strix/env_flags.hpp"
#include "strix/indexed_attention_workspace.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "strix/levers.hpp"

namespace strix {
namespace {
void require(bool condition,const char* message) {if(!condition) throw std::invalid_argument(message);}
std::uint64_t add(std::uint64_t a,std::uint64_t b) {
    if(b>UINT64_MAX-a) throw std::overflow_error("known prefill storage overflow");
    return a+b;
}
std::uint64_t multiply(std::uint64_t a,std::uint64_t b) {
    if(b&&a>UINT64_MAX/b) throw std::overflow_error("known prefill storage overflow");
    return a*b;
}
// A rejected workspace names its terms: T, the bytes needed and per row, the budget, the layout in force
// and the largest per-row buffers, so the failing term is visible without a debugger (issue 758).
[[noreturn]] void workspace_budget_exceeded(const KnownPrefillRequest& request,const KnownWindowArena& arena,
    std::uint64_t needed,std::uint64_t external_qsa_score_bytes,bool terminal_logits,const char* check) {
    std::vector<std::pair<std::uint64_t,std::string>> rows;
    for(std::size_t i=0;i<arena.row_stride.size()&&i<arena.physical.allocations.size();++i) {
        const auto& use=arena.physical.allocations[i].use;
        rows.emplace_back(arena.row_stride[i],execution_use_is_logits(use)?std::string("logits"):
            "class "+std::to_string(static_cast<unsigned>(use.buffer.buffer_class))+" slot "+std::to_string(use.buffer.slot));
    }
    std::stable_sort(rows.begin(),rows.end(),[](const auto& a,const auto& b){return a.first>b.first;});
    std::string message="known prefill workspace exceeds its explicit arena budget: T = "+std::to_string(request.logical_rows)+
        " needs "+std::to_string(needed)+" bytes ("+check+", "+std::to_string(needed/request.logical_rows)+
        " per row) > --known-prefix-workspace-budget-bytes "+std::to_string(request.workspace_budget_bytes)+
        "; layout "+(external_qsa_score_bytes||terminal_logits?"compact":"uniform")+
        " (QSA score ring "+(external_qsa_score_bytes?"on":"off")+", terminal logits stripe "+(terminal_logits?"on":"off")+
        (request.exact_memory?"":"; this owner keeps per-row logits and QSA scores (HTTP serving, segmented owners)")+
        "); largest row buffers:";
    for(std::size_t i=0;i<rows.size()&&i<3U;++i) message+=(i?", ":" ")+rows[i].second+" "+std::to_string(rows[i].first);
    throw KnownPrefillBudgetExceeded(message);
}
moe_core::ExactGroupedWorkspace grouped_moe_workspace(const CompiledKnownPrefixPrefill& plan,
    const CompiledSerialExecution& serial, const ExecutionArenaPlan& base) {
    if (!plan.tile8.exact_grouped_moe || plan.tile8.h32_routed_union ||
        !known_window_has_exact_routed_union(plan.tile8, serial) || base.total_bytes > plan.workspace_budget_bytes) return {};
    const auto& g = plan.tile8.geometry;
    return moe_core::ExactGroupedGeometry{g.hidden, g.moe_intermediate, g.experts, g.top_k}.fit(
        plan.logical_rows, plan.workspace_budget_bytes - base.total_bytes, base.alignment);
}
// Grouped prompt requested and every routed-union step is an A8 union (none exact, no H32): the envelope owns them.
bool admits_a8_envelope_union(const CompiledKnownPrefixPrefill& plan, const CompiledSerialExecution& serial) {
    return plan.tile8.exact_grouped_moe && plan.tile8.routed_expert_union_steps != 0U && !plan.tile8.h32_routed_union &&
        !known_window_has_exact_routed_union(plan.tile8, serial);
}
void extend_prefill_arena(ExecutionArenaPlan& arena, const moe_core::ExactGroupedWorkspace& grouped) {
    arena.total_bytes = add(arena.total_bytes, grouped.bytes);
    arena.naive_nonaliased_bytes = add(arena.naive_nonaliased_bytes, grouped.bytes);
}
void hash(std::uint64_t& h,std::uint64_t value) {
    for(unsigned shift=0;shift<64;shift+=8) {h^=(value>>shift)&255U;h*=1099511628211ULL;}
}
void hash_arena(std::uint64_t& h,const ExecutionArenaPlan& arena) {
    hash(h,arena.alignment);hash(h,arena.total_bytes);hash(h,arena.naive_nonaliased_bytes);hash(h,arena.allocations.size());
    for(const auto& a:arena.allocations) {
        hash(h,static_cast<std::uint64_t>(a.use.buffer.buffer_class));hash(h,a.use.buffer.slot);hash(h,a.use.generation);
        hash(h,a.first_step);hash(h,a.last_step);hash(h,a.offset);hash(h,a.bytes);
    }
}
std::uint64_t metadata_payload(std::uint32_t rows,std::size_t allocations) {
    // Declared arena-vector payload, not allocator overhead/RSS. The closed
    // selection plan remains bounded at eight rows independently of T.
    return add(multiply(rows,sizeof(ExecutionArenaPlan)),add(multiply(allocations,sizeof(std::uint64_t)),
        multiply(multiply(static_cast<std::uint64_t>(rows)+1U,allocations),sizeof(ExecutionArenaAllocation))));
}
std::pair<std::uint64_t,std::uint64_t> identities(const CompiledKnownPrefixPrefill& plan) {
    std::uint64_t numerical=14695981039346656037ULL;
    for(char c:std::string_view("known-prefix-prefill-step-major-tile8-v1")) {numerical^=static_cast<unsigned char>(c);numerical*=1099511628211ULL;}
    hash(numerical,plan.tile8.window_kernel_plan_identity);hash(numerical,plan.logical_rows);hash(numerical,8U);
    if (plan.tile8.h32_routed_union) hash(numerical,0x483332574d4d4131ULL); // H32WMMA1
    if (known_prefill_a8_envelope_runs(plan)) {
        hash(numerical,0x4138454e56454c31ULL); // A8ENVEL1
        if (plan.a8_envelope_min_rows) {hash(numerical,0x4138454e56534331ULL);hash(numerical,plan.a8_envelope_min_rows);} // A8ENVSC1
    } else if (plan.a8_envelope_union) hash(numerical,0x4138534552525731ULL); // A8SERRW1: every step runs the serial A8 rows
    hash(numerical,static_cast<std::uint64_t>(plan.output_policy));
    for(auto row:plan.logit_row_indices) hash(numerical,row);
    auto execution=numerical;hash(execution,plan.tile8.window_execution_identity);hash_arena(execution,plan.arena.physical);
    if (plan.qsa_score_ring_rows) {
        hash(execution,plan.qsa_score_ring_rows);hash(execution,plan.qsa_score_ring_workspace_bytes);
    }
    if (plan.exact_grouped_moe.chunk_rows) hash(execution,plan.exact_grouped_moe.chunk_rows);
    for(auto stride:plan.arena.row_stride) hash(execution,stride);
    // Row r's view is row 0's plus r strides (validate_compiled_known_prefix_prefill checks every row before any
    // block runs), so physical arena, strides, T and row 0 determine all T views. Hashing each of the T views
    // byte-serially cost about 40 ms per evaluation at T = 1024 (three evaluations per prompt).
    hash(execution,plan.arena.row_view.size());
    if(!plan.arena.row_view.empty()) hash_arena(execution,plan.arena.row_view.front());
    require(execution&&numerical&&execution!=plan.tile8.window_execution_identity&&numerical!=plan.tile8.window_kernel_plan_identity,
        "known prefill identity is zero or collides with the closed window");return {execution,numerical};
}
}
bool known_prefill_a8_envelope_runs(const CompiledKnownPrefixPrefill& plan) noexcept {
    return plan.a8_envelope_union && q51_known_rows::a8_envelope_step_in_scope(plan.logical_rows, plan.a8_envelope_min_rows);
}
KnownPrefillMoeRows known_prefill_moe_rows(const CompiledKnownPrefixPrefill& plan,
    bool full_moe, bool a8_q51, bool a8_q80, bool prompt_wmma) noexcept {
    const bool expert_union = plan.tile8.routed_expert_union_steps != 0U;
    if (q51_known_rows::prefill_csr_enabled(full_moe, expert_union, a8_q51, a8_q80, plan.logical_rows))
        return KnownPrefillMoeRows::a8_csr;
    if (full_moe && expert_union && (plan.exact_grouped_moe.chunk_rows || plan.a8_envelope_union ||
            (plan.tile8.h32_routed_union && prompt_wmma)))
        return KnownPrefillMoeRows::grouped;
    return KnownPrefillMoeRows::tiled;
}
std::uint64_t compact_qsa_input_savings(const ModelContract& model, bool compact_output, CompactPrefillAdmission admission) {
    require_compact_qsa_inputs_admitted(admission);
    if (admission != CompactPrefillAdmission::admitted || model.bytes_fp32 != sizeof(float)) return 0U;
    const auto output = build_indexed_attention_workspace_layout(model, 256, false, 1, true, compact_output);
    const auto compact = build_indexed_attention_workspace_layout(model, 256, false, 1, true, compact_output, true);
    const auto output_only = compact_output ? output : build_indexed_attention_workspace_layout(model, 256, false, 1, true, true);
    // The row allocation size encodes the physical layout. It must not alias an incumbent layout.
    return compact.total_bytes < output.total_bytes && compact.total_bytes != output_only.total_bytes ?
        output.total_bytes - compact.total_bytes : 0U;
}
CompiledKnownPrefixPrefill compile_known_prefix_prefill(const ModelContract& model,const CompiledSerialExecution& serial,
    const ModelManifest& manifest,const ExecutionTensorAccessPlan& access,const KnownPrefillRequest& request) {
    require(request.logical_rows>=16U&&request.logical_rows<=known_prefill_max_rows,("known prefill rows must be within "+known_prefill_rows_range()).c_str());
    require(request.workspace_budget_bytes&&request.host_metadata_payload_budget_bytes,"known prefill requires explicit workspace and host metadata budgets");
    validate_known_window_output_policy(request.output_policy);
    // Refuse a lever the binary cannot serve here, before any arena or launch is prepared (any T, any entry).
    const auto input_admission=compact_qsa_inputs_admission(request.compact_prefill_storage_built);
    require_compact_qsa_inputs_admitted(input_admission);
    const auto payload=metadata_payload(request.logical_rows,serial.arena.allocations.size());
    if(payload>request.host_metadata_payload_budget_bytes)
        throw KnownPrefillBudgetExceeded("known prefill host metadata payload exceeds its budget: T = "+std::to_string(request.logical_rows)+
            " needs "+std::to_string(payload)+" bytes (--known-prefix-host-metadata-budget-bytes "+
            std::to_string(request.host_metadata_payload_budget_bytes)+")");
    CompiledKnownPrefixPrefill plan;plan.logical_rows=request.logical_rows;plan.output_policy=request.output_policy;
    plan.workspace_budget_bytes=request.workspace_budget_bytes;plan.host_metadata_payload_budget_bytes=request.host_metadata_payload_budget_bytes;
    plan.host_metadata_payload_bytes=payload;
    KnownWindowRequest tile;tile.logical_rows=8;tile.r2_shared_expert=request.r2_shared_expert;
    tile.r2_gdn=request.r2_gdn;tile.r2_gdn_f32_gates=request.r2_gdn_f32_gates;
    // All-Q8 GDN layers run the T-row entry (64-row Q8 sites + one core launch per chunk) instead of R2 pair tiles.
    // r2_gdn_f32_gates is the owner's promise of the wide GDN entries (the HIP owner installs the F32-gate and the
    // all-Q8 rows8/T-row entries together). Default on since the device identity (allin56 g22c, gfx1151, Qwen4 G5 and
    // UD-Q4_K_XL 8K EXACT: logits bitwise equal to the pair-tile path, prefill -35 %); STRIX_PREFILL_GDN_Q8_ROWS=0 keeps pairs.
    static const bool gdn_q8_rows=strix::envcfg::flag("STRIX_PREFILL_GDN_Q8_ROWS",true);
    tile.r2_gdn_q8_gate_rows=request.r2_gdn&&request.r2_gdn_f32_gates&&gdn_q8_rows;tile.routed_expert_union=request.routed_expert_union;
    tile.router_rows=request.router_rows;tile.combine_inject_rows=request.combine_inject_rows;
    tile.rows_hyper_mix=request.rows_hyper_mix;tile.qsa_rows=request.qsa_rows;tile.rows_ple=request.rows_ple;
    require(!request.lm_head_rows||request.output_policy==KnownWindowOutputPolicy::all_rows,
        "known prefill multi-row LM head requires the all-rows output policy");
    tile.lm_head_rows=request.lm_head_rows;
    tile.exact_grouped_moe=request.exact_grouped_moe;
    // Preserve complete tile admission even when this T request omits heads.
    plan.tile8=compile_known_prefix_window(model,serial,manifest,access,tile);
    require(known_window_has_promoted_steps(plan.tile8),"known prefill requires an actual admitted multi-row projection entry");
    if(request.exact_memory && request.full_qsa_score_ring_entry && request.qsa_rows && plan.tile8.qsa_rows_steps==model.full_attention_layers && request.logical_rows%8U==0 && !serial.device_graph_inputs &&
        model.indexer_compress_ratio==4 && request.output_policy!=KnownWindowOutputPolicy::all_rows && qsa_score_ring_enabled()) {
        plan.external_qsa_score_bytes=build_indexed_attention_workspace_layout(model).block_scores_bytes;
        // Effective positions (YaRN extends them), as the block-score layout and the serial validation use.
        const QsaScoreRingGeometry geometry(model.effective_max_positions(),model.indexer_compress_ratio,
            request.qsa_score_ring_rows ? request.qsa_score_ring_rows :
                qsa_score_ring_rows_override(::strix::levers::raw("STRIX_QSA_SCORE_RING_ROWS")));
        plan.qsa_score_ring_rows=geometry.rows;
        plan.qsa_score_ring_workspace_bytes=geometry.total_bytes();
    }
    // Only the full-T QSA owner may bind the smaller image. Closed windows,
    // decode, MTP, capture and optional-entry callers retain their FP32 ABI.
    if (request.compact_stage_images && model.bytes_fp32 == sizeof(float) &&
        plan.external_qsa_score_bytes && serial.arena.alignment == 256U) {
        const bool compact_output = compact_stage_images_enabled();
        const auto full = build_indexed_attention_workspace_layout(model, 256, false, 1, true);
        const auto output = compact_output ? build_indexed_attention_workspace_layout(model, 256, false, 1, true, true) : full;
        plan.compact_qsa_output_savings = full.total_bytes - output.total_bytes;
        plan.compact_qsa_input_savings = compact_qsa_input_savings(model, compact_output, input_admission);
    }
    // AT-233: the decode split-K extent (tail of the serial row workspace, execution_buffers.cpp) serves one-row
    // decode and the 2/4/8-row verify windows only. Packed prefill rows drop it and keep the split-off row bytes.
    if (serial.qsa_split_partials) plan.qsa_split_partials_trim = qsa_split_partials_bytes(model, 256);
    static const char* const dump=::strix::levers::process_raw("STRIX_QRTX_STEP_DUMP"); // R2-13: read once
    plan.terminal_logits_arena=request.exact_memory && !serial.device_graph_inputs &&
        request.output_policy!=KnownWindowOutputPolicy::all_rows && (!dump || !*dump) &&
        ctx_exact_memory_enabled("STRIX_TERMINAL_LOGITS_ARENA");
    // Every stripe/interval scales uniformly from the closed eight-row arena.
    // Its offsets are multiples of eight alignments, including odd T shapes.
    require(plan.tile8.arena.physical.total_bytes%8U==0U,"known prefill tile arena cannot be uniformly scaled");
    if(!plan.external_qsa_score_bytes && !plan.terminal_logits_arena && !plan.qsa_split_partials_trim) {
        const auto uniform=multiply(plan.tile8.arena.physical.total_bytes/8U,request.logical_rows);
        if(uniform>request.workspace_budget_bytes)
            workspace_budget_exceeded(request,plan.tile8.arena,uniform,0U,false,"eight-row tile scaled to T");
    }
    plan.arena=build_known_prefill_arena(serial.arena,serial.arena.alignment,request.logical_rows,
        plan.external_qsa_score_bytes,plan.terminal_logits_arena,true,
        add(add(plan.compact_qsa_output_savings,plan.compact_qsa_input_savings),plan.qsa_split_partials_trim));
    if(plan.arena.physical.total_bytes>request.workspace_budget_bytes)
        workspace_budget_exceeded(request,plan.arena,plan.arena.physical.total_bytes,plan.external_qsa_score_bytes,
            plan.terminal_logits_arena,"packed T-row arena");
    plan.exact_grouped_moe=grouped_moe_workspace(plan,serial,plan.arena.physical);
    if (plan.tile8.exact_grouped_moe && !plan.tile8.h32_routed_union && !plan.exact_grouped_moe.chunk_rows &&
        known_window_has_exact_routed_union(plan.tile8,serial))
        throw KnownPrefillBudgetExceeded("known prefill workspace budget leaves no room for one exact grouped MoE row");
    extend_prefill_arena(plan.arena.physical,plan.exact_grouped_moe);
    plan.a8_envelope_union=admits_a8_envelope_union(plan,serial);
    plan.a8_envelope_min_rows=plan.a8_envelope_union?q51_known_rows::a8_envelope_min_rows_requested():0U;
    for(std::uint32_t row=0;row<request.logical_rows;++row)
        if(known_window_produces_logits(request.output_policy,row,request.logical_rows)) plan.logit_row_indices.push_back(row);
    const auto [execution,numerical]=identities(plan);plan.prefill_execution_identity=execution;plan.prefill_kernel_plan_identity=numerical;
    return plan;
}
void validate_compiled_known_prefix_prefill(const CompiledKnownPrefixPrefill& plan,const CompiledSerialExecution& serial) {
    require(plan.logical_rows>=16U&&plan.logical_rows<=known_prefill_max_rows,("known prefill rows must be within "+known_prefill_rows_range()).c_str());
    validate_compiled_known_prefix_window(plan.tile8,serial);
    require(plan.tile8.logical_rows==8U&&plan.tile8.output_policy==KnownWindowOutputPolicy::all_rows&&
        known_window_has_promoted_steps(plan.tile8),"known prefill selection must retain its complete closed tile-eight contract");
    validate_known_window_output_policy(plan.output_policy);
    require(plan.workspace_budget_bytes&&plan.arena.physical.total_bytes<=plan.workspace_budget_bytes,
        "known prefill workspace exceeds its explicit arena budget");
    require(plan.host_metadata_payload_bytes==metadata_payload(plan.logical_rows,serial.arena.allocations.size())&&
        plan.host_metadata_payload_budget_bytes&&plan.host_metadata_payload_bytes<=plan.host_metadata_payload_budget_bytes,
        "known prefill host metadata payload budget differs");
    if(plan.external_qsa_score_bytes) {
        require(qsa_score_ring_rows_valid(plan.qsa_score_ring_rows),"known prefill score ring rows differ");
        const QsaScoreRingGeometry geometry(serial.max_position_embeddings,4U,plan.qsa_score_ring_rows);
        require(plan.logical_rows%8U==0 && plan.output_policy!=KnownWindowOutputPolicy::all_rows && !serial.device_graph_inputs &&
            plan.external_qsa_score_bytes==geometry.blocks*4 && plan.qsa_score_ring_workspace_bytes==geometry.total_bytes(),
            "known prefill score ring geometry differs");
    } else require(!plan.qsa_score_ring_workspace_bytes && !plan.qsa_score_ring_rows,"known prefill unexpected score ring storage");
    require(!plan.terminal_logits_arena || (plan.output_policy!=KnownWindowOutputPolicy::all_rows && !serial.device_graph_inputs),
        "known prefill terminal arena policy differs");
    require(!plan.compact_qsa_output_savings || (plan.external_qsa_score_bytes &&
        plan.compact_qsa_output_savings % serial.arena.alignment == 0), "compact QSA output admission differs");
    require(!plan.compact_qsa_input_savings || (plan.external_qsa_score_bytes &&
        plan.compact_qsa_input_savings % serial.arena.alignment == 0), "compact QSA input admission differs");
    require((plan.qsa_split_partials_trim!=0)==serial.qsa_split_partials,"known prefill split-K extent trim differs");
    const auto image_savings=add(add(plan.compact_qsa_output_savings,plan.compact_qsa_input_savings),plan.qsa_split_partials_trim);
    const auto expected=build_known_prefill_arena(serial.arena,serial.arena.alignment,plan.logical_rows,
        plan.external_qsa_score_bytes,plan.terminal_logits_arena,false,image_savings);
    require(plan.exact_grouped_moe==grouped_moe_workspace(plan,serial,expected.physical) &&
        (!plan.tile8.exact_grouped_moe || plan.tile8.h32_routed_union || plan.exact_grouped_moe.chunk_rows ||
         !known_window_has_exact_routed_union(plan.tile8,serial)), "known prefill grouped MoE workspace differs");
    require(plan.a8_envelope_union==admits_a8_envelope_union(plan,serial) && (!plan.a8_envelope_union || !plan.exact_grouped_moe.chunk_rows),
        "known prefill A8 envelope union differs");
    require(plan.a8_envelope_min_rows==(plan.a8_envelope_union?q51_known_rows::a8_envelope_min_rows_requested():0U),
        "known prefill A8 envelope step scope differs");
    auto physical=expected.physical;
    extend_prefill_arena(physical,plan.exact_grouped_moe);
    const auto same=[](const ExecutionArenaPlan& a,const ExecutionArenaPlan& b) {
        if(a.alignment!=b.alignment || a.total_bytes!=b.total_bytes || a.naive_nonaliased_bytes!=b.naive_nonaliased_bytes ||
            a.allocations.size()!=b.allocations.size()) return false;
        for(std::size_t i=0;i<a.allocations.size();++i) {
            const auto& x=a.allocations[i];const auto& y=b.allocations[i];
            if(x.use!=y.use || x.first_step!=y.first_step || x.last_step!=y.last_step || x.offset!=y.offset || x.bytes!=y.bytes) return false;
        }
        return true;
    };
    require(same(plan.arena.physical,physical) && plan.arena.row_stride==expected.row_stride &&
        plan.arena.row_view.size()==plan.logical_rows,"known prefill physical arena or stripe differs");
    auto view=expected.physical;
    std::vector<std::uint64_t> row_bytes;
    for(const auto& a:expected.physical.allocations) {
        const auto* original=find_arena_allocation(serial.arena,a.use);
        require(original!=nullptr,"known prefill lost source allocation");
        auto bytes=original->bytes;
        if((plan.external_qsa_score_bytes || image_savings) && a.use.buffer.buffer_class==ExecutionBufferClass::indexed_attention_workspace)
            bytes-=(plan.external_qsa_score_bytes+serial.arena.alignment-1)/serial.arena.alignment*serial.arena.alignment + image_savings;
        row_bytes.push_back(bytes);
    }
    for(std::uint32_t r=0;r<plan.logical_rows;++r) {
        for(std::size_t i=0;i<view.allocations.size();++i) {
            view.allocations[i].offset=add(expected.physical.allocations[i].offset,multiply(r,expected.row_stride[i]));
            view.allocations[i].bytes=plan.terminal_logits_arena && execution_use_is_logits(view.allocations[i].use) && r+1U!=plan.logical_rows?0U:row_bytes[i];
        }
        require(same(plan.arena.row_view[r],view),"known prefill row arena differs");
    }
    std::vector<std::uint32_t> logits;
    for(std::uint32_t row=0;row<plan.logical_rows;++row)
        if(known_window_produces_logits(plan.output_policy,row,plan.logical_rows)) logits.push_back(row);
    require(logits==plan.logit_row_indices,"known prefill output row mapping differs");
    const auto [execution,numerical]=identities(plan);
    require(execution==plan.prefill_execution_identity&&numerical==plan.prefill_kernel_plan_identity&&
        execution!=serial.execution_identity,"known prefill execution or numerical identity differs");
}
} // namespace strix
