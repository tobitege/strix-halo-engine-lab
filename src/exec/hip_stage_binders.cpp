// Host half of the spec binders (hip_stage_binders.hpp): the launcher tables each binder set serves, the name-only
// binders of the host coverage test, and the port addresses of a launch request.
#include "exec/hip_stage_binders.hpp"

#include <stdexcept>
#include <string>

namespace strix::exec {
namespace {

// models/spec/hy4-flash.toml: every catalogue row it lowers to (data/catalog/hip_decode.toml) and its native commands.
// Same order as kEntries of hip_binders_hy4.hip.
constexpr HipBinderName kHy4[] = {
    {"strix::launch_hip_embedding_rows", "fp32.copies"},
    {"strix::ops::glu::launch_epilogue", "round_bf16"},
    {"strix::ops::norm::rmsnorm_kernel", "fp32_gain.256"},
    {"strix::q8_rows::launch", "linear_f32"},
    {"strix::launch_hip_dense_rows", "fp32_store"},
    {"strix::q8_rows::launch_heads_f32", "heads.f32"},
    {"strix::ops::rope::launch", "bf16_round"},
    {"strix::attn_core::cache_rows::store_rows", "bf16"},
    {"native", "copy"},
    {"native", "clear"},
    {"native", "upload"},
    {"strix::engram::hip::enqueue_row_prep", "head_rms_bf16"},
    {"strix::engram::hip::enqueue_inject", "normalized_bf16"},
    {"strix::core::hc::enqueue_mixes", "f32_fn"},
    {"strix::core::hc::enqueue_collapse", "f32"},
    {"strix::core::hc::enqueue_expand", "f32"},
    {"strix::attn_core::group_pool::pool_groups_kernel", "q8_ape"},
    {"strix::attn_core::group_scan::score_kernel", "position_rows"},
    {"strix::attn_core::group_select::enqueue_select", "position_rows"},
    {"strix::attn_core::sparse::launch_flash_rows", "mla.list"},
    {"strix::attn_core::sparse::launch_flash_rows", "mla.window"},
    {"strix::ops::glu::launch_sigmoid_gate", "declared_exp.round_bf16"},
    {"strix::ops::glu::launch_swiglu", "declared_exp.round_bf16"},
    {"strix::moe_core::enqueue_route_wave", "r1"},
    {"strix::moe_q4k_a8::enqueue_probe", "c1"},
    {"strix::moe_q4k_a8::enqueue_down_rawdots", "c1.quantize_rawdots"},
    {"strix::moe_core::enqueue_combine", "bf16_steps"},
    {"strix::enqueue_hip_greedy_rows", "index"},
};

// models/spec/inkling2-mini.toml: the rows its call-group leaders lower to (hip_binders_inkling2.cpp kLeaders) and its
// native copies. The members of a group are kernels = 0 stages and need no row.
constexpr HipBinderName kInkling2[] = {
    {"strix::core::enqueue_hip_bf16_embedding_rows", "bf16"},         // embed (+ embed_norm)
    {"native", "copy"},                                               // entry save / restore, boundary, block
    {"strix::core::residual_mix::launch_mix", "bank_softmax.r1"},     // attn_read, moe_read, readout groups
    {"strix::core::residual_mix::launch_normalize", "r1"},            // query_input (layer 0 attn_input group)
    {"strix::core::fma_rows::enqueue_bf16_rows", "tight.fp32_store"},  // qkv (attention group)
    {"strix::core::residual_mix::launch_controller", "r1"},           // capture_pass
    {"strix::core::enqueue_bf16_softcap_head", "bf16.softcap"},       // head (+ softcap)
    {"strix::enqueue_hip_greedy_rows", "index"},                      // pick
};

} // namespace

std::span<const HipBinderName> hy4_binder_launchers() noexcept { return kHy4; }
std::span<const HipBinderName> inkling2_binder_launchers() noexcept { return kInkling2; }

std::vector<HipStageBinder> name_only_binders(std::span<const HipBinderName> names) {
    std::vector<HipStageBinder> out;
    for (const auto& n : names)
        out.push_back({n.symbol, n.mode, [n](const LaunchBindingRequest&, const LoweredStage&) -> KernelBinding {
                           throw std::logic_error("name-only binder " + std::string(n.symbol) + " cannot bind");
                       }});
    return out;
}

void* port_address(const HipBindContext& context, const LaunchBindingRequest& request, unsigned port) {
    if (request.launch.stages.empty() || port > 4U) throw std::invalid_argument("spec binder: no such stage port");
    const auto& stage = request.launch.stages.front();
    const BufferId id = port < 4U ? stage.inputs[port] : stage.output;
    if (id == no_buffer) return nullptr;
    if (id >= request.buffers.size()) throw std::invalid_argument("spec binder: buffer out of range");
    const auto& buffer = request.buffers[id];
    if (buffer.generation != 0U && buffer.layout.storage == BufferStorage::arena) {
        if (!context.arena || buffer.arena_offset > context.arena_bytes ||
            buffer.layout.row_bytes > context.arena_bytes - buffer.arena_offset)
            throw std::invalid_argument("spec binder: value " + buffer.symbol + " outside the arena");
        return context.arena + buffer.arena_offset;
    }
    void* external = context.external ? context.external(buffer.symbol) : nullptr;
    if (!external) throw std::invalid_argument("spec binder: no address for live-in value " + buffer.symbol);
    return external;
}

} // namespace strix::exec
