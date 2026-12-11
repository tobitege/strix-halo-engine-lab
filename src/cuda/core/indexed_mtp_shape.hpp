#pragma once
// Geometry of the CUDA indexed-attention (DSA) layer and of the MTP block that reuses it
// (compressed_index_attention.cuh, indexed_mtp.cuh, src/cuda/models/glm/dsa.cu). These are the compiled members the
// kernels are built for; callers size their arenas, admit matrices and pass MoE calls from them, never from local
// literals. The shared core includes no model descriptor: the GLM adapter binds its descriptor rows against these
// members (src/cuda/models/glm/indexed_mtp_bind.hpp, static_asserts), and tests/cuda_core/indexed_mtp_shape_tests.cpp
// pins them to the descriptor and to the incumbent build.
// Host only (no SDK include): host tests and CUDA translation units include it.
#include "cuda/core/moe_trellis_plan.hpp"

namespace strix::cuda::core::trellis_ops {

// ---- DSA layer --------------------------------------------------------------------------------------
inline constexpr unsigned dsa_hidden=4096;
inline constexpr unsigned dsa_q_lora=1536;
inline constexpr unsigned dsa_kv_lora=512;
inline constexpr unsigned dsa_heads=64;
// Query / output width of the attention heads (heads x head_dim, no rope part).
inline constexpr unsigned dsa_head_dim=256;
inline constexpr unsigned dsa_head_width=dsa_heads*dsa_head_dim;
inline constexpr unsigned dsa_index_heads=32;
inline constexpr unsigned dsa_index_dim=128;
inline constexpr unsigned dsa_index_width=dsa_index_heads*dsa_index_dim;

// The five trellis projections of the layer, in DsaWeights order: qa, qb, kva, out, iq.
struct DsaProjectionShape { unsigned input,output; };
inline constexpr unsigned dsa_projection_count=5;
inline constexpr DsaProjectionShape dsa_projections[dsa_projection_count]={
    {dsa_hidden,dsa_q_lora},{dsa_q_lora,dsa_head_width},{dsa_hidden,dsa_kv_lora},{dsa_head_width,dsa_hidden},
    {dsa_q_lora,dsa_index_width}};
// FP32 copies of the accurate (tf32x3) index path, in its slot order: qa, iq, key, gate, head weight.
inline constexpr unsigned dsa_accurate_sizes[dsa_projection_count]={
    dsa_hidden*dsa_q_lora,dsa_q_lora*dsa_index_width,dsa_index_dim*dsa_hidden,dsa_index_dim*dsa_hidden,
    dsa_index_heads*dsa_hidden};
constexpr unsigned dsa_widest_projection(){
    unsigned w=0;for(const auto& p:dsa_projections){w=p.input>w?p.input:w;w=p.output>w?p.output:w;}return w;
}
// The index / select / attention kernel bodies of dsa.cu are compiled for this layer shape (warp splits of the
// 32x128 index query, 64 heads of 512 latent, 16-wide decode tiles); a descriptor that moves it fails here.
static_assert(dsa_index_heads==32&&dsa_index_dim==128&&dsa_index_heads!=dsa_index_dim&&dsa_heads==64&&dsa_kv_lora==512,
              "DSA kernel bodies are compiled for 32x128 index heads and 64 heads over a 512 latent");
static_assert(dsa_widest_projection()==dsa_head_width,"DSA operand/raw rows are sized by the head width");
constexpr bool dsa_projections_blocked(){
    for(const auto& p:dsa_projections)if(p.input%128U||p.output%128U)return false;
    return true;
}
static_assert(dsa_projections_blocked(),"the input/output transforms take 128-wide blocks (layer_decode 16x16 tiles)");

// ---- MTP block (layer-45 composition: eh projection, DSA, routed + shared MoE) ------------------------
inline constexpr unsigned mtp_hidden=dsa_hidden;
// eh projection input: [norm(embedding) | norm(hidden)].
inline constexpr unsigned mtp_cat_width=2U*mtp_hidden;
inline constexpr unsigned mtp_moe_experts=288;
inline constexpr unsigned mtp_moe_intermediate=2048;
// Routes per row of the MTP block's routed MoE (the MTP router and its rates/ids buffers are this wide).
inline constexpr unsigned mtp_moe_top_k=8;
// The shared expert is one trellis descriptor (one expert, one route) of moe.shared x moe.intermediate.
inline constexpr unsigned mtp_shared_experts=1;
inline constexpr unsigned mtp_shared_intermediate=mtp_shared_experts*mtp_moe_intermediate;
static_assert(mtp_shared_experts==1U,"MTP shared FFN binds exactly one shared expert descriptor");
// router_select: sigmoid score, selection bias, top_k by ordered bits, ascending ids, renormalized and scaled.
inline constexpr float mtp_route_scale=2.5f;
inline constexpr float mtp_route_renorm_eps=1.e-20f;
// One CTA per row; a lane per expert (warp multiple, idle lanes past the experts).
inline constexpr unsigned mtp_router_threads=320;
static_assert(mtp_router_threads%32U==0U&&mtp_router_threads>=mtp_moe_experts&&mtp_router_threads<=1024U,
              "router_select needs a lane per expert");
static_assert(mtp_moe_top_k>=1U&&mtp_moe_top_k<=mtp_moe_experts,"MTP top_k outside 1..experts");
static_assert(mtp_moe_experts<=expert_capacity,"MTP routed experts above the trellis expert capacity");
static_assert(mtp_hidden%16U==0U&&mtp_cat_width%16U==0U,"layer_decode tiles the eh matrix 16x16");
} // namespace strix::cuda::core::trellis_ops
