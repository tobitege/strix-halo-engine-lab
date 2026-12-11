#pragma once
// GLM adapter binding of the shared indexed-attention / MTP geometry (cuda/core/indexed_mtp_shape.hpp): every compiled
// member the DSA layer and the MTP block run with must equal this model's descriptor row
// (models/glm-5.3-flash.toml -> include/strix/model_data/glm_5_3_flash.hpp). A descriptor that moves a shape fails
// to compile here instead of running another geometry.
// Host only (no SDK include).
#include "cuda/core/indexed_mtp_shape.hpp"
#include "strix/model/bind.hpp"
#include "strix/model_data/glm_5_3_flash.hpp"

namespace strix::cuda::glm::indexed_mtp_bind {
namespace t = ::strix::cuda::core::trellis_ops;
namespace d = ::strix::model_data::glm_5_3_flash;
constexpr unsigned u32(std::int64_t v) { return ::strix::model::narrow<unsigned>(v); }

static_assert(t::dsa_hidden == u32(d::dims::hidden) && t::dsa_q_lora == u32(d::attention::mla::q_lora) &&
                  t::dsa_kv_lora == u32(d::attention::mla::kv_lora) && t::dsa_heads == u32(d::attention::mla::heads) &&
                  t::dsa_head_dim == u32(d::attention::mla::head_dim) && d::attention::mla::rope_dim == 0 &&
                  t::dsa_index_heads == u32(d::attention::select::heads) &&
                  t::dsa_index_dim == u32(d::attention::select::head_dim),
              "the GLM DSA descriptor matches the compiled DSA layer members");
static_assert(t::mtp_moe_experts == u32(d::moe::experts) && t::mtp_moe_intermediate == u32(d::moe::intermediate) &&
                  t::mtp_moe_top_k == u32(d::moe::top_k) && t::mtp_shared_experts == u32(d::moe::shared),
              "the GLM MoE descriptor matches the compiled MTP block members");
static_assert(t::mtp_route_scale == static_cast<float>(d::moe::route::scale) &&
                  t::mtp_route_renorm_eps == static_cast<float>(d::moe::route::renorm_eps),
              "the GLM route constants match the compiled router_select constants");
static_assert(d::moe::route::score == "sigmoid" && d::moe::route::selection_bias && d::moe::route::renormalize &&
                  d::moe::route::key == "ordered_bits" && d::moe::route::order == "ascending_id",
              "router_select implements this route contract");
} // namespace strix::cuda::glm::indexed_mtp_bind
