// Indexed-attention / MTP geometry host checks (no CUDA runtime). The CUDA DSA layer and the MTP block size their
// arenas, admit their matrices and pass their MoE calls from indexed_mtp_shape.hpp, whose compiled members the GLM
// adapter binds to its descriptor (src/cuda/models/glm/indexed_mtp_bind.hpp). These checks pin the derived members to the incumbent build (the values the kernels were
// compiled and validated for), and the packed R1 top_k to the Inkling descriptor, so a descriptor or header change
// that moves a launch shape fails here before it reaches a device.
#include "cuda/core/indexed_mtp_shape.hpp"
#include "cuda/core/moe_r1_bound.hpp"
#include "cuda/models/glm/indexed_mtp_bind.hpp"
#include "strix/model/bind.hpp"
#include "strix/model_data/glm_5_3_flash.hpp"
#include "strix/model_data/inkling2_mini.hpp"

#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {
namespace t = strix::cuda::core::trellis_ops;
namespace glm = strix::model_data::glm_5_3_flash;

int failures = 0;
void need(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

struct Digest {
    std::uint64_t x = 0xcbf29ce484222325ULL;
    void add(std::uint64_t v) {
        for (int b = 0; b < 8; ++b) x = (x ^ ((v >> (8 * b)) & 0xffU)) * 0x100000001b3ULL;
    }
};

// Incumbent shapes (the build before the geometry moved to the descriptor): qa, qb, kva, out, iq.
constexpr t::DsaProjectionShape incumbent_projections[t::dsa_projection_count] = {
    {4096, 1536}, {1536, 16384}, {4096, 512}, {16384, 4096}, {1536, 4096}};
constexpr unsigned incumbent_accurate_sizes[t::dsa_projection_count] = {4096 * 1536, 1536 * 4096, 128 * 4096,
                                                                        128 * 4096, 32 * 4096};

constexpr bool same_projections() {
    for (unsigned j = 0; j < t::dsa_projection_count; ++j)
        if (t::dsa_projections[j].input != incumbent_projections[j].input ||
            t::dsa_projections[j].output != incumbent_projections[j].output ||
            t::dsa_accurate_sizes[j] != incumbent_accurate_sizes[j])
            return false;
    return true;
}
static_assert(same_projections());
static_assert(t::dsa_hidden == 4096 && t::dsa_q_lora == 1536 && t::dsa_kv_lora == 512 && t::dsa_heads == 64 &&
              t::dsa_head_width == 16384 && t::dsa_index_heads == 32 && t::dsa_index_dim == 128 &&
              t::dsa_index_width == 4096);
static_assert(t::mtp_hidden == 4096 && t::mtp_cat_width == 8192 && t::mtp_moe_experts == 288 &&
              t::mtp_moe_intermediate == 2048 && t::mtp_moe_top_k == 8 && t::mtp_shared_experts == 1 &&
              t::mtp_shared_intermediate == 2048 && t::mtp_router_threads == 320);
static_assert(strix::cuda::core::r1_bound::kStepTopK == 8 && strix::cuda::core::r1_bound::StepTopK::admits(8));

}  // namespace

int main() {
    // Route constants must reproduce the incumbent float literals bit for bit (router_select: den += 1e-20f,
    // rate = sg / den * 2.5f).
    need(std::bit_cast<std::uint32_t>(t::mtp_route_renorm_eps) == std::bit_cast<std::uint32_t>(1.e-20f),
         "mtp_route_renorm_eps bits");
    need(std::bit_cast<std::uint32_t>(t::mtp_route_scale) == std::bit_cast<std::uint32_t>(2.5f), "mtp_route_scale bits");
    need(t::mtp_route_renorm_eps == static_cast<float>(glm::moe::route::renorm_eps), "renorm eps from descriptor");
    need(t::mtp_route_scale == static_cast<float>(glm::moe::route::scale), "route scale from descriptor");
    // The derived members are the descriptor's, not copies.
    need(t::mtp_moe_experts == strix::model::narrow<unsigned>(glm::moe::experts), "experts from descriptor");
    need(t::mtp_moe_top_k == strix::model::narrow<unsigned>(glm::moe::top_k), "top_k from descriptor");
    need(t::mtp_hidden == strix::model::narrow<unsigned>(glm::dims::hidden), "hidden from descriptor");
    need(strix::cuda::core::r1_bound::kStepTopK ==
             strix::model::narrow<unsigned>(strix::model_data::inkling2_mini::dims::top_k),
         "packed R1 top_k from the Inkling descriptor");

    Digest d;
    for (const auto& p : t::dsa_projections) {
        d.add(p.input);
        d.add(p.output);
    }
    for (unsigned v : t::dsa_accurate_sizes) d.add(v);
    for (unsigned v : {t::dsa_hidden, t::dsa_q_lora, t::dsa_kv_lora, t::dsa_heads, t::dsa_head_width,
                       t::dsa_index_heads, t::dsa_index_dim, t::dsa_index_width, t::mtp_hidden, t::mtp_cat_width,
                       t::mtp_moe_experts, t::mtp_moe_intermediate, t::mtp_moe_top_k, t::mtp_shared_experts,
                       t::mtp_shared_intermediate, t::mtp_router_threads, strix::cuda::core::r1_bound::kStepTopK})
        d.add(v);
    d.add(std::bit_cast<std::uint32_t>(t::mtp_route_scale));
    d.add(std::bit_cast<std::uint32_t>(t::mtp_route_renorm_eps));
    std::printf("indexed_mtp_shape digest 0x%016llx\n", static_cast<unsigned long long>(d.x));
    need(d.x == 0xabd626dbc0bcd3ebULL, "geometry digest equals the pinned incumbent digest (computed from the incumbent literals)");
    if (failures) return 1;
    std::printf("indexed_mtp_shape: OK\n");
    return 0;
}
