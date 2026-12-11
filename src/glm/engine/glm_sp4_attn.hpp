#pragma once
// GLM-5.3 Flash decode attention on Strix pack SP4 rows (FAST / TURBO candidate, decode rows only; prefill, the MTP layer
// and EXACT keep the trellis image). Model data only: which pack tensor feeds which attention projection of a rank, how that
// tensor is cut for the rank, the request switch and the receipt texts. The cuts, the decline rule and the pack checks are
// the shared ones (strix/weight/sp4_rank_pack.hpp); the launch is the shared small-M SP4 grouped launch
// (core/resident_q8_rows.hpp); nothing here touches a device.
//
// Pack entries are named after the checkpoint tensors the pack was coded from (the '.trellis' tensors):
//   <prefix>layers.L.self_attn.<role>.trellis
// KDA layers (kda,kda,kda,dsa pattern): qkv_proj (one tensor, q | k | v blocks of `qkv` outputs), o_proj.
// DSA layers: q_a_proj, kv_a_proj_with_mqa, indexer.wq_b, q_b_proj, o_proj.
// Per rank (the pair's tensor parallel split, as the trellis loader cuts it):
//   q, k, v (KDA) : the rank's channel range of each block of qkv_proj (output cut of one tensor, three cuts)
//   o (KDA, DSA)  : the rank's input columns (a partial sum the pair reduces)
//   q_b (DSA)     : the rank's output rows (heads of the rank)
//   q_a, kv_a, wq_b : the whole matrix on every rank (replicated)
#include "strix/weight/sp4_rank_pack.hpp"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::glm::sp4attn {

enum class Site : std::uint8_t { qkv_q, qkv_k, qkv_v, kda_o, q_a, kv_a, wq_b, q_b, dsa_o };
inline constexpr std::array<Site, 4> kKdaSites{Site::qkv_q, Site::qkv_k, Site::qkv_v, Site::kda_o};
inline constexpr std::array<Site, 5> kDsaSites{Site::q_a, Site::kv_a, Site::wq_b, Site::q_b, Site::dsa_o};

// The attention pattern of the model data (attention_pattern "kda,kda,kda,dsa"): every fourth layer is DSA.
inline constexpr unsigned kPatternPeriod = 4;
[[nodiscard]] constexpr bool is_kda_layer(unsigned layer, unsigned layers) noexcept { return layer < layers && layer % kPatternPeriod != kPatternPeriod - 1U; }

// Whole-model geometry (the engine fills it from its compiled constants; the host test from the model data header).
struct Dims {
    std::uint64_t hidden = 0;
    std::uint64_t kda_qkv = 0;       // whole width of each of q, k, v (heads x head_dim = also the KDA o input width)
    std::uint64_t q_lora = 0, kv_lora = 0;
    std::uint64_t mla_out = 0;       // whole q_b output = o_proj input of the DSA layers (heads x head_dim)
    std::uint64_t idx_out = 0;       // indexer wq_b output (index heads x index head_dim)
    unsigned layers = 0, world{};    // layers of the main stack (the MTP layer is not part of it)
};

// What the lever value asks for. Values of STRIX_GLM_DECODE_SP4: "0" / "off", "1" / "attn" (attention projections).
struct Request {
    bool attention = false;
    [[nodiscard]] bool any() const noexcept { return attention; }
};
[[nodiscard]] inline Request parse_request(std::string_view v) {
    if (v.empty() || v == "0" || v == "off") return {};
    if (v == "1" || v == "attn") return {true};
    throw std::invalid_argument("STRIX_GLM_DECODE_SP4 must be 0, off, 1 or attn");
}

[[nodiscard]] inline const char* role_of(Site site) {
    switch (site) {
    case Site::qkv_q:
    case Site::qkv_k:
    case Site::qkv_v: return "qkv_proj";
    case Site::kda_o:
    case Site::dsa_o: return "o_proj";
    case Site::q_a: return "q_a_proj";
    case Site::kv_a: return "kv_a_proj_with_mqa";
    case Site::wq_b: return "indexer.wq_b";
    case Site::q_b: return "q_b_proj";
    }
    throw std::invalid_argument("sp4 site: unknown");
}
[[nodiscard]] inline std::string tensor_name(std::string_view prefix, unsigned layer, Site site) {
    return std::string(prefix) + "layers." + std::to_string(layer) + ".self_attn." + role_of(site) + ".trellis";
}

// The split rule of the pair (data of this model), as shared Cuts.
using Cut = weight::sp4_rank::Cut;
[[nodiscard]] inline Cut cut_of(Site site, unsigned rank, const Dims& d) {
    namespace sr = weight::sp4_rank;
    switch (site) {
    case Site::qkv_q:
    case Site::qkv_k:
    case Site::qkv_v: {
        const std::uint64_t block = site == Site::qkv_q ? 0U : site == Site::qkv_k ? 1U : 2U;
        Cut c = sr::output_share(d.kda_qkv, d.hidden, rank, d.world);  // the rank's channels within one block
        c.rows = 3U * d.kda_qkv;                                        // the tensor holds the three blocks
        c.first += block * d.kda_qkv;
        return c;
    }
    case Site::kda_o: return sr::input_share(d.hidden, d.kda_qkv, rank, d.world);
    case Site::q_a: return sr::whole(d.q_lora, d.hidden);
    case Site::kv_a: return sr::whole(d.kv_lora, d.hidden);
    case Site::wq_b: return sr::whole(d.idx_out, d.q_lora);
    case Site::q_b: return sr::output_share(d.mla_out, d.q_lora, rank, d.world);
    case Site::dsa_o: return sr::input_share(d.hidden, d.mla_out, rank, d.world);
    }
    throw std::invalid_argument("sp4 cut: unknown site");
}

// Every tensor cut the request needs on this rank, in placement order (layer by layer: KDA q, k, v, o; DSA q_a, kv_a, wq_b, q_b, o).
[[nodiscard]] inline std::vector<weight::sp4_rank::Need> needs(const Request& r, unsigned rank, const Dims& d, std::string_view prefix, unsigned first_layer, unsigned end_layer) {
    std::vector<weight::sp4_rank::Need> out;
    if (!r.attention) return out;
    for (unsigned L = first_layer; L < end_layer; ++L) {
        if (is_kda_layer(L, d.layers))
            for (const Site s : kKdaSites) out.push_back({tensor_name(prefix, L, s), cut_of(s, rank, d)});
        else
            for (const Site s : kDsaSites) out.push_back({tensor_name(prefix, L, s), cut_of(s, rank, d)});
    }
    return out;
}

[[nodiscard]] inline std::vector<weight::sp4_rank::Need> needs(const Request& r, unsigned rank, const Dims& d, std::string_view prefix) {
    return needs(r, rank, d, prefix, 0U, d.layers);
}

// Bytes of the rank's slice of one site (device bytes added per rank by the SP4 image, next to the trellis one).
[[nodiscard]] inline std::uint64_t slice_bytes(Site site, unsigned rank, const Dims& d) { return cut_of(site, rank, d).slice_bytes(); }
[[nodiscard]] inline std::uint64_t rank_bytes(const Request& r, unsigned rank, const Dims& d) {
    std::uint64_t total = 0;
    if (!r.attention) return total;
    for (unsigned L = 0; L < d.layers; ++L) {
        if (is_kda_layer(L, d.layers))
            for (const Site s : kKdaSites) total += slice_bytes(s, rank, d);
        else
            for (const Site s : kDsaSites) total += slice_bytes(s, rank, d);
    }
    return total;
}

// The shared decline rule (strix/weight/sp4_rank_pack.hpp); this engine's prerequisite is the fused attention seam on the
// pair (STRIX_GLM_ATTN / STRIX_GLM_TIERB keep the library path, one node runs the library), and a run that is not the
// baseline: --baseline / STRIX_GLM_BASELINE=1 restores the exact path of every lever.
using Outcome = weight::sp4_rank::Outcome;
using PackFacts = weight::sp4_rank::PackFacts;
using weight::sp4_rank::hex;
[[nodiscard]] inline Outcome decide(const Request& want, bool seam_on, bool baseline, const PackFacts& f) noexcept {
    return weight::sp4_rank::decide(want.any(), seam_on && !baseline, f);
}
[[nodiscard]] inline const char* outcome_text(Outcome o, bool baseline) noexcept {
    if (o == Outcome::prerequisite)
        return baseline ? "declined: baseline run (STRIX_GLM_BASELINE) keeps the exact attention"
                        : "declined: the fused attention seam is off (needs --world 2, no STRIX_GLM_ATTN=ref, no STRIX_GLM_TIERB=lib)";
    if (o == Outcome::identity_unpinned) return "declined: no pinned pack identity (STRIX_GLM_SP4_PACK_ID)";
    return weight::sp4_rank::outcome_text(o);
}

}  // namespace strix::glm::sp4attn
