#pragma once
// MiniMax decode attention + head on Strix pack SP4 rows (FAST / TURBO candidate, decode rows only; prefill and EXACT keep
// the trellis image). Host-only glue between the pair engine and the shared SP4 family: which pack tensor feeds which
// projection of a rank, how that tensor is cut for the rank, and when the arm declines to the trellis incumbent. The
// kernels are the shared ones (core/resident_q8_rows.hpp, small-M SP4 grouped launch); nothing here touches a device.
//
// Pack entries are named after the checkpoint tensors the pack was coded from (the '.trellis' tensors):
//   <prefix>layers.L.self_attn.{q,k,v,o}_proj.trellis   and   language_model.lm_head.trellis
// The pack holds each whole matrix; every rank takes its slice (strix/weight/sp4_slice.hpp):
//   q, k, v : output slice (heads of the rank)        o : input slice (the rank's heads; a partial sum the pair reduces)
//   head    : output slice (the rank's half of the vocabulary: rank 0 [0, pad), rank 1 [pad, vocab))
// The cuts, the decline rule and the pack checks are the shared ones (strix/weight/sp4_rank_pack.hpp).
#include "strix/weight/sp4_rank_pack.hpp"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::minimax::sp4attn {

enum class Site : std::uint8_t { q, k, v, o, head };
inline constexpr std::array<Site, 4> kAttentionSites{Site::q, Site::k, Site::v, Site::o};

// Whole-model geometry (the engine fills it from its compiled constants; the host test from the model data header).
struct Dims {
    std::uint64_t hidden = 0, q = 0, kv = 0, vocab = 0, vocab_pad = 0;  // q / kv: whole projection widths (all ranks)
    unsigned layers = 0, world{};
};

// What the lever value asks for. Values of STRIX_MM_DECODE_SP4: "0"/"off", "1" (attention + head), "attn", "head".
struct Request {
    bool attention = false, head = false;
    [[nodiscard]] bool any() const noexcept { return attention || head; }
};
[[nodiscard]] inline Request parse_request(std::string_view v) {
    if (v.empty() || v == "0" || v == "off") return {};
    if (v == "1") return {true, true};
    if (v == "attn") return {true, false};
    if (v == "head") return {false, true};
    throw std::invalid_argument("STRIX_MM_DECODE_SP4 must be 0, 1, attn or head");
}

[[nodiscard]] inline std::string tensor_name(std::string_view prefix, unsigned layer, Site site) {
    if (site == Site::head) return "language_model.lm_head.trellis";
    const char* proj = site == Site::q ? "q_proj" : site == Site::k ? "k_proj" : site == Site::v ? "v_proj" : "o_proj";
    return std::string(prefix) + "layers." + std::to_string(layer) + ".self_attn." + proj + ".trellis";
}

// The split rule of the pair (data of this model): q, k, v by output (the rank's heads), o by input (a partial sum
// the pair reduces), the head by output at the padded vocabulary boundary.
using Cut = weight::sp4_rank::Cut;
inline constexpr unsigned kHeadSplit = 2;  // the head is split between the two ranks of the pair
[[nodiscard]] inline Cut cut_of(Site site, unsigned rank, const Dims& d) {
    namespace sr = weight::sp4_rank;
    switch (site) {
    case Site::q: return sr::output_share(d.q, d.hidden, rank, d.world);
    case Site::k:
    case Site::v: return sr::output_share(d.kv, d.hidden, rank, d.world);
    case Site::o: return sr::input_share(d.hidden, d.q, rank, d.world);
    case Site::head:
        if (d.world != kHeadSplit || rank >= kHeadSplit) throw std::invalid_argument("sp4 cut: the head split is the two-rank pair's");
        return {d.vocab, d.hidden, false, rank == 0U ? 0U : d.vocab_pad, rank == 0U ? d.vocab_pad : d.vocab - d.vocab_pad};
    }
    throw std::invalid_argument("sp4 cut: unknown site");
}

// Every tensor the request needs on this rank, in placement order (layer by layer q, k, v, o; then the head).
[[nodiscard]] inline std::vector<weight::sp4_rank::Need> needs(const Request& r, unsigned rank, const Dims& d,
                                                               std::string_view prefix, unsigned first_layer, unsigned end_layer) {
    std::vector<weight::sp4_rank::Need> out;
    if (r.attention)
        for (unsigned L = first_layer; L < end_layer; ++L)
            for (const Site s : kAttentionSites) out.push_back({tensor_name(prefix, L, s), cut_of(s, rank, d)});
    if (r.head) out.push_back({tensor_name(prefix, 0, Site::head), cut_of(Site::head, rank, d)});
    return out;
}

[[nodiscard]] inline std::vector<weight::sp4_rank::Need> needs(const Request& r, unsigned rank, const Dims& d, std::string_view prefix) {
    return needs(r, rank, d, prefix, 0U, d.layers);
}

// Bytes of the rank's slice of one site (device bytes added per rank by the SP4 image, next to the trellis one).
[[nodiscard]] inline std::uint64_t slice_bytes(Site site, unsigned rank, const Dims& d) { return cut_of(site, rank, d).slice_bytes(); }
[[nodiscard]] inline std::uint64_t rank_bytes(const Request& r, unsigned rank, const Dims& d) {
    std::uint64_t total = 0;
    if (r.attention)
        for (const Site s : kAttentionSites) total += slice_bytes(s, rank, d) * d.layers;
    if (r.head) total += slice_bytes(Site::head, rank, d);
    return total;
}

// The shared decline rule (strix/weight/sp4_rank_pack.hpp); this engine's prerequisite is the decode linear path,
// which the attention sites bind on (the head does not need it).
using Outcome = weight::sp4_rank::Outcome;
using PackFacts = weight::sp4_rank::PackFacts;
using weight::sp4_rank::hex;
[[nodiscard]] inline Outcome decide(const Request& want, bool linears_opt, const PackFacts& f) noexcept {
    return weight::sp4_rank::decide(want.any(), !want.attention || linears_opt, f);
}
[[nodiscard]] inline const char* outcome_text(Outcome o) noexcept {
    if (o == Outcome::prerequisite) return "declined: decode linears are off (STRIX_MM_LINEARS)";
    if (o == Outcome::identity_unpinned) return "declined: no pinned pack identity (STRIX_MM_SP4_PACK_ID)";
    return weight::sp4_rank::outcome_text(o);
}

}  // namespace strix::minimax::sp4attn
