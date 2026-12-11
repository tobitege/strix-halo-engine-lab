// GLM decode SP4 attention arm, CPU only: pack tensor names, the per-rank cut of every attention projection, the SP4 slice
// bytes per rank, the decline order and the weight-lever row (FAST / TURBO declared and pending, EXACT column untouched).
#include "glm/engine/glm_sp4_attn.hpp"
#include "strix/glm_pair_profile_table.hpp"
#include "strix/model_data/glm_5_3_flash.hpp"
#include "strix/weight/sp4_slice.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>

namespace {

namespace sa = strix::glm::sp4attn;
namespace sl = strix::weight::sp4_slice;
namespace toml = strix::model_data::glm_5_3_flash;

int g_failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}
template <class F> bool throws(F&& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

sa::Dims real_dims() {
    namespace at = toml::attention;
    return {static_cast<std::uint64_t>(toml::dims::hidden), static_cast<std::uint64_t>(at::kda::qkv),
            static_cast<std::uint64_t>(at::mla::q_lora), static_cast<std::uint64_t>(at::mla::kv_lora),
            static_cast<std::uint64_t>(at::mla::heads * at::mla::head_dim),
            static_cast<std::uint64_t>(at::select::heads * at::select::head_dim), static_cast<unsigned>(toml::dims::layers), 2U};
}

void test_names_and_pattern() {
    const std::string p = "model.language_model.";
    check(sa::tensor_name(p, 0, sa::Site::qkv_q) == p + "layers.0.self_attn.qkv_proj.trellis", "qkv name");
    check(sa::tensor_name(p, 0, sa::Site::qkv_v) == sa::tensor_name(p, 0, sa::Site::qkv_q), "q, k, v are one tensor");
    check(sa::tensor_name(p, 4, sa::Site::kda_o) == p + "layers.4.self_attn.o_proj.trellis", "o name");
    check(sa::tensor_name(p, 3, sa::Site::q_a) == p + "layers.3.self_attn.q_a_proj.trellis", "q_a name");
    check(sa::tensor_name(p, 3, sa::Site::kv_a) == p + "layers.3.self_attn.kv_a_proj_with_mqa.trellis", "kv_a name");
    check(sa::tensor_name(p, 3, sa::Site::wq_b) == p + "layers.3.self_attn.indexer.wq_b.trellis", "indexer wq_b name");
    check(sa::tensor_name(p, 43, sa::Site::q_b) == p + "layers.43.self_attn.q_b_proj.trellis", "q_b name");
    check(toml::graph::attention_pattern == "kda,kda,kda,dsa", "pattern text of the model data");
    unsigned dsa = 0;
    for (unsigned l = 0; l < 45; ++l)
        if (!sa::is_kda_layer(l, 45)) {
            ++dsa;
            check(l % 4 == 3, "DSA layers are 3, 7, ..., 43");
        }
    check(dsa == 11 && !sa::is_kda_layer(45, 45), "11 DSA layers; the MTP layer is outside the stack");
}

void test_cuts() {
    const auto d = real_dims();
    check(d.hidden == 4096 && d.kda_qkv == 8192 && d.q_lora == 1536 && d.kv_lora == 512 && d.mla_out == 16384 && d.idx_out == 4096 &&
              d.layers == 45,
          "model dims");
    for (unsigned rank = 0; rank < 2; ++rank) {
        for (unsigned b = 0; b < 3; ++b) {
            const auto c = sa::cut_of(static_cast<sa::Site>(b), rank, d);
            check(!c.by_input && c.rows == 24576 && c.columns == 4096 && c.count == 4096 && c.first == b * 8192ULL + rank * 4096ULL,
                  "qkv cut: the rank's 4096 channels of block " + std::to_string(b));
        }
        const auto ko = sa::cut_of(sa::Site::kda_o, rank, d), qb = sa::cut_of(sa::Site::q_b, rank, d),
                   dso = sa::cut_of(sa::Site::dsa_o, rank, d);
        check(ko.by_input && ko.rows == 4096 && ko.columns == 8192 && ko.first == rank * 4096ULL && ko.count == 4096, "KDA o input slice");
        check(!qb.by_input && qb.rows == 16384 && qb.columns == 1536 && qb.first == rank * 8192ULL && qb.count == 8192,
              "q_b output slice (32 heads x 256)");
        check(dso.by_input && dso.rows == 4096 && dso.columns == 16384 && dso.first == rank * 8192ULL && dso.count == 8192,
              "DSA o input slice");
        for (const auto s : {sa::Site::q_a, sa::Site::kv_a, sa::Site::wq_b}) {
            const auto c = sa::cut_of(s, rank, d);
            check(!c.by_input && c.first == 0 && c.count == c.rows, "replicated projections are whole on every rank");
        }
        check(sa::cut_of(sa::Site::q_a, rank, d).rows == 1536 && sa::cut_of(sa::Site::kv_a, rank, d).rows == 512 &&
                  sa::cut_of(sa::Site::wq_b, rank, d).rows == 4096 && sa::cut_of(sa::Site::wq_b, rank, d).columns == 1536,
              "replicated shapes");
        for (unsigned s = 0; s <= static_cast<unsigned>(sa::Site::dsa_o); ++s) {
            const auto c = sa::cut_of(static_cast<sa::Site>(s), rank, d);
            check(c.first % 128 == 0 && c.count % 128 == 0 && c.columns % 128 == 0, "H128 aligned");
        }
    }
    check(throws([&] { (void)sa::cut_of(sa::Site::q_b, 2, d); }), "rank outside the world");
    auto odd = d;
    odd.world = 3;
    check(throws([&] { (void)sa::cut_of(sa::Site::q_b, 0, odd); }), "outputs that do not split are refused");
}

void test_bytes() {
    const auto d = real_dims();
    const sa::Request attn{true}, off{};
    // 68 bytes per 128 inputs, per row.
    const std::uint64_t kda = 3ULL * 4096 * 32 * 68 + 4096ULL * 32 * 68;  // qkv + o
    const std::uint64_t dsa = 1536ULL * 32 * 68 + 512ULL * 32 * 68 + 4096ULL * 12 * 68 + 8192ULL * 12 * 68 + 4096ULL * 64 * 68;
    const std::uint64_t total = 34 * kda + 11 * dsa;
    for (unsigned rank = 0; rank < 2; ++rank) check(sa::rank_bytes(attn, rank, d) == total, "attention SP4 bytes per rank");
    check(sa::rank_bytes(off, 0, d) == 0 && sa::needs(off, 0, d, "p.").empty(), "nothing requested: nothing placed");
    check(total == 1567555584ULL, "1.568 GB of SP4 rows per rank (the prediction's input)");
    for (unsigned rank = 0; rank < 2U; ++rank) {
        const auto n = sa::needs(attn, rank, d, "model.language_model.");
        std::uint64_t sum = 0;
        for (const auto& x : n) sum += x.cut.slice_bytes();
        check(n.size() == 34ULL * 4 + 11ULL * 5 && sum == total && strix::weight::sp4_rank::arena_bytes(n) >= sum,
              "needs: 4 sites per KDA layer, 5 per DSA layer");
        check(n[0].tensor == sa::tensor_name("model.language_model.", 0, sa::Site::qkv_q) && n[3].cut.by_input &&
                  n[4].tensor == sa::tensor_name("model.language_model.", 1, sa::Site::qkv_q) &&
                  n[12].tensor == sa::tensor_name("model.language_model.", 3, sa::Site::q_a) && n[16].cut.by_input,
              "placement order: KDA q, k, v, o then DSA q_a, kv_a, wq_b, q_b, o");
        check(n.back().tensor == sa::tensor_name("model.language_model.", 44, sa::Site::kda_o), "last need is the o of layer 44");
    }
    // The trellis K6 image reads 6 bits x weights; SP4 4.25 bits: the saving is 1 - 4.25 / 6 of the weight bytes.
    const double weights = static_cast<double>(total) / 68.0 * 128.0;
    const double k6 = weights * 6.0 / 8.0;
    check(k6 - static_cast<double>(total) > 0.64e9 && k6 - static_cast<double>(total) < 0.66e9,
          "K6 -> SP4 saves about 0.65 GB per rank per token");
    check(sl::row_bytes(4096) == 32 * 68, "row bytes");
}

void test_decline() {
    const sa::Request attn{true}, none{};
    const sa::PackFacts ok{true, true, true, true, true, true, true, true, true};
    check(sa::decide(none, true, false, ok) == sa::Outcome::off, "nothing requested: off");
    check(sa::decide(attn, true, false, ok) == sa::Outcome::on, "all facts good: on");
    check(sa::decide(attn, false, false, ok) == sa::Outcome::prerequisite &&
              std::string(sa::outcome_text(sa::Outcome::prerequisite, false)).find("STRIX_GLM_ATTN") != std::string::npos,
          "needs the fused attention seam");
    check(sa::decide(attn, true, true, ok) == sa::Outcome::prerequisite &&
              std::string(sa::outcome_text(sa::Outcome::prerequisite, true)).find("baseline") != std::string::npos,
          "the baseline keeps the exact attention");
    auto f = ok;
    f.exists = false;
    check(sa::decide(attn, true, false, f) == sa::Outcome::no_pack, "absent pack declines");
    f = ok;
    f.opened = false;
    check(sa::decide(attn, true, false, f) == sa::Outcome::open_failed, "unreadable pack declines");
    f = ok;
    f.pin_set = false;
    check(sa::decide(attn, true, false, f) == sa::Outcome::identity_unpinned &&
              std::string(sa::outcome_text(sa::Outcome::identity_unpinned, false)).find("STRIX_GLM_SP4_PACK_ID") != std::string::npos,
          "no pinned identity declines, naming GLM's switch");
    f = ok;
    f.pin_wellformed = false;
    check(sa::decide(attn, true, false, f) == sa::Outcome::identity_malformed, "malformed pin declines");
    f = ok;
    f.identity_equal = false;
    check(sa::decide(attn, true, false, f) == sa::Outcome::identity_mismatch, "different pack declines");
    f = ok;
    f.payload_ok = false;
    check(sa::decide(attn, true, false, f) == sa::Outcome::payload_mismatch, "payload not matching its identity declines");
    f = ok;
    f.entries_present = false;
    f.entries_shaped = false;
    check(sa::decide(attn, true, false, f) == sa::Outcome::entry_missing, "missing entry wins over a bad shape");
    f = ok;
    f.entries_shaped = false;
    check(sa::decide(attn, true, false, f) == sa::Outcome::entry_shape, "bad shape declines");
    f = ok;
    f.entries_sp4t = false;
    check(sa::decide(attn, true, false, f) == sa::Outcome::not_sp4t, "not fixed-table SP4 declines");
    for (const auto o : {sa::Outcome::on, sa::Outcome::off, sa::Outcome::no_pack, sa::Outcome::open_failed, sa::Outcome::identity_unpinned,
                         sa::Outcome::identity_malformed, sa::Outcome::identity_mismatch, sa::Outcome::payload_mismatch,
                         sa::Outcome::entry_missing, sa::Outcome::entry_shape, sa::Outcome::not_sp4t, sa::Outcome::prerequisite})
        check(std::string(sa::outcome_text(o, false)).size() > 1, "every outcome has a receipt text");
    check(sa::parse_request("1").attention && sa::parse_request("attn").attention && !sa::parse_request("0").any() &&
              !sa::parse_request("off").any() && !sa::parse_request("").any(),
          "request values");
    check(throws([] { (void)sa::parse_request("head"); }) && throws([] { (void)sa::parse_request("2"); }),
          "unknown request value refused");
    strix::weight::Digest256 dg{};
    dg.bytes[0] = 0xAB;
    dg.bytes[31] = 0x01;
    check(sa::hex(dg).size() == 64 && sa::hex(dg).substr(0, 2) == "ab" && sa::hex(dg).substr(62) == "01", "digest hex");
}

void test_lever() {
    const strix::profile::Lever* row = nullptr;
    for (const auto& l : strix::glm::rank_defaults::product_profile_table)
        if (l.name == "decode_sp4") row = &l;
    check(row != nullptr, "the lever row exists");
    if (row == nullptr) return;
    check(row->env == "STRIX_GLM_DECODE_SP4" && row->kind == strix::profile::Kind::bit_changing && row->builtin == "0" && row->off == "0",
          "bit-changing, builtin off, GLM's own switch");
    check(row->value[0].empty() && row->value[2].empty() && row->value[1] == "1" && row->value[3] == "1",
          "FAST and TURBO declare it; default and quality leave it alone");
    check(row->ready[0] && !row->ready[1] && row->ready[2] && !row->ready[3], "FAST and TURBO are pending (no gate yet)");
    check(row->runnable[1] && row->runnable[3], "an implementation exists in this build");
}

}  // namespace

int main() {
    test_names_and_pattern();
    test_cuts();
    test_bytes();
    test_decline();
    test_lever();
    if (g_failures != 0) return 1;
    std::puts("glm sp4 attn tests: ok");
    return 0;
}
