// MiniMax decode SP4 arm, CPU only: pack tensor names, the per-rank cut of every projection, the SP4 slice bytes, the
// decline rule, the weight-lever row (FAST / TURBO declared and pending, explicit switch accepted) and the moment tap.
#include "minimax/engine/mm_defaults.hpp"
#include "minimax/engine/mm_moment_tap.hpp"
#include "minimax/engine/mm_sp4_attn.hpp"
#include "strix/model_data/minimax_m3_1_flash.hpp"
#include "strix/weight/calib_moments.hpp"
#include "strix/weight/sp4_slice.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <map>
#include <numeric>
#include <string>
#include <vector>

namespace {

namespace sa = strix::minimax::sp4attn;
namespace sl = strix::weight::sp4_slice;
namespace md = strix::minimax::defaults;
namespace toml = strix::model_data::minimax_m3_1_flash;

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
    return {static_cast<std::uint64_t>(toml::dims::hidden), static_cast<std::uint64_t>(toml::dims::q),
            static_cast<std::uint64_t>(toml::dims::kv), static_cast<std::uint64_t>(toml::dims::vocab),
            static_cast<std::uint64_t>(toml::dims::vocab_rank_pad), static_cast<unsigned>(toml::dims::layers), 2U};
}

void test_names() {
    check(sa::tensor_name("language_model.model.", 7, sa::Site::q) == "language_model.model.layers.7.self_attn.q_proj.trellis", "q name");
    check(sa::tensor_name("language_model.model.", 59, sa::Site::k) == "language_model.model.layers.59.self_attn.k_proj.trellis", "k name");
    check(sa::tensor_name("language_model.model.", 0, sa::Site::v) == "language_model.model.layers.0.self_attn.v_proj.trellis", "v name");
    check(sa::tensor_name("language_model.model.", 3, sa::Site::o) == "language_model.model.layers.3.self_attn.o_proj.trellis", "o name");
    check(sa::tensor_name("language_model.model.", 9, sa::Site::head) == "language_model.lm_head.trellis", "head name ignores layer and prefix");
}

void test_cuts() {
    const auto d = real_dims();
    check(d.hidden == 6144 && d.q == 8192 && d.kv == 512 && d.vocab == 200064 && d.vocab_pad == 100096 && d.layers == 60, "model dims");
    for (unsigned rank = 0; rank < 2; ++rank) {
        const auto q = sa::cut_of(sa::Site::q, rank, d), k = sa::cut_of(sa::Site::k, rank, d), v = sa::cut_of(sa::Site::v, rank, d);
        const auto o = sa::cut_of(sa::Site::o, rank, d), h = sa::cut_of(sa::Site::head, rank, d);
        check(!q.by_input && q.rows == 8192 && q.columns == 6144 && q.first == rank * 4096ULL && q.count == 4096, "q cut");
        check(!k.by_input && k.first == rank * 256ULL && k.count == 256 && !v.by_input && v.first == k.first, "k / v cut");
        check(o.by_input && o.rows == 6144 && o.columns == 8192 && o.first == rank * 4096ULL && o.count == 4096 &&
                  o.slice_rows() == 6144 && o.slice_columns() == 4096,
              "o is an input slice of this rank's heads");
        check(!h.by_input && h.first == (rank == 0 ? 0ULL : 100096ULL) && h.count == (rank == 0 ? 100096ULL : 99968ULL), "head half");
        check(q.first % 128 == 0 && k.first % 128 == 0 && o.first % 128 == 0 && h.first % 128 == 0 && h.count % 128 == 0, "H128 aligned");
    }
    const auto h0 = sa::cut_of(sa::Site::head, 0, d), h1 = sa::cut_of(sa::Site::head, 1, d);
    check(h0.count + h1.count == d.vocab && h1.first == h0.count, "head halves tile the vocabulary");
    check(throws([&] { (void)sa::cut_of(sa::Site::q, 2, d); }), "rank outside the world");
    // Bytes per rank per decode token (what the SP4 image reads, the prediction's input): 68 B per 128 inputs.
    const sa::Request attn{true, false}, head{false, true};
    const auto a0 = sa::rank_bytes(attn, 0, d), a1 = sa::rank_bytes(attn, 1, d);
    check(a0 == a1 && a0 == 60ULL * (4096 * 48 * 68 + 2 * 256 * 48 * 68 + 6144 * 32 * 68), "attention SP4 bytes per rank");
    check(sa::rank_bytes(head, 0, d) == 100096ULL * 48 * 68 && sa::rank_bytes(head, 1, d) == 99968ULL * 48 * 68, "head SP4 bytes");
    check(sa::rank_bytes({true, true}, 0, d) == a0 + sa::rank_bytes(head, 0, d), "both");
    for (unsigned rank = 0; rank < 2U; ++rank) {
        const auto n = sa::needs({true, true}, rank, d, "language_model.model.");
        std::uint64_t sum = 0;
        for (const auto& x : n) sum += x.cut.slice_bytes();
        check(n.size() == 4ULL * d.layers + 1U && n.front().tensor == sa::tensor_name("language_model.model.", 0, sa::Site::q) &&
                  n[3].cut.by_input && n.back().tensor == "language_model.lm_head.trellis" &&
                  sum == sa::rank_bytes({true, true}, rank, d) && strix::weight::sp4_rank::arena_bytes(n) >= sum,
              "needs: every site of every layer then the head, bytes = rank_bytes");
    }
    // The trellis K6 image reads 6 bits x weights; SP4 reads 68/128 x 8 = 4.25 bits: the saving is 1 - 4.25/6.
    const double weights = static_cast<double>(a0) / 68.0 * 128.0;
    const double k6 = weights * 6.0 / 8.0;
    check(k6 - static_cast<double>(a0) > 0.69e9 && k6 - static_cast<double>(a0) < 0.71e9, "K6 -> SP4 saves about 0.70 GB per rank per token");
}

// A synthetic SP4 matrix whose every byte tells where it sits (row, superblock, byte).
std::vector<std::uint8_t> synthetic(std::uint64_t rows, std::uint64_t columns) {
    std::vector<std::uint8_t> m(rows * sl::row_bytes(columns));
    for (std::size_t i = 0; i < m.size(); ++i) m[i] = static_cast<std::uint8_t>((i * 2654435761ULL) >> 13);
    return m;
}

void test_slices() {
    const std::uint64_t rows = 6, cols = 5 * 128;
    const auto m = synthetic(rows, cols);
    check(sl::row_bytes(cols) == 5 * 68 && sl::admitted(m.size(), rows, cols), "geometry");
    const auto out = sl::output_slice(m, rows, cols, 2, 3);
    check(out.size() == 3 * sl::row_bytes(cols) && out.data() == m.data() + 2 * sl::row_bytes(cols), "output slice is a view of rows 2..4");
    const auto in = sl::input_slice(m, rows, cols, 128, 256);
    bool same = in.size() == rows * 2 * 68;
    for (std::uint64_t r = 0; same && r < rows; ++r)
        for (std::uint64_t b = 0; b < 2 * 68; ++b) same = same && in[r * 2 * 68 + b] == m[r * 5 * 68 + 68 + b];
    check(same, "input slice keeps superblocks 1..2 of every row");
    check(sl::input_slice(m, rows, cols, 0, cols) == std::vector<std::uint8_t>(m.begin(), m.end()), "full input slice = the matrix");
    check(throws([&] { (void)sl::input_slice(m, rows, cols, 64, 128); }), "unaligned input slice refused");
    check(throws([&] { (void)sl::input_slice(m, rows, cols, 512, 256); }), "input slice past the end refused");
    check(throws([&] { (void)sl::output_slice(m, rows, cols, 4, 3); }), "output slice past the end refused");
    check(throws([&] { (void)sl::output_slice(std::span<const std::uint8_t>(m.data(), m.size() - 1), rows, cols, 0, 1); }), "short payload refused");
}

void test_decline() {
    const sa::Request both{true, true}, attn{true, false}, head{false, true};
    sa::PackFacts ok{true, true, true, true, true, true, true, true, true};
    check(sa::decide({}, true, ok) == sa::Outcome::off, "nothing requested: off");
    check(sa::decide(both, true, ok) == sa::Outcome::on && sa::decide(attn, true, ok) == sa::Outcome::on, "all facts good: on");
    check(sa::decide(attn, false, ok) == sa::Outcome::prerequisite &&
              std::string(sa::outcome_text(sa::Outcome::prerequisite)).find("STRIX_MM_LINEARS") != std::string::npos,
          "attention needs the decode linear path");
    check(sa::decide(head, false, ok) == sa::Outcome::on, "the head does not");
    auto f = ok;
    f.exists = false;
    check(sa::decide(both, true, f) == sa::Outcome::no_pack, "absent pack declines");
    f = ok;
    f.opened = false;
    check(sa::decide(both, true, f) == sa::Outcome::open_failed, "unreadable pack declines");
    f = ok;
    f.pin_set = false;
    check(sa::decide(both, true, f) == sa::Outcome::identity_unpinned, "no pinned identity declines");
    f = ok;
    f.pin_wellformed = false;
    check(sa::decide(both, true, f) == sa::Outcome::identity_malformed, "malformed pin declines");
    f = ok;
    f.identity_equal = false;
    check(sa::decide(both, true, f) == sa::Outcome::identity_mismatch, "different pack declines");
    f = ok;
    f.payload_ok = false;
    check(sa::decide(both, true, f) == sa::Outcome::payload_mismatch, "payload not matching its identity declines");
    f = ok;
    f.entries_present = false;
    f.entries_shaped = false;
    check(sa::decide(both, true, f) == sa::Outcome::entry_missing, "missing entry wins over a bad shape");
    f = ok;
    f.entries_shaped = false;
    check(sa::decide(both, true, f) == sa::Outcome::entry_shape, "bad shape declines");
    f = ok;
    f.entries_sp4t = false;
    check(sa::decide(both, true, f) == sa::Outcome::not_sp4t, "not fixed-table SP4 declines");
    for (const auto o : {sa::Outcome::on, sa::Outcome::off, sa::Outcome::no_pack, sa::Outcome::open_failed, sa::Outcome::identity_unpinned,
                         sa::Outcome::identity_malformed, sa::Outcome::identity_mismatch, sa::Outcome::payload_mismatch,
                         sa::Outcome::entry_missing, sa::Outcome::entry_shape, sa::Outcome::not_sp4t, sa::Outcome::prerequisite})
        check(std::string(sa::outcome_text(o)).size() > 1, "every outcome has a receipt text");
    check(sa::parse_request("1").attention && sa::parse_request("1").head && !sa::parse_request("head").attention &&
              !sa::parse_request("attn").head && !sa::parse_request("0").any() && !sa::parse_request("").any(),
          "request values");
    check(throws([] { (void)sa::parse_request("2"); }), "unknown request value refused");
    strix::weight::Digest256 d{};
    d.bytes[0] = 0xAB;
    d.bytes[31] = 0x01;
    check(sa::hex(d).size() == 64 && sa::hex(d).substr(0, 2) == "ab" && sa::hex(d).substr(62) == "01", "digest hex");
}

using EnvMap = std::map<std::string, std::string>;
strix::profile::Lookup lookup(const EnvMap& m) {
    return [&m](const char* k) -> const char* {
        const auto it = m.find(k);
        return it == m.end() ? nullptr : it->second.c_str();
    };
}

void test_lever() {
    const EnvMap none;
    auto p = md::prefill_policy(lookup(none));
    check(p.decode_sp4 == "0" && p.decode_sp4_asked == "default", "plain invocation: SP4 decode off");
    const EnvMap explicit1{{"STRIX_MM_DECODE_SP4", "1"}}, head{{"STRIX_MM_DECODE_SP4", "head"}}, bad{{"STRIX_MM_DECODE_SP4", "x"}};
    p = md::prefill_policy(lookup(explicit1));
    check(p.decode_sp4 == "1" && p.decode_sp4_asked == "1", "explicit switch");
    check(md::prefill_policy(lookup(head)).decode_sp4 == "head", "explicit head");
    check(throws([&] { (void)md::prefill_policy(lookup(bad)); }), "unknown value refused by the one resolver");
    // FAST / TURBO declare the target and keep it pending: the profile word alone does not run it.
    for (const char* word : {"fast", "turbo"}) {
        const EnvMap prof{{md::kProductProfileEnv, word}};
        check(md::prefill_policy(lookup(prof)).decode_sp4 == "0", std::string(word) + ": pending, not applied");
        const auto r = md::profile_resolution(lookup(prof));
        const auto* e = r.find("decode_sp4");
        check(e != nullptr && e->status == strix::profile::Status::pending && e->target == "1", std::string(word) + ": declared target 1, pending");
    }
    const EnvMap quality{{md::kProductProfileEnv, "quality"}};
    check(md::prefill_policy(lookup(quality)).decode_sp4 == "0", "quality untouched");
    const auto r = md::profile_resolution(lookup(explicit1));
    const auto* e = r.find("decode_sp4");
    check(e != nullptr && e->value == "1", "explicit value reaches the resolution");
}

void test_tap() {
    const auto path = (std::filesystem::temp_directory_path() / "strix-mm-sp4-tap-test.moments").string();
    sa::MomentTap tap(path, "language_model.model.", 60, 6144);
    check(throws([&] { std::vector<float> r(6144, 1.0F); tap.add_head(r.data(), 1); }), "rows before a window refused");
    const std::vector<std::uint32_t> ids{1, 2, 3, 4};
    tap.begin_window(ids);
    std::vector<float> rows(2 * 6144);
    for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = static_cast<float>(i % 6144 == 5 ? 3 : 1);
    tap.add_attention(0, rows.data(), 2);
    tap.add_attention(59, rows.data(), 2);
    tap.add_head(rows.data(), 2);
    tap.write();
    const auto back = strix::weight::calib::MomentSet::read(path);
    check(back.layout() == strix::weight::calib::MomentLayout::diagonal, "diagonal layout on disk");
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

}  // namespace

int main() {
    test_names();
    test_cuts();
    test_slices();
    test_decline();
    test_lever();
    test_tap();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::puts("strix-minimax-sp4-attn-tests: all checks passed");
    return 0;
}
