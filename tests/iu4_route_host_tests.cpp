// Host test of the shared IU4 contract (strix/lowprec/iu4_route.hpp): the decoder-table byte arithmetic, the decode read
// rule, the audit of profile columns and the bound engine rows; plus the MiniMax scope adapter on the shared parser.
#include "strix/lowprec/iu4_route.hpp"

#include "minimax/engine/mm_fast_i4.hpp"
#include "minimax/engine/mm_profile_table.hpp"
#include "strix/deepseek41_pair_profile_table.hpp"
#include "strix/glm_pair_profile_table.hpp"
#include "strix/profiles/hy4.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

namespace iu4 = strix::lowprec::iu4;
namespace sp = strix::profile;
using strix::weight::DecoderFormat;

constexpr bool close_to(double a, double b) { return a - b < 1e-9 && b - a < 1e-9; }

// A synthetic lever: builtin / off "src", IU4 value "i4", selected in `column` when ready.
constexpr sp::Lever lever(sp::Name column, bool ready, sp::Kind kind = sp::Kind::bit_changing,
                          std::string_view builtin = "src") {
    sp::Lever l{};
    l.name = "i4_lever";
    l.builtin = builtin;
    l.kind = kind;
    l.value[static_cast<std::size_t>(column)] = "i4";
    l.ready[static_cast<std::size_t>(column)] = ready;
    l.runnable = {true, true, true, true};
    l.off = "src";
    l.identity = {{{"src", "v1"}, {"i4", "i4-v1"}}};
    return l;
}

constexpr iu4::Row decode_row(iu4::Source source, bool receipt = false) {
    return {.lever = "i4_lever", .on_value = "i4", .decode = iu4::Kernel::grouped_w4a16,
            .residency = iu4::Residency::replaces, .source = source, .decode_receipt = receipt,
            .evidence = "fixture"};
}

void byte_arithmetic() {
    check(close_to(iu4::kBitsPerWeight, 4.25), "IU4 g64 is 4.25 bpw");
    check(close_to(iu4::bits_per_weight({DecoderFormat::q8_0}), 8.5), "Q8_0 is 8.5 bpw");
    check(close_to(iu4::bits_per_weight({DecoderFormat::exl3, 4U, 0.0}), 4.0), "EXL3 K4 is 4 bpw");
    check(close_to(iu4::bits_per_weight({DecoderFormat::exl3, 3U, 0.0}), 3.0), "EXL3 K3 is 3 bpw");
    check(close_to(iu4::bits_per_weight({DecoderFormat::iq2_xxs}), 2.0625), "IQ2_XXS is 2.0625 bpw");
    check(close_to(iu4::bits_per_weight({DecoderFormat::q2_k}), 2.625), "Q2_K is 2.625 bpw");
    check(close_to(iu4::bits_per_weight({DecoderFormat::nvfp4, 0U, 0.5}), 4.5), "NVFP4 + E4M3 scales is 4.5 bpw");
    check(iu4::bits_per_weight({DecoderFormat::exl3, 0U, 0.0}) == 0.0, "a trellis source needs its rate");
    check(iu4::bits_per_weight({DecoderFormat::none}) == 0.0, "an unsized source is 0");

    check(close_to(iu4::decode_read_ratio(decode_row({DecoderFormat::q8_0})), 0.5), "Q8_0 copy reads 0.5x");
    check(iu4::decode_pays_bytes(decode_row({DecoderFormat::q8_0})), "Q8_0 copy pays bytes");
    check(close_to(iu4::decode_read_ratio(decode_row({DecoderFormat::exl3, 4U, 0.0})), 1.0625), "EXL3 K4 reads 1.0625x");
    check(!iu4::decode_pays_bytes(decode_row({DecoderFormat::exl3, 4U, 0.0})), "EXL3 K4 does not pay bytes");
    check(!iu4::decode_pays_bytes(decode_row({DecoderFormat::exl3, 3U, 0.0})), "EXL3 K3 does not pay bytes");
    check(iu4::decode_pays_bytes(decode_row({DecoderFormat::nvfp4, 0U, 0.5})), "NVFP4 reads 0.94x");
    auto direct = decode_row({DecoderFormat::iq2_xxs});
    direct.residency = iu4::Residency::direct;
    direct.decode = iu4::Kernel::grouped_w4a16;
    check(close_to(iu4::decode_read_ratio(direct), 1.0) && !iu4::decode_pays_bytes(direct), "a direct product reads the stored codes");
    iu4::Row prefill_only{.lever = "i4_lever", .on_value = "i4", .prefill = iu4::Kernel::grouped_iu4a4,
                          .residency = iu4::Residency::jit, .source = {DecoderFormat::exl3, 3U, 0.0},
                          .evidence = "fixture"};
    check(iu4::decode_read_ratio(prefill_only) == 0.0, "no decode kernel, no ratio");
}

void audit_rules() {
    using N = sp::Name;
    const auto turbo = std::array{lever(N::turbo, true)};
    const auto pending = std::array{lever(N::turbo, false)};
    const auto k4 = decode_row({DecoderFormat::exl3, 4U, 0.0});

    check(!iu4::audit(k4, turbo).empty(), "a TURBO decode default on K4 without a receipt is refused");
    check(iu4::audit(decode_row({DecoderFormat::exl3, 4U, 0.0}, true), turbo).empty(), "a decode receipt admits it");
    check(iu4::audit(decode_row({DecoderFormat::q8_0}), turbo).empty(), "a byte win admits a decode default");
    check(iu4::audit(k4, pending).empty(), "a pending column is not a default");

    auto provisional = lever(N::fast, false);
    provisional.provisional[static_cast<std::size_t>(N::fast)] = true;
    check(!iu4::audit(k4, std::array{provisional}).empty(), "a provisional column counts as a default");

    check(!iu4::audit(decode_row({DecoderFormat::q8_0}), std::array{lever(N::standard, true)}).empty(),
          "the default column keeps the stored format");
    check(!iu4::audit(decode_row({DecoderFormat::q8_0}), std::array{lever(N::turbo, false, sp::Kind::bit_changing, "i4")}).empty(),
          "a lossy builtin is refused");
    check(!iu4::audit(decode_row({DecoderFormat::q8_0}), std::array{lever(N::turbo, false, sp::Kind::exact)}).empty(),
          "an exact lever cannot carry IU4");

    iu4::Row prefill{.lever = "i4_lever", .on_value = "i4", .prefill = iu4::Kernel::grouped_iu4a4,
                     .residency = iu4::Residency::jit, .source = {DecoderFormat::exl3, 3U, 0.0},
                          .evidence = "fixture"};
    check(!iu4::audit(prefill, turbo).empty(), "a prefill default needs a prefill receipt");
    prefill.prefill_receipt = true;
    check(iu4::audit(prefill, turbo).empty(), "a prefill receipt admits it");
    prefill.decode = iu4::Kernel::grouped_w4a16;
    check(!iu4::audit(prefill, pending).empty(), "per-prefill slots hold no decode image");

    auto wrong = decode_row({DecoderFormat::q8_0});
    wrong.lever = "other";
    check(!iu4::audit(wrong, pending).empty(), "the row must name a lever of the table");
    wrong = decode_row({DecoderFormat::q8_0});
    wrong.on_value = "undeclared";
    check(!iu4::audit(wrong, pending).empty(), "the IU4 value must be identified");
    wrong = decode_row({DecoderFormat::exl3, 0U, 0.0});
    check(!iu4::audit(wrong, pending).empty(), "an unsized source is refused");
    wrong = decode_row({DecoderFormat::q8_0});
    wrong.decode = iu4::Kernel::grouped_iu4a4;
    check(!iu4::audit(wrong, pending).empty(), "decode runs a W4A16 family");
    wrong = decode_row({DecoderFormat::q8_0});
    wrong.decode = iu4::Kernel::none;
    check(!iu4::audit(wrong, pending).empty(), "a row binds a phase");
}

void engine_rows() {
    namespace glm = strix::glm::rank_defaults;
    namespace ds = strix::deepseek41::pair_defaults;
    namespace mm = strix::minimax::defaults;
    namespace hy = strix::hy4::profile;
    check(iu4::audit(glm::kIu4StoredI4, glm::product_profile_table).empty(), "GLM stored_i4 conforms");
    check(iu4::audit(ds::kIu4MoeIu4, ds::profile_table).empty(), "DS41 moe_iu4 conforms");
    check(iu4::audit(mm::kIu4ModelFormat, mm::profile_table).empty(), "MiniMax model_format conforms");
    check(iu4::audit(mm::kIu4Layers, mm::profile_table).empty(), "MiniMax iu4_layers conforms");
    check(iu4::audit(hy::kIu4DecodeIu4, hy::table).empty(), "HY4 decode_iu4 conforms");

    check(close_to(iu4::decode_read_ratio(glm::kIu4StoredI4), 1.0625), "GLM decode image reads 1.0625x the K4 experts");
    check(!iu4::decode_pays_bytes(glm::kIu4StoredI4) && !glm::kIu4StoredI4.decode_receipt,
          "GLM decode has no byte win and no receipt: no column may select it");
    check(glm::kIu4StoredI4.prefill_receipt, "GLM prefill timing receipt recorded (pair 8K -2.4 %)");
    {
        // The measured C1 decode loss keeps the TURBO column pending: flipping it without a decode receipt fails.
        auto flipped = glm::product_profile_table;
        for (auto& lever : flipped)
            if (lever.name == "stored_i4") lever.ready[3] = true;  // columns: default, fast, quality, turbo
        check(!iu4::audit(glm::kIu4StoredI4, flipped).empty(), "GLM TURBO flip without a decode receipt is refused");
    }
    check(mm::kIu4ModelFormat.decode == iu4::Kernel::none, "MiniMax decode keeps the K3 EXL3 experts");
    check(ds::kIu4MoeIu4.decode == iu4::Kernel::none && !ds::kIu4MoeIu4.prefill_receipt, "DS41 IU4 is prefill only, measured slower");
    check(iu4::decode_pays_bytes(hy::kIu4DecodeIu4), "HY4 Q8_0 copies pay bytes");

    const std::string glm_line = iu4::describe(glm::kIu4StoredI4);
    check(glm_line.find("stored_i4=fast_i4") != std::string::npos, "describe names the lever value");
    check(glm_line.find("decode reads 1.06x the stored bytes (no byte win; a decode default needs a timing receipt)") !=
              std::string::npos, "describe states the GLM read verdict");
    check(glm_line.find("stored 4.00 bpw, IU4 4.25 bpw") != std::string::npos, "describe states both widths");
    check(iu4::describe(mm::kIu4ModelFormat).find("decode keeps the stored pack") != std::string::npos,
          "describe states that MiniMax decode keeps EXL3");
    check(iu4::describe(hy::kIu4DecodeIu4).find("0.50x the stored bytes (byte win)") != std::string::npos,
          "describe states a byte win");
}

void minimax_scope() {
    namespace fi = strix::minimax::engine::fast_i4;
    check(fi::scope(nullptr) == fi::Scope::all && fi::scope("") == fi::Scope::all, "MiniMax scope default is all");
    check(fi::scope("all") == fi::Scope::all && fi::scope("gate_up") == fi::Scope::gate_up, "MiniMax scope words");
    bool threw = false;
    try {
        static_cast<void>(fi::scope("gu"));
    } catch (const std::invalid_argument& error) {
        threw = std::string(error.what()) == "STRIX_MMX_FAST_I4_SCOPE must be gate_up or all";
    }
    check(threw, "MiniMax scope refuses other words with the shared message");
}

}  // namespace

int main() {
    byte_arithmetic();
    audit_rules();
    engine_rows();
    minimax_scope();
    if (failures != 0) {
        std::fprintf(stderr, "iu4_route_host_tests: %d failure(s)\n", failures);
        return EXIT_FAILURE;
    }
    std::puts("iu4_route_host_tests: PASS");
    return EXIT_SUCCESS;
}
