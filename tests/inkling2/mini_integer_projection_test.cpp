#include "inkling2/inkling2_mini_integer_policy.hpp"

#include <array>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace {

namespace mini = strix::inkling2;
namespace lp = strix::lowprec;
namespace profile = strix::profile;

using Mode = mini::MiniIntegerMode;
using Kind = mini::MiniAppendKind;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

profile::Resolution resolve(profile::Name tier, const char* key = "", const char* value = nullptr) {
    profile::Inputs inputs;
    inputs.profile = tier;
    inputs.env = [key, value](const char* name) { return std::strcmp(key, name) == 0 ? value : nullptr; };
    return profile::resolve(mini::kMiniProfile, inputs);
}

void test_policy() {
    constexpr std::array switches{
        "STRIX_INK_INTEGER_PREFILL_DENSE", "STRIX_INK_INTEGER_PREFILL_MOE",
        "STRIX_INK_INTEGER_DECODE_DENSE", "STRIX_INK_INTEGER_DECODE_MOE",
    };
    constexpr std::array fields{
        &mini::MiniIntegerSelection::prefill_dense, &mini::MiniIntegerSelection::prefill_moe,
        &mini::MiniIntegerSelection::decode_dense, &mini::MiniIntegerSelection::decode_moe,
    };
    constexpr std::array values{"w8a8", "w4a8", "w4a4"};
    constexpr std::array modes{Mode::w8a8, Mode::w4a8, Mode::w4a4};

    auto previous = mini::kMiniProfile;
    previous.table = previous.table.first(previous.table.size() - switches.size());
    for (const auto tier : {profile::Name::standard, profile::Name::fast, profile::Name::turbo}) {
        const auto baseline = resolve(tier);
        profile::Inputs clean;
        clean.profile = tier;
        clean.env = [](const char*) -> const char* { return nullptr; };
        require(baseline.fingerprint() == profile::resolve(previous, clean).fingerprint(),
                "the appended measurement rows leave the incumbent fingerprint unchanged");
        require(!mini::mini_integer_selection(baseline).active(), "default must retain the qualified rows");
        for (std::size_t slot = 0; slot < switches.size(); ++slot) {
            const auto disabled = resolve(tier, switches[slot], "0");
            require(!mini::mini_integer_selection(disabled).active() &&
                    baseline.fingerprint() == disabled.fingerprint(), "explicit off preserves the profile identity");
            for (std::size_t i = 0; i < modes.size(); ++i) {
                const auto candidate = resolve(tier, switches[slot], values[i]);
                if (tier == profile::Name::standard) {
                    bool refused = false;
                    try { (void)mini::mini_integer_selection(candidate); }
                    catch (const std::invalid_argument&) { refused = true; }
                    require(refused, "EXACT refused the bit-changing arm");
                } else {
                    const auto selection = mini::mini_integer_selection(candidate);
                    require(candidate.fingerprint() != baseline.fingerprint(), "measurement has its own identity");
                    for (std::size_t field = 0; field < fields.size(); ++field)
                        require(selection.*fields[field] == (field == slot ? modes[i] : Mode::off),
                                "explicit mode reaches only the requested phase and projection");
                    require(selection.moe(Kind::verify) == selection.moe(Kind::decode) &&
                            selection.dense(Kind::verify) == selection.dense(Kind::decode),
                            "verify keeps the decode operands");
                }
            }
        }
    }
}

void test_routes() {
    using enum lp::Device;
    for (auto device : {gfx1151, rdna3, sm_90, sm_120}) {
        const auto caps = lp::capabilities(device);
        const bool hip = caps.family == lp::InstructionFamily::rdna_wmma;
        for (auto tier : {lp::Tier::fast, lp::Tier::turbo}) {
            for (auto mode : {Mode::w8a8, Mode::w4a8, Mode::w4a4}) {
                const auto route = lp::integer_projection_route(caps, tier, mode);
                require(route.body == lp::Body::native && lp::valid(route.candidate.contract) &&
                        !route.candidate.quality_passed && route.candidate.time_ns == 0U, "opt-in native contract");
                const auto& contract = route.candidate.contract;
                require(contract.a.format == (mode == Mode::w4a4 ? lp::Format::int4 : lp::Format::int8) &&
                        contract.b.format == (mode == Mode::w8a8 ? lp::Format::int8 : lp::Format::int4) &&
                        contract.accumulate == lp::Accumulate::i32_then_fp32,
                        "native route has the requested signed code widths and accumulate");
                require(route.candidate.matrix == (hip ? (mode == Mode::w4a4 ? lp::MatrixClass::iu4 : lp::MatrixClass::iu8)
                                                        : lp::MatrixClass::int8), "backend instruction class");
                require(!lp::integer_projection_route(caps, lp::Tier::exact, mode), "EXACT excludes integer contract");
                constexpr std::span<const lp::Candidate<lp::GemmQContract>> no_receipts{};
                const auto incumbent = lp::resolve(caps, tier, lp::kBf16Projection, no_receipts);
                require(incumbent.identity() == lp::kBf16Projection.identity, "unmeasured candidate remains opt-in");
            }
        }
        const auto exact = lp::integer_projection_route(caps, lp::Tier::exact, Mode::off);
        require(exact.candidate.contract == lp::kBf16Projection.contract && lp::exact_storage(exact.candidate.contract),
                "EXACT keeps the BF16 reference");
    }
    for (auto device : {unknown, cdna3, rdna4, cpu_reference})
        require(!lp::integer_projection_route(lp::capabilities(device), lp::Tier::fast, Mode::w8a8),
                "unsupported tile ABI is refused");
}

void test_shapes() {
    // Chunk geometry is independent of absolute prompt length. Include one-row
    // tails and the narrow, wide and maximum supported launch sizes.
    for (unsigned rows : {1U, 2U, 16U, 17U, 64U, 128U, 512U, 1024U, 4096U, 65535U}) {
        for (auto role : mini::kMiniIntegerDenseRoles) {
            const auto spec = mini::mini_attention_projection_spec(role);
            require(lp::fits_integer_projection(rows, spec.output_width, spec.input_width), "dense projection geometry");
        }
        for (auto projection : {mini::MiniExpertProjection::gate_up, mini::MiniExpertProjection::down}) {
            const auto shape = mini::mini_expert_geometry(projection);
            require(lp::fits_integer_projection(rows, shape.outputs, shape.inputs), "expert projection geometry");
        }
        for (auto kind : {Kind::prefill, Kind::decode, Kind::verify}) {
            const auto before = mini::mini_resident_chunk_route(kind, rows, true, false, true);
            const auto off = mini::mini_integer_chunk_route(kind, rows, true, false, true, false, false);
            const auto on = mini::mini_integer_chunk_route(kind, rows, true, false, true, false, true);
            require(before.packed_moe == off.packed_moe && before.attention_rows == off.attention_rows &&
                    before.step_graph == off.step_graph, "off retains the BF16 dispatch");
            require(!on.packed_moe && on.attention_rows == before.attention_rows, "integer MoE uses the grouped dispatch");
        }
    }
    require(!lp::fits_integer_projection(1, mini::kHiddenWidth, mini::kRelativeWidth) &&
            !lp::fits_integer_projection(0, mini::kHiddenWidth, mini::kHiddenWidth), "partial groups and empty calls refused");
}

}  // namespace

int main() {
    try {
        test_policy();
        test_routes();
        test_shapes();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
