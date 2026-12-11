#include "inkling2/inkling2_mini_moe_dispatch.hpp"
#include "inkling2/inkling2_mini_weight_options.hpp"
#include "moe_core/grouped_sp3_repack.hpp"
#include "strix/weight/pack_plan.hpp"
#include "strix/weight/strixpack_cpu.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

namespace ink = strix::inkling2;
namespace sp = strix::weight::sp;
namespace ms = strix::weight::microscaled;
namespace pack = strix::moe_core::grouped_strixpack;
using Storage = sp::SP3Storage;
using Operand = ms::PackedOperand<ms::MatrixFormat::sp3>;

void require(bool test, const char* error) {
    if (!test) throw std::runtime_error(error);
}

void site_bytes() {
    using Projection = ink::MiniExpertProjection;
    for (const auto projection : {Projection::gate_up, Projection::down}) {
        const bool fused = projection == Projection::gate_up;
        const unsigned rows = fused ? 2U * ink::kExpertWidth : ink::kHiddenWidth;
        const unsigned columns = fused ? ink::kHiddenWidth : ink::kExpertWidth;
        const auto site = pack::Sp3Site::make(ink::kExperts, rows, columns, ink::mini_expert_row_order(projection));
        const auto payload = strix::weight::strixpack_matrix_bytes(strix::weight::kSP3WeightStorage, rows, columns);
        require(payload == std::uint64_t{rows} * (columns / 128U) * 52U, "SP3 pack-plan payload");
        require(site.matrix_bytes == sp::kHeaderBytes + payload, "SP3 per-expert bytes");
        require(site.bytes == ink::kExperts * site.matrix_bytes, "SP3 per-site bytes");
        require(site.matrix_bytes % alignof(std::uint32_t) == 0U, "SP3 per-expert word alignment");
        require(strix::moe_core::grouped_dispatch::has_sp3<ink::MiniMoeSp3Config,
                   strix::moe_core::grouped_dispatch::HipBackend>, "HIP SP3 trait");
        require(!strix::moe_core::grouped_dispatch::has_sp3<ink::MiniMoeConfig,
                   strix::moe_core::grouped_dispatch::HipBackend>, "checkpoint trait isolation");
        require(!strix::moe_core::grouped_dispatch::has_sp3<ink::MiniMoeSp3Config,
                   strix::moe_core::grouped_dispatch::CudaBackend>, "CUDA SP3 refusal");
    }
    std::cout << "SP3 pack-plan PASS gate_up down\n";
}

void check_tiles(const pack::Sp3Site& site, std::span<const std::uint8_t> matrix) {
    sp::Header header;
    require(*sp::Header::read(matrix.first(sp::kHeaderBytes), Storage::bits, header) == '\0', "SP3 header");
    const Operand operand{site.operand(matrix.data(), header.base)};
    std::vector<float> reference(site.rows * site.columns);
    sp::cpu_decode(3, sp::CpuIsa::scalar)(header, matrix.data() + sp::kHeaderBytes,
                                           site.rows, site.columns, reference.data());
    for (std::size_t logical = 0; logical < site.rows; ++logical) {
        const auto physical = ms::physical_row(site.order, site.rows, logical);
        for (unsigned k = 0; k < site.columns; k += Operand::kTileColumns) {
            std::uint32_t pairs[8];
            operand.decode_bf16(operand.load_tile16(logical, k), pairs);
            for (unsigned j = 0; j < Operand::kTileColumns; ++j) {
                const auto got = static_cast<std::uint16_t>(pairs[j / 2U] >> (16U * (j % 2U)));
                const auto want = strix::weight::scalar_float::bf16_encode(reference[physical * site.columns + k + j]);
                require(got == want, "SP3 device operand and CPU decode differ");
            }
        }
    }
}

void fused_round_trip() {
    constexpr unsigned rows = 6U, columns = 256U;
    const auto site = pack::Sp3Site::make(1, rows, columns, ms::RowOrder::interleaved_halves);
    std::vector<float> input(rows * columns);
    for (unsigned row = 0; row < rows; ++row)
        for (unsigned k = 0; k < columns; ++k)
            input[row * columns + k] = static_cast<float>(static_cast<int>((k * 11U + row * 7U) % 97U) - 48)
                                       * static_cast<float>(row + 1U) / 256.0F;
    std::vector<std::uint8_t> bytes(site.matrix_bytes);
    (void)pack::encode_sp3_matrix(site, input, bytes);
    check_tiles(site, bytes);
    std::cout << "SP3 fused gate_up round trip PASS\n";
}

void repack_sources() {
    namespace wei = strix::weight;
    constexpr unsigned experts = 2U, rows = 4U, columns = 128U, elements = experts * rows * columns;
    const auto slice = [](const auto& bytes) {
        return wei::Slice{wei::memory_source(std::as_bytes(std::span(bytes))), {0U, bytes.size()}};
    };
    const std::array<unsigned char, 4> one{0, 0, 0x80, 0x3f};
    const std::array<unsigned char, 8> maxima{0, 0, 0x80, 0x3f, 0, 0, 0, 0x40};
    for (const auto format : {ms::MatrixFormat::nvfp4, ms::MatrixFormat::mxfp8}) {
        const bool nvfp4 = format == ms::MatrixFormat::nvfp4;
        const std::vector<std::uint8_t> codes(elements / (nvfp4 ? 2U : 1U), nvfp4 ? 0x2aU : 0xb8U);
        const std::vector<std::uint8_t> scales(elements / (nvfp4 ? 16U : 32U), nvfp4 ? 0x38U : 127U);
        const ms::ExpertSlabView source{format, ms::RowOrder::interleaved_halves, experts, rows, columns,
            slice(codes), slice(scales), nvfp4 ? slice(maxima) : wei::Slice{}, nvfp4 ? slice(one) : wei::Slice{}};
        const auto serial = pack::repack_sp3_site(source, 1U);
        const auto parallel = pack::repack_sp3_site(source, 2U);
        require(serial.bytes == parallel.bytes && serial.bases == parallel.bases, "SP3 repack worker determinism");
        for (unsigned expert = 0; expert < experts; ++expert)
            check_tiles(serial.site, std::span(serial.bytes).subspan(expert * serial.site.matrix_bytes,
                                                                   serial.site.matrix_bytes));
    }
    std::cout << "SP3 source transcode PASS NVFP4 MXFP8\n";
}

void profile_admission() {
    namespace pf = strix::profile;
    const auto resolve = [](pf::Name name, const char* sp3_value, bool native = true) {
        ink::MiniWeightOptions options;
        options.tier.profile = name;
        options.tier.env = [sp3_value](std::string_view key) -> const char* {
            return key == "STRIX_MOE_EXPERTS_SP3" ? sp3_value : nullptr;
        };
        return ink::resolve_mini_profile(options, native);
    };
    for (const auto tier : {pf::Name::standard, pf::Name::fast, pf::Name::turbo})
        require(!ink::mini_experts_sp3(resolve(tier, nullptr)), "unqualified SP3 defaults off");
    require(ink::mini_experts_sp3(resolve(pf::Name::fast, "1")), "FAST SP3 qualification");
    require(ink::mini_experts_sp3(resolve(pf::Name::turbo, "1")), "TURBO SP3 qualification");
    require(!ink::mini_experts_sp3(resolve(pf::Name::fast, "0")), "SP3 off switch");
    const auto rejects = [&](pf::Name tier, bool native) {
        try {
            return !ink::mini_experts_sp3(resolve(tier, "1", native));
        } catch (const std::invalid_argument&) {
            return true;
        }
    };
    require(rejects(pf::Name::standard, true), "EXACT refuses SP3");
    require(rejects(pf::Name::fast, false), "host execution refuses SP3");
    std::cout << "SP3 profile PASS FAST/TURBO explicit, EXACT off\n";
}

void full_scale_domain() {
    const auto site = pack::Sp3Site::make(1, 64U, 128U, ms::RowOrder::contiguous);
    std::vector<std::uint8_t> bytes(site.matrix_bytes);
    std::array<unsigned, Storage::elements> codes{};
    for (unsigned j = 0; j < codes.size(); ++j) codes[j] = j % 8U;
    for (unsigned r = 0; r < site.rows; ++r) {
        std::array<std::uint8_t, Storage::groups> scales{};
        for (unsigned g = 0; g < scales.size(); ++g) scales[g] = static_cast<std::uint8_t>(r * scales.size() + g);
        sp::pack_block<Storage>(codes.data(), scales.data(), bytes.data() + sp::kHeaderBytes + r * Storage::bytes);
    }
    for (const auto base : {sp::kMinBase, -40, sp::kMaxBase}) {
        sp::Header header;
        header.bits = 3;
        header.base = static_cast<std::int8_t>(base);
        for (const auto& table : {sp::default_table<3>(), sp::linear_table<3>()}) {
            header.table = table;
            header.write(bytes.data());
            check_tiles(site, bytes);
        }
    }
    std::cout << "SP3 codec PASS all code and scale bytes\n";
}

}  // namespace

int main() try {
    site_bytes();
    fused_round_trip();
    full_scale_domain();
    repack_sources();
    profile_admission();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
