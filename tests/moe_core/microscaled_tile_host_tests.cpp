#include "cuda/core/mma_tile.cuh"
#include "core/microscaled_f16_staging.hpp"
#include "core/microscaled_pretile.hpp"
#include "core/nvfp4_bf16_table.hpp"
#include "inkling2/inkling2_mini_config.hpp"
#include "moe_core/grouped_dispatch.hpp"
#include "strix/numeric/f16_bits.hpp"
#include "strix/weight/host_lowbit.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {

namespace mma = strix::cuda::core::mma;
namespace tile = mma::microscaled;
namespace native = strix::cuda::core::native_mma;
namespace moe = strix::moe_core;
namespace model = strix::inkling2;
namespace packed = strix::weight::microscaled;
using Small = tile::TileShape<native::kDecodeMBlocks, tile::kDecodeOutputs>;
using Wide = tile::TileShape<native::kTileMBlocks, tile::kTileOutputs>;

bool resident_expert_batch_decode_admission() {
    namespace lp = strix::lowprec;
    using enum packed::MatrixFormat;
    const auto normal = lp::expert_batch_decode_capability(lp::capabilities(lp::Device::rdna35));
    const auto registers = lp::hip_register_decode_capability("gfx1151:xnack-");
    std::array format{nvfp4, mxfp8, nvfp4, mxfp8};
    const auto bind = [&](auto requested, unsigned max_rows, std::ostream& receipt) {
        return lp::bind_resident_expert_batch_decode(requested, max_rows, static_cast<unsigned>(format.size()),
            [&](unsigned image) { return format[image]; }, "STRIX_INK_WIDE_GROUPED_MOE", receipt);
    };
    for (const auto caps : {normal, registers}) {
        std::ostringstream receipt;
        const auto bound = bind(caps, 64U, receipt);
        if (!receipt.str().empty() || bound.identity() != lp::kHipGroupedBf16DecodeIdentity ||
            bound.register_wmma != caps.register_wmma) return false;
        for (const unsigned rows : {1U, 8U, 9U, 16U, 17U, 32U, 33U, 64U}) {
            if (!bound.admits_target(rows, true, false) || !bound.admits_target(rows, false, false) ||
                bound.admits_target(rows, false, true)) return false;
        }
    }
    std::ostringstream width_decline;
    if (bind(normal, normal.max_rows + 1U, width_decline).min_rows != 0U ||
        width_decline.str().find("every resident decode and verify width") == std::string::npos) return false;
    format.back() = affine4;
    std::ostringstream image_decline;
    const auto refused = bind(normal, 64U, image_decline);
    return refused.min_rows == 0U && image_decline.str().find("outside the grouped BF16 format set") != std::string::npos;
}

constexpr bool narrow_prefill_admission() {
    using namespace moe::grouped_dispatch;
    using enum moe::grouped_w4a4::Activations;
    using Format = packed::MatrixFormat;
    return hip_repacked_prefill_rows_invariant(Format::nvfp4, "gfx1151:xnack-") &&
           !hip_repacked_prefill_rows_invariant(Format::nvfp4, "gfx1150") &&
           !hip_repacked_prefill_rows_invariant(Format::mxfp8, "gfx1151") &&
           !hip_repacked_prefill_rows_invariant(Format::sp3, "gfx1151") &&
           !hip_repacked_prefill_rows_invariant(Format::affine4, "gfx1151") &&
           cuda_repacked_prefill_rows_invariant(Format::nvfp4) &&
           !cuda_repacked_prefill_rows_invariant(Format::mxfp8) &&
           !cuda_repacked_prefill_rows_invariant(Format::sp3) &&
           !cuda_repacked_prefill_rows_invariant(Format::affine4) &&
           hip_prompt_expert_operands(iu4_rot, true) == iu4_rot &&
           hip_prompt_expert_operands(iu4_rot, false) == bf16 &&
           hip_prompt_expert_operands(bf16, false) == bf16;
}
static_assert(narrow_prefill_admission());

template <packed::MatrixFormat Format>
bool k64_fragments() {
    using Operand = packed::PackedOperand<Format>;
    constexpr unsigned rows = 4U, columns = 128U;
    std::array<std::uint8_t, rows * columns / Operand::kValuesPerCodeByte> codes{};
    std::array<std::uint8_t, rows * columns / Operand::kBlockColumns> scales{};
    std::mt19937 rng(12345U);
    for (auto& code : codes) code = static_cast<std::uint8_t>(rng());
    for (auto& scale : scales) scale = static_cast<std::uint8_t>(rng());
    for (const auto order : {packed::RowOrder::contiguous, packed::RowOrder::interleaved_halves}) {
        const Operand operand{{codes.data(), scales.data(), rows, columns, 0.125F, order}};
        for (unsigned row = 0; row < rows; ++row)
            for (unsigned k = 0; k < columns; k += 64U) {
                auto stage = operand.load_tile64(row, k);
                for (unsigned i = 0; i < 4U; ++i) {
                    const auto a = stage.take_fragment(i), b = operand.load_tile16(row, k + 16U * i);
                    if (a.scale_code != b.scale_code || !std::ranges::equal(a.codes, b.codes)) return false;
                }
            }
    }
    return true;
}

template<bool Paired, bool Wide = false>
bool nvfp4_pretile() {
    namespace pretile = strix::core::microscaled_pretile;
    using Operand = pretile::Nvfp4;
    constexpr unsigned outputs = Wide ? 256U : 96U;
    constexpr unsigned inputs = 192U;
    constexpr unsigned columns = Wide ? pretile::kWideColumns : pretile::kColumns;
    constexpr std::size_t bytes = pretile::matrix_bytes(inputs, outputs, columns);
    static_assert(bytes == inputs * outputs * 9U / 16U);
    static_assert(pretile::matrix_bytes(65U, outputs) == 0U && pretile::matrix_bytes(inputs, 33U) == 0U);
    alignas(16) std::array<std::uint8_t, bytes> image{};
    std::array<std::uint8_t, inputs * outputs / 2U> codes{};
    std::array<std::uint8_t, inputs * outputs / 16U> scales{};
    std::mt19937 rng(481U);
    for (auto& code : codes) code = static_cast<std::uint8_t>(rng());
    for (auto& scale : scales) scale = static_cast<std::uint8_t>(rng());
    for (const auto order : {packed::RowOrder::contiguous, packed::RowOrder::interleaved_halves}) {
        const Operand original{{codes.data(), scales.data(), outputs, inputs, 0.125F, order}};
        using Image = std::conditional_t<Wide, pretile::WideOperand, pretile::Operand<Paired>>;
        const Image candidate{original, image.data()};
        for (unsigned column = 0U; column < outputs; ++column)
            for (unsigned k = 0U; k < inputs; k += pretile::kInputs) {
                if constexpr (Wide) pretile::repack_wide_lane<Paired>(original.matrix, image.data(), column, k);
                else pretile::repack_lane<Paired>(original.matrix, image.data(), column, k);
            }
        for (unsigned column = 0U; column < outputs; ++column) {
            for (unsigned k = 0U; k < inputs; k += pretile::kInputs) {
                auto stage = candidate.load_tile64(column, k);
                if constexpr (Wide) {
                    const unsigned logical = Paired ? column / 2U + column % 2U * (outputs / 2U) : column;
                    const auto src = original.tile16_address(logical, k);
                    const auto row = (column / 128U * (inputs / 64U) + k / 64U) * 128U + column % 128U;
                    for (unsigned j = 0U; j < 32U; ++j)
                        if (image[row * 32U + j] != src.codes[j]) return false;
                    for (unsigned j = 0U; j < 4U; ++j)
                        if (image[inputs * outputs / 2U + row * 4U + j] != src.scale_code[j]) return false;
                }
                for (unsigned j = 0U; j < 4U; ++j) {
                    const unsigned logical = Wide ? pretile::wide_logical_column(column, outputs, Paired) : column;
                    const auto a = original.load_tile16(logical, k + j * 16U);
                    const auto b = stage.take_fragment(j);
                    if (a.scale_code != b.scale_code || !std::ranges::equal(a.codes, b.codes)) return false;
                }
                // pretile_m128 loads one K16 tile per thread: the same codes and scale as load_tile64's fragment j.
                if constexpr (Wide) {
                    for (unsigned j = 0U; j < 4U; ++j) {
                        const auto a = original.load_tile16(pretile::wide_logical_column(column, outputs, Paired),
                                                            k + j * 16U);
                        const auto b = candidate.load_tile16(column, k + j * 16U);
                        if (a.scale_code != b.scale_code || !std::ranges::equal(a.codes, b.codes)) return false;
                    }
                }
            }
        }
    }
    return true;
}

// SP3 format trait of the N128 image: every K64 run of the SP3 wide image yields exactly the K16 tiles and BF16 operand
// words of the contiguous SP3 rows the packed SP3 kernels read (PackedOperand<sp3>::load_tile16 / decode_bf16), for
// plain and gate/up-interleaved columns and both row orders. A one-byte corruption of the image must be caught.
template<bool Paired>
bool sp3_pretile() {
    namespace pretile = strix::core::microscaled_pretile;
    using Sp3 = pretile::Sp3;
    using Storage = strix::weight::sp::SP3Storage;
    constexpr unsigned outputs = 256U, inputs = 384U;
    constexpr std::size_t bytes = pretile::sp3_wide_matrix_bytes(inputs, outputs);
    static_assert(bytes == inputs * outputs * 13U / 32U && bytes == outputs * Storage::row_bytes(inputs));
    static_assert(pretile::sp3_wide_matrix_bytes(inputs, 96U) == 0U && pretile::sp3_wide_matrix_bytes(65U, outputs) == 0U);
    static_assert(pretile::wide_matrix_bytes<packed::MatrixFormat::sp3>(inputs, outputs) == bytes);
    static_assert(pretile::wide_matrix_bytes<packed::MatrixFormat::nvfp4>(inputs, outputs) ==
                  pretile::matrix_bytes(inputs, outputs, pretile::kWideColumns));
    std::vector<std::uint8_t> rows(outputs * Storage::row_bytes(inputs));
    const std::array<std::uint8_t, 4> table{3, 10, 18, 30};
    std::mt19937 rng(Paired ? 977U : 653U);
    for (auto& byte : rows) byte = static_cast<std::uint8_t>(rng());
    for (const auto order : {packed::RowOrder::contiguous, packed::RowOrder::interleaved_halves}) {
        const Sp3 original{{rows.data(), table.data(), outputs, inputs, -9.0F, order}};
        std::vector<std::uint8_t> image(bytes + 16U, 0xA5U);
        const auto check = [&](bool expect_equal) {
            const pretile::Sp3WideOperand candidate{original, image.data()};
            bool equal = true;
            for (unsigned column = 0U; column < outputs; ++column) {
                const unsigned logical = pretile::wide_logical_column(column, outputs, Paired);
                for (unsigned k = 0U; k < inputs; k += pretile::kInputs) {
                    auto stage = candidate.load_tile64(column, k);
                    auto rows64 = original.load_tile64(logical, k);
                    for (unsigned j = 0U; j < 4U; ++j) {
                        const auto a = original.load_tile16(logical, k + j * 16U);
                        const auto b = stage.take_fragment(j);
                        const auto c = rows64.take_fragment(j);
                        std::uint32_t wa[8], wb[8];
                        original.decode_bf16(a, wa);
                        candidate.decode_bf16(b, wb);
                        equal = equal && a.magnitudes == b.magnitudes && a.signs == b.signs &&
                                a.scale_code == b.scale_code && a.magnitudes == c.magnitudes && a.signs == c.signs &&
                                a.scale_code == c.scale_code && std::ranges::equal(wa, wb);
                    }
                }
            }
            return equal == expect_equal;
        };
        for (unsigned column = 0U; column < outputs; ++column)
            for (unsigned k = 0U; k < inputs; k += pretile::kInputs)
                pretile::repack_sp3_wide_lane<Paired>(original.matrix, image.data(), column, k);
        // The image covers exactly its planes: the guard bytes past it are untouched.
        if (!std::all_of(image.begin() + static_cast<std::ptrdiff_t>(bytes), image.end(),
                         [](std::uint8_t b) { return b == 0xA5U; }))
            return false;
        if (!check(true)) return false;
        // Negative control: one corrupted byte in each plane (magnitudes, signs, scales) must be seen.
        for (const std::size_t at : {std::size_t{77}, bytes * 16U / 26U + 5U, bytes - 3U}) {
            image[at] ^= 0x10U;
            if (!check(false)) return false;
            image[at] ^= 0x10U;
        }
    }
    return true;
}

bool cached_nvfp4_tables() {
    using Cache = strix::core::Nvfp4Bf16ScaleCache;
    using Operand = strix::core::Nvfp4Bf16Table::Operand;
    for (float outer : {0.0F, -0.0F, 0.123F, -0.123F, std::numeric_limits<float>::denorm_min(),
                        std::numeric_limits<float>::max(), std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN()}) {
        const Operand operand{{nullptr, nullptr, 0U, 0U, outer}};
        const auto cache = Cache::build(operand.matrix);
        for (unsigned scale = 0U; scale < 256U; ++scale) {
            Operand::Tile16 tile{};
            tile.scale_code = static_cast<std::uint8_t>(scale);
            for (unsigned first = 0U; first < 256U; first += 8U) {
                for (unsigned i = 0; i < 8U; ++i) tile.codes[i] = static_cast<std::uint8_t>(first + i);
                std::uint32_t reference[8], actual[8];
                operand.decode_bf16(tile, reference);
                strix::core::decode_tile_bf16(operand, tile, actual, &cache);
                if (!std::ranges::equal(reference, actual)) return false;
            }
        }
    }
    return true;
}

bool small_mxfp8_weight_codes() {
    using strix::core::microscaled_f16::e4m3_f16_pair;
    namespace sf = strix::weight::scalar_float;
    const auto matches = [](std::uint32_t code, std::uint16_t bits) {
        const float expected = sf::e4m3(static_cast<std::uint8_t>(code)) / 256.0F;
        const float actual = strix::weight::lowbit::f16_bits_to_f32(bits);
        return std::isnan(expected) ? std::isnan(actual) && std::signbit(actual) == std::signbit(expected)
                                    : sf::f2u(actual) == sf::f2u(expected);
    };
    for (std::uint32_t lo = 0; lo <= 255U; ++lo) {
        for (std::uint32_t hi = 0; hi <= 255U; ++hi) {
            const auto pair = e4m3_f16_pair((lo << 8U) | (hi << 24U));
            if (!matches(lo, static_cast<std::uint16_t>(pair)) ||
                !matches(hi, static_cast<std::uint16_t>(pair >> 16U))) {
                std::cerr << "MXFP8 weight codes " << lo << ", " << hi << ": wrong FP16 operands\n";
                return false;
            }
        }
    }
    return true;
}

bool small_scale_range() {
    using strix::core::microscaled_f16::mxfp8_group_scale;
    using Operand = packed::PackedOperand<packed::MatrixFormat::mxfp8>;
    for (unsigned byte = 0; byte <= 255U; ++byte) {
        const auto code = static_cast<std::uint8_t>(byte);
        const auto scale = mxfp8_group_scale(code);
        for (float dot : {0.0F, 1.0F, -1.0F}) {
            const float actual = std::fma((dot / 256.0F) * scale.partial_multiplier, scale.multiplier, 0.0F);
            const float expected = dot * Operand::decode_scale(code);
            if (byte == 255U ? !std::isnan(actual) : !std::isfinite(actual) || actual != expected) {
                std::cerr << "MXFP8 scale byte " << byte << ", dot " << dot << ": " << actual << " vs " << expected << '\n';
                return false;
            }
        }
    }
    return true;
}

bool expert_activation_epilogues() {
    namespace act = moe::expert_activation;
    namespace sf = strix::weight::scalar_float;
    struct Math {
        static float exp(float x) { return std::exp(x); }
        static float tanh(float x) { return std::tanh(x); }
    };
    const float gate_up[2] = {0.0F, 0.0F};
    std::uint16_t output{};
    act::Args args{gate_up, &output, 1, 1, 2, 1, nullptr};
    if (args.form != act::Form::softcapped_swiglu || !act::fits(args, 1.0F, 2.0F) ||
        act::fits(args, 0.0F, 0.0F)) return false;
    args.form = act::Form::gelu_tanh;
    if (!act::fits(args, 0.0F, 0.0F)) return false;
    args.form = static_cast<act::Form>(255);
    if (act::fits(args, 1.0F, 2.0F)) return false;

    bool differs_from_prerounded = false, differs_from_late_gamma = false;
    constexpr float gamma = 0.173F;
    for (int i = -512; i <= 512; ++i) {
        const float gate = static_cast<float>(i) / 131.0F;
        const float up = -1.56789F;
        const double g = gate;
        const float ref = static_cast<float>(0.5 * g * (1.0 + std::tanh(0.7978845608028654 *
                           (g + 0.044715 * g * g * g))) * up);
        const auto gelu = act::encode<act::Form::gelu_tanh, Math>(gate, up, 0.0F, 0.0F);
        const auto rounded = act::encode<act::Form::gelu_tanh, Math>(sf::bf16_round(gate), sf::bf16_round(up), 0.0F, 0.0F);
        const float actual = sf::u2f(std::uint32_t{gelu} << 16U);
        differs_from_prerounded |= gelu != rounded;
        if (std::fabs(actual - ref) > 0.004F * std::fabs(ref) + 1e-7F) return false;

        const float gb = sf::bf16_round(gate), ub = sf::bf16_round(up);
        const float sigmoid = 1.0F / (1.0F + std::exp(-gb));
        const auto swiglu = act::encode<act::Form::softcapped_swiglu, Math>(gate, up, 1.0F, 2.0F);
        const float mid = (std::tanh(gb) * sigmoid) * (2.0F * std::tanh(ub / 2.0F));
        if (swiglu != sf::bf16_encode(mid)) return false;
        const auto weighted = act::encode<act::Form::softcapped_swiglu, Math, true>(gate, up, 1.0F, 2.0F, gamma);
        if (weighted != sf::bf16_encode(mid * gamma)) return false;
        differs_from_late_gamma |= weighted != sf::bf16_encode(sf::bf16_round(mid) * gamma);
    }
    return differs_from_prerounded && differs_from_late_gamma;
}

bool fp16_router_weight_reference() {
    namespace act = moe::expert_activation;
    namespace gm = moe::grouped_microscaled;
    namespace sf = strix::weight::scalar_float;
    using namespace strix::numeric::f16_bits;
    using enum gm::Arithmetic;
    constexpr auto broken_bits = [](unsigned byte) { return static_cast<std::uint16_t>((byte << 7U) + 0x1C00U); };

    // Check the production rebias against the independent scalar decoder.
    for (unsigned byte = 8U; byte < 127U; ++byte) {
        const auto scale = sf::e4m3(static_cast<std::uint8_t>(byte));
        if (f16_bits_to_f32(gm::fp16_bits_of_normal_e4m3(byte)) != scale ||
            f16_bits_to_f32(broken_bits(byte)) != scale * 0.5F) {
            std::cerr << "FP16 pretile scale mismatch for E4M3 byte " << byte << '\n';
            return false;
        }
    }

    constexpr unsigned rows = 48U, experts = 7U, top_k = 3U, k = 64U, width = 32U;
    struct Math {
        static float tanh(float x) { return std::tanh(x); }
        static float exp(float x) { return std::exp(x); }
    };

    std::mt19937 rng(0x463136U);
    std::uniform_real_distribution<float> input(-0.75F, 0.75F), weight(0.1F, 1.0F);
    std::uniform_int_distribution<unsigned> scale_code(0x28U, 0x3fU), nibble(0U, 15U);
    const auto decode = [](float x) { return f16_bits_to_f32(f32_to_f16_bits(x)); };
    // HIP converts BF16 activations to FP16 toward zero. The normal values
    // are exact, while subnormals can need a one-step correction after RNE.
    const auto activation_operand = [](std::uint16_t bits) {
        const float x = sf::u2f(std::uint32_t{bits} << 16U);
        auto h = f32_to_f16_bits(x);
        if (std::fabs(f16_bits_to_f32(h)) > std::fabs(x)) --h;
        return f16_bits_to_f32(h);
    };

    using Vector = std::array<float, k>;
    struct Matrix {
        std::vector<float> correct, halved;
    };
    const auto random_matrix = [&](unsigned outputs) {
        Matrix m{std::vector<float>(outputs * k), std::vector<float>(outputs * k)};
        for (unsigned start = 0U; start < outputs * k; start += 16U) {
            const unsigned byte = scale_code(rng);
            const float correct = f16_bits_to_f32(gm::fp16_bits_of_normal_e4m3(byte));
            const float halved = f16_bits_to_f32(broken_bits(byte));
            for (unsigned i = start; i < start + 16U; ++i) {
                const float code = sf::e2m1(static_cast<std::uint8_t>(nibble(rng)));
                m.correct[i] = decode(code * correct);
                m.halved[i] = decode(code * halved);
            }
        }
        return m;
    };
    struct Expert {
        Matrix gate, up, down;
        float gate_scale, down_scale;
    };
    std::vector<Expert> bank;
    for (unsigned i = 0U; i < experts; ++i)
        bank.push_back({random_matrix(k), random_matrix(k), random_matrix(width), weight(rng), weight(rng)});

    std::array<Vector, rows> input_rows{};
    std::array<unsigned, rows * top_k> ids{};
    std::array<float, rows * top_k> router{};
    for (unsigned row = 0U; row < rows; ++row) {
        for (auto& x : input_rows[row]) x = decode(input(rng));
        std::array<unsigned, experts> order{};
        std::iota(order.begin(), order.end(), 0U);
        std::shuffle(order.begin(), order.end(), rng);
        const auto first = row * top_k;
        float sum = 0.0F;
        for (unsigned slot = 0U; slot < top_k; ++slot) {
            ids[first + slot] = order[slot];
            router[first + slot] = weight(rng);
            sum += router[first + slot];
        }
        for (unsigned slot = 0U; slot < top_k; ++slot) router[first + slot] /= sum;
    }

    const auto plan = moe::build_expert_major_plan({rows, top_k, experts, 0U, ids}, router, 5U);
    const auto projection = [](const Vector& x, const std::vector<float>& w, unsigned col) {
        return std::inner_product(x.begin(), x.end(), w.begin() + col * k, 0.0F);
    };
    constexpr float gate_cap = 1.7F, up_cap = 2.1F;
    std::array<std::array<float, width>, rows> reference{};
    for (unsigned row = 0U; row < rows; ++row) {
        for (unsigned slot = 0U; slot < top_k; ++slot) {
            const unsigned route = row * top_k + slot;
            const auto& e = bank[ids[route]];
            Vector mid{};
            for (unsigned j = 0U; j < k; ++j) {
                const float g = projection(input_rows[row], e.gate.correct, j) * e.gate_scale;
                const float u = projection(input_rows[row], e.up.correct, j) * e.gate_scale;
                mid[j] = gate_cap * std::tanh(g / gate_cap) / (1.0F + std::exp(-g)) * up_cap * std::tanh(u / up_cap);
            }
            for (unsigned col = 0U; col < width; ++col)
                reference[row][col] += router[route] * projection(mid, e.down.correct, col) * e.down_scale;
        }
    }

    const auto simulate = [&]<bool Preweighted>(bool bad_scale) {
        const auto weights = [bad_scale](const Matrix& m) -> const std::vector<float>& {
            return bad_scale ? m.halved : m.correct;
        };
        std::array<std::array<float, width>, rows * top_k> down{};
        for (const auto& tile : plan.tiles) {
            const auto& e = bank[tile.expert];
            for (unsigned local = 0U; local < tile.rows; ++local) {
                const unsigned assignment = tile.first_assignment + local;
                const auto& x = input_rows[plan.grouping.assignment_rows[assignment]];
                const float gamma = plan.assignment_weights[assignment];
                Vector mid{};
                for (unsigned j = 0U; j < k; ++j) {
                    const float g = projection(x, weights(e.gate), j) * e.gate_scale;
                    const float u = projection(x, weights(e.up), j) * e.gate_scale;
                    const auto bits = act::encode<act::Form::softcapped_swiglu, Math, Preweighted>(
                        g, u, gate_cap, up_cap, gamma);
                    mid[j] = activation_operand(bits);
                }
                for (unsigned col = 0U; col < width; ++col)
                    down[assignment][col] = sf::bf16_round(projection(mid, weights(e.down), col) * e.down_scale);
            }
        }
        std::array<std::array<float, width>, rows> output{};
        for (unsigned row = 0U; row < rows; ++row) {
            for (unsigned rank = 0U; rank < top_k; ++rank) {
                const unsigned a = plan.combine_rows[row * top_k + rank];
                const float gamma = Preweighted ? 1.0F : plan.assignment_weights[a];
                for (unsigned col = 0U; col < width; ++col) output[row][col] += gamma * down[a][col];
            }
            for (auto& value : output[row]) value = sf::bf16_round(value);
        }
        return output;
    };
    const auto relative_l2 = [](const auto& expected, const auto& actual) {
        double squared_error = 0.0, squared_reference = 0.0;
        for (unsigned row = 0U; row < rows; ++row) {
            for (unsigned col = 0U; col < width; ++col) {
                const double r = expected[row][col], error = actual[row][col] - r;
                squared_error += error * error;
                squared_reference += r * r;
            }
        }
        return std::sqrt(squared_error / squared_reference);
    };
    const auto pre = simulate.operator()<gm::folds_router_weight(pretile_fp16)>(false);
    const auto post = simulate.operator()<gm::folds_router_weight(pretile_fp16_post_down)>(false);
    const double pre_error = relative_l2(reference, pre);
    const double post_error = relative_l2(reference, post);
    const double broken_pre = relative_l2(reference, simulate.operator()<gm::folds_router_weight(pretile_fp16)>(true));
    const double broken_post = relative_l2(reference, simulate.operator()<gm::folds_router_weight(pretile_fp16_post_down)>(true));
    const double placement = relative_l2(post, pre);
    std::cout << "FP16 routed MoE relative L2 against FP32 combine: correct scale pre=" << pre_error
              << " post=" << post_error << ", halved scale pre=" << broken_pre << " post=" << broken_post
              << ", placement only=" << placement << '\n';
    return pre_error < 0.02 && post_error < 0.02 && placement > 0.0 && placement < 0.02 && broken_pre > 0.4 && broken_post > 0.4;
}

bool small_activation_range() {
    namespace gm = moe::grouped_microscaled;
    for (unsigned i = 0; i <= 0xFFFFU; ++i) {
        const float value = strix::weight::scalar_float::u2f(i << 16U);
        const bool fits_fp16 = std::fabs(value) <= 65504.0F;
        if (gm::small_f16_needs_bf16(static_cast<std::uint16_t>(i)) == fits_fp16) {
            std::cerr << "Wrong FP16 admission for BF16 bits " << i << '\n';
            return false;
        }
    }
    return true;
}

// Model a shared K16 stage and the routing of each ldmatrix register using the
// non-transposed m8n8 map: address lane = 8 * matrix + row, word = lane % 4.
template<class Shape, unsigned OutputTile>
bool operands(unsigned rows, unsigned inputs) {
    constexpr unsigned padding = ~0U;
    for (unsigned slice = 0; slice < tile::row_slices(rows, Shape::kRows); ++slice) {
        const unsigned base = Shape::first_row(slice);
        const unsigned first_output = Shape::first_output(1U);
        unsigned next_k = 0U;
        for (unsigned step = 0; step < inputs / tile::kKStep; ++step) {
            const unsigned k = Shape::k_start(step);
            if (k != next_k) return false;
            next_k += 16U;
            std::array<std::array<unsigned, tile::kKStep>, Shape::kRows> a{};
            std::array<std::array<unsigned, tile::kKStep>, OutputTile> b{};
            for (auto& staged_row : a) staged_row.fill(padding);
            for (auto& staged_row : b) staged_row.fill(padding);
            for (unsigned thread = 0; thread < Shape::kThreads; ++thread) {
                for (unsigned load = 0; load < Shape::kActivationLoads; ++load) {
                    const unsigned row = Shape::activation_row(thread, load);
                    const unsigned slot = 2U * Shape::activation_pair(thread);
                    if (row >= a.size() || slot + 1U >= a[row].size()) return false;
                    for (unsigned half = 0; half < 2U; ++half) {
                        if (base + row < rows) a[row][slot + half] = (base + row) * inputs + k + slot + half;
                    }
                }
                const unsigned column = Shape::weight_row(thread);
                if (column >= OutputTile) continue;
                const unsigned first_slot = 2U * Shape::weight_first_pair(thread);
                for (unsigned slot = first_slot; slot < first_slot + 2U * Shape::kWeightPairs; ++slot) {
                    if (slot >= b[column].size()) return false;
                    b[column][slot] = (first_output + column) * inputs + k + slot;
                }
            }
            for (unsigned warp = 0; warp < Shape::kThreads / 32U; ++warp) {
                for (unsigned lane = 0; lane < 32U; ++lane) {
                    for (unsigned m = 0; m < Shape::kWarpMBlocks; ++m) {
                        for (unsigned reg = 0; reg < 4U; ++reg) {
                            const auto addr = mma::detail::ldsm_a_address(8U * reg + lane / 4U);
                            const unsigned staged_row = Shape::fragment_row(warp, m) + addr.row;
                            const unsigned out_row = Shape::output_row(warp, m, lane, 2U * (reg & 1U));
                            if (staged_row >= a.size()) return false;
                            for (unsigned half = 0; half < 2U; ++half) {
                                const unsigned slot = addr.segment * 8U + 2U * (lane % 4U) + half;
                                const unsigned expected = base + out_row < rows
                                    ? (base + out_row) * inputs + k + native::a_slot(lane, reg, half) : padding;
                                if (slot >= a[staged_row].size() || a[staged_row][slot] != expected) return false;
                            }
                        }
                    }
                    for (unsigned n = 0; n < Shape::kWarpNBlocks; ++n) {
                        constexpr unsigned per_load = Shape::kNBlocksPerLoad;
                        const unsigned first_n = n - n % per_load;
                        for (unsigned reg = 0; reg < 2U; ++reg) {
                            const auto addr = mma::detail::ldsm_b_address<2U * per_load>(
                                16U * (n % per_load) + 8U * reg + lane / 4U);
                            const unsigned staged_col = Shape::fragment_column(warp, first_n) + addr.row;
                            // B uses the lane group as the n8 column, independently of C's lane layout.
                            const unsigned n8_col = native::b_col(lane);
                            const unsigned column = Shape::output_column(warp, n, n8_col / 2U, n8_col % 2U);
                            if (staged_col >= b.size()) return false;
                            for (unsigned half = 0; half < 2U; ++half) {
                                const unsigned slot = addr.segment * 8U + 2U * (lane % 4U) + half;
                                const unsigned expected = (first_output + column) * inputs + k +
                                                          native::b_slot(lane, reg, half);
                                if (slot >= b[staged_col].size() || b[staged_col][slot] != expected) return false;
                            }
                        }
                    }
                }
            }
        }
        if (next_k != inputs) return false;
    }
    return true;
}

template<class Shape, unsigned OutputTile>
bool stores(unsigned rows, unsigned outputs) {
    std::vector<unsigned> writes(std::size_t{rows} * outputs);
    for (unsigned slice = 0; slice < tile::row_slices(rows, Shape::kRows); ++slice) {
        for (unsigned block = 0; block < outputs / OutputTile; ++block) {
            for (unsigned warp = 0; warp < Shape::kThreads / 32U; ++warp) {
                for (unsigned m = 0; m < Shape::kWarpMBlocks; ++m) {
                    for (unsigned n = 0; n < Shape::kWarpNBlocks; ++n) {
                        for (unsigned lane = 0; lane < 32U; ++lane) {
                            for (unsigned i = 0; i < 4U; ++i) {
                                const unsigned row = Shape::first_row(slice) + Shape::output_row(warp, m, lane, i);
                                const unsigned col = Shape::first_output(block) + Shape::output_column(warp, n, lane, i);
                                if (col >= outputs) return false;
                                if (row < rows && ++writes[std::size_t{row} * outputs + col] != 1U) return false;
                            }
                        }
                    }
                }
            }
        }
    }
    return std::ranges::all_of(writes, [](unsigned count) { return count == 1U; });
}

bool planner(unsigned rows, bool concentrated, std::mt19937& random) {
    constexpr unsigned k = model::kExpertsPerToken;
    constexpr unsigned experts = model::kExperts;
    constexpr unsigned capacity = moe::grouped_dispatch::CudaBackend::rows_per_tile;
    std::vector<std::uint32_t> ids(std::size_t{rows} * k);
    const std::vector<float> weights(ids.size(), 1.0F / k);
    std::array<std::uint32_t, experts> pool{};
    std::iota(pool.begin(), pool.end(), 0U);
    for (unsigned row = 0; row < rows; ++row) {
        if (!concentrated) std::shuffle(pool.begin(), pool.end(), random);
        std::copy_n(pool.data(), k, ids.data() + std::size_t{row} * k);
    }
    const auto plan = moe::build_expert_major_plan({rows, k, experts, 0, ids}, weights, capacity);
    const unsigned bound = moe::device_grouped::tile_bound(rows, k, experts, capacity);
    unsigned covered = 0U;
    for (const auto& descriptor : plan.tiles) {
        if (descriptor.first_assignment != covered || descriptor.rows == 0U ||
            descriptor.rows > std::min(rows, capacity)) return false;
        covered += descriptor.rows;
    }
    return capacity == 128U && covered == ids.size() && plan.tiles.size() <= bound &&
           (!concentrated || rows < capacity ||
            std::ranges::any_of(plan.tiles, [](const auto& descriptor) { return descriptor.rows == capacity; }));
}

bool admission() {
    constexpr unsigned inputs = 32U;
    constexpr unsigned outputs = 160U;
    alignas(16) std::uint8_t codes[outputs * inputs / 2U]{}, scales[outputs * inputs / 16U]{};
    alignas(16) std::uint16_t input[64U * inputs]{};
    float output[64U * outputs]{};
    moe::grouped_microscaled::TileRows descriptor{{codes, scales, outputs, inputs}, input, output, inputs, outputs, 64U};
    moe::grouped_microscaled::Args args{&descriptor, 1U, inputs, outputs, nullptr, nullptr, 64U};
    if (!tile::fits(args) || !tile::fits_tile<packed::MatrixFormat::nvfp4>(descriptor, inputs, outputs) ||
        tile::fits_tile<packed::MatrixFormat::nvfp4>(descriptor, inputs, outputs + 1U)) return false;
    ++args.outputs;
    if (tile::fits(args)) return false;

    args.inputs = moe::grouped_microscaled::gemm::kBK;
    args.outputs = moe::grouped_microscaled::gemm::kBN;
    const bool hip_fits = moe::grouped_dispatch::HipBackend::fits(args);
    args.max_tile_rows = 0U;
    return hip_fits && moe::grouped_dispatch::HipBackend::fits(args);
}

// A whole grouped visit (grouped_dispatch::enqueue) on a recording backend: every submission counts, the gather
// writes the workspace, and the projection refuses what the HIP launcher refuses (fits, and fits_small for the small
// form). Hidden 256 / intermediate 64: gate-up (K 256, N 128) fits the small form, down (K 64, N 256) does not.
int visit_submissions = 0;

template<unsigned Hidden, unsigned Intermediate>
struct VisitConfig {
    enum class Projection { gate_up, down };
    static constexpr unsigned hidden = Hidden, intermediate = Intermediate, experts = 4U, top_k = 2U, layers = 1U,
                              max_rows = 4U;
    static constexpr packed::MatrixFormat format(unsigned) { return packed::MatrixFormat::nvfp4; }
    static constexpr packed::RowOrder row_order(Projection) { return packed::RowOrder::contiguous; }
    struct Activation {
        static constexpr float gate_cap = 4.0F, up_cap = 25.0F;
        static int launch(const moe::expert_activation::Args&, int) { return ++visit_submissions, 0; }
    };
    struct Combine {
        static int launch(const moe::grouped_rows::CombineArgs&, int) { return ++visit_submissions, 0; }
    };
};

struct VisitBackend {
    using Status = int;
    using Stream = int;
    static constexpr Status success = 0, invalid_value = 1;
    static constexpr unsigned rows_per_tile = moe::grouped_microscaled::kRowsPerTile;
    static constexpr auto fits = moe::grouped_microscaled::fits;
    static constexpr bool small_form = true;
    static Status gather(const moe::grouped_rows::GatherArgs& args, Stream) {
        args.grouped[0] = 0U;
        return ++visit_submissions, success;
    }
    template<packed::MatrixFormat Format>
    static Status launch_projection(const moe::grouped_microscaled::Args& args, Stream) {
        if (!moe::grouped_microscaled::fits(args) ||
            (args.form == moe::grouped_microscaled::Form::small_f16 && !moe::grouped_microscaled::fits_small(args)))
            return invalid_value;
        return ++visit_submissions, success;
    }
};

template<class Config>
bool visit(moe::grouped_microscaled::Form form, int expect_status, int expect_submissions) {
    namespace dispatch = moe::grouped_dispatch;
    constexpr unsigned rows = 1U, assignments = rows * Config::top_k;
    const auto need = dispatch::workspace_requirement<Config>(rows);
    std::vector<std::uint16_t> bf16(need.bf16, std::uint16_t{0x1234U});
    std::vector<float> fp32(need.fp32, 3.0F), input(Config::hidden, 1.0F), output(Config::hidden, 5.0F);
    const std::array<std::uint32_t, assignments> assignment_rows{0U, 0U}, combine_rows{0U, 1U};
    const std::array<float, assignments> weights{0.5F, 0.5F};
    const std::array<moe::grouped_microscaled::TileRows, 2> gate_up{}, down{};
    unsigned failure = 0U;
    dispatch::DevicePlan plan{0U, rows, assignment_rows, combine_rows, weights, gate_up, down, nullptr, &failure};
    plan.form = form;
    visit_submissions = 0;
    const int status = dispatch::enqueue<Config, VisitBackend>(plan, input, output, {bf16, fp32}, 0);
    const bool untouched = std::ranges::all_of(bf16, [](std::uint16_t x) { return x == 0x1234U; }) &&
                           std::ranges::all_of(fp32, [](float x) { return x == 3.0F; }) &&
                           std::ranges::all_of(output, [](float x) { return x == 5.0F; });
    if (status != expect_status || visit_submissions != expect_submissions ||
        (expect_submissions == 0 && !untouched)) {
        std::cout << "visit hidden " << Config::hidden << " intermediate " << Config::intermediate << " form "
                  << static_cast<unsigned>(form) << ": status " << status << " submissions " << visit_submissions
                  << " untouched " << untouched << "\n";
        return false;
    }
    return true;
}

bool whole_visit_admission() {
    using Fits = VisitConfig<256U, 128U>;
    using DownTooNarrow = VisitConfig<256U, 64U>;
    using Form = moe::grouped_microscaled::Form;
    // Both legs fit: gather, gate-up, activation, down, combine. Down refused by the small form: nothing submitted,
    // workspace and output untouched (before: gather, gate-up and the activation were queued, then down returned
    // invalid_value). The BF16 tile takes both legs of that shape.
    return visit<Fits>(Form::small_f16, 0, 5) && visit<DownTooNarrow>(Form::small_f16, 1, 0) &&
           visit<DownTooNarrow>(Form::bf16_tile, 0, 5);
}

bool small_panel_admission() {
    namespace gm = moe::grouped_microscaled;
    using dispatch = moe::grouped_dispatch::HipBackend;
    const gm::TileRows tile_rows{};
    const std::uint32_t map = 0U;
    alignas(16) const std::array<std::uint16_t, 128> input{};
    gm::Args args{&tile_rows, 1U, 128U, 64U, nullptr, nullptr, 1U};
    args.form = gm::Form::small_f16;
    const bool direct = dispatch::fits(args);
    const bool indirect = gm::fits_indirect({args, &map, input.data()});
    const bool bad_indirect = gm::fits_indirect({args, nullptr, input.data()}) ||
                              gm::fits_indirect({args, &map, input.data() + 1});
    args.form = gm::Form::bf16_tile;
    const bool incumbent = dispatch::fits(args) || gm::fits_indirect({args, &map, input.data()});
    if (!direct || !indirect || bad_indirect || incumbent) {
        std::cerr << "K=128 N=64 admission: direct " << direct << ", indirect " << indirect
                  << ", invalid gather " << bad_indirect << ", BF16 " << incumbent << '\n';
        return false;
    }
    return true;
}

struct ResidentVisitBackend : VisitBackend {
    template<unsigned Experts, unsigned TopK>
    struct Planner {
        static constexpr std::size_t scratch_bytes(unsigned) { return sizeof(unsigned); }
    };
    template<unsigned Experts, unsigned TopK>
    static Status materialize(const moe::device_grouped::Args& args, std::span<unsigned>, Stream) {
        args.csr.offsets[0] = 0U;
        return ++visit_submissions, success;
    }
    static constexpr auto token_rows = gather;
    template<packed::MatrixFormat Format>
    static Status launch_indirect(const moe::grouped_microscaled::IndirectArgs& args, Stream stream) {
        if (!moe::grouped_microscaled::fits_indirect(args)) return invalid_value;
        return launch_projection<Format>(args, stream);
    }
};

struct ResidentVisitConfig : VisitConfig<128U, 128U> {
    static constexpr unsigned experts = 32U, max_rows = 33U;
};

bool resident_visit_admission() {
    namespace dispatch = moe::grouped_dispatch;
    namespace gm = moe::grouped_microscaled;
    using Config = ResidentVisitConfig;
    using Act = moe::grouped_w4a4::Activations;
    constexpr unsigned rows = 33U, assignments = rows * Config::top_k, max_tiles = gm::kMaxTiles;
    constexpr unsigned sentinel = 12345U;
    alignas(16) const std::array<std::uint8_t, 16> plane{};
    const packed::PackedMatrix gate_up{plane.data(), plane.data(), 2U * Config::intermediate, Config::hidden};
    const packed::PackedMatrix down{plane.data(), plane.data(), Config::hidden, Config::intermediate};
    std::array<dispatch::ExpertWeights, Config::experts> matrices;
    matrices.fill({gate_up, down});
    const auto need = dispatch::workspace_requirement<Config>(rows);
    alignas(16) std::array<std::uint16_t, assignments * Config::hidden + 1U> bf16{};
    std::vector<float> fp32(need.fp32), input(rows * Config::hidden), output(input.size());
    std::array<float, Config::experts> bias{};
    std::array<float, rows * Config::experts> logits{};
    std::array<float, assignments> weights{}, assignment_weights{};
    std::array<unsigned, assignments> ids{}, combine{}, order{}, slots{};
    std::array<unsigned, rows> status{};
    std::array<unsigned, 1> scratch{};
    std::array<unsigned, Config::experts + 1U> offsets{};
    std::array<unsigned, Config::experts> touched{};
    std::vector<unsigned> experts(max_tiles), begins(max_tiles + 1U);
    std::vector<gm::TileRows> gate_tiles(max_tiles), down_tiles(max_tiles);
    unsigned tile_count = 0U, failure = 0U;
    const moe::device_grouped::CsrTables csr{offsets.data(), touched.data(), experts.data(), begins.data(),
                                            order.data(), slots.data()};
    const dispatch::RouteBuffers route{ids, status, scratch, weights};
    const auto select = [](auto, auto, dispatch::RouteBuffers r, unsigned, int) {
        r.ids[0] = 0U;
        return ++visit_submissions, ResidentVisitBackend::success;
    };
    const auto run = [&](const char* name, gm::Form form, unsigned capacity, Act activations, unsigned misalign,
                         int expected_submissions) {
        ids[0] = offsets[0] = sentinel;
        bf16.fill(0x1234U);
        visit_submissions = 0;
        const moe::device_grouped::Output plan_out{assignment_weights.data(), combine.data(), gate_tiles.data(),
                                                   down_tiles.data(), &tile_count, &failure, capacity};
        const dispatch::Workspace workspace{{bf16.data() + misalign, need.bf16}, fp32};
        moe::device_grouped::Args args{};
        if (!dispatch::prepare_resident<Config, ResidentVisitBackend>(0U, rows, route, matrices, csr, plan_out,
                                                                       workspace, args)) {
            std::cerr << "resident fixture does not pass planner admission: " << name << '\n';
            return false;
        }
        const auto result = dispatch::enqueue_resident<Config, ResidentVisitBackend>(
            0U, rows, input, logits, bias, output, route, matrices, csr, plan_out, workspace, 0,
            dispatch::LogitExtent::exact, select, gm::Decode::reference, activations, gm::Schedule::automatic, {}, form,
            false, nullptr, false, matrices);
        const bool untouched = ids[0] == sentinel && offsets[0] == sentinel && workspace.bf16[0] == 0x1234U;
        const int expected = expected_submissions == 0 ? ResidentVisitBackend::invalid_value : ResidentVisitBackend::success;
        if (result != expected || visit_submissions != expected_submissions || untouched != (expected_submissions == 0)) {
            std::cerr << "resident " << name << ": status " << result << ", submissions " << visit_submissions
                      << ", untouched " << untouched << '\n';
            return false;
        }
        return true;
    };
    bool ok = run("small grid overflow", gm::Form::small_f16, max_tiles, Act::bf16, 0U, 0);
    ok = run("small incompatible operand", gm::Form::small_f16, max_tiles / 2U, Act::nvfp4, 0U, 0) && ok;
    ok = run("misaligned in-place workspace", gm::Form::small_f16, max_tiles / 2U, Act::bf16, 1U, 0) && ok;
    ok = run("small grid boundary", gm::Form::small_f16, max_tiles / 2U, Act::bf16, 0U, 7) && ok;
    ok = run("BF16 incumbent", gm::Form::bf16_tile, max_tiles, Act::bf16, 0U, 7) && ok;
    return ok;
}

// Small-form admission of the expert banks: a scale plane that starts one byte past a 4-byte boundary (legal for the
// BF16 tile) is refused for the small form, in either bank, by admit_small and by prepare_form(..., small_f16).
bool small_scale_admission() {
    namespace dispatch = moe::grouped_dispatch;
    using Config = VisitConfig<256U, 128U>;
    using Form = moe::grouped_microscaled::Form;
    std::vector<std::uint8_t> storage(std::size_t{1} << 16U);
    auto* base = storage.data() + (256U - reinterpret_cast<std::uintptr_t>(storage.data()) % 256U) % 256U;
    const auto* codes = base;
    const auto* scales = base + 32768U;  // 4-byte aligned scale plane
    const packed::PackedMatrix gate_up{codes, scales, 2U * Config::intermediate, Config::hidden};
    const packed::PackedMatrix down{codes, scales, Config::hidden, Config::intermediate};
    std::vector<moe::grouped_dispatch::ExpertWeights> matrices(Config::experts, moe::grouped_dispatch::ExpertWeights{gate_up, down});
    const auto need = dispatch::workspace_requirement<Config>(1U);
    std::vector<std::uint16_t> bf16(need.bf16);
    std::vector<float> fp32(need.fp32);
    const std::array<std::uint32_t, 2> ids{0U, 1U};
    const std::array<float, 2> weights{0.5F, 0.5F};
    const auto prepares = [&](Form form) {
        try {
            (void)dispatch::prepare_form<Config, dispatch::HipBackend>(0U, 1U, ids, weights, matrices, {bf16, fp32},
                                                                       form);
            return true;
        } catch (const std::invalid_argument&) {
            return false;
        }
    };
    if (!dispatch::admit_small<Config>(0U, matrices) || !prepares(Form::small_f16) || !prepares(Form::bf16_tile))
        return false;
    for (const bool in_down : {false, true}) {
        auto odd = matrices;
        (in_down ? odd[1].down : odd[1].gate_up).block_scales = scales + 1;
        matrices.swap(odd);
        const bool refused = !dispatch::admit_small<Config>(0U, matrices) && !prepares(Form::small_f16);
        const bool incumbent = prepares(Form::bf16_tile);
        matrices.swap(odd);
        if (!refused || !incumbent) {
            std::cout << "small-form scale admission (" << (in_down ? "down" : "gate-up") << "): refused " << refused
                      << " incumbent admits " << incumbent << "\n";
            return false;
        }
    }
    return true;
}

bool wave_panel_coverage() {
    namespace gm = moe::grouped_microscaled;
    for (unsigned rows = 0U; rows <= gm::kRowsPerTile; ++rows) {
        unsigned fragments = 0U;
        for (unsigned panel = 0U; panel <= gm::kRowsPerTile / gm::kWavePanelRows; ++panel) {
            const unsigned width = gm::wave_row_tiles(rows, panel);
            const unsigned first = panel * gm::kWavePanelRows;
            const unsigned expected = (first < rows ? 1U : 0U) + (first + 16U < rows ? 1U : 0U);
            if (width != expected) return false;
            fragments += width;
        }
        if (fragments != (rows + 15U) / 16U) return false;
        for (const unsigned bound : {rows, gm::kRowsPerTile}) {
            const unsigned workers = gm::wave_row_workers(bound, gm::kRowsPerTile);
            unsigned visited = 0U;
            for (unsigned worker = 0U; worker < workers; ++worker) {
                for (unsigned panel = worker, width = gm::wave_row_tiles(rows, panel); width != 0U;
                     panel += workers, width = gm::wave_row_tiles(rows, panel))
                    visited += width;
            }
            if (visited != fragments) return false;
        }
    }
    return true;
}

bool fp16_block_scale_bits() {
    namespace gm = moe::grouped_microscaled;
    using Nvfp4 = packed::PackedOperand<packed::MatrixFormat::nvfp4>;
    for (unsigned byte = 0U; byte < 256U; ++byte) {
        const auto code = static_cast<std::uint8_t>(byte);
        const float want = Nvfp4::decode_scale(code);
        const float got = strix::weight::ieee_half::decode(gm::fp16_nvfp4_scale_bits(code));
        if (std::isnan(want) ? !std::isnan(got) : got != want) {
            std::cerr << "FP16 block scale of E4M3 code " << byte << " is " << got << ", want " << want << '\n';
            return false;
        }
    }
    return true;
}

bool pretile_panel_coverage() {
    namespace gm = moe::grouped_microscaled;
    namespace csr = moe::device_grouped;
    static_assert(gm::pretile_fp16_k16(0U) == 0U && gm::pretile_fp16_k16(1U) == 2U &&
                  gm::pretile_fp16_k16(2U) == 1U && gm::pretile_fp16_k16(3U) == 3U);
    static_assert(gm::pretile_schedule(8U, false) == gm::Schedule::short_wmma);
    static_assert(gm::pretile_schedule(9U, false) == gm::Schedule::pretile_m32);
    static_assert(gm::pretile_schedule(64U, false) == gm::Schedule::pretile_m32);
    static_assert(gm::pretile_schedule(255U, true) == gm::Schedule::pretile_m32);
    static_assert(gm::pretile_schedule(256U, true) == gm::Schedule::pretile_m64);
    constexpr unsigned experts = 128U, top_k = 8U;
    // Hot experts own every row. Each needs its own tails, even when the
    // total route count is divisible by the panel height.
    for (unsigned rows = 9U; rows < 1024U; ++rows) {
        const auto schedule = gm::pretile_schedule(rows, rows > 64U);
        const auto panel = gm::pretile_descriptor_rows(schedule);
        const auto count = top_k * ((rows - 1U) / panel + 1U);
        if (count > csr::tile_bound(rows, top_k, experts, panel) ||
            csr::tile_bound(rows, top_k, experts, panel) >
                csr::tile_bound(rows, top_k, experts, gm::pretile_descriptor_rows(gm::Schedule::pretile_m32)))
            return false;
    }
    // pretile_m128 (shared-decode CTA, default off): prefill only, from kPretileM128MinRows pass rows, and its
    // descriptor bound never exceeds the M64 bound the pretile capacity is sized for (pretile_tile_capacity).
    static_assert(gm::pretile_descriptor_rows(gm::Schedule::pretile_m128) == 128U);
    static_assert(gm::pretile_schedule(1024U, true) == gm::Schedule::pretile_m64);
    static_assert(gm::pretile_schedule(1023U, true, true) == gm::Schedule::pretile_m64);
    static_assert(gm::pretile_schedule(1024U, true, true) == gm::Schedule::pretile_m128);
    static_assert(gm::pretile_schedule(4096U, false, true) == gm::Schedule::pretile_m32);
    static_assert(gm::pretile_schedule(8U, true, true) == gm::Schedule::short_wmma);
    for (unsigned rows = gm::kPretileM128MinRows; rows <= 8192U; rows += 7U) {
        const auto m128 = csr::tile_bound(rows, top_k, experts, 128U);
        const auto m64 = csr::tile_bound(rows, top_k, experts, 64U);
        // Hot experts: each of top_k experts owns every row and needs ceil(rows / 128) descriptors.
        const auto hot = top_k * ((rows - 1U) / 128U + 1U);
        if (m128 == 0U || m128 > m64 || hot > m128) return false;
    }
    return true;
}

}  // namespace

static_assert(moe::grouped_microscaled::sparse_down_combine_rows(8U, 8U));
static_assert(!moe::grouped_microscaled::sparse_down_combine_rows(7U, 8U));
static_assert(!moe::grouped_microscaled::sparse_down_combine_rows(8U, 7U));
static_assert(!moe::grouped_microscaled::sparse_down_combine_rows(9U, 9U));
static_assert(!moe::grouped_microscaled::sparse_down_combine_rows(0U, 0U));

struct WmmaActivation {
    static constexpr float gate_cap = 1.0F, up_cap = 1.0F;
};

struct WmmaBackend {
    template<packed::MatrixFormat>
    static constexpr auto launch_activated = nullptr;
};

template<unsigned Hidden>
struct WmmaShape {
    using Activation = WmmaActivation;
    static constexpr unsigned hidden = Hidden, intermediate = 64U, top_k = 1U, experts = 1U, max_rows = 8U;
};

bool wide_wmma_admission() {
    namespace dispatch = moe::grouped_dispatch;
    using enum packed::MatrixFormat;
    using Valid = WmmaShape<128U>;
    alignas(16) std::array<std::uint16_t, 72U> activation{};
    std::uint8_t bank{};
    dispatch::Workspace workspace{.bf16 = {}, .fp32 = {}, .activation = std::span(activation).first(64U)};
    if (!dispatch::wide_wmma_refusal<Valid, WmmaBackend>(1U, nvfp4, workspace) ||
        dispatch::wide_wmma_refusal<Valid, WmmaBackend>(1U, mxfp8, workspace)) return false;
    workspace.sparse_pretile = {&bank, &bank, true};
    if (dispatch::wide_wmma_refusal<Valid, WmmaBackend>(1U, nvfp4, workspace) ||
        !dispatch::wide_wmma_refusal<WmmaShape<192U>, WmmaBackend>(1U, nvfp4, workspace) ||
        !dispatch::wide_wmma_refusal<Valid, dispatch::HipBackend>(1U, nvfp4, workspace) ||
        !dispatch::wide_wmma_refusal<Valid, WmmaBackend>(2U, nvfp4, workspace) ||
        !dispatch::wide_wmma_refusal<Valid, WmmaBackend>(1U, nvfp4, workspace, true)) return false;
    workspace.activation = std::span(activation).subspan(1U, 64U);
    return dispatch::wide_wmma_refusal<Valid, WmmaBackend>(1U, nvfp4, workspace) != nullptr;
}

// pretile_m128 (WideM128Layout): per K32 step every A vector of the 128-row stage is loaded once and every
// (column, K16) weight tile of the panel decoded once; every output (row, column) of the CTA has exactly one owner
// (wave, M16 fragment, N16 fragment, lane, accumulator slot); the LDS matches the reference sizes.
template<unsigned PanelColumns>
bool m128_layout() {
    using Layout = moe::grouped_microscaled::WideM128Layout<PanelColumns>;
    static_assert(Layout::kLdsBytes == (PanelColumns == 128U ? 20480U : 30720U));
    static_assert(Layout::kRowWaves * Layout::kColumnWaves == Layout::kWaves);
    static_assert(Layout::kRowTiles * Layout::kColumnTiles == 8U * (PanelColumns / 128U));
    std::vector<unsigned> loads(Layout::kRows * Layout::kStageVectors), decodes(PanelColumns * 2U);
    for (unsigned thread = 0U; thread < Layout::kThreads; ++thread) {
        for (unsigned load = 0U; load < Layout::kLoads; ++load) {
            const unsigned row = Layout::load_row(thread, load), vector = Layout::load_vector(thread, load);
            if (row >= Layout::kRows || vector >= Layout::kStageVectors) return false;
            ++loads[row * Layout::kStageVectors + vector];
        }
        for (unsigned decode = 0U; decode < Layout::kDecodes; ++decode) {
            const unsigned column = Layout::decode_column(thread, decode), k16 = Layout::decode_k16(thread, decode);
            if (column >= PanelColumns || k16 >= 2U) return false;
            ++decodes[column * 2U + k16];
        }
    }
    if (!std::ranges::all_of(loads, [](unsigned n) { return n == 1U; }) ||
        !std::ranges::all_of(decodes, [](unsigned n) { return n == 1U; })) return false;
    for (unsigned rows = 0U; rows <= Layout::kRows; ++rows) {
        std::vector<unsigned> owners(Layout::kRows * PanelColumns);
        for (unsigned wave = 0U; wave < Layout::kWaves; ++wave) {
            const unsigned live = Layout::live_row_tiles(rows, wave);
            for (unsigned m = 0U; m < live; ++m)
                for (unsigned n = 0U; n < Layout::kColumnTiles; ++n)
                    for (unsigned lane = 0U; lane < 32U; ++lane)
                        for (unsigned i = 0U; i < 8U; ++i) {
                            const unsigned row = Layout::wave_row(wave) + 16U * m + 2U * i + lane / 16U;
                            const unsigned column = Layout::wave_column(wave) + 16U * n + lane % 16U;
                            if (row >= Layout::kRows || column >= PanelColumns) return false;
                            if (row < rows) ++owners[row * PanelColumns + column];
                        }
        }
        for (unsigned row = 0U; row < Layout::kRows; ++row)
            for (unsigned column = 0U; column < PanelColumns; ++column)
                if (owners[row * PanelColumns + column] != (row < rows ? 1U : 0U)) return false;
    }
    return true;
}

int main() {
    if (!fp16_router_weight_reference()) return 1;
    using moe::grouped_microscaled::DecodeHistogram;
    static_assert(!DecodeHistogram{16U, 16U, 16U, 0U}.use_register(3U));
    static_assert(!DecodeHistogram{32U, 16U, 0U, 16U}.use_register(3U));
    static_assert(!DecodeHistogram{64U, 16U, 15U, 0U}.use_register(3U));
    static_assert(!DecodeHistogram{48U, 16U, 0U, 0U}.use_register(4U));
    static_assert(!DecodeHistogram{64U, 16U, 0U, 0U}.use_register(0U));
    static_assert(DecodeHistogram{64U, 16U, 0U, 0U}.use_register(4U));
    if (!k64_fragments<packed::MatrixFormat::nvfp4>() || !k64_fragments<packed::MatrixFormat::mxfp8>() ||
        !cached_nvfp4_tables() || !nvfp4_pretile<false>() || !nvfp4_pretile<true>() ||
        !nvfp4_pretile<false, true>() || !nvfp4_pretile<true, true>()) {
        std::cerr << "K64/N32 and K64/N128 packed layouts and cached scale operands differ from the K16 reference\n";
        return 1;
    }
    std::cout << "K64/N32 and K64/N128 packed layouts and cached scale operands: bitwise equal\n";
    if (!sp3_pretile<false>() || !sp3_pretile<true>()) {
        std::cerr << "SP3 K64/N128 image differs from the contiguous SP3 rows (or missed a corrupted byte)\n";
        return 1;
    }
    std::cout << "SP3 K64/N128 image: K16 tiles and BF16 operand words bitwise equal to the SP3 rows, corruption caught\n";
    if (!wave_panel_coverage() || !pretile_panel_coverage()) {
        std::cerr << "WMMA expert row panel coverage failed\n";
        return 1;
    }
    std::cout << "WMMA expert row panel coverage: PASS\n";
    if (!fp16_block_scale_bits()) return 1;
    std::cout << "FP16 pretile E4M3 block scales: all 256 codes match the packed format\n";
    if (!m128_layout<128U>() || !m128_layout<256U>()) {
        std::cerr << "pretile_m128 N128/N256 layout coverage failed\n";
        return 1;
    }
    std::cout << "pretile_m128 N128 4x2 / N256 2x4 layout: loads, decodes and outputs owned once, LDS 20480/30720\n";
    const bool weight_codes = small_mxfp8_weight_codes();
    const bool scale_range = small_scale_range(), activation_range = small_activation_range();
    if (!weight_codes || !scale_range || !activation_range || !expert_activation_epilogues()) return 1;
    std::cout << "small-form MXFP8 weight codes: PASS\n";
    std::cout << "small-form MXFP8 scale range and BF16 activation range: PASS\n";
    const bool panel = small_panel_admission(), resident = resident_visit_admission();
    if (!panel || !resident) return 1;
    std::cout << "small-form 64-column and resident preflight admission: PASS\n";
    // Small form row plan: one form for any tile height (no row cap); 16-row blocks up to 16 rows, then 32-row blocks.
    {
        namespace gm = moe::grouped_microscaled;
        constexpr auto plan = [](unsigned rows) { return gm::small_rows(rows); };
        static_assert(plan(0U).row_tiles == 0U && plan(0U).row_blocks == 0U);
        static_assert(plan(1U).row_tiles == 1U && plan(1U).row_blocks == 1U);
        static_assert(plan(16U).row_tiles == 1U && plan(16U).row_blocks == 1U);
        static_assert(plan(17U).row_tiles == 2U && plan(17U).row_blocks == 1U);
        static_assert(plan(32U).row_tiles == 2U && plan(32U).row_blocks == 1U);
        static_assert(plan(33U).row_tiles == 2U && plan(33U).row_blocks == 2U);
        static_assert(plan(48U).row_blocks == 2U && plan(49U).row_blocks == 2U && plan(64U).row_blocks == 2U);
        static_assert(plan(65U).row_blocks == 3U && plan(256U).row_blocks == 8U);
        static_assert(plan(0xFFFFFFFFU).row_tiles == 2U && plan(0xFFFFFFFFU).row_blocks == 0x8000000U);
        for (unsigned rows = 1U; rows <= 300U; ++rows) {
            const auto p = plan(rows);
            const unsigned block = 16U * p.row_tiles;
            if (p.row_blocks * block < rows || (p.row_blocks - 1U) * block >= rows) {
                std::cout << "small_rows: rows " << rows << " not covered exactly once\n";
                return 1;
            }
        }
    }
    constexpr unsigned outputs = model::kHiddenWidth;
    static_assert(tile::kRowsPerTile == 128U && tile::kDecodeRows == 16U);
    static_assert(tile::output_tile(outputs, 0U) == tile::kTileOutputs);
    static_assert(tile::output_tile(outputs, 16U) == tile::kDecodeOutputs);
    static_assert(tile::output_tile(outputs, 17U) == tile::kTileOutputs);
    static_assert(tile::output_tile(outputs + 32U, 17U) == tile::kDecodeOutputs);
    static_assert(tile::row_slices(0U, Small::kRows) == 8U);
    static_assert(tile::row_slices(0U, Wide::kRows) == 2U && tile::row_slices(64U, Wide::kRows) == 1U);
    static_assert(tile::row_slices(16U, Small::kRows) == 1U);
    static_assert(tile::row_slices(17U, Small::kRows) == 2U);
    std::mt19937 random(0x6432U);
    std::array<unsigned, tile::kRowsPerTile> counts{};
    std::iota(counts.begin(), counts.end(), 1U);
    std::shuffle(counts.begin(), counts.end(), random);
    for (const unsigned rows : counts) {
        if (!stores<Small, tile::kDecodeOutputs>(rows, outputs) ||
            !stores<Wide, tile::kTileOutputs>(rows, outputs) ||
            !stores<Small, tile::kDecodeOutputs>(rows, outputs + 32U) ||
            !planner(rows, true, random) || !planner(rows, false, random)) {
            std::cerr << "microscaled tile stores or partition failed for rows=" << rows << '\n';
            return 1;
        }
    }
    for (const unsigned inputs : {model::kHiddenWidth, model::kExpertWidth}) {
        for (const unsigned rows : counts) {
            if (!operands<Small, tile::kDecodeOutputs>(rows, inputs) ||
                !operands<Wide, tile::kTileOutputs>(rows, inputs)) {
                std::cerr << "microscaled K16 operands failed for rows=" << rows << " K=" << inputs << '\n';
                return 1;
            }
        }
    }
    if (!whole_visit_admission() || !small_scale_admission() || !wide_wmma_admission() ||
        !resident_expert_batch_decode_admission()) {
        std::cerr << "small-form visit or scale admission failed\n";
        return 1;
    }
    if (!admission() || !planner(200U, true, random) || !planner(4096U, false, random)) {
        std::cerr << "microscaled admission or large partition failed\n";
        return 1;
    }
    std::cout << "microscaled tile host maps: PASS rows=1..128 K=1152,2304 N=2304 and planner bounds, small-form visit and scale admission\n";
    return 0;
}
