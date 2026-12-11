#include "core/resident_projection_workspace.hpp"
#include "strix/lowprec/row_weight.hpp"
#include "strix/lowprec/row_weight_plan.hpp"
#include "strix/lowprec/tensor_projection.hpp"
#include "strix/profile/tensor_w6.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

namespace lp = strix::lowprec;
namespace w = strix::weight;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void pack_cases() {
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr std::array rows{127.0F, -128.0F, 0.5F, 1.5F, nan, -0.0F, 0.0F, 0.0F, 0.0F, nan};
    auto a = lp::pack_row_weights(lp::int8_row_weight, std::span<const float>(rows), 2U, 4U, 5U);
    require(a.codes == std::vector<std::uint8_t>{126, 129, 0, 1, 0, 0, 0, 0} &&
            a.scales[0] == 128.0F / 127.0F && a.scales[1] == 1.0F, "pitched INT8 and zero row");
    constexpr std::array tie{127.0F, -127.0F, 0.5F, -0.5F, 1.5F, -1.5F, 2.5F, -2.5F};
    a = lp::pack_row_weights(lp::int8_row_weight, std::span<const float>(tie), 1U, tie.size());
    require(a.codes == std::vector<std::uint8_t>{127, 129, 0, 0, 2, 254, 2, 254}, "signed RN-even codes");
    a.codes[0] = 0x80U;
    lp::operand::Bound bound;
    require(lp::operand::bind(a.operand, a.view(), a.rows, a.columns, bound) &&
            lp::operand::code(bound, 0U, 0U) == -128, "decoder keeps signed minimum");

    constexpr std::array fp8{448.0F, -448.0F, 0x1p-10F, 0x1.8p-9F, -0.0F};
    const auto b = lp::pack_row_weights(lp::e4m3_row_weight, std::span<const float>(fp8), 1U, fp8.size());
    require(b.codes == std::vector<std::uint8_t>{0x7e, 0xfe, 0, 2, 0x80} && b.scales[0] == 1.0F,
            "E4M3 finite maximum, subnormal ties and signed zero");
    std::array<std::uint8_t, 4> canary{1U, 2U, 3U, 4U};
    bool rejected = false;
    try {
        (void)lp::encode_row_weight(lp::int8_row_weight, std::span<const float>(rows).subspan(1, 4), canary);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected && canary == std::array<std::uint8_t, 4>{1U, 2U, 3U, 4U}, "nonfinite row refuses before writing");
}

void e4m3_scaled_midpoints() {
    namespace sf = w::scalar_float;
    const w::lowbit::NearestRounding rounding;
    for (float scale : {std::numeric_limits<float>::denorm_min(), 0x1p-90F, 0.0071F, 0.0025F, 1.0F, 113.0F, 0x1p80F}) {
        for (unsigned bits = 0U; bits < 0x7f80U; ++bits) {
            const double x = sf::u2f(bits << 16U);
            const auto exact = w::microscaled::detail::nearest_scaled_code<sf::e4m3, 0x7e>(x, scale);
            require(lp::detail::e4m3_scaled(x, scale, 1.0 / double{scale}) == exact, "E4M3 BF16 code equivalence");
        }
        for (unsigned code = 0U; code < 0x7eU; ++code) {
            const double mid = 0.5 * (double{sf::e4m3(static_cast<std::uint8_t>(code))} +
                                      double{sf::e4m3(static_cast<std::uint8_t>(code + 1U))}) * scale;
            for (double x : {std::nextafter(mid, 0.0), mid, std::nextafter(mid, std::numeric_limits<double>::infinity())}) {
                const auto exact = w::microscaled::detail::nearest_scaled_code<sf::e4m3, 0x7e>(x, scale);
                require(lp::detail::e4m3_scaled(x, scale, 1.0 / double{scale}) == exact, "E4M3 midpoint identity");
            }
        }
    }
}

void source_and_sizes() {
    const std::array<std::uint16_t, 6> weights{0x42feU, 0x3f00U, 0x3fc0U, 0x0000U, 0x8000U, 0x0000U};
    std::array<w::Byte, 12> le{};
    for (std::size_t i = 0; i < weights.size(); ++i) {
        le[2U * i] = static_cast<w::Byte>(weights[i] & 0xffU);
        le[2U * i + 1U] = static_cast<w::Byte>(weights[i] >> 8U);
    }
    const w::Slice source{w::memory_source(le), {0U, le.size()}};
    const auto layout = lp::row_weight_image_layout(lp::int8_row_weight, 2U, 3U);
    require(layout.bytes == 16U && layout.scale_offset == 8U, "aligned scales and exact accounting");
    std::vector<w::Byte> image(layout.bytes, w::Byte{0xff});
    const auto upload = [&](std::size_t offset, std::span<const w::Byte> bytes) -> w::Status {
        std::ranges::copy(bytes, image.data() + offset);
        return {w::Error::ok, {}};
    };
    require(static_cast<bool>(lp::stage_bf16_row_weights(lp::int8_row_weight, source, 2U, 3U, upload)),
            "stage checkpoint BF16");
    require(image[0] == w::Byte{127} && image[1] == w::Byte{0} && image[2] == w::Byte{2} &&
            image[6] == w::Byte{0} && image[7] == w::Byte{0}, "packed codes, canonically zero alignment padding");
    lp::operand::Bound bound;
    require(lp::operand::bind(lp::int8_row_weight, layout.view(image.data(), 3U), 2U, 3U, bound) &&
            lp::operand::scale(bound, 0U, 0U) == 1.0F && lp::operand::scale(bound, 1U, 0U) == 1.0F,
            "FP32 little-endian scale planes");
    w::Digest256 i8, e4m3, reshaped;
    require(lp::row_weight_source_fingerprint(lp::int8_row_weight, source, 2U, 3U, i8) &&
            lp::row_weight_source_fingerprint(lp::e4m3_row_weight, source, 2U, 3U, e4m3) &&
            lp::row_weight_source_fingerprint(lp::int8_row_weight, source, 3U, 2U, reshaped) &&
            i8.bytes != e4m3.bytes && i8.bytes != reshaped.bytes, "pack identity includes format and geometry");

    constexpr auto max = std::numeric_limits<std::size_t>::max();
    require(lp::row_weight_storage(lp::e4m3_row_weight, max, 32U).bytes() == 0U, "byte extent overflow");
    std::size_t total{};
    const std::array sizes{layout.bytes, le.size(), std::size_t{72}};
    require(lp::weight_storage_total(sizes, total) && total == 100U, "co-resident allocation accounting");
    const std::array overflow{max, std::size_t{1}};
    require(!lp::weight_storage_total(overflow, total) && total == 100U, "budget failure does not publish");
}

void stage_large_image() {
    // Cross the staging boundary with an odd width and output count. The
    // serial encoder is the reference for codes and little-endian scales.
    constexpr std::size_t rows = 1073U, columns = 2001U;
    std::vector<std::uint16_t> input(rows * columns);
    std::vector<w::Byte> source(input.size() * sizeof(std::uint16_t));
    for (std::size_t i = 0U; i < input.size(); ++i) {
        const auto bits = static_cast<std::uint16_t>(0x3c00U + (i * 37U + i / columns) % 0x640U);
        input[i] = static_cast<std::uint16_t>(bits | (i % 3U == 0U ? 0x8000U : 0U));
        source[2U * i] = static_cast<w::Byte>(input[i] & 0xffU);
        source[2U * i + 1U] = static_cast<w::Byte>(input[i] >> 8U);
    }
    for (const auto operand : {lp::int8_row_weight, lp::e4m3_row_weight}) {
        const auto expected = lp::pack_row_weights(operand, std::span<const std::uint16_t>(input), rows, columns);
        const auto layout = lp::row_weight_image_layout(operand, rows, columns);
        std::vector<w::Byte> staged(layout.bytes, w::Byte{0xff});
        const auto upload = [&](std::size_t offset, std::span<const w::Byte> bytes) {
            std::ranges::copy(bytes, staged.data() + offset);
            return w::Status{w::Error::ok, {}};
        };
        const w::Slice slice{w::memory_source(source), {0U, source.size()}};
        require(static_cast<bool>(lp::stage_bf16_row_weights(operand, slice, rows, columns, upload)),
                "stage multiple chunks");
        require(std::ranges::equal(std::as_bytes(std::span(expected.codes)), std::span(staged).first(input.size())),
                "parallel staging preserves every code");
        for (std::size_t row = 0; row < rows; ++row) {
            const auto scale = std::bit_cast<std::uint32_t>(expected.scales[row]);
            for (unsigned i = 0; i < sizeof(float); ++i)
                require(staged[layout.scale_offset + row * sizeof(float) + i] ==
                        static_cast<w::Byte>((scale >> (8U * i)) & 0xffU), "parallel staging preserves scales");
        }
    }
}

void plans_and_resolution() {
    constexpr auto plan = lp::row_weight_plan(2U, 3U, 17U, 3U);
    static_assert(plan.scratch_bytes == 72U && plan.range(0U).first == 0U && plan.range(0U).end == 6U &&
                  plan.range(1U).first == 6U && plan.range(1U).end == 12U && plan.range(2U).end == 17U);
    constexpr lp::GemmQContract contract{lp::Operand{lp::Format::bf16}, lp::e4m3_row_weight};
    constexpr lp::GemmQContract reference{lp::Operand{lp::Format::bf16}, lp::Operand{lp::Format::bf16}};
    static_assert(lp::row_weight_matrix(contract) == lp::MatrixClass::bf16);
    const lp::Candidate<lp::GemmQContract> exact{reference, "source", lp::MatrixClass::bf16, lp::Tier::exact,
                                               true, false, false, 100U};
    const lp::Candidate<lp::GemmQContract> candidate{contract, "mixed", lp::row_weight_matrix(contract),
        lp::Tier::fast, false, true, false, 50U, "fixed-bf16", true};
    auto caps = lp::capabilities(lp::Device::sm_120);
    require(lp::resolve(caps, lp::Tier::fast, exact, std::span{&candidate, 1U}).identity() == "source",
            "compiled operation body and quality are independent of device support");
    require(lp::resolve_required(caps, lp::Tier::fast, exact, candidate).identity() == "fixed-bf16",
            "fixed storage has its own fallback identity");
    require(!lp::resolve_required(caps, lp::Tier::exact, exact, candidate), "EXACT refuses a lossy pack");
}

void tensor_projection_capabilities() {
    using enum lp::TensorWeight;
    constexpr auto cuda = lp::capabilities(lp::Device::sm_120);
    constexpr auto halo = lp::capabilities(lp::Device::gfx1151);
    const auto* int8 = lp::tensor_projection_capability(int8_row, cuda, 2304);
    const auto* hip_int8 = lp::tensor_projection_capability(int8_row, halo, 2304);
    const auto* hip_e4m3 = lp::tensor_projection_capability(e4m3_row, halo, 2304);
    const auto* w6 = lp::tensor_projection_capability(w6_group32, halo, 2304);
    require(int8 && int8->split_k && int8->pdl && int8->k_alignment == 0U &&
            w6 && w6->split_k && !w6->pdl && w6->k_alignment == 32U, "native projection contract");
    const auto* cuda_w6 = lp::tensor_projection_capability(w6_group32, cuda, 2304);
    require(cuda_w6 && cuda_w6->split_k && cuda_w6->pdl && cuda_w6->k_alignment == 32U &&
            !lp::tensor_projection_capability(w6_group32, cuda, 2305U), "CUDA W6 split-K and K alignment");
    using enum lp::TensorSchedule;
    require(lp::tensor_projection_live_splits(w6_attention_output, 1U, 3072U, 8U) == 4U &&
            lp::tensor_projection_live_splits(w6_attention_output, 16U, 3072U, 8U) == 4U &&
            lp::tensor_projection_live_splits(w6_attention_output, 17U, 3072U, 8U) == 1U &&
            lp::tensor_projection_live_splits(w6_attention_output, 4U, 1152U + 32U, 8U) == 1U &&
            lp::tensor_projection_live_splits(w6_decode, 1U, 2304U, 8U) == 8U &&
            lp::tensor_projection_live_splits(incumbent, 17U, 3072U, 8U) == 8U, "W6 output split-K regime");
    for (const auto rows : {1U, 8U, 16U, 17U, 32U, 64U}) {
        require(lp::tensor_projection_live_splits(w6_attention_output, rows, 3072U, 8U, true) == 4U &&
                lp::tensor_projection_live_splits(w6_attention_output, rows, 1184U, 8U, true) == 1U,
                "candidate W6 output K order is independent of M");
    }
    require(hip_int8 && hip_int8->split_k && !hip_int8->pdl &&
            !lp::tensor_projection_capability(int8_row, halo, 2305), "HIP row INT8 WMMA uses aligned K");
    require(hip_e4m3 && hip_e4m3->split_k && !hip_e4m3->pdl && hip_e4m3->k_alignment == 32U &&
            !lp::tensor_projection_capability(e4m3_row, halo, 2305), "HIP row E4M3 WMMA uses aligned K");
    require(!lp::tensor_projection_capability(e4m3_row, lp::capabilities(lp::Device::cdna3), 2304) &&
            !lp::tensor_projection_capability(w8_group32, halo, 2305) &&
            !lp::tensor_projection_capability(bf16, cuda, 2304), "formats, device and group layout are checked");
    constexpr auto small = lp::TensorActivation::bf16;
    constexpr auto i8 = lp::TensorActivation::int8_row;
    constexpr auto f8 = lp::TensorActivation::e4m3_row;
    require(lp::tensor_w8a8_activation(int8_row, cuda, 2304U) == i8 &&
            lp::tensor_w8a8_activation(e4m3_row, cuda, 2305U) == f8 &&
            lp::tensor_w8a8_activation(int8_row, halo, 2304U) == i8 &&
            lp::tensor_w8a8_activation(e4m3_row, halo, 2304U) == small &&
            lp::tensor_w8a8_activation(w8_group32, halo, 2304U) == small &&
            lp::tensor_w8a8_activation(int8_row, halo, 2305U) == small, "W8A8 capability and tails");
    require(lp::tensor_w8a8_activation(int8_row, cuda, lp::kTensorInt8DotMaxK) == i8 &&
            lp::tensor_w8a8_activation(int8_row, cuda, lp::kTensorInt8DotMaxK + 1U) == small,
            "W8A8 signed accumulator bound");
    require(lp::tensor_cuda_fp8_attention(e4m3_row, attention, cuda, 2304U) &&
            !lp::tensor_cuda_fp8_attention(e4m3_row, incumbent, cuda, 2304U) &&
            !lp::tensor_cuda_fp8_attention(e4m3_row, attention, cuda, 2305U) &&
            !lp::tensor_cuda_fp8_attention(e4m3_row, attention, halo, 2304U) &&
            !lp::tensor_cuda_fp8_attention(int8_row, attention, cuda, 2304U),
            "CUDA FP8 activation selection is specific to aligned attention");
    require(lp::tensor_projection_activation(f8, 16U) == small &&
            lp::tensor_projection_activation(f8, 17U) == f8 &&
            lp::tensor_projection_activation(i8, 64U) == i8 &&
            lp::tensor_projection_activation(small, 64U) == small, "W8A8 threshold and OFF");
    require(lp::tensor_projection_activation(f8, 0U, true) == small &&
            lp::tensor_projection_activation(f8, 1U, true) == f8 &&
            lp::tensor_projection_activation(f8, 64U, true) == f8, "native FP8 attention uses one A format across M");
    for (const auto rows : {1U, 16U, 17U, 32U, 33U, 64U, 65U, lp::kTensorW8A8MaxRows + 1U}) {
        require(lp::tensor_projection_activation(i8, rows, false, lp::TensorActivationPolicy::fixed_int8) == i8 &&
                lp::tensor_projection_activation(i8, rows, false, lp::TensorActivationPolicy::fixed_bf16) == small,
                "resident activation policies bind one operand type across all widths");
    }
    // Row band bind rule: a fixed INT8 image binds it in every tier (same bits as its staged tile), a by-rows 8-bit
    // image only under the TURBO lever, a BF16-wide or fixed A16 image never.
    {
        using enum lp::TensorW8A8BandBind;
        using P = lp::TensorActivationPolicy;
        static_assert(lp::tensor_w8a8_band_bind(P::fixed_int8, i8) == always);
        static_assert(lp::tensor_w8a8_band_bind(P::fixed_int8, small) == none);
        static_assert(lp::tensor_w8a8_band_bind(P::fixed_int8, f8) == none);
        static_assert(lp::tensor_w8a8_band_bind(P::by_rows, i8) == turbo_lever &&
                      lp::tensor_w8a8_band_bind(P::by_rows, f8) == turbo_lever);
        static_assert(lp::tensor_w8a8_band_bind(P::by_rows, small) == none &&
                      lp::tensor_w8a8_band_bind(P::fixed_bf16, i8) == none &&
                      lp::tensor_w8a8_band_bind(P::fixed_bf16, small) == none);
    }
    // Grouped prefill: a by_rows class is group-safe only when it does not change with the call height.
    const auto hip_w6 = lp::tensor_w8a8_activation(lp::TensorWeight::w6_group32, lp::capabilities(lp::Device::gfx1151), 2304U);
    require(hip_w6 == small && lp::tensor_projection_activation_rows_invariant(hip_w6, lp::kTensorW8A8MaxRows) &&
            lp::tensor_projection_activation_rows_invariant(small, lp::kTensorW8A8MaxRows) &&
            lp::tensor_projection_activation_rows_invariant(f8, lp::kTensorW8A8MaxRows, true) &&
            lp::tensor_projection_activation_rows_invariant(i8, lp::kTensorW8A8MaxRows, false,
                                                           lp::TensorActivationPolicy::fixed_int8) &&
            lp::tensor_projection_activation_rows_invariant(f8, 16U) &&
            !lp::tensor_projection_activation_rows_invariant(f8, 17U) &&
            !lp::tensor_projection_activation_rows_invariant(i8, 64U),
            "HIP W6 and fixed classes are height-invariant; the CUDA W8A8 band is not past its threshold");
    require(lp::tensor_projection_splits(200058, 2304, 188, 32) == 1U &&
            lp::tensor_projection_splits(2304, 2304, 188, 32) == 8U &&
            lp::tensor_projection_splits(2304, 1152, 20, 128) == 4U, "long head and narrow split-K shapes");
}

// A split-free tiled W6 image takes up to kTensorW6TiledMaxRows rows in one launch (an 80-row served round is one
// launch, not 64 + 16); any image with a split K at some height, any untiled image and the A8 formats keep the shared
// chunk, and the workspace bound still caps the staged rows.
void tiled_w6_chunk_rows() {
    using enum lp::TensorSchedule;
    using lp::TensorActivation;
    constexpr auto bf16 = TensorActivation::bf16;
    static_assert(lp::kTensorW6TiledMaxRows == 128U && lp::kTensorW6TiledMaxRows % lp::kTensorW6HipTile == 0U);
    require(lp::tensor_projection_image_chunk_rows(bf16, true, w6_tiled_attention, 3072U, 8U, false) == 128U &&
            lp::tensor_projection_image_chunk_rows(bf16, true, w6_tiled_attention, 2304U, 8U, true) == 128U,
            "tiled W6 without split K takes 128 rows");
    require(lp::tensor_projection_image_chunk_rows(bf16, false, w6_tiled_attention, 3072U, 8U, false) == 64U &&
            lp::tensor_projection_image_chunk_rows(bf16, true, w6_draft_split_k4, 3072U, 8U, false) == 64U &&
            lp::tensor_projection_image_chunk_rows(bf16, true, w6_attention_output, 3072U, 8U, false) == 64U &&
            lp::tensor_projection_image_chunk_rows(bf16, true, incumbent, 3072U, 8U, false) == 64U &&
            lp::tensor_projection_image_chunk_rows(TensorActivation::int8_row, true, w6_tiled_attention, 3072U, 8U,
                                                   false) == lp::kTensorW8A8MaxRows,
            "split K at some height, untiled or A8: shared chunk");
    // Split-free at every height (K not a multiple of 128): the output schedule may take the tall chunk too.
    require(lp::tensor_projection_image_chunk_rows(bf16, true, w6_attention_output, 1184U, 8U, false) == 128U &&
            lp::tensor_projection_image_chunk_rows(bf16, true, incumbent, 3072U, 1U, false) == 128U,
            "split-free schedules take the tall chunk");
    namespace rp = lp::resident_projection;
    rp::WorkspaceShape shape;
    shape.activations = std::size_t{128U} * 3072U;
    require(shape.chunk_rows(bf16, 3072U) == 64U && shape.chunk_rows(bf16, 3072U, 128U) == 128U &&
            shape.chunk_rows(bf16, 3072U, 200U) == 128U, "image chunk bounded by the staged rows");
    shape.activations = std::size_t{64U} * 3072U;
    require(shape.chunk_rows(bf16, 3072U, 128U) == 64U, "64-row workspace keeps 64-row launches");
}

// TURBO row band on the Inkling 2 Mini attention workspace (64 planned rows, widest input the 3072-wide output
// projection): a band workspace codes the full shared chunk, so a wide verify pass runs one quantiser plus one band
// launch per projection at every captured width. Launches per round of the qkvr calls (48 visits: 20 local pass-0
// visits with one 6-projection call, 20 local repeat visits with q4 + k1 + v1 calls, 8 full visits with q4 + k1 + v1
// calls plus the two BF16 tap projections) plus the one prologue glue per visit: the measured 456 (64 rows) and 3200
// (512 padded rows, 8 chunks) without the band workspace.
void band_workspace_chunk_rows() {
    namespace rp = lp::resident_projection;
    constexpr auto e4m3 = lp::TensorActivation::e4m3_row;
    constexpr unsigned planned = lp::kTensorProjectionMaxRows, widest = 3072U, hidden = 2304U;
    static_assert(lp::tensor_w8a8_workspace_rows(true, planned) == lp::kTensorW8A8MaxRows &&
                  lp::tensor_w8a8_workspace_rows(false, planned) == planned &&
                  lp::tensor_w8a8_workspace_rows(false, 1024U) == lp::kTensorW8A8MaxRows);
    const auto shape_of = [&](bool band) {
        const auto rows = lp::tensor_w8a8_workspace_rows(band, planned);
        rp::WorkspaceShape shape;
        shape.a8_codes = std::size_t{rows} * widest;
        shape.a8_scales = rows;
        return shape;
    };
    const auto call = [](unsigned rows, unsigned chunk, unsigned projections) {
        return (rows + chunk - 1U) / chunk * (1U + projections);
    };
    const auto per_round = [&](unsigned rows, unsigned chunk) {
        constexpr unsigned visits = 48U, local_first = 20U, local_repeat = 20U, full = 8U, taps = 2U;
        return local_first * call(rows, chunk, 6U) +
               local_repeat * (call(rows, chunk, 4U) + 2U * call(rows, chunk, 1U)) +
               full * (call(rows, chunk, 4U) + 2U * call(rows, chunk, 1U) + taps) + visits;
    };
    const auto narrow = shape_of(false), band = shape_of(true);
    require(narrow.chunk_rows(e4m3, hidden) == 64U && narrow.chunk_rows(e4m3, widest) == 64U,
            "planned attention workspace: 64-row W8A8 chunks");
    require(band.chunk_rows(e4m3, hidden) == lp::kTensorW8A8MaxRows &&
            band.chunk_rows(e4m3, widest) == lp::kTensorW8A8MaxRows, "band workspace: one chunk up to 512 rows");
    require(per_round(64U, narrow.chunk_rows(e4m3, hidden)) == 456U &&
            per_round(512U, narrow.chunk_rows(e4m3, hidden)) == 3200U, "planned workspace reproduces the measured launches");
    const auto chunk = band.chunk_rows(e4m3, hidden);
    require(per_round(64U, chunk) == 456U && per_round(256U, chunk) == 456U && per_round(512U, chunk) == 456U,
            "band workspace: the same launches at every captured width");
    require(band.bytes() - narrow.bytes() == std::size_t{lp::kTensorW8A8MaxRows - planned} * (widest + sizeof(float)),
            "band workspace growth: codes and scales of 448 more rows");
}

void cuda_head_width_bands() {
    using enum lp::CudaRowWeightRoute;
    using enum lp::CudaRowWeightRole;
    using Choice = strix::serve::ResidentHeadChoice;
    constexpr strix::profile::TensorWeights cuda{.head = lp::TensorWeight::int8_row, .cuda_head_activation8 = true};
    constexpr strix::profile::TensorWeights combined{.head = lp::TensorWeight::int8_row,
        .qkvr = lp::TensorWeight::e4m3_row, .wo = lp::TensorWeight::e4m3_row, .cuda_head_activation8 = true};
    constexpr strix::profile::TensorWeights attention_only{.qkvr = lp::TensorWeight::e4m3_row,
        .wo = lp::TensorWeight::e4m3_row};
    constexpr strix::profile::TensorWeights all_rows{.head = lp::TensorWeight::int8_row,
        .cuda_head_activation8 = true, .cuda_head_all_rows = true};
    constexpr strix::profile::TensorWeights hip{.head = lp::TensorWeight::int8_row};
    constexpr strix::profile::TensorWeights exact{};
    auto fast = combined;
    fast.head_activation = lp::TensorActivationPolicy::fixed_bf16;
    require(!fast.head_policy().retain_bf16() && !fast.head_policy().packed_screen(),
            "fixed INT8 full head does not load or screen the BF16 matrix");
    require(cuda.retain_bf16_head() && !all_rows.retain_bf16_head() && !hip.retain_bf16_head(),
            "only the banded CUDA head keeps the incumbent weights");
    require(cuda.head_policy().workspace_rows(1U) == 32U &&
            combined.head_policy().workspace_rows(64U) == 32U && hip.head_policy().workspace_rows(8U) == 8U,
            "head workspace covers the full admitted band independently of attention");
    require(cuda.head_policy().choose(0U) == Choice::incumbent &&
            all_rows.head_policy().choose(0U) == Choice::incumbent &&
            !combined.head_policy().screen_matches(0U), "zero rows have no tensor or screened launch");
    constexpr strix::profile::TensorWeights fixed{.head = lp::TensorWeight::int8_row,
        .cuda_head_activation8 = true, .head_activation = lp::TensorActivationPolicy::fixed_bf16};
    require(!fixed.banded_cuda_head() && !fixed.retain_bf16_head() && !fixed.head_activation8(),
            "FAST CUDA fixed A16 binds the INT8 head without the width band");
    auto wide_fixed = fixed;
    wide_fixed.head_activation = lp::TensorActivationPolicy::fixed_int8;
    require(!wide_fixed.banded_cuda_head() && !wide_fixed.retain_bf16_head() && wide_fixed.head_activation8(),
            "explicit fixed W8A8 reserves only its tensor image");
    for (unsigned rows = 1U; rows <= 512U; ++rows) {
        const auto a16 = fixed.head_policy();
        const auto a8 = wide_fixed.head_policy();
        require(a16.choose(rows) == Choice::w8a16 && a8.choose(rows) == Choice::w8a8 &&
                !a16.screen_matches(rows) && !a8.screen_matches(rows) &&
                lp::tensor_projection_activation(lp::TensorActivation::int8_row, rows, false, a16.activation) ==
                    lp::TensorActivation::bf16 &&
                lp::tensor_projection_activation(lp::TensorActivation::int8_row, rows, false, a8.activation) ==
                    lp::TensorActivation::int8_row, "one activation and no screen for either fixed head");
    }
    // Consecutive epilogues can leave and reenter the band on a single load.
    for (unsigned rows : {1U, 32U, 64U, 8U, 16U, 17U, 33U, std::numeric_limits<unsigned>::max(), 1U}) {
        const bool wide = rows > lp::kTensorW8A16MaxRows;
        const bool band = wide && rows <= lp::kTensorCudaHeadW8A8MaxRows;
        require(lp::tensor_cuda_row_weight_route(dense, rows) == (wide ? w8a8 : w8a16) &&
                lp::tensor_cuda_row_weight_route(head, rows) == (band ? w8a8 : incumbent) &&
                lp::tensor_cuda_row_weight_route(head, rows, true) == (wide ? w8a8 : w8a16),
                "dense and head width bands");
        const auto choice = band ? Choice::w8a8 : Choice::incumbent;
        require(cuda.head_policy().choose(rows) == choice && combined.head_policy().choose(rows) == choice &&
                cuda.head_policy().screen_matches(rows) == !band &&
                combined.head_policy().screen_matches(rows) == !band, "head route and screen are independent of attention");
        require(fast.head_policy().choose(rows) == Choice::w8a16 &&
                !fast.head_policy().screen_matches(rows), "fixed FAST head across cohort widths");
        require(cuda.head_policy().prefers_batched_bf16(rows) == (rows > 32U) &&
                !fast.head_policy().prefers_batched_bf16(rows) && !exact.head_policy().prefers_batched_bf16(rows),
                "legacy CUDA band prefers the pitched head above 32 score rows");
        require(all_rows.head_policy().choose(rows) == (wide ? Choice::w8a8 : Choice::w8a16) &&
                hip.head_policy().choose(rows) == Choice::tensor && hip.head_policy().screen_matches(rows) &&
                exact.head_policy().choose(rows) == Choice::incumbent &&
                attention_only.head_policy().choose(rows) == Choice::incumbent &&
                combined.head_policy(false).choose(rows) == Choice::incumbent, "head OFF, missing image and backend rules");
    }
}

void cuda_attention_projection_phases() {
    require(lp::tensor_fp8_split_group_admits(512U, false, 4U) &&
            lp::tensor_fp8_split_group_admits(512U, false, 1U) &&
            !lp::tensor_fp8_split_group_admits(512U, true, 4U) &&
            lp::tensor_fp8_split_group_admits(lp::kTensorW8A16MaxRows, true, 4U) &&
            !lp::tensor_fp8_split_group_admits(0U, false, 4U) &&
            !lp::tensor_fp8_split_group_admits(512U, false, 0U) &&
            !lp::tensor_fp8_split_group_admits(512U, false, lp::kTensorAttentionMaxSplits + 1U),
            "native FP8 grouping preserves admitted member split plans and declines row bands");
    using enum lp::TensorWeight;
    namespace profile = strix::profile;
    constexpr profile::TensorWeights formats{.qkvr = e4m3_row, .wo = e4m3_row};
    constexpr profile::TensorWeightLevers levers{"head", "attention", "drafter", "a8"};
    constexpr auto lever = profile::tensor_weight_lever("attention", "TEST_ATTENTION",
        lp::kTensorCudaW8AttentionIdentity, {});
    profile::Resolution tier;
    tier.profile = profile::Name::fast;
    auto& attention = tier.entries.emplace_back();
    attention.lever = &lever;
    attention.value = "1";
    const auto cuda = profile::resolve_tensor_weights(tier, levers, formats, false);
    const auto hip = profile::resolve_tensor_weights(tier, levers, formats, true);
    auto cuda_w6 = cuda;
    cuda_w6.qkvr = cuda_w6.wo = w6_group32;
    tier.profile = profile::Name::standard;
    attention.value = "0";
    const auto exact = profile::resolve_tensor_weights(tier, levers, formats, false);
    const auto phase = cuda.attention_policy();
    require(phase.retain_bf16() && !phase.replaces_bf16() && hip.attention_policy().replaces_bf16() &&
            cuda_w6.attention_policy().replaces_bf16() && !exact.attention_policy().replaces_bf16(),
            "CUDA E4M3 prefill retains the native BF16 images");
    using enum strix::serve::ResidentAppendKind;
    for (unsigned rows : {0U, 1U, 8U, 16U, 17U, 32U, 33U, 64U, 512U, 1U}) {
        require(!phase.use_tensor(prefill, rows) && phase.use_tensor(decode, rows) == (rows != 0U) &&
                phase.use_tensor(verify, rows) == (rows != 0U), "CUDA E4M3 takes one route per append phase");
        require(hip.attention_policy().use_tensor(prefill, rows) == (rows != 0U) &&
                cuda_w6.attention_policy().use_tensor(prefill, rows) == (rows != 0U) &&
                !exact.attention_policy().use_tensor(decode, rows), "HIP, W6 and EXACT projection routes");
    }
    strix::profile::TensorW6Weights activation{cuda};
    require((activation.attention_activation_policy() == lp::TensorActivationPolicy::fixed_bf16) && !activation.attention_native_candidate(),
            "standard E4M3 attention uses fixed A16");
    activation.attention_activation = lp::TensorActivationPolicy::by_rows;
    activation.activation8 = true;
    require(activation.attention_activation_policy() != lp::TensorActivationPolicy::fixed_bf16 && activation.attention_native_candidate(),
            "explicit CUDA native-FP8 binds one activation format");
    activation.attention_activation = lp::TensorActivationPolicy::fixed_bf16;
    require((activation.attention_activation_policy() == lp::TensorActivationPolicy::fixed_bf16), "CUDA FAST retains fixed A16");
}

void resident_projection_workspaces() {
    namespace rp = lp::resident_projection;
    constexpr unsigned width = 1024U, head_outputs = 257U, attention_outputs = 31U, splits = 8U;
    constexpr unsigned head_rows = 4U, attention_rows = lp::kTensorW8A16MaxRows;
    constexpr auto head_plan = lp::row_weight_plan(head_rows, head_outputs, width, splits);
    constexpr auto attention_plan = lp::row_weight_plan(attention_rows, attention_outputs, width, splits);
    constexpr rp::WorkspaceShape head{
        head_rows * width, head_plan.scratch_bytes / sizeof(float)};
    constexpr rp::WorkspaceShape attention{
        attention_rows * width, attention_plan.scratch_bytes / sizeof(float)};
    constexpr rp::TargetWorkspaceShapes both{head, attention};
    using lp::TensorActivation;
    require(both.head.chunk_rows(TensorActivation::bf16, width) == head_rows &&
            both.attention.chunk_rows(TensorActivation::bf16, width) == attention_rows,
            "loading attention must not widen a staged head chunk");
    // The old max-of-both arena grew the head's activation chunk to 16
    // without growing its Split-K plane to 16 * head_outputs * splits.
    constexpr rp::WorkspaceShape merged{attention.activations, head.partials};
    const auto legacy_rows = merged.chunk_rows(TensorActivation::bf16, width);
    require(lp::row_weight_plan(legacy_rows, head_outputs, width, splits).scratch_bytes >
                merged.partials * sizeof(float), "fixture exercises the old undersized head scratch");

    constexpr rp::WorkspaceShape banded_head{attention.activations, head.partials,
        lp::kTensorCudaHeadW8A8MaxRows * width, lp::kTensorCudaHeadW8A8MaxRows};
    constexpr rp::TargetWorkspaceShapes banded{banded_head, attention};
    require(banded.head.chunk_rows(TensorActivation::int8_row, width) == lp::kTensorCudaHeadW8A8MaxRows &&
            banded.attention.chunk_rows(TensorActivation::e4m3_row, width) == 0U &&
            banded.bytes() == banded_head.bytes() + attention.bytes(),
            "resident head activation storage belongs only to the head");
}

void nvfp4_outer_pitches() {
    constexpr lp::Operand row_outer{lp::Format::nvfp4,
        {lp::ScaleGranularity::group, lp::ScaleEncoding::e4m3, 16U, lp::ScaleGranularity::row}};
    std::array<std::uint8_t, 32> codes{};
    codes.fill(0x22U);
    constexpr std::array<std::uint8_t, 4> scales{0x38U, 0x38U, 0x38U, 0x38U};
    constexpr std::array outer{1.0F, -1.0F, 2.0F, -1.0F, 3.0F, -1.0F, 4.0F};
    lp::OperandView view{codes.data(), scales.data(), outer.data(), nullptr, 8U, 16U, 1U, 2U,
                         0U, 2U * sizeof(float), 4U * sizeof(float)};
    lp::operand::Bound bound;
    require(lp::operand::bind(row_outer, view, 2U, 16U, bound, 2U), "bind independent NVFP4 outer planes");
    require(lp::operand::value(bound, 1U, 0U, 1U) == 4.0F && lp::operand::outer_scale(bound, 0U, 1U) == 3.0F,
            "operator reads per-plane row outer factors");
    view.outer_plane_stride_bytes = 0U;
    require(lp::operand::bind(row_outer, view, 2U, 16U, bound, 2U) &&
            lp::operand::value(bound, 1U, 0U, 1U) == 2.0F, "legacy outer plane broadcast");
    view.outer_plane_stride_bytes = 2U * sizeof(float); // plane 1 of row 0 is row 1 of plane 0
    require(!lp::operand::bind(row_outer, view, 2U, 16U, bound, 2U), "overlapping outer planes refused");
}

void interleaved_operands() {
    constexpr std::array<std::uint16_t, 8> values{0x3f80U, 0x4000U, 0x4040U, 0x4080U,
                                                 0x40a0U, 0x40c0U, 0x40e0U, 0x4100U};
    lp::OperandView view{values.data(), nullptr, nullptr, nullptr, 8U, 4U};
    lp::operand::Bound bound;
    require(lp::operand::bind(lp::Operand{lp::Format::bf16}, view, 2U, 2U, bound, 2U) &&
            lp::operand::value(bound, 1U, 0U, 1U) == 7.0F, "interleaved row-major head planes");
    view.row_stride_bytes = 6U;
    require(!lp::operand::bind(lp::Operand{lp::Format::bf16}, view, 2U, 2U, bound, 2U),
            "reject interleaved rows with overlapping heads");
}

} // namespace

void set_head_all_rows(const char* value) {
#if defined(_WIN32)
    (void)_putenv_s("STRIX_CUDA_TENSOR_HEAD_ALL_ROWS", value ? value : "");
#else
    if (value) (void)setenv("STRIX_CUDA_TENSOR_HEAD_ALL_ROWS", value, 1);
    else (void)unsetenv("STRIX_CUDA_TENSOR_HEAD_ALL_ROWS");
#endif
}

// STRIX_CUDA_TENSOR_HEAD_ALL_ROWS: TURBO default; FAST takes the switch (row band instead of the fixed A16 head).
void cuda_head_all_rows_switch() {
    namespace profile = strix::profile;
    using Choice = strix::serve::ResidentHeadChoice;
    constexpr profile::TensorWeights formats{.head = lp::TensorWeight::int8_row};
    constexpr profile::TensorWeightLevers levers{"head", "attention", "drafter", "a8"};
    constexpr auto lever = profile::tensor_head_lever("head", "TEST_HEAD", lp::kTensorCudaW8AttentionIdentity,
                                                       strix::serve::kResidentFixedInt8HeadIdentity, {});
    const auto resolve = [&](profile::Name name, bool hip, std::string_view value = "1") {
        profile::Resolution tier;
        tier.profile = name;
        auto& head = tier.entries.emplace_back();
        head.lever = &lever;
        head.value = value;
        return profile::resolve_tensor_weights(tier, levers, formats, hip);
    };
    const auto check_short = [&](profile::Name tier) {
        const auto incumbent = resolve(tier, false).head_policy();
        const auto fixed = resolve(tier, false, profile::kFixedInt8HeadValue).head_policy();
        const auto trial = resolve(tier, false, profile::kShortInt8HeadValue).head_policy();
        require(trial.short_w8a8_rows() == 8U && trial.retain_bf16() == incumbent.retain_bf16() &&
                trial.workspace_rows(512U) == incumbent.workspace_rows(512U), "short W8A8 retains the incumbent plan");
        for (unsigned rows = 0U; rows <= 512U; ++rows) {
            const bool narrow = rows >= 1U && rows <= 8U;
            require(trial.choose(rows) == (narrow ? fixed.choose(rows) : incumbent.choose(rows)),
                    "only live rows 1..8 use the short override");
            require(trial.choose(rows, false) == incumbent.choose(rows), "wide serial fallback keeps incumbent");
            require(trial.screen_matches(rows) == (!narrow && incumbent.screen_matches(rows)),
                    "screen admission follows score width");
        }
        require(trial.screen_matches(1U, false) == incumbent.screen_matches(1U),
                "physical single row from a wide pass keeps incumbent screen admission");
    };
    set_head_all_rows(nullptr);
    check_short(profile::Name::fast);
    check_short(profile::Name::turbo);
    for (const auto& [tier, hip] : {std::pair{profile::Name::standard, false}, std::pair{profile::Name::fast, true}}) {
        bool rejected = false;
        try {
            (void)resolve(tier, hip, profile::kShortInt8HeadValue);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        require(rejected, "short W8A8 requires CUDA FAST or TURBO");
    }
    const auto fast = resolve(profile::Name::fast, false);
    require(fast.head_activation == lp::TensorActivationPolicy::fixed_bf16 && !fast.cuda_head_all_rows,
            "FAST CUDA default keeps the fixed A16 head");
    const auto turbo = resolve(profile::Name::turbo, false);
    require(turbo.head_activation == lp::TensorActivationPolicy::by_rows && turbo.cuda_head_all_rows,
            "TURBO CUDA default binds the all-rows head");
    // TURBO default form "wide": the BF16 head (and its screen) on rows <= 16, the INT8 band above.
    require(turbo.cuda_head_narrow_bf16 && !fast.cuda_head_narrow_bf16, "TURBO CUDA default is the wide-rows head");
    const auto turbo_policy = turbo.head_policy();
    require(turbo_policy.retain_bf16(), "TURBO default keeps the BF16 head image for the narrow rows");
    for (unsigned rows = 1U; rows <= 512U; ++rows)
        require(turbo_policy.choose(rows) == (rows > lp::kTensorW8A16MaxRows ? Choice::w8a8 : Choice::incumbent),
                "TURBO default head: BF16 up to 16 rows, per-row W8A8 above");
    const auto turbo_hip = resolve(profile::Name::turbo, true);
    require(!turbo_hip.cuda_head_all_rows && !turbo_hip.cuda_head_narrow_bf16, "the TURBO default is CUDA only");
    set_head_all_rows("wide");
    require(resolve(profile::Name::turbo, false).cuda_head_narrow_bf16 &&
            resolve(profile::Name::fast, false).cuda_head_narrow_bf16, "explicit wide on FAST and TURBO");
    set_head_all_rows("1");
    const auto turbo_all = resolve(profile::Name::turbo, false);
    require(turbo_all.cuda_head_all_rows && !turbo_all.cuda_head_narrow_bf16 && !turbo_all.head_policy().retain_bf16(),
            "TURBO =1 keeps the INT8 head on every row (previous default)");
    for (unsigned rows = 1U; rows <= 512U; ++rows)
        require(turbo_all.head_policy().choose(rows) ==
                    (rows > lp::kTensorW8A16MaxRows ? Choice::w8a8 : Choice::w8a16),
                "TURBO =1: W8A16 up to 16 rows, per-row W8A8 above");
    const auto fast_on = resolve(profile::Name::fast, false);
    require(fast_on.head_activation == lp::TensorActivationPolicy::by_rows && fast_on.cuda_head_activation8 &&
            fast_on.cuda_head_all_rows, "FAST CUDA takes the all-rows switch");
    for (unsigned rows = 1U; rows <= 512U; ++rows)
        require(fast_on.head_policy().choose(rows) == (rows > lp::kTensorW8A16MaxRows ? Choice::w8a8 : Choice::w8a16),
                "FAST all-rows head: W8A16 up to 16 rows, per-row W8A8 above");
    const auto hip_on = resolve(profile::Name::fast, true);
    require(!hip_on.cuda_head_all_rows && !hip_on.cuda_head_activation8, "the switch is CUDA only");
    set_head_all_rows("0");
    check_short(profile::Name::turbo);
    const auto turbo_off = resolve(profile::Name::turbo, false);
    require(!turbo_off.cuda_head_all_rows, "TURBO takes =0");
    set_head_all_rows(nullptr);
}

int main() try {
    pack_cases();
    e4m3_scaled_midpoints();
    source_and_sizes();
    stage_large_image();
    plans_and_resolution();
    tensor_projection_capabilities();
    tiled_w6_chunk_rows();
    band_workspace_chunk_rows();
    cuda_head_width_bands();
    cuda_attention_projection_phases();
    cuda_head_all_rows_switch();
    resident_projection_workspaces();
    nvfp4_outer_pitches();
    interleaved_operands();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
