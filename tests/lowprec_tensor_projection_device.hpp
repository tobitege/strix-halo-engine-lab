#pragma once

#include "core/lowprec_resident_projection.hpp"
#include "strix/levers.hpp"

#include "core/resident_greedy.hpp"
#include "serve/resident_head.hpp"
#include "strix/logit_rows.hpp"
#if defined(__HIPCC__)
#include "core/fma_bf16_rows.hpp"
#include "core/hip_screened_head.hpp"
#else
#include "cuda/core/dense/bf16_rows.hpp"
#include "cuda/core/head_screened.cuh"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strix::test {

inline void tensor_projection_fixture(lowprec::TensorWeight format, device::native::Stream stream,
                                      bool activation8 = false,
                                      lowprec::TensorSchedule schedule = lowprec::TensorSchedule::incumbent,
                                      unsigned k = 1152U, bool candidate = false, bool local_split = false,
                                      lowprec::TensorActivationPolicy policy = lowprec::TensorActivationPolicy::by_rows,
                                      bool group_attention_rows = false) {
    namespace lp = lowprec;
    namespace rp = lp::resident_projection;
    namespace gpu = device::native;
    const bool fixed_bf16 = policy == lp::TensorActivationPolicy::fixed_bf16;
    const bool fixed_int8 = policy == lp::TensorActivationPolicy::fixed_int8;
    constexpr unsigned n = 71U, pitch = 76U;
    const unsigned m = activation8 || fixed_int8 ? lp::kTensorW8A8MaxRows + 1U : 65U;
    constexpr float canary = -999.0F, cap = 4.0F;
    const auto weight_for_row = [](unsigned col) {
        return static_cast<float>(static_cast<int>(col % 3U) - 1) *
            static_cast<float>(1U << ((col / 3U) % 3U)) * 0.5F;
    };
    const bool tiled_candidate = lp::tensor_hip_tiled_w6(schedule);
    const bool varied = schedule == lp::TensorSchedule::w6_attention_output || tiled_candidate;
    const auto group_weight = [](unsigned j) {
        return static_cast<float>(static_cast<int>(j % 7U) - 3) * ((j / 32U) % 2U == 0U ? 0.5F : 1.0F);
    };
    float varied_dot = 0.0F;
    if (varied)
        for (unsigned j = 0U; j < k; ++j) varied_dot += group_weight(j) * static_cast<float>(1U + j % 4U);
    const auto weight_for_cell = [&](unsigned col, unsigned j) {
        const auto w = weight_for_row(col);
        if (varied) return w * group_weight(j);
        if (format != lp::TensorWeight::e4m3_row || activation8) return w;
        // E4M3 values 448, -224, 28 and -2^-9 with a power-of-two row scale.
        constexpr std::array values{448.0F, -224.0F, 28.0F, -0.001953125F};
        return (w / 512.0F) * values[j % values.size()];
    };
    std::vector<weight::Byte> source(std::size_t{n} * k * 2U);
    for (unsigned col = 0U; col < n; ++col) {
        for (unsigned j = 0U; j < k; ++j) {
            const auto bits = weight::scalar_float::bf16_encode(weight_for_cell(col, j));
            const auto offset = (std::size_t{col} * k + j) * 2U;
            source[offset] = static_cast<weight::Byte>(bits & 0xffU);
            source[offset + 1U] = static_cast<weight::Byte>(bits >> 8U);
        }
    }
    const weight::Slice slice{weight::memory_source(source), {0U, source.size()}};
    auto device = rp::Device::current();
    if (!lp::tensor_projection_capability(format, device.caps, k)) return;
    // On CUDA this makes nine output tiles enough for the CTA-local reducer.
    // W6 output has a fixed split; for FP8 the planner gives nine tiles four-way K.
    if (local_split) device.units = 8U;
    // Test arm of the TURBO register-B W6 kernel (bound through the profile lever in the engine).
    const char* register_b_env = ::strix::levers::raw("STRIX_W6_REGISTER_B");
    const bool register_b = register_b_env != nullptr && std::string_view(register_b_env) == "1" &&
        format == lp::TensorWeight::w6_group32 && schedule == lp::TensorSchedule::w6_tiled_attention;
    auto image = rp::Image::load(format, device, slice, n, k, stream, activation8, schedule,
                                 std::nullopt, candidate, policy, group_attention_rows, false,
                                 strix::weight::W6PostScale::off, register_b);
    const auto a8 = lp::tensor_w8a8_activation(format, device.caps, k);
    const bool native = !fixed_bf16 && candidate && a8 == lp::TensorActivation::e4m3_row;
    const bool automatic_fp8 = !fixed_bf16 && lp::tensor_cuda_fp8_attention(format, schedule, device.caps, k);
    const bool wide_a8 = native || fixed_int8 || automatic_fp8 || (activation8 && !fixed_bf16);
    if (image->activation(16U) != (native || fixed_int8 ? a8 : lp::TensorActivation::bf16) ||
        image->activation(17U) != (wide_a8 ? a8 : lp::TensorActivation::bf16))
        throw std::runtime_error("tensor projection selected the wrong activation format");
    if (schedule == lp::TensorSchedule::w6_attention_output) {
        const auto small_splits = k % 128U == 0U ? 4U : 1U;
        if (image->splits(16U) != small_splits || image->splits(17U) != (candidate ? small_splits : 1U))
            throw std::runtime_error("packed output fixture bound the wrong live split-K plan");
    } else if (tiled_candidate) {
        const auto splits = schedule == lp::TensorSchedule::w6_draft_split_k4 && k % 128U == 0U ? 4U : 1U;
        if (image->matrix().storage != lp::w6::kTiledStorage || image->splits(1U) != splits ||
            image->splits(64U) != splits)
            throw std::runtime_error("tiled W6 fixture bound the wrong layout or split-K plan");
    } else if (k >= 1024U && device.units > 3U && image->splits() <= 1U) {
        throw std::runtime_error("tensor projection fixture did not bind split-K");
    }
    rp::WorkspaceShape shape;
    const unsigned max_projection_rows = candidate || automatic_fp8 ? std::min(m, lp::kTensorProjectionMaxRows) : m;
    image->include_workspace(shape, max_projection_rows);
    const rp::Image* other_image = image.get();
#if defined(__HIPCC__)
    std::unique_ptr<rp::Image> narrow_image;
    const bool tiled = image->matrix().storage == lp::w6::kTiledStorage;
    if (tiled_candidate) {
        constexpr unsigned narrow_outputs = 11U;
        weight::Slice narrow_source;
        if (!weight::subslice(slice, {0U, std::size_t{narrow_outputs} * k * 2U}, narrow_source))
            throw std::runtime_error("could not slice the tiled W6 panel tail fixture");
        narrow_image = rp::Image::load(format, device, narrow_source, narrow_outputs, k, stream, false, schedule,
                                       std::nullopt, false, lp::TensorActivationPolicy::by_rows, false, false,
                                       strix::weight::W6PostScale::off, register_b);
        other_image = narrow_image.get();
    }
    const std::array<const rp::Image*, 2U> images{image.get(), other_image};
    rp::Image::include_group_workspace(shape, max_projection_rows, images);
#endif
    if (automatic_fp8 && !native) {
        const auto narrow_plan = lp::row_weight_plan(16U, n, k, image->splits());
        if (shape.activations != std::size_t{16U} * k || shape.a8_scales != lp::kTensorProjectionMaxRows ||
            shape.partials != narrow_plan.scratch_bytes / sizeof(float))
            throw std::runtime_error("FP8 attention wide workspace should reserve only narrow partials");
    }
    rp::Workspace work(shape);
    std::vector<float> input(std::size_t{m} * k), output(std::size_t{m} * pitch);
    std::vector<float> raw_output(output.size());
    for (unsigned row = 0U; row < m; ++row) {
        const unsigned amplitude = candidate && activation8 ? 1U << (row % 4U) : row % 13U;
        const float base = static_cast<float>(amplitude) / 2048.0F;
        for (unsigned j = 0U; j < k; ++j)
            input[std::size_t{row} * k + j] = varied ? base * static_cast<float>(1U + j % 4U) :
                activation8 && j % 4U == 1U ? -base * 0.25F : base;
    }
    const gpu::Buffer<float> x(input.size()), y(output.size());
    gpu::copy(x.data(), input.data(), input.size() * sizeof(float), gpu::host_to_device, stream);
    gpu::synchronize(stream);
    for (const unsigned rows : {1U, 9U, 16U, 17U, 32U, 33U, 64U, 65U,
                                lp::kTensorW8A8MaxRows, lp::kTensorW8A8MaxRows + 1U}) {
        if (rows > m) continue;
        for (const auto epilogue : {lp::TensorEpilogue::raw, lp::TensorEpilogue::bf16, lp::TensorEpilogue::bf16_softcap}) {
            std::ranges::fill(output, canary);
            gpu::copy(y.data(), output.data(), output.size() * sizeof(float), gpu::host_to_device, stream);
            gpu::check(image->project(x.data(), rows, y.data(), pitch, epilogue, work, stream, cap),
                       "run tensor projection fixture");
            gpu::copy(output.data(), y.data(), output.size() * sizeof(float), gpu::device_to_host, stream);
            gpu::synchronize(stream);
            for (unsigned row = 0U; row < m; ++row) {
                for (unsigned col = 0U; col < pitch; ++col) {
                    const auto cell = std::size_t{row} * pitch + col;
                    const auto value = output[cell];
                    if (row >= rows || col >= n) {
                        if (value != canary) throw std::runtime_error("tensor projection wrote outside live scores");
                        continue;
                    }
                    if (epilogue != lp::TensorEpilogue::raw) {
                        // The raw pass checks the analytic dot. FP32 rounding of the scales can move
                        // the dot across a BF16 midpoint, so round the actual FP32 result here.
                        namespace scalar = weight::scalar_float;
                        const float rounded = scalar::bf16_round(raw_output[cell]);
                        if (epilogue == lp::TensorEpilogue::bf16) {
                            if (scalar::f2u(value) != scalar::f2u(rounded))
                                throw std::runtime_error("incorrect tensor projection BF16 rounding");
                        } else if (!(std::fabs(value - cap * std::tanh(rounded / cap)) < 1e-5F)) {
                            throw std::runtime_error("incorrect tensor projection softcap");
                        }
                        continue;
                    }
                    const float base = input[std::size_t{row} * k];
                    // RN-even maps -0.25 * 127 to -32. In E4M3, -112 is exact.
                    const float quarter = image->activation(rows) == lp::TensorActivation::int8_row
                        ? -32.0F / 127.0F : -0.25F;
                    const float weight = weight_for_row(col);
                    const float weight_sum = weight_for_cell(col, 0U) + weight_for_cell(col, 1U) +
                                             weight_for_cell(col, 2U) + weight_for_cell(col, 3U);
                    const float expected = activation8 ? base * static_cast<float>(k / 4U) * weight * (3.0F + quarter)
                                         : varied      ? base * varied_dot * weight
                                                       : base * static_cast<float>(k / 4U) * weight_sum;
                    // TURBO register-B W6 (scale after a K32 WMMA pair): FP32 reassociation, relative contract.
                    float tolerance = 1e-5F;
                    // The E4M3 grid row needs 2^-9 resolution under a sum of about 252 * k / 4 (27 bits at k 2304),
                    // so no FP32 accumulation order keeps every -2^-9 lane term: allow up to that lane's total.
                    // Up to K 1152 the strict bound holds and still catches a flushed -2^-9 decode.
                    if (format == lp::TensorWeight::e4m3_row && !activation8 && !varied && k > 1152U)
                        tolerance += std::fabs(base * static_cast<float>(k / 4U) * weight_for_cell(col, 3U));
#if defined(__HIPCC__)
                    if (register_b)
                        tolerance += 8e-3F * std::fabs(expected);  // exact d x code vs the BF16(d x code) grid
#endif
                    if (!(std::fabs(value - expected) < tolerance))
                        throw std::runtime_error("incorrect tensor projection FP32 dot: got " + std::to_string(value) +
                                                 " want " + std::to_string(expected) + " rows " + std::to_string(rows) +
                                                 " k " + std::to_string(k));
                    raw_output[cell] = value;
                }
            }
        }
    }
    if (policy == lp::TensorActivationPolicy::by_rows && !candidate && !automatic_fp8 && !tiled_candidate) return;
    // Exercise the arithmetic order with cancellation and values that do not
    // lie on the BF16 or E4M3 grids. Reuse the same workspace across widths.
    std::uint32_t seed = 0xffc2472cU;
    for (auto& value : input) {
        seed = seed * 1664525U + 1013904223U;
        value = static_cast<float>(static_cast<int>(seed >> 14U) - 131072) / 131072.0F;
    }
    gpu::copy(x.data(), input.data(), input.size() * sizeof(float), gpu::host_to_device, stream);
    const bool width_banded = automatic_fp8 && !native;
    const auto reference_index = [width_banded](unsigned rows) {
        return width_banded && rows <= lp::kTensorW8A16MaxRows ? 1U : 0U;
    };
    std::array<std::vector<float>, 2U> references;
    // Register-B serves every height in chunks of 64: a 65-row call must replay the same row bits (a served round's
    // height depends on request timing, so a height-dependent operand makes two identical runs differ).
    std::vector<unsigned> replay_rows{64U, 16U, 1U, 32U, 8U, 32U, 64U, 1U};
    if (register_b && m >= 65U) replay_rows.insert(replay_rows.begin(), 65U);  // the reference holds all 65 rows
    for (const auto rows : replay_rows) {
        gpu::check(image->project(x.data(), rows, y.data(), pitch, lp::TensorEpilogue::raw, work, stream),
                   "run attention projection width replay");
        gpu::copy(output.data(), y.data(), std::size_t{rows} * pitch * sizeof(float), gpu::device_to_host, stream);
        gpu::synchronize(stream);
        auto& reference_rows = references[reference_index(rows)];
        if (reference_rows.empty()) {
            reference_rows = output;
            continue;
        }
        for (unsigned row = 0U; row < rows; ++row) {
            const auto offset = static_cast<std::ptrdiff_t>(row) * pitch;
            const auto reference = reference_rows.begin() + offset;
            if (!std::equal(reference, reference + n, output.begin() + offset, [](float a, float b) {
                return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
            })) throw std::runtime_error("attention projection replay changed bits with M");
        }
    }
    if (register_b && m >= 65U) {
        // Row 64 of the 65-row call (its 1-row tail chunk) equals the same activation projected alone.
        gpu::check(image->project(x.data() + std::size_t{64U} * k, 1U, y.data(), pitch, lp::TensorEpilogue::raw, work,
                                  stream), "project register-B tail row alone");
        gpu::copy(output.data(), y.data(), n * sizeof(float), gpu::device_to_host, stream);
        gpu::synchronize(stream);
        const auto tail = references[0].begin() + static_cast<std::ptrdiff_t>(64U) * pitch;
        if (!std::equal(tail, tail + n, output.begin(), [](float a, float b) {
            return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
        })) throw std::runtime_error("register-B tail row changed bits with its call height");
    }
    if (fixed_bf16) {
        for (const auto row : {7U, 16U, 31U, 32U, 63U}) {
            gpu::check(image->project(x.data() + std::size_t{row} * k, 1U, y.data(), pitch,
                                      lp::TensorEpilogue::raw, work, stream), "project the same activation alone");
            gpu::copy(output.data(), y.data(), n * sizeof(float), gpu::device_to_host, stream);
            gpu::synchronize(stream);
            const auto first = references[0].begin() + static_cast<std::ptrdiff_t>(row) * pitch;
            if (!std::equal(first, first + n, output.begin(), [](float a, float b) {
                return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
            })) throw std::runtime_error("fixed CUDA A16 changed bits with row position");
        }
    }

    if (fixed_int8) {
        if (shape.activations != 0U || shape.partials != 0U || shape.a8_scales != lp::kTensorW8A8MaxRows ||
            image->activation(1U) != lp::TensorActivation::int8_row)
            throw std::runtime_error("fixed W8A8 must use the same narrow-only workspace at every width");
        for (const auto epilogue : {lp::TensorEpilogue::raw, lp::TensorEpilogue::bf16_softcap}) {
            gpu::check(image->project(x.data(), m, y.data(), pitch, epilogue, work, stream, cap),
                       "run fixed W8A8 across tiles and chunk tail");
            gpu::copy(output.data(), y.data(), output.size() * sizeof(float), gpu::device_to_host, stream);
            gpu::synchronize(stream);
            for (const auto row : {0U, 15U, 16U, 31U, 32U, 63U, 64U, m - 2U, m - 1U}) {
                gpu::check(image->project(x.data() + std::size_t{row} * k, 1U, y.data(), n,
                                          epilogue, work, stream, cap), "run fixed W8A8 singleton head");
                gpu::copy(raw_output.data(), y.data(), n * sizeof(float), gpu::device_to_host, stream);
                gpu::synchronize(stream);
                if (std::memcmp(output.data() + std::size_t{row} * pitch, raw_output.data(), n * sizeof(float)) != 0)
                    throw std::runtime_error("fixed W8A8 changed bits between singleton and co-batched head rows");
            }
        }
        return;
    }

    constexpr unsigned batch_rows = 8U;
#if defined(__HIPCC__)
    const unsigned group_rows = tiled ? lp::kTensorProjectionMaxRows : batch_rows;
#else
    const unsigned group_rows = group_attention_rows ||
            (format == lp::TensorWeight::e4m3_row && schedule == lp::TensorSchedule::attention)
        ? lp::kTensorProjectionMaxRows : batch_rows;
#endif
    const unsigned other_outputs = other_image->outputs();
    const gpu::Buffer<float> other(std::size_t{group_rows} * other_outputs);
    const auto matrix = image->matrix();
    const std::array<core::ResidentRowProjection, 2U> projections{{
        {matrix, n, y.data()}, {other_image->matrix(), other_outputs, other.data()}}};
    const auto forward = [&](unsigned rows) {
        gpu::check(rp::dispatch<2U>(x.data(), k, rows, projections,
            [&](const weight::ResidentMatrixView& view) {
                return view.bytes.data() == matrix.bytes.data() ? image.get() : other_image;
            }, work, stream,
            [](std::span<const core::Bf16RowProjection>) { return core::row_transforms::invalid; }),
            "run grouped attention projection");
    };
    std::vector<float> second(std::size_t{group_rows} * other_outputs);
    const auto check_group = [&](unsigned rows) {
        gpu::copy(output.data(), y.data(), std::size_t{rows} * n * sizeof(float), gpu::device_to_host, stream);
        gpu::copy(second.data(), other.data(), std::size_t{rows} * other_outputs * sizeof(float),
                  gpu::device_to_host, stream);
        gpu::synchronize(stream);
        const auto same_bits = [](float a, float b) {
            return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
        };
        for (unsigned row = 0U; row < rows; ++row) {
            const auto reference = references[reference_index(rows)].begin() + static_cast<std::ptrdiff_t>(row) * pitch;
            if (!std::equal(reference, reference + n, output.begin() + static_cast<std::ptrdiff_t>(row) * n, same_bits) ||
                !std::equal(reference, reference + other_outputs,
                            second.begin() + static_cast<std::ptrdiff_t>(row) * other_outputs, same_bits))
                throw std::runtime_error("grouped projection changed bits from independent replay");
        }
    };
    const auto check_graph = [&](unsigned rows) {
        const auto project = [&] { forward(rows); };
        project();
        check_group(rows);
        gpu::BasicStepGraph<> graph;
        for (unsigned replay = 0U; replay < 2U; ++replay) {
            gpu::clear(y.data(), std::size_t{rows} * n * sizeof(float), stream);
            gpu::clear(other.data(), std::size_t{rows} * other_outputs * sizeof(float), stream);
            if (!graph.try_launch_resident(stream, rows, project, group_rows))
                throw std::runtime_error("could not capture grouped attention projections rows=" + std::to_string(rows));
            check_group(rows);
        }
        if (graph.instantiations() != 1U || graph.submissions().launches != 2U || graph.submissions().nodes == 0U)
            throw std::runtime_error("grouped attention graph did not replay");
    };
    check_graph(batch_rows);
#if defined(__HIPCC__)
    if (register_b) {
        // A lone member (the group launch declines below two images) keeps its bound register-B kernel: the same
        // bits as the independent Image::project replay, not the tile body.
        gpu::clear(y.data(), std::size_t{batch_rows} * n * sizeof(float), stream);
        gpu::check(rp::dispatch<1U>(x.data(), k, batch_rows, std::span(projections).first(1U),
            [&](const weight::ResidentMatrixView&) { return image.get(); }, work, stream,
            [](std::span<const core::Bf16RowProjection>) { return core::row_transforms::invalid; }),
            "run lone register-B projection");
        gpu::copy(output.data(), y.data(), std::size_t{batch_rows} * n * sizeof(float), gpu::device_to_host, stream);
        gpu::synchronize(stream);
        for (unsigned row = 0U; row < batch_rows; ++row) {
            const auto reference =
                references[reference_index(batch_rows)].begin() + static_cast<std::ptrdiff_t>(row) * pitch;
            if (!std::equal(reference, reference + n, output.begin() + static_cast<std::ptrdiff_t>(row) * n,
                    [](float a, float b) { return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b); }))
                throw std::runtime_error("lone register-B projection left the bound kernel");
        }
    }
    if (tiled) {
        for (const unsigned rows : {17U, 32U, 33U, 64U}) {
            const auto status = rp::Image::project_group(x.data(), 0U, rows, images, projections,
                lp::TensorEpilogue::raw, work, stream, rows);
            if (!status) throw std::runtime_error("tiled W6 wide group declined");
            gpu::check(*status, "run tiled W6 wide group");
            check_group(rows);
        }
    }
#else
    if (group_rows > batch_rows)
        for (const unsigned rows : {17U, 32U, 33U, 64U}) check_graph(rows);
#endif
}

#if !defined(__HIPCC__)
// DFlash drafter q/k/v and gate/up: the CTA-local INT8 group launch must give
// the bits of each member's own staged launch, at every live row count.
inline void local_group_fixture(device::native::Stream stream) {
    namespace lp = lowprec;
    namespace rp = lp::resident_projection;
    namespace gpu = device::native;
    constexpr unsigned k = 2304U, max_rows = 64U;
    constexpr std::array<unsigned, 3U> outputs{136U, 40U, 41U};
    auto device = rp::Device::current();
    if (!lp::tensor_projection_capability(lp::TensorWeight::int8_row, device.caps, k)) return;
    device.units = 8U;  // the smallest member then still owns several tiles; split-K stays bound
    std::array<std::unique_ptr<rp::Image>, 3U> images;
    rp::WorkspaceShape shape;
    for (std::size_t i = 0U; i < outputs.size(); ++i) {
        std::vector<weight::Byte> source(std::size_t{outputs[i]} * k * sizeof(std::uint16_t));
        for (std::size_t c = 0U; c < source.size() / sizeof(std::uint16_t); ++c) {
            const auto code = static_cast<int>((c * 13U + c / k * 29U + i * 7U) % 251U) - 125;
            const float scale = 96.0F + 32.0F * static_cast<float>(i);
            const auto bits = weight::scalar_float::bf16_encode(static_cast<float>(code) / scale);
            source[2U * c] = static_cast<weight::Byte>(bits & 0xffU);
            source[2U * c + 1U] = static_cast<weight::Byte>(bits >> 8U);
        }
        const weight::Slice slice{weight::memory_source(source), {0U, source.size()}};
        images[i] = rp::Image::load(lp::TensorWeight::int8_row, device, slice, outputs[i], k, stream, false,
            lp::TensorSchedule::incumbent, std::nullopt, false, lp::TensorActivationPolicy::by_rows, false, true);
        images[i]->include_workspace(shape, max_rows);
    }
    if (images[0]->splits(1U) <= 1U) throw std::runtime_error("local group fixture did not bind split-K");
    rp::Workspace work(shape);
    std::vector<float> input(std::size_t{max_rows} * k);
    for (std::size_t c = 0U; c < input.size(); ++c)
        input[c] = static_cast<float>(static_cast<int>((c * 2654435761U) % 2001U) - 1000) / 777.0F;
    const gpu::Buffer<float> x(input.size());
    std::array<gpu::Buffer<float>, 3U> group{gpu::Buffer<float>(std::size_t{max_rows} * outputs[0]),
        gpu::Buffer<float>(std::size_t{max_rows} * outputs[1]), gpu::Buffer<float>(std::size_t{max_rows} * outputs[2])};
    std::array<gpu::Buffer<float>, 3U> alone{gpu::Buffer<float>(std::size_t{max_rows} * outputs[0]),
        gpu::Buffer<float>(std::size_t{max_rows} * outputs[1]), gpu::Buffer<float>(std::size_t{max_rows} * outputs[2])};
    gpu::copy(x.data(), input.data(), input.size() * sizeof(float), gpu::host_to_device, stream);
    const std::array<const rp::Image*, 3U> members{images[0].get(), images[1].get(), images[2].get()};
    for (const auto epilogue : {lp::TensorEpilogue::raw, lp::TensorEpilogue::bf16}) {
        for (const unsigned rows : {1U, 7U, 16U, 17U, 33U, 64U}) {
            std::array<core::ResidentRowProjection, 3U> projections{};
            for (std::size_t i = 0U; i < outputs.size(); ++i) {
                projections[i] = {images[i]->matrix(), outputs[i], group[i].data()};
                gpu::clear(group[i].data(), std::size_t{max_rows} * outputs[i] * sizeof(float), stream);
                gpu::clear(alone[i].data(), std::size_t{max_rows} * outputs[i] * sizeof(float), stream);
                gpu::check(images[i]->project(x.data(), rows, alone[i].data(), outputs[i], epilogue, work, stream),
                           "run staged INT8 projection");
            }
            const auto status = rp::Image::project_group(x.data(), 0U, rows, members, projections, epilogue, work,
                                                         stream, rows);
            if (!status) throw std::runtime_error("INT8 local group refused rows=" + std::to_string(rows));
            gpu::check(*status, "run INT8 local group");
            for (std::size_t i = 0U; i < outputs.size(); ++i) {
                const auto cells = std::size_t{rows} * outputs[i];
                std::vector<float> a(cells), b(cells);
                gpu::copy(a.data(), group[i].data(), cells * sizeof(float), gpu::device_to_host, stream);
                gpu::copy(b.data(), alone[i].data(), cells * sizeof(float), gpu::device_to_host, stream);
                gpu::synchronize(stream);
                if (std::memcmp(a.data(), b.data(), cells * sizeof(float)) != 0)
                    throw std::runtime_error("INT8 local group changed bits rows=" + std::to_string(rows));
            }
        }
    }
}
#endif

inline void resident_projection_composition_fixture(device::native::Stream stream) {
    namespace lp = lowprec;
    namespace rp = lp::resident_projection;
    namespace gpu = device::native;
    constexpr unsigned width = 1024U, head_outputs = 2305U, head_pitch = 2308U, max_rows = 32U;
    constexpr float canary = -999.0F, softcap = 4.0F;
    auto device = rp::Device::current();
    if (!lp::tensor_projection_capability(lp::TensorWeight::int8_row, device.caps, width) ||
        !lp::tensor_projection_capability(lp::TensorWeight::e4m3_row, device.caps, width))
        return;
    device.units = 128U; // Force both plans to reserve Split-K independently of the test GPU's SM/CU count.
    const auto load = [&](lp::TensorWeight format, unsigned outputs, lp::TensorSchedule schedule, bool activation8) {
        std::vector<weight::Byte> source(std::size_t{outputs} * width * sizeof(std::uint16_t));
        for (std::size_t i = 0; i < source.size() / sizeof(std::uint16_t); ++i) {
            const auto code = static_cast<int>((i * 13U + i / width * 29U) % 37U) - 18;
            const auto bits = weight::scalar_float::bf16_encode(static_cast<float>(code) / 64.0F);
            source[2U * i] = static_cast<weight::Byte>(bits & 0xffU);
            source[2U * i + 1U] = static_cast<weight::Byte>(bits >> 8U);
        }
        return rp::Image::load(format, device, {weight::memory_source(source), {0U, source.size()}},
                               outputs, width, stream, activation8, schedule);
    };
    const auto head = load(lp::TensorWeight::int8_row, head_outputs, lp::TensorSchedule::incumbent, true);
    const auto attention = load(lp::TensorWeight::e4m3_row, width, lp::TensorSchedule::attention, false);
    std::vector<float> input(std::size_t{max_rows} * width);
    for (std::size_t i = 0; i < input.size(); ++i)
        input[i] = static_cast<float>(static_cast<int>((i * 11U + i / width * 17U) % 53U) - 26) / 29.0F;
    const gpu::Buffer<float> x(input.size()), attention_y(input.size()), head_x(input.size()), head_y(max_rows * head_pitch);
    gpu::copy(x.data(), input.data(), input.size() * sizeof(float), gpu::host_to_device, stream);

    // At M16, a head with four staged rows has to split M even though the
    // attention is allowed to stage all 16. The merged arena used 16 for
    // the head and its Split-K enqueue exceeded the reserved partials.
    for (const unsigned reserved_head_rows : {4U, max_rows}) {
        rp::TargetWorkspaceShapes shapes;
        head->include_workspace(shapes.head, reserved_head_rows);
        attention->include_workspace(shapes.attention, lp::kTensorW8A16MaxRows);
        rp::Workspace solo_head(shapes.head), solo_attention(shapes.attention);
        rp::TargetWorkspaces both(shapes);
        if (head->chunk_rows(lp::TensorActivation::bf16, both.head) !=
            head->chunk_rows(lp::TensorActivation::bf16, solo_head))
            throw std::runtime_error("attention changed the live head chunk width");
        if (reserved_head_rows == 4U) {
            auto merged = shapes.head;
            attention->include_workspace(merged, lp::kTensorW8A16MaxRows);
            rp::Workspace legacy(merged);
            if (head->project(x.data(), 16U, head_y.data(), head_pitch, lp::TensorEpilogue::bf16_softcap,
                              legacy, stream, softcap) != core::row_transforms::invalid)
                throw std::runtime_error("legacy head chunk unexpectedly fit the combined Split-K workspace");
            gpu::synchronize(stream);
        }
        const auto append_attention = [&](unsigned rows, rp::Workspace& work) {
            gpu::check(attention->project(x.data(), rows, attention_y.data(), width,
                lp::TensorEpilogue::raw, work, stream), "project resident attention");
        };
        const auto append_head = [&](unsigned attention_rows, unsigned score_rows, rp::Workspace& work) {
            // Some score rows come from the narrow attention pass. Supply
            // the other rows up front as if they were scored in a separate pass.
            const auto attention_bytes = std::size_t{attention_rows} * width * sizeof(float);
            gpu::copy(head_x.data(), attention_y.data(), attention_bytes, gpu::device_to_device, stream);
            const auto tail = std::size_t{attention_rows} * width;
            gpu::copy(head_x.data() + tail, x.data() + tail, std::size_t{score_rows - attention_rows} * width * sizeof(float),
                      gpu::device_to_device, stream);
            const auto epilogue = score_rows == 17U ? lp::TensorEpilogue::raw : lp::TensorEpilogue::bf16_softcap;
            gpu::check(head->project(head_x.data(), score_rows, head_y.data(), head_pitch,
                epilogue, work, stream, softcap), "project resident head");
        };
        const auto fill = [&](const auto& buffer) {
            const std::vector<float> initial(buffer.span().size(), canary);
            gpu::copy(buffer.data(), initial.data(), initial.size() * sizeof(float), gpu::host_to_device, stream);
            gpu::synchronize(stream);
        };
        const auto read = [&](const auto& buffer) {
            std::vector<std::uint32_t> bits(buffer.span().size());
            gpu::copy(bits.data(), buffer.data(), bits.size() * sizeof(float), gpu::device_to_host, stream);
            gpu::synchronize(stream);
            return bits;
        };
        const auto validate = [&](const auto& bits, unsigned rows, unsigned pitch, unsigned outputs) {
            for (unsigned row = 0; row < max_rows; ++row)
                for (unsigned col = 0; col < pitch; ++col) {
                    const auto value = std::bit_cast<float>(bits[std::size_t{row} * pitch + col]);
                    const bool live = row < rows && col < outputs;
                    const bool valid = live ? std::isfinite(value) && value != canary : value == canary;
                    if (!valid)
                        throw std::runtime_error("invalid live projection or padding overwrite");
                }
        };
        for (const unsigned attention_rows : {8U, 9U, 16U}) {
            const unsigned score_rows = reserved_head_rows == 4U ? 16U : attention_rows == 8U ? 17U : max_rows;
            fill(attention_y);
            append_attention(attention_rows, solo_attention);
            const auto attention_reference = read(attention_y);
            validate(attention_reference, attention_rows, width, width);
            fill(head_y);
            append_head(attention_rows, score_rows, solo_head);
            const auto head_reference = read(head_y);
            validate(head_reference, score_rows, head_pitch, head_outputs);

            fill(attention_y);
            fill(head_y);
            const auto composed = [&] {
                append_attention(attention_rows, both.attention);
                append_head(attention_rows, score_rows, both.head);
            };
            const auto compare = [&] {
                if (read(attention_y) != attention_reference || read(head_y) != head_reference)
                    throw std::runtime_error("co-resident W8 head and attention differ from standalone projections");
            };
            composed();
            compare();
            gpu::BasicStepGraph<> graph;
            for (unsigned replay = 0U; replay < 2U; ++replay) {
                fill(attention_y);
                fill(head_y);
                if (!graph.try_launch_resident(stream, attention_rows, composed, max_rows))
                    throw std::runtime_error("could not capture co-resident W8 projections");
                compare();
            }
        }
    }
}

inline void projection_bench(std::string_view order, device::native::Stream stream, bool row_w8 = false) {
    namespace lp = lowprec;
    namespace rp = lp::resident_projection;
    namespace gpu = device::native;
    const bool smoke = order == "smoke";
    if (!smoke && order != "ab" && order != "ba")
        throw std::invalid_argument("--projection-bench expects smoke|ab|ba");

    struct Projection {
        unsigned inputs, outputs;
        lp::TensorWeight format;
        std::string_view name;
    };
    constexpr Projection projections[]{
        {2304U, 3072U, lp::TensorWeight::e4m3_row, "e4m3"},
        {3072U, 2304U, lp::TensorWeight::e4m3_row, "e4m3"},
        {3072U, 2304U, lp::TensorWeight::w6_group32, "w6"},
    };
    const auto device_caps = rp::Device::current();
    const unsigned banks = smoke ? 1U : 20U;
    const unsigned max_rows = smoke ? 1U : 64U;
    for (const auto& [inputs, outputs, format, name] : projections) {
        if (row_w8 && format != lp::TensorWeight::e4m3_row) continue;
        const auto cells = std::size_t{inputs} * outputs;
        const gpu::Buffer<std::uint16_t> bf16(cells * banks);
        const gpu::Buffer<float> x(std::size_t{max_rows} * inputs), y(std::size_t{max_rows} * outputs);
        std::vector<std::uint16_t> weights(cells);
        std::vector<float> activation(x.span().size());
        std::uint32_t seed = 0xffc2472cU;
        const auto value = [&] {
            seed = seed * 1664525U + 1013904223U;
            return static_cast<float>(static_cast<int>(seed >> 24U) - 128) / 128.0F;
        };
        for (auto& sample : activation) sample = value();
        gpu::copy(x.data(), activation.data(), activation.size() * sizeof(float), gpu::host_to_device, stream);

        rp::WorkspaceShape shape;
        std::vector<std::unique_ptr<rp::Image>> packed;
        const auto schedule = format == lp::TensorWeight::w6_group32 ? lp::TensorSchedule::w6_attention_output
                                                                    : lp::TensorSchedule::attention;
        for (unsigned bank = 0; bank < banks; ++bank) {
            for (auto& sample : weights) sample = weight::scalar_float::bf16_encode(value());
            const auto bytes = std::as_bytes(std::span<const std::uint16_t>(weights));
            gpu::copy(bf16.data() + bank * cells, weights.data(), bytes.size(), gpu::host_to_device, stream);
            const weight::Slice source{weight::memory_source(bytes), {0U, bytes.size()}};
            packed.push_back(rp::Image::load(format, device_caps, source, outputs, inputs, stream,
                                            false, schedule, std::nullopt, !row_w8));
            packed.back()->include_workspace(shape, max_rows);
            gpu::synchronize(stream);
        }
        rp::Workspace workspace(shape);
        for (const unsigned rows : {1U, 8U, 16U, 17U, 32U, 64U}) {
            if (rows > max_rows) break;
            if (!row_w8 && (rows == 16U || rows == 17U)) continue;
            for (const bool candidate : {order == "ba", order != "ba"}) {
                const auto enqueue = [&](unsigned bank) {
                    if (candidate) {
                        gpu::check(packed[bank]->project(x.data(), rows, y.data(), outputs, lp::TensorEpilogue::raw,
                                                         workspace, stream), "project packed weights");
                        return;
                    }
                    const core::Bf16RowProjection projection{bf16.data() + bank * cells, outputs, y.data()};
#if defined(__HIPCC__)
                    gpu::check(core::fma_rows::enqueue_bf16_rows(x.data(), inputs, rows, {&projection, 1U}, outputs,
                                                                stream), "project BF16 weights");
#else
                    gpu::check(cuda_core::enqueue_bf16_dense_rows(x.data(), inputs, rows, {&projection, 1U}, stream,
                        cuda_core::DenseArith::mma3, nullptr, nullptr, core::Bf16Operand::fp32, nullptr,
                        serve::ResidentDenseRows::packed), "project BF16 weights");
#endif
                };
                const auto sweep = [&] {
                    for (unsigned bank = 0; bank < banks; ++bank) enqueue(bank);
                    gpu::synchronize(stream);
                };
                gpu::clear(y.data(), y.span().size_bytes(), stream);
                sweep();
                if (smoke) {
                    std::vector<float> result(outputs);
                    gpu::copy(result.data(), y.data(), result.size() * sizeof(float), gpu::device_to_host, stream);
                    gpu::synchronize(stream);
                    if (!std::all_of(result.begin(), result.end(), [](float v) { return std::isfinite(v); }) ||
                        std::none_of(result.begin(), result.end(), [](float v) { return v != 0.0F; }))
                        throw std::runtime_error("projection bench did not produce finite nonzero output");
                    continue;
                }
                const auto start = std::chrono::steady_clock::now();
                sweep();
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() /
                                  static_cast<double>(banks);
                std::printf("PROJECTION_BENCH format=%.*s k=%u n=%u rows=%u arm=%s us=%.2f\n", static_cast<int>(name.size()),
                            name.data(), inputs, outputs, rows, candidate ? "packed" : "bf16", us);
            }
        }
    }
    std::printf("PROJECTION_BENCH %s PASS\n", smoke ? "SMOKE" : order == "ab" ? "AB" : "BA");
}

inline void packed_head_fixture(lowprec::TensorWeight format, device::native::Stream stream, bool bench,
                                bool activation8 = false) {
    namespace lp = lowprec;
    namespace rp = lp::resident_projection;
    namespace gpu = device::native;
    namespace plan = core::screened_head_plan;
#if defined(__HIPCC__)
    using Screen = core::hip_screened_head::ResidentScreen;
#else
    using Screen = cuda::core::head_screened::ResidentScreen;
#endif
    constexpr unsigned max_lanes = 64U;
    constexpr float cap = 30.0F;
    const unsigned vocabulary = bench ? 200058U : plan::kCapacity + 1U;
    const unsigned width = bench ? 2304U : 256U;
    const auto pitch = static_cast<unsigned>(head::logit_row_pitch(vocabulary));
    const auto image = [&] {
        std::vector<std::uint16_t> source(std::size_t{vocabulary} * width);
        for (unsigned row = 0U; row < vocabulary; ++row) {
            auto* weights = source.data() + std::size_t{row} * width;
            if (row == 3U || row == 7U || row == 17U) {
                weights[width - 1U] = weight::scalar_float::bf16_encode(row == 17U ? -1.0F : 1.0F);
            } else if (bench) {
                for (unsigned k = 0U; k < width - 1U; ++k) {
                    const auto h = (row * 1597334677U) ^ (k * 3812015801U);
                    const int code = static_cast<int>((h ^ (h >> 16U)) % 15U) - 7;
                    weights[k] = weight::scalar_float::bf16_encode(static_cast<float>(code) / 4096.0F);
                }
            }
        }
        const auto bytes = std::as_bytes(std::span<const std::uint16_t>(source));
        const weight::Slice slice{weight::memory_source(bytes), {0U, bytes.size()}};
        return rp::Image::load(format, rp::Device::current(), slice, vocabulary, width, stream, activation8,
            format == lp::TensorWeight::w6_group32 ? lp::TensorSchedule::w6_decode : lp::TensorSchedule::incumbent);
    }();
    const Screen screen(serve::packed_candidate_rows(image->matrix(), format), vocabulary, width, cap, stream, max_lanes);
    if (!screen.usable()) throw std::runtime_error("packed head fixture did not build its screen");

    std::vector<float> input(std::size_t{max_lanes} * width);
    for (unsigned lane = 0U; lane < max_lanes; ++lane) {
        auto* row = input.data() + std::size_t{lane} * width;
        if (bench) {
            for (unsigned k = 0U; k < width - 1U; ++k)
                row[k] = (k % (lane + 2U) == 0U ? 1.0F : -1.0F) / 32.0F;
        }
        // In the small fixture lane 2 sends every row to the compactor,
        // overflowing its list and exercising full packed replay.
        row[width - 1U] = !bench && lane == 2U ? 0.0F : (lane % 2U == 0U ? 1.0F : -1.0F);
    }
    const gpu::Buffer<float> x(input.size()), y(std::size_t{max_lanes} * pitch);
    gpu::copy(x.data(), input.data(), input.size() * sizeof(float), gpu::host_to_device, stream);
    rp::WorkspaceShape shape;
    image->include_workspace(shape, max_lanes);
    rp::Workspace workspace(shape);
    core::ResidentGreedy full(max_lanes, vocabulary), screened(max_lanes, vocabulary);

    constexpr std::array fixture_widths{1U, 8U, 32U, max_lanes};
#if defined(__HIPCC__)
    std::array<unsigned, max_lanes> bench_widths;
    std::span<const unsigned> widths = fixture_widths;
    if (bench) {
        std::iota(bench_widths.begin(), bench_widths.end(), 1U);
        widths = bench_widths;
    }
    unsigned screen_win_prefix = 0U;
#else
    const auto& widths = fixture_widths;
#endif
    for (const unsigned lanes : widths) {
        const auto project = [&] {
            gpu::check(image->project(x.data(), lanes, y.data(), pitch, lp::TensorEpilogue::bf16_softcap,
                workspace, stream, cap), "run full packed head");
            full.enqueue_rows(y.span(), lanes, pitch, stream);
        };
        const auto shortlist = [&] {
#if defined(__HIPCC__)
            screened.enqueue_produced_rows(lanes, [&](HipGreedyRowsReply* replies) {
                return screen.enqueue_lanes(x.data(), lanes, width, replies, stream, true);
            });
#else
            // A failing enqueue names the host plan condition or the device stage (and the error already pending).
            cuda::core::head_screened::EnqueueFault fault{};
            screened.enqueue_produced_rows(lanes, [&](std::uint32_t* tokens) {
                const auto status = screen.enqueue(x.data(), cuda::core::head_argmax::EmitIndexOrNone{tokens}, stream,
                                                   lanes, width, &fault);
                if (status != cudaSuccess)
                    throw std::runtime_error("packed head screen lanes=" + std::to_string(lanes) + ": " +
                                             cuda::core::head_screened::describe(fault));
                return status;
            }, stream);
#endif
        };
#if !defined(__HIPCC__)
        if (bench) {
            const auto launch = screen.launch(x.data(), lanes, width);
            const std::string fault(plan::launch_fault_name(plan::launch_fault(launch)));
            std::printf("packed-head plan lanes=%u pass1_lanes=%u pass2_threads=%u fault=%s\n", lanes,
                launch.pass1_lanes, plan::pass2_grid(launch).block<dim3>().x, fault.c_str());
        }
#endif
        project();
        shortlist();
        gpu::synchronize(stream);
        for (unsigned lane = 0U; lane < lanes; ++lane) {
            const unsigned expected = !bench && lane == 2U ? 0U : (lane % 2U == 0U ? 3U : 17U);
            if (full.token(lane) != expected || screened.token(lane) != expected)
                throw std::runtime_error("packed head fixture disagrees on the selected row");
        }
        if (!bench) continue;
        const auto elapsed_us = [&](const auto& operation) {
#if defined(__HIPCC__)
            constexpr unsigned samples = 6U;
#else
            constexpr unsigned samples = 12U;
#endif
            const auto start = std::chrono::steady_clock::now();
            for (unsigned i = 0U; i < samples; ++i) operation();
            gpu::synchronize(stream);
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / samples;
        };
        const double a = elapsed_us(project);
        const double b = elapsed_us(shortlist);
        const double b2 = elapsed_us(shortlist);
        const double a2 = elapsed_us(project);
#if defined(__HIPCC__)
        if (lanes == screen_win_prefix + 1U && b < a && b2 < a2) ++screen_win_prefix;
#endif
        const auto name = image->matrix().storage.name;
        std::printf("packed-head %.*s lanes=%u full/screened/screened/full %.1f/%.1f/%.1f/%.1f us\n",
            static_cast<int>(name.size()), name.data(), lanes, a, b, b2, a2);
    }
#if defined(__HIPCC__)
    if (bench) std::printf("packed-head screen_win_prefix=%u max_lanes=%u\n", screen_win_prefix, max_lanes);
#endif
    std::puts("PACKED_HEAD PASS");
}

} // namespace strix::test
