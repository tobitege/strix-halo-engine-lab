// strix-hip-rot-lut-pack-bench: device qualification and timing of a rot-lut pack (strix/weight/rot_lut_pack.hpp)
// through the compiled launcher (strix/hip_rot_lut_launcher.hpp). No model: random input rows against the matrices
// of the pack.
//
//   strix-hip-rot-lut-pack-bench --pack PACK [--weights CHECKPOINT] [--tensor NAME]... [--check-rows N]
//                                [--iterations N] [--no-timing]
//   strix-hip-rot-lut-pack-bench --synthetic DIR
//
// --pack opens the pack with the rot-lut loader (checked container, identity labels, payload digests). With --weights
// the pack must be bound to that checkpoint (the checkpoint is hashed); without it the pack's own checkpoint line is
// taken and the JSON says "checkpoint_verified":false. --synthetic writes a pack of four random matrices (both
// widths, K = 256 / 512 / 2048, ragged row counts) into the new directory DIR and qualifies it: the launcher's
// fixture, with no checkpoint.
//
// Per matrix, on the first --check-rows outputs (default 512) and on the last 16:
//   input packs    device A8 codes / scales and FP16 rows == the host reference, bit for bit;
//   row decode     rows_valu at M = 1, 2, 3, 4 == the host reference, bit for bit;
//   batch decode   tile_iu8 at M = 96 (two workgroups along the rows) == the host reference and == itself at M = 1, 2,
//                  3, 4, 5, 16, 17, 33, 48, 64, 65 (every number of input tiles per workgroup), bit for bit;
//                  `integer` takes the lane schedule up to kLaneScheduleRows rows and the tensor schedule above;
//   prefill        tile_f16 at M = 96 within (K + 4) 2^-24 of the absolute sum of the double reference.
// Then, unless --no-timing, the whole matrix is timed: rows_valu M = 1, 3 and 4, tile_iu8 M = 4, 16, 32, 48, 64 and
// 128, tile_f16 M = 16, 32, 64 and 128 (the row counts on both sides of each schedule crossover), best and median of
// --iterations launches (default 20) after one discarded launch, device-synchronised.
// These are no-model kernel times of one matrix on the device this runs on: state the device, its power state and
// the kernel with them. One JSON line per matrix, one for the pack. Exit 0 = every check passed, 1 = a check failed,
// 77 = no HIP device. On a device without the tensor schedules their launchers must refuse; the lines say "skipped".
#include "strix/hip_check.hpp"
#include "strix/hip_rot_lut_launcher.hpp"

#include "core/iu4r.hpp"
#include "strix/weight/pack_source.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace wei = strix::weight;
namespace rl = strix::weight::rot_lut;
namespace dev = strix::hip_rot_lut;
using strix::hip_check;

constexpr unsigned kIntegerRows = 64U, kBatchRows = 96U, kF16Rows = 96U, kTimedF16Rows = 128U;

struct Options {
    std::string pack, weights, synthetic;
    std::vector<std::string> tensors;
    unsigned check_rows = 512U, iterations = 20U;
    bool timing = true;
};

// A device buffer with a host mirror.
template <class T>
struct Mirror {
    std::vector<T> host;
    T* device = nullptr;
    explicit Mirror(std::size_t n) : host(n) { hip_check(hipMalloc(&device, std::max<std::size_t>(1U, n) * sizeof(T)), "hipMalloc"); }
    Mirror(const Mirror&) = delete;
    Mirror& operator=(const Mirror&) = delete;
    ~Mirror() {
        if (device) (void)hipFree(device);
    }
    void up() { hip_check(hipMemcpy(device, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice), "upload"); }
    void down() { hip_check(hipMemcpy(host.data(), device, host.size() * sizeof(T), hipMemcpyDeviceToHost), "download"); }
};

bool same_bits(float a, float b) { return std::memcmp(&a, &b, sizeof(float)) == 0; }

std::string json(std::string_view s) {
    std::string out;
    for (const char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(static_cast<unsigned char>(c) < 32U ? ' ' : c);
    }
    return out;
}

struct Verdict {
    bool pack = true, rows = true, tile = true, ragged = true, dispatch = true, f16 = true, refusal = true;
    double f16_worst = 0.0;
    [[nodiscard]] bool all() const { return pack && rows && tile && ragged && dispatch && f16 && refusal; }
};

// The checks of one row window [first, first + count) of the matrix against the host references.
template <unsigned Bits>
void check_window(const rl::Image<Bits>& image, const dev::MatrixView& whole, std::uint32_t first, std::uint32_t count,
                  const rl::ActivationPack& reference_pack, const std::vector<std::uint16_t>& reference_f16,
                  const std::uint32_t* codes, const float* scales, const std::uint16_t* input16, bool tensor, Verdict& v) {
    const dev::MatrixView view = whole.window(first, count);
    const unsigned width = whole.columns, blocks = width / rl::kTile;
    if (view.rows != count) {
        v.dispatch = false;
        return;
    }
    Mirror<float> out(std::size_t{std::max(kF16Rows, kBatchRows)} * count), other(std::size_t{kBatchRows} * count);
    // Host statement of the integer identity for the window.
    std::vector<float> reference(std::size_t{kBatchRows} * count);
    for (std::size_t m0 = 0; m0 < kBatchRows; m0 += 16U)
        for (std::size_t n0 = 0; n0 < count; n0 += 16U) {
            float tile[256];
            rl::reference_tile16(image, first + n0, reference_pack, m0, tile);
            for (std::size_t m = m0; m < m0 + 16U; ++m)
                for (std::size_t n = n0; n < std::min<std::size_t>(count, n0 + 16U); ++n)
                    reference[m * count + n] = tile[(m - m0) * 16U + (n - n0)];
        }
    // Row decode: M = 1 .. 4 on consecutive input rows.
    for (unsigned rows = 1U; rows <= dev::kMaxRowsValu; ++rows) {
        for (unsigned at = 0; at + rows <= kIntegerRows; at += rows)
            hip_check(dev::rows_valu(view, codes + std::size_t{at} * (width / 4U), scales + std::size_t{at} * blocks, rows,
                                     out.device + std::size_t{at} * count, nullptr),
                      "rows_valu");
        hip_check(hipDeviceSynchronize(), "sync");
        out.down();
        const std::size_t covered = std::size_t{kIntegerRows / rows * rows} * count;
        for (std::size_t i = 0; v.rows && i < covered; ++i) v.rows = same_bits(out.host[i], reference[i]);
    }
    // 5 rows must be refused by rows_valu, and a row count beyond the grid by tile_iu8.
    v.dispatch = v.dispatch && dev::rows_valu(view, codes, scales, 5U, out.device, nullptr) == hipErrorInvalidValue &&
                 dev::tile_iu8(view, codes, scales, dev::kMaxRowsInteger + 1U, out.device, nullptr) == hipErrorInvalidValue &&
                 dev::integer(view, codes, scales, 0U, out.device, nullptr) == hipErrorInvalidValue;
    if (!tensor) {
        v.refusal = v.refusal && dev::tile_iu8(view, codes, scales, kIntegerRows, out.device, nullptr) == hipErrorNotSupported &&
                    dev::tile_f16(view, input16, kF16Rows, out.device, nullptr) == hipErrorNotSupported;
        return;
    }
    // Batch decode.
    hip_check(dev::tile_iu8(view, codes, scales, kBatchRows, other.device, nullptr), "tile_iu8");
    hip_check(hipDeviceSynchronize(), "sync");
    other.down();
    for (std::size_t i = 0; v.tile && i < reference.size(); ++i) v.tile = same_bits(other.host[i], reference[i]);
    for (const unsigned rows : {1U, 2U, 3U, 4U, 5U, 16U, 17U, 33U, 48U, 64U, 65U}) {
        hip_check(dev::tile_iu8(view, codes, scales, rows, out.device, nullptr), "tile_iu8 ragged");
        hip_check(hipDeviceSynchronize(), "sync");
        out.down();
        v.ragged = v.ragged && std::memcmp(out.host.data(), other.host.data(), std::size_t{rows} * count * sizeof(float)) == 0;
    }
    // `integer` on both sides of its crossover, and with the crossover moved by the caller: the same bits.
    for (const unsigned lane_rows : {dev::kLaneScheduleRows, dev::kMaxRowsValu, 0U})
        for (const unsigned rows : {dev::kLaneScheduleRows, dev::kMaxRowsValu, dev::kMaxRowsValu + 1U}) {
            hip_check(dev::integer(view, codes, scales, rows, out.device, nullptr, lane_rows), "integer");
            hip_check(hipDeviceSynchronize(), "sync");
            out.down();
            v.dispatch = v.dispatch && std::memcmp(out.host.data(), other.host.data(), std::size_t{rows} * count * sizeof(float)) == 0;
        }
    // Prefill.
    hip_check(dev::tile_f16(view, input16, kF16Rows, out.device, nullptr), "tile_f16");
    hip_check(hipDeviceSynchronize(), "sync");
    out.down();
    const auto lut = rl::fp16_lut(image.header);
    for (std::size_t m = 0; m < kF16Rows; ++m)
        for (std::size_t n = 0; n < count; ++n) {
            const std::size_t row = first + n;
            double magnitude = 0.0;
            for (std::size_t j = 0; j < width; ++j)
                magnitude += std::fabs(static_cast<double>(wei::ieee_half::decode(lut[(image.tier(row, j) << Bits) | image.code(row, j)])) *
                                       static_cast<double>(wei::ieee_half::decode(reference_f16[m * width + j])));
            magnitude *= std::fabs(static_cast<double>(image.row_scale[row]));
            const double expected = rl::reference_dot_fp16(image, row, reference_f16.data() + m * width);
            const double error = std::fabs(static_cast<double>(out.host[m * count + n]) - expected) / (magnitude + 1e-30);
            v.f16_worst = std::max(v.f16_worst, error);
            // Exact FP16 products summed in FP32 in any order, then one scale product.
            v.f16 = v.f16 && error <= static_cast<double>(width + 4U) * 0x1p-24;
        }
}

struct Timing {
    double best_ms = 0.0, median_ms = 0.0;
};

template <class Launch>
Timing time_launch(unsigned iterations, const Launch& launch) {
    hip_check(launch(), "timed launch");
    hip_check(hipDeviceSynchronize(), "sync");
    std::vector<double> ms;
    for (unsigned i = 0; i < iterations; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        hip_check(launch(), "timed launch");
        hip_check(hipDeviceSynchronize(), "sync");
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    return {ms.front(), ms[ms.size() / 2U]};
}

template <unsigned Bits>
bool qualify(const rl::PackMatrix& matrix, const Options& options, bool tensor) {
    const auto image = matrix.template image<Bits>();
    const unsigned width = matrix.columns, blocks = width / rl::kTile;
    const unsigned input_rows = std::max(kF16Rows, kTimedF16Rows);
    auto device = dev::DeviceMatrix::upload(matrix);
    const dev::MatrixView& view = device.view();

    // Input rows: fixed by the matrix name, so a re-run repeats the same rows.
    std::seed_seq seed(matrix.tensor.begin(), matrix.tensor.end());
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.0F, 2.0F);
    Mirror<float> input(std::size_t{input_rows} * width);
    for (auto& x : input.host) x = dist(rng);
    input.up();
    Mirror<std::uint32_t> codes(dev::a8_code_words(input_rows, width));
    Mirror<float> scales(dev::a8_scales(input_rows, width));
    Mirror<std::uint16_t> input16(std::size_t{input_rows} * width);
    hip_check(dev::pack_a8(input.device, input_rows, width, codes.device, scales.device, nullptr), "pack_a8");
    hip_check(dev::pack_f16(input.device, input_rows, width, input16.device, nullptr), "pack_f16");
    hip_check(hipDeviceSynchronize(), "sync");
    codes.down();
    scales.down();
    input16.down();

    Verdict v;
    std::vector<float> rotated = input.host;
    strix::core::iu4r::rotate_rows(rotated.data(), input_rows, width);
    const auto reference_pack = rl::pack_activations(rotated.data(), input_rows, width);
    const auto reference_f16 = rl::pack_activations_fp16(rotated.data(), input_rows, width);
    for (std::size_t m = 0; v.pack && m < input_rows; ++m) {
        for (std::size_t b = 0; v.pack && b < blocks; ++b) v.pack = same_bits(scales.host[m * blocks + b], reference_pack.scales[m * blocks + b]);
        for (std::size_t j = 0; v.pack && j < width; ++j) {
            // Two words per K8 word: even bytes, then odd bytes.
            const std::uint32_t word = codes.host[m * (width / 4U) + (j / 8U) * 2U + j % 2U];
            v.pack = static_cast<std::int8_t>(word >> (8U * ((j % 8U) / 2U))) == reference_pack.codes[m * width + j];
        }
    }
    v.pack = v.pack && input16.host == reference_f16;

    const std::uint32_t head = std::min<std::uint32_t>(matrix.rows, std::max(1U, options.check_rows));
    check_window(image, view, 0U, head, reference_pack, reference_f16, codes.device, scales.device, input16.device, tensor, v);
    if (head < matrix.rows) {
        const std::uint32_t tail = std::min<std::uint32_t>(16U, matrix.rows - head);
        check_window(image, view, matrix.rows - tail, tail, reference_pack, reference_f16, codes.device, scales.device, input16.device,
                     tensor, v);
    }
    // A window outside the matrix is an empty view and no launch.
    v.dispatch = v.dispatch && view.window(matrix.rows, 1U).rows == 0U && view.window(0U, matrix.rows + 1U).rows == 0U &&
                 dev::rows_valu(view.window(matrix.rows, 1U), codes.device, scales.device, 1U, scales.device, nullptr) == hipErrorInvalidValue;

    std::printf("{\"tensor\":\"%s\",\"role\":\"%s\",\"identity\":\"%s\",\"outputs\":%u,\"inputs\":%u,\"device_bytes\":%llu,"
                "\"checked_outputs\":%u,\"input_pack\":\"%s\",\"rows_valu_m1_4\":\"%s\",",
                json(matrix.tensor).c_str(), matrix.role.c_str(), std::string(rl::identity_of(Bits)).c_str(), matrix.rows, width,
                static_cast<unsigned long long>(device.device_bytes()), head + (head < matrix.rows ? std::min<std::uint32_t>(16U, matrix.rows - head) : 0U),
                v.pack ? "bitwise" : "FAIL", v.rows && v.dispatch ? "bitwise" : "FAIL");
    if (tensor)
        std::printf("\"tile_iu8_m96\":\"%s\",\"tile_iu8_ragged\":\"%s\",\"tile_f16_m96\":\"%s\",\"tile_f16_worst_of_abs_sum\":%.3e",
                    v.tile ? "bitwise" : "FAIL", v.ragged ? "bitwise" : "FAIL", v.f16 ? "within-bound" : "FAIL", v.f16_worst);
    else
        std::printf("\"tile_iu8_m96\":\"skipped\",\"tile_f16_m96\":\"skipped\",\"tensor_launchers_refuse\":%s", v.refusal ? "true" : "false");

    if (options.timing && v.all()) {
        Mirror<float> out(std::size_t{kTimedF16Rows} * matrix.rows);
        const double gigabytes = static_cast<double>(matrix.row_scales.size() + matrix.tiles.size()) * 1e-9;
        const auto report = [&](const char* name, unsigned rows, const Timing& t) {
            std::printf(",\"%s_m%u_ms\":{\"best\":%.4f,\"median\":%.4f,\"weight_gb_per_s\":%.2f}", name, rows, t.best_ms, t.median_ms,
                        gigabytes / (t.best_ms * 1e-3));
        };
        for (const unsigned rows : {1U, 3U, 4U})
            report("rows_valu", rows, time_launch(options.iterations, [&] {
                       return dev::rows_valu(view, codes.device, scales.device, rows, out.device, nullptr);
                   }));
        if (tensor) {
            for (const unsigned rows : {4U, 16U, 32U, 48U, 64U, kTimedF16Rows})
                report("tile_iu8", rows, time_launch(options.iterations, [&] {
                           return dev::tile_iu8(view, codes.device, scales.device, rows, out.device, nullptr);
                       }));
            for (const unsigned rows : {16U, 32U, 64U, kTimedF16Rows})
                report("tile_f16", rows, time_launch(options.iterations, [&] {
                           return dev::tile_f16(view, input16.device, rows, out.device, nullptr);
                       }));
        }
    }
    std::printf(",\"verdict\":\"%s\"}\n", v.all() ? "PASS" : "FAIL");
    std::fflush(stdout);
    return v.all();
}

// A random image: every code and tier value occurs, row scales of both signs of exponent.
template <unsigned Bits>
rl::EncodedMatrix synthetic_entry(std::size_t rows, std::size_t columns, std::mt19937& rng) {
    rl::Header<Bits> header;
    for (unsigned i = 0; i < rl::Storage<Bits>::levels; ++i)
        header.table[i] = static_cast<std::int8_t>(Bits == 4U ? 7 + 17 * static_cast<int>(i) + (i == 7U ? 1 : 0) : 3 + 4 * static_cast<int>(i));
    rl::Image<Bits> image(header, rows, columns);
    std::uniform_int_distribution<unsigned> code(0U, (1U << Bits) - 1U), tier(0U, 15U);
    std::uniform_real_distribution<float> scale(0.25F, 4.0F);
    for (std::size_t r = 0; r < rows; ++r) {
        image.row_scale[r] = scale(rng) * 1e-3F * (r % 5U == 0U ? -1.0F : 1.0F);
        for (std::size_t t = 0; t < columns / rl::kTile; ++t) {
            for (unsigned j = 0; j < rl::kTile; ++j) rl::Storage<Bits>::set_code(image.tile(r, t), j, code(rng));
            for (unsigned g = 0; g < rl::kGroups; ++g) rl::Storage<Bits>::set_tier(image.tile(r, t), g, tier(rng));
        }
    }
    return rl::encode_entry(image);
}

std::string write_synthetic(const std::string& directory, wei::Digest256& checkpoint) {
    if (!std::filesystem::create_directory(directory)) throw std::runtime_error("--synthetic needs a new directory: " + directory);
    static constexpr std::uint8_t seed[] = {'s', 'y', 'n', 't', 'h', 'e', 't', 'i', 'c'};
    checkpoint = wei::digest_bytes(std::as_bytes(std::span(seed)));
    const std::string path = directory + "/synthetic.rot-lut.pack";
    struct Item {
        std::string_view name, role;
        unsigned bits;
        std::size_t rows, columns;
    };
    static constexpr Item items[] = {{"dense.k2048.lut6", "dense", 6U, 125U, 2048U},
                                     {"bank.k512.lut4", "expert-down", 4U, 501U, 512U},
                                     {"head.k256.lut4", "head", 4U, 19U, 256U},
                                     {"bank.k512.lut6", "expert-down", 6U, 1040U, 512U}};
    std::vector<std::string_view> names;
    for (const auto& item : items) names.push_back(item.name);
    wei::LowbitPackWriter writer(checkpoint, path, names, wei::PackVersion::checked);
    std::mt19937 rng(20261210U);
    for (const auto& item : items) {
        auto entry = item.bits == 4U ? synthetic_entry<4>(item.rows, item.columns, rng) : synthetic_entry<6>(item.rows, item.columns, rng);
        writer.add(std::string(item.name), rl::storage_of(item.bits), item.rows, item.columns, wei::digest_bytes(std::as_bytes(std::span(item.name))),
                   std::move(entry.payload), std::nullopt, {std::string(item.role), std::string(rl::identity_of(item.bits)), {}},
                   std::move(entry.header));
    }
    if (const auto status = writer.finish(); !status) throw std::runtime_error(status.detail);
    return path;
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + key);
            return argv[++i];
        };
        const auto count = [&](unsigned low) {
            const auto text = value();
            const unsigned long v = std::stoul(text);
            if (v < low || v > 1000000UL) throw std::invalid_argument("bad value for " + key + ": " + text);
            return static_cast<unsigned>(v);
        };
        if (key == "--pack") o.pack = value();
        else if (key == "--weights") o.weights = value();
        else if (key == "--synthetic") o.synthetic = value();
        else if (key == "--tensor") o.tensors.push_back(value());
        else if (key == "--check-rows") o.check_rows = count(1U);
        else if (key == "--iterations") o.iterations = count(1U);
        else if (key == "--no-timing") o.timing = false;
        else throw std::invalid_argument("unknown argument " + key);
    }
    if (o.pack.empty() == o.synthetic.empty())
        throw std::invalid_argument("usage: strix-hip-rot-lut-pack-bench --pack PACK [--weights CHECKPOINT] [--tensor NAME]... "
                                    "[--check-rows N] [--iterations N] [--no-timing] | --synthetic DIR");
    return o;
}

int run(Options options) {
    int devices = 0;
    if (hipInit(0U) != hipSuccess || hipGetDeviceCount(&devices) != hipSuccess || devices <= 0) {
        std::printf("SKIP no HIP device\n");
        return 77;
    }
    wei::Digest256 checkpoint{};
    bool verified = false;
    if (!options.synthetic.empty()) {
        options.pack = write_synthetic(options.synthetic, checkpoint);
        options.timing = false;
    } else if (!options.weights.empty()) {
        wei::PackCheckpoint source;
        if (const auto status = wei::PackCheckpoint::open(options.weights, source); !status) throw std::runtime_error(status.detail);
        if (const auto status = source.digest(checkpoint); !status) throw std::runtime_error(status.detail);
        verified = true;
    } else {
        wei::LowbitPack index;
        if (const auto status = wei::LowbitPack::inspect(options.pack, index); !status) throw std::runtime_error(status.detail);
        checkpoint = index.checkpoint();
    }
    std::shared_ptr<const wei::LowbitPack> pack;
    rl::PackSummary summary;
    if (const auto status = rl::open_pack(options.pack, checkpoint, pack, summary); !status) throw std::runtime_error(status.detail);

    const auto refusal = dev::tensor_schedules_refusal();
    const bool tensor = refusal.empty();
    hipDeviceProp_t properties{};
    hip_check(hipGetDeviceProperties(&properties, 0), "device properties");
    bool all = true;
    std::size_t matrices = 0;
    for (const auto& entry : pack->entries()) {
        if (!options.tensors.empty() && std::find(options.tensors.begin(), options.tensors.end(), entry.tensor) == options.tensors.end())
            continue;
        rl::PackMatrix matrix;
        if (const auto status = rl::bind_matrix(*pack, entry.tensor, matrix); !status) throw std::runtime_error(status.detail);
        all = (matrix.bits == 4U ? qualify<4>(matrix, options, tensor) : qualify<6>(matrix, options, tensor)) && all;
        ++matrices;
    }
    if (matrices == 0U || (!options.tensors.empty() && matrices != options.tensors.size())) {
        std::printf("FAIL a requested tensor is not in the pack\n");
        all = false;
    }
    std::printf("{\"pack\":\"%s\",\"tag\":\"%s\",\"first_gate\":\"%s\",\"checkpoint_verified\":%s,\"matrices\":%zu,\"device\":\"%s\","
                "\"arch\":\"%s\",\"tensor_schedules\":\"%s\",\"verdict\":\"%s\"}\n",
                json(options.pack).c_str(), summary.tag.c_str(), std::string(summary.first_gate).c_str(), verified ? "true" : "false",
                matrices, json(properties.name).c_str(), json(properties.gcnArchName).c_str(),
                tensor ? "run" : json(refusal).c_str(), all ? "PASS" : "FAIL");
    return all ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    // Nothing leaves main as an exception: a refused launch, a failed device call or a refused pack is exit 1.
    try {
        return run(parse(argc, argv));
    } catch (const std::exception& e) {
        std::printf("FAIL %s\n", e.what());
    } catch (...) {
        std::printf("FAIL unknown exception\n");
    }
    return 1;
}
