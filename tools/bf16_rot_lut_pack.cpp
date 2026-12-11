// strix-bf16-rot-lut-pack: one BF16 matrix of a safetensors checkpoint -> a rot-lut4-g32-v1 / rot-lut6-g32-v1 image
// (strix/weight/formats/rot_lut_g32.hpp), coded by strix/weight/host_rot_lut_calib.hpp straight from the BF16 source.
//
//   strix-bf16-rot-lut-pack --weights MODEL.safetensors --tensor NAME --out IMAGE
//       [--bits 4|6] [--moments FILE --input NAME] [--damp 0.005] [--sweeps 3] [--no-feedback] [--no-refit]
//       [--iso-var ALPHA] [--threads N]
//
// The tensor is [outputs, inputs] with inputs a multiple of 256. With --moments (strix-calib-moments/v4, the second
// moments of the matrix's input rows, full layout) the rows are coded against the rotated moments: verified inverse
// factor, error-fed coding, scale / tier refit and descent sweeps. Without it the plain squared error is used.
// --iso-var ALPHA applies the output-variance correction to every row scale (the vocabulary head, ALPHA 0.75); without
// moments it uses the plain row energy.
// Prints one JSON line (identity, shape, bits per weight, level table, factor identity error, relative errors).
// Scope: one matrix. The moments of a routed bank (calib::RoutedConeMoments) and of sequentially propagated layers are
// produced by the calibration run that owns the forward pass; this tool codes what it is given.
#include "core/iu4r.hpp"
#include "strix/weight/admission.hpp"
#include "strix/weight/calib_moments.hpp"
#include "strix/weight/host_rot_lut_calib.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace wei = strix::weight;
namespace rl = strix::weight::rot_lut;
namespace calib = strix::weight::rot_lut::calib;

struct Args {
    std::string weights, tensor, out, moments, input;
    unsigned bits = 4U, threads = std::max(1U, std::thread::hardware_concurrency());
    double damp = calib::kDefaultDamp;
    std::optional<double> iso_var;
    calib::Options options;
};

[[noreturn]] void usage(const std::string& why) {
    throw std::invalid_argument(why + "\nusage: strix-bf16-rot-lut-pack --weights MODEL.safetensors --tensor NAME --out IMAGE "
                                      "[--bits 4|6] [--moments FILE --input NAME] [--damp D] [--sweeps N] [--no-feedback] "
                                      "[--no-refit] [--iso-var ALPHA] [--threads N]");
}

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc) usage("missing value for " + key);
            return argv[++i];
        };
        const auto number = [&](double low, double high) {
            const std::string text = value();
            char* end = nullptr;
            const double v = std::strtod(text.c_str(), &end);
            if (end == text.c_str() || *end != '\0' || !(v >= low) || !(v <= high)) usage("bad value for " + key + ": " + text);
            return v;
        };
        if (key == "--weights") a.weights = value();
        else if (key == "--tensor") a.tensor = value();
        else if (key == "--out") a.out = value();
        else if (key == "--moments") a.moments = value();
        else if (key == "--input") a.input = value();
        else if (key == "--bits") a.bits = static_cast<unsigned>(number(4.0, 6.0));
        else if (key == "--damp") a.damp = number(0.0, 1.0);
        else if (key == "--sweeps") a.options.cd_sweeps = static_cast<unsigned>(number(0.0, 64.0));
        else if (key == "--threads") a.threads = static_cast<unsigned>(number(1.0, 1024.0));
        else if (key == "--iso-var") a.iso_var = number(0.0, 1.0);
        else if (key == "--no-feedback") a.options.feedback = false;
        else if (key == "--no-refit") a.options.refit = false;
        else usage("unknown argument " + key);
    }
    if (a.weights.empty() || a.tensor.empty() || a.out.empty()) usage("--weights, --tensor and --out are required");
    if (a.bits != 4U && a.bits != 6U) usage("--bits must be 4 or 6");
    if (a.moments.empty() != a.input.empty()) usage("--moments and --input go together");
    return a;
}

// The BF16 matrix as FP32 (exact widening), [rows, columns].
std::vector<float> read_bf16(const Args& a, std::size_t& rows, std::size_t& columns) {
    wei::TensorIndex index;
    if (const auto status = wei::load_safetensors(std::filesystem::path(a.weights), index); !status)
        throw std::runtime_error(a.weights + ": " + status.detail);
    for (const auto& tensor : index.tensors) {
        if (tensor.name != a.tensor) continue;
        if (tensor.wire_dtype != "BF16") throw std::runtime_error(a.tensor + ": dtype " + tensor.wire_dtype + ", BF16 required");
        if (tensor.opaque() || tensor.shape.rank != 2U) throw std::runtime_error(a.tensor + ": a rank-2 matrix is required");
        rows = static_cast<std::size_t>(tensor.shape.dims[0]);
        columns = static_cast<std::size_t>(tensor.shape.dims[1]);
        if (rows == 0U || !rl::admits(columns) || tensor.payload.range.bytes != std::uint64_t{rows} * columns * 2U)
            throw std::runtime_error(a.tensor + ": shape not admitted (inputs must be a positive multiple of 256)");
        std::vector<wei::Byte> bytes(rows * columns * 2U);
        if (const auto status = wei::read_slice(tensor.payload, bytes); !status) throw std::runtime_error(a.tensor + ": " + status.detail);
        std::vector<float> w(rows * columns);
        for (std::size_t i = 0; i < w.size(); ++i) {
            const std::uint32_t bits = (std::to_integer<std::uint32_t>(bytes[2U * i]) | (std::to_integer<std::uint32_t>(bytes[2U * i + 1U]) << 8U)) << 16U;
            std::memcpy(&w[i], &bits, sizeof(float));
        }
        return w;
    }
    throw std::runtime_error(a.weights + ": no tensor named " + a.tensor);
}

template <unsigned Bits>
int pack(const Args& a, const std::vector<float>& w, std::size_t n, std::size_t k, const calib::Factor* factor) {
    const double* h = factor ? factor->h.data() : nullptr;
    const auto header = calib::fit_table<Bits>(w.data(), n, k);
    auto image = calib::quantise<Bits>(w.data(), n, k, header, factor, nullptr, a.options, a.threads);
    double iso_mean = 1.0;
    if (a.iso_var) iso_mean = calib::iso_var_head(image, w.data(), h, *a.iso_var, a.threads);
    // Relative errors of the stored image: plain weights, and outputs under the moments when given.
    std::vector<double> weight_error(n), weight_energy(n), output_error(n), output_energy(n);
    calib::parallel_for(n, a.threads, [&](std::size_t row) {
        std::vector<float> q(k);
        const std::vector<float> zero(k, 0.0F);
        image.dequantise_row(row, q.data());
        weight_error[row] = calib::output_error(w.data() + row * k, q.data(), k, nullptr);
        weight_energy[row] = calib::output_error(zero.data(), w.data() + row * k, k, nullptr);
        if (h) {
            output_error[row] = calib::output_error(w.data() + row * k, q.data(), k, h);
            output_energy[row] = calib::output_error(zero.data(), w.data() + row * k, k, h);
        }
    });
    const auto sum = [](const std::vector<double>& v) {
        double s = 0.0;
        for (const double x : v) s += x;
        return s;
    };
    const auto bytes = image.serialise();
    std::ofstream out(a.out, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    out.flush();
    if (!out) throw std::runtime_error("cannot write " + a.out);
    std::printf("{\"identity\":\"%s\",\"tensor\":\"%s\",\"outputs\":%zu,\"inputs\":%zu,\"bits_per_weight\":%.4f,\"image_bytes\":%zu,\"table\":[",
                std::string(Bits == 4U ? rl::kLut4Identity : rl::kLut6Identity).c_str(), a.tensor.c_str(), n, k,
                rl::Storage<Bits>::bits_per_weight(k), bytes.size());
    for (unsigned i = 0; i < rl::Storage<Bits>::levels; ++i) std::printf("%s%d", i ? "," : "", static_cast<int>(header.table[i]));
    std::printf("],\"moments\":%s,\"feedback\":%s,\"refit\":%s,\"sweeps\":%u,\"relative_weight_error\":%.6e",
                factor ? "true" : "false", a.options.feedback && factor ? "true" : "false", a.options.refit ? "true" : "false",
                a.options.cd_sweeps, sum(weight_error) / sum(weight_energy));
    if (factor)
        std::printf(",\"damp\":%g,\"factor_identity_error\":%.3e,\"relative_output_error\":%.6e", a.damp, factor->identity_error,
                    sum(output_error) / sum(output_energy));
    if (a.iso_var) std::printf(",\"iso_var_alpha\":%g,\"iso_var_mean_factor\":%.6f", *a.iso_var, iso_mean);
    std::printf("}\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args a = parse(argc, argv);
        std::size_t n = 0, k = 0;
        std::vector<float> w = read_bf16(a, n, k);
        strix::core::iu4r::rotate_rows(w.data(), n, k);  // W' = W R^T
        std::optional<calib::Factor> factor;
        if (!a.moments.empty()) {
            const auto set = wei::calib::MomentSet::read(a.moments);
            const auto* input = set.find(a.input);
            if (!input) throw std::runtime_error(a.moments + ": no input named " + a.input);
            if (input->layout != wei::calib::MomentLayout::full || input->width != k)
                throw std::runtime_error(a.input + ": full moments of width " + std::to_string(k) + " required");
            wei::calib::require_rows(*input, "rot-lut fit");
            std::vector<double> h = input->h;
            strix::core::iu4r::rotate_moments(h, k);  // H' = R H R^T
            factor = calib::verified_inverse_factor(std::move(h), k, a.damp, a.threads);
        }
        return a.bits == 4U ? pack<4>(a, w, n, k, factor ? &*factor : nullptr) : pack<6>(a, w, n, k, factor ? &*factor : nullptr);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strix-bf16-rot-lut-pack: %s\n", e.what());
        return 1;
    }
}
