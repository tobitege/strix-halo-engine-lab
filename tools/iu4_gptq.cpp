// Error-compensated and rotated IU4 g64 copies of GGUF Q8_0 Linears (any model; core/iu4_gptq.hpp, core/iu4r.hpp).
// usage: strix-iu4-gptq PART.gguf [PART2.gguf ...] (--tensor NAME ... | --select REGEX) [--calib X.f32 [--eval Y.f32]]
//        [--eval-rows R] [--block B] [--damp 0.01] [--rotate h256] [--threads T] [--out FILE] [--proxy OUT.gguf]
// X / Y: FP32 input rows of that Linear (K floats per row), e.g. from a device tap; every selected tensor shares them.
// With --calib: prints, on the eval rows (else the calibration rows), the relative output error of RTN (the load-time
// converter's rule) and of the compensated copy. Without --calib (data-free): the relative weight error, which is the
// relative output error for isotropic inputs; the copy is RTN. --rotate h256 codes W R^T (contract iu4r-h256-v1) and,
// with --calib, factors the Hessian of the rotated rows (LDLQ in the rotated basis); the plain RTN line is kept beside
// it. Every call checks that the plain RTN path equals onfly::convert_q8_0_host byte for byte.
// --out appends the plain-basis compensated copy as one record (u32 name length, name, u64 bytes, packed then FP16
// scales) for a diagnostic loader; a rotated copy needs a declared basis, so --out refuses --rotate.
// --proxy (one part): writes a copy of the GGUF in which every selected tensor holds Q8_0 of the dequantised copy taken
// back to the original basis (W ~ Q' R), every other tensor and key byte for byte, plus the key strix.proxy_of. Its
// numbers carry the copy's rounding with Q8_0 on top (about 0.3 % of a 4-bit error) on every route that reads the
// tensor (prompt included), so it bounds a decode-only copy from the pessimistic side. A quality probe, never a pack.
// Calibration rows and Hessians stay in memory only.
#include "core/iu4_gptq.hpp"
#include "core/iu4r.hpp"
#include "strix/gguf_reader.hpp"
#include "strix/gguf_writer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <regex>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace co = strix::core;

std::vector<float> read_rows(const std::string& path, std::size_t k) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open " + path);
    const auto bytes = static_cast<std::size_t>(in.tellg());
    if (bytes == 0 || bytes % (k * 4U)) throw std::runtime_error(path + ": not rows of K floats");
    std::vector<float> v(bytes / 4U);
    in.seekg(0);
    in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(bytes));
    return v;
}

struct Located {
    std::size_t part = 0;
    const strix::gguf::TensorInfo* info = nullptr;
};

std::vector<std::uint8_t> read_tensor(const std::filesystem::path& path, const strix::gguf::TensorInfo& t) {
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(t.byte_size));
    std::ifstream in(path, std::ios::binary);
    in.seekg(static_cast<std::streamoff>(t.absolute_offset));
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!in) throw std::runtime_error(t.name + ": read failed");
    return bytes;
}

double rel_weight_error(const std::vector<float>& w, const std::vector<float>& q) {
    double e = 0, n = 0;
    for (std::size_t i = 0; i < w.size(); ++i) {
        const double d = double(q[i]) - w[i];
        e += d * d;
        n += double(w[i]) * w[i];
    }
    return n > 0 ? e / n : 0.0;
}

// Class of a tensor for the summary: the name with the block number removed.
std::string tensor_class(const std::string& name) { return std::regex_replace(name, std::regex(R"(blk\.[0-9]+\.)"), "blk.N."); }

int run(int argc, char** argv) {
    std::vector<std::filesystem::path> parts;
    std::vector<std::string> tensors;
    std::string calib, eval, out, proxy, select, rotate;
    std::size_t eval_rows = 128, block = 0;
    double damp = 0.01;
    unsigned threads = std::max(1U, std::thread::hardware_concurrency());
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool more = i + 1 < argc;
        if (a == "--tensor" && more) tensors.emplace_back(argv[++i]);
        else if (a == "--select" && more) select = argv[++i];
        else if (a == "--eval-rows" && more) eval_rows = std::stoul(argv[++i]);
        else if (a == "--block" && more) block = std::stoul(argv[++i]);
        else if (a == "--calib" && more) calib = argv[++i];
        else if (a == "--eval" && more) eval = argv[++i];
        else if (a == "--out" && more) out = argv[++i];
        else if (a == "--proxy" && more) proxy = argv[++i];
        else if (a == "--rotate" && more) rotate = argv[++i];
        else if (a == "--damp" && more) damp = std::stod(argv[++i]);
        else if (a == "--threads" && more) threads = static_cast<unsigned>(std::stoul(argv[++i]));
        else if (!a.empty() && a[0] != '-') parts.emplace_back(a);
        else throw std::invalid_argument("unknown argument " + a);
    }
    if (parts.empty() || (tensors.empty() && select.empty()))
        throw std::invalid_argument("usage: strix-iu4-gptq PART.gguf... (--tensor NAME | --select REGEX) [--calib X.f32 [--eval Y.f32]] "
                                    "[--rotate h256] [--damp D] [--threads T] [--out F] [--proxy OUT.gguf]");
    const bool rot = !rotate.empty();
    if (rot && rotate != "h256") throw std::invalid_argument("--rotate: only h256 (contract iu4r-h256-v1)");
    if (rot && !out.empty()) throw std::invalid_argument("--out holds plain-basis copies; a rotated copy needs a declared basis");
    if (!eval.empty() && calib.empty()) throw std::invalid_argument("--eval needs --calib");
    if (!proxy.empty() && parts.size() != 1U) throw std::invalid_argument("--proxy rewrites one GGUF part");
    std::vector<strix::gguf::FileInfo> infos;
    for (const auto& p : parts) infos.push_back(strix::gguf::read_file(p));
    // Selection, in file order (explicit names first keep their order).
    std::map<std::string, Located> where;
    for (std::size_t pi = 0; pi < parts.size(); ++pi)
        for (const auto& t : infos[pi].tensors) where[t.name] = {pi, &t};
    if (!select.empty()) {
        const std::regex re(select);
        for (std::size_t pi = 0; pi < parts.size(); ++pi)
            for (const auto& t : infos[pi].tensors)
                if (std::regex_match(t.name, re) && t.ggml_type == 8U && t.dimensions.size() == 2U &&
                    std::find(tensors.begin(), tensors.end(), t.name) == tensors.end())
                    tensors.push_back(t.name);
        if (tensors.empty()) throw std::runtime_error("--select matched no 2-D Q8_0 tensor");
    }
    std::vector<float> xc, xe;
    std::vector<float> u;
    std::vector<std::uint8_t> dead;
    std::size_t kc = 0, rc = 0, re = 0, ndead = 0;
    bool all_same = true;
    std::map<std::string, std::vector<std::uint8_t>> replaced;  // --proxy: Q8_0 bytes of each selected tensor
    struct Sum { double rtn = 0, rot = 0, norm_bytes = 0; std::size_t count = 0; };
    std::map<std::string, Sum> classes;
    for (const auto& tensor : tensors) {
        const auto it = where.find(tensor);
        if (it == where.end()) throw std::runtime_error(tensor + ": not found");
        const auto& t = *it->second.info;
        if (t.ggml_type != 8U || t.dimensions.size() != 2U) throw std::runtime_error(tensor + ": not a 2-D Q8_0 tensor");
        const auto k = static_cast<std::size_t>(t.dimensions[0]), n = static_cast<std::size_t>(t.dimensions[1]);
        const auto q8 = read_tensor(parts[it->second.part], t);
        if (k % 64U || q8.size() != n * co::onfly::q8_row_bytes(k)) throw std::runtime_error(tensor + ": K % 64 / size");
        if (rot && !co::iu4r::admits(k)) {
            std::printf("skip %s K=%zu (iu4r needs K %% 256 == 0)\n", tensor.c_str(), k);
            continue;
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (!calib.empty() && kc != k) {  // one factor per input width (every tensor shares the calibration rows)
            if (kc != 0) throw std::runtime_error("selected widths differ: one calibration input per call");
            xc = read_rows(calib, k);
            xe = eval.empty() ? xc : read_rows(eval, k);
            rc = xc.size() / k;
            re = std::min(xe.size() / k, eval_rows);
            if (rot) {  // LDLQ in the rotated basis: the Hessian of R x
                co::iu4r::rotate_rows(xc.data(), rc, k);
                co::iu4r::rotate_rows(xe.data(), xe.size() / k, k);  // the eval rows live in the coded basis too
            }
            if (block) {
                u = co::gptq::block_inverse_factor(xc.data(), rc, k, block, damp, dead, threads);
            } else {
                std::vector<double> h;
                co::gptq::accumulate_hessian(xc.data(), rc, k, h);
                u = co::gptq::inverse_factor(h, k, damp, dead, threads);
            }
            ndead = 0;
            for (const auto d : dead) ndead += d;
            kc = k;
        }
        const auto t1 = std::chrono::steady_clock::now();
        std::vector<float> w(n * k);
        for (std::size_t c = 0; c < n; ++c)
            for (std::size_t g = 0; g < k / 64U; ++g)
                co::onfly::dequant_q8_group(q8.data() + c * co::onfly::q8_row_bytes(k), static_cast<unsigned>(g), w.data() + c * k + g * 64U);
        const auto rule = co::iu4_scale_rule_mse;
        std::vector<float> wr;  // plain RTN (the load-time converter)
        const auto rtn = co::gptq::quantise(w.data(), n, k, {}, {}, rule, &wr, threads);
        const auto cmp = co::onfly::convert_q8_0_host(q8.data(), n, k, rule);
        const bool same = rtn.packed == cmp.packed && rtn.scales == cmp.scales;
        all_same = all_same && same;
        // The coded basis: W (plain) or W R^T (rotated); the copy: compensated with --calib, else RTN.
        std::vector<float> wb = w;
        if (rot) co::iu4r::rotate_rows(wb.data(), n, k);
        std::vector<float> wq;
        const auto copy = co::gptq::quantise(wb.data(), n, k, calib.empty() ? std::vector<float>{} : u,
                                             calib.empty() ? std::vector<std::uint8_t>{} : dead, rule, &wq, threads, block);
        const auto t2 = std::chrono::steady_clock::now();
        const double e_rtn = rel_weight_error(w, wr), e_copy = rel_weight_error(wb, wq);  // the norm is basis-free
        const auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
        const char* label = rot ? (calib.empty() ? "rot" : "rot+ldlq") : (calib.empty() ? "rtn" : "gptq");
        if (!calib.empty()) {
            // Output errors: plain RTN on the original rows; the copy on the rows of its basis (equal in exact arithmetic).
            std::vector<float> xplain;
            const float* xp = xe.data();
            if (rot) {  // the eval rows are in the rotated basis; take them back for the plain line
                xplain.assign(xe.begin(), xe.begin() + static_cast<std::ptrdiff_t>(re * k));
                co::iu4r::unrotate_rows(xplain.data(), re, k);
                xp = xplain.data();
            }
            const double o_rtn = co::gptq::relative_output_error(w.data(), wr.data(), n, k, xp, re, threads);
            const double o_copy = co::gptq::relative_output_error(wb.data(), wq.data(), n, k, xe.data(), re, threads);
            std::printf("gptq %s N=%zu K=%zu calib_rows=%zu eval_rows=%zu%s dead=%zu damp=%.3g factor_s=%.1f quant_s=%.1f | rel_out_err rtn %.6f %s %.6f "
                        "ratio %.3f | rel_w_err rtn %.5f %s %.5f | rtn==convert_q8_0_host %s\n",
                        tensor.c_str(), n, k, rc, re, eval.empty() ? "(=calib)" : "", ndead, damp, sec(t0, t1), sec(t1, t2), o_rtn, label,
                        o_copy, o_copy > 0 ? o_rtn / o_copy : 0.0, std::sqrt(e_rtn), label, std::sqrt(e_copy), same ? "yes" : "NO");
        } else {
            std::printf("iu4 %s N=%zu K=%zu quant_s=%.1f | rel_w_mse rtn %.6e %s %.6e ratio %.3f | rtn==convert_q8_0_host %s\n",
                        tensor.c_str(), n, k, sec(t1, t2), e_rtn, label, e_copy, e_copy > 0 ? e_rtn / e_copy : 0.0, same ? "yes" : "NO");
        }
        std::fflush(stdout);
        auto& cls = classes[tensor_class(tensor)];
        const double bytes = static_cast<double>(q8.size());
        cls.rtn += e_rtn * bytes;
        cls.rot += e_copy * bytes;
        cls.norm_bytes += bytes;
        ++cls.count;
        if (!out.empty()) {
            std::ofstream o(out, std::ios::binary | std::ios::app);
            const auto len = static_cast<std::uint32_t>(tensor.size());
            const std::uint64_t nbytes = copy.packed.size() + copy.scales.size() * 2U;
            o.write(reinterpret_cast<const char*>(&len), 4);
            o.write(tensor.data(), static_cast<std::streamsize>(len));
            o.write(reinterpret_cast<const char*>(&nbytes), 8);
            o.write(reinterpret_cast<const char*>(copy.packed.data()), static_cast<std::streamsize>(copy.packed.size()));
            o.write(reinterpret_cast<const char*>(copy.scales.data()), static_cast<std::streamsize>(copy.scales.size() * 2U));
            if (!o) throw std::runtime_error("cannot write " + out);
        }
        if (!proxy.empty()) {  // Q8_0 of the copy in the original basis
            if (rot) co::iu4r::unrotate_rows(wq.data(), n, k);
            auto& dst = replaced[tensor];
            dst.resize(q8.size());
            for (std::size_t c = 0; c < n; ++c)
                for (std::size_t b = 0; b < k / 32U; ++b)
                    co::onfly::quantise_q8_0_block(wq.data() + c * k + b * 32U, dst.data() + c * co::onfly::q8_row_bytes(k) + b * 34U);
        }
    }
    // Byte-weighted mean relative error per class (bytes = the Q8_0 bytes each tensor streams).
    for (const auto& [name, s] : classes)
        std::printf("class %s tensors=%zu q8_mb=%.1f | rel_err rtn %.6e %s %.6e ratio %.3f\n", name.c_str(), s.count, s.norm_bytes / 1e6,
                    s.rtn / s.norm_bytes, rot ? "rot" : "copy", s.rot / s.norm_bytes, s.rot > 0 ? s.rtn / s.rot : 0.0);
    if (!proxy.empty()) {
        const auto& src = infos[0];
        std::vector<strix::gguf::OutTensor> table;
        for (const auto& t : src.tensors) table.push_back({t.name, t.dimensions, t.ggml_type, t.byte_size, 0});
        const std::string tag = std::string(rot ? co::iu4r::kIdentity : "iu4-g64") + (calib.empty() ? "-rtn" : "-ldlq") + " of " +
                                parts[0].filename().string() + " (" + std::to_string(replaced.size()) + " tensors)";
        strix::gguf::PackWriter writer(proxy, parts[0].string(), src, table, {{"strix.proxy_of", false, 0, tag}});
        std::ifstream in(parts[0], std::ios::binary);
        std::vector<char> buf(64U << 20U);
        for (const auto& t : src.tensors) {
            if (const auto r = replaced.find(t.name); r != replaced.end()) {
                writer.append(r->second.data(), r->second.size());
            } else {
                in.seekg(static_cast<std::streamoff>(t.absolute_offset));
                for (std::uint64_t left = t.byte_size; left;) {
                    const auto chunk = static_cast<std::size_t>(std::min<std::uint64_t>(left, buf.size()));
                    in.read(buf.data(), static_cast<std::streamsize>(chunk));
                    if (!in) throw std::runtime_error(t.name + ": read failed");
                    writer.append(buf.data(), chunk);
                    left -= chunk;
                }
            }
            writer.finish_tensor();
        }
        std::printf("proxy %s bytes=%llu replaced=%zu tag=\"%s\"\n", proxy.c_str(), static_cast<unsigned long long>(writer.close()),
                    replaced.size(), tag.c_str());
    }
    return all_same ? 0 : 3;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "strix-iu4-gptq: " << e.what() << "\n";
        return 1;
    }
}
