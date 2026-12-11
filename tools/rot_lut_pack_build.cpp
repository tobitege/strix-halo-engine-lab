// strix-rot-lut-pack-build: matrices of a checkpoint -> one checked low-bit pack of rot-lut4-g32-v1 / rot-lut6-g32-v1
// entries (strix/weight/rot_lut_pack.hpp), coded straight from the source values by
// strix/weight/host_rot_lut_calib.hpp through strix/weight/rot_lut_pack_build.hpp.
//
//   strix-rot-lut-pack-build --weights CHECKPOINT --plan PLAN --out PACK
//       [--moments FILE]... [--heldout MANIFEST]... [--damp 0.005] [--sweeps 3] [--no-feedback] [--no-refit]
//       [--no-factor-cache] [--threads N] [--report TSV]
//   strix-rot-lut-pack-build --inspect PACK [--weights CHECKPOINT]
//
// CHECKPOINT: a safetensors or GGUF file, a checkpoint directory or its index (strix/weight/pack_source.hpp); a
// matrix is any source that reader decodes (BF16, Q8_0, an expert of a bank as BANK#EXPERT, ...).
// PLAN: one matrix per line, '#' starts a comment:
//       TENSOR BITS ROLE [INPUT|-] [iso-var=ALPHA] [cone=POOLED[:TAU]]
//   BITS 4 or 6; ROLE a single-token label of the site (dense, head, expert-gate, ...); INPUT the name of the
//   matrix's input in one of the --moments files (strix-calib-moments/v4, full layout), "-" or absent for the plain
//   squared error; iso-var=ALPHA applies the output-variance correction to the row scales (the vocabulary head),
//   within the coder's bounds.
//   cone=POOLED[:TAU] codes a routed expert (BANK#EXPERT): INPUT names the moments of the rows routed to that expert,
//   each row scaled by its router weight when it was captured, POOLED the moments of every input row of the bank in
//   the same file; the expert's moments are shrunk towards the pooled ones with strength TAU rows (default by width:
//   512 from K = 2048, 128 below), so a rarely routed expert codes against the pool. An INPUT without rows takes the
//   pool.
// Matrices that read the same INPUT of a file share one inverse factor (it depends on the moments and --damp only):
// it is built at the first of them and released after the last. --no-factor-cache builds one per matrix instead; the
// pack bytes are the same either way.
// --moments needs at least one --heldout gate manifest: statistics whose windows overlap the held-out windows are
// refused (strix/weight/calib_provenance.hpp), so a pack built here can be judged on that gate set.
// Order of the entries: the matrices that read statistics, grouped by --moments file in the order given and in plan
// order inside a file (one file resident at a time), then the others in plan order. The pack bytes depend on the
// checkpoint, the plan, the statistics and the recipe only.
// Prints one JSON line per matrix and a final one for the pack (identity, tag, content identity, first gate).
// --inspect prints the pack line of an existing pack; with --weights the pack must be bound to that checkpoint.
#include "strix/weight/calib_moments.hpp"
#include "strix/weight/calib_provenance.hpp"
#include "strix/weight/pack_source.hpp"
#include "strix/weight/rot_lut_pack_build.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace wei = strix::weight;
namespace rl = strix::weight::rot_lut;

struct PlanLine {
    std::string tensor, role, input, cone;  // cone: the pooled input of a routed expert, or empty
    unsigned bits = 0;
    std::optional<double> iso_var, tau;
    bool done = false;
};

struct Args {
    std::string weights, plan, out, inspect, report;
    std::vector<std::string> moments, heldout;
    rl::build::Recipe recipe;
    bool factor_cache = true;
};

constexpr const char* kUsage =
    "usage: strix-rot-lut-pack-build --weights CHECKPOINT --plan PLAN --out PACK [--moments FILE]... "
    "[--heldout MANIFEST]... [--damp D] [--sweeps N] [--no-feedback] [--no-refit] [--no-factor-cache] [--threads N] "
    "[--report TSV]\n"
    "       strix-rot-lut-pack-build --inspect PACK [--weights CHECKPOINT]\n"
    "plan line: TENSOR BITS ROLE [INPUT|-] [iso-var=ALPHA] [cone=POOLED[:TAU]]";

[[noreturn]] void usage(const std::string& why) { throw std::invalid_argument(why + "\n" + kUsage); }

double number(const std::string& key, const std::string& text, double low, double high) {
    char* end = nullptr;
    const double v = std::strtod(text.c_str(), &end);
    if (end == text.c_str() || *end != '\0' || !(v >= low) || !(v <= high)) usage("bad value for " + key + ": " + text);
    return v;
}

Args parse(int argc, char** argv) {
    Args a;
    a.recipe.threads = std::max(1U, std::thread::hardware_concurrency());
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc) usage("missing value for " + key);
            return argv[++i];
        };
        if (key == "--weights") a.weights = value();
        else if (key == "--plan") a.plan = value();
        else if (key == "--out") a.out = value();
        else if (key == "--inspect") a.inspect = value();
        else if (key == "--report") a.report = value();
        else if (key == "--moments") a.moments.push_back(value());
        else if (key == "--heldout") a.heldout.push_back(value());
        else if (key == "--damp") a.recipe.damp = number(key, value(), 0.0, 1.0);
        else if (key == "--sweeps") a.recipe.options.cd_sweeps = static_cast<unsigned>(number(key, value(), 0.0, 64.0));
        else if (key == "--threads") a.recipe.threads = static_cast<unsigned>(number(key, value(), 1.0, 1024.0));
        else if (key == "--no-feedback") a.recipe.options.feedback = false;
        else if (key == "--no-refit") a.recipe.options.refit = false;
        else if (key == "--no-factor-cache") a.factor_cache = false;
        else usage("unknown argument " + key);
    }
    if (!a.inspect.empty()) {
        if (!a.plan.empty() || !a.out.empty() || !a.moments.empty()) usage("--inspect takes only --weights");
        return a;
    }
    if (a.weights.empty() || a.plan.empty() || a.out.empty()) usage("--weights, --plan and --out are required");
    if (!a.moments.empty() && a.heldout.empty()) usage("--moments requires at least one --heldout gate manifest");
    return a;
}

bool label(std::string_view s) {
    return !s.empty() && s.size() <= 64U && std::ranges::all_of(s, [](unsigned char c) {
        return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.' || c == '@';
    });
}

std::vector<PlanLine> read_plan(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read plan " + path);
    std::vector<PlanLine> plan;
    std::set<std::string> names;
    std::string text;
    for (std::size_t number_of_line = 1; std::getline(in, text); ++number_of_line) {
        for (std::size_t pos = 0; (pos = text.find('#', pos)) != std::string::npos; ++pos) {
            if (pos == 0 || std::isspace(static_cast<unsigned char>(text[pos - 1]))) {
                text.resize(pos);
                break;
            }
        }
        std::istringstream fields(text);
        std::vector<std::string> f;
        for (std::string field; fields >> field;) f.push_back(field);
        if (f.empty()) continue;
        const auto bad = [&](const std::string& why) {
            throw std::runtime_error(path + ":" + std::to_string(number_of_line) + ": " + why);
        };
        if (f.size() < 3U || f.size() > 6U) bad("expected TENSOR BITS ROLE [INPUT|-] [iso-var=ALPHA] [cone=POOLED[:TAU]]");
        PlanLine line;
        line.tensor = f[0];
        if (f[1] != "4" && f[1] != "6") bad("BITS must be 4 or 6");
        line.bits = f[1] == "4" ? 4U : 6U;
        line.role = f[2];
        if (!label(line.role)) bad("ROLE must be a label of [a-z0-9_.@-], at most 64 characters");
        for (std::size_t i = 3; i < f.size(); ++i) {
            constexpr std::string_view iso = "iso-var=", cone = "cone=";
            if (f[i].starts_with(iso)) {
                if (line.iso_var) bad("iso-var given twice");
                line.iso_var = number("iso-var", f[i].substr(iso.size()), 0.0, 1.0);
            } else if (f[i].starts_with(cone)) {
                if (!line.cone.empty()) bad("cone given twice");
                const auto colon = f[i].find(':', cone.size());
                line.cone = f[i].substr(cone.size(), colon == std::string::npos ? colon : colon - cone.size());
                if (line.cone.empty() || line.cone == "-") bad("cone needs the name of the pooled input");
                if (colon != std::string::npos) line.tau = number("cone tau", f[i].substr(colon + 1U), 0.0, 1.0e9);
            } else if (i == 3U) {
                if (f[i] != "-") line.input = f[i];
            } else {
                bad("unexpected field " + f[i]);
            }
        }
        if (!line.cone.empty() && line.input.empty()) bad("cone needs INPUT, the moments of the expert's own rows");
        if (!names.insert(line.tensor).second) bad("duplicate tensor " + line.tensor);
        plan.push_back(std::move(line));
    }
    if (plan.empty()) throw std::runtime_error(path + ": empty plan");
    return plan;
}

std::string hex(const wei::Digest256& d) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string s;
    for (const auto b : d.bytes) {
        s.push_back(digits[b >> 4U]);
        s.push_back(digits[b & 15U]);
    }
    return s;
}

// A JSON string body for names taken from files (quotes, backslashes and control bytes escaped).
std::string json(std::string_view s) {
    std::string out;
    for (const char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(c);
        } else if (static_cast<unsigned char>(c) < 32U) {
            char buffer[8];
            std::snprintf(buffer, sizeof(buffer), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
            out += buffer;
        } else {
            out.push_back(c);
        }
    }
    return out;
}

int print_pack(const std::string& path, const wei::Digest256* checkpoint) {
    wei::LowbitPack pack;
    const auto opened = checkpoint ? wei::LowbitPack::open_host(path, *checkpoint, pack) : wei::LowbitPack::inspect(path, pack);
    if (!opened) throw std::runtime_error(opened.detail);
    rl::PackSummary summary;
    if (const auto status = rl::summarise(pack, summary); !status) throw std::runtime_error(status.detail);
    if (const auto status = pack.verify_identity(); !status) throw std::runtime_error(status.detail);
    if (const auto status = pack.verify_payloads(); !status) throw std::runtime_error(status.detail);
    for (const auto& e : pack.entries()) {
        rl::PackMatrix matrix;
        if (const auto status = rl::bind_matrix(pack, e.tensor, matrix); !status) throw std::runtime_error(status.detail);
    }
    std::printf("{\"pack\":\"%s\",\"identity\":\"%s\",\"tag\":\"%s\",\"content_identity\":\"%s\",\"checkpoint\":\"%s\","
                "\"checkpoint_verified\":%s,\"first_gate\":\"%s\",\"lut4_entries\":%zu,\"lut6_entries\":%zu,\"weights\":%llu,"
                "\"payload_bytes\":%llu,\"bits_per_weight\":%.4f}\n",
                json(path).c_str(), summary.identity.c_str(), summary.tag.c_str(), hex(pack.identity()).c_str(),
                hex(pack.checkpoint()).c_str(), checkpoint ? "true" : "false", std::string(summary.first_gate).c_str(),
                summary.lut4_entries, summary.lut6_entries, static_cast<unsigned long long>(summary.weights),
                static_cast<unsigned long long>(summary.payload_bytes), summary.bits_per_weight());
    return 0;
}

struct Statistics {
    wei::calib::MomentSet set;
    wei::Digest256 digest{};
};

// The inverse factors of one statistics file that later plan lines will read again: built at the first use of an
// input, dropped after its last. Without the cache every matrix builds its own (uses stays empty).
struct FactorCache {
    struct Slot {
        std::shared_ptr<const rl::calib::Factor> factor;
        std::size_t uses = 0;  // plan lines still to code against this input
    };
    std::map<std::string, Slot> inputs;
};

Statistics read_statistics(const std::string& path, const wei::calib::Provenance& heldout) {
    std::shared_ptr<const wei::Source> file;
    if (const auto status = wei::open_source(path, file); !status)
        throw std::runtime_error("open calibration moments: " + status.detail);
    auto stream = wei::source_stream(file);
    Statistics out{wei::calib::MomentSet::read(*stream, path, std::numeric_limits<std::size_t>::max()), {}};
    if (const auto status = wei::digest_slice({file, {0, file->size()}}, out.digest); !status)
        throw std::runtime_error("digest calibration moments: " + status.detail);
    wei::calib::require_separation(out.set.provenance(), nullptr, heldout);
    return out;
}

int build(const Args& a) {
    auto plan = read_plan(a.plan);
    if (std::filesystem::exists(std::filesystem::symlink_status(a.out))) throw std::invalid_argument("output already exists: " + a.out);
    wei::PackCheckpoint checkpoint;
    if (const auto status = wei::PackCheckpoint::open(a.weights, checkpoint); !status)
        throw std::runtime_error("index " + a.weights + ": " + status.detail);
    // Every matrix resolves and has an admitted shape before the checkpoint is hashed or anything is written.
    for (const auto& line : plan) {
        wei::PackMatrixSource source;
        if (const auto status = wei::resolve_pack_matrix(checkpoint, line.tensor, source); !status)
            throw std::runtime_error(line.tensor + ": " + status.detail);
        std::uint64_t bytes = 0;
        if (const auto status = wei::rot_lut_payload_bytes(rl::storage_of(line.bits), source.rows, source.columns, bytes); !status)
            throw std::runtime_error(line.tensor + ": " + status.detail);
        if (!line.input.empty() && a.moments.empty()) throw std::runtime_error(line.tensor + ": input " + line.input + " needs --moments");
    }
    wei::Digest256 checkpoint_digest{};
    if (const auto status = checkpoint.digest(checkpoint_digest); !status)
        throw std::runtime_error("checkpoint digest: " + status.detail);
    std::vector<std::string_view> names;
    for (const auto& line : plan) names.push_back(line.tensor);
    wei::LowbitPackWriter writer(checkpoint_digest, a.out, names, wei::PackVersion::checked);
    std::ofstream report;
    if (!a.report.empty()) {
        if (std::filesystem::exists(std::filesystem::symlink_status(a.report))) throw std::invalid_argument("report already exists: " + a.report);
        report.open(a.report);
        if (!report) throw std::runtime_error("cannot open report " + a.report);
        report << "tensor\trole\tbits\trows\tcolumns\tinput\tbits_per_weight\trel_weight_error\trel_output_error\n";
    }

    const auto code = [&](PlanLine& line, const Statistics* statistics, FactorCache* cache) {
        wei::PackMatrixSource source;
        if (const auto status = wei::resolve_pack_matrix(checkpoint, line.tensor, source); !status)
            throw std::runtime_error(line.tensor + ": " + status.detail);
        std::vector<float> w;
        wei::Digest256 source_digest{};
        if (const auto status = source.decode(w, &source_digest); !status) throw std::runtime_error(line.tensor + ": " + status.detail);
        rl::build::Recipe recipe = a.recipe;
        recipe.bits = line.bits;
        recipe.iso_var = line.iso_var;
        std::shared_ptr<const rl::calib::Factor> factor;
        wei::Digest256 calibration{};
        bool factor_reused = false;
        double tau = 0.0;
        if (statistics) {
            const auto full = [&](const std::string& name) {
                const auto* input = statistics->set.find(name);
                if (!input) throw std::runtime_error(line.tensor + ": input " + name + " is not in the statistics file of " + line.input);
                if (input->layout != wei::calib::MomentLayout::full || input->width != source.columns)
                    throw std::runtime_error(line.tensor + ": input " + name + " needs full moments of width " +
                                             std::to_string(source.columns));
                return input;
            };
            const auto* input = full(line.input);
            if (!line.cone.empty()) {
                // A routed expert: its own moments (none when no row was routed to it) shrunk towards the bank's.
                const auto* pooled = full(line.cone);
                wei::calib::require_rows(*pooled, "calibration");
                tau = line.tau.value_or(rl::calib::cone_tau(source.columns));
                auto moments = rl::build::cone_moments(input->rows != 0U ? input->h : std::vector<double>{}, input->rows, pooled->h,
                                                       source.columns, tau, recipe.damp);
                factor = std::make_shared<const rl::calib::Factor>(
                    rl::build::make_factor(std::move(moments), source.columns, 0.0, recipe.threads));
                const rl::build::Cone cone{line.cone, tau};
                calibration = rl::build::calibration_identity(statistics->digest, line.input, recipe, &cone);
            } else {
                wei::calib::require_rows(*input, "calibration");
                if (cache) {
                    const auto slot = cache->inputs.find(line.input);
                    if (slot != cache->inputs.end()) {
                        if (slot->second.factor) {
                            factor = slot->second.factor;
                            factor_reused = true;
                        } else {
                            factor = std::make_shared<const rl::calib::Factor>(
                                rl::build::make_factor(input->h, source.columns, recipe.damp, recipe.threads));
                            slot->second.factor = factor;
                        }
                        if (--slot->second.uses == 0U) cache->inputs.erase(slot);
                    }
                }
                if (!factor) {
                    factor = std::make_shared<const rl::calib::Factor>(
                        rl::build::make_factor(input->h, source.columns, recipe.damp, recipe.threads));
                }
                calibration = rl::build::calibration_identity(statistics->digest, line.input, recipe);
            }
        }
        auto coded = rl::build::code_matrix(w, source.rows, source.columns, factor.get(), recipe);
        factor.reset();
        std::printf("{\"tensor\":\"%s\",\"role\":\"%s\",\"identity\":\"%s\",\"outputs\":%zu,\"inputs\":%zu,"
                    "\"bits_per_weight\":%.4f,\"payload_bytes\":%zu,\"table\":[",
                    json(line.tensor).c_str(), line.role.c_str(), std::string(rl::identity_of(line.bits)).c_str(), coded.rows,
                    coded.columns, coded.bits_per_weight(), coded.entry.payload.size());
        for (std::size_t i = 0; i < coded.table.size(); ++i) std::printf("%s%d", i ? "," : "", coded.table[i]);
        std::printf("],\"input\":\"%s\",\"relative_weight_error\":%.6e", json(line.input).c_str(), coded.relative_weight_error);
        if (coded.calibrated)
            std::printf(",\"damp\":%g,\"factor_identity_error\":%.3e,\"factor_reused\":%s,\"relative_output_error\":%.6e",
                        recipe.damp, coded.factor_identity_error, factor_reused ? "true" : "false", coded.relative_output_error);
        if (!line.cone.empty()) std::printf(",\"cone\":\"%s\",\"cone_tau\":%g", json(line.cone).c_str(), tau);
        if (recipe.iso_var) std::printf(",\"iso_var_alpha\":%g,\"iso_var_mean_factor\":%.6f", *recipe.iso_var, coded.iso_var_mean_factor);
        std::printf("}\n");
        std::fflush(stdout);
        if (report.is_open()) {
            report << line.tensor << '\t' << line.role << '\t' << line.bits << '\t' << coded.rows << '\t' << coded.columns << '\t'
                   << (line.input.empty() ? "-" : line.input) << '\t' << coded.bits_per_weight() << '\t'
                   << coded.relative_weight_error << '\t';
            if (coded.calibrated) report << coded.relative_output_error;
            else report << '-';
            report << '\n';
        }
        rl::build::add_matrix(writer, line.tensor, line.role, source_digest, calibration, std::move(coded));
        line.done = true;
    };

    if (!a.moments.empty()) {
        wei::calib::Provenance heldout;
        for (const auto& manifest : a.heldout) heldout.add_manifest(manifest);
        for (const auto& path : a.moments) {
            const Statistics statistics = read_statistics(path, heldout);
            // An input read by more than one matrix of this file keeps its factor until the last of them.
            FactorCache cache;
            if (a.factor_cache) {
                for (const auto& line : plan)
                    if (!line.done && !line.input.empty() && line.cone.empty() && statistics.set.find(line.input))
                        ++cache.inputs[line.input].uses;
                std::erase_if(cache.inputs, [](const auto& entry) { return entry.second.uses < 2U; });
            }
            for (auto& line : plan)
                if (!line.done && !line.input.empty() && statistics.set.find(line.input)) code(line, &statistics, &cache);
        }
    }
    for (auto& line : plan) {
        if (line.done) continue;
        if (!line.input.empty()) throw std::runtime_error(line.tensor + ": no --moments file holds input " + line.input);
        code(line, nullptr, nullptr);
    }
    if (const auto status = writer.finish(); !status) throw std::runtime_error(status.detail);
    if (report.is_open()) {
        report.close();
        if (!report) throw std::runtime_error("short write of " + a.report);
    }
    // Re-open what was published: the line below describes the file a loader will read.
    return print_pack(a.out, &checkpoint_digest);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args a = parse(argc, argv);
        if (a.inspect.empty()) return build(a);
        if (a.weights.empty()) return print_pack(a.inspect, nullptr);
        wei::PackCheckpoint checkpoint;
        if (const auto status = wei::PackCheckpoint::open(a.weights, checkpoint); !status)
            throw std::runtime_error("index " + a.weights + ": " + status.detail);
        wei::Digest256 digest{};
        if (const auto status = checkpoint.digest(digest); !status) throw std::runtime_error("checkpoint digest: " + status.detail);
        return print_pack(a.inspect, &digest);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strix-rot-lut-pack-build: %s\n", e.what());
        return 1;
    }
}
