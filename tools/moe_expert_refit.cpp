#include "moe_expert_refit_seed.hpp"

#include "strix/serve/json.hpp"
#include "strix/weight/calib_moments.hpp"
#include "strix/weight/formats/affine4_slab.hpp"
#include "strix/weight/host_lowbit_gptq.hpp"
#include "strix/weight/pack_source.hpp"

#include <charconv>
#include <limits>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>

namespace {

namespace fs = std::filesystem;
namespace wei = strix::weight;
namespace ms = wei::microscaled;
namespace calib = wei::calib;
namespace fit = strix::moe_refit;
using strix::serve::Json;

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

void check(const wei::Status& status) {
    require(static_cast<bool>(status), status.detail);
}

const Json& field(const Json& value, std::string_view key) {
    if (const auto* item = value.find(key)) return *item;
    throw std::runtime_error("missing plan field " + std::string(key));
}

struct Options {
    fs::path plan, output;
    std::string moments, heldout, evaluation;
    unsigned threads = 1, sweeps = 2, min_rows = 1;
    bool require_all = false;
};

constexpr auto kUsage = "usage: strix-moe-expert-refit seed PLAN OUT_DIR [--threads N]\n"
                        "       strix-moe-expert-refit PLAN FIT_MOMENTS GATE_MANIFEST OUT_DIR "
                        "[--eval FILE] [--threads N] [--sweeps N] [--min-rows N] [--require-all]";

Options options(int argc, char** argv) {
    require(argc >= 5, kUsage);
    Options out;
    out.plan = argv[1];
    out.moments = argv[2];
    out.heldout = argv[3];
    out.output = fs::absolute(argv[4]).lexically_normal();
    require(out.output.has_filename() && out.output.filename() != ".", "output must name a new directory");
    std::set<std::string_view> specified;
    for (int i = 5; i < argc; ++i) {
        const std::string_view key(argv[i]);
        require(specified.insert(key).second, "duplicate option " + std::string(key));
        if (key == "--require-all") {
            out.require_all = true;
            continue;
        }
        require(i + 1 < argc, "missing value for " + std::string(key));
        const std::string_view text(argv[++i]);
        if (key == "--eval") {
            require(!text.empty(), "empty evaluation path");
            out.evaluation = text;
            continue;
        }
        unsigned value = 0;
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
        require(error == std::errc{} && end == text.data() + text.size() && value > 0U,
                "invalid positive integer for " + std::string(key));
        if (key == "--threads" && value <= 256U) out.threads = value;
        else if (key == "--sweeps" && value <= 16U) out.sweeps = value;
        else if (key == "--min-rows") out.min_rows = value;
        else throw std::runtime_error("unknown option or value outside range: " + std::string(key));
    }
    return out;
}

class OutputDirectory {
public:
    explicit OutputDirectory(fs::path final) : final_(std::move(final)), stage_(final_) {
        stage_ += ".tmp";
        require(!fs::exists(fs::symlink_status(final_)), "output directory already exists");
        require(fs::create_directory(stage_), "staging directory already exists: " + stage_.string());
    }

    ~OutputDirectory() {
        if (!published_) {
            std::error_code error;
            fs::remove_all(stage_, error);
        }
    }

    const fs::path& path() const { return stage_; }

    void publish() {
        require(!fs::exists(fs::symlink_status(final_)), "output directory already exists");
        fs::rename(stage_, final_);
        published_ = true;
    }

private:
    fs::path final_, stage_;
    bool published_ = false;
};

wei::TensorIndex index(const fs::path& path) {
    std::shared_ptr<const wei::Source> source;
    check(wei::open_source(path.string(), source));
    wei::TensorIndex result;
    check(wei::index_safetensors(std::move(source), result));
    return result;
}

void copy_bank(const wei::Source& source, const fs::path& destination) {
    require(!fs::exists(destination), "staged bank path already exists");
    std::ofstream out(destination, std::ios::binary);
    require(static_cast<bool>(out), "cannot create staged bank");
    std::vector<wei::Byte> buffer(8U << 20U);
    for (std::uint64_t offset = 0; offset < source.size();) {
        const auto count = std::min<std::uint64_t>(buffer.size(), source.size() - offset);
        check(source.read({offset, count}, std::span(buffer).first(count)));
        out.write(reinterpret_cast<const char*>(buffer.data()), static_cast<std::streamsize>(count));
        if (!out) throw std::runtime_error("cannot copy staged bank");
        offset += count;
    }
    out.close();
    require(static_cast<bool>(out), "cannot close copied bank");
}

const wei::RawTensor* tensor(const wei::TensorIndex& bank, const std::string& name) {
    const auto found = std::ranges::find(bank.tensors, name, &wei::RawTensor::name);
    require(found != bank.tensors.end(), "missing bank tensor " + name);
    return &*found;
}

void expect(const wei::RawTensor& tensor, std::string_view dtype, std::vector<std::uint64_t> shape) {
    require(tensor.wire_dtype == dtype && tensor.extents == shape, "invalid type or shape for " + tensor.name);
}

struct Projection {
    std::string prefix, consumer, shared_consumer;
    ms::Affine4SlabSource planes;
    ms::Affine4SlabLayout layout;
    wei::Slice reference, reference_scales;
    bool interleave_reference = false;
};

void require_expert_pattern(std::string_view pattern) {
    constexpr std::string_view placeholder = "{expert}";
    const auto index = pattern.find(placeholder);
    require(index != std::string_view::npos && pattern.find(placeholder, index + placeholder.size()) == std::string_view::npos,
            "consumer pattern needs exactly one {expert}: " + std::string(pattern));
}

Projection bind_projection(const Json& spec, const wei::TensorIndex* bank, const fs::path& root,
                           std::map<fs::path, wei::PackCheckpoint>& references) {
    Projection out;
    out.prefix = field(spec, "prefix").as_string();
    out.consumer = field(spec, "consumer").as_string();
    require_expert_pattern(out.consumer);
    if (const auto* shared = spec.find("shared_consumer")) {
        out.shared_consumer = shared->as_string();
        require_expert_pattern(out.shared_consumer);
    }
    if (const auto* order = spec.find("reference_order")) {
        require(order->as_string() == "same" || order->as_string() == "split-to-interleaved",
                "reference_order must be same or split-to-interleaved");
        out.interleave_reference = order->as_string() == "split-to-interleaved";
    }
    const auto path = (root / field(spec, "reference").as_string()).lexically_normal();
    auto [reference, opened] = references.try_emplace(path);
    if (opened) check(wei::PackCheckpoint::open(path.string(), reference->second));
    const auto& name = field(spec, "tensor").as_string();
    const auto* target = reference->second.find(name);
    require(target && target->extents.size() == 3U, "missing or invalid reference tensor " + name);
    const auto experts = target->extents[0], rows = target->extents[1], columns = target->extents[2];
    out.layout = ms::Affine4SlabLayout::make(experts, rows, columns, ms::RowOrder::contiguous);
    require(out.layout.valid() && rows <= std::numeric_limits<std::size_t>::max() / columns / sizeof(float),
            "invalid affine4 slab geometry for " + out.prefix);
    require(!out.interleave_reference || rows % 2U == 0U, "interleaved projection needs an even row count");
    out.reference = target->payload;
    if (const auto* scale_name = spec.find("reference_scales")) {
        const auto* scales = reference->second.find(scale_name->as_string());
        require(scales && columns % ms::kMxfp8BlockColumns == 0U, "missing or invalid MXFP8 scale tensor " + name);
        expect(*target, "F8_E4M3", {experts, rows, columns});
        expect(*scales, "U8", {experts, rows, columns / ms::kMxfp8BlockColumns});
        out.reference_scales = scales->payload;
    } else {
        expect(*target, "BF16", {experts, rows, columns});
    }

    if (bank) {
        const auto* codes = tensor(*bank, out.prefix + ".packed");
        const auto* tags = tensor(*bank, out.prefix + ".tags");
        const auto* scales = tensor(*bank, out.prefix + ".scales");
        const auto* table = tensor(*bank, out.prefix + ".table");
        expect(*codes, "U8", {experts, rows, columns / 2U});
        expect(*tags, "U8", {experts, rows, columns / fit::kGroup});
        expect(*scales, "F16", {experts, rows});
        expect(*table, "F16", {experts, fit::kEntries, 2U});
        out.planes = {codes->payload, tags->payload, scales->payload, table->payload};
    }
    return out;
}

std::string expert_name(std::string pattern, std::size_t expert) {
    constexpr std::string_view placeholder = "{expert}";
    return pattern.replace(pattern.find(placeholder), placeholder.size(), std::to_string(expert));
}

class Inputs {
public:
    explicit Inputs(const calib::MomentSet& set) {
        for (const auto& input : set.inputs())
            for (const auto& consumer : input.consumers)
                require(map_.emplace(consumer, &input).second, "duplicate moments for consumer " + consumer);
    }

    const calib::InputMoments* find(const std::string& name) const {
        const auto at = map_.find(name);
        return at == map_.end() ? nullptr : at->second;
    }

private:
    std::map<std::string, const calib::InputMoments*, std::less<>> map_;
};

struct Weights {
    std::uint64_t rows = 0;
    std::vector<double> diagonal;
};

Weights projection_weights(const Inputs& inputs, const Projection& projection, std::size_t expert) {
    const auto name = expert_name(projection.consumer, expert);
    const auto* input = inputs.find(name);
    if (!projection.shared_consumer.empty()) {
        const auto* peer = inputs.find(expert_name(projection.shared_consumer, expert));
        require((!input && !peer) || (input && peer && input->width == peer->width && input->layout == peer->layout &&
                    input->window_rows == peer->window_rows && input->h == peer->h),
                "fused projection consumers have different moments: " + name);
    }
    if (!input || input->rows == 0U) return {};
    calib::require_rows(*input, "refit");
    require(input->width == projection.layout.columns, "moments width mismatch: " + name);
    Weights result{input->rows, {}};
    double total = 0.0;
    for (std::size_t i = 0; i < input->width; ++i) {
        const auto value = input->diagonal(i);
        require(std::isfinite(value) && value >= 0.0, "invalid diagonal moment: " + name);
        total += value;
        result.diagonal.push_back(value);
    }
    require(total > 0.0 && std::isfinite(total), "no positive channel energy: " + name);
    return result;
}

wei::Slice expert_slice(const wei::Slice& plane, std::size_t expert, std::uint64_t bytes) {
    wei::Slice result;
    check(wei::subslice(plane, {expert * bytes, bytes}, result));
    return result;
}

std::vector<std::uint8_t> read(const wei::Slice& slice) {
    std::vector<std::uint8_t> bytes(slice.range.bytes);
    check(wei::read_slice(slice, std::as_writable_bytes(std::span(bytes))));
    return bytes;
}

std::vector<float> reference_expert(const Projection& projection, std::size_t expert) {
    const auto& shape = projection.layout;
    const auto elements = shape.rows * shape.columns;
    const bool mxfp8 = projection.reference_scales.source != nullptr;
    const auto bytes = read(expert_slice(projection.reference, expert, elements * (mxfp8 ? 1U : 2U)));
    std::vector<std::uint8_t> scales;
    const auto scale_width = shape.columns / ms::kMxfp8BlockColumns;
    if (mxfp8)
        scales = read(expert_slice(projection.reference_scales, expert, shape.rows * scale_width));
    std::vector<float> result(elements);
    const auto order = projection.interleave_reference ? ms::RowOrder::interleaved_halves : ms::RowOrder::contiguous;
    for (std::size_t row = 0; row < shape.rows; ++row) {
        const auto physical = ms::physical_row(order, shape.rows, row);
        auto dst = std::span(result).subspan(physical * shape.columns, shape.columns);
        if (mxfp8) {
            ms::decode_mxfp8_row(std::span(bytes).subspan(row * shape.columns, shape.columns),
                                 std::span(scales).subspan(row * scale_width, scale_width), dst);
        } else {
            for (std::size_t col = 0; col < shape.columns; ++col) {
                const auto bits = fit::load16(bytes.data() + (row * shape.columns + col) * 2U);
                dst[col] = fit::fp::u2f(std::uint32_t{bits} << 16U);
            }
        }
    }
    require(mxfp8 || std::ranges::all_of(result, [](float v) { return std::isfinite(v); }), "nonfinite BF16 reference");
    return result;
}

void patch(std::fstream& file, const wei::Slice& slice, std::span<const std::uint8_t> bytes) {
    file.seekp(static_cast<std::streamoff>(slice.range.offset));
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    require(static_cast<bool>(file), "cannot patch staged expert plane");
}

struct Result {
    std::uint64_t fit_rows = 0, eval_rows = 0;
    double fit_before = 0.0, fit_after = 0.0, eval_before = 0.0, eval_after = 0.0;
    bool fitted = false;
    bool changed = false;
};

Result process_expert(const Options& opts, const Projection& projection, const Inputs& fit_inputs,
                      const Inputs* eval_inputs, std::size_t expert, std::fstream& file, std::mutex& writer) {
    const auto fit_weight = projection_weights(fit_inputs, projection, expert);
    const auto eval_weight = eval_inputs ? projection_weights(*eval_inputs, projection, expert) : Weights{};
    Result result{fit_weight.rows, eval_weight.rows};
    const auto& shape = projection.layout;
    const auto codes_part = expert_slice(projection.planes.codes, expert, shape.code_stride);
    const auto tags_part = expert_slice(projection.planes.tags, expert, shape.tags);
    const auto table_part = expert_slice(projection.planes.table, expert, ms::kAffine4TableBytes);
    auto codes = read(codes_part);
    auto tags = read(tags_part);
    auto table = read(table_part);
    const auto scales = read(expert_slice(projection.planes.row_scales, expert, shape.row_scales));
    fit::ExpertImage image(shape.rows, shape.columns, codes, tags, scales, table);
    if (fit_weight.rows < opts.min_rows) {
        require(!opts.require_all, "too few calibration rows for " + expert_name(projection.consumer, expert));
        return result;
    }

    const auto reference = reference_expert(projection, expert);
    result.fit_before = image.score(reference, fit_weight.diagonal);
    if (eval_weight.rows) result.eval_before = image.score(reference, eval_weight.diagonal);
    image.fit(reference, fit_weight.diagonal, opts.sweeps);
    result.fit_after = image.score(reference, fit_weight.diagonal);
    if (eval_weight.rows) result.eval_after = image.score(reference, eval_weight.diagonal);
    result.fitted = true;
    if (result.fit_after < result.fit_before) {
        const std::lock_guard lock(writer);
        patch(file, codes_part, codes);
        patch(file, tags_part, tags);
        patch(file, table_part, table);
        result.changed = true;
    } else {
        result.fit_after = result.fit_before;
        result.eval_after = result.eval_before;
    }
    return result;
}

Json report(const Projection& projection, const std::vector<Result>& results) {
    Json experts = Json::array();
    std::uint64_t fitted = 0, changed = 0, evaluated = 0;
    double fit_before = 0, fit_after = 0, eval_before = 0, eval_after = 0;
    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        Json row(Json::Object{{"expert", static_cast<std::uint64_t>(i)}, {"fit_rows", r.fit_rows},
                              {"eval_rows", r.eval_rows}, {"changed", r.changed}});
        if (r.fitted) {
            ++fitted;
            changed += r.changed;
            fit_before += r.fit_before;
            fit_after += r.fit_after;
            row.set("fit_before", r.fit_before);
            row.set("fit_after", r.fit_after);
            if (r.eval_rows) {
                ++evaluated;
                eval_before += r.eval_before;
                eval_after += r.eval_after;
                row.set("eval_before", r.eval_before);
                row.set("eval_after", r.eval_after);
            }
        }
        experts.push(std::move(row));
    }
    Json out(Json::Object{{"projection", projection.prefix}, {"fitted", fitted}, {"changed", changed},
                          {"fit_before", fit_before}, {"fit_after", fit_after}, {"evaluated", evaluated},
                          {"experts", std::move(experts)}});
    if (evaluated) {
        out.set("eval_before", eval_before);
        out.set("eval_after", eval_after);
    }
    return out;
}

Json process_bank(const Options& opts, const Json& spec, const fs::path& output, const Inputs& fit_inputs,
                  const Inputs* eval_inputs, std::set<fs::path>& names) {
    const auto root = fs::absolute(opts.plan).parent_path();
    const auto source = root / field(spec, "source").as_string();
    const auto name = source.filename();
    require(name.extension() == ".safetensors" && names.insert(name).second, "invalid or repeated bank " + name.string());
    const auto bank = index(source);
    const auto staged = output / name;
    std::map<fs::path, wei::PackCheckpoint> references;
    std::vector<Projection> projections;
    std::set<std::string> prefixes;
    for (const auto& item : field(spec, "projections").as_array()) {
        auto projection = bind_projection(item, &bank, root, references);
        require(prefixes.insert(projection.prefix).second, "duplicate projection " + projection.prefix);
        projections.push_back(std::move(projection));
    }
    require(!projections.empty(), "bank plan has no projections");
    copy_bank(*bank.owner, staged);
    std::fstream file(staged, std::ios::binary | std::ios::in | std::ios::out);
    require(static_cast<bool>(file), "cannot update staged bank");
    Json reports = Json::array();
    std::mutex writer;
    for (const auto& projection : projections) {
        std::vector<Result> results(projection.layout.experts);
        wei::lowbit::gptq::detail::parallel_for(results.size(), opts.threads, [&](std::size_t expert) {
            results[expert] = process_expert(opts, projection, fit_inputs, eval_inputs, expert, file, writer);
        });
        reports.push(report(projection, results));
    }
    file.close();
    require(static_cast<bool>(file), "cannot close staged bank");
    return Json::Object{{"bank", name.string()}, {"projections", std::move(reports)}};
}

Json read_plan(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    require(static_cast<bool>(file), "cannot open refit plan");
    const std::string text((std::istreambuf_iterator<char>(file)), {});
    const auto plan = strix::serve::parse_json_unique(text);
    require(field(plan, "format").as_string() == "strix-moe-affine4-refit/v1", "unknown refit plan format");
    require(!field(plan, "banks").as_array().empty(), "refit plan has no banks");
    return plan;
}

struct SeedPlanes {
    std::array<std::uint64_t, 4> offsets{};
};

Json seed_bank(const Json& spec, const fs::path& output, const fs::path& root, unsigned threads,
               std::map<fs::path, wei::PackCheckpoint>& references, std::set<fs::path>& names) {
    const auto name = fs::path(field(spec, "source").as_string()).filename();
    require(name.extension() == ".safetensors" && names.insert(name).second, "invalid or repeated bank " + name.string());
    std::vector<Projection> projections;
    std::vector<SeedPlanes> planes;
    std::set<std::string> prefixes;
    Json header = Json::object();
    const auto& metadata = field(spec, "metadata");
    for (const auto& [key, value] : metadata.as_object()) (void)value.as_string();
    header.set("__metadata__", metadata);
    std::uint64_t extent = 0;
    for (const auto& item : field(spec, "projections").as_array()) {
        auto proj = bind_projection(item, nullptr, root, references);
        require(prefixes.insert(proj.prefix).second, "duplicate projection " + proj.prefix);
        const auto& shape = proj.layout;
        SeedPlanes image;
        const auto add = [&](unsigned i, const char* suffix, const char* dtype, std::uint64_t bytes, Json::Array dims) {
            require(bytes <= std::uint64_t{std::numeric_limits<std::streamoff>::max()} - extent, "bank too large");
            header.set(proj.prefix + suffix,
                       Json::Object{{"dtype", dtype}, {"shape", std::move(dims)},
                                    {"data_offsets", Json::Array{extent, extent + bytes}}});
            image.offsets[i] = extent;
            extent += bytes;
        };
        const auto experts = static_cast<std::uint64_t>(shape.experts);
        const auto rows = static_cast<std::uint64_t>(shape.rows);
        const auto columns = static_cast<std::uint64_t>(shape.columns);
        add(0U, ".packed", "U8", shape.code_bytes(), {experts, rows, columns / 2U});
        add(1U, ".tags", "U8", experts * shape.tags, {experts, rows, columns / fit::kGroup});
        add(2U, ".scales", "F16", experts * shape.row_scales, {experts, rows});
        add(3U, ".table", "F16", experts * ms::kAffine4TableBytes, {experts, std::uint64_t{fit::kEntries}, std::uint64_t{2}});
        projections.push_back(std::move(proj));
        planes.push_back(image);
    }
    require(!projections.empty(), "bank plan has no projections");
    auto text = header.dump();
    text.append((8U - text.size() % 8U) % 8U, ' ');
    const auto start = 8U + text.size();
    require(extent <= std::uint64_t{std::numeric_limits<std::streamoff>::max()} - start, "bank too large");
    const auto path = output / name;
    std::fstream file(path, std::ios::binary | std::ios::out | std::ios::trunc);
    require(static_cast<bool>(file), "cannot create seed bank");
    for (unsigned i = 0; i < 8U; ++i)
        file.put(static_cast<char>(std::uint64_t{text.size()} >> (i * 8U)));
    file.write(text.data(), static_cast<std::streamsize>(text.size()));
    require(static_cast<bool>(file), "cannot write seed header");

    std::mutex writer;
    Json reports = Json::array();
    for (std::size_t p = 0; p < projections.size(); ++p) {
        const auto& proj = projections[p];
        const auto& shape = proj.layout;
        std::vector<fit::SeedError> errors(shape.experts);
        wei::lowbit::gptq::detail::parallel_for(errors.size(), threads, [&](std::size_t expert) {
            const auto reference = reference_expert(proj, expert);
            std::vector<std::uint8_t> codes(shape.code_stride), tags(shape.tags), scales(shape.row_scales);
            std::array<std::uint8_t, ms::kAffine4TableBytes> table{};
            errors[expert] = fit::seed_expert(shape.columns, reference, codes, tags, scales, table);
            const std::lock_guard lock(writer);
            const auto write = [&](unsigned i, std::span<const std::uint8_t> bytes) {
                file.seekp(static_cast<std::streamoff>(start + planes[p].offsets[i] + expert * bytes.size()));
                file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
                require(static_cast<bool>(file), "cannot write seed expert");
            };
            write(0U, codes);
            write(1U, tags);
            write(2U, scales);
            write(3U, table);
        });
        double squared_error = 0.0, energy = 0.0;
        for (const auto& error : errors) {
            squared_error += error.squared_error;
            energy += error.energy;
        }
        reports.push(Json::Object{{"projection", proj.prefix}, {"values", std::uint64_t{shape.code_bytes()} * 2U},
                                   {"squared_error", squared_error}, {"energy", energy}});
        std::cout << name.string() << ' ' << proj.prefix << " relative_rms "
                  << (energy > 0.0 ? std::sqrt(squared_error / energy) : 0.0) << std::endl;
    }
    file.close();
    require(static_cast<bool>(file), "cannot close seed bank");
    require(fs::file_size(path) == start + extent, "incomplete seed bank");
    return Json::Object{{"bank", name.string()}, {"bytes", start + extent}, {"projections", std::move(reports)}};
}

void seed(int argc, char** argv) {
    require(argc == 4 || (argc == 6 && std::string_view(argv[4]) == "--threads"), kUsage);
    unsigned threads = 1;
    if (argc == 6) {
        const std::string_view value(argv[5]);
        const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), threads);
        require(error == std::errc{} && end == value.data() + value.size() && threads > 0U && threads <= 256U,
                "invalid seed thread count");
    }
    const auto plan = read_plan(argv[2]);
    const auto root = fs::absolute(argv[2]).parent_path();
    OutputDirectory output(fs::absolute(argv[3]).lexically_normal());
    std::set<fs::path> names;
    std::map<fs::path, wei::PackCheckpoint> references;
    Json reports = Json::array();
    for (const auto& bank : field(plan, "banks").as_array())
        reports.push(seed_bank(bank, output.path(), root, threads, references, names));
    const Json receipt = Json::Object{{"format", "strix-moe-affine4-seed/v1"}, {"banks", std::move(reports)}};
    std::ofstream out(output.path() / "seed.json");
    out << receipt.dump() << '\n';
    out.close();
    require(static_cast<bool>(out), "cannot write seed receipt");
    output.publish();
}

void run(const Options& opts) {
    const auto plan = read_plan(opts.plan);
    const auto& banks = field(plan, "banks").as_array();
    const auto moments = calib::MomentSet::read(opts.moments);
    std::optional<calib::MomentSet> evaluation;
    if (!opts.evaluation.empty()) evaluation.emplace(calib::MomentSet::read(opts.evaluation));
    calib::Provenance heldout;
    heldout.add_manifest(opts.heldout);
    calib::require_separation(moments.provenance(), evaluation ? &evaluation->provenance() : nullptr, heldout);
    const Inputs fit_inputs(moments);
    std::optional<Inputs> eval_inputs;
    if (evaluation) eval_inputs.emplace(*evaluation);

    OutputDirectory output(opts.output);
    std::set<fs::path> names;
    Json reports = Json::array();
    for (const auto& bank : banks)
        reports.push(process_bank(opts, bank, output.path(), fit_inputs, eval_inputs ? &*eval_inputs : nullptr, names));
    const Json receipt = Json::Object{{"format", "strix-moe-affine4-refit/v1"},
                                      {"objective", "diagonal activation-weighted projection squared error"},
                                      {"sweeps", std::uint64_t{opts.sweeps}}, {"min_rows", std::uint64_t{opts.min_rows}},
                                      {"banks", std::move(reports)}};
    std::ofstream out(output.path() / "refit.json");
    out << receipt.dump() << '\n';
    out.close();
    require(static_cast<bool>(out), "cannot write refit receipt");
    output.publish();
    std::cout << "Wrote " << opts.output.string() << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << kUsage << '\n';
        return 0;
    }
    try {
        if (argc >= 2 && std::string_view(argv[1]) == "seed") seed(argc, argv);
        else run(options(argc, argv));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "strix-moe-expert-refit: " << e.what() << '\n';
        return 1;
    }
}
