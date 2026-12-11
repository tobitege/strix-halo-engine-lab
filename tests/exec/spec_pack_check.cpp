// Admits an executable TOML spec (models/spec/*.toml) against a real checkpoint: indexes the GGUF parts (headers
// only, no tensor bytes are read) and runs graph::load_model_decl, which refuses any missing, unknown, misshaped or
// misformatted tensor, then lowers the admitted declaration onto the HIP catalogue.
// A part may be preceded by --drop PREFIX (repeatable): tensors whose name starts with PREFIX belong to another spec
// and are left out of the index. A spec can claim them itself instead ([source.ignore], quoted tensor-name keys:
// hy4-flash ignores its drafter block "blk.42.*").
// usage: strix-exec-spec-pack-check ROOT SPEC [--drop PREFIX]... PART [PART...]
#include "strix/exec/lowering.hpp"
#include "strix/graph/model_decl.hpp"
#include "strix/model_description.hpp"
#include "strix/weight/admission.hpp"

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace gr = strix::graph;
namespace md = strix::model_description;
namespace wt = strix::weight;

wt::TensorIndex index_parts(int argc, char** argv) {
    wt::TensorIndex all;
    std::vector<std::string> drop;
    bool first = true;
    for (int i = 3; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--drop" && i + 1 < argc) {
            drop.emplace_back(argv[++i]);
            continue;
        }
        std::shared_ptr<const wt::Source> source;
        auto status = wt::open_source(argv[i], source);
        wt::TensorIndex part;
        if (status) status = wt::index_gguf(source, part);
        if (!status) throw std::runtime_error(std::string(argv[i]) + ": " + status.detail);
        if (first) {
            first = false;
            all.container = part.container;
            all.schema = part.schema;
        }
        // Split parts repeat the general / split.* keys: the first part's value wins.
        std::map<std::string, bool> seen;
        for (const auto& [key, value] : all.metadata) seen[key] = true;
        for (auto& kv : part.metadata) if (!seen.contains(kv.first)) all.metadata.push_back(std::move(kv));
        for (auto& t : part.tensors) {
            const bool dropped = std::ranges::any_of(drop, [&](const std::string& p) { return t.name.starts_with(p); });
            if (!dropped) all.tensors.push_back(std::move(t));
        }
    }
    return all;
}

} // namespace

int main(int argc, char** argv) try {
    if (argc < 4) throw std::invalid_argument("usage: strix-exec-spec-pack-check ROOT SPEC PART [PART...]");
    const fs::path root(argv[1]);
    const auto index = index_parts(argc, argv);
    const auto desc = md::load(argv[2], md::TableSyntax::root_array_tables);
    const auto decl = gr::load_model_decl(desc, index, gr::ModelDeclOptions{root / "data/graph/templates"});
    std::size_t bytes_classes = 0;
    for (const auto& r : decl.requirements) bytes_classes += r.format.empty() ? 0U : 1U;
    std::cout << "SPECPACK admitted " << decl.requirements.size() << " tensors of " << index.tensors.size()
              << " (" << bytes_classes << " with a format)\n";
    const auto lowering = strix::exec::lower(decl, strix::exec::Backend::hip, strix::device::ArchMask::gfx1151);
    for (const auto& miss : lowering.missing) std::cout << "  missing " << miss << '\n';
    if (!lowering.complete()) throw std::runtime_error("lowering of the admitted spec left ops unlowered");
    std::cout << "SPECPACK PASS " << lowering.stages.size() << " stage keys\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "SPECPACK FAIL " << e.what() << '\n';
    return 1;
}
