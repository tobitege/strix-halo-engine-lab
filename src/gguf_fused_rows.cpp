#include "strix/gguf_fused_rows.hpp"

#include <cstdint>
#include <map>
#include <stdexcept>
#include <utility>

namespace strix::gguf {
namespace {

[[noreturn]] void refuse(const std::string& tensor, const std::string& why) {
    throw std::runtime_error("fused-rows: " + tensor + ": " + why);
}

std::uint64_t rows_of(const FileInfo& meta, const std::string& arch, std::string_view key, const std::string& tensor) {
    const std::string full = arch + "." + std::string(key);
    const auto* entry = meta.find_metadata(full);
    if (entry == nullptr) refuse(tensor, "metadata key " + full + " is missing");
    if (entry->unsigned_value.has_value()) return *entry->unsigned_value;
    if (entry->signed_value.has_value() && *entry->signed_value > 0)
        return static_cast<std::uint64_t>(*entry->signed_value);
    refuse(tensor, "metadata key " + full + " is not a positive integer");
}

std::string replaced(const std::string& name, std::string_view fused, std::string_view part) {
    const auto at = name.find(fused);
    return name.substr(0, at) + std::string(part) + name.substr(at + fused.size());
}

}  // namespace

std::string FusedRowReceipt::line() const {
    if (splits.empty()) return "fused-rows: none";
    // Count per fused fragment (the name with the "blk.N." prefix removed), in first-seen order.
    std::vector<std::pair<std::string, std::size_t>> counts;
    for (const auto& split : splits) {
        std::string key = split.fused;
        if (key.rfind("blk.", 0) == 0) {
            const auto dot = key.find('.', 4);
            if (dot != std::string::npos) key = key.substr(dot + 1);
        }
        bool found = false;
        for (auto& [name, count] : counts) {
            if (name == key) { ++count; found = true; break; }
        }
        if (!found) counts.emplace_back(key, 1U);
    }
    std::string out = "fused-rows: " + std::to_string(splits.size()) + " tensors split into row views (";
    for (std::size_t index = 0; index < counts.size(); ++index) {
        if (index != 0) out += ", ";
        out += counts[index].first + " x" + std::to_string(counts[index].second);
    }
    return out + ")";
}

FusedRowReceipt split_fused_rows(FileInfo& info, const FileInfo& metadata_source,
                                 std::span<const FusedRowRule> rules) {
    FusedRowReceipt receipt;
    if (rules.empty()) return receipt;

    std::map<std::string, std::size_t> present;
    for (std::size_t index = 0; index < info.tensors.size(); ++index) present.emplace(info.tensors[index].name, index);

    std::string arch;
    std::vector<TensorInfo> out;
    out.reserve(info.tensors.size() + 16U);
    for (const auto& tensor : info.tensors) {
        const FusedRowRule* rule = nullptr;
        for (const auto& candidate : rules) {
            if (!candidate.fused.empty() && tensor.name.find(candidate.fused) != std::string::npos) {
                rule = &candidate;
                break;
            }
        }
        if (rule == nullptr) {
            out.push_back(tensor);
            continue;
        }
        if (arch.empty()) {
            const auto* entry = metadata_source.find_metadata("general.architecture");
            if (entry == nullptr || !entry->string_value.has_value() || entry->string_value->empty())
                refuse(tensor.name, "general.architecture is missing");
            arch = *entry->string_value;
        }
        if (tensor.dimensions.size() != 2U) refuse(tensor.name, "a fused-row tensor must be 2-D");
        if (tensor.ggml_type == type_strix_q8_0_planes4)
            refuse(tensor.name, "Q8 planes4 does not carry independent rows");
        const auto geometry = tensor_type_geometry(tensor.ggml_type);
        if (!geometry.has_value() || geometry->block_elements == 0U)
            refuse(tensor.name, "type " + std::to_string(tensor.ggml_type) + " has no row geometry");
        const std::uint64_t columns = tensor.dimensions[0];
        const std::uint64_t total_rows = tensor.dimensions[1];
        if (columns % geometry->block_elements != 0U) refuse(tensor.name, "row is not a whole number of blocks");
        const std::uint64_t blocks = columns / geometry->block_elements;
        if (geometry->block_bytes != 0U && blocks > UINT64_MAX / geometry->block_bytes)
            refuse(tensor.name, "row bytes overflow");
        const std::uint64_t row_bytes = blocks * geometry->block_bytes;
        if (total_rows != 0U && row_bytes > UINT64_MAX / total_rows) refuse(tensor.name, "rows x row bytes overflow");
        if (row_bytes * total_rows != tensor.byte_size) refuse(tensor.name, "byte size is not rows x row bytes");

        FusedRowSplit split;
        split.fused = tensor.name;
        std::size_t rest = 2U;
        std::uint64_t fixed = 0;
        for (std::size_t part = 0; part < 2U; ++part) {
            const auto& declared = rule->parts[part];
            if (declared.name.empty()) refuse(tensor.name, "rule part without a name");
            split.parts[part] = replaced(tensor.name, rule->fused, declared.name);
            if (present.count(split.parts[part]) != 0U)
                refuse(tensor.name, "the file also carries " + split.parts[part] + " (mixed fused/split layout)");
            if (declared.rows_key.empty()) {
                if (rest != 2U) refuse(tensor.name, "rule has two remainder parts");
                rest = part;
            } else {
                split.rows[part] = rows_of(metadata_source, arch, declared.rows_key, tensor.name);
                if (split.rows[part] > total_rows)
                    refuse(tensor.name, std::string(declared.rows_key) + " = " + std::to_string(split.rows[part]) + " exceeds " +
                                            std::to_string(total_rows) + " rows");
                if (split.rows[part] > total_rows - fixed)
                    refuse(tensor.name, "declared part rows exceed " + std::to_string(total_rows) + " rows");
                fixed += split.rows[part];
            }
        }
        if (rest == 2U) {
            if (fixed != total_rows)
                refuse(tensor.name, std::to_string(total_rows) + " rows != declared " + std::to_string(fixed));
        } else {
            if (fixed >= total_rows)
                refuse(tensor.name, std::to_string(total_rows) + " rows leave nothing for " + split.parts[rest]);
            split.rows[rest] = total_rows - fixed;
        }

        std::uint64_t row0 = 0;
        for (std::size_t part = 0; part < 2U; ++part) {
            TensorInfo view = tensor;
            view.name = split.parts[part];
            view.dimensions = {columns, split.rows[part]};
            view.relative_offset = tensor.relative_offset + row0 * row_bytes;
            view.absolute_offset = tensor.absolute_offset + row0 * row_bytes;
            view.byte_size = split.rows[part] * row_bytes;
            view.absolute_end = view.absolute_offset + view.byte_size;
            if (view.absolute_offset < tensor.absolute_offset || view.absolute_end < view.absolute_offset ||
                view.absolute_end > tensor.absolute_end)
                refuse(tensor.name, "row view " + view.name + " ends outside the fused tensor");
            out.push_back(std::move(view));
            row0 += split.rows[part];
        }
        receipt.splits.push_back(std::move(split));
    }
    info.tensors = std::move(out);
    return receipt;
}

FusedRowReceipt split_fused_rows(FileInfo& info, std::span<const FusedRowRule> rules) {
    const FileInfo& self = info;
    return split_fused_rows(info, self, rules);
}

}  // namespace strix::gguf
