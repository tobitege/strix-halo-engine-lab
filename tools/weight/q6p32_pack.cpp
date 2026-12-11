#include "strix/lowprec/q6p32_pack.hpp"

#include <filesystem>
#include <iostream>
#include <set>

namespace {

struct Selection {
    std::string_view role, prefix, suffix;
    bool wildcard{};
    unsigned matches{};

    explicit Selection(std::string_view text) {
        const auto equals = text.find('=');
        if (equals == 0U || equals == std::string_view::npos || equals + 1U == text.size())
            throw std::invalid_argument("selection must be ROLE=TENSOR or ROLE=PREFIX*SUFFIX");
        role = text.substr(0U, equals);
        const auto pattern = text.substr(equals + 1U);
        const auto star = pattern.find('*');
        wildcard = star != std::string_view::npos;
        prefix = pattern.substr(0U, star);
        if (wildcard) suffix = pattern.substr(star + 1U);
        if (suffix.find('*') != std::string_view::npos) throw std::invalid_argument("select with at most one wildcard");
    }

    [[nodiscard]] bool match(std::string_view name) const noexcept {
        if (!wildcard) return name == prefix;
        return name.size() >= prefix.size() + suffix.size() && name.starts_with(prefix) && name.ends_with(suffix);
    }
};

struct Entry {
    const strix::weight::RawTensor* tensor;
    std::string_view name, role;
    unsigned rows, columns;
};

constexpr std::string_view usage =
    "usage: strix-q6p32-pack CHECKPOINT.safetensors OUTPUT.pack [--strip-prefix=PREFIX]\n"
    "                         ROLE=TENSOR [ROLE=PREFIX*SUFFIX ...]\n";

} // namespace

int main(int argc, char** argv) try {
    namespace w6 = strix::lowprec::w6;
    namespace weight = strix::weight;
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << usage;
        return 0;
    }
    if (argc < 4) throw std::invalid_argument(std::string(usage));
    std::string_view strip;
    std::vector<Selection> selections;
    for (int i = 3; i < argc; ++i) {
        const std::string_view arg = argv[i];
        constexpr std::string_view option = "--strip-prefix=";
        if (arg.starts_with(option)) {
            if (!strip.empty() || arg.size() == option.size())
                throw std::invalid_argument("select one nonempty tensor namespace to strip");
            strip = arg.substr(option.size());
        } else {
            selections.emplace_back(arg);
        }
    }
    if (selections.empty()) throw std::invalid_argument("select one or more BF16 tensor names");
    if (std::filesystem::exists(argv[2])) throw std::invalid_argument("output already exists");

    std::shared_ptr<const weight::Source> source;
    if (const auto status = weight::open_source(argv[1], source); !status) throw std::runtime_error(status.detail);
    weight::TensorIndex index;
    if (const auto status = weight::index_safetensors(source, index); !status) throw std::runtime_error(status.detail);
    std::vector<Entry> entries;
    std::set<std::string_view> names;
    for (const auto& tensor : index.tensors) {
        auto name = std::string_view(tensor.name);
        if (!name.starts_with(strip)) continue;
        name.remove_prefix(strip.size());
        for (auto& selection : selections) {
            if (!selection.match(name)) continue;
            const auto rows = tensor.shape.dims[0], columns = tensor.shape.dims[1];
            if (tensor.wire_dtype != "BF16" || tensor.shape.rank != 2U || rows > UINT32_MAX || columns > UINT32_MAX ||
                (rows == 0U || columns == 0U || columns % 32U != 0U))
                throw std::invalid_argument("unsupported BF16 matrix geometry for " + tensor.name);
            if (!names.insert(name).second) throw std::invalid_argument("duplicate pack selection for " + tensor.name);
            entries.push_back({&tensor, name, selection.role, static_cast<unsigned>(rows), static_cast<unsigned>(columns)});
            ++selection.matches;
        }
    }
    for (const auto& selection : selections)
        if (selection.matches == 0U)
            throw std::invalid_argument("missing checkpoint tensor selection " + std::string(selection.prefix) +
                                        (selection.wildcard ? "*" : "") + std::string(selection.suffix));

    std::vector<std::string_view> ordered;
    for (const auto& entry : entries) ordered.push_back(entry.name);
    weight::LowbitPackWriter writer(source->identity(), argv[2], ordered, weight::PackVersion::checked);
    for (const auto& entry : entries) {
        weight::Digest256 digest;
        if (const auto status = weight::digest_slice(entry.tensor->payload, digest); !status)
            throw std::runtime_error(status.detail);
        const auto size = w6::storage_bytes(entry.rows, entry.columns);
        if (size == 0U) throw std::invalid_argument("Q6P32 output size exceeds host range");
        std::vector<std::uint8_t> bytes(size);
        const auto write = [&](std::size_t offset, std::span<const std::uint8_t> chunk) {
            std::ranges::copy(chunk, bytes.data() + offset);
            return weight::Status{weight::Error::ok, {}};
        };
        if (const auto status = w6::stage_bf16(entry.tensor->payload, entry.rows, entry.columns, write); !status)
            throw std::runtime_error(std::string(entry.name) + ": " + status.detail);
        writer.add(std::string(entry.name), weight::kQ6P32WeightStorage, entry.rows, entry.columns, digest,
                   std::move(bytes), std::nullopt, {std::string(entry.role), std::string(w6::kPackCoder), {}});
        std::cout << entry.name << '\t' << size << '\n';
    }
    if (const auto status = writer.finish(); !status) throw std::runtime_error(status.detail);
    return 0;
} catch (const std::exception& error) {
    std::cerr << "strix-q6p32-pack: " << error.what() << '\n';
    return 1;
}
