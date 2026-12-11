#include "strix/weight/admission.hpp"

#include <algorithm>
#include <exception>
#include <utility>

namespace strix::weight {

Status load_gguf(const std::shared_ptr<const Source>& source, gguf::FileInfo& out, const gguf::Limits& limits) {
    if (!source) return {Error::stale_source, "GGUF source is absent"};
    try {
        auto stream = source_stream(source);
        out = gguf::read(*stream, source->size(), limits);
        return {Error::ok, {}};
    } catch (const std::exception& e) {
        return {Error::malformed, e.what()};
    }
}

Status index_gguf_tensor(const gguf::FileInfo& parsed, const gguf::TensorInfo& tensor,
                         const std::shared_ptr<const Source>& source, RawTensor& out, const Digest256& header) {
    if (!source) return {Error::stale_source, "GGUF source is absent"};
    RawTensor raw;
    if (tensor.dimensions.empty() || tensor.dimensions.size() > raw.shape.dims.size())
        return {Error::unsupported_shape, "GGUF logical rank outside 1..4"};
    if (auto status = subslice({source, {0, source->size()}}, {tensor.absolute_offset, tensor.byte_size},
                               raw.payload); !status)
        return status;
    raw.id = tensor_id(*source, tensor.name, header);
    raw.name = tensor.name;
    raw.wire_type = tensor.source_q8_layout == q8_decode::Layout::planes4
        ? gguf::type_strix_q8_0_planes4 : tensor.ggml_type;
    if (parsed.is_f8_e4m3(tensor)) raw.wire_dtype = "F8_E4M3";
    raw.shape.rank = static_cast<std::uint8_t>(tensor.dimensions.size());
    // The logical shape is row-major [N,K]. GGUF stores contiguous K first.
    raw.extents.assign(tensor.dimensions.rbegin(), tensor.dimensions.rend());
    std::ranges::copy(raw.extents, raw.shape.dims.begin());
    out = std::move(raw);
    return {Error::ok, {}};
}

Status index_gguf(const gguf::FileInfo& parsed, std::shared_ptr<const Source> source, TensorIndex& out) {
    if (!source || source->size() != parsed.file_size)
        return {Error::malformed, "GGUF source extent differs from parsed header"};
    TensorIndex result;
    result.container = Container::gguf;
    result.schema = "gguf@3";
    result.owner = source;
    if (auto status = digest_slice({source, {0, parsed.data_offset}}, result.header_identity); !status)
        return status;
    result.tensors.reserve(parsed.tensors.size());
    for (const auto& tensor : parsed.tensors) {
        RawTensor raw;
        if (auto status = index_gguf_tensor(parsed, tensor, source, raw, result.header_identity); !status)
            return status;
        result.tensors.push_back(std::move(raw));
    }
    for (const auto& entry : parsed.metadata)
        if (entry.string_value) result.metadata.emplace_back(entry.key, *entry.string_value);
    out = std::move(result);
    return {Error::ok, {}};
}

Status index_gguf(std::shared_ptr<const Source> source, TensorIndex& out) {
    gguf::Limits limits;
    limits.allow_hyphen_in_keys = true;
    gguf::FileInfo parsed;
    if (auto status = load_gguf(source, parsed, limits); !status) return status;
    try {
        return index_gguf(parsed, std::move(source), out);
    } catch (const std::exception& e) {
        return {Error::malformed, e.what()};
    }
}

}  // namespace strix::weight
