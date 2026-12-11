#pragma once
// Fused-row tensors of a published GGUF read as the engine's split tensors, without touching a byte.
//
// Some converters store two of our tensors as one: the rows of the first part, then the rows of the second
// (e.g. `attn_qkv_gate` = [attn_qkv; attn_gate]). A GGUF row is contiguous whatever its quantisation (ne0 /
// block_elements blocks of block_bytes), so each part is an exact byte sub-range of the fused tensor: the split is
// a header rewrite (offset, rows, byte size), never a dequantise/requantise and never a copy. Everything after the
// header (admission, manifest, upload) sees the split names it already reads.
//
// The rules are data declared by a model family (the naming map); the mechanism is shared. A part's row count comes
// from one metadata key "<general.architecture>.<rows_key>" (an empty key means "the rows left"); the parts must
// tile the fused rows exactly. Any doubt is a refusal: a fused tensor next to one of its split names, a missing
// key, rows that do not add up, a tensor that is not 2-D.
#include "strix/gguf_reader.hpp"

#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strix::gguf {

struct FusedRowPart {
    std::string_view name;      // replaces FusedRowRule::fused in the tensor name
    std::string_view rows_key;  // metadata key after "<arch>."; empty = the remaining rows (at most one part)
};

struct FusedRowRule {
    std::string_view fused;  // name fragment of the published tensor, e.g. ".attn_qkv_gate."
    std::array<FusedRowPart, 2> parts;
};

struct FusedRowSplit {
    std::string fused;                       // published tensor name
    std::array<std::string, 2> parts;        // engine tensor names
    std::array<std::uint64_t, 2> rows{};     // rows of each part
};

struct FusedRowReceipt {
    std::vector<FusedRowSplit> splits;
    // One startup line: "fused-rows: <n> tensors split into row views (<fused fragment> x<count>, ...)" or
    // "fused-rows: none" when the file already has the split layout.
    [[nodiscard]] std::string line() const;
};

// Rewrites `info.tensors` in place (each fused tensor is replaced by its parts at the same position).
// Throws std::runtime_error with the tensor name on any refusal. No rule matching: no change, empty receipt.
FusedRowReceipt split_fused_rows(FileInfo& info, std::span<const FusedRowRule> rules);

// Same, for a model given as several split parts (metadata read from the part that carries it).
FusedRowReceipt split_fused_rows(FileInfo& info, const FileInfo& metadata_source,
                                 std::span<const FusedRowRule> rules);

}  // namespace strix::gguf
