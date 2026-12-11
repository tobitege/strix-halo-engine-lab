#pragma once
// Calibrated IU4 g64 copies of Q8_0 dense projections, shared by every engine that registers q8_rows IU4 copies
// (q6p::iu4, hip_q8_rows_iu4.hpp): a calibrated low-bit pack (strix-lowbit-calib-pack, strix.q4_g64 matrices;
// docs/engine/lowbit-calibration.md) bound to the raw SHA-256 of the model file the engine loads (the cached content
// hash), plus that file's checkpoint index, so each packed matrix's source digest is checked against the Q8_0 bytes in
// the file. A held matrix is relaid into the IU4 copy layout (core::onfly::q4_g64_to_copy: no requantisation).
// device_copy_backing: the lease of a device copy, whose final release fences the device before hipFree.
// Home: shared (host side of the HIP IU4 copies); engines name the tensors, never re-implement the binding.
#include "strix/q6p_registry.hpp"
#include "strix/weight/lowbit_pack.hpp"
#include "strix/weight/pack_source.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strix::lowbit_iu4 {

struct ConvertedPack {
    weight::LowbitPack pack;
    weight::PackCheckpoint checkpoint;
};
// Throws std::invalid_argument (naming the pack or the model) when the pack is not bound to this exact file.
[[nodiscard]] std::unique_ptr<ConvertedPack> open_converted_pack(const std::string& pack, const std::string& model_path);
// Resident layout of `name` for a consumer that asks for `requested`: a pack entry whose coder declares the rotated basis
// (core::iu4r::kCoderPrefix, contract iu4r-h256-v1) is served only as Layout::tiled_h256 (the rows kernel rotates its
// input); asking for it in a layout whose consumer does not rotate (q4_g64) throws. Unknown or plain entries: `requested`.
[[nodiscard]] q6p::iu4::Layout copy_layout(const ConvertedPack& converted, const std::string& name, q6p::iu4::Layout requested);
// Copies the pack's strix.q4_g64 rows in the selected resident layout. Returns false if the pack has no such tensor.
// The layout must be the entry's copy_layout (a rotated entry in another layout throws).
// Throws std::invalid_argument when the pack holds `name` with another shape, storage or source.
[[nodiscard]] bool converted_copy(const ConvertedPack& converted, const std::string& name, std::uint32_t n, std::uint32_t k,
                                  std::vector<std::uint8_t>& copy,
                                  q6p::iu4::Layout layout = q6p::iu4::Layout::tiled);
// A bank is either absent or complete, in increasing checkpoint expert order.
[[nodiscard]] bool converted_h256_bank(const ConvertedPack&, const std::string& name, std::uint32_t experts,
    std::uint32_t rows, std::uint32_t columns, std::vector<std::uint8_t>& copy);
// Capture one projection input in the common FP32 tap format. No work if the tensor has no tap ID.
void tap_input(const void* original, const void* input, std::uint32_t width, bool bf16, void* stream);
// Owns `device` (hipMalloc on `allocation_device`); the last release synchronises that device, then frees it (snapshots
// keep the backing through submission). A failed fence keeps the allocation and says so.
[[nodiscard]] std::shared_ptr<void> device_copy_backing(void* device, int allocation_device);

}  // namespace strix::lowbit_iu4
