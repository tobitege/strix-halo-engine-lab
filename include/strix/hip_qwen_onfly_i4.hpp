#pragma once
// TURBO+ onfly INT4 g64 copies of the Qwen dense Q8_0 projection tensors (strix/onfly_i4.hpp): built once at load from
// the resident Q8_0 tensor on the device, registered in the q6p::iu4 registry (hip_q8_rows_iu4.hpp reads it), retired
// before the backing is freed. v1 keeps the Q8_0 source resident (prefill and the non-eligible sites read it).
#include "strix/mapped_model_file.hpp"
#include "strix/model_manifest.hpp"
#include "strix/model_runtime_binding.hpp"
#include "strix/onfly_i4.hpp"
#include "strix/uma_owner_inventory.hpp"

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace strix {
namespace lowbit_iu4 { struct ConvertedPack; }
struct QwenDecodeQ4Plan {
    std::uint64_t device_bytes = 0, staging_bytes = 0;
};
[[nodiscard]] QwenDecodeQ4Plan plan_qwen_decode_q4(const ModelManifest&, const onfly_i4::Resolved&,
    const lowbit_iu4::ConvertedPack&);
class HipQwenOnflyI4 {
public:
    struct Copy {
        const void* original = nullptr;
        void* device = nullptr;
        std::uint64_t bytes = 0, lease = 0;
        std::shared_ptr<const void> backing;
    };
    std::vector<Copy> copies;
    std::uint64_t copy_bytes = 0, source_bytes = 0, skipped = 0;
    std::uint64_t decode_q4_dense = 0, decode_q4_head = 0, decode_q4_hc = 0;
    std::uint64_t decode_q4_bytes = 0, decode_q4_source_bytes = 0;
    std::uint64_t head_q4 = 0, head_q4_bytes = 0, head_q4_source_bytes = 0;  // TURBO head_q4 load-time copy
    double head_q4_seconds = 0.0;
    std::uint64_t kept_q8 = 0;                         // converted: candidates the pack does not hold (stay Q8_0)
    std::uint64_t rotated_h256 = 0;                    // copies coded in the rotated basis (iu4r-h256-v1)
    std::array<std::uint8_t, 32> pack_identity{};      // converted: the pack's identity (SHA-256 of header and payloads)
    std::array<std::uint64_t, 4> group_tensors{}, group_copy_bytes{};  // indexed by log2(Group)
    double convert_seconds = 0.0;
    const onfly_i4::Resolved resolved;
    explicit HipQwenOnflyI4(onfly_i4::Resolved request = {}) : resolved(request) {}
    HipQwenOnflyI4(const HipQwenOnflyI4&) = delete;
    HipQwenOnflyI4& operator=(const HipQwenOnflyI4&) = delete;
    ~HipQwenOnflyI4();
    [[nodiscard]] UmaOwnerInventory owner_inventory(std::shared_ptr<const HipQwenOnflyI4> owner) const;
    [[nodiscard]] std::string receipt_json() const;
};
// model_path: the GGUF file the binding maps (needed by a converted pack: checkpoint identity and source index).
// mapped: the host mapping of that file; head_q4 reads its Q8_0 source there (required when head_q4 is set).
[[nodiscard]] std::shared_ptr<const HipQwenOnflyI4> load_hip_qwen_onfly_i4(
    const ModelManifest&, const ModelRuntimeBinding&, const onfly_i4::Resolved&, const std::string& model_path = {},
    const lowbit_iu4::ConvertedPack* decode_q4 = nullptr, const std::string& decode_q4_tap = {}, bool head_q4 = false,
    const MappedModelFile* mapped = nullptr);
} // namespace strix
