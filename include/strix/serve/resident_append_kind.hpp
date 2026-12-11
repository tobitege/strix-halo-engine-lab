#pragma once

namespace strix::serve {

enum class ResidentAppendKind { prefill, decode, verify };

struct ResidentDraftProjectionBinding {
    ResidentAppendKind kind;
    unsigned rows;
    bool packed, wide, force_wide;
    bool operator==(const ResidentDraftProjectionBinding&) const = default;
};

// Resolved launch choices for a fixed-size draft pass. The previous target
// chunk's raw row count is relevant only when it selects a different choice.
struct ResidentDraftLaunchBinding {
    unsigned dense = 0U;
    bool packed = false;
    bool wide = false;
    bool forced = false;
    bool packed_window = false;
    bool operator==(const ResidentDraftLaunchBinding&) const = default;
};

}  // namespace strix::serve
