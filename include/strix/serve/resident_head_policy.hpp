#pragma once

#include "strix/core/rows.hpp"
#include "strix/engine_profile.hpp"
#include "strix/exec/descriptor.hpp"
#include "strix/logit_rows.hpp"
#include "strix/lowprec/tensor_projection.hpp"

#include <string_view>

namespace strix::serve {

inline constexpr unsigned kResidentWideHeadRows = 64U;
inline constexpr std::string_view kResidentWideBf16HeadIdentity = "resident-cuda-bf16-head-mma3-padded@2";
// STRIX_HEAD_PAD_NARROW (FAST class, default off): the padded MMA head also for <= kResidentWideHeadRows rows.
inline constexpr std::string_view kResidentPadNarrowHeadEnv = "STRIX_HEAD_PAD_NARROW";
inline constexpr std::string_view kResidentPadNarrowBf16HeadIdentity = "resident-cuda-bf16-head-mma3-padded-narrow@1";
inline constexpr std::string_view kResidentInt8HeadIdentity = "resident-int8-head-cuda-wide-w8a8@4";

inline constexpr std::string_view kResidentCudaFixedA16HeadIdentity = "resident-int8-head-cuda-fixed-a16@1";

inline constexpr std::string_view kResidentFixedInt8HeadIdentity = "resident-int8-head-cuda-fixed-w8a8@1";

inline constexpr std::string_view kResidentShortInt8HeadIdentity = "resident-int8-head-cuda-w8a8-short@1";

// The INT8 row head above the W8A16 rows with the tier's BF16 head (screened when its lever is on) at and below them.
inline constexpr std::string_view kResidentInt8WideRowsHeadIdentity = "resident-int8-head-cuda-wide-rows-bf16-narrow@1";

// The receipt identity of a bound resident head image: an INT8 row head names its activation policy (fixed INT8,
// fixed A16 or the row-banded wide W8A8), else the wide BF16 head or the incumbent.
[[nodiscard]] constexpr std::string_view resident_head_identity(lowprec::TensorWeight head,
    lowprec::TensorActivationPolicy activation, bool wide_bf16, bool short_int8 = false,
    bool narrow_bf16 = false) noexcept {
    if (head == lowprec::TensorWeight::int8_row) {
        if (short_int8) return kResidentShortInt8HeadIdentity;
        if (narrow_bf16 && activation == lowprec::TensorActivationPolicy::by_rows) return kResidentInt8WideRowsHeadIdentity;
        if (activation == lowprec::TensorActivationPolicy::fixed_int8) return kResidentFixedInt8HeadIdentity;
        if (activation == lowprec::TensorActivationPolicy::fixed_bf16) return kResidentCudaFixedA16HeadIdentity;
        return kResidentInt8HeadIdentity;
    }
    return wide_bf16 ? kResidentWideBf16HeadIdentity : std::string_view{"incumbent"};
}

enum class ResidentHeadChoice { incumbent, tensor, w8a16, w8a8 };

// One choice for the live score rows of an epilogue. Forward padding and
// other resident projection images are outside the head's contract.
struct ResidentHeadPolicy {
    lowprec::TensorWeight weight = lowprec::TensorWeight::bf16;
    bool cuda_int8{};
    bool all_rows{};
    lowprec::TensorActivationPolicy activation{};
    bool short_int8{};
    // All-rows INT8 head bound for wide rows only (STRIX_CUDA_TENSOR_HEAD_ALL_ROWS=wide, the FAST fixed shaped round):
    // rows at or below the W8A16 band keep the BF16 head (its screen included), so a narrow pass does the tier's work.
    bool narrow_bf16{};

    // The short trial covers the score height of a solo speculative verify.
    [[nodiscard]] constexpr unsigned short_w8a8_rows() const noexcept {
        return short_int8 && weight == lowprec::TensorWeight::int8_row ? exec::kResidentDraftVerifyRows : 0U;
    }

    [[nodiscard]] constexpr bool short_w8a8(unsigned rows) const noexcept {
        return rows != 0U && rows <= short_w8a8_rows();
    }

    [[nodiscard]] constexpr bool fixed_int8() const noexcept {
        return weight == lowprec::TensorWeight::int8_row && activation != lowprec::TensorActivationPolicy::by_rows;
    }

    [[nodiscard]] constexpr bool banded_cuda() const noexcept {
        return cuda_int8 && weight == lowprec::TensorWeight::int8_row && !fixed_int8();
    }

    [[nodiscard]] constexpr bool wide_rows_only() const noexcept {
        return banded_cuda() && all_rows && narrow_bf16;
    }

    [[nodiscard]] constexpr bool retain_bf16() const noexcept {
        return banded_cuda() && (!all_rows || narrow_bf16);
    }

    [[nodiscard]] constexpr unsigned workspace_rows(unsigned rows) const noexcept {
        // The drafter can present more score rows than the target's forward
        // budget. Reserve the entire admitted band from the head image alone.
        return retain_bf16() && !all_rows ? lowprec::kTensorCudaHeadW8A8MaxRows : rows;
    }

    [[nodiscard]] constexpr bool packed_screen() const noexcept {
        return weight != lowprec::TensorWeight::bf16 && !retain_bf16() && !fixed_int8();
    }

    [[nodiscard]] constexpr ResidentHeadChoice choose(unsigned rows, bool allow_short_w8a8 = true) const noexcept {
        using enum ResidentHeadChoice;
        if (rows == 0U || weight == lowprec::TensorWeight::bf16) return incumbent;
        if (allow_short_w8a8 && short_w8a8(rows)) return w8a8;
        if (fixed_int8()) return activation == lowprec::TensorActivationPolicy::fixed_int8 ? w8a8 : w8a16;
        if (!banded_cuda()) return tensor;
        if (wide_rows_only() && rows <= lowprec::kTensorW8A16MaxRows) return incumbent;
        switch (lowprec::tensor_cuda_row_weight_route(lowprec::CudaRowWeightRole::head, rows, all_rows)) {
            case lowprec::CudaRowWeightRoute::w8a16: return w8a16;
            case lowprec::CudaRowWeightRoute::w8a8: return w8a8;
            case lowprec::CudaRowWeightRoute::incumbent: return incumbent;
        }
        return incumbent;
    }

    // A CUDA wide program selects the head from its physical rows at capture.
    // The full INT8 ladder covers every rung. Use a rung only within the live head's band.
    [[nodiscard]] constexpr bool supports_wide_round(bool shaped) const noexcept {
        return fixed_int8() || (shaped && banded_cuda() && all_rows);
    }

    [[nodiscard]] constexpr bool same_nonempty_route(unsigned live, unsigned physical) const noexcept {
        const auto choice = choose(live);
        return choice != ResidentHeadChoice::incumbent && choice == choose(physical);
    }

    [[nodiscard]] constexpr std::string_view fixed_identity() const noexcept {
        if (!fixed_int8()) return {};
        return activation == lowprec::TensorActivationPolicy::fixed_int8
            ? kResidentFixedInt8HeadIdentity : kResidentCudaFixedA16HeadIdentity;
    }

    [[nodiscard]] constexpr bool prefers_batched_bf16(unsigned rows) const noexcept {
        return retain_bf16() && !all_rows && rows > lowprec::kTensorCudaHeadW8A8MaxRows;
    }

    [[nodiscard]] constexpr bool screen_matches(unsigned rows, bool allow_short_w8a8 = true) const noexcept {
        return rows != 0U && !fixed_int8() && !(allow_short_w8a8 && short_w8a8(rows)) &&
            packed_screen() == (choose(rows, allow_short_w8a8) != ResidentHeadChoice::incumbent);
    }
};

// A served screen may choose a pick only when its rescore uses the head's
// reduction. Packed candidate screens currently rescore with a scalar wave dot.
struct ResidentHeadScreenPolicy {
    bool require_matching_screen = false;

    [[nodiscard]] static constexpr ResidentHeadScreenPolicy served(profile::Name tier, bool hip) noexcept {
        return {hip && (tier == profile::Name::fast || tier == profile::Name::turbo)};
    }

    [[nodiscard]] constexpr bool screen_matches(bool compact, bool tensor, bool packed_screen) const noexcept {
        return !compact && (!require_matching_screen || (!tensor && !packed_screen));
    }
};

[[nodiscard]] constexpr bool resident_screened_pick(bool built, bool pick_next, bool multi_pick,
                                                    bool needs_scores) noexcept {
    return built && pick_next && !multi_pick && !needs_scores;
}

[[nodiscard]] constexpr bool resident_screened_rows(bool available, bool needs_scores,
                                                    unsigned rows, unsigned capacity) noexcept {
    return available && !needs_scores && rows != 0U && rows <= capacity;
}

// A checkpoint can already contain the rows required by the last CUDA MMA tile.
// The larger pitch is internal to the CUDA decoder. Consumers still see live outputs.
[[nodiscard]] constexpr unsigned resident_cuda_mma_head_outputs(unsigned inputs, unsigned live,
                                                                unsigned stored) noexcept {
    if (inputs == 0U || inputs % core::rows::kBlockIn != 0U || live == 0U || live > stored) return 0U;
    const auto tail = live % core::rows::kTileOut;
    const auto pad = tail == 0U ? 0U : core::rows::kTileOut - tail;
    return pad <= stored - live ? live + pad : 0U;
}

// The padded MMA head runs wide rows under the wide lever and 2..kResidentWideHeadRows rows under the pad-narrow
// lever; one row keeps the FP32 chain of the single-row head.
[[nodiscard]] constexpr bool resident_padded_head_rows(unsigned rows, bool wide, bool narrow) noexcept {
    return rows > kResidentWideHeadRows ? wide : narrow && rows >= 2U;
}

[[nodiscard]] constexpr std::string_view resident_bf16_head_identity(bool wide, bool narrow) noexcept {
    return narrow ? kResidentPadNarrowBf16HeadIdentity : wide ? kResidentWideBf16HeadIdentity : "incumbent";
}

[[nodiscard]] constexpr std::size_t resident_logit_pitch(bool hip, unsigned inputs, unsigned live,
                                                          unsigned stored) noexcept {
    const auto tiled = hip ? 0U : resident_cuda_mma_head_outputs(inputs, live, stored);
    return tiled != 0U ? tiled : head::logit_row_pitch(live);
}

}  // namespace strix::serve
