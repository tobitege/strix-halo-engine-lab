// STRIX_HEAD_PAD_NARROW: the padded MMA head for narrow widths. Pad columns of a pitched row
// hold whatever the tile wrote; the picker reads live_outputs only, and the switch is one resolver read.
#include "strix/head_argmax.hpp"
#include "strix/profile/tensor_weights.hpp"
#include "strix/serve/resident_head_policy.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

int failures = 0;

void require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

void set_switch(const char* value) {
#if defined(_WIN32)
    (void)_putenv_s("STRIX_HEAD_PAD_NARROW", value ? value : "");
#else
    if (value) (void)setenv("STRIX_HEAD_PAD_NARROW", value, 1);
    else (void)unsetenv("STRIX_HEAD_PAD_NARROW");
#endif
}

// The picker view of one pitched row set: rows start every pitch floats, columns stop at live.
std::vector<std::uint32_t> pick_live(const std::vector<float>& scores, unsigned rows, unsigned live, unsigned pitch) {
    std::vector<std::uint32_t> out;
    for (unsigned r = 0; r < rows; ++r)
        out.push_back(strix::head_argmax::reference(
            std::span<const float>(scores).subspan(std::size_t{r} * pitch, live)).index);
    return out;
}

void pad_columns_never_win() {
    constexpr unsigned inputs = 2048U, live = 200058U, stored = 200064U;
    const auto pitch = strix::serve::resident_cuda_mma_head_outputs(inputs, live, stored);
    require(pitch > live && pitch % strix::core::rows::kTileOut == 0U, "an unaligned live vocabulary pads to the tile");
    for (unsigned rows : {2U, 8U, 16U, 17U, 64U}) {
        std::vector<float> scores(std::size_t{rows} * pitch);
        for (unsigned r = 0; r < rows; ++r) {
            float* row = scores.data() + std::size_t{r} * pitch;
            for (unsigned c = 0; c < live; ++c) row[c] = static_cast<float>((c * 7919U + r) % 1000U) * 1e-3F;
            row[(r * 104729U) % live] = 5.0F;
            for (unsigned c = live; c < pitch; ++c) row[c] = 1e30F;  // garbage the tile left in pad columns
        }
        require(strix::head_argmax::strided_rows_fit(scores.size(), rows, pitch, live), "pitched rows fit the picker");
        const auto picks = pick_live(scores, rows, live, pitch);
        for (unsigned r = 0; r < rows; ++r)
            require(picks[r] < live && picks[r] == (r * 104729U) % live, "argmax stays within live_outputs");
    }
}

void route_and_identity() {
    using strix::serve::resident_padded_head_rows;
    using strix::serve::kResidentWideHeadRows;
    require(!resident_padded_head_rows(0U, true, true), "no rows, no head");
    require(!resident_padded_head_rows(kResidentWideHeadRows, true, false), "narrow rows stay off by default");
    require(!resident_padded_head_rows(1U, false, true) && !resident_padded_head_rows(1U, true, true),
            "one row keeps the FP32 single-row head");
    require(resident_padded_head_rows(2U, false, true) && resident_padded_head_rows(kResidentWideHeadRows, false, true),
            "the narrow switch covers widths 2 up to the wide band");
    require(!resident_padded_head_rows(kResidentWideHeadRows + 1U, false, true) &&
            resident_padded_head_rows(kResidentWideHeadRows + 1U, true, false), "wide rows keep the wide lever");
    require(strix::serve::resident_bf16_head_identity(false, true) == "resident-cuda-bf16-head-mma3-padded-narrow@1" &&
            strix::serve::resident_bf16_head_identity(true, false) == strix::serve::kResidentWideBf16HeadIdentity &&
            strix::serve::resident_bf16_head_identity(false, false) == "incumbent", "route identity recorded");

    namespace profile = strix::profile;
    constexpr profile::TensorWeightLevers levers{"head", "attention", "drafter", "a8"};
    const auto resolve = [&](profile::Name name, bool hip) {
        profile::Resolution tier;
        tier.profile = name;
        return profile::resolve_tensor_weights(tier, levers, {}, hip).pad_narrow_head;
    };
    set_switch(nullptr);
    require(!resolve(profile::Name::fast, false), "default off");
    set_switch("1");
    require(resolve(profile::Name::fast, false) && resolve(profile::Name::turbo, false), "FAST and TURBO take the switch");
    require(!resolve(profile::Name::standard, false), "EXACT stays exact");
    require(!resolve(profile::Name::fast, true), "CUDA only");
    set_switch(nullptr);
}

}  // namespace

int main() {
    pad_columns_never_win();
    route_and_identity();
    if (failures == 0) std::puts("resident head pad-narrow tests passed");
    return failures == 0 ? 0 : 1;
}
