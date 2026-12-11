#pragma once
// Binds a vision::ImagePromptPlan to one session of the CUDA Qwen engine through the shared hooks
// (Prefill::set_image_rows, Prefill::set_rotary_rows; strix/cuda/image_rows.hpp; session 0 unless given). The scope
// clears both on exit (or at release(), e.g. once the session's rows are past boundary()), so the session's next
// request runs the native path. An empty plan sets nothing. Other sessions are never affected.
#include "strix/cuda/qwen_prefill.hpp"
#include "strix/vision/image_prompt.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace strix::cuda::qwen_prefill {

class ScopedImagePrompt {
public:
    // pool_group: rows of a pooled key group (the overrides cover every group that starts before the native rows).
    ScopedImagePrompt(Prefill& engine, const vision::ImagePromptPlan& plan, const std::array<std::uint8_t, 32>& axis,
                      std::uint64_t pool_group)
        : ScopedImagePrompt(engine, 0, plan, axis, pool_group) {}
    ScopedImagePrompt(Prefill& engine, SessionId session, const vision::ImagePromptPlan& plan,
                      const std::array<std::uint8_t, 32>& axis, std::uint64_t pool_group)
        : engine_(engine), session_(session), axis_(axis) {
        if (plan.empty()) return;
        std::vector<cuda_core::ImageRowSplice::Span> spans;
        for (const auto& s : plan.spans) spans.push_back({s.first, s.count, s.row});
        active_ = true;
        try {
            engine_.set_image_rows(session_, plan.rows.data(), plan.image_rows(), plan.width, spans, plan.token);
            if (!plan.positions.empty()) engine_.set_rotary_rows(session_, plan.positions, axis_, plan.override_until(pool_group));
            boundary_ = engine_.image_boundary(session_);
        } catch (...) {
            clear();
            throw;
        }
    }
    ~ScopedImagePrompt() {
        try { clear(); } catch (...) {}
    }
    ScopedImagePrompt(const ScopedImagePrompt&) = delete;
    ScopedImagePrompt& operator=(const ScopedImagePrompt&) = delete;
    [[nodiscard]] bool active() const noexcept { return active_; }
    [[nodiscard]] SessionId session() const noexcept { return session_; }
    // One past the last KV row under the overrides (Prefill::image_boundary at binding; 0: nothing bound).
    [[nodiscard]] std::uint64_t boundary() const noexcept { return active_ ? boundary_ : 0U; }
    // Clears the session's hooks now (rows from boundary() on are native, so a session past it needs none).
    void release() { clear(); }

private:
    void clear() {
        if (!active_) return;
        active_ = false;
        try {
            engine_.set_rotary_rows(session_, {}, axis_, 0);
            engine_.set_image_rows(session_, nullptr, 0, 0, {}, 0);
        } catch (...) {
            engine_.drop_image(session_);  // never leave the image state to the session's next request
            throw;
        }
    }
    Prefill& engine_;
    SessionId session_ = 0;
    std::array<std::uint8_t, 32> axis_;
    std::uint64_t boundary_ = 0;
    bool active_ = false;
};

}  // namespace strix::cuda::qwen_prefill
