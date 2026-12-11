#pragma once
// Image prompts on a route that runs several requests: the per-thread entry of one request's image hooks and the
// scheduling predicates that keep the overridden rows of a request out of every run shared with another request.
// Host only (no device API), shared by every backend; a backend binds its Hooks type (the RAII object that opens its
// thread-local image overrides for one request, e.g. the HIP rows splice and per-row rotary scopes).
//
// The overrides of a request matter only for its KV rows below ImagePromptPlan::override_until(pool_group): from there
// every row is bitwise native, so a run of rows at or past the boundary needs no override and may join any shared run.
// A request whose plan is empty (text) has override_until 0: every predicate below then answers as for text.
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::vision {

// Row `position` of a request runs under its image overrides.
[[nodiscard]] constexpr bool image_rows_below(std::uint64_t override_until, std::uint64_t position) noexcept {
    return position < override_until;
}
// A prefill unit (block, window, serial rows) of a request that starts at KV row `position` may run in a run shared
// with other requests (prompt groups, prompt window cohorts, nested prompts) only at or past the request's boundary.
// A unit that starts below it runs alone, under that request's own scope.
[[nodiscard]] constexpr bool image_prefill_may_share(std::uint64_t override_until, std::uint64_t position) noexcept {
    return !image_rows_below(override_until, position);
}
// Decode: a request whose next KV row is still below its boundary (override_until past the prompt, pooled-group
// rounding) runs its cycles alone and eager under its own scope; it joins cohort cycles once its next row is past.
[[nodiscard]] constexpr bool image_decode_solo(std::uint64_t override_until, std::uint64_t next_position) noexcept {
    return image_rows_below(override_until, next_position);
}
// The device resources of a request (rows, per-row rotary table) may go once its next row is past the boundary and no
// thread holds its scope open (no launch can read them any more after a device drain).
[[nodiscard]] constexpr bool image_release_due(std::uint64_t override_until, std::uint64_t next_position,
                                               std::uint32_t open_scopes) noexcept {
    return !image_rows_below(override_until, next_position) && open_scopes == 0U;
}

// A row of an image prompt's prefix cache / session key before its native boundary (vision::image_cache_key): bit 31,
// outside every vocabulary, so it never equals a text row. Session frontiers of image turns hold such keys.
[[nodiscard]] constexpr bool image_key_row(std::uint32_t key) noexcept { return (key & 0x80000000U) != 0U; }
// The vocabulary rows of a key, in order (what a draft vocabulary may observe of a resumed image session).
[[nodiscard]] inline std::vector<std::uint32_t> key_vocabulary_rows(std::span<const std::uint32_t> key) {
    std::vector<std::uint32_t> out;
    out.reserve(key.size());
    for (const auto k : key)
        if (!image_key_row(k)) out.push_back(k);
    return out;
}

// Per-thread entry of a request's image hooks. At most one request is open on a thread: entering another one while
// one is open is refused (std::logic_error), entering the one already open is a no-op (false: the caller opened
// nothing). suspend() closes whatever is open on this thread (a service turn that runs other requests on a thread
// whose own request is parked) and resume() reopens it.
template <class Prompt, class Hooks>
class ImageScopeThread {
    struct State {
        Prompt* prompt = nullptr;
        std::optional<Hooks> hooks;
    };
    static State& state() noexcept {
        thread_local State s;
        return s;
    }

public:
    [[nodiscard]] static Prompt* current() noexcept { return state().prompt; }
    // True when this call opened the hooks (the caller leaves); false when `p` was already open on this thread.
    static bool enter(Prompt& p) {
        auto& s = state();
        if (s.prompt == &p) return false;
        if (s.prompt != nullptr) throw std::logic_error("image prompt: nested scope");
        s.hooks.emplace(p);
        s.prompt = &p;
        return true;
    }
    static void leave(Prompt& p) noexcept {
        auto& s = state();
        if (s.prompt != &p) return;
        s.hooks.reset();
        s.prompt = nullptr;
    }
    [[nodiscard]] static Prompt* suspend() noexcept {
        auto& s = state();
        Prompt* p = s.prompt;
        s.hooks.reset();
        s.prompt = nullptr;
        return p;
    }
    static void resume(Prompt* p) {
        if (p != nullptr) static_cast<void>(enter(*p));
    }
};

// RAII entry: opens `p` on this thread for the guard's lifetime (null: nothing, the text path); a guard inside the
// same request's guard is a no-op.
template <class Prompt, class Hooks>
class ImageScopeUse {
public:
    explicit ImageScopeUse(Prompt* p) : p_(p), entered_(p != nullptr && ImageScopeThread<Prompt, Hooks>::enter(*p)) {}
    ~ImageScopeUse() {
        if (entered_) ImageScopeThread<Prompt, Hooks>::leave(*p_);
    }
    [[nodiscard]] bool entered() const noexcept { return entered_; }
    ImageScopeUse(const ImageScopeUse&) = delete;
    ImageScopeUse& operator=(const ImageScopeUse&) = delete;

private:
    Prompt* p_;
    bool entered_;
};

// RAII suspension: closes the request open on this thread (if any) and reopens it at the end of the scope.
template <class Prompt, class Hooks>
class ImageScopeSuspend {
public:
    ImageScopeSuspend() noexcept : p_(ImageScopeThread<Prompt, Hooks>::suspend()) {}
    ~ImageScopeSuspend() { ImageScopeThread<Prompt, Hooks>::resume(p_); }
    [[nodiscard]] Prompt* suspended() const noexcept { return p_; }
    ImageScopeSuspend(const ImageScopeSuspend&) = delete;
    ImageScopeSuspend& operator=(const ImageScopeSuspend&) = delete;

private:
    Prompt* p_;
};

}  // namespace strix::vision
