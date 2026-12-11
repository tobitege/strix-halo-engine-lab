#pragma once
// HIP image prompt (shared by every family, CLI and server): the device resources of one request's
// vision::ImagePromptPlan (the image rows splice of the embedding stage, ScopedHipEmbedRows, and for a multi-axis family
// the per-row rotary table, ScopedHipRotaryRows) and their per-thread entry. A family binds only its spec values (image
// token, width, sections, theta, rotary width). The overrides run eager and only for KV rows below
// plan.override_until(pool_group); from there the plan is bitwise native.
//
// Two forms:
//   HipImagePrompt(plan, rotary)            single-request route: uploads and opens the scopes on this thread at once;
//                                           a per-token graph executor releases them (release_at) and replays its native
//                                           graphs (graph mode: eager image prefix, native graphs after).
//   HipImagePrompt(plan, rotary, Deferred)  a route that runs several requests: the request owns its resources and opens
//                                           nothing; materialize() uploads them on the issuing thread and every slot
//                                           step enters them with a Use guard on the thread that issues its launches
//                                           (one request per thread at a time, nesting refused, vision/image_scope.hpp).
// An empty plan opens nothing and holds nothing (text runs unchanged).
#include "strix/hip_embedding_launcher.hpp"
#include "strix/hip_rotary_rows.hpp"
#include "strix/vision/image_prompt.hpp"
#include "strix/vision/image_scope.hpp"

#include <hip/hip_runtime.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace strix {

struct HipImageRotary {
    std::array<std::uint8_t, 32> axis{};  // vision::mrope_axis_table<32>(sections)
    float theta = 0.0F;
    std::uint32_t rotary_dim = 0;
    std::uint64_t pool_group = 1;  // rows of a pooled key group (rotated at its first row); 1: no pooled keys
};

class HipImagePrompt;
// The thread-local scopes of one request, open on one thread (vision::ImageScopeThread holds one per thread).
class HipImagePromptHooks {
public:
    explicit HipImagePromptHooks(HipImagePrompt& p);
    ~HipImagePromptHooks();
    HipImagePromptHooks(const HipImagePromptHooks&) = delete;
    HipImagePromptHooks& operator=(const HipImagePromptHooks&) = delete;

private:
    HipImagePrompt& p_;
    std::optional<ScopedHipEmbedRows> rows_;
    std::optional<ScopedHipRotaryRows> rotary_;
};
using HipImageScope = vision::ImageScopeThread<HipImagePrompt, HipImagePromptHooks>;
// The image prompt open on this thread (nullptr: none, the text path).
inline HipImagePrompt* active_hip_image_prompt() noexcept { return HipImageScope::current(); }

class HipImagePrompt {
public:
    struct Deferred {};
    // rotary: required for a multi-axis plan (plan.positions not empty), ignored otherwise.
    HipImagePrompt(const vision::ImagePromptPlan& plan, const HipImageRotary* rotary) {
        if (plan.empty()) return;
        if (HipImageScope::current() != nullptr) throw std::logic_error("image prompt: nested scope");
        bind(plan, rotary);
        materialize();
        static_cast<void>(HipImageScope::enter(*this));
    }
    HipImagePrompt(const vision::ImagePromptPlan& plan, const HipImageRotary* rotary, Deferred) {
        if (!plan.empty()) bind(plan, rotary);
    }
    ~HipImagePrompt() {
        HipImageScope::leave(*this);
        // A Use holds its prompt alive: a scope still open on another thread here would keep a dangling table there.
        if (uses_.load() != 0U) std::terminate();
        free_device();
    }
    // KV rows that must run under the overrides (eager); 0 for an empty plan.
    [[nodiscard]] std::uint64_t override_until() const noexcept { return until_; }
    // The request's prefix cache / session key (vision::image_cache_key; empty for an empty plan): same images at the
    // same positions share a prefix, a text prompt never matches.
    [[nodiscard]] const std::vector<std::uint32_t>& cache_key() const noexcept { return key_; }
    // The device resources are held (uploaded and not released yet).
    [[nodiscard]] bool active() const noexcept { return resident_.load(); }
    [[nodiscard]] bool resident() const noexcept { return resident_.load(); }
    // Threads with this prompt's scopes open now.
    [[nodiscard]] std::uint32_t open_scopes() const noexcept { return uses_.load(); }
    // Uploads the rows and builds the per-row rotary table (idempotent; no-op for an empty plan or after release).
    void materialize() {
        if (resident() || released_ || until_ == 0) return;
        if (!positions_.empty())
            rotary_ = std::make_unique<HipRotaryRows>(positions_, axis_.axis, axis_.theta, axis_.rotary_dim, nullptr);
        const auto bytes = rows_.size() * sizeof(std::uint16_t);
        if (hipMalloc(&device_rows_, bytes) != hipSuccess ||
            hipMemcpy(device_rows_, rows_.data(), bytes, hipMemcpyHostToDevice) != hipSuccess) {
            if (device_rows_) (void)hipFree(device_rows_);
            device_rows_ = nullptr;
            rotary_.reset();
            throw std::runtime_error("image prompt: device upload of the image rows");
        }
        override_.rows = static_cast<const std::uint16_t*>(device_rows_);
        override_.spans = spans_.data();
        override_.span_count = static_cast<std::uint32_t>(spans_.size());
        override_.width = width_;
        override_.token = token_;
        // The device copies are the only readers from now on.
        rows_ = {};
        positions_ = {};
        resident_.store(true);
    }
    // Called before executing KV row `position`: at or past override_until() the scopes close and the device rows go
    // (every later row is native bit for bit). Returns active().
    bool release_at(std::uint64_t position) {
        if (active() && position >= until_) release();
        return active();
    }
    // Closes the scopes open on this thread and frees the device resources after a device drain, unless another
    // thread still holds them open (then nothing is freed and the result is false).
    bool try_release() noexcept {
        HipImageScope::leave(*this);
        if (uses_.load() != 0U) return false;
        free_device();
        released_ = until_ != 0;
        return true;
    }
    void release() noexcept { static_cast<void>(try_release()); }

    // Entry of a request's scopes on the calling thread for the guard's lifetime: a no-op for a null, empty or
    // released prompt (text) and inside the same request's guard; another request open on this thread is refused.
    class Use {
    public:
        explicit Use(const std::shared_ptr<HipImagePrompt>& p)
            : hold_(p && p->resident() ? p : nullptr), use_(hold_.get()) {}
        [[nodiscard]] bool entered() const noexcept { return use_.entered(); }
        Use(const Use&) = delete;
        Use& operator=(const Use&) = delete;

    private:
        std::shared_ptr<HipImagePrompt> hold_;  // declared first: outlives the entry below
        vision::ImageScopeUse<HipImagePrompt, HipImagePromptHooks> use_;
    };
    // Closes the request open on this thread for the guard's lifetime (a service turn that runs other requests on
    // the thread of a parked prefill) and reopens it after.
    using Suspend = vision::ImageScopeSuspend<HipImagePrompt, HipImagePromptHooks>;

    HipImagePrompt(const HipImagePrompt&) = delete;
    HipImagePrompt& operator=(const HipImagePrompt&) = delete;

private:
    friend class HipImagePromptHooks;
    void bind(const vision::ImagePromptPlan& plan, const HipImageRotary* rotary) {
        until_ = plan.override_until(rotary ? rotary->pool_group : 1U);
        if (!plan.positions.empty()) {
            if (rotary == nullptr) throw std::invalid_argument("image prompt: multi-axis positions without a rotary binding");
            axis_ = *rotary;
            positions_ = plan.positions;
        }
        key_ = vision::image_cache_key(plan);
        rows_ = plan.rows;
        width_ = plan.width;
        token_ = plan.token;
        for (const auto& s : plan.spans) spans_.push_back({s.first, s.count, s.row});
    }
    void free_device() noexcept {
        resident_.store(false);
        if (device_rows_) {
            (void)hipDeviceSynchronize();
            (void)hipFree(device_rows_);
            device_rows_ = nullptr;
        }
        rotary_.reset();  // drains the device before the table goes
    }

    std::uint64_t until_ = 0;
    std::vector<std::uint32_t> key_;
    HipImageRotary axis_{};
    std::vector<std::array<std::int64_t, 3>> positions_;  // host copy until materialize()
    std::vector<std::uint16_t> rows_;                     // host copy until materialize()
    std::uint32_t width_ = 0, token_ = 0;
    std::unique_ptr<HipRotaryRows> rotary_;
    void* device_rows_ = nullptr;
    std::vector<HipEmbedRowsSpan> spans_;
    HipEmbedRowsOverride override_{};
    std::atomic<bool> resident_{false};
    bool released_ = false;
    std::atomic<std::uint32_t> uses_{0};
};

inline HipImagePromptHooks::HipImagePromptHooks(HipImagePrompt& p) : p_(p) {
    if (!p.resident()) throw std::logic_error("image prompt: scope of a request without device rows");
    rows_.emplace(p.override_);
    if (p.rotary_) rotary_.emplace(*p.rotary_);
    p.uses_.fetch_add(1U);
}
inline HipImagePromptHooks::~HipImagePromptHooks() {
    rotary_.reset();
    rows_.reset();
    p_.uses_.fetch_sub(1U);
}

}  // namespace strix
