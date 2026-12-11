#pragma once

#include "strix/serve/queued_prefix_protection.hpp"
#include "strix/serve/native_control_engine.hpp"

#include <string>

namespace strix::serve {

// Shared owner for an engine's own native batch runner (continuous batching with its own scheduler, e.g. the
// Qwen HIP MtpBatchRunner): binds it to the common SessionRuntime / HTTP queue.
// A request-owner adapter, not a native slot manager. Every native callback
// carries a logical generation; its slot number NEVER addresses native state.
// The existing runner independently selects its first free physical slot.
class NativeBatchOwner {
public:
    struct Callbacks {
        std::function<bool(std::span<const std::uint32_t>)> tokens;
        std::function<void(GenerationProgress)> progress;
        std::function<bool()> cancelled;
        std::function<void()> before_submit;
        std::function<void(GenerationStats, std::string)> finish;
        QueuedPrefixProtection::Prepared prepared_prefix{};
    };
    // Translation happens once per admission, receipt formatting once per
    // completion. submit may synchronously publish, finish, or reenter pump.
    using Submit = std::function<void(const GenerationJob&, Callbacks)>;
    using Pump = std::function<void(const Submit&, const std::function<bool()>&)>;
    struct Native {
        std::function<void(bool)> add_slot;
        // Opt-in alternate growth at admission. False means keep stepping the
        // current batch without taking more work until there is room to build.
        std::function<bool(std::uint64_t)> prepare_admission_slots;
        std::function<bool()> has_free_slot;
        std::function<std::size_t()> active;
        Submit submit;
        std::function<void(std::function<std::size_t()>, Pump)> service_admission;
        std::function<void()> step;
        std::function<void(const std::string&)> fail_requests;
        std::function<void()> abandon;
        // Named execution uses the same logical publication/completion route;
        // GenerationRequestError retains the complete fixed-protocol receipt.
        std::function<GenerationStats(GenerationJob&)> named;
        std::function<bool()> named_failed;
        std::function<bool()> stop_requested;
        std::function<void()> failed;
        std::mutex* session_mutex = nullptr;
        // Optional cache binding of the queue protection (STRIX_PREFIX_QUEUE_PROTECT, default OFF).
        QueuedPrefixProtection::Binding queue_protection;
        // Engine name used in refusal and binding error texts.
        std::string family = "native";
        // The native runner takes jobs with embedding rows (GenerationJob::embeds, e.g. image prompts); false: refused.
        bool embed_rows = false;
    };

    NativeBatchOwner(GenerationQueue&, std::uint64_t context,
                     std::uint32_t capacity, Native);
    ~NativeBatchOwner();
    NativeBatchOwner(const NativeBatchOwner&) = delete;
    NativeBatchOwner& operator=(const NativeBatchOwner&) = delete;
    void run();
    SessionRuntime& runtime() noexcept { return runtime_; }
    [[nodiscard]] const QueuedPrefixProtection::Stats& queue_protection_stats() const noexcept { return protection_.stats(); }

private:
    SessionHooks owner_hooks();
    void turn();
    void pump(const Submit&, const std::function<bool()>&);
    void admit(const Submit&);
    void named(SessionLease);

    GenerationQueue& queue_; // read-only queue hints; all takes/finishes are in runtime_
    const std::uint64_t context_;
    Native native_;
    NativeControlEngine engine_;
    session::KvStore leases_; // logical generations only, no model state or native reset hook
    std::unique_lock<std::mutex> batch_lock_;
    std::string failure_;
    bool drained_ = false;
    bool admission_paused_ = false;
    enum class Turn { growth, admission, work } turn_ = Turn::growth;
    SessionRuntime runtime_;
    QueuedPrefixProtection protection_;
};

} // namespace strix::serve
