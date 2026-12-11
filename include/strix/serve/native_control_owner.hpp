#pragma once

#include "strix/serve/native_control_engine.hpp"

#include <functional>
#include <string>

namespace strix::serve {

// Request owner for a family whose native loop runs as the runtime's control turn (the loop owns its physical
// slots, grouped work and rank control). The runtime owns taken/pending/active requests; logical leases never
// address native state, so reset/view/restore/truncate refuse with the family's text.
class NativeControlOwner {
public:
    struct Options {
        std::string family = "native";
        bool embed_rows = false;  // admit jobs carrying embedding rows (the native turns read them)
        bool sampling = false;    // the native loop executes the sampled request fields
    };
    // hooks: the family's control_turn / native_drained / stop / failure callbacks. The owner fixes the
    // native-control contract: the family's own API and admission branches validate, no generic cache,
    // drain native work on shutdown.
    NativeControlOwner(GenerationQueue& queue, std::uint64_t context, std::uint32_t slots, const Options& options,
                       SessionHooks hooks)
        : engine_(context, slots, options.family + " request owner has no generic native state execution",
                  options.sampling, slots, options.embed_rows),
          leases_(slots, 2, engine_.logical_hooks()),
          runtime_(queue, engine_, leases_, NativeControlEngine::retention_disabled(), contract(std::move(hooks))) {}
    NativeControlOwner(const NativeControlOwner&) = delete;
    NativeControlOwner& operator=(const NativeControlOwner&) = delete;
    SessionRuntime& runtime() noexcept { return runtime_; }
    [[nodiscard]] const session::Engine& engine() const noexcept { return engine_; }

private:
    static SessionHooks contract(SessionHooks h) {
        h.native_validate = [](const GenerationJob&) {};
        h.validate = [](const GenerationJob&) {};
        h.disable_native_cache = true;
        h.drain_native_on_shutdown = true;
        return h;
    }
    NativeControlEngine engine_;
    session::KvStore leases_;
    SessionRuntime runtime_;
};

}  // namespace strix::serve
