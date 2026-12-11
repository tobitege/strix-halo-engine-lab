#pragma once

#include "strix/serve/run.hpp"

#include <functional>
#include <utility>

namespace strix::serve {

// Session service of a family whose native loop runs as the runtime's control turn. The family binds its request
// runtime, HTTP routes and lifecycle callbacks; the listener and owner lifecycle is the shared serve_session, so
// the family's own binary and strix-serve execute the same path (serve_native_loop).
class NativeLoopService final : public SessionService {
public:
    struct Bindings {
        std::function<void(const HttpRequest&, HttpResponseWriter&)> handle;
        // Family listener options (explicit bind/port, connection and body limits), applied over the caller's
        // defaults: the family's own defaults on its binary, the shell's on strix-serve.
        std::function<void(HttpServerConfig&)> configure;
        // After bind, before the owner starts: readiness state, side listeners, READY event.
        std::function<void(const HttpServerConfig&, std::uint16_t)> listening;
        std::function<bool()> stop_requested;
        std::function<void()> shutdown;
        std::function<void()> failed;
        std::function<void()> stopped;
    };
    NativeLoopService(SessionRuntime& runtime, Bindings bindings) : runtime_(runtime), b_(std::move(bindings)) {
        if (!b_.handle) throw std::invalid_argument("native loop service requires an HTTP handler");
    }
    SessionRuntime& runtime() override { return runtime_; }
    void handle(const HttpRequest& request, HttpResponseWriter& writer) override { b_.handle(request, writer); }
    void configure_listener(HttpServerConfig& config) const override { if (b_.configure) b_.configure(config); }
    void listening(const HttpServerConfig& config, std::uint16_t port) override {
        if (b_.listening) b_.listening(config, port);
    }
    bool stop_requested() const noexcept override {
        try { return b_.stop_requested && b_.stop_requested(); } catch (...) { return true; }
    }
    void shutdown() noexcept override {
        try { if (b_.shutdown) b_.shutdown(); } catch (...) {}
    }
    void failed() noexcept override {
        try { if (b_.failed) b_.failed(); } catch (...) {}
        shutdown();
    }
    void stopped() override { if (b_.stopped) b_.stopped(); }

private:
    SessionRuntime& runtime_;
    Bindings b_;
};

// Runs the service on the caller: through the shell's scope when strix-serve constructed the family (the shell
// applies its listener config, then the family's), else through serve_session with the family's defaults.
inline void serve_native_loop(HttpServerConfig defaults, SessionService& service,
                              const ServiceFactory::ServeScoped* scoped) {
    if (scoped) { (*scoped)(service); return; }
    service.configure_listener(defaults);
    serve_session(defaults, service, true);
}

// Launch binding of a native family entry: family arguments (argv[0] first) and the shell's scope.
using NativeEntry = std::function<int(int argc, char** argv, const ServiceFactory::ServeScoped*)>;

// Factory row for a native family entry: validate runs the family's own option resolver without device work
// (`check`, may be empty), inspection exits (help / --print-effective-config) run the entry itself with no scope.
// The entry may legitimately return without serving (follower ranks, check-only modes).
inline ServiceFactory native_entry_factory(std::string program, NativeEntry entry,
                                           std::function<void(const std::vector<std::string>&)> check = {},
                                           SampledAcceptance sampling = SampledAcceptance::rejection) {
    struct Plan final : ServicePreparation { std::vector<std::string> arguments; };
    if (!entry) throw std::invalid_argument("native family factory requires an entry");
    ServiceFactory factory;
    factory.sampling_default = sampling;
    factory.validate = [program, check = std::move(check)](const ServiceSelection& selection) {
        auto plan = std::make_shared<Plan>();
        plan->arguments.push_back(program);
        plan->arguments.insert(plan->arguments.end(), selection.arguments.begin(), selection.arguments.end());
        if (check) check(plan->arguments);
        selection.preparation = std::move(plan);
    };
    const auto launch = [entry](const ServiceSelection& selection, const ServiceFactory::ServeScoped* scoped) {
        const auto* plan = dynamic_cast<const Plan*>(selection.preparation.get());
        if (!plan) throw std::logic_error("native family factory: launch before validate");
        auto arguments = plan->arguments;
        std::vector<char*> argv;
        for (auto& a : arguments) argv.push_back(a.data());
        argv.push_back(nullptr);
        return entry(static_cast<int>(arguments.size()), argv.data(), scoped);
    };
    factory.inspect = [launch](const ServiceSelection& selection, std::ostream&) { (void)launch(selection, nullptr); };
    factory.create_scoped = [launch](const ServiceSelection& selection, const ServiceFactory::ServeScoped& scoped) {
        bool entered = false;
        const ServiceFactory::ServeScoped once = [&](SessionService& service) {
            if (entered) throw std::logic_error("native family entry constructed more than one HTTP owner");
            entered = true;
            scoped(service);
        };
        return launch(selection, &once);
    };
    return factory;
}

}  // namespace strix::serve
