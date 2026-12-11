#pragma once

// Typed lever set: the registry of every STRIX_* switch (generated once, tools/levers_registry_gen.py ->
// strix/levers_registry.inc, docs/levers/README.md), the resolved LeverSet the one profile resolver produces, and the
// accessor launchers read instead of getenv.
//
// Outside a request, launchers read the environment first and then the process LeverSet.
// A request scope supplies the values already admitted for its submission. Startup-only settings stay in
// the process layers.
// Startup compatibility exports remain visible to the environment and child processes.
//
// Host-only, no device types. Everything here is inline except the registry table: registry() and find() are
// defined in src/levers_registry.cpp (library strix_levers_registry, cmake/StrixLeversRegistry.cmake), the one
// translation unit that compiles strix/levers_registry.inc. A target that calls registry(), find() or
// capture_process() links that library (strix_core carries it); every other use stays header-only.

#include "strix/env_flags.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::levers {

// One registry row (generated). type: flag|integer|number|bytes|choice|text|mixed; default: on|off|site;
// tier: profile|exact|fast|turbo|operational|diagnostic|unclassified.
// doc: first reference file, empty = undocumented.
struct Desc {
    std::string_view name, type, default_value, tier, doc;
};

// The generated rows, sorted by name. Out of line so that adding a switch recompiles one translation unit.
[[nodiscard]] std::span<const Desc> registry() noexcept;

// The row of one switch, nullptr when the name is not registered.
[[nodiscard]] const Desc* find(std::string_view name) noexcept;

enum class Source { resolver, adapter, environment };

[[nodiscard]] constexpr const char* source_name(Source s) noexcept {
    switch (s) {
    case Source::resolver: return "resolver";
    case Source::adapter: return "adapter";
    case Source::environment: return "environment";
    }
    return "resolver";
}

struct Entry {
    std::string name, value;
    Source source = Source::resolver;
    bool operator==(const Entry&) const = default;
};

// Resolved values by name (sorted, unique). Equality compares names and values only: the parity gate asks whether
// two entry points run the same levers, not who set them.
struct LeverSet {
    std::vector<Entry> entries;

    void set(std::string name, std::string value, Source source = Source::resolver) {
        const auto it = std::lower_bound(entries.begin(), entries.end(), name,
                                         [](const Entry& e, const std::string& n) { return e.name < n; });
        if (it != entries.end() && it->name == name) { it->value = std::move(value); it->source = source; return; }
        entries.insert(it, Entry{std::move(name), std::move(value), source});
    }
    // set() only when the name is absent (an adapter's "setenv if unset" applied to the set itself).
    void set_if_absent(std::string name, std::string value, Source source = Source::adapter) {
        if (!get(name)) set(std::move(name), std::move(value), source);
    }
    [[nodiscard]] const Entry* get(std::string_view name) const noexcept {
        const auto it = std::lower_bound(entries.begin(), entries.end(), name,
                                         [](const Entry& e, std::string_view n) { return e.name < n; });
        return it != entries.end() && it->name == name ? &*it : nullptr;
    }
    [[nodiscard]] bool same_values(const LeverSet& o) const {
        return std::equal(entries.begin(), entries.end(), o.entries.begin(), o.entries.end(),
                          [](const Entry& a, const Entry& b) { return a.name == b.name && a.value == b.value; });
    }
    // "lever NAME VALUE (source)" per entry.
    [[nodiscard]] std::string describe() const {
        std::string out;
        for (const auto& e : entries) out += "lever " + e.name + " " + e.value + " (" + source_name(e.source) + ")\n";
        return out;
    }
};

// Differences "NAME a|b" between two sets (empty: same values).
[[nodiscard]] inline std::vector<std::string> differences(const LeverSet& a, const LeverSet& b) {
    std::vector<std::string> out;
    std::map<std::string, std::pair<std::string, std::string>> all;
    for (const auto& e : a.entries) all[e.name].first = e.value;
    for (const auto& e : b.entries) all[e.name].second = e.value;
    for (const auto& [name, v] : all) {
        const bool in_a = a.get(name) != nullptr, in_b = b.get(name) != nullptr;
        if (in_a != in_b || v.first != v.second)
            out.push_back(name + " " + (in_a ? v.first : "<unset>") + "|" + (in_b ? v.second : "<unset>"));
    }
    return out;
}

namespace detail {
inline std::atomic<bool> has_process_values{false};

struct Store {
    std::mutex mutex;
    LeverSet set;
    // Process values handed out by raw() stay valid across publication. A null last item marks a shim export
    // whose value is read from the environment, including any subsequent unset.
    std::map<std::string, std::vector<std::unique_ptr<const std::string>>, std::less<>> strings;
};
inline Store& store() {
    static Store s;
    return s;
}
inline void record(std::string_view name, std::string_view value, Source source, bool in_process) {
    auto& s = store();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.set.set(std::string(name), std::string(value), source);
    if (in_process) {
        s.strings[std::string(name)].push_back(std::make_unique<const std::string>(value));
        has_process_values.store(true, std::memory_order_release);
    } else if (const auto it = s.strings.find(name); it != s.strings.end()) {
        it->second.push_back(nullptr);
    }
}
}  // namespace detail

// Bind an immutable set on the submission thread. The caller owns it for the duration of the scope;
// any pointer returned for a request value is valid only for that lifetime.
class RequestScope {
public:
    enum class Layer { prompt, startup };

    explicit RequestScope(const LeverSet& set, Layer layer = Layer::prompt) noexcept
        : set_(set), layer_(layer), previous_(current_) { current_ = this; }
    RequestScope(const LeverSet&&, Layer = Layer::prompt) = delete;
    RequestScope(const RequestScope&) = delete;
    RequestScope& operator=(const RequestScope&) = delete;
    ~RequestScope() { current_ = previous_; }

private:
    friend const char* request_raw(std::string_view) noexcept;
    friend const char* raw(const char*) noexcept;
    static const char* lookup(std::string_view name, bool prompt_only) noexcept {
        for (auto scope = current_; scope; scope = scope->previous_) {
            if (prompt_only && scope->layer_ != Layer::prompt) continue;
            if (const auto* entry = scope->set_.get(name)) return entry->value.c_str();
        }
        return nullptr;
    }

    inline static thread_local const RequestScope* current_ = nullptr;
    const LeverSet& set_;
    Layer layer_;
    const RequestScope* previous_;
};

// A prompt admission may choose an identity independently of its startup value.
[[nodiscard]] inline const char* request_raw(std::string_view name) noexcept {
    return RequestScope::lookup(name, true);
}

// Records one resolved value in the process LeverSet (no environment change).
inline void publish(std::string_view name, std::string_view value, Source source = Source::resolver) {
    detail::record(name, value, source, true);
}

// Snapshot of the process LeverSet.
[[nodiscard]] inline LeverSet published() {
    auto& s = detail::store();
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.set;
}

// Compatibility shim for startup exports and environment-based tools.
inline bool export_environment(const char* key, const char* value) {
#ifdef _WIN32
    return _putenv_s(key, value) == 0;
#else
    return ::setenv(key, value, 1) == 0;
#endif
}

// The resolver's compatibility export. Record the selection for receipts; launchers observe the live env.
inline bool publish_and_export(const char* key, const char* value) {
    detail::record(key, value, Source::resolver, false);
    return export_environment(key, value);
}

// An adapter default applied only when the user left the switch unset (explicit environment always wins).
inline void publish_if_unset(const char* key, const char* value) {
    if (envcfg::lookup_unrecorded(key) != nullptr) return;
    detail::record(key, value, Source::adapter, false);
    (void)export_environment(key, value);
}

// Startup-only reads and pointers retained beyond a request use the process layers.
[[nodiscard]] inline const char* process_raw(const char* name) noexcept {
    if (const char* env = envcfg::lookup_unrecorded(name)) return env;
    if (!detail::has_process_values.load(std::memory_order_acquire)) return nullptr;
    auto& s = detail::store();
    std::lock_guard<std::mutex> lock(s.mutex);
    const auto it = s.strings.find(name);
    if (it == s.strings.end() || it->second.empty() || !it->second.back()) return nullptr;
    return it->second.back()->c_str();
}

// Capture the registered values selected at startup (including explicit environment overrides).
// Names without a startup value retain the process fallback and the read-site default.
[[nodiscard]] inline LeverSet capture_process() {
    LeverSet set;
    const auto recorded = published();
    for (const auto& descriptor : registry()) {
        const char* name = descriptor.name.data();
        if (const char* value = process_raw(name)) {
            const auto* entry = recorded.get(descriptor.name);
            set.entries.push_back({std::string(descriptor.name), value,
                                   entry && entry->value == value ? entry->source : Source::environment});
        }
    }
    // A caller can publish a computed name that the literal census cannot see.
    for (const auto& entry : recorded.entries) {
        if (find(entry.name)) continue;
        if (const char* value = process_raw(entry.name.c_str()))
            set.set(entry.name, value, entry.value == value ? entry.source : Source::environment);
    }
    return set;
}

// The accessor launchers use instead of getenv(name): nullptr when unset.
// Use envcfg helpers for recorded, validated process reads.
[[nodiscard]] inline const char* raw(const char* name) noexcept {
    if (const char* value = RequestScope::lookup(name, false)) return value;
    return process_raw(name);
}

}  // namespace strix::levers
