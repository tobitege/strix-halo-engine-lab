#pragma once

// Parser of the [loop] model section into core::LoopSpec (strix/core/loop_plan.hpp). Host-only; kept apart from
// loop_plan.hpp so device translation units include the plan without the description types.
#include "strix/core/loop_plan.hpp"
#include "strix/model_description.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>

namespace strix::core {

namespace loop_detail {
using model_description::Value;

[[noreturn]] inline void bad(std::string_view key, std::string_view why) {
    throw std::invalid_argument("loop." + std::string(key) + ": " + std::string(why));
}
inline unsigned count(const Value::Table& t, std::string_view key, bool required, unsigned fallback, unsigned min = 0) {
    const auto it = t.find(key);
    if (it == t.end()) {
        if (required) bad(key, "required");
        return fallback;
    }
    const auto* n = std::get_if<std::int64_t>(&it->second.data);
    if (!n || *n < static_cast<std::int64_t>(min) || *n > 1'000'000) bad(key, "must be an integer >= " + std::to_string(min));
    return static_cast<unsigned>(*n);
}
inline std::string word(const Value::Table& t, std::string_view key, std::string_view fallback) {
    const auto it = t.find(key);
    if (it == t.end()) return std::string(fallback);
    const auto* s = std::get_if<std::string>(&it->second.data);
    if (!s || s->empty()) bad(key, "must be a nonempty string");
    return *s;
}
inline std::string file(const Value::Table& t, std::string_view key) {
    const auto name = word(t, "file", "");
    if (name.empty()) bad(std::string(key) + ".file", "required");
    if (name.find_first_of("/\\") != std::string::npos || name == "." || name == "..")
        bad(std::string(key) + ".file", "is a file name beside the checkpoint");
    return name;
}
}  // namespace loop_detail

// Parses and validates a [loop] table for a trunk of `layers` physical layers (std::invalid_argument naming the key).
[[nodiscard]] inline LoopSpec parse_loop_spec(const model_description::Value::Table& t, unsigned layers) {
    using namespace loop_detail;
    for (const auto& [key, value] : t) {
        static constexpr std::string_view known[] = {"first", "last", "passes_native", "passes_max", "passes_default",
            "kv", "gdn_state", "exit_rule", "omega", "adapter", "exit", "drafter"};
        bool ok = false;
        for (const auto k : known) ok |= key == k;
        if (!ok) bad(key, "unknown field");
        (void)value;
    }
    LoopSpec s;
    s.declared = true;
    s.layers = layers;
    s.first = count(t, "first", true, 0);
    s.last = count(t, "last", true, 0);
    if (s.last < s.first || s.last >= layers) bad("last", "range must satisfy first <= last < dims.layers");
    s.passes_native = count(t, "passes_native", false, 1, 1);
    s.passes_max = count(t, "passes_max", true, 1, 1);
    s.passes_default = count(t, "passes_default", false, s.passes_native, 1);
    if (s.passes_native > s.passes_max) bad("passes_native", "exceeds passes_max");
    if (s.passes_default > s.passes_max) bad("passes_default", "exceeds passes_max");
    if (s.passes_max > 64) bad("passes_max", "at most 64");
    const auto kv_word = word(t, "kv", "per_pass");
    if (kv_word == "per_pass") s.kv = LoopKv::per_pass;
    else if (kv_word == "shared_first") s.kv = LoopKv::shared_first;
    else bad("kv", "must be per_pass or shared_first");
    const auto state_word = word(t, "gdn_state", "per_pass");
    if (state_word == "per_pass") s.state = LoopState::per_pass;
    else if (state_word == "snapshot_restore") s.state = LoopState::snapshot_restore;
    else if (state_word == "pass0_only") s.state = LoopState::pass0_only;
    else bad("gdn_state", "must be per_pass, snapshot_restore or pass0_only");
    if (s.kv == LoopKv::per_pass && s.state != LoopState::per_pass)
        bad("gdn_state", "per_pass KV keeps per_pass recurrent state");
    const auto exit_word = word(t, "exit_rule", "fixed");
    if (exit_word == "fixed") s.exit = LoopExit::fixed;
    else if (exit_word == "extrapolate") s.exit = LoopExit::extrapolate;
    else bad("exit_rule", "must be fixed or extrapolate");
    if (const auto it = t.find("omega"); it != t.end()) {
        if (s.exit != LoopExit::extrapolate) bad("omega", "applies to exit_rule = \"extrapolate\" only");
        if (const auto* d = std::get_if<double>(&it->second.data)) s.omega = *d;
        else if (const auto* n = std::get_if<std::int64_t>(&it->second.data)) s.omega = static_cast<double>(*n);
        else bad("omega", "must be a number");
        if (!(s.omega >= 0.0 && s.omega <= 1.0)) bad("omega", "must be within [0, 1]");
    } else if (s.exit == LoopExit::extrapolate) {
        bad("omega", "required with exit_rule = \"extrapolate\"");
    }
    if (const auto it = t.find("adapter"); it != t.end()) {
        const auto* sub = std::get_if<Value::Table>(&it->second.data);
        if (!sub) bad("adapter", "must be a table");
        for (const auto& [key, value] : *sub) {
            if (key != "file" && key != "trained_passes" && key != "omega" && key != "omega_min_passes" &&
                key != "lora_alpha")
                bad("adapter." + key, "unknown field");
            (void)value;
        }
        s.adapter = file(*sub, "adapter");
        // The depth the adapter was trained at (its conditioning slots saturate there) and the extrapolation after the
        // last pass (omega on thinking rows from omega_min_passes passes on; 0 = none): data of the checkpoint.
        s.adapter_trained_passes = count(*sub, "trained_passes", false, s.passes_max, 1);
        if (s.adapter_trained_passes > s.passes_max) bad("adapter.trained_passes", "exceeds passes_max");
        if (const auto o = sub->find("omega"); o != sub->end()) {
            if (const auto* d = std::get_if<double>(&o->second.data)) s.adapter_omega = *d;
            else if (const auto* n = std::get_if<std::int64_t>(&o->second.data)) s.adapter_omega = static_cast<double>(*n);
            else bad("adapter.omega", "must be a number");
            if (!(s.adapter_omega >= 0.0 && s.adapter_omega <= 1.0)) bad("adapter.omega", "must be within [0, 1]");
        }
        s.adapter_omega_min_passes = count(*sub, "omega_min_passes", false, 2, 2);
        s.adapter_lora_alpha = count(*sub, "lora_alpha", false, 0, 1);
    }
    if (const auto it = t.find("exit"); it != t.end()) {
        // Selective exit: the exit heads / bridges are tensors of the [loop.adapter] sidecar; threshold = the P(exit)
        // cut the checkpoint was validated at (armed only by --loop-exit on), min_passes = first head.
        const auto* sub = std::get_if<Value::Table>(&it->second.data);
        if (!sub) bad("exit", "must be a table");
        for (const auto& [key, value] : *sub) {
            if (key != "threshold" && key != "min_passes") bad("exit." + key, "unknown field");
            (void)value;
        }
        if (s.adapter.empty()) bad("exit", "needs [loop.adapter] (the exit heads are adapter tensors)");
        const auto th = sub->find("threshold");
        const auto* d = th == sub->end() ? nullptr : std::get_if<double>(&th->second.data);
        if (!d || !(*d > 0.0 && *d < 1.0)) bad("exit.threshold", "required, a number within (0, 1)");
        s.exit_threshold = *d;
        s.exit_min_passes = count(*sub, "min_passes", false, 1, 1);
        if (s.exit_min_passes >= s.passes_max) bad("exit.min_passes", "must be below passes_max");
    }
    if (const auto it = t.find("drafter"); it != t.end()) {
        const auto* sub = std::get_if<Value::Table>(&it->second.data);
        if (!sub) bad("drafter", "must be a table");
        for (const auto& [key, value] : *sub) {
            if (key != "file" && key != "passes") bad("drafter." + key, "unknown field");
            (void)value;
        }
        s.drafter = file(*sub, "drafter");
        const auto p = sub->find("passes");
        const auto* list = p == sub->end() ? nullptr : std::get_if<Value::Array>(&p->second.data);
        if (!list || list->empty()) bad("drafter.passes", "must be a nonempty array of depths");
        for (const auto& item : *list) {
            const auto* n = std::get_if<std::int64_t>(&item.data);
            if (!n || *n < 1 || *n > static_cast<std::int64_t>(s.passes_max)) bad("drafter.passes", "depth outside 1..passes_max");
            s.drafter_passes.push_back(static_cast<unsigned>(*n));
        }
    }
    (void)s.native();  // validates the range against the layer count
    return s;
}

// The [loop] section of a model description; an undeclared spec when absent. `dims.layers` is required with [loop].
[[nodiscard]] inline LoopSpec loop_spec(const model_description::ModelDescription& description) {
    using model_description::Value;
    LoopSpec none;
    if (const auto* layers = description.find("dims.layers"))
        if (const auto* n = std::get_if<std::int64_t>(&layers->data); n && *n > 0 && *n < 1'000'000)
            none.layers = static_cast<unsigned>(*n);
    const auto* loop = description.find("loop");
    if (!loop) return none;
    const auto* t = std::get_if<Value::Table>(&loop->data);
    if (!t) throw std::invalid_argument("loop must be a table");
    if (none.layers == 0) throw std::invalid_argument("dims.layers: required with [loop]");
    return parse_loop_spec(*t, none.layers);
}

}  // namespace strix::core
