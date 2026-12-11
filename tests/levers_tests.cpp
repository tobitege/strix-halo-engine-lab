// strix/levers.hpp: registry shape, LeverSet semantics, and the compatibility shim (raw() returns what getenv returns
// while the resolver's export still writes the environment).
#include "strix/engine_profile.hpp"
#include "strix/levers.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "levers test FAILED: %s\n", what); ++failures; }
}
void unset(const char* k) {
#ifdef _WIN32
    (void)_putenv_s(k, "");
#else
    (void)::unsetenv(k);
#endif
}
}  // namespace

int main() {
    namespace lv = strix::levers;
    const auto reg = lv::registry();
    check(reg.size() > 1000, "registry holds the census");
    bool sorted = true;
    for (std::size_t i = 1; i < reg.size(); ++i) sorted = sorted && reg[i - 1].name < reg[i].name;
    check(sorted, "registry sorted and unique");
    for (const auto& d : reg) {
        check(d.name.starts_with("STRIX_"), "registry names are STRIX_*");
        check(d.default_value == "on" || d.default_value == "off" || d.default_value == "site", "default column");
        check(d.tier == "profile" || d.tier == "exact" || d.tier == "fast" || d.tier == "turbo" ||
              d.tier == "operational" || d.tier == "diagnostic" || d.tier == "unclassified", "tier column");
        if (failures) break;
    }
    check(lv::find("STRIX_BASELINE") != nullptr, "find a known switch");
    check(lv::find("STRIX_NO_SUCH_SWITCH_EVER") == nullptr, "find an unknown switch");
    const auto* grouped_qsa = lv::find("STRIX_QSA_WINDOW_ATTN_V2");
    check(grouped_qsa && grouped_qsa->tier == "exact", "site-default grouped QSA has an EXACT identity");

    lv::LeverSet a, b;
    a.set("STRIX_B", "1");
    a.set("STRIX_A", "x");
    a.set_if_absent("STRIX_A", "y");
    check(a.entries.size() == 2 && a.entries[0].name == "STRIX_A" && a.get("STRIX_A")->value == "x", "set order/absent");
    b.set("STRIX_A", "x", lv::Source::adapter);
    b.set("STRIX_B", "1");
    check(a.same_values(b) && lv::differences(a, b).empty(), "equal values regardless of source");
    b.set("STRIX_B", "0");
    check(lv::differences(a, b).size() == 1, "one difference");

    // Shim: the resolver export publishes and exports; raw() equals getenv.
    const char* key = "STRIX_LEVERS_TEST_SWITCH";
    unset(key);
    check(lv::raw(key) == nullptr, "unset reads nullptr");
    check(strix::profile::export_environment(key, "7"), "resolver export");
    check(lv::published().get(key) && lv::published().get(key)->value == "7", "resolver export publishes");
    const char* env = std::getenv(key);
    check(env && lv::raw(key) && std::strcmp(env, lv::raw(key)) == 0, "raw equals getenv after export");
    // Explicit environment wins over a later adapter default.
    lv::publish_if_unset(key, "9");
    check(std::strcmp(lv::raw(key), "7") == 0, "publish_if_unset keeps the explicit value");
    // Environment input layer wins over the published value.
#ifdef _WIN32
    (void)_putenv_s(key, "5");
#else
    (void)::setenv(key, "5", 1);
#endif
    check(std::strcmp(lv::raw(key), "5") == 0, "environment wins");

    lv::LeverSet request, nested;
    request.set(key, "9");
    nested.set(key, "");
    {
        const lv::RequestScope scope(request);
        check(lv::raw(key) && std::strcmp(lv::raw(key), "9") == 0, "request value wins on the submission thread");
        bool worker_unchanged = false;
        std::thread worker([&] {
            const char* value = lv::raw(key);
            worker_unchanged = value && std::strcmp(value, "5") == 0;
        });
        worker.join();
        check(worker_unchanged, "another submission thread retains the process value");
        check(std::strcmp(std::getenv(key), "5") == 0, "request scope leaves the environment alone");
        {
            const lv::RequestScope inner(nested);
            check(lv::raw(key) && *lv::raw(key) == '\0', "explicit empty request value stays present");
        }
        check(lv::raw(key) && std::strcmp(lv::raw(key), "9") == 0, "nested scope restores its caller");
    }
    check(lv::request_raw(key) == nullptr && std::strcmp(lv::raw(key), "5") == 0, "scope restores the process view");
    const char* startup_key = "STRIX_BASELINE";
    lv::publish(startup_key, "0");
    const auto startup = lv::capture_process();
    const auto* startup_entry = startup.get(startup_key);
    check(startup_entry && startup_entry->value == lv::process_raw(startup_key), "snapshot keeps the process value");
    if (startup_entry) {
        const lv::RequestScope base(startup, lv::RequestScope::Layer::startup);
        const lv::RequestScope overlay(request);
        check(lv::request_raw(startup_key) == nullptr && lv::raw(startup_key) == startup_entry->value,
              "prompt overlay inherits startup values without marking them prompt-specific");
        check(std::strcmp(lv::raw(key), "9") == 0 && std::strcmp(lv::process_raw(key), "5") == 0,
              "process-only reads ignore a prompt override");
    }
    // Scoped legacy arms can erase an earlier export. Only a value published directly supplies a fallback.
    unset(key);
    check(lv::raw(key) == nullptr, "unset of a compatibility export stays unset");
    lv::publish(key, "7");
    check(lv::raw(key) && std::strcmp(lv::raw(key), "7") == 0, "published value without environment");
    if (failures == 0) std::puts("levers tests: ok");
    return failures == 0 ? 0 : 1;
}
