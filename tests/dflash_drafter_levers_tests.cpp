// Block drafter levers of strix/profile/drafter.hpp: STRIX_DFLASH_SPLIT_HALF, STRIX_DFLASH_SHORTLIST_HEAD and
// STRIX_DFLASH_RAGGED_HEAD resolve through the one profile resolver (the entry point's lookup, never the process
// environment), default off on every tier, with a declared identity per value and a refusal for every explicit 1 the
// tier, the backend or the sibling lever does not admit.
#include "strix/profile/drafter.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

namespace pd = strix::profile::drafter;
using strix::profile::Lookup;
using strix::profile::Name;

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
    }
}

Lookup with(std::string_view key, const char* value) {
    return [key, value](const char* name) -> const char* { return std::string_view(name) == key ? value : nullptr; };
}

// "0", "1" or "refused: <message>".
template <class Fn>
std::string outcome(Fn&& fn) {
    try {
        return fn() ? "1" : "0";
    } catch (const std::invalid_argument& e) {
        return std::string("refused: ") + e.what();
    }
}

constexpr Name kTiers[] = {Name::standard, Name::fast, Name::quality, Name::turbo};

void table_rows() {
    unsigned found = 0U;
    for (const auto& lever : pd::kLevers) {
        expect(strix::profile::identity_defect(lever).empty(),
               std::string(lever.name) + ": every runnable value declares an identity");
        expect(lever.builtin == "0" && lever.off == "0", std::string(lever.name) + ": default off with an off switch");
        for (const auto& value : lever.value) expect(value.empty(), std::string(lever.name) + ": no tier turns it on");
        if (lever.name == pd::kSplitHalf) {
            ++found;
            expect(lever.env == pd::kSplitHalfEnv && lever.kind == strix::profile::Kind::bit_changing &&
                   !lever.runnable[0] && !lever.runnable[1] && !lever.runnable[2] && lever.runnable[3],
                   "split-half: bit-changing, runnable under TURBO only");
        } else if (lever.name == pd::kShortlistHead) {
            ++found;
            expect(lever.env == pd::kShortlistHeadEnv && lever.kind == strix::profile::Kind::bit_changing &&
                   !lever.runnable[0] && lever.runnable[1] && !lever.runnable[2] && lever.runnable[3],
                   "shortlist head: bit-changing, runnable under FAST and TURBO");
            expect(strix::profile::declared_identity(lever.identity, "1") !=
                       strix::profile::declared_identity(lever.identity, "0"),
                   "shortlist head: its own identity");
        } else if (lever.name == pd::kRaggedHead) {
            ++found;
            expect(lever.env == pd::kRaggedHeadEnv && lever.kind == strix::profile::Kind::exact && lever.runnable[0] &&
                   lever.runnable[1] && lever.runnable[2] && lever.runnable[3],
                   "ragged head: EXACT schedule on every tier");
            expect(strix::profile::declared_identity(lever.identity, "1") ==
                       strix::profile::declared_identity(lever.identity, "0"),
                   "ragged head: the incumbent identity");
        }
    }
    expect(found == 3U, "the three block drafter levers are rows of the shared table");
}

void split_half() {
    for (const Name tier : kTiers)
        for (const bool hip : {true, false})
            for (const bool window : {true, false}) {
                const std::string where = std::string(strix::profile::name(tier)) + (hip ? ", hip" : ", other") +
                                          (window ? ", window" : ", no window");
                for (const char* off : {static_cast<const char*>(nullptr), "0", ""})
                    expect(outcome([&] { return pd::split_half(tier, hip, window, with(pd::kSplitHalfEnv, off)); }) ==
                               "0", "split-half stays off unless asked (" + where + ")");
                const std::string want = tier != Name::turbo
                    ? "refused: STRIX_DFLASH_SPLIT_HALF=1 requires the TURBO profile"
                    : !hip ? "refused: " + std::string(pd::kSplitHalfBackendRefusal)
                    : !window ? "refused: STRIX_DFLASH_SPLIT_HALF=1 requires STRIX_DRAFT_SPLITKV_WINDOW=1" : "1";
                expect(outcome([&] { return pd::split_half(tier, hip, window, with(pd::kSplitHalfEnv, "1")); }) ==
                           want, "split-half explicit 1 resolves to " + want + " (" + where + ")");
            }
    // Another switch's 1 never turns this lever on.
    expect(!pd::split_half(Name::turbo, true, true, with(pd::kSplitKvWindowEnv, "1")),
           "the split-KV window switch alone leaves split-half off");
}

void shortlist_head() {
    for (const Name tier : kTiers)
        for (const bool hip : {true, false}) {
            const std::string where = std::string(strix::profile::name(tier)) + (hip ? ", hip" : ", other");
            for (const char* off : {static_cast<const char*>(nullptr), "0", ""})
                expect(outcome([&] { return pd::shortlist_head(tier, hip, with(pd::kShortlistHeadEnv, off)); }) == "0",
                       "the shortlist head stays off unless asked (" + where + ")");
            const bool tiered = tier == Name::fast || tier == Name::turbo;
            const std::string want = !tiered
                ? "refused: STRIX_DFLASH_SHORTLIST_HEAD=1 requires the FAST or TURBO profile"
                : !hip ? "refused: " + std::string(pd::kShortlistHeadBackendRefusal) : "1";
            expect(outcome([&] { return pd::shortlist_head(tier, hip, with(pd::kShortlistHeadEnv, "1")); }) == want,
                   "shortlist head explicit 1 resolves to " + want + " (" + where + ")");
        }
}

void ragged_head() {
    for (const Name tier : kTiers) {
        const std::string where = std::string(strix::profile::name(tier));
        for (const char* off : {static_cast<const char*>(nullptr), "0", ""})
            expect(!pd::ragged_head(tier, with(pd::kRaggedHeadEnv, off)),
                   "the ragged head stays off unless asked (" + where + ")");
        expect(pd::ragged_head(tier, with(pd::kRaggedHeadEnv, "1")), "the ragged head is an EXACT opt-in (" + where + ")");
    }
}

// The incumbent row is untouched by its new neighbours.
void split_kv_window_unchanged() {
    for (const Name tier : kTiers)
        for (const bool hip : {true, false}) {
            expect(!pd::split_kv_window(tier, hip, with(pd::kSplitKvWindowEnv, nullptr)), "split-KV window default off");
            const std::string want = tier != Name::turbo
                ? "refused: STRIX_DRAFT_SPLITKV_WINDOW=1 requires the TURBO profile"
                : hip ? "1" : "refused: " + std::string(pd::kSplitKvWindowBackendRefusal);
            expect(outcome([&] { return pd::split_kv_window(tier, hip, with(pd::kSplitKvWindowEnv, "1")); }) == want,
                   "split-KV window explicit 1 resolves as before");
        }
    for (const std::string_view other : {pd::kSplitHalfEnv, pd::kShortlistHeadEnv, pd::kRaggedHeadEnv})
        expect(!pd::split_kv_window(Name::turbo, true, with(other, "1")),
               "a new lever's switch never turns the split-KV window on");
}

}  // namespace

int main() {
    table_rows();
    split_half();
    shortlist_head();
    ragged_head();
    split_kv_window_unchanged();
    if (failures == 0) {
        std::puts("dflash drafter levers: PASS");
        return 0;
    }
    std::fprintf(stderr, "dflash drafter levers: %d failure(s)\n", failures);
    return 1;
}
