// Resolution of the deferred-completion MTP levers (device accept, continuation, device handoff): default on, an
// explicit 0 off, YaRN off by default, an explicit 1 under YaRN honoured by the resolver (the admission refuses it).
#include "strix/spec/mtp/hip_mtp_device_accept.hpp"
#include "strix/spec/mtp/mtp_deferred_default.hpp"
#include "strix/spec/mtp/mtp_depth_policy.hpp"

#include <cstdio>
#include <stdexcept>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++failures; }
}
}  // namespace

int main() {
    using namespace strix::spec;
    constexpr const char* name = "STRIX_MTP_DEVICE_ACCEPT";
    check(resolve_mtp_deferred(nullptr, name, false) && resolve_mtp_deferred("", name, false), "default is on");
    check(!resolve_mtp_deferred("0", name, false) && !resolve_mtp_deferred("0", name, true), "explicit 0 is off");
    check(!resolve_mtp_deferred(nullptr, name, true) && !resolve_mtp_deferred("", name, true), "YaRN default is off");
    check(resolve_mtp_deferred("1", name, false) && resolve_mtp_deferred("1", name, true),
          "explicit 1 resolves on (the YaRN admission refuses it before the run)");
    bool threw = false;
    try { (void)resolve_mtp_deferred("2", name, false); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "a value other than 0/1 is refused");

    const auto adaptive = parse_mtp_depth_policy("adaptive"), fixed3 = parse_mtp_depth_policy("fixed:3");
    check(device_handoff_default(adaptive, false) && device_handoff_default(fixed3, false), "handoff default on");
    check(!device_handoff_default(adaptive, true) && !device_handoff_default(fixed3, true), "handoff default off under YaRN");

    auto row = strix::hip_mtp_continuation_lever;
    check(row.default_on, "continuation declaration defaults on");
    row.default_on = mtp_deferred_default_on(false);
    check(strix::lever::select(row, {}, nullptr).on && !strix::lever::select(row, {}, "0").on, "continuation on / =0 off");
    row.default_on = mtp_deferred_default_on(true);
    check(!strix::lever::select(row, {}, nullptr).on && !strix::lever::select(row, {}, "0").on &&
          strix::lever::select(row, {}, "1").on, "continuation off under YaRN unless explicit");

    check(!MtpRotaryInput::yarn(), "the rotary input defaults to not YaRN");
    MtpRotaryInput::publish(true);
    check(MtpRotaryInput::yarn(), "published YaRN is read back");
    MtpRotaryInput::publish(false);
    check(!MtpRotaryInput::yarn(), "a later publication replaces it");
    if (failures == 0) std::puts("spec_mtp_deferred_default_tests: ok");
    return failures == 0 ? 0 : 1;
}
