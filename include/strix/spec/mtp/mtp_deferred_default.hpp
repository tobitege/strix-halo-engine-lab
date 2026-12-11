#pragma once

// Default of the deferred-completion MTP levers (STRIX_MTP_DEVICE_ACCEPT, STRIX_MTP_CONTINUATION,
// STRIX_MTP_DEVICE_HANDOFF): ON, except when the target's rotary is YaRN, where the deferred readers are not audited and
// the default is OFF. An explicit "0" turns a lever off everywhere; an explicit "1" is honoured here and refused under
// YaRN by the admission (apps/qwen_yarn_admission.inc). Backend-neutral and host-only.

#include <atomic>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::spec {

[[nodiscard]] constexpr bool mtp_deferred_default_on(bool rotary_yarn) noexcept { return !rotary_yarn; }

// raw: the switch text (nullptr or empty: automatic). Anything but "0"/"1" throws like every lever reader.
[[nodiscard]] inline bool resolve_mtp_deferred(const char* raw, std::string_view name, bool rotary_yarn) {
    if (raw == nullptr || *raw == '\0') return mtp_deferred_default_on(rotary_yarn);
    const std::string_view text(raw);
    if (text == "0") return false;
    if (text == "1") return true;
    throw std::invalid_argument(std::string(name) + "=" + raw + ": expected 0 or 1");
}

// The rotary mode of the run, published by the effective-config resolution before the process-once lever readers run
// (the last published value wins; a reader that ran earlier keeps the value it saw).
class MtpRotaryInput {
public:
    static void publish(bool rotary_yarn) noexcept { state().store(rotary_yarn); }
    [[nodiscard]] static bool yarn() noexcept { return state().load(); }

private:
    static std::atomic<bool>& state() noexcept { static std::atomic<bool> value{false}; return value; }
};

}  // namespace strix::spec
