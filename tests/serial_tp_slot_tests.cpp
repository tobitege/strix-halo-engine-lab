#include "strix/serve/serial_slot.hpp"
#include "strix/serve/serial_tp.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace serve = strix::serve;

void check(bool valid, std::string_view what) {
    if (!valid) throw std::runtime_error(std::string(what));
}

template <class Error, class Call>
void rejects(Call call) {
    try {
        call();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("expected rejection");
}

struct Native {
    enum class LogitRows { last, all };
    struct Rows {
        const float* logits = nullptr;
    };

    [[nodiscard]] std::uint32_t vocab() const { return 2U; }

    Rows forward_prefill(const std::uint32_t* ids, std::uint32_t n, LogitRows want) {
        check(!split && want == LogitRows::last, "prefill requires the replica");
        seen.insert(seen.end(), ids, ids + n);
        picks[0] = ids[n - 1U] % 2U;
        logits[0] = static_cast<float>(ids[n - 1U]);
        logits[1] = -logits[0];
        return {logits.data()};
    }

    Rows forward_rows(const std::uint32_t* ids, std::uint32_t n, LogitRows want) {
        check(split && want == LogitRows::all && pending.empty() && n <= picks.size(), "invalid native verify");
        pending.assign(ids, ids + n);
        for (std::uint32_t i = 0; i < n; ++i) {
            picks[i] = ids[i] % 2U;
            logits[2U * i] = static_cast<float>(ids[i]);
            logits[2U * i + 1U] = -logits[2U * i];
        }
        return {logits.data()};
    }

    void read_top(Rows, std::uint32_t n, std::uint32_t* out) const { std::copy_n(picks.begin(), n, out); }
    void read_logits(Rows rows, std::uint32_t n, float* out) const { std::copy_n(rows.logits, n * vocab(), out); }
    void commit(std::uint32_t keep) {
        check(split && !pending.empty() && keep <= pending.size(), "invalid native frontier");
        seen.insert(seen.end(), pending.begin(), pending.begin() + keep);
        pending.clear();
    }

    bool split = false;
    std::vector<std::uint32_t> seen, pending;
    std::array<std::uint32_t, 4> picks{};
    std::array<float, 8> logits{};
};

struct Events {
    unsigned prompt = 0, split = 0, drain = 0;
};

struct Phases {
    Events& events;
    void begin_prompt(Native& engine) const {
        engine.split = false;
        engine.seen.clear();
        engine.pending.clear();
        ++events.prompt;
    }
    void begin_decode(Native& engine) const {
        check(!engine.split && !engine.seen.empty(), "split requires committed prompt rows");
        engine.split = true;
        ++events.split;
    }
    void finish_decode() const { ++events.drain; }
};

class CalibrationWire final : public strix::dist::Transport {
public:
    void send(std::span<const std::byte>) override { throw std::logic_error("unexpected probe send"); }
    void receive(std::span<std::byte>) override { throw std::logic_error("unexpected probe receive"); }
    std::string name() const override { return "calibration fixture"; }
    void exchange(std::span<const std::byte> out, std::span<std::byte> in) override {
        check(out.size() == in.size(), "probe must be symmetric");
        sizes.push_back(out.size());
        if (in.size() == sizeof(peer)) std::memcpy(in.data(), &peer, sizeof(peer));
        else std::ranges::copy(out, in.begin());
    }

    double peer = 11;
    std::vector<std::size_t> sizes;
};

struct FakeGather {
    unsigned agreements = 0;
    double agree_max(double value) {
        ++agreements;
        return value;
    }
};

void serial_lane() {
    Native native;
    Events events;
    serve::SerialSlot lane(native, Phases{events});
    lane.configure_slots(1U);
    rejects<std::invalid_argument>([&] { lane.configure_slots(2U); });
    const std::array group{strix::session::SlotRows{0U, 2U}};
    const std::array prompt{1U, 3U};
    std::array<std::uint32_t, 2> picks{};
    std::array<float, 2> logits{};
    rejects<std::logic_error>([&] { lane.forward_slots(group, prompt, 1U, picks); });
    lane.reset_slot(0U);
    lane.forward_slots(group, prompt, 1U, picks);
    lane.forward_slots(group, prompt, 1U, picks);
    check(picks[1] == 1U && events.split == 0U, "replica pieces publish only the final pick");
    rejects<std::invalid_argument>([&] { lane.read_slot_logits(0U, logits); });
    lane.read_slot_logits(1U, logits);
    check(logits == std::array{3.0F, -3.0F}, "prefill score offset");

    const std::array window{4U, 7U};
    lane.forward_slots(group, window, 0U, picks);
    check(picks == std::array{0U, 1U} && events.split == 1U && events.drain == 1U, "first split window");
    lane.read_slot_logits(1U, logits);
    check(logits == std::array{7.0F, -7.0F}, "verify score offset");
    rejects<std::logic_error>([&] { lane.forward_slots(group, window, 0U, picks); });
    rejects<std::invalid_argument>([&] { lane.commit_slots(std::array{3U}); });
    lane.commit_slots(std::array{1U});
    check(native.seen == std::vector{1U, 3U, 1U, 3U, 4U}, "only the accepted prefix is committed");
    rejects<std::invalid_argument>([&] { lane.read_slot_logits(1U, logits); });
    rejects<std::logic_error>([&] { lane.forward_slots(group, prompt, 1U, picks); });

    lane.forward_slots(group, window, 0U, picks);
    check(events.split == 1U && events.drain == 2U, "split runs once per prompt");
    lane.release_slot(0U);
    check(native.pending.empty() && native.seen.size() == 5U, "release discards the window");
    lane.reset_slot(0U);
    lane.forward_slots(group, window, 1U, picks);
    check(native.seen == std::vector{4U, 7U} && events.prompt == 2U, "second prompt resets the native lease");
    lane.forward_slots(group, prompt, 0U, picks);
    lane.commit_slots(std::array{2U});
    check(native.seen == std::vector{4U, 7U, 1U, 3U} && events.split == 2U && events.drain == 3U,
          "second request settles independently");
}

void policy() {
    check(serve::serial_tp_rates("240.5,220") == std::vector{240.5, 220.0}, "ordered declared rates");
    for (const auto* bad : {"", "1", ",1", "1,", "1,2,3", "1,0", "nan,2", "1,2junk"})
        rejects<std::invalid_argument>([&] { (void)serve::serial_tp_rates(bad); });
    check(serve::SerialTpCost{10.0, 9.0, 0.9}.faster(), "admit a measured gain");
    check(!serve::SerialTpCost{10.0, 9.0, 1.0}.faster(), "refuse a tie including control");
    check(!serve::SerialTpCost{10.0, 9.0, 1.1}.faster(), "refuse a control-adjusted loss");
    check(!serve::SerialTpCost{std::numeric_limits<double>::infinity(), 9.0, 0.0}.faster(), "refuse invalid wall");
    const auto schedule = serve::serial_tp_schedule(64U);
    check(schedule.prompt_slice == 64U && !schedule.forward_prompts && schedule.max_draft == 0 &&
          !schedule.context_draft && !schedule.sampled_drafts, "serial target-only schedule");

    CalibrationWire wire;
    FakeGather gather;
    bool split = false;
    const auto activate = [&] { split = true; };
    const auto measure = [&] { return split ? 12.0 : 20.0; };
    std::ostringstream trace;
    rejects<std::runtime_error>([&] { serve::require_faster_serial_tp(gather, wire, measure, activate, trace); });
    check(split && gather.agreements == 2U &&
          trace.str().starts_with("serial tp serve: one_rank_ms=11 tensor_ms=12 ") &&
          trace.str().ends_with(" admitted=0\n"), "compare with the faster peer");
    check(wire.sizes == std::vector<std::size_t>{256, 256, 256, 256, sizeof(double)}, "probe shares the control shape");
    wire.peer = std::numeric_limits<double>::quiet_NaN();
    rejects<std::runtime_error>([&] { (void)serve::fastest_serial_tp_rank(wire, 1.0); });
}

}  // namespace

int main() {
    serial_lane();
    policy();
    std::cout << "serial TP slot tests passed\n";
}
