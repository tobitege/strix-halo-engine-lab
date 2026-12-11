#include "strix/spec/mtp/hip_mtp_device_accept.hpp"
#include "strix/spec/verify/device_window_accept.hpp"

#include <array>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

// Original window rule: compare up to one row before the cap, then scan
// matching rows for EOS. Keep the row that produced the final selection.
std::size_t original_keep(std::span<const std::uint32_t> drafts, std::span<const std::uint32_t> target,
    std::size_t limit, std::span<const std::uint32_t> stops) {
    limit = std::min(limit, target.size());
    if (limit == 0U) return 0U;
    const auto matched = strix::spec::greedy_matching_prefix(drafts, target.first(limit - 1U));
    const auto prefix = target.first(matched);
    const auto eos = std::find_first_of(prefix.begin(), prefix.end(), stops.begin(), stops.end());
    return static_cast<std::size_t>(eos - prefix.begin()) + 1U;
}

void check(std::span<const std::uint32_t> drafts, std::span<const std::uint32_t> target,
    std::uint32_t budget, std::span<const std::uint32_t> stops, std::uint32_t bank) {
    constexpr std::uint64_t position = (1ULL << 32U) + 60U;
    const auto select = [&](std::size_t row) {
        return std::pair{row < drafts.size() ? drafts[row] : 0U, target[row]};
    };
    const auto rows = static_cast<std::uint32_t>(target.size());
    const auto expected = original_keep(drafts, target, budget, stops);
    require(strix::spec::greedy_verified_rows(drafts, target, budget, stops) == expected, "host keep count");
    const auto result = strix::spec::plan_device_window_accept(position, drafts.size(), rows, budget,
        false, {2U, bank}, select, {stops.data(), stops.size()});
    require(result.commit.pending_rows == expected, "device keep count");
    require(result.next_position == position + expected, "next position");
    require(result.commit.pending_slot == (expected == 0U ? bank : bank ^ 1U), "GDN bank");
    require(!strix::spec::can_use_device_window_seed(result, 0U), "zero keep must discard the seed");
    if (expected != 0U) {
        const auto token = target[expected - 1U];
        const auto terminal = expected == budget || std::find(stops.begin(), stops.end(), token) != stops.end();
        require(result.accepted == expected - 1U && result.next_input == token, "correction or bonus");
        require(result.terminal == terminal, "terminal flag");
        require(strix::spec::can_use_device_window_seed(result, static_cast<std::uint32_t>(expected)) == !terminal,
            "publication at committed frontier");
        require(!strix::spec::can_use_device_window_seed(result, static_cast<std::uint32_t>(expected - 1U)),
            "truncation must discard the seed");
    }
    const auto overrun = strix::spec::plan_device_window_accept(position, drafts.size(), rows, budget,
        true, {2U, bank}, select, {stops.data(), stops.size()});
    require(overrun.terminal && overrun.accepted == 0U && overrun.commit.pending_rows == 0U &&
        overrun.commit.pending_slot == bank && overrun.next_position == position, "terminal overrun keeps no rows");
}

void check_continuation_epochs() {
    using namespace strix::spec;
    const auto& lever=strix::hip_mtp_continuation_lever;
    require(strix::lever::select(lever,{},nullptr).on &&
            strix::lever::select(lever,{},"1").on && !strix::lever::select(lever,{},"0").on,
        "continuation defaults on and an explicit 0 turns it off");

    MtpContinuationEpochs epochs(UINT64_MAX - 1U);
    const auto a=epochs.reserve({false,false});
    const auto b=epochs.reserve({true,false});
    require(a.slot==0U && a.epoch==UINT64_MAX && b.slot==1U && b.epoch==1U,"two slots across epoch wrap");
    require(epochs.reserve({true,true}).epoch==0U,"a third epoch cannot claim a busy slot");
    const auto c=epochs.reserve({false,true});
    require(c.slot==0U && c.epoch==2U,"reuse completed slot beside the pending epoch");

    const std::array<std::uint32_t,3> drafts{7U,8U,9U};
    const std::array<std::array<std::uint32_t,4>,3> targets{
        std::array{1U,8U,9U,2U},std::array{7U,1U,9U,2U},std::array{7U,8U,9U,2U}};
    const std::array<std::uint32_t,3> keeps{1U,2U,4U};
    std::array<MtpContinuationPacket,2> storage{};
    std::uint64_t position=(1ULL<<32U)+24U;
    std::uint32_t bank=0U;
    const std::array reservations{a,b,c};
    for(std::size_t n=0;n<targets.size();++n) {
        const auto d=reservations[n];
        const auto pick=[&](std::size_t row) {
            return std::pair{row<drafts.size()?drafts[row]:0U,targets[n][row]};
        };
        const auto keep=keeps[n];
        const auto input=targets[n][keep-1U];
        const auto plan=plan_device_window_accept(position,drafts.size(),4U,5U,false,{2U,bank},pick,{nullptr,0U});
        const MtpContinuationPacket expected{{position+keep,input,keep-1U,{keep,bank^1U},false},
            d.epoch,position+keep-1U};
        if(n==2U) require(mtp_continuation_matches({&storage[a.slot],a.epoch,targets[0][0],storage[a.slot].plan.commit},
            storage[a.slot].predictor_position),"previous slot is intact until reuse");
        storage[d.slot]={plan,d.epoch,plan.next_position-1U};
        require(mtp_continuation_agrees(storage[d.slot],expected,true),"full feedback matches the host oracle");
        require(mtp_continuation_matches({&storage[d.slot],d.epoch,input,expected.plan.commit},expected.predictor_position),
            "device draft reads committed token and 64-bit predictor position");
        require(!mtp_continuation_matches({&storage[d.slot],d.epoch,input,expected.plan.commit},expected.predictor_position+1U),
            "the wrong frontier cannot seed");
        require(!can_use_device_window_seed(plan,0U) && !can_use_device_window_seed(plan,keep-1U),
            "cancelled and truncated keeps cannot publish");
        auto stale_bank=expected;
        stale_bank.plan.commit.pending_slot^=1U;
        require(!mtp_continuation_agrees(storage[d.slot],stale_bank,true),"feedback validates the bank");
        require(!mtp_continuation_matches({&storage[d.slot],d.epoch,input,stale_bank.plan.commit},
            expected.predictor_position),"the wrong bank cannot seed");
        const auto eos=plan_device_window_accept(position,drafts.size(),4U,5U,false,{2U,bank},pick,{&input,1U});
        require(eos.terminal && !can_use_device_window_seed(eos,keep),"EOS cannot publish");
        const auto capped=plan_device_window_accept(position,drafts.size(),4U,keep,false,{2U,bank},pick,{nullptr,0U});
        require(capped.terminal && !can_use_device_window_seed(capped,keep),"terminal budget cannot publish");
        position+=keep;
        bank^=1U;
    }
    require(!mtp_continuation_matches({&storage[c.slot],a.epoch,storage[c.slot].plan.next_input,storage[c.slot].plan.commit},
        storage[c.slot].predictor_position),"stale reader after slot reuse cannot seed");
    require(mtp_continuation_matches({&storage[b.slot],b.epoch,storage[b.slot].plan.next_input,storage[b.slot].plan.commit},
        storage[b.slot].predictor_position),"other slot survives reuse unchanged");
}

} // namespace

int main() {
    try {
        check_continuation_epochs();
        std::mt19937 random(2969U);
        std::array<std::uint32_t,7> drafts{};
        std::array<std::uint32_t,8> target{};
        const std::array<std::uint32_t,2> stops{3U,6U};
        for (std::uint32_t trial = 0; trial < 20000U; ++trial) {
            for (auto& token : drafts) token = static_cast<std::uint32_t>(random() % 9U);
            for (auto& token : target) token = static_cast<std::uint32_t>(random() % 9U);
            const auto draft_count = static_cast<std::size_t>(random() % 8U);
            const auto rows = static_cast<std::size_t>(random() % 9U);
            const auto prefix = static_cast<std::size_t>(random() % 8U);
            std::copy_n(drafts.begin(), prefix, target.begin());
            check(std::span(drafts).first(draft_count), std::span(target).first(rows),
                static_cast<std::uint32_t>(random() % 10U),
                trial % 2U ? std::span<const std::uint32_t>(stops) : std::span<const std::uint32_t>{}, trial % 2U);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
