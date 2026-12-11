#include "strix/residency/async_refill.hpp"
#include "strix/residency/hybrid_budget.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace {
using namespace strix::residency;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

using Expert = std::array<std::byte, 4>;

Expert image(std::uint32_t id) {
    Expert result{};
    std::ranges::fill(result, static_cast<std::byte>(id));
    return result;
}

class FakeDevice final : public PromotionDevice {
public:
    std::span<std::byte> host_buffer(std::size_t index) override {
        check(state.at(index) != CopyState::copying, "staging still owned by DMA");
        return host.at(index);
    }

    void upload(std::size_t index, std::size_t bytes) override {
        check(bytes == host.at(index).size(), "upload exceeds buffer");
        state.at(index) = CopyState::copying;
        scratch.at(index).front() = host.at(index).front();  // incomplete DMA
        ++uploads;
    }

    CopyState query(std::size_t index) override { return state.at(index); }
    void drain() noexcept override {
        for (auto& event : state)
            if (event == CopyState::copying) event = CopyState::failed;
    }

    void complete(std::size_t index) {
        scratch.at(index) = host.at(index);
        state.at(index) = CopyState::ready;
    }

    std::array<Expert, kPromotionBuffers> host{}, scratch{};
    std::array<CopyState, kPromotionBuffers> state{};
    std::size_t uploads = 0;

    FakeDevice() { state.fill(CopyState::ready); }
};

void async_test() {
    FakeDevice device;
    AsyncRefill refill(device);
    constexpr std::array<std::uint64_t, 1> bytes{4};
    const auto source = [](const Move& move, std::span<std::byte> out) {
        std::ranges::copy(image(move.expert), out.begin());
        return true;
    };
    std::array<Expert, 3> slots{image(1), image(2), image(3)};
    std::array<std::int32_t, 8> table{-1, 0, 1, 2, -1, -1, -1, -1};
    const auto consume = [&](std::uint32_t expert) {
        return slots.at(static_cast<std::size_t>(table.at(expert)));
    };
    const auto install = [&](std::size_t buffer, std::span<const StagedPromotion> staged) {
        check(staged.size() == 1 && staged.front().offset == 0 && staged.front().bytes == 4, "staged span");
        const auto& move = staged.front().move;
        check(consume(move.evict) == image(move.evict), "victim modified before publish");
        check(device.scratch.at(buffer) == image(move.expert), "partial expert published");
        slots.at(move.slot) = device.scratch.at(buffer);
        table.at(move.evict) = -1;
        table.at(move.expert) = static_cast<std::int32_t>(move.slot);
    };

    constexpr std::array moves{Move{0, 0, 1, 4}, Move{0, 1, 2, 5}, Move{0, 2, 3, 6}};
    const auto verify_error = [&] { check(table[4] < 0 && consume(1) == image(1), "old snapshot changed"); };
    refill.submit(moves, bytes, source);
    check(device.uploads == 2, "exactly two staging buffers");
    refill.poll(true, install);
    verify_error();
    device.complete(0);
    refill.poll(false, install);
    verify_error();
    device.state[1] = CopyState::failed;
    refill.poll(false, install);
    check(table[5] < 0 && consume(2) == image(2), "failed copy changed table");

    refill.submit(moves, bytes, source);
    check(device.uploads == 3, "pending slot remains reserved");
    refill.poll(true, install);
    check(table[1] < 0 && consume(4) == image(4), "completed copy was not published");
    refill.cancel();
    const std::array third{moves[2]};
    const std::array cancelled_slot{moves[1]};
    const std::array alias{Move{0, 2, 3, 5}};
    refill.submit(cancelled_slot, bytes, source);
    refill.submit(alias, bytes, source);
    check(device.uploads == 3, "cancelled reservations must outlive DMA");
    device.complete(1);
    refill.poll(true, install);
    check(consume(2) == image(2), "cancelled copy replaced its victim");
    refill.submit(third, bytes, [](const Move&, std::span<std::byte>) { return false; });
    check(device.uploads == 3, "unavailable source was uploaded");
    refill.submit(third, bytes, source);
    device.complete(0);
    refill.poll(true, install);
    check(consume(6) == image(6), "staging is reusable after retirement");
    const auto& stats = refill.stats();
    check(stats.submitted_bytes == 16 && stats.published_bytes == 8 &&
          stats.failed_batches == 1 && stats.cancelled_batches == 1, "promotion receipt");
}

void budget_test() {
    constexpr std::uint64_t MiB = 1ULL << 20U;
    constexpr std::uint64_t GiB = 1ULL << 30U;
    const HybridBudgetRule rule{6 * GiB, 100};
    Decision plain, speculative;
    plain.ok = speculative.ok = true;
    plain.positions = speculative.positions = 4096U;
    plain.mode = Mode::tiered;
    plain.budget = 5 * GiB;
    plain.slots_per_layer = 20U;
    speculative.slots_per_layer = 19U;
    check(admit_draft(rule, false, plain, speculative) == DraftAdmission::small_budget, "small budget");
    check(admit_draft(rule, true, plain, speculative) == DraftAdmission::admitted, "UMA draft policy disabled");
    plain.budget = 6 * GiB;
    check(admit_draft(rule, false, plain, speculative) == DraftAdmission::admitted, "small tier reduction");
    speculative.slots_per_layer = 18U;
    check(admit_draft(rule, false, plain, speculative) == DraftAdmission::expert_residency, "10% tier loss");
    plain.mode = Mode::full;
    speculative.slots_per_layer = 19U;
    check(admit_draft(rule, false, plain, speculative) == DraftAdmission::expert_residency, "full residency loss");
    speculative.positions = 2048U;
    check(admit_draft(rule, false, plain, speculative) == DraftAdmission::target_capacity, "KV capacity loss");

    const auto cold = place_cold_weights(10, {13, 4}, 5, 2, false);
    check(cold.fits && cold.ram == 6 && cold.storage == 4, "RAM then storage");
    check(!place_cold_weights(10, {13, 3}, 5, 2, false).fits, "storage capped");
    check(!place_cold_weights(1, {4, 10}, 4, 1, false).fits, "pinned bytes must fit RAM");
    check(!place_cold_weights(1, {10, 10}, 0, 0, true).fits, "UMA uses one pool");

    Options opt;
    opt.async_buffer_bytes = 2 * MiB;
    const ModelBytes model{16 * MiB, 0, 2, 8, 1, {MiB, MiB}};
    SessionBytes session;
    session.positions = 128;
    session.per_position = MiB / 128;
    const CardBytes card{25 * MiB, 25 * MiB};
    const auto plan = resolve(opt, model, card, session, {5 * GiB});
    check(plan.ok && plan.positions == 128 && plan.async_buffer_bytes == 2 * MiB &&
          plan.slots_per_layer == 1, "two buffers charged against the live pool");
    const auto tight = resolve(opt, model, {24 * MiB, 24 * MiB}, session, {5 * GiB});
    check(tight.ok && tight.positions == 128 && tight.async_buffer_bytes == 0, "preserve KV with tight VRAM");
    auto with_draft_model = model;
    with_draft_model.core += 4 * MiB;
    with_draft_model.mtp_head = 4 * MiB;
    auto with_draft_session = session;
    with_draft_session.fixed += MiB;
    opt.protect_draft_residency = true;
    const auto drop = resolve_with_draft(opt, with_draft_model, card, {5 * GiB}, with_draft_session, session, rule);
    check(drop.ok && drop.draft_veto == "small-budget" && drop.session_total == plan.session_total &&
          drop.slots_per_layer == plan.slots_per_layer, "draft drop recovers target allocation and KV");
    const auto file_backed = resolve(opt, model, card, session, {4 * GiB, 16 * MiB});
    check(file_backed.ok && file_backed.async_buffer_bytes == 0 && file_backed.cold_storage_bytes > 0,
          "bounded storage allows paging but cannot fund pinned RAM");
    opt.unified_memory = true;
    const auto unified = resolve(opt, model, {40 * MiB, 40 * MiB}, session, {5 * GiB});
    check(unified.ok && unified.mode == Mode::full && unified.async_buffer_bytes == 0, "UMA staging disabled");
}
}  // namespace

int main() {
    try {
        async_test();
        budget_test();
        std::cout << "async refill and hybrid budget PASS\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
