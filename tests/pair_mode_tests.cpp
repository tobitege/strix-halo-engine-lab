#include "strix/pair/mode.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {
namespace pair = strix::pair;
namespace deploy = strix::deploy;
constexpr std::uint64_t GiB = 1ULL << 30;

void check(bool pass, const char* message) {
    if (!pass) throw std::runtime_error(message);
}

deploy::DeviceFacts profile(std::uint64_t gib) {
    deploy::DeviceFacts d;
    d.mem_total_bytes = gib * GiB;
    d.mem_free_bytes = (gib - 4U) * GiB;
    d.source = "test-profile";
    d.unified = true;
    return d;
}

pair::ModeInventory fixture(std::uint64_t weights, std::uint64_t shard) {
    const auto footprint = [](std::uint64_t bytes) {
        deploy::Footprint f;
        f.weights = bytes;
        f.kv_per_token = 64U * 1024U;
        f.workspace = 5 * GiB;
        f.staging = GiB;
        f.elastic_extra.emplace_back("optional-cache", 2 * GiB);
        return f;
    };
    return {[=](unsigned) { return footprint(weights); }, [=](unsigned) { return footprint(shard); },
            true, "ep/tp", true};
}
} // namespace

int main() try {
    using Mode = pair::StartupMode;
    const std::array small{profile(128), profile(128)};
    const std::array large{profile(192), profile(192)};
    const std::array mixed{profile(128), profile(192)};
    const auto qwen = fixture(24 * GiB, 13 * GiB);
    auto deepseek = fixture(158 * GiB, 81 * GiB);
    const auto resolve = [](const auto& nodes, const auto& model, Mode mode = Mode::automatic) {
        return pair::resolve_mode(mode, nodes, 32768, 4, 8 * GiB, model);
    };
    check(resolve(small, qwen).effective == Mode::replica, "Qwen4 at 128 GiB");
    check(resolve(large, qwen).effective == Mode::replica, "Qwen4 at 192 GiB");
    check(resolve(small, deepseek).effective == Mode::split, "DeepSeek V4.1 at 128 GiB");
    check(resolve(large, deepseek).effective == Mode::replica, "DeepSeek V4.1 at 192 GiB");
    const auto hetero = resolve(mixed, deepseek);
    check(hetero.effective == Mode::replica && !hetero.replicas[0] && hetero.replicas[1], "mixed ranks");
    check(hetero.whole[1]->kv_bytes == 8 * GiB, "context times all slots");
    check(hetero.whole[1]->free_after_bytes == 6 * GiB, "margin and optional cache charged once");
    check(resolve(mixed, deepseek, Mode::disaggregate).effective == std::nullopt, "handoff needs both footprints");
    check(resolve(large, deepseek, Mode::disaggregate).effective == Mode::disaggregate, "explicit handoff");
    check(resolve(small, deepseek, Mode::replica).effective == std::nullopt, "explicit replica fails without fallback");
    check(resolve(large, deepseek, Mode::split).effective == Mode::split, "explicit split");
    check(resolve(std::span(small).first(1), deepseek).preferred == std::nullopt, "unknown peer stays pending");
    const auto rank1 = pair::mode_inspection_devices(deploy::Spec{}, 1, large[1]);
    const auto pending = resolve(rank1, deepseek);
    check(!pending.preferred && pending.memory[0].total == 0 && pending.memory[1].total == large[1].mem_total_bytes,
          "inspection retains the observed rank number while the peer is unknown");
    auto tighter = large;
    tighter[0].mem_free_bytes = 128 * GiB;
    check(!resolve(tighter, deepseek).replicas[0] && resolve(tighter, deepseek).replicas[1],
          "placement uses available bytes instead of installed memory");
    auto asymmetric = deepseek;
    asymmetric.whole = [](unsigned rank) {
        deploy::Footprint f;
        f.weights = 158 * GiB;
        f.workspace = rank == 0 ? 32 * GiB : 2 * GiB;
        return f;
    };
    check(!resolve(large, asymmetric).replicas[0] && resolve(large, asymmetric).replicas[1],
          "each worker's native owner census participates in placement");
    deepseek.replica_bound = false;
    const auto conservative = resolve(large, deepseek);
    check(conservative.preferred == Mode::replica && conservative.effective == Mode::split, "unbound replica keeps split executor");
    std::optional<Mode> cli, http;
    pair::take_mode(cli, "--pair-mode=split", [] { return "unused"; });
    pair::take_mode(http, "--pair-mode", [] { return "split"; });
    check(pair::mode_json(resolve(large, deepseek, *cli)).dump() ==
          pair::mode_json(resolve(large, deepseek, *http)).dump(), "same mode and receipt through both flag spellings");
    check(pair::mode_argument(*cli) == "--pair-mode=split", "launcher spelling");
    bool duplicate = false;
    try { pair::take_mode(cli, "--pair-mode=replica", [] { return "unused"; }); }
    catch (const std::invalid_argument&) { duplicate = true; }
    check(duplicate, "duplicate mode refused");

    // The executors the bindings declare today (apps/qwen_deploy.inc resolve_pair_mode: whole model, replica bound,
    // no split form, no handoff; apps/deepseek41_deploy.inc deepseek_pair_mode: EP2 split, and replica = both EP2 ranks
    // in one process, charged with co_resident_footprint).
    auto qwen_bound = qwen;
    qwen_bound.split = {};
    qwen_bound.split_form = {};
    qwen_bound.disaggregate_bound = false;
    const auto ds_rank = [](unsigned) {
        deploy::Footprint f;
        f.weights = 79 * GiB;
        f.kv_per_token = 32U * 1024U;  // attention TP: half the heads' state per rank
        f.workspace = 5 * GiB;
        f.staging = GiB;
        f.elastic_extra.emplace_back("optional-cache", GiB);
        return f;
    };
    pair::ModeInventory ds_bound;
    ds_bound.whole = [=](unsigned) { return pair::co_resident_footprint(ds_rank(0), ds_rank(1), 32768, 4); };
    ds_bound.split = ds_rank;
    ds_bound.replica_bound = true;
    ds_bound.split_form = "ep2";
    ds_bound.disaggregate_bound = false;
    {
        const auto both = pair::co_resident_footprint(ds_rank(0), ds_rank(1), 32768, 4);
        check(both.weights == 158 * GiB && both.kv_total == 8 * GiB && both.workspace == 10 * GiB && both.staging == 2 * GiB &&
              both.elastic_extra.size() == 2, "co-resident ledger: both ranks' weights, state, workspaces and caches");
        auto fixed = ds_rank(0);
        fixed.kv_total = 3 * GiB;
        check(pair::co_resident_footprint(fixed, ds_rank(1), 32768, 4).kv_total == 7 * GiB,
              "a complete state reservation is charged as given, a per-token one at context x slots");
    }
    const auto role = [](const pair::ModeDecision& d, unsigned rank) {
        const auto json = pair::mode_json(d);
        return json.find("nodes")->as_array().at(rank).find("role")->as_string();
    };
    // 128 GiB class (lab nodes): Qwen4 runs two replicas, DeepSeek V4.1 runs the EP2 split.
    const auto q128 = resolve(small, qwen_bound);
    check(q128.effective == Mode::replica && q128.replicas[0] && q128.replicas[1] && role(q128, 0) == "replica" &&
          role(q128, 1) == "replica", "Qwen4 128 GiB: replica on both nodes");
    const auto d128 = resolve(small, ds_bound);
    check(d128.preferred == Mode::split && d128.effective == Mode::split && role(d128, 0) == "split", "DeepSeek 128 GiB: split");
    // 192 GiB class: both EP2 ranks fit on each node, so auto and an explicit request run two replicas (cx-pairrev3 HIGH 1).
    const auto d192 = resolve(large, ds_bound);
    check(d192.preferred == Mode::replica && d192.effective == Mode::replica && d192.replicas[0] && d192.replicas[1] &&
          role(d192, 0) == "replica" && role(d192, 1) == "replica", "DeepSeek 192 GiB: replica on both nodes");
    check(resolve(large, ds_bound, Mode::replica).effective == Mode::replica, "DeepSeek 192 GiB explicit replica");
    check(resolve(small, ds_bound, Mode::replica).effective == std::nullopt, "DeepSeek 128 GiB explicit replica refused");
    const auto d_mixed = resolve(mixed, ds_bound);
    check(d_mixed.effective == Mode::replica && !d_mixed.replicas[0] && d_mixed.replicas[1] && role(d_mixed, 0) == "idle" &&
          role(d_mixed, 1) == "replica", "DeepSeek 128 + 192 GiB: one replica, the small node idles");
    check(resolve(large, qwen_bound).effective == Mode::replica, "Qwen4 192 GiB: replica");
    // Insufficient memory: no mode is admitted, and the receipt names the reason; context and slots are not lowered.
    const std::array tiny{profile(64), profile(64)};
    const auto q64 = resolve(tiny, ds_bound);
    check(!q64.effective && q64.preferred == Mode::split && q64.reason == "split footprint not admitted on both nodes" &&
          q64.context == 32768 && q64.slots == 4, "DeepSeek on 64 GiB nodes refused at the requested geometry");
    const std::array none{profile(16), profile(16)};
    const auto q16 = resolve(none, qwen_bound);
    check(!q16.effective && q16.preferred == Mode::replica && q16.reason == "whole model fits on neither node",
          "Qwen4 on 16 GiB nodes refused with the capacity reason");
    check(resolve(small, qwen_bound, Mode::disaggregate).reason == "disaggregate executor unavailable" &&
          resolve(large, ds_bound, Mode::disaggregate).reason == "disaggregate executor unavailable", "handoff unbound");

    // Ranks that requested different modes (or run different executions) fail at the agreement, on both sides.
    std::vector<std::byte> sent;
    const deploy::Exchange record = [&](std::span<const std::byte> out, std::span<std::byte> in) {
        sent.assign(out.begin(), out.end());
        std::fill(in.begin(), in.end(), std::byte{0});
    };
    try { pair::agree_mode(q128, "pack|fast", record); } catch (const std::runtime_error&) {}
    const deploy::Exchange replay = [&](std::span<const std::byte>, std::span<std::byte> in) {
        std::copy_n(sent.begin(), std::min(sent.size(), in.size()), in.begin());
    };
    pair::agree_mode(q128, "pack|fast", replay);
    const auto refused = [&](const pair::ModeDecision& d, std::string_view execution) {
        try { pair::agree_mode(d, execution, replay); }
        catch (const std::runtime_error&) { return true; }
        return false;
    };
    check(refused(resolve(small, qwen_bound, Mode::replica), "pack|fast"), "peer requested auto, this rank replica");
    check(refused(q128, "pack|exact"), "peer runs another execution identity");

    // One admitted plan for inspection and execution (cx-pairrev2 HIGH 2): the decision charges the plan's geometry,
    // the launch refuses a plan with another geometry or a context it would not run.
    deploy::Plan plan;
    plan.refused = false;
    plan.chosen.context = 16384;
    plan.chosen.slots = 6;
    const auto g = pair::plan_geometry(plan);
    check(g.context == 16384 && g.slots == 6, "plan geometry");
    const auto planned = pair::resolve_mode(Mode::automatic, small, g.context, g.slots, 8ULL << 30, qwen_bound);
    check(planned.context == 16384 && planned.slots == 6, "the decision charges the plan's context and slots");
    pair::require_plan_matches(planned, plan);
    const auto throws = [](auto&& f) {
        try { f(); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    check(throws([&] { pair::require_plan_matches(q128, plan); }), "a decision on another geometry is refused at launch");
    check(throws([&] { (void)pair::plan_geometry(plan, std::uint64_t{32768}); }),
          "a plan context the launch would not run is refused");
    check(!throws([&] { (void)pair::plan_geometry(plan, std::uint64_t{16384}); }), "the same context is admitted");
    deploy::Plan no;
    no.refusal = "insufficient memory";
    check(throws([&] { (void)pair::plan_geometry(no); }), "a refused plan has no geometry");
    // cx-pairrev3 HIGH 2: a refused plan refuses every mode; inspection exits nonzero exactly when no mode runs.
    no.requested.context = 8192;
    no.requested.slots = 2;
    const auto plan_no = pair::plan_refused_mode(Mode::automatic, no);
    check(!plan_no.effective && !plan_no.preferred && plan_no.reason == "deployment plan refused: insufficient memory" &&
          plan_no.context == 8192 && plan_no.slots == 2 && pair::inspection_status(plan_no) == 2,
          "refused plan: no mode, the plan's reason, status 2");
    check(pair::mode_json(plan_no).find("effective")->as_string() == "pending" &&
          pair::mode_json(plan_no).find("nodes")->as_array().at(0).find("role")->as_string() == "idle", "refused plan receipt");
    check(pair::inspection_status(q128) == 0 && pair::inspection_status(q16) == 2 && pair::inspection_status(d_mixed) == 0,
          "inspection status follows the effective mode only");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
