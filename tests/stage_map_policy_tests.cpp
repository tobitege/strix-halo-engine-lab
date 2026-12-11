// [multi_device.prefill_stage_map] as planner data (include/strix/pair/stage_map_policy.hpp): flat and per-layer
// [gdn, qsa, moe] row costs, pair costs, and the rank-speed tools (balance_map_ranked, rank_speed_shares, apportion,
// RankSpeedCalibration). Host only.

#include "strix/pair/stage_map_policy.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace md = strix::model_description;
namespace pair = strix::pair;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <class F> std::string refusal(F&& call) {
    try { call(); } catch (const std::invalid_argument& e) { return e.what(); }
    return {};
}

bool near(double a, double b, double tolerance = 1e-12) { return std::abs(a - b) <= tolerance * std::max(1.0, std::abs(b)); }

constexpr auto kLimits = "[multi_device.prefill_stage_map]\nvirtual_stages = 3\nmin_layers = 2\nmax_windows = 32\n";

std::optional<pair::StageMapPolicy> read(const std::string& keys, std::size_t layers) {
    return pair::read_stage_map_policy(md::parse(std::string(kLimits) + keys), layers);
}

// Eight layers of a hybrid: three recurrent layers, then one attention layer, twice. Every layer has an MoE half.
constexpr auto kVectors =
    "layer_cost_ms_per_row = [[0.004, 0, 0.003], [0.004, 0, 0.003], [0.004, 0, 0.003], [0, 0.009, 0.003],\n"
    "                         [0.004, 0, 0.003], [0.004, 0, 0.003], [0.004, 0, 0.003], [0, 0.009, 0.003]]\n";
constexpr auto kPairs = "layer_ms_per_pair = [0, 0, 0, 0.0000001, 0, 0, 0, 0.0000001]\n";

void flat_declaration_is_unchanged() {
    const auto policy = read("layer_ms_per_row = [1, 0.25, 0.5, 2]\n", 4);
    require(policy && policy->virtual_stages == 3U && policy->min_layers == 2U && policy->max_windows == 32U,
        "limits are read");
    require(policy->layer_cost.empty() && policy->layer_ms_per_pair.empty() && policy->rank_speed.empty(),
        "a flat table declares only row totals");
    pair::StageCostModel costs;
    costs.layers.resize(4);
    costs.layers[1].ms_per_pair = 0.125;
    costs.layers[2].first_half_row_share = 0.3;
    costs.layers[2].first_half_pair_share = 0.7;
    costs.hop_latency_ms = 2.0;
    policy->apply_layer_costs(costs);
    require(costs.layers[0].ms_per_row == 1.0 && costs.layers[1].ms_per_row == 0.25 && costs.layers[2].ms_per_row == 0.5 &&
            costs.layers[3].ms_per_row == 2.0, "row costs replace the model's");
    require(costs.layers[1].ms_per_pair == 0.125 && costs.layers[2].first_half_row_share == 0.3 &&
            costs.layers[2].first_half_pair_share == 0.7 && costs.layers[0].first_half_row_share == 0.5 &&
            costs.hop_latency_ms == 2.0, "a flat table touches nothing but the row cost");
    require(policy->layer_ms_at(100000) == policy->layer_ms_per_row, "no pair cost: the row cost at any context");
    require(!pair::read_stage_map_policy(md::parse("[multi_device]\nversion = 1\n"), 4), "the section is opt-in");
}

void cost_vectors() {
    const auto policy = read(std::string(kVectors) + kPairs, 8);
    require(policy && policy->layer_cost.size() == 8 && policy->layer_ms_per_row.size() == 8, "one vector per layer");
    require(near(policy->layer_ms_per_row[0], 0.007) && near(policy->layer_ms_per_row[3], 0.012),
        "the row total of a layer is the sum of its sub-blocks");
    require(policy->layer_cost[0].gdn == 0.004 && policy->layer_cost[0].qsa == 0.0 && policy->layer_cost[3].qsa == 0.009 &&
            policy->layer_cost[3].moe == 0.003, "sub-block costs keep their places");

    pair::StageCostModel costs;
    costs.layers.resize(8);
    costs.layers[0].ms_per_pair = 9.0;   // replaced: the table declares pair costs
    policy->apply_layer_costs(costs);
    require(near(costs.layers[0].first_half_row_share, 0.004 / 0.007) && near(costs.layers[3].first_half_row_share, 0.75),
        "a half cut splits a layer at its mixer share, not in two");
    require(costs.layers[0].ms_per_pair == 0.0 && costs.layers[3].ms_per_pair == 0.0000001 &&
            costs.layers[3].first_half_pair_share == 1.0, "pair costs are attention work, before the half cut");

    // An attention layer grows with the context it attends over; a recurrent layer does not.
    const auto short_context = policy->layer_ms_at(0), long_context = policy->layer_ms_at(262144);
    require(short_context == policy->layer_ms_per_row && long_context[0] == short_context[0] &&
            near(long_context[3], 0.012 + 0.0262144), "context prices only the layers that declare a pair cost");

    // The event model accepts the vector costs, including a half cut inside an attention layer.
    pair::StageCostModel priced;
    priced.layers.resize(8);
    policy->apply_layer_costs(priced);
    pair::StageMap half = pair::StageMap::parse("0,3.5,8", 8);
    pair::StageMap whole = pair::StageMap::parse("0,4,8", 8);
    const double with_half = pair::stage_map_wall_ms(half, priced, 8192, 2048);
    const double with_whole = pair::stage_map_wall_ms(whole, priced, 8192, 2048);
    require(std::isfinite(with_half) && std::isfinite(with_whole) && with_half != with_whole,
        "half-layer cuts are priced from the sub-block costs");
}

void refusals() {
    const auto refused = [](const std::string& keys, std::size_t layers, std::string_view needle) {
        const auto why = refusal([&] { (void)read(keys, layers); });
        if (why.find(needle) == std::string::npos)
            throw std::runtime_error("expected a refusal containing '" + std::string(needle) + "', got '" + why + "'");
    };
    refused("", 4, "one cost per model layer");
    refused("layer_ms_per_row = [1, 2]\n", 4, "one cost per model layer");
    refused("layer_ms_per_row = [1, 2, 0, 4]\n", 4, "finite and positive");
    refused("layer_ms_per_row = [1, 2, 'x', 4]\n", 4, "finite and positive");
    refused("layer_ms_per_row = 3\n", 4, "must be an array");
    refused("layer_ms_per_row = [1, 1]\nlayer_cost_ms_per_row = [[1, 0, 0], [1, 0, 0]]\n", 2, "not both");
    refused("layer_cost_ms_per_row = [[1, 0, 0]]\n", 2, "one [gdn, qsa, moe] vector per model layer");
    refused("layer_cost_ms_per_row = [[1, 0], [1, 0, 0]]\n", 2, "[gdn, qsa, moe]");
    refused("layer_cost_ms_per_row = [1, 2]\n", 2, "[gdn, qsa, moe]");
    refused("layer_cost_ms_per_row = [[1, -1, 1], [1, 0, 0]]\n", 2, "non-negative");
    refused("layer_cost_ms_per_row = [[0, 0, 0], [1, 0, 0]]\n", 2, "not all zero");
    refused("layer_cost_ms_per_row = [['a', 0, 0], [1, 0, 0]]\n", 2, "non-negative");
    refused("layer_ms_per_row = [1, 1]\nlayer_ms_per_pair = [0]\n", 2, "layer_ms_per_pair needs one cost");
    refused("layer_ms_per_row = [1, 1]\nlayer_ms_per_pair = [0, -1]\n", 2, "non-negative");
    refused("layer_ms_per_row = [1, 1]\nrank_speed = [1]\n", 2, "one speed per rank");
    refused("layer_ms_per_row = [1, 1]\nrank_speed = [1, 0]\n", 2, "finite and positive");
    refused("layer_ms_per_row = [1, 1]\nrank_speed = [1, 'fast']\n", 2, "finite and positive");
    const auto speeds = read("layer_ms_per_row = [1, 1]\nrank_speed = [1, 0.8]\n", 2);
    require(speeds && speeds->rank_speed == std::vector<double>{1.0, 0.8}, "declared rank speeds are read");

    pair::StageCostModel costs;
    costs.layers.resize(3);
    require(!refusal([&] { speeds->apply_layer_costs(costs); }).empty(), "a cost model of another depth is refused");
}

double slowest(const pair::StageMap& map, std::span<const double> layer_ms, double tail, std::span<const double> speed) {
    return pair::slowest_stage_ms(map, layer_ms, tail, speed);
}

// Every map of world * v stages over `layers` layers with legal whole cuts: the brute-force minimum.
double brute_force(std::span<const double> layer_ms, double tail, std::uint32_t stages, std::span<const double> speed,
                   const std::function<bool(std::uint32_t)>& legal) {
    const auto layers = static_cast<std::uint32_t>(layer_ms.size());
    double best = std::numeric_limits<double>::infinity();
    std::vector<std::uint32_t> cuts(stages + 1U, 0U);
    cuts[stages] = layers;
    const std::function<void(std::uint32_t)> visit = [&](std::uint32_t k) {
        if (k == stages) {
            double worst = 0.0;
            for (std::uint32_t s = 0; s < stages; ++s) {
                double ms = s + 1U == stages ? tail : 0.0;
                for (std::uint32_t l = cuts[s]; l < cuts[s + 1U]; ++l) ms += layer_ms[l];
                worst = std::max(worst, ms / speed[s % speed.size()]);
            }
            best = std::min(best, worst);
            return;
        }
        for (std::uint32_t cut = cuts[k - 1U] + 1U; cut + (stages - k) <= layers; ++cut)
            if (legal(cut)) { cuts[k] = cut; visit(k + 1U); }
    };
    visit(1U);
    return best;
}

void ranked_balance() {
    const auto any = [](std::uint32_t) { return true; };
    const std::vector<double> uniform(40, 1.0);
    constexpr std::array equal{1.0, 1.0}, same_slow{0.7, 0.7};
    for (const std::uint32_t v : {1U, 2U, 3U, 5U}) {
        const auto incumbent = pair::balance_map(uniform, 0.5, v, any);
        require(pair::balance_map_ranked(uniform, 0.5, v, any, equal).text() == incumbent.text() &&
                pair::balance_map_ranked(uniform, 0.5, v, any, same_slow).text() == incumbent.text(),
            "equal rank speeds give exactly the incumbent cuts");
    }

    // Rank 1 at 80 % speed: with v = 1 the cut moves from 20 to 22 (22 / 1.0 against 18 / 0.8).
    constexpr std::array throttled{1.0, 0.8};
    const auto two = pair::balance_map_ranked(uniform, 0.0, 1, any, throttled);
    require(two.text() == "0,22,40" && near(slowest(two, uniform, 0.0, throttled), 22.5),
        "the slower rank runs fewer layers");
    require(near(slowest(pair::balance_map(uniform, 0.0, 1, any), uniform, 0.0, throttled), 25.0),
        "the even cut leaves the slower rank 11 % behind");

    // Mixed layer costs (recurrent 0.007, attention 0.012 every fourth), a tail on the last stage, cuts legal only
    // before an attention layer or at even layers: the search is exact.
    std::vector<double> hybrid(16);
    for (std::size_t l = 0; l < hybrid.size(); ++l) hybrid[l] = l % 4 == 3 ? 0.012 : 0.007;
    const auto legal = [](std::uint32_t layer) { return layer % 2U == 0U; };
    for (const auto& speed : {std::array{1.0, 0.8}, std::array{0.6, 1.0}, std::array{1.0, 0.93}}) {
        for (const std::uint32_t v : {1U, 2U, 3U}) {
            const auto map = pair::balance_map_ranked(hybrid, 0.004, v, legal, speed);
            require(map.stages() == 2U * v && map.world == 2U, "world * v stages");
            for (std::uint32_t s = 1; s < map.stages(); ++s)
                require(!map.cuts[s].half && legal(map.cuts[s].layer), "every inner cut is legal");
            const double found = slowest(map, hybrid, 0.004, speed);
            require(near(found, brute_force(hybrid, 0.004, 2U * v, speed, legal), 1e-9),
                "the ranked balance is the minimum over every legal map");
            const auto even = pair::balance_map(hybrid, 0.004, v, legal);
            require(found <= slowest(even, hybrid, 0.004, speed) + 1e-12, "never slower than the speed-blind cuts");
        }
    }
    // Three ranks.
    constexpr std::array three{1.0, 0.5, 1.0};
    const std::vector<double> flat(30, 1.0);
    const auto ring = pair::balance_map_ranked(flat, 0.0, 1, any, three);
    require(ring.world == 3U && ring.text() == "0,12,18,30", "a half-speed middle rank takes half the layers of its peers");

    require(!refusal([&] { (void)pair::balance_map_ranked(uniform, 0.0, 1, any, std::array{1.0}); }).empty() &&
            !refusal([&] { (void)pair::balance_map_ranked(uniform, 0.0, 1, any, std::array{1.0, 0.0}); }).empty() &&
            !refusal([&] { (void)pair::balance_map_ranked(uniform, 0.0, 21, any, throttled); }).empty() &&
            !refusal([&] { (void)pair::balance_map_ranked(uniform, 0.0, 1, [](std::uint32_t) { return false; }, throttled); }).empty(),
        "invalid speeds, too many stages and no legal cut are refused");
    require(!refusal([&] { (void)pair::slowest_stage_ms(two, flat, 0.0, throttled); }).empty() &&
            !refusal([&] { (void)pair::slowest_stage_ms(pair::StageMap::parse("0,3.5,8", 8), std::vector<double>(8, 1.0), 0.0, throttled); }).empty(),
        "pricing refuses a mismatched map and half cuts");
}

void shares_and_apportionment() {
    const auto even = pair::rank_speed_shares(std::array{0.9, 0.9});
    require(even == std::vector<double>{0.5, 0.5}, "equal speeds: equal shares, exactly");
    const auto skew = pair::rank_speed_shares(std::array{1.0, 0.8});
    require(near(skew[0], 1.0 / 1.8) && near(skew[1], 0.8 / 1.8) && near(skew[0] + skew[1], 1.0), "shares follow speed");
    const auto floored = pair::rank_speed_shares(std::array{1.0, 0.05}, 0.2);
    require(near(floored[0], 0.8) && near(floored[1], 0.2), "no rank below the floor");
    const auto three = pair::rank_speed_shares(std::array{1.0, 1.0, 0.02}, 0.1);
    require(near(three[0], 0.45) && near(three[1], 0.45) && near(three[2], 0.1), "the floor is taken from the others by speed");
    require(!refusal([] { (void)pair::rank_speed_shares(std::array{1.0}); }).empty() &&
            !refusal([] { (void)pair::rank_speed_shares(std::array{1.0, -1.0}); }).empty() &&
            !refusal([] { (void)pair::rank_speed_shares(std::array{1.0, 1.0}, 0.6); }).empty(), "invalid share inputs");

    const auto experts = pair::apportion(256, skew);
    require(experts == std::vector<std::uint32_t>{142, 114}, "256 experts at 1 : 0.8");
    require(pair::apportion(256, even) == std::vector<std::uint32_t>{128, 128}, "equal shares halve the experts");
    require(pair::apportion(7, std::array{0.5, 0.5}) == std::vector<std::uint32_t>{4, 3}, "ties go to the lower rank");
    require(pair::apportion(4, std::array{0.999, 0.001}) == std::vector<std::uint32_t>{3, 1}, "every rank keeps a unit");
    require(pair::apportion(1, std::array{0.4, 0.6}) == std::vector<std::uint32_t>{0, 1}, "fewer units than ranks");
    require(pair::apportion(0, std::array{0.4, 0.6}) == std::vector<std::uint32_t>{0, 0}, "nothing to split");
    for (const std::uint32_t count : {3U, 16U, 129U, 512U}) {
        const auto split = pair::apportion(count, three);
        require(split[0] + split[1] + split[2] == count, "apportionment conserves the count");
    }
    require(!refusal([] { (void)pair::apportion(8, std::array{0.7, 0.7}); }).empty() &&
            !refusal([] { (void)pair::apportion(8, std::array{1.2, -0.2}); }).empty(), "shares must sum to 1");
}

void calibration() {
    pair::RankSpeedCalibration ranks(2);
    require(!ranks.calibrated() && ranks.speeds() == std::vector<double>{1.0, 1.0} && !ranks.rebalance_due(),
        "unmeasured ranks keep the prior and ask for nothing");
    ranks.observe(0, 125.0, 10.0);   // 12.5 ms per unit
    require(!ranks.calibrated() && !ranks.rebalance_due(), "one rank alone does not calibrate the pair");
    ranks.observe(1, 0.0, 10.0);     // an idle step
    ranks.observe(1, 5.0, 0.0);      // no work
    require(!ranks.calibrated(), "idle and empty steps are not samples");
    ranks.observe(1, 100.0, 10.0);   // 10 ms per unit
    require(ranks.calibrated() && near(ranks.speeds()[0], 0.8) && ranks.speeds()[1] == 1.0, "speed relative to the fastest rank");
    require(ranks.rebalance_due(), "20 % asymmetry is outside the deadband");
    const auto adopted = ranks.rebalance();
    require(near(adopted[0], 0.8) && !ranks.rebalance_due() && ranks.adopted() == adopted, "adopted speeds are the new reference");

    // 1 % of noise stays inside the 3 % deadband; alpha = 0.15 moves the estimate by 15 % of each difference.
    ranks.observe(0, 126.25, 10.0);
    require(near(ranks.speeds()[0], 10.0 / (12.5 + 0.15 * 0.125)) && !ranks.rebalance_due(), "noise does not move the map");
    for (int i = 0; i < 40; ++i) ranks.observe(0, 143.0, 10.0);   // the node throttles to 14.3 ms per unit
    require(ranks.rebalance_due() && near(ranks.speeds()[0], 10.0 / 14.3, 1e-2), "a real drift asks for a rebalance");
    const auto shares = pair::rank_speed_shares(ranks.rebalance());
    require(near(shares[0] + shares[1], 1.0) && shares[0] < 0.42 && shares[0] > 0.40, "shares follow the calibrated speeds");

    // A declared prior is used until both ranks are measured, normalised to the fastest.
    pair::RankSpeedCalibration declared(std::vector<double>{2.0, 1.6});
    require(near(declared.speeds()[0], 1.0) && near(declared.speeds()[1], 0.8), "declared prior, normalised");
    require(!refusal([] { pair::RankSpeedCalibration bad(1); }).empty() &&
            !refusal([] { pair::RankSpeedCalibration bad(2, 0.0); }).empty() &&
            !refusal([] { pair::RankSpeedCalibration bad(std::vector<double>{1.0, 0.0}); }).empty(), "invalid calibration inputs");
    bool out_of_range = false;
    try { declared.observe(2, 1.0, 1.0); } catch (const std::out_of_range&) { out_of_range = true; }
    require(out_of_range, "a rank outside the world is refused");
}

// Declared table to a calibrated map: the policy's vectors price the layers, the calibration supplies the speeds.
void policy_to_ranked_map() {
    const auto policy = read(std::string(kVectors) + kPairs + "rank_speed = [1.0, 0.8]\n", 8);
    const auto legal = [](std::uint32_t) { return true; };
    pair::RankSpeedCalibration ranks(policy->rank_speed);
    const auto at_start = pair::balance_map_ranked(policy->layer_ms_at(0), 0.0, 1, legal, ranks.speeds());
    const auto even = pair::balance_map(policy->layer_ms_at(0), 0.0, 1, legal);
    require(at_start.cuts[1].layer > even.cuts[1].layer, "the declared prior already moves the cut towards the faster rank");
    // The measurement says the opposite: rank 0 is the slow one.
    ranks.observe(0, 20.0, 1.0);
    ranks.observe(1, 10.0, 1.0);
    require(ranks.rebalance_due(), "measurement overrides the prior");
    const auto measured = pair::balance_map_ranked(policy->layer_ms_at(0), 0.0, 1, legal, ranks.rebalance());
    require(measured.cuts[1].layer < even.cuts[1].layer, "the calibrated map follows the measured speeds");
    // A long context makes the attention layers heavier: the same speeds, another balance of costs.
    const auto late = policy->layer_ms_at(1U << 20U);
    require(pair::slowest_stage_ms(pair::balance_map_ranked(late, 0.0, 1, legal, ranks.adopted()), late, 0.0, ranks.adopted()) <=
            pair::slowest_stage_ms(measured, late, 0.0, ranks.adopted()) + 1e-12, "re-balancing for the context never loses");
}

} // namespace

// S2 - S5 of the review: inputs a planner cannot order are refused by name, not turned into a map.
void review_edges() {
    const auto any = [](std::uint32_t) { return true; };
    constexpr std::array throttled{1.0, 0.8}, equal{1.0, 1.0};
    constexpr double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
    const std::vector<double> flat(8, 1.0);
    // S2: non-finite or negative costs, with unequal and with equal rank speeds.
    for (const double bad : {nan, inf, -inf, -1.0}) {
        auto layers = flat;
        layers[3] = bad;
        for (const auto& speeds : {throttled, equal}) {
            require(refusal([&] { (void)pair::balance_map_ranked(layers, 0.0, 1, any, speeds); }).find("finite and non-negative") !=
                    std::string::npos, "a layer cost that is not a finite non-negative number is refused by name");
            require(refusal([&] { (void)pair::balance_map_ranked(flat, bad, 1, any, speeds); }).find("finite and non-negative") !=
                    std::string::npos, "a tail cost that is not a finite non-negative number is refused by name");
        }
        const auto map = pair::balance_map_ranked(flat, 0.0, 1, any, throttled);
        require(refusal([&] { (void)pair::slowest_stage_ms(map, layers, 0.0, throttled); }).find("finite and non-negative") !=
                std::string::npos && !refusal([&] { (void)pair::slowest_stage_ms(map, flat, bad, throttled); }).empty(),
            "pricing a map refuses the same costs");
    }
    const auto priced = pair::balance_map_ranked(flat, 0.0, 1, any, throttled);
    require(!refusal([&] { (void)pair::slowest_stage_ms(priced, flat, 0.0, std::array{1.0, 0.0}); }).empty() &&
            !refusal([&] { (void)pair::slowest_stage_ms(priced, flat, 0.0, std::array{1.0, nan}); }).empty(),
        "pricing a map refuses rank speeds it cannot divide by");
    // Finite costs whose sum (or whose time on a very slow rank) is not finite cannot be ordered either.
    const std::vector<double> huge(8, std::numeric_limits<double>::max() / 2.0);
    require(refusal([&] { (void)pair::balance_map_ranked(huge, 0.0, 1, any, throttled); }).find("not finite") != std::string::npos &&
            refusal([&] { (void)pair::balance_map_ranked(flat, 0.0, 1, any, std::array{1.0, 1e-308}); }).find("not finite") !=
                std::string::npos, "an overflowing cost table is refused");
    // Zero costs are legal (a layer without work) and still give a valid map.
    std::vector<double> sparse(8, 0.0);
    sparse[7] = 1.0;
    require(pair::balance_map_ranked(sparse, 0.0, 1, any, throttled).stages() == 2U, "zero-cost layers are planned");

    // S3: speeds so large that their sum overflows still share by their ratio; a subnormal sample is not a speed.
    constexpr double big = std::numeric_limits<double>::max();
    const auto shares = pair::rank_speed_shares(std::array{big, big / 2.0});
    require(near(shares[0], 2.0 / 3.0) && near(shares[1], 1.0 / 3.0) && near(shares[0] + shares[1], 1.0),
        "shares of very large speeds are their ratio, not zero");
    const auto three = pair::rank_speed_shares(std::array{big, big, big / 2.0}, 0.1);
    require(near(three[0], 0.4) && near(three[2], 0.2) && near(three[0] + three[1] + three[2], 1.0), "three large speeds");
    pair::RankSpeedCalibration ranks(2);
    ranks.observe(0, std::numeric_limits<double>::denorm_min(), 1.0);   // 1 / sample is infinite
    require(!ranks.calibrated(), "a sample whose speed is not finite is not a sample");
    ranks.observe(0, 10.0, 1.0);
    ranks.observe(1, 20.0, 1.0);
    const auto speeds = ranks.speeds();
    require(ranks.calibrated() && speeds[0] == 1.0 && near(speeds[1], 0.5) && std::isfinite(speeds[0] + speeds[1]),
        "calibrated speeds are finite");
    require(!refusal([] { pair::RankSpeedCalibration apart(std::vector<double>{1e300, 1e-300}); }).empty(),
        "prior speeds that cannot be compared are refused");

    // S4: a policy built by hand with short tables is refused instead of indexed past its end.
    pair::StageMapPolicy manual{2, 1, 4, {1.0, 1.0, 1.0, 1.0}};
    manual.layer_ms_per_pair = {0.001, 0.001};
    require(refusal([&] { (void)manual.layer_ms_at(100); }).find("one entry per layer cost") != std::string::npos,
        "a short pair-cost table is refused");
    manual.layer_ms_per_pair.clear();
    manual.layer_cost = {{1.0, 0.0, 0.0}};
    pair::StageCostModel costs;
    costs.layers.resize(4);
    require(refusal([&] { manual.apply_layer_costs(costs); }).find("one entry per layer cost") != std::string::npos,
        "a short cost-vector table is refused");
    manual.layer_cost.clear();
    manual.layer_ms_per_pair = {0.0, 0.0, 0.0, 0.5};
    require(manual.layer_ms_at(10) == std::vector<double>{1.0, 1.0, 1.0, 6.0}, "complete tables are applied");

    // S5: declared rank speeds name every rank of the world the policy is bound to; a zero share takes no unit.
    manual.rank_speed = {1.0, 0.8, 0.9};
    require(refusal([&] { manual.require_ranks(2); }).find("declares 3 ranks, the placement has 2") != std::string::npos,
        "three declared speeds are not a pair");
    manual.require_ranks(3);
    manual.rank_speed.clear();
    manual.require_ranks(2);   // no declaration: equal ranks, any world
    require(pair::apportion(8, std::array{1.0, 0.0}) == std::vector<std::uint32_t>{8, 0} &&
            pair::apportion(8, std::array{0.0, 0.5, 0.5}) == std::vector<std::uint32_t>{0, 4, 4},
        "a rank with a zero share receives no unit");
}

int main() {
    try {
        flat_declaration_is_unchanged();
        cost_vectors();
        refusals();
        ranked_balance();
        shares_and_apportionment();
        calibration();
        policy_to_ranked_map();
        review_edges();
    } catch (const std::exception& e) {
        std::cerr << "stage_map_policy_tests: " << e.what() << '\n';
        return 1;
    }
    std::cout << "stage map policy: cost vectors, ranked balance, shares and calibration passed\n";
    return 0;
}
