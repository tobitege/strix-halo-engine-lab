// Host tests: resident pair forms (strix/deploy/resident_pair.hpp) with the Qwen4 described binding
// (strix/qwen_resident_pair.hpp). Two ranks run on threads over a loopback Exchange: ownership, initial
// disagreement, cancellation, return to rank 0, reopen, and command line / server parity of the route digest.
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "strix/qwen_resident_pair.hpp"
#include "strix/qwen_resident_decode.hpp"

namespace {
namespace dp = strix::deploy;
namespace rs = strix::deploy::resident;
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what.c_str()); ++failures; }
}

// Qwen4 35B-A3B contract dimensions (models/qwen4-35b-a3b.toml), in the ModelContract field names.
struct Qwen4Contract {
    std::string_view name = "qwen4-35b-a3b";
    std::uint64_t hidden_layers = 40, full_attention_interval = 4, hidden_size = 2048, hc_count = 4;
    std::uint64_t kv_heads = 2, head_dim = 256;
    std::uint64_t gdn_key_heads = 16, gdn_key_head_dim = 128, gdn_value_heads = 32, gdn_value_head_dim = 128, gdn_conv_kernel = 4;
    std::uint64_t indexer_kv_heads = 1, indexer_head_dim = 128, indexer_compress_ratio = 4;
};

constexpr std::uint64_t kGiB = 1ULL << 30;
std::vector<dp::DeviceFacts> nodes(std::size_t n, std::uint64_t free = 120000ULL << 20) {
    std::vector<dp::DeviceFacts> out(n);
    for (auto& d : out) {
        d.gfx_target = "gfx1151";
        d.unified = true;
        d.source = "fixture";
        d.mem_total_bytes = 120000ULL << 20;
        d.mem_free_bytes = free;
    }
    return out;
}
dp::LayerInventory qwen4(std::vector<std::string> topologies = {"pipeline", "tp2"}) {
    const auto s = strix::qwen_resident::shape_of(Qwen4Contract{});
    return strix::qwen_resident::inventory(s, std::vector<std::uint64_t>(40, kGiB / 2), kGiB, kGiB, kGiB / 4, 2048,
                                           std::move(topologies));
}

// Symmetric rendezvous: each call hands over `out` and receives the peer's bytes of the same call.
class Loopback {
public:
    dp::Exchange end(unsigned rank) {
        return [this, rank](std::span<const std::byte> out, std::span<std::byte> in) {
            std::unique_lock lock(m_);
            const auto round = round_;
            slot_[rank].assign(out.begin(), out.end());
            if (++arrived_ == 2) { arrived_ = 0; ++round_; cv_.notify_all(); }
            else cv_.wait(lock, [&] { return round_ != round; });
            const auto& peer = slot_[1 - rank];
            std::copy_n(peer.begin(), std::min(peer.size(), in.size()), in.begin());
            done_[rank] = round + 1;
            cv_.notify_all();
            // Hold the next round until the peer has copied this one.
            cv_.wait(lock, [&] { return done_[1 - rank] >= round + 1; });
        };
    }
    void send(unsigned rank, std::span<const std::byte> bytes) {
        std::lock_guard lock(m_);
        messages_[rank].emplace_back(bytes.begin(), bytes.end());
        cv_.notify_all();
    }
    void receive(unsigned rank, std::span<std::byte> bytes) {
        std::unique_lock lock(m_);
        auto& pending = messages_[1U - rank];
        cv_.wait(lock, [&] { return !pending.empty(); });
        const auto& message = pending.front();
        if (message.size() != bytes.size()) throw std::runtime_error("unexpected loopback message length");
        std::copy(message.begin(), message.end(), bytes.begin());
        pending.pop_front();
    }
    [[nodiscard]] std::uint64_t exchange_rounds() const { return round_; }

private:
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::vector<std::byte>> messages_[2];
    std::vector<std::byte> slot_[2];
    unsigned arrived_ = 0;
    std::uint64_t round_ = 0, done_[2] = {0, 0};
};

template<class F0, class F1> void both(F0 r0, F1 r1) {
    std::thread t(r1);
    r0();
    t.join();
}

void test_three_stages() {
    namespace pt = strix::pair::partition;
    const std::optional<rs::Form> explicit_auto = rs::parse_form("auto");
    check(explicit_auto == rs::Form::automatic && !rs::split_state(*explicit_auto), "explicit auto remains a request choice");
    const auto cli = rs::from_cli({"--pair-form", "layer-pair-serve", "--context", "32768", "--slots", "4"});
    const auto http = rs::from_fields({{"pair_form", "layer-pair-serve"}, {"context", "32768"}, {"slots", "4"}});
    const rs::Costs costs{5e9, 20000.0, {1048576.0, 2097152.0, 1048576.0}};
    const auto inv = qwen4();
    const auto devices = nodes(3);
    const auto a = rs::admit(cli, devices, inv, costs);
    const auto b = rs::admit(http, devices, inv, costs);
    check(a.admitted && b.admitted && a.digest == b.digest, "three stages: CLI and HTTP admit the same route");
    check(a.form == pt::Form::layers && a.placement.exact && a.placement.state == pt::StateOwner::layer_owner,
          "layer-pair-serve selects the exact layer partition with persistent ownership");
    check(cli.form == rs::Form::layer_pair_serve && rs::parse_form("tp2-resident") == pt::Form::tensor,
          "legacy option names map to the shared partition forms");
    check(a.step_link_bytes == 2ULL * (inv.seam_row_bytes + rs::kControlFrameBytes + 8U) * cli.slots && a.placement.trips == 2U,
          "three stages charge the seam and the token return across both cuts");
    check(a.placement.groups.size() == 3U && a.plan.ranks.size() == 3U, "each device receives a stage and a budget");
    if (a.placement.groups.size() != 3U || a.plan.ranks.size() != 3U) return;
    const std::uint32_t bounds[] = {0, 9, 31, 40};
    check(a.cut == 9U && a.plan.route_json.find("\"cuts\":[9,31]") != std::string::npos, "the receipt lists both costed cuts");
    for (std::uint32_t rank = 0; rank < 3U; ++rank) {
        const auto& g = a.placement.groups[rank];
        check(g.layer_begin == bounds[rank] && g.layer_end == bounds[rank + 1U] && g.ranks == std::vector<std::uint32_t>{rank},
              "the partition gives each rank its contiguous range");
        std::uint64_t weights = rank == 0 ? inv.embed_weights : rank == 2 ? inv.head_weights : 0U;
        std::uint64_t kv = 0;
        for (auto layer = bounds[rank]; layer < bounds[rank + 1U]; ++layer) {
            weights += inv.layer_weights[layer];
            kv += inv.layer_state(layer, cli.context);
        }
        check(a.plan.ranks[rank].footprint.weights == weights && a.plan.ranks[rank].kv_bytes == kv * cli.slots,
              "the stage budget charges only its own weights and all its slot state");
    }
    auto cramped = devices;
    cramped[1].mem_free_bytes = 8ULL << 30;
    check(!rs::admit(cli, cramped, inv, costs).admitted, "the middle stage needs its measured memory budget");
    auto tight_link = costs;
    tight_link.single_step_us = 25.0;
    check(!rs::admit(cli, devices, inv, tight_link).admitted, "two cuts exceed the measured one-node step");
    check(rs::admit(cli, nodes(2), inv, {5e9, 25.0}).admitted, "one cut clears the same budget");
}

}  // namespace

int main() {
    try {
        const auto s = strix::qwen_resident::shape_of(Qwen4Contract{});
        check(s.seam_row_bytes() == 20496U, "Qwen4 seam row matches the pair prefill row (20,496 B)");
        check(!s.attention(0) && !s.attention(2) && s.attention(3) && s.attention(39), "GDN x3 / QSA pattern");
        const rs::Costs costs{5e9, 20000.0};

        // auto keeps the incumbents; resident forms are explicit only.
        auto a = rs::admit(rs::Request{}, nodes(1), qwen4(), costs);
        check(a.admitted && a.form == rs::Form::single, "auto on one node keeps single");
        a = rs::admit(rs::Request{}, nodes(2), qwen4(), costs);
        check(a.admitted && a.form == rs::Form::replica, "auto on two nodes keeps the C4 replica");

        // EXACT: layer-pair-serve admitted (layer ownership kept), tp2-resident refused (expert order).
        rs::Request lp; lp.form = rs::Form::layer_pair_serve;
        a = rs::admit(lp, nodes(2), qwen4(), costs);
        check(a.admitted && !a.plan.refused && a.cut == 20 && a.step_link_bytes == 20536U, "layer-pair-serve EXACT admission: " + a.reason);
        rs::Request tp; tp.form = rs::Form::tp2_resident;
        a = rs::admit(tp, nodes(2), qwen4(), costs);
        check(!a.admitted && a.reason.find("EXACT") != std::string::npos, "tp2-resident refused in EXACT");
        tp.profile = "fast";
        a = rs::admit(tp, nodes(2), qwen4(), costs);
        check(a.admitted && a.step_link_bytes == 2ULL * 40 * 4 * 2048 * 2, "tp2-resident FAST admission: " + a.reason);
        // Topology / cost profile.
        check(!rs::admit(tp, nodes(2), qwen4({"pipeline"}), costs).admitted, "no tp2 executor in this binary refuses");
        check(!rs::admit(tp, nodes(2), qwen4(), rs::Costs{}).admitted, "unprofiled link refuses");
        check(!rs::admit(tp, nodes(2), qwen4(), rs::Costs{1e9, 500.0}).admitted, "link time over the one-node step refuses");
        check(!rs::admit(lp, nodes(1), qwen4(), costs).admitted, "resident forms need two nodes");
        check(!rs::admit(lp, nodes(2, 8ULL << 30), qwen4(), costs).admitted, "memory refusal through the shared provider");
        rs::Request lp32 = lp; lp32.context = 32768; lp32.slots = 4;
        a = rs::admit(lp32, nodes(2), qwen4(), costs);
        check(a.admitted && a.plan.ranks.size() == 2 && a.plan.ranks[1].kv_bytes > 0, "32K C4 layer-pair-serve plan");

        // Ownership.
        const auto lpa = rs::admit(lp, nodes(2), qwen4(), costs);
        check(rs::owner(rs::Form::layer_pair_serve, 19, 20, false) == rs::Owner::rank0 &&
              rs::owner(rs::Form::layer_pair_serve, 20, 20, false) == rs::Owner::rank1 &&
              rs::owner(rs::Form::layer_pair_serve, 39, 20, true) == rs::Owner::rank0 &&
              rs::owner(rs::Form::tp2_resident, 5, 20, false) == rs::Owner::both, "layer ownership by form");

        // Session: open, steps, return, reopen, cancel.
        {
            Loopback link;
            rs::Session s0(0, lpa, link.end(0)), s1(1, lpa, link.end(1));
            bool o0 = false, o1 = false, c0 = false, c1 = false, r0 = false, r1 = false;
            std::uint64_t got0 = 0, got1 = 0;
            both([&] {
                o0 = s0.open();
                for (int i = 0; i < 3; ++i) c0 = s0.step(false);
                got0 = s0.give_back(0);
                r0 = s0.reopen();
                (void)s0.step(false);
                (void)s0.step(true);
            }, [&] {
                o1 = s1.open();
                for (int i = 0; i < 3; ++i) c1 = s1.step(false);
                got1 = s1.give_back(777);
                r1 = s1.reopen();
                (void)s1.step(false);
                (void)s1.step(false);
            });
            check(o0 && o1 && c0 && c1, "agreed open and steps");
            check(got0 == 777 && got1 == 777, "return carries rank 1's state bytes to rank 0");
            check(r0 && r1 && s0.epoch() == 1 && s1.epoch() == 1, "reopen agrees on a new epoch");
            check(s0.state() == rs::Session::State::cancelled && s1.state() == rs::Session::State::cancelled,
                  "cancel on one rank ends the session on both");
            check(s0.holds(0) && !s0.holds(39) && s1.holds(39) && !s1.holds(0), "split ownership while cancelled (state still placed)");
        }
        {   // Returned session: rank 0 holds everything.
            Loopback link;
            rs::Session s0(0, lpa, link.end(0)), s1(1, lpa, link.end(1));
            both([&] { (void)s0.open(); (void)s0.give_back(0); }, [&] { (void)s1.open(); (void)s1.give_back(1); });
            check(s0.holds(39) && !s1.holds(39) && s0.returned_bytes() == 1, "after return rank 0 owns every layer");
        }
        {   // Initial disagreement: ranks resolved different contexts.
            Loopback link;
            auto other = lp; other.context = 16384;
            const auto b = rs::admit(other, nodes(2), qwen4(), costs);
            rs::Session s0(0, lpa, link.end(0)), s1(1, b, link.end(1));
            bool o0 = true, o1 = true;
            both([&] { o0 = s0.open(); }, [&] { o1 = s1.open(); });
            check(!o0 && !o1 && s0.state() == rs::Session::State::refused && s1.state() == rs::Session::State::refused,
                  "disagreeing ranks both refuse before placing state");
        }
        {   // One rank refused locally (EXACT tp2), the other admitted (FAST): both refuse.
            Loopback link;
            rs::Request e = tp; e.profile = "exact";
            rs::Session s0(0, rs::admit(e, nodes(2), qwen4(), costs), link.end(0)),
                s1(1, rs::admit(tp, nodes(2), qwen4(), costs), link.end(1));
            bool o0 = true, o1 = true;
            both([&] { o0 = s0.open(); }, [&] { o1 = s1.open(); });
            check(!o0 && !o1, "a local refusal refuses the pair");
        }

        {   // Production request loop with fake layer work, on the same link as the session control.
            Loopback link;
            rs::Session s0(0, lpa, link.end(0)), s1(1, lpa, link.end(1));
            std::vector<std::uint32_t> outputs, peer_inputs, peer_prompts;
            std::uint32_t previous = 0;
            using strix::qwen_resident::DecodePair;
            DecodePair cli(0, s0, [&](auto bytes) { link.send(0, bytes); }, [&](auto bytes) { link.receive(0, bytes); },
                16, 512, [&](auto prompt) -> std::optional<std::uint32_t> { previous = prompt.back(); return {}; },
                [&](auto token) -> std::optional<std::uint32_t> { previous = token; return {}; });
            DecodePair worker(1, s1, [&](auto bytes) { link.send(1, bytes); }, [&](auto bytes) { link.receive(1, bytes); },
                16, 512, [&](auto prompt) { peer_prompts.push_back(prompt.back()); return prompt.back() + 1U; },
                [&](auto token) { peer_inputs.push_back(token); return token + 1U; });
            bool opened0 = false, opened1 = false;
            both([&] {
                opened0 = s0.open();
                if (!opened0) return;
                const std::uint32_t first[] = {11, 12};
                cli.request(first, [&](auto token) { outputs.push_back(token); return outputs.size() < 3; });
                cli.keepalive();
                const std::uint32_t second[] = {5, 6, 7};
                cli.request(second, [&](auto token) { outputs.push_back(token); return false; });
                cli.shutdown();
            }, [&] {
                opened1 = s1.open();
                if (opened1) worker.serve_peer();
            });
            check(opened0 && opened1 && outputs == std::vector<std::uint32_t>{13, 14, 15, 8}, "resident requests emit peer predictions");
            check(peer_inputs == std::vector<std::uint32_t>{13, 14} && peer_prompts == std::vector<std::uint32_t>{12, 7} &&
                  previous == 7 && s0.epoch() == 1 && s1.epoch() == 1, "cancel keeps the peer alive for the next prompt and epoch");
            check(link.exchange_rounds() == 2U, "only epoch opens require a symmetric exchange");
        }

        // Command line and server: same values, same route digest.
        const auto cli = rs::from_cli({"--pair-form", "layer-pair-serve", "--context", "32768", "--slots", "4", "--profile", "exact"});
        const auto http = rs::from_fields({{"pair_form", "layer-pair-serve"}, {"context", "32768"}, {"slots", "4"}, {"profile", "exact"}});
        const auto ac = rs::admit(cli, nodes(2), qwen4(), costs), ah = rs::admit(http, nodes(2), qwen4(), costs);
        check(ac.admitted && ac.digest == ah.digest && ac.reason == ah.reason, "CLI and HTTP resolve the same route");
        check(ac.digest != lpa.digest, "different values give a different digest");
        const auto different_free = rs::admit(cli, nodes(2, 112000ULL << 20), qwen4(), costs);
        check(different_free.admitted && different_free.digest == ac.digest && different_free.plan.hash() != ac.plan.hash(),
              "separate launches agree on the route despite a different free-memory observation");
        bool threw = false;
        try { (void)rs::from_fields({{"pair_form", "tp3"}}); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "unknown form refused at parse");
        test_three_stages();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: exception %s\n", e.what());
        return 1;
    }
    if (failures) return 1;
    std::puts("resident pair host checks passed");
    return 0;
}
