// Pair prefill wire-mode agreement and serialized link abort (include/strix/pair/wire_mode.hpp).
// 1. Both ranks run agree_wire_mode at the same point; any difference in form, map, frames or the fixed-tile contract fails
//    on BOTH ranks (no rank waits for a seam header while the other waits for a control reply).
// 2. SerialAbort forwards exactly one abort and never lets two callers into the link's cancellation at once.
#include "strix/pair/wire_mode.hpp"

#include <functional>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <future>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++failures; }
}

// A symmetric two-rank control exchange: each side posts its bytes and reads the other's.
struct ControlPair {
    std::promise<std::vector<std::byte>> to[2];
    std::shared_future<std::vector<std::byte>> from[2]{to[0].get_future().share(), to[1].get_future().share()};
    auto exchange(unsigned rank) {
        return [this, rank](std::span<const std::byte> out, std::span<std::byte> in) {
            to[1U - rank].set_value(std::vector<std::byte>(out.begin(), out.end()));
            auto& peer = from[rank];
            if (peer.wait_for(std::chrono::seconds(10)) != std::future_status::ready) throw std::runtime_error("hang");
            const auto bytes = peer.get();
            if (bytes.size() != in.size()) throw std::runtime_error("size");
            std::memcpy(in.data(), bytes.data(), in.size());
        };
    }
};

// The agreed transfer mode of each rank (255 when that rank threw).
std::array<std::uint64_t, 2> agreed_modes(strix::pair::TransferMode m0, strix::pair::TransferMode m1, bool* hung) {
    ControlPair link;
    std::array<std::uint64_t, 2> got{255U, 255U};
    std::array<std::string, 2> what;
    strix::pair::WireMode a{strix::pair::WireForm::two_stage, 0U, 4U, false, false, m0}, b = a;
    b.transfer = m1;
    std::thread peer([&] {
        try { got[1] = static_cast<std::uint64_t>(strix::pair::agree_wire_mode(b, link.exchange(1U)).transfer); } catch (const std::exception& e) { what[1] = e.what(); }
    });
    try { got[0] = static_cast<std::uint64_t>(strix::pair::agree_wire_mode(a, link.exchange(0U)).transfer); } catch (const std::exception& e) { what[0] = e.what(); }
    peer.join();
    *hung = what[0] == "hang" || what[1] == "hang";
    return got;
}

// Returns {rank 0 threw, rank 1 threw}; a hang throws "hang" on that rank and is reported as a failure.
std::array<bool, 2> agree(const strix::pair::WireMode& r0, const strix::pair::WireMode& r1, bool* hung) {
    ControlPair link;
    std::array<bool, 2> threw{};
    std::array<std::string, 2> what;
    std::thread peer([&] {
        try { strix::pair::agree_wire_mode(r1, link.exchange(1U)); } catch (const std::exception& e) { threw[1] = true; what[1] = e.what(); }
    });
    try { strix::pair::agree_wire_mode(r0, link.exchange(0U)); } catch (const std::exception& e) { threw[0] = true; what[0] = e.what(); }
    peer.join();
    *hung = what[0] == "hang" || what[1] == "hang";
    return threw;
}

// Rank 0 and rank 1 each run their own step (admission or wire mode) over one link; {rank 0 threw, rank 1 threw}.
template <class Step0, class Step1>
std::array<bool, 2> run_pair(Step0 step0, Step1 step1, bool* hung) {
    ControlPair link;
    std::array<bool, 2> threw{};
    std::array<std::string, 2> what;
    std::thread peer([&] {
        try { step1(link.exchange(1U)); } catch (const std::exception& e) { threw[1] = true; what[1] = e.what(); }
    });
    try { step0(link.exchange(0U)); } catch (const std::exception& e) { threw[0] = true; what[0] = e.what(); }
    peer.join();
    *hung = what[0] == "hang" || what[1] == "hang";
    return threw;
}
// The final bilateral vote of the MTP handoff (pair_handoff_vote) over one admitted link per rank.
struct VoteLink {
    std::function<void(std::span<const std::byte>, std::span<std::byte>)> exchange;
    void exchange_control(std::span<const std::byte> out, std::span<std::byte> in) { exchange(out, in); }
};
struct VoteResult {
    bool threw = false;
    std::uint64_t prefix = ~0ULL;
    std::string what;
    bool same_link = false;  // the vote handed back the admitted link (no second connection)
    int opens = 0;
};
std::array<VoteResult, 2> vote_pair(std::function<std::uint64_t()> r0, std::function<std::uint64_t()> r1, bool* hung) {
    ControlPair link;
    std::array<VoteResult, 2> got{};
    const std::array<std::function<std::uint64_t()>, 2> resolve{std::move(r0), std::move(r1)};
    const auto rank = [&](unsigned index) {
        auto admitted = std::make_unique<VoteLink>(VoteLink{link.exchange(index)});
        const VoteLink* raw = admitted.get();
        try {
            auto voted = strix::pair::pair_handoff_vote(4200U, resolve[index], [&] { ++got[index].opens; return std::move(admitted); });
            got[index].prefix = voted.admission.prefix;
            got[index].same_link = voted.link.get() == raw;
        } catch (const std::exception& e) { got[index].threw = true; got[index].what = e.what(); }
    };
    std::thread peer([&] { rank(1U); });
    rank(0U);
    peer.join();
    *hung = got[0].what == "hang" || got[1].what == "hang";
    return got;
}
} // namespace

int main() {
    using strix::pair::WireForm;
    using strix::pair::WireMode;
    const WireMode two{WireForm::two_stage, 0U, 4U, false, false};
    const WireMode inter{WireForm::interleaved, 0x1234abcdULL, 4U, false, false};
    bool hung = false;
    auto r = agree(two, two, &hung);
    expect(!r[0] && !r[1] && !hung, "equal two-stage descriptors agree");
    r = agree(inter, inter, &hung);
    expect(!r[0] && !r[1] && !hung, "equal interleaved descriptors agree");
    // The reviewed case: rank 0 takes the interleaved default, rank 1 pins a two-stage map.
    r = agree(inter, two, &hung);
    expect(r[0] && r[1] && !hung, "interleaved vs two-stage fails on both ranks, no hang");
    auto other_map = inter;
    other_map.map_fnv ^= 1U;
    r = agree(inter, other_map, &hung);
    expect(r[0] && r[1] && !hung, "different stage maps fail on both ranks");
    auto other_frames = two;
    other_frames.frames = 5U;
    r = agree(two, other_frames, &hung);
    expect(r[0] && r[1] && !hung, "different frame plans fail on both ranks");
    auto fixed = two;
    fixed.fixed_tiles = true;
    r = agree(fixed, two, &hung);
    expect(r[0] && r[1] && !hung, "a fixed-tile hello on one rank only fails on both ranks before the hello");
    // CRC elision is a negotiated capability (cx-pairrev2 HIGH 5): a rank whose link cannot verify delivery makes both
    // ranks keep the incumbent CRC form; elision only when both can.
    auto elided = two;
    elided.crc_elided = true;
    r = agree(elided, two, &hung);
    expect(!r[0] && !r[1] && !hung, "one verifying link only: agreement passes (incumbent CRC form, no refusal)");
    expect(strix::pair::wire_mode_mismatch(elided, two.words()).empty(), "the capability bit is not compared");
    {
        std::array<bool, 2> result{};
        bool h = false;
        (void)run_pair([&](auto exchange) { result[0] = strix::pair::agree_wire_mode(elided, exchange).crc_elided; },
                       [&](auto exchange) { result[1] = strix::pair::agree_wire_mode(two, exchange).crc_elided; }, &h);
        expect(!result[0] && !result[1] && !h, "both directions: CRC kept on both ranks when one link cannot verify");
        (void)run_pair([&](auto exchange) { result[0] = strix::pair::agree_wire_mode(two, exchange).crc_elided; },
                       [&](auto exchange) { result[1] = strix::pair::agree_wire_mode(elided, exchange).crc_elided; }, &h);
        expect(!result[0] && !result[1] && !h, "the other direction keeps the CRC on both ranks too");
        (void)run_pair([&](auto exchange) { result[0] = strix::pair::agree_wire_mode(elided, exchange).crc_elided; },
                       [&](auto exchange) { result[1] = strix::pair::agree_wire_mode(elided, exchange).crc_elided; }, &h);
        expect(result[0] && result[1] && !h, "both links verify: elided on both ranks");
        // Sessions without a WireMode descriptor (Gemma4) negotiate the same capability.
        for (const auto& caps : {std::pair{false, false}, std::pair{true, false}, std::pair{false, true}, std::pair{true, true}}) {
            const bool a = caps.first, b = caps.second;
            (void)run_pair([&](auto exchange) { result[0] = strix::pair::negotiate_delivery_verified(a, exchange); },
                           [&](auto exchange) { result[1] = strix::pair::negotiate_delivery_verified(b, exchange); }, &h);
            expect(result[0] == (a && b) && result[1] == (a && b) && !h, "negotiated delivery capability is the AND on both ranks");
        }
        // A peer at another protocol point (the wire-mode descriptor) fails on both ranks instead of hanging.
        auto rr = run_pair([&](auto exchange) { (void)strix::pair::negotiate_delivery_verified(true, exchange); },
                           [&](auto exchange) { (void)strix::pair::agree_wire_mode(elided, exchange); }, &h);
        expect(rr[0] && !h, "capability exchange against another descriptor fails");
        // cx-pairrev3 HIGH 5: the device link's transfer form (STRIX_PAIR_LINK_ONE_WAY) is agreed by the same rule for
        // sessions without a descriptor (agree_link, covered below in both directions); a link offer against the
        // startup record fails on both ranks.
        auto form = run_pair([&](auto exchange) { (void)strix::pair::agree_link(strix::pair::LinkOffer{strix::pair::TransferMode::one_way, true}, exchange); },
                             [&](auto exchange) { strix::pair::agree_pair_admission(strix::pair::PairAdmission{}, exchange); }, &h);
        expect(form[0] && form[1] && !h, "link agreement against the startup record fails on both ranks");
        // Pipes built on a transport-like link (Qwen3.5, Hy4) negotiate the elision on that link.
        struct FakeLink {
            bool verifies;
            std::function<void(std::span<const std::byte>, std::span<std::byte>)> exchange_fn;
            bool verifies_delivery() const { return verifies; }
            void exchange(std::span<const std::byte> out, std::span<std::byte> in) { exchange_fn(out, in); }
        };
        for (const auto& caps : {std::pair{true, false}, std::pair{true, true}}) {
            (void)run_pair([&](auto exchange) { FakeLink l{caps.first, exchange}; result[0] = strix::pair::agreed_delivery_verified(l); },
                           [&](auto exchange) { FakeLink l{caps.second, exchange}; result[1] = strix::pair::agreed_delivery_verified(l); }, &h);
            expect(result[0] == (caps.first && caps.second) && result[1] == result[0] && !h,
                   "a transport-like link's elision is the AND of both ranks");
        }
    }
    // v = 1 cut fingerprint: ranks that resolved different two-stage cuts fail before any worker (was map_fnv = 0).
    auto cut20 = two, cut21 = two;
    cut20.map_fnv = strix::pair::two_stage_fnv("20", 40U);
    cut21.map_fnv = strix::pair::two_stage_fnv("21", 40U);
    expect(cut20.map_fnv != cut21.map_fnv && cut20.map_fnv != strix::pair::two_stage_fnv("20", 41U) &&
           cut20.map_fnv != strix::pair::two_stage_fnv("20.5", 40U), "the cut fingerprint names cut and layer count");
    r = agree(cut20, cut21, &hung);
    expect(r[0] && r[1] && !hung, "different v = 1 cuts fail on both ranks");
    expect(strix::pair::wire_mode_mismatch(cut20, cut21.words()).find("stage map or cut") != std::string::npos,
        "the mismatch names the cut");
    r = agree(cut20, cut20, &hung);
    expect(!r[0] && !r[1] && !hung, "equal v = 1 cuts agree");
    // MTP handoff vs target-only handoff: different post-prefill protocols fail on both ranks.
    auto target_only = cut20, mtp = cut20;
    target_only.handoff = mtp.handoff = true;
    mtp.mtp = true;
    r = agree(mtp, target_only, &hung);
    expect(r[0] && r[1] && !hung, "MTP handoff against a target-only handoff fails on both ranks");
    r = agree(mtp, mtp, &hung);
    expect(!r[0] && !r[1] && !hung, "equal MTP handoff descriptors agree");
    // Mixed versions: there is one descriptor version (3). A version-1 or either former version-2 descriptor (old tag)
    // fails on the tag, in both directions, before any worker.
    for (const std::uint64_t old_tag : {0x31574d5052495453ULL, 0x32574d5052495453ULL}) {
        auto old_words = two.words();
        old_words[0] = old_tag;
        expect(strix::pair::wire_mode_mismatch(two, old_words).find("descriptor tag") != std::string::npos,
            "an older-version peer fails on the descriptor tag");
        bool h = false;
        auto rr = run_pair([&](auto exchange) { (void)strix::pair::agree_wire_mode(two, exchange); },
            [&](auto exchange) {
                std::array<std::uint64_t, WireMode::kWords> peer{};
                exchange(std::as_bytes(std::span(old_words)), std::as_writable_bytes(std::span(peer)));
                if (peer[0] != old_words[0]) throw std::runtime_error("old peer: tag");
            }, &h);
        expect(rr[0] && rr[1] && !h, "version 3 against an older descriptor fails on both ranks");
    }
    // One descriptor carries every field of both former designs: MTP bit, cut fingerprint, CRC capability and transfer
    // mode together; each is judged by its own rule in both directions.
    {
        WireMode full = cut20;
        full.handoff = full.mtp = full.crc_elided = true;
        full.transfer = strix::pair::TransferMode::one_way;
        WireMode peer = full;
        peer.crc_elided = false;
        peer.transfer = strix::pair::TransferMode::symmetric;
        std::array<strix::pair::WireAgreement, 2> got{};
        bool h = false;
        auto rr = run_pair([&](auto exchange) { got[0] = strix::pair::agree_wire_mode(full, exchange); },
                           [&](auto exchange) { got[1] = strix::pair::agree_wire_mode(peer, exchange); }, &h);
        expect(!rr[0] && !rr[1] && !h, "negotiated words never refuse a reconcilable pair");
        expect(!got[0].crc_elided && !got[1].crc_elided, "full descriptor: CRC kept on both ranks");
        expect(got[0].transfer == strix::pair::TransferMode::symmetric && got[1].transfer == strix::pair::TransferMode::symmetric,
            "full descriptor: symmetric on both ranks");
        rr = run_pair([&](auto exchange) { got[0] = strix::pair::agree_wire_mode(peer, exchange); },
                      [&](auto exchange) { got[1] = strix::pair::agree_wire_mode(full, exchange); }, &h);
        expect(!rr[0] && !rr[1] && !h && got[0].transfer == got[1].transfer && got[0].crc_elided == got[1].crc_elided,
            "full descriptor, other direction: the same agreement");
        WireMode no_mtp = full;
        no_mtp.mtp = false;
        rr = run_pair([&](auto exchange) { (void)strix::pair::agree_wire_mode(no_mtp, exchange); },
                      [&](auto exchange) { (void)strix::pair::agree_wire_mode(full, exchange); }, &h);
        expect(rr[0] && rr[1] && !h, "MTP bit compared beside the negotiated words");
    }
    // Standalone link agreement (pipes without a WireMode descriptor): the same transfer-mode and CRC rules, both
    // directions, and refusal of a device route against a host-only rank on both ranks.
    {
        using strix::pair::LinkOffer;
        using strix::pair::TransferMode;
        const TransferMode modes[3] = {TransferMode::host_only, TransferMode::one_way, TransferMode::symmetric};
        for (const auto m0 : modes)
            for (const auto m1 : modes)
                for (const bool v : {false, true}) {
                    std::array<strix::pair::LinkAgreement, 2> got{};
                    bool h = false;
                    auto rr = run_pair([&](auto exchange) { got[0] = strix::pair::agree_link(LinkOffer{m0, v}, exchange); },
                                       [&](auto exchange) { got[1] = strix::pair::agree_link(LinkOffer{m1, true}, exchange); }, &h);
                    const bool refuse = (m0 == TransferMode::host_only) != (m1 == TransferMode::host_only);
                    expect(!h && rr[0] == refuse && rr[1] == refuse, "link agreement: refusal exactly for host-only vs device, on both ranks");
                    if (refuse) continue;
                    const TransferMode want = m0 == TransferMode::host_only ? TransferMode::host_only
                        : (m0 == TransferMode::one_way && m1 == TransferMode::one_way) ? TransferMode::one_way : TransferMode::symmetric;
                    expect(got[0].transfer == want && got[1].transfer == want, "link agreement: the same transfer mode on both ranks");
                    // Neither rank requested the device CRC: a routed piece would keep only the control link's
                    // guarantee, so the elision holds on a host-only link alone.
                    const bool want_elided = v && want == TransferMode::host_only;
                    expect(got[0].crc_elided == want_elided && got[1].crc_elided == want_elided,
                        "link agreement: CRC elision is the AND on both ranks, and never over an unchecked device route");
                    expect(!got[0].device_crc && !got[1].device_crc, "link agreement: no device CRC unless both request it");
                }
        // Device CRC of routed pieces: agreed only when both ranks request it (both directions); then, and only then,
        // the seam CRC elision may hold on a device route.
        for (const auto& req : {std::pair{false, false}, std::pair{true, false}, std::pair{false, true}, std::pair{true, true}}) {
            std::array<strix::pair::LinkAgreement, 2> got{};
            bool h = false;
            (void)run_pair([&](auto exchange) { got[0] = strix::pair::agree_link(LinkOffer{TransferMode::one_way, true, req.first}, exchange); },
                           [&](auto exchange) { got[1] = strix::pair::agree_link(LinkOffer{TransferMode::one_way, true, req.second}, exchange); }, &h);
            const bool both = req.first && req.second;
            expect(!h && got[0].device_crc == both && got[1].device_crc == both, "device CRC only when both ranks request it");
            expect(got[0].crc_elided == both && got[1].crc_elided == both, "elision on a device route only with the device CRC on both");
            WireMode w0 = two, w1 = two;
            w0.transfer = w1.transfer = TransferMode::symmetric;
            w0.crc_elided = w1.crc_elided = true;
            w0.device_crc = req.first;
            w1.device_crc = req.second;
            std::array<strix::pair::WireAgreement, 2> wa{};
            (void)run_pair([&](auto exchange) { wa[0] = strix::pair::agree_wire_mode(w0, exchange); },
                           [&](auto exchange) { wa[1] = strix::pair::agree_wire_mode(w1, exchange); }, &h);
            expect(!h && wa[0].device_crc == both && wa[1].device_crc == both && wa[0].crc_elided == both && wa[1].crc_elided == both,
                "the wire descriptor applies the same device-CRC rule");
        }
        bool h = false;
        auto rr = run_pair([&](auto exchange) { (void)strix::pair::agree_link(LinkOffer{}, exchange); },
                           [&](auto exchange) { (void)strix::pair::agree_wire_mode(two, exchange); }, &h);
        expect(rr[0] && !h, "link agreement against a wire-mode descriptor fails");
    }
    // Abort scope from link ownership: an exception unwinding while the pointer owns a link aborts it once; a link
    // handed to the next owner (moved) or a scope left normally does not.
    {
        struct Link { int* aborts; void abort(const std::string&) { ++*aborts; } };
        int aborts = 0;
        try {
            auto link = std::make_unique<Link>(Link{&aborts});
            strix::pair::LinkAbortScope<std::unique_ptr<Link>> scope(link, "setup failed");
            throw std::runtime_error("plan refused");
        } catch (const std::runtime_error&) {}
        expect(aborts == 1, "an exception between link open and handoff completion aborts the link");
        {
            auto link = std::make_unique<Link>(Link{&aborts});
            strix::pair::LinkAbortScope<std::unique_ptr<Link>> scope(link, "unused");
        }
        expect(aborts == 1, "a completed scope does not abort");
        try {
            auto link = std::make_unique<Link>(Link{&aborts});
            strix::pair::LinkAbortScope<std::unique_ptr<Link>> scope(link, "moved");
            auto next = std::move(link);
            throw std::runtime_error("after the hand-over");
        } catch (const std::runtime_error&) {}
        expect(aborts == 1, "a moved link belongs to its next owner's scope");
    }
    const auto peer_words = inter.words();
    expect(strix::pair::wire_mode_mismatch(two, peer_words).find("pipe form") != std::string::npos,
        "the mismatch names the pipe form");

    // Post-prefill protocol: a state handoff on one rank only fails on both ranks before any worker starts.
    auto handoff = two;
    handoff.handoff = true;
    r = agree(handoff, two, &hung);
    expect(r[0] && r[1] && !hung, "a one-sided handoff request fails on both ranks at the wire-mode exchange");
    expect(strix::pair::wire_mode_mismatch(handoff, two.words()).find("post-prefill protocol") != std::string::npos,
        "the mismatch names the post-prefill protocol");
    r = agree(handoff, handoff, &hung);
    expect(!r[0] && !r[1] && !hung, "agreed handoff descriptors agree");

    // Device transfer mode: a one-sided STRIX_PAIR_LINK_ONE_WAY=0 (either rank) agrees on symmetric for BOTH ranks; a
    // device-route against a host-only rank is refused on both; equal modes are kept. Never a hang.
    using strix::pair::TransferMode;
    const auto sym = static_cast<std::uint64_t>(TransferMode::symmetric), one = static_cast<std::uint64_t>(TransferMode::one_way);
    auto g = agreed_modes(TransferMode::one_way, TransferMode::symmetric, &hung);
    expect(!hung && g[0] == sym && g[1] == sym, "rank 0 one-way, rank 1 symmetric: both agree on symmetric");
    g = agreed_modes(TransferMode::symmetric, TransferMode::one_way, &hung);
    expect(!hung && g[0] == sym && g[1] == sym, "rank 0 symmetric, rank 1 one-way: both agree on symmetric");
    g = agreed_modes(TransferMode::one_way, TransferMode::one_way, &hung);
    expect(!hung && g[0] == one && g[1] == one, "both one-way keeps one-way");
    g = agreed_modes(TransferMode::symmetric, TransferMode::symmetric, &hung);
    expect(!hung && g[0] == sym && g[1] == sym, "both symmetric keeps symmetric");
    g = agreed_modes(TransferMode::host_only, TransferMode::host_only, &hung);
    expect(!hung && g[0] == 0U && g[1] == 0U, "both host-only keeps host-only");
    g = agreed_modes(TransferMode::one_way, TransferMode::host_only, &hung);
    expect(!hung && g[0] == 255U && g[1] == 255U, "device route against host-only is refused on both ranks");
    g = agreed_modes(TransferMode::host_only, TransferMode::symmetric, &hung);
    expect(!hung && g[0] == 255U && g[1] == 255U, "host-only against a symmetric device route is refused on both ranks");
    expect(strix::pair::wire_mode_mismatch(WireMode{WireForm::two_stage, 0U, 4U, false, false, TransferMode::one_way},
               WireMode{WireForm::two_stage, 0U, 4U, false, false, TransferMode::host_only}.words())
            .find("one-way (1) here, host-only (0) on the peer") != std::string::npos, "the refusal names both transfer modes");

    // Pipeline admission of a handoff pair, before the solo exit.
    using strix::pair::PairAdmission;
    const auto admit = [](PairAdmission a) {
        return [a](auto exchange) { strix::pair::agree_pair_admission(a, exchange); };
    };
    const PairAdmission piped{true, 4096U, 4200U, strix::pair::PairStatus::ok, 0U}, solo{true, 0U, 4200U, strix::pair::PairStatus::ok, 0U};
    expect(!piped.solo() && solo.solo(), "solo means a handoff pair with no pipelined prefix");
    r = run_pair(admit(piped), admit(piped), &hung);
    expect(!r[0] && !r[1] && !hung, "equal pipelined admissions agree");
    r = run_pair(admit(solo), admit(solo), &hung);
    expect(!r[0] && !r[1] && !hung, "both ranks solo agree (rank 1 may leave)");
    r = run_pair(admit(piped), admit(solo), &hung);
    expect(r[0] && r[1] && !hung, "a one-sided solo decision (rank 1 solo) fails on both ranks before rank 1 leaves");
    r = run_pair(admit(solo), admit(piped), &hung);
    expect(r[0] && r[1] && !hung, "a one-sided solo decision (rank 0 solo) fails on both ranks");
    // A rank at another exchange (the wire mode) instead of the startup admission: the tags differ on both sides.
    r = run_pair(admit(piped), [&](auto exchange) { strix::pair::agree_wire_mode(two, exchange); }, &hung);
    expect(r[0] && r[1] && !hung, "admission against a peer's wire-mode descriptor fails on both ranks");

    // The final bilateral vote of the MTP handoff: both rank orders of a refusal, one-sided solo, differing prefixes and a
    // peer at another exchange all fail on BOTH ranks (no rank strands its peer); agreement hands back the admitted link.
    {
        const auto at = [](std::uint64_t prefix) { return std::function<std::uint64_t()>([prefix] { return prefix; }); };
        const auto refuse = std::function<std::uint64_t()>([]() -> std::uint64_t {
            throw std::invalid_argument("pair handoff MTP requires fresh tiled prefill without prefix/session restore");
        });
        auto v = vote_pair(at(4096U), at(4096U), &hung);
        expect(!hung && !v[0].threw && !v[1].threw && v[0].prefix == 4096U && v[1].prefix == 4096U,
               "equal final prefixes agree on both ranks");
        expect(v[0].same_link && v[1].same_link && v[0].opens == 1 && v[1].opens == 1,
               "the vote runs on the admitted link and hands it back (one connection per rank)");
        v = vote_pair(at(0U), at(0U), &hung);
        expect(!hung && !v[0].threw && !v[1].threw && v[0].prefix == 0U && v[1].prefix == 0U, "an agreed solo route (both 0)");
        for (unsigned refusing = 0; refusing < 2U; ++refusing) {
            v = refusing == 0U ? vote_pair(refuse, at(4096U), &hung) : vote_pair(at(4096U), refuse, &hung);
            const auto& own = v[refusing];
            const auto& peer = v[1U - refusing];
            expect(!hung && own.threw && peer.threw, "a refusal on one rank fails both ranks (both rank orders)");
            expect(own.what.find("refused on this rank") != std::string::npos &&
                       own.what.find("fresh tiled prefill") != std::string::npos,
                   "the refusing rank keeps its own reason");
            expect(peer.what.find("refused by the peer rank") != std::string::npos, "the other rank names the peer's refusal");
        }
        v = vote_pair(at(4096U), at(0U), &hung);
        expect(!hung && v[0].threw && v[1].threw, "a one-sided solo decision (rank 1 solo) fails on both ranks");
        v = vote_pair(at(0U), at(4096U), &hung);
        expect(!hung && v[0].threw && v[1].threw, "a one-sided solo decision (rank 0 solo) fails on both ranks");
        v = vote_pair(at(4096U), at(2048U), &hung);
        expect(!hung && v[0].threw && v[1].threw && v[0].what.find("pipelined prefix rows") != std::string::npos,
               "differing final prefixes fail on both ranks with the field named");
        // The peer on the plain handoff (its wire-mode agreement) while this rank votes: the tags differ on both sides.
        r = run_pair([&](auto exchange) {
                strix::pair::pair_handoff_vote(4200U, [] { return std::uint64_t{4096U}; },
                    [&] { return std::make_unique<VoteLink>(VoteLink{exchange}); });
            }, [&](auto exchange) { strix::pair::agree_wire_mode(two, exchange); }, &hung);
        expect(r[0] && r[1] && !hung, "the final vote against a peer's wire-mode descriptor fails on both ranks");
    }

    // SerialAbort: many concurrent callers (worker error, destructor, mux reader); one forward, never two inside.
    for (int round = 0; round < 50; ++round) {
        std::atomic<int> inside{0}, calls{0}, overlap{0};
        strix::pair::SerialAbort abort([&](const std::string&) {
            if (inside.fetch_add(1) != 0) overlap.fetch_add(1);
            calls.fetch_add(1);
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            inside.fetch_sub(1);
        });
        std::atomic<bool> go{false};
        std::vector<std::thread> callers;
        std::atomic<int> returned_before_done{0};
        for (int t = 0; t < 8; ++t)
            callers.emplace_back([&, t] {
                while (!go.load()) std::this_thread::yield();
                abort("caller " + std::to_string(t));
                if (calls.load() != 1 || inside.load() != 0) returned_before_done.fetch_add(1);
            });
        go.store(true);
        for (auto& c : callers) c.join();
        expect(calls.load() == 1, "SerialAbort forwards exactly one abort");
        expect(overlap.load() == 0, "SerialAbort never runs two link aborts at once");
        expect(returned_before_done.load() == 0, "every caller returns only after the first teardown completed");
        expect(abort.fired() && abort.reason().rfind("caller ", 0) == 0, "SerialAbort records the first reason");
    }
    bool refused = false;
    try { strix::pair::SerialAbort empty{nullptr}; } catch (const std::invalid_argument&) { refused = true; }
    expect(refused, "SerialAbort refuses an empty link abort");
    if (failures) return 1;
    std::printf("pair wire mode tests: PASS\n");
    return 0;
}
