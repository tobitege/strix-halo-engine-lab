#include "strix/pair/control_channel.hpp"
#include "strix/pair/handshake.hpp"
#include "strix/pair/argmax_status.hpp"
#include "strix/serve/cohort_pair_hello.hpp"

#include "strix/deepseek41_serve_control.hpp"
#include "strix/dist/host_wait.hpp"
#include <cstdint>
#include <limits>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

template <class F>
std::string thrown(F&& f) {
    try {
        f();
    } catch (const strix::pair::ProtocolError& e) {
        return e.what();
    }
    return {};
}

void test_rounds_advance_in_step() {
    strix::pair::Lockstep a(0), b(1);
    for (int k = 0; k < 4; ++k) {
        const auto ha = a.header(), hb = b.header();
        a.accept(hb);
        b.accept(ha);
    }
    expect(a.round() == 4U && b.round() == 4U, "both ranks advance one round per exchange");
    expect(a.header().ack_round == 3U, "ack_round is the last completed round");
    expect(strix::pair::Lockstep(0).header().ack_round == strix::pair::kNoRound, "first round acknowledges none");
}

void test_duplicate_or_stale_round() {
    strix::pair::Lockstep a(0), b(1);
    a.accept(b.header());  // b missed this round (dropped message): a is one ahead
    const auto e = thrown([&] { a.accept(b.header()); });
    expect(e.find("stale round 0, expected 1") != std::string::npos, "stale round names both rounds");
    expect(a.round() == 1U, "a rejected round does not advance");
    expect(!thrown([] { strix::pair::check_round(7, 8); }).empty(), "check_round rejects a mismatch");
    expect(thrown([] { strix::pair::check_round(7, 7); }).empty(), "check_round accepts an equal round");
}

void test_ack_mismatch() {
    strix::pair::LockstepHeader mine{3, 2, 0}, peer{3, 1, 1};
    expect(thrown([&] { strix::pair::check_pair(mine, peer); }).find("not acknowledged") != std::string::npos,
           "ack mismatch rejected");
}

void test_same_rank_and_range() {
    strix::pair::Lockstep a(0), twin(0);
    expect(thrown([&] { a.check(twin.header()); }).find("same rank") != std::string::npos, "same rank rejected");
    strix::pair::LockstepHeader mine{0, strix::pair::kNoRound, 0}, peer{0, strix::pair::kNoRound, 2};
    expect(thrown([&] { strix::pair::check_pair(mine, peer); }).find("out of range") != std::string::npos,
           "rank > 1 rejected");
}

void test_control_frame_and_rollback() {
    using namespace strix::pair;
    using Frame = ControlFrame<512>;
    struct Payload {
        std::uint64_t round, ack_round;
        std::uint32_t rank, magic, version, count;
        std::uint32_t extension[2]{};
    };
    constexpr std::size_t base = offsetof(Payload, extension);
    Lockstep mine(0), other(1);
    Payload out{0, 0, 0, 0x12345678U, 3, 2, {10, 20}};
    Payload in = out;
    ControlChannel::stamp(out, mine.header());
    ControlChannel::stamp(in, other.header());
    const auto sent = Frame::encode<base>(out);
    auto legacy = Frame::Block{};
    std::memcpy(legacy.data(), &out, base);
    expect(sent == legacy, "base frame retains legacy offsets and zero tail");
    const auto inbound = Frame::encode<base>(in);
    const auto received = Frame::exchange(sent, [&](auto tx, auto rx) {
        expect(tx.size() == 512 && rx.size() == 512, "fixed symmetric control frame");
        std::memcpy(rx.data(), inbound.data(), inbound.size());
    });
    const auto peer = Frame::decode<Payload, base>(received);
    Frame::check_padding(received, base);
    expect(peer.extension[0] == 0U && peer.count == 2U, "extension is outside the base frame");

    bool entered_extension = false;
    expect(!thrown([&] {
        ControlChannel::accept(mine, {peer.round, peer.ack_round, 0U}, [&] { entered_extension = true; });
    }).empty() && !entered_extension, "reject wrong rank before extension");
    expect(!thrown([&] { check_control_version(out.version, peer.version + 1U); }).empty(), "reject wrong version");
    std::string notice;
    const auto error = thrown([&] {
        ControlChannel::with_failure_notice([&] {
            ControlChannel::accept(mine, ControlChannel::header(peer), [] { throw ProtocolError("extension timeout"); });
        }, [&](const char* why) { notice = why; });
    });
    expect(error == "extension timeout" && notice == error, "notify on failure with the original reason");
    expect(mine.round() == 0U && mine.header().ack_round == kNoRound, "failed extension leaves round and ACK pending");
    ControlChannel::accept(mine, ControlChannel::header(peer), [] {});
    expect(mine.round() == 1U && mine.header().ack_round == 0U, "valid extension advances once");
}

void test_bounded_host_wait() {
    using Clock = std::chrono::steady_clock;
    const auto expired = Clock::now() - std::chrono::seconds(1);
    unsigned polls = 0;
    const auto pause = [&] { ++polls; };
    expect(!strix::xport::wait_host_until(expired, [] { return true; }, [] { return false; }, pause) && polls == 1023,
           "expired host poll is bounded");
    expect(!strix::xport::wait_host_until(Clock::time_point::max(), [] { return true; }, [] { return true; }, pause),
           "host poll observes cancellation");
    expect(strix::xport::wait_host_until(expired, [] { return false; }, [] { return true; }, pause),
           "host poll returns an already satisfied wait");
}

void test_deepseek_control_extension() {
    namespace control = strix::deepseek41::serve_control;
    using strix::deepseek41::BatchForward;
    using strix::pair::Lockstep;
    Lockstep lead(0U), follower(1U);
    control::Control reply;
    const auto encode_as = [](control::Control c, const Lockstep& lock) {
        strix::pair::ControlChannel::stamp(c, lock.header());
        return control::Frame::encode<control::kControlFields>(c);
    };
    for (std::uint32_t rows = 1U; rows <= BatchForward::extended_max_rows; ++rows) {
        control::Control step;
        step.command = static_cast<std::uint32_t>(control::Command::step);
        step.rows = rows;
        step.row[0] = {3, 17};
        step.extra_rows[0] = {5, 19};
        const auto expected = encode_as(step, lead);
        const auto follower_head = follower.header();
        const auto expected_reply = encode_as(reply, follower);
        unsigned exchanges = 0;
        const auto incoming = control::exchange_frame(reply, follower, [&](auto tx, auto rx) {
            ++exchanges;
            expect(tx.size() == 512U && rx.size() == 512U, "DS41 preserves the base wire size");
            expect(std::memcmp(tx.data(), expected_reply.data(), tx.size()) == 0, "DS41 reply bytes match the legacy frame");
            std::memcpy(rx.data(), expected.data(), rx.size());
        });
        const auto extension = [&](auto tx, auto rx) {
            ++exchanges;
            expect(tx.size() == sizeof(step.extra_rows) && rx.size() == sizeof(step.extra_rows),
                   "DS41 extension keeps its legacy frame size");
            std::memcpy(rx.data(), step.extra_rows, rx.size());
        };
        if (rows > BatchForward::max_rows) {
            expect(!thrown([&] {
                (void)control::accept_frame(reply, incoming, BatchForward::max_rows, follower, extension);
            }).empty() && exchanges == 1U && follower.round() == lead.round(), "DS41 refuses oversized rows before the extension");
            expect(!thrown([&] {
                (void)control::accept_frame(reply, incoming, BatchForward::extended_max_rows, follower,
                    [](auto, auto) { throw strix::pair::ProtocolError("peer disconnected during extension"); });
            }).empty() && follower.round() == lead.round(), "DS41 extension failure leaves the previous ACK intact");
        }
        const auto peer = control::accept_frame(reply, incoming, BatchForward::extended_max_rows, follower, extension);
        expect(peer.rows == rows && peer.row[0].slot == 3U && peer.row[0].token == 17U, "DS41 base fields round-trip");
        const bool extended = rows > BatchForward::max_rows;
        expect(exchanges == (extended ? 2U : 1U) && peer.extra_rows[0].token == (extended ? 19U : 0U),
               "DS41 uses a second frame only for extended rows");
        lead.accept(follower_head);
    }
}

void test_startup_hello() {
    using strix::pair::PairHello;
    PairHello a, b;
    a.protocol = b.protocol = 23;
    b.rank = 1;
    a.executable_sha256[31] = b.executable_sha256[31] = 1;
    a.model_sha256[31] = b.model_sha256[31] = 2;
    strix::pair::set_gpu_arch(a, "gfx1151");
    strix::pair::set_gpu_arch(b, "gfx1151");
    a.route = b.route = 0x8000000080000000ULL;
    a.offers[0] = 8;
    b.offers[0] = 4;
    std::size_t exchanges = 0;
    const auto exchange = [&](auto out, auto in) {
        ++exchanges;
        expect(out.size() == 304U && in.size() == 304U, "one fixed-size startup frame per rank");
        expect(std::memcmp(out.data(), &a, sizeof a) == 0, "all startup fields are sent");
        std::memcpy(in.data(), &b, sizeof b);
    };
    const auto peer = strix::pair::exchange_hello(a, exchange);
    expect(exchanges == 1U && peer.offers[0] == 4U, "one exchange carries independent memory offers");
    const auto valid = b;
    const auto reject = [&](std::string_view field) {
        const auto error = thrown([&] { (void)strix::pair::exchange_hello(a, exchange); });
        expect(error.find(field) != std::string::npos, "pair hello reports the mismatched field");
        b = valid;
    };
    b.version = 0;
    reject("wire version");
    b.rank = a.rank;
    reject("complementary ranks");
    b.executable_sha256[31] = 0;
    reject("executable SHA-256");
    b.model_sha256[31] = 0;
    reject("model identity");
    strix::pair::set_gpu_arch(b, "gfx1100");
    reject("GPU architecture");
    b.route = 0;
    reject("route fingerprint");  // the old GLM xor-fold would have matched
    b.placement_reference = 1;
    reject("placement and receipt");
    b.transport_capabilities = 1;
    reject("transport capabilities");
    b.contract[0] = 2;
    constexpr std::array<std::string_view, 1> fields{"wire and split policy"};
    expect(thrown([&] { (void)strix::pair::exchange_hello(a, exchange, fields); }).find(fields[0]) != std::string::npos,
           "bindings can name a wire or split mismatch");
}


void test_cohort_step_rows() {
    using namespace strix;
    constexpr unsigned base = 8U;
    static_assert(serve::pair_step_rows(false, base, 64U, 8U, 512U) == base);
    static_assert(serve::pair_step_rows(true, base, 1U, 1U, 512U) == base);
    static_assert(serve::pair_step_rows(true, base, 64U, 1U, 512U) == 64U);
    static_assert(serve::pair_step_rows(true, base, 64U, 8U, 128U) == 128U);
    static_assert(serve::pair_step_rows(true, base, std::numeric_limits<unsigned>::max(), 8U,
                                        std::numeric_limits<unsigned>::max()) == exec::kCohortTableMaxRows);
    std::array<std::string_view, pair::PairHello{}.contract.size()> fields{};
    fields.back() = serve::kPairStepRowsField;
    for (const auto& widths : {std::array{8U, 8U}, std::array{64U, 64U}, std::array{8U, 64U}}) {
        std::array<pair::PairHello, 2> hello{};
        for (unsigned rank = 0U; rank < 2U; ++rank) {
            hello[rank].protocol = 23U;
            hello[rank].rank = rank;
            serve::bind_pair_step_rows(hello[rank], widths[rank]);
        }
        for (unsigned rank = 0U; rank < 2U; ++rank) {
            unsigned exchanges = 0U;
            const auto error = thrown([&] {
                (void)pair::exchange_hello(hello[rank], [&](auto out, auto in) {
                    ++exchanges;
                    expect(out.size() == in.size(), "both ranks send the same startup frame extent");
                    std::memcpy(in.data(), &hello[1U - rank], in.size());
                }, fields);
            });
            expect(exchanges == 1U, "legacy and wide ranks both exchange the same hello");
            expect(widths[0] == widths[1] ? error.empty() : error.find(fields.back()) != std::string::npos,
                   "both ranks agree equal widths or reject the same width mismatch");
        }
    }
}


// G12: the head argmax collective carries the non-finite status. Healthy rows merge exactly as the R18 rule
// (larger value, ties -> lower id); a flagged rank's sentinel dominates on both ranks after the same exchange.
struct Cand { float v; std::uint32_t id; bool bad; };

std::uint32_t merged(const Cand& mine, const Cand& peer) {
    using namespace strix::pair;
    // what each rank packs, sends and unpacks (the local id is replaced by the sentinel when flagged)
    const std::uint64_t wm = argmax_pack(0, mine.id, mine.bad), wp = argmax_pack(0, peer.id, peer.bad);
    const auto im = static_cast<std::uint32_t>(wm >> 32U), ip = static_cast<std::uint32_t>(wp >> 32U);
    return argmax_take_peer(mine.v, im, peer.v, ip) ? ip : im;
}

void test_argmax_nonfinite_status() {
    using namespace strix::pair;
    std::uint64_t x = 0x9E3779B97F4A7C15ULL;
    auto next = [&] { x ^= x << 13U; x ^= x >> 7U; x ^= x << 17U; return x; };
    for (int k = 0; k < 20000; ++k) {  // healthy pairs: identical to the incumbent rule, symmetric on both ranks
        const float v0 = static_cast<float>(next() % 64U) * 0.25F, v1 = static_cast<float>(next() % 64U) * 0.25F;
        const auto i0 = static_cast<std::uint32_t>(next() % 151552U), i1 = static_cast<std::uint32_t>(151552U + next() % 151552U);
        const std::uint32_t old0 = (v1 > v0 || (v1 == v0 && i1 < i0)) ? i1 : i0;
        const std::uint32_t old1 = (v0 > v1 || (v0 == v1 && i0 < i1)) ? i0 : i1;
        const Cand c0{v0, i0, false}, c1{v1, i1, false};
        if (merged(c0, c1) != old0 || merged(c1, c0) != old1 || old0 != old1) {
            expect(false, "healthy merge differs from the R18 rule");
            break;
        }
    }
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    const Cand good{1.0F, 7U, false}, big{inf, 3U, false};
    const Cand flagged[] = {{nan, 5U, true}, {inf, 9U, true}, {-inf, 1U, true}, {0.0F, 0U, true}};
    for (const Cand& b : flagged) {
        expect(merged(good, b) == kNonFiniteId && merged(b, good) == kNonFiniteId, "one flagged rank reaches both ranks");
        expect(merged(big, b) == kNonFiniteId && merged(b, big) == kNonFiniteId, "sentinel beats +inf candidates");
        expect(merged(b, b) == kNonFiniteId, "both ranks flagged");
    }
    const std::uint32_t ok_ids[] = {1U, 2U, 3U}, bad_ids[] = {1U, kNonFiniteId, 3U};
    expect(!argmax_any_nonfinite(ok_ids, 3), "healthy rows");
    expect(argmax_any_nonfinite(bad_ids, 3), "one sentinel row");
    expect(argmax_pack(0x3F800000U, 42U, false) == ((std::uint64_t{42} << 32U) | 0x3F800000U), "healthy word layout unchanged");
}

}  // namespace

int main() {
    test_rounds_advance_in_step();
    test_duplicate_or_stale_round();
    test_ack_mismatch();
    test_same_rank_and_range();
    test_control_frame_and_rollback();
    test_bounded_host_wait();
    test_deepseek_control_extension();
    test_startup_hello();
    test_cohort_step_rows();
    test_argmax_nonfinite_status();
    if (failures) return EXIT_FAILURE;
    std::printf("PASS pair lockstep\n");
    return EXIT_SUCCESS;
}
