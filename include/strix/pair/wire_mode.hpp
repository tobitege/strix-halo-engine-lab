#pragma once

// Pair prefill wire-mode agreement, engine-neutral. Before either rank starts a pipe worker (the two-stage Pipe at v = 1,
// the interleaved StagePipes over a LinkMux at v > 1, or a fixed-tile hello), both ranks exchange one fixed-size
// descriptor of the protocol they are about to speak and compare it. A rank that picked a different form, map or cut,
// frame plan, fixed-tile contract or post-prefill protocol then fails on both sides at this point, instead of one rank
// waiting for a control reply while the other waits for a seam header. Every rank calls agree_wire_mode
// unconditionally at the same program point. There is ONE descriptor version (3); a peer at any other version fails on
// the tag before any worker starts.
//
// Compared words must be equal on both ranks. Two link facts are NEGOTIATED instead, with one rule shared by the
// descriptor and by the standalone link agreement (agree_link, for pair sessions without a WireMode descriptor):
// - Device transfer mode: a routed seam piece (a device link above its eager size) is moved one way (the sender posts no
//   receive, the receiver no transmit) or by the symmetric exchange (a scratch payload in the unused direction). A rank
//   that sends one way against a peer that exchanges symmetrically stalls inside the piece until the link deadline, so
//   the link uses the AGREED mode, never its local switch. Rule (deterministic, same on both ranks): equal -> that mode;
//   one_way against symmetric -> symmetric (one-way only if BOTH ranks allow it); host_only against a device route ->
//   refusal naming both values (the ranks would route a piece differently).
// - Device CRC of routed pieces: a routed piece's seam CRC is computed on the device at both ends only when BOTH ranks
//   allow it (STRIX_PAIR_LINK_DEVICE_CRC is a request); otherwise both ranks compute the host CRC of that piece, so the
//   two ends never disagree on where a piece's CRC comes from.
// - Seam CRC elision: a rank whose link verifies every delivered byte (dist::Transport::verifies_delivery) may omit the
//   seam's second host CRC. The pipe elides it only when BOTH links verify AND every routed piece keeps a CRC (no
//   device route, or the device CRC agreed on both ranks): the control link's guarantee never stands in for a payload
//   that took the device route. Otherwise both ranks keep the incumbent CRC form (no refusal, no mid-prompt mismatch).
//
// pair_startup: the earlier pair startup boundary. Every pair rank (state handoff or prefill-only) opens the link there and
// exchanges its PairAdmission record (protocol, pipelined prefix, prompt rows, rank-local status) before any rank-local
// refusal or solo exit, so a refusal on one rank fails both ranks at once instead of leaving the peer at a connect deadline.
// pair_handoff_vote: a route that fixes its prefix later (MTP handoff) votes again on that same admitted link before any
// local exit, solo run or pipe worker.
//
// LinkAbortScope: from link ownership to protocol completion, an exception unwinding through the scope aborts the link,
// so the peer stops with a cause instead of waiting in its next exchange.
//
// SerialAbort: the pipe workers, their destructors and a mux reader may each abort the same link concurrently; the link's
// cancellation (for example dist::Communicator::signal_cancel) mutates shared state. The adapter serializes callers and
// forwards only the first abort; later callers return after the first teardown completed.

#include <array>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace strix::pair {

enum class WireForm : std::uint64_t { two_stage = 1, interleaved = 2 };
enum class TransferMode : std::uint64_t { host_only = 0, one_way = 1, symmetric = 2 };

inline const char* transfer_mode_name(std::uint64_t mode) noexcept {
    switch (mode) {
    case 0U: return "host-only";
    case 1U: return "one-way";
    case 2U: return "symmetric";
    default: return "unknown";
    }
}

// Fingerprint of a two-stage (v = 1) cut, so ranks that resolved different cuts fail here instead of at the seam.
inline std::uint64_t two_stage_fnv(std::string_view cut_text, std::uint32_t layers) noexcept {
    std::uint64_t hash = 1469598103934665603ULL;
    const auto mix = [&](unsigned char byte) { hash = (hash ^ byte) * 1099511628211ULL; };
    for (const char ch : std::string_view("v1-cut:")) mix(static_cast<unsigned char>(ch));
    for (const char ch : cut_text) mix(static_cast<unsigned char>(ch));
    for (unsigned byte = 0; byte < 4U; ++byte) mix(static_cast<unsigned char>((layers >> (8U * byte)) & 0xffU));
    return hash;
}

// What both ranks run after a successful agreement (the descriptor or the standalone link agreement).
struct LinkAgreement {
    TransferMode transfer = TransferMode::host_only;  // the device transfer mode both ranks use
    bool crc_elided = false;                          // the seam omits its second host CRC (see the rule above)
    bool device_crc = false;                          // routed pieces carry the device-computed CRC on both ranks
};

// The negotiated facts from both ranks' requests (the same on both ranks for the same pair of requests).
inline LinkAgreement agreed_link(TransferMode transfer, bool verifies_mine, bool verifies_peer, bool device_crc_mine,
                                 bool device_crc_peer) noexcept {
    LinkAgreement out;
    out.transfer = transfer;
    out.device_crc = transfer != TransferMode::host_only && device_crc_mine && device_crc_peer;
    out.crc_elided = verifies_mine && verifies_peer && (transfer == TransferMode::host_only || out.device_crc);
    return out;
}
using WireAgreement = LinkAgreement;

// Empty when the two transfer-mode requests can be reconciled, else the refusal naming both values.
inline std::string transfer_mode_mismatch(std::uint64_t own, std::uint64_t peer) {
    const auto mode = [](std::uint64_t value) { return std::string(transfer_mode_name(value)) + " (" + std::to_string(value) + ")"; };
    if (peer > static_cast<std::uint64_t>(TransferMode::symmetric))
        return "pair device transfer mode of the peer is unknown: " + mode(peer);
    if ((own == 0U) != (peer == 0U))
        return "pair device transfer routes differ between the ranks (one rank has a device route, the other is host-only): " +
            mode(own) + " here, " + mode(peer) + " on the peer";
    return {};
}

// The transfer mode both ranks use after a successful agreement: one-way only when both ranks allow it.
inline TransferMode agreed_transfer_mode(TransferMode mine, std::uint64_t peer) noexcept {
    if (mine == TransferMode::host_only) return TransferMode::host_only;
    return mine == TransferMode::one_way && peer == static_cast<std::uint64_t>(TransferMode::one_way) ? TransferMode::one_way
                                                                                                      : TransferMode::symmetric;
}

struct WireMode {
    // descriptor tag, version 3 (the only version): compared form / map or cut / frames / fixed tiles / post-prefill
    // protocol with the MTP handoff bit, negotiated CRC elision and device transfer mode.
    static constexpr std::uint64_t kMagic = 0x33574d5052495453ULL;
    static constexpr std::size_t kWords = 7;
    WireForm form = WireForm::two_stage;
    std::uint64_t map_fnv = 0;       // the interleaved StageMap::fnv(), or two_stage_fnv() of the v = 1 cut
    std::uint64_t frames = 0;        // seam frames of the agreed prompt plan
    bool fixed_tiles = false;        // the fixed-tile hello (agree_prefill) follows
    bool handoff = false;            // post-prefill protocol: decode state handoff (true) or prefill-only exit (false)
    TransferMode transfer = TransferMode::host_only;  // this rank's device transfer request; negotiated, not compared
    // Capability: this rank's link verifies every delivered byte, so the seam may omit its second host CRC (bit 1 of the
    // fixed-tile word). Negotiated, not compared: agree_wire_mode returns the AND of both ranks.
    bool crc_elided = false;
    bool mtp = false;                // the state handoff carries the MTP drafter state (bit 1 of the post-prefill word)
    bool device_crc = false;         // request: routed pieces' CRC on the device (bit 8 of the transfer word); negotiated

    std::array<std::uint64_t, kWords> words() const noexcept {
        return {kMagic, static_cast<std::uint64_t>(form), map_fnv, frames,
                (fixed_tiles ? 1ULL : 0ULL) | (crc_elided ? 2ULL : 0ULL), (handoff ? 1ULL : 0ULL) | (mtp ? 2ULL : 0ULL),
                static_cast<std::uint64_t>(transfer) | (device_crc ? 0x100ULL : 0ULL)};
    }
};

// Rank-local verdict carried by the pair startup record. A rank never leaves before the startup exchange: it computes
// its route and validation first and reports a refusal here, so the peer fails at once with the reason code.
enum class PairStatus : std::uint64_t {
    ok = 0,
    route = 1,             // route resolution failed on this rank (cost table, stage cut, chunk route, session save)
    unaligned_suffix = 2,  // pipelined rows not a multiple of 8, or a partial tile below 16 rows
    tiling = 3,            // no tiled prefill owner (or no rows) for the pipelined prompt
    error = 4,             // other rank-local startup error
};

inline const char* pair_status_name(std::uint64_t status) noexcept {
    switch (status) {
    case 0U: return "ok";
    case 1U: return "route validation failure";
    case 2U: return "unaligned prompt suffix";
    case 3U: return "tiling refusal";
    case 4U: return "startup error";
    default: return "unknown status";
    }
}

// The pair prefill grain: pipelined rows are a multiple of 8 and either full tiles or end in a tile of 16+ rows.
// tile_rows = 0: no tiled prefill owner. Returns ok, tiling or unaligned_suffix.
inline PairStatus pipelined_rows_status(std::uint64_t rows, std::uint64_t tile_rows) noexcept {
    if (tile_rows == 0U || rows == 0U) return PairStatus::tiling;
    if (rows % 8U != 0U || (rows % tile_rows != 0U && rows % tile_rows < 16U)) return PairStatus::unaligned_suffix;
    return PairStatus::ok;
}

// Pair startup record (pipeline admission), exchanged once by EVERY pair rank (handoff or prefill-only) at the pair
// startup boundary, before any rank-local refusal, solo exit or pipe worker: both ranks take the same post-prefill
// protocol, the same pipelined prefix (0 with handoff: no pipeline, both decode solo on rank 0) and the same prompt, or
// both fail with the named reason. Same word count as WireMode, so a rank at a different exchange fails on the tag.
struct PairAdmission {
    static constexpr std::uint64_t kMagic = 0x32415050524b5453ULL;  // descriptor tag (version 2: status words)
    static constexpr std::size_t kWords = WireMode::kWords;
    bool handoff = false;            // decode follows the prompt (state handoff to rank 0); false: prefill-only
    std::uint64_t prefix = 0;        // pipelined prompt rows; 0 = solo
    std::uint64_t prompt = 0;        // prompt rows of the request
    PairStatus status = PairStatus::ok;  // rank-local verdict; anything but ok fails both ranks
    std::uint64_t detail = 0;        // diagnostic value of a refusal (the offending rows or tile); not compared

    std::array<std::uint64_t, kWords> words() const noexcept {
        return {kMagic, handoff ? 1ULL : 0ULL, prefix, prompt, static_cast<std::uint64_t>(status), detail, 0ULL};
    }
    bool solo() const noexcept { return handoff && prefix == 0U && status == PairStatus::ok; }
};

// The startup record of one rank from its resolved route: a prefill-only rank pipelines the whole prompt, a handoff rank
// the route's prefix (0: solo, nothing to validate). tile_rows: the tiled prefill rows (0: no tiled owner).
inline PairAdmission pair_startup_record(bool handoff, std::uint64_t prompt, std::uint64_t route_prefix,
                                         std::uint64_t tile_rows) noexcept {
    PairAdmission record{handoff, handoff ? route_prefix : prompt, prompt, PairStatus::ok, 0U};
    if (!handoff || record.prefix != 0U) {
        record.status = pipelined_rows_status(record.prefix, tile_rows);
        if (record.status != PairStatus::ok) record.detail = record.prefix;
    }
    return record;
}

// Empty when the peer speaks the same protocol, else the first difference in words (the negotiated CRC bit and the
// transfer mode are reconciled, not compared; an irreconcilable transfer mode is named).
inline std::string wire_mode_mismatch(const WireMode& mine, std::span<const std::uint64_t, WireMode::kWords> peer) {
    const auto own = mine.words();
    static constexpr std::array<const char*, WireMode::kWords - 1U> names{"descriptor tag", "pipe form (1 two-stage, 2 interleaved)",
        "stage map or cut", "frame count", "fixed-tile contract", "post-prefill protocol (bit 0 state handoff, bit 1 MTP)"};
    static constexpr std::array<std::uint64_t, WireMode::kWords - 1U> compared{~0ULL, ~0ULL, ~0ULL, ~0ULL, ~2ULL, ~0ULL};
    for (std::size_t i = 0; i < names.size(); ++i)
        if ((own[i] & compared[i]) != (peer[i] & compared[i]))
            return std::string("pair prefill wire mode differs between the ranks: ") + names[i] + " " +
                std::to_string(own[i]) + " here, " + std::to_string(peer[i]) + " on the peer";
    if ((peer[6] & ~0x1ffULL) != 0U) return "pair prefill: unknown transfer word of the peer: " + std::to_string(peer[6]);
    if (auto why = transfer_mode_mismatch(own[6] & 0xffU, peer[6] & 0xffU); !why.empty()) return "pair prefill: " + why;
    return {};
}

// exchange(out_bytes, in_bytes): one symmetric control exchange on the link (both ranks send and receive kWords words).
// Returns what both ranks run; the caller hands the transfer mode to its link and the CRC elision to its pipe before
// any worker starts.
template <class Exchange>
WireAgreement agree_wire_mode(const WireMode& mine, Exchange&& exchange) {
    const auto own = mine.words();
    std::array<std::uint64_t, WireMode::kWords> peer{};
    exchange(std::as_bytes(std::span(own)), std::as_writable_bytes(std::span(peer)));
    if (auto why = wire_mode_mismatch(mine, peer); !why.empty()) throw std::runtime_error(std::move(why));
    const auto transfer = agreed_transfer_mode(mine.transfer, peer[6] & 0xffU);
    return agreed_link(transfer, mine.crc_elided, (peer[4] & 2ULL) != 0U, mine.device_crc, (peer[6] & 0x100ULL) != 0U);
}

// The standalone link agreement for pair sessions without a WireMode descriptor (other engines' pair pipes): the same
// two negotiated facts and the same rules, in one tagged symmetric exchange at the same program point on both ranks,
// before any pipe. Its own tag and word count, so a peer at another exchange fails instead of waiting.
struct LinkOffer {
    static constexpr std::uint64_t kMagic = 0x33464f4c52495453ULL;  // descriptor tag (version 3, with WireMode)
    static constexpr std::size_t kWords = 3;
    TransferMode transfer = TransferMode::host_only;
    bool verifies_delivery = false;
    bool device_crc = false;  // request: routed pieces' CRC on the device
    std::array<std::uint64_t, kWords> words() const noexcept {
        return {kMagic, static_cast<std::uint64_t>(transfer), (verifies_delivery ? 1ULL : 0ULL) | (device_crc ? 2ULL : 0ULL)};
    }
};

inline std::string link_offer_mismatch(const LinkOffer& mine, std::span<const std::uint64_t, LinkOffer::kWords> peer) {
    if (peer[0] != LinkOffer::kMagic || peer[2] > 3U)
        return "pair link agreement: the peer is at another protocol point or version (tag " + std::to_string(peer[0]) + ")";
    if (auto why = transfer_mode_mismatch(static_cast<std::uint64_t>(mine.transfer), peer[1]); !why.empty())
        return "pair link agreement: " + why;
    return {};
}

template <class Exchange>
LinkAgreement agree_link(const LinkOffer& mine, Exchange&& exchange) {
    const auto own = mine.words();
    std::array<std::uint64_t, LinkOffer::kWords> peer{};
    exchange(std::as_bytes(std::span(own)), std::as_writable_bytes(std::span(peer)));
    if (auto why = link_offer_mismatch(mine, peer); !why.empty()) throw std::runtime_error(std::move(why));
    return agreed_link(agreed_transfer_mode(mine.transfer, peer[1]), mine.verifies_delivery, (peer[2] & 1U) != 0U,
                       mine.device_crc, (peer[2] & 2U) != 0U);
}

// The seam CRC elision alone, for a host-only pair pipe: agree_link with no device route.
template <class Exchange>
bool negotiate_delivery_verified(bool mine, Exchange&& exchange) {
    return agree_link(LinkOffer{TransferMode::host_only, mine}, std::forward<Exchange>(exchange)).crc_elided;
}

// The seam CRC elision for a pipe built on a dist::Transport-like link: negotiated on that link at the pipe's
// construction point (both ranks build their pipe there), never set from one side's link property.
template <class Link>
bool agreed_delivery_verified(Link& link) {
    return negotiate_delivery_verified(link.verifies_delivery(), [&](auto out, auto in) { link.exchange(out, in); });
}

// Empty when both ranks admitted the same pipeline, else the named failure, in this order: the peer is at another
// exchange (tag), this rank refused, the peer refused, the admissions differ. Both ranks see both statuses, so a refusal
// on either side fails both. local_reason: this rank's own refusal text (the code alone crosses the link).
inline std::string pair_admission_mismatch(const PairAdmission& mine, std::span<const std::uint64_t, PairAdmission::kWords> peer,
                                           std::string_view local_reason = {}) {
    const auto own = mine.words();
    if (own[0] != peer[0])
        return "pair startup: the peer is not at the pair startup boundary (admission tag " + std::to_string(own[0]) +
            " here, " + std::to_string(peer[0]) + " on the peer)";
    if (mine.status != PairStatus::ok)
        return std::string("pair startup refused on this rank: ") + pair_status_name(own[4]) +
            (local_reason.empty() ? std::string{} : std::string(": ") + std::string(local_reason)) +
            " (rows " + std::to_string(own[5]) + ")";
    if (peer[4] != 0U)
        return std::string("pair startup refused by the peer rank: ") + pair_status_name(peer[4]) + " (rows " +
            std::to_string(peer[5]) + ")";
    static constexpr std::array<const char*, 4> names{"admission tag", "post-prefill protocol (1 state handoff, 0 prefill-only)",
        "pipelined prefix rows (0 solo)", "prompt rows"};
    for (std::size_t i = 1; i < names.size(); ++i)
        if (own[i] != peer[i])
            return std::string("pair pipeline admission differs between the ranks: ") + names[i] + " " +
                std::to_string(own[i]) + " here, " + std::to_string(peer[i]) + " on the peer";
    return {};
}

template <class Exchange>
void agree_pair_admission(const PairAdmission& mine, Exchange&& exchange, std::string_view local_reason = {}) {
    const auto own = mine.words();
    std::array<std::uint64_t, PairAdmission::kWords> peer{};
    exchange(std::as_bytes(std::span(own)), std::as_writable_bytes(std::span(peer)));
    if (auto why = pair_admission_mismatch(mine, peer, local_reason); !why.empty()) throw std::runtime_error(std::move(why));
}

// The pair startup boundary. Every pair rank calls this once, at the same program point, after computing its route and
// rank-local validation (carried in `mine`, with local_reason for this rank's message) and before any rank-local refusal,
// solo exit or pipe worker. opener() connects the pair link (it throws on a missing peer at the transport's connect
// deadline); the one symmetric control exchange then fails both ranks at once on a refusal or disagreement. Returns
// the open link on agreement (the pipeline reuses it); on failure the link is closed by unwinding, so a peer blocked
// in a later receive sees the close.
template <class Opener>
auto pair_startup(const PairAdmission& mine, Opener&& opener, std::string_view local_reason = {}) {
    auto link = opener();
    agree_pair_admission(mine, [&](std::span<const std::byte> out, std::span<std::byte> in) { link->exchange_control(out, in); },
        local_reason);
    return link;
}

// What a rank's route resolution decided: the pipelined prefix of a handoff route (0: solo) and the tiled prefill rows
// (0: no tiled owner).
struct PairRouteFacts {
    std::uint64_t prefix = 0;
    std::uint64_t tile_rows = 0;
};

template <class Link>
struct PairStartup {
    Link link;               // the open pair link (reset it on an agreed solo route)
    PairAdmission admission; // the agreed record (equal on both ranks)
};

// The rank entry of the pair startup, the same for every pair rank: resolve() computes the route (any exception is a
// route refusal, reported through the exchange with its message kept on this rank), the record adds the tiling and
// suffix validation, then pair_startup opens the link and agrees. Nothing between the route and the exchange may exit.
template <class Resolve, class Opener>
auto pair_rank_startup(bool handoff, std::uint64_t prompt, Resolve&& resolve, Opener&& opener) {
    PairAdmission record{handoff, handoff ? 0U : prompt, prompt, PairStatus::route, 0U};
    std::string reason;
    try {
        const PairRouteFacts facts = resolve();
        record = pair_startup_record(handoff, prompt, facts.prefix, facts.tile_rows);
        if (record.status == PairStatus::tiling)
            reason = "pair prefill requires the tiled model (tile rows " + std::to_string(facts.tile_rows) + ")";
        else if (record.status == PairStatus::unaligned_suffix)
            reason = "pair prefill requires full tiles or a 16+ row multiple-of-8 tail (tile rows " +
                std::to_string(facts.tile_rows) + "; prefill-only mode has no handoff for a remainder: "
                "enable the state handoff on both ranks for any prompt length)";
    } catch (const std::exception& e) {
        record.status = PairStatus::route;
        reason = e.what();
    }
    auto link = pair_startup(record, opener, reason);
    return PairStartup<decltype(link)>{std::move(link), record};
}

// The final bilateral vote of a handoff route that fixes its pipelined prefix only after the startup boundary (the MTP
// handoff clamps the admitted prefix to its own tiled plan, and its preconditions can refuse there). Same record and
// exchange as pair_startup, on the link that boundary admitted (opener hands it over; no second connection): resolve()
// returns this rank's final prefix (0: solo) or throws its refusal, which is reported through the exchange. Both ranks
// then take the same prefix (an agreed 0 = both solo) or both fail with the named reason; nothing between the route and
// the exchange may exit.
template <class Resolve, class Opener>
auto pair_handoff_vote(std::uint64_t prompt, Resolve&& resolve, Opener&& opener) {
    PairAdmission record{true, 0U, prompt, PairStatus::route, 0U};
    std::string reason;
    try {
        record.prefix = resolve();
        record.status = PairStatus::ok;
    } catch (const std::exception& e) {
        record.prefix = 0U;
        record.status = PairStatus::route;
        reason = e.what();
    }
    auto link = pair_startup(record, opener, reason);
    return PairStartup<decltype(link)>{std::move(link), record};
}

// Abort scope from link ownership: declared right after the owning pointer (so it is destroyed first), it aborts the
// link when an exception unwinds through the scope while the pointer still owns a link. Covers every step between
// opening the link and the end of the protocol (plan and map validation, agreements, pipes, finish, state transfer):
// the peer then stops with a cause instead of waiting in its next exchange. A moved-from or reset pointer is a no-op,
// so a link handed to the next owner is covered by that owner's scope only. link->abort(why) must be callable after
// the pipe workers joined; a failing abort is swallowed (the original exception continues).
template <class Owner>
class LinkAbortScope {
public:
    LinkAbortScope(Owner& owner, std::string why) : owner_(owner), why_(std::move(why)) {}
    ~LinkAbortScope() {
        if (owner_ && std::uncaught_exceptions() > exceptions_) {
            try { owner_->abort(why_); } catch (...) {}
        }
    }
    LinkAbortScope(const LinkAbortScope&) = delete;
    LinkAbortScope& operator=(const LinkAbortScope&) = delete;
private:
    Owner& owner_;
    std::string why_;
    int exceptions_ = std::uncaught_exceptions();
};

class SerialAbort {
public:
    explicit SerialAbort(std::function<void(const std::string&)> abort) : abort_(std::move(abort)) {
        if (!abort_) throw std::invalid_argument("pair serial abort: empty link abort");
    }
    SerialAbort(const SerialAbort&) = delete;
    SerialAbort& operator=(const SerialAbort&) = delete;

    void operator()(const std::string& why) {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (fired_) return;
        fired_ = true;
        reason_ = why;
        abort_(why);
    }
    bool fired() const {
        const std::lock_guard<std::mutex> lock(mutex_);
        return fired_;
    }
    std::string reason() const {
        const std::lock_guard<std::mutex> lock(mutex_);
        return reason_;
    }

private:
    std::function<void(const std::string&)> abort_;
    mutable std::mutex mutex_;
    bool fired_ = false;
    std::string reason_;
};

} // namespace strix::pair
