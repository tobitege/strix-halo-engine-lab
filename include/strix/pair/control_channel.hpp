#pragma once

#include "strix/pair/lockstep.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <span>
#include <string>
#include <type_traits>

namespace strix::pair {

// Fixed wire frames retain each protocol's field offsets and byte count. A
// partial payload can append separately exchanged fields after the base frame.
template<std::size_t Bytes>
struct ControlFrame {
    using Block = std::array<std::byte, Bytes>;

    template<std::size_t Used, class Payload>
    static Block encode(const Payload& payload) {
        static_assert(std::is_trivially_copyable_v<Payload> && Used <= Bytes && Used <= sizeof(Payload));
        Block block{};
        std::memcpy(block.data(), &payload, Used);
        return block;
    }

    template<class Payload, std::size_t Used = sizeof(Payload)>
    static Payload decode(const Block& block) {
        static_assert(std::is_trivially_copyable_v<Payload> && Used <= Bytes && Used <= sizeof(Payload));
        Payload payload{};
        std::memcpy(std::as_writable_bytes(std::span(&payload, 1)).data(), block.data(), Used);
        return payload;
    }

    template<class Byte, class Wire>
    static std::array<Byte, Bytes> exchange(const std::array<Byte, Bytes>& out, Wire&& wire) {
        static_assert(sizeof(Byte) == 1);
        std::array<Byte, Bytes> in{};
        wire(std::span<const Byte>(out), std::span<Byte>(in));
        return in;
    }

    static void check_padding(const Block& block, std::size_t used) {
        for (const auto byte : std::span(block).subspan(used))
            if (byte != std::byte{0}) throw ProtocolError("control channel: non-zero padding");
    }
};

template<class T>
void put_control_le(std::span<std::byte> out, std::size_t offset, T value) {
    static_assert(std::is_integral_v<T> && sizeof(T) <= sizeof(std::uint64_t));
    auto bits = static_cast<std::uint64_t>(value);
    for (auto& byte : out.subspan(offset, sizeof(T))) {
        byte = static_cast<std::byte>(bits & 255U);
        bits >>= 8;
    }
}

inline void check_control_magic(std::uint32_t mine, std::uint32_t peer) {
    if (mine != peer) throw ProtocolError("control channel: bad magic from the peer");
}

inline void check_control_version(std::uint32_t mine, std::uint32_t peer) {
    if (mine != peer)
        throw ProtocolError("control channel: protocol version " + std::to_string(peer) +
                            " from the peer, expected " + std::to_string(mine));
}

struct ControlChannel {
    template<class Payload>
    static LockstepHeader header(const Payload& payload) noexcept {
        return {payload.round, payload.ack_round, payload.rank};
    }

    template<class Payload>
    static void stamp(Payload& payload, const LockstepHeader& head) noexcept {
        payload.round = head.round;
        payload.ack_round = head.ack_round;
        payload.rank = head.rank;
    }

    // A round is acknowledged only after its payload and any extension have
    // passed validation. The wire owns blocking I/O and its progress deadline.
    template<class Finish>
    static void accept(Lockstep& lock, const LockstepHeader& peer, Finish&& finish) {
        lock.check(peer);
        finish();
        lock.accept(peer);
    }

    template<class Operation, class Notify>
    static decltype(auto) with_failure_notice(Operation&& operation, Notify&& notify) {
        try {
            return operation();
        } catch (const std::exception& e) {
            try { notify(e.what()); } catch (...) {}  // retain the original failure
            throw;
        } catch (...) {
            try { notify("control channel: protocol failure"); } catch (...) {}
            throw;
        }
    }
};

}  // namespace strix::pair
