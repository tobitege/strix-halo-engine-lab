#include "minimax/pfx/pf_wire.hpp"
#include "strix/dist/block_partials.hpp"
#include "xport/exchange_format.hpp"

#include <algorithm>
#include <array>
#include <barrier>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
namespace bp = strix::dist::block_partials;
namespace xf = strix::xport;
using Format = xf::ExchangeFormat;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<unsigned Bits, std::size_t Bytes>
void wire_fixture(const std::array<unsigned, Bytes>& golden) {
    std::array<float, 5> source{-1.0F, -0.5F, 0.5F, 1.0F, -0.0F};
    std::array<std::byte, bp::kBlockBytes<Bits>> wire;
    wire.fill(std::byte{0xff});
    check(bp::pack<Bits>(source, wire), "finite packet rejected");
    check(wire[0] == std::byte{0} && wire[1] == std::byte{0} && wire[2] == std::byte{0x80} && wire[3] == std::byte{0x3f},
          "scale is the little-endian FP32 maximum");
    for (std::size_t i = 0; i < Bytes; ++i)
        check(wire[bp::kScaleBytes + i] == static_cast<std::byte>(golden[i]), "packed signed codes");
    check(std::all_of(wire.begin() + bp::kScaleBytes + Bytes, wire.end(), [](auto b) { return b == std::byte{}; }),
          "tail padding is zero");
    std::array<float, source.size()> unpacked{};
    bp::unpack<Bits>(wire, unpacked);
    check(unpacked[0] == -1.0F && unpacked[3] == 1.0F && bp::float_word(unpacked[4]) == 0, "extrema and signed zero");
    for (const float invalid : {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                                std::numeric_limits<float>::quiet_NaN()}) {
        source[1] = invalid;
        check(!bp::pack<Bits>(source, wire), "nonfinite partial silently accepted");
        bp::unpack<Bits>(wire, unpacked);
        check(unpacked[1] == 0 && unpacked[0] == -1.0F && unpacked[3] == 1.0F, "bad value poisoned the finite scale");
    }

    for (const float a : {std::numeric_limits<float>::max(), std::numeric_limits<float>::min(),
                          std::numeric_limits<float>::denorm_min() * 257.0F}) {
        source = {-a, a, a / 3.0F, -a / 3.0F, 0.0F};
        check(bp::pack<Bits>(source, wire), "finite scale rejected");
        bp::unpack<Bits>(wire, unpacked);
        check(unpacked[0] == -a && unpacked[1] == a, "scale endpoint lost");
        for (std::size_t i = 0; i < source.size(); ++i) {
            const double error = std::abs(static_cast<double>(source[i]) - unpacked[i]);
            check(error <= static_cast<double>(a) * (0.5 / bp::kMaxCode<Bits> + 0x1p-21) +
                           std::numeric_limits<float>::denorm_min(), "extreme-scale error bound");
        }
    }
}

template<unsigned Bits>
void two_rank_loopback(Format format, std::size_t count, std::size_t expected_bytes) {
    using strix::minimax::pfx::Header;
    const std::size_t bytes = xf::exchange_payload_bytes(format, 1, count);
    check(bytes == expected_bytes, "wire budget");
    std::array<std::vector<float>, 2> partials, outputs;
    std::array<std::vector<std::byte>, 2> mail;
    std::array<Header, 2> headers;
    std::array<bool, 2> valid{};
    std::barrier posted(2);
    for (unsigned rank = 0; rank < 2; ++rank) {
        partials[rank].resize(count);
        outputs[rank].resize(count);
        mail[rank].resize(bytes);
        for (std::size_t i = 0; i < count; ++i) {
            const int sample = static_cast<int>((i * (73U + rank * 4U) + rank) % 257U) - 128;
            const float scale = static_cast<float>((i / bp::kValues + rank) % 7U);
            partials[rank][i] = static_cast<float>(sample) * scale / 83.0F;
        }
        headers[rank].bytes = bytes;
        headers[rank].rank = rank;
    }
    const auto run = [&](unsigned rank) {
        const unsigned peer = 1U - rank;
        std::vector<std::byte> received(bytes);
        std::vector<float> p0(count), p1(count);
        const bool packed = bp::pack<Bits>(partials[rank], mail[rank]);
        posted.arrive_and_wait();
        std::ranges::copy(mail[peer], received.begin());
        valid[rank] = packed && strix::minimax::pfx::same_identity(headers[rank], headers[peer]);
        const auto tx = std::span<const std::byte>(mail[rank]);
        const auto rx = std::span<const std::byte>(received);
        bp::unpack<Bits>(rank == 0 ? tx : rx, p0);
        bp::unpack<Bits>(rank == 0 ? rx : tx, p1);
        for (std::size_t i = 0; i < count; ++i) outputs[rank][i] = 0.25F + (p0[i] + p1[i]);
    };
    std::jthread peer(run, 1U);
    run(0U);
    peer.join();
    check(valid[0] && valid[1], "the two-rank exchange failed");
    for (std::size_t b = 0; b < count; b += bp::kValues) {
        const auto end = std::min(b + bp::kValues, count);
        double scales = 0.0;
        for (const auto& partial : partials) {
            float scale = 0.0F;
            for (std::size_t i = b; i < end; ++i) scale = std::max(scale, std::abs(partial[i]));
            scales += scale;
        }
        for (std::size_t i = b; i < end; ++i) {
            check(bp::float_word(outputs[0][i]) == bp::float_word(outputs[1][i]), "rank sums differ bitwise");
            const double exact = 0.25 + (static_cast<double>(partials[0][i]) + partials[1][i]);
            check(std::abs(static_cast<double>(outputs[0][i]) - exact) <= scales * (0.5 / bp::kMaxCode<Bits> + 0x1p-20),
                  "two-rank quantization error bound");
        }
    }
}

void test_descriptor() {
    using strix::profile::Name;
    constexpr xf::BlockExchangeCapability caps[] = {{Format::i8b64, Name::fast}, {Format::i6b64, Name::turbo}};
    check(xf::resolve_exchange_format("i8b64", false, {}, caps, Name::fast).format == Format::i8b64, "FAST capability");
    check(xf::resolve_exchange_format("i8b64", false, {}, caps, Name::turbo).format == Format::i8b64, "TURBO includes FAST");
    const auto rejects = [&](const char* format, Name tier) {
        try { (void)xf::resolve_exchange_format(format, true, {}, caps, tier); }
        catch (const std::invalid_argument&) { return true; }
        return false;
    };
    check(rejects("i8b64", Name::standard) && rejects("i6b64", Name::fast) &&
          rejects("i4b64", Name::turbo), "format escaped tier or descriptor");
}
}  // namespace

int main() {
    try {
        wire_fixture<8>(std::array{129U, 192U, 64U, 127U});
        wire_fixture<6>(std::array{33U, 12U, 125U});
        wire_fixture<4>(std::array{201U, 116U});
        two_rank_loopback<8>(Format::i8b64, 6144, 6528);
        two_rank_loopback<6>(Format::i6b64, 6144, 4992);
        two_rank_loopback<4>(Format::i4b64, 6144, 3456);
        two_rank_loopback<8>(Format::i8b64, 65, 136);
        two_rank_loopback<6>(Format::i6b64, 65, 104);
        two_rank_loopback<4>(Format::i4b64, 65, 72);
        test_descriptor();
        std::puts("64-value block partials (8/6/4-bit): format, bounds, and two-rank loopback passed");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
