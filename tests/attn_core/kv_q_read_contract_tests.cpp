#include "strix/lowprec/kv_q.hpp"
#include "strix/session/kv_row_codec.hpp"

#include <array>
#include <cstdio>

namespace {
namespace lp = strix::lowprec;
namespace kv = lp::kv_q;

bool check(bool ok, const char* message) {
    if (!ok) std::fprintf(stderr, "%s\n", message);
    return ok;
}
bool token_int8_codec() {
    using namespace strix;
    constexpr strix::kv::Shape shape{2U, 5U};
    const auto layout = strix::kv::plane_layout(strix::kv::Form::int8_token, shape, 3U);
    if (!layout || layout->scale_offset % alignof(float) != 0U) return false;
    alignas(float) std::array<std::byte, 96> storage{};
    std::array<std::uint16_t, 20> source{};
    for (unsigned i = 0; i < source.size(); ++i) {
        const float x = static_cast<float>(static_cast<int>(i) - 9) * 0.0625F;
        source[i] = weight::scalar_float::bf16_encode(x);
    }
    const std::array<std::uint32_t, 2> destinations{2U, 0U};
    using strix::kv::row_codec::pack_rows;
    if (!pack_rows(strix::kv::Form::int8_token, shape, 3U, storage, source, destinations)) return false;
    lp::operand::Bound read;
    if (!lp::operand::bind(kv::int8_token, layout->view(storage.data()), 3U, shape.head_dim, read, shape.kv_heads))
        return false;
    for (unsigned r = 0; r < destinations.size(); ++r)
        for (unsigned h = 0; h < shape.kv_heads; ++h) {
            const unsigned start = (r * shape.kv_heads + h) * shape.head_dim;
            float input[5];
            std::int8_t expected[5];
            for (unsigned i = 0; i < shape.head_dim; ++i)
                input[i] = weight::scalar_float::u2f(std::uint32_t{source[start + i]} << 16U);
            float scale = 0;
            if (attn::kv_int8_token::encode_row_ref(input, shape.head_dim, expected, scale)) return false;
            if (lp::operand::scale(read, destinations[r], 0, h) != scale) return false;
            for (unsigned i = 0; i < shape.head_dim; ++i)
                if (lp::operand::value(read, destinations[r], i, h) != attn::kv_int8_token::decode(expected[i], scale))
                    return false;
        }
    const auto previous = storage;
    source.back() = 0x7f80U;
    return !pack_rows(strix::kv::Form::int8_token, shape, 3U, storage, source, destinations) && previous == storage;
}
} // namespace

int main() {
    constexpr auto group = kv::group_size;
    static_assert(group == 16U);
    static_assert(kv::tiles(0U) == 0U && kv::tiles(16U) == 1U && kv::tiles(17U) == 2U);
    static_assert(kv::supported(kv::int4_g16) && kv::supported(kv::nvfp4) && kv::supported(kv::int8_token));
    static_assert(!kv::supported(lp::Operand{lp::Format::int8}));

    std::array<float, group> q{}, output{};
    std::array<std::uint8_t, group / 2U> codes{};
    std::array<float, 1U> scales{1.0F};
    const lp::KvQReadContract contract{lp::Operand{lp::Format::fp32}, kv::int4_g16, kv::int4_g16,
                                      lp::Accumulate::i32_then_fp32, lp::Rounding::nearest_even_saturate};
    lp::KvQReadArgs args{};
    args.query_rows = args.kv_rows = args.query_heads = args.kv_heads = 1U;
    args.head_dim = args.value_dim = group;
    args.q = {q.data(), nullptr, nullptr, nullptr, sizeof(q)};
    args.k = {codes.data(), scales.data(), nullptr, nullptr, sizeof(codes), 0U, sizeof(scales)};
    args.v = args.k;
    args.output = {output.data(), sizeof(output)};
    bool pass = check(kv::valid_read(contract, args), "valid aliased K/V planes rejected");
    auto invalid = args;
    invalid.v.row_stride_bytes = sizeof(codes) - 1U;
    pass &= check(!kv::valid_read(contract, invalid), "truncated I4 plane admitted");
    invalid = args;
    invalid.query_heads = 2U;
    pass &= check(!kv::valid_read(contract, invalid), "overlapping Q and output planes admitted");
    invalid = args;
    invalid.query_position = UINT64_MAX;
    invalid.query_rows = 2U;
    pass &= check(!kv::valid_read(contract, invalid), "overflowing logical positions admitted");
    invalid = args;
    const std::uint32_t map = 0U;
    invalid.selection.map = &map;
    pass &= check(!kv::valid_read(contract, invalid), "map without backing extent admitted");
    invalid = args;
    invalid.kv_rows = 0U;
    invalid.k = invalid.v = {};
    pass &= check(kv::valid_read(contract, invalid), "empty storage rejected");

    args.query_position = 10U;
    args.kv_position = 7U;
    args.window = 2U;
    const std::uint32_t key_limit = 3U;
    args.selection.key_limits = &key_limit;
    pass &= check(!kv::key_visible(args, 0U, 1U) && kv::key_visible(args, 0U, 2U) &&
                  !kv::key_visible(args, 0U, 3U), "window or exclusive logical key limit applied incorrectly");
    args.selection.key_limits = nullptr;
    pass &= check(!kv::key_visible(args, 0U, 4U), "future key admitted by causal attention");
    args.causal = false;
    pass &= check(kv::key_visible(args, 0U, 4U), "future key excluded by noncausal attention");
    pass &= check(token_int8_codec(), "token INT8 owner codec or atomic rejection failed");
    return pass ? 0 : 1;
}
