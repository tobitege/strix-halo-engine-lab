// Host checks of the Qwen decode adapter onto the shared prepared BF16 core (strix/qwen35/decode_attn_core.hpp): route
// selection (EXACT and every unsupported geometry keep dense_decode), profile admission, the slot plane binding against
// the engine's incumbent formula and the pointer page row address against dense_decode's PagedCache row, the gate
// binding, and the lever's declared identities.
#include "strix/attn/decode_kv.hpp"
#include "strix/qwen35/decode_attn_core.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace ac = strix::qwen35::decode_attn_core;
namespace sp = strix::profile;

namespace {

int failures = 0;

void check(bool ok, const char* what, unsigned a = 0U, unsigned b = 0U) {
    if (!ok) {
        if (failures < 20) std::printf("FAIL %s (%u %u)\n", what, a, b);
        ++failures;
    }
}

void route_selection() {
    // Off (EXACT and every default run) and tensor parallel: dense_decode.
    check(ac::route_group(false, 256U, 24U, 4U, false) == 0U, "off keeps dense_decode");
    check(ac::route_group(true, 256U, 24U, 4U, true) == 0U, "tp keeps dense_decode");
    // The Dim-256 Qwen geometries: qwen3.8-27b 24/4, qwen4-35b 16/2, flash-next 24/2.
    check(ac::route_group(true, 256U, 24U, 4U, false) == 6U, "27b group 6");
    check(ac::route_group(true, 256U, 16U, 2U, false) == 8U, "35b group 8");
    check(ac::route_group(true, 256U, 24U, 2U, false) == 12U, "flash-next group 12");
    // Not instantiated: another head width, an uninstantiated group, a ragged group, no kv heads.
    check(ac::route_group(true, 128U, 4U, 1U, false) == 0U, "dim 128 (MTP head) refused");
    check(ac::route_group(true, 256U, 16U, 4U, false) == 0U, "group 4 refused");
    check(ac::route_group(true, 256U, 25U, 4U, false) == 0U, "ragged group refused");
    check(ac::route_group(true, 256U, 24U, 0U, false) == 0U, "zero kv heads refused");

    using A = ac::Attend;
    for (unsigned rows = 0U; rows <= 20U; ++rows) {
        const bool window = rows != 0U && rows <= 16U;
        check(ac::single_session(6U, rows, false, false, false) == (window ? A::core : A::dense_decode),
              "single session rows", rows);
        check(ac::slot_group(8U, rows) == (window ? A::core : A::dense_decode), "slot group rows", rows);
        check(ac::single_session(0U, rows, false, false, false) == A::dense_decode, "group 0 single", rows);
        check(ac::slot_group(0U, rows) == A::dense_decode, "group 0 slots", rows);
    }
    // Cache-only, wide flash and the split-K walk keep their own routes.
    check(ac::single_session(6U, 1U, true, false, false) == A::dense_decode, "cache only");
    check(ac::single_session(6U, 1U, false, true, false) == A::dense_decode, "flash");
    check(ac::single_session(6U, 1U, false, false, true) == A::dense_decode, "split walk");
}

void admission() {
    check(!ac::admit(false, sp::Name::fast).on && !ac::admit(false, sp::Name::fast).requested, "unset is off");
    check(!ac::admit(false, std::nullopt).on, "unset unprofiled is off");
    check(ac::admit(true, sp::Name::fast).on, "fast admits");
    check(ac::admit(true, sp::Name::turbo).on, "turbo admits");
    const auto exact = ac::admit(true, sp::Name::standard);
    check(!exact.on && exact.requested && exact.refused != nullptr, "exact refuses");
    check(!ac::admit(true, sp::Name::quality).on, "quality refuses");
    check(ac::admit(true, std::nullopt).on, "unprofiled explicit opt-in");
}

void bindings() {
    // The engine's incumbent plane formula: kv_stride = kv_rows * KW, plane = 2 * layer * kv_stride, V at + kv_stride.
    for (unsigned layer = 0U; layer < 16U; ++layer)
        for (const unsigned kv_rows : {64U, 4096U, 262144U})
            for (const unsigned kw : {512U, 1024U}) {
                const std::size_t kv_stride = std::size_t(kv_rows) * kw, plane = 2U * layer * kv_stride;
                const auto p = ac::slot_planes(layer, kv_rows, kw);
                check(p.key == plane && p.value == plane + kv_stride, "slot planes", layer, kv_rows);
            }
    // Pointer page row (the core's paged key / value address) == dense_decode PagedCache row + head * Dim.
    constexpr unsigned kRows = 64U, kKvHeads = 4U, kLayers = 3U;
    constexpr std::size_t kw = std::size_t(kKvHeads) * ac::kDim, page = 2U * kLayers * kRows * kw;
    std::vector<std::uint16_t> pool(4U * page);
    std::vector<const std::uint16_t*> table{&pool[2U * page], &pool[0], &pool[3U * page], &pool[page]};
    for (unsigned layer = 0U; layer < kLayers; ++layer) {
        const auto planes = ac::slot_planes(layer, kRows, unsigned(kw));
        for (unsigned pos = 0U; pos < 4U * kRows; pos += 7U)
            for (unsigned head = 0U; head < kKvHeads; ++head) {
                const auto* core = strix::attn::decode_kv::pointer_page_row<kRows>(table.data(), planes.value, pos, kw) +
                                   std::size_t(head) * ac::kDim;
                const auto* incumbent = table[pos / kRows] + planes.value + std::size_t(pos % kRows) * kw + head * ac::kDim;
                check(core == incumbent, "page row", pos, head);
            }
    }
    check(ac::kGate.stride == 512U && ac::kGate.offset == 256U, "gate binding (q_stride 2*Dim, gate at +Dim)");
}

void lever() {
    check(sp::identity_defect(ac::kLever).empty(), "lever identities");
    check(ac::kLever.builtin == "0" && ac::kLever.off == "0", "builtin off");
    check(ac::kLever.kind == sp::Kind::bit_changing, "bit changing");
    check(!ac::kLever.runnable[0] && ac::kLever.runnable[1] && ac::kLever.runnable[3], "fast/turbo only");
    for (const auto& value : ac::kLever.value) check(value.empty(), "opt-in: no column default");
}

}  // namespace

int main() {
    route_selection();
    admission();
    bindings();
    lever();
    if (failures) {
        std::printf("qwen35 decode attn core: %d failures\n", failures);
        return 1;
    }
    std::printf("qwen35 decode attn core: ok\n");
    return 0;
}
