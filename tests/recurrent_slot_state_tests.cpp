// Host test of the shared recurrent slot state (strix/session/recurrent_slot_state.hpp). Invariant: the plan reproduces
// the addressing the GDN kernels already use, so a state element lives at the same relative address as before:
//   HIP slot_major (qwen35): layer l of a slot at gdn_index * sb (matrix) / cb (conv), replay at gi * rows * width;
//   CUDA layer_major (qwen35): slot s of a layer at s * conv_stride (C * 3) / s * delta_stride (2 * side).
#include "strix/session/recurrent_slot_state.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace rs = strix::session;
using P = rs::RecurrentPiece;

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

template <class F> bool throws(F f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

namespace {

// Qwen 3.5 27B: 48 GDN layers, 48 value heads, 16 key heads, dims 128, conv 4.
rs::RecurrentStateShape q27_shape(std::uint32_t layers) {
    rs::RecurrentStateShape s;
    s.layers = layers;
    s.matrix_elems = 48ULL * 128ULL * 128ULL;
    s.conv_channels = 2ULL * 16ULL * 128ULL + 48ULL * 128ULL;
    s.conv_kernel = 4;
    s.value_heads = 48;
    return s;
}

rs::RecurrentStateFormat hip_format() {
    rs::RecurrentStateFormat f;
    f.matrix_bytes = 4; f.matrix_spare = true;
    f.conv_bytes = 2; f.conv_history = rs::ConvHistory::full_kernel; f.conv_backup = true;
    f.replay_rows = 16; f.replay_bytes = 4;
    return f;
}

rs::RecurrentStateFormat cuda_format() {
    rs::RecurrentStateFormat f;
    f.matrix_bytes = 4; f.matrix_copies = 2;
    f.conv_bytes = 4; f.conv_history = rs::ConvHistory::kernel_minus_one;
    return f;
}

void hip_slot_major() {
    const std::uint32_t n_gdn = 48, slots = 8, rows = 16, GH = 48;
    const auto sh = q27_shape(n_gdn);
    const std::size_t GC = sh.conv_channels;
    const std::size_t sb = std::size_t{GH} * 128U * 128U * 4U, cb = GC * 4U * 2U;  // engine.hip sb / cb
    const rs::RecurrentSlotLayout l(sh, hip_format(), slots, rs::SlotPlacement::slot_major);
    CHECK(l.layer_bytes(P::matrix) == sb && l.layer_bytes(P::matrix_spare) == sb);
    CHECK(l.layer_bytes(P::conv) == cb && l.layer_bytes(P::conv_backup) == cb);
    CHECK(l.slot_bytes(P::matrix) == sb * n_gdn && l.slot_bytes(P::conv) == cb * n_gdn);
    CHECK(l.slot_bytes(P::replay_qkv) == std::size_t{n_gdn} * rows * GC * 4U);
    CHECK(l.slot_bytes(P::replay_beta) == std::size_t{n_gdn} * rows * GH * 4U && l.present(P::replay_gate));
    for (std::size_t p = 0; p < rs::kRecurrentPieces; ++p) {
        const auto piece = static_cast<P>(p);
        CHECK(l.present(piece));
        CHECK(l.slot_stride(piece) % rs::RecurrentSlotLayout::kAlign == 0U);
        CHECK(l.slot_stride(piece) >= l.slot_bytes(piece) && l.slot_stride(piece) - l.slot_bytes(piece) < 256U);
        CHECK(l.bytes(piece) == l.slot_stride(piece) * (slots - 1U) + l.slot_bytes(piece));
        // Layer gi of slot s: the incumbent per-slot formula, from the slot's own base.
        for (std::uint32_t s : {0U, 3U, 7U})
            for (std::uint32_t gi : {0U, 1U, 47U})
                CHECK(l.offset(piece, s, gi) - l.offset(piece, s, 0) == std::size_t{gi} * l.layer_bytes(piece));
    }
    // Typed element addresses equal engine.hip: gdn_index * sb / 4 (f32), gdn_index * cb / 2 (u16), gi * rows * GC (f32).
    float* fb = reinterpret_cast<float*>(std::uintptr_t{0x10000});
    std::uint16_t* cbase = reinterpret_cast<std::uint16_t*>(std::uintptr_t{0x10000});
    CHECK(l.element(fb, P::matrix, 0, 5) == fb + 5U * sb / 4U);
    CHECK(l.element(cbase, P::conv, 0, 5) == cbase + 5U * cb / 2U);
    CHECK(l.element(fb, P::replay_qkv, 0, 5) == fb + std::size_t{5U} * rows * GC);
    CHECK(throws([&] { (void)l.element(fb, P::conv, 0, 0); }));      // conv is u16 in this format
    CHECK(throws([&] { (void)l.offset(P::matrix, slots, 0); }));     // slot out of range
    CHECK(throws([&] { (void)l.offset(P::matrix, 0, n_gdn); }));     // layer out of range
    // Lone session (1 slot): exactly the incumbent allocation sizes.
    const rs::RecurrentSlotLayout one(sh, hip_format(), 1, rs::SlotPlacement::slot_major);
    CHECK(one.bytes(P::matrix) == sb * n_gdn && one.bytes(P::conv_backup) == cb * n_gdn &&
          one.bytes(P::replay_gate) == std::size_t{n_gdn} * rows * GH * 4U);
    // Lanes: one base per slot, pieces at the slot stride, absent pieces null.
    rs::RecurrentBases base{};
    for (std::size_t p = 0; p < rs::kRecurrentPieces; ++p) base[p] = reinterpret_cast<void*>(std::uintptr_t{0x100000} * (p + 1U));
    const auto lane = rs::recurrent_lane<float, std::uint16_t, float>(l, base, 3);
    CHECK(reinterpret_cast<std::uintptr_t>(lane.matrix) == 0x100000U + 3U * l.slot_stride(P::matrix));
    CHECK(reinterpret_cast<std::uintptr_t>(lane.conv_backup) == 0x400000U + 3U * l.slot_stride(P::conv_backup));
    CHECK(reinterpret_cast<std::uintptr_t>(lane.replay_gate) == 0x700000U + 3U * l.slot_stride(P::replay_gate));
    // No GDN layer on this rank: nothing to allocate, null lanes.
    const rs::RecurrentSlotLayout none(q27_shape(0), hip_format(), slots, rs::SlotPlacement::slot_major);
    CHECK(none.bytes(P::matrix) == 0U && none.bytes(P::replay_qkv) == 0U);
    const auto empty = rs::recurrent_lane<float, std::uint16_t, float>(none, base, 0);
    CHECK(empty.matrix == nullptr && empty.conv == nullptr && empty.replay_qkv == nullptr);
}

void cuda_layer_major() {
    const std::uint32_t n_gdn = 48, slots = 8;
    const auto sh = q27_shape(n_gdn);
    const std::size_t conv_stride = std::size_t{sh.conv_channels} * 3U;       // engine.cu ss.conv_stride
    const std::size_t delta_stride = 2U * std::size_t{48U} * 128U * 128U;     // engine.cu ss.delta_stride
    const rs::RecurrentSlotLayout l(sh, cuda_format(), slots, rs::SlotPlacement::layer_major);
    CHECK(l.slot_stride_elems(P::conv) == conv_stride && l.slot_stride_elems(P::matrix) == delta_stride);
    CHECK(!l.present(P::matrix_spare) && !l.present(P::conv_backup) && !l.present(P::replay_qkv));
    CHECK(l.bytes(P::matrix_spare) == 0U && l.slot_stride_elems(P::replay_beta) == 0U);
    CHECK(throws([&] { (void)l.offset(P::conv_backup, 0, 0); }));
    for (auto piece : {P::conv, P::matrix}) {
        CHECK(l.layer_stride(piece) % rs::RecurrentSlotLayout::kAlign == 0U);
        CHECK(l.layer_stride(piece) >= l.layer_bytes(piece) * slots);
        CHECK(l.bytes(piece) == l.layer_stride(piece) * (n_gdn - 1U) + l.layer_bytes(piece) * slots);
        for (std::uint32_t s : {0U, 5U, 7U})
            for (std::uint32_t gi : {0U, 9U, 47U})
                CHECK(l.offset(piece, s, gi) == l.offset(piece, 0, gi) + std::size_t{s} * l.slot_stride(piece));
    }
    float* fb = reinterpret_cast<float*>(std::uintptr_t{0x10000});
    CHECK(l.element(fb, P::conv, 6, 0) == fb + 6U * conv_stride);                 // conv[l] + slot * conv_stride
    CHECK(l.element(fb, P::matrix, 6, 2) == fb + 2U * l.layer_stride(P::matrix) / 4U + 6U * delta_stride);
    rs::RecurrentBases base{};
    CHECK(throws([&] { (void)rs::recurrent_lane<float, float, float>(l, base, 0); }));  // lanes need slot_major
}

void validation() {
    auto sh = q27_shape(4);
    CHECK(throws([&] { (void)rs::RecurrentSlotLayout(sh, hip_format(), 0, rs::SlotPlacement::slot_major); }));
    auto f = hip_format();
    f.conv_bytes = 3;
    CHECK(throws([&] { (void)rs::RecurrentSlotLayout(sh, f, 1, rs::SlotPlacement::slot_major); }));
    f = hip_format();
    f.matrix_copies = 0;
    CHECK(throws([&] { (void)rs::RecurrentSlotLayout(sh, f, 1, rs::SlotPlacement::slot_major); }));
    sh.value_heads = 0;  // replay rows need the beta / gate width
    CHECK(throws([&] { (void)rs::RecurrentSlotLayout(sh, hip_format(), 1, rs::SlotPlacement::slot_major); }));
    sh = q27_shape(4);
    sh.matrix_elems = ~0ULL / 2U;
    CHECK(throws([&] { (void)rs::RecurrentSlotLayout(sh, hip_format(), 2, rs::SlotPlacement::slot_major); }));  // overflow
    const rs::RecurrentSlotLayout ok(q27_shape(4), hip_format(), 2, rs::SlotPlacement::slot_major);
    CHECK(throws([&] { (void)ok.element(static_cast<float*>(nullptr), P::matrix, 0, 0); }));
}

}  // namespace

int main() {
    hip_slot_major();
    cuda_layer_major();
    validation();
    std::puts("recurrent slot state tests passed");
    return 0;
}
