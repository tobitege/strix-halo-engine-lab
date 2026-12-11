#pragma once
// Per-slot recurrent state of a hybrid model (gated-delta / linear-attention layers): the backend-neutral contract.
// One home for every hybrid engine and backend: which pieces a lane holds, their extents, how the slots of a server are
// placed in memory and the byte offset of (piece, slot, layer). A model declares its SHAPE (data from its config); the
// backend declares the FORMAT its kernels read (element bytes, inline parity copies, spare / backup / replay pieces) and
// the PLACEMENT its kernels address (one base per slot, or one base per layer walked by a slot stride). Kernels keep their
// own addressing: the plan only reproduces it, so every state element lives at the same relative address as before.
// Device buffers: the backend's shared home allocates bytes(piece) per present piece (src/core for HIP).
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace strix::session {

enum class RecurrentPiece : std::uint8_t {
    matrix,        // committed recurrent matrix per layer (both parity copies when the format holds them inline)
    matrix_spare,  // window target of a speculative verify (the committed / spare role pair of a deferred window)
    conv,          // causal-conv history per layer
    conv_backup,   // conv history before a speculative window (restored on a partial accept)
    replay_qkv,    // per-row conv inputs of the last window, replayed on a partial accept
    replay_beta,   // per-row beta of the last window
    replay_gate,   // per-row decay gate of the last window
};
inline constexpr std::size_t kRecurrentPieces = 7;

// Model data: extents of one recurrent layer, from the model config.
struct RecurrentStateShape {
    std::uint32_t layers = 0;         // recurrent layers held by this rank
    std::uint64_t matrix_elems = 0;   // value_heads * key_dim * value_dim
    std::uint64_t conv_channels = 0;  // q + k + v channels through the causal conv
    std::uint32_t conv_kernel = 0;    // causal-conv width
    std::uint32_t value_heads = 0;    // width of the per-row beta / gate inputs
};

// Which conv taps the backend's kernels keep: the whole window, or only the history before the current row.
enum class ConvHistory : std::uint8_t { full_kernel, kernel_minus_one };

// Backend data: what its kernels read and write.
struct RecurrentStateFormat {
    std::uint32_t matrix_bytes = 4;   // element bytes of the matrix
    std::uint32_t matrix_copies = 1;  // copies inline per slot and layer (2 = a parity pair addressed by the kernel)
    bool matrix_spare = false;        // a separate spare buffer (window target)
    std::uint32_t conv_bytes = 4;
    ConvHistory conv_history = ConvHistory::full_kernel;
    bool conv_backup = false;
    std::uint32_t replay_rows = 0;  // rows of window inputs kept for a replay (0 = no replay pieces)
    std::uint32_t replay_bytes = 4;
};

enum class SlotPlacement : std::uint8_t {
    slot_major,   // one block per slot, its layers contiguous: one base pointer per slot and piece
    layer_major,  // one block per layer, its slots contiguous: a slot-table kernel walks slot * slot_stride
};

class RecurrentSlotLayout {
public:
    static constexpr std::size_t kAlign = 256;  // every slot block (slot_major) / layer block (layer_major) starts aligned

    RecurrentSlotLayout() = default;
    RecurrentSlotLayout(const RecurrentStateShape& shape, const RecurrentStateFormat& format, std::uint32_t slots,
                        SlotPlacement placement)
        : slots_(slots), layers_(shape.layers), placement_(placement) {
        if (slots == 0U) throw std::invalid_argument("recurrent slot layout: slots >= 1");
        const auto bytes_ok = [](std::uint32_t b) { return b == 1U || b == 2U || b == 4U || b == 8U; };
        if (!bytes_ok(format.matrix_bytes) || !bytes_ok(format.conv_bytes) || !bytes_ok(format.replay_bytes) ||
            format.matrix_copies == 0U)
            throw std::invalid_argument("recurrent slot layout: element bytes 1/2/4/8 and matrix_copies >= 1");
        if (shape.layers != 0U &&
            (shape.matrix_elems == 0U || shape.conv_channels == 0U || shape.conv_kernel < 2U ||
             (format.replay_rows != 0U && shape.value_heads == 0U)))
            throw std::invalid_argument("recurrent slot layout: empty recurrent layer shape");
        const std::size_t taps =
            format.conv_history == ConvHistory::full_kernel ? shape.conv_kernel : std::size_t{shape.conv_kernel} - 1U;
        const std::size_t matrix = mul(mul(size(shape.matrix_elems), format.matrix_copies), format.matrix_bytes);
        const std::size_t conv = mul(mul(size(shape.conv_channels), taps), format.conv_bytes);
        const std::size_t rows = format.replay_rows;
        set(RecurrentPiece::matrix, matrix, format.matrix_bytes);
        if (format.matrix_spare) set(RecurrentPiece::matrix_spare, matrix, format.matrix_bytes);
        set(RecurrentPiece::conv, conv, format.conv_bytes);
        if (format.conv_backup) set(RecurrentPiece::conv_backup, conv, format.conv_bytes);
        if (rows != 0U) {
            set(RecurrentPiece::replay_qkv, mul(mul(rows, size(shape.conv_channels)), format.replay_bytes), format.replay_bytes);
            set(RecurrentPiece::replay_beta, mul(mul(rows, shape.value_heads), format.replay_bytes), format.replay_bytes);
            set(RecurrentPiece::replay_gate, mul(mul(rows, shape.value_heads), format.replay_bytes), format.replay_bytes);
        }
        for (std::size_t p = 0; p < kRecurrentPieces; ++p) {
            if (layer_bytes_[p] == 0U || layers_ == 0U) {
                layer_bytes_[p] = 0;
                continue;
            }
            const std::size_t lb = layer_bytes_[p];
            if (placement == SlotPlacement::slot_major) {
                layer_stride_[p] = lb;
                const std::size_t span = mul(lb, layers_);
                slot_stride_[p] = round_up(span);
                bytes_[p] = add(mul(slot_stride_[p], std::size_t{slots} - 1U), span);
            } else {
                slot_stride_[p] = lb;
                const std::size_t span = mul(lb, slots);
                layer_stride_[p] = round_up(span);
                bytes_[p] = add(mul(layer_stride_[p], std::size_t{layers_} - 1U), span);
            }
        }
    }

    std::uint32_t slots() const noexcept { return slots_; }
    std::uint32_t layers() const noexcept { return layers_; }
    SlotPlacement placement() const noexcept { return placement_; }
    bool present(RecurrentPiece p) const noexcept { return layer_bytes_[at(p)] != 0U; }
    std::size_t elem_bytes(RecurrentPiece p) const noexcept { return elem_[at(p)]; }
    // One slot, one layer.
    std::size_t layer_bytes(RecurrentPiece p) const noexcept { return layer_bytes_[at(p)]; }
    // One slot, every layer: the span a reset or a backup copy of one slot touches (contiguous in slot_major only).
    std::size_t slot_bytes(RecurrentPiece p) const noexcept { return layer_bytes_[at(p)] * layers_; }
    // Bytes between (slot s, layer l) and (slot s + 1, layer l) / (slot s, layer l + 1).
    std::size_t slot_stride(RecurrentPiece p) const noexcept { return slot_stride_[at(p)]; }
    std::size_t layer_stride(RecurrentPiece p) const noexcept { return layer_stride_[at(p)]; }
    // The same strides in elements (the unit a kernel's slot table carries).
    std::size_t slot_stride_elems(RecurrentPiece p) const noexcept { return present(p) ? slot_stride(p) / elem_bytes(p) : 0U; }
    // Allocation holding every slot and layer of the piece (0 = the piece is absent).
    std::size_t bytes(RecurrentPiece p) const noexcept { return bytes_[at(p)]; }
    std::size_t offset(RecurrentPiece p, std::uint32_t slot, std::uint32_t layer) const {
        if (!present(p)) throw std::logic_error("recurrent slot layout: the piece is absent");
        if (slot >= slots_ || layer >= layers_) throw std::out_of_range("recurrent slot layout: slot / layer out of range");
        return slot_stride(p) * slot + layer_stride(p) * layer;
    }
    template <class T> T* element(T* base, RecurrentPiece p, std::uint32_t slot, std::uint32_t layer) const {
        if (sizeof(T) != elem_bytes(p)) throw std::logic_error("recurrent slot layout: element type differs from the format");
        if (base == nullptr) throw std::logic_error("recurrent slot layout: no buffer for a present piece");
        return base + offset(p, slot, layer) / sizeof(T);
    }

private:
    static std::size_t at(RecurrentPiece p) noexcept { return static_cast<std::size_t>(p); }
    static std::size_t size(std::uint64_t v) {
        if (v > std::numeric_limits<std::size_t>::max()) throw std::length_error("recurrent slot layout: extent overflow");
        return static_cast<std::size_t>(v);
    }
    static std::size_t mul(std::size_t a, std::size_t b) {
        if (a != 0U && b > std::numeric_limits<std::size_t>::max() / a)
            throw std::length_error("recurrent slot layout: extent overflow");
        return a * b;
    }
    static std::size_t add(std::size_t a, std::size_t b) {
        if (b > std::numeric_limits<std::size_t>::max() - a) throw std::length_error("recurrent slot layout: extent overflow");
        return a + b;
    }
    static std::size_t round_up(std::size_t v) { return mul((add(v, kAlign - 1U)) / kAlign, kAlign); }
    void set(RecurrentPiece p, std::size_t layer_bytes, std::uint32_t elem) {
        layer_bytes_[at(p)] = layer_bytes;
        elem_[at(p)] = elem;
    }

    std::uint32_t slots_ = 0, layers_ = 0;
    SlotPlacement placement_ = SlotPlacement::slot_major;
    std::array<std::size_t, kRecurrentPieces> layer_bytes_{}, slot_stride_{}, layer_stride_{}, bytes_{}, elem_{};
};

// The pieces of one slot (slot_major placement), typed: matrix M, conv C, replay R. Absent pieces are null.
template <class M, class C, class R> struct RecurrentLane {
    M *matrix = nullptr, *matrix_spare = nullptr;
    C *conv = nullptr, *conv_backup = nullptr;
    R *replay_qkv = nullptr, *replay_beta = nullptr, *replay_gate = nullptr;
};

using RecurrentBases = std::array<void*, kRecurrentPieces>;

template <class M, class C, class R>
RecurrentLane<M, C, R> recurrent_lane(const RecurrentSlotLayout& layout, const RecurrentBases& base, std::uint32_t slot) {
    if (layout.placement() != SlotPlacement::slot_major) throw std::logic_error("recurrent_lane: needs slot_major placement");
    RecurrentLane<M, C, R> lane;
    if (layout.layers() == 0U) return lane;
    const auto pick = [&](auto* type_tag, RecurrentPiece p) -> decltype(type_tag) {
        using T = std::remove_pointer_t<decltype(type_tag)>;
        if (!layout.present(p)) return nullptr;
        return layout.element(static_cast<T*>(base[static_cast<std::size_t>(p)]), p, slot, 0U);
    };
    lane.matrix = pick(static_cast<M*>(nullptr), RecurrentPiece::matrix);
    lane.matrix_spare = pick(static_cast<M*>(nullptr), RecurrentPiece::matrix_spare);
    lane.conv = pick(static_cast<C*>(nullptr), RecurrentPiece::conv);
    lane.conv_backup = pick(static_cast<C*>(nullptr), RecurrentPiece::conv_backup);
    lane.replay_qkv = pick(static_cast<R*>(nullptr), RecurrentPiece::replay_qkv);
    lane.replay_beta = pick(static_cast<R*>(nullptr), RecurrentPiece::replay_beta);
    lane.replay_gate = pick(static_cast<R*>(nullptr), RecurrentPiece::replay_gate);
    return lane;
}

}  // namespace strix::session
