#pragma once

// Device epoch descriptor: the per-step operands of one decode epoch at a fixed device address.
//
// An execution owner allocates DeviceEpochPacket[2] once (DeviceEpochPair). Epoch t reads slot t & 1, so a
// program captured for one slot and one width bucket replays without patching a kernel argument: every row
// operand (lane, position, input token, parent row) and every epoch selector (recurrent bank parity, head
// shortlist mode, output ring cursor) is device data behind a constant pointer. The other slot is free for
// the next epoch's inputs while this one executes, which is what lets the host queue epoch t + 1 before it
// has read epoch t (strix/serve/spec_lagged_commit.hpp).
//
// Ownership inside a slot. A slot has two sections and each has exactly one writer:
//   - the input section (header and row tables, bytes [0, kDeviceEpochDeviceSectionOffset)) is written by the
//     host only, before the slot's epoch is queued. No kernel stores into it, of this slot or of the other;
//   - the device section (completion record and carry) is written only by the slot's own epoch. After
//     init_device_epoch_pair the host never stores into it. The host may read the record of epoch t - 1 while
//     epoch t runs; it must read it before epoch t + 1 (same slot) is queued.
// The two sections share no 128-byte line, so a host input write and a device store never meet on one line.
//
// Device inputs (continuation). The host may queue epoch t + 1 while epoch t is in flight; it then does not
// know what epoch t keeps, so it writes kDeviceEpochDeviceInput placeholders under device_epoch_device_inputs.
// The values come from the carry: the accept of epoch t stores the resolved rows of the next epoch (token ids,
// positions, output ring cursor) into the carry of its OWN slot t & 1, and the first stage of epoch t + 1
// reads them from there (device_epoch_resolved_row). The accept never stores into the other slot, so the
// host's placeholder write of slot (t + 1) & 1 and the device's carry write of slot t & 1 are unordered and
// both survive, whichever lands first. A carry is overwritten only by epoch t + 2, which the stream orders
// after epoch t + 1. An epoch with device inputs that finds no carry for it (device_epoch_carry_error: the
// epoch before it stopped or prepared nothing) is a row-less epoch: it executes no row and accepts nothing.
//
// Recurrent bank. Every epoch that completes with status 0 reads bank header.gdn_bank_parity and leaves the
// committed recurrent state in the OTHER bank; its completion reports gdn_bank_parity == header ^ 1. There is
// no exception for an epoch that keeps nothing: a row-less epoch, and an epoch whose rows were all rejected,
// is a zero-row commit that stores the state it read, unchanged, into the other bank (and stores its record
// and its carry header like any epoch). The host therefore flips the parity once per launched epoch whatever
// the epoch kept, and the bank an epoch read is never written by that epoch: it still holds the state before
// it, until the next epoch overwrites it. A program that left the other bank untouched on a row-less epoch
// would hand the next epoch the state of two epochs earlier with a completion that still passes
// device_epoch_completion_error, so the copy is part of the contract, not an optimisation to drop.
//
// Completion visibility. The record's fields are stored by the epoch's accept; `sequence` is stored alone by
// the epoch's terminal dispatch, which the stream orders after the dispatch that stored the other fields, so
// those are released before the sequence can be observed. The host reads through
// read_device_epoch_completion (acquire load of the sequence, copy, confirming reload), never through a
// plain load in a polling loop. The probe is an optimisation over the epoch's stream fence, never a
// replacement for it: a host that needs the epoch waits on its fence; a visible sequence only lets it skip
// that wait.
//
// Memory. The pair is one allocation the host and the device both address coherently: device-mapped pinned
// host memory (the class of the pinned reply slots of the lagged commit), which the owner zeroes with
// init_device_epoch_pair before epoch 0. Pageable host memory behind an upload does not qualify (the programs
// read a fixed address), nor does device-only memory (the host could not probe the completion).
//
// parent_row makes the row set a forest: a row's parent is an earlier row of the same lane at position - 1,
// so a verify tree and a linear window use one descriptor. Rows beyond active_rows up to the bucket width
// are padding and carry kDeviceEpochNoLane.
//
// Backend-neutral: the layout is plain data for HIP and CUDA kernels, the helpers are host code.

#include "strix/exec/descriptor.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <type_traits>

namespace strix::exec {

inline constexpr char kDeviceEpochLayoutId[] = "strix.exec.device_epoch.v1";
// Rows a packet's tables hold. The widest v1 program is 32 rows (kDeviceEpochWidths), so rows 32..63 of every
// table are unreachable today; the tables are sized for a 64-row program so that adding one keeps the layout.
inline constexpr std::uint32_t kDeviceEpochMaxRows = 64U;
inline constexpr std::uint32_t kDeviceEpochSlots = 2U;
inline constexpr std::size_t kDeviceEpochAlignment = 128U;
inline constexpr std::uint8_t kDeviceEpochNoParent = 0xffU;
inline constexpr std::uint32_t kDeviceEpochNoLane = 0xffffffffU;
// An input the device resolves from the carry of the epoch before this one (serve::kLagPlaceholderId).
inline constexpr std::uint32_t kDeviceEpochDeviceInput = 0xffffffffU;
inline constexpr std::uint32_t kDeviceEpochFullVocabulary = 0U;  // shortlist_mode: the full head

// Program widths a captured epoch graph exists for. A row count runs in the smallest bucket that holds it.
inline constexpr std::array<std::uint32_t, 8> kDeviceEpochWidths{1U, 2U, 4U, 8U, 12U, 16U, 24U, 32U};
inline constexpr std::uint32_t kDeviceEpochWidthCount = static_cast<std::uint32_t>(kDeviceEpochWidths.size());

enum DeviceEpochFlag : std::uint32_t {
    // This epoch continues the one before it. A row whose input token is kDeviceEpochDeviceInput takes its
    // token id AND its position from the previous epoch's carry (other slot), and the epoch's output ring
    // cursor is the carry's. What the host wrote in positions[] for such a row and in header.output_ring_seq
    // is then only its bound (the highest position the row can have, the cursor of the last epoch it read):
    // range checks and the plan band read it, no kernel may use it as the row's position or cursor.
    device_epoch_device_inputs = 1U << 0U,
};

// Written by the slot's epoch when all of its work is done. `sequence` is stored alone, by the terminal
// dispatch, after every other field of the record and of the carry is released (see the file comment).
struct DeviceEpochCompletion {
    std::uint64_t sequence;         // epoch + 1 of the epoch that completed in this slot; 0 = none yet
    std::uint64_t output_ring_seq;  // output ring cursor after this epoch
    std::uint64_t stop_rows;        // bit r: the r-th row this epoch committed (ring entry cursor + r) is a stop id
    std::uint32_t status;           // 0 = valid; otherwise the program's device status bits
    std::uint32_t active_rows;      // header.active_rows of this epoch, also when it executed none (row-less)
    std::uint32_t accepted_rows;    // rows kept (committed) over all lanes
    std::uint32_t next_active_rows; // rows this epoch resolved in its carry; 0 = no continuation
    std::uint32_t next_width;       // bucket of next_active_rows; 0 with no continuation
    // Recurrent bank that holds the committed state after this epoch: always header.gdn_bank_parity ^ 1,
    // also for a zero-row commit (see "Recurrent bank" in the file comment).
    std::uint32_t gdn_bank_parity;
    std::uint64_t reserved[2];
};

// Inputs the slot's epoch resolved for the epoch after it. Written only by the slot's own accept, read only by
// the first stage of the next epoch (the other slot's program) and, after the completion, by the host. Every
// epoch stores the header (sequence, cursor, rows), also when it prepares nothing (rows == 0).
struct DeviceEpochCarry {
    std::uint64_t sequence;         // epoch + 1 of the epoch that wrote this carry: the epoch it feeds; 0 = none
    std::uint64_t output_ring_seq;  // output ring cursor the next epoch starts from
    std::uint32_t rows;             // rows resolved below; 0 = the epoch prepared no continuation
    std::uint32_t reserved32;
    std::uint64_t reserved[5];
    std::uint64_t positions[kDeviceEpochMaxRows];
    std::uint32_t input_tokens[kDeviceEpochMaxRows];
};

struct DeviceEpochHeader {
    std::uint32_t abi;              // kDeviceEpochAbi
    std::uint32_t active_rows;      // 1..width
    std::uint32_t width;            // a member of kDeviceEpochWidths
    std::uint32_t gdn_bank_parity;  // recurrent bank this epoch reads (0 or 1); it always commits into the other
    std::uint32_t shortlist_mode;   // head policy id; kDeviceEpochFullVocabulary = full head
    std::uint32_t flags;            // DeviceEpochFlag
    std::uint64_t epoch;            // epoch number; epoch & 1 is this slot
    std::uint64_t output_ring_seq;  // output ring cursor before this epoch
    std::uint64_t reserved[3];
};

struct alignas(kDeviceEpochAlignment) DeviceEpochPacket {
    // Input section: host-written.
    DeviceEpochHeader header;
    std::uint8_t parent_row[kDeviceEpochMaxRows];  // earlier row index or kDeviceEpochNoParent
    std::uint32_t lane_ids[kDeviceEpochMaxRows];
    std::uint64_t positions[kDeviceEpochMaxRows];
    std::uint32_t input_tokens[kDeviceEpochMaxRows];
    // Device section: written by this slot's epoch.
    DeviceEpochCompletion completion;
    DeviceEpochCarry carry;
};

// The double buffer of one execution owner. Epoch t uses slot[t & 1].
struct DeviceEpochPair {
    DeviceEpochPacket slot[kDeviceEpochSlots];
};

// First byte of the device section of a slot.
inline constexpr std::size_t kDeviceEpochDeviceSectionOffset = offsetof(DeviceEpochPacket, completion);

static_assert(std::is_standard_layout_v<DeviceEpochPacket> && std::is_trivial_v<DeviceEpochPacket>);
static_assert(std::is_standard_layout_v<DeviceEpochPair> && std::is_trivial_v<DeviceEpochPair>);
static_assert(sizeof(DeviceEpochHeader) == 64 && sizeof(DeviceEpochCompletion) == 64 && sizeof(DeviceEpochCarry) == 832);
static_assert(alignof(DeviceEpochPacket) == kDeviceEpochAlignment && sizeof(DeviceEpochPacket) == 2048 &&
              sizeof(DeviceEpochPacket) % kDeviceEpochAlignment == 0);
static_assert(sizeof(DeviceEpochPair) == kDeviceEpochSlots * sizeof(DeviceEpochPacket));
static_assert(offsetof(DeviceEpochHeader, abi) == 0 && offsetof(DeviceEpochHeader, active_rows) == 4 &&
              offsetof(DeviceEpochHeader, width) == 8 && offsetof(DeviceEpochHeader, gdn_bank_parity) == 12 &&
              offsetof(DeviceEpochHeader, shortlist_mode) == 16 && offsetof(DeviceEpochHeader, flags) == 20 &&
              offsetof(DeviceEpochHeader, epoch) == 24 && offsetof(DeviceEpochHeader, output_ring_seq) == 32);
static_assert(offsetof(DeviceEpochCompletion, sequence) == 0 && offsetof(DeviceEpochCompletion, output_ring_seq) == 8 &&
              offsetof(DeviceEpochCompletion, stop_rows) == 16 && offsetof(DeviceEpochCompletion, status) == 24 &&
              offsetof(DeviceEpochCompletion, active_rows) == 28 && offsetof(DeviceEpochCompletion, accepted_rows) == 32 &&
              offsetof(DeviceEpochCompletion, next_active_rows) == 36 && offsetof(DeviceEpochCompletion, next_width) == 40 &&
              offsetof(DeviceEpochCompletion, gdn_bank_parity) == 44);
static_assert(offsetof(DeviceEpochCarry, sequence) == 0 && offsetof(DeviceEpochCarry, output_ring_seq) == 8 &&
              offsetof(DeviceEpochCarry, rows) == 16 && offsetof(DeviceEpochCarry, positions) == 64 &&
              offsetof(DeviceEpochCarry, input_tokens) == 576);
static_assert(offsetof(DeviceEpochPacket, header) == 0 && offsetof(DeviceEpochPacket, parent_row) == 64 &&
              offsetof(DeviceEpochPacket, lane_ids) == 128 && offsetof(DeviceEpochPacket, positions) == 384 &&
              offsetof(DeviceEpochPacket, input_tokens) == 896 && offsetof(DeviceEpochPacket, completion) == 1152 &&
              offsetof(DeviceEpochPacket, carry) == 1216);
// The input section ends and the device section starts on a 128-byte line: the header and every host table
// share no line with the completion record or the carry, so a kernel's header or table read is never on a
// line the epoch's own stores dirty, and a host write is never on a line a kernel stores into.
static_assert(kDeviceEpochDeviceSectionOffset % kDeviceEpochAlignment == 0 &&
              offsetof(DeviceEpochPacket, input_tokens) + sizeof(DeviceEpochPacket::input_tokens) ==
                  kDeviceEpochDeviceSectionOffset &&
              offsetof(DeviceEpochPacket, lane_ids) % kDeviceEpochAlignment == 0 &&
              offsetof(DeviceEpochPacket, positions) % kDeviceEpochAlignment == 0 &&
              offsetof(DeviceEpochPacket, input_tokens) % kDeviceEpochAlignment == 0 &&
              (offsetof(DeviceEpochPacket, carry) + offsetof(DeviceEpochCarry, positions)) % kDeviceEpochAlignment == 0 &&
              (offsetof(DeviceEpochPacket, carry) + offsetof(DeviceEpochCarry, input_tokens)) % kDeviceEpochAlignment == 0);
static_assert(kDeviceEpochWidths.back() <= kDeviceEpochMaxRows && kDeviceEpochMaxRows <= 64U);

namespace device_epoch_detail {
constexpr std::uint64_t fnv(std::uint64_t hash, std::uint64_t value) noexcept {
    for (unsigned shift = 0; shift < 64U; shift += 8U) {
        hash ^= (value >> shift) & 0xffU;
        hash *= 1099511628211ULL;
    }
    return hash;
}
constexpr std::uint32_t abi() noexcept {
    std::uint64_t hash = 14695981039346656037ULL;
    for (const char c : kDeviceEpochLayoutId) hash = fnv(hash, static_cast<unsigned char>(c));
    // Every field offset a program reads or writes: a reorder inside any struct changes the value.
    for (const std::uint64_t value :
         {std::uint64_t{sizeof(DeviceEpochPacket)}, std::uint64_t{alignof(DeviceEpochPacket)},
          std::uint64_t{offsetof(DeviceEpochPacket, header)}, std::uint64_t{offsetof(DeviceEpochPacket, parent_row)},
          std::uint64_t{offsetof(DeviceEpochPacket, lane_ids)}, std::uint64_t{offsetof(DeviceEpochPacket, positions)},
          std::uint64_t{offsetof(DeviceEpochPacket, input_tokens)}, std::uint64_t{offsetof(DeviceEpochPacket, completion)},
          std::uint64_t{offsetof(DeviceEpochPacket, carry)}, std::uint64_t{kDeviceEpochMaxRows},
          std::uint64_t{sizeof(DeviceEpochHeader)}, std::uint64_t{offsetof(DeviceEpochHeader, abi)},
          std::uint64_t{offsetof(DeviceEpochHeader, active_rows)}, std::uint64_t{offsetof(DeviceEpochHeader, width)},
          std::uint64_t{offsetof(DeviceEpochHeader, gdn_bank_parity)},
          std::uint64_t{offsetof(DeviceEpochHeader, shortlist_mode)}, std::uint64_t{offsetof(DeviceEpochHeader, flags)},
          std::uint64_t{offsetof(DeviceEpochHeader, epoch)}, std::uint64_t{offsetof(DeviceEpochHeader, output_ring_seq)},
          std::uint64_t{sizeof(DeviceEpochCompletion)}, std::uint64_t{offsetof(DeviceEpochCompletion, sequence)},
          std::uint64_t{offsetof(DeviceEpochCompletion, output_ring_seq)},
          std::uint64_t{offsetof(DeviceEpochCompletion, stop_rows)}, std::uint64_t{offsetof(DeviceEpochCompletion, status)},
          std::uint64_t{offsetof(DeviceEpochCompletion, active_rows)},
          std::uint64_t{offsetof(DeviceEpochCompletion, accepted_rows)},
          std::uint64_t{offsetof(DeviceEpochCompletion, next_active_rows)},
          std::uint64_t{offsetof(DeviceEpochCompletion, next_width)},
          std::uint64_t{offsetof(DeviceEpochCompletion, gdn_bank_parity)},
          std::uint64_t{sizeof(DeviceEpochCarry)}, std::uint64_t{offsetof(DeviceEpochCarry, sequence)},
          std::uint64_t{offsetof(DeviceEpochCarry, output_ring_seq)}, std::uint64_t{offsetof(DeviceEpochCarry, rows)},
          std::uint64_t{offsetof(DeviceEpochCarry, positions)}, std::uint64_t{offsetof(DeviceEpochCarry, input_tokens)}})
        hash = fnv(hash, value);
    for (const auto width : kDeviceEpochWidths) hash = fnv(hash, width);
    const auto folded = static_cast<std::uint32_t>(hash ^ (hash >> 32U));
    return folded ? folded : 1U;
}
}  // namespace device_epoch_detail

// Captured programs and the packets they read must agree on this value.
inline constexpr std::uint32_t kDeviceEpochAbi = device_epoch_detail::abi();

[[nodiscard]] constexpr std::uint32_t device_epoch_slot(std::uint64_t epoch) noexcept {
    return static_cast<std::uint32_t>(epoch & 1U);
}

// Index into kDeviceEpochWidths of the smallest bucket that holds `rows`; kDeviceEpochWidthCount if none.
[[nodiscard]] constexpr std::uint32_t device_epoch_width_index(std::uint32_t rows) noexcept {
    if (rows == 0U) return kDeviceEpochWidthCount;
    for (std::uint32_t i = 0; i < kDeviceEpochWidthCount; ++i)
        if (rows <= kDeviceEpochWidths[i]) return i;
    return kDeviceEpochWidthCount;
}

// Program width of `rows` active rows; 0 when no bucket holds them (the caller keeps its eager path).
[[nodiscard]] constexpr std::uint32_t device_epoch_width(std::uint32_t rows) noexcept {
    const auto index = device_epoch_width_index(rows);
    return index < kDeviceEpochWidthCount ? kDeviceEpochWidths[index] : 0U;
}

[[nodiscard]] constexpr bool device_epoch_is_width(std::uint32_t width) noexcept {
    return width != 0U && device_epoch_width(width) == width;
}

// One captured epoch program. The slot is part of the key because the packet address is baked into the
// program; the bank parity and the shortlist mode are packet data and select nothing on the host.
struct DeviceEpochGraphKey {
    std::uint64_t execution_identity = 0;
    std::uint32_t abi = 0;
    std::uint32_t width = 0;
    std::uint32_t slot = 0;
    friend constexpr bool operator==(const DeviceEpochGraphKey&, const DeviceEpochGraphKey&) = default;
    [[nodiscard]] constexpr bool valid() const noexcept {
        return execution_identity != 0U && abi == kDeviceEpochAbi && device_epoch_is_width(width) &&
               slot < kDeviceEpochSlots;
    }
    // Dense index of a valid key among the programs of one execution: [0, kDeviceEpochGraphs). An invalid key
    // (no bucket for the rows, foreign ABI, no identity) returns kDeviceEpochGraphs, one past the last
    // program, never the index of another slot's program.
    [[nodiscard]] constexpr std::uint32_t index() const noexcept;
};
inline constexpr std::uint32_t kDeviceEpochGraphs = kDeviceEpochSlots * kDeviceEpochWidthCount;
constexpr std::uint32_t DeviceEpochGraphKey::index() const noexcept {
    return valid() ? slot * kDeviceEpochWidthCount + device_epoch_width_index(width) : kDeviceEpochGraphs;
}

// Key of the program that runs `rows` active rows in epoch `epoch`; invalid when no bucket holds the rows.
[[nodiscard]] constexpr DeviceEpochGraphKey select_device_epoch_graph(
    std::uint64_t execution_identity, std::uint64_t epoch, std::uint32_t rows) noexcept {
    return {execution_identity, kDeviceEpochAbi, device_epoch_width(rows), device_epoch_slot(epoch)};
}

[[nodiscard]] constexpr DeviceEpochGraphKey device_epoch_graph_key(
    std::uint64_t execution_identity, const DeviceEpochPacket& packet) noexcept {
    return {execution_identity, packet.header.abi, packet.header.width, device_epoch_slot(packet.header.epoch)};
}

// Byte offsets of one row's operands inside the pair, for binding a kernel pointer argument to a slot.
[[nodiscard]] constexpr std::size_t device_epoch_token_offset(std::uint32_t slot, std::uint32_t row) noexcept {
    return slot * sizeof(DeviceEpochPacket) + offsetof(DeviceEpochPacket, input_tokens) + row * sizeof(std::uint32_t);
}
[[nodiscard]] constexpr std::size_t device_epoch_position_offset(std::uint32_t slot, std::uint32_t row) noexcept {
    return slot * sizeof(DeviceEpochPacket) + offsetof(DeviceEpochPacket, positions) + row * sizeof(std::uint64_t);
}
[[nodiscard]] constexpr std::size_t device_epoch_completion_offset(std::uint32_t slot) noexcept {
    return slot * sizeof(DeviceEpochPacket) + offsetof(DeviceEpochPacket, completion);
}
[[nodiscard]] constexpr std::size_t device_epoch_carry_offset(std::uint32_t slot) noexcept {
    return slot * sizeof(DeviceEpochPacket) + offsetof(DeviceEpochPacket, carry);
}

// Zero both slots. Required once before epoch 0 and before a pair is reused by another owner: "no completion
// yet" and "no carry" are the zero sequences, and nothing else establishes them. The only host store into the
// device sections; call it with no epoch queued.
inline void init_device_epoch_pair(DeviceEpochPair& pair) noexcept {
    std::memset(static_cast<void*>(&pair), 0, sizeof(DeviceEpochPair));
}

// Row operands of one epoch as the host states them. parents may be empty (every row is a root).
struct DeviceEpochRows {
    std::span<const std::uint32_t> lane_ids;
    std::span<const std::uint64_t> positions;
    std::span<const std::uint32_t> input_tokens;
    std::span<const std::uint8_t> parents;
};

struct DeviceEpochSelectors {
    std::uint32_t gdn_bank_parity = 0;
    std::uint32_t shortlist_mode = kDeviceEpochFullVocabulary;
    std::uint32_t flags = 0;
    std::uint64_t output_ring_seq = 0;
};

struct DeviceEpochLimits {
    std::uint32_t lanes = 0;            // exclusive lane id bound
    std::uint32_t vocabulary = 0;       // exclusive token id bound
    std::uint64_t context_tokens = 0;   // exclusive position bound
};

// nullptr when the packet is a well-formed input of its slot; otherwise the first violated rule.
[[nodiscard]] constexpr const char* device_epoch_packet_error(const DeviceEpochPacket& packet,
                                                              const DeviceEpochLimits& limits) noexcept {
    const auto& h = packet.header;
    if (h.abi != kDeviceEpochAbi) return "device epoch packet ABI differs";
    if (!device_epoch_is_width(h.width)) return "device epoch width is not a program bucket";
    if (h.active_rows == 0U || h.active_rows > h.width) return "device epoch active rows exceed the width";
    if (device_epoch_width(h.active_rows) != h.width) return "device epoch width is not the smallest bucket";
    if (h.gdn_bank_parity > 1U) return "device epoch bank parity is not 0 or 1";
    if ((h.flags & ~static_cast<std::uint32_t>(device_epoch_device_inputs)) != 0U) return "device epoch flags are unknown";
    const bool device_inputs = (h.flags & device_epoch_device_inputs) != 0U;
    for (std::uint32_t r = 0; r < h.active_rows; ++r) {
        if (packet.lane_ids[r] >= limits.lanes) return "device epoch lane id is out of range";
        if (packet.positions[r] >= limits.context_tokens) return "device epoch position is out of range";
        const auto token = packet.input_tokens[r];
        if (token >= limits.vocabulary && !(device_inputs && token == kDeviceEpochDeviceInput))
            return "device epoch input token is out of range";
        const auto parent = packet.parent_row[r];
        if (parent == kDeviceEpochNoParent) {
            for (std::uint32_t e = 0; e < r; ++e)
                if (packet.lane_ids[e] == packet.lane_ids[r] && packet.parent_row[e] == kDeviceEpochNoParent)
                    return "device epoch lane has two root rows";
            continue;
        }
        if (parent >= r) return "device epoch parent is not an earlier row";
        if (packet.lane_ids[parent] != packet.lane_ids[r]) return "device epoch parent belongs to another lane";
        if (packet.positions[parent] + 1U != packet.positions[r]) return "device epoch row does not follow its parent";
    }
    for (std::uint32_t r = h.active_rows; r < kDeviceEpochMaxRows; ++r)
        if (packet.lane_ids[r] != kDeviceEpochNoLane || packet.parent_row[r] != kDeviceEpochNoParent)
            return "device epoch padding row is not inert";
    return nullptr;
}

// Visible in-epoch rows of `row`: itself and its ancestors, one bit per row (the tree attention mask).
[[nodiscard]] constexpr std::uint64_t device_epoch_ancestors(const DeviceEpochPacket& packet, std::uint32_t row) noexcept {
    std::uint64_t mask = 0;
    for (std::uint32_t steps = 0;
         row < packet.header.active_rows && row < kDeviceEpochMaxRows && steps < kDeviceEpochMaxRows; ++steps) {
        mask |= std::uint64_t{1} << row;
        const auto parent = packet.parent_row[row];
        if (parent == kDeviceEpochNoParent || parent >= row) break;
        row = parent;
    }
    return mask;
}

// Depth of the deepest row below each lane's root plus one: the rows one lane can commit this epoch.
[[nodiscard]] constexpr std::uint32_t device_epoch_depth(const DeviceEpochPacket& packet) noexcept {
    std::uint32_t deepest = 0;
    for (std::uint32_t r = 0; r < packet.header.active_rows && r < kDeviceEpochMaxRows; ++r) {
        std::uint32_t depth = 0;
        for (auto mask = device_epoch_ancestors(packet, r); mask != 0U; mask &= mask - 1U) ++depth;
        if (depth > deepest) deepest = depth;
    }
    return deepest;
}

// Write the input section of `packet` for `epoch`. The device section (completion record and carry) is left
// alone: it belongs to the epoch that last ran in this slot until the new epoch completes. Returns the error of
// device_epoch_packet_error (the packet is then unspecified and must not be launched), or nullptr.
[[nodiscard]] constexpr const char* write_device_epoch_packet(DeviceEpochPacket& packet, std::uint64_t epoch,
    const DeviceEpochRows& rows, const DeviceEpochSelectors& selectors, const DeviceEpochLimits& limits) noexcept {
    const auto count = rows.lane_ids.size();
    if (count == 0U || count > kDeviceEpochMaxRows || rows.positions.size() != count ||
        rows.input_tokens.size() != count || (!rows.parents.empty() && rows.parents.size() != count))
        return "device epoch row tables disagree";
    const auto active = static_cast<std::uint32_t>(count);
    const auto width = device_epoch_width(active);
    if (width == 0U) return "device epoch rows exceed the widest program";
    packet.header = DeviceEpochHeader{kDeviceEpochAbi, active, width, selectors.gdn_bank_parity,
        selectors.shortlist_mode, selectors.flags, epoch, selectors.output_ring_seq, {0U, 0U, 0U}};
    for (std::uint32_t r = 0; r < kDeviceEpochMaxRows; ++r) {
        const bool live = r < active;
        packet.lane_ids[r] = live ? rows.lane_ids[r] : kDeviceEpochNoLane;
        packet.positions[r] = live ? rows.positions[r] : 0U;
        packet.input_tokens[r] = live ? rows.input_tokens[r] : 0U;
        packet.parent_row[r] = live && !rows.parents.empty() ? rows.parents[r] : kDeviceEpochNoParent;
    }
    return device_epoch_packet_error(packet, limits);
}

// The same rows as a step block states them (strix/exec/descriptor.hpp): valid rows in order, the block's
// slot as the lane and its parent row index. A block whose valid rows are not a prefix, or with more rows
// than a packet holds, is refused.
[[nodiscard]] constexpr const char* write_device_epoch_packet(DeviceEpochPacket& packet, std::uint64_t epoch,
    const StepBlock& block, const DeviceEpochSelectors& selectors, const DeviceEpochLimits& limits) noexcept {
    std::uint32_t lanes[kDeviceEpochMaxRows]{};
    std::uint64_t positions[kDeviceEpochMaxRows]{};
    std::uint32_t tokens[kDeviceEpochMaxRows]{};
    std::uint8_t parents[kDeviceEpochMaxRows]{};
    std::uint32_t active = 0;
    for (std::uint32_t r = 0; r < block.h.rows && r < kStepMaxRows; ++r) {
        const auto& row = block.row[r];
        if ((row.flags & step_valid) == 0U) continue;
        if (r != active) return "device epoch step rows are not a valid prefix";
        if (active == kDeviceEpochMaxRows) return "device epoch rows exceed the widest program";
        if (row.parent != kStepNoParent && row.parent >= r) return "device epoch parent is not an earlier row";
        lanes[active] = row.slot;
        positions[active] = row.position;
        tokens[active] = row.token;
        parents[active] = row.parent == kStepNoParent ? kDeviceEpochNoParent : static_cast<std::uint8_t>(row.parent);
        ++active;
    }
    return write_device_epoch_packet(packet, epoch,
        DeviceEpochRows{{lanes, active}, {positions, active}, {tokens, active}, {parents, active}}, selectors, limits);
}

// ---- Carry: the device inputs of a continuation epoch ----

// The carry epoch `epoch` resolves its device inputs from: the device section of the other slot, which the
// epoch before it wrote.
[[nodiscard]] constexpr const DeviceEpochCarry& device_epoch_carry_source(const DeviceEpochPair& pair,
                                                                         std::uint64_t epoch) noexcept {
    return pair.slot[device_epoch_slot(epoch) ^ 1U].carry;
}

// Reference of the store the accept of `epoch` makes into its own slot's carry: the rows it resolved for epoch
// + 1 (`positions` and `input_tokens` of equal length; empty = no continuation) and the ring cursor after it.
[[nodiscard]] constexpr const char* write_device_epoch_carry(DeviceEpochCarry& carry, std::uint64_t epoch,
    std::uint64_t output_ring_seq, std::span<const std::uint64_t> positions,
    std::span<const std::uint32_t> input_tokens) noexcept {
    if (positions.size() != input_tokens.size() || positions.size() > kDeviceEpochMaxRows)
        return "device epoch carry tables disagree";
    const auto rows = static_cast<std::uint32_t>(positions.size());
    if (rows != 0U && device_epoch_width(rows) == 0U) return "device epoch carry rows exceed the widest program";
    carry.output_ring_seq = output_ring_seq;
    carry.rows = rows;
    carry.reserved32 = 0U;
    for (auto& word : carry.reserved) word = 0U;
    for (std::uint32_t r = 0; r < kDeviceEpochMaxRows; ++r) {
        carry.positions[r] = r < rows ? positions[r] : 0U;
        carry.input_tokens[r] = r < rows ? input_tokens[r] : 0U;
    }
    carry.sequence = epoch + 1U;
    return nullptr;
}

// nullptr when `carry` holds the device inputs of the epoch `h` describes; otherwise why that epoch must
// execute no row (it then completes with accepted_rows == 0, no continuation and, like every epoch, the
// state it read committed unchanged into the other bank).
[[nodiscard]] constexpr const char* device_epoch_carry_error(const DeviceEpochHeader& h,
                                                             const DeviceEpochCarry& carry) noexcept {
    if ((h.flags & device_epoch_device_inputs) == 0U) return "device epoch takes no device inputs";
    if (h.epoch == 0U) return "the first device epoch has no carry";
    if (carry.sequence != h.epoch) return "device epoch carry belongs to another epoch";
    if (carry.rows == 0U) return "device epoch carry holds no continuation";
    if (carry.rows != h.active_rows) return "device epoch carry row count differs";
    return nullptr;
}

struct DeviceEpochResolvedRow {
    std::uint32_t input_token = 0;
    std::uint64_t position = 0;
};

// The operands row `row` of `packet` executes with (row < active_rows): the host's own for a host-stated row;
// the carry's token id and position for a kDeviceEpochDeviceInput row of a continuation epoch. `carry` is
// device_epoch_carry_source of the packet's epoch and passed device_epoch_carry_error.
[[nodiscard]] constexpr DeviceEpochResolvedRow device_epoch_resolved_row(const DeviceEpochPacket& packet,
    const DeviceEpochCarry& carry, std::uint32_t row) noexcept {
    const bool placeholder = (packet.header.flags & device_epoch_device_inputs) != 0U &&
                             packet.input_tokens[row] == kDeviceEpochDeviceInput;
    return placeholder ? DeviceEpochResolvedRow{carry.input_tokens[row], carry.positions[row]}
                       : DeviceEpochResolvedRow{packet.input_tokens[row], packet.positions[row]};
}

// Output ring cursor the epoch starts from: the carry's for a continuation epoch (the header then states the
// host's bound), the header's otherwise.
[[nodiscard]] constexpr std::uint64_t device_epoch_resolved_ring(const DeviceEpochPacket& packet,
                                                                 const DeviceEpochCarry& carry) noexcept {
    return (packet.header.flags & device_epoch_device_inputs) != 0U ? carry.output_ring_seq
                                                                    : packet.header.output_ring_seq;
}

// ---- Completion ----

// True when `record`, a host copy made by read_device_epoch_completion, is the completion of `epoch`.
[[nodiscard]] constexpr bool device_epoch_completed(const DeviceEpochCompletion& record, std::uint64_t epoch) noexcept {
    return record.sequence == epoch + 1U;
}

namespace device_epoch_detail {
// Acquire load of a word the device stores: pairs with the release of the epoch's terminal dispatch, and is a
// load the compiler may not hoist out of a polling loop.
[[nodiscard]] inline std::uint64_t acquire(const std::uint64_t& word) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(&word, __ATOMIC_ACQUIRE);
#else
    return std::atomic_ref<std::uint64_t>(const_cast<std::uint64_t&>(word)).load(std::memory_order_acquire);
#endif
}
}  // namespace device_epoch_detail

// Non-blocking probe: the slot's device section shows the completion of `epoch`. `packet` is the live slot.
[[nodiscard]] inline bool device_epoch_completion_visible(const DeviceEpochPacket& packet, std::uint64_t epoch) noexcept {
    return device_epoch_detail::acquire(packet.completion.sequence) == epoch + 1U;
}

// Host read of the completion of `epoch` from the live slot: acquire load of the sequence, copy of the record
// and of the carry header, and a confirming reload (a later epoch of the slot replaced nothing meanwhile).
// False when the epoch's completion is not visible; `record` and `carry` are then unspecified. The carry
// tables are not copied: the host reads committed ids from the output ring.
[[nodiscard]] inline bool read_device_epoch_completion(const DeviceEpochPacket& packet, std::uint64_t epoch,
                                                       DeviceEpochCompletion& record, DeviceEpochCarry* carry = nullptr) noexcept {
    const auto& live = packet.completion;
    if (device_epoch_detail::acquire(live.sequence) != epoch + 1U) return false;
    record = live;
    if (carry != nullptr) {
        carry->sequence = device_epoch_detail::acquire(packet.carry.sequence);
        carry->output_ring_seq = packet.carry.output_ring_seq;
        carry->rows = packet.carry.rows;
    }
    record.sequence = device_epoch_detail::acquire(live.sequence);
    return record.sequence == epoch + 1U;
}

// nullptr when `record` is a consistent completion of the epoch header `h` describes. For a continuation
// epoch pass the header with output_ring_seq replaced by the cursor the epoch really started from.
[[nodiscard]] constexpr const char* device_epoch_completion_error(const DeviceEpochHeader& h,
                                                                  const DeviceEpochCompletion& record) noexcept {
    if (!device_epoch_completed(record, h.epoch)) return "device epoch completion belongs to another epoch";
    if (record.status != 0U) return "device epoch reported a device status";
    if (record.active_rows != h.active_rows) return "device epoch completion row count differs";
    if (record.accepted_rows > h.active_rows) return "device epoch accepted more rows than it ran";
    if (record.output_ring_seq < h.output_ring_seq ||
        record.output_ring_seq - h.output_ring_seq != record.accepted_rows)
        return "device epoch output ring cursor does not match the accepted rows";
    // A stop bit names a committed row: a stop id predicted by a rejected draft row never ends a lane.
    if (record.accepted_rows < 64U && (record.stop_rows >> record.accepted_rows) != 0U)
        return "device epoch stop row is not a committed row";
    // Every epoch, a zero-row commit included: there is no "state stayed where it was" completion.
    if (record.gdn_bank_parity != (h.gdn_bank_parity ^ 1U)) return "device epoch did not commit into the other bank";
    if (record.next_active_rows == 0U ? record.next_width != 0U
                                      : record.next_width != device_epoch_width(record.next_active_rows))
        return "device epoch continuation width differs from its rows";
    return nullptr;
}

[[nodiscard]] constexpr const char* device_epoch_completion_error(const DeviceEpochPacket& packet,
                                                                  const DeviceEpochCompletion& record) noexcept {
    return device_epoch_completion_error(packet.header, record);
}

// nullptr when the carry an epoch left agrees with its completion record (same epoch, same continuation rows,
// same ring cursor). `carry` needs only its header fields (read_device_epoch_completion).
[[nodiscard]] constexpr const char* device_epoch_carry_completion_error(const DeviceEpochCompletion& record,
                                                                        const DeviceEpochCarry& carry) noexcept {
    if (carry.sequence != record.sequence) return "device epoch carry belongs to another epoch";
    if (carry.rows != record.next_active_rows) return "device epoch carry rows differ from the completion";
    if (carry.output_ring_seq != record.output_ring_seq) return "device epoch carry ring cursor differs from the completion";
    return nullptr;
}

}  // namespace strix::exec
