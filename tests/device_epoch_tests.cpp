// Host contract of the device epoch descriptor (strix/exec/device_epoch.hpp): fixed layout, slot double
// buffering, width buckets and graph keys, row forest validation, the completion record rules, and the carry
// that resolves a continuation epoch's device inputs without a store into the slot the host is writing.
#include "strix/exec/device_epoch.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <set>
#include <string_view>
#include <vector>

namespace {

using namespace strix::exec;

int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL %s\n", what);
    }
}

void expect_error(const char* error, std::string_view fragment, const char* what) {
    const bool ok = error != nullptr && std::string_view(error).find(fragment) != std::string_view::npos;
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL %s (got: %s)\n", what, error ? error : "no error");
    }
}

constexpr DeviceEpochLimits kLimits{8U, 1000U, 4096U};

// Compile-time contract: buckets, slots and keys.
static_assert(device_epoch_width(1) == 1 && device_epoch_width(2) == 2 && device_epoch_width(3) == 4 &&
              device_epoch_width(5) == 8 && device_epoch_width(9) == 12 && device_epoch_width(13) == 16 &&
              device_epoch_width(17) == 24 && device_epoch_width(25) == 32 && device_epoch_width(32) == 32);
static_assert(device_epoch_width(0) == 0 && device_epoch_width(33) == 0 && device_epoch_width(64) == 0);
static_assert(device_epoch_is_width(12) && device_epoch_is_width(24) && !device_epoch_is_width(3) &&
              !device_epoch_is_width(0) && !device_epoch_is_width(64));
static_assert(device_epoch_slot(0) == 0 && device_epoch_slot(1) == 1 && device_epoch_slot(2) == 0 &&
              device_epoch_slot(~std::uint64_t{0}) == 1);
static_assert(kDeviceEpochAbi != 0U && kDeviceEpochGraphs == 16U);
static_assert(select_device_epoch_graph(7U, 5U, 9U) == DeviceEpochGraphKey{7U, kDeviceEpochAbi, 12U, 1U});
static_assert(select_device_epoch_graph(7U, 5U, 9U).valid() && !select_device_epoch_graph(7U, 5U, 40U).valid() &&
              !select_device_epoch_graph(0U, 5U, 9U).valid());
static_assert(device_epoch_token_offset(0, 0) == 896 && device_epoch_position_offset(0, 0) == 384 &&
              device_epoch_token_offset(1, 3) == 2048 + 896 + 12 && device_epoch_position_offset(1, 3) == 2048 + 384 + 24 &&
              device_epoch_completion_offset(1) == 2048 + 1152 && device_epoch_carry_offset(1) == 2048 + 1216);
// An invalid key never indexes a program: not the other slot's (slot 0, no bucket used to alias slot 1 width 1)
// and not one past the table as a valid-looking value.
static_assert(select_device_epoch_graph(7U, 0U, 0U).index() == kDeviceEpochGraphs &&
              select_device_epoch_graph(7U, 0U, 33U).index() == kDeviceEpochGraphs &&
              select_device_epoch_graph(7U, 1U, 65U).index() == kDeviceEpochGraphs &&
              select_device_epoch_graph(0U, 0U, 4U).index() == kDeviceEpochGraphs &&
              select_device_epoch_graph(7U, 1U, 1U).index() == kDeviceEpochWidthCount);
// The host-written input section and the device-written section of a slot share no 128-byte line.
static_assert(kDeviceEpochDeviceSectionOffset == 1152 && kDeviceEpochDeviceSectionOffset % kDeviceEpochAlignment == 0 &&
              offsetof(DeviceEpochPacket, header) + sizeof(DeviceEpochHeader) <= kDeviceEpochDeviceSectionOffset &&
              offsetof(DeviceEpochPacket, input_tokens) + sizeof(DeviceEpochPacket::input_tokens) <= kDeviceEpochDeviceSectionOffset &&
              offsetof(DeviceEpochPacket, parent_row) + sizeof(DeviceEpochPacket::parent_row) <= kDeviceEpochDeviceSectionOffset &&
              offsetof(DeviceEpochPacket, completion) >= kDeviceEpochDeviceSectionOffset &&
              offsetof(DeviceEpochPacket, carry) >= kDeviceEpochDeviceSectionOffset);

void test_layout() {
    // A heap pair keeps the 128-byte alignment and the two slots never share a line.
    const auto pair = std::make_unique<DeviceEpochPair>();
    const auto base = reinterpret_cast<std::uintptr_t>(pair.get());
    expect(base % kDeviceEpochAlignment == 0U, "pair is 128-byte aligned");
    expect(reinterpret_cast<std::uintptr_t>(&pair->slot[1]) - base == sizeof(DeviceEpochPacket), "slot stride");
    expect(reinterpret_cast<std::uintptr_t>(&pair->slot[1].input_tokens[3]) - base == device_epoch_token_offset(1, 3),
           "token operand offset");
    expect(reinterpret_cast<std::uintptr_t>(&pair->slot[1].positions[3]) - base == device_epoch_position_offset(1, 3),
           "position operand offset");
    expect(reinterpret_cast<std::uintptr_t>(&pair->slot[1].completion) - base == device_epoch_completion_offset(1),
           "completion offset");
    expect(reinterpret_cast<std::uintptr_t>(&pair->slot[0].positions[0]) % alignof(std::uint64_t) == 0U,
           "positions are u64 aligned");
}

void test_graph_keys() {
    // Every (slot, bucket) has a distinct dense index; every row count selects the smallest bucket.
    std::set<std::uint32_t> seen;
    for (std::uint64_t epoch = 0; epoch < 2U; ++epoch)
        for (const auto width : kDeviceEpochWidths) {
            const auto key = select_device_epoch_graph(11U, epoch, width);
            expect(key.valid() && key.index() < kDeviceEpochGraphs, "key index in range");
            seen.insert(key.index());
        }
    expect(seen.size() == kDeviceEpochGraphs, "dense key indices are distinct");
    for (std::uint32_t rows = 1; rows <= 32U; ++rows) {
        const auto width = device_epoch_width(rows);
        expect(width >= rows && device_epoch_is_width(width), "bucket holds the rows");
        const auto index = device_epoch_width_index(rows);
        expect(index == 0U || kDeviceEpochWidths[index - 1U] < rows, "bucket is the smallest");
        // Alternating epochs alternate the slot and keep the bucket: two programs per width in steady state.
        expect(select_device_epoch_graph(3U, 10U, rows).index() + kDeviceEpochWidthCount ==
                   select_device_epoch_graph(3U, 11U, rows).index(), "slot alternates the key");
        expect(select_device_epoch_graph(3U, 10U, rows) == select_device_epoch_graph(3U, 12U, rows),
               "same parity replays the same program");
    }
    expect(select_device_epoch_graph(3U, 0U, 4U) != select_device_epoch_graph(4U, 0U, 4U), "execution identity is keyed");
    // Rows without a bucket: the key is invalid on either slot and its index is outside every program table.
    for (const std::uint32_t rows : {0U, 33U, 65U})
        for (std::uint64_t epoch = 0; epoch < 2U; ++epoch) {
            const auto key = select_device_epoch_graph(11U, epoch, rows);
            expect(!key.valid() && key.index() == kDeviceEpochGraphs && !seen.contains(key.index()),
                   "rows without a bucket index no program");
        }
    auto foreign = select_device_epoch_graph(11U, 1U, 4U);
    foreign.abi ^= 1U;
    expect(foreign.index() == kDeviceEpochGraphs, "foreign ABI indexes no program");
    foreign = select_device_epoch_graph(11U, 1U, 4U);
    foreign.slot = 2U;
    expect(foreign.index() == kDeviceEpochGraphs, "slot out of range indexes no program");
}

struct Rows {
    std::vector<std::uint32_t> lanes, tokens;
    std::vector<std::uint64_t> positions;
    std::vector<std::uint8_t> parents;
    [[nodiscard]] DeviceEpochRows view() const { return {lanes, positions, tokens, parents}; }
};

// Lane 2: a root at 100 with two children (a two-leaf tree) and one grandchild; lane 5: a linear window.
Rows tree_rows() {
    Rows r;
    r.lanes = {2U, 2U, 2U, 2U, 5U, 5U, 5U};
    r.positions = {100U, 101U, 101U, 102U, 40U, 41U, 42U};
    r.tokens = {7U, 8U, 9U, 10U, 11U, 12U, 13U};
    r.parents = {kDeviceEpochNoParent, 0U, 0U, 2U, kDeviceEpochNoParent, 4U, 5U};
    return r;
}

void test_write_and_validate() {
    DeviceEpochPacket packet{};
    const auto rows = tree_rows();
    const DeviceEpochSelectors selectors{1U, 3U, 0U, 900U};
    // The device section of the slot's previous epoch (completion record and carry) survives the input write,
    // byte for byte.
    packet.completion.sequence = 41U;
    packet.completion.accepted_rows = 3U;
    const std::uint64_t carried_positions[2]{77U, 78U};
    const std::uint32_t carried_tokens[2]{5U, 6U};
    expect(write_device_epoch_carry(packet.carry, 40U, 33U, carried_positions, carried_tokens) == nullptr, "carry");
    std::vector<unsigned char> device_section(sizeof(DeviceEpochPacket) - kDeviceEpochDeviceSectionOffset);
    const auto* const device_bytes = reinterpret_cast<const unsigned char*>(&packet) + kDeviceEpochDeviceSectionOffset;
    std::memcpy(device_section.data(), device_bytes, device_section.size());
    expect(write_device_epoch_packet(packet, 42U, rows.view(), selectors, kLimits) == nullptr, "tree packet is valid");
    expect(std::memcmp(device_section.data(), device_bytes, device_section.size()) == 0,
           "the host input write stores nothing into the device section");
    expect(packet.header.abi == kDeviceEpochAbi && packet.header.active_rows == 7U && packet.header.width == 8U &&
           packet.header.gdn_bank_parity == 1U && packet.header.shortlist_mode == 3U && packet.header.epoch == 42U &&
           packet.header.output_ring_seq == 900U, "header fields");
    expect(packet.completion.sequence == 41U && packet.completion.accepted_rows == 3U, "completion record untouched");
    expect(device_epoch_graph_key(5U, packet) == select_device_epoch_graph(5U, 42U, 7U), "packet key equals selector");
    for (std::uint32_t r = 7; r < kDeviceEpochMaxRows; ++r)
        expect(packet.lane_ids[r] == kDeviceEpochNoLane && packet.parent_row[r] == kDeviceEpochNoParent &&
               packet.positions[r] == 0U && packet.input_tokens[r] == 0U, "padding rows are inert");

    // Tree visibility: the row and its ancestors only.
    expect(device_epoch_ancestors(packet, 0) == 0b0000001U, "root sees itself");
    expect(device_epoch_ancestors(packet, 1) == 0b0000011U, "first child sees the root");
    expect(device_epoch_ancestors(packet, 3) == 0b0001101U, "grandchild skips its uncle");
    expect(device_epoch_ancestors(packet, 6) == 0b1110000U, "linear lane sees its window");
    expect(device_epoch_ancestors(packet, 7) == 0U, "padding sees nothing");
    expect(device_epoch_depth(packet) == 3U, "deepest path");
    // A malformed header (more rows than the tables hold) never indexes past them.
    auto oversized = packet;
    oversized.header.active_rows = 200U;
    expect(device_epoch_ancestors(oversized, 64U) == 0U && device_epoch_ancestors(oversized, 199U) == 0U &&
           device_epoch_ancestors(oversized, 3U) == 0b0001101U && device_epoch_depth(oversized) == 3U,
           "ancestors stay inside the row tables");

    // Without parents every row is a root, so two rows of one lane are refused and distinct lanes pass.
    Rows flat;
    flat.lanes = {0U, 1U, 2U};
    flat.positions = {5U, 6U, 7U};
    flat.tokens = {1U, 2U, 3U};
    expect(write_device_epoch_packet(packet, 0U, flat.view(), {}, kLimits) == nullptr, "one root per lane");
    expect(packet.header.width == 4U && device_epoch_depth(packet) == 1U, "flat cohort width");
    flat.lanes = {0U, 0U, 2U};
    expect_error(write_device_epoch_packet(packet, 0U, flat.view(), {}, kLimits), "two root rows", "duplicate root");
}

void test_rejections() {
    DeviceEpochPacket packet{};
    const DeviceEpochSelectors selectors{};
    const auto write = [&](const Rows& r, const DeviceEpochSelectors& s = {}) {
        return write_device_epoch_packet(packet, 4U, r.view(), s, kLimits);
    };
    auto rows = tree_rows();
    rows.lanes[1] = 8U;
    expect_error(write(rows), "lane id", "lane bound");
    rows = tree_rows();
    rows.positions[6] = 4096U;
    expect_error(write(rows), "position", "context bound");
    rows = tree_rows();
    rows.tokens[2] = 1000U;
    expect_error(write(rows), "input token", "vocabulary bound");
    rows = tree_rows();
    rows.parents[1] = 1U;
    expect_error(write(rows), "earlier row", "self parent");
    rows = tree_rows();
    rows.parents[5] = 0U;
    expect_error(write(rows), "another lane", "cross-lane parent");
    rows = tree_rows();
    rows.positions[3] = 105U;
    expect_error(write(rows), "follow its parent", "position chain");
    rows = tree_rows();
    expect_error(write(rows, {2U, 0U, 0U, 0U}), "bank parity", "parity range");
    expect_error(write(rows, {0U, 0U, 2U, 0U}), "flags", "unknown flag");
    rows.positions.pop_back();
    expect_error(write(rows), "tables disagree", "ragged tables");
    Rows wide;
    wide.lanes.assign(33U, 0U);
    wide.positions.assign(33U, 0U);
    wide.tokens.assign(33U, 0U);
    expect_error(write(wide), "widest program", "33 rows have no bucket");
    expect_error(write(Rows{}), "tables disagree", "empty epoch");

    // A device-resolved input needs its flag.
    rows = tree_rows();
    rows.tokens[4] = kDeviceEpochDeviceInput;
    expect_error(write(rows), "input token", "placeholder without flag");
    expect(write(rows, {0U, 0U, device_epoch_device_inputs, 0U}) == nullptr, "placeholder with flag");

    // Tampering after a valid write is caught by the validator alone.
    rows = tree_rows();
    expect(write(rows, selectors) == nullptr, "baseline");
    auto bad = packet;
    bad.header.abi ^= 1U;
    expect_error(device_epoch_packet_error(bad, kLimits), "ABI", "abi mismatch");
    bad = packet;
    bad.header.width = 16U;
    expect_error(device_epoch_packet_error(bad, kLimits), "smallest bucket", "oversized bucket");
    bad = packet;
    bad.header.width = 7U;
    expect_error(device_epoch_packet_error(bad, kLimits), "program bucket", "non-bucket width");
    bad = packet;
    bad.header.active_rows = 0U;
    expect_error(device_epoch_packet_error(bad, kLimits), "active rows", "no rows");
    bad = packet;
    bad.lane_ids[20] = 1U;
    expect_error(device_epoch_packet_error(bad, kLimits), "padding", "live padding");
}

void test_step_block_interop() {
    // The same forest through a step block gives the same packet bytes as the direct row tables.
    const auto rows = tree_rows();
    const auto block = std::make_unique<StepBlock>();
    std::memset(block.get(), 0, sizeof(StepBlock));
    block->h.rows = 8U;
    for (std::uint32_t r = 0; r < 7U; ++r) {
        auto& row = block->row[r];
        row.token = rows.tokens[r];
        row.position = static_cast<std::uint32_t>(rows.positions[r]);
        row.slot = rows.lanes[r];
        row.parent = rows.parents[r] == kDeviceEpochNoParent ? kStepNoParent : rows.parents[r];
        row.flags = step_valid;
    }
    const DeviceEpochSelectors selectors{0U, 0U, 0U, 12U};
    DeviceEpochPacket direct{}, from_block{};
    expect(write_device_epoch_packet(direct, 9U, rows.view(), selectors, kLimits) == nullptr, "direct write");
    expect(write_device_epoch_packet(from_block, 9U, *block, selectors, kLimits) == nullptr, "step block write");
    expect(std::memcmp(&direct, &from_block, sizeof(DeviceEpochPacket)) == 0, "step block and row tables agree bytewise");

    block->row[3].flags = 0U;  // a hole before later valid rows
    expect_error(write_device_epoch_packet(from_block, 9U, *block, selectors, kLimits), "valid prefix", "row hole");
    block->row[3].flags = step_valid;
    block->row[2].parent = 5U;
    expect_error(write_device_epoch_packet(from_block, 9U, *block, selectors, kLimits), "earlier row", "forward parent");
}

void test_completion() {
    DeviceEpochPacket packet{};
    const auto rows = tree_rows();
    expect(write_device_epoch_packet(packet, 42U, rows.view(), {1U, 0U, 0U, 900U}, kLimits) == nullptr, "packet");
    DeviceEpochCompletion done{};
    done.sequence = 43U;
    done.output_ring_seq = 905U;
    done.stop_rows = 0b10000U;  // the fifth (last) committed row
    done.active_rows = 7U;
    done.accepted_rows = 5U;
    done.next_active_rows = 9U;
    done.next_width = 12U;
    done.gdn_bank_parity = 0U;
    expect(device_epoch_completed(done, 42U) && !device_epoch_completed(done, 41U) && !device_epoch_completed(done, 43U),
           "sequence names exactly one epoch");
    expect(device_epoch_completion_error(packet, done) == nullptr, "consistent completion");

    auto bad = done;
    bad.sequence = 41U;  // the slot still holds its previous epoch (epoch 40)
    expect_error(device_epoch_completion_error(packet, bad), "another epoch", "stale record");
    bad = done;
    bad.sequence = 0U;
    expect_error(device_epoch_completion_error(packet, bad), "another epoch", "never completed");
    bad = done;
    bad.status = 32U;
    expect_error(device_epoch_completion_error(packet, bad), "device status", "device status");
    bad = done;
    bad.active_rows = 8U;
    expect_error(device_epoch_completion_error(packet, bad), "row count", "row count");
    bad = done;
    bad.accepted_rows = 8U;
    expect_error(device_epoch_completion_error(packet, bad), "accepted more", "accepted bound");
    bad = done;
    bad.output_ring_seq = 906U;
    expect_error(device_epoch_completion_error(packet, bad), "ring cursor", "ring cursor");
    bad = done;
    bad.output_ring_seq = 899U;
    expect_error(device_epoch_completion_error(packet, bad), "ring cursor", "ring cursor went back");
    bad = done;
    bad.stop_rows = std::uint64_t{1} << 7U;
    expect_error(device_epoch_completion_error(packet, bad), "stop row", "inactive stop row");
    // A stop id predicted by a rejected draft row (active, not committed) does not end a lane.
    bad = done;
    bad.stop_rows = std::uint64_t{1} << 5U;
    expect_error(device_epoch_completion_error(packet, bad), "committed row", "stop on a rejected row");
    bad = done;
    bad.accepted_rows = 0U;
    bad.output_ring_seq = 900U;
    bad.stop_rows = 1U;
    expect_error(device_epoch_completion_error(packet, bad), "committed row", "stop without a committed row");
    bad = done;
    bad.gdn_bank_parity = 1U;
    expect_error(device_epoch_completion_error(packet, bad), "other bank", "bank did not flip");
    // A row-less epoch (no carry for it) is a zero-row commit: no row, no continuation, and the state it read
    // stored into the other bank like every epoch. Reporting the bank it read is not a completion.
    auto rowless = done;
    rowless.accepted_rows = 0U;
    rowless.output_ring_seq = 900U;
    rowless.stop_rows = 0U;
    rowless.next_active_rows = 0U;
    rowless.next_width = 0U;
    expect(device_epoch_completion_error(packet, rowless) == nullptr, "zero-row commit into the other bank");
    rowless.gdn_bank_parity = packet.header.gdn_bank_parity;
    expect_error(device_epoch_completion_error(packet, rowless), "other bank", "row-less epoch kept the bank it read");
    bad = done;
    bad.next_width = 16U;
    expect_error(device_epoch_completion_error(packet, bad), "continuation width", "continuation bucket");
    bad = done;
    bad.next_active_rows = 0U;
    expect_error(device_epoch_completion_error(packet, bad), "continuation width", "width without rows");
    bad.next_width = 0U;
    expect(device_epoch_completion_error(packet, bad) == nullptr, "no continuation");

    // The carry an epoch leaves agrees with its record: same epoch, rows and ring cursor.
    DeviceEpochCarry carry{};
    std::uint64_t positions[9]{};
    std::uint32_t tokens[9]{};
    expect(write_device_epoch_carry(carry, 42U, 905U, positions, tokens) == nullptr, "carry of the epoch");
    expect(device_epoch_carry_completion_error(done, carry) == nullptr, "carry agrees with the completion");
    auto other = carry;
    other.sequence = 42U;
    expect_error(device_epoch_carry_completion_error(done, other), "another epoch", "stale carry");
    other = carry;
    other.rows = 8U;
    expect_error(device_epoch_carry_completion_error(done, other), "rows differ", "carry rows");
    other = carry;
    other.output_ring_seq = 904U;
    expect_error(device_epoch_carry_completion_error(done, other), "ring cursor", "carry ring");
    std::uint64_t wide_positions[33]{};
    std::uint32_t wide_tokens[33]{};
    expect_error(write_device_epoch_carry(carry, 42U, 905U, wide_positions, wide_tokens), "widest program", "33-row carry");
    expect_error(write_device_epoch_carry(carry, 42U, 905U, {positions, 3U}, {tokens, 2U}), "tables disagree", "ragged carry");
}

// The host reader of the live slot: nothing is visible in an initialised pair, exactly the slot's current epoch
// is visible after its sequence is stored, and the copy is the record.
void test_completion_visibility() {
    const auto pair = std::make_unique<DeviceEpochPair>();
    std::memset(static_cast<void*>(pair.get()), 0xa5, sizeof(DeviceEpochPair));  // an allocator's leftovers
    init_device_epoch_pair(*pair);
    DeviceEpochCompletion record{};
    DeviceEpochCarry carry{};
    for (std::uint64_t epoch = 0; epoch < 4U; ++epoch)
        expect(!device_epoch_completion_visible(pair->slot[device_epoch_slot(epoch)], epoch) &&
               !read_device_epoch_completion(pair->slot[device_epoch_slot(epoch)], epoch, record),
               "an initialised pair shows no completion");
    expect(pair->slot[0].carry.sequence == 0U && pair->slot[1].carry.sequence == 0U, "an initialised pair holds no carry");
    auto& slot = pair->slot[1];
    // The device stores the record fields and the carry first; until the sequence lands nothing is visible.
    slot.completion.output_ring_seq = 12U;
    slot.completion.active_rows = 4U;
    slot.completion.accepted_rows = 2U;
    slot.completion.next_active_rows = 2U;
    slot.completion.next_width = 2U;
    const std::uint64_t positions[2]{50U, 51U};
    const std::uint32_t tokens[2]{8U, 9U};
    expect(write_device_epoch_carry(slot.carry, 5U, 12U, positions, tokens) == nullptr, "carry");
    expect(!device_epoch_completion_visible(slot, 5U) && !read_device_epoch_completion(slot, 5U, record, &carry),
           "a record without its sequence is not visible");
    slot.completion.sequence = 6U;
    expect(device_epoch_completion_visible(slot, 5U) && !device_epoch_completion_visible(slot, 3U) &&
           !device_epoch_completion_visible(slot, 7U), "the sequence names one epoch");
    expect(read_device_epoch_completion(slot, 5U, record, &carry), "visible completion is read");
    expect(std::memcmp(&record, &slot.completion, sizeof(record)) == 0, "the copy is the record");
    expect(carry.sequence == 6U && carry.rows == 2U && carry.output_ring_seq == 12U &&
           device_epoch_carry_completion_error(record, carry) == nullptr, "the carry header is read with it");
    expect(!read_device_epoch_completion(slot, 3U, record), "the slot's previous epoch is no longer readable");
}

// Continuation inputs. Epoch t stores the rows it resolved for epoch t + 1 into the carry of its own slot; the
// host writes placeholders into the other slot. The two writes are unordered: whichever lands first, epoch
// t + 1 resolves the same operands, because neither store touches the other's bytes.
void test_carry_resolves_device_inputs() {
    const std::uint32_t lanes[3]{1U, 1U, 1U};
    const std::uint64_t bounds[3]{208U, 209U, 210U};  // the host's position bound, not the rows' positions
    const std::uint32_t placeholders[3]{kDeviceEpochDeviceInput, kDeviceEpochDeviceInput, kDeviceEpochDeviceInput};
    const std::uint8_t parents[3]{kDeviceEpochNoParent, 0U, 1U};
    const std::uint64_t resolved_positions[3]{203U, 204U, 205U};
    const std::uint32_t resolved_tokens[3]{611U, 612U, 613U};
    const DeviceEpochSelectors selectors{1U, 0U, device_epoch_device_inputs, 40U};  // ring bound 40
    for (const bool device_first : {true, false}) {
        const auto pair = std::make_unique<DeviceEpochPair>();
        init_device_epoch_pair(*pair);
        const std::uint64_t epoch = 6U;  // slot 0 ran epoch 6; epoch 7 goes to slot 1
        const auto device_accept = [&] {
            expect(write_device_epoch_carry(pair->slot[device_epoch_slot(epoch)].carry, epoch, 43U, resolved_positions,
                       resolved_tokens) == nullptr, "accept stores the carry in its own slot");
        };
        const auto host_prepare = [&] {
            expect(write_device_epoch_packet(pair->slot[device_epoch_slot(epoch + 1U)], epoch + 1U,
                       DeviceEpochRows{lanes, bounds, placeholders, parents}, selectors, kLimits) == nullptr,
                   "host writes placeholders into the next slot");
        };
        if (device_first) { device_accept(); host_prepare(); } else { host_prepare(); device_accept(); }
        const auto& next = pair->slot[device_epoch_slot(epoch + 1U)];
        const auto& carry = device_epoch_carry_source(*pair, epoch + 1U);
        expect(&carry == &pair->slot[device_epoch_slot(epoch)].carry, "the carry source is the other slot");
        expect(device_epoch_carry_error(next.header, carry) == nullptr, "the carry feeds the next epoch");
        for (std::uint32_t r = 0; r < 3U; ++r) {
            const auto row = device_epoch_resolved_row(next, carry, r);
            expect(row.input_token == resolved_tokens[r] && row.position == resolved_positions[r],
                   "a placeholder row resolves from the carry in either write order");
            expect(next.input_tokens[r] == kDeviceEpochDeviceInput && next.positions[r] == bounds[r],
                   "the device stored nothing into the host's input section");
        }
        expect(device_epoch_resolved_ring(next, carry) == 43U && next.header.output_ring_seq == 40U,
               "the ring cursor is the carry's; the header keeps the host bound");
        expect(pair->slot[device_epoch_slot(epoch + 1U)].carry.sequence == 0U, "the next slot's carry is untouched");
    }

    // A host-stated row of a continuation epoch keeps the host's operands; an epoch without the flag ignores a carry.
    const auto pair = std::make_unique<DeviceEpochPair>();
    init_device_epoch_pair(*pair);
    expect(write_device_epoch_carry(pair->slot[0].carry, 6U, 43U, resolved_positions, resolved_tokens) == nullptr, "carry");
    const std::uint32_t mixed[3]{kDeviceEpochDeviceInput, 17U, kDeviceEpochDeviceInput};
    auto& next = pair->slot[1];
    expect(write_device_epoch_packet(next, 7U, DeviceEpochRows{lanes, bounds, mixed, parents}, selectors, kLimits) == nullptr,
           "mixed rows");
    expect(device_epoch_resolved_row(next, pair->slot[0].carry, 1U).input_token == 17U &&
           device_epoch_resolved_row(next, pair->slot[0].carry, 1U).position == 209U &&
           device_epoch_resolved_row(next, pair->slot[0].carry, 2U).input_token == 613U, "host-stated row keeps its operands");
    const std::uint32_t host_ids[3]{1U, 2U, 3U};
    expect(write_device_epoch_packet(next, 7U, DeviceEpochRows{lanes, bounds, host_ids, parents}, {1U, 0U, 0U, 40U}, kLimits) ==
               nullptr, "synchronous rows");
    expect(device_epoch_resolved_row(next, pair->slot[0].carry, 0U).input_token == 1U &&
           device_epoch_resolved_ring(next, pair->slot[0].carry) == 40U, "a synchronous epoch reads no carry");
    expect_error(device_epoch_carry_error(next.header, pair->slot[0].carry), "no device inputs", "carry without the flag");

    // No carry for the epoch: it must execute nothing.
    expect(write_device_epoch_packet(next, 7U, DeviceEpochRows{lanes, bounds, placeholders, parents}, selectors, kLimits) ==
               nullptr, "continuation rows");
    auto carry = pair->slot[0].carry;
    carry.sequence = 5U;  // left by epoch 4, two epochs back
    expect_error(device_epoch_carry_error(next.header, carry), "another epoch", "stale carry");
    carry = pair->slot[0].carry;
    carry.rows = 0U;  // epoch 6 stopped
    expect_error(device_epoch_carry_error(next.header, carry), "no continuation", "stopped predecessor");
    carry = pair->slot[0].carry;
    carry.rows = 2U;
    expect_error(device_epoch_carry_error(next.header, carry), "row count", "carry width differs");
    auto first = next;
    first.header.epoch = 0U;
    expect_error(device_epoch_carry_error(first.header, DeviceEpochCarry{}), "first device epoch", "epoch 0 has no carry");
}

// Two-slot steady state: the host reads epoch t - 1's record while epoch t runs and before epoch t + 1 is
// written into the same slot; the record it reads is never the one a later epoch replaces.
void test_double_buffer_sequence() {
    const auto pair = std::make_unique<DeviceEpochPair>();
    init_device_epoch_pair(*pair);
    std::uint64_t ring = 0;
    std::uint32_t parity = 0;
    std::uint64_t host_read = 0;  // epochs whose record the host has read
    for (std::uint64_t epoch = 0; epoch < 64U; ++epoch) {
        auto& slot = pair->slot[device_epoch_slot(epoch)];
        // Before reusing the slot the host must have read the record of epoch - 2 that lives in it.
        if (epoch >= 2U) {
            expect(device_epoch_completion_visible(slot, epoch - 2U), "slot holds epoch - 2 before reuse");
            expect(host_read >= epoch - 1U, "host read epoch - 2 before the slot is rewritten");
        }
        const std::uint32_t lane = 0U, token = static_cast<std::uint32_t>(epoch % 997U);
        const std::uint64_t position = epoch;
        expect(write_device_epoch_packet(slot, epoch, DeviceEpochRows{{&lane, 1U}, {&position, 1U}, {&token, 1U}, {}},
                   {parity, 0U, 0U, ring}, kLimits) == nullptr, "epoch input");
        expect(select_device_epoch_graph(1U, epoch, 1U).slot == device_epoch_slot(epoch), "program reads this slot");
        // While this epoch "runs" the host reads the previous epoch from the other slot.
        if (epoch >= 1U) {
            const auto& previous = pair->slot[device_epoch_slot(epoch - 1U)];
            DeviceEpochCompletion record{};
            expect(read_device_epoch_completion(previous, epoch - 1U, record) &&
                   device_epoch_completion_error(previous, record) == nullptr, "previous epoch readable");
            host_read = epoch;
        }
        // Device completion of this epoch: one accepted row, state committed into the other bank.
        slot.completion = DeviceEpochCompletion{0U, ring + 1U, 0U, 0U, 1U, 1U, 1U, 1U, parity ^ 1U, {0U, 0U}};
        slot.completion.sequence = epoch + 1U;
        ring += 1U;
        parity ^= 1U;
    }
    expect(ring == 64U && parity == 0U, "ring and bank advance once per epoch");
}

}  // namespace

int main() {
    test_layout();
    test_graph_keys();
    test_write_and_validate();
    test_rejections();
    test_step_block_interop();
    test_completion();
    test_completion_visibility();
    test_carry_resolves_device_inputs();
    test_double_buffer_sequence();
    if (failures != 0) {
        std::fprintf(stderr, "device epoch tests: %d failure(s)\n", failures);
        return 1;
    }
    std::puts("device epoch tests passed");
    return 0;
}
