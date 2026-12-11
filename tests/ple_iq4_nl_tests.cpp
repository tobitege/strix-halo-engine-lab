#include "strix/ple_embedding_lookup.hpp"
#include "strix/ple_paged.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#if defined(__linux__)
#include "strix/mapped_model_file.hpp"
#include <filesystem>
#include <fstream>
#include <unistd.h>
#endif

namespace {
int failures = 0;
void expect(bool condition, const char* message) {
    if (!condition) { std::cerr << "FAIL: " << message << '\n'; ++failures; }
}

// Mathematical binary16 and nearest-even BF16 references: no production
// dequantizer or bit-add rounding helper supplies the expected values.
double reference_scale(std::uint16_t bits) {
    const int exponent = (bits >> 10U) & 31U;
    const int fraction = bits & 1023U;
    const double magnitude = exponent == 0
        ? std::ldexp(static_cast<double>(fraction), -24)
        : std::ldexp(static_cast<double>(1024 + fraction), exponent - 25);
    return std::copysign(magnitude, (bits & 0x8000U) ? -1.0 : 1.0);
}
std::uint16_t reference_bf16(double value) {
    if (value == 0) return std::signbit(value) ? 0x8000U : 0U;
    int exponent = 0;
    const double scaled = std::frexp(std::fabs(value), &exponent) * 256.0;
    auto integer = static_cast<unsigned int>(std::floor(scaled));
    const double fraction = scaled - static_cast<double>(integer);
    if (fraction > 0.5 || (fraction == 0.5 && (integer & 1U))) ++integer;
    const auto rounded = static_cast<float>(std::copysign(
        std::ldexp(static_cast<double>(integer), exponent - 8), value));
    return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(rounded) >> 16U);
}
constexpr std::array<int, 16> values{-127, -104, -83, -65, -49, -35, -22, -10,
                                    1, 13, 25, 38, 53, 69, 89, 113};
void write_block(std::byte* block, std::uint16_t scale, unsigned int rotation = 0) {
    block[0] = static_cast<std::byte>(scale & 255U);
    block[1] = static_cast<std::byte>(scale >> 8U);
    for (unsigned int i = 0; i < 16; ++i) {
        block[2 + i] = static_cast<std::byte>(
            ((i + rotation) % 16U) | (((15U - i + rotation) % 16U) << 4U));
    }
}
strix::ManifestTensor manifest(std::uint64_t width, std::uint64_t rows, std::uint64_t bytes) {
    strix::ManifestTensor result;
    result.name = "per_layer_token_embd.weight";
    result.role = strix::TensorRole::ngram_table;
    result.residency = strix::ResidencyPolicy::file_backed_candidate;
    result.ggml_type = 20;
    result.dimensions = {width, rows};
    result.byte_size = bytes;
    return result;
}
strix::RuntimeTensorBinding mapping(std::vector<std::byte>& bytes) {
    strix::RuntimeTensorBinding result;
    result.storage = strix::RuntimeTensorStorage::file_mapped;
    result.address = reinterpret_cast<std::uintptr_t>(bytes.data());
    result.bytes = bytes.size();
    result.allocation_generation = 1;
    return result;
}
template<class Exception, class Action> bool rejects(Action action) {
    try { action(); } catch (const Exception&) { return true; }
    return false;
}
void qualify_batched_iq4_lookup() {
    // Small disjoint head vocabularies force distinct n-grams to collide.
    strix::PleHistoryHashContract contract;
    contract.ngram_size = 3;
    contract.heads_per_ngram = 2;
    contract.head_count = 4;
    contract.head_dim = 160;
    contract.eos_token_id = 99;
    contract.row_bytes = 320;
    contract.multipliers = {0xffffffffffffffc5ULL, 37, 71};
    contract.head_offsets = {0, 3, 8, 15};
    contract.head_vocab_sizes = {3, 5, 7, 11};
    contract.minimum_table_rows = 26;

    std::array<std::uint32_t, 257> tokens{};
    std::uint32_t seed = 0x5da83b19U;
    for (std::size_t row = 0; row < tokens.size(); ++row) {
        seed = seed * 1664525U + 1013904223U;
        tokens[row] = row % 31U == 0 ? contract.eos_token_id : seed;
    }
    const std::array<std::uint32_t, 2> initial{11, contract.eos_token_id};
    std::vector<strix::PleHistoryHashResult> batch(tokens.size());
    strix::hash_ple_tokens(contract, tokens, initial, batch);
    auto history = initial;
    std::vector<std::uint64_t> rows;
    for (std::size_t row = 0; row < tokens.size(); ++row) {
        const auto serial = strix::hash_ple_token(contract, tokens[row], history);
        expect(batch[row].row_ids == serial.row_ids && batch[row].row_count == serial.row_count &&
               batch[row].next_context == serial.next_context && batch[row].context_count == serial.context_count,
               "batched hash preserves serial head order and EOS-padded history across worker boundaries");
        rows.insert(rows.end(), batch[row].row_ids.begin(), batch[row].row_ids.begin() + contract.head_count);
        std::copy_n(serial.next_context.begin(), history.size(), history.begin());
    }

    // Fetch distinct rows in table order, then restore the original positions.
    auto unique_rows = rows;
    std::sort(unique_rows.begin(), unique_rows.end());
    unique_rows.erase(std::unique(unique_rows.begin(), unique_rows.end()), unique_rows.end());
    expect(unique_rows.size() == contract.minimum_table_rows && unique_rows.size() < rows.size(),
           "deterministic prompt hits every table row and forces collisions");

    constexpr std::size_t stored_row_bytes = 5 * 18;
    constexpr std::array<std::uint16_t, 5> scales{0x3c01, 0xbc01, 0x0001, 0x7bff, 0x3555};
    std::vector<std::byte> table(contract.minimum_table_rows * stored_row_bytes);
    for (unsigned row = 0; row < contract.minimum_table_rows; ++row)
        for (std::size_t block = 0; block < scales.size(); ++block)
            write_block(table.data() + row * stored_row_bytes + block * 18U, scales[block], row);
    auto tensor = manifest(contract.head_dim, contract.minimum_table_rows, table.size());
    auto runtime = mapping(table);
    strix::FileMappedPleEmbeddingLookupBackend backend;
    const auto gather = [&](std::span<const std::uint64_t> order) {
        // One lookup carries at most PleHistoryHashContract::maximum_heads rows (FileMappedPleEmbeddingLookupBackend::start).
        std::vector<std::byte> out(order.size() * contract.row_bytes);
        for (std::size_t at = 0; at < order.size(); at += strix::PleHistoryHashContract::maximum_heads) {
            const auto count = std::min(strix::PleHistoryHashContract::maximum_heads, order.size() - at);
            const auto handle = backend.start({order.subspan(at, count), contract.row_bytes, &tensor, &runtime});
            backend.finish(handle, std::span(out).subspan(at * contract.row_bytes, count * contract.row_bytes));
        }
        return out;
    };
    const auto incumbent = gather(rows);
    const auto packed = gather(unique_rows);
    bool equal = true;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto found = std::lower_bound(unique_rows.begin(), unique_rows.end(), rows[i]);
        const auto slot = static_cast<std::size_t>(found - unique_rows.begin());
        equal = equal && std::memcmp(incumbent.data() + i * contract.row_bytes,
                                     packed.data() + slot * contract.row_bytes, contract.row_bytes) == 0;
    }
    expect(equal, "unique IQ4_NL gather and ordered scatter preserve every BF16 byte");
    const auto stride = contract.head_count * contract.row_bytes + 17U;
    const auto poison = std::byte{0xa5};
    std::vector<std::byte> destination(tokens.size() * stride, poison);
    const auto execute = [&](std::span<const std::uint64_t> ids) {
        return strix::gather_file_mapped_iq4_nl_unique({ids, contract.row_bytes, &tensor, &runtime},
            contract.head_count, stride, destination, 4U);
    };
    expect(execute(rows), "production dedup admits repeated file-backed rows");
    for (std::size_t r = 0; r < tokens.size(); ++r) {
        const auto row_bytes = contract.head_count * contract.row_bytes;
        expect(std::memcmp(destination.data() + r * stride, incumbent.data() + r * row_bytes, row_bytes) == 0,
            "production dedup retains token and head order");
        expect(std::all_of(destination.begin() + static_cast<std::ptrdiff_t>(r * stride + row_bytes),
            destination.begin() + static_cast<std::ptrdiff_t>((r + 1U) * stride),
            [=](std::byte value) { return value == poison; }), "dedup preserves padding");
    }
    std::fill(destination.begin(), destination.end(), poison);
    const std::array<std::uint64_t, 4> distinct{0, 1, 2, 3};
    expect(!execute(distinct), "no repeats keep the base gather");
    auto invalid = rows;
    invalid.back() = contract.minimum_table_rows;
    expect(rejects<std::out_of_range>([&] { (void)execute(invalid); }), "dedup still validates every distinct ID");
    expect(std::all_of(destination.begin(), destination.end(), [=](std::byte v) { return v == poison; }),
        "refused unique gather leaves destination untouched");

    const auto gathered_bytes = contract.head_count * contract.row_bytes;
    const auto raw_stride = gathered_bytes + contract.head_count * sizeof(std::uint32_t) + 16U;
    std::vector<std::byte> image(tokens.size() * raw_stride, poison);
    const auto stage = [&](std::span<const std::uint64_t> ids, std::size_t pitch) {
        return strix::stage_file_mapped_iq4_nl_raw({ids, contract.row_bytes, &tensor, &runtime},
            contract.head_count, pitch, image);
    };
    expect(!stage(rows, gathered_bytes), "raw in-place route needs anchor metadata space");
    expect(rejects<std::out_of_range>([&] { (void)stage(invalid, raw_stride); }), "raw stage validates every unique ID");
    expect(std::all_of(image.begin(), image.end(), [=](std::byte v) { return v == poison; }),
        "refused raw stage leaves destination untouched");
    expect(stage(rows, raw_stride), "raw stage accepts padded real rows");
    bool same = true;
    std::size_t anchors = 0;
    for (std::size_t slot = 0; slot < rows.size(); ++slot) {
        const auto row = slot / contract.head_count;
        const auto head = slot % contract.head_count;
        std::uint32_t anchor = UINT32_MAX;
        std::memcpy(&anchor, image.data() + row * raw_stride + gathered_bytes + head * sizeof(anchor), sizeof(anchor));
        if (anchor > slot || rows[anchor] != rows[slot]) {
            same = false;
            continue;
        }
        if (anchor == slot) ++anchors;
        const auto* raw = image.data() + (anchor / contract.head_count) * raw_stride +
            (anchor % contract.head_count) * contract.row_bytes;
        same = same && !std::memcmp(raw, table.data() + rows[slot] * stored_row_bytes, stored_row_bytes);
    }
    expect(same && anchors == unique_rows.size(), "in-place raw packing stores one first occurrence per ID");

    const std::array<std::uint64_t, 1> outside{contract.minimum_table_rows};
    expect(rejects<std::out_of_range>([&] { (void)gather(outside); }), "batched lookup rejects an out-of-range hash");
    --runtime.bytes;
    expect(rejects<std::invalid_argument>([&] { (void)gather(unique_rows); }), "batched lookup rejects a short table");
    ++runtime.bytes;
    expect(gather(unique_rows) == packed, "rejected lookup leaves the backend available for fallback");
}

#if defined(__linux__)
void paged_file_fixture() {
    const auto page = static_cast<std::uint64_t>(::sysconf(_SC_PAGESIZE));
    constexpr std::size_t offset = 32U, row_bytes = 128U;
    struct FixtureFile {
        std::filesystem::path path;
        ~FixtureFile() { std::error_code error; std::filesystem::remove(path, error); }
    } fixture{"ple-paged-rows-" + std::to_string(::getpid()) + ".bin"};
    std::vector<std::byte> bytes(static_cast<std::size_t>(3U * page) + offset);
    for (std::size_t i = 0; i < bytes.size(); ++i)
        bytes[i] = static_cast<std::byte>((i / row_bytes + i) % 251U);
    {
        std::ofstream out(fixture.path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!out) throw std::runtime_error("cannot write paged PLE file fixture");
    }

    strix::AllocationGenerationSource generations;
    const auto file = strix::MappedModelFile::open_read_only(fixture.path, "ple-paged-fixture", generations);
    auto tensor = manifest(row_bytes / 2U, 3U * page / row_bytes, 3U * page);
    tensor.ggml_type = 30;
    tensor.absolute_offset = offset;
    const strix::RuntimeTensorBinding binding{0, strix::RuntimeTensorStorage::file_mapped,
        file.base_address() + offset, tensor.byte_size, file.allocation_generation(), 0};
    const auto identity = file.file_backing_identity();
    const strix::ple_reclaim::RegisteredBacking alias{"fixture-alias", 0, page, identity[0], identity[1], page};
    expect(rejects<strix::ple_reclaim::DiscardSafetyError>([&] {
        (void)strix::prepare_paged_ple_table(file, tensor, binding, std::span(&alias, 1U));
    }), "paged PLE excludes registered file aliases before page advice");
    expect(strix::prepare_paged_ple_table(file, tensor, binding, {}) == 2U * page,
        "paging advises only complete table pages");
    // The first row straddles the boundary between the untouched and advised pages.
    const std::array<std::uint64_t, 4> ids{page / row_bytes - 1U, tensor.dimensions[1] - 1U, 0, page / row_bytes - 1U};
    const strix::PleEmbeddingLookupRequest request{ids, row_bytes, &tensor, &binding};
    strix::FileMappedPleEmbeddingLookupBackend paged(true);
    std::array<std::byte, ids.size() * row_bytes> output{};
    paged.finish(paged.start(request), output);
    bool equal = true;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto expected = std::span(bytes).subspan(offset + ids[i] * row_bytes, row_bytes);
        equal = equal && std::memcmp(output.data() + i * row_bytes, expected.data(), row_bytes) == 0;
    }
    expect(equal, "paged BF16 reads a mapped file byte for byte including duplicate and cross-page rows");

    // In-flight IO counters: off by default, then every reader cap reads the same bytes and counts each row once.
    strix::reset_paged_ple_io_stats();
    strix::force_paged_ple_io_stats(false);
    {
        strix::FileMappedPleEmbeddingLookupBackend quiet(true, 2U);
        quiet.finish(quiet.start(request), output);
        expect(strix::paged_ple_io_stats().batches == 0U, "paged IO counters stay off without the switch");
    }
    strix::force_paged_ple_io_stats(true);
    for (const unsigned readers : {1U, 4U}) {
        strix::reset_paged_ple_io_stats();
        strix::FileMappedPleEmbeddingLookupBackend counted(true, readers);
        std::array<std::byte, ids.size() * row_bytes> again{};
        counted.finish(counted.start(request), again);
        expect(again == output, "every paged reader cap reads the same bytes");
        const auto stats = strix::paged_ple_io_stats();
        std::uint64_t histogram = 0;
        for (const auto count : stats.row_ns_log2) histogram += count;
        expect(stats.batches == 1U && stats.rows == ids.size() && stats.bytes == ids.size() * row_bytes &&
            histogram == ids.size() && stats.readers == readers && stats.peak_inflight >= 1U &&
            stats.peak_inflight <= readers && stats.row_ns_max * ids.size() >= stats.row_ns_total,
            "paged IO counters count each row once under the reader cap");
        expect(strix::format_paged_ple_io_stats(stats).rfind("ple-paged-io/v1 readers=" + std::to_string(readers) + " batches=1 rows=4 ", 0) == 0,
            "paged IO line names the reader cap and the counts");
    }
    strix::reset_paged_ple_io_stats();
    strix::force_paged_ple_io_stats(false);
}
#endif
}

int main() {
    qualify_batched_iq4_lookup();
#if defined(__linux__)
    paged_file_fixture();
#endif
    expect(!strix::ple_paged_from(nullptr) && !strix::ple_paged_from("0") && strix::ple_paged_from("1"),
        "paging is opt-in and accepts both explicit values");
    expect(rejects<std::invalid_argument>([] { (void)strix::ple_paged_from("1x"); }),
        "invalid paging control fails closed");
    expect(!strix::ple_paged_io_stats_from(nullptr) && !strix::ple_paged_io_stats_from("0") &&
        strix::ple_paged_io_stats_from("1"), "paged IO counters are opt-in");
    expect(rejects<std::invalid_argument>([] { (void)strix::ple_paged_io_stats_from("2"); }),
        "invalid paged IO counter switch fails closed");
    {
        // Distinct rows and blocks ensure storage addressing uses 24-byte blocks,
        // while the destination continues to use the BF16 activation stride.
        std::vector<std::byte> table(3U * 2U * 24U);
        constexpr std::array<std::uint16_t, 6> scale{0x3800, 0x3801, 0x0001, 0xb800, 0x35bd, 0x7bff};
        constexpr std::array<std::uint16_t, 6> minimum{0xbc00, 0xbc00, 0x8001, 0x3c00, 0xaac3, 0x3500};
        for (unsigned block = 0; block < 6U; ++block) {
            auto* packed = table.data() + block * 24U;
            packed[0] = static_cast<std::byte>(scale[block] & 255U);
            packed[1] = static_cast<std::byte>(scale[block] >> 8U);
            packed[2] = static_cast<std::byte>(minimum[block] & 255U);
            packed[3] = static_cast<std::byte>(minimum[block] >> 8U);
            for (unsigned e = 0; e < 32U; ++e) {
                const unsigned code = (e + block) % 32U;
                packed[4U + e / 8U] |= static_cast<std::byte>((code >> 4U) << (e % 8U));
                packed[8U + e % 16U] |= static_cast<std::byte>((code & 15U) << (e < 16U ? 0U : 4U));
            }
        }
        auto tensor = manifest(64, 3, table.size());
        tensor.ggml_type = 7;
        auto runtime = mapping(table);
        strix::FileMappedPleEmbeddingLookupBackend backend(false);
        const std::array<std::uint64_t, 3> ids{2, 0, 2};
        const strix::PleEmbeddingLookupRequest request{ids, 128, &tensor, &runtime};
        std::array<std::uint16_t, 193> output{};
        output.back() = 0xffffU;
        backend.finish(backend.start(request), std::as_writable_bytes(std::span(output)));
        bool equal = true;
        for (std::size_t i = 0; i < ids.size(); ++i)
            for (std::size_t e = 0; e < 64U; ++e) {
                const auto block = ids[i] * 2U + e / 32U;
                const auto code = ((e % 32U) + block) % 32U;
                const auto value = static_cast<float>(static_cast<double>(code) * reference_scale(scale[block]) +
                    reference_scale(minimum[block]));
                equal = equal && output[i * 64U + e] == reference_bf16(value);
            }
        expect(equal && output.back() == 0xffffU, "Q5_1 row addressing, duplicate gathers and BF16 rounding");
        strix::FileMappedPleEmbeddingLookupBackend paged(true);
        std::array<std::uint16_t, 193> paged_output{};
        paged_output.back() = 0xffffU;
        const auto abandoned = paged.start(request);
        paged.cancel(abandoned);
        paged.finish(paged.start(request), std::as_writable_bytes(std::span(paged_output)));
        expect(paged_output == output, "paged Q5_1 reproduces every reference byte after cancelling an in-flight lookup");
        tensor.dimensions[0] = 63U;
        expect(rejects<std::invalid_argument>([&] { (void)backend.start(request); }), "Q5_1 rejects partial blocks");
        tensor.dimensions[0] = 64U;
        table[3] = std::byte{0x7c};
        const auto invalid_handle = backend.start(request);
        expect(rejects<std::invalid_argument>([&] {
            backend.finish(invalid_handle, std::as_writable_bytes(std::span(output)));
        }), "Q5_1 rejects a nonfinite minimum");
        backend.cancel(invalid_handle);
        const auto paged_invalid = paged.start(request);
        expect(rejects<std::invalid_argument>([&] {
            paged.finish(paged_invalid, std::as_writable_bytes(std::span(paged_output)));
        }), "paged Q5_1 still rejects corrupt quantized payloads");
        paged.cancel(paged_invalid);
    }
    {
        // Q8_0 rows: 34-byte blocks (fp16 scale + 32 int8 codes), value = code x scale (exact in FP32), BF16 RNE.
        std::vector<std::byte> table(3U * 2U * 34U);
        constexpr std::array<std::uint16_t, 6> scale{0x3800, 0x3801, 0x0001, 0xb800, 0x35bd, 0x7bff};
        for (unsigned block = 0; block < 6U; ++block) {
            auto* packed = table.data() + block * 34U;
            packed[0] = static_cast<std::byte>(scale[block] & 255U);
            packed[1] = static_cast<std::byte>(scale[block] >> 8U);
            for (unsigned e = 0; e < 32U; ++e)
                packed[2U + e] = static_cast<std::byte>(static_cast<std::uint8_t>(static_cast<int>(e * 9U + block * 37U) % 256 - 128));
        }
        auto tensor = manifest(64, 3, table.size());
        tensor.ggml_type = 8;
        auto runtime = mapping(table);
        strix::FileMappedPleEmbeddingLookupBackend backend;
        const std::array<std::uint64_t, 3> ids{2, 0, 2};
        const strix::PleEmbeddingLookupRequest request{ids, 128, &tensor, &runtime};
        std::array<std::uint16_t, 193> output{};
        output.back() = 0xffffU;
        backend.finish(backend.start(request), std::as_writable_bytes(std::span(output)));
        bool equal = true;
        for (std::size_t i = 0; i < ids.size(); ++i)
            for (std::size_t e = 0; e < 64U; ++e) {
                const auto block = ids[i] * 2U + e / 32U;
                const int code = static_cast<int>((e % 32U) * 9U + block * 37U) % 256 - 128;
                const auto value = static_cast<float>(static_cast<double>(code) * reference_scale(scale[block]));
                equal = equal && output[i * 64U + e] == reference_bf16(value);
            }
        expect(equal && output.back() == 0xffffU, "Q8_0 row addressing, duplicate gathers and BF16 rounding");
        tensor.dimensions[0] = 63U;
        expect(rejects<std::invalid_argument>([&] { (void)backend.start(request); }), "Q8_0 rejects partial blocks");
        tensor.dimensions[0] = 64U;
        table[1] = std::byte{0x7c};
        const auto invalid_handle = backend.start(request);
        expect(rejects<std::invalid_argument>([&] {
            backend.finish(invalid_handle, std::as_writable_bytes(std::span(output)));
        }), "Q8_0 rejects a nonfinite scale");
        backend.cancel(invalid_handle);
    }
    {
        // Every finite binary16 scale, every codebook entry and both nibble
        // planes, including signed zero, subnormals and BF16 ties/carries.
        std::vector<std::byte> table(65536U * 18U);
        for (unsigned int bits = 0; bits < 65536U; ++bits)
            write_block(table.data() + bits * 18U, static_cast<std::uint16_t>(bits));
        auto tensor = manifest(32, 65536, table.size());
        auto runtime = mapping(table);
        strix::FileMappedPleEmbeddingLookupBackend backend;
        std::array<std::uint64_t, 1> row{};
        std::array<std::uint16_t, 32> output{};
        strix::PleEmbeddingLookupRequest request{row, 64, &tensor, &runtime};
        bool all_equal = true;
        for (unsigned int bits = 0; bits < 65536U; ++bits) {
            if ((bits & 0x7c00U) == 0x7c00U) continue;
            row[0] = bits;
            const auto handle = backend.start(request);
            backend.finish(handle, std::as_writable_bytes(std::span(output)));
            for (unsigned int element = 0; element < 32U; ++element) {
                const auto code = element < 16U ? element : 31U - element;
                const auto expected = reference_bf16(reference_scale(static_cast<std::uint16_t>(bits)) * values[code]);
                all_equal = all_equal && output[element] == expected;
            }
        }
        expect(all_equal, "all finite IQ4_NL scales/codes match mathematical BF16 nearest-even");
        for (const auto bits : {0x7c00U, 0x7e00U, 0xfc00U, 0xfe01U}) {
            row[0] = bits;
            const auto handle = backend.start(request);
            expect(rejects<std::invalid_argument>([&] {
                backend.finish(handle, std::as_writable_bytes(std::span(output)));
            }), "nonfinite IQ4_NL scales fail closed");
            expect(rejects<std::logic_error>([&] { (void)backend.start(request); }),
                   "failed decode retains its active handle until cancellation");
            backend.cancel(handle);
        }
    }
    {
        constexpr std::uint64_t width = 160, rows = 3, stored_row = 90, output_row = 320;
        std::vector<std::byte> table(rows * stored_row);
        constexpr std::array<std::uint16_t, 5> scales{0x3c01, 0xbc01, 0x0001, 0x7bff, 0x3555};
        for (unsigned int row = 0; row < rows; ++row)
            for (unsigned int block = 0; block < 5; ++block)
                write_block(table.data() + row * stored_row + block * 18, scales[block], row);
        auto tensor = manifest(width, rows, table.size());
        auto runtime = mapping(table);
        std::array<std::uint64_t, 3> order{2, 0, 2};
        strix::PleEmbeddingLookupRequest request{order, output_row, &tensor, &runtime};
        strix::FileMappedPleEmbeddingLookupBackend backend;
        std::vector<std::byte> guarded(order.size() * output_row + 2, std::byte{0x5a});
        const auto handle = backend.start(request);
        auto destination = std::span(guarded).subspan(1, order.size() * output_row);
        expect(rejects<std::invalid_argument>([&] { backend.finish(handle, destination.first(destination.size() - 1)); }),
               "undersized BF16 destination rejected before gather");
        backend.finish(handle, destination);
        bool equal = true;
        for (unsigned int index = 0; index < order.size(); ++index) {
            for (unsigned int column = 0; column < width; ++column) {
                const auto element = column % 32U;
                const auto code = ((element < 16U ? element : 31U - element) + order[index]) % 16U;
                std::uint16_t word = 0;
                std::memcpy(&word, destination.data() + index * output_row + column * 2, sizeof(word));
                equal = equal && word == reference_bf16(reference_scale(scales[column / 32U]) * values[code]);
            }
        }
        expect(equal, "five-block rows use compressed stride, order and duplicate row IDs");
        expect(guarded.front() == std::byte{0x5a} && guarded.back() == std::byte{0x5a},
               "unaligned byte destination has intact guard bytes");
        strix::FileMappedPleEmbeddingLookupBackend paged(true,1U), overlapping(true,1U);
        std::vector<std::byte> paged_output(guarded.size(), std::byte{0x5a}), overlapping_output(paged_output);
        const auto paged_handle = paged.start(request);
        const auto other_handle = overlapping.start(request);
        overlapping.finish(other_handle, std::span(overlapping_output).subspan(1, destination.size()));
        paged.finish(paged_handle, std::span(paged_output).subspan(1, destination.size()));
        expect(paged_output == guarded && overlapping_output == guarded,
               "concurrent paged IQ4_NL lookups preserve order, row bytes and staging guards");
        auto invalid = tensor;
        request.table_manifest = &invalid;
        invalid.dimensions[0] = 159; request.row_bytes = 318;
        expect(rejects<std::invalid_argument>([&] { (void)backend.start(request); }), "partial IQ4_NL block rejected");
        invalid = tensor; request.row_bytes = stored_row;
        expect(rejects<std::invalid_argument>([&] { (void)backend.start(request); }), "stored bytes cannot replace activation bytes");
        request.row_bytes = output_row; invalid.ggml_type = 8;
        expect(rejects<std::invalid_argument>([&] { (void)backend.start(request); }), "unsupported storage encoding rejected");
        invalid = tensor; invalid.dimensions.push_back(2);
        expect(rejects<std::invalid_argument>([&] { (void)backend.start(request); }), "non-row geometry rejected");
        invalid = tensor; invalid.byte_size -= 1;
        expect(rejects<std::invalid_argument>([&] { (void)backend.start(request); }), "truncated manifest payload rejected");
        invalid = tensor; runtime.bytes -= 1;
        expect(rejects<std::invalid_argument>([&] { (void)backend.start(request); }), "truncated mapping rejected");
        runtime.bytes += 1; order[0] = rows;
        expect(rejects<std::out_of_range>([&] { (void)backend.start(request); }), "out-of-range row rejected");
        order[0] = 2; runtime.address = std::numeric_limits<std::uintptr_t>::max() - 1;
        expect(rejects<std::overflow_error>([&] { (void)backend.start(request); }), "host pointer range overflow rejected");
    }
    if (!failures) std::cout << "IQ4_NL PLE mathematical and lifecycle checks passed\n";
    return failures ? 1 : 0;
}
