// Host checks of the shared PLE gather fixture (tests/ple_gather_fixture.hpp) for Q5_1 and Q8_0 tables: row sizes and
// tails, little-endian reads, the BF16 rounding anchors, the scalar oracle against the engine's host decode
// (ggml_dequant + BF16 RNE) and FileMappedPleEmbeddingLookupBackend, out-of-range and non-finite guards, the converter bytes,
// and the pinned digest of the standard case the CUDA gather test (tests/cuda/qwen_plemtp_tests.cu) runs.

#include "ple_gather_fixture.hpp"

#include "strix/ggml_dequant.hpp"
#include "strix/ple_embedding_lookup.hpp"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
namespace pg = strix::test::ple_gather;

int failures = 0;
void expect(bool condition, const std::string& message) {
    if (!condition) { std::fprintf(stderr, "FAIL: %s\n", message.c_str()); ++failures; }
}

const char* type_name(std::uint32_t type) { return type == pg::kTypeQ8_0 ? "Q8_0" : "Q5_1"; }

void test_sizes() {
    expect(strix::ple_stored_row_bytes(pg::kTypeQ5_1, 32U) == 24U, "Q5_1 block bytes");
    expect(strix::ple_stored_row_bytes(pg::kTypeQ8_0, 32U) == 34U, "Q8_0 block bytes");
    expect(strix::ple_stored_row_bytes(pg::kTypeQ5_1, 160U) == 120U, "Q5_1 head row bytes (160)");
    expect(strix::ple_stored_row_bytes(pg::kTypeQ8_0, 160U) == 170U, "Q8_0 head row bytes (160)");
    for (const std::uint64_t tail : {1ULL, 16ULL, 33ULL, 161ULL}) {
        expect(strix::ple_stored_row_bytes(pg::kTypeQ5_1, tail) == 0U, "Q5_1 partial block refused " + std::to_string(tail));
        expect(strix::ple_stored_row_bytes(pg::kTypeQ8_0, tail) == 0U, "Q8_0 partial block refused " + std::to_string(tail));
    }
    const auto huge = (std::numeric_limits<std::uint64_t>::max() / 34U + 1U) * 32U;
    expect(strix::ple_stored_row_bytes(pg::kTypeQ8_0, huge) == 0U, "Q8_0 row byte count overflow refused");
    expect(strix::ple_stored_row_bytes(2U, 32U) == 0U, "unlisted type refused");
    const auto c = pg::standard_case(pg::kTypeQ8_0);
    expect(c.table.bytes.size() == pg::kCaseRows * 170U, "standard Q8_0 table size");
    expect(pg::standard_case(pg::kTypeQ5_1).table.bytes.size() == pg::kCaseRows * 120U, "standard Q5_1 table size");
}

std::vector<std::uint16_t> engine_decode(std::uint32_t type, const std::uint8_t* row, std::uint32_t width) {
    std::vector<float> values(width);
    strix::ggml_dequant::dequantize_row(type,
        {reinterpret_cast<const std::byte*>(row), static_cast<std::size_t>(strix::ple_stored_row_bytes(type, width))}, values);
    std::vector<std::uint16_t> out(width);
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = pg::bf16_rne(values[i]);
    return out;
}

void test_endianness() {
    std::uint8_t q8[34]{};
    q8[0] = 0x00U; q8[1] = 0x3cU; q8[2] = 3U;   // d = 1.0 only when read little-endian (big-endian 0x003c is subnormal)
    expect(pg::load_u16_le(q8) == 0x3c00U && pg::decode_element(pg::kTypeQ8_0, q8, 0) == 3.0f, "Q8_0 scale read little-endian");
    std::uint8_t q5[24]{};
    q5[0] = 0x00U; q5[1] = 0x3cU;   // d = 1, m = 0
    q5[5] = 0x01U;                  // qh byte 1 bit 0 = element 8's high bit
    q5[8 + 7] = 0x30U;              // element 23 low nibble 3 (high nibble of qs[7])
    expect(pg::load_u32_le(q5 + 4) == 0x100U, "Q5_1 qh read little-endian");
    std::uint16_t row[32];
    (void)pg::decode_row_bf16(pg::kTypeQ5_1, q5, 32U, row);
    expect(row[8] == 0x4180U && row[23] == 0x4040U && row[0] == 0U && row[24] == 0U, "Q5_1 qh bit order and nibble halves");
    const auto engine = engine_decode(pg::kTypeQ5_1, q5, 32U);
    expect(std::equal(engine.begin(), engine.end(), row, row + 32), "Q5_1 bit-order block == engine host decode");
}

void test_rounding_anchors() {
    const auto q8 = pg::standard_case(pg::kTypeQ8_0);
    const auto* r8 = q8.expected.data();   // id 0 is the first head of the first token
    expect(q8.ids[0] == 0U, "standard case starts at row 0");
    expect(r8[0] == 0x3f80U && r8[1] == 0xbf80U, "Q8_0 tie rounds to even (down)");
    expect(r8[32] == 0x3f82U, "Q8_0 tie rounds to even (up)");
    expect(r8[64] == 0x36feU, "Q8_0 smallest subnormal scale");
    const auto q5 = pg::standard_case(pg::kTypeQ5_1);
    const auto* r5 = q5.expected.data();
    expect(r5[0] == 0x3f80U && r5[1] == 0x4040U, "Q5_1 tie rounds to even (down); scaled code");
    bool all_up = true;
    for (unsigned e = 32; e < 64; ++e) all_up = all_up && r5[e] == 0x3f82U;
    expect(all_up, "Q5_1 zero scale, tie minimum rounds to even (up)");
    expect(r5[64 + 17] == 0x4180U && r5[64 + 16] == 0U, "Q5_1 high bit alone");
}

void test_oracle_vs_engine_decode(std::uint32_t type) {
    const auto c = pg::standard_case(type);
    std::size_t mismatches = 0;
    std::vector<std::uint16_t> row(pg::kCaseHeadDim);
    for (std::uint64_t r = 0; r < c.table.rows; ++r) {
        const auto* bytes = c.table.bytes.data() + r * c.table.row_bytes();
        (void)pg::decode_row_bf16(type, bytes, pg::kCaseHeadDim, row.data());
        const auto engine = engine_decode(type, bytes, pg::kCaseHeadDim);
        for (std::size_t i = 0; i < row.size(); ++i) mismatches += row[i] != engine[i];
    }
    expect(mismatches == 0, std::string(type_name(type)) + " oracle == engine host decode, every table row (" +
        std::to_string(mismatches) + " mismatches)");
}

strix::ManifestTensor manifest_for(const pg::Table& table) {
    strix::ManifestTensor m;
    m.name = "per_layer_token_embd.weight";
    m.dimensions = {table.head_dim, table.rows};
    m.ggml_type = table.type;
    m.byte_size = table.bytes.size();
    m.role = strix::TensorRole::ngram_table;
    return m;
}

void test_oracle_vs_backend(std::uint32_t type) {
    const auto c = pg::standard_case(type);
    expect(c.status == 0U, std::string(type_name(type)) + " standard case status clean");
    const auto m = manifest_for(c.table);
    strix::RuntimeTensorBinding b;
    b.storage = strix::RuntimeTensorStorage::file_mapped;
    b.address = reinterpret_cast<std::uintptr_t>(c.table.bytes.data());
    b.bytes = c.table.bytes.size();
    strix::FileMappedPleEmbeddingLookupBackend backend;
    const std::size_t width = static_cast<std::size_t>(c.heads) * pg::kCaseHeadDim;
    std::vector<std::uint16_t> got(c.expected.size());
    for (std::uint32_t t = 0; t < c.tokens; ++t) {
        strix::PleEmbeddingLookupRequest q;
        q.row_ids = std::span<const std::uint64_t>(c.ids.data() + static_cast<std::size_t>(t) * c.heads, c.heads);
        q.row_bytes = pg::kCaseHeadDim * 2U;
        q.table_manifest = &m;
        q.table_runtime = &b;
        const auto handle = backend.start(q);
        backend.finish(handle, std::as_writable_bytes(std::span(got.data() + t * width, width)));
    }
    expect(got == c.expected, std::string(type_name(type)) + " oracle gather == FileMappedPleEmbeddingLookupBackend");
}

void test_tails_and_guards(std::uint32_t type) {
    const auto table = pg::make_table(type, 96U, 11U, 0x7a11ULL + type);
    const std::uint32_t tokens = 3U, heads = 4U, width = heads * 96U, stride = width + 8U;
    auto ids = pg::make_ids(table.rows, tokens, heads, 0x7a12ULL + type, true);
    std::vector<std::uint16_t> out(static_cast<std::size_t>(tokens) * stride, 0xffffU);
    const auto status = pg::gather(table, ids, tokens, heads, out.data(), stride);
    const std::size_t bad = ids.size() / 2U, bad_token = bad / heads, bad_head = bad % heads;
    expect(ids[bad] == table.rows && status == pg::kStatusBadRow, std::string(type_name(type)) + " row past the end: status 2");
    bool zero = true, padding = true;
    for (unsigned e = 0; e < 96U; ++e) zero = zero && out[bad_token * stride + bad_head * 96U + e] == 0U;
    for (std::uint32_t t = 0; t < tokens; ++t)
        for (unsigned e = width; e < stride; ++e) padding = padding && out[t * stride + e] == 0xffffU;
    expect(zero, std::string(type_name(type)) + " row past the end writes zeros");
    expect(padding, std::string(type_name(type)) + " output stride padding untouched");
    // last table row (tail of the table) decodes as the engine does
    std::uint16_t last[96];
    (void)pg::decode_row_bf16(type, table.bytes.data() + (table.rows - 1U) * table.row_bytes(), 96U, last);
    const auto engine = engine_decode(type, table.bytes.data() + (table.rows - 1U) * table.row_bytes(), 96U);
    expect(std::equal(engine.begin(), engine.end(), last, last + 96) && ids.back() == table.rows - 1U,
        std::string(type_name(type)) + " last table row == engine");
    // non-finite scale (and Q5_1 minimum): status bit 1 from the oracle; the engine host path refuses the row
    for (const std::uint32_t field : {0U, 2U}) {
        if (field == 2U && type == pg::kTypeQ8_0) continue;
        auto bad_table = table;
        pg::store_u16_le(bad_table.bytes.data() + table.row_bytes() + field, 0x7c00U);   // row 1, block 0
        const std::vector<std::uint64_t> one{1U};
        std::vector<std::uint16_t> row(96U);
        expect(pg::gather(bad_table, one, 1U, 1U, row.data(), 96U) == pg::kStatusBadScale,
            std::string(type_name(type)) + " non-finite " + (field ? "minimum" : "scale") + ": status 1");
        const auto m = manifest_for(bad_table);
        strix::RuntimeTensorBinding b;
        b.storage = strix::RuntimeTensorStorage::file_mapped;
        b.address = reinterpret_cast<std::uintptr_t>(bad_table.bytes.data());
        b.bytes = bad_table.bytes.size();
        strix::FileMappedPleEmbeddingLookupBackend backend;
        strix::PleEmbeddingLookupRequest q;
        q.row_ids = one;
        q.row_bytes = 96U * 2U;
        q.table_manifest = &m;
        q.table_runtime = &b;
        bool refused = false;
        const auto handle = backend.start(q);
        try {
            backend.finish(handle, std::as_writable_bytes(std::span(row)));
        } catch (const std::invalid_argument&) { refused = true; }
        if (refused) backend.cancel(handle);
        expect(refused, std::string(type_name(type)) + " engine host path refuses the non-finite row");
    }
}

void test_converter_bytes() {
    const auto q8 = pg::from_hex(pg::kConverterQ8_0Hex), q5 = pg::from_hex(pg::kConverterQ5_1Hex);
    expect(q8.size() == strix::ple_stored_row_bytes(pg::kTypeQ8_0, 64U), "converter Q8_0 bytes: two blocks");
    expect(q5.size() == strix::ple_stored_row_bytes(pg::kTypeQ5_1, 64U), "converter Q5_1 bytes: two blocks");
    std::uint16_t row[64];
    expect(pg::decode_row_bf16(pg::kTypeQ8_0, q8.data(), 64U, row) == 0U &&
        std::equal(pg::kConverterQ8_0Bf16.begin(), pg::kConverterQ8_0Bf16.end(), row, row + 64), "oracle == converter dequant, Q8_0");
    const auto e8 = engine_decode(pg::kTypeQ8_0, q8.data(), 64U);
    expect(std::equal(e8.begin(), e8.end(), row, row + 64), "engine host decode == converter dequant, Q8_0");
    expect(pg::decode_row_bf16(pg::kTypeQ5_1, q5.data(), 64U, row) == 0U &&
        std::equal(pg::kConverterQ5_1Bf16.begin(), pg::kConverterQ5_1Bf16.end(), row, row + 64), "oracle == converter dequant, Q5_1");
    const auto e5 = engine_decode(pg::kTypeQ5_1, q5.data(), 64U);
    expect(std::equal(e5.begin(), e5.end(), row, row + 64), "engine host decode == converter dequant, Q5_1");
}

void test_digests() {
    for (const auto type : {pg::kTypeQ8_0, pg::kTypeQ5_1}) {
        const auto c = pg::standard_case(type);
        const auto digest = pg::case_digest(c);
        const auto pinned = type == pg::kTypeQ8_0 ? pg::kCaseDigestQ8_0 : pg::kCaseDigestQ5_1;
        std::printf("ple gather fixture %s digest 0x%016llx\n", type_name(type), static_cast<unsigned long long>(digest));
        expect(digest == pinned, std::string(type_name(type)) + " standard case digest is the pinned one");
    }
}

}  // namespace

int main() {
    try {
        test_sizes();
        test_endianness();
        test_rounding_anchors();
        for (const auto type : {pg::kTypeQ8_0, pg::kTypeQ5_1}) {
            test_oracle_vs_engine_decode(type);
            test_oracle_vs_backend(type);
            test_tails_and_guards(type);
        }
        test_converter_bytes();
        test_digests();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: unexpected exception: %s\n", e.what());
        return 1;
    }
    if (failures) return 1;
    std::printf("ple gather fixture tests: PASS\n");
    return 0;
}
