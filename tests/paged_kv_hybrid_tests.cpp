// Host unit and oracle tests of the hybrid sink + recent BF16 / int8-middle page policy of the paged KV pool
// (strix/session/paged_kv_hybrid_pool.hpp, attn_core/paged_kv_hybrid.hpp; identity kv-int8-hybrid-s<sink>-r<recent>-v1):
// policy and window arithmetic, exact page / byte accounting and the cohort budget at 4K / 8K / 32K / 256K, sink
// preservation, the sliding demotion of the recent window, a demoted page against the turbo_int8 page of the same rows,
// draft rollback across a page boundary, the rewind below the committed length (promotion), small / large / zero /
// non-finite BF16 rows, refusals, exact provisioning under random multi-slot traffic, a random data run against an
// independent model of every stored row, and the V-load hoist dispatch. Prints one PASS line; exit 0 only on PASS.
#include "attn_core/paged_kv_hybrid.hpp"
#include "strix/session/paged_kv_hybrid_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace pkv = strix::session::paged_kv;
namespace bt = strix::attn_core::paged_kv_block_tiled;
namespace q8 = strix::attn::kv_int8_token;
using pkv::HybridPagePolicy;
using pkv::HybridPages;
using pkv::LayoutKind;
using strix::numeric::bf16_bits::bf16_to_float;
using strix::numeric::bf16_bits::float_to_bf16;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
template <class F> bool throws(F&& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}
std::uint32_t bits_of(float x) { return __builtin_bit_cast(std::uint32_t, x); }

// The Qwen4 sparse-attention shape for the byte arithmetic; a small shape for the data tests (the statements do not
// depend on the sizes).
constexpr pkv::Geometry kQwen4{10U, 2U, 256U, 128U};
constexpr pkv::Geometry kSmall{3U, 2U, 32U, 8U};
constexpr std::uint32_t kTokens = pkv::kPageTokens;

constexpr HybridPagePolicy kDefault{};
static_assert(kDefault.sink_pages == 4U && kDefault.recent_pages == 4U, "defaults: 256 sink and 256 recent positions");
constexpr auto kHybrid = pkv::make_hybrid_layout(kDefault, kQwen4);
static_assert(kHybrid.bf16.kind == LayoutKind::exact_bf16 && kHybrid.bf16.bytes_per_token() == 21120U);
static_assert(kHybrid.int8.kind == LayoutKind::turbo_int8 && kHybrid.int8.bytes_per_token() == 11040U);
static_assert(kHybrid.bf16.index_bytes == kHybrid.int8.index_bytes && kHybrid.int8.index_bytes == 4096U,
    "the index trailer is BF16 in both page kinds");
static_assert(kHybrid.bf16.page_bytes == 1351680U && kHybrid.int8.page_bytes == 706560U);

// ---- policy and window arithmetic ------------------------------------------------------------------------------------
void check_policy() {
    // The identity carries both counts: two policies are two numerical policies and never share a key.
    {
        const std::string a = pkv::identity(HybridPagePolicy{4U, 4U}), b = pkv::identity(HybridPagePolicy{4U, 2U}),
                          c = pkv::identity(HybridPagePolicy{0U, 1U});
        require(a == "kv-int8-hybrid-s4-r4-v1" && b == "kv-int8-hybrid-s4-r2-v1" && c == "kv-int8-hybrid-s0-r1-v1",
            "identity strings");
        require(a != b && a != c && b != c && pkv::identity(kDefault) == a, "policies have distinct identities");
        require(pkv::identity(HybridPagePolicy{1U, 11U}) != pkv::identity(HybridPagePolicy{11U, 1U}) &&
                pkv::identity(HybridPagePolicy{4U, 2U}) != pkv::identity(HybridPagePolicy{2U, 4U}),
            "the two counts are not interchangeable in the identity");
    }
    // The existing forms keep their identities.
    require(pkv::identity(LayoutKind::exact_bf16) == "kv-bf16-block64-v1" &&
            pkv::identity(LayoutKind::fast_f16v) == "kv-f16v-block64-v1" &&
            pkv::identity(LayoutKind::turbo_int8) == "kv-int8-block64-v1", "existing identities are untouched");
    // The two page layouts are exactly the pool's own.
    const auto exact = pkv::make_layout(LayoutKind::exact_bf16, kQwen4), turbo = pkv::make_layout(LayoutKind::turbo_int8, kQwen4);
    require(kHybrid.bf16.layer_bytes == exact.layer_bytes && kHybrid.bf16.v_offset == exact.v_offset &&
            kHybrid.bf16.index_offset == exact.index_offset && kHybrid.bf16.page_bytes == exact.page_bytes &&
            kHybrid.int8.layer_bytes == turbo.layer_bytes && kHybrid.int8.scale_offset == turbo.scale_offset &&
            kHybrid.int8.index_offset == turbo.index_offset, "hybrid pages use the existing layouts");
    require(&kHybrid.of(LayoutKind::turbo_int8) == &kHybrid.int8 && &kHybrid.of(LayoutKind::exact_bf16) == &kHybrid.bf16,
        "layout by kind");
    require(pkv::valid(kDefault) && pkv::valid(HybridPagePolicy{0U, 1U}) && !pkv::valid(HybridPagePolicy{4U, 0U}),
        "policy validity");
    require(throws([] { (void)pkv::make_hybrid_layout(HybridPagePolicy{4U, 0U}, kQwen4); }),
        "the page that receives rows is always BF16: recent_pages 0 is refused");
    require(throws([] { (void)pkv::make_hybrid_layout(kDefault, pkv::Geometry{1U, 2U, 24U, 8U}); }), "geometry is checked");

    // Recent window [pages_for(c) - recent, pages_for(c)) = [last - recent + 1, last].
    for (std::uint64_t c = 1; c <= 64U * 40U; ++c) {
        const std::uint64_t last = (c - 1U) / 64U;
        const std::uint64_t first = last + 1U >= 4U ? last + 1U - 4U : 0U;
        require(pkv::recent_first_page(kDefault, c) == first, "recent window start");
        require(pkv::demote_target(kDefault, c) == std::max<std::uint64_t>(4U, first), "demotion target");
    }
    require(pkv::recent_first_page(kDefault, 0U) == 0U && pkv::demote_target(kDefault, 0U) == 4U, "empty slot");
    require(pkv::demote_target(HybridPagePolicy{0U, 1U}, 65U) == 1U && pkv::demote_target(HybridPagePolicy{9U, 2U}, 640U) == 9U &&
            pkv::demote_target(HybridPagePolicy{9U, 2U}, 64U * 12U) == 10U, "other policies");
    // Kind of a page from the two frontier integers.
    for (std::uint32_t page = 0; page < 20U; ++page) {
        require(pkv::page_kind(4U, 4U, page) == LayoutKind::exact_bf16, "no middle before the first demotion");
        require((pkv::page_kind(4U, 11U, page) == LayoutKind::turbo_int8) == (page >= 4U && page < 11U), "middle pages");
        require((pkv::page_kind(0U, 3U, page) == LayoutKind::turbo_int8) == (page < 3U), "no sink");
    }
}

// ---- exact page and byte accounting, cohort budget ---------------------------------------------------------------------
struct BudgetRow {
    std::uint64_t tokens, bf16_pages, int8_pages, pool_bytes, exact_bytes, saving_basis_points, bytes_per_token;
};
// Derived by hand from 21,120 and 11,040 B/tok: saving = (P - 8) x 64 x 10,080 B of P x 64 x 21,120 B.
constexpr BudgetRow kBudget[] = {
    {4096U, 8U, 56U, 50380800ULL, 86507520ULL, 4176U, 12300U},
    {8192U, 8U, 120U, 95600640ULL, 173015040ULL, 4474U, 11670U},
    {32768U, 8U, 504U, 366919680ULL, 692060160ULL, 4698U, 11197U},
    {262144U, 8U, 4088U, 2899230720ULL, 5536481280ULL, 4763U, 11059U},
};

void check_budget() {
    for (const auto& row : kBudget) {
        const auto pages = pkv::resident_pages(kDefault, row.tokens);
        require(pages == HybridPages{row.bf16_pages, row.int8_pages} && pages.total() == row.tokens / 64U, "page split");
        const auto bytes = pkv::bytes_of(kHybrid, pages);
        const auto exact = pages.total() * kHybrid.bf16.page_bytes;
        require(bytes == row.pool_bytes && exact == row.exact_bytes, "pool bytes");
        require(bytes == 64U * (row.bf16_pages * 21120U + row.int8_pages * 11040U), "bytes from the per-token sizes");
        require((exact - bytes) * 10000U / exact == row.saving_basis_points, "saving");
        require(bytes / row.tokens == row.bytes_per_token, "resident bytes per token");
        // Steady state with no headroom is what provisioning asks for at step 0, and the plan agrees.
        require(pkv::provision_pages(kDefault, row.tokens, 0U) == pages, "provision at step 0");
        pkv::HybridBudgetInput in;
        in.cohort.slots = 1U;
        in.cohort.tokens_per_slot = row.tokens;
        in.cohort.device_budget_bytes = row.pool_bytes;
        auto plan = pkv::plan_hybrid_budget(kHybrid, in);
        require(plan.admitted && plan.pool_bytes == row.pool_bytes && plan.exact_pool_bytes == row.exact_bytes &&
                plan.total_bytes == row.pool_bytes && plan.pages == pages, "plan at the boundary");
        in.cohort.device_budget_bytes = row.pool_bytes - 1U;
        require(!pkv::plan_hybrid_budget(kHybrid, in).admitted, "one byte short is refused");
        // A draft window of 15 rows costs one more BF16 page; a 2,048-row prefill chunk costs 32.
        require(pkv::provision_pages(kDefault, row.tokens, 15U) == HybridPages{9U, row.int8_pages} &&
                pkv::provision_pages(kDefault, row.tokens, 2048U) == HybridPages{40U, row.int8_pages}, "step headroom");
    }
    // 8K .. 256K: 44.7 % .. 47.6 % of the BF16 pool; one page of headroom leaves 43.96 % at 8K.
    {
        const auto slot = pkv::provision_pages(kDefault, 8192U, 15U);
        const auto exact = 128U * kHybrid.bf16.page_bytes;
        require((exact - pkv::bytes_of(kHybrid, slot)) * 10000U / exact == 4396U, "8K saving with a draft page");
    }
    // Short slots: nothing leaves BF16 up to sink + recent pages; every page count is exact off the page boundary.
    for (std::uint64_t tokens = 0; tokens <= 64U * 8U; ++tokens)
        require(pkv::resident_pages(kDefault, tokens) == HybridPages{pkv::pages_for(tokens), 0U}, "all BF16 up to 512 positions");
    require(pkv::resident_pages(kDefault, 513U) == HybridPages{8U, 1U} && pkv::resident_pages(kDefault, 576U) == HybridPages{8U, 1U} &&
            pkv::resident_pages(kDefault, 577U) == HybridPages{8U, 2U}, "first middle pages");
    // Uncommitted rows extend the BF16 tail only.
    require(pkv::resident_pages(kDefault, 4096U, 1U) == HybridPages{9U, 56U} &&
            pkv::resident_pages(kDefault, 4090U, 6U) == HybridPages{8U, 56U} &&
            pkv::resident_pages(kDefault, 4090U, 7U) == HybridPages{9U, 56U} &&
            pkv::resident_pages(kDefault, 4096U, 2048U) == HybridPages{40U, 56U}, "draft rows");
    // Other policies; a slot shorter than the BF16 allowance provisions only its own pages.
    require(pkv::resident_pages(HybridPagePolicy{0U, 1U}, 8192U) == HybridPages{1U, 127U} &&
            pkv::resident_pages(HybridPagePolicy{16U, 2U}, 8192U) == HybridPages{18U, 110U} &&
            pkv::resident_pages(HybridPagePolicy{200U, 4U}, 8192U) == HybridPages{128U, 0U}, "configurable policy");
    require(pkv::provision_pages(kDefault, 300U, 4096U) == HybridPages{5U, 0U} &&
            pkv::provision_pages(kDefault, 64U * 10U, 4096U) == HybridPages{10U, 2U}, "provision of a short slot");

    // Cohort plan: slots multiply both arenas; the other bytes are inputs; both sides of the boundary.
    pkv::HybridBudgetInput in;
    in.cohort.slots = 32U;
    in.cohort.tokens_per_slot = 4096U;
    in.cohort.fixed_bytes = 1000U;
    in.cohort.per_slot_bytes = 10U;
    in.step_tokens = 64U;
    const std::uint64_t pool = 32U * (9U * kHybrid.bf16.page_bytes + 56U * kHybrid.int8.page_bytes);
    in.cohort.device_budget_bytes = pool + 1320U;
    auto plan = pkv::plan_hybrid_budget(kHybrid, in);
    require(plan.pages == HybridPages{288U, 1792U} && plan.pool_bytes == pool && plan.total_bytes == pool + 1320U &&
            plan.exact_pool_bytes == 32U * 64U * kHybrid.bf16.page_bytes && plan.admitted, "cohort plan");
    --in.cohort.device_budget_bytes;
    require(!pkv::plan_hybrid_budget(kHybrid, in).admitted, "cohort plan one byte short");
    // The plan is at least the BF16 pool's own plan arithmetic for the same pages.
    require(plan.pool_bytes < plan.exact_pool_bytes && plan.exact_pool_bytes ==
                pkv::plan_budget(kHybrid.bf16, in.cohort).pool_bytes, "exact pool bytes are the BF16 pool's");
    // No request wraps into an admitted plan.
    in.cohort.device_budget_bytes = ~std::uint64_t{0} - 1U;
    in.cohort.tokens_per_slot = ~std::uint64_t{0};
    in.cohort.slots = 0xffffffffU;
    in.step_tokens = ~std::uint64_t{0};
    plan = pkv::plan_hybrid_budget(kHybrid, in);
    require(!plan.admitted && plan.total_bytes == ~std::uint64_t{0} && plan.pool_bytes == ~std::uint64_t{0}, "saturation");
}

// ---- data rig: a hybrid pool, its two arenas and an independent model of every stored row --------------------------------
// Row classes: amplitudes from the smallest BF16 magnitudes to the largest, a zero row and a non-finite row.
enum : std::uint32_t { kUnit, kSmall5, kLarge7, kSmall6, kTiny38, kHuge38, kZero, kNonFinite, kClasses };
constexpr float kAmplitude[kClasses] = {1.0F, 2.0e-5F, 1.0e7F, 1.0e-6F, 2.0e-38F, 3.0e38F, 0.0F, 1.0F};

struct Row {
    std::uint32_t seed = 0;   // seed % kClasses is the class
    std::uint32_t level = 0;  // promotions the row went through (each: BF16 of the int8 reader value)
};

// Canonical BF16 bits of (row seed, layer, kv head, plane): [head_dim].
std::vector<std::uint16_t> canonical(const pkv::Geometry& g, std::uint32_t seed, std::uint32_t layer, std::uint32_t head,
    std::uint32_t plane) {
    std::mt19937 random(seed * 2654435761U + layer * 97U + head * 13U + plane);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
    const std::uint32_t cls = seed % kClasses;
    std::vector<std::uint16_t> bits(g.head_dim);
    for (auto& b : bits) b = float_to_bf16(uniform(random) * kAmplitude[cls]);
    if (cls == kNonFinite) {
        bits[random() % g.head_dim] = (seed / kClasses) % 2U == 0U ? std::uint16_t{0x7f80U} : std::uint16_t{0xffc1U};
    }
    return bits;
}
// The int8 statement on BF16 bits, through the independent row reference of kv_int8_token.hpp.
struct Int8Row {
    std::vector<std::int8_t> codes;
    float scale = 0.0F;
    unsigned status = 0U;
};
Int8Row encode(const std::vector<std::uint16_t>& bits) {
    std::vector<float> source(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) source[i] = bf16_to_float(bits[i]);
    Int8Row row;
    row.codes.resize(bits.size());
    row.status = q8::encode_row_ref(source.data(), static_cast<unsigned>(bits.size()), row.codes.data(), row.scale);
    return row;
}
// BF16 bits the row holds while its page is BF16, after `level` promotions.
std::vector<std::uint16_t> stored_bits(const pkv::Geometry& g, const Row& row, std::uint32_t layer, std::uint32_t head,
    std::uint32_t plane) {
    auto bits = canonical(g, row.seed, layer, head, plane);
    for (std::uint32_t i = 0; i < row.level; ++i) {
        const auto q = encode(bits);
        for (std::size_t f = 0; f < bits.size(); ++f) bits[f] = float_to_bf16(q8::decode(q.codes[f], q.scale));
    }
    return bits;
}
std::uint16_t key_bits(std::uint32_t seed, std::uint32_t layer, std::uint32_t element) {
    std::uint32_t x = seed * 0x9e3779b1U + layer * 0x85ebca77U + element * 0xc2b2ae3dU;
    x ^= x >> 15U;
    return static_cast<std::uint16_t>(x * 0x2c1b3c6dU >> 16U);
}

struct Rig {
    pkv::HybridLayout layout;
    pkv::HybridPagedKvPool pool;
    std::vector<std::uint8_t> bf16_arena, int8_arena;
    std::vector<std::vector<Row>> rows;           // [slot][position]
    std::vector<std::vector<std::uint32_t>> keys; // [slot][sealed block] key seed
    std::uint32_t next_seed = 1U;
    unsigned status = 0U;
    std::uint32_t demotions = 0U, promotions = 0U;

    Rig(const HybridPagePolicy& policy, const pkv::Geometry& g, HybridPages capacity, std::uint32_t slots)
        : layout(pkv::make_hybrid_layout(policy, g)),
          pool(pkv::HybridPoolConfig{layout, static_cast<std::uint32_t>(capacity.bf16),
              static_cast<std::uint32_t>(capacity.int8), slots}),
          bf16_arena(capacity.bf16 * layout.bf16.page_bytes, std::uint8_t{0xa5U}),
          int8_arena(capacity.int8 * layout.int8.page_bytes, std::uint8_t{0xa5U}), rows(slots), keys(slots) {
        for (std::uint32_t slot = 0; slot < slots; ++slot) pool.open(slot);
    }
    const pkv::Geometry& geometry() const { return layout.bf16.geometry; }
    bt::HybridLayerView view(std::uint32_t slot, std::uint32_t layer) {
        return bt::make_hybrid_view(bf16_arena.data(), int8_arena.data(), pool.page_table(slot).data(), layout, layer,
            pool.demoted_end(slot));
    }
    std::uint32_t seed_of(std::uint32_t cls) { return next_seed++ * kClasses + cls; }

    // Append `count` rows of class `cls` (kClasses: mixed finite classes).
    bool append(std::uint32_t slot, std::uint32_t count, std::uint32_t cls = kClasses) {
        const auto& g = geometry();
        const std::uint32_t first = pool.length(slot);
        if (!pool.append(slot, count)) return false;
        for (std::uint32_t r = 0; r < count; ++r)
            rows[slot].push_back(Row{seed_of(cls == kClasses ? next_seed % kZero : cls), 0U});
        const std::size_t row_elements = std::size_t{g.kv_heads} * g.head_dim;
        for (std::uint32_t layer = 0; layer < g.layers; ++layer) {
            std::vector<std::uint16_t> k(count * row_elements), v(count * row_elements);
            for (std::uint32_t r = 0; r < count; ++r)
                for (std::uint32_t h = 0; h < g.kv_heads; ++h) {
                    const auto kb = canonical(g, rows[slot][first + r].seed, layer, h, bt::kPlaneK);
                    const auto vb = canonical(g, rows[slot][first + r].seed, layer, h, bt::kPlaneV);
                    std::copy(kb.begin(), kb.end(), k.begin() + static_cast<std::ptrdiff_t>((r * g.kv_heads + h) * g.head_dim));
                    std::copy(vb.begin(), vb.end(), v.begin() + static_cast<std::ptrdiff_t>((r * g.kv_heads + h) * g.head_dim));
                }
            require(bt::append_rows_reference(view(slot, layer), first, count, k.data(), v.data()) == 0U,
                "rows append to BF16 pages");
        }
        return true;
    }
    void seal(std::uint32_t slot) {
        const auto& g = geometry();
        const auto pending = pool.seal_pending(slot);
        for (std::uint32_t b = pending.first; b < pending.end; ++b) keys[slot].push_back(next_seed++);
        for (std::uint32_t layer = 0; layer < g.layers; ++layer) {
            std::vector<std::uint16_t> bits(std::size_t{pending.count()} * g.index_elements);
            for (std::uint32_t b = pending.first; b < pending.end; ++b)
                for (std::uint32_t e = 0; e < g.index_elements; ++e)
                    bits[std::size_t{b - pending.first} * g.index_elements + e] = key_bits(keys[slot][b], layer, e);
            bt::seal_index_reference(view(slot, layer), pending, bits.data());
        }
        pool.seal(slot, pending.end);
    }
    // Run every pending demotion; returns the number run.
    std::uint32_t drain(std::uint32_t slot) {
        std::uint32_t count = 0;
        while (const auto move = pool.demote_next(slot)) {
            require(move->live_tokens == kTokens, "a demoted page is complete");
            status |= bt::demote_page_reference(bt::demote_view(bf16_arena.data(), int8_arena.data(), layout, *move));
            ++count;
        }
        demotions += count;
        return count;
    }
    std::uint32_t commit(std::uint32_t slot, std::uint32_t length) {
        pool.commit(slot, length);
        return drain(slot);
    }
    // Append, seal and commit `count` rows in steps of at most `step` rows (the provision protocol); returns the
    // demotions run.
    std::uint32_t fill(std::uint32_t slot, std::uint32_t count, std::uint32_t step = kTokens) {
        std::uint32_t ran = 0;
        while (count != 0U) {
            const std::uint32_t chunk = std::min(count, step);
            require(append(slot, chunk), "a provisioned step is never refused");
            seal(slot);
            ran += commit(slot, pool.length(slot));
            count -= chunk;
        }
        return ran;
    }
    bool truncate(std::uint32_t slot, std::uint32_t length) {
        const auto move = pool.truncate(slot, length);
        rows[slot].resize(length);
        keys[slot].resize(pool.sealed_blocks(slot));
        if (!move) return false;
        require(move->live_tokens == length % kTokens && move->logical_page == length / kTokens, "promotion of the tail page");
        bt::promote_page_reference(bt::promote_view(int8_arena.data(), bf16_arena.data(), layout, *move));
        for (std::uint32_t p = move->logical_page * kTokens; p < length; ++p) ++rows[slot][p].level;
        ++promotions;
        return true;
    }
    // Reader value bits of (position, layer, head, plane) by the model.
    std::vector<std::uint32_t> expected(std::uint32_t slot, std::uint32_t position, std::uint32_t layer, std::uint32_t head,
        std::uint32_t plane) {
        const auto bits = stored_bits(geometry(), rows[slot][position], layer, head, plane);
        std::vector<std::uint32_t> out(bits.size());
        if (pool.kind_of(slot, position) == LayoutKind::turbo_int8) {
            const auto q = encode(bits);
            for (std::size_t f = 0; f < bits.size(); ++f) out[f] = bits_of(q8::decode(q.codes[f], q.scale));
        } else {
            for (std::size_t f = 0; f < bits.size(); ++f) out[f] = std::uint32_t{bits[f]} << 16U;
        }
        return out;
    }
    // Every live row and every sealed key of the slot against the model, through the gather reference.
    void verify(std::uint32_t slot, const std::string& what) {
        const auto& g = geometry();
        const std::uint32_t length = pool.length(slot);
        require(rows[slot].size() == length, what + ": model length");
        const std::size_t row_elements = std::size_t{g.kv_heads} * g.head_dim;
        std::vector<float> k(length * row_elements), v(length * row_elements);
        for (std::uint32_t layer = 0; layer < g.layers; ++layer) {
            const auto layer_view = view(slot, layer);
            bt::gather_rows_reference(layer_view, 0U, length, k.data(), v.data());
            for (std::uint32_t p = 0; p < length; ++p)
                for (std::uint32_t h = 0; h < g.kv_heads; ++h) {
                    const auto ek = expected(slot, p, layer, h, bt::kPlaneK), ev = expected(slot, p, layer, h, bt::kPlaneV);
                    for (std::uint32_t f = 0; f < g.head_dim; ++f) {
                        const std::size_t at = (std::size_t{p} * g.kv_heads + h) * g.head_dim + f;
                        require(bits_of(k[at]) == ek[f], what + ": K reader bits at position " + std::to_string(p));
                        require(bits_of(v[at]) == ev[f], what + ": V reader bits at position " + std::to_string(p));
                    }
                }
            for (std::uint32_t b = 0; b < pool.sealed_blocks(slot); ++b)
                for (std::uint32_t e = 0; e < g.index_elements; ++e)
                    require(bt::load_index_bits(layer_view, b, e) == key_bits(keys[slot][b], layer, e),
                        what + ": sealed key bits of block " + std::to_string(b));
        }
    }
};

// Kinds a slot must have when it only ever moved forward and every pending demotion ran.
void require_forward_kinds(Rig& rig, std::uint32_t slot, const std::string& what) {
    const auto policy = rig.pool.policy();
    const std::uint32_t pages = static_cast<std::uint32_t>(pkv::pages_for(rig.pool.length(slot)));
    const std::uint32_t committed_pages = static_cast<std::uint32_t>(pkv::pages_for(rig.pool.committed(slot)));
    for (std::uint32_t page = 0; page < pages; ++page) {
        const bool sink = page < policy.sink_pages;
        const bool recent = page + policy.recent_pages >= committed_pages;  // window of the committed length, and later pages
        require((rig.pool.kind_of_page(slot, page) == LayoutKind::exact_bf16) == (sink || recent),
            what + ": kind of page " + std::to_string(page));
    }
}

// ---- sink preservation and the sliding recent window ---------------------------------------------------------------------
void check_sink_and_sliding_window() {
    constexpr std::uint32_t kPages = 20U, kStep = 64U;
    const auto capacity = pkv::provision_pages(kDefault, kPages * kTokens, kStep);
    require(capacity == HybridPages{9U, 12U}, "provision of the run");
    Rig rig(kDefault, kSmall, capacity, 1U);
    auto& pool = rig.pool;
    std::mt19937 random(7U);
    std::vector<std::uint8_t> sink_image;
    std::vector<std::uint32_t> sink_table;
    std::uint32_t expected_demotions = 0;
    while (pool.length(0U) < kPages * kTokens) {
        const std::uint32_t room = kPages * kTokens - pool.length(0U);
        const std::uint32_t count = std::min(room, 1U + static_cast<std::uint32_t>(random() % kStep));
        const std::uint32_t before = static_cast<std::uint32_t>(pkv::demote_target(kDefault, pool.committed(0U)));
        require(rig.append(0U, count), "provisioned append");
        if (random() % 3U != 0U) rig.seal(0U);  // some pages are demoted before their last blocks seal
        const std::uint32_t ran = rig.commit(0U, pool.length(0U));
        const std::uint32_t after = static_cast<std::uint32_t>(pkv::demote_target(kDefault, pool.committed(0U)));
        require(ran == after - before, "one demotion per page that leaves the recent window");
        expected_demotions += ran;
        rig.seal(0U);
        require(pool.demote_pending(0U).count() == 0U && pool.demoted_end(0U) == after, "demotion frontier");
        require_forward_kinds(rig, 0U, "sliding window");
        // Exact accounting of every state.
        const auto resident = pkv::resident_pages(kDefault, pool.length(0U));
        require(pool.slot_pages(0U) == resident && pool.used_pages() == resident, "resident pages");
        require(pool.used_bytes() == pkv::bytes_of(rig.layout, resident) && pool.slot_bytes(0U) == pool.used_bytes(),
            "resident bytes");
        require(pool.middle_contiguous(0U), "a solo slot's middle is one ascending int8 run");
        for (std::uint32_t page = 4U; page < pool.demoted_end(0U); ++page)
            require(pool.page_table(0U)[page] == page - 4U, "int8 ids in position order");
        if (sink_image.empty() && pool.length(0U) >= 4U * kTokens && pool.sealed_blocks(0U) >= 64U) {
            sink_table.assign(pool.page_table(0U).begin(), pool.page_table(0U).begin() + 4);
            require(sink_table == std::vector<std::uint32_t>({0U, 1U, 2U, 3U}), "sink pages are the first BF16 pages");
            sink_image.assign(rig.bf16_arena.begin(), rig.bf16_arena.begin() + static_cast<std::ptrdiff_t>(4U * rig.layout.bf16.page_bytes));
        }
        if (pool.length(0U) % 256U < count) rig.verify(0U, "sliding window");
    }
    rig.verify(0U, "sliding window end");
    require(rig.demotions == expected_demotions && rig.demotions == kPages - 8U && rig.promotions == 0U && rig.status == 0U,
        "12 of 20 pages were demoted, none promoted");
    // Sink preservation: the four sink pages never moved and not one byte of them changed (rows and index trailer).
    require(!sink_image.empty() && std::equal(sink_table.begin(), sink_table.end(), pool.page_table(0U).begin()),
        "sink pages keep their physical pages");
    require(std::memcmp(sink_image.data(), rig.bf16_arena.data(), sink_image.size()) == 0, "sink bytes are untouched");
    for (std::uint32_t p = 0; p < 4U * kTokens; ++p)
        require(pool.kind_of(0U, p) == LayoutKind::exact_bf16, "sink positions are BF16");
    // The recent window is the last four pages and its rows are the canonical bits at the exact_bf16 address.
    const auto& g = kSmall;
    for (std::uint32_t p = 16U * kTokens; p < kPages * kTokens; p += 37U) {
        const auto layer_view = rig.view(0U, 1U);
        const auto bits = canonical(g, rig.rows[0][p].seed, 1U, 1U, bt::kPlaneV);
        const std::uint8_t* page = rig.bf16_arena.data() + rig.layout.bf16.layer_page_offset(pool.page_of(0U, p), 1U);
        require(page == layer_view.bf16_page(p) && !layer_view.is_int8(p), "window page address");
        for (std::uint32_t f = 0; f < g.head_dim; ++f) {
            const std::uint8_t* at = page + rig.layout.bf16.v_offset + 2U * bt::v_element(g, p % kTokens, 1U, f);
            require(static_cast<std::uint16_t>(at[0] | (at[1] << 8U)) == bits[f], "window rows hold the canonical bits");
        }
    }
    require(pool.peak_pages().bf16 <= capacity.bf16 && pool.peak_pages().int8 == capacity.int8, "peaks within the provision");

    // The BF16 provision is reached exactly: a page-aligned committed length plus one full step.
    Rig tight(kDefault, kSmall, pkv::provision_pages(kDefault, 30U * kTokens, 3U * kTokens), 1U);
    for (std::uint32_t pages = 3U; pages <= 12U; pages += 3U) {
        require(tight.append(0U, 3U * kTokens), "a step of three pages");
        tight.commit(0U, pages * kTokens);
    }
    require(tight.demotions == 4U && tight.pool.used_pages() == HybridPages{8U, 4U}, "steady state at an aligned length");
    require(tight.append(0U, 3U * kTokens) && tight.pool.used_pages() == HybridPages{11U, 4U} &&
            tight.pool.free_pages().bf16 == 0U, "the step fills the BF16 arena exactly");
    require(!tight.pool.append(0U, 1U) && tight.pool.length(0U) == 15U * kTokens, "one row more is refused, nothing changes");
    require(tight.commit(0U, 15U * kTokens) == 3U && tight.pool.used_pages() == HybridPages{8U, 7U}, "the pass frees the step");
}

// ---- a demoted page is the turbo_int8 page of the same canonical rows -----------------------------------------------------
void check_demoted_page_bytes() {
    for (const auto& g : {kSmall, pkv::Geometry{2U, 3U, 48U, 7U}}) {
        constexpr std::uint32_t kPages = 11U;
        Rig rig(HybridPagePolicy{2U, 3U}, g, pkv::provision_pages(HybridPagePolicy{2U, 3U}, kPages * kTokens, kTokens), 1U);
        for (std::uint32_t page = 0; page < kPages; ++page) {
            require(rig.append(0U, kTokens, page == 3U ? std::uint32_t{kNonFinite} : std::uint32_t{kClasses}), "append");
            rig.seal(0U);
            rig.commit(0U, rig.pool.length(0U));
        }
        require(rig.pool.demoted_end(0U) == kPages - 3U && rig.status == q8::status_nonfinite, "middle pages 2 .. 7");
        // The same rows stored directly in the int8 form of the plain pool.
        const auto turbo = pkv::make_layout(LayoutKind::turbo_int8, g);
        pkv::PagedKvIndexPool plain(pkv::PoolConfig{turbo, kPages, 1U});
        std::vector<std::uint8_t> arena(std::size_t{kPages} * turbo.page_bytes, std::uint8_t{0xa5U});
        plain.open(0U);
        require(plain.append(0U, kPages * kTokens), "plain append");
        for (std::uint32_t layer = 0; layer < g.layers; ++layer) {
            const bt::LayerView plain_view{arena.data(), plain.page_table(0U).data(), turbo, layer};
            for (std::uint32_t p = 0; p < kPages * kTokens; ++p)
                for (std::uint32_t h = 0; h < g.kv_heads; ++h) {
                    const auto k = canonical(g, rig.rows[0][p].seed, layer, h, bt::kPlaneK);
                    const auto v = canonical(g, rig.rows[0][p].seed, layer, h, bt::kPlaneV);
                    (void)bt::store_head_row<LayoutKind::turbo_int8>(plain_view.page(p), turbo, p % kTokens, h, k.data(), v.data());
                }
            for (std::uint32_t page = 2U; page < kPages - 3U; ++page) {
                const std::uint8_t* direct = plain_view.page(page * kTokens);
                const std::uint8_t* demoted = rig.view(0U, layer).int8_page(page * kTokens);
                require(std::memcmp(demoted, direct, std::size_t{turbo.index_offset}) == 0,
                    "K codes, V codes and FP32 scales equal the int8 form byte for byte");
            }
        }
        rig.verify(0U, "demoted pages");
    }
}

// ---- rollback of rejected draft rows across a page boundary -----------------------------------------------------------------
void check_draft_rollback() {
    Rig rig(kDefault, kSmall, pkv::provision_pages(kDefault, 14U * kTokens, 2U * kTokens), 1U);
    auto& pool = rig.pool;
    // 9 pages less 3 rows committed: last page 8, window 5 .. 8, middle = page 4.
    const std::uint32_t committed = 9U * kTokens - 3U;
    require(rig.fill(0U, committed) == 1U && pool.demoted_end(0U) == 5U, "page 4 is the middle");
    rig.verify(0U, "before the draft");
    const auto table = std::vector<std::uint32_t>(pool.page_table(0U).begin(), pool.page_table(0U).end());
    const auto epoch = pool.table_epoch(0U);
    const std::vector<std::uint8_t> bf16_before = rig.bf16_arena, int8_before = rig.int8_arena;
    const auto sealed = pool.sealed_blocks(0U);

    // A draft of 10 rows (some non-finite) crosses into page 9: the length window would now start at page 6.
    require(rig.append(0U, 4U) && rig.append(0U, 6U, kNonFinite), "draft rows");
    rig.seal(0U);
    require(pool.length(0U) == committed + 10U && pool.committed(0U) == committed, "draft rows are not committed");
    require(pool.demote_pending(0U).count() == 0U && !pool.demote_next(0U), "a draft never demotes a page");
    require(pool.kind_of_page(0U, 5U) == LayoutKind::exact_bf16, "page 5 stays BF16 under the draft");
    require(pool.slot_pages(0U) == pkv::resident_pages(kDefault, committed, 10U) && pool.slot_pages(0U) == HybridPages{9U, 1U},
        "the draft page is BF16");
    rig.verify(0U, "with the draft");

    // Rejected: back to the committed length. No page moves; the int8 arena and every committed BF16 byte are untouched.
    require(!rig.truncate(0U, committed), "a draft rollback promotes nothing");
    require(pool.length(0U) == committed && pool.committed(0U) == committed && pool.sealed_blocks(0U) == sealed,
        "length and seals are back");
    require(pool.table_epoch(0U) == epoch + 1U && pool.page_table(0U).size() == 10U &&
            std::equal(table.begin(), table.end(), pool.page_table(0U).begin()), "the draft page stays mapped, the table is unchanged");
    require(rig.int8_arena == int8_before, "int8 arena untouched by draft and rollback");
    for (std::uint32_t page = 0; page < 9U; ++page) {
        if (pool.kind_of_page(0U, page) != LayoutKind::exact_bf16) continue;
        const std::size_t offset = std::size_t{table[page]} * rig.layout.bf16.page_bytes;
        // Page 8 holds the 3 draft rows past the committed end: compare its committed rows through the reader below.
        if (page < 8U)
            require(std::memcmp(rig.bf16_arena.data() + offset, bf16_before.data() + offset, rig.layout.bf16.page_bytes) == 0,
                "committed BF16 pages are byte for byte as before the draft");
    }
    rig.verify(0U, "after the rollback");
    // A second rollback at the same epoch: the table does not move again.
    const auto epoch_after = pool.table_epoch(0U);
    require(rig.append(0U, 70U) && pool.table_epoch(0U) == epoch_after + 1U, "a longer draft maps one more page");
    require(!rig.truncate(0U, committed + 2U) && pool.table_epoch(0U) == epoch_after + 1U, "rollback keeps the epoch");
    // Partial acceptance: two of the draft rows are committed, the rest rejected; still inside page 8.
    require(rig.commit(0U, committed + 2U) == 0U, "no page left the window");
    rig.verify(0U, "partial acceptance");

    // New rows overwrite the rejected ones and cross the boundary for real: now page 5 leaves the window.
    require(rig.append(0U, 9U), "accepted rows");
    rig.seal(0U);
    require(rig.commit(0U, pool.length(0U)) == 1U && pool.demoted_end(0U) == 6U, "page 5 is demoted by the committed length");
    require(pool.kind_of_page(0U, 5U) == LayoutKind::turbo_int8 && rig.status == 0U,
        "the rejected non-finite draft rows never reached an int8 page");
    require_forward_kinds(rig, 0U, "after the accepted step");
    rig.verify(0U, "after the accepted step");
    require(pool.trim(0U) == 1U && pool.slot_pages(0U) == pkv::resident_pages(kDefault, pool.length(0U)), "trim returns the draft page");
    rig.verify(0U, "after trim");
}

// ---- rewind below the committed length: release, frontier, promotion of a partial int8 tail ---------------------------------
void check_rewind() {
    const auto capacity = pkv::provision_pages(kDefault, 16U * kTokens, kTokens);
    Rig rig(kDefault, kSmall, capacity, 1U);
    auto& pool = rig.pool;
    require(rig.fill(0U, 16U * kTokens - 5U) == 8U && pool.demoted_end(0U) == 12U, "middle = pages 4 .. 11");
    // (a) inside the BF16 window: nothing changes kind, pages stay mapped.
    require(!rig.truncate(0U, 13U * kTokens + 9U) && pool.demoted_end(0U) == 12U && pool.page_table(0U).size() == 16U &&
            pool.committed(0U) == 13U * kTokens + 9U, "rewind inside the window");
    rig.verify(0U, "rewind inside the window");
    // (b) to a page boundary at the frontier: nothing to promote, nothing released.
    require(!rig.truncate(0U, 12U * kTokens) && pool.demoted_end(0U) == 12U && pool.page_table(0U).size() == 16U,
        "rewind to the frontier boundary");
    require(pool.trim(0U) == 4U && pool.used_pages() == HybridPages{4U, 8U}, "trim after the rewind");
    // The recent window of the shorter prefix is int8 until new pages arrive: its rows keep their int8 values.
    require(rig.fill(0U, 2U * kTokens + 10U) == 0U, "rows after the rewind are BF16");
    require(pool.demote_pending(0U).count() == 0U && pool.kind_of_page(0U, 11U) == LayoutKind::turbo_int8 &&
            pool.kind_of_page(0U, 12U) == LayoutKind::exact_bf16, "int8 pages inside the window stay int8");
    rig.verify(0U, "append after the boundary rewind");
    // (c) into the middle of an int8 page: the pages past it go back, the page is promoted.
    const std::uint32_t length = 9U * kTokens + 21U;
    const auto epoch = pool.table_epoch(0U);
    require(rig.truncate(0U, length) && rig.promotions == 1U, "partial int8 tail page is promoted");
    require(pool.demoted_end(0U) == 9U && pool.kind_of_page(0U, 9U) == LayoutKind::exact_bf16 &&
            pool.kind_of_page(0U, 8U) == LayoutKind::turbo_int8 && pool.page_table(0U).size() == 10U &&
            pool.table_epoch(0U) > epoch, "frontier at the tail page");
    require(pool.used_pages() == HybridPages{5U, 5U} && pool.slot_pages(0U) == pool.used_pages() &&
            pool.committed(0U) == length && pool.length(0U) == length, "pages past the new end were released");
    rig.verify(0U, "promoted tail");  // live rows = BF16 of the int8 reader value, bit for bit
    // The promoted rows differ from their int8 reader value by the BF16 rounding only (within half a BF16 ulp).
    {
        const auto row = rig.rows[0][9U * kTokens + 3U];
        const auto before = encode(canonical(kSmall, row.seed, 0U, 0U, bt::kPlaneK));
        const auto after = stored_bits(kSmall, row, 0U, 0U, bt::kPlaneK);
        for (std::uint32_t f = 0; f < kSmall.head_dim; ++f) {
            const float q = q8::decode(before.codes[f], before.scale), b = bf16_to_float(after[f]);
            // half a BF16 ulp: 2^-8 relative for normals, 2^-134 absolute in the BF16 subnormal range
            require(std::fabs(b - q) <= std::max(std::fabs(q) * 0x1p-8F, 0x1p-134F), "promotion is one BF16 rounding of the int8 value");
        }
    }
    // New rows append to the promoted page in BF16; later the page is demoted again like any other.
    require(rig.fill(0U, 6U * kTokens) == 3U && pool.demoted_end(0U) == 12U, "the promoted page leaves the window again");
    rig.verify(0U, "promoted page demoted again");
    require(pool.used_pages() == pkv::resident_pages(kDefault, pool.length(0U)), "accounting after the cycle");
    // (d) into the sink: every middle page goes back, nothing is promoted.
    require(!rig.truncate(0U, 2U * kTokens + 7U) && pool.used_pages() == HybridPages{3U, 0U} && pool.demoted_end(0U) == 4U,
        "rewind into the sink");
    rig.verify(0U, "rewind into the sink");
    // (e) to the first middle page boundary and to the middle of the first middle page.
    require(rig.fill(0U, 13U * kTokens) == 8U && pool.length(0U) == 15U * kTokens + 7U, "regrow to 16 pages");
    require(rig.truncate(0U, 4U * kTokens + 1U) && pool.demoted_end(0U) == 4U && pool.used_pages() == HybridPages{5U, 0U},
        "first middle page promoted");
    rig.verify(0U, "first middle page promoted");
    require(rig.fill(0U, 11U * kTokens + 60U) == 8U && pool.page_table(0U).size() == 16U, "regrow again");
    require(!rig.truncate(0U, 4U * kTokens) && pool.used_pages() == HybridPages{4U, 0U}, "rewind to the sink boundary");
    require(pool.peak_pages().bf16 <= capacity.bf16 && pool.peak_pages().int8 <= capacity.int8, "rewinds stay inside the provision");
    pool.close(0U);
    require(pool.used_pages() == HybridPages{0U, 0U}, "close returns both arenas");
}

// ---- a rewind whose promotion has no BF16 page: refused before anything changes ------------------------------------------
// Everything a caller can observe of a pool: every slot and both arenas.
struct PoolState {
    struct SlotState {
        bool open = false;
        std::uint32_t length = 0, committed = 0, sealed = 0, demoted_end = 0;
        std::uint64_t epoch = 0;
        std::vector<std::uint32_t> table;
        std::vector<LayoutKind> kinds;
        friend bool operator==(const SlotState&, const SlotState&) = default;
    };
    std::vector<SlotState> slots;
    HybridPages used, free, peak, committed;
    friend bool operator==(const PoolState&, const PoolState&) = default;
};
PoolState state_of(const pkv::HybridPagedKvPool& pool) {
    PoolState state;
    for (std::uint32_t slot = 0; slot < pool.slots(); ++slot) {
        PoolState::SlotState s;
        s.open = pool.is_open(slot);
        s.epoch = pool.table_epoch(slot);
        if (s.open) {
            s.length = pool.length(slot);
            s.committed = pool.committed(slot);
            s.sealed = pool.sealed_blocks(slot);
            s.demoted_end = pool.demoted_end(slot);
            s.table.assign(pool.page_table(slot).begin(), pool.page_table(slot).end());
            for (std::uint32_t page = 0; page < s.table.size(); ++page) s.kinds.push_back(pool.kind_of_page(slot, page));
        }
        state.slots.push_back(std::move(s));
    }
    state.used = pool.used_pages();
    state.free = pool.free_pages();
    state.peak = pool.peak_pages();
    state.committed = pool.committed_pages();
    return state;
}

void check_rewind_without_bf16_page() {
    constexpr HybridPagePolicy kPolicy{1U, 1U};
    // (a) Two slots, 6 BF16 pages (provision_pages() of one slot is 3: the arena is oversubscribed), data checked.
    {
        Rig rig(kPolicy, kSmall, HybridPages{6U, 4U}, 2U);
        auto& pool = rig.pool;
        require(rig.fill(0U, 6U * kTokens) == 4U && pool.demoted_end(0U) == 5U && pool.used_pages() == HybridPages{2U, 4U},
            "slot 0: sink page, middle pages 1 .. 4, one recent page");
        // Rewind to a page boundary inside the middle (the header's own advice): the table now ends at the frontier.
        require(!rig.truncate(0U, 4U * kTokens) && pool.page_table(0U).size() == 4U && pool.demoted_end(0U) == 4U &&
                pool.used_pages() == HybridPages{1U, 3U}, "slot 0: boundary rewind, no BF16 page past the frontier");
        require(!pool.promotion_blocked(0U, 4U * kTokens - 1U), "a free BF16 page: the promotion is possible");
        // The other slot takes every free BF16 page (draft rows, so they can be rolled back below).
        require(rig.append(1U, 5U * kTokens) && pool.free_pages().bf16 == 0U && !pool.append(1U, 1U), "slot 1 holds the BF16 arena");
        rig.seal(1U);
        rig.verify(0U, "before the refused rewind");

        const auto before = state_of(pool);
        const std::vector<std::uint8_t> bf16_before = rig.bf16_arena, int8_before = rig.int8_arena;
        for (const std::uint32_t length : {4U * kTokens - 1U, 3U * kTokens + 1U, 2U * kTokens + 33U, kTokens + 1U}) {
            require(pool.promotion_blocked(0U, length), "promotion_blocked() names the refusal");
            bool refused = false;
            try {
                (void)pool.truncate(0U, length);
            } catch (const std::runtime_error& error) {
                refused = std::string(error.what()).find("no BF16 page") != std::string::npos;
            }
            require(refused, "a rewind that needs a BF16 page the arena does not have throws std::runtime_error");
            require(state_of(pool) == before, "a refused rewind changes no length, committed length, seal count, epoch, "
                "frontier, page table, page kind or arena count");
            require(rig.bf16_arena == bf16_before && rig.int8_arena == int8_before, "a refused rewind writes no page");
        }
        require(pool.length(0U) == 4U * kTokens && pool.committed(0U) == 4U * kTokens && pool.sealed_blocks(0U) == 64U &&
                pool.kind_of_page(0U, 3U) == LayoutKind::turbo_int8 && pool.slot_pages(0U) == HybridPages{1U, 3U},
            "slot 0 is the slot it was");
        require(throws([&] { (void)pool.truncate(0U, 4U * kTokens + 1U); }) && state_of(pool) == before,
            "truncate past the end changes nothing either");
        rig.verify(0U, "after the refused rewinds");
        rig.verify(1U, "the other slot after the refused rewinds");
        // The refusals that need no BF16 page still run: a page boundary, and the sink.
        require(!pool.promotion_blocked(0U, 3U * kTokens) && !pool.promotion_blocked(0U, 17U) && !pool.promotion_blocked(0U, 0U),
            "boundary and sink rewinds need no BF16 page");
        // The slot is still usable: its next row is refused for want of a page (not appended to an int8 page), and once
        // the other slot gives a BF16 page back the same rewind runs and promotes.
        require(!pool.append(0U, 1U) && state_of(pool) == before, "no BF16 page: the append is refused too");
        require(!rig.truncate(1U, 4U * kTokens) && pool.trim(1U) == 1U && pool.free_pages().bf16 == 1U, "slot 1 returns one page");
        require(!pool.promotion_blocked(0U, 4U * kTokens - 1U) && rig.truncate(0U, 4U * kTokens - 1U) && rig.promotions == 1U,
            "the rewind runs once a BF16 page is free");
        require(pool.length(0U) == 4U * kTokens - 1U && pool.committed(0U) == 4U * kTokens - 1U && pool.demoted_end(0U) == 3U &&
                pool.kind_of_page(0U, 3U) == LayoutKind::exact_bf16 && pool.slot_pages(0U) == HybridPages{2U, 2U} &&
                pool.used_pages() == HybridPages{6U, 2U}, "promoted tail");
        rig.verify(0U, "promoted after the retry");
        rig.verify(1U, "the other slot after the retry");
        pool.close(0U);
        pool.close(1U);
        require(pool.used_pages() == HybridPages{0U, 0U} && pool.free_pages() == HybridPages{6U, 4U}, "no page leaked");
    }
    // (b) A full BF16 arena does not refuse the rewind that returns a BF16 page of its own: the tail takes that page.
    {
        Rig rig(kPolicy, kSmall, HybridPages{6U, 4U}, 2U);
        auto& pool = rig.pool;
        require(rig.fill(0U, 6U * kTokens) == 4U && rig.append(1U, 4U * kTokens) && pool.free_pages().bf16 == 0U,
            "full BF16 arena, slot 0 has one BF16 page past its frontier");
        const std::uint32_t recent_page = pool.page_table(0U)[5U];
        require(!pool.promotion_blocked(0U, 3U * kTokens + 10U) && rig.truncate(0U, 3U * kTokens + 10U),
            "the rewind's own BF16 page serves the promotion");
        require(pool.page_table(0U).size() == 4U && pool.page_table(0U)[3U] == recent_page && pool.demoted_end(0U) == 3U &&
                pool.slot_pages(0U) == HybridPages{2U, 2U} && pool.used_pages() == HybridPages{6U, 2U} &&
                pool.committed_pages().bf16 == 6U, "tail mapped to the returned page, arenas exact");
        rig.verify(0U, "promotion in a full arena");
        rig.verify(1U, "the other slot");
        pool.close(0U);
        pool.close(1U);
        require(pool.used_pages() == HybridPages{0U, 0U}, "no page leaked in a full arena");
    }
    // (c) Random traffic of three slots in an under-provisioned BF16 arena (bookkeeping only): every truncate either
    // runs or throws with the pool unchanged, and promotion_blocked() says which beforehand.
    {
        constexpr std::uint32_t kSlots = 3U, kMaxTokens = 12U * kTokens, kBf16Pages = 8U, kInt8Pages = 30U;
        const auto layout = pkv::make_hybrid_layout(kPolicy, kSmall);
        require(kSlots * pkv::provision_pages(kPolicy, kMaxTokens, kTokens).bf16 > kBf16Pages, "the BF16 arena is under-provisioned");
        pkv::HybridPagedKvPool pool(pkv::HybridPoolConfig{layout, kBf16Pages, kInt8Pages, kSlots, kMaxTokens});
        for (std::uint32_t slot = 0; slot < kSlots; ++slot) pool.open(slot);
        std::mt19937 random(354U);
        std::uint32_t refused = 0, promoted = 0, refused_appends = 0;
        for (std::uint32_t step = 0; step < 20000U; ++step) {
            const std::uint32_t slot = static_cast<std::uint32_t>(random() % kSlots);
            const std::uint32_t length = pool.length(slot), committed = pool.committed(slot);
            const std::uint32_t action = static_cast<std::uint32_t>(random() % 100U);
            const auto before = state_of(pool);
            if (action < 30U) {
                if (!pool.append(slot, 1U + static_cast<std::uint32_t>(random() % 100U))) {
                    require(state_of(pool) == before, "a refused append changes nothing");
                    ++refused_appends;
                }
            } else if (action < 70U) {
                pool.commit(slot, committed + static_cast<std::uint32_t>(random() % (length - committed + 1U)));
                while (pool.demote_next(slot)) {}
            } else if (action < 88U) {
                // Rewinds of up to three pages, half of them to a page boundary (the state whose next rewind needs a page).
                std::uint32_t target = length - static_cast<std::uint32_t>(random() % (std::min(length, 3U * kTokens) + 1U));
                if (random() % 2U == 0U) target &= ~(kTokens - 1U);
                // A slot whose table ends at its frontier (after such a boundary rewind) mostly rewinds into its last
                // int8 page next: the rewind that needs a BF16 page and returns none.
                if (pool.page_table(slot).size() == pool.demoted_end(slot) && length > kPolicy.sink_pages * kTokens && random() % 4U != 0U)
                    target = length - 1U - static_cast<std::uint32_t>(random() % (kTokens - 1U));
                const bool blocked = pool.promotion_blocked(slot, target);
                require(state_of(pool) == before, "promotion_blocked() only reads");
                bool threw = false;
                try {
                    promoted += pool.truncate(slot, target) ? 1U : 0U;
                } catch (const std::runtime_error&) {
                    threw = true;
                }
                require(threw == blocked, "promotion_blocked() predicts the refusal");
                if (threw) {
                    require(state_of(pool) == before, "a refused rewind changes nothing under random traffic");
                    ++refused;
                } else {
                    require(pool.length(slot) == target && pool.committed(slot) == std::min(committed, target), "the rewind ran");
                }
            } else if (action < 94U) {
                (void)pool.trim(slot);
            } else if (action < 99U) {
                // Draft rows of one slot take every free BF16 page (refused, with nothing changed, past the slot bound).
                if (!pool.append(slot, static_cast<std::uint32_t>(pool.free_pages().bf16) * kTokens))
                    require(state_of(pool) == before, "a refused append changes nothing");
            } else {
                pool.close(slot);
                pool.open(slot);
            }
            // Invariants of every state, refused call or not.
            const std::uint32_t now = pool.length(slot);
            require(pool.page_table(slot).size() >= pkv::pages_for(now) && pool.demoted_end(slot) >= kPolicy.sink_pages &&
                    pool.demoted_end(slot) <= std::max<std::uint64_t>(kPolicy.sink_pages, pkv::pages_for(pool.committed(slot))),
                "mapped pages and frontier range");
            require(pool.kind_of(slot, now) == LayoutKind::exact_bf16, "the next row never goes to an int8 page");
            HybridPages sum;
            std::vector<int> owner_bf16(kBf16Pages, 0), owner_int8(kInt8Pages, 0);
            for (std::uint32_t s = 0; s < kSlots; ++s) {
                sum.bf16 += pool.slot_pages(s).bf16;
                sum.int8 += pool.slot_pages(s).int8;
                for (std::uint32_t page = 0; page < pool.page_table(s).size(); ++page)
                    ++(pool.kind_of_page(s, page) == LayoutKind::turbo_int8 ? owner_int8 : owner_bf16)[pool.page_table(s)[page]];
            }
            require(sum == pool.used_pages() && sum.bf16 <= kBf16Pages && sum.int8 <= kInt8Pages, "pool totals are the slots' sum");
            require(std::all_of(owner_bf16.begin(), owner_bf16.end(), [](int n) { return n <= 1; }) &&
                    std::all_of(owner_int8.begin(), owner_int8.end(), [](int n) { return n <= 1; }), "pages have one owner");
        }
        require(refused >= 10U && promoted >= 100U && refused_appends >= 100U,
            "the under-provisioned traffic refused and promoted: " + std::to_string(refused) + " refused rewinds, " +
                std::to_string(promoted) + " promotions, " + std::to_string(refused_appends) + " refused appends");
        for (std::uint32_t slot = 0; slot < kSlots; ++slot) pool.close(slot);
        require(pool.used_pages() == HybridPages{0U, 0U}, "no page leaked under random traffic");
    }
}

// ---- small, large, zero and non-finite BF16 rows -------------------------------------------------------------------------------
void check_value_range() {
    // One page per class, three times: the pages land in the sink (0 .. 3), the middle and the recent window.
    constexpr std::uint32_t kPages = 3U * kClasses;
    Rig rig(kDefault, kSmall, pkv::provision_pages(kDefault, kPages * kTokens, kTokens), 1U);
    auto& pool = rig.pool;
    for (std::uint32_t page = 0; page < kPages; ++page) {
        require(rig.append(0U, kTokens, (page + 5U) % kClasses), "append");
        rig.seal(0U);
        rig.commit(0U, pool.length(0U));
    }
    require(rig.status == q8::status_nonfinite && pool.demoted_end(0U) == kPages - 4U, "non-finite middle rows are flagged");
    rig.verify(0U, "value range");
    const auto& g = kSmall;
    bool seen[kClasses][2] = {};
    std::vector<float> k(std::size_t{g.kv_heads} * g.head_dim), v(k.size());
    for (std::uint32_t p = 0; p < kPages * kTokens; p += 5U) {
        const std::uint32_t cls = rig.rows[0][p].seed % kClasses;
        const bool int8 = pool.kind_of(0U, p) == LayoutKind::turbo_int8;
        seen[cls][int8 ? 1 : 0] = true;
        for (std::uint32_t layer = 0; layer < g.layers; ++layer) {
            bt::gather_rows_reference(rig.view(0U, layer), p, 1U, k.data(), v.data());
            for (std::uint32_t h = 0; h < g.kv_heads; ++h)
                for (const std::uint32_t plane : {bt::kPlaneK, bt::kPlaneV}) {
                    const auto bits = canonical(g, rig.rows[0][p].seed, layer, h, plane);
                    const float* got = (plane == bt::kPlaneK ? k.data() : v.data()) + std::size_t{h} * g.head_dim;
                    float amax = 0.0F;
                    bool finite = true;
                    for (const auto b : bits) {
                        const float x = bf16_to_float(b);
                        finite = finite && std::isfinite(x);
                        amax = std::max(amax, std::fabs(x));
                    }
                    for (std::uint32_t f = 0; f < g.head_dim; ++f) {
                        const float x = bf16_to_float(bits[f]);
                        if (!int8) {
                            // BF16 pages: every bit pattern survives, NaN payloads and infinities included.
                            require(bits_of(got[f]) == std::uint32_t{bits[f]} << 16U, "BF16 page keeps the bits");
                        } else if (!finite) {
                            require(std::isnan(got[f]), "non-finite row in, non-finite row out");
                        } else if (cls == kZero) {
                            require(bits_of(got[f]) == 0U && (bits[f] & 0x7fffU) == 0U, "a row of +0.0 and -0.0 reads +0.0");
                        } else {
                            // Finite rows of any amplitude: a finite reader value within half a step of the stored value.
                            const float step = amax / 127.0F;
                            require(std::isfinite(got[f]) && step > 0.0F, "finite non-zero scale");
                            require(std::fabs(got[f] - x) <= 0.5F * step * 1.0001F, "int8 error is at most half a step");
                        }
                    }
                    if (int8 && finite && cls != kZero) {
                        const float peak = std::fabs(*std::max_element(got, got + g.head_dim,
                            [](float a, float b) { return std::fabs(a) < std::fabs(b); }));
                        // 127 x scale: one FP32 rounding of the scale, which is 127 x 2^-150 at most when the scale is subnormal
                        require(std::fabs(peak - amax) <= std::max(amax * 1.0e-6F, 0x1p-143F), "the row maximum is kept");
                    }
                }
        }
    }
    for (std::uint32_t cls = 0; cls < kClasses; ++cls)
        require(seen[cls][0] && seen[cls][1], "every class was read from a BF16 page and from an int8 page");
    // The amplitude classes are what they say: the tiny class has a subnormal FP32 scale, the huge class is near the top.
    const auto tiny = encode(canonical(g, kTiny38 + kClasses, 0U, 0U, 0U)), huge = encode(canonical(g, kHuge38 + kClasses, 0U, 0U, 0U));
    require(tiny.scale > 0.0F && tiny.scale < std::numeric_limits<float>::min() && tiny.status == 0U, "subnormal FP32 scale");
    require(huge.scale > 1.0e35F && std::isfinite(huge.scale) && huge.status == 0U, "large FP32 scale");
}

// ---- refusals and lifecycle ---------------------------------------------------------------------------------------------------
void check_refusals() {
    const auto layout = pkv::make_hybrid_layout(HybridPagePolicy{1U, 2U}, kSmall);
    require(throws([&] { pkv::HybridPagedKvPool bad(pkv::HybridPoolConfig{layout, 4U, 4U, 0U}); }), "no slots");
    {
        auto swapped = layout;
        std::swap(swapped.bf16, swapped.int8);
        require(throws([&] { pkv::HybridPagedKvPool bad(pkv::HybridPoolConfig{swapped, 4U, 4U, 1U}); }), "layout kinds are checked");
        auto other = layout;
        other.int8 = pkv::make_layout(LayoutKind::turbo_int8, pkv::Geometry{3U, 2U, 48U, 8U});
        require(throws([&] { pkv::HybridPagedKvPool bad(pkv::HybridPoolConfig{other, 4U, 4U, 1U}); }), "one geometry");
    }
    // 5 BF16 pages, 2 int8 pages, policy sink 1 / recent 2.
    Rig rig(HybridPagePolicy{1U, 2U}, kSmall, HybridPages{5U, 2U}, 2U);
    auto& pool = rig.pool;
    require(throws([&] { pool.open(0U); }) && throws([&] { (void)pool.length(2U); }), "slot state is checked");
    require(rig.append(0U, 5U * kTokens) && !pool.append(0U, 1U) && !pool.append(1U, 1U), "BF16 arena exhausted");
    require(pool.length(0U) == 5U * kTokens && pool.length(1U) == 0U && pool.page_table(1U).empty(), "a refused append changes nothing");
    require(throws([&] { pool.commit(0U, 5U * kTokens + 1U); }) && throws([&] { (void)pool.truncate(0U, 5U * kTokens + 1U); }),
        "commit and truncate ranges");
    require(rig.commit(0U, 5U * kTokens) == 2U && pool.used_pages() == HybridPages{3U, 2U}, "pages 1 and 2 demoted");
    require(throws([&] { pool.commit(0U, 100U); }), "the committed length does not go back through commit");
    // An append that addresses a middle page is refused by the store itself and writes nothing.
    {
        const std::vector<std::uint8_t> bf16_before = rig.bf16_arena, int8_before = rig.int8_arena;
        std::vector<std::uint16_t> k(std::size_t{80U} * kSmall.kv_heads * kSmall.head_dim, std::uint16_t{0x3f80U});
        const auto layer_view = rig.view(0U, 0U);
        require(bt::append_rows_reference(layer_view, 70U, 1U, k.data(), k.data()) == bt::kStatusPageKind &&
                bt::append_rows_reference(layer_view, 60U, 10U, k.data(), k.data()) == bt::kStatusPageKind &&
                bt::append_rows_reference(layer_view, 3U * kTokens - 1U, 2U, k.data(), k.data()) == bt::kStatusPageKind,
            "append into the middle is refused");
        require(rig.bf16_arena == bf16_before && rig.int8_arena == int8_before, "a refused store writes nothing");
        require(layer_view.appendable(0U, 64U) && layer_view.appendable(3U * kTokens, 128U) && layer_view.appendable(70U, 0U) &&
                !layer_view.appendable(0U, 65U), "appendable ranges");
    }
    // int8 arena exhausted: the page stays BF16 and readable, the demotion stays pending, and runs once a page is free.
    require(rig.append(0U, kTokens), "one more page");
    pool.commit(0U, 6U * kTokens);
    require(pool.demote_pending(0U).count() == 1U && !pool.demote_next(0U) && pool.demoted_end(0U) == 3U &&
            pool.kind_of_page(0U, 3U) == LayoutKind::exact_bf16 && pool.used_pages() == HybridPages{4U, 2U},
        "a demotion without a free int8 page changes nothing");
    rig.verify(0U, "pending demotion");
    // The second slot uses the BF16 page the first can spare; closing a slot returns both arenas.
    require(rig.append(1U, 30U) && !pool.append(1U, 64U), "second slot takes the last BF16 page");
    rig.verify(1U, "second slot");
    pool.close(0U);
    require(pool.used_pages() == HybridPages{1U, 0U} && !pool.is_open(0U) && pool.slot_pages(0U) == HybridPages{0U, 0U},
        "close returns the pages of both kinds");
    require(pool.capacity_pages() == HybridPages{5U, 2U} && pool.capacity_bytes() ==
                5U * layout.bf16.page_bytes + 2U * layout.int8.page_bytes && pool.peak_pages() == HybridPages{5U, 2U} &&
            pool.committed_pages() == HybridPages{5U, 2U}, "capacity and peaks");
    // The slot bound of the page table.
    pkv::HybridPagedKvPool bounded(pkv::HybridPoolConfig{layout, 8U, 8U, 1U, 100U});
    bounded.open(0U);
    require(bounded.append(0U, 100U) && !bounded.append(0U, 1U) && !bounded.append(0U, 0xffffffffU), "slot token bound");
}

// ---- exact provisioning under random multi-slot traffic (bookkeeping only) -------------------------------------------------------
void check_provisioning() {
    std::mt19937 random(2026U);
    std::uint64_t actions = 0, rewinds = 0, promotions = 0, demotions = 0;
    for (const auto& policy : {kDefault, HybridPagePolicy{0U, 1U}, HybridPagePolicy{2U, 3U}, HybridPagePolicy{1U, 6U}, HybridPagePolicy{9U, 2U}}) {
        constexpr std::uint32_t kSlots = 3U, kMaxTokens = 40U * kTokens + 17U, kStep = 100U;
        const auto slot_pages = pkv::provision_pages(policy, kMaxTokens, kStep);
        const auto layout = pkv::make_hybrid_layout(policy, kSmall);
        pkv::HybridPagedKvPool pool(pkv::HybridPoolConfig{layout, static_cast<std::uint32_t>(kSlots * slot_pages.bf16),
            static_cast<std::uint32_t>(kSlots * slot_pages.int8), kSlots, kMaxTokens});
        std::vector<bool> forward(kSlots, true);  // no rewind below the committed length since the slot opened
        for (std::uint32_t slot = 0; slot < kSlots; ++slot) pool.open(slot);
        for (std::uint32_t step = 0; step < 6000U; ++step, ++actions) {
            const std::uint32_t slot = static_cast<std::uint32_t>(random() % kSlots);
            const std::uint32_t length = pool.length(slot), committed = pool.committed(slot);
            const std::uint32_t action = static_cast<std::uint32_t>(random() % 1000U);
            if (action < 500U) {
                // The protocol of the provision: at most kStep rows past the committed length of the last pass.
                const std::uint32_t room = std::min(kStep - (length - committed), kMaxTokens - length);
                if (room != 0U)
                    require(pool.append(slot, 1U + static_cast<std::uint32_t>(random() % room)), "a provisioned append is never refused");
            } else if (action < 620U) {
                require(!pool.truncate(slot, committed + static_cast<std::uint32_t>(random() % (length - committed + 1U))),
                    "draft rollback");
            } else if (action < 950U) {
                pool.commit(slot, committed + static_cast<std::uint32_t>(random() % (length - committed + 1U)));
                while (pool.demote_next(slot)) ++demotions;
                require(pool.demote_pending(slot).count() == 0U, "a provisioned demotion is never refused");
            } else if (action < 965U) {
                if (committed != 0U) {
                    // Mostly shallow rewinds (inside or just below the window), some to anywhere.
                    const std::uint32_t depth = 1U + static_cast<std::uint32_t>(random() % (random() % 4U == 0U ? committed : std::min(committed, 400U)));
                    promotions += pool.truncate(slot, committed - depth) ? 1U : 0U;
                    forward[slot] = false;
                    ++rewinds;
                }
            } else if (action < 998U) {
                (void)pool.trim(slot);
            } else {
                pool.close(slot);
                pool.open(slot);
                forward[slot] = true;
            }
            // Invariants of every state.
            const auto pages = pool.slot_pages(slot);
            const std::uint32_t now = pool.length(slot), done = pool.committed(slot);
            require(pages.total() == pool.page_table(slot).size() && pages.total() >= pkv::pages_for(now), "mapped pages");
            require(pages.bf16 <= slot_pages.bf16 && pages.int8 <= slot_pages.int8, "a slot stays inside its provision");
            require(pool.demoted_end(slot) >= policy.sink_pages && pool.demoted_end(slot) <= std::max<std::uint64_t>(policy.sink_pages, pkv::pages_for(done)),
                "frontier range");
            // After a rewind to a page boundary the last row may sit in a complete int8 page; the next row never does.
            require(pool.kind_of(slot, now) == LayoutKind::exact_bf16, "the next row goes to a BF16 page");
            if (forward[slot] && now != 0U)
                require(pool.kind_of(slot, now - 1U) == LayoutKind::exact_bf16, "the last row of a forward slot is in a BF16 page");
            if (forward[slot] && pool.demote_pending(slot).count() == 0U)
                require(pages.int8 == pkv::resident_pages(policy, done).int8, "middle pages of a forward slot are exact");
            HybridPages sum;
            for (std::uint32_t s = 0; s < kSlots; ++s) {
                sum.bf16 += pool.slot_pages(s).bf16;
                sum.int8 += pool.slot_pages(s).int8;
            }
            require(sum == pool.used_pages() && pool.used_bytes() == pkv::bytes_of(layout, sum), "pool totals are the slots' sum");
        }
        // No physical page is owned twice.
        std::vector<int> owner_bf16(kSlots * slot_pages.bf16, 0), owner_int8(kSlots * slot_pages.int8 + 1U, 0);
        for (std::uint32_t slot = 0; slot < kSlots; ++slot)
            for (std::uint32_t page = 0; page < pool.page_table(slot).size(); ++page)
                ++(pool.kind_of_page(slot, page) == LayoutKind::turbo_int8 ? owner_int8 : owner_bf16)[pool.page_table(slot)[page]];
        require(std::all_of(owner_bf16.begin(), owner_bf16.end(), [](int n) { return n <= 1; }) &&
                std::all_of(owner_int8.begin(), owner_int8.end(), [](int n) { return n <= 1; }), "pages have one owner");
    }
    require(actions == 30000U && rewinds > 300U && promotions > 50U && demotions > 2000U,
        "the traffic exercised every path: " + std::to_string(rewinds) + " rewinds, " + std::to_string(promotions) +
            " promotions, " + std::to_string(demotions) + " demotions");
}

// ---- random data run: two slots, every operation, every stored row against the model -------------------------------------------
void check_random_data() {
    constexpr std::uint32_t kSlots = 2U, kMaxTokens = 14U * kTokens, kStep = 90U;
    const HybridPagePolicy policy{2U, 2U};
    const auto slot_pages = pkv::provision_pages(policy, kMaxTokens, kStep);
    Rig rig(policy, kSmall, HybridPages{kSlots * slot_pages.bf16, kSlots * slot_pages.int8}, kSlots);
    auto& pool = rig.pool;
    std::mt19937 random(99U);
    bool interleaved = false;
    for (std::uint32_t step = 0; step < 400U; ++step) {
        const std::uint32_t slot = static_cast<std::uint32_t>(random() % kSlots);
        const std::uint32_t length = pool.length(slot), committed = pool.committed(slot);
        const std::uint32_t action = static_cast<std::uint32_t>(random() % 100U);
        bool rewound = false;
        if (action < 50U) {
            const std::uint32_t room = std::min(kStep - (length - committed), kMaxTokens - length);
            if (room != 0U) {
                const std::uint32_t cls = random() % 9U == 0U ? std::uint32_t{kZero} + static_cast<std::uint32_t>(random() % 2U)
                                                              : std::uint32_t{kClasses};
                require(rig.append(slot, 1U + static_cast<std::uint32_t>(random() % room), cls), "provisioned append");
            }
            if (random() % 2U == 0U) rig.seal(slot);
        } else if (action < 58U) {
            require(!rig.truncate(slot, committed + static_cast<std::uint32_t>(random() % (length - committed + 1U))), "draft rollback");
        } else if (action < 94U) {
            if (random() % 2U == 0U) rig.seal(slot);
            rig.commit(slot, committed + static_cast<std::uint32_t>(random() % (length - committed + 1U)));
        } else if (action < 97U) {
            rewound = committed != 0U;
            if (rewound)
                (void)rig.truncate(slot, committed - 1U - static_cast<std::uint32_t>(random() % std::min(committed, 300U)));
        } else {
            (void)pool.trim(slot);
        }
        interleaved = interleaved || !pool.middle_contiguous(0U) || !pool.middle_contiguous(1U);
        if (rewound || step % 4U == 0U) rig.verify(slot, "random data step " + std::to_string(step));
    }
    rig.verify(0U, "random data end");
    rig.verify(1U, "random data end");
    require(rig.demotions > 20U && rig.promotions >= 2U && interleaved,
        "the run demoted, promoted and interleaved its pages: " + std::to_string(rig.demotions) + " demotions, " +
            std::to_string(rig.promotions) + " promotions");
}

// ---- V-load hoist over a hybrid slot --------------------------------------------------------------------------------------------
void check_hoist() {
    Rig rig(kDefault, kSmall, pkv::provision_pages(kDefault, 12U * kTokens, kTokens), 1U);
    require(rig.fill(0U, 11U * kTokens + 2U) == 4U, "prefix with a 2-token tail block");
    const auto& g = kSmall;
    const std::uint32_t length = rig.pool.length(0U);
    const auto view = rig.view(0U, 2U);
    using Hoist = bt::HybridVLoadHoist;
    // Blocks from the sink, the middle, the window and the partial tail, in this key order.
    const std::uint32_t blocks[] = {3U, 16U * 5U + 7U, 16U * 6U, 16U * 9U + 15U, length / 4U};
    require(!view.is_int8(blocks[0] * 4U) && view.is_int8(blocks[1] * 4U) && view.is_int8(blocks[2] * 4U) &&
            !view.is_int8(blocks[3] * 4U) && !view.is_int8(blocks[4] * 4U), "the blocks span both page kinds");
    require(Hoist::group_bytes(view, blocks[0]) == 8U && Hoist::group_bytes(view, blocks[1]) == 4U, "one adjacent group read");
    std::mt19937 random(5U);
    std::uniform_real_distribution<float> uniform(0.0F, 1.0F);
    for (std::uint32_t h = 0; h < g.kv_heads; ++h)
        for (std::uint32_t f = 0; f < g.head_dim; ++f) {
            float p[5][4];
            Hoist::Group staged[5];
            // Loads first (before the weights exist), then the weighted sum without memory.
            for (std::uint32_t i = 0; i < 5U; ++i) {
                const std::uint32_t tokens = bt::VLoadHoist<LayoutKind::exact_bf16>::block_tokens(length, blocks[i]);
                staged[i] = Hoist::load(view, blocks[i], h, f, tokens);
                const bool int8 = view.is_int8(blocks[i] * 4U);
                const std::uint32_t offset = Hoist::group_offset(view, blocks[i], h, f);
                require(offset == (int8 ? view.int8.v_offset + bt::v_element(g, (blocks[i] % 16U) * 4U, h, f)
                                        : view.bf16.v_offset + 2U * bt::v_element(g, (blocks[i] % 16U) * 4U, h, f)), "group offset");
            }
            float hoisted = 0.0F, reference = 0.0F;
            for (std::uint32_t i = 0; i < 5U; ++i) {
                const std::uint32_t tokens = bt::VLoadHoist<LayoutKind::exact_bf16>::block_tokens(length, blocks[i]);
                require(tokens == (i == 4U ? 2U : 4U), "live tokens of the block");
                for (auto& weight : p[i]) weight = uniform(random);
                hoisted = Hoist::accumulate(hoisted, p[i], staged[i], tokens);
                for (std::uint32_t tok = 0; tok < tokens; ++tok) {
                    const volatile float product = p[i][tok] * bt::load_v(view, blocks[i] * 4U + tok, h, f);
                    reference = reference + product;
                }
            }
            require(bits_of(hoisted) == bits_of(reference), "hoisted loads give the load-after-softmax bits");
        }
}

}  // namespace

int main() {
    try {
        check_policy();
        check_budget();
        check_sink_and_sliding_window();
        check_demoted_page_bytes();
        check_draft_rollback();
        check_rewind();
        check_rewind_without_bf16_page();
        check_value_range();
        check_refusals();
        check_provisioning();
        check_random_data();
        check_hoist();
    } catch (const std::exception& error) {
        std::cerr << "paged_kv_hybrid_tests: FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "paged_kv_hybrid_tests: PASS (" << pkv::identity(kDefault) << ")\n";
    return 0;
}
