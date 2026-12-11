// Host unit tests for HipMtpDraftHead max_batch=64 tiled multi-strip dispatch helpers
// (include/strix/spec/mtp/hip_mtp_draft_head.hpp and cohort_round_draft_batch.hpp).
#include "strix/spec/mtp/cohort_round_draft_batch.hpp"
#include "strix/spec/mtp/hip_mtp_draft_head.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

void test_batch_limits_and_constants() {
    static_assert(strix::hip_mtp_draft_head_max_batch == 64U);
    static_assert(strix::hip_mtp_draft_head_strip_size == 8U);
    static_assert(strix::HipMtpDraftHead::max_batch == 64U);
    static_assert(strix::HipMtpDraftHead::strip_size == 8U);

    check(!strix::hip_mtp_draft_head_batch_admitted(0U), "batch size 0 rejected");
    for (std::size_t n = 1U; n <= 64U; ++n) {
        check(strix::hip_mtp_draft_head_batch_admitted(n), "batch sizes 1..64 admitted");
    }
    check(!strix::hip_mtp_draft_head_batch_admitted(65U), "batch size 65 rejected");
    check(!strix::hip_mtp_draft_head_batch_admitted(128U), "batch size 128 rejected");
}

void test_tiled_strip_partition_invariants() {
    check(strix::hip_mtp_draft_head_strip_count(0U) == 0U, "zero batch requires zero strips");
    check(strix::hip_mtp_draft_head_strip(0U, 0U).count == 0U, "zero batch strip is empty");

    // For n <= 8: single unchanged strip {0, n} (preserves bit-identical incumbent launch).
    for (std::uint32_t n = 1U; n <= 8U; ++n) {
        check(strix::hip_mtp_draft_head_strip_count(n) == 1U, "n <= 8 runs in exactly one strip");
        const auto s0 = strix::hip_mtp_draft_head_strip(n, 0U);
        check(s0.offset == 0U && s0.count == n, "n <= 8 single strip covers [0, n)");
        const auto s1 = strix::hip_mtp_draft_head_strip(n, 1U);
        check(s1.offset == n && s1.count == 0U, "past-end strip returns count 0");
    }

    // For all n in 1..64: strips are contiguous, disjoint, capped at 8, and cover [0, n) in order.
    for (std::uint32_t n = 1U; n <= 64U; ++n) {
        const auto strips = strix::hip_mtp_draft_head_strip_count(n);
        check(strips == (n + 7U) / 8U && strips <= 8U, "strip count equals ceil(n / 8)");
        std::uint32_t cursor = 0U;
        for (std::uint32_t si = 0U; si < strips; ++si) {
            const auto st = strix::hip_mtp_draft_head_strip(n, si);
            check(st.offset == cursor, "strip starts where previous ended");
            check(st.count >= 1U && st.count <= 8U, "strip size in 1..8");
            if (si + 1U < strips) check(st.count == 8U, "interior strips are full 8-row strips");
            cursor += st.count;
        }
        check(cursor == n, "strips exactly cover all n lanes");
        const auto past = strix::hip_mtp_draft_head_strip(n, strips);
        check(past.offset == n && past.count == 0U, "strip past end is empty");
    }

    // Spot-check key concurrency milestones: C=16 (2 strips), C=24 (3 strips), C=32 (4 strips), C=64 (8 strips).
    check(strix::hip_mtp_draft_head_strip_count(16U) == 2U, "C=16 -> 2 strips");
    check(strix::hip_mtp_draft_head_strip_count(24U) == 3U, "C=24 -> 3 strips");
    check(strix::hip_mtp_draft_head_strip_count(32U) == 4U, "C=32 -> 4 strips");
    check(strix::hip_mtp_draft_head_strip_count(64U) == 8U, "C=64 -> 8 strips");
}

void test_strip_index_cannot_wrap() {
    // strip_index * 8 in 32 bits would wrap to 0 at 2^29 and name strip 0 again.
    for (const std::uint32_t index : {8U, 9U, 0x20000000U, 0x40000000U, 0x80000000U, 0xffffffffU}) {
        const auto st = strix::hip_mtp_draft_head_strip(64U, index);
        check(st.offset == 64U && st.count == 0U, "strip index past the batch is empty for every index");
    }
}

// The runtime's batch capacity: one strip unless the wide batch is switched on.
void test_runtime_batch_capacity_policy() {
    using strix::spec::mtp_draft_batch_capacity;
    constexpr unsigned strip = strix::hip_mtp_draft_head_strip_size;
    constexpr unsigned head = strix::HipMtpDraftHead::max_batch;
    static_assert(mtp_draft_batch_capacity(false, strip, head) == 8U);
    static_assert(mtp_draft_batch_capacity(true, strip, head) == 64U);
    static_assert(mtp_draft_batch_capacity(true, 8U, 4U) == 8U);  // never below one strip
    check(!strix::spec::mtp_draft_batch_wide(), "STRIX_MTP_DRAFT_BATCH_WIDE defaults off (incumbent 8-row batches)");

    // Incumbent: a 64-lane round splits into 8 batches of 8; every batch is one head strip.
    check(strix::spec::cohort_split_draft_batches(false, true, true, 64U, mtp_draft_batch_capacity(false, strip, head)),
          "incumbent capacity splits a 64-lane round");
    // Wide: the same round is one batch, the head receives all 64 members and runs 8 strips.
    check(!strix::spec::cohort_split_draft_batches(false, true, true, 64U, mtp_draft_batch_capacity(true, strip, head)),
          "wide capacity keeps a 64-lane round in one batch");
    check(strix::hip_mtp_draft_head_batch_admitted(mtp_draft_batch_capacity(true, strip, head)) &&
              strix::hip_mtp_draft_head_strip_count(mtp_draft_batch_capacity(true, strip, head)) == 8U,
          "the head admits the wide capacity as 8 strips");
    check(strix::spec::cohort_split_draft_batches(false, true, true, 65U, mtp_draft_batch_capacity(true, strip, head)),
          "above the head capacity the round still splits");
    // Every batch size the runtime can form under either capacity is one the head admits, and the
    // body strips are the head strips (same offsets, at most 8 rows each).
    for (const bool wide : {false, true}) {
        const unsigned capacity = mtp_draft_batch_capacity(wide, strip, head);
        for (unsigned n = 1U; n <= capacity; ++n) {
            check(strix::hip_mtp_draft_head_batch_admitted(n), "runtime batch size is admitted by the head");
            if (!wide) check(strix::hip_mtp_draft_head_strip_count(n) == 1U, "incumbent batch is a single strip");
        }
    }
}

void test_q8_per_strip_shared_membership() {
    // Verify that tiling Q8_0 shared head rows in <=8-row strips keeps every strip within the 8-input cap
    // of launch_hip_q8_head_rows_shared and preserves per-member armed-cut gating across C=1..64.
    for (const std::uint32_t total : {1U, 8U, 9U, 16U, 32U, 45U, 64U}) {
        std::vector<std::uint8_t> armed_all(total, 0U);
        for (std::uint32_t i = 0U; i < total; ++i) {
            armed_all[i] = (i % 3U == 1U) ? 1U : 0U;
        }
        std::uint32_t total_joined = 0U;
        std::uint32_t total_armed = 0U;
        const auto strips = strix::hip_mtp_draft_head_strip_count(total);
        for (std::uint32_t si = 0U; si < strips; ++si) {
            const auto st = strix::hip_mtp_draft_head_strip(total, si);
            std::array<bool, strix::hip_mtp_draft_head_strip_size> armed{}, joined{};
            for (std::uint32_t t = 0U; t < st.count; ++t) armed[t] = armed_all[st.offset + t] != 0U;
            const auto m = strix::spec::draft_q8_shared_members(std::span<const bool>(armed.data(), st.count), joined);
            check(m <= 8U && m <= st.count, "joined members per strip never exceed 8");
            for (std::uint32_t t = 0U; t < st.count; ++t) {
                const auto first = strix::spec::draft_q8_member_first_row(m > 0U, joined[t], 1024U);
                if (armed[t]) {
                    check(!joined[t] && first == 0U, "armed member stays gated from row 0");
                    ++total_armed;
                } else {
                    check(joined[t] && first == 1024U, "unarmed member skips shared prefix");
                    ++total_joined;
                }
            }
        }
        check(total_joined + total_armed == total, "every lane accounted for across strips");
    }
}

void test_batch_form_admission() {
    strix::HipMtpDraftHeadConfig q4{};
    q4.hidden_size = 2048U;
    q4.vocab_size = 248320U;
    q4.max_depth = 15U;
    q4.full = false;
    q4.q4 = true;
    q4.source = strix::HipMtpDraftHeadSource::q8_0;

    strix::HipMtpDraftHeadConfig q8 = q4;
    q8.q4 = false;

    check(strix::hip_mtp_draft_head_batch_forms(q4, q4), "Q4 compact heads admit batching");
    check(strix::hip_mtp_draft_head_batch_forms(q8, q8), "Q8 compact heads admit batching");
    check(!strix::hip_mtp_draft_head_batch_forms(q4, q8), "mixed Q4/Q8 heads refused");
}

}  // namespace

int main() {
    test_batch_limits_and_constants();
    test_tiled_strip_partition_invariants();
    test_strip_index_cannot_wrap();
    test_runtime_batch_capacity_policy();
    test_q8_per_strip_shared_membership();
    test_batch_form_admission();
    if (failures != 0) return EXIT_FAILURE;
    std::puts("mtp draft head batch plan: PASS");
    return EXIT_SUCCESS;
}
