#pragma once
// In-service determinism trace of the fixed WMMA dense identity (STRIX_HIP_BF16_FIXED_TRACE, default off).
//
// The fixed identity promises that a row's stored bits depend only on that row's input and the weights, never on the
// live width, the placement, the stream or what runs beside it. A device fixture proves that for the shapes it
// replays; this trace checks it for every call a server actually makes. Each traced call writes one record per
// (member projection, row): the digest of the input row before and after the call and the digest of the stored
// output row. analyze_bf16_fixed_trace then names the first call that breaks the promise:
//   race  - the input row changed while the call ran (another stream wrote it);
//   nondet - the same weights and input row at the same width stored different bits;
//   width  - the same weights and input row at a different width stored different bits.
// Several runs' records may be analysed together (run-to-run). Backend-neutral: the device side
// (bf16_fixed_trace_hip.hpp) computes the same row_digest as the host reference below.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_FIXED_TRACE_HD __host__ __device__
#else
#define STRIX_FIXED_TRACE_HD
#endif

namespace strix::core::fixed_trace {

inline constexpr std::uint32_t kRecordMagic = 0x54464231U;  // "1BFT": the record's output digest is stored
inline constexpr unsigned kMaxMembers = 8U;
inline constexpr char kFileMagic[8] = {'S', 'B', 'F', 'T', '0', '0', '0', '1'};

// One (call, member, row). Ordinals are per process in first-seen order (for printing); runs are matched on
// weights_digest, so records of two runs compare even when allocations or first-seen order differ.
struct Record {
    std::uint32_t magic;      // kRecordMagic once the output digest is stored
    std::uint32_t call;       // host enqueue ordinal (capture order for a captured call)
    std::uint32_t weights;    // weights ordinal
    std::uint32_t stream;     // stream ordinal
    std::uint32_t K;
    std::uint32_t N;
    std::uint32_t M;
    std::uint32_t row;
    std::uint32_t member;
    std::uint32_t pitch;      // weight row bytes
    std::uint32_t align;      // input address modulo 256
    std::uint32_t placement;  // core::Bf16FixedPlacement
    std::uint64_t in_pre;
    std::uint64_t in_post;
    std::uint64_t out;
    std::uint64_t weights_digest;  // row_digest of weight row 0 (K / 2 words): the identity two runs share
};
static_assert(sizeof(Record) == 80U);

// splitmix64 finaliser of (word, position): the row digest is the wrapping sum over positions, so any parallel
// partition of the row sums to the same value.
[[nodiscard]] STRIX_FIXED_TRACE_HD constexpr std::uint64_t mix(std::uint32_t word, std::uint64_t position) noexcept {
    std::uint64_t z = (static_cast<std::uint64_t>(word) | (position << 32U)) + 0x9E3779B97F4A7C15ULL * (position + 1U);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

[[nodiscard]] constexpr std::uint64_t row_digest(std::span<const std::uint32_t> words) noexcept {
    std::uint64_t sum = 0U;
    for (std::size_t i = 0; i < words.size(); ++i) sum += mix(words[i], i);
    return sum;
}

enum class FindingKind : unsigned char { race, nondet, width };

struct Finding {
    FindingKind kind;
    Record first;   // the earlier record of the key (race: the record itself)
    Record second;  // the conflicting record (race: same as first)
    std::size_t first_index;   // positions in the analysed span (to name the run of each)
    std::size_t second_index;
};

struct Verdict {
    std::size_t records = 0;
    std::size_t incomplete = 0;  // reserved but the output digest never landed (in flight at exit / dropped)
    std::size_t keys = 0;        // distinct (weights, K, N, pitch, input row) keys
    std::size_t race = 0, nondet = 0, width = 0;
    std::vector<Finding> findings;  // at most max_findings, in record order

    [[nodiscard]] bool clean() const noexcept { return race == 0U && nondet == 0U && width == 0U; }
};

[[nodiscard]] inline Verdict analyze(std::span<const Record> records, std::size_t max_findings = 32U) {
    struct Key {
        std::uint64_t weights;
        std::uint32_t K, N, pitch;
        std::uint64_t input;
        bool operator==(const Key&) const = default;
    };
    struct KeyHash {
        std::size_t operator()(const Key& k) const noexcept {
            return static_cast<std::size_t>(k.weights ^ mix(k.K, k.N) ^ mix(k.pitch, k.input));
        }
    };
    Verdict verdict;
    std::unordered_map<Key, std::size_t, KeyHash> first;
    const auto note = [&](FindingKind kind, std::size_t a, std::size_t b) {
        auto& count = kind == FindingKind::race ? verdict.race : kind == FindingKind::nondet ? verdict.nondet : verdict.width;
        ++count;
        if (verdict.findings.size() < max_findings) verdict.findings.push_back({kind, records[a], records[b], a, b});
    };
    for (std::size_t index = 0; index < records.size(); ++index) {
        const auto& record = records[index];
        if (record.magic != kRecordMagic) {
            ++verdict.incomplete;
            continue;
        }
        ++verdict.records;
        if (record.in_pre != record.in_post) note(FindingKind::race, index, index);
        const Key key{record.weights_digest, record.K, record.N, record.pitch, record.in_post};
        const auto [it, inserted] = first.try_emplace(key, index);
        if (inserted) continue;
        const auto& earlier = records[it->second];
        if (earlier.out == record.out) continue;
        note(earlier.M == record.M ? FindingKind::nondet : FindingKind::width, it->second, index);
    }
    verdict.keys = first.size();
    return verdict;
}

// File: kFileMagic, u32 record size, u32 reserved, u64 count, then count records (host byte order).
[[nodiscard]] inline std::vector<unsigned char> serialize(std::span<const Record> records) {
    std::vector<unsigned char> bytes(24U + records.size_bytes());
    const std::uint32_t size = sizeof(Record), reserved = 0U;
    const std::uint64_t count = records.size();
    std::memcpy(bytes.data(), kFileMagic, 8U);
    std::memcpy(bytes.data() + 8U, &size, 4U);
    std::memcpy(bytes.data() + 12U, &reserved, 4U);
    std::memcpy(bytes.data() + 16U, &count, 8U);
    if (!records.empty()) std::memcpy(bytes.data() + 24U, records.data(), records.size_bytes());
    return bytes;
}

[[nodiscard]] inline std::optional<std::vector<Record>> parse(std::span<const unsigned char> bytes) {
    if (bytes.size() < 24U || std::memcmp(bytes.data(), kFileMagic, 8U) != 0) return std::nullopt;
    std::uint32_t size = 0U;
    std::uint64_t count = 0U;
    std::memcpy(&size, bytes.data() + 8U, 4U);
    std::memcpy(&count, bytes.data() + 16U, 8U);
    if (size != sizeof(Record) || count > (bytes.size() - 24U) / sizeof(Record) ||
        bytes.size() != 24U + count * sizeof(Record))
        return std::nullopt;
    std::vector<Record> records(static_cast<std::size_t>(count));
    if (count != 0U) std::memcpy(records.data(), bytes.data() + 24U, records.size() * sizeof(Record));
    return records;
}

[[nodiscard]] constexpr const char* kind_name(FindingKind kind) noexcept {
    return kind == FindingKind::race ? "race" : kind == FindingKind::nondet ? "nondet" : "width";
}

// Record::placement of a call outside the fixed identity (STRIX_HIP_BF16_FIXED_TRACE_SCOPE=all): kPathBase + path.
// Fixed calls keep their core::Bf16FixedPlacement value (< kPathBase).
inline constexpr std::uint32_t kPathBase = 32U;
enum class TracedPath : std::uint32_t { tight_rows = 0U, verify_rows = 1U, wmma_tile = 2U, image_routes = 3U, fma_rows = 4U };
[[nodiscard]] constexpr std::uint32_t path_placement(TracedPath path) noexcept {
    return kPathBase + static_cast<std::uint32_t>(path);
}

// ---- First divergence between two runs (row chains through one forward) ----
//
// A traced call stores its records member-major in one reserved block, so a run's records in file order are its calls
// in device order. On one stream, the calls of one forward share M and each projection appears once: row r of one call
// is row r of the next (no projection permutes rows). A row's chain is the sequence (call projections, input digest)
// through that forward; a new forward starts when M changes or a projection repeats. Two runs that computed the same
// token with the same history hold the same chain. For each row of run A the longest chain prefix also present in run B
// is found: the first missing link k > 0 means the inputs of projection k differ although every earlier projection saw
// the same input row, so the op BETWEEN projection k-1 and k (attention, residual + norm, MoE, ...) stored different
// bits. k == 0 (the forward's first input is new: a token only this run computed) is not a break. The earliest break in
// each run's own order names the first non-deterministic op; later ones may be consequences.

struct ChainBreak {
    std::size_t record = 0;         // run-local index of the member-0 record of the first missing link
    std::uint32_t position = 0;     // forward index k of the missing link (k > 0)
    std::uint64_t before = 0;       // projection digest at k - 1 (matched in the other run)
    std::uint64_t after = 0;        // projection digest at k (input differs)
    std::uint32_t M = 0;            // this run's width at k
    std::uint32_t other_M = 0;      // the other run's width at the matched link k - 1
    std::size_t other_record = 0;   // the other run's member-0 record of the matched link k - 1
};

struct BoundaryCount {
    std::uint64_t before, after;
    std::uint32_t position;
    std::size_t count;
};

struct DivergenceSide {
    std::size_t rows = 0;        // chains (forward rows) walked
    std::size_t matched = 0;     // chains found whole in the other run
    std::size_t fresh = 0;       // first input absent from the other run (k == 0)
    std::size_t breaks = 0;      // first missing link k > 0
    std::optional<ChainBreak> first;   // earliest break in this run's order
    // Breaks at k >= anchor: the matched prefix already holds the output of the first history-mixing op (attention), so
    // an equal prefix means an equal history. A break below the anchor matched only token-only inputs (the normed
    // embedding): the same token in another request or position breaks there with no non-deterministic op at all.
    std::size_t anchored = 0;
    std::optional<ChainBreak> first_anchored;  // earliest anchored break in this run's order
    std::vector<BoundaryCount> boundaries;  // per (before, after, position), most frequent first
};

struct Divergence {
    DivergenceSide a, b;  // a: rows of run A looked up in run B; b: the reverse
    [[nodiscard]] bool clean() const noexcept { return a.breaks == 0U && b.breaks == 0U; }
};

namespace detail {

struct Forward {
    std::uint32_t stream = 0, M = 0;
    std::vector<std::uint64_t> projections;  // per call of the forward
    std::vector<std::size_t> starts;         // member-0 record index of row 0 per call
};

// Splits a run into forwards and calls visit(forward) for each completed one.
template <class Visit>
void for_each_forward(std::span<const Record> records, Visit&& visit) {
    std::unordered_map<std::uint32_t, Forward> open;  // per stream
    std::size_t index = 0;
    while (index < records.size()) {
        const auto& head = records[index];
        if (head.magic != kRecordMagic || head.member != 0U || head.row != 0U || head.M == 0U) {
            ++index;
            continue;
        }
        // One call: M rows of member 0, then the other members (same call ordinal); a replayed captured call keeps its
        // ordinal, so the next block starts at the next (member 0, row 0).
        std::size_t end = index;
        std::uint64_t projection = 0x6a09e667f3bcc909ULL;
        std::uint32_t member_rows = 0U;
        while (end < records.size() && records[end].call == head.call && records[end].magic == kRecordMagic &&
               (end == index || records[end].member != 0U || records[end].row != 0U)) {
            const auto& r = records[end];
            if (r.row == 0U)
                projection = mix(static_cast<std::uint32_t>(r.weights_digest ^ (r.weights_digest >> 32U)), projection) +
                    r.member;
            if (r.member == 0U && r.row == member_rows) ++member_rows;
            ++end;
        }
        const bool whole = member_rows == head.M;
        auto& forward = open[head.stream];
        const bool repeat = std::find(forward.projections.begin(), forward.projections.end(), projection) !=
            forward.projections.end();
        if (!forward.projections.empty() && (forward.M != head.M || repeat || !whole)) {
            visit(forward);
            forward = Forward{};
        }
        if (whole) {
            forward.stream = head.stream;
            forward.M = head.M;
            forward.projections.push_back(projection);
            forward.starts.push_back(index);
        }
        index = end > index ? end : index + 1U;
    }
    for (auto& [stream, forward] : open)
        if (!forward.projections.empty()) visit(forward);
}

[[nodiscard]] inline std::uint64_t link_hash(std::uint64_t prefix, std::uint64_t projection, std::uint64_t input) noexcept {
    return mix(static_cast<std::uint32_t>(projection ^ input), prefix ^ (projection >> 32U)) + (input ^ (prefix >> 7U));
}

struct Seen {
    std::uint32_t M;
    std::size_t record;
};

// Every chain prefix of a run (hash -> width + record of its last link).
[[nodiscard]] inline std::unordered_map<std::uint64_t, Seen> prefixes(std::span<const Record> records) {
    std::unordered_map<std::uint64_t, Seen> seen;
    for_each_forward(records, [&](const Forward& forward) {
        for (std::uint32_t row = 0; row < forward.M; ++row) {
            std::uint64_t prefix = 0U;
            for (std::size_t k = 0; k < forward.projections.size(); ++k) {
                const auto at = forward.starts[k] + row;
                prefix = link_hash(prefix, forward.projections[k], records[at].in_post);
                seen.try_emplace(prefix, Seen{forward.M, at});
            }
        }
    });
    return seen;
}

[[nodiscard]] inline DivergenceSide walk(std::span<const Record> records,
                                         const std::unordered_map<std::uint64_t, Seen>& other, std::uint32_t anchor) {
    DivergenceSide side;
    struct BoundaryKey {
        std::uint64_t before, after;
        std::uint32_t position;
        bool operator==(const BoundaryKey&) const = default;
    };
    struct BoundaryHash {
        std::size_t operator()(const BoundaryKey& k) const noexcept {
            return static_cast<std::size_t>(k.before ^ mix(k.position, k.after));
        }
    };
    std::unordered_map<BoundaryKey, std::size_t, BoundaryHash> counts;
    for_each_forward(records, [&](const Forward& forward) {
        for (std::uint32_t row = 0; row < forward.M; ++row) {
            ++side.rows;
            std::uint64_t prefix = 0U;
            const Seen* matched = nullptr;
            std::size_t k = 0;
            for (; k < forward.projections.size(); ++k) {
                prefix = link_hash(prefix, forward.projections[k], records[forward.starts[k] + row].in_post);
                const auto it = other.find(prefix);
                if (it == other.end()) break;
                matched = &it->second;
            }
            if (k == forward.projections.size()) {
                ++side.matched;
                continue;
            }
            if (k == 0U) {
                ++side.fresh;
                continue;
            }
            ++side.breaks;
            const ChainBreak found{forward.starts[k] + row, static_cast<std::uint32_t>(k), forward.projections[k - 1U],
                                   forward.projections[k], forward.M, matched->M, matched->record};
            if (!side.first || found.record < side.first->record) side.first = found;
            if (found.position >= anchor) {
                ++side.anchored;
                if (!side.first_anchored || found.record < side.first_anchored->record) side.first_anchored = found;
            }
            ++counts[{found.before, found.after, found.position}];
        }
    });
    for (const auto& [key, count] : counts) side.boundaries.push_back({key.before, key.after, key.position, count});
    std::sort(side.boundaries.begin(), side.boundaries.end(), [](const BoundaryCount& x, const BoundaryCount& y) {
        return x.count != y.count ? x.count > y.count : x.position < y.position;
    });
    return side;
}

}  // namespace detail

// anchor: the first forward index whose matched prefix includes a history-mixing op (Inkling HIP layer 0 = q/rel/sink,
// gate/k/v, wo: anchor 3); 0 counts every break as anchored.
inline constexpr std::uint32_t kDefaultAnchor = 3U;

[[nodiscard]] inline Divergence first_divergence(std::span<const Record> a, std::span<const Record> b,
                                                 std::uint32_t anchor = 0U) {
    Divergence result;
    result.a = detail::walk(a, detail::prefixes(b), anchor);
    result.b = detail::walk(b, detail::prefixes(a), anchor);
    return result;
}

}  // namespace strix::core::fixed_trace
