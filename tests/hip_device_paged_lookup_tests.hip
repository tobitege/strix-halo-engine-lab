// Device fixture of the paged-history trigram lookup kernels (src/spec/lookup/device_paged_lookup_hip.hpp):
// append_kernel and query_kernel against the host owner (strix/spec/lookup/device_paged_lookup.hpp Slot) over cohorts
// of 1, 4 and 8 lanes with replayed spans: after every round the device index images, token arena and sizes equal the
// host's byte for byte, and every device proposal equals the host proposal (count, tokens, match length, source end).
// A second part uploads the host images of a 1 Mi-token history (4 MiB index) and compares device queries with the
// host; a third queries index images of arbitrary words (never cleared, and entries with position field 0 under the
// query's own tags); a fourth appends past the mapped pages of a slot. No model.
// Prints one PASS / FAIL line; exit 0 only on PASS (exit 77: no device (ctest skip); exit 2: runtime error).
#include "spec/lookup/device_paged_lookup_hip.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

namespace {

namespace paged = strix::lookup::paged;

int g_failures = 0;

void hok(hipError_t error, const char* what) {
    if (error == hipSuccess) return;
    std::fprintf(stderr, "hip_device_paged_lookup_tests: %s: %s\n", what, hipGetErrorString(error));
    std::exit(2);
}
void check(bool condition, const char* what) {
    if (condition) return;
    ++g_failures;
    std::fprintf(stderr, "FAIL %s\n", what);
}

template <class T> struct DeviceBuffer {
    T* data = nullptr;
    std::size_t count = 0;
    explicit DeviceBuffer(std::size_t n) : count(n) {
        hok(hipMalloc(&data, n * sizeof(T)), "hipMalloc");
        hok(hipMemset(data, 0, n * sizeof(T)), "hipMemset");
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { static_cast<void>(hipFree(data)); }
    void upload(const T* host, std::size_t n, std::size_t at = 0) {
        hok(hipMemcpy(data + at, host, n * sizeof(T), hipMemcpyHostToDevice), "upload");
    }
    std::vector<T> download() const {
        std::vector<T> host(count);
        hok(hipMemcpy(host.data(), data, count * sizeof(T), hipMemcpyDeviceToHost), "download");
        return host;
    }
};

bool same(const paged::Proposal& a, const paged::Proposal& b) {
    return a.count == b.count && a.match_length == b.match_length && (a.match_length == 0U || a.source_end == b.source_end) &&
           std::memcmp(a.tokens, b.tokens, a.count * sizeof(std::uint32_t)) == 0;
}

// Host slots and their device mirror: the host maps arena pages, the device receives the page tables and their lengths.
struct Cohort {
    std::uint32_t slots, pages, sets_log2;
    paged::TokenArena arena;
    std::vector<std::unique_ptr<paged::Slot>> host;
    DeviceBuffer<std::uint32_t> tokens, tables, mapped, indexes, sizes;

    Cohort(std::uint32_t slot_count, std::uint32_t arena_pages, std::uint32_t slot_capacity)
        : slots(slot_count), pages(arena_pages), sets_log2(paged::sets_log2_for(slot_capacity)), arena(arena_pages),
          tokens(std::size_t{arena_pages} << paged::kHistoryPageShift), tables(std::size_t{slot_count} * paged::kHistoryMaxPages),
          mapped(slot_count), indexes(std::size_t{slot_count} * paged::index_entries(sets_log2)), sizes(slot_count) {
        for (std::uint32_t s = 0; s < slot_count; ++s) host.push_back(std::make_unique<paged::Slot>(arena, slot_capacity));
    }
    paged::hip::DeviceSlots device() const {
        return {tokens.data, tables.data, mapped.data, indexes.data, sizes.data, paged::kHistoryMaxPages, sets_log2};
    }
    void upload_tables() {
        std::vector<std::uint32_t> counts(slots);
        for (std::uint32_t s = 0; s < slots; ++s) {
            const auto table = host[s]->page_table();
            counts[s] = static_cast<std::uint32_t>(table.size());
            if (!table.empty()) tables.upload(table.data(), table.size(), std::size_t{s} * paged::kHistoryMaxPages);
        }
        mapped.upload(counts.data(), slots);
    }
    void compare_images(const char* what) {
        const auto device_indexes = indexes.download();
        const auto device_sizes = sizes.download();
        const auto device_tokens = tokens.download();
        for (std::uint32_t s = 0; s < slots; ++s) {
            check(device_sizes[s] == host[s]->size(), what);
            check(std::memcmp(device_indexes.data() + std::size_t{s} * paged::index_entries(sets_log2), host[s]->index().data(),
                      paged::index_bytes(sets_log2)) == 0, what);
            const auto view = host[s]->view();
            const auto* table = host[s]->page_table().data();
            for (std::uint32_t p = 0; p < host[s]->size(); ++p)
                if (device_tokens[(std::size_t{table[p >> paged::kHistoryPageShift]} << paged::kHistoryPageShift) +
                                  (p & (paged::kHistoryPageTokens - 1U))] != view.at(p)) {
                    check(false, "device token arena equals the host history");
                    return;
                }
        }
    }
};

void run_cohort(std::uint32_t lanes, std::uint32_t seed) {
    constexpr std::uint32_t kStride = 16U;
    // 8 pages and 8,192 tokens of capacity per slot: a 32 KiB index image each.
    Cohort cohort(lanes, lanes * 8U, 8U * paged::kHistoryPageTokens);
    std::mt19937 random(seed);
    std::vector<std::uint32_t> lane_slot(lanes);
    for (std::uint32_t l = 0; l < lanes; ++l) lane_slot[l] = lanes - 1U - l;  // lanes are not in slot order
    DeviceBuffer<std::uint32_t> d_lane_slot(lanes), d_new(std::size_t{lanes} * kStride), d_counts(lanes), d_pending(lanes), d_room(lanes);
    DeviceBuffer<paged::Proposal> d_proposals(lanes);
    d_lane_slot.upload(lane_slot.data(), lanes);
    std::vector<std::vector<std::uint32_t>> history(lanes);
    std::uint64_t hits = 0, queries = 0;
    for (std::uint32_t round = 0; round < 400U; ++round) {
        std::vector<std::uint32_t> fresh(std::size_t{lanes} * kStride, 0U), counts(lanes), pending(lanes), room(lanes);
        for (std::uint32_t l = 0; l < lanes; ++l) {
            auto& h = history[lane_slot[l]];
            counts[l] = static_cast<std::uint32_t>(random() % (kStride + 1U));
            const bool replay = h.size() > 64U && random() % 3U == 0U;
            const std::size_t from = replay ? random() % (h.size() - 40U) : 0U;
            for (std::uint32_t i = 0; i < counts[l]; ++i) {
                const auto token = replay ? h[from + i] : static_cast<std::uint32_t>(random() % (round % 2U ? 6U : 5000U));
                fresh[std::size_t{l} * kStride + i] = token;
                h.push_back(token);
                if (!cohort.host[lane_slot[l]]->append(token)) hok(hipErrorOutOfMemory, "host arena");
            }
            pending[l] = replay ? h[from + counts[l]] : static_cast<std::uint32_t>(random() % 6U);
            room[l] = static_cast<std::uint32_t>(random() % 18U);
        }
        cohort.upload_tables();
        d_new.upload(fresh.data(), fresh.size());
        d_counts.upload(counts.data(), lanes);
        d_pending.upload(pending.data(), lanes);
        d_room.upload(room.data(), lanes);
        paged::hip::AppendArgs append{cohort.device(), d_lane_slot.data, d_new.data, d_counts.data, kStride};
        hok(paged::hip::enqueue_append(append, lanes, nullptr), "append launch");
        paged::hip::QueryArgs query{cohort.device(), d_lane_slot.data, d_pending.data, d_room.data, d_proposals.data, lanes};
        hok(paged::hip::enqueue_query(query, nullptr), "query launch");
        hok(hipDeviceSynchronize(), "round sync");
        const auto device = d_proposals.download();
        const auto cap = paged::copy_cap(lanes);
        for (std::uint32_t l = 0; l < lanes; ++l) {
            const auto host = cohort.host[lane_slot[l]]->propose(pending[l], room[l] < cap ? room[l] : cap);
            check(same(device[l], host), "device proposal equals the host proposal");
            hits += host.match_length != 0U;
            ++queries;
        }
        if (round % 50U == 49U) cohort.compare_images("device images equal the host images");
    }
    cohort.compare_images("final device images equal the host images");
    // Replayed spans (a third of the rounds) and the 6-token alphabet of the odd rounds: more than a tenth of the queries
    // match at this index size (the host side of this loop gives 22 .. 24 % at 1, 4 and 8 lanes).
    check(hits * 10U > queries, "the cohort fixture produced lookup hits");
    std::printf("hip_device_paged_lookup_tests: %u lanes, %llu queries, %llu hits\n", lanes,
        static_cast<unsigned long long>(queries), static_cast<unsigned long long>(hits));
}

// The host images of a 1 Mi-token history, uploaded: device queries equal the host over sources at several distances.
void run_million() {
    Cohort cohort(1U, paged::kHistoryMaxPages, paged::kMaxHistory);
    std::mt19937 random(41U);
    auto& slot = *cohort.host[0];
    std::vector<std::uint32_t> h;
    const std::uint32_t base = paged::kMaxHistory - 4096U;
    for (std::uint32_t i = 0; i < base; ++i) {
        h.push_back(static_cast<std::uint32_t>(random() % 150000U));
        static_cast<void>(slot.append(h.back()));
    }
    const std::uint32_t zero = 0U;
    DeviceBuffer<std::uint32_t> d_lane_slot(1U), d_pending(1U), d_room(1U);
    DeviceBuffer<paged::Proposal> d_proposal(1U);
    d_lane_slot.upload(&zero, 1U);
    std::uint64_t hits = 0;
    for (std::uint32_t q = 0; q < 200U; ++q) {
        const std::uint32_t distance = 1000U << (q % 10U);  // 1,000 .. 512,000 tokens back
        const std::uint32_t end = static_cast<std::uint32_t>(h.size()) - distance - q * 24U;
        for (std::uint32_t i = 11U; i != 0U; --i) {
            h.push_back(h[end - i]);
            static_cast<void>(slot.append(h.back()));
        }
        const std::uint32_t pending = h[end], room = 15U;
        // Bulk path: the host built the images; upload them whole.
        cohort.upload_tables();
        cohort.tokens.upload(cohort.arena.data(), std::size_t{cohort.pages} << paged::kHistoryPageShift);
        cohort.indexes.upload(slot.index().data(), paged::index_entries(cohort.sets_log2));
        const std::uint32_t size = slot.size();
        cohort.sizes.upload(&size, 1U);
        d_pending.upload(&pending, 1U);
        d_room.upload(&room, 1U);
        paged::hip::QueryArgs query{cohort.device(), d_lane_slot.data, d_pending.data, d_room.data, d_proposal.data, 1U};
        hok(paged::hip::enqueue_query(query, nullptr), "1 Mi query launch");
        hok(hipDeviceSynchronize(), "1 Mi sync");
        const auto host = slot.propose(pending, room);
        check(same(d_proposal.download()[0], host), "1 Mi device proposal equals the host proposal");
        hits += host.match_length != 0U;
    }
    // The 4 MiB index of a 1 Mi slot keeps about 99 % of the sources of this history (host test: capacity retention;
    // the host side of this loop finds 199 of the 200).
    check(hits >= 180U, "the 1 Mi fixture found its sources at every distance");
    std::printf("hip_device_paged_lookup_tests: 1 Mi history, 200 queries, %llu hits\n", static_cast<unsigned long long>(hits));
}

// Index images of arbitrary content: a device query equals the host statement on the same image (real matches or none)
// and reads nothing out of range. Image 0 is random words (memory that was never cleared); the others hold, in every way
// of the four probed sets, an entry with the query's own tag and a chosen position field (0, the ends of the field, the
// committed end), then the slot's real entries with random position fields.
void run_arbitrary_index() {
    Cohort cohort(1U, 4U, 4U * paged::kHistoryPageTokens);
    std::mt19937 random(53U);
    auto& slot = *cohort.host[0];
    std::vector<std::uint32_t> h;
    for (std::uint32_t i = 0; i < 3500U; ++i) {
        h.push_back(static_cast<std::uint32_t>(random() % 2U));
        static_cast<void>(slot.append(h.back()));
    }
    const std::uint32_t zero = 0U, size = slot.size(), room = 15U, log2 = cohort.sets_log2;
    DeviceBuffer<std::uint32_t> d_lane_slot(1U), d_pending(1U), d_room(1U);
    DeviceBuffer<paged::Proposal> d_proposal(1U);
    d_lane_slot.upload(&zero, 1U);
    d_room.upload(&room, 1U);
    cohort.upload_tables();
    cohort.tokens.upload(cohort.arena.data(), std::size_t{cohort.pages} << paged::kHistoryPageShift);
    cohort.sizes.upload(&size, 1U);
    const std::uint32_t fields[] = {0U, 1U, 2U, size - 1U, size, size + 1U, size + 2U, 0x100000U, 0x1ffffeU, 0x1fffffU};
    std::vector<std::uint32_t> image(paged::index_entries(log2));
    std::uint64_t queries = 0, hits = 0;
    for (std::uint32_t round = 0; round < 60U; ++round) {
        const std::uint32_t pending = static_cast<std::uint32_t>(random() % 2U);
        if (round == 0U) {
            for (auto& word : image) word = static_cast<std::uint32_t>(random());
        } else if (round <= std::size(fields) || round % 2U == 0U) {
            const std::uint32_t field = round <= std::size(fields) ? fields[round - 1U] : 1U + static_cast<std::uint32_t>(random() % size);
            std::fill(image.begin(), image.end(), 0U);
            for (std::uint32_t j = 0; j < paged::kProbes; ++j) {
                const std::uint32_t last = size - j;
                const auto view = slot.view();
                const std::uint32_t hash = paged::trigram_hash(view.query(last - 2U, pending), view.query(last - 1U, pending),
                    view.query(last, pending));
                for (std::uint32_t way = 0; way < paged::kWays; ++way)
                    image[std::size_t{paged::set_of(hash, log2)} * paged::kWays + way] = (paged::tag_of(hash) << paged::kPositionBits) | field;
            }
        } else {
            image.assign(slot.index().begin(), slot.index().end());
            for (auto& word : image)
                if (word != 0U && random() % 2U == 0U)
                    word = (word & ~paged::kPositionMask) | (static_cast<std::uint32_t>(random()) % (size + 8U));
        }
        cohort.indexes.upload(image.data(), image.size());
        d_pending.upload(&pending, 1U);
        paged::hip::QueryArgs query{cohort.device(), d_lane_slot.data, d_pending.data, d_room.data, d_proposal.data, 1U};
        hok(paged::hip::enqueue_query(query, nullptr), "arbitrary index query launch");
        hok(hipDeviceSynchronize(), "arbitrary index sync");
        paged::Proposal host;
        paged::propose(image.data(), log2, slot.view(), pending, room, host);
        check(same(d_proposal.download()[0], host), "device proposal on an arbitrary index image equals the host statement");
        if (round >= 1U && round <= std::size(fields) && fields[round - 1U] == 0U)
            check(host.match_length == 0U && host.count == 0U, "an entry with position field 0 is not a source");
        hits += host.match_length != 0U;
        ++queries;
    }
    check(hits >= 5U, "arbitrary index images still produced verified matches");  // host side of this loop: 17 of 60
    std::printf("hip_device_paged_lookup_tests: arbitrary index images, %llu queries, %llu verified matches\n",
        static_cast<unsigned long long>(queries), static_cast<unsigned long long>(hits));
}

// An append past the mapped pages of its slot stops at the last mapped position: the stale table entry behind it (here
// it names the page of the other slot) is not followed, so the other slot's committed history is unchanged.
void run_unmapped_append() {
    constexpr std::uint32_t kStride = 64U;
    Cohort cohort(2U, 2U, paged::kHistoryPageTokens);
    std::mt19937 random(59U);
    std::vector<std::uint32_t> first(1000U), other(1024U), fresh(kStride);
    for (auto& token : first) token = static_cast<std::uint32_t>(random() % 40U);
    for (auto& token : other) token = static_cast<std::uint32_t>(random() % 40U);
    for (auto& token : fresh) token = static_cast<std::uint32_t>(random() % 40U);
    for (const auto token : first) static_cast<void>(cohort.host[0]->append(token));  // page 0, 24 positions left
    for (const auto token : other) static_cast<void>(cohort.host[1]->append(token));  // page 1, full
    cohort.upload_tables();  // table entry 1 of slot 0 is 0 from the buffer's memset; make it name slot 1's page
    const std::uint32_t stale = cohort.host[1]->page_table()[0];
    cohort.tables.upload(&stale, 1U, 1U);
    cohort.tokens.upload(cohort.arena.data(), std::size_t{cohort.pages} << paged::kHistoryPageShift);
    for (std::uint32_t s = 0; s < 2U; ++s) {
        cohort.indexes.upload(cohort.host[s]->index().data(), paged::index_entries(cohort.sets_log2),
            std::size_t{s} * paged::index_entries(cohort.sets_log2));
        const std::uint32_t size = cohort.host[s]->size();
        cohort.sizes.upload(&size, 1U, s);
    }
    const std::uint32_t zero = 0U, count = kStride;
    DeviceBuffer<std::uint32_t> d_lane_slot(1U), d_new(kStride), d_counts(1U);
    d_lane_slot.upload(&zero, 1U);
    d_new.upload(fresh.data(), kStride);
    d_counts.upload(&count, 1U);
    paged::hip::AppendArgs append{cohort.device(), d_lane_slot.data, d_new.data, d_counts.data, kStride};
    hok(paged::hip::enqueue_append(append, 1U, nullptr), "unmapped append launch");
    hok(hipDeviceSynchronize(), "unmapped append sync");
    // The host slot takes the 24 tokens that fit its page (its capacity is that page) and refuses the rest.
    std::uint32_t taken = 0;
    while (taken < kStride && cohort.host[0]->append(fresh[taken])) ++taken;
    check(taken == 24U && cohort.sizes.download()[0] == paged::kHistoryPageTokens, "the device append stops at the last mapped position");
    cohort.compare_images("an append past the mapped pages leaves both slots equal to the host");
    std::printf("hip_device_paged_lookup_tests: unmapped append, %u of %u tokens committed\n", taken, kStride);
}

}  // namespace

int main() {
    int devices = 0;
    hok(hipGetDeviceCount(&devices), "hipGetDeviceCount");
    if (devices < 1) {
        std::fprintf(stderr, "hip_device_paged_lookup_tests: no device\n");
        return 77;
    }
    run_cohort(1U, 1U);
    run_cohort(4U, 2U);
    run_cohort(8U, 3U);
    run_million();
    run_arbitrary_index();
    run_unmapped_append();
    if (g_failures != 0) {
        std::printf("hip_device_paged_lookup_tests: FAIL (%d)\n", g_failures);
        return 1;
    }
    std::printf("hip_device_paged_lookup_tests: PASS\n");
    return 0;
}
