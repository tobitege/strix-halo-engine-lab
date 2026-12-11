// Queue protection of prefix states (PrefixStateCache::protect_longest + serve::QueuedPrefixProtection), the
// governed automatic budget rule (serve::automatic_cache_budget / fit_cache_late) and the pending Qwen cache
// qualification rows (batch 8/16, context 32,768). Host-only.
#include "strix/qwen/cache_admission.hpp"
#include "strix/model_content_hash.hpp"
#include "strix/prefix_state_cache.hpp"
#include "strix/serve/cache_budget_rule.hpp"
#include "strix/serve/prefix_cache_queue_binding.hpp"
#include "strix/serve/slot_capacity.hpp"
#include "strix/serve/queued_prefix_protection.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Tokens = std::vector<std::uint32_t>;
using Checkpoint = std::shared_ptr<const strix::PrefixCacheCheckpoint>;
constexpr std::uint32_t rows = 16;
constexpr std::uint64_t blocks = 17;          // a 17-block history per chat ("17K" scaled down)
constexpr std::uint64_t segment_bytes = 1024;

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
strix::PrefixCacheBuffer heap(std::uint64_t bytes) {
    std::shared_ptr<std::byte> data(new std::byte[static_cast<std::size_t>(bytes ? bytes : 1)], std::default_delete<std::byte[]>());
    return {std::move(data), bytes};
}
strix::ModelContentIdentity identity_of(const char* text) {
    return strix::sha256_bytes(std::as_bytes(std::span<const char>(text, std::strlen(text))));
}
Tokens history(std::uint32_t chat) {
    Tokens t(blocks * rows);
    for (std::size_t i = 0; i < t.size(); ++i) t[i] = chat * 100000U + static_cast<std::uint32_t>(i) + 1U;
    return t;
}
// The full-history checkpoint of one chat (no shared segments between chats).
Checkpoint state(strix::PrefixStateCache& cache, const strix::ModelContentIdentity& id, const Tokens& tokens) {
    std::vector<std::shared_ptr<const strix::PrefixCacheSegment>> segments;
    auto previous = id;
    for (std::uint64_t k = 0; k < tokens.size() / rows; ++k) {
        const std::span<const std::uint32_t> block(tokens.data() + k * rows, rows);
        auto segment = std::make_shared<strix::PrefixCacheSegment>();
        segment->identity = id; segment->parent = previous;
        segment->digest = strix::prefix_cache_block_digest(previous, block);
        segment->block_index = k; segment->block_rows = rows;
        segment->tokens.assign(block.begin(), block.end());
        segment->payload = cache.allocate(segment_bytes);
        previous = segment->digest;
        segments.push_back(segment);
    }
    auto c = std::make_shared<strix::PrefixCacheCheckpoint>();
    c->identity = id; c->digest = previous; c->block_rows = rows;
    c->position = tokens.size(); c->segments = segments;
    c->fixed = cache.allocate(24); c->metadata.assign(3, std::byte{1});
    return c;
}
Tokens followup(const Tokens& h) {
    auto t = h;
    for (std::uint32_t i = 0; i < 20; ++i) t.push_back(900000000U + i);  // short new question
    return t;
}

// 16 chats x 17 blocks, 16 follow-ups queued at once, 8 slots, capture pressure from 16 other chats.
// Returns the number of waiting follow-ups whose state was lost before their restore.
std::size_t burst(bool protect, bool cancel_one) {
    const auto id = identity_of("qcprot-model");
    const std::uint64_t per_state = blocks * segment_bytes + 24;
    auto cache = std::make_shared<strix::PrefixStateCache>(strix::PrefixStateCachePolicy{per_state * 17 + 4096, {}, 0}, heap);
    std::vector<Tokens> chats;
    for (std::uint32_t c = 0; c < 16; ++c) {
        chats.push_back(history(c));
        require(cache->insert(state(*cache, id, chats.back())), "insert chat state");
    }
    strix::serve::GenerationQueue queue(64);
    std::vector<std::shared_ptr<strix::serve::GenerationTicket>> tickets;
    for (const auto& h : chats) {
        strix::serve::GenerationJob job;
        job.prompt = followup(h);
        tickets.push_back(queue.submit(std::move(job)));
        require(tickets.back() != nullptr, "submit");
    }
    strix::serve::QueuedPrefixProtectionPolicy policy;
    policy.enabled = protect;  // max_prepare 4: four scans to track 16 waiting prompts (bounded per scan)
    strix::serve::QueuedPrefixProtection protector(policy,
        strix::serve::prefix_cache_queue_binding(cache, [id] { return id; }, rows));
    for (int i = 0; i < 4; ++i) protector.scan(queue);
    if (protect) {
        require(protector.stats().held == 16 && protector.stats().prepared == 16, "16 waiting states protected after 4 scans");
        require(cache->stats().queue_protected_entries == 16, "cache gauge: 16 protected entries");
    }
    if (cancel_one) {
        tickets[15]->cancel();
        protector.scan(queue);
        require(protector.stats().held == 15 && protector.stats().released_left == 1, "cancellation releases its protection");
        require(cache->stats().queue_protected_entries == 15, "cache gauge after cancellation");
    }
    // 8 slots: admit 8, each restores (lookup after admission) then releases its reference.
    std::size_t lost = 0;
    std::vector<strix::serve::TakenJob> running;
    const auto admit = [&] {
        auto taken = queue.take(false);
        require(taken.has_value(), "take");
        strix::serve::QueuedPrefixProtection::Prepared prepared;
        auto handle = protector.take(taken->ticket, &prepared);
        require(!protect || (handle && prepared), "admitted job carries its preparation and protection");
        const auto& p = taken->job.prompt;
        const auto hit = prepared ? cache->find_longest(*std::static_pointer_cast<const strix::PrefixLookupTicket>(prepared))
                                  : cache->find_longest(id, p, rows, p.size() - 1);
        if (!hit || hit->position != blocks * rows) ++lost;
        handle.reset();  // restore done
        running.push_back(std::move(*taken));
    };
    for (int s = 0; s < 8; ++s) admit();
    // Capture pressure while 8 (or 7) follow-ups wait: running jobs and 16 other chats capture new states.
    for (std::uint32_t c = 100; c < 116; ++c) {
        protector.scan(queue);
        static_cast<void>(cache->insert(state(*cache, id, history(c))));
    }
    const auto waiting = cancel_one ? 7 : 8;
    for (int s = 0; s < waiting; ++s) { protector.scan(queue); admit(); }
    protector.scan(queue);
    if (protect) {
        require(cache->stats().queue_protected_entries == 0 && cache->stats().queue_protected_bytes == 0, "no protection leaks");
        require(protector.stats().tracked == 0 && protector.stats().held == 0, "protector tracks nothing at the end");
        require(cache->stats().queue_protected_erased == 0, "no protected entry erased");
    }
    return lost;
}

void queue_protection() {
    require(burst(true, false) == 0, "protection on: zero protected states lost");
    require(burst(true, true) == 0, "protection on with a cancellation: zero lost");
    const auto lost = burst(false, false);
    require(lost > 0, "control: without protection the pressure loses waiting states");
    std::cout << "queue protection: on 0 lost, off " << lost << " of 8 waiting lost\n";
}

void cache_edges() {
    const auto id = identity_of("qcprot-edges");
    const std::uint64_t per_state = blocks * segment_bytes + 24;
    auto cache = std::make_shared<strix::PrefixStateCache>(strix::PrefixStateCachePolicy{per_state * 2 + 1024, {}, 0}, heap);
    const auto a = history(1), b = history(2);
    require(cache->insert(state(*cache, id, a)), "insert a");
    const auto fa = followup(a);
    auto ticket = cache->prepare_lookup(id, fa, rows, fa.size() - 1);
    // Cap below one state: refused, never forced.
    require(!cache->protect_longest(ticket, per_state / 2), "cap refuses");
    require(cache->stats().queue_protection_cap_skips == 1, "cap skip counted");
    // A miss counts and holds nothing.
    const auto fb = followup(b);
    require(!cache->protect_longest(cache->prepare_lookup(id, fb, rows, fb.size() - 1)), "miss");
    require(cache->stats().queue_protection_misses == 1, "miss counted");
    {
        auto p1 = cache->protect_longest(ticket);
        auto p2 = cache->protect_longest(ticket);
        require(p1 && p2 && p1.position() == blocks * rows, "two references on one entry");
        require(cache->stats().queue_protected_entries == 1, "one entry, two references");
        // Everything else under pressure: the protected entry survives, the capture of b is still admitted.
        require(cache->insert(state(*cache, id, b)), "insert b");
        require(cache->insert(state(*cache, id, history(3))), "insert c evicts b, not a");
        require(cache->find_longest(id, fa, rows, fa.size() - 1) != nullptr, "protected a survived");
        p1.release();
        require(cache->stats().queue_protected_entries == 1, "still referenced");
        auto moved = std::move(p2);
        require(!p2 && moved, "move transfers the reference");
    }
    require(cache->stats().queue_protected_entries == 0 && cache->stats().queue_protected_bytes == 0, "released");
    // A handle may outlive its store.
    auto late = cache->protect_longest(cache->prepare_lookup(id, fa, rows, fa.size() - 1));
    require(static_cast<bool>(late), "late handle");
    cache.reset();
    late.release();
    // Disabled protector or empty binding: nothing happens.
    strix::serve::QueuedPrefixProtection off({}, {});
    strix::serve::GenerationQueue q;
    off.scan(q);
    require(!off.enabled() && off.stats().scans == 0, "disabled protector is inert");
    require(!strix::serve::queued_prefix_protection_lever.default_on, "queue protection default OFF until measured");
}

void budget_rule() {
    using strix::serve::CacheBudgetPolicy;
    using strix::serve::CacheBudgetRule;
    using strix::serve::automatic_cache_budget;
    constexpr std::uint64_t gib = std::uint64_t{1} << 30, mib = std::uint64_t{1} << 20;
    // Legacy rule is the incumbent expression, bit for bit.
    for (std::uint64_t A : {6 * gib, 20 * gib, 64 * gib, 100 * gib})
        for (std::uint64_t R : {4 * gib, 14 * gib + 256 * mib})
            if (A >= R) require(automatic_cache_budget({}, A, R) == std::min({4 * gib, A / 16, A - R}), "legacy == min(4 GiB, A/16, A-R)");
    require(!strix::serve::cache_budget_share_lever.default_on, "share rule default OFF until measured");
    // Late fit, 16 streams at 32K: U 128 GiB, L 40 GiB, A 80 GiB, F 8 GiB, E 1 GiB, S 1 GiB.
    strix::decode_cli::CacheLateFit fit;
    fit.observation_id = 1; fit.limits_consistent = true; fit.aliasing_known = true;
    fit.U = 128 * gib; fit.L = 40 * gib; fit.A = 80 * gib;
    fit.F = 8 * gib; fit.E = 1 * gib; fit.S = 1 * gib;
    fit.checkpoint = 597 * mib; fit.device_unpaid = 0; fit.device_free = 8 * gib;
    fit.context = fit.context_off = 32768; fit.slots = fit.slots_off = 16;
    const auto reserve = *strix::decode_cli::cache_fit_reserve(fit);
    require(reserve == 14 * gib + 256 * mib, "reserve = 4 GiB + F + E + 256 MiB + S");
    const auto legacy = strix::decode_cli::fit_cache_late(fit);
    require(legacy.budget == 4 * gib && legacy.budget / (597 * mib) == 6, "legacy keeps six 597 MiB states");
    fit.budget_policy = CacheBudgetPolicy{CacheBudgetRule::share, 50, 12 * gib};
    const auto share = strix::decode_cli::fit_cache_late(fit);
    require(share.budget == 12 * gib, "share rule at a 12 GiB cap");
    require(16 * 597 * mib <= share.budget, "16 x 597 MiB fit at 12 GiB");
    require(share.budget <= *fit.A - reserve && *fit.L + reserve + share.budget <= *fit.U, "reserves respected");
    fit.budget_policy.cap_bytes = gib;
    require(strix::decode_cli::fit_cache_late(fit).budget == 4 * gib, "share cap is subordinate to the legacy floor");
    // Without a cap the share is half of A - R; at 100 % exactly A - R; never below the legacy minimum.
    fit.budget_policy.cap_bytes = 0;
    const auto half = strix::decode_cli::fit_cache_late(fit).budget;
    require(half == ((*fit.A - reserve) / 2) / 4096 * 4096, "half of what is left after the streams");
    fit.budget_policy.share_pct = 100;
    require(strix::decode_cli::fit_cache_late(fit).budget == (*fit.A - reserve) / 4096 * 4096, "100 % = A - R");
    fit.budget_policy.share_pct = 1;
    require(strix::decode_cli::fit_cache_late(fit).budget == 4 * gib, "never below the legacy minimum");
    // Tight memory: the share is bounded by A - R and the fit still passes.
    fit.A = 20 * gib; fit.budget_policy.share_pct = 50;
    const auto tight = strix::decode_cli::fit_cache_late(fit);
    require(tight.budget != 0 && tight.budget <= *fit.A - reserve, "tight: bounded by A - R");
    fit.A = reserve - 1;
    require(strix::decode_cli::fit_cache_late(fit).budget == 0, "below the reserve: declined as before");
    // Full-context chain floor. Qwen flash-next FAST + MTP: 29,952 B per position, 127 MiB fixed per checkpoint.
    const std::uint64_t per_row = 29952, fixed = 127 * mib;
    const auto chain = [&](std::uint64_t ctx) { return per_row * ctx + 2 * fixed; };
    for (std::uint64_t A : {6 * gib, 20 * gib, 64 * gib, 100 * gib})
        for (std::uint64_t R : {4 * gib, 14 * gib + 256 * mib})
            if (A >= R) {
                const auto legacy_rule = std::min({4 * gib, A / 16, A - R});
                // A chain within the rule changes nothing (16K: about 0.7 GiB; 64K about 2.1 GiB when A/16 covers it).
                if (chain(16384) <= legacy_rule)
                    require(automatic_cache_budget({}, A, R, chain(16384)) == legacy_rule, "chain within rule: unchanged");
                require(automatic_cache_budget({}, A, R, 0) == legacy_rule, "unknown chain: incumbent rule");
                // 256K (about 7.6 GiB) raises the budget to the chain, never above A - R.
                const auto b = automatic_cache_budget({}, A, R, chain(262144));
                require(b == std::max(legacy_rule, std::min(chain(262144), A - R)) && b <= A - R, "256K chain floor bounded by A - R");
            }
    // Late fit at 256K, one slot: U 128 GiB, L 70 GiB, A 50 GiB. Legacy keeps at most ~139K positions; the floor keeps one chain.
    strix::decode_cli::CacheLateFit lf;
    lf.observation_id = 1; lf.limits_consistent = true; lf.aliasing_known = true;
    lf.U = 128 * gib; lf.L = 70 * gib; lf.A = 50 * gib; lf.F = 2 * gib; lf.E = 1 * gib; lf.S = 1 * gib;
    lf.checkpoint = fixed + per_row * 16384; lf.device_unpaid = 0; lf.device_free = 8 * gib;
    lf.context = lf.context_off = 262144; lf.slots = lf.slots_off = 1;
    const auto incumbent = strix::decode_cli::fit_cache_late(lf).budget;
    require(incumbent == 50 * gib / 16 / 4096 * 4096 && (incumbent - fixed) / per_row < 262144 / 2 + 8192,
        "incumbent rule cannot hold a 256K chain");
    lf.chain = chain(262144);
    const auto floored = strix::decode_cli::fit_cache_late(lf);
    require(floored.budget >= chain(262144) - 4095 && floored.budget == chain(262144) / 4096 * 4096 &&
        floored.budget <= *lf.A - *strix::decode_cli::cache_fit_reserve(lf), "floor keeps one 256K chain inside A - R");
    lf.explicit_budget = 2 * gib;
    require(strix::decode_cli::fit_cache_late(lf).budget == 2 * gib, "explicit bytes are never raised");
    // Separate host and GPU pools: U, L and A are the host pool (31 GiB of RAM, 12 GiB in use). The owners' unique
    // backing (57 GiB) and the configured 120 GiB capacity belong to the GPU pool, which device_free checks.
    strix::decode_cli::CacheLateFit sp;
    sp.observation_id = 1; sp.limits_consistent = true; sp.headroom = 5 * gib;
    sp.U = 31 * gib; sp.L = 12 * gib; sp.A = 19 * gib; sp.F = 300 * mib; sp.E = 300 * mib; sp.S = 300 * mib;
    sp.checkpoint = fixed + per_row * 128; sp.device_unpaid = sp.F; sp.device_free = 48 * gib;
    sp.context = sp.context_off = 307200; sp.slots = sp.slots_off = 1;
    auto one_pool = sp;
    strix::decode_cli::bind_cache_fit_pool(one_pool, true, 57 * gib, 120 * gib);
    require(one_pool.aliasing_known && *one_pool.L == 57 * gib && *one_pool.A == 0 &&
        strix::decode_cli::fit_cache_late(one_pool).budget == 0, "one pool: the backing is resident in U");
    strix::decode_cli::bind_cache_fit_pool(sp, false, 57 * gib, 120 * gib);
    require(sp.aliasing_known && *sp.U == 31 * gib && *sp.L == 12 * gib && *sp.A == 19 * gib,
        "separate pools: GPU-pool owners and capacity leave the host pool as observed");
    const auto host_reserve = *strix::decode_cli::cache_fit_reserve(sp);
    require(host_reserve == 5 * gib + 1156 * mib, "host reserve = headroom + F + E + 256 MiB + S");
    const auto host_fit = strix::decode_cli::fit_cache_late(sp);
    require(host_fit.budget == 19 * gib / 16 && host_fit.reason == "fitted-host-budget", "host pool: incumbent rule on host RAM");
    sp.chain = chain(307200);
    require(strix::decode_cli::fit_cache_late(sp).budget == chain(307200) / 4096 * 4096, "a chain the host pool covers is retained");
    sp.L = 19 * gib; sp.A = 12 * gib;
    require(strix::decode_cli::fit_cache_late(sp).budget == 12 * gib - host_reserve, "a longer chain is cut to the host remainder");
    sp.A = host_reserve - 1;
    require(strix::decode_cli::fit_cache_late(sp).reason == "insufficient-host-headroom", "host pool below the reserve declines");
    sp.A = 12 * gib; sp.device_free = 500 * mib;
    require(strix::decode_cli::fit_cache_late(sp).reason == "staging-does-not-fit", "the GPU pool still bounds staging and unpaid owners");
    strix::decode_cli::bind_cache_fit_pool(sp, false, std::nullopt, 120 * gib);
    require(!sp.aliasing_known && strix::decode_cli::fit_cache_late(sp).reason == "owner-size-unknown",
        "separate pools: an unknown owner inventory still declines");
    // k-cachefix HIGH 1: the metadata reserve E is sized with automatic_cache_budget_bound, which must dominate the
    // budget the rule selects for every reserve, share component and chain included.
    strix::serve::CacheBudgetPolicy share_policy;
    share_policy.rule = strix::serve::CacheBudgetRule::share;
    for (std::uint64_t A : {6 * gib, 20 * gib, 64 * gib, 100 * gib})
        for (std::uint64_t R : {std::uint64_t{0}, 4 * gib, 14 * gib + 256 * mib, A})
            for (std::uint64_t ch : {std::uint64_t{0}, chain(16384), chain(262144)})
                for (std::uint64_t cap : {std::uint64_t{0}, 2 * gib, 40 * gib}) {
                    share_policy.cap_bytes = cap;
                    const auto b_legacy = strix::serve::automatic_cache_budget({}, A, R, ch);
                    const auto b_share = strix::serve::automatic_cache_budget(share_policy, A, R, ch);
                    require(b_legacy <= strix::serve::automatic_cache_budget_bound({}, A, ch), "bound covers legacy");
                    require(b_share <= strix::serve::automatic_cache_budget_bound(share_policy, A, ch), "bound covers share");
                }
    // The chain floor is row data: only the long single tiled-MTP rows carry it, so the qualified T2048 row keeps the
    // incumbent budget (no unproven raise when chain > A/16 fits in A - R).
    for (const auto& row : strix::decode_cli::automatic_prefix_auto_route_qualifications) {
        const bool long_row = row.family == "single-t8192" || row.family == "single-t16384";
        require(row.chain_floor == long_row, "chain floor only on the long single rows");
    }
}

void legacy_protected_budget(bool promotion_only = false) {
    const auto id = identity_of("legacy-protected-budget");
    const auto directory = std::filesystem::current_path() / "legacy-protected-budget";
    std::filesystem::create_directories(directory);
    strix::PrefixStateCachePolicy policy{(blocks * segment_bytes + 24) * 2 + 1024, directory, 0};
    policy.legacy = true;
    policy.retention = strix::PrefixCacheRetention::lru;
    const auto a = history(801), b = history(802), c = history(803);
    {
        strix::PrefixStateCache writer(policy, heap);
        require(writer.insert(state(writer, id, c)), "seed disk checkpoint");
        writer.flush();
        require(writer.stats().disk_writes != 0, "disk checkpoint written");
    }
    {
        strix::PrefixStateCache cache(policy, heap);
        require(cache.insert(state(cache, id, a)) && cache.insert(state(cache, id, b)), "fill legacy LRU");
        auto ha = cache.protect_longest(cache.prepare_lookup(id, a, rows, a.size()));
        auto hb = cache.protect_longest(cache.prepare_lookup(id, b, rows, b.size()));
        require(ha && hb, "protect all legacy victims");
        const auto retained = cache.stats().host_bytes;
        if (!promotion_only) require(!cache.insert(state(cache, id, c)), "protected legacy capture refused");
        require(cache.stats().host_bytes == retained && retained <= policy.host_byte_budget, "legacy capture stays within budget");
        const auto loaded = cache.find_longest(id, c, rows, c.size());
        require(loaded && cache.stats().disk_hits == 1, "legacy disk hit still returned");
        require(cache.stats().host_checkpoints == 2 && cache.stats().host_bytes == retained, "disk promotion cannot exceed budget");
    }
    std::filesystem::remove_all(directory);
}

void queue_prepare_host_only() {
    const auto id = identity_of("host-only-preparation");
    const auto directory = std::filesystem::current_path() / "queue-prepare-host-only";
    auto cache = std::make_shared<strix::PrefixStateCache>(strix::PrefixStateCachePolicy{1U << 20, directory, 0}, heap);
    auto tokens = history(901);
    const auto expected = tokens;
    require(cache->insert(state(*cache, id, tokens)), "host checkpoint with disk tier");
    cache->flush();
    // A probing preparation always populates disk, even for absent files.
    const auto probed = cache->prepare_lookup(id, tokens, rows, tokens.size());
    require(!probed.disk.empty(), "control probes the configured disk tier");
    auto binding = strix::serve::prefix_cache_queue_binding(cache, [id] { return id; }, rows, 0,
        [](std::uint64_t n) { return n; });
    auto prepared = binding.prepare(tokens);
    const auto ticket = std::static_pointer_cast<const strix::PrefixLookupTicket>(prepared);
    require(ticket && ticket->disk.empty() && ticket->disk_epoch == 0, "queue preparation performs no disk probes");
    tokens.clear();
    require(ticket->owned && *ticket->owned == expected, "host-only ticket owns its prompt");
    require(static_cast<bool>(binding.protect(prepared)), "host-only ticket protects host checkpoint");
    cache.reset();
    std::filesystem::remove_all(directory);
}

void retry_past_head_misses() {
    const auto id = identity_of("retry-fairness");
    auto cache = std::make_shared<strix::PrefixStateCache>(strix::PrefixStateCachePolicy{1U << 20, {}, 0}, heap);
    require(cache->insert(state(*cache, id, history(16))), "cache only the seventeenth history");
    strix::serve::GenerationQueue queue;
    for (std::uint32_t i = 0; i < 17; ++i) {
        strix::serve::GenerationJob job;
        job.prompt = followup(history(i));
        require(static_cast<bool>(queue.submit(std::move(job))), "enqueue fairness job");
    }
    strix::serve::QueuedPrefixProtectionPolicy policy;
    policy.enabled = true;
    strix::serve::QueuedPrefixProtection protection(policy,
        strix::serve::prefix_cache_queue_binding(cache, [id] { return id; }, rows));
    for (unsigned scan = 0; scan < 8; ++scan) {
        const auto before = protection.stats().attempts;
        protection.scan(queue);
        require(protection.stats().attempts - before <= policy.max_protect, "retry scan remains bounded");
    }
    require(protection.stats().prepared == 17 && protection.stats().held == 1, "later hit is not starved by persistent head misses");
}

void qualification_rows() {
    using namespace strix::decode_cli;
    const auto find = [](std::span<const CacheQualification> table, std::string_view evidence) -> const CacheQualification* {
        for (const auto& row : table) if (row.evidence_id == evidence) return &row;
        return nullptr;
    };
    std::size_t pending = 0;
    for (const auto evidence : {"QPC-SINGLE-32K-v1", "QPC-B8-v1", "QPC-B16-v1"}) {
        const auto* row = find(automatic_prefix_auto_route_qualifications, evidence);
        require(row && row->receipt_required && row->receipt.empty() && !row->qualified(), "pending prefix row unqualified");
        require(row->context_max == 32768, "pending rows cover context 32,768");
        auto flipped = *row;
        flipped.gpu_qualified = flipped.cost_qualified = flipped.resource_qualified = true;
        require(!flipped.qualified(), "flags alone never qualify a receipt-gated row");
        flipped.receipt = "node-receipt";
        require(flipped.qualified(), "flags + receipt qualify");
        ++pending;
    }
    for (const auto evidence : {"QBC-B8-v1", "QBC-B16-v1"}) {
        const auto* row = find(automatic_prefix_batch_cert_route_qualifications, evidence);
        require(row && row->use == CacheUse::batch_l0 && row->receipt_required && !row->qualified(), "pending cert row unqualified");
        ++pending;
    }
    require(pending == 5, "five pending rows");
    // Long-context single families (the tiles the plain server resolves): pending, never a permission, but named.
    for (const auto evidence : {"QPC-SINGLE-T8K-v1", "QPC-SINGLE-T16K-v1"}) {
        const auto* row = find(automatic_prefix_auto_route_qualifications, evidence);
        require(row && row->runner == CacheRunner::single_mtp && row->n_min == 1 && row->n_max == 1 &&
            row->context_max == 262144 && row->receipt_required && !row->qualified(), "long single row pending");
        require(!row->matches(CacheRunner::single_mtp, 1, 131072, row->tile, single_t2048_default_identity),
            "empty identity never matches the long row");
        auto filled = *row; filled.identity = single_t2048_default_identity; filled.identity.scheduler.short_rows = row->tile;
        require(filled.matches(CacheRunner::single_mtp, 1, 262144, row->tile, filled.identity) &&
            !filled.matches(CacheRunner::single_mtp, 1, 262145, row->tile, filled.identity) && !filled.qualified(),
            "a receipt identity spans the range up to 262,144 and still needs flags + receipt");
    }
    require(find(automatic_prefix_auto_route_qualifications, "QPC-SINGLE-T16K-v1")->context_min == 32768,
        "T16384 row starts where the server resolves automatic T16384");
    // Batch 16 at 32K: the AUTO gate finds a candidate row but no qualified one (empty identity never matches).
    const auto& b16 = *find(automatic_prefix_auto_route_qualifications, "QPC-B16-v1");
    require(!b16.matches(CacheRunner::batch_mtp, 16, 32768, 2048, single_t2048_default_identity), "empty identity never matches");
    // The incumbent single row is unchanged and still the only qualified one.
    std::size_t qualified = 0;
    for (const auto& row : automatic_prefix_auto_route_qualifications) qualified += row.qualified() ? 1U : 0U;
    require(qualified == 1 && automatic_prefix_auto_route_qualifications[0].context_max == 16384, "only single-t2048-default qualified");
}
} // namespace


// Capacity return: shrink releases only unleased bytes; leased (queue-protected) charge stays in the ledger.
void shrink_releases_unleased_only() {
    const auto id = identity_of("capacity-shrink");
    const std::uint64_t per_state = blocks * segment_bytes + 24;
    strix::PrefixStateCache cache(strix::PrefixStateCachePolicy{per_state * 3 + 1024, {}, 0}, heap);
    const auto a = history(11), b = history(12);
    require(cache.insert(state(cache, id, a)) && cache.insert(state(cache, id, b)), "seed two states");
    const auto fa = followup(a);
    auto lease = cache.protect_longest(cache.prepare_lookup(id, fa, rows, fa.size() - 1));
    require(bool(lease), "lease a");
    const auto before = cache.stats().host_bytes;
    const auto r = cache.shrink_to_release(per_state * 2);
    require(r.quota_released == per_state * 2 && r.budget_after == per_state + 1024, "quota lowered");
    require(r.evicted_bytes >= per_state && r.evicted_bytes < before, "only the unleased state left");
    const auto after = cache.stats();
    require(after.host_checkpoints == 1 && after.host_bytes <= before - per_state, "ledger consistent after eviction");
    require(after.capacity_returns == 1 && after.capacity_returned_bytes == per_state * 2, "return counted");
    require(bool(cache.find_longest(id, fa, rows, fa.size() - 1)), "leased state still served");
    // Everything: quota 0, leased state keeps its charge, no new capture can be admitted.
    const auto all = cache.shrink_to_release(UINT64_MAX);
    require(all.budget_after == 0 && cache.stats().capacity_disabled, "disabled");
    require(all.retained_after >= per_state, "leased bytes never released");
    require(!cache.insert(state(cache, id, history(13))), "no capture once disabled");
    lease.release();
}

// Growth that fits with the cache OFF succeeds after the quota is lowered; if that is not enough the cache
// disables and the slot is still built; a growth that cannot fit even with OFF is still refused.
void growth_returns_cache_capacity() {
    const auto id = identity_of("capacity-growth");
    const std::uint64_t per_state = blocks * segment_bytes + 24;
    const std::uint64_t quota = per_state * 4;
    strix::PrefixStateCache cache(strix::PrefixStateCachePolicy{quota, {}, 0}, heap);
    require(cache.insert(state(cache, id, history(21))), "seed");
    const strix::serve::ServingMemory cost{0, 0, 10, 10};
    const std::uint64_t retained = 1000, fixed = 100;
    const std::uint64_t total_free = retained + fixed + 10 + per_state * 2; // fits OFF with per_state*2 to spare
    std::string log;
    auto check = strix::serve::make_cache_returning_growth_check(retained, cost, fixed, quota, 0,
        [&] {
            const auto resident = cache.stats().host_bytes;
            const auto free_bytes = total_free + quota / 4;
            const auto avail = free_bytes > resident ? free_bytes - resident : 0;
            return strix::serve::BridgeGrowthObservation{avail, avail, resident, 0, {}, {}};
        },
        [&](std::uint64_t n) {
            const auto r = cache.shrink_to_release(n);
            return strix::serve::CacheCapacityReturn{n, r.quota_released, r.budget_after};
        },
        [&](const std::string& line) { log += line; });
    // The cache reserves its open quota, so the slot would not fit; returning the shortfall makes it fit.
    require(check(), "growth fits after the quota is lowered");
    require(cache.stats().capacity_returns >= 1 && log.find("quota lowered") != std::string::npos, "receipt printed");
    require(!cache.stats().capacity_disabled && cache.policy().host_byte_budget < quota, "partial return only");
    // Free memory that fits only with the cache entirely off: the cache disables, the slot is built.
    strix::PrefixStateCache second(strix::PrefixStateCachePolicy{quota, {}, 0}, heap);
    const auto one = identity_of("capacity-growth-2");
    require(second.insert(state(second, one, history(22))), "seed second");
    const auto leased = followup(history(22));
    auto lease = second.protect_longest(second.prepare_lookup(one, leased, rows, leased.size() - 1));
    require(bool(lease), "lease keeps the resident state charged");
    std::string log2;
    auto check2 = strix::serve::make_cache_returning_growth_check(retained, cost, fixed, quota, 0,
        [&] {
            // The leased resident payload is already used memory; only the open quota blocks the slot.
            const std::uint64_t free_bytes = retained + fixed + 10 + 1;
            return strix::serve::BridgeGrowthObservation{free_bytes, free_bytes, second.stats().host_bytes, 0, {}, {}};
        },
        [&](std::uint64_t n) {
            // In-flight captures hold part of the quota: a bounded request frees only half of what was asked.
            const auto r = second.shrink_to_release(n == UINT64_MAX ? n : n / 2);
            return strix::serve::CacheCapacityReturn{n, r.quota_released, r.budget_after};
        },
        [&](const std::string& line) { log2 += line; });
    require(check2(), "slot still built after the cache disables");
    require(second.stats().capacity_disabled && log2.find("prefix cache: off (capacity returned to slots:") != std::string::npos,
        "disable receipt printed");
    // Even with the cache off the slot does not fit: refused, not built.
    auto refuse = strix::serve::make_cache_returning_growth_check(retained, cost, fixed, quota, 0,
        [&] { return strix::serve::BridgeGrowthObservation{retained / 2, retained / 2, 0, 0, {}, {}}; },
        [&](std::uint64_t n) { return strix::serve::CacheCapacityReturn{n, 0, 0}; }, [](const std::string&) {});
    require(!refuse(), "growth that cannot fit with OFF is still refused");
    lease.release();
}

void allocation_guard_refuses_capture() {
    require(strix::decode_cli::cache_allocation_keeps_headroom(1U << 20, 8ULL << 30, 8ULL << 30, 0), "ample headroom");
    require(!strix::decode_cli::cache_allocation_keeps_headroom(5ULL << 30, 8ULL << 30, std::nullopt, 0), "cuts 4 GiB floor");
    require(!strix::decode_cli::cache_allocation_keeps_headroom(1, 8ULL << 30, 4ULL << 30, 8ULL << 30), "GTT below floor");
    require(!strix::decode_cli::cache_allocation_keeps_headroom(1, std::nullopt, std::nullopt, 0), "unknown refuses");
    strix::PrefixStateCache cache(strix::PrefixStateCachePolicy{1U << 20, {}, 0}, heap);
    std::uint64_t asked = 0, calls = 0; bool allow = true;
    cache.set_allocation_guard([&](std::uint64_t n) { asked = n; ++calls; return allow; });
    // cx-revcache2 HIGH 4: one observation per operation, for the whole physical reservation.
    auto a = cache.reserve(512);
    require(bool(a) && asked == 512 && calls == 1, "operation payload asked once");
    // Dynamic staging is part of the same operation; a's unallocated credit is not in the observation yet.
    auto b = cache.reserve(256, nullptr, {}, false, 1000);
    require(bool(b) && asked == 256 + 1000 + 512 && calls == 2, "staging + shared credit of admitted operations");
    calls = 0;
    static_cast<void>(cache.allocate(512, a));
    require(calls == 0, "allocations of an admitted operation never re-observe");
    b.staging_allocated();
    auto c = cache.reserve(128);
    require(bool(c) && asked == 128 + 256, "allocated payload and resident staging leave the credit");
    // A run of small operations is judged with the credit of the earlier ones, not each alone.
    allow = false;
    auto d = cache.reserve(64);
    require(!d && cache.stats().capture_skips_headroom == 1, "refused and counted");
    allow = true;
    static_cast<void>(cache.allocate(256, b));
    static_cast<void>(cache.allocate(128, c));
}

// cx-revcache3 HIGH 5/MED 7: unverifiable limits refuse, legacy disk reads ask the guard once for the whole
// operation before the first allocation, and no public allocation overload bypasses the guard.
void hot_guard_and_legacy_read() {
    using strix::decode_cli::cache_allocation_refusal;
    const std::uint64_t gib = 1ULL << 30;
    require(cache_allocation_refusal(1U << 20, 8 * gib, 8 * gib, 0, true) == nullptr, "proven limits admit");
    const char* unproven = cache_allocation_refusal(1U << 20, 64 * gib, std::nullopt, 0, false);
    require(unproven && std::string(unproven) == "memory-bound-unverified", "unverifiable cgroup is a named refusal");
    const char* tight = cache_allocation_refusal(5 * gib, 8 * gib, std::nullopt, 0, true);
    require(tight && std::string(tight) == "host-headroom", "proven but short is a headroom refusal");
    {
        strix::PrefixStateCache cache(strix::PrefixStateCachePolicy{1U << 20, {}, 0}, heap);
        std::uint64_t calls = 0; bool allow = false;
        cache.set_allocation_guard([&](std::uint64_t) { ++calls; return allow; });
        bool threw = false;
        try { static_cast<void>(cache.allocate(64)); } catch (const strix::PrefixCacheAllocationFailure&) { threw = true; }
        require(threw && calls == 1, "the direct allocate overload asks the guard");
    }
    const auto id = identity_of("legacy-read-guard");
    const auto directory = std::filesystem::current_path() / "legacy-read-guard";
    std::filesystem::create_directories(directory);
    strix::PrefixStateCachePolicy policy{(blocks * segment_bytes + 24) * 2 + 1024, directory, 0};
    policy.legacy = true;
    policy.retention = strix::PrefixCacheRetention::lru;
    const auto c = history(811);
    {
        strix::PrefixStateCache writer(policy, heap);
        require(writer.insert(state(writer, id, c)), "seed disk checkpoint");
        writer.flush();
        require(writer.stats().disk_writes != 0, "disk checkpoint written");
    }
    std::uint64_t allocations = 0, calls = 0, asked = 0; bool allow = false;
    const auto counting = [&](std::uint64_t bytes) { ++allocations; return heap(bytes); };
    {
        strix::PrefixStateCache cache(policy, counting);
        cache.set_allocation_guard([&](std::uint64_t n) { ++calls; asked = n; return allow; });
        require(!cache.find_longest(id, c, rows, c.size()), "checkpoint above the current quota recomputes");
        require(allocations == 0 && calls == 1 && cache.stats().capture_skips_headroom == 1,
            "refused before any allocation, guard asked once");
    }
    {
        allow = true; calls = 0; asked = 0; allocations = 0;
        strix::PrefixStateCache cache(policy, counting);
        cache.set_allocation_guard([&](std::uint64_t n) { ++calls; asked = n; return allow; });
        require(cache.find_longest(id, c, rows, c.size()) != nullptr, "legacy read within quota is served");
        require(calls == 1 && asked == blocks * segment_bytes + 24, "guard asked once for fixed block + all segments");
        require(allocations == blocks + 1, "one allocation per segment plus the fixed block");
    }
    {   // cx-revcache4 H5: a legacy read holds a credit for the whole operation. A second reader starting while the first
        // holds its credit (nested from the first's guard call, i.e. between its check and its allocations) asks the
        // guard for both reads, not only its own.
        const auto h5_one = blocks * segment_bytes + 24;
        strix::PrefixStateCache cache(policy, counting);
        std::vector<std::uint64_t> h5_seen; bool h5_nested = false;
        cache.set_allocation_guard([&](std::uint64_t n) {
            h5_seen.push_back(n);
            if (!h5_nested) {
                h5_nested = true;
                require(cache.find_longest(id, c, rows, c.size()) != nullptr, "second concurrent legacy reader is served");
            }
            return true;
        });
        require(cache.find_longest(id, c, rows, c.size()) != nullptr, "first legacy reader is served");
        require(h5_seen.size() == 2 && h5_seen[0] == h5_one && h5_seen[1] == 2 * h5_one,
            "concurrent legacy readers are charged together: the guard sees both credits");
        h5_seen.clear(); h5_nested = true;
        strix::PrefixStateCache h5_after(policy, counting);
        h5_after.set_allocation_guard([&](std::uint64_t n) { h5_seen.push_back(n); return true; });
        require(h5_after.find_longest(id, c, rows, c.size()) != nullptr && h5_seen.size() == 1 && h5_seen[0] == h5_one,
            "credits are returned when the reads end");
    }
    {   // cx-revcache4 H5: a segment file replaced between the size check and the read (here: from inside the guard
        // call, after inspection) is refused before its payload allocation; the request recomputes.
        allocations = 0;
        strix::PrefixStateCache cache(policy, counting);
        cache.set_allocation_guard([&](std::uint64_t) {
            for (const auto& h5_entry : std::filesystem::directory_iterator(directory)) {
                const auto h5_name = h5_entry.path().filename().string();
                if (h5_name.rfind("seg-", 0) != 0) continue;
                std::fstream h5_file(h5_entry.path(), std::ios::in | std::ios::out | std::ios::binary);
                std::uint64_t h5_bytes = 0;
                h5_file.seekg(120); h5_file.read(reinterpret_cast<char*>(&h5_bytes), sizeof(h5_bytes)); // SegmentHeader::payload_bytes
                h5_bytes += 64U;
                h5_file.seekp(120); h5_file.write(reinterpret_cast<const char*>(&h5_bytes), sizeof(h5_bytes));
            }
            return true;
        });
        require(!cache.find_longest(id, c, rows, c.size()) && allocations == 1,
            "a segment replaced after the size check is refused before its allocation (only the fixed block was allocated)");
    }
    std::filesystem::remove_all(directory);
    // The key digest is the digest of the loaded bytes; a configured role without one is an error.
    strix::ModelContentIdentity loaded = identity_of("loaded bytes"), absent = identity_of("absent");
    require(strix::prefix_cache_key_asset(true, loaded, absent) == loaded, "key uses the loaded digest");
    require(strix::prefix_cache_key_asset(false, strix::ModelContentIdentity{}, absent) == absent, "unconfigured is absent");
    bool refused = false;
    try { static_cast<void>(strix::prefix_cache_key_asset(true, strix::ModelContentIdentity{}, absent)); }
    catch (const std::runtime_error&) { refused = true; }
    require(refused, "configured asset without a loaded digest is refused");
}

// cx-revcache2 HIGH 3, in the review's units: OFF needs 100, memory 130, quota 20, pending staging 40.
void retirement_returns_staging() {
    const strix::serve::ServingMemory cost{0, 0, 100, 100};
    std::uint64_t budget = 20, shrinks = 0;
    const auto shrink = [&](std::uint64_t n) {
        ++shrinks; const auto r = std::min(n, budget); budget -= r;
        return strix::serve::CacheCapacityReturn{n, r, budget};
    };
    std::string log;
    std::uint64_t host = 130, staging_resident = 0;
    auto check = strix::serve::make_cache_returning_growth_check(0, cost, 0, 20, 40,
        [&] { return strix::serve::BridgeGrowthObservation{host, host, 0, staging_resident, {}, {}}; },
        shrink, [&](const std::string& line) { log += line; });
    require(check(), "fits once the retired store stops committing staging");
    require(!budget && log.find("prefix cache: off (capacity returned to slots: 20 bytes)") != std::string::npos,
        "the first shrink exhausted the quota: OFF receipt printed");
    require(check() && shrinks == 2, "retired: judged by OFF terms, no further shrink");
    // A leased staging buffer that still exists is resident: it stays inside the observation, never subtracted.
    budget = 20; log.clear(); host = 120; staging_resident = 10;
    auto leased = strix::serve::make_cache_returning_growth_check(0, cost, 0, 20, 40,
        [&] { return strix::serve::BridgeGrowthObservation{host, host, 0, staging_resident, {}, {}}; },
        shrink, [&](const std::string& line) { log += line; });
    require(leased(), "leased staging counted by the observation, future staging returned");
    // Contract: quota already 0 but the live activation still reports S; only staging is outstanding.
    budget = 0; log.clear(); host = 130; staging_resident = 0;
    auto staging_only = strix::serve::make_cache_returning_growth_check(0, cost, 0, 0, 0,
        [&] { return strix::serve::BridgeGrowthObservation{host, host, 0, 0, std::uint64_t{0}, std::uint64_t{40}}; },
        shrink, [&](const std::string& line) { log += line; });
    require(staging_only() && log.find("prefix cache: off") != std::string::npos, "outstanding staging alone is retired");
    // Does not fit even OFF: refused.
    budget = 20; host = 90;
    auto refuse = strix::serve::make_cache_returning_growth_check(0, cost, 0, 20, 40,
        [&] { return strix::serve::BridgeGrowthObservation{host, host, 0, 0, {}, {}}; }, shrink, [](const std::string&) {});
    require(!refuse(), "a slot that does not fit OFF is refused");
}

// cx-revcache3 HIGH 4, in the review's units: 130 free without the cache, OFF needs 100, 40 held by a finished slot.
void finished_slot_lease_does_not_latch_growth() {
    const strix::serve::ServingMemory cost{0, 0, 100, 100};
    std::uint64_t budget = 20;
    const auto shrink = [&](std::uint64_t n) {
        const auto r = std::min(n, budget); budget -= r;
        return strix::serve::CacheCapacityReturn{n, r, budget};
    };
    std::uint64_t leased = 40, observations = 0;
    auto check = strix::serve::make_cache_returning_growth_check(0, cost, 0, 20, 0,
        [&] { ++observations; const std::uint64_t host = 130 - leased;
              return strix::serve::BridgeGrowthObservation{host, host, 0, 0, {}, {}}; },
        shrink, [](const std::string&) {});
    strix::serve::GrowthDeclineLatch latch;
    require(!latch.blocked() && !check(), "a finished slot's leases leave 90 free: growth declined");
    latch.decline();
    const auto seen = observations;
    for (int step = 0; step < 100; ++step) require(latch.blocked(), "a decline stands while nothing was released");
    require(observations == seen, "no re-observation without a release (bounded)");
    leased = 0; latch.released(); // finish / cancel ended the request: the leases are dropped
    require(!latch.blocked() && check(), "after the release the re-observation sees 130 and growth succeeds");
    leased = 40; latch.decline();
    require(latch.blocked(), "a still-short retry latches again until the next release");
    latch.released();
    require(!latch.blocked(), "and is retried once more after that release");
}

int main(int argc, char** argv) {
    try {
        if (argc == 2) {
            const std::string test = argv[1];
            if (test == "legacy-capture") legacy_protected_budget();
            else if (test == "legacy-promotion") legacy_protected_budget(true);
            else if (test == "host-only") queue_prepare_host_only();
            else if (test == "fair-retry") retry_past_head_misses();
            else throw std::runtime_error("unknown test case");
            return 0;
        }
        shrink_releases_unleased_only();
        growth_returns_cache_capacity();
        allocation_guard_refuses_capture();
        hot_guard_and_legacy_read();
        retirement_returns_staging();
        finished_slot_lease_does_not_latch_growth();
        queue_protection();
        cache_edges();
        legacy_protected_budget();
        queue_prepare_host_only();
        retry_past_head_misses();
        budget_rule();
        qualification_rows();
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
    std::cout << "prefix queue protection tests: OK\n";
    return 0;
}
