#include "strix/serve/replica_router.hpp"

#include "strix/serve/json.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace strix::serve {
namespace {

constexpr std::uint64_t kFnvOffset = 1469598103934665603ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

std::uint64_t fnv(std::uint64_t h, std::string_view bytes) noexcept {
    for (const char c : bytes) { h ^= static_cast<unsigned char>(c); h *= kFnvPrime; }
    return h;
}

// Final avalanche (splitmix64) so table slots do not follow FNV's weak low bits. Never returns 0 (0 = empty slot).
std::uint64_t mix(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27U)) * 0x94d049bb133111ebULL;
    x ^= x >> 31U;
    return x ? x : 1;
}

std::uint64_t reported_load(const ReplicaState& s) noexcept {
    const auto load = s.capacity.slots_busy + s.capacity.queue_depth;
    return load < s.capacity.slots_busy ? ~0ULL : load;
}

// Cap one estimate to 32 bits so the sum fits for any supported server's in-flight connection cap.
std::uint64_t estimated_work(const RouteRequest& request) noexcept {
    return std::clamp<std::uint64_t>(request.estimated_tokens, 1U, std::numeric_limits<std::uint32_t>::max());
}

// The prompt part of a request (its prefill phase), and the output it is expected to generate.
std::uint64_t prefill_work(const RouteRequest& request) noexcept {
    return std::clamp<std::uint64_t>(request.prompt_tokens ? request.prompt_tokens : request.estimated_tokens, 1U,
        std::numeric_limits<std::uint32_t>::max());
}

std::uint64_t generation_work(const RouteRequest& request, std::uint64_t unspecified) noexcept {
    if (request.prompt_tokens == 0U || request.estimated_tokens <= request.prompt_tokens) return unspecified;
    return std::min<std::uint64_t>(request.estimated_tokens - request.prompt_tokens, std::numeric_limits<std::uint32_t>::max());
}

std::uint64_t json_u64(const Json* value) {
    if (!value || !value->is_number()) return 0;
    const double d = value->as_double();
    return d <= 0 ? 0 : d >= 18446744073709549568.0 ? ~0ULL : static_cast<std::uint64_t>(d);
}

} // namespace

std::string_view route_reason_name(RouteReason reason) noexcept {
    switch (reason) {
    case RouteReason::session: return "session";
    case RouteReason::prefix: return "prefix";
    case RouteReason::load: return "load";
    case RouteReason::saturated: return "saturated";
    default: return "none";
    }
}

std::string_view work_policy_name(WorkPolicy policy) noexcept {
    return policy == WorkPolicy::priced ? "priced" : policy == WorkPolicy::tokens ? "tokens" : "count";
}

ReplicaRouter::ReplicaRouter(std::size_t replicas, std::size_t affinity_entries, std::size_t block_bytes,
    bool work_aware, bool prefer_capacity)
    : ReplicaRouter(replicas, [&] {
          ReplicaRouterOptions options;
          options.affinity_entries = affinity_entries;
          options.block_bytes = block_bytes;
          options.work = work_aware ? WorkPolicy::tokens : WorkPolicy::count;
          options.prefer_capacity = prefer_capacity;
          options.idle_peer_guard = false;
          options.slot_cap = false;
          return options;
      }()) {}

ReplicaRouter::ReplicaRouter(std::size_t replicas, const ReplicaRouterOptions& options)
    : options_(options), priced_(options.work == WorkPolicy::priced), inflight_(replicas, 0),
      inflight_tokens_(options.work != WorkPolicy::count ? replicas : 0U, 0), reserved_kv_bytes_(replicas, 0),
      ewma_decode_(replicas), ewma_prefill_(replicas),
      sessions_(options.affinity_entries), chains_(options.affinity_entries),
      session_ways_(std::clamp<std::size_t>(options.affinity_entries, 1U, kSessionWays)) {
    if (replicas == 0 || replicas > kMaxReplicas) throw std::invalid_argument("replica router: 1..64 replicas");
    if (options.affinity_entries == 0) throw std::invalid_argument("replica router: affinity_entries must be positive");
    if (options.block_bytes == 0) throw std::invalid_argument("replica router: block_bytes must be positive");
    if (options.work != WorkPolicy::count && options.work != WorkPolicy::tokens && options.work != WorkPolicy::priced)
        throw std::invalid_argument("replica router: unknown work policy");
    if (!(options.ewma_alpha > 0.0 && options.ewma_alpha <= 1.0) || !(options.speed_tie >= 0.0) ||
        !std::isfinite(options.speed_tie) || !(options.cohort_dilation >= 0.0) || !std::isfinite(options.cohort_dilation) ||
        !(options.guard_cost_ratio > 0.0) || !std::isfinite(options.guard_cost_ratio) ||
        options.default_generation_tokens == 0)
        throw std::invalid_argument("replica router: invalid policy constants");
}

// Chain hash of block i covers blocks 0..i, so equal hashes mean an equal prefix up to that block boundary.
// Only full blocks count: a partial tail is the part of the prompt most likely to differ.
template<class F> void ReplicaRouter::for_each_block(std::string_view prompt, F&& visit) const {
    std::uint64_t h = kFnvOffset;
    for (std::size_t at = 0; at + options_.block_bytes <= prompt.size(); at += options_.block_bytes) {
        h = fnv(h, prompt.substr(at, options_.block_bytes));
        if (!visit(mix(h))) return;
    }
}

std::uint64_t ReplicaRouter::session_hash(std::string_view session_key) noexcept {
    return mix(fnv(kFnvOffset, session_key));
}

// First slot of the key's set. The table is sets of session_ways_ slots; slots past the last whole set stay unused.
std::size_t ReplicaRouter::session_set(std::uint64_t key) const noexcept {
    return static_cast<std::size_t>(key % (sessions_.size() / session_ways_)) * session_ways_;
}

const ReplicaRouter::Session* ReplicaRouter::find_session(std::uint64_t key) const noexcept {
    const std::size_t first = session_set(key);
    for (std::size_t way = 0; way < session_ways_; ++way) {
        const Session& slot = sessions_[first + way];
        if (slot.key == key && slot.replica_plus_one != 0U) return &slot;
    }
    return nullptr;
}

void ReplicaRouter::bind_session_slot(std::uint64_t key, std::size_t replica) noexcept {
    const std::size_t first = session_set(key);
    Session* target = nullptr;
    for (std::size_t way = 0; way < session_ways_ && !target; ++way)
        if (sessions_[first + way].key == key && sessions_[first + way].replica_plus_one != 0U)
            target = &sessions_[first + way];
    for (std::size_t way = 0; way < session_ways_ && !target; ++way)
        if (sessions_[first + way].replica_plus_one == 0U) target = &sessions_[first + way];
    if (!target) {
        // The set is full: the slot unused for the longest (distance on the wrapping clock) gives way.
        target = &sessions_[first];
        for (std::size_t way = 1; way < session_ways_; ++way) {
            Session& slot = sessions_[first + way];
            if (session_clock_ - slot.used > session_clock_ - target->used) target = &slot;
        }
    }
    *target = Session{key, static_cast<std::uint32_t>(replica + 1U), ++session_clock_};
}

std::size_t ReplicaRouter::place(const RouteRequest& request, std::span<const ReplicaState> states) {
    return place(request, states, 0);
}

std::size_t ReplicaRouter::place(const RouteRequest& request, std::span<const ReplicaState> states,
    std::uint64_t excluded) {
    if (states.size() != inflight_.size()) throw std::invalid_argument("replica router: one state per replica");
    const std::lock_guard lock(mutex_);
    const std::size_t n = inflight_.size();
    const auto load = [&](std::size_t r) -> std::uint64_t {
        const std::uint64_t reported = reported_load(states[r]);
        if (!states[r].routed_at_probe) return std::max(reported, inflight_[r]);
        if (reported == ~0ULL) return reported;
        // Untracked work (placed outside this router) as of the probe, plus the router's live count.
        const std::uint64_t untracked = reported - std::min(reported, *states[r].routed_at_probe);
        const std::uint64_t own = inflight_[r];
        return untracked > ~std::uint64_t{0} - own ? ~std::uint64_t{0} : own + untracked;
    };
    const auto candidate = [&](std::size_t r) { return states[r].healthy && !((excluded >> r) & 1U); };
    // A request that holds no slot (a control request) is outside the cap, the KV credit and every ledger.
    const bool holds = request.holds_slot;
    const auto slot_free = [&](std::size_t r) {
        return !options_.slot_cap || !holds || load(r) < states[r].capacity.slots_total;
    };
    const auto kv_fits = [&](std::size_t r, bool without_own_reservations) {
        if (request.kv_bytes_required == 0U || !holds) return true;
        const auto free = states[r].capacity.kv_bytes_free.value_or(0U);
        const auto held = without_own_reservations ? 0U : std::min(free, reserved_kv_bytes_[r]);
        return request.kv_bytes_required <= free - held;
    };
    const auto usable = [&](std::size_t r) { return candidate(r) && slot_free(r) && kv_fits(r, false); };
    // Healthy, and only work already admitted stands in the way: a completion can make it usable.
    const auto waits_for_capacity = [&](std::size_t r) {
        return options_.slot_cap && holds && candidate(r) && !usable(r) && kv_fits(r, true);
    };
    const auto refused = [&](bool saturated) {
        last_reason_ = saturated ? RouteReason::saturated : RouteReason::none;
        return kNoReplica;
    };
    const bool work_aware = !inflight_tokens_.empty();
    const auto incoming = estimated_work(request);
    const auto work = [&](std::size_t r) {
        // A status poll may see jobs submitted outside this router. Price those untracked jobs
        // at the arriving request's size, and avoid counting local reservations twice.
        const auto untracked = load(r) - inflight_[r];
        return static_cast<double>(inflight_tokens_[r]) + static_cast<double>(untracked) * static_cast<double>(incoming);
    };

    // Millisecond objective of the priced policy. An estimate that has gone without a sample while its replica was
    // passed over moves toward the fastest known one (confidence()), so a single bad sample cannot keep a replica
    // out of rotation. Unknown speeds take the mean of the known ones (so an unmeasured replica is neither favoured
    // nor avoided); with none known both phases weigh one unit per token, which is the token-sum rule. Speeds within
    // speed_tie of the fastest count as the fastest, so two like nodes tie exactly and the tie-break (requests in
    // flight, KV bucket, round robin) decides instead of estimator noise.
    const double prompt = static_cast<double>(prefill_work(request));
    const double output = static_cast<double>(generation_work(request, options_.default_generation_tokens));
    std::array<double, kMaxReplicas> prefill_cost{}, decode_cost{};
    if (priced_) {
        const auto resolve = [&](std::array<double, kMaxReplicas>& cost, const std::vector<Estimate>& own,
                                 double ReplicaState::* supplied, double prior) {
            double fastest = 0.0;
            for (std::size_t r = 0; r < n; ++r) {
                cost[r] = own[r].value > 0.0 ? own[r].value : states[r].*supplied > 0.0 ? states[r].*supplied : 0.0;
                if (candidate(r) && cost[r] > 0.0) fastest = fastest > 0.0 ? std::min(fastest, cost[r]) : cost[r];
            }
            double sum = 0.0;
            std::size_t known = 0;
            for (std::size_t r = 0; r < n; ++r) {
                if (!(cost[r] > 0.0)) continue;
                if (fastest > 0.0 && cost[r] > fastest && own[r].value > 0.0)
                    cost[r] = fastest + confidence(own[r]) * (cost[r] - fastest);
                if (!candidate(r)) continue;
                sum += cost[r];
                ++known;
            }
            const double neutral = known ? sum / static_cast<double>(known) : prior;
            if (!known) fastest = prior;
            for (std::size_t r = 0; r < n; ++r) {
                if (!(cost[r] > 0.0)) cost[r] = neutral;
                if (cost[r] <= fastest * (1.0 + options_.speed_tie)) cost[r] = fastest;
            }
        };
        resolve(prefill_cost, ewma_prefill_, &ReplicaState::ewma_prefill_ms_per_ktok, 1000.0);
        resolve(decode_cost, ewma_decode_, &ReplicaState::ewma_ms_per_token, 1.0);
    }
    const auto own_cost = [&](std::size_t r) {   // the request alone on an idle replica, nothing cached
        return prompt * prefill_cost[r] / 1000.0 + output * decode_cost[r];
    };
    const auto cost = [&](std::size_t r, double prefix_fraction) {
        const auto slots = load(r);
        const double untracked = static_cast<double>(slots - std::min(slots, inflight_[r]));
        const double prefilling = static_cast<double>(inflight_tokens_[r]) + untracked * prompt;
        return (prefilling + (1.0 - prefix_fraction) * prompt) * prefill_cost[r] / 1000.0 +
               (1.0 + options_.cohort_dilation * static_cast<double>(slots)) * output * decode_cost[r];
    };
    const auto idle = [&](std::size_t r) {
        return load(r) == 0U && (inflight_tokens_.empty() || inflight_tokens_[r] == 0U);
    };
    const auto free_kv = [&](std::size_t i) -> std::optional<std::uint64_t> {
        // Compare KV only when both workers publish a credit. A legacy/unknown value is not a zero.
        const auto kv = states[i].capacity.kv_bytes_free;
        if (!kv) return {};
        return *kv - std::min(*kv, reserved_kv_bytes_[i]);
    };
    const auto less_loaded = [&](std::size_t a, std::size_t b) {
        if (work_aware) {
            const double aw = work(a), bw = work(b);
            if (aw != bw) return aw < bw;
        }
        return load(a) < load(b);
    };

    // Least loaded usable replica: the fallback, and the reference of the imbalance rule.
    std::size_t least = kNoReplica;
    bool saturated = false;
    if (priced_) {
        std::uint64_t tied = 0;
        double lowest = 0.0;
        for (std::size_t r = 0; r < n; ++r) {
            saturated |= waits_for_capacity(r);
            if (!usable(r)) continue;
            const double j = cost(r, 0.0);
            if (!tied || j < lowest) { lowest = j; tied = 1ULL << r; }
            else if (j == lowest) tied |= 1ULL << r;
        }
        if (tied & (tied - 1U)) {
            // Equal cost: the replica with fewer requests in flight. With cohort_dilation = 0 this is what keeps
            // decoding requests spread without a price for the cohort.
            std::uint64_t fewest = ~std::uint64_t{0}, kept = 0;
            for (std::size_t r = 0; r < n; ++r) {
                if (!((tied >> r) & 1U)) continue;
                const auto slots = load(r);
                if (slots < fewest) { fewest = slots; kept = 1ULL << r; }
                else if (slots == fewest) kept |= 1ULL << r;
            }
            tied = kept;
        }
        if (options_.prefer_capacity && (tied & (tied - 1U))) {
            // 5 % buckets of free KV against the largest published total (or free amount) of the tied replicas: a
            // few bytes of difference between two status reads no longer decide a whole burst.
            std::uint64_t reference = 0;
            bool all_publish = true;
            for (std::size_t r = 0; r < n; ++r) {
                if (!((tied >> r) & 1U)) continue;
                const auto kv = states[r].capacity.kv_bytes_free;
                all_publish &= kv.has_value();
                reference = std::max({reference, states[r].kv_bytes_total, kv.value_or(0U)});
            }
            const auto keep_best = [&](auto&& rank) {
                std::uint64_t best = 0, kept = 0;
                for (std::size_t r = 0; r < n; ++r) {
                    if (!((tied >> r) & 1U)) continue;
                    const std::uint64_t value = rank(r);
                    if (!kept || value > best) { best = value; kept = 1ULL << r; }
                    else if (value == best) kept |= 1ULL << r;
                }
                tied = kept;
            };
            if (all_publish && reference != 0U)
                keep_best([&](std::size_t r) {
                    return static_cast<std::uint64_t>(20.0 * static_cast<double>(*free_kv(r)) / static_cast<double>(reference));
                });
            keep_best([&](std::size_t r) { return states[r].capacity.slots_total; });
        }
        for (std::size_t step = 0; tied && step < n; ++step) {
            const std::size_t r = (cursor_ + step) % n;
            if ((tied >> r) & 1U) { least = r; break; }
        }
    } else {
        for (std::size_t r = 0; r < n; ++r) {
            saturated |= waits_for_capacity(r);
            if (!usable(r)) continue;
            if (least == kNoReplica) { least = r; continue; }
            if (less_loaded(r, least)) { least = r; continue; }
            if (less_loaded(least, r)) continue;
            if (options_.prefer_capacity) {
                const auto a = free_kv(r), b = free_kv(least);
                if (a && b && *a != *b) {
                    if (*a > *b) least = r;
                    continue;
                }
                if (states[r].capacity.slots_total != states[least].capacity.slots_total) {
                    if (states[r].capacity.slots_total > states[least].capacity.slots_total) least = r;
                    continue;
                }
            }
            const double ea = states[r].ewma_ms_per_token, eb = states[least].ewma_ms_per_token;
            if (ea > 0 && eb > 0 && ea < eb) least = r;
        }
    }
    if (least == kNoReplica) return refused(saturated);

    std::size_t chosen = kNoReplica;
    RouteReason reason = RouteReason::load;
    std::uint64_t session_key = 0;
    if (!request.session_key.empty()) {
        session_key = session_hash(request.session_key);
        if (const Session* session = find_session(session_key)) {
            const std::size_t holder = session->replica_plus_one - 1U;
            if (holder < n && states[holder].healthy && !((excluded >> holder) & 1U)) {
                if (!usable(holder)) return refused(waits_for_capacity(holder));
                chosen = holder;
                reason = RouteReason::session;
            }
        }
    }
    if (chosen == kNoReplica) {
        // Per replica: the depth of the deepest block recorded for it. The key of a block is the hash of the whole
        // prefix up to it, so a recorded block proves every block before it: a slot that another prompt took in
        // between (the table is direct-mapped) is passed over and the scan goes on to the deeper blocks.
        std::uint64_t usable_mask = 0;
        for (std::size_t r = 0; r < n; ++r) if (usable(r)) usable_mask |= 1ULL << r;
        std::array<std::size_t, kMaxReplicas> blocks{};
        std::uint64_t best_mask = 0;
        std::size_t depth = 0, at = 0;
        for_each_block(request.prompt_bytes, [&](std::uint64_t key) {
            ++at;
            const Chain& c = chains_[key % chains_.size()];
            const std::uint64_t holders = c.key == key ? c.mask & usable_mask : 0U;
            if (!holders) return true;
            best_mask = holders; depth = at;
            for (std::size_t r = 0; r < n; ++r) if ((holders >> r) & 1U) blocks[r] = at;
            return true;
        });
        if (depth != 0) {
            const auto fraction = [&](std::size_t r) {
                return std::min(1.0, static_cast<double>(blocks[r]) * static_cast<double>(options_.block_bytes) /
                                         static_cast<double>(request.prompt_bytes.size()));
            };
            const auto priced = [&](std::size_t r) { return cost(r, fraction(r)); };
            // The request's own decode with no cohort: paid wherever the request runs.
            const auto own_decode = [&](std::size_t r) { return output * decode_cost[r]; };
            std::size_t best = kNoReplica;
            for (std::size_t r = 0; r < n; ++r) {
                if (!((best_mask >> r) & 1U)) continue;
                if (best == kNoReplica || (priced_ ? priced(r) < priced(best) : less_loaded(r, best))) best = r;
            }
            // A hot prefix may not pile a whole burst on one node: more than one request of imbalance overrides affinity.
            bool keep = priced_ ? priced(best) <= priced(least) + own_cost(best)
                      : work_aware ? work(best) - work(least) <= static_cast<double>(incoming)
                                   : load(best) - load(least) <= 1U;
            // Nor may it leave a whole node idle: a busy holder keeps the request only for a long prefix that still
            // makes it clearly cheaper than the idle node.
            if (keep && options_.idle_peer_guard && !idle(best)) {
                std::size_t peer = kNoReplica;
                for (std::size_t r = 0; r < n; ++r) {
                    if (r == best || !usable(r) || !idle(r)) continue;
                    if (peer == kNoReplica || (priced_ && priced(r) < priced(peer))) peer = r;
                }
                if (peer != kNoReplica) {
                    const double matched = static_cast<double>(prefill_work(request)) * fraction(best);
                    const std::uint64_t block_tokens = std::max<std::uint64_t>(options_.block_bytes / 4U, 1U);
                    const std::uint64_t minimum =
                        options_.guard_min_prefix_tokens != ReplicaRouterOptions::kGuardPrefixAuto
                            ? options_.guard_min_prefix_tokens
                            : priced_ ? block_tokens : ReplicaRouterOptions::kGuardCountingBlocks * block_tokens;
                    keep = matched >= static_cast<double>(minimum);
                    if (keep && priced_) {
                        // Only what differs between the two replicas is compared. The decode both would pay is the
                        // same milliseconds on either side and pulls the ratio toward 1: with it, a large output
                        // limit alone moved a conversation off its cached prompt.
                        const double common = std::min(own_decode(best), own_decode(peer));
                        keep = priced(best) - common < options_.guard_cost_ratio * (priced(peer) - common);
                    }
                }
            }
            if (keep) { chosen = best; reason = RouteReason::prefix; }
        }
    }
    if (chosen == kNoReplica) {
        chosen = least;
        if (priced_) cursor_ = (chosen + 1U) % n;
    }

    if (holds) {
        ++inflight_[chosen];
        reserved_kv_bytes_[chosen] += request.kv_bytes_required;
        if (work_aware) inflight_tokens_[chosen] += priced_ ? prefill_work(request) : incoming;
        // The estimates of an idle replica that this placement passed over grow one step older.
        if (priced_ && options_.estimator_stale_placements != 0U)
            for (std::size_t r = 0; r < n; ++r) {
                if (r == chosen || !candidate(r) || inflight_[r] != 0U) continue;
                for (auto* estimate : {&ewma_decode_[r], &ewma_prefill_[r]})
                    if (estimate->passed_over < options_.estimator_stale_placements) ++estimate->passed_over;
            }
    }
    // Only a generation leaves state on the worker: it binds its session and records its prompt. A control request
    // (a session command, a tokenize call) follows the binding and the prefix it finds and writes neither, so a
    // command for an unknown session, or one that had to go to another replica, cannot move a session's binding.
    if (holds) {
        if (session_key != 0U) bind_session_slot(session_key, chosen);
        for_each_block(request.prompt_bytes, [&](std::uint64_t key) {
            Chain& c = chains_[key % chains_.size()];
            if (c.key != key) c = Chain{key, 0};
            c.mask |= 1ULL << chosen;
            return true;
        });
    }
    last_reason_ = reason;
    return chosen;
}

double ReplicaRouter::confidence(const Estimate& estimate) const noexcept {
    if (options_.estimator_stale_placements == 0U) return 1.0;
    return 1.0 - std::min(1.0, static_cast<double>(estimate.passed_over) /
                                   static_cast<double>(options_.estimator_stale_placements));
}

void ReplicaRouter::sample(Estimate& estimate, double value) const noexcept {
    if (!std::isfinite(value) || !(value > 0.0)) return;
    if (estimate.offered < options_.estimator_warmup_samples) { ++estimate.offered; return; }
    // An aged estimate weighs less against its next sample by the fraction it aged: a fully stale one is replaced.
    const double alpha = std::max(options_.ewma_alpha, 1.0 - confidence(estimate));
    estimate.value = estimate.value > 0.0 ? estimate.value + alpha * (value - estimate.value) : value;
    estimate.passed_over = 0;
}

void ReplicaRouter::first_token(std::size_t replica, const RouteRequest& request, double ttft_ms) noexcept {
    const std::lock_guard lock(mutex_);
    if (!request.holds_slot || replica >= inflight_.size() || inflight_[replica] == 0) return;
    const auto prompt = prefill_work(request);
    if (priced_) {
        auto& tokens = inflight_tokens_[replica];
        tokens -= std::min(tokens, prompt);
    }
    sample(ewma_prefill_[replica], ttft_ms / std::max(0.25, static_cast<double>(prompt) / 1000.0));
}

void ReplicaRouter::finished(std::size_t replica, const RouteRequest& request) noexcept {
    finished(replica, request, Completion{});
}

void ReplicaRouter::finished(std::size_t replica, const RouteRequest& request, const Completion& completion) noexcept {
    const std::lock_guard lock(mutex_);
    if (!request.holds_slot || replica >= inflight_.size() || inflight_[replica] == 0) return;
    --inflight_[replica];
    auto& kv = reserved_kv_bytes_[replica];
    kv -= std::min(kv, request.kv_bytes_required);
    if (!inflight_tokens_.empty() && !(priced_ && completion.first_token_seen)) {
        auto& tokens = inflight_tokens_[replica];
        tokens -= std::min(tokens, priced_ ? prefill_work(request) : estimated_work(request));
    }
    if (completion.tokens >= 2U)
        sample(ewma_decode_[replica], completion.decode_ms / static_cast<double>(completion.tokens - 1U));
}

void ReplicaRouter::forget(std::size_t replica) noexcept {
    const std::lock_guard lock(mutex_);
    if (replica >= inflight_.size()) return;
    for (auto& s : sessions_) if (s.replica_plus_one == replica + 1U) s = Session{};
    for (auto& c : chains_) {
        c.mask &= ~(1ULL << replica);
        if (!c.mask) c = Chain{};
    }
    ewma_decode_[replica] = ewma_prefill_[replica] = Estimate{};   // unmeasured, and warming up again
}

void ReplicaRouter::bind_session(std::string_view session_key, std::size_t replica) noexcept {
    const std::lock_guard lock(mutex_);
    if (session_key.empty() || replica >= inflight_.size()) return;
    bind_session_slot(session_hash(session_key), replica);
}

void ReplicaRouter::release_session(std::string_view session_key) noexcept {
    const std::lock_guard lock(mutex_);
    if (session_key.empty()) return;
    const std::uint64_t key = session_hash(session_key);
    const std::size_t first = session_set(key);
    for (std::size_t way = 0; way < session_ways_; ++way)
        if (sessions_[first + way].key == key) sessions_[first + way] = Session{};
}

std::size_t ReplicaRouter::session_replica(std::string_view session_key) const noexcept {
    const std::lock_guard lock(mutex_);
    if (session_key.empty()) return kNoReplica;
    const Session* session = find_session(session_hash(session_key));
    return session ? session->replica_plus_one - 1U : kNoReplica;
}

std::uint64_t ReplicaRouter::prefill_tokens_inflight(std::size_t replica) const noexcept {
    const std::lock_guard lock(mutex_);
    return replica < inflight_tokens_.size() ? inflight_tokens_[replica] : 0;
}

double ReplicaRouter::ewma_ms_per_token(std::size_t replica) const noexcept {
    const std::lock_guard lock(mutex_);
    return replica < ewma_decode_.size() ? ewma_decode_[replica].value : 0.0;
}

double ReplicaRouter::ewma_prefill_ms_per_ktok(std::size_t replica) const noexcept {
    const std::lock_guard lock(mutex_);
    return replica < ewma_prefill_.size() ? ewma_prefill_[replica].value : 0.0;
}

std::uint64_t ReplicaRouter::inflight(std::size_t replica) const noexcept {
    const std::lock_guard lock(mutex_);
    return replica < inflight_.size() ? inflight_[replica] : 0;
}

RouteReason ReplicaRouter::last_reason() const noexcept {
    const std::lock_guard lock(mutex_);
    return last_reason_;
}

std::size_t ReplicaRouter::matching_blocks(std::string_view prompt_bytes, std::size_t replica) const noexcept {
    const std::lock_guard lock(mutex_);
    if (replica >= inflight_.size()) return 0;
    std::size_t depth = 0, at = 0;
    for_each_block(prompt_bytes, [&](std::uint64_t key) {
        ++at;
        const Chain& c = chains_[key % chains_.size()];
        if (c.key == key && ((c.mask >> replica) & 1U)) depth = at;
        return true;
    });
    return depth;
}

std::optional<ReplicaState> replica_state_from_status(std::string_view status_json) {
    Json status;
    try { status = parse_json(status_json); } catch (const std::exception&) { return std::nullopt; }
    if (!status.is_object()) return std::nullopt;
    ReplicaState out;
    const Json* instance = status.find("worker_instance_id");
    if (instance && instance->is_string()) out.worker_instance_id = instance->as_string();
    const Json* execution = status.find("execution_identity");
    if (execution && execution->is_string()) out.execution_identity = execution->as_string();
    const Json* capacity = status.find("capacity");
    if (capacity && capacity->is_object()) {
        out.capacity.slots_total = json_u64(capacity->find("slots_total"));
        out.capacity.slots_busy = json_u64(capacity->find("slots_busy"));
        out.capacity.queue_depth = json_u64(capacity->find("queue_depth"));
        const Json* kv = capacity->find("kv_bytes_free");
        if (kv && kv->is_number()) out.capacity.kv_bytes_free = json_u64(kv);
        out.kv_bytes_per_token = json_u64(capacity->find("kv_bytes_per_token"));
        out.kv_bytes_total = json_u64(capacity->find("kv_bytes_total"));
    }
    const Json* state = status.find("state");
    const bool refusing = state && state->is_string()
        && (state->as_string() == "failed" || state->as_string() == "draining");
    out.healthy = out.capacity.slots_total > 0 && !refusing;
    return out;
}

RouteRequest route_request_from_http(std::string_view path, std::string_view session_header,
    std::string_view body, RouteKeyStorage& storage) {
    storage.session.clear();
    storage.prompt.clear();
    constexpr std::string_view sessions = "/v1/sessions/";
    if (path.starts_with(sessions)) {
        const auto rest = path.substr(sessions.size());
        storage.session = std::string(rest.substr(0, rest.find('/')));
    }
    if (storage.session.empty()) storage.session = std::string(session_header);
    Json parsed;
    bool is_json = false;
    if (!body.empty()) {
        try { parsed = parse_json(body); is_json = parsed.is_object(); } catch (const std::exception&) {}
    }
    if (is_json) {
        if (storage.session.empty())
            for (const char* name : {"session_id", "session", "conversation_id"}) {
                const Json* v = parsed.find(name);
                if (v && v->is_string() && !v->as_string().empty()) { storage.session = v->as_string(); break; }
            }
        // Prompt order of the rendered request: tools and system come before the turns. The canonical dump makes
        // two requests that share leading messages share leading bytes, whatever the client's member order.
        for (const char* name : {"tools", "system", "instructions", "messages", "input", "prompt"}) {
            const Json* v = parsed.find(name);
            if (v && !v->is_null()) storage.prompt += v->dump();
        }
    } else {
        storage.prompt.assign(body);
    }
    RouteRequest out;
    out.session_key = storage.session;
    out.prompt_bytes = storage.prompt;
    out.estimated_tokens = out.prompt_tokens = storage.prompt.size() / 4U;
    if (is_json) {
        for (const char* key : {"max_completion_tokens", "max_output_tokens", "max_tokens"}) {
            const auto count = json_u64(parsed.find(key));
            if (count == 0) continue;
            out.estimated_tokens += std::min<std::uint64_t>(count, std::numeric_limits<std::uint32_t>::max());
            break;
        }
    }
    return out;
}

} // namespace strix::serve
