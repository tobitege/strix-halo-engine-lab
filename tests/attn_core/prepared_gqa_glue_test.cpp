// The grouped decode glue of the shared prepared GQA stage (attn_core::detail::PreparedGqaGroupedGlue): a one-row
// decode visit of a folding backend that admits the glue receives ONE decode_glue call carrying every buffer of the
// stages it replaces, and none of their launches (a stream-ordered device position is carried to the call); every
// other visit shape (rows > 1, group tapes, step lanes, the fold off, the backend declining) sees exactly the stage-by-stage sequence. The plan covers every
// (role, head) block once.
#include "attn_core/prepared_gqa.hpp"

#include <array>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
namespace ac = strix::attn_core;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct Shape {
    static constexpr unsigned kMaxContext = 64, kHiddenWidth = 32, kQueryWidth = 32, kHeadWidth = 16, kKvWidth = 16,
                              kQueryHeads = 2, kKvHeads = 1, kConvTaps = 3, kRelativeWidth = 16;
    static constexpr float kAttentionEpsilon = 1.0e-6F, kQkClip = 1, kRelativeClip = 1, kFullConvDivisor = 1, kLocalConvDivisor = 1;
    static unsigned projection_width(ac::PreparedGqaProjection role) {
        return role == ac::PreparedGqaProjection::sink ? 2U : 16U;
    }
};

struct Probe {
    using Status = bool;
    static constexpr bool success = true, invalid = false;
    static constexpr bool kFoldRounds = true;
    bool fold_on = true;
    bool admit_glue = true;
    bool projected_bias = false;
    mutable unsigned stage_launches = 0;
    mutable std::vector<ac::PreparedGqaGlueArgs> glue;

    bool fold_rounds() const { return fold_on; }
    bool store_round(unsigned) const { return false; }
    bool relative_bias_in_attention(unsigned) const { return projected_bias; }
    bool decode_glue_admitted() const { return admit_glue; }
    float value_rms_epsilon() const { return 1.0e-6F; }
    bool decode_glue(const ac::PreparedGqaGlueArgs& args) const {
        glue.push_back(args);
        return true;
    }
    bool linear(const float*, unsigned, unsigned, std::span<const strix::core::Bf16RowProjection>) const { return true; }
    bool round(float*, std::size_t, unsigned* = nullptr) const { return ++stage_launches, true; }
    bool store_rows(const float*, std::size_t, float*, bool) const { return true; }
    template <bool RoundOutput = false, bool RoundInput = false>
    bool convolve(const strix::core::ShortConvolution&, unsigned, const float*, const float*, const float*, float*,
                  float*) const {
        return ++stage_launches, true;
    }
    template <class... T> bool clip(T&&...) const { return ++stage_launches, true; }
    template <class... T> bool rms_values(T&&...) const { return ++stage_launches, true; }
    template <class... T> bool relative_logits(T&&...) const { return ++stage_launches, true; }
    template <class... T> bool gate(T&&...) const { return true; }
};

struct Buffers {
    alignas(16) float a[24][64]{};
    alignas(16) std::uint16_t w[32 * 32]{};
    ac::PreparedGqaWeights weights{};
    ac::PreparedGqaInputs in{};
    ac::PreparedGqaWorkspace work{};
    ac::PreparedGqaRows out{};
    Buffers() {
        weights.matrix.fill(w);
        weights.query_gain = weights.relative_gain = w;
        weights.key_convolution = weights.value_convolution = a[0];
        in = {a[0], a[0], a[0]};
        work = {a[3], a[4], a[5], a[6], a[7], a[8], a[9]};
        out = {a[10], a[11], a[12], a[13], a[14], a[15]};
    }
};

enum class Variant { glue, rows, tape, position, fold_off, declined };

void run(bool full, Variant variant, bool projected_bias = false) {
    Buffers b;
    Probe probe;
    probe.fold_on = variant != Variant::fold_off;
    probe.admit_glue = variant != Variant::declined;
    probe.projected_bias = projected_bias;
    unsigned failure{};
    unsigned rows = variant == Variant::rows ? 2U : 1U;
    if (variant == Variant::tape) b.work.key_tape = b.a[19];
    const std::uint32_t position = 7U;
    const std::uint32_t* device_position = variant == Variant::position ? &position : nullptr;
    const ac::PreparedGqaGroup group{5U, rows, b.a[21], b.a[22], b.work.key_tape, nullptr};
    ac::PreparedKvWrite write{{b.w, b.w + 4U, 8U, true, &failure}};
    check(ac::enqueue_prepared_gqa<Shape>(probe, full, 5U, rows, b.in, b.weights, b.work, b.out, &failure,
              device_position, std::span<const ac::PreparedGqaGroup>(&group, 1U), nullptr, &write), "enqueue failed");
    if (variant != Variant::glue && variant != Variant::position) {
        check(!write.written, "fallback owns the cache store");
        check(probe.glue.empty(), "the glue is grouped only for a one-row folding visit that admits it");
        check(probe.stage_launches > 1U, "the stage-by-stage sequence runs");
        return;
    }
    check(probe.glue.size() == 1U, "one grouped call");
    const auto& g = probe.glue[0];
    check(write.written && g.kv.keys == b.w && g.kv.values == b.w + 4U &&
          g.kv.slots == 8U && g.kv.wrapped && g.kv.failure == &failure, "fused cache destination");
    check(g.full == full && g.position == 5U && g.relative_image == !projected_bias, "visit flags");
    check(g.device_position == device_position, "the stream-ordered decode position is carried to the glue");
    check(g.query == b.out.query && g.key == b.out.key && g.value == b.out.value && g.sinks == b.out.sinks &&
          g.relative_logits == b.out.relative_logits, "outputs");
    check(g.raw_keys == b.work.raw_keys && g.raw_values == b.work.raw_values &&
          g.dynamic_keys == (full ? b.work.dynamic_keys : nullptr) &&
          g.dynamic_values == (full ? b.work.dynamic_values : nullptr) && g.relative_features == b.work.relative_features,
          "inputs");
    check(g.key_history == b.a[21] && g.value_history == b.a[22] && g.failure == &failure && g.query_gain == b.w &&
          g.relative_gain == b.w && g.relative_bias == b.w, "history, weights, failure word");
    check(probe.stage_launches == 0U, "the stages are not launched separately");
}

// The one-row step prologue's deferral (PreparedGqaGlueDeferral): with both output buffers the preparation binds the
// glue (outputs redirected, raw projections kept) and enqueues nothing; with either missing it is the grouped glue.
void deferred_glue(bool both_buffers) {
    Buffers b;
    Probe probe;
    unsigned failure{};
    ac::PreparedGqaGroup group{5U, 1U, b.a[21], b.a[22], nullptr, nullptr};
    ac::PreparedGqaGlueDeferral deferral{b.a[16], both_buffers ? b.a[17] : nullptr};
    ac::PreparedKvWrite write{{b.w, b.w + 4U, 8U, true, &failure}};
    write.glue_deferral = &deferral;
    const std::uint32_t position = 7U;
    check(ac::enqueue_prepared_gqa<Shape>(probe, false, 5U, 1U, b.in, b.weights, b.work, b.out, &failure, &position,
              std::span<const ac::PreparedGqaGroup>(&group, 1U), nullptr, &write), "enqueue failed");
    if (!both_buffers) {
        check(!deferral.deferred && probe.glue.size() == 1U && write.written, "no relative buffer: the grouped glue runs");
        return;
    }
    check(deferral.deferred && write.written && probe.glue.empty() && probe.stage_launches == 0U,
          "deferred: the preparation enqueued nothing");
    check(deferral.glue.query_out == b.a[16] && deferral.glue.relative_out == b.a[17], "clipped outputs are redirected");
    check(deferral.glue.query == b.out.query && deferral.glue.raw_keys == b.work.raw_keys &&
          deferral.glue.device_position == &position && deferral.glue.failure == &failure,
          "the same arguments the grouped launch would carry");
}

struct KvProbe : Probe {
    mutable unsigned writes{};
    bool permit_write{true};

    bool decode_kv_write(const ac::PreparedGqaGlueArgs& args) const {
        check(args.kv.admits(args.position), "standalone consumer receives writable KV");
        ++writes;
        return permit_write;
    }
};

struct WideProjectionProbe : Probe {
    std::optional<bool> result;
    mutable unsigned grouped_calls{};
    mutable std::vector<std::size_t> split_calls;

    std::optional<bool> try_wide_grouped_linear(unsigned width, unsigned rows,
        std::span<const strix::core::InputRowProjection<strix::core::Bf16RowProjection>> members,
        unsigned projected) const {
        check(width == Shape::kHiddenWidth && rows == 2U && projected == 6U && members.size() == 8U,
              "wide projection receives Q/K/V and the two separate tap destinations");
        check(members[0].input != members[4].input && members[4].input != members[5].input &&
              members[4].input == members[6].input && members[5].input == members[7].input,
              "wide projection keeps the member input bindings");
        ++grouped_calls;
        return result;
    }

    bool linear(const float*, unsigned, unsigned, std::span<const strix::core::Bf16RowProjection> projections) const {
        split_calls.push_back(projections.size());
        return true;
    }
};

void wide_projection_admission() {
    Buffers b;
    b.in = {b.a[0], b.a[1], b.a[2]};
    WideProjectionProbe probe;
    const auto enqueue = [&] {
        return ac::enqueue_prepared_gqa<Shape>(probe, true, 0U, 2U, b.in, b.weights, b.work, b.out);
    };
    check(enqueue() && probe.grouped_calls == 1U && probe.split_calls == std::vector<std::size_t>{4, 2, 2},
          "declined batch keeps all incumbent projection calls");
    probe.result = true;
    probe.split_calls.clear();
    check(enqueue() && probe.grouped_calls == 2U && probe.split_calls == std::vector<std::size_t>{1, 1},
          "admitted batch leaves the two independent tap calls");
    probe.result = false;
    probe.split_calls.clear();
    check(!enqueue() && probe.grouped_calls == 3U && probe.split_calls.empty(),
          "a failed batch cannot retry after writing projections");
}

void standalone_kv() {
    Buffers b;
    KvProbe probe;
    probe.admit_glue = false;
    probe.fold_on = false;
    ac::PreparedKvWrite store{{b.w, b.w + 4U, 16U, false, nullptr}};
    const auto enqueue = [&] {
        return ac::enqueue_prepared_gqa<Shape>(probe, false, 5U, 1U, b.in, b.weights, b.work, b.out,
                                              nullptr, nullptr, {}, nullptr, &store);
    };
    check(enqueue() && probe.writes == 1U && probe.stage_launches == 4U && store.written,
          "standalone fused KV skips only key and value work");
    probe.permit_write = false;
    check(!enqueue() && probe.writes == 2U && probe.stage_launches == 4U && !store.written,
          "failed producer does not publish KV ownership");
}

// The stage-by-stage launches of the folded one-row visit equal the plan's incumbent count.
void incumbent_count(bool projected_bias) {
    Buffers b;
    Probe probe;
    probe.admit_glue = false;
    probe.projected_bias = projected_bias;
    check(ac::enqueue_prepared_gqa<Shape>(probe, false, 0U, 1U, b.in, b.weights, b.work, b.out), "enqueue failed");
    using Plan = ac::PreparedGqaGluePlan<Shape>;
    check(probe.stage_launches == (projected_bias ? Plan::kIncumbentLaunchesWithoutImage : Plan::kIncumbentLaunches),
          "incumbent launch count of the plan");
    check(Plan::launches_saved(!projected_bias) == probe.stage_launches - Plan::kLaunches, "launches saved");
}

// STRIX_SERVE_PREPARED_GQA_PROLOGUE: exact "1"/"0" override, anything else keeps the backend default (CUDA on, HIP off).
void prologue_switch() {
    using ac::prepared_gqa_prologue_resolve;
    for (const bool backend_default : {false, true}) {
        const auto unset = prepared_gqa_prologue_resolve(nullptr, backend_default);
        check(unset.on == backend_default && !unset.from_env, "unset keeps the backend default");
        const auto empty = prepared_gqa_prologue_resolve("", backend_default);
        check(empty.on == backend_default && !empty.from_env, "empty keeps the backend default");
        const auto other = prepared_gqa_prologue_resolve("2", backend_default);
        check(other.on == backend_default && !other.from_env, "a non-exact value keeps the backend default");
        const auto prefixed = prepared_gqa_prologue_resolve("10", backend_default);
        check(prefixed.on == backend_default && !prefixed.from_env, "exact match only");
        const auto on = prepared_gqa_prologue_resolve("1", backend_default);
        check(on.on && on.from_env, "1 enables");
        const auto off = prepared_gqa_prologue_resolve("0", backend_default);
        check(!off.on && off.from_env, "0 disables");
    }
#if defined(__HIPCC__)
    check(!ac::kPreparedGqaPrologueDefault, "HIP keeps the prologue opt-in");
#else
    check(ac::kPreparedGqaPrologueDefault, "CUDA and host builds default the prologue on");
#endif
}

void cache_window_geometry() {
    using ac::prepared_gqa_cache_window_admits;
    check(prepared_gqa_cache_window_admits(12U, true, 5U, 11U, 8U, false), "wrapped prefill with retained prefix");
    check(!prepared_gqa_cache_window_admits(11U, true, 5U, 11U, 8U, false), "cannot evict a live prefix row");
    check(prepared_gqa_cache_window_admits(8U, true, 5U, 3U, 8U, false), "short retained prefix");
    check(!prepared_gqa_cache_window_admits(8U, true, 5U, 3U, 0U, false), "full context cannot roll");
    check(prepared_gqa_cache_window_admits(8U, true, 1U, 0U, 8U, true), "replay bounds the full window");
    check(!prepared_gqa_cache_window_admits(7U, true, 1U, 0U, 8U, true), "replay cannot use the host prefix size");
    check(!prepared_gqa_cache_window_admits(16U, false, 5U, 0U, 0U, true), "single device position only");
    check(prepared_gqa_cache_window_admits(16U, false, 5U, 11U, 0U, false), "last linear rows fit");
    check(!prepared_gqa_cache_window_admits(16U, false, 5U, 12U, 0U, false), "linear rows exceed capacity");
}

struct PrologueProbe : Probe {
    std::optional<bool> result;
    mutable bool published = false;
    mutable unsigned calls = 0U;
    bool finish_projections() const { return published = true; }

    std::optional<bool> try_prologue(const ac::PreparedGqaGlueArgs& args, unsigned rows,
        std::span<const ac::PreparedGqaGroup> groups, const ac::PreparedGqaStepLanes* lanes,
        ac::PreparedKvWrite* write) const {
        check(published && stage_launches == 0U, "prologue consumes published projections");
        check(lanes == nullptr && groups.size() == 2U && rows == 5U && groups[0].rows == 2U &&
              groups[1].first_position == 13U, "preserve packed windows");
        check(!args.relative_image && args.device_position == nullptr, "projected flash and host group positions");
        ++calls;
        if (result.value_or(false) && write) write->prologue_prepared = true;
        return result;
    }
};

void grouped_prologue() {
    for (const auto outcome : {std::optional<bool>{true}, std::optional<bool>{false}, std::optional<bool>{}}) {
        Buffers b;
        PrologueProbe probe;
        probe.result = outcome;
        probe.projected_bias = true;
        const std::uint32_t position = 15U;
        const std::array groups{
            ac::PreparedGqaGroup{1U, 2U, b.a[8], b.a[9]},
            ac::PreparedGqaGroup{13U, 3U, b.a[21], b.a[22]},
        };
        ac::PreparedKvWrite write{};
        write.prologue_prepared = true;
        const auto status = ac::enqueue_prepared_gqa<Shape>(probe, true, 0U, 5U, b.in, b.weights, b.work, b.out,
            nullptr, &position, groups, nullptr, &write);
        check(status == outcome.value_or(true) && probe.calls == 1U, "propagate submission or use the incumbent");
        check(write.prologue_prepared == outcome.value_or(false) && !write.written, "publish only submitted work");
        check(probe.glue.empty() && (probe.stage_launches != 0U) == !outcome.has_value(), "fallback only on decline");
    }
}

void plan_covers_every_block_once() {
    using Plan = ac::PreparedGqaGluePlan<Shape>;
    std::array<unsigned, 4> heads_seen{};
    std::vector<unsigned> seen[4];
    for (unsigned i = 0; i < Plan::kBlocks; ++i) {
        const auto block = Plan::block(i);
        seen[static_cast<unsigned>(block.role)].push_back(block.head);
    }
    const unsigned expected[4] = {Shape::kQueryHeads, Shape::kKvHeads, Shape::kKvHeads, Shape::kQueryHeads};
    for (unsigned r = 0; r < 4U; ++r) {
        check(seen[r].size() == expected[r], "blocks per role");
        for (unsigned h = 0; h < seen[r].size(); ++h) check(seen[r][h] == h, "every head once, in order");
        heads_seen[r] = static_cast<unsigned>(seen[r].size());
    }
    check(Plan::kBlocks == 2U * Shape::kQueryHeads + 2U * Shape::kKvHeads, "block count");
    check(Plan::kThreads >= Shape::kHeadWidth, "a block holds a head");
}
}  // namespace

int main() {
    try {
        plan_covers_every_block_once();
        wide_projection_admission();
        standalone_kv();
        cache_window_geometry();
        prologue_switch();
        grouped_prologue();
        deferred_glue(true);
        deferred_glue(false);
        for (const bool projected : {false, true}) incumbent_count(projected);
        for (const bool full : {false, true}) {
            run(full, Variant::glue);
            run(full, Variant::glue, true);
            run(full, Variant::position);
            for (const auto v : {Variant::rows, Variant::tape, Variant::fold_off, Variant::declined})
                run(full, v);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL prepared_gqa_glue: %s\n", e.what());
        return 1;
    }
    std::puts("prepared_gqa_glue: PASS");
    return 0;
}
