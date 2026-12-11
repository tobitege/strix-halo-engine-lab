// ERNIE tensor-parallel pair decode with the drafter (include/strix/ernie/tp_speculation.hpp), host only: a fake TP device
// on each rank (it keeps its committed rows and refuses a window at the wrong position) and an in-memory symmetric swap.
// Checks: the drafted decode emits the ids of the plain greedy rounds (drafts with a rejected tail included), both ranks
// end every request at the same committed position after the same verify passes, rank 1 rewinds exactly like rank 0, and
// a second request on the same devices starts from a reset.
#include "strix/ernie/checkpoint.hpp"
#include "strix/ernie/tp_speculation.hpp"
#include "strix/spec/dspark/dspark_block_forward.hpp"

#include <array>
#include <condition_variable>
#include <deque>
#include <exception>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace pr = strix::ernie::pair;
namespace pround = strix::spec::pair_round;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

void checkpoint_consumer_coverage() {
    namespace ernie = strix::ernie;
    auto inventory = ernie::checkpoint_schema_inventory();
    const auto lead = ernie::tp_checkpoint_read_policy(0U, true);
    const auto follower = ernie::tp_checkpoint_read_policy(1U, true);
    const auto plain = ernie::tp_checkpoint_read_policy(0U, false);
    std::size_t drafter_tensors = 0;
    for (const auto& [name, tensor] : inventory.tensors) {
        const bool drafter = name.starts_with(ernie::dspark_declaration.tensors);
        drafter_tensors += drafter;
        if (!lead.has_consumer(tensor)) throw std::runtime_error("TP with drafter: no consumer for " + name);
        if (follower.has_consumer(tensor) != !drafter || plain.has_consumer(tensor) != !drafter)
            check(false, "TP target-only consumer disagrees for " + name);
    }
    check(drafter_tensors != 0 && drafter_tensors < inventory.tensors.size(), "schema includes target and drafter");
    std::cout << "TP checkpoint consumers: tensors=" << inventory.tensors.size() << " drafter=" << drafter_tensors << '\n';

    // Exercise the real read that failed on device, with one BF16 element from the schema's norm tensor.
    constexpr auto feature_norm = "model.mtp.feature_norm.weight";
    constexpr std::array bits{std::byte{0x00}, std::byte{0x3f}};  // 0.5 in little-endian BF16
    inventory.tensors.at(feature_norm).payload = {strix::weight::memory_source(bits, "tp-norm"), {0, bits.size()}};
    const ernie::CheckpointWeights weights(std::move(inventory), lead);
    float gain = 0.0F;
    weights.read(feature_norm, std::span(&gain, 1));
    check(gain == 0.5F, "TP drafter reads feature_norm");
}

constexpr std::uint32_t kPeriod = 8U;
std::uint32_t next_of(std::uint32_t id) { return (id + 1U) % kPeriod; }  // the fake model: greedy id after a row

// One rank's TP device: the rows it holds (the attention cache) and the passes it ran.
struct FakeTp {
    std::vector<std::uint32_t> rows;
    std::uint64_t passes = 0, rewinds = 0, resets = 0;
    void reset() {
        rows.clear();
        ++resets;
    }
    std::uint32_t step(std::span<const std::uint32_t> ids, unsigned position) {
        if (position != rows.size() || ids.empty()) throw std::logic_error("fake tp: prompt at the wrong position");
        rows.insert(rows.end(), ids.begin(), ids.end());
        ++passes;
        return next_of(ids.back());
    }
    void step_rows(std::span<const std::uint32_t> ids, unsigned position, std::span<std::uint32_t> top) {
        if (position != rows.size()) throw std::logic_error("fake tp: window at the wrong position");
        for (std::size_t i = 0; i < ids.size(); ++i) top[i] = next_of(ids[i]);
        rows.insert(rows.end(), ids.begin(), ids.end());
        ++passes;
    }
    void rewind(unsigned position) {
        if (position > rows.size()) throw std::logic_error("fake tp: rewind past the rows");
        rows.resize(position);
        ++rewinds;
    }
    void read_embedding(std::uint32_t, std::span<float> row) { std::fill(row.begin(), row.end(), 0.0F); }
};

void draft_after_prefill(std::uint32_t prompt_rows) {
    namespace ernie = strix::ernie;
    constexpr auto window = static_cast<std::uint32_t>(ernie::draft_data::attention::sliding_window);
    const auto first = prompt_rows - std::min(prompt_rows, window);
    const std::vector<std::uint32_t> prompt(prompt_rows, 3U);
    FakeTp target;
    struct DraftDevice {
        std::pair<unsigned, unsigned> projected;
        void append_context(unsigned first_row, unsigned rows) { projected = {first_row, rows}; }
        void run_block(std::span<const std::uint32_t>, unsigned position) {
            check(position == projected.first + projected.second, "draft block follows the projected context");
        }
        std::uint32_t select(unsigned, std::uint32_t prev) { return next_of(prev); }
    } device{};
    const auto& policy = ernie::dspark_block_policy;
    strix::spec::dspark::BlockForwardBinding binding(
        device, policy, static_cast<unsigned>(ernie::draft_data::drafter::policy::context_positions));
    pr::FollowerDraft hooks;
    hooks.start = [&](std::uint32_t rows) {
        check(rows == prompt_rows && target.rows.empty(), "attach the drafter before prefill");
        binding.reset(first);
        return true;
    };
    hooks.keep = [&](std::uint32_t position, std::uint32_t rows) {
        check(position == 0U && rows == prompt_rows && target.rows == prompt, "commit after the target prefills");
        binding.committed(position + rows - first, first);
    };
    hooks.propose = [&](std::span<const float>, std::uint32_t anchor, std::uint32_t position, std::span<std::uint32_t> ids) {
        check(position == prompt_rows && anchor == next_of(prompt.back()), "the first greedy id anchors the next row");
        strix::spec::ParallelBlockDrafter drafter(policy, binding);
        drafter.start(anchor, position);
        std::vector<std::uint32_t> out;
        drafter.draft({}, static_cast<std::uint32_t>(ids.size()), out);
        std::ranges::copy(out, ids.begin());
    };
    pr::TpSlot slot(target, {}, std::move(hooks), true);
    const auto anchor = slot.prefill_slot_first(0U, prompt, true);
    std::vector<std::uint32_t> ids;
    slot.propose(anchor, 1U, ids);
    check(ids == std::vector{next_of(anchor)}, "first DSpark proposal after TP prefill");
    check(device.projected == std::pair{first, prompt_rows - first}, "project exactly the retained prompt taps");
}

// The symmetric swap of two in-process ranks.
struct Swap {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::vector<std::uint8_t>> box[2];
    pround::Exchange side(unsigned rank) {
        return [this, rank](const std::uint8_t* mine, std::uint8_t* peer) {
            std::unique_lock lock(m);
            box[1U - rank].emplace_back(mine, mine + pround::kMessageBytes);
            cv.notify_all();
            cv.wait(lock, [&] { return !box[rank].empty(); });
            std::copy(box[rank].front().begin(), box[rank].front().end(), peer);
            box[rank].pop_front();
        };
    }
};

struct Run {
    std::vector<std::uint32_t> ids;
    pr::LeadResult lead;
    pround::FollowResult follow;
};

Run run(FakeTp& r0, FakeTp& r1, std::span<const std::uint32_t> prompt, std::uint32_t tokens, pr::FollowerDraft draft,
        std::string_view mode) {
    Swap swap;
    Run out;
    std::exception_ptr failed;
    std::thread follower([&] {
        try {
            out.follow = pr::tp_follow(r1, swap.side(1U), prompt);
        } catch (...) {
            failed = std::current_exception();
        }
    });
    pr::LeadRequest request;
    request.prompt = prompt;
    request.max_tokens = tokens;
    request.context = 4096U;
    request.publish = [&](std::span<const std::uint32_t> t) {
        out.ids.insert(out.ids.end(), t.begin(), t.end());
        return true;
    };
    try {
        out.lead = pr::tp_generate(r0, swap.side(0U), std::move(draft), request, mode, pr::kVerifyRows - 1U);
    } catch (...) {
        follower.join();
        throw;
    }
    follower.join();
    if (failed) std::rethrow_exception(failed);
    return out;
}

void drafted_equals_plain() {
    std::vector<std::uint32_t> prompt(40U);
    for (std::uint32_t i = 0; i < prompt.size(); ++i) prompt[i] = (i * 5U) % kPeriod;
    constexpr std::uint32_t tokens = 90U;
    std::vector<std::uint32_t> want{next_of(prompt.back())};
    while (want.size() < tokens) want.push_back(next_of(want.back()));

    FakeTp a0, a1;
    const auto plain = run(a0, a1, prompt, tokens, {}, "off");
    check(plain.ids == want, "plain TP rounds emit the greedy ids");
    check(a0.rows == a1.rows && a0.passes == a1.passes, "plain: both ranks hold the same rows after the same passes");

    std::uint32_t proposals = 0, kept = 0;
    pr::FollowerDraft hooks;
    hooks.start = [](std::uint32_t prompt_rows) { return prompt_rows != 0U; };
    hooks.keep = [&](std::uint32_t, std::uint32_t keep) { kept += keep; };
    hooks.propose = [&](std::span<const float>, std::uint32_t anchor, std::uint32_t, std::span<std::uint32_t> ids) {
        ++proposals;
        for (auto& id : ids) id = anchor = next_of(anchor);
        if (ids.size() > 2U && proposals % 3U == 0U) ids[2] = next_of(ids[2]);  // a rejected tail: rank 1 must rewind too
    };
    FakeTp b0, b1;
    const auto drafted = run(b0, b1, prompt, tokens, std::move(hooks), strix::ernie::dspark_declaration.id);
    check(drafted.ids == want, "drafted TP decode emits the plain greedy ids");
    check(proposals > 0U && kept == b0.rows.size(), "the drafter kept the prompt and all accepted verify rows");
    check(b0.rows == b1.rows, "drafted: both ranks hold the same rows");
    check(b0.passes == b1.passes && b0.rewinds == b1.rewinds && b0.rewinds > 0U,
          "drafted: rank 1 ran the same passes and rewinds as rank 0");
    check(b0.passes < a0.passes, "drafted: fewer TP passes than the plain rounds");
    check(drafted.follow.passes + 1U == b1.passes, "rank 1 replayed every verify pass of the leader");

    // A second request on the same devices: both reset, same result.
    const auto again = run(b0, b1, prompt, 20U, {}, "off");
    check(again.ids == std::vector<std::uint32_t>(want.begin(), want.begin() + 20), "second request after a reset");
    check(b0.resets == 2U && b1.resets == 2U && b0.rows == b1.rows, "second request: both ranks reset once more");
}
}  // namespace

int main() {
    try {
        checkpoint_consumer_coverage();
        draft_after_prefill(56U);
        draft_after_prefill(2048U);
        drafted_equals_plain();
    } catch (const std::exception& e) {
        std::cerr << "FAIL: exception " << e.what() << '\n';
        return 1;
    }
    if (failures) return 1;
    std::cout << "ernie_tp_speculation_tests PASS\n";
    return 0;
}
