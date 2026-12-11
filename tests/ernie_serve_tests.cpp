// ERNIE serve binding (host only, no device): the strix-serve shell selects the ernie factory (--list-models, --inspect,
// --family-inspect, --print-effective-config, create refused without a device binding or without the rank options);
// ONE RESOLVER parity (the native rank's option parser and the service's family arguments give the same Settings and a
// byte-identical effective config); the follower role runs the loader's follow loop through the shared shell and receives
// the parsed options; the leader refuses incomplete assets. EXACT: one request through the shared server (CohortOwner:
// queue + CohortSession over the engine backend) gives the ids of the command line path (pair::generate's CohortDecoder
// with pair::cohort_config) on a host pair-slot fixture, with and without lone-lane speculation.
#include "ernie/serve/session_service.hpp"
#include "strix/ernie/pair_speculation.hpp"
#include "strix/env_arms.hpp"
#include "strix/profile/decline.hpp"

#include <algorithm>
#include <chrono>
#include <memory>
#include <optional>
#include <span>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace sv = strix::serve;
namespace e = strix::ernie::serve_engine;
namespace pr = strix::ernie::pair;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

struct Invocation { int code; std::string out, error; };
Invocation invoke(std::vector<std::string> args, const sv::ServiceFactories& factories) {
    std::vector<char*> pointers;
    for (auto& s : args) pointers.push_back(s.data());
    std::ostringstream out, error;
    const int code = sv::run(static_cast<int>(pointers.size()), pointers.data(), factories, out, error);
    return {code, out.str(), error.str()};
}

void write(const std::filesystem::path& p, const std::string& text) {
    std::ofstream f(p, std::ios::binary);
    f << text;
    check(bool(f), "write " + p.string());
}

bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

void shell_tests(const std::filesystem::path& root) {
    std::filesystem::create_directories(root / "models");
    write(root / "models" / "registry.toml",
          "schema = \"strix-registry/v1\"\n\n[models.ernie_5_5_flash_preview]\nname = \"ernie-5.5-flash-preview\"\n"
          "description = \"models/ernie-5.5-flash-preview.toml\"\nfamily = \"ernie\"\ncmake = \"\"\nprofile_tag = \"ernie\"\n"
          "allow_pending_env = \"\"\ndefaults = []\napps = []\nadapter = []\n");
    write(root / "models" / "ernie-5.5-flash-preview.toml", "name = \"ernie-5.5-flash-preview\"\nschema = \"strix-model/v1\"\n");
    const std::string r = root.string();
    const std::string model = "ernie-5.5-flash-preview";

    // No device binding: host inspection works, create is refused.
    sv::ServiceFactories host;
    e::install_session_service(host, {});
    const auto list = invoke({"serve", "--registry-root", r, "--list-models"}, host);
    check(list.code == 0 && contains(list.out, "ernie_5_5_flash_preview\t" + model + "\ternie\tbuilt"), "list-models: " + list.out + list.error);
    const auto inspect = invoke({"serve", "--registry-root", r, "--model", model, "--inspect"}, host);
    check(inspect.code == 0 && contains(inspect.out, "built"), "inspect: " + inspect.out + inspect.error);
    const auto family = invoke({"serve", "--registry-root", r, "--model", model, "--family-inspect", "--", "--max-tokens", "512",
                                "--rank", "0", "--model", "/rank0"}, host);
    check(family.code == 0 && contains(family.out, "\"max_tokens\":{\"value\":512,\"origin\":\"cli\"}") &&
              contains(family.out, "\"http_slots\":{\"value\":8,\"origin\":\"builtin\"}") &&
              contains(family.out, "\"draft\":{\"value\":\"auto\",\"origin\":\"model\"}") &&
              contains(family.out, "\"context_positions\":16384") && contains(family.out, "\"model\":{\"value\":\"/rank0\",\"origin\":\"cli\"}"),
          "family-inspect: " + family.out + family.error);
    const auto serial = e::parse_options(std::vector<std::string>{"--slots", "1", "--no-mtp"});
    const auto serial_config = e::effective_config(serial).dump();
    check(contains(serial_config, "\"http_slots\":{\"value\":1,\"origin\":\"cli\"}") &&
          contains(serial_config, "\"draft\":{\"value\":\"off\",\"origin\":\"cli-opt-out\"}"), "explicit single-slot plan");
    const auto long_context = e::parse_options(std::vector<std::string>{"--ctx", "65536"});
    check(long_context.slots == 1U, "long contexts keep the original per-rank memory bound");
    const auto packed = e::parse_options(std::vector<std::string>{
        "--rank", "0", "--slots", "8", "--pair-decode-batch", "on", "--prompt-u32", "prompt.u32"});
    check(packed.pair_decode_batch && packed.slots == 8U && packed.prompt_u32 == "prompt.u32",
          "raw CLI can use the packed pair plan");
    check(packed.pair_decode_shape == "grouped" &&
              contains(e::effective_config(packed).dump(), "\"pair_decode_shape\":\"grouped\""),
          "the packed round is the default decode shape");
    const auto rotated = e::parse_options(std::vector<std::string>{
        "--rank", "0", "--slots", "8", "--pair-decode-batch", "on", "--pair-decode-shape", "auto"});
    check(rotated.pair_decode_shape == "auto" &&
              contains(e::effective_config(rotated).dump(), "\"pair_decode_shape\":\"auto\""),
          "the measured cohort rotation is an explicit decode shape");
    for (const auto& args : std::vector<std::vector<std::string>>{{"--world", "1", "--pair-decode-batch", "on"},
                {"--slots", "1", "--pair-decode-batch", "on"}, {"--pair-decode-batch", "invalid"},
                {"--pair-decode-shape", "rotated"}, {"--pair-decode-batch", "on", "--pair-decode-shape", "lanes"}}) {
        bool refused = false;
        try { (void)e::parse_options(args); } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "reject incompatible packed pair geometry");
    }
    const auto help = invoke({"serve", "--registry-root", r, "--model", model, "--", "--help"}, host);
    check(help.code == 0 && help.out == e::usage(), "family --help");
    const auto bad = invoke({"serve", "--registry-root", r, "--model", model, "--", "--bogus"}, host);
    check(bad.code == 2 && contains(bad.error, "unknown ernie option: --bogus"), "bad option: " + bad.error);
    const auto badrank = invoke({"serve", "--registry-root", r, "--model", model, "--", "--rank", "2"}, host);
    check(badrank.code == 2 && contains(badrank.error, "--rank must be 0 or 1"), "bad rank: " + badrank.error);
    const auto norank = invoke({"serve", "--registry-root", r, "--model", model, "--", "--model", "/rank0"}, host);
    check(norank.code == 2 && contains(norank.error, "--rank 0|1 is required"), "serve without rank: " + norank.error);
    const auto nodevice = invoke({"serve", "--registry-root", r, "--model", model, "--", "--rank", "0", "--model", "/rank0"}, host);
    check(nodevice.code == 2 && contains(nodevice.error, "device binding"), "serve without device binding: " + nodevice.error);

    const auto local = invoke({"serve", "--registry-root", r, "--model", model, "--",
                               "--world", "1", "--slots", "8", "--prefix-cache", "off", "--print-effective-config"}, host);
    check(local.code == 0 && contains(local.out, "\"world\":1") && contains(local.out, "\"http_slots\":{\"value\":8") &&
          contains(local.out, "\"prefix_cache\":false") && contains(local.out, "\"rank\":{\"value\":0"),
          "local HTTP route resolves rank and slots: " + local.out + local.error);
    check(contains(local.out, "\"prefix_cache_reason\":\"off (--prefix-cache off)\"") &&
          contains(local.out, "\"prefix_cache_requested\":{\"value\":false,\"origin\":\"cli\"}"),
          "an operator's --prefix-cache off is reported as such: " + local.out);
    // The layer pair keeps nothing between requests: --prefix-cache on (the default) is reported off with its reason,
    // an explicit "on" gets a warning line, and reuse that runs or was switched off by the operator gets no line.
    const auto pair_cache = invoke({"serve", "--registry-root", r, "--model", model, "--", "--print-effective-config"}, host);
    check(pair_cache.code == 0 && contains(pair_cache.out, "\"world\":2") && contains(pair_cache.out, "\"prefix_cache\":false") &&
          contains(pair_cache.out, "\"prefix_cache_reason\":\"off (world 2)") &&
          contains(pair_cache.out, "\"prefix_cache_requested\":{\"value\":true,\"origin\":\"builtin\"}"),
          "the pair reports prefix_cache off with its reason: " + pair_cache.out + pair_cache.error);
    {
        const auto pair_default = e::parse_options(std::vector<std::string>{});
        const auto pair_on = e::parse_options(std::vector<std::string>{"--world", "2", "--prefix-cache", "on"});
        const auto pair_off = e::parse_options(std::vector<std::string>{"--world", "2", "--prefix-cache", "off"});
        const auto one = e::parse_options(std::vector<std::string>{"--world", "1", "--profile", "exact"});
        const auto status = e::prefix_cache_status(pair_on);
        check(!status.active && status.ignored && contains(status.reason, "off (world 2)"), "the pair cannot honour --prefix-cache on");
        check(contains(e::prefix_cache_notice(pair_default), "ernie: prefix_cache off (world 2)") &&
              !contains(e::prefix_cache_notice(pair_default), "warning"), "the pair's default gets the startup line");
        check(contains(e::prefix_cache_notice(pair_on), "warning: --prefix-cache on has no effect") &&
              contains(e::prefix_cache_notice(pair_on), "off (world 2)"), "an explicit --prefix-cache on gets the warning");
        check(e::prefix_cache_notice(pair_off).empty() && !e::prefix_cache_status(pair_off).ignored &&
              contains(e::effective_config(pair_off).dump(), "\"prefix_cache_reason\":\"off (--prefix-cache off)\""),
              "--prefix-cache off on the pair is the operator's choice: no line");
        check(e::prefix_cache_status(one).active && e::prefix_cache_notice(one).empty() &&
              contains(e::effective_config(one).dump(), "\"prefix_cache\":true") &&
              contains(e::effective_config(one).dump(), "\"prefix_cache_reason\":\"on\""), "one node keeps reuse on, no line");
        const auto caps = e::prefix_cache_capability(pair_on).dump();
        check(contains(caps, "{\"active\":false,\"reason\":\"off (world 2)"), "capabilities name the inactive prefix cache: " + caps);
        check(contains(e::prefix_cache_capability(one).dump(), "{\"active\":true,\"reason\":\"on\"}"), "capabilities name the active one");
    }
    const auto native_kv = invoke({"serve", "--registry-root", r, "--model", model, "--",
                                   "--profile", "fast", "--kv=bf16", "--print-effective-config"}, host);
    check(native_kv.code == 0 && contains(native_kv.out, "\"kv\":{\"precision\":\"bf16\",\"native\":\"bf16\",\"source\":\"explicit\"") &&
          contains(native_kv.out, "\"tier\":\"fast\""), "serve reports the explicit native KV at the resolved tier");
    const auto pending_kv = invoke({"serve", "--registry-root", r, "--model", model, "--",
                                    "--profile", "turbo", "--kv", "int8", "--print-effective-config"}, host);
    check(pending_kv.code == 2 && contains(pending_kv.error, "contract") && contains(pending_kv.error, "\"precision\":\"bf16\""),
          "serve refuses compact contract-only KV with the native receipt");
    const auto fp8 = invoke({"serve", "--registry-root", r, "--model", model, "--",
                             "--profile", "turbo", "--kv", "fp8", "--print-effective-config"}, host);
    check(fp8.code == 2 && contains(fp8.error, "no fp8 KV path") && contains(fp8.error, "\"precision\":\"bf16\""),
          "TURBO refuses FP8 KV until the device can execute it and reports BF16");
    const auto badlocal = invoke({"serve", "--registry-root", r, "--model", model, "--", "--world", "1", "--rank", "1"}, host);
    check(badlocal.code == 2 && contains(badlocal.error, "--world 1 needs rank 0"), "one node refuses a follower rank");

    // ONE RESOLVER: the native rank's parse and the service's family arguments end with the same Settings and bytes.
    for (const auto& args : std::vector<std::vector<std::string>>{
             {}, {"--rank", "1", "--model", "/m", "--port", "5000", "--ctx", "100", "--max-tokens", "8"},
             {"--max-tokens", "8", "--ctx", "100", "--port", "5000", "--model", "/m", "--rank", "1", "--draft", "off"},
             {"--draft", "auto"}, {"--profile=fast", "--prefill-window", "1024", "--draft-depth", "2",
                                  "--greedy-id-only", "1"}, {"--profile", "turbo", "--expert-pack", "x.pack"}}) {
        const auto o = e::parse_options(args);
        pr::Settings native;
        auto native_args = args;
        pr::resolve_profile(native_args, native);
        std::vector<std::string> rest;
        for (std::size_t i = 0; i < native_args.size(); ++i)
            if (!pr::take_pair_option(native_args, i, native)) { rest.push_back(native_args[i]); ++i; }  // --max-tokens N: serve-only
        check(native.rank == o.pair.rank && native.model == o.pair.model && native.port == o.pair.port &&
                  native.context == o.pair.context && native.draft == o.pair.draft &&
                  native.draft_given == o.pair.draft_given && native.expert_pack == o.pair.expert_pack &&
                  native.product.json() == o.pair.product.json(), "native rank parser = service parser (Settings)");
        const auto cli = e::effective_config(o).dump() + "\n";
        std::vector<std::string> argv{"serve", "--registry-root", r, "--model", model, "--"};
        argv.insert(argv.end(), args.begin(), args.end());
        argv.emplace_back("--print-effective-config");
        const auto served = invoke(argv, host);
        check(served.code == 0 && served.out == cli, "CLI = serve effective config: " + served.out + " vs " + cli);
    }

    // The follower role: the shell runs the loader's follow loop with the parsed options and returns its result.
    e::Options seen;
    unsigned loads = 0;
    sv::ServiceFactories fake;
    e::install_session_service(fake, [&](const e::Options& o, const strix::TokenSamplerOptions&) {
        seen = o;
        ++loads;
        e::SessionAssets assets;
        if (o.pair.rank == 1U) assets.follow = [] { return 7; };
        return assets;
    });
    const auto follower = invoke({"serve", "--registry-root", r, "--model", model, "--", "--rank", "1", "--model", "/rank1", "--port", "5001"}, fake);
    check(follower.code == 7 && loads == 1 && seen.pair.rank == 1U && seen.pair.model == "/rank1" && seen.pair.port == 5001,
          "follower role runs the follow loop: " + std::to_string(follower.code) + follower.error);
    const auto leader = invoke({"serve", "--registry-root", r, "--model", model, "--", "--rank", "0", "--model", "/rank0"}, fake);
    check(leader.code == 2 && contains(leader.error, "incomplete ERNIE serve assets") && seen.pair.rank == 0U,
          "leader without engine refused: " + leader.error);
    check(e::tokenizer_path(seen) == "/rank0/tokenizer.json", "tokenizer defaults to the rank copy");
}

// Host stand-in for pair::PairSlot: the greedy id of a row is a hash of the lane's committed context; windows stage and
// commit like the verify protocol (keep rows, rewind the rest). Counts the windows so the test sees speculation run.
class FakeSlot {
public:
    static std::uint32_t next(std::span<const std::uint32_t> context) {
        std::uint32_t v = 7;
        for (const auto id : context) v = (v * 31U + id) % 11U;  // small vocabulary: lookups find repeats
        return v;
    }
    void allocate_slots(std::uint32_t) {}
    [[nodiscard]] std::uint32_t max_slot_window() const { return pr::kVerifyRows; }
    [[nodiscard]] std::uint32_t max_slot_window(std::uint32_t) const { return pr::kVerifyRows; }
    [[nodiscard]] bool model_ready() const { return false; }
    [[nodiscard]] bool final_logits_supported() const { return true; }
    [[nodiscard]] std::uint32_t logit_width() const { return 11U; }
    void read_slot_logits(std::uint32_t, std::span<float> out) const {
        if (!scores) throw std::logic_error("read without scores");
        std::ranges::fill(out, -1.0F);
        out[score_id] = 100.0F;
    }
    void bind_slot(std::uint32_t, std::uint64_t, std::span<const std::uint32_t> traits) {
        check(traits.size() == 1U, "resident request score trait");
        scores = traits.front() != 0U;
        score_bindings.push_back(scores);
    }
    std::uint32_t prefill_slot_first(std::uint32_t, std::span<const std::uint32_t> prompt, bool first) {
        if (!first) throw std::logic_error("prompt in one call");
        context.assign(prompt.begin(), prompt.end());
        ++prefills;
        score_id = next(context);
        return score_id;
    }
    void stage_slot_window(std::uint32_t, std::span<const std::uint32_t> ids, std::span<std::uint32_t> top) {
        auto c = context;
        for (std::size_t r = 0; r < ids.size(); ++r) {
            c.push_back(ids[r]);
            top[r] = next(c);
        }
        score_id = top.back();
        if (ids.size() > 1U) ++windows;
    }
    void commit_slot_window(std::uint32_t, std::span<const std::uint32_t> ids, std::uint32_t keep) {
        context.insert(context.end(), ids.begin(), ids.begin() + keep);
    }
    void decode_slots(std::span<const std::uint32_t>, std::span<const std::uint32_t> ids, std::span<std::uint32_t> top) {
        stage_slot_window(0U, ids, top);
        commit_slot_window(0U, ids, 1U);
    }
    void release_slot(std::uint32_t) { context.clear(); }
    void propose(std::uint32_t, std::uint32_t, std::vector<std::uint32_t>& out) { out.clear(); }
    std::vector<std::uint32_t> context;
    std::vector<bool> score_bindings;
    bool scores = false;
    std::uint32_t score_id = 0;
    unsigned prefills = 0, windows = 0;
};

std::unique_ptr<sv::FixedKvCohort<FakeSlot>> fake_backend(FakeSlot*& slot, const std::string& mode, std::uint32_t context) {
    auto owned = std::make_unique<FakeSlot>();
    slot = owned.get();
    auto backend = std::make_unique<sv::FixedKvCohort<FakeSlot>>(std::move(owned), context, pr::kVerifyRows, 1U);
    backend->bind_lanes(std::make_unique<pr::PairDraft<FakeSlot>>(*slot, mode));
    return backend;
}

// The command line path: pair::generate's decoder over the same backend shape and the same resolver.
std::vector<std::uint32_t> cli_ids(const std::vector<std::uint32_t>& prompt, std::uint32_t max_tokens, const std::string& mode,
                                   std::uint32_t context) {
    FakeSlot* slot = nullptr;
    auto backend = fake_backend(slot, mode, context);
    sv::CohortDecoder decoder(*backend, pr::cohort_config(context, mode));
    sv::CohortRequest run;
    run.prompt = prompt;
    run.max_tokens = max_tokens;
    run.context_tokens = context - static_cast<std::uint32_t>(prompt.size());
    run.reuse = run.retain = false;
    decoder.submit(std::move(run));
    decoder.run();
    auto results = decoder.take_finished();
    check(results.size() == 1U && results[0].error.empty(), "cli path finished");
    return results.empty() ? std::vector<std::uint32_t>{} : results[0].ids;
}

std::vector<std::uint32_t> served_ids(const std::vector<std::uint32_t>& prompt, std::uint32_t max_tokens, const std::string& mode,
                                      std::uint32_t context, unsigned& windows, std::uint32_t depth) {
    FakeSlot* slot = nullptr;
    e::LeaderAssets assets;
    assets.backend = fake_backend(slot, mode, context);
    assets.config = pr::cohort_config(context, mode, depth);
    assets.greedy_id_only = true;
    e::CohortOwner owner(assets);
    std::vector<std::vector<std::uint32_t>> all;
    // The same resident lane must select scores for a sampled request and return to ID-only for the next greedy one.
    for (int request = 0; request < 3; ++request) {
        sv::GenerationJob job;
        job.prompt = prompt;
        job.max_tokens = max_tokens;
        if (request == 1) job.sampling.temperature = 1.0;
        auto ticket = owner.queue().submit(job);
        check(bool(ticket), "queue admits the request");
        if (!ticket) return {};
        for (unsigned step = 0; step < 10000U; ++step) {
            const auto q = owner.queue().snapshot();
            if (q.running == 0 && q.queued == 0) break;
            owner.session().runtime().step(false);
        }
        bool done = false;
        auto ids = ticket->wait(std::chrono::milliseconds(0), done, false);
        check(done && ticket->error().empty(), "served request finished: " + ticket->error());
        all.push_back(std::move(ids));
    }
    check(all.size() == 3U && all[0] == all[1] && all[0] == all[2], "resident lane preserves all ids across score policies");
    check(slot->score_bindings == std::vector<bool>{false, true, false}, "greedy, sampled, greedy score requests");
    windows = slot->windows;
    return all.empty() ? std::vector<std::uint32_t>{} : all[0];
}

void prefill_identity_binding() {
    namespace env = strix::env_arms;
    const auto arms = env::parse("iu4:STRIX_ERNIE_PREFILL_IU4_LAYER=2");
    env::apply(arms, arms.arms.front());

    std::vector<std::string> flags{"--profile", "fast"};
    pr::Settings native;
    pr::resolve_profile(flags, native);
    pr::resolve_prefill_iu4(native);
    const auto fast = e::parse_options(std::vector<std::string>{"--world", "1", "--profile", "fast", "--prefix-cache", "on"});
    const auto program = pr::prompt_program(native);
    check(native.prefill_iu4.gate_up_on(2U) && program != 0U && program == pr::prompt_program(fast.pair) &&
          pr::profile_json(native) == pr::profile_json(fast.pair) &&
          contains(e::effective_config(fast).dump(), "\"prefill_program\":\"" + std::to_string(program) + "\""),
          "rank and HTTP resolve and report the same W4A4 masks and program");
    check(contains(e::effective_config(fast).dump(), "\"prefix_cache\":false"),
          "W4A4 disables reuse from exact prefixes");
    check(contains(e::effective_config(fast).dump(), "\"prefix_cache_reason\":\"off (approximate prefill)") &&
          contains(e::prefix_cache_notice(fast), "warning: --prefix-cache on has no effect"),
          "W4A4 names why reuse is off");

    bool refused = false;
    try {
        (void)e::parse_options(std::vector<std::string>{"--world", "1", "--profile", "fast", "--session-cache-mb", "8"});
    } catch (const std::invalid_argument& ex) {
        refused = contains(ex.what(), "requires exact KV rows");
    }
    check(refused, "W4A4 cannot enter named exact-session retention");
    const auto exact = e::parse_options(std::vector<std::string>{"--world", "1", "--profile", "exact",
                                                                "--prefix-cache", "on", "--session-cache-mb", "8"});
    check(pr::prompt_program(exact.pair) == 0U && !exact.pair.prefill_iu4.any() &&
          contains(e::effective_config(exact).dump(), "\"prefix_cache\":true"),
          "EXACT keeps the incumbent prompt program and cache eligibility under the same override");
    env::restore(arms);
}

void mixed_round_binding() {
    namespace env = strix::env_arms;
    auto& declines = strix::profile::process_declines();
    const auto arms = env::parse("off:STRIX_SERVE_MIXED_ROUNDS=0+STRIX_SERVE_MIXED_ROW_COST=0+"
        "STRIX_ERNIE_ROUND_PROPOSER=0;on:STRIX_SERVE_MIXED_ROUNDS=1+STRIX_SERVE_MIXED_ROW_COST=1+"
        "STRIX_ERNIE_ROUND_PROPOSER=1;family:STRIX_ERNIE_LANE_SPEC=0+STRIX_SERVE_LANE_SPEC_MAX_LIVE=4");
    env::apply(arms, arms.arms[2]);
    for (std::size_t i = 0; i < 3U; ++i) env::set_env(arms.arms[0].kv[i].first, std::nullopt);
    const std::vector<std::string> args{"--slots", "8", "--draft", "auto"};
    const auto baseline = e::effective_config(e::parse_options(args)).dump();
    env::apply(arms, arms.arms[0]);
    check(e::effective_config(e::parse_options(args)).dump() == baseline,
          "mixed rounds off has byte-identical ERNIE config");
    env::apply(arms, arms.arms[1]);
    for (const auto world : {1U, 2U}) {
        auto launch = args;
        launch.insert(launch.end(), {"--world", std::to_string(world)});
        const auto options = e::parse_options(launch);
        auto config = pr::cohort_config(options.pair.context, "auto", 3U, options.slots, options.lane_speculation);
        declines.clear();
        const bool batch = sv::bind_served_mixed_rounds(config, options.mixed_rounds, options.slots, world == 1U,
            nullptr, world == 1U ? "dspark-serial-proposal-executor" : "dspark-serial-pair-proposal-executor");
        check(options.lane_speculation && config.lane_speculation.batch_verify && !batch &&
                  sv::max_draft_for_live(config, 4U) == 3U && sv::max_draft_for_live(config, 5U) == 0U,
              "mixed verify admits four live lanes and refuses a nonexistent DSpark proposal batch");
        check(config.price_mixed_rows == (world == 2U), "EXACT refuses measured row prices and FAST admits them");
        const auto rows = declines.snapshot();
        check(rows.size() == (world == 1U ? 2U : 1U) && rows.back().lever == "STRIX_ERNIE_ROUND_PROPOSER",
              "unsupported requests publish their decline");
    }
    env::restore(arms);
    declines.clear();
}

void parity_tests() {
    const std::vector<std::uint32_t> prompt{3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4};
    for (const std::string mode : {"off", "lookup", "auto"}) {
        unsigned windows = 0;
        const auto cli = cli_ids(prompt, 48U, mode, 4096U);
        for (const auto depth : {0U, 1U, pr::kVerifyRows - 1U}) {
            const auto served = served_ids(prompt, 48U, mode, 4096U, windows, depth);
            check(cli.size() == 48U && served == cli, "served ids equal the command line ids, draft " + mode);
            if (mode == "off" || depth == 0U) check(windows == 0U, "draft off: no verify windows");
        }
    }
}
}  // namespace

int main() {
    try {
        const auto root = std::filesystem::temp_directory_path() / "strix-ernie-serve-tests";
        std::error_code ignored;
        std::filesystem::remove_all(root, ignored);
        shell_tests(root);
        parity_tests();
        prefill_identity_binding();
        mixed_round_binding();
        std::filesystem::remove_all(root, ignored);
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: exception " << ex.what() << '\n';
        return 1;
    }
    if (failures) return 1;
    std::cout << "ernie_serve_tests PASS\n";
    return 0;
}
