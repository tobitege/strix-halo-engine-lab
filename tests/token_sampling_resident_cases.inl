#include "strix/device/runtime.hpp"
#include "strix/spec/verify/draft_verify_runner.hpp"
#include "../src/core/row_transforms.hpp"
#include "../src/spec/verify/resident_block_pass.hpp"
#include "../src/spec/dflash/dflash_rows.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {
struct FixtureTape {
    float* history;
    const float* tape;

    template <class Visit>
    void visit_resident_history(std::span<const float> checkpoint, Visit visit) const {
        visit(history, checkpoint.data(), tape, 3U, 2U);
    }
};

struct FixtureTargetLogits {
    const strix::exec::StepBlock* step;
    float* scores;
    unsigned vocabulary;

    __device__ void operator()(std::size_t row) const {
        const auto stop = step->row[0].position % 4U;
        const auto id = row < stop ? step->row[row + 1U].token : 0U;
        for (unsigned i = 0U; i < vocabulary; ++i)
            scores[row * vocabulary + i] = i == id ? 1.0F : 0.0F;
    }
};

void resident_joint_pass_cases() {
    using namespace strix;
    namespace gpu = device::native;
    constexpr unsigned width = 4U, vocabulary = 8U;
    const std::array<float, 6> checkpoint{0.25F, 0.5F, -0.0F, 0.0F, -8.0F, 8.0F};
    const std::array<float, width * 2U> tape{0.0F, -0.0F, 1.0F, -1.0F, 2.0F, -2.0F, 3.0F, -3.0F};
    const std::array<unsigned, width - 1U> proposals{1U, 2U, 3U};
    gpu::StreamOwner stream_owner;
    const auto stream = stream_owner.get();
    gpu::Buffer<float> base(checkpoint.size()), staged(tape.size()), history(checkpoint.size());
    gpu::Buffer<unsigned> ids(proposals.size()), failure(1U);
    gpu::copy(base.data(), checkpoint.data(), sizeof(checkpoint), gpu::host_to_device, stream);
    gpu::copy(staged.data(), tape.data(), sizeof(tape), gpu::host_to_device, stream);
    gpu::copy(ids.data(), proposals.data(), sizeof(proposals), gpu::host_to_device, stream);
    gpu::clear(failure.data(), sizeof(unsigned), stream);
    const FixtureTape target{history.data(), staged.data()};
    for (const bool graph : {false, true}) {
        spec::ResidentBlockPass pass(stream, vocabulary, vocabulary, width, false, graph);
        pass.bind_history(target, base.span());
        for (unsigned reject = 0U; reject < width; ++reject) {
            const exec::ResidentDraftVerifyInput input{.lease = {1U, reject + 1U, 0U},
                .frontier = 16U + reject, .anchor = 4U, .context = 64U, .remaining = width};
            pass.submit({input, {}}, width, width, &ids, 0U, nullptr, failure.span(),
                [&](const auto*, const auto*, spec::ResidentBlockProposalStorage) {
                    return spec::ResidentBlockProposals{ids.data(), failure.data(), nullptr};
                }, [&] {
                    gpu::check(core::pointwise::elements(width,
                        FixtureTargetLogits{pass.target_step(), pass.logits().data(), vocabulary}, stream),
                        "fixture target scores");
                    gpu::copy(history.data(), staged.data() + 2U, sizeof(checkpoint), gpu::device_to_device, stream);
                });
            std::array<float, checkpoint.size()> actual{};
            gpu::copy(actual.data(), history.data(), sizeof(actual), gpu::device_to_host, stream);
            pass.enqueue_reply();
            pass.wait();
            const auto& result = pass.reply();
            if (result.keep != reject + 1U || result.accepted != reject || result.proposed != width - 1U ||
                !exec::same_resident_pass(result.lease, input.lease))
                throw std::runtime_error("joint resident pass published an incorrect prefix");
            for (std::size_t i = 0U; i < actual.size(); ++i) {
                const auto expected = session::resident_history_value(checkpoint.data(), tape.data(),
                    checkpoint.size(), 2U, result.keep, i);
                if (std::bit_cast<std::uint32_t>(actual[i]) != std::bit_cast<std::uint32_t>(expected))
                    throw std::runtime_error("joint resident pass rebuilt the wrong tape");
            }
        }
        if (pass.graph_launches() != (graph ? width : 0U) || pass.graph_captures() != (graph ? 1U : 0U) ||
            pass.eager_passes() != (graph ? 0U : width))
            throw std::runtime_error("joint resident pass did not exercise the requested graph schedule");
    }
}

void resident_verify_cases() {
    using namespace strix;
    using device::native::Buffer;
    using device::native::check;
    namespace rows = spec::dflash::row_ops;
    constexpr std::uint32_t width = 4U;
    constexpr std::uint32_t vocabulary = 6U;
    const std::array<std::uint32_t, 4> candidates{3U, 2U, 4U, 1U};
    const std::array<float, 8> scores{0.8F, 0.0F, 0.0F, 0.0F, -0.5F, 0.5F, 0.2F, -0.1F};
    const std::array<float, width * vocabulary> logits{
        0.0F, 1.0F, 1.0F, 1.0F, 0.7F, 0.2F,
        0.0F, -0.1F, 0.2F, 0.3F, 0.8F, 1.1F,
        0.0F, 0.4F, 1.1F, 0.0F, 0.0F, 0.5F,
        0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    Buffer<exec::ResidentDraftVerifyInput> input(1U);
    Buffer<exec::ResidentDraftVerifyOutput> output(1U);
    Buffer<ResidentTokenDraftBatch> proposal(1U);
    Buffer<session::ResidentVerifyMetadata> metadata(1U);
    Buffer<std::uint32_t> picked(2U), q_ids(candidates.size()), device_candidates(candidates.size());
    Buffer<double> q_probs(candidates.size());
    Buffer<float> edges(scores.size()), staged_logits(logits.size()), device_logits(logits.size());
    Buffer<unsigned> error(1U);
    STRIX_TEST_TARGET sampler(vocabulary, width);
    check(STRIX_TEST_RT(Memcpy)(device_candidates.data(), candidates.data(), sizeof(candidates), STRIX_TEST_RT(MemcpyHostToDevice)), "test candidate upload");
    check(STRIX_TEST_RT(Memcpy)(edges.data(), scores.data(), sizeof(scores), STRIX_TEST_RT(MemcpyHostToDevice)), "test edge upload");
    check(STRIX_TEST_RT(Memcpy)(staged_logits.data(), logits.data(), sizeof(logits), STRIX_TEST_RT(MemcpyHostToDevice)), "test logits upload");

    STRIX_TEST_RT(Stream_t) stream{};
    check(STRIX_TEST_RT(StreamCreateWithFlags)(&stream, STRIX_TEST_RT(StreamNonBlocking)), "test verify stream");
    for (const auto mode : {SampledAcceptance::rejection, SampledAcceptance::coupled}) {
        const bool coupled = mode == SampledAcceptance::coupled;
        const TokenSamplingPolicy policy{0.6F, coupled ? 4U : 0U, 0.9F, 0.0F, 513U};
        const auto enqueue = [&] {
            check(STRIX_TEST_RT(MemsetAsync)(error.data(), 0, sizeof(unsigned), stream), "test failure reset");
            const rows::SamplePath select{edges.data(), device_candidates.data(), 2U, 2U, vocabulary, 0.6,
                coupled, false, input.data(), picked.data(), q_ids.data(), q_probs.data(), proposal.data(), error.data()};
            check(core::pointwise::elements(1U, select, stream), "test sample proposal launch");
            STRIX_TEST_PREPARE_RESIDENT({.input = input.data(), .sampled_proposals = proposal.data(),
                .draft_failure = error.data(), .metadata = metadata.data(), .width = width, .draft_block = width}, stream);
            check(core::pointwise::resident_elements(logits.size(),
                core::row_transforms::Copy{staged_logits.data(), device_logits.data()}, stream), "test target logit producer");
            sampler.enqueue_resident(policy, mode, {input.data(), metadata.data(), proposal.data(), device_logits.data(),
                vocabulary, width, output.data()}, stream);
        };

        STRIX_TEST_RT(Graph_t) graph{};
        STRIX_TEST_RT(GraphExec_t) replay{};
        check(STRIX_TEST_RT(StreamBeginCapture)(stream, STRIX_TEST_RT(StreamCaptureModeThreadLocal)), "test verify capture");
        enqueue();
        check(STRIX_TEST_RT(StreamEndCapture)(stream, &graph), "test verify end capture");
        check(device::native::instantiate_step_graph(&replay, graph), "test verify instantiate");
        check(STRIX_TEST_RT(GraphDestroy)(graph), "test verify graph destroy");
        for (std::uint32_t pass = 0; pass < 3U; ++pass) {
            const TokenSamplerOptions options{.acceptance = mode, .request_identity = 1U + pass};
            TokenSampler oracle(policy, options);
            exec::ResidentDraftVerifyInput value{.lease = {10U + pass, pass, pass + 1U},
                .rng_key = speculation_rng_detail::identity_key(oracle.rng_identity()),
                .frontier = 15U + pass * 9U, .anchor = 0U, .context = 64U, .remaining = 3U};
            std::array<std::uint32_t, 2> host_picks{};
            std::array<std::uint32_t, 4> host_ids{};
            std::array<double, 4> host_q{};
            ResidentTokenDraftBatch host_batch{};
            unsigned host_error = 0U;
            rows::SamplePath{scores.data(), candidates.data(), 2U, 2U, vocabulary, 0.6, coupled, false, &value,
                host_picks.data(), host_ids.data(), host_q.data(), &host_batch, &host_error}(0U);
            if (host_error != 0U) throw std::runtime_error("test host proposal failed");
            if (pass == 1U) {
                value.stops.ids[0] = host_picks[0];
                value.stop_count = 1U;
            }
            std::array<TokenDraft, 2> oracle_drafts{};
            for (std::size_t i = 0; i < oracle_drafts.size(); ++i) {
                const auto& row = host_batch.rows[i];
                oracle_drafts[i] = {row.position, row.token, make_token_distribution_from_probabilities(
                    {row.distribution.tokens, row.distribution.count}, {row.distribution.probabilities, row.distribution.count}), {}};
            }
            const auto expected = oracle.decide_rows(3U, value.frontier + 1U, oracle_drafts,
                std::span(value.stops.ids).first(value.stop_count), [&](std::uint32_t row) {
                    return std::span(logits).subspan(row * vocabulary, vocabulary);
                });
            exec::ResidentDraftVerifyOutput eager{}, captured{};
            check(STRIX_TEST_RT(MemcpyAsync)(input.data(), &value, sizeof(value), STRIX_TEST_RT(MemcpyHostToDevice), stream), "test verify replay input");
            if (pass == 1U) {
                const float nonfinite = std::numeric_limits<float>::quiet_NaN();
                exec::ResidentDraftVerifyOutput rejected{};
                device::native::copy(staged_logits.data(), &nonfinite, sizeof(float), device::native::host_to_device, stream);
                check(STRIX_TEST_RT(GraphLaunch)(replay, stream), "test nonfinite replay");
                device::native::copy(&rejected, output.data(), sizeof(rejected), device::native::device_to_host, stream);
                device::native::synchronize(stream);
                if (rejected.status != exec::ResidentDraftVerifyStatus::invalid || rejected.keep != 0U)
                    throw std::runtime_error("nonfinite resident target row published tokens");
                device::native::copy(staged_logits.data(), logits.data(), sizeof(float), device::native::host_to_device, stream);
            }
            enqueue();
            check(STRIX_TEST_RT(MemcpyAsync)(&eager, output.data(), sizeof(eager), STRIX_TEST_RT(MemcpyDeviceToHost), stream), "test eager output");
            check(STRIX_TEST_RT(GraphLaunch)(replay, stream), "test verify replay");
            check(STRIX_TEST_RT(MemcpyAsync)(&captured, output.data(), sizeof(captured), STRIX_TEST_RT(MemcpyDeviceToHost), stream), "test replay output");
            std::array<double, 4> actual_q{};
            check(STRIX_TEST_RT(MemcpyAsync)(actual_q.data(), q_probs.data(), sizeof(actual_q), STRIX_TEST_RT(MemcpyDeviceToHost), stream),
                  "test proposal readback");
            check(STRIX_TEST_RT(StreamSynchronize)(stream), "test verify completion");
            if (captured.keep != expected.size() || eager.keep != captured.keep || captured.frontier != value.frontier ||
                !exec::same_resident_pass(value.lease, captured.lease))
                throw std::runtime_error("resident verify result differs from the host prefix");
            for (std::size_t i = 0; i < expected.size(); ++i)
                if (captured.ids[i] != expected[i].token || eager.ids[i] != captured.ids[i])
                    throw std::runtime_error("resident verify token differs across host, eager and replay");
            for (std::size_t i = 0; i < actual_q.size(); ++i)
                if (std::abs(actual_q[i] - host_q[i]) > 1e-14)
                    throw std::runtime_error("resident proposal probability differs from the host");
        }
        if (!coupled) {
            exec::ResidentDraftVerifyInput stale{.lease = {90U, 1U, 3U}, .frontier = 12U, .anchor = 0U,
                .context = 64U, .remaining = 3U};
            exec::ResidentDraftVerifyOutput rejected{};
            check(STRIX_TEST_RT(MemcpyAsync)(input.data(), &stale, sizeof(stale), STRIX_TEST_RT(MemcpyHostToDevice), stream), "test recycled lease");
            STRIX_TEST_PREPARE_RESIDENT({.input = input.data(), .sampled_proposals = proposal.data(),
                .metadata = metadata.data(), .width = width, .draft_block = width}, stream);
            sampler.enqueue_resident(policy, mode, {input.data(), metadata.data(), proposal.data(), device_logits.data(),
                vocabulary, width, output.data()}, stream);
            check(STRIX_TEST_RT(MemcpyAsync)(&rejected, output.data(), sizeof(rejected), STRIX_TEST_RT(MemcpyDeviceToHost), stream),
                  "test stale proposal output");
            check(STRIX_TEST_RT(StreamSynchronize)(stream), "test stale proposal completion");
            if (rejected.status != exec::ResidentDraftVerifyStatus::invalid || rejected.keep != 0U)
                throw std::runtime_error("resident sampler consumed proposal state from a recycled slot");
        }
        check(STRIX_TEST_RT(GraphExecDestroy)(replay), "test verify replay destroy");
    }
    check(STRIX_TEST_RT(StreamDestroy)(stream), "test verify stream destroy");
    resident_joint_pass_cases();
}
}  // namespace
