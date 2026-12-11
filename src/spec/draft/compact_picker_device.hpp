#pragma once

#include "core/pointwise.hpp"
#include "spec/dflash/dflash_rows.hpp"
#include "strix/device/runtime.hpp"

#if !defined(__HIPCC__)
#include "cuda/core/dflash_ranked_top16.cuh"
#endif

namespace strix::spec {

struct CompactDraftDraw {
    const exec::ResidentDraftVerifyInput* input;
    const float* logits;
    const std::uint32_t* ids;
    std::uint32_t* token;
    ResidentTokenDraftBatch* batch;
    std::uint32_t* support;
    double* probabilities;
    unsigned row, vocabulary, k;
    float temperature;
    bool coupled, argmax;
    unsigned* failure;

    __device__ void operator()(std::size_t) const {
        if (*failure != 0U) return;
        const auto position = std::uint64_t{input->frontier} + row + 1U;
        const auto uniform = speculation_rng_detail::uniform(input->rng_key, position, coupled ?
            SpeculationRandomDrawClass::serial_target : SpeculationRandomDrawClass::draft_proposal);
        auto& draft = batch->rows[row];
        if (sample_compact_draft_row(logits, ids, k, vocabulary, temperature, argmax, uniform,
                                     position, support, probabilities, draft) == k) {
            *failure = 1U;
            return;
        }
        *token = draft.token;
    }
};

struct PublishCompactDraft {
    const exec::ResidentDraftVerifyInput* input;
    const unsigned* failure;
    ResidentTokenDraftBatch* batch;
    unsigned count;
    __device__ void operator()(std::size_t) const {
        batch->lease = input->lease;
        batch->count = *failure == 0U ? count : 0U;
    }
};

// One set of rank scratch for serial, recurrent proposal rows. The
// non-recurrent block selector can rank several rows in parallel instead.
class CompactDraftPicker {
public:
    static constexpr unsigned support_size = resident_draft_max_support;

    void enqueue(const float* logits, unsigned vocabulary, unsigned row, std::uint32_t* token,
        const exec::ResidentDraftVerifyInput* input, const TokenSampler& sampler,
        ResidentTokenDraftBatch* batch, std::uint32_t* support, double* probabilities,
        unsigned* failure, device::native::Stream stream) {
        using namespace dflash::row_ops;
        const auto run = [&](std::size_t count, auto operation) {
            device::native::check(core::pointwise::elements(count, operation, stream), "sample compact draft row");
        };
        const TopChunks chunks{logits, vocabulary, support_size, values_.data(), ids_.data(), failure};
#if !defined(__HIPCC__)
        if (cuda::core::dflash_top16::admits(1U, chunks))
            device::native::check(cuda::core::dflash_top16::enqueue(1U, chunks, stream), "rank compact draft row");
        else
#endif
            run(kTopChunks, chunks);
        run(64U, MergeTop{values_.data(), ids_.data(), kTopChunks, 16U, support_size, mid_values_.data(), mid_ids_.data()});
        run(4U, MergeTop{mid_values_.data(), mid_ids_.data(), 64U, 16U, support_size, values_.data(), ids_.data()});
        run(1U, MergeTop{values_.data(), ids_.data(), 4U, 4U, support_size, mid_values_.data(), mid_ids_.data()});
        const auto temperature = sampler.policy().temperature;
        const bool coupled = sampler.coupled();
        const auto offset = std::size_t{row} * support_size;
        run(1U, CompactDraftDraw{input, mid_values_.data(), mid_ids_.data(), token, batch,
            support + offset, probabilities + offset, row, vocabulary, support_size, temperature, coupled,
            coupled && temperature < sampler.options().argmax_draft_below, failure});
    }

private:
    device::native::Buffer<float> values_{dflash::row_ops::kTopChunks * support_size}, mid_values_{64U * support_size};
    device::native::Buffer<std::uint32_t> ids_{values_.span().size()}, mid_ids_{mid_values_.span().size()};
};

}  // namespace strix::spec
