#pragma once

#include "inkling2_mini_dspark_cache.hpp"
#include "inkling2_mini_resident_model.hpp"
#include "spec/dflash/dflash_resident.hpp"
#include "spec/dspark/device/resident.hpp"
#include "spec/lane/resident_target.hpp"

namespace strix::inkling2 {

struct MiniDSparkTraits {
    using Checkpoint = MiniDSparkCheckpoint;
    using Taps = MiniDSparkTapPlan;
    using CachePlan = MiniDSparkCachePlan;
    static constexpr auto weight_alignment = MiniResidentWeightPlan::kAlignment;
    static constexpr auto projection_rows = kMiniDSparkContextProjectionRows;
    static constexpr auto hidden_width = kHiddenWidth;
    static constexpr auto head_width = kHeadWidth;
    static constexpr auto kv_width = kKvWidth;
    static constexpr auto kv_heads = kKvHeads;
    static constexpr auto query_width = kQueryWidth;
    static constexpr auto query_heads = kQueryHeads;
    static constexpr auto vocabulary = kVocabulary;
    static constexpr auto output_vocabulary = kOutputVocabulary;
    static constexpr auto logit_softcap = kLogitSoftcap;
    static constexpr auto max_context = kMaxContext;
    static constexpr float attention_scale = 0.08838834764831845F;
    static constexpr float attention_scale_log2 = attention_scale * 1.4426950408889634F;
};

using MiniDSparkDeviceWeights = spec::dspark::ResidentWeights<MiniDSparkTraits>;

using MiniDFlashTarget = spec::ResidentDFlashTarget<MiniResidentDecoder>;
using MiniDSparkTarget = spec::ResidentDSparkTarget<MiniResidentDecoder>;
using MiniResidentDFlash = spec::dflash::Resident<MiniDFlashTarget>;
using MiniResidentDSpark = spec::dspark::Resident<MiniDSparkTraits, MiniDSparkTarget>;

}  // namespace strix::inkling2
