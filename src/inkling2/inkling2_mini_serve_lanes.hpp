#pragma once

#include "inkling2_mini_resident_model.hpp"
#include "inkling2_mini_draft_model.hpp"
#include "inkling2_mini_drafters.hpp"
#include "inkling2_mini_verify_cost.hpp"
#include "serve/round_proposer.hpp"

#include <span>

namespace strix::inkling2 {

struct MiniServeDraftBinding {
    using Decoder = MiniResidentDecoder;
    using DSpark = MiniResidentDSpark;
    using DFlash = MiniResidentDFlash;
    using DFlashTarget = MiniDFlashTarget;
    using BlockSplit = spec::dflash::BlockSplitQualification;

    static constexpr std::string_view model = "Inkling";
    static constexpr auto backend = kMiniBuildBackend;
    static constexpr auto verify_shape = mini_verify_shape;
    static constexpr auto sidecar_context_bytes = mini_dspark_context_bytes;
    static constexpr auto resident_sampling = mini_resident_sampling_tier;

    static std::vector<spec::ChainArm> chain_arms(spec::ChainDrafter* sidecar, spec::ChainDrafter* block,
                                                  bool block_wins_ties) {
        auto arms = mini_draft_arms(sidecar, block, block_wins_ties, backend == "hip");
        if constexpr (backend == "hip") {
            namespace prior = model_data::inkling2_mini::drafter::policy::served_hip_acceptance;
            for (auto& arm : arms) {
                if (arm.chain == nullptr) continue;
                arm.position_prior = arm.chain == block ? std::span<const double>(prior::dflash2)
                                                         : std::span<const double>(prior::dspark);
            }
        }
        return arms;
    }
};

using MiniServeLaneBinding = serve::RoundProposer<MiniServeDraftBinding>;

} // namespace strix::inkling2
