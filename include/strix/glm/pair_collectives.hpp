#pragma once

#include "strix/model_data/glm_5_3_flash.hpp"
#include "strix/pair/tensor_collectives.hpp"
#include "strix/profile/pair_collectives.hpp"

namespace strix::glm {

inline constexpr pair::TensorCollectives kTensorCollectives{
    static_cast<unsigned>(model_data::glm_5_3_flash::dims::hidden), pair::NormImage::fp32, true, true};

inline constexpr profile::DefaultItem kOwnerNorm{
    "pf-seqpar", "STRIX_GLM_PF_SEQPAR", "auto", "0",
    "Guard: ordinary TP2 ownership, pipeline-capable prefill and at least two rows; auto declines to legacy",
    false, true};

}  // namespace strix::glm
