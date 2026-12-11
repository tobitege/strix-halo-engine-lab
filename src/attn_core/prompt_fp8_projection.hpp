#pragma once

#include "attn_core/prepared_gqa.hpp"
#include "strix/core/dense_prefill.hpp"

#include <array>

namespace strix::attn_core {

inline constexpr std::array kPromptFp8Roles{
    PreparedGqaProjection::query, PreparedGqaProjection::key,
    PreparedGqaProjection::value, PreparedGqaProjection::output};
inline constexpr std::array kPromptFp8AttentionRoles{
    PreparedGqaProjection::query, PreparedGqaProjection::key, PreparedGqaProjection::value,
    PreparedGqaProjection::output, PreparedGqaProjection::relative, PreparedGqaProjection::output_gate,
    PreparedGqaProjection::sink};

// The prepared projection reuses its native tall GEMM and row-scale contract.
// An explicit prompt qualification arm can materialize this body before it
// has a gate/measurement receipt. It cannot participate in automatic ranking.
inline constexpr lowprec::Resolution<lowprec::GemmQContract> kPromptFp8Qualification{
    {.contract = core::dense_prefill::row_e4m3_contract(lowprec::Format::fp32),
     .identity = core::dense_prefill::kRowE4m3F32,
     .matrix = lowprec::MatrixClass::fp8_e4m3, .minimum_tier = lowprec::Tier::fast, .native_body = true},
    lowprec::Body::native};

}  // namespace strix::attn_core
