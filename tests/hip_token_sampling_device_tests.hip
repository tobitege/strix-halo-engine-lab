#include "strix/hip_token_sampling_device.hpp"
#include <hip/hip_runtime.h>

namespace {
constexpr unsigned kDefaultCases = 400U;
}

#define STRIX_TEST_TARGET HipTokenSamplerDevice
#define STRIX_TEST_DRAFT_SAMPLER HipTokenDraftSamplerDevice
#define STRIX_TEST_DECIDE hip_decide_token_for_testing
#define STRIX_TEST_DRAFT hip_draft_for_testing
#define STRIX_TEST_RT(name) hip##name

#define STRIX_TEST_PREPARE_RESIDENT hip_prepare_resident_verify
#define STRIX_TEST_RESIDENT_CASES resident_verify_cases

#include "token_sampling_resident_cases.inl"
#include "token_sampling_device_cases.inl"
