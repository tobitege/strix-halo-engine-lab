#include "strix/cuda_core/attention_policy.hpp"

using strix::cuda_core::prepared_flash_swz4_eligible;
static_assert(!prepared_flash_swz4_eligible(false, 4096, false, false));
static_assert(!prepared_flash_swz4_eligible(true, 127, false, false));
static_assert(!prepared_flash_swz4_eligible(true, 128, true, false));
static_assert(!prepared_flash_swz4_eligible(true, 128, false, true));
static_assert(prepared_flash_swz4_eligible(true, 128, false, false));
static_assert(prepared_flash_swz4_eligible(true, 8192, false, false));

int main() {}
