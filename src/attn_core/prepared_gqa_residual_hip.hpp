#pragma once
// HIP include point of the lane post convolution + residual add binder; the body is backend neutral
// (attn_core/prepared_gqa_residual.hpp).
#include "prepared_gqa_residual.hpp"
#include "core/short_convolution_residual_hip.hpp"
#include <hip/hip_runtime.h>
