#pragma once

#include <hip/hip_runtime.h>

namespace strix::attn_core {

// Shared cohort launch of an attention form: one launch per stage for every session of a cohort. The form carries
// its operands and scalars by value in the kernarg segment (the same layout as the equivalent parameter list) and
// virtualizes its session, row and block from blockIdx in operator(). A model binds a form type to this kernel
// instead of defining its own entry point; the form's body is the existing single-session form, so the generated
// code is that of the per-form kernel it replaces. Form::kLaunchBound is the block-size bound (1024 is the compiler
// default bound of an entry point declared without one).
template <class Form>
__global__ __launch_bounds__(Form::kLaunchBound) void cohort_form_kernel(Form form) {
    form();
}

} // namespace strix::attn_core
