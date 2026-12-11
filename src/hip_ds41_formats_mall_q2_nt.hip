// Second instance of src/hip_ds41_formats.hip for the run-time lever STRIX_EXPERIMENTAL_MALL_Q2_DOWN_NT=1: identical
// arithmetic, non-temporal Q2_K weight loads. Its entry points live in strix::ds41::mall_q2_nt and are reached only
// through the default instance's Q2_K entry points when the switch is set.
#define STRIX_EXPERIMENTAL_MALL_Q2_DOWN_NT 1
#define STRIX_DS41_FORMATS_VARIANT mall_q2_nt
#include "hip_ds41_formats.hip"
