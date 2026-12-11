// Pool, rotate and publish already closed groups while retaining the existing
// per-group arithmetic and the ordering relative to causal selection.
template <strix::hip::arch::LaunchRequirement Requirement, class View>
static hipError_t publish_group_keys(View view, std::uint32_t count, const std::uint32_t* positions,
                                     std::uint32_t rotary_offset, std::uint32_t rotary_pairs,
                                     const float* cos, const float* sin, std::uint16_t* keys,
                                     unsigned* failure, hipStream_t stream) {
    constexpr auto dim = View::kDim;
    strix::hip::arch::require_current_device(Requirement);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(strix::attn_core::group_pool::pool_groups_kernel<View>),
                       dim3(count), dim3(dim), 0, stream, view);
    if (const auto error = hipGetLastError(); error != hipSuccess) return error;
    namespace rp = strix::ops::rope;
    rp::launch<rp::Round::bf16>({view.out, count, 1U, dim, dim, rotary_offset, rotary_pairs, cos, sin, positions, false}, stream);
    if (const auto error = hipGetLastError(); error != hipSuccess) return error;
    return strix::attn_core::cache_rows::store_rows({view.out, dim, view.first, 0U, count, {dim, 0U}, keys, failure}, stream);
}
