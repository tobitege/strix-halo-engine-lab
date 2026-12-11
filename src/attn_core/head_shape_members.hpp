#pragma once
// Compiled head-shape members of the shared attention specialisations whose kernel bodies (register tiles, lane
// layouts, measured schedules) are written for one head shape. The members are kernel decisions of the shared core;
// a model binds a path from its engine adapter by checking its own descriptor shape (models/*.toml ->
// include/strix/model_data/*.hpp) against the set, and passes its runtime dims to the same set at plan time. The
// admission gate and the dispatch of a path both ask that set (contains / contains_dim), so they cannot disagree.
// A model whose shape is in a list takes the compiled body; any other shape is refused by the set and keeps its
// generic path. Adding a member is a kernel decision: the body's own static checks name the geometry it needs.
// Host and device; no SDK include.
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_HEAD_MEMBERS_HD __host__ __device__
#else
#define STRIX_HEAD_MEMBERS_HD
#endif

namespace strix::attn_core::head_members {

// D = head dimension, G = query heads per KV head.
struct HeadShape {
    unsigned dim = 0U;
    unsigned group = 0U;
};

template <HeadShape... Members>
struct ShapeSet {
    static_assert(sizeof...(Members) > 0U, "a compiled path has at least one member");
    STRIX_HEAD_MEMBERS_HD static constexpr bool contains(unsigned dim, unsigned group) {
        return ((dim == Members.dim && group == Members.group) || ...);
    }
    STRIX_HEAD_MEMBERS_HD static constexpr bool contains_dim(unsigned dim) { return ((dim == Members.dim) || ...); }
    // Every member satisfies a body's geometry check.
    template <class Check>
    static constexpr bool all(Check check) { return (check(Members) && ...); }
};

// Prepared GQA attention, D128 G3 (bound by the Inkling2 Mini program, src/inkling2/inkling2_mini_config.hpp).
inline constexpr HeadShape kPreparedD128G3{128U, 3U};
// Grouped split-K decode, D512 G4 (bound by the Gemma 4 engine global layers,
// src/gemma4/kernels/attention_fast_decode.hip).
inline constexpr HeadShape kSplitD512G4{512U, 4U};
// Indexed QSA attention, D256 G12 (taken by the Qwen QSA attention, src/hip_indexed_attention_launcher.hip, admitted
// per call by its head dim).
inline constexpr HeadShape kQsaD256G12{256U, 12U};

// dense_flash_prefill.hpp DenseSingleQuerySplit: single-query accumulator of the linear BF16 decode (D and G).
using SingleQueryAccumulator = ShapeSet<kPreparedD128G3>;
// hip_decode_wmma.hpp wmma_supported: BQ16/BQ32 WMMA decode of prepared rows (D).
using HipDecodeWmma = ShapeSet<kPreparedD128G3>;
// paged_kv_policy.hpp hip_packed_store: per-head packed HIP store of the paged prepared KV, its fused glue and the
// fused-written attention admission (D).
using HipPackedKvStore = ShapeSet<kPreparedD128G3>;
// grouped_split_decode.hpp split_kernel: grouped split-K decode body (D and G).
using GroupedSplitDecode = ShapeSet<kSplitD512G4>;
// indexed_key_walk.hpp long_key_walk: long-context indexed key walk with lookahead (D).
using LongKeyWalk = ShapeSet<kQsaD256G12>;

} // namespace strix::attn_core::head_members

#undef STRIX_HEAD_MEMBERS_HD
