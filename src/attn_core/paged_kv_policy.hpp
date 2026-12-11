#pragma once

#include "attn_core/head_shape_members.hpp"
#include "strix/env_flags.hpp"
#include "strix/kv_storage.hpp"

#include <cstdio>

namespace strix::attn_core::paged_kv {

constexpr bool can_fuse_store(kv::Form form) {
    return form == kv::Form::int8_token || form == kv::Form::int4_g16 || form == kv::Form::nvfp4_g16_paged;
}

inline bool fused_store_enabled() {
    static const bool enabled = envcfg::flag("STRIX_PAGED_KV_FUSED_STORE", true, EnvFlagMatch::exact);
    return enabled;
}

inline constexpr bool hip_paged_4bit(kv::Form form) {
    return form == kv::Form::int4_g16 || form == kv::Form::nvfp4_g16_paged;
}

// The packed HIP per-head store (paged_prepared_kv.hpp store_hip_head128) is written for one wave32 that owns four
// adjacent columns per lane. Its compiled head widths are the descriptor members of head_members::HipPackedKvStore;
// the fused-visit admission, the fused-append dispatch, the prepared glue's paged store and the attention's
// fused-written admission all ask this one predicate.
inline constexpr unsigned kHipPackedStoreLanes = 32U, kHipPackedStoreLaneColumns = 4U;
static_assert(head_members::HipPackedKvStore::all([](head_members::HeadShape shape) {
                  return shape.dim == kHipPackedStoreLanes * kHipPackedStoreLaneColumns;
              }),
              "every packed HIP store member fills one wave32 at four columns per lane");
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr bool hip_packed_store(unsigned dim) { return head_members::HipPackedKvStore::contains_dim(dim); }

inline bool hip_paged_4bit_store_enabled() {
    static const bool enabled = envcfg::flag("STRIX_HIP_PAGED_4BIT_STORE", true, EnvFlagMatch::exact);
    return enabled;
}

inline bool hip_visit_store_enabled(kv::Form form, unsigned dim) {
    return (form == kv::Form::int8_token ||
            (hip_paged_4bit(form) && hip_packed_store(dim) && hip_paged_4bit_store_enabled())) &&
           fused_store_enabled();
}

// The per-head KV store of the prepared GQA glue (one wave32 per head, prepared_gqa_glue_hip.hpp store_paged_head):
// the fused visit-store forms, plus E4M3 group-32 rows, which the glue packs with the separate store's own pack
// (kv_pack::pack_head, the write pass of paged_kv::enqueue): same bytes, one launch fewer per visit. The E4M3 branch
// serves only the contiguous visit ring (TURBO STRIX_HIP_DECODE_FP8_RING); a paged E4M3 cache keeps its separate store.
inline bool hip_glue_store_enabled(kv::Form form, unsigned dim, bool contiguous_ring) {
    return hip_visit_store_enabled(form, dim) ||
           (contiguous_ring && form == kv::Form::e4m3_e8m0_g32 && hip_packed_store(dim) && fused_store_enabled());
}

template <kv::Form Form>
inline constexpr const char* hip_paged_receipt = Form == kv::Form::int8_token ? "strix-hip-paged-int8/v1" :
    Form == kv::Form::int4_g16 ? "strix-hip-paged-int4/v1" :
    Form == kv::Form::e4m3_e8m0_g32 ? "strix-hip-paged-fp8/v1" : "strix-hip-paged-nvfp4/v1";

enum class HipStore { validate_write, fused_append, fused_prepare };

template <kv::Form Form, HipStore Store>
inline void note_hip_store() {
    constexpr const char* kernel = Store == HipStore::fused_prepare ? "prepare" :
                                  Store == HipStore::fused_append ? "append" : "validate-write";
    static const int receipt = std::fprintf(stderr,
        "%s op=store kernel=%s store_launches=%u event=enqueue\n", hip_paged_receipt<Form>,
        kernel, Store == HipStore::fused_prepare ? 0U : Store == HipStore::fused_append ? 1U : 2U);
    static_cast<void>(receipt);
}

template <kv::Form Form>
inline void note_hip_visit_store() {
    static const int receipt = std::fprintf(stderr,
        "%s op=store scope=visit before=split-kv-batches event=enqueue\n", hip_paged_receipt<Form>);
    static_cast<void>(receipt);
}

} // namespace strix::attn_core::paged_kv
