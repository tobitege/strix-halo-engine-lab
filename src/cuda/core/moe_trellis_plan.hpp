#pragma once
// Trellis MoE host plan: shape admission and the workspace layout. Host only (no CUDA types), so
// tests/cuda_core/moe_trellis_plan_tests.cpp digests exactly what moe_trellis.cu allocates and launches.
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strix::cuda::core::trellis_ops {
inline constexpr unsigned group_size=16;
// Largest expert count admitted: sizes the one-CTA prefix / compaction kernels (one thread per expert). A kernel
// decision of the shared core: a call carries its own descriptor's experts and top_k (Call::experts, Call::top_k),
// and a model binds this path from its engine adapter by checking its descriptor's moe.experts against plan::admits
// (bound today by the GLM producer, cuda/models/glm/producer/runtime.cu). Raising it is a kernel change.
inline constexpr unsigned expert_capacity=288;
static_assert(expert_capacity>0 && expert_capacity<=1024,"one CTA, one thread per expert");
// Expert groups with their own events (Profile, CutlassExecution): ceil(expert_capacity / group_size).
inline constexpr unsigned event_groups=(expert_capacity+group_size-1)/group_size;
}
namespace strix::cuda::core::trellis_ops::plan {
inline std::size_t align(std::size_t x) { return (x+255)&~std::size_t(255); }
inline bool shape(unsigned r,unsigned e,unsigned h,unsigned i) {
    return r>0 && r<=32768 && e>0 && e<=expert_capacity && h>0 && h<=16384 && i>0 && i<=16384 && h%128==0 && i%128==0;
}
// Routes per row: one expert (shared / dense) takes one unit route; a routed call takes its descriptor's top_k
// (ids / weights are [rows, top_k], unique per row), 1 <= top_k <= experts. Every top_k-sized quantity (map,
// activations, contributions, histogram / scatter entries, row-path count, merge slots) is this value.
inline bool routing(unsigned e,unsigned k) { return e==1 ? k==1 : k>=1 && k<=e; }
inline bool admits(unsigned r,unsigned e,unsigned h,unsigned i,unsigned k) { return shape(r,e,h,i) && routing(e,k); }
struct Layout {
    using U32=std::uint32_t; using U16=std::uint16_t;
    U32 *counts,*offsets,*cursor,*map,*tiles,*counter;
    U16 *qg,*qu,*qd,*ag,*au,*ad,*qg2,*qu2,*qd2;
    float *activation,*contribution;
    float *scratch_g,*scratch_u;
    void* problems;
    std::size_t size;
    Layout(void* base,unsigned r,unsigned e,unsigned h,unsigned i,unsigned routes,bool c1=false) {
        std::size_t o=0;
        auto take=[&](std::size_t n) { auto p=reinterpret_cast<unsigned char*>(base); auto a=o; o+=align(n); return p ? p+a : nullptr; };
        counts=(U32*)take(e*4); offsets=(U32*)take((e+1)*4); cursor=(U32*)take(e*4);
        map=(U32*)take(std::size_t(r)*routes*4); tiles=(U32*)take(17*4); counter=(U32*)take(4);
        std::size_t q=std::size_t(std::min(group_size,e))*h*i*2, n=std::size_t(r)*routes;
        qg=(U16*)take(q); qu=(U16*)take(q); qd=(U16*)take(q);
        ag=(U16*)take(n*h*2); au=(U16*)take(n*h*2); ad=(U16*)take(n*i*2);
        // The C1 (CUTLASS) path never reads `activation`: its transform runs with down=false only and
        // its down input is c1_down_transform over `ad`; only the legacy path keeps the buffer.
        activation=c1?nullptr:(float*)take(n*i*4); contribution=(float*)take(n*h*4);
        if(c1) {
            qg2=(U16*)take(q); qu2=(U16*)take(q); qd2=(U16*)take(q);
            scratch_g=(float*)take(n*std::max(h,i)*4); scratch_u=(float*)take(n*i*4);
            problems=take(32768);
        }
        size=o;
    }
};
}
