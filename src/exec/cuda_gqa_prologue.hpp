#pragma once

#include "cuda/core/prepared_gqa_glue.cuh"
#include "strix/device/runtime.hpp"
#include "strix/exec/compiler.hpp"

#include <cstring>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace strix::exec::cuda_decode {

[[nodiscard]] constexpr PdlLeaf prepared_gqa_prologue_pdl_leaf(bool programmatic) noexcept {
    return programmatic ? PdlLeaf{PdlWait::before_step_io, PdlOptOut::none}
                        : PdlLeaf{PdlWait::absent, PdlOptOut::kernel_without_wait};
}

// One native leaf over the same producer used by resident grouped attention.
// A scalar recipe captures the position pointer, never the position value.
template <class Shape>
[[nodiscard]] KernelBinding bind_prepared_gqa_prologue(const attn_core::PreparedGqaGlueArgs& glue,
                                                       attn_core::PreparedGqaGroup group, bool write_cache) {
    struct Args {
        attn_core::PreparedGqaGlueArgs glue;
        attn_core::PreparedGqaGroup group;
        bool write_cache;
    };
    static_assert(std::is_trivially_copyable_v<Args>);
    const Args args{glue, group, write_cache};
    KernelBinding out;
    out.identity = "cuda-prepared-gqa-prologue-r1-v1";
    out.grid = device::decode_geometry::row_groups(attn_core::PreparedGqaGluePlan<Shape>::kBlocks, 1U);
    out.predicted.launches = 1U;
    // The body (prepared_gqa_cuda_glue) waits on the grid dependency before any global access and has no early
    // trigger, so a programmatic edge is safe as consumer and as producer. Opt-in until the program receipt.
    out.pdl = prepared_gqa_prologue_pdl_leaf(
        attn_core::prepared_gqa_prologue_lever(attn_core::PreparedGqaPrologueLever::program_pdl));
    const auto bytes = std::as_bytes(std::span(&args, 1U));
    out.args.assign(bytes.begin(), bytes.end());
    out.fn = [](std::span<const std::byte> payload, const Grid&, void* stream) {
        if (payload.size() != sizeof(Args)) throw std::invalid_argument("invalid CUDA GQA prologue arguments");
        Args bound{};
        std::memcpy(&bound, payload.data(), sizeof(bound));
        device::native::check(cuda_core::enqueue_prepared_gqa_glue<Shape>(bound.glue, 1U,
            {&bound.group, 1U}, nullptr, bound.write_cache, {}, static_cast<cudaStream_t>(stream)),
            "enqueue CUDA GQA prologue");
    };
    return out;
}

template <class Shape>
std::optional<KernelBinding> try_bind_prepared_gqa_prologue(const attn_core::PreparedGqaGlueArgs& glue,
    unsigned rows, std::span<const attn_core::PreparedGqaGroup> groups, const attn_core::PreparedGqaStepLanes* lanes,
    attn_core::PreparedKvWrite* write) {
    if (!attn_core::prepared_gqa_prologue_enabled() || rows != 1U || groups.size() != 1U || lanes)
        return std::nullopt;
    auto group = groups.front();
    group.cache = {glue.kv};
    const bool store = write && bool(group.cache);
    auto binding = bind_prepared_gqa_prologue<Shape>(glue, group, store);
    if (write) {
        write->written = store;
        write->prologue_prepared = true;
    }
    return binding;
}

}  // namespace strix::exec::cuda_decode
