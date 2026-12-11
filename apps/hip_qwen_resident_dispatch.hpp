#pragma once

#include "qwen_pair_transport.hpp"
#include "strix/dispatch_resources.hpp"
#include "strix/hip_check.hpp"

namespace strix::qwen_resident {

// A whole-layer cut in the ordinary one-row launcher sequence. The first mix
// on rank 1 reads exactly the expanded hidden row written by the preceding
// layer on rank 0. Transfer the native bytes before the mix runs.
class SerialStage final : public EagerExecutionDispatcher {
public:
    SerialStage(unsigned rank, std::uint32_t cut, std::size_t row_bytes,
                EagerExecutionDispatcher& next, qwen_pp::PairTransport& wire)
        : rank_(rank), cut_(cut), next_(next), wire_(wire), row_(row_bytes) {}

    void dispatch_kernel(const ExecutionDispatchContext& ctx) override {
        if (ctx.layer == cut_ && ctx.op == SerialOp::attn_hyper_mix) {
            if (ctx.reads.size() != 1 || ctx.reads.front().buffer.buffer_class != ExecutionBufferClass::expanded_hidden)
                throw std::logic_error("resident pair cut lacks its expanded hidden input");
            const auto buffer = resolve_dispatch_read(ctx, 0);
            if (buffer.bytes != row_.size()) throw std::logic_error("resident pair decode seam size differs from the plan");
            if (rank_ == 0) {
                hip_check(hipDeviceSynchronize(), "resident pair decode seam fence");
                hip_check(hipMemcpy(row_.data(), reinterpret_cast<const void*>(buffer.address), row_.size(),
                                    hipMemcpyDeviceToHost), "resident pair decode seam read");
                wire_.send(row_);
            } else {
                wire_.receive(row_);
                hip_check(hipMemcpy(reinterpret_cast<void*>(buffer.address), row_.data(), row_.size(),
                                    hipMemcpyHostToDevice), "resident pair decode seam install");
                hip_check(hipDeviceSynchronize(), "resident pair decode seam ready");
            }
        }
        const bool terminal = ctx.op == SerialOp::final_hyper_mix || ctx.op == SerialOp::lm_head;
        if ((ctx.layer ? *ctx.layer >= cut_ : terminal) == (rank_ == 1)) next_.dispatch_kernel(ctx);
    }

    void dispatch_runtime_step(const ExecutionDispatchContext& ctx) override {
        // Each rank's attention launchers read the local position word.
        if (ctx.op != SerialOp::position_prepare) throw std::logic_error("unbound resident pair runtime step");
        next_.dispatch_runtime_step(ctx);
    }

private:
    unsigned rank_;
    std::uint32_t cut_;
    EagerExecutionDispatcher& next_;
    qwen_pp::PairTransport& wire_;
    std::vector<std::byte> row_;
};

} // namespace strix::qwen_resident
