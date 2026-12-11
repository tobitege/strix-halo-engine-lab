// HIP executor of compiled stage programs: eager, serial, legacy descriptor layout (executor_hip.hpp).
// Mirrors the eager path of CudaExecutor (executor_cuda.cu: stage_input, validate_program, launch_bound, retire).
#include "executor_hip.hpp"

#include "strix/hip_check.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace strix::exec {
namespace {

using session::StepReplayBlock;
constexpr auto max_rows = session::step_replay_max_rows;

void check(hipError_t e, const char* what) { hip_check_prefixed("hip spec executor: ", e, what); }

template <class Args>
Args read_args(const Program& program, const BoundLaunch& launch) {
    Args args{};
    std::memcpy(&args, program.args.data() + launch.args_offset, sizeof(args));
    return args;
}

HipNodeKind node_kind(const HipProgramBinding& binding, std::size_t index) {
    return binding.nodes.empty() ? HipNodeKind::kernel : binding.nodes[index].kind;
}

void validate_program(const Program& program, const HipProgramBinding& binding) {
    if (program.launches.empty() || (!binding.nodes.empty() && binding.nodes.size() != program.launches.size()))
        throw std::invalid_argument("invalid HIP node count");
    if (binding.readback != CudaReadback::executor) throw std::invalid_argument("HIP executor reads back itself");
    if (program.key.rows == 0 || program.key.rows > max_rows || program.descriptor.rows != program.key.rows)
        throw std::invalid_argument("invalid HIP step dimensions");
    for (std::size_t i = 0; i < program.launches.size(); ++i) {
        const auto& launch = program.launches[i];
        if (launch.args_offset > program.args.size() || launch.args_bytes > program.args.size() - launch.args_offset)
            throw std::invalid_argument("invalid HIP program launch binding");
        switch (node_kind(binding, i)) {
        case HipNodeKind::kernel:
            if (!launch.fn) throw std::invalid_argument("missing HIP kernel thunk: " + launch.identity);
            break;
        case HipNodeKind::memset: {
            if (launch.fn || launch.args_bytes != sizeof(HipMemsetArgs)) throw std::invalid_argument("invalid HIP memset");
            const auto args = read_args<HipMemsetArgs>(program, launch);
            if (!args.destination || args.bytes == 0) throw std::invalid_argument("invalid HIP memset range");
            break;
        }
        case HipNodeKind::copy_d2d: {
            if (launch.fn || launch.args_bytes != sizeof(HipCopyArgs)) throw std::invalid_argument("invalid HIP copy");
            const auto args = read_args<HipCopyArgs>(program, launch);
            if (!args.destination || !args.source || args.bytes == 0) throw std::invalid_argument("invalid HIP copy range");
            break;
        }
        case HipNodeKind::copy_d2h_pinned:
            throw std::invalid_argument("HIP executor reads back itself: no D2H nodes");
        }
    }
}

void launch_bound(const Program& program, std::size_t index, HipNodeKind kind, hipStream_t stream) {
    const auto& launch = program.launches[index];
    switch (kind) {
    case HipNodeKind::kernel:
        launch.fn(std::span(program.args).subspan(launch.args_offset, launch.args_bytes), launch.grid, stream);
        check(hipGetLastError(), "enqueue bound launch");
        break;
    case HipNodeKind::copy_d2d: {
        const auto args = read_args<HipCopyArgs>(program, launch);
        check(hipMemcpyAsync(args.destination, args.source, args.bytes, hipMemcpyDeviceToDevice, stream), "copy");
        break;
    }
    case HipNodeKind::memset: {
        const auto args = read_args<HipMemsetArgs>(program, launch);
        check(hipMemsetAsync(args.destination, args.value, args.bytes, stream), "memset");
        break;
    }
    case HipNodeKind::copy_d2h_pinned: break;
    }
}

struct Staging {
    StepReplayBlock input;
    HipStepOut output[max_rows];
};

} // namespace

struct HipExecutor::Impl {
    hipStream_t stream = nullptr;
    bool owns_stream = false;
    StepReplayBlock* descriptor = nullptr;
    HipStepOut* output = nullptr;
    Staging* staging = nullptr;
    hipEvent_t done = nullptr;
    std::uint64_t serial = 0, pending = 0;
    std::uint32_t rows = 0;

    explicit Impl(void* external) : stream(static_cast<hipStream_t>(external)) {
        if (!stream) {
            check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "create stream");
            owns_stream = true;
        }
        check(hipMalloc(reinterpret_cast<void**>(&descriptor), sizeof(StepReplayBlock)), "allocate descriptor");
        check(hipMalloc(reinterpret_cast<void**>(&output), sizeof(HipStepOut) * max_rows), "allocate output");
        check(hipHostMalloc(reinterpret_cast<void**>(&staging), sizeof(Staging), hipHostMallocDefault), "allocate staging");
        std::construct_at(staging);
        check(hipEventCreateWithFlags(&done, hipEventDisableTiming), "create ticket event");
    }

    ~Impl() {
        if (stream) (void)hipStreamSynchronize(stream);
        if (done) (void)hipEventDestroy(done);
        if (staging) (void)hipHostFree(staging);
        if (output) (void)hipFree(output);
        if (descriptor) (void)hipFree(descriptor);
        if (owns_stream && stream) (void)hipStreamDestroy(stream);
    }

    HipTicket submit(const Program& program, const HipStepIn& input, const HipProgramBinding& binding) {
        if (pending) throw std::logic_error("HIP executor: retire the previous ticket first");
        validate_program(program, binding);
        if (input.rows.size() > program.key.rows) throw std::invalid_argument("invalid HIP step row count");
        auto& block = staging->input;
        block = {};
        block.header.rows = program.key.rows;
        block.header.step = input.step;
        block.header.sampling_policy = input.sampling_policy;
        for (std::size_t i = 0; i < input.rows.size(); ++i) {
            block.rows[i] = input.rows[i];
            if (input.rows[i].flags & session::step_replay_valid) block.header.valid_mask |= std::uint32_t{1} << i;
        }
        check(hipMemcpyAsync(descriptor, &block, sizeof(block), hipMemcpyHostToDevice, stream), "upload descriptor");
        for (std::size_t i = 0; i < program.launches.size(); ++i) launch_bound(program, i, node_kind(binding, i), stream);
        rows = program.key.rows;
        check(hipMemcpyAsync(staging->output, output, sizeof(HipStepOut) * rows, hipMemcpyDeviceToHost, stream),
              "read back picks");
        check(hipEventRecord(done, stream), "record ticket");
        pending = ++serial;
        return {pending};
    }

    void retire(HipTicket ticket, std::span<HipStepOut> out) {
        if (!pending || ticket.serial != pending) throw std::invalid_argument("unknown HIP ticket");
        if (out.size() != rows) throw std::invalid_argument("HIP ticket result span must hold the program rows");
        std::copy_n(staging->output, rows, out.begin());
        pending = 0;
    }
};

HipExecutor::HipExecutor(void* stream) : impl_(std::make_unique<Impl>(stream)) {}
HipExecutor::~HipExecutor() = default;

session::StepReplayBlock* HipExecutor::descriptor() const noexcept { return impl_->descriptor; }
HipStepOut* HipExecutor::output() const noexcept { return impl_->output; }
void* HipExecutor::stream() const noexcept { return impl_->stream; }

HipTicket HipExecutor::submit(const Program& program, const HipStepIn& input, const HipProgramBinding& binding) {
    return impl_->submit(program, input, binding);
}

bool HipExecutor::poll(HipTicket ticket, std::span<HipStepOut> out) {
    const auto status = hipEventQuery(impl_->done);
    if (status == hipErrorNotReady) return false;
    check(status, "poll ticket");
    impl_->retire(ticket, out);
    return true;
}

void HipExecutor::wait(HipTicket ticket, std::span<HipStepOut> out) {
    check(hipEventSynchronize(impl_->done), "wait ticket");
    impl_->retire(ticket, out);
}

std::vector<std::uint32_t> hip_greedy_decode(HipExecutor& executor, const Program& step, std::uint32_t token,
                                             std::uint32_t position, std::uint32_t steps,
                                             const HipProgramBinding& binding, const HipStepHook& on_step,
                                             const HipStepPicker& pick) {
    if (step.key.rows != 1) throw std::invalid_argument("HIP greedy decode runs one row");
    std::vector<std::uint32_t> picks;
    picks.reserve(steps);
    for (std::uint32_t i = 0; i < steps; ++i) {
        session::StepReplayRow row{};
        row.input = {position + i, token};
        row.flags = session::step_replay_valid;
        const HipStepIn input{std::span(&row, 1), 0U, i, 0U};
        if (on_step) on_step(token, position + i);
        const Program& program = pick ? pick(position + i) : step;
        if (program.key.rows != 1) throw std::invalid_argument("HIP greedy decode runs one row");
        HipStepOut out{};
        executor.wait(executor.submit(program, input, binding), std::span(&out, 1));
        if (out.status != 0U) break;
        picks.push_back(out.id);
        token = out.id;
    }
    return picks;
}

} // namespace strix::exec
