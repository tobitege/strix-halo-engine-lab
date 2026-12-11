#include <hip/hip_runtime.h>

#include "strix/hip_check.hpp"
#include "strix/hip_generation_output.hpp"
#include "strix/spec/mtp/hip_mtp_device_accept.hpp"

#include <array>
#include <cstdio>
#include <memory>
#include <stdexcept>

namespace {
using strix::hip_check;

struct Streams {
    hipStream_t producer = nullptr, consumer = nullptr;
    ~Streams() {
        if (consumer) (void)hipStreamDestroy(consumer);
        if (producer) (void)hipStreamDestroy(producer);
    }
};
struct MappedRows {
    std::array<strix::HipGreedyRowsReply, 4> replies;
    strix::GdnRowSpanControl gdn;
};
struct Readback {
    std::uint64_t position;
    std::uint32_t token;
    bool valid;
};

__global__ void read_continuation(strix::spec::MtpContinuationRead next, std::uint64_t position, Readback* result) {
    if (strix::spec::mtp_continuation_matches(next, position))
        *result = {next.packet->predictor_position, next.packet->plan.next_input, true};
    else
        *result = {};
}

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
} // namespace

int main() {
    try {
        int count = 0;
        if (hipGetDeviceCount(&count) != hipSuccess || count == 0) return 77;
        Streams streams;
        hip_check(hipStreamCreateWithFlags(&streams.producer,hipStreamNonBlocking),"continuation producer stream");
        hip_check(hipStreamCreateWithFlags(&streams.consumer,hipStreamNonBlocking),"continuation consumer stream");
        void* observed = nullptr;
        hip_check(hipMalloc(&observed,sizeof(Readback)),"continuation device readback");
        const auto free_device = [](void* p) { (void)hipFree(p); };
        const std::unique_ptr<void,decltype(free_device)> device_readback(observed,free_device);
        struct HostFree { void operator()(MappedRows* p) const noexcept { (void)hipHostFree(p); } };
        std::array<std::unique_ptr<MappedRows,HostFree>,2> rows;
        std::array<const MappedRows*,2> mapped{};
        for (std::size_t slot = 0; slot < rows.size(); ++slot) {
            void* allocation = nullptr;
            hip_check(hipHostMalloc(&allocation,sizeof(MappedRows),hipHostMallocMapped | hipHostMallocCoherent),
                "continuation mapped verification rows");
            rows[slot].reset(static_cast<MappedRows*>(allocation));
            void* device_rows = nullptr;
            hip_check(hipHostGetDevicePointer(&device_rows,allocation,0),"continuation device verification rows");
            mapped[slot] = static_cast<const MappedRows*>(device_rows);
        }

        const std::array<std::uint32_t,3> drafts{4U,5U,6U};
        void* resident = nullptr;
        hip_check(hipMalloc(&resident,sizeof(drafts)),"continuation resident draft words");
        const std::unique_ptr<void,decltype(free_device)> device_drafts(resident,free_device);
        hip_check(hipMemcpy(resident,drafts.data(),sizeof(drafts),hipMemcpyHostToDevice),"upload continuation draft words");
        constexpr std::uint64_t start = (1ULL<<32U)+17U;
        std::array slots{std::make_shared<strix::HipMtpDeviceAccept>(),std::make_shared<strix::HipMtpDeviceAccept>()};
        const auto enqueue = [&](std::size_t slot, std::uint64_t epoch, std::uint64_t position,
                                 std::array<strix::HipGreedyRowsReply,4> replies, std::uint32_t bank,
                                 std::span<const std::uint32_t> stops = {}) {
            *rows[slot] = {replies,{2U,bank}};
            if (slot == 1U) {
                slots[slot]->enqueue_resident(rows[slot]->replies.data(),&mapped[slot]->gdn,streams.producer,
                    position,3U,static_cast<const std::uint32_t*>(resident),static_cast<std::uint32_t>(drafts.size()),
                    4U,5U,stops,epoch);
            } else {
                slots[slot]->enqueue(rows[slot]->replies.data(),&mapped[slot]->gdn,streams.producer,
                    position,3U,drafts,4U,5U,stops,epoch);
            }
        };
        enqueue(0U,UINT64_MAX,start,{{{4U,0U},{9U,0U},{6U,0U},{1U,0U}}},0U);
        enqueue(1U,1U,start+2U,{{{4U,0U},{5U,0U},{6U,0U},{2U,0U}}},1U);
        auto a=slots[0]->continuation({{start+2U,9U,1U,{2U,1U},false},UINT64_MAX,start+1U},2U,true);
        const auto read = [&](const strix::HipMtpDeviceSeed& seed) {
            require(static_cast<bool>(seed.packet),"continuation packet was not authorized");
            seed.feedback->wait_for_packet(streams.consumer);
            hipLaunchKernelGGL(read_continuation,dim3(1),dim3(1),0,streams.consumer,seed.continuation(),
                seed.position-1U,static_cast<Readback*>(observed));
            hip_check(hipGetLastError(),"consume continuation");
            hip_check(hipStreamSynchronize(streams.consumer),"complete continuation consumer");
            Readback host{};
            hip_check(hipMemcpy(&host,observed,sizeof(host),hipMemcpyDeviceToHost),"read continuation consumer");
            require(host.valid && host.position==seed.position-1U && host.token==seed.token,"wrong continuation input");
        };
        // The producer event is sufficient to launch a consumer before either D2H is collected.
        read(a);
        a.collect_feedback();
        a={};
        require(slots[0]->ready_for_reuse(),"first slot did not retire");

        // Reuse the retired slot while the other epoch is still awaiting collection.
        const std::uint32_t stop=2U;
        enqueue(0U,2U,start+6U,{{{2U,0U},{5U,0U},{6U,0U},{7U,0U}}},0U,{&stop,1U});
        const auto b=slots[1]->continuation({{start+6U,2U,3U,{4U,0U},false},1U,start+5U},4U,true);
        read(b);
        b.collect_feedback();
        const auto terminal=slots[0]->continuation({{start+7U,2U,0U,{1U,1U},true},2U,start+6U},0U,true);
        require(!terminal.packet,"cancelled terminal epoch was published");
        terminal.collect_feedback();
        std::puts("MTP continuation: two slots, delayed collection and terminal cancellation PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what());
        return 1;
    }
}
