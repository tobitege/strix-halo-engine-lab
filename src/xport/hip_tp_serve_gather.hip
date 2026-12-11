#include "strix/serve/hip_tp_gather.hpp"

#include "tp_gather_hip.hpp"

#include <utility>

namespace strix::serve {

struct HipTpGather::Impl : xport::tp_gather::HipPairGather {
    using HipPairGather::HipPairGather;
};

HipTpGather::HipTpGather(dist::OpenedTransport opened, std::uint32_t rank, std::size_t capacity, void* stream,
                         bool channel_requested)
    : impl_(std::make_unique<Impl>(std::move(opened), rank, capacity, static_cast<hipStream_t>(stream),
                                   channel_requested)) {}

HipTpGather::~HipTpGather() = default;

pair::GatherFn HipTpGather::callback() noexcept {
    return {&impl_->link(), &Impl::Link::fn};
}

dist::Transport& HipTpGather::host_transport() { return impl_->host_transport(); }
double HipTpGather::agree_max(double value) { return impl_->agree_max(value); }
void HipTpGather::finish() { impl_->finish(); }

}  // namespace strix::serve
