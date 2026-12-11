#pragma once

#include "strix/exec/width_graph_lru.hpp"
#include "strix/serve/forward_graphs.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)
namespace strix::exec {

template <class Key, std::size_t Capacity>
using KeyedWidthGraphs = serve::ForwardGraphs<Key, Capacity>;

}  // namespace strix::exec
#endif
