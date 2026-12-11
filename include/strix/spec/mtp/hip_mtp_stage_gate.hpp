#pragma once
#include <cstdint>
// Stage gate of an armed MTP draft chain. The draft head's argmax stores the cut depth (plus one) in a
// device word; every later kernel of the chain's draft steps receives that word as `halt` and returns at
// entry, before any load, once it is non-zero. Stream order publishes the store to the later launches, so
// the word is constant for the whole grid of any gated launch (the exit is uniform: no partial outputs,
// no completion counters touched). nullptr = ungated (replay, teacher rows, unarmed chains).
// The argument is a kernel parameter, so the test is a scalar load and a scalar branch.
namespace strix {
#if defined(__HIPCC__) || defined(__CUDACC__)
__device__ __forceinline__ bool mtp_stage_halted(const std::uint32_t* halt) {return halt && *halt;}
// Batched draft rows: the launch exits only when every row's chain has cut (a live row needs the grid).
template<class Halts>
__device__ __forceinline__ bool mtp_stage_rows_halted(const Halts& halt,std::uint32_t rows) {
    for(std::uint32_t r=0;r<rows;++r) if(!mtp_stage_halted(halt[r])) return false;
    return true;
}
#endif
} // namespace strix
