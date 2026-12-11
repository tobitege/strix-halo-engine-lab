// Instantiates the Inkling 2 Mini spec walk (hip_inkling2_walk.hpp) on the HIP resident backend, so the production
// call mirror compiles with the forward's flags in every HIP build that has the resident forward.
// The decoder and backend definitions are the resident library's (inkling2_mini_resident_instantiations.hip).
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "inkling2/inkling2_mini_resident_model.hpp"
#include "exec/hip_inkling2_walk.hpp"

template class strix::exec::Inkling2Walk<strix::inkling2::MiniForwardBackend>;
