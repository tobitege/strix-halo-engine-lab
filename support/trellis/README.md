# Trellis WMMA tile override

Apply `wmma-tile-override.patch` to the Trellis v0.3 RC6 source used by the
HIP engines, and copy the engine's `src/core/trellis_wmma_tile.hpp` alongside
`src/wmma_tiled.hip` in that tree. The patch preimage is `wmma_tiled.hip` blob
`b026b3c2972072c91d7edff7a674d0b09c6da048`. Use `git apply --check` before
applying to a separate copy of the dependency source.

Rebuild `libstrix_trellis.a` and point `STRIX_MINIMAX_TRELLIS_DIR` and
`STRIX_GLM5_TRELLIS_DIR` to the tree that contains the matching header and the
rebuilt `build-qualification-v03/libstrix_trellis.a`.

The two C symbols are built with the ordinary WMMA launcher. The setter
returns the preceding submission-thread override. Passing `-1` restores
library selection. The getter returns the configuration used by a successful
WMMA submission or `-1` when the scope has no such launch. An explicit tile
argument to the existing Trellis launcher retains priority. The launcher
uses its existing split count, accumulation, and epilogue policy.
