# Targeted development builds

The Release presets build the named targets and their dependencies. Each uses Ninja
and looks for ccache on PATH. An existing `CMAKE_<LANG>_COMPILER_LAUNCHER` setting
takes precedence. With ccache absent, the presets use the configured compilers directly.
The presets leave the full test graph available for an explicit build.

| Preset | Targets |
|---|---|
| `dev-serve-host` | Row budgeting, cohort decode, passes, mixed prompts, lane speculation and fixed-KV cohort tests |
| `dev-inkling-cuda` | `strix-inkling2-mini-cuda`, `strix-serve` |
| `dev-inkling-hip` | `strix-inkling2-mini-hip`, `strix-serve` |
| `dev-glm-hip` | `strix-glm5-rank`, `strix-glm5-serve` |

```sh
cmake --preset dev-serve-host
cmake --build --preset dev-serve-host
ctest --preset dev-serve-host
```

For GLM pair, pass `-DSTRIX_GLM5_TRELLIS_DIR=/path/to/trellis` at configure time.
The directory needs `include/strix_trellis.h` and
`build-qualification-v03/libstrix_trellis.a`. The CUDA preset uses architecture 120
for generic kernels and the shared native NVFP4 image configuration. Override
`CMAKE_CUDA_ARCHITECTURES` or `STRIX_HIP_ARCHS` when targeting other devices.

The build presets use four jobs. Use `--parallel N` to set the concurrency for
another host. Keep each generator in its own build directory. To put the build
outputs on a Linux filesystem from a mounted WSL worktree, pass `-B` at configure
time and build by directory.

```sh
cmake --preset dev-inkling-cuda -B /tmp/strix-inkling-cuda
cmake --build /tmp/strix-inkling-cuda --parallel 4 --target strix-inkling2-mini-cuda strix-serve
```

## Compile timing

Use a fresh build directory per arm. Set the same target list, device architectures,
compilers, optimization and job count in each arm. The launcher records wall time per
object, Clang source traces and nvcc phase timings. Time the entire build separately
to include scheduling, archiving and linking.

```sh
CXX=clang++ cmake --preset dev-serve-host -B /tmp/strix-profile-host \
  -DSTRIX_USE_CCACHE=OFF -DSTRIX_PROFILE_COMPILES=ON
time cmake --build /tmp/strix-profile-host --parallel 4 --target strix-cohort-passes-tests
python3 tools/build/compile_profile.py report /tmp/strix-profile-host/compile-profile
```

For nvcc, substitute the CUDA preset and the target to measure. Profiling needs
Python 3.9 or later and accepts Makefiles as well as Ninja on POSIX. Clear explicit
compiler launchers in the profiling environment. Clang header durations include
their nested includes, so summing the ranked header durations double-counts time.
Measure ccache separately on an uninstrumented build and check its actual hits
with `ccache --show-stats`.

`STRIX_SERVE_HOST_PCH=ON` is an opt-in for uncached host builds. It precompiles
standard C++ headers for `strix_serve`. Use a separate directory with
`STRIX_USE_CCACHE=OFF` for this measurement.
