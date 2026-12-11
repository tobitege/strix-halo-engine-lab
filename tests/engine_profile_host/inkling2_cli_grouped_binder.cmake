# Inkling 2 command line: generation and the gate bind the HIP grouped MoE through ONE shared binder
# (bind_cli_hip_grouped_moe, the same switch + pretile resolver as strix-serve), never through a local copy.
file(READ "${STRIX_ROOT}/apps/inkling2_mini_gpu_main.hpp" text)
string(REGEX MATCHALL "bind_cli_hip_grouped_moe[(]" binds "${text}")
list(LENGTH binds n_binds)
string(REGEX MATCHALL "resolve_hip_grouped_switch[(]" switches "${text}")
list(LENGTH switches n_switches)
string(REGEX MATCHALL "set_wide_expert_batch_decode[(]" images "${text}")
list(LENGTH images n_images)
# Image binds: the binder's grouped bind, its TURBO FP16 trait rebind, the resident route's grouped image (CUDA fixed
# grouped MoE and the shared resolver's row-width bind) and the decode-step plan's grouped image.
string(FIND "${text}" "cli::cli_grouped_moe_request(options.tier, hip_moe_fp16, loaded->scope.device_class," generation)
if(NOT n_binds EQUAL 3 OR NOT n_switches EQUAL 1 OR NOT n_images EQUAL 4 OR generation EQUAL -1)
    message(FATAL_ERROR "inkling2 CLI grouped MoE binder is not shared: binder sites ${n_binds} (want definition + "
        "gate + generation = 3), switch resolutions ${n_switches} (want 1), image binds ${n_images} (want grouped + FP16 trait + resident route + decode step = 4), "
        "generation request found=${generation}")
endif()
message(STATUS "inkling2 CLI grouped MoE: one shared binder for generation and the gate")
