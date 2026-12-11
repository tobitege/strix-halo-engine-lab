# Opt-in Ninja job pools. Nothing changes unless one of the two cache values below is set: with both empty no pool
# is declared, no target property is written and the generated build is the one it was.
#
#   STRIX_HIP_COMPILE_JOBS=N   at most N compiles at a time in the heavy device targets listed below (the large HIP /
#                              CUDA launcher and model translation units; one of them can take several GiB), so
#                              `ninja -j$(nproc)` stays inside the host's memory while every other target keeps -j.
#   STRIX_LINK_JOBS=N          at most N links at a time, for every target.
#
# Pools change scheduling only: compile and link commands are identical (`ninja -t commands`), so objects, binaries
# and compiler caches are unaffected. Ninja generators only; other generators ignore pools (CMake's own rule).
# CMake assigns a compile pool per target, not per source: a heavy target is listed whole.
set(STRIX_HIP_COMPILE_JOBS "" CACHE STRING "Ninja: concurrent compiles in the heavy HIP/CUDA targets (empty = no limit)")
set(STRIX_LINK_JOBS "" CACHE STRING "Ninja: concurrent links (empty = no limit)")
set(STRIX_HIP_COMPILE_POOL_TARGETS "" CACHE STRING
    "Extra targets (semicolon list) whose compiles run in the STRIX_HIP_COMPILE_JOBS pool")

foreach(_strix_pool_var STRIX_HIP_COMPILE_JOBS STRIX_LINK_JOBS)
    if(NOT "${${_strix_pool_var}}" STREQUAL "" AND NOT "${${_strix_pool_var}}" MATCHES "^[1-9][0-9]*$")
        message(FATAL_ERROR "${_strix_pool_var} must be a positive integer or empty, got '${${_strix_pool_var}}'")
    endif()
endforeach()
if((NOT "${STRIX_HIP_COMPILE_JOBS}" STREQUAL "" OR NOT "${STRIX_LINK_JOBS}" STREQUAL "")
   AND NOT CMAKE_GENERATOR MATCHES "Ninja")
    message(STATUS "Job pools: ${CMAKE_GENERATOR} ignores STRIX_HIP_COMPILE_JOBS / STRIX_LINK_JOBS (Ninja only)")
endif()

if(NOT "${STRIX_LINK_JOBS}" STREQUAL "")
    set_property(GLOBAL APPEND PROPERTY JOB_POOLS strix_link=${STRIX_LINK_JOBS})
    set(CMAKE_JOB_POOL_LINK strix_link)
endif()
if(NOT "${STRIX_HIP_COMPILE_JOBS}" STREQUAL "")
    set_property(GLOBAL APPEND PROPERTY JOB_POOLS strix_hip_compile=${STRIX_HIP_COMPILE_JOBS})
endif()

# Puts every compile of the named targets in the heavy pool. No-op when the pool is off or a target is not part
# of this configuration, so a module may call it next to the target it defines.
function(strix_heavy_compile_targets)
    if("${STRIX_HIP_COMPILE_JOBS}" STREQUAL "")
        return()
    endif()
    foreach(_target IN LISTS ARGN)
        if(TARGET ${_target})
            get_target_property(_aliased ${_target} ALIASED_TARGET)
            get_target_property(_imported ${_target} IMPORTED)
            if(NOT _aliased AND NOT _imported)
                set_property(TARGET ${_target} PROPERTY JOB_POOL_COMPILE strix_hip_compile)
            endif()
        endif()
    endforeach()
endfunction()

# The heavy list, applied once every target exists (also in the configurations that return early). By expanded
# size: the HIP runtime launchers, the Qwen decoder's qualification runner, the Inkling2 mini device and resident
# instantiations, the ERNIE and HY4 device sessions. The Qwen decoder main (strix_qwen_hip_decode) is created by a
# later deferred call and joins the pool there (cmake/StrixQwenServe.cmake).
function(strix_apply_heavy_compile_pool)
    strix_heavy_compile_targets(
        strix_hip_runtime strix-hip-mtp-model-qualification
        strix-inkling2-mini-hip strix-inkling2-mini-pair strix-inkling2-mini-cuda
        strix_inkling2_mini_serve_device strix_inkling2_resident_hip strix_inkling2_resident_cuda
        strix_ernie_hip_session strix_hy4_hip
        ${STRIX_HIP_COMPILE_POOL_TARGETS})
endfunction()
cmake_language(DEFER CALL strix_apply_heavy_compile_pool)
