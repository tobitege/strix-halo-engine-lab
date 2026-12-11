# ctest -P script of strix-hip-rot-lut-pack-bench-synthetic: the bench writes its synthetic pack into a directory that
# must not exist, so a directory left by an earlier run is removed first. The bench's exit code is the test's (77 = no
# HIP device).
foreach(var BENCH DIR)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "RotLutPackSynthetic: -D${var}=<value> is required")
    endif()
endforeach()
file(REMOVE_RECURSE "${DIR}")
execute_process(COMMAND "${BENCH}" --synthetic "${DIR}" RESULT_VARIABLE rc)
file(REMOVE_RECURSE "${DIR}")
if(rc EQUAL 77)
    # cmake -P cannot return 77; the SKIP line is the bench's.
    message(STATUS "SKIP no HIP device")
elseif(NOT rc EQUAL 0)
    message(FATAL_ERROR "FAIL strix-hip-rot-lut-pack-bench --synthetic exited ${rc}")
endif()
