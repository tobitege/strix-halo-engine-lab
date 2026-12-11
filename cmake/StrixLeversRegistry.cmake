# The lever registry table: src/levers_registry.cpp is the one translation unit that compiles the generated
# include/strix/levers_registry.inc (strix::levers::registry() and find()). strix_core links it, so its users get it
# transitively; a target outside strix_core that calls registry(), find() or capture_process() links it by name.
# Host-only; safe to include from the full build, the standalone configurations and the standalone test projects.
include_guard(GLOBAL)
if(TARGET strix_levers_registry)
    return()
endif()
add_library(strix_levers_registry STATIC "${CMAKE_CURRENT_LIST_DIR}/../src/levers_registry.cpp")
target_include_directories(strix_levers_registry PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../include")
target_compile_features(strix_levers_registry PRIVATE cxx_std_20)
if(MSVC)
    target_compile_definitions(strix_levers_registry PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()
if(COMMAND strix_target_warnings)
    strix_target_warnings(strix_levers_registry)
endif()
