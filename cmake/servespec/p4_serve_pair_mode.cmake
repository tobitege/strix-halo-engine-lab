# strix-serve --pair-mode over every registered family: engine-resolved, shell-resolved replica (receipt on the start,
# hand-off and inspection paths), planner refusals. Registered in its own fragment so a change that appends a test
# to the root BUILD_TESTING block does not conflict with it.
if(BUILD_TESTING AND TARGET strix_session_shell AND TARGET strix_model_registry)
    add_executable(strix-serve-pair-mode-tests "${CMAKE_SOURCE_DIR}/tests/serve_pair_mode_tests.cpp")
    target_link_libraries(strix-serve-pair-mode-tests PRIVATE strix_session_shell strix_model_registry)
    strix_target_warnings(strix-serve-pair-mode-tests)
    add_test(NAME strix-serve-pair-mode-tests COMMAND strix-serve-pair-mode-tests "${CMAKE_SOURCE_DIR}")
    set_tests_properties(strix-serve-pair-mode-tests PROPERTIES LABELS "cpu;session" TIMEOUT 60)
endif()
