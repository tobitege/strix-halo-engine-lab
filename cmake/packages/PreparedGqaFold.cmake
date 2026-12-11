if(BUILD_TESTING)
    add_executable(strix-prepared-gqa-round-fold-test tests/attn_core/prepared_gqa_round_fold_test.cpp)
    target_include_directories(strix-prepared-gqa-round-fold-test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_features(strix-prepared-gqa-round-fold-test PRIVATE cxx_std_20)
    strix_target_warnings(strix-prepared-gqa-round-fold-test)
    add_test(NAME strix-prepared-gqa-round-fold-test COMMAND strix-prepared-gqa-round-fold-test)

    add_executable(strix-prepared-gqa-glue-test tests/attn_core/prepared_gqa_glue_test.cpp)
    target_include_directories(strix-prepared-gqa-glue-test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_features(strix-prepared-gqa-glue-test PRIVATE cxx_std_20)
    strix_target_warnings(strix-prepared-gqa-glue-test)
    add_test(NAME strix-prepared-gqa-glue-test COMMAND strix-prepared-gqa-glue-test)

    add_executable(strix-prepared-gqa-lane-append-test tests/attn_core/prepared_gqa_lane_append_test.cpp)
    target_include_directories(strix-prepared-gqa-lane-append-test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_features(strix-prepared-gqa-lane-append-test PRIVATE cxx_std_20)
    strix_target_warnings(strix-prepared-gqa-lane-append-test)
    add_test(NAME strix-prepared-gqa-lane-append-test COMMAND strix-prepared-gqa-lane-append-test)

    add_executable(strix-prepared-gqa-window-append-test tests/attn_core/prepared_gqa_window_append_test.cpp)
    target_include_directories(strix-prepared-gqa-window-append-test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_features(strix-prepared-gqa-window-append-test PRIVATE cxx_std_20)
    strix_target_warnings(strix-prepared-gqa-window-append-test)
    add_test(NAME strix-prepared-gqa-window-append-test COMMAND strix-prepared-gqa-window-append-test)

    add_executable(strix-ordered-fp-test tests/core/ordered_fp_test.cpp)
    target_include_directories(strix-ordered-fp-test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_compile_features(strix-ordered-fp-test PRIVATE cxx_std_20)
    strix_target_warnings(strix-ordered-fp-test)
    add_test(NAME strix-ordered-fp-test COMMAND strix-ordered-fp-test)
endif()
