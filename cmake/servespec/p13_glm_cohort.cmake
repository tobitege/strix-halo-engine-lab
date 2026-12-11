# GLM served through the shared multi-request decoder (strix-glm5-serve --cohort, src/glm/serve/glm_cohort_decoder.hpp):
# the serve binary binds the shared HTTP session owner of the cohort.
if(TARGET strix_glm5_serve_entry AND TARGET strix_cohort_session)
    target_link_libraries(strix_glm5_serve_entry PRIVATE strix_cohort_session strix_hip_token_sampling)
endif()

# The cohort fixture binds fake Ops and has no HIP dependency.
if(NOT TARGET strix-glm5-cohort-tests)
    strix_servespec_host_test(NAME strix-glm5-cohort-tests
        SOURCES tests/glm_cohort_decoder_tests.cpp
        LIBS strix_serve Threads::Threads)
    if(TARGET strix-glm5-cohort-tests)
        target_include_directories(strix-glm5-cohort-tests PRIVATE "${CMAKE_SOURCE_DIR}/src")
        set_tests_properties(strix-glm5-cohort-tests PROPERTIES LABELS "cpu;glm;serve")
    endif()
endif()
