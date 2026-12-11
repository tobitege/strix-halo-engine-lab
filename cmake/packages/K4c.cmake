if(BUILD_TESTING)
    add_executable(strix-k4c-attn-plan-tests tests/cuda_core/attn_plan_tests.cpp)
    target_include_directories(strix-k4c-attn-plan-tests PRIVATE include src)
    target_compile_features(strix-k4c-attn-plan-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-k4c-attn-plan-tests)
    add_test(NAME strix-k4c-attn-plan-tests COMMAND strix-k4c-attn-plan-tests)
    set_tests_properties(strix-k4c-attn-plan-tests PROPERTIES LABELS "cpu;plan")
endif()

option(STRIX_K4C_CUDA_FIXTURE "Compile the K4c native conformance fixture for sm_120a" OFF)
if(STRIX_K4C_CUDA_FIXTURE)
    enable_language(CUDA)
    set(_k4c_attention_sources
        src/cuda/core/attn_decode.cu
        src/cuda/core/attn_production.cu
        src/cuda/core/attn_flash.cu
        src/cuda/core/attn_flash8.cu)
    # These three fixtures exercise the same SM120a kernels with the same FP flags.
    add_library(strix-k4c-attn-exact OBJECT ${_k4c_attention_sources})
    add_executable(strix-k4c-attn-fixture tests/cuda_core/attn_fixture.cu)
    # Lane-batched prepared attention identity under the CUDA compiler's default FP flags.
    add_executable(strix-attn-lanes-fixture
        tests/cuda_core/attn_lanes_fixture.cu ${_k4c_attention_sources})
    # Width-class decode programs: lane stages resolved from the device step block + slot directory vs the
    # one-row stages (conv, clip, prepared attention), and one capture replayed for other request sets.
    add_executable(strix-step-lanes-fixture tests/cuda_core/step_lanes_fixture.cu)
    target_compile_options(strix-step-lanes-fixture PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
    # Projected relative bias inside the prompt flash vs the image route (output, K/V cache, failure flag bitwise).
    add_executable(strix-flash-projected-bias-fixture tests/cuda_core/flash_projected_bias_fixture.cu)

    set(_k4c_exact_fixtures strix-k4c-attn-fixture strix-step-lanes-fixture strix-flash-projected-bias-fixture)
    foreach(target IN LISTS _k4c_exact_fixtures)
        target_link_libraries(${target} PRIVATE strix-k4c-attn-exact)
    endforeach()
    foreach(target IN ITEMS strix-k4c-attn-exact ${_k4c_exact_fixtures} strix-attn-lanes-fixture)
        target_include_directories(${target} PRIVATE include src)
        target_compile_definitions(${target} PRIVATE STRIX_CUDA_FAST8_SM120A=1)
        set_target_properties(${target} PROPERTIES
            CUDA_ARCHITECTURES 120a-real CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
        if(NOT target STREQUAL "strix-attn-lanes-fixture")
            target_compile_options(${target} PRIVATE
                $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false>)
        endif()
        if(MSVC)
            target_compile_options(${target} PRIVATE
                $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/EHsc,/Zc:preprocessor,/utf-8>)
        endif()
    endforeach()
    # Native execution is operator-invoked.
endif()
