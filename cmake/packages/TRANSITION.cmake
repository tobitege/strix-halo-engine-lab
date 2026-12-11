# B3 row-owner transition (residual add + bank readout + input norms + a8g32 image in one CUDA decode leaf).
if(TARGET strix_exec_cuda_decode_catalog)
    if(BUILD_TESTING)
        # Host only: bind() records launches, nothing runs on a GPU.
        add_executable(strix-cuda-decode-transition-tests tests/exec/cuda_decode_transition_tests.cpp)
        target_include_directories(strix-cuda-decode-transition-tests PRIVATE include src)
        target_link_libraries(strix-cuda-decode-transition-tests PRIVATE strix_exec strix_exec_cuda_decode_catalog)
        target_compile_features(strix-cuda-decode-transition-tests PRIVATE cxx_std_20)
        strix_target_warnings(strix-cuda-decode-transition-tests)
        add_test(NAME cuda_decode_transition_host COMMAND strix-cuda-decode-transition-tests)
        set_tests_properties(cuda_decode_transition_host PROPERTIES LABELS "cpu;plan" TIMEOUT 30)
    endif()

    option(STRIX_TRANSITION_CUDA_FIXTURE "Build the sm_120a TRANSITION fixture and no-model bench" OFF)
    if(STRIX_TRANSITION_CUDA_FIXTURE)
        add_executable(strix-transition-cuda-fixture tests/cuda_core/transition_cuda_fixture.cu)
        target_include_directories(strix-transition-cuda-fixture PRIVATE include src)
        target_link_libraries(strix-transition-cuda-fixture PRIVATE strix_exec strix_exec_cuda_decode_catalog
            strix_cuda_core_kernels)
        set_target_properties(strix-transition-cuda-fixture PROPERTIES
            CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_ARCHITECTURES 120a-real)
        target_compile_options(strix-transition-cuda-fixture PRIVATE --fmad=false --prec-div=true --prec-sqrt=true
            --ftz=false)
        if(MSVC)
            target_compile_options(strix-transition-cuda-fixture PRIVATE -Xcompiler=/W4,/WX,/EHsc,/Zc:preprocessor,/utf-8)
        else()
            target_compile_options(strix-transition-cuda-fixture PRIVATE -Xcompiler=-Wall,-Wextra,-Wconversion,-Wshadow,-Werror)
        endif()
        if(STRIX_WARNINGS_AS_ERRORS)
            target_compile_options(strix-transition-cuda-fixture PRIVATE -Werror=all-warnings)
        endif()
        # Device execution is an operator task. Never register this binary with CTest.
    endif()
endif()

# One-row controller tail (R1Forms.controller): fused two-launch tail against the five-launch tail it replaces.
if(TARGET strix_exec_cuda_decode_catalog)
    option(STRIX_CONTROLLER_TAIL_CUDA_FIXTURE "Build the sm_120a controller tail fixture and no-model bench" OFF)
    if(STRIX_CONTROLLER_TAIL_CUDA_FIXTURE)
        add_executable(strix-controller-tail-cuda-fixture tests/cuda_core/controller_tail_cuda_fixture.cu)
        target_include_directories(strix-controller-tail-cuda-fixture PRIVATE include src)
        target_link_libraries(strix-controller-tail-cuda-fixture PRIVATE strix_exec strix_exec_cuda_decode_catalog
            strix_cuda_core_kernels)
        set_target_properties(strix-controller-tail-cuda-fixture PROPERTIES
            CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_ARCHITECTURES 120a-real)
        target_compile_options(strix-controller-tail-cuda-fixture PRIVATE --fmad=false --prec-div=true --prec-sqrt=true
            --ftz=false)
        if(MSVC)
            target_compile_options(strix-controller-tail-cuda-fixture PRIVATE -Xcompiler=/W4,/WX,/EHsc,/Zc:preprocessor,/utf-8)
        else()
            target_compile_options(strix-controller-tail-cuda-fixture PRIVATE -Xcompiler=-Wall,-Wextra,-Wconversion,-Wshadow,-Werror)
        endif()
        if(STRIX_WARNINGS_AS_ERRORS)
            target_compile_options(strix-controller-tail-cuda-fixture PRIVATE -Werror=all-warnings)
        endif()
        # Device execution is an operator task. Never register this binary with CTest.
    endif()
endif()

# CUDA cohort decode residual fusions (STRIX_CUDA_DECODE_RESIDUAL_FUSION): host-side switch, admission and binder.
if(BUILD_TESTING)
    add_executable(strix-residual-fusion-switch-tests tests/core/residual_fusion_switch_tests.cpp)
    target_include_directories(strix-residual-fusion-switch-tests PRIVATE include src)
    target_compile_features(strix-residual-fusion-switch-tests PRIVATE cxx_std_20)
    strix_target_warnings(strix-residual-fusion-switch-tests)
    add_test(NAME residual_fusion_switch COMMAND strix-residual-fusion-switch-tests)
    set_tests_properties(residual_fusion_switch PROPERTIES LABELS "cpu;plan" TIMEOUT 30)
endif()

# Device fixture: fused read + norm and lane conv + add vs the separate leaves, bitwise (operator task, not CTest).
if(TARGET strix_cuda_core_kernels)
    option(STRIX_RESIDUAL_FUSION_CUDA_FIXTURE "Build the sm_120a residual fusion fixture" OFF)
    if(STRIX_RESIDUAL_FUSION_CUDA_FIXTURE)
        add_executable(strix-residual-fusion-cuda-fixture tests/cuda_core/residual_fusion_cuda_fixture.cu)
        target_include_directories(strix-residual-fusion-cuda-fixture PRIVATE include src)
        target_link_libraries(strix-residual-fusion-cuda-fixture PRIVATE strix_cuda_core_kernels)
        set_target_properties(strix-residual-fusion-cuda-fixture PROPERTIES
            CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_ARCHITECTURES 120a-real)
        target_compile_options(strix-residual-fusion-cuda-fixture PRIVATE --fmad=false --prec-div=true --prec-sqrt=true
            --ftz=false --expt-relaxed-constexpr)
        if(MSVC)
            target_compile_options(strix-residual-fusion-cuda-fixture PRIVATE -Xcompiler=/W4,/WX,/EHsc,/Zc:preprocessor,/utf-8)
        else()
            target_compile_options(strix-residual-fusion-cuda-fixture PRIVATE -Xcompiler=-Wall,-Wextra,-Wconversion,-Wshadow,-Werror)
        endif()
        # Device execution is an operator task. Never register this binary with CTest.
    endif()
endif()

# Device fixture of the visit cut (operator task, never registered with CTest): the decode-window convolution against
# the launches it replaces, bitwise, and the launch / grid-barrier costs that decide the persistent visit.
if(TARGET strix_cuda_core_kernels)
    option(STRIX_VISIT_CUT_CUDA_FIXTURE "Build the sm_120a visit cut fixture" OFF)
    if(STRIX_VISIT_CUT_CUDA_FIXTURE)
        add_executable(strix-visit-cut-cuda-fixture tests/cuda_core/visit_cut_cuda_fixture.cu)
        target_include_directories(strix-visit-cut-cuda-fixture PRIVATE include src)
        target_link_libraries(strix-visit-cut-cuda-fixture PRIVATE strix_cuda_core_kernels)
        set_target_properties(strix-visit-cut-cuda-fixture PROPERTIES
            CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_ARCHITECTURES 120a-real)
        target_compile_options(strix-visit-cut-cuda-fixture PRIVATE --fmad=false --prec-div=true --prec-sqrt=true
            --ftz=false --expt-relaxed-constexpr)
        if(MSVC)
            target_compile_options(strix-visit-cut-cuda-fixture PRIVATE -Xcompiler=/W4,/WX,/EHsc,/Zc:preprocessor,/utf-8)
        else()
            target_compile_options(strix-visit-cut-cuda-fixture PRIVATE -Xcompiler=-Wall,-Wextra,-Wconversion,-Wshadow,-Werror)
        endif()
    endif()
endif()
