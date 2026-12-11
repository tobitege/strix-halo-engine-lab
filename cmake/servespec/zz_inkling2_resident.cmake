# The command line, serving adapter and device fixtures use one compilation of
# the model's shared resident decoder per backend.
if(TARGET strix-inkling2-mini-cuda)
    add_library(strix_inkling2_resident_cuda STATIC src/inkling2/inkling2_mini_resident_instantiations.cu)
    get_target_property(_ink_resident_cuda_archs strix-inkling2-mini-cuda CUDA_ARCHITECTURES)
    get_target_property(_ink_resident_cuda_options strix-inkling2-mini-cuda COMPILE_OPTIONS)
    set_target_properties(strix_inkling2_resident_cuda PROPERTIES
        CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_ARCHITECTURES "${_ink_resident_cuda_archs}")
    target_include_directories(strix_inkling2_resident_cuda PRIVATE src)
    target_compile_options(strix_inkling2_resident_cuda PRIVATE ${_ink_resident_cuda_options})
    if(MSVC)  # C4127: backend-constant conditions of the shared resident decoder (HIP-only branches) under cl.exe
        target_compile_options(strix_inkling2_resident_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/wd4127>)
    endif()
    target_link_libraries(strix_inkling2_resident_cuda PRIVATE
        strix_cuda_core_kernels strix_inkling2_mini_checkpoint strix_serve)
    if(TARGET strix_inkling2_mini_forward_cuda)
        target_link_libraries(strix_inkling2_resident_cuda PRIVATE strix_inkling2_mini_forward_cuda)
    endif()

    target_link_libraries(strix-inkling2-mini-cuda PRIVATE strix_inkling2_resident_cuda)
    foreach(_ink_fixture IN ITEMS verify-rows cohort-lanes prompt-group window-program screened-scores operand-class)
        if(TARGET strix-cuda-inkling2-mini-${_ink_fixture}-test)
            target_link_libraries(strix-cuda-inkling2-mini-${_ink_fixture}-test PRIVATE strix_inkling2_resident_cuda)
        endif()
    endforeach()
endif()

if(TARGET strix-inkling2-mini-hip)
    add_library(strix_inkling2_resident_hip STATIC src/inkling2/inkling2_mini_resident_instantiations.hip)
    get_target_property(_ink_resident_hip_options strix-inkling2-mini-hip COMPILE_OPTIONS)
    set_target_properties(strix_inkling2_resident_hip PROPERTIES
        HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
    target_include_directories(strix_inkling2_resident_hip PRIVATE src)
    target_compile_options(strix_inkling2_resident_hip PRIVATE ${_ink_resident_hip_options})
    target_link_libraries(strix_inkling2_resident_hip PRIVATE strix_inkling2_mini_checkpoint
        strix_hip_runtime strix_embed_splice_hip strix_serve)
    if(TARGET strix_inkling2_mini_forward_hip)
        target_link_libraries(strix_inkling2_resident_hip PRIVATE strix_inkling2_mini_forward_hip)
    endif()

    target_link_libraries(strix-inkling2-mini-hip PRIVATE strix_inkling2_resident_hip)
    target_link_libraries(strix-inkling2-mini-pair PRIVATE strix_inkling2_resident_hip)
    foreach(_ink_fixture IN ITEMS verify-rows cohort-lanes prompt-group screened-scores)
        if(TARGET strix-hip-inkling2-mini-${_ink_fixture}-test)
            target_link_libraries(strix-hip-inkling2-mini-${_ink_fixture}-test PRIVATE strix_inkling2_resident_hip)
        endif()
    endforeach()
endif()

if(TARGET strix_inkling2_mini_serve_device)
    target_link_libraries(strix_inkling2_mini_serve_device PRIVATE strix_inkling2_resident_${_inkling_backend})
endif()
