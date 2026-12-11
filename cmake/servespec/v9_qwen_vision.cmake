# Qwen image tower on the shared vision stack (Qwen4 35B-A3B): the family adapter (strix_qwen_vision: GGUF projector
# contract, processor rule, merger through the shared MergeProjector, M-RoPE span positions) and its host test.
if(TARGET strix_vision_gguf AND TARGET strix_vision_preprocess AND TARGET strix_model_data)
    add_library(strix_qwen_vision STATIC "${CMAKE_SOURCE_DIR}/src/qwen/vision/qwen_vision.cpp")
    target_include_directories(strix_qwen_vision PUBLIC "${CMAKE_SOURCE_DIR}/src")
    target_link_libraries(strix_qwen_vision PUBLIC strix_vision_gguf strix_vision_preprocess strix_model_data)
    if(NOT MSVC)
        # Rows are cache content: no fused multiply-add anywhere in the adapter.
        target_compile_options(strix_qwen_vision PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    strix_target_warnings(strix_qwen_vision)

    add_executable(strix-qwen4-vision "${CMAKE_SOURCE_DIR}/apps/qwen_vision_main.cpp")
    target_link_libraries(strix-qwen4-vision PRIVATE strix_qwen_vision)
    strix_target_warnings(strix-qwen4-vision)
    # Device tower gate (strix-qwen4-vision-{hip,cuda} gate): the same tool with the device encoder against the host.
    if(TARGET strix_vision_encoder_hip)
        add_executable(strix-qwen4-vision-hip "${CMAKE_SOURCE_DIR}/apps/qwen_vision_main.cpp")
        target_link_libraries(strix-qwen4-vision-hip PRIVATE strix_qwen_vision strix_vision_encoder_hip)
        target_compile_definitions(strix-qwen4-vision-hip PRIVATE STRIX_QWEN_VISION_HIP=1)
        strix_target_warnings(strix-qwen4-vision-hip)
    endif()
    if(TARGET strix_vision_encoder_cuda)
        add_executable(strix-qwen4-vision-cuda "${CMAKE_SOURCE_DIR}/apps/qwen_vision_main.cpp")
        target_link_libraries(strix-qwen4-vision-cuda PRIVATE strix_qwen_vision strix_vision_encoder_cuda)
        target_compile_definitions(strix-qwen4-vision-cuda PRIVATE STRIX_QWEN_VISION_CUDA=1)
        if(MSVC)
            target_compile_definitions(strix-qwen4-vision-cuda PRIVATE _CRT_SECURE_NO_WARNINGS)
        endif()
        strix_target_warnings(strix-qwen4-vision-cuda)
    endif()
endif()

strix_servespec_host_test(NAME qwen-vision
    SOURCES tests/qwen_vision_tests.cpp
    LIBS strix_qwen_vision)
if(TARGET qwen-vision)
    if(NOT MSVC)
        target_compile_options(qwen-vision PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    set_tests_properties(qwen-vision PROPERTIES LABELS "cpu;qwen")
endif()
