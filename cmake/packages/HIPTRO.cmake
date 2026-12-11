# Residual tail readout, HIP body (residual_mix::ReadoutTail on dense_linear::tail_kernel): device fixture, fused
# launch == tail launch + launch_mix bits.
if(STRIX_ENABLE_HIP_RUNTIME AND BUILD_TESTING)
    add_executable(strix-hip-residual-tail-readout-test tests/core/residual_tail_readout_hip.hip)
    target_link_libraries(strix-hip-residual-tail-readout-test PRIVATE strix_tiled_core)
    strix_target_warnings(strix-hip-residual-tail-readout-test)
    # The Inkling 2 Mini HIP engine's floating-point options (the kernels it binds).
    target_compile_options(strix-hip-residual-tail-readout-test PRIVATE -O3 -mno-wavefrontsize64 -ffp-contract=off
        -fno-fast-math -fdenormal-fp-math=ieee -fhip-fp32-correctly-rounded-divide-sqrt)
    set_target_properties(strix-hip-residual-tail-readout-test PROPERTIES
        HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${STRIX_HIP_ARCHS}")
    # Device execution is an operator task (node ticket); not registered with CTest.
endif()
