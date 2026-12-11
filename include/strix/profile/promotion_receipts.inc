// Generated from the versioned promotion manifest.
[[nodiscard]] consteval LadderRow promotion_band(std::string_view id) {
    if (id == "inkling2-mini-cuda-decode-split-fast") return {
        .lever = "attn.decode.split@1", .value = "1",
        .tier = Name::fast, .phase = Phase::decode, .device = "sm_120",
        .min_context = 734ULL, .max_context = 8473ULL, .min_lanes = 1U, .max_lanes = 1U,
        .speedup = 1.1203653642789182, .noise = 0.03, .receipt = id,
        .over = "ladder-arm/v4;exec/v1 backend=cuda device=sm_120|NVIDIA RTX PRO 6000 Blackwell Workstation Edition|cu188|mem102613385216|clk2617000|cuda13050|drv13050 prompt=734 context=request lanes=1 chunk=request prefill_rows=0 decode_rows=1 verify_rows=0 generated=0 settings=pack=3ff91a3cad89af2bcc58e105e13e4774bc402a4abc68a85de63a52d7a9b9e9e9|route=cli|ranks=1;inkling2-mini-moe-w4a4@1=0{v1},inkling2-mini-combine-down-image@1=0{v1},inkling2-mini-prepared-round-fold@1=1{v1},moe.experts.mxfp8-nvfp4@1=0{v1},inkling2-mini-controller-planes@1=3{v1},inkling2-mini-attn-projected-bias@1=1{v1},inkling2-mini-served-cli-route@1=1{v1},inkling2-mini-screened-head@1=1{v1},inkling2-mini-lowbit-turbo@1=0{v1},inkling2-mini-verify-rows@1=0{v1},inkling2-mini-speculation@1=auto{v2},inkling2-vision-recipe=legacy{v1},spec.block-candidate@1=off{v1},weights.attention_head.sp4@1=off{bf16@1},weights.attention_head.sp3@1=off{bf16@1},weights.attention_head.sp2@1=off{bf16@1},lowbit.folded-scale=f16_group_scale{hip.lowbit.f16-group-scale-chain@1},lowbit.rows-select=f16_group_scale{hip.lowbit.f16-group-scale-chain@1},inkling2-mini-lowbit-head@1=0{v1},attn.decode.split@1=0{v1};candidate=attn.decode.split@1=1{cuda-sm120-prepared-flash-decode-split-d128-v1};tier=fast",
        .identity = "cuda-sm120-prepared-flash-decode-split-d128-v1", .band_bound = true,
        .band_evidence = {{734ULL, 8473ULL}, {734ULL, 8473ULL}, id}, .promotion = id};
    if (id == "inkling2-mini-cuda-w4a4-r2-prefill-fast") return {
        .lever = "inkling2-mini-moe-w4a4@1", .value = "r2",
        .tier = Name::fast, .phase = Phase::prefill, .device = "sm_120",
        .min_context = 8217ULL, .max_context = 32793ULL, .min_lanes = 1U, .max_lanes = 1U,
        .speedup = 1.1520563675485245, .noise = 0.03, .receipt = id,
        .over = "ladder-arm/v4;exec/v1 backend=cuda device=sm_120|NVIDIA RTX PRO 6000 Blackwell Workstation Edition|cu188|mem102613385216|clk2617000|cuda13050|drv13050 prompt=8217 context=request lanes=1 chunk=8192 prefill_rows=8192 decode_rows=0 verify_rows=0 generated=0 settings=pack=3ff91a3cad89af2bcc58e105e13e4774bc402a4abc68a85de63a52d7a9b9e9e9|route=cli|ranks=1;inkling2-mini-moe-w4a4@1=0{v1},inkling2-mini-combine-down-image@1=0{v1},inkling2-mini-prepared-round-fold@1=1{v1},moe.experts.mxfp8-nvfp4@1=0{v1},inkling2-mini-controller-planes@1=3{v1},inkling2-mini-attn-projected-bias@1=1{v1},inkling2-mini-served-cli-route@1=1{v1},inkling2-mini-screened-head@1=1{v1},inkling2-mini-lowbit-turbo@1=0{v1},inkling2-mini-verify-rows@1=0{v1},inkling2-mini-speculation@1=auto{v2},inkling2-vision-recipe=legacy{v1},spec.block-candidate@1=off{v1},weights.attention_head.sp4@1=off{bf16@1},weights.attention_head.sp3@1=off{bf16@1},weights.attention_head.sp2@1=off{bf16@1},lowbit.folded-scale=f16_group_scale{hip.lowbit.f16-group-scale-chain@1},lowbit.rows-select=f16_group_scale{hip.lowbit.f16-group-scale-chain@1},inkling2-mini-lowbit-head@1=0{v1},attn.decode.split@1=0{v1};candidate=inkling2-mini-moe-w4a4@1=r2{nvfp4-r2@1};tier=fast",
        .identity = "nvfp4-r2@1", .band_bound = true,
        .band_evidence = {{8217ULL, 32793ULL}, {8217ULL, 32793ULL}, id}, .promotion = id};
    if (id == "qwen-hip-prompt-packet-fast") return {
        .lever = "prompt_packet", .value = "1",
        .tier = Name::fast, .phase = Phase::prefill, .device = "gfx1151",
        .min_context = 9456ULL, .max_context = 12528ULL, .min_lanes = 1U, .max_lanes = 1U,
        .speedup = 1.0794419911871045, .noise = 0.02, .receipt = id,
        .over = "ladder-arm/v4;exec/v1 backend=hip device=gfx1151|Radeon 8060S Graphics|cu20|mem125829120000|clk2900000|hip70152801|drv70152801 prompt=12528 context=16384 lanes=1 chunk=12528 prefill_rows=12528 decode_rows=0 verify_rows=0 generated=16 settings=pack=54cdfdf4db00f680f213cdcd32aa9b5493256df2db08be5e6cab716218b8e153|route=cli|ranks=1|rotary-factor=0|mtp=0;qsa_budget=1536{v1},moe_route_bf16=1{v1},cohort_exact_batch=1{v1},moe_route_prune=off{v1},gdn_fp16_chunk=1{v1},decode_q6p=0{v1},head_q4=0{v1},index_proj_wmma=0{v1},index_score_wmma=0{v1},ple_rows_f16=0{v1},gdn_gates_f16=0{v1},output_head=default{v1},decode_numerical_profile=exact-v5{exact-v5},gsq_expert_pack=0{v1},prefill_f16wmma=1{fast-prefill-f16wmma-v1},hc_output_wmma=1{hcout16-v1},prompt_packet=0{v1},moe_small=0{v1},moe_tile64=0{v1},moe_direct_b=0{v1},moe_tiers=0{v1},moe_down_lds_epi=0{v1},moe_route_ctrl=0{v1},gsq_prefill_f16=1{v1},dense_q6p_pack=native{v1},dense_trellis_pack=native{v1};candidate=prompt_packet=1{pkt-v1};tier=fast",
        .identity = "pkt-v1", .band_bound = true,
        .band_evidence = {{9456ULL, 12528ULL}, {9456ULL, 12528ULL}, id}, .promotion = id};
    if (id.empty()) return {};
    throw id;
}
