#pragma once

namespace strix::lowprec {

// Per-layer projection groups eligible for an alternate prefill operand.
struct PrefillProjectionSelection {
    bool gdn_in = false;
    bool gdn_out = false;
    bool attention_in = false;
    bool attention_out = false;
    bool shared_expert = false;
    bool routed_experts = false;
};

}  // namespace strix::lowprec
