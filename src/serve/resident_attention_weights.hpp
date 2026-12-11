#pragma once

#include "strix/env_flags.hpp"
#include "strix/serve/resident_attention_weight_policy.hpp"

#include <cstdio>
#include <set>
#include <tuple>

namespace strix::serve {

class ResidentAttentionWeights {
public:
    void bind(ResidentAttentionWeightPolicy policy) noexcept { policy_ = policy; }

    void select(ResidentAppendKind kind, unsigned rows, unsigned live_rows) {
        use_tensor_ = policy_.use_tensor(kind, live_rows);
        if (!policy_.tensor_bound) return;
        static const bool receipt = envcfg::flag("STRIX_RESIDENT_ATTENTION_WEIGHT_RECEIPT", false, EnvFlagMatch::exact);
        if (receipt && live_rows != 0U && reported_.emplace(kind, live_rows, rows).second) {
            const auto route = policy_.route(kind, live_rows);
            const auto phase = kind == ResidentAppendKind::prefill ? "prefill" :
                kind == ResidentAppendKind::verify ? "verify" : "decode";
            std::fprintf(stderr, "strix-resident-attention-weights/v2 phase=%s rows=%u physical_rows=%u route=%s\n",
                         phase, live_rows, rows, route.data());
        }
    }

    [[nodiscard]] bool use_tensor() const noexcept { return use_tensor_; }

private:
    ResidentAttentionWeightPolicy policy_{};
    bool use_tensor_{};
    std::set<std::tuple<ResidentAppendKind, unsigned, unsigned>> reported_;
};

} // namespace strix::serve
