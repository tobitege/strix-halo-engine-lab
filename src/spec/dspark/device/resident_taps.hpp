#pragma once

#include "core/row_transforms.hpp"
#include "strix/exec/draft_graph.hpp"

namespace strix::spec::dspark {

template <unsigned Taps, bool Latest>
struct MixCapturedTaps {
    core::row_transforms::MixBf16Rows<Taps> mix;
    const exec::DraftGraphInput* input;

    __device__ void operator()(std::size_t i) const {
        if constexpr (!Latest) {
            if (i / mix.width >= input->tap_rows) {
                mix.output[i] = 0.0F;
                return;
            }
        }
        auto row = mix;
        const auto first = Latest ? input->frontier - 1U : input->tap_begin;
        row.input = input->taps + std::size_t{first} * (Taps * mix.width);
        row(i);
    }
};

}  // namespace strix::spec::dspark
