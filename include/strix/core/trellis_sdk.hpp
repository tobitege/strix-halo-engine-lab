#pragma once
// The strix-trellis SDK boundary. The installed library exports the weight staging entry points as
// strix_weights_prepare / strix_weights_prepare_parts; engine code names them by what they do (stage the packed
// weights resident on the device). The forwarders keep the SDK's own names at this one boundary.
#include <utility>

#include <strix_trellis.h>

template <class... Args>
inline auto strix_stage_resident_weights(Args&&... args) -> decltype(strix_weights_prepare(std::forward<Args>(args)...)) {
    return strix_weights_prepare(std::forward<Args>(args)...);
}
template <class... Args>
inline auto strix_stage_resident_weights_parts(Args&&... args)
    -> decltype(strix_weights_prepare_parts(std::forward<Args>(args)...)) {
    return strix_weights_prepare_parts(std::forward<Args>(args)...);
}
