#pragma once

#include <cstddef>
#include <cstdint>

namespace strix::exec {

// Count native graph launch calls and the logical device work they submitted.
// A capture records nodes but submits none. The first launch after capture is
// included, as are later replays. Copies outside the graph are counted separately.
struct StepGraphSubmissions {
    std::uint64_t launches{};
    std::uint64_t nodes{};
    std::uint64_t rows{};

    void submitted(std::size_t node_count, unsigned row_count) noexcept {
        ++launches;
        nodes += node_count;
        rows += row_count;
    }
};

// The scalar ABI and the multi-row ABI publish different descriptors. They
// share the submission protocol: record without executing, publish on every
// use, then launch exactly once. A decline is legal only before launch.
template <class Record, class Publish, class Launch, class Retire>
bool submit_graph(bool needs_capture, Record record, Publish publish, Launch launch, Retire retire) {
    try {
        if ((!needs_capture || record()) && publish()) {
            launch();
            return true;
        }
    } catch (...) {
        retire();
        throw;
    }
    retire();
    return false;
}

}  // namespace strix::exec
