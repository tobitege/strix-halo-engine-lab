// CUDA microscaled R1 packed step / pipe: identity strings and launch geometry for the bound model's top_k
// (Inkling dims.top_k), digested; must equal the digest of the same bindings before the top_k became a
// descriptor-driven parameter (fc3fa04233). A top_k without an instantiation is refused at bind time.
#include "cuda/core/moe_r1_bound.hpp"
#include "exec/cuda_decode_wr2.hpp"
#include "moe_core/microscaled_r1_pipe_plan.hpp"
#include "strix/model/bind.hpp"
#include "strix/model_data/inkling2_mini.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

// Binding only: the launch thunk is never entered here.
namespace strix::moe_core::microscaled_r1 {
void enqueue_cuda_step(const StepArgs&, packed::MatrixFormat, unsigned, unsigned, bool, void*) { std::abort(); }
}  // namespace strix::moe_core::microscaled_r1

namespace {
namespace r1 = strix::moe_core::microscaled_r1;
namespace cd = strix::exec::cuda_decode;
namespace bound = strix::cuda::core::r1_bound;
namespace ink = strix::model_data::inkling2_mini::dims;
using Format = strix::weight::microscaled::MatrixFormat;
using strix::model::narrow;

struct Digest {
    std::uint64_t x = 0xcbf29ce484222325ULL;
    void byte(unsigned char c) { x = (x ^ c) * 0x100000001b3ULL; }
    void add(std::uint64_t v) { for (int b = 0; b < 8; ++b) byte(static_cast<unsigned char>(v >> (8 * b))); }
    void add(std::string_view s) { add(s.size()); for (char c : s) byte(static_cast<unsigned char>(c)); }
    void add(const strix::device::LaunchGeometry& g) {
        for (auto v : g.blocks) add(v);
        for (auto v : g.threads) add(v);
        add(g.shared_bytes);
    }
};

void need(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        std::exit(1);
    }
}

constexpr unsigned top_k = bound::kStepTopK;
static_assert(top_k == narrow<unsigned>(ink::top_k) && bound::StepTopK::admits(narrow<unsigned>(ink::top_k)),
              "the bound model's descriptor top_k is the instantiated member");
constexpr unsigned hidden = narrow<unsigned>(ink::hidden), inter = narrow<unsigned>(ink::ffn);

r1::StepArgs step_args() {
    r1::StepArgs a{};
    a.batch.experts = narrow<unsigned>(ink::experts);
    a.batch.hidden = hidden;
    a.batch.intermediate = inter;
    return a;
}

template <bool GateUp>
strix::exec::KernelBinding bind(Format f, unsigned k, unsigned rows) {
    return cd::bind_step(cd::StepPackedProjection<GateUp>{step_args(), f, k}, rows).binding;
}

// Before value: identity strings and grids of every packed step binding plus the pipe geometries.
constexpr std::uint64_t kBoundDigest = 0x2f03b979ad3b9bfaULL;
}  // namespace

int main() {
    Digest d;
    for (Format f : {Format::nvfp4, Format::mxfp8})
        for (unsigned rows : {1U, 2U, 4U, 8U, 16U}) {
            const auto g = bind<true>(f, top_k, rows), c = bind<false>(f, top_k, rows);
            d.add(g.identity);
            d.add(g.grid);
            d.add(c.identity);
            d.add(c.grid);
        }
    d.add(r1::pipe::gate_up_launch<top_k>(inter));
    d.add(r1::pipe::down_combine_launch<top_k>(hidden));
    std::printf("r1 packed bound digest 0x%016llx\n", static_cast<unsigned long long>(d.x));
    need(d.x == kBoundDigest, "bound R1 packed identities and grids unchanged");

    // The identity names the k it runs; the grid carries one slot row per route.
    const auto g = bind<true>(Format::nvfp4, top_k, 1U);
    need(bound::identity_top_k(g.identity) == top_k, "step identity names the bound top_k");
    need(g.grid.blocks[1] == r1::gate_up_launch(inter, 1U, top_k).blocks[1], "step grid follows top_k");
    need(r1::pipe::down_combine_launch<top_k>(hidden).threads[0] == top_k * r1::pipe::kWarp,
         "pipe combine has one warp per route");
    // A top_k without an instantiation (for example a K4 model misbound here) is refused, never run as top_k.
    const unsigned other = top_k / 2U;
    need(!bound::StepTopK::admits(other) && !bound::StepTopK::admits(0U), "unbound top_k not admitted");
    bool refused = false;
    try {
        (void)bind<true>(Format::nvfp4, other, 1U);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    need(refused, "bind_step refuses an unbound top_k");
    std::puts("r1_topk_identity_tests: ok");
    return 0;
}
