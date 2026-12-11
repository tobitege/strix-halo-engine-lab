#pragma once

#include "strix/exec/catalog.hpp"
#include "strix/graph/launch_plan.hpp"

#include <string_view>
#include <utility>
#include <vector>

namespace strix::exec {

struct ChainStageContract {
    std::string_view entry;
    std::string_view numeric;
};

struct RowEpilogueStep {
    ChainStageContract incumbent;
    graph::Link link;
};

// One backend/regime capability for the entire ordered sequence. An exact
// fixture compares this fused catalogue entry with the declared incumbents.
// Only project FAST capabilities admitted for the requested regime.
struct RowEpilogueVariant {
    ChainStageContract head;
    graph::Format head_format;
    std::uint64_t output_width, input_width;  // head operand geometry
    std::uint32_t rows;
    device::ArchMask arch;
    std::span<const RowEpilogueStep> steps;
    KernelKey key;
    std::string_view exact_fixture = {};
};

struct RowEpilogueRequest {
    graph::FusionPolicy incumbent{};
    std::uint32_t slot = 0;
    std::uint32_t rows = 1;
    profile::Name tier = {};
    device::ArchMask arch = device::ArchMask::none;
    std::span<const RowEpilogueVariant> variants{};
};

struct RowEpilogueSelection {
    const KernelEntry* entry = nullptr;
    std::string_view exact_fixture = {};
};

struct RowEpiloguePlan {
    graph::LaunchPlan graph;
    // Indexed in launch order. A null entry keeps the incumbent launch.
    std::vector<RowEpilogueSelection> selections;
};

// First attachment rule: consecutive, single-job row epilogues in one layer
// site, with private intermediates. The graph declares all uses of those
// values. Declaration, catalogue and fixture names outlive the plan.
[[nodiscard]] RowEpiloguePlan plan_row_epilogues(const graph::StageGraph&, const Catalog&,
                                                const RowEpilogueRequest&);

// Second attachment rule (visit cut): every row-local launch of a step joins
// the neighbouring matrix stage, so one layer visit issues one launch per
// matrix stage (projections, attention core, output projection, expert
// gate/up, expert down). Matrix stages: linear, attend, select, head.
//   - reductions over the row (norm, route, mix, argmax) and everything
//     after them up to the next matrix stage become that stage's prologue
//     (recomputed on its input, the rule-3 placement);
//   - elementwise / store / combine / clear / gather launches after a matrix
//     stage of the same visit become its epilogue, in launch order;
//   - transfers, host actions, side streams, event-waited launches, and row
//     work with no matrix stage to join keep their own launch.
// Launch order and the per-element operation order are unchanged, so the cut
// is bit-exact by construction: a fused body runs the same inline functions
// in the same sequence. The cut is a plan over an existing LaunchPlan
// (declaration or recipe); backends consume it per group.
enum class CutKeep : std::uint8_t {
    none,
    transfer,     // copy / upload / download, or a host action (no kernel)
    side_stream,  // another stream, a sidecar, or a launch other streams wait on
    cross_row,    // reads other rows of the window
    split,        // split across devices (exchange boundary)
    no_anchor,    // row work with no matrix stage left to join
};

struct CutGroup {
    std::uint32_t anchor = graph::no_launch;   // launch index of the matrix stage
    std::vector<std::uint32_t> prologue = {};  // launch indices, in launch order
    std::vector<std::uint32_t> epilogue = {};
    // Prologue launches whose output a launch outside the group reads: the
    // fused body stores them (identical bits from every tile).
    std::vector<std::uint32_t> publish = {};
    std::int32_t layer = -1;
};

struct CutKept {
    std::uint32_t launch = graph::no_launch;
    CutKeep reason = CutKeep::none;
    std::int32_t layer = -1;
};

struct VisitCut {
    std::vector<CutGroup> groups;  // in anchor launch order
    std::vector<CutKept> kept;     // in launch order
    // Kernel launches one visit of `layer` issues today and after the cut
    // (a kept launch counts its own kernels; a group counts one).
    [[nodiscard]] std::uint32_t kernels_before(std::int32_t layer) const;
    [[nodiscard]] std::uint32_t kernels_after(std::int32_t layer) const;
    [[nodiscard]] std::uint32_t kernels_before() const;
    [[nodiscard]] std::uint32_t kernels_after() const;
    std::vector<std::pair<std::int32_t, std::uint32_t>> today = {};  // (layer, kernels) per launch, in order
};

[[nodiscard]] bool matrix_stage(graph::Op op) noexcept;
[[nodiscard]] VisitCut plan_visit_cut(const graph::LaunchPlan& plan);
// Expand the cut back into the ordered launch list it replaces: groups and
// kept launches in plan order, every launch index exactly once. Used by the
// CPU reference and by backends to replay the incumbent order.
[[nodiscard]] std::vector<std::uint32_t> cut_order(const VisitCut& cut);

// Persistent visit (CUDA only): one kernel per layer visit, matrix stages as
// phases separated by a grid barrier. Chosen only when the measured launch
// cost beats the barrier cost on that device; never on gfx1151.
struct PersistentVisitPolicy {
    bool enabled = false;          // run-time switch (off by default)
    device::ArchMask arch = device::ArchMask::none;
    double launch_us = 0;          // measured per-launch cost on the device
    double barrier_us = 0;         // measured grid barrier cost on the device
};

struct PersistentVisit {
    std::int32_t layer = -1;
    std::vector<std::uint32_t> phases;  // group indices of VisitCut::groups, in order
    std::uint32_t barriers = 0;         // phases - 1
};

struct PersistentVisitPlan {
    bool chosen = false;
    std::string_view reason = {};
    std::vector<PersistentVisit> visits;
    double saved_us = 0;  // launch cost removed minus barrier cost added, whole step
};

[[nodiscard]] PersistentVisitPlan plan_persistent_visits(const VisitCut& cut, const PersistentVisitPolicy& policy);

}  // namespace strix::exec
