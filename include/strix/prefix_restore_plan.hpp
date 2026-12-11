#pragma once
// Backend-neutral per-slot restore plan for a grouped (several slots at once) prefix-cache restore.
// Pure host logic: the app binds device facts in (suffix class, grid, nesting) and issues the copies.
// A slot whose restore cannot be proven equal to its own cold plan is rolled back ALONE (lease released,
// cold recompute); the other slots proceed. Never wrong output: unproven means refused with a reason.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace strix {
enum class RestoreOp : std::uint8_t { target_copy, predictor_copy };
// What the producer's certificate proves. full_t: a T-grid boundary of a full-T unit run alone in its owner
// (partition-bound proof). row_class: a 128-row class boundary whose rows were all computed by class units
// (qwen_row_class_unit) that the batch scheduler could not group, cohort or nest (owner-set proof; the consumer
// re-proves its own continuation row by row).
enum class RestoreLineageKind : std::uint8_t { full_t, row_class };
struct RestoreCopy { RestoreOp op=RestoreOp::target_copy; std::uint64_t bytes=0; };
// Entry lineage as stored by the producer: key, position, and the producer's T-owner class.
struct RestoreEntryLineage {
    std::string key;
    std::uint64_t position=0;
    bool producer_full_t=false;   // captured by a full-T unit
    bool producer_alone=false;    // not grouped / not in a cohort / not nested at capture
    bool producer_in_owner=false; // the T owner wrote it
    RestoreLineageKind kind=RestoreLineageKind::full_t;
};
// Facts about this slot's own cold plan, supplied by the app (qwen_suffix_solo_class etc.).
struct RestoreSlotFacts {
    std::uint64_t claimed_position=0;   // position the slot's lookup resolved to
    std::uint64_t grid_rows=0;          // slot's T grid
    bool suffix_class_equal=false;      // restored suffix class == this slot's cold-plan suffix class
    bool grouped=false, cohort=false, nested=false; // scheduler shapes that invalidate the class
    bool predictor_required=false;      // MTP predictor state must be restored with the target
    std::uint64_t class_grid_rows=0;    // row-class grid (128) for a row_class entry; full_t uses grid_rows
    // L1 (explicit opt-in): the app proved that the resumed suffix runs the SAME units as the cold suffix, and its
    // scheduler runs a grouped / cohort unit with the per-row arithmetic of that unit alone (the grouped prefill
    // invariant). Then grouping and cohorting are scheduling only for this slot. Nesting is never covered.
    bool grouped_suffix_proven=false;
};
struct RestoreSlotRequest {
    std::uint32_t slot=0;
    RestoreEntryLineage entry;
    std::vector<RestoreCopy> copies;    // issue order proposed by the entry
    RestoreSlotFacts facts;
};
enum class RestoreRefusal : std::uint8_t {
    none, duplicate_slot, producer_not_full_t_alone, lineage_position_mismatch, boundary_off_grid,
    suffix_class_differs, grouped_or_cohort_or_nested, copy_order_invalid, predictor_missing, no_copies
};
inline const char* restore_refusal_name(RestoreRefusal r) noexcept {
    switch(r) {
        case RestoreRefusal::none: return "none";
        case RestoreRefusal::duplicate_slot: return "duplicate-slot";
        case RestoreRefusal::producer_not_full_t_alone: return "producer-not-full-t-alone-in-owner";
        case RestoreRefusal::lineage_position_mismatch: return "lineage-position-mismatch";
        case RestoreRefusal::boundary_off_grid: return "boundary-off-slot-grid";
        case RestoreRefusal::suffix_class_differs: return "suffix-class-differs-from-cold-plan";
        case RestoreRefusal::grouped_or_cohort_or_nested: return "grouped-cohort-or-nested-suffix";
        case RestoreRefusal::copy_order_invalid: return "copy-order-invalid";
        case RestoreRefusal::predictor_missing: return "predictor-copy-missing";
        case RestoreRefusal::no_copies: return "no-copies";
    }
    return "unknown";
}
struct SlotRestorePlan {
    std::uint32_t slot=0;
    std::string key;
    std::uint64_t position=0;
    std::vector<RestoreCopy> copies;    // target copies then the predictor copy, per-slot order
    RestoreRefusal refusal=RestoreRefusal::none;
    [[nodiscard]] bool admitted() const noexcept { return refusal==RestoreRefusal::none; }
    [[nodiscard]] bool rollback() const noexcept { return !admitted(); } // release lease, cold recompute this slot only
};
// Lineage + suffix-class half of the preflight (no copy list needed: usable at lookup time).
inline RestoreRefusal preflight_slot_suffix(const RestoreEntryLineage& e,const RestoreSlotFacts& f) noexcept {
    // full_t: producer_full_t = a full-T unit; row_class: producer_full_t = every producer unit is a class unit.
    if(!e.producer_full_t || !e.producer_alone || !e.producer_in_owner) return RestoreRefusal::producer_not_full_t_alone;
    if(e.position==0 || e.position!=f.claimed_position) return RestoreRefusal::lineage_position_mismatch;
    const auto grid=e.kind==RestoreLineageKind::row_class?f.class_grid_rows:f.grid_rows;
    if(!grid || e.position%grid) return RestoreRefusal::boundary_off_grid;
    if(f.nested || ((f.grouped || f.cohort) && !f.grouped_suffix_proven)) return RestoreRefusal::grouped_or_cohort_or_nested;
    if(!f.suffix_class_equal) return RestoreRefusal::suffix_class_differs;
    return RestoreRefusal::none;
}
// Full single-slot preflight against the slot's cold plan. Order of checks is the reported reason.
inline RestoreRefusal preflight_slot_restore(const RestoreSlotRequest& r) noexcept {
    const auto& f=r.facts;
    if(const auto s=preflight_slot_suffix(r.entry,f); s!=RestoreRefusal::none) return s;
    if(r.copies.empty()) return RestoreRefusal::no_copies;
    // Order: every target copy, then (exactly one) predictor copy last. Predictor never precedes a target copy.
    std::size_t predictors=0; bool seen_predictor=false;
    for(const auto& c:r.copies) {
        if(c.op==RestoreOp::predictor_copy) {++predictors;seen_predictor=true;}
        else if(seen_predictor || c.bytes==0) return RestoreRefusal::copy_order_invalid;
    }
    if(predictors>1 || (predictors==0 && f.predictor_required)) return predictors?RestoreRefusal::copy_order_invalid:RestoreRefusal::predictor_missing;
    if(predictors==1 && !f.predictor_required) return RestoreRefusal::copy_order_invalid;
    if(r.copies.front().op!=RestoreOp::target_copy) return RestoreRefusal::copy_order_invalid;
    return RestoreRefusal::none;
}
struct GroupedRestorePlan {
    std::vector<SlotRestorePlan> slots; // request order; each slot independent
    [[nodiscard]] std::size_t admitted_count() const noexcept {
        return static_cast<std::size_t>(std::count_if(slots.begin(),slots.end(),[](const auto& s){return s.admitted();}));
    }
};
// Builds one plan per slot. A failing slot never blocks or alters the others. A slot id appearing twice
// is refused for every occurrence after the first (one lease and one stream per slot).
inline GroupedRestorePlan plan_grouped_restore(const std::vector<RestoreSlotRequest>& requests) {
    GroupedRestorePlan plan; plan.slots.reserve(requests.size());
    std::vector<std::uint32_t> seen;
    for(const auto& r:requests) {
        SlotRestorePlan s; s.slot=r.slot; s.key=r.entry.key; s.position=r.entry.position;
        if(std::find(seen.begin(),seen.end(),r.slot)!=seen.end()) s.refusal=RestoreRefusal::duplicate_slot;
        else {
            seen.push_back(r.slot);
            s.refusal=preflight_slot_restore(r);
            if(s.admitted()) s.copies=r.copies;
        }
        plan.slots.push_back(std::move(s));
    }
    return plan;
}
// Production cohort of one batch runner: every slot's cache session admits its restore here, through
// plan_grouped_restore over the restores the runner's slots still hold, before any device write. A slot holds at
// most one admitted restore (one lease, one stream, one destination); a second admission for a held slot id (two
// sessions bound to one slot) is refused as duplicate-slot and recomputes cold. The ticket frees only its own slot
// (completion, rollback, cancel or the slot's next request); the other slots' admitted plans are untouched.
class GroupedRestoreLedger {
    mutable std::mutex mutex_;
    std::vector<RestoreSlotRequest> held_;
    void release(std::uint32_t slot) noexcept {
        std::lock_guard lock(mutex_);
        for(auto it=held_.begin();it!=held_.end();++it) if(it->slot==slot) {held_.erase(it);return;}
    }
public:
    class Ticket {
        friend class GroupedRestoreLedger;
        GroupedRestoreLedger* ledger_=nullptr;
        std::uint32_t slot_=0;
        Ticket(GroupedRestoreLedger* ledger,std::uint32_t slot) noexcept : ledger_(ledger), slot_(slot) {}
    public:
        Ticket() = default;
        Ticket(const Ticket&) = delete;
        Ticket& operator=(const Ticket&) = delete;
        Ticket(Ticket&& other) noexcept : ledger_(std::exchange(other.ledger_,nullptr)), slot_(other.slot_) {}
        Ticket& operator=(Ticket&& other) noexcept {
            if(this!=&other) {reset();ledger_=std::exchange(other.ledger_,nullptr);slot_=other.slot_;}
            return *this;
        }
        ~Ticket() {reset();}
        void reset() noexcept {if(ledger_) std::exchange(ledger_,nullptr)->release(slot_);}
        [[nodiscard]] explicit operator bool() const noexcept {return ledger_!=nullptr;}
        [[nodiscard]] std::uint32_t slot() const noexcept {return slot_;}
    };
    // The verdict for `request` as the last member of the cohort the held restores form; admitted -> held.
    [[nodiscard]] std::pair<SlotRestorePlan,Ticket> admit(RestoreSlotRequest request) {
        std::lock_guard lock(mutex_);
        auto cohort=held_;
        cohort.push_back(request);
        auto plan=plan_grouped_restore(cohort);
        auto verdict=std::move(plan.slots.back());
        if(!verdict.admitted()) return {std::move(verdict),Ticket{}};
        held_.push_back(std::move(request));
        return {std::move(verdict),Ticket(this,held_.back().slot)};
    }
    [[nodiscard]] std::size_t held() const {std::lock_guard lock(mutex_);return held_.size();}
};
// Two-phase issuance of one cohort (backend-neutral). Phase 1 (plan + reserve) already happened: every member holds an
// admitted ledger ticket and nothing was written. Phase 2 issues every member's copies back to back, fences ONCE, then
// commits each member (the predictor frontier is the last step of a member's commit). A member that fails to issue or
// commit, or is cancelled, is rolled back ALONE after the fence (lease released, cold recompute); the others keep their
// restore. A fence failure leaves every issued destination indeterminate: no commit, no rollback, `indeterminate` set
// and the caller retires/quarantines through its fatal path.
enum class RestoreOutcome : std::uint8_t {restored, issue_failed, commit_failed, cancelled_before_issue, cancelled_after_issue, fence_failed};
inline const char* restore_outcome_name(RestoreOutcome o) noexcept {
    switch(o) {
        case RestoreOutcome::restored: return "restored";
        case RestoreOutcome::issue_failed: return "issue-failed";
        case RestoreOutcome::commit_failed: return "commit-failed";
        case RestoreOutcome::cancelled_before_issue: return "cancelled-before-issue";
        case RestoreOutcome::cancelled_after_issue: return "cancelled-after-issue";
        case RestoreOutcome::fence_failed: return "fence-failed";
    }
    return "unknown";
}
struct TwoPhaseRestoreResult {
    std::vector<RestoreOutcome> outcome;
    unsigned fences=0;
    bool indeterminate=false;
    // First exception thrown by issue/cancelled/commit/rollback. The driver never leaves with copies in flight: it
    // stops issuing, fences what was issued, rolls back every written member and returns; the caller retires through
    // its fatal path (rethrow) after handling `indeterminate`.
    std::exception_ptr fatal;
};
// issue(i)->bool (false: failed, copies may be in flight), cancelled(i)->bool, fence()->bool, commit(i)->bool,
// rollback(i,outcome) (called after the fence, only for a member whose destination may have been written).
// Every exit after an issue passes the fence (also when a callback throws): no destination or pinned source is
// released while a copy of this cohort may still run.
template<class Issue,class Cancelled,class Fence,class Commit,class Rollback>
TwoPhaseRestoreResult execute_two_phase_restore(std::size_t members,Issue&& issue,Cancelled&& cancelled,Fence&& fence,
    Commit&& commit,Rollback&& rollback) {
    TwoPhaseRestoreResult result;
    result.outcome.assign(members,RestoreOutcome::restored);
    std::vector<char> issued(members,0);
    // A throw abandons the cohort: written members roll back after the fence, unissued members never issue. Members
    // below `from` keep their outcome (already committed). Allocation-free, so the rollbacks below always run.
    const auto abandon=[&](std::size_t failed,RestoreOutcome failed_outcome,std::size_t from) noexcept {
        result.fatal=std::current_exception();
        for(std::size_t j=from;j<members;++j) {
            auto& o=result.outcome[j];
            if(j==failed) o=failed_outcome;
            else if(o==RestoreOutcome::restored) o=issued[j]?RestoreOutcome::cancelled_after_issue:RestoreOutcome::cancelled_before_issue;
        }
    };
    std::size_t next=0;
    try {
        for(;next<members;++next) {
            if(cancelled(next)) {result.outcome[next]=RestoreOutcome::cancelled_before_issue;continue;}
            issued[next]=1;
            if(!issue(next)) result.outcome[next]=RestoreOutcome::issue_failed;
        }
    } catch(...) {
        abandon(next,issued[next]?RestoreOutcome::issue_failed:RestoreOutcome::cancelled_before_issue,0);
    }
    if(std::find(issued.begin(),issued.end(),char{1})!=issued.end()) {
        ++result.fences;
        bool fenced=false;
        try {fenced=fence();} catch(...) {if(!result.fatal) result.fatal=std::current_exception();}
        if(!fenced) {
            result.indeterminate=true;
            for(std::size_t i=0;i<members;++i) if(issued[i]) result.outcome[i]=RestoreOutcome::fence_failed;
            return result;
        }
    }
    if(!result.fatal) {
        std::size_t i=0;
        try {
            for(;i<members;++i) {
                if(result.outcome[i]!=RestoreOutcome::restored) continue;
                if(cancelled(i)) result.outcome[i]=RestoreOutcome::cancelled_after_issue;
                else if(!commit(i)) result.outcome[i]=RestoreOutcome::commit_failed;
            }
        } catch(...) {
            // Members before i committed and keep their outcome; i and the rest roll back. The copies were fenced above.
            abandon(i,RestoreOutcome::commit_failed,i);
        }
    }
    for(std::size_t i=0;i<members;++i) {
        const auto o=result.outcome[i];
        if(o==RestoreOutcome::issue_failed || o==RestoreOutcome::commit_failed || o==RestoreOutcome::cancelled_after_issue) {
            try {rollback(i,o);} catch(...) {if(!result.fatal) result.fatal=std::current_exception();}
        }
    }
    return result;
}
} // namespace strix
