#include "strix/dist/run_ahead.hpp"
#include "strix/exec/run_ahead.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <latch>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct MockExecutor {
    enum class Op { embed, exchange, select };
    struct Job {
        Op op;
        std::uint32_t operand;
        bool operator==(const Job&) const = default;
    };

    explicit MockExecutor(bool eager) : eager_(eager) {}

    void begin() { in_step_ = true; }
    void close() { in_step_ = false; }

    void enqueue(Op op, std::uint32_t operand) {
        jobs_.push_back({op, operand});
        if (eager_ && op == Op::exchange) sync();
    }

    void sync() {
        if (in_step_) {
            ++step_syncs_;
            require(eager_, "submission synchronized inside a step");
        }
        for (; completed_ < jobs_.size(); ++completed_) {
            const auto [op, operand] = jobs_[completed_];
            switch (op) {
            case Op::embed: state_ = operand + state_ * 13U; break;
            case Op::exchange: state_ = state_ * 31U + operand; break;
            case Op::select: ids_.push_back(state_ % operand); break;
            }
        }
    }

    std::vector<Job> jobs_;
    std::vector<std::uint32_t> ids_;
    std::uint32_t step_syncs_ = 0;
private:
    bool eager_;
    bool in_step_ = false;
    std::size_t completed_ = 0;
    std::uint32_t state_ = 0;
};

void compare_decode() {
    MockExecutor reference(true);
    MockExecutor tested(false);
    strix::exec::RunAheadSubmitter worker;
    const auto caller = std::this_thread::get_id();
    std::uint32_t token = 17U;
    constexpr std::uint32_t exchanges = 310U;
    constexpr std::size_t capacity = exchanges + 1U; // room for the final integrity seal
    constexpr std::uint32_t vocabulary = 1009U;
    std::uint64_t posted = 0;
    std::uint64_t retired = 0;
    for (unsigned step = 0; step < 8; ++step) {
        const auto input = token;
        reference.begin();
        reference.enqueue(MockExecutor::Op::embed, input);
        for (std::uint32_t exchange = 1; exchange <= exchanges; ++exchange)
            reference.enqueue(MockExecutor::Op::exchange, exchange);
        reference.enqueue(MockExecutor::Op::select, vocabulary);
        reference.close();
        reference.sync();

        auto embed = [&] {
            require(std::this_thread::get_id() != caller, "launch thread was bypassed");
            tested.begin();
            tested.enqueue(MockExecutor::Op::embed, input);
        };
        auto post = [&] {
            for (std::uint32_t exchange = 1; exchange <= exchanges; ++exchange) {
                require(strix::dist::run_ahead_slot_available(posted, retired, capacity), "unretired exchange capacity");
                ++posted;
                tested.enqueue(MockExecutor::Op::exchange, exchange);
            }
        };
        auto select = [&] {
            tested.enqueue(MockExecutor::Op::select, vocabulary);
            tested.close();
        };
        const auto launches = strix::exec::bind_launches(embed, post, select);
        worker.submit(launches);
        worker.retire();
        require(strix::dist::run_ahead_slot_available(posted, retired, capacity), "missing seal slot");
        ++posted;
        require(!strix::dist::run_ahead_slot_available(posted, retired, capacity), "full queue was admitted");
        retired = posted;
        tested.sync();
        require(tested.ids_ == reference.ids_, "decoded ids differ");
        token = tested.ids_.back();
    }
    require(tested.jobs_ == reference.jobs_, "launch order differs");
    require(tested.step_syncs_ == 0 && reference.step_syncs_ == 8U * exchanges, "unexpected synchronization count");
}

void check_failed_prefix() {
    strix::exec::RunAheadSubmitter worker;
    std::array<unsigned, 3> calls{};
    auto first = [&] { ++calls[0]; };
    auto fail = [&] {
        ++calls[1];
        throw std::runtime_error("mock launch error");
    };
    auto last = [&] { ++calls[2]; };
    const auto launches = strix::exec::bind_launches(first, fail, last);
    worker.submit(launches);
    bool rejected = false;
    try {
        worker.submit(launches);
    } catch (const std::logic_error&) {
        rejected = true;
    }
    bool failed = false;
    try {
        worker.retire();
    } catch (const std::runtime_error&) {
        failed = true;
    }
    require(rejected && failed && calls == std::array{1U, 1U, 0U}, "failed prefix was overwritten or replayed");
    worker.submit_and_retire(last);
    require(calls == std::array{1U, 1U, 1U}, "submitter could not retire a new step");
}

void check_late_wait() {
    strix::dist::RunAheadWake wake;
    std::latch snapped(1);
    std::latch signaled(1);
    std::thread progress([&] {
        const auto epoch = wake.snapshot();
        snapped.count_down();
        signaled.wait();
        wake.wait(epoch);
    });
    snapped.wait();
    wake.signal();
    signaled.count_down();
    progress.join();
}

}  // namespace

int main() {
    try {
        compare_decode();
        check_failed_prefix();
        check_late_wait();
        std::cout << "run-ahead PASS syncs_inside=0 order=equal ids=equal failure=propagated wake=observed\n";
    } catch (const std::exception& error) {
        std::cerr << "run-ahead FAIL " << error.what() << '\n';
        return 1;
    }
}
