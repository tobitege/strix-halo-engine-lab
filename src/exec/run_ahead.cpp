#include "strix/exec/run_ahead.hpp"

#include <stdexcept>
#include <utility>

namespace strix::exec {

RunAheadSubmitter::RunAheadSubmitter() : thread_([this] { run(); }) {}

RunAheadSubmitter::~RunAheadSubmitter() {
    if (busy_) retired_.acquire();
    stopping_ = true;
    ready_.release();
    thread_.join();
}

void RunAheadSubmitter::submit(std::span<const BorrowedLaunch> launches) {
    if (busy_) throw std::logic_error("run-ahead: previous submission has not retired");
    if (launches.empty()) throw std::invalid_argument("run-ahead: empty launch array");
    launches_ = launches;
    busy_ = true;
    ready_.release();
}

void RunAheadSubmitter::retire() {
    if (!busy_) throw std::logic_error("run-ahead: no outstanding submission");
    retired_.acquire();
    busy_ = false;
    launches_ = {};
    if (auto failure = std::exchange(failure_, {})) std::rethrow_exception(failure);
}

void RunAheadSubmitter::run() {
    for (;;) {
        ready_.acquire();
        if (stopping_) return;
        try {
            for (const auto& launch : launches_) launch();
        } catch (...) {
            failure_ = std::current_exception();
        }
        retired_.release();
    }
}

}  // namespace strix::exec
