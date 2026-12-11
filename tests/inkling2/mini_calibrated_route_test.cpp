#include "inkling2/inkling2_mini_weight_options.hpp"
#include "strix/profile/admission.hpp"

#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace mini = strix::inkling2;
namespace profile = strix::profile;

namespace {

void require(bool passed, const char* detail) {
    if (!passed) throw std::runtime_error(detail);
}

void test_calibrated_decline() {
    const profile::Decline declined{"inkling2-mini-test-lever@1", "1", "0", profile::DeclineOrigin::load,
                                    profile::decline_regime("decode", 8192, 1), "measured on HIP gfx1151 only"};
    profile::Entry requested;
    requested.status = profile::Status::explicit_env;
    std::ostringstream receipt;
    bool rejected = false;
    try {
        profile::decline_admission(declined, &requested, receipt);
    } catch (const std::invalid_argument& error) {
        auto refused = declined;
        refused.effective.clear();
        rejected = error.what() == profile::decline_line(refused);
    }
    require(rejected && receipt.str().empty() && profile::process_declines().snapshot().empty(),
            "explicit declined load aborts and does not record an incumbent execution");

    profile::Entry automatic;
    automatic.status = profile::Status::set;
    profile::decline_admission(declined, &automatic, receipt);
    const auto rows = profile::process_declines().snapshot();
    require(rows.size() == 1 && rows.front() == declined && receipt.str() == profile::decline_line(declined) + '\n',
            "a declined profile selection records the incumbent");
    profile::process_declines().clear();
}

}  // namespace

int main() {
    try {
        test_calibrated_decline();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    // A bound calibrated decode image serves every prompt emits-first: its final prompt token is a BF16 prefill row,
    // never a compact decode row on the held-back route, whatever the served route lever says.
    if (!mini::mini_served_prompt_emits_first(false, false, true)) {
        std::cerr << "a calibrated decode image met the held-back served prompt route\n";
        return 1;
    }
    if (mini::mini_served_prompt_emits_first(false, false, false) ||
        !mini::mini_served_prompt_emits_first(true, false, false) ||
        !mini::mini_served_prompt_emits_first(false, true, false)) {
        std::cerr << "the incumbent served prompt route changed\n";
        return 1;
    }
}
