// The per-prompt pf_wmma scope of the GLM rank CLI never shadows an explicit STRIX_GLM_PF_WMMA (the served route
// installs its per-prompt policy only when the switch is unset): mode "unset" checks the profile selection both ways,
// mode "explicit1" / "explicit0" check that the scope leaves the explicit value in force on the submission thread.
#include "glm/prefill/glm_pf_wmma.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

namespace {
int failures = 0;
void check(bool pass, const char* what) {
    if (!pass) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}
void set_env(const char* name, const char* value) {
#ifdef _WIN32
    if (_putenv_s(name, value != nullptr ? value : "") != 0) throw std::runtime_error("environment setup failed");
#else
    if ((value != nullptr ? setenv(name, value, 1) : unsetenv(name)) != 0) throw std::runtime_error("environment setup failed");
#endif
}
}  // namespace

int main(int argc, char** argv) {
    namespace W = strix::glm::pf::wmma_x;
    if (argc != 2) return 2;
    const std::string_view mode(argv[1]);
    if (mode == "unset") {
        set_env("STRIX_GLM_PF_WMMA", nullptr);
        check(!W::explicit_switch() && !W::enabled(), "unset switch: exact outside a scope");
        {
            const W::ProfileScope scope(true);
            check(W::enabled() && W::configured(), "profile selection opens the bundle for the prompt");
        }
        {
            const W::ProfileScope scope(false);
            check(!W::enabled(), "profile decline keeps the exact cores");
        }
        check(!W::enabled(), "the scope ends with the prompt");
    } else if (mode == "explicit1" || mode == "explicit0") {
        const bool on = mode == "explicit1";
        set_env("STRIX_GLM_PF_WMMA", on ? "1" : "0");
        check(W::explicit_switch(), "explicit switch detected");
        for (const bool selected : {false, true}) {
            const W::ProfileScope scope(selected);
            check(W::enabled() == on && W::configured() == on, "explicit switch wins over the per-prompt selection");
        }
    } else {
        return 2;
    }
    if (failures != 0) return 1;
    std::puts("glm_pf_wmma_scope_host_tests: PASS");
    return 0;
}
