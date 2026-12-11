// S1 device memcmp probe: old shared-expert form (gate, up as two R=8 launches; down
// R=8) vs new (one SplitRows launch over 2*I rows; down at the policy R) on random
// Q8_0 weights. Prints one PASS/FAIL line. Args: [hidden intermediate seed], default
// Qwen4-35B-A3B 2048 512 and seeds 1..4; Flash Next shape 2560 640 is also checked.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>

namespace strix {
std::uint64_t hip_shared_fused_gateup_identity_probe(std::uint32_t hidden, std::uint32_t intermediate, std::uint32_t seed);
}

int main(int argc, char** argv) {
    try {
        std::uint64_t diff = 0;
        if (argc == 4) {
            diff = strix::hip_shared_fused_gateup_identity_probe(static_cast<std::uint32_t>(std::strtoul(argv[1], nullptr, 10)),
                static_cast<std::uint32_t>(std::strtoul(argv[2], nullptr, 10)), static_cast<std::uint32_t>(std::strtoul(argv[3], nullptr, 10)));
        } else {
            for (std::uint32_t seed = 1U; seed <= 4U; ++seed) {
                diff += strix::hip_shared_fused_gateup_identity_probe(2048U, 512U, seed);
                diff += strix::hip_shared_fused_gateup_identity_probe(2560U, 640U, seed);
            }
        }
        std::printf("%s shared fused gate+up/down memcmp differing_bytes=%llu\n", diff == 0U ? "PASS" : "FAIL",
            static_cast<unsigned long long>(diff));
        return diff == 0U ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& e) {
        std::printf("FAIL shared fused gate+up/down probe error: %s\n", e.what());
        return EXIT_FAILURE;
    }
}
