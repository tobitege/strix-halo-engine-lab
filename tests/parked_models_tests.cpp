#include "strix/serve/parked_models.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace {
void check(bool ok, int line) {
    if (ok) return;
    std::fprintf(stderr, "parked model cache check failed on line %d\n", line);
    std::exit(EXIT_FAILURE);
}
#define CHECK(expression) check((expression), __LINE__)

struct Worker {
    Worker(unsigned label, std::vector<unsigned>& ended) : id(label), ends(ended) {}
    ~Worker() { ends.push_back(id); }
    unsigned id;
    std::vector<unsigned>& ends;
};
}  // namespace

int main() {
    std::vector<unsigned> ended;
    strix::serve::ParkedModels<Worker> off;
    strix::serve::ParkedModels<Worker> cache(90, 10);
    auto first = std::make_unique<Worker>(1U, ended);
    CHECK(!off.can_suspend(1, 100));
    CHECK(!cache.can_suspend(50, std::nullopt));
    CHECK(!cache.can_suspend(50, 59));
    CHECK(cache.can_suspend(50, 60));
    CHECK(!cache.store("a", first, 50, 9) && first);
    CHECK(cache.store("a", first, 50, 10) && !first);
    auto second = std::make_unique<Worker>(2U, ended);
    CHECK(cache.store("b", second, 40, 10));
    auto reopened = cache.take("a");
    CHECK(reopened && reopened->id == 1U && !cache.take("a") && cache.retained_bytes() == 40);
    CHECK(cache.store("a", reopened, 50, 10));
    auto third = std::make_unique<Worker>(3U, ended);
    CHECK(cache.store("c", third, 30, 10));
    CHECK(cache.retained_bytes() == 80 && ended == std::vector<unsigned>{2U});
    auto replacement = std::make_unique<Worker>(4U, ended);
    CHECK(cache.store("a", replacement, 60, 10));
    CHECK(cache.retained_bytes() == 90 && (ended == std::vector<unsigned>{2U, 1U}));
    unsigned probes = 0;
    CHECK(cache.reclaim([&] { return std::optional<std::uint64_t>(++probes == 1U ? 9U : 10U); }) == 1U);
    CHECK(cache.size() == 1 && cache.retained_bytes() == 60 && (ended == std::vector<unsigned>{2U, 1U, 3U}));
    CHECK(cache.reclaim([] { return std::optional<std::uint64_t>{}; }) == 0);
    CHECK(cache.take("a")->id == 4U && cache.retained_bytes() == 0);
}
