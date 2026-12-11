// Same-build TP2 / two-pair decode qualification. Run one process per rank.
#include "strix/dist/communicator_hip.hpp"
#include "strix/dist/open_transport.hpp"
#include "strix/pair/tp_binding.hpp"
#include "strix/serve/resident_session.hpp"

#if defined(STRIX_TP_GATE_MINIMAX)
#include "strix/minimax/engine.hpp"
#else
#include "strix/glm/engine.hpp"
#endif

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace dist = strix::dist;
namespace pair = strix::pair;
using strix::serve::resident::fnv1a64_bytes;

#if defined(STRIX_TP_GATE_MINIMAX)
namespace model = strix::model_data::minimax_m3_1_flash;
namespace engine = strix::minimax::engine;
constexpr std::uint32_t seam_width = static_cast<std::uint32_t>(2 * model::dims::hidden);
constexpr std::uint64_t group_plan = 0x4d4d4531ULL;

auto load(engine::Options options, dist::Communicator& comm, const pair::TpBinding& stage) {
    auto runtime = stage.grouped ? std::make_unique<engine::Engine>(std::move(options), comm, stage)
                                 : std::make_unique<engine::Engine>(std::move(options), comm);
    runtime->load();
    return runtime;
}

auto logits(engine::Engine& runtime, unsigned rows) { return runtime.last_logits(rows); }

std::uint64_t state(engine::Engine& runtime, unsigned slot, std::uint64_t pos, unsigned begin, unsigned end) {
    const auto layer_bytes = static_cast<std::size_t>(pos) * strix::minimax::kv::layer_row_bytes;
    std::vector<std::byte> bytes((end - begin) * layer_bytes);
    runtime.export_rows_layers(slot, 0, pos, begin, end, bytes.data());
    return fnv1a64_bytes(bytes.data(), bytes.size());
}
#else
namespace model = strix::model_data::glm_5_3_flash;
namespace engine = strix::glm::engine;
constexpr std::uint32_t seam_width = static_cast<std::uint32_t>(model::dims::hidden * model::extras::hyper_connections::rank);
constexpr std::uint64_t group_plan = 0x474c4d35ULL;

auto load(engine::Options options, dist::Communicator& comm, const pair::TpBinding& stage) {
    options.spec = options.mtp = options.decode_xfer = false;
    auto runtime = stage.grouped ? std::make_unique<engine::Engine>(std::move(options), &comm, stage)
                                 : std::make_unique<engine::Engine>(std::move(options), &comm);
    runtime->load();
    return runtime;
}

auto logits(engine::Engine& runtime, unsigned rows) {
    std::vector<float> bytes(std::size_t{rows} * runtime.vocab_slice());
    if (hipMemcpy(bytes.data(), runtime.last_logits(), bytes.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess)
        throw std::runtime_error("read grouped gate logits");
    return bytes;
}

std::uint64_t state(engine::Engine& runtime, unsigned slot, std::uint64_t pos, unsigned begin, unsigned end) {
    const auto bytes = runtime.state_bytes_layers(slot, pos, begin, end);
    return fnv1a64_bytes(bytes.data(), bytes.size());
}
#endif

constexpr auto layers = static_cast<std::uint32_t>(model::dims::layers);
constexpr auto reference_world = static_cast<std::uint32_t>(model::pair::world);

unsigned number(std::string_view value) {
    unsigned n = 0;
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), n);
    if (error != std::errc{} || end != value.data() + value.size()) throw std::invalid_argument("expected an unsigned integer");
    return n;
}

std::unique_ptr<dist::Communicator> open(const char* transport, const dist::Group& group, std::size_t bytes) {
    auto link = dist::open_pair(transport, group.rank);
    return std::make_unique<dist::Communicator>(group, std::move(link.host), bytes);
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc < 9) throw std::invalid_argument("usage: gate reference|grouped MODEL RANK CUT PAIR_LINK SEAM_LINK|- C1_OR_C8 TOKEN...");
    const std::string_view arm = argv[1];
    if (arm != "reference" && arm != "grouped") throw std::invalid_argument("expected reference or grouped");
    const bool grouped = arm == "grouped";
    const auto rank = number(argv[3]), cut = number(argv[4]), count = number(argv[7]);
    if (count != 1U && count != 8U) throw std::invalid_argument("use 1 or 8 decode slots");
    const auto split = pair::tp_cut(cut, layers, reference_world);
    pair::partition::Partition tensor;
    tensor.form = pair::partition::Form::tensor;
    tensor.admissible = true;
    tensor.groups = {{0U, layers, split.groups.front().ranks}};
    // Validate the cut on both arms before opening either link.
    (void)pair::bind_tp(split, 0, layers, reference_world);
    const auto stage = pair::bind_tp(grouped ? split : tensor, rank, layers, reference_world);
    const bool leader = grouped && stage.rank == 0U;
    const bool has_seam = std::string_view(argv[6]) != "-";
    if (leader != has_seam) throw std::invalid_argument("only grouped leaders need a seam link");
    std::vector<unsigned> tokens;
    for (int i = 8; i < argc; ++i) {
        const auto token = number(argv[i]);
        if (token >= static_cast<unsigned>(model::dims::vocab)) throw std::invalid_argument("token outside model vocabulary");
        tokens.push_back(token);
    }

    std::vector<float> seam(std::size_t{count} * seam_width), unused(seam.size());
    const auto bytes = std::as_writable_bytes(std::span(seam));
    const auto padding = std::as_bytes(std::span(unused));
    const std::uint64_t epoch = grouped ? (2ULL * cut + stage.head) : 1U;
    auto peer = open(argv[5], {stage.rank, stage.world, epoch, group_plan}, bytes.size());
    const dist::PairAbortOnUnwind abort_peer(&peer->transport(), stage.rank);
    std::unique_ptr<dist::Communicator> seam_link;
    if (leader) seam_link = open(argv[6], {stage.head ? 1U : 0U, reference_world, cut, 0x5345414dULL}, bytes.size());
    const dist::PairAbortOnUnwind abort_seam(seam_link ? &seam_link->transport() : nullptr, stage.head ? 1U : 0U);

    engine::Options options;
    options.model_dir = argv[2];
    options.rank = stage.rank;
    options.world = stage.world;
    options.slots = count;
    options.capacity = (tokens.size() + 3U) / 4U * 4U;
    options.max_rows = options.step_rows = 8;
    auto runtime = load(std::move(options), *peer, stage);
    std::vector<engine::Row> rows(count);
    for (std::size_t pos = 0; pos < tokens.size(); ++pos) {
        for (unsigned slot = 0; slot < count; ++slot) rows[slot] = {slot, tokens[(pos + slot) % tokens.size()], pos};
        const dist::Tag tag{static_cast<std::uint32_t>(dist::TagKind::control), cut, pos};
        if (grouped && stage.head) {
            if (leader) seam_link->exchange_host(padding, bytes, tag);
            if (leader) peer->exchange_host(bytes, {}, tag);
            else peer->exchange_host(padding, bytes, tag);
        }
        const auto ids = grouped ? runtime->step_group(rows, stage, seam) : runtime->step(rows);
        if (grouped && !stage.head && leader) seam_link->exchange_host(bytes, {}, tag);
        if (stage.head) {
            const auto scores = logits(*runtime, count);
            std::printf("logits pos=%zu local_rank=%u ids=%016llx logits=%016llx\n", pos, stage.rank,
                        static_cast<unsigned long long>(fnv1a64_bytes(ids.data(), ids.size() * sizeof(ids[0]))),
                        static_cast<unsigned long long>(fnv1a64_bytes(scores.data(), scores.size() * sizeof(scores[0]))));
        }
    }
    const auto print_state = [&](unsigned begin, unsigned end) {
        for (unsigned slot = 0; slot < count; ++slot)
            std::printf("state layers=%u-%u local_rank=%u slot=%u state=%016llx\n", begin, end, stage.rank, slot,
                        static_cast<unsigned long long>(state(*runtime, slot, tokens.size(), begin, end)));
    };
    if (grouped) print_state(stage.layer_begin, stage.layer_end);
    else {
        print_state(0, cut);
        print_state(cut, layers);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 2;
}
