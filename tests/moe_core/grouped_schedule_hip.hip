// No-model fixture of the schedule (placement) trait of the HIP grouped microscaled BF16 tile at the Inkling 2 Mini expert
// shapes (gate_up 2304 x 2304 interleaved halves, down 2304 x 1152; 128 experts, top 8), NVFP4 and MXFP8, at decode
// and prefill row counts. Every schedule runs one WMMA chain per output over the K16 units in ascending order, so every
// arm must store the same bits. Deterministic skew covers both sides of the M16/M32 and panel boundaries. Compare the
// plain gate-up, activated gate-up and down projection byte for byte with the tall arm. Outputs start at a NaN sentinel
// to catch skipped rows. The automatic arm receives the dispatch's max and mean expert row bounds.
// With --bench: ms per visit (activated gate-up + down, the served form) per arm at rows 1 .. 2048, skewed routes, arms
// interleaved twice (A B C .. A B C ..), and GB/s over the distinct expert bytes. Exit 1 on a failed check.
// With --bench-sparse: the two gfx1151 sparse WMMA geometries.
// With --bench-sparse-v4: resident CSR/image, gate/up, down and combine on fixed routes.
// With --bench-pretile-fp16: same-bank BF16/FP16 ABBA and singleton identity, decode and prefill heights 1 .. 257.
// With --check-pretile-fp16-post-down: same-bank numerical check for the post-down policy.
// With STRIX_HIP_PREFILL_MOE_WIDE=1 the prefill heights from kPrefillWideMinRows run the TURBO wide tile (FP16 M128,
// ascending K16 chain): checked against the FP16 M64 program in the same mode (bounded difference, finite, bounds)
// instead of the singleton bits, and timed ABBA against it (m64_ms / m128_ms).
// With --bench-pretile-wide: resident NVFP4 at 16/32/64 decode rows and 257 prefill rows. Use a kernel trace to split
// each visit's time by stage. The first call of each shape compares complete results to the staged BF16 reference.
#include <hip/hip_runtime.h>
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "moe_core/grouped_dispatch.hpp"
#include "moe_core/grouped_microscaled.hpp"
#include "moe_core/device_grouped_plan.hpp"
#include "moe_core/hip_prefill_wide_tile.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace packed = strix::weight::microscaled;
namespace sf = strix::weight::scalar_float;
namespace grouped = strix::moe_core::grouped_microscaled;
namespace gemm = strix::core::f16_tile_gemm;
using strix::moe_core::device_grouped::ExpertWeights;
using Format = packed::MatrixFormat;

constexpr unsigned kExperts = 128U, kTopK = 8U, kHidden = 2304U, kInter = 1152U, kGate = 2U * kInter;
constexpr unsigned kVariants = 6U;  // route draws cycled per timed rep (distinct experts per rep, cold weights)
constexpr unsigned kMaxRows = 2048U, kMaxAssign = kMaxRows * kTopK;
constexpr unsigned kMaxTiles = kExperts + kMaxAssign / 256U;  // expert-major tiles split at kRowsPerTile
constexpr float kGateCap = 4.0F, kUpCap = 25.0F;

void require_hip(hipError_t status, const char* what) {
    if (status != hipSuccess) {
        std::cerr << "HIP failure: " << what << ": " << hipGetErrorString(status) << '\n';
        std::exit(2);
    }
}

std::uint16_t bf16(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7FFFU + ((u >> 16U) & 1U);
    return static_cast<std::uint16_t>(u >> 16U);
}

template <class T>
T* device_copy(const std::vector<T>& host) {
    T* p = nullptr;
    require_hip(hipMalloc(&p, host.size() * sizeof(T)), "malloc");
    require_hip(hipMemcpy(p, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice), "copy");
    return p;
}

struct Matrix {
    std::vector<std::uint8_t> codes, scales;
};

// Random valid codes; scales in a range that keeps every product finite.
Matrix make_matrix(Format f, unsigned rows, unsigned cols, std::mt19937& rng) {
    Matrix m;
    const bool nv = f == Format::nvfp4;
    m.codes.resize(std::size_t{rows} * (nv ? cols / 2U : cols));
    m.scales.resize(std::size_t{rows} * cols / (nv ? 16U : 32U));
    for (std::size_t i = 0; i < m.codes.size(); i += 4U) {
        const auto word = static_cast<std::uint32_t>(rng());
        for (std::size_t j = 0; j < 4U && i + j < m.codes.size(); ++j) {
            auto b = static_cast<std::uint8_t>(word >> (8U * j));
            if (!nv && (b & 0x7FU) == 0x7FU) b = static_cast<std::uint8_t>(b ^ 1U);  // no E4M3 NaN
            m.codes[i + j] = b;
        }
    }
    std::uniform_int_distribution<int> s4(0x20, 0x40), s8(118, 124);
    for (auto& s : m.scales) s = static_cast<std::uint8_t>(nv ? s4(rng) : s8(rng));
    return m;
}

struct Routes {
    std::vector<unsigned> ids;  // [rows][8] token-major
    unsigned distinct;
};

// Skewed (Zipf 0.9 over a shuffled expert order) top-8 draws without replacement per row.
Routes draw(unsigned rows, std::mt19937& rng, bool pin_expert = false) {
    std::vector<double> p(kExperts, 1.0);
    std::vector<unsigned> perm(kExperts);
    std::iota(perm.begin(), perm.end(), 0U);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (unsigned e = 0; e < kExperts; ++e) p[perm[e]] = 1.0 / std::pow(double(e + 1U), 0.9);
    Routes r{{}, 0U};
    std::vector<int> seen(kExperts, 0);
    for (unsigned row = 0; row < rows; ++row) {
        auto w = p;
        for (unsigned k = 0; k < kTopK; ++k) {
            std::discrete_distribution<unsigned> d(w.begin(), w.end());
            const unsigned e = pin_expert && k == 0U ? perm.front() : d(rng);
            w[e] = 0.0;
            r.ids.push_back(e);
            seen[e] = 1;
        }
    }
    r.distinct = static_cast<unsigned>(std::count(seen.begin(), seen.end(), 1));
    return r;
}

struct Experts {
    std::vector<ExpertWeights> host;  // device addresses
    double expert_bytes{};
};

Experts make_experts(Format f, std::mt19937& rng) {
    Experts F;
    const bool nv = f == Format::nvfp4;
    for (unsigned e = 0; e < kExperts; ++e) {
        const float outer = nv ? 0.75F + 0.001F * float(e) : 1.0F;
        const auto gu = make_matrix(f, kGate, kHidden, rng);
        const auto dn = make_matrix(f, kHidden, kInter, rng);
        const auto upload = [&](const Matrix& m, unsigned rows, unsigned cols, packed::RowOrder order) {
            return packed::PackedMatrix{device_copy(m.codes), device_copy(m.scales), rows, cols, outer, order};
        };
        F.host.push_back({upload(gu, kGate, kHidden, packed::RowOrder::interleaved_halves),
                          upload(dn, kHidden, kInter, packed::RowOrder::contiguous)});
        if (e == 0U) F.expert_bytes = double(gu.codes.size() + gu.scales.size() + dn.codes.size() + dn.scales.size());
    }
    return F;
}

struct Device {
    std::uint16_t *gu_in{}, *dn_in{}, *act{};
    float *gu_out{}, *dn_out{};
    grouped::TileRows *gu_tiles{}, *dn_tiles{};
};

Device make_device(unsigned assignments) {
    Device d;
    require_hip(hipMalloc(&d.gu_in, std::size_t{assignments} * kHidden * 2U), "m");
    require_hip(hipMalloc(&d.dn_in, std::size_t{assignments} * kInter * 2U), "m");
    require_hip(hipMalloc(&d.act, std::size_t{assignments} * kInter * 2U), "m");
    require_hip(hipMalloc(&d.gu_out, std::size_t{assignments} * kGate * 4U), "m");
    require_hip(hipMalloc(&d.dn_out, std::size_t{assignments} * kHidden * 4U), "m");
    require_hip(hipMalloc(&d.gu_tiles, kMaxTiles * sizeof(grouped::TileRows)), "m");
    require_hip(hipMalloc(&d.dn_tiles, kMaxTiles * sizeof(grouped::TileRows)), "m");
    return d;
}

// Expert-major tiles of one route draw over gathered rows.
struct Plan {
    std::vector<grouped::TileRows> gu, dn;
    std::vector<std::uint32_t> gather;
    unsigned max_rows{}, mean_rows{}, distinct{};  // mean_rows: ceil(assignments / experts), as the dispatch
};

Plan plan_of(const Experts& F, const Routes& r, unsigned rows, const Device& d, bool indirect = false) {
    Plan p;
    unsigned first = 0U;
    for (unsigned e = 0; e < kExperts; ++e) {
        unsigned n = 0U;
        for (unsigned row = 0; row < rows; ++row) {
            for (unsigned k = 0; k < kTopK; ++k) {
                if (r.ids[row * kTopK + k] != e) continue;
                ++n;
                if (indirect) p.gather.push_back(row);
            }
        }
        if (n == 0U) continue;
        for (unsigned left = n; left != 0U;) {  // expert-major tiles of at most kRowsPerTile rows
            const unsigned t = std::min(left, grouped::kRowsPerTile);
            p.max_rows = std::max(p.max_rows, t);
            p.gu.push_back({F.host[e].gate_up, d.gu_in + std::size_t{first} * kHidden,
                            d.gu_out + std::size_t{first} * kGate, kHidden, kGate, t});
            p.dn.push_back({F.host[e].down, d.dn_in + std::size_t{first} * kInter,
                            d.dn_out + std::size_t{first} * kHidden, kInter, kHidden, t});
            first += t;
            left -= t;
        }
    }
    p.mean_rows = (rows * kTopK + kExperts - 1U) / kExperts;
    p.distinct = r.distinct;
    return p;
}

void upload_plan(const Plan& p, const Device& d) {
    require_hip(hipMemcpy(d.gu_tiles, p.gu.data(), p.gu.size() * sizeof(grouped::TileRows), hipMemcpyHostToDevice), "t");
    require_hip(hipMemcpy(d.dn_tiles, p.dn.data(), p.dn.size() * sizeof(grouped::TileRows), hipMemcpyHostToDevice), "t");
}

grouped::Args plain_args(const grouped::TileRows* tiles, unsigned count, unsigned inputs, unsigned outputs, unsigned rows,
                         unsigned mean_rows) {
    grouped::Args a{};
    a.tiles = tiles;
    a.count = count;
    a.inputs = inputs;
    a.outputs = outputs;
    a.max_tile_rows = rows;
    a.mean_tile_rows = mean_rows;
    return a;
}

grouped::Args activated_args(const Plan& p, const Device& d) {
    auto a = plain_args(d.gu_tiles, unsigned(p.gu.size()), kHidden, kGate, p.max_rows, p.mean_rows);
    a.pair_rows = d.dn_tiles;
    a.rebase_from = d.dn_in;
    a.rebase_to = d.act;
    a.gate_cap = kGateCap;
    a.up_cap = kUpCap;
    return a;
}

// One schedule arm: the tile launch of grouped_microscaled with an explicit schedule (grid y = row slices of its CTA).
template <class Binding, class Sched>
void run(const grouped::Args& a) {
    const unsigned slices = grouped::tile_row_slices(a.max_tile_rows, grouped::kRowsPerTile, Sched::kRows);
    require_hip(gemm::gemm_packed_bf16<Binding, Sched>(a, a.inputs, a.outputs, a.count, nullptr, slices), "tile");
}

// Arms: the three schedule bodies through the tile launcher, and the public launchers with Schedule::automatic (the
// resolve_schedule path a binder takes).
constexpr unsigned kArms = 4U;
const char* const kArmNames[kArms] = {"tall", "staged", "narrow", "automatic"};

template <Format F, class Fn, class Public>
void with_arm(unsigned arm, Fn&& fn, Public&& pub) {
    switch (arm) {
    case 0: fn.template operator()<grouped::TallSchedule>(); break;
    case 1: fn.template operator()<gemm::IncumbentSchedule>(); break;
    case 2: fn.template operator()<grouped::NarrowSchedule>(); break;
    default: pub(); break;
    }
}

grouped::Args down_args(const Plan& p, const Device& d) {
    auto down = plain_args(d.dn_tiles, unsigned(p.dn.size()), kInter, kHidden, p.max_rows, p.mean_rows);
    down.rebase_from = d.dn_in;
    down.rebase_to = d.act;
    return down;
}

// The served form: activated gate-up (paired epilogue, BF16 activations into d.act) + down reading them.
template <Format F>
void visit(unsigned arm, const Plan& p, const Device& d) {
    with_arm<F>(
        arm,
        [&]<class S>() {
            run<grouped::ActivatedTileBinding<F, strix::moe_core::expert_activation::Form::softcapped_swiglu>, S>(activated_args(p, d));
            run<grouped::TileBinding<F>, S>(down_args(p, d));
        },
        [&]() {
            require_hip(grouped::launch_activated<F>(activated_args(p, d), nullptr), "activated");
            require_hip(grouped::launch<F>(down_args(p, d), nullptr), "down");
        });
}

template <Format F>
void plain(unsigned arm, const Plan& p, const Device& d) {
    const auto gu = plain_args(d.gu_tiles, unsigned(p.gu.size()), kHidden, kGate, p.max_rows, p.mean_rows);
    const auto dn = plain_args(d.dn_tiles, unsigned(p.dn.size()), kInter, kHidden, p.max_rows, p.mean_rows);
    with_arm<F>(
        arm,
        [&]<class S>() {
            run<grouped::TileBinding<F>, S>(gu);
            run<grouped::TileBinding<F>, S>(dn);
        },
        [&]() {
            require_hip(grouped::launch<F>(gu, nullptr), "gate_up");
            require_hip(grouped::launch<F>(dn, nullptr), "down");
        });
}

template <class T>
std::vector<T> host_copy(const T* p, std::size_t n) {
    std::vector<T> h(n);
    if (n != 0U) require_hip(hipMemcpy(h.data(), p, n * sizeof(T), hipMemcpyDeviceToHost), "d2h");
    return h;
}

bool finite_f32(const std::vector<float>& v) {
    return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
}
bool finite_bf16(const std::vector<std::uint16_t>& v) {
    return std::all_of(v.begin(), v.end(), [](std::uint16_t h) { return (h & 0x7F80U) != 0x7F80U; });
}

template <Format F>
bool check(const Experts& Fm, const Device& d, std::mt19937& rng) {
    const char* name = F == Format::nvfp4 ? "nvfp4" : "mxfp8";
    bool ok = true;
    for (unsigned rows : {1U, 2U, 8U, 16U, 17U, 32U, 33U, 48U, 64U, 128U, 512U}) {
        const auto r = draw(rows, rng, true);
        const auto p = plan_of(Fm, r, rows, d);
        upload_plan(p, d);
        const std::size_t A = std::size_t{rows} * kTopK;
        std::vector<float> ref_gu, ref_dn, ref_dn2;
        std::vector<std::uint16_t> ref_act;
        for (unsigned arm = 0; arm < kArms; ++arm) {
            require_hip(hipMemset(d.gu_out, 0xFF, A * kGate * 4U), "s");  // NaN sentinel
            require_hip(hipMemset(d.dn_out, 0xFF, A * kHidden * 4U), "s");
            plain<F>(arm, p, d);
            require_hip(hipDeviceSynchronize(), "plain");
            const auto gu = host_copy(d.gu_out, A * kGate);
            const auto dn = host_copy(d.dn_out, A * kHidden);
            require_hip(hipMemset(d.act, 0xFF, A * kInter * 2U), "s");
            require_hip(hipMemset(d.dn_out, 0xFF, A * kHidden * 4U), "s");
            visit<F>(arm, p, d);
            require_hip(hipDeviceSynchronize(), "visit");
            const auto act = host_copy(d.act, A * kInter);
            const auto dn2 = host_copy(d.dn_out, A * kHidden);
            const bool finite = finite_f32(gu) && finite_f32(dn) && finite_f32(dn2) && finite_bf16(act);
            if (arm == 0U) {
                ref_gu = gu, ref_dn = dn, ref_act = act, ref_dn2 = dn2;
            }
            const bool same = std::memcmp(gu.data(), ref_gu.data(), gu.size() * 4U) == 0 &&
                              std::memcmp(dn.data(), ref_dn.data(), dn.size() * 4U) == 0 &&
                              std::memcmp(act.data(), ref_act.data(), act.size() * 2U) == 0 &&
                              std::memcmp(dn2.data(), ref_dn2.data(), dn2.size() * 4U) == 0;
            const bool pass = finite && same;
            ok = ok && pass;
            std::cout << "check " << name << " rows " << rows << " max_tile_rows " << p.max_rows << " arm "
                      << kArmNames[arm] << (finite ? " finite" : " NONFINITE") << (same ? " same-bits" : " DIFFER")
                      << (pass ? " PASS" : " FAIL") << '\n';
        }
    }
    return ok;
}

template <Format F>
void bench(const Experts& Fm, const Device& d, std::mt19937& rng) {
    const char* name = F == Format::nvfp4 ? "nvfp4" : "mxfp8";
    hipEvent_t e0, e1;
    require_hip(hipEventCreate(&e0), "e");
    require_hip(hipEventCreate(&e1), "e");
    for (unsigned rows : {1U, 2U, 4U, 8U, 16U, 24U, 32U, 48U, 64U, 128U, 256U, 512U, 1024U, 2048U}) {
        std::vector<Plan> ps;
        double distinct = 0.0;
        for (unsigned v = 0; v < kVariants; ++v) {
            ps.push_back(plan_of(Fm, draw(rows, rng), rows, d));
            distinct += ps.back().distinct;
        }
        distinct /= kVariants;
        const auto time = [&](unsigned arm) {
            std::vector<float> ms;
            for (unsigned rep = 0; rep < 4U * kVariants; ++rep) {
                const auto& p = ps[rep % kVariants];
                upload_plan(p, d);
                require_hip(hipDeviceSynchronize(), "sync");
                require_hip(hipEventRecord(e0, nullptr), "rec");
                visit<F>(arm, p, d);
                require_hip(hipEventRecord(e1, nullptr), "rec");
                require_hip(hipEventSynchronize(e1), "sync");
                float t = 0.0F;
                require_hip(hipEventElapsedTime(&t, e0, e1), "el");
                if (rep >= kVariants) ms.push_back(t);  // the first round warms up
            }
            std::sort(ms.begin(), ms.end());
            return double(ms[ms.size() / 2U]);
        };
        double t[2][kArms];
        for (unsigned pass = 0; pass < 2U; ++pass)
            for (unsigned arm = 0; arm < kArms; ++arm) t[pass][arm] = time(arm);
        const double bytes = distinct * Fm.expert_bytes;
        for (unsigned arm = 0; arm < kArms; ++arm) {
            const double m = 0.5 * (t[0][arm] + t[1][arm]);
            std::cout << "bench " << name << " rows " << rows << " U " << distinct << " arm " << kArmNames[arm]
                      << " ms " << m << " (" << t[0][arm] << " / " << t[1][arm] << ") GB/s " << bytes / m * 1e-6
                      << " vs_tall " << m / (0.5 * (t[0][0] + t[1][0])) << '\n';
        }
    }
}

template <Format F, unsigned Waves>
void sparse_visit(const Plan& plan, const Device& d, const std::uint32_t* gather) {
    using Gate = grouped::IndirectRows<grouped::ActivatedTileBinding<
        F, strix::moe_core::expert_activation::Form::softcapped_swiglu>>;
    grouped::IndirectArgs gate{activated_args(plan, d), gather, d.gu_in};
    require_hip(grouped::register_wmma::launch_decode<Gate, Waves>(gate, nullptr), "sparse gate/up");
    require_hip(grouped::register_wmma::launch_decode<grouped::TileBinding<F>, Waves>(down_args(plan, d), nullptr),
                "sparse down");
}

template <Format F>
bool bench_sparse(const Experts& experts, const Device& d, std::mt19937& rng) {
    constexpr unsigned max_rows = grouped::kSparseDecodeRows;
    const char* format = F == Format::nvfp4 ? "nvfp4" : "mxfp8";
    std::uint32_t* gather = nullptr;
    hipEvent_t start, finish;
    require_hip(hipMalloc(&gather, max_rows * kTopK * sizeof(*gather)), "sparse gather");
    require_hip(hipEventCreate(&start), "sparse start event");
    require_hip(hipEventCreate(&finish), "sparse finish event");
    using Submit = void (*)(const Plan&, const Device&, const std::uint32_t*);
    const Submit submit[] = {sparse_visit<F, 1U>, sparse_visit<F, grouped::register_wmma::kSparseWorkgroupWaves>};
    const auto upload = [&](const Plan& p) {
        upload_plan(p, d);
        require_hip(hipMemcpy(gather, p.gather.data(), p.gather.size() * sizeof(*gather), hipMemcpyHostToDevice),
                    "sparse gather map");
    };
    bool ok = true;
    for (const unsigned rows : {1U, 2U, 4U, 7U, max_rows}) {
        const auto assignments = std::size_t{rows} * kTopK;
        std::vector<Plan> plans;
        double distinct = 0.0;
        for (unsigned variant = 0; variant < kVariants; ++variant) {
            auto& p = plans.emplace_back(plan_of(experts, draw(rows, rng, true), rows, d, true));
            distinct += p.distinct;
            upload(p);
            const auto capture = [&](Submit launch) {
                require_hip(hipMemset(d.act, 0xff, assignments * kInter * sizeof(*d.act)), "sparse activation sentinel");
                require_hip(hipMemset(d.dn_out, 0xff, assignments * kHidden * sizeof(*d.dn_out)), "sparse output sentinel");
                launch(p, d, gather);
                return std::pair(host_copy(d.act, assignments * kInter), host_copy(d.dn_out, assignments * kHidden));
            };
            const auto reference = capture(submit[0]);
            const auto candidate = capture(submit[1]);
            const bool down_equal = std::memcmp(reference.second.data(), candidate.second.data(),
                                                assignments * kHidden * sizeof(float)) == 0;
            if (reference.first != candidate.first || !down_equal ||
                !finite_bf16(candidate.first) || !finite_f32(candidate.second)) {
                std::cerr << "sparse identity FAIL " << format << " rows " << rows << " route " << variant << '\n';
                ok = false;
                break;
            }
        }
        if (!ok) break;
        distinct /= kVariants;
        std::cout << "sparse identity PASS " << format << " rows " << rows << " mean_distinct " << distinct << '\n';
        std::vector<float> ms[2][2];  // [arm][order]
        for (unsigned rep = 0; rep < 4U; ++rep) {
            for (const auto& p : plans) {
                upload(p);
                const unsigned order = rep % 2U;
                for (unsigned i = 0; i < 2U; ++i) {
                    const unsigned arm = i ^ order;
                    require_hip(hipEventRecord(start, nullptr), "sparse visit start");
                    submit[arm](p, d, gather);
                    require_hip(hipEventRecord(finish, nullptr), "sparse visit end");
                    require_hip(hipEventSynchronize(finish), "sparse event sync");
                    float elapsed = 0.0F;
                    require_hip(hipEventElapsedTime(&elapsed, start, finish), "sparse visit elapsed");
                    ms[arm][order].push_back(elapsed);
                }
            }
        }
        for (unsigned arm = 0; arm < 2U; ++arm) {
            const auto median = [](std::vector<float>& values) {
                std::ranges::sort(values);
                return values[values.size() / 2U];
            };
            const auto ab = median(ms[arm][0]), ba = median(ms[arm][1]);
            std::cout << "sparse bench " << format << " rows " << rows << " " << (arm == 0U ? "A" : "B")
                      << " ms/visit AB " << ab << " BA " << ba << " payload GB/s "
                      << 2e-6 * distinct * experts.expert_bytes / (double(ab) + double(ba)) << '\n';
        }
    }
    require_hip(hipEventDestroy(start), "destroy sparse start event");
    require_hip(hipEventDestroy(finish), "destroy sparse finish event");
    require_hip(hipFree(gather), "free sparse gather map");
    return ok;
}

namespace dispatch = strix::moe_core::grouped_dispatch;
namespace csr = strix::moe_core::device_grouped;

struct SparseCaps {
    static constexpr float gate = kGateCap, up = kUpCap;
};

template<Format F, bool Wide>
struct SparseConfig {
    static constexpr unsigned layers = 1U, experts = kExperts, top_k = kTopK;
    static constexpr unsigned hidden = kHidden, intermediate = kInter;
    static constexpr unsigned max_rows = Wide ? 257U : grouped::kSparseDecodeRows;
    using Activation = dispatch::SoftcappedSwigluBf16<SparseCaps>;
    using Combine = dispatch::Bf16Combine;
    static constexpr Format format(unsigned) { return F; }
};

template<Format F, bool Wide>
bool bench_sparse_resident(const Experts& expert_bank, const Device& d, std::mt19937& rng,
                           strix::lowprec::HipGroupedFp16 fp16_mode) {
    namespace device = strix::device::native;
    using C = SparseConfig<F, Wide>;
    using Planner = csr::Planner<kExperts, kTopK>;
    constexpr unsigned assignments = C::max_rows * kTopK;
    const auto src = host_copy(d.gu_in, std::size_t{C::max_rows} * kHidden);
    std::vector<float> input_host(src.size());
    std::ranges::transform(src, input_host.begin(), [](std::uint16_t bits) { return sf::u2f(std::uint32_t{bits} << 16U); });
    std::vector<float> weights_host(assignments);
    for (unsigned i = 0U; i < assignments; ++i)
        weights_host[i] = static_cast<float>(i % kTopK + 1U) / 64.0F;

    device::Buffer<ExpertWeights> matrices(kExperts);
    device::Buffer<float> input(src.size()), logits(C::max_rows * kExperts), bias(kExperts), output(src.size()),
        weights(assignments), assignment_weights(assignments);
    device::Buffer<unsigned> ids(assignments), status(C::max_rows), scratch(Planner::scratch_bytes(C::max_rows) / sizeof(unsigned)),
        offsets(kExperts + 1U), touched(kExperts), experts(assignments), begins(assignments + 1U),
        rows(assignments), slots(assignments), combine(assignments), count(1U), failure(1U);
    const auto upload = [](const auto& buffer, auto host) {
        device::copy(buffer.data(), host.data(), host.size_bytes(), device::host_to_device, nullptr);
        device::synchronize(nullptr);
    };
    upload(input, std::span(input_host));
    upload(weights, std::span(weights_host));
    upload(matrices, std::span(expert_bank.host));
    device::clear(status.data(), status.span().size_bytes(), nullptr);

    dispatch::RegisterScales scales{};
    dispatch::SparsePretile pretile{};
    std::optional<dispatch::RegisterScaleBank> scale_bank;
    std::optional<dispatch::SparsePretileBank> prepacked;
    if constexpr (F == Format::nvfp4) {
        const auto source = [&](unsigned) { return std::span(expert_bank.host); };
        if (grouped::register_wmma::sparse_scale_cache()) {
            scale_bank.emplace(1U, source, nullptr);
            scales = scale_bank->view(0U);
        }
        const bool wide = fp16_mode != strix::lowprec::HipGroupedFp16::off || dispatch::uses_wide_pretile();
        if (wide || grouped::register_wmma::sparse_pretile()) {
            prepacked.emplace(1U, source, matrices.span(), kExperts, nullptr, wide);
            pretile = prepacked->view(0U);
        }
    }

    const auto submit = [&](unsigned n, grouped::Schedule schedule,
                            grouped::Arithmetic arithmetic = grouped::Arithmetic::bf16) {
        const unsigned capacity = grouped::pretile_descriptor_rows(schedule) != 0U
            ? kMaxTiles : csr::tile_bound(n, kTopK, kExperts, dispatch::HipBackend::rows_per_tile);
        const auto select = [](std::span<const float>, std::span<const float>, dispatch::RouteBuffers, unsigned,
                               hipStream_t) { return hipSuccess; };
        return dispatch::enqueue_resident<C, dispatch::HipBackend>(
            0U, n, input.span(), logits.span().first(std::size_t{n} * kExperts), bias.span(), output.span(),
            {ids.span(), status.span(), scratch.span(), weights.span()}, matrices.span(),
            {offsets.data(), touched.data(), experts.data(), begins.data(), rows.data(), slots.data()},
            {assignment_weights.data(), combine.data(), d.gu_tiles, d.dn_tiles, count.data(), failure.data(), capacity},
            {{d.gu_in, std::size_t{assignments} * kHidden}, {d.gu_out, std::size_t{assignments} * kGate},
             {d.act, std::size_t{assignments} * kInter}, {}, nullptr, nullptr, scales, pretile, arithmetic},
            nullptr, dispatch::LogitExtent::exact, select, grouped::Decode::reference,
            strix::moe_core::grouped_w4a4::Activations::bf16, schedule);
    };
    hipEvent_t start{}, stop{};
    require_hip(hipEventCreate(&start), "resident sparse start");
    require_hip(hipEventCreate(&stop), "resident sparse stop");
    bool ok = true;
    if (fp16_mode != strix::lowprec::HipGroupedFp16::off) {
        const auto routes = draw(C::max_rows, rng, true);
        constexpr auto bf16 = grouped::Arithmetic::bf16;
        const bool post_down = fp16_mode == strix::lowprec::HipGroupedFp16::postweighted;
        const auto fp16 = post_down ? grouped::Arithmetic::pretile_fp16_post_down : grouped::Arithmetic::pretile_fp16;
        bool differed = false;
        // Decode (verify) passes above kPretileDecodeRows stay on FP16 too: a served pass height depends on request
        // timing, so an FP16/BF16 cliff there made a row's bits depend on its neighbours. Heights 65 and 257 run
        // as decode and as prefill; each must admit FP16 and match the singleton row bits.
        struct Height { unsigned rows; bool prefill; };
        for (const Height height : {Height{1U, false}, Height{2U, false}, Height{4U, false}, Height{8U, false},
                                        Height{9U, false}, Height{16U, false}, Height{17U, false}, Height{32U, false},
                                        Height{33U, false}, Height{64U, false}, Height{65U, false}, Height{65U, true},
                                        Height{C::max_rows, false}, Height{C::max_rows, true}}) {
            const unsigned n = height.rows;
            const bool prefill = height.prefill;
            const auto full_ids = std::span(routes.ids).first(n * kTopK);
            const bool wide_tile = prefill && grouped::register_wmma::prefill_wide_enabled() &&
                                   n >= grouped::kPrefillWideMinRows;
            const auto schedule = grouped::prefill_wide_schedule(
                grouped::pretile_schedule(n, prefill || n > grouped::kPretileDecodeRows), n, prefill, wide_tile);
            const auto program = dispatch::bind_pretile_program<C>(
                prefill ? grouped::Schedule::automatic : grouped::Schedule::sparse_decode, n, F,
                {.bf16 = {}, .fp32 = {}, .activation = {d.act, std::size_t{assignments} * kInter}, .sparse_pretile = pretile},
                {.activation = strix::lowprec::MatrixClass::bf16, .min_rows = 1U, .max_rows = 64U,
                 .register_wmma = false, .includes_verify = true, .hip_fp16 = fp16_mode}, prefill, false);
            if (program.arithmetic != fp16 || program.schedule != schedule) {
                std::cerr << "FP16 pretile admission failed at " << n << " rows prefill=" << prefill << '\n';
                ok = false;
                break;
            }
            const auto output_elements = std::size_t{n} * kHidden;
            upload(ids, full_ids);
            require_hip(hipMemset(output.data(), 0xff, output.span().size_bytes()), "FP16 sentinel");
            require_hip(submit(n, schedule, fp16), "FP16 batch");
            const auto actual = host_copy(output.data(), output_elements);
            const auto failure_code = host_copy(failure.data(), 1U)[0];
            {
                // Output fingerprint per row count: run-time levers that keep the bits print the same value.
                std::uint64_t fnv = 14695981039346656037ULL;
                for (const float x : actual) fnv = (fnv ^ std::bit_cast<std::uint32_t>(x)) * 1099511628211ULL;
                std::cout << "fp16 output rows=" << n << " prefill=" << prefill << " fnv=" << std::hex << fnv << std::dec << '\n';
            }
            // Gate: the straight-line and loop one-stage bodies give the same bits (same K16 order).
            for (const int straight : {0, 1}) {
                grouped::register_wmma::short_straight_override = straight;
                require_hip(hipMemset(output.data(), 0xff, output.span().size_bytes()), "FP16 sentinel");
                require_hip(submit(n, schedule, fp16), "FP16 straight arm");
                const auto arm = host_copy(output.data(), output_elements);
                if (std::memcmp(arm.data(), actual.data(), arm.size() * sizeof(float)) != 0) {
                    std::cerr << "FP16 straight=" << straight << " bits differ at " << n << " rows\n";
                    ok = false;
                }
            }
            grouped::register_wmma::short_straight_override = -1;
            if (!ok) break;
            const auto tail = host_copy(output.data() + output_elements, output.span().size() - output_elements);
            if (failure_code != 0U || !finite_f32(actual) ||
                !std::ranges::all_of(tail, [](float x) { return std::bit_cast<unsigned>(x) == 0xffffffffU; })) {
                std::cerr << "FP16 batch or output bounds failed at " << n << " rows\n";
                ok = false;
                break;
            }
            // The pinned expert owns every row. Probe the tail and, in
            // prefill, the fourth M16 fragment of its first M64 panel.
            const auto matches_singleton = [&](unsigned row) {
                const auto offset = std::size_t{row} * kHidden;
                upload(input, std::span(input_host).subspan(offset, kHidden));
                upload(ids, full_ids.subspan(row * kTopK, kTopK));
                require_hip(submit(1U, grouped::Schedule::short_wmma, fp16), "FP16 singleton");
                const auto single = host_copy(output.data(), kHidden);
                return host_copy(failure.data(), 1U)[0] == 0U &&
                       std::memcmp(single.data(), actual.data() + offset, kHidden * sizeof(float)) == 0;
            };
            if (wide_tile) {
                // FP16 M128 vs FP16 M64: same operands, K16 order 0,1,2,3 vs 0,2,1,3 per K64.
                require_hip(submit(n, grouped::Schedule::pretile_m64, fp16), "FP16 M64 control");
                const auto m64 = host_copy(output.data(), output_elements);
                float peak = 0.0F, worst = 0.0F;
                for (std::size_t i = 0; i < m64.size(); ++i) {
                    peak = std::max(peak, std::fabs(m64[i]));
                    worst = std::max(worst, std::fabs(m64[i] - actual[i]));
                }
                const bool close = host_copy(failure.data(), 1U)[0] == 0U && finite_f32(m64) && worst <= 1e-2F * peak;
                std::cout << "wide-tile rows=" << n << " max_abs_diff_vs_m64=" << worst << " peak=" << peak
                          << " equal=" << (m64 == actual) << (close ? " PASS" : " FAIL") << '\n';
                if (!close) {
                    ok = false;
                    break;
                }
                upload(input, std::span(input_host));
                upload(ids, full_ids);
            } else if (!matches_singleton(n - 1U) || (n > 64U && (!matches_singleton(63U) || !matches_singleton(64U)))) {
                std::cerr << "FP16 singleton identity failed at " << n << " rows\n";
                ok = false;
                break;
            }

            upload(input, std::span(input_host));
            upload(ids, full_ids);
            require_hip(submit(n, schedule, bf16), "BF16 pretile control");
            const auto control = host_copy(output.data(), output_elements);
            differed |= actual != control;
            {
                // Closeness gate: FP16 arithmetic is lossy versus the BF16 control but must stay near it (gfx1151:
                // rel_l2 ~0.0077 at every height; a wrong block-scale rebias gave 0.567 and garbage tokens).
                double err = 0.0, ref = 0.0;
                for (std::size_t i = 0U; i < output_elements; ++i) {
                    const double e = double(actual[i]) - double(control[i]);
                    err += e * e;
                    ref += double(control[i]) * double(control[i]);
                }
                const double rel = ref > 0.0 ? std::sqrt(err / ref) : std::sqrt(err);
                std::cout << "fp16 vs bf16 rows=" << n << " prefill=" << prefill << " rel_l2=" << rel << '\n';
                if (!(rel < 2e-2)) {
                    std::cerr << "FP16 pretile output far from the BF16 control at " << n << " rows (rel_l2 " << rel
                              << ")\n";
                    ok = false;
                    break;
                }
            }
            if (host_copy(failure.data(), 1U)[0] != 0U || !finite_f32(control)) {
                std::cerr << "BF16 control failed at " << n << " rows\n";
                ok = false;
                break;
            }
            if (wide_tile) {
                std::array<std::vector<float>, 2> wide_timings;
                for (unsigned repeat = 0U; repeat < 3U; ++repeat) {
                    for (const bool m128 : {false, true, true, false}) {
                        require_hip(hipEventRecord(start, nullptr), "wide start");
                        require_hip(submit(n, m128 ? schedule : grouped::Schedule::pretile_m64, fp16), "timed wide");
                        require_hip(hipEventRecord(stop, nullptr), "wide stop");
                        require_hip(hipEventSynchronize(stop), "wide sync");
                        float ms = 0.0F;
                        require_hip(hipEventElapsedTime(&ms, start, stop), "wide timing");
                        wide_timings[m128 ? 1U : 0U].push_back(ms);
                    }
                }
                for (auto& arm : wide_timings) std::ranges::sort(arm);
                std::cout << "wide-tile rows=" << n << " m64_ms=" << (wide_timings[0][2] + wide_timings[0][3]) / 2.0F
                          << " m128_ms=" << (wide_timings[1][2] + wide_timings[1][3]) / 2.0F << '\n';
            }
            if (post_down) {
                double err2 = 0.0, ref2 = 0.0;
                for (std::size_t i = 0U; i < actual.size(); ++i) {
                    const double ref = control[i], err = actual[i] - ref;
                    err2 += err * err;
                    ref2 += ref * ref;
                }
                const double rel_l2 = std::sqrt(err2 / ref2);
                std::cout << "FP16 post-down vs BF16 rows=" << n << " rel_l2=" << rel_l2 << '\n';
                if (!(rel_l2 < 0.02)) {
                    ok = false;
                    break;
                }
                continue;
            }
            std::array<std::vector<float>, 2> timings;
            for (unsigned repeat = 0U; repeat < 3U; ++repeat) {
                for (const auto arm : {bf16, fp16, fp16, bf16}) {
                    require_hip(hipEventRecord(start, nullptr), "pretile start");
                    require_hip(submit(n, schedule, arm), "timed pretile");
                    require_hip(hipEventRecord(stop, nullptr), "pretile stop");
                    require_hip(hipEventSynchronize(stop), "pretile sync");
                    float ms = 0.0F;
                    require_hip(hipEventElapsedTime(&ms, start, stop), "pretile timing");
                    timings[arm == fp16 ? 1U : 0U].push_back(ms);
                }
            }
            for (auto& arm : timings) std::ranges::sort(arm);
            std::cout << "pretile rows=" << n << " tiles=" << host_copy(count.data(), 1U)[0]
                      << " bf16_ms=" << (timings[0][2] + timings[0][3]) / 2.0F
                      << " fp16_ms=" << (timings[1][2] + timings[1][3]) / 2.0F << '\n';
        }
        require_hip(hipEventDestroy(start), "pretile destroy start");
        require_hip(hipEventDestroy(stop), "pretile destroy stop");
        return ok && differed;
    }
    const char* format = F == Format::nvfp4 ? "nvfp4" : "mxfp8";
    constexpr auto widths = [] {
        if constexpr (Wide) return std::array{16U, 32U, 64U, C::max_rows};
        else return std::array{1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U};
    }();
    for (const unsigned n : widths) {
        const bool prefill = Wide && n == C::max_rows;
        const auto schedule = dispatch::bind_pretile_schedule<C>(
            prefill ? grouped::Schedule::automatic : grouped::Schedule::sparse_decode, n, F,
            {.bf16 = {}, .fp32 = {}, .activation = {d.act, std::size_t{assignments} * kInter}, .sparse_pretile = pretile},
            {.activation = strix::lowprec::MatrixClass::bf16, .min_rows = 1U, .max_rows = 64U,
             .register_wmma = false, .includes_verify = true}, prefill, false);
        if constexpr (Wide) {
            if (grouped::register_wmma::wide_pretile_enabled() && schedule != grouped::pretile_schedule(n, prefill)) {
                std::cerr << "wide pretile schedule not admitted at " << n << " rows\n";
                ok = false;
                break;
            }
        }
        for (unsigned variant = 0U; variant < kVariants; ++variant) {
            const auto route = draw(n, rng, true);
            upload(ids, std::span(route.ids));
            require_hip(submit(n, grouped::Schedule::staged), "resident staged");
            const auto reference = host_copy(output.data(), std::size_t{n} * kHidden);
            const auto ref_activation = host_copy(d.act, std::size_t{n} * kTopK * kInter);
            const auto ref_down = host_copy(d.gu_out, std::size_t{n} * kTopK * kHidden);
            require_hip(hipMemset(output.data(), 0xff, output.span().size_bytes()), "resident sentinel");
            require_hip(submit(n, schedule), "resident sparse");
            const auto actual = host_copy(output.data(), reference.size());
            const auto actual_activation = host_copy(d.act, ref_activation.size());
            const bool compact = schedule == grouped::Schedule::short_wmma;
            const auto down_matches = [&] {
                if (compact) {
                    const auto image = host_copy(d.gu_in, ref_down.size());
                    return std::ranges::equal(ref_down, image, {}, sf::bf16_encode);
                }
                const auto actual_down = host_copy(d.gu_out, ref_down.size());
                return std::memcmp(ref_down.data(), actual_down.data(), ref_down.size() * sizeof(float)) == 0;
            };
            if (host_copy(failure.data(), 1U)[0] != 0U || !finite_f32(actual) || !finite_bf16(actual_activation) ||
                ref_activation != actual_activation ||
                !down_matches() ||
                std::memcmp(reference.data(), actual.data(), reference.size() * sizeof(float)) != 0) {
                std::cerr << "sparse resident identity FAIL " << format << " rows " << n << " draw " << variant << '\n';
                ok = false;
                break;
            }
            std::vector<float> elapsed;
            for (unsigned rep = 0U; rep < 4U; ++rep) {
                require_hip(hipEventRecord(start, nullptr), "resident start");
                require_hip(submit(n, schedule), "resident timed");
                require_hip(hipEventRecord(stop, nullptr), "resident stop");
                require_hip(hipEventSynchronize(stop), "resident timing sync");
                float ms = 0.0F;
                require_hip(hipEventElapsedTime(&ms, start, stop), "resident visit time");
                elapsed.push_back(ms);
            }
            std::ranges::sort(elapsed);
            std::cout << (Wide ? "wide resident " : "sparse resident ") << format << " rows " << n << " draw " << variant
                      << " short_wmma " << (schedule == grouped::Schedule::short_wmma)
                      << " U " << route.distinct << " ms/visit " << (elapsed[1] + elapsed[2]) / 2.0F;
            if constexpr (Wide)
                std::cout << " pretile_rows " << grouped::pretile_descriptor_rows(schedule)
                          << " tiles " << host_copy(count.data(), 1U)[0];
            std::cout << '\n';
        }
        if (!ok) break;
    }
    require_hip(hipEventDestroy(start), "resident destroy start");
    require_hip(hipEventDestroy(stop), "resident destroy stop");
    return ok;
}

template <Format F, bool Wide = false>
bool run_format(const Device& d, std::mt19937& rng, bool timed, bool sparse, bool resident, unsigned assignments,
                strix::lowprec::HipGroupedFp16 fp16_mode = strix::lowprec::HipGroupedFp16::off) {
    const auto experts = make_experts(F, rng);
    std::normal_distribution<float> nd(0.0F, 1.0F);
    std::vector<std::uint16_t> xg(std::size_t{assignments} * kHidden), xd(std::size_t{assignments} * kInter);
    for (auto& v : xg) v = bf16(nd(rng));
    for (auto& v : xd) v = bf16(nd(rng));
    require_hip(hipMemcpy(d.gu_in, xg.data(), xg.size() * 2U, hipMemcpyHostToDevice), "x");
    require_hip(hipMemcpy(d.dn_in, xd.data(), xd.size() * 2U, hipMemcpyHostToDevice), "x");
    const bool ok = resident ? bench_sparse_resident<F, Wide>(experts, d, rng, fp16_mode)
                             : sparse ? bench_sparse<F>(experts, d, rng) : check<F>(experts, d, rng);
    if (timed) bench<F>(experts, d, rng);
    for (const auto& e : experts.host) {
        for (const auto* m : {&e.gate_up, &e.down}) {
            require_hip(hipFree(const_cast<std::uint8_t*>(m->codes)), "free");
            require_hip(hipFree(const_cast<std::uint8_t*>(m->block_scales)), "free");
        }
    }
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    const bool timed = mode == "--bench";
    const bool sparse = mode == "--bench-sparse";
    const bool resident = mode == "--bench-sparse-v4";
    using enum strix::lowprec::HipGroupedFp16;
    const auto fp16 = mode == "--bench-pretile-fp16" ? preweighted :
                      mode == "--check-pretile-fp16-post-down" ? postweighted : off;
    const bool wide = fp16 != off || mode == "--bench-pretile-wide";
    // No-model fixture: no profile resolver runs, so the explicit switch stands as the admission.
    strix::lowprec::hip_prefill_moe_wide_admitted() =
        strix::envcfg::flag("STRIX_HIP_PREFILL_MOE_WIDE", false, strix::EnvFlagMatch::exact);
    if ((sparse || resident || wide) && !grouped::register_wmma::sparse_device()) {
        std::cerr << mode << " requires gfx1151\n";
        return 2;
    }
    const unsigned assignments = wide ? SparseConfig<Format::nvfp4, true>::max_rows * kTopK
        : sparse || resident ? grouped::kSparseDecodeRows * kTopK : kMaxAssign;
    std::mt19937 rng(20261124U);
    const auto dev = make_device(assignments);
    bool ok = wide ? run_format<Format::nvfp4, true>(dev, rng, false, false, true, assignments, fp16)
                   : run_format<Format::nvfp4>(dev, rng, timed, sparse, resident, assignments);
    if (!wide) ok = run_format<Format::mxfp8>(dev, rng, timed, sparse, resident, assignments) && ok;
    std::cout << (ok ? "ALL PASS" : "FAILED") << '\n';
    return ok ? 0 : 1;
}
