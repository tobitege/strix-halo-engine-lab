// Device test of the rollback replay of the qwen35 HIP engine (src/qwen35/hip/engine.hip rollback): a verify window runs
// hip_gdn_decode_step_dims OUT OF PLACE (matrix_out = the spare buffer: rows_kernel for every row), and commit(k < rows)
// replays the first k rows IN PLACE on the committed buffer, where k >= the chunk of the shared cols core runs that core
// for the bulk and rows_kernel for the tail. The committed state must be the window's state after k rows, bit for bit.
// For k = 1..16 from one random state and raw inputs: out-of-place window of k rows vs in-place replay of k rows ->
// equal state, outputs and conv history (bitwise). Shape: Qwen 27B dense GDN (16 key / 48 value heads x 128, kernel 4).
// Also compare deferred conv and state-only commit (prepared operands and checkpoint tape) for every prefix of
// widths 1/2/4/8, including reject-all and accept-all. Exit 1 on any difference.
#include "strix/hip_gdn_dims.hpp"
#include "strix/session/recurrent_round.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace {

constexpr std::uint32_t kKeys = 16, kValues = 48, kDim = 128, kKernel = 4, kMaxRows = 16;
constexpr std::size_t kChannels = std::size_t(2U * kKeys + kValues) * kDim;
constexpr std::size_t kState = std::size_t(kValues) * kDim * kDim;

void hip_ok(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "gdn dims replay: %s failed: %s\n", what, hipGetErrorString(e));
        std::exit(2);
    }
}

struct Rng {
    std::uint64_t s = 0x9e3779b97f4a7c15ULL;
    float uniform(float lo, float hi) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return lo + (hi - lo) * float((s >> 40U) & 0xffffffULL) / 16777216.0F;
    }
};

std::vector<float> random(std::size_t n, float lo, float hi, Rng& r) {
    std::vector<float> v(n);
    for (auto& x : v) x = r.uniform(lo, hi);
    return v;
}

template <class T>
T* upload(const std::vector<T>& h) {
    T* d = nullptr;
    hip_ok(hipMalloc(reinterpret_cast<void**>(&d), h.size() * sizeof(T)), "hipMalloc");
    hip_ok(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice), "upload");
    return d;
}

template <class T>
std::vector<T> download(const T* d, std::size_t n) {
    std::vector<T> h(n);
    hip_ok(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost), "download");
    return h;
}

template <class T>
void reset(T* d, const std::vector<T>& h) {
    hip_ok(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice), "reset");
}

template <class T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

}  // namespace

int main() {
    Rng rng;
    // Raw window inputs (the engine's replay slot: qkv | beta | gate before the in-place conv / transform) and weights.
    const auto qkv0 = random(kChannels * kMaxRows, -1.0F, 1.0F, rng);
    const auto beta0 = random(std::size_t(kValues) * kMaxRows, -2.0F, 2.0F, rng);
    const auto gate0 = random(std::size_t(kValues) * kMaxRows, -2.0F, 2.0F, rng);
    const auto z = random(std::size_t(kValues) * kDim * kMaxRows, -1.0F, 1.0F, rng);
    const auto state0 = random(kState, -0.05F, 0.05F, rng);
    const auto conv_w = random(kChannels * kKernel, -0.5F, 0.5F, rng);
    const auto dt = random(kValues, -1.0F, 1.0F, rng);
    const auto a = random(kValues, -1.0F, 0.5F, rng);
    const auto norm = random(std::size_t(kValues) * kDim, 0.5F, 1.5F, rng);
    std::vector<std::uint16_t> conv0(kChannels * kKernel);
    for (auto& c : conv0) {
        const float f = rng.uniform(-1.0F, 1.0F);
        std::uint32_t bits;
        std::memcpy(&bits, &f, 4);
        c = std::uint16_t(bits >> 16U);
    }
    float *qkv = upload(qkv0), *beta = upload(beta0), *gate = upload(gate0), *zd = upload(z), *mat = upload(state0);
    float *out = upload(state0), *core = upload(std::vector<float>(std::size_t(kValues) * kDim * kMaxRows, 0.0F));
    float *cw = upload(conv_w), *dtd = upload(dt), *ad = upload(a), *nd = upload(norm);
    std::uint16_t* conv = upload(conv0);
    hipStream_t s = nullptr;
    hip_ok(hipStreamCreate(&s), "hipStreamCreate");

    auto* conv_out = upload(conv0);
    auto* conv_tape = upload(std::vector<std::uint16_t>(kMaxRows * kChannels));
    auto* checkpoints = upload(std::vector<float>(7U * kState));
    const auto step = [&](std::uint32_t k, bool in_place) {
        reset(qkv, qkv0); reset(beta, beta0); reset(gate, gate0); reset(mat, state0); reset(out, state0); reset(conv, conv0);
        strix::HipGdnDimsStep g{};
        g.qkv = qkv; g.beta = beta; g.gate = gate; g.core = core; g.matrix = mat; g.z = zd;
        g.conv_state = conv; g.conv = cw; g.dt = dtd; g.a = ad; g.norm = nd;
        g.small_type = 0; g.key_heads = kKeys; g.value_heads = kValues; g.head_dim = kDim; g.kernel = kKernel; g.rows = k;
        g.qk_epsilon = 1e-6F; g.rms_epsilon = 1e-6F; g.norm_kind = strix::HipGdnGatedNorm::swish;
        g.matrix_out = in_place ? nullptr : out;
        return g;
    };
    struct Image { std::vector<float> state, core; std::vector<std::uint16_t> conv; };
    const auto run = [&](std::uint32_t k, bool in_place) {
        strix::hip_gdn_decode_step_dims(step(k, in_place), s);
        hip_ok(hipStreamSynchronize(s), "step");
        Image r;
        r.state = download(in_place ? mat : out, kState);
        r.core = download(core, std::size_t(kValues) * kDim * k);
        r.conv = download(conv, conv0.size());
        if (!in_place && !same_bits(download(mat, kState), state0)) {
            std::fprintf(stderr, "gdn dims replay: k %u out-of-place window modified the checkpoint\n", k);
            std::exit(1);
        }
        return r;
    };
    unsigned failures = 0;
    std::vector<Image> reference{{state0, {}, conv0}};
    for (std::uint32_t k = 1; k <= kMaxRows; ++k) {
        auto window = run(k, false);  // the verify window's arithmetic for k rows (rows_kernel, out of place)
        const auto replay = run(k, true);   // the rollback replay (chunked bulk + rows_kernel tail, in place)
        const bool st = same_bits(window.state, replay.state), co = same_bits(window.core, replay.core),
                   cv = same_bits(window.conv, replay.conv);
        std::printf("k %2u: state %s, outputs %s, conv history %s\n", k, st ? "bitwise" : "DIFFER", co ? "bitwise" : "DIFFER",
                    cv ? "bitwise" : "DIFFER");
        failures += (st && co && cv) ? 0U : 1U;
        reference.push_back(std::move(window));
    }
    const auto legacy_failures = failures;
    namespace session = strix::session;
    using Source = session::RecurrentCommitSource;
    for (const auto mode : {session::RollbackMode::replay, session::RollbackMode::tape}) {
        for (const std::uint32_t rows : {1U, 2U, 4U, 8U}) {
            auto g = step(rows, false);
            g.conv_out = conv_out;
            if (rows > 1U) {
                g.conv_tape = conv_tape;
                if (mode == session::RollbackMode::tape) {
                    g.checkpoints = checkpoints;
                    g.checkpoint_stride = kState;
                }
            }
            strix::hip_gdn_decode_step_dims(g, s);
            hip_ok(hipStreamSynchronize(s), "verify staged round");
            if (!same_bits(download(mat, kState), state0) || !same_bits(download(conv, conv0.size()), conv0) ||
                !same_bits(download(core, reference[rows].core.size()), reference[rows].core)) {
                std::fprintf(stderr, "gdn dims staged commit: verify mismatch (rows=%u tape=%d)\n",
                             rows, mode == session::RollbackMode::tape);
                ++failures;
            }
            // Read the final (verify) bank before the partial arms reuse it.
            for (auto keep = rows; ; --keep) {
                const auto plan = session::plan_recurrent_commit(mode, rows, keep);
                if (plan.source == Source::operands || plan.source == Source::checkpoint) {
                    strix::hip_gdn_commit_partial_dims({
                        .qkv = qkv, .beta = beta, .gate = gate, .matrix = mat,
                        .checkpoint = plan.source == Source::checkpoint ? checkpoints + kState * plan.checkpoint_row() : nullptr,
                        .matrix_out = out, .conv = conv, .samples = conv_tape, .conv_out = conv_out,
                        .qkv_layer_stride = kChannels * kMaxRows, .scalar_layer_stride = std::size_t{kValues} * kMaxRows,
                        .matrix_layer_stride = kState, .checkpoint_layer_stride = 7U * kState,
                        .conv_layer_stride = conv0.size(), .sample_layer_stride = kChannels * kMaxRows,
                        .layers = 1, .key_heads = kKeys, .value_heads = kValues, .head_dim = kDim, .taps = kKernel, .keep = keep,
                    }, s);
                    hip_ok(hipStreamSynchronize(s), "commit staged round");
                }
                if (!same_bits(download(keep ? out : mat, kState), reference[keep].state) ||
                    !same_bits(download(keep ? conv_out : conv, conv0.size()), reference[keep].conv)) {
                    std::fprintf(stderr, "gdn dims staged commit: state mismatch (rows=%u keep=%u tape=%d)\n",
                                 rows, keep, mode == session::RollbackMode::tape);
                    ++failures;
                }
                if (keep == 0) break;
            }
        }
    }
    // Packed slot round (src/qwen35/hip engine commit_deferred_slot): a slot's window sits at row0 of the shared round
    // banks after another slot's rows; verify projects into the bank, defers its convolution to the backup bank and
    // tapes the coded samples at the same row offset; the commit reads the bank at row0. Every prefix must equal the
    // lone window of that many rows (reference[keep]), with the committed matrix and history left intact by verify.
    {
        constexpr std::uint32_t row0 = 5, rows = 8;
        const auto failures_before = failures;
        const auto shifted = [&](const std::vector<float>& lone, std::size_t width) {
            auto bank = random(width * kMaxRows, -1.0F, 1.0F, rng);  // the earlier slot's rows
            std::memcpy(bank.data() + width * row0, lone.data(), width * rows * sizeof(float));
            return bank;
        };
        const auto qkv_bank0 = shifted(qkv0, kChannels), beta_bank0 = shifted(beta0, kValues);
        const auto gate_bank0 = shifted(gate0, kValues), z_bank0 = shifted(z, std::size_t(kValues) * kDim);
        float *qkv_bank = upload(qkv_bank0), *beta_bank = upload(beta_bank0), *gate_bank = upload(gate_bank0);
        float* z_bank = upload(z_bank0);
        auto* tape_bank = upload(std::vector<std::uint16_t>(kMaxRows * kChannels));
        reset(mat, state0); reset(out, state0); reset(conv, conv0); reset(conv_out, conv0);
        auto g = step(rows, false);
        g.qkv = qkv_bank + kChannels * row0; g.beta = beta_bank + std::size_t(kValues) * row0;
        g.gate = gate_bank + std::size_t(kValues) * row0; g.z = z_bank + std::size_t(kValues) * kDim * row0;
        g.conv_out = conv_out; g.conv_tape = tape_bank + kChannels * row0;
        strix::hip_gdn_decode_step_dims(g, s);
        hip_ok(hipStreamSynchronize(s), "packed verify round");
        if (!same_bits(download(mat, kState), state0) || !same_bits(download(conv, conv0.size()), conv0) ||
            !same_bits(download(core, reference[rows].core.size()), reference[rows].core)) {
            std::fprintf(stderr, "gdn dims packed commit: verify mismatch (row0=%u rows=%u)\n", row0, rows);
            ++failures;
        }
        for (auto keep = rows; ; --keep) {
            const auto plan = strix::session::plan_recurrent_commit(strix::session::RollbackMode::replay, rows, keep);
            if (plan.source == Source::operands) {
                strix::hip_gdn_commit_partial_dims({
                    .qkv = qkv_bank + kChannels * row0, .beta = beta_bank + std::size_t(kValues) * row0,
                    .gate = gate_bank + std::size_t(kValues) * row0, .matrix = mat, .checkpoint = nullptr,
                    .matrix_out = out, .conv = conv, .samples = tape_bank + kChannels * row0, .conv_out = conv_out,
                    .qkv_layer_stride = kChannels * kMaxRows, .scalar_layer_stride = std::size_t{kValues} * kMaxRows,
                    .matrix_layer_stride = kState, .checkpoint_layer_stride = 0,
                    .conv_layer_stride = conv0.size(), .sample_layer_stride = kChannels * kMaxRows,
                    .layers = 1, .key_heads = kKeys, .value_heads = kValues, .head_dim = kDim, .taps = kKernel, .keep = keep,
                }, s);
                hip_ok(hipStreamSynchronize(s), "packed commit");
            }
            if (!same_bits(download(keep ? out : mat, kState), reference[keep].state) ||
                !same_bits(download(keep ? conv_out : conv, conv0.size()), reference[keep].conv)) {
                std::fprintf(stderr, "gdn dims packed commit: state mismatch (row0=%u rows=%u keep=%u)\n", row0, rows, keep);
                ++failures;
            }
            if (keep == 0) break;
        }
        for (void* p : {static_cast<void*>(qkv_bank), static_cast<void*>(beta_bank), static_cast<void*>(gate_bank),
                        static_cast<void*>(z_bank), static_cast<void*>(tape_bank)})
            (void)hipFree(p);
        if (failures == failures_before) std::puts("gdn dims packed commit: PASS row0=5 rows=8 keep=0..8");
    }
    for (void* p : {static_cast<void*>(qkv), static_cast<void*>(beta), static_cast<void*>(gate), static_cast<void*>(zd),
                    static_cast<void*>(mat), static_cast<void*>(out), static_cast<void*>(core), static_cast<void*>(cw),
                    static_cast<void*>(dtd), static_cast<void*>(ad), static_cast<void*>(nd), static_cast<void*>(conv),
                    static_cast<void*>(conv_out), static_cast<void*>(conv_tape), static_cast<void*>(checkpoints)})
        (void)hipFree(p);
    (void)hipStreamDestroy(s);
    if (failures) {
        std::printf("gdn dims commit: FAIL (legacy=%u staged=%u)\n", legacy_failures, failures - legacy_failures);
        return 1;
    }
    std::printf("gdn dims replay: PASS k 1..%u\n", kMaxRows);
    std::puts("gdn dims staged commit: PASS windows=1,2,4,8 replay+tape");
    return 0;
}
