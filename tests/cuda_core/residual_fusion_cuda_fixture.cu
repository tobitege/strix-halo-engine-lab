// RESIDUAL FUSION fixture (sm_120a, no model): the two CUDA cohort decode fusions of STRIX_CUDA_DECODE_RESIDUAL_FUSION
// against the separate leaves they replace, byte for byte, under the engines' floating-point options.
//   read_norm  core::residual_mix::try_launch_residual_read_norm (cuda/core/mix_cuda_read_norm.cuh) vs
//              launch_residual_read + cuda_core::rmsnorm_bf16 per normed query: raw rows and normalized rows, plus
//              guard words; rows 1, 2, 3, 8, 64, 65 (the paired readout schedule at 1-2 rows included), previous banks
//              1 / 3 / 6, 1 or 3 queries (local / full attention site), with and without the add of a second pass.
//              Row invariance: the fused rows of a 64-row launch equal the same row launched alone.
//   conv_add   core::causal_conv::launch_lanes_with_residual (the prepared-GQA binder's body, rounded conv, ordered ops)
//              vs launch_lanes + residual_mix::launch_add: history, tape, convolution and sum bytes, for a cohort of
//              64 one-row lanes and a taped two-row window with padding, both add orders (in place / rounded).
// Device execution is an operator task: never registered with CTest. Prints one PASS / FAIL line per case.
#include "attn_core/prepared_gqa_residual.hpp"
#include "core/residual_mix.hpp"
#include "cuda/core/mix_cuda_read_norm.cuh"
#include "strix/cuda_core/norms.hpp"
#include "strix/exec/step_lanes.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <vector>

namespace {

namespace residual = strix::core::residual_mix;
namespace conv = strix::core::causal_conv;
namespace ex = strix::exec;

void check(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "residual-fusion %s: %s\n", operation, cudaGetErrorString(status));
    std::exit(EXIT_FAILURE);
}

template <typename T>
class Device {
public:
    explicit Device(std::size_t count) : count_(count) {
        check(cudaMalloc(&ptr_, count_ * sizeof(T)), "cudaMalloc");
        check(cudaMemset(ptr_, 0x5A, count_ * sizeof(T)), "guard fill");
    }
    explicit Device(const std::vector<T>& data) : Device(data.size()) { upload(data); }
    ~Device() {
        if (ptr_) (void)cudaFree(ptr_);
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void upload(const std::vector<T>& data) {
        check(cudaMemcpy(ptr_, data.data(), count_ * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
    [[nodiscard]] T* data() const { return ptr_; }
    [[nodiscard]] std::vector<T> download() const {
        std::vector<T> out(count_);
        check(cudaMemcpy(out.data(), ptr_, count_ * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return out;
    }

private:
    std::size_t count_;
    T* ptr_ = nullptr;
};

class Values {
public:
    explicit Values(std::uint32_t seed) : state_(seed) {}
    float next(float scale) {
        state_ = state_ * 1664525U + 1013904223U;
        return static_cast<float>(static_cast<int>(state_ >> 16) - 32768) * (scale / 32768.0F);
    }
    std::vector<float> make(std::size_t count, float scale) {
        std::vector<float> out(count);
        for (auto& v : out) v = next(scale);
        return out;
    }
    std::vector<std::uint16_t> gains(std::size_t count) {
        std::vector<std::uint16_t> out(count);
        for (auto& g : out) {
            const float v = 1.0F + next(0.5F);
            std::uint32_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            g = static_cast<std::uint16_t>(bits >> 16);
        }
        return out;
    }

private:
    std::uint32_t state_;
};

template <typename T>
bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

constexpr unsigned kWidth = 2304U;  // Inkling 2 Mini hidden width
constexpr unsigned kGuard = 64U;    // guard floats after every output image
constexpr float kReadEpsilon = 1e-6F;
constexpr float kNormEpsilon = 1e-6F;

struct ReadNormImages {
    std::vector<std::vector<float>> raw, normalized;
};

// One arm over host images: banks[b] and current are [rows][width], queries [q][width], gains [q][width].
ReadNormImages read_norm_arm(bool fused, unsigned rows, const std::vector<std::vector<float>>& banks,
                             const std::vector<float>& current, const std::vector<float>& queries,
                             const std::vector<std::vector<std::uint16_t>>& gains) {
    const auto elements = std::size_t{rows} * kWidth;
    const auto query_count = gains.size();
    std::vector<std::unique_ptr<Device<float>>> d_banks;
    for (const auto& bank : banks) d_banks.push_back(std::make_unique<Device<float>>(bank));
    const Device<float> d_current(current), d_queries(queries);
    std::vector<std::unique_ptr<Device<float>>> d_raw, d_norm;
    std::vector<std::unique_ptr<Device<std::uint16_t>>> d_gain;
    for (std::size_t q = 0; q < query_count; ++q) {
        d_raw.push_back(std::make_unique<Device<float>>(elements + kGuard));
        d_norm.push_back(std::make_unique<Device<float>>(elements + kGuard));
        d_gain.push_back(std::make_unique<Device<std::uint16_t>>(gains[q]));
    }
    std::vector<residual::ConstRows> previous;
    for (const auto& bank : d_banks) previous.emplace_back(bank->data(), elements);
    std::vector<residual::MutableRows> raw, normalized;
    std::vector<const std::uint16_t*> gain_rows;
    for (std::size_t q = 0; q < query_count; ++q) {
        raw.emplace_back(d_raw[q]->data(), elements);
        normalized.emplace_back(d_norm[q]->data(), elements);
        gain_rows.push_back(d_gain[q]->data());
    }
    const residual::ConstRows cur(d_current.data(), elements);
    const residual::ConstRows qs(d_queries.data(), query_count * std::size_t{kWidth});
    if (fused) {
        const auto status = residual::try_launch_residual_read_norm(previous, cur, qs, raw, normalized, gain_rows,
                                                                    kWidth, kReadEpsilon, kNormEpsilon, nullptr, rows);
        if (!status) {
            std::fprintf(stderr, "residual-fusion read_norm: not admitted (rows %u)\n", rows);
            std::exit(EXIT_FAILURE);
        }
        check(*status, "fused read_norm");
    } else {
        check(residual::launch_residual_read(previous, cur, qs, raw, kWidth, rows, kReadEpsilon, nullptr), "split read");
        const strix::cuda_core::GroupedView layout{rows, 1U, kWidth};
        for (std::size_t q = 0; q < query_count; ++q)
            check(strix::cuda_core::rmsnorm_bf16(raw[q].data(), layout, gain_rows[q], normalized[q].data(), layout,
                                                 kNormEpsilon, nullptr), "split rms");
    }
    check(cudaDeviceSynchronize(), "sync read_norm");
    ReadNormImages out;
    for (std::size_t q = 0; q < query_count; ++q) {
        out.raw.push_back(d_raw[q]->download());
        out.normalized.push_back(d_norm[q]->download());
    }
    return out;
}

bool read_norm_case(unsigned rows, unsigned previous_banks, unsigned queries, std::uint32_t seed) {
    Values values(seed);
    const auto elements = std::size_t{rows} * kWidth;
    std::vector<std::vector<float>> banks;
    for (unsigned b = 0; b < previous_banks; ++b) banks.push_back(values.make(elements, 3.0F));
    const auto current = values.make(elements, 3.0F);
    const auto query = values.make(std::size_t{queries} * kWidth, 0.2F);
    std::vector<std::vector<std::uint16_t>> gains;
    for (unsigned q = 0; q < queries; ++q) gains.push_back(values.gains(kWidth));
    const auto split = read_norm_arm(false, rows, banks, current, query, gains);
    const auto fused = read_norm_arm(true, rows, banks, current, query, gains);
    bool ok = true;
    for (unsigned q = 0; q < queries; ++q)
        ok = ok && same_bytes(split.raw[q], fused.raw[q]) && same_bytes(split.normalized[q], fused.normalized[q]);
    // Row invariance: the first and last rows launched alone.
    for (const unsigned r : {0U, rows - 1U}) {
        if (rows == 1U) break;
        std::vector<std::vector<float>> one_banks;
        for (const auto& bank : banks)
            one_banks.emplace_back(bank.begin() + std::ptrdiff_t(r) * kWidth, bank.begin() + std::ptrdiff_t(r + 1U) * kWidth);
        const std::vector<float> one_current(current.begin() + std::ptrdiff_t(r) * kWidth,
                                             current.begin() + std::ptrdiff_t(r + 1U) * kWidth);
        const auto alone = read_norm_arm(true, 1U, one_banks, one_current, query, gains);
        for (unsigned q = 0; q < queries; ++q) {
            ok = ok && std::memcmp(alone.raw[q].data(), fused.raw[q].data() + std::size_t{r} * kWidth,
                                   kWidth * sizeof(float)) == 0 &&
                 std::memcmp(alone.normalized[q].data(), fused.normalized[q].data() + std::size_t{r} * kWidth,
                             kWidth * sizeof(float)) == 0;
        }
    }
    std::printf("residual-fusion read_norm rows=%u banks=%u queries=%u %s\n", rows, previous_banks + 1U, queries,
                ok ? "PASS" : "FAIL");
    return ok;
}

// A cohort of one-row lanes (slot per lane), or a taped two-row window plus an independent row and padding.
bool conv_add_case(bool window, bool convolution_first) {
    namespace mix = strix::core::residual_mix;
    constexpr unsigned channels = kWidth, history = 3U * channels;
    constexpr strix::core::ShortConvolution plan{channels, 4U, 0U, 1.0F, 2.0F};
    const unsigned slots = window ? 2U : 64U, lanes = window ? 4U : 64U;
    Values values(window ? 42U : 7U);
    const Device<float> input(values.make(std::size_t{lanes} * channels, 2.0F)), weights(values.make(4U * channels, 1.0F));
    const Device<float> residual_rows(values.make(std::size_t{lanes} * channels, 2.0F));
    const auto histories = values.make(std::size_t{slots} * history, 1.0F);
    const std::vector<float> tapes(std::size_t{slots} * lanes * channels, -7.0F);
    std::vector<ex::StepBlock> step;
    if (window) {
        constexpr ex::CohortWindow windows[] = {{1U, 17U, 2U, true}, {0U, 5U, 1U, false}};
        constexpr std::uint32_t tokens[] = {7U, 8U, 9U};
        step.push_back(ex::make_cohort_window_step(windows, tokens, lanes, slots, 4096U));
    } else {
        std::vector<ex::CohortWindow> windows;
        std::vector<std::uint32_t> tokens;
        for (unsigned s = 0; s < slots; ++s) {
            windows.push_back({s, 100U + s, 1U, false});
            tokens.push_back(s);
        }
        step.push_back(ex::make_cohort_window_step(windows, tokens, lanes, slots, 4096U));
    }
    const Device<ex::StepBlock> block(step);
    const auto arm = [&](bool fused) {
        const Device<float> h(histories), t(tapes), convolution(std::size_t{lanes} * channels),
            output(std::size_t{lanes} * channels);
        std::vector<strix::state::SlotEntry> entries;
        for (unsigned s = 0; s < slots; ++s)
            entries.push_back({reinterpret_cast<std::uintptr_t>(h.data() + std::size_t{s} * history), 0U, 0U, 0U, 0U});
        for (unsigned s = 0; s < slots; ++s)
            entries.push_back({reinterpret_cast<std::uintptr_t>(t.data() + std::size_t{s} * lanes * channels),
                               0U, 0U, 0U, 0U});
        const Device<strix::state::SlotEntry> directory(entries);
        const strix::state::LaneState<float> state{
            ex::step_lane_view(block.data(), directory.data(), slots, lanes), {0U, 0U}, {1U, 0U}};
        const conv::LaneArgs args{lanes, input.data(), weights.data(), nullptr, state, convolution.data()};
        auto* sum = convolution_first ? convolution.data() : output.data();
        const mix::AddArgs add{convolution_first ? convolution.data() : residual_rows.data(),
                               convolution_first ? residual_rows.data() : convolution.data(), sum,
                               std::size_t{lanes} * channels, !convolution_first};
        if (fused) {
            check(conv::launch_lanes_with_residual<true, conv::OrderedOps>(plan, args, add, nullptr), "fused conv/add");
        } else {
            check(conv::launch_lanes<true, false, conv::OrderedOps>(plan, args, nullptr), "split conv");
            check(mix::launch_add(add, nullptr), "split add");
        }
        check(cudaDeviceSynchronize(), "sync conv/add");
        return std::array{h.download(), t.download(), convolution.download(), output.download()};
    };
    const auto split = arm(false);
    const auto fused = arm(true);
    const bool ok = std::ranges::equal(split, fused, [](const auto& a, const auto& b) { return same_bytes(a, b); });
    std::printf("residual-fusion conv_add %s %s %s\n", window ? "window" : "cohort64",
                convolution_first ? "in-place" : "rounded", ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main() {
    bool ok = true;
    std::uint32_t seed = 11U;
    for (const unsigned rows : {1U, 2U, 3U, 8U, 64U, 65U})
        for (const unsigned banks : {1U, 3U, 6U})
            for (const unsigned queries : {1U, 3U}) ok = read_norm_case(rows, banks, queries, seed++) && ok;
    for (const bool window : {false, true})
        for (const bool first : {true, false}) ok = conv_add_case(window, first) && ok;
    std::puts(ok ? "PASS RESIDUAL-FUSION read_norm + conv_add bitwise vs the separate leaves"
                 : "FAIL RESIDUAL-FUSION");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
