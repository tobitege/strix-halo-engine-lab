// No-model comparison of the independent and fused DFlash tap stores.
// Compile this fixture as a native CUDA or HIP translation unit.
#include "spec/dflash/dflash_resident.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace {
using strix::spec::dflash::row_ops::TapBlock;

int failures = 0;

void expect(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", message);
        ++failures;
    }
}

void test_device_tap_store() {
    namespace dflash = strix::spec::dflash::device_ops;
    namespace gpu = strix::device::native;
    constexpr unsigned heads = 2U, width = heads * dflash::kHeadDim, slots = 13U, packed_rows = 6U;
    constexpr std::size_t ring_size = std::size_t{slots} * width;
    const gpu::StreamOwner owner;
    const auto stream = owner.get();
    const gpu::Buffer<float> keys(packed_rows * width), values(packed_rows * width);
    const gpu::Buffer<std::uint16_t> rings(4U * ring_size);
    const gpu::Buffer<unsigned> failure(1U);
    const std::vector<std::uint16_t> sentinel(rings.span().size(), 0x7f80U);
    std::vector<float> input(keys.span().size());
    for (std::size_t i = 0; i < input.size(); ++i)
        input[i] = static_cast<float>(static_cast<int>(i % 43U) - 21) / 16.0F;
    const auto upload = [&](auto target, auto source) {
        gpu::copy(target.data(), source.data(), source.size_bytes(), gpu::host_to_device, stream);
    };
    const auto read = [&](auto target, auto source) {
        gpu::copy(target.data(), source.data(), source.size_bytes(), gpu::device_to_host, stream);
    };
    TapBlock block{};
    block.count = 2U;
    block.rows = packed_rows - 1U;
    block.slices[0] = {nullptr, rings.data(), rings.data() + ring_size, 1U, slots - 1U};
    block.slices[1] = {nullptr, rings.data() + 2U * ring_size, rings.data() + 3U * ring_size, 4U, slots + 6U};
    const auto elements = std::size_t{block.rows} * width;
    const strix::ops::rope::SplitHalfBf16 rotary{keys.data(), dflash::kHeadDim, heads, 0U, 10000.0F};
    upload(values.span(), std::span(input));
    const auto run_arm = [&](bool fused, unsigned repeats) {
        upload(keys.span(), std::span(input));
        upload(rings.span(), std::span(sentinel));
        gpu::clear(failure.data(), sizeof(unsigned), stream);
        gpu::synchronize(stream);
        const auto start = std::chrono::steady_clock::now();
        for (unsigned i = 0; i < repeats; ++i) {
            if (fused) {
                dflash::transform(elements / 2U, dflash::RotateStoreTapBlock{rotary, values.data(), block, slots,
                    failure.data()}, stream, "fixture rotate store");
            } else {
                dflash::transform(elements / 2U, dflash::RotateTapBlock{rotary, block}, stream, "fixture rotate");
                dflash::transform(elements, dflash::StoreTapBlock{keys.data(), values.data(), block, width, slots,
                    failure.data()}, stream, "fixture store");
            }
        }
        gpu::synchronize(stream);
        const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
        std::vector<std::uint16_t> output(rings.span().size());
        unsigned failed = 0U;
        read(std::span(output), rings.span());
        read(std::span(&failed, 1U), failure.span());
        gpu::synchronize(stream);
        if (repeats > 1U) std::printf("dflash-tap-store fused=%u ms_per_batch=%.6f\n",
                                      static_cast<unsigned>(fused), elapsed.count() / repeats);
        return std::pair{std::move(output), failed};
    };
    const auto plain = run_arm(false, 1U);
    expect(plain == run_arm(true, 1U) && plain.second == 0U, "fused tap store matches the full wrapped ring image");
    expect(plain.first[0] != sentinel[0] && plain.first[2U * width] == sentinel[2U * width],
           "tap fixture exercised the wrap and kept untouched rows");
    constexpr unsigned repeats = 256U;
    const auto a = run_arm(false, repeats);
    const auto b = run_arm(true, repeats);
    const auto b2 = run_arm(true, repeats);
    const auto a2 = run_arm(false, repeats);
    expect(a == b && b2 == a2, "taps remain bitwise equal across repeated launches in both orders");
    input[width] = std::numeric_limits<float>::quiet_NaN();
    const auto invalid = run_arm(false, 1U);
    expect(invalid == run_arm(true, 1U) && invalid.second != 0U, "both tap stores flag a non-finite key");
}

}  // namespace

int main() {
    test_device_tap_store();
    if (failures != 0) return 1;
    std::puts("spec_dflash_tap_store_device: PASS");
    return 0;
}
