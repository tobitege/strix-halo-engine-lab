#include "mini_window_program_device_fixture.hpp"

#include "strix/cuda_core/attention.hpp"
#include "strix/device/runtime.hpp"

#include <array>
#include <cstring>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

void resident_draft_attention_positions() {
    using namespace strix;
    using device::native::Buffer;
    using device::native::check;
    constexpr unsigned width = 128U, rows = 4U, slots = 16U, window = 7U;
    const cuda_core::AttentionDims dims{1U, 1U, width, 0.08838834764831845F, slots};
    const cuda_core::PreparedBf16Flash policy{nullptr, nullptr, 0U, window, true, true};
    Buffer<float> q(rows * width), k(slots * width), v(slots * width), out(rows * width);
    Buffer<__nv_bfloat16> keys(slots * width), values(slots * width);
    Buffer<std::uint32_t> position(1U);
    Buffer<unsigned> failure(1U);
    std::array<float, slots * width> image{};
    for (unsigned r = 0; r < slots; ++r)
        for (unsigned d = 0; d < width; ++d) image[r * width + d] = static_cast<float>((r * 3U + d) % 17U) / 32.0F;
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "draft attention stream");
    check(cudaMemcpyAsync(q.data(), image.data(), q.span().size_bytes(), cudaMemcpyHostToDevice, stream), "draft queries");
    check(cudaMemcpyAsync(v.data(), image.data(), v.span().size_bytes(), cudaMemcpyHostToDevice, stream), "draft values");
    check(cudaMemsetAsync(k.data(), 0, k.span().size_bytes(), stream), "draft keys");
    const auto reset = [&] {
        check(cudaMemsetAsync(failure.data(), 0, sizeof(unsigned), stream), "draft failure reset");
        check(cuda_core::kv_store_prepared_bf16(dims, k.data(), v.data(), keys.data(), values.data(), 0U, slots, true,
            stream), "draft KV ring");
    };
    const auto launch = [&](unsigned first, const std::uint32_t* device_first) {
        check(cuda_core::append_attention_prepared_bf16(dims, policy, q.data(), q.data(), v.data() + rows * width,
            keys.data(), values.data(), first, rows, out.data(), stream, cuda_core::FlashPipe::pad2, failure.data(),
            device_first), "draft append and attention");
    };

    check(cudaStreamSynchronize(stream), "draft attention setup");
    cudaGraph_t graph{};
    cudaGraphExec_t replay{};
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "draft attention capture");
    launch(0U, position.data());
    check(cudaStreamEndCapture(stream, &graph), "draft attention end capture");
    check(cudaGraphInstantiate(&replay, graph, 0U), "draft attention instantiate");
    check(cudaGraphDestroy(graph), "draft attention destroy graph");
    for (const unsigned first : {0U, 7U, 15U, 31U}) {
        std::array<float, rows * width> expected{}, captured{};
        std::array<std::uint16_t, slots * width> expected_keys{}, captured_keys{}, expected_values{}, captured_values{};
        unsigned errors = 0U;
        reset();
        launch(first, nullptr);
        check(cudaMemcpyAsync(expected.data(), out.data(), sizeof(expected), cudaMemcpyDeviceToHost, stream),
              "draft eager output");
        check(cudaMemcpyAsync(expected_keys.data(), keys.data(), sizeof(expected_keys), cudaMemcpyDeviceToHost, stream),
              "draft eager K");
        check(cudaMemcpyAsync(expected_values.data(), values.data(), sizeof(expected_values), cudaMemcpyDeviceToHost, stream),
              "draft eager V");
        reset();
        check(cudaMemcpyAsync(position.data(), &first, sizeof(first), cudaMemcpyHostToDevice, stream), "draft replay position");
        check(cudaGraphLaunch(replay, stream), "draft attention replay");
        check(cudaMemcpyAsync(captured.data(), out.data(), sizeof(captured), cudaMemcpyDeviceToHost, stream),
              "draft captured output");
        check(cudaMemcpyAsync(captured_keys.data(), keys.data(), sizeof(captured_keys), cudaMemcpyDeviceToHost, stream),
              "draft captured K");
        check(cudaMemcpyAsync(captured_values.data(), values.data(), sizeof(captured_values), cudaMemcpyDeviceToHost, stream),
              "draft captured V");
        check(cudaMemcpyAsync(&errors, failure.data(), sizeof(errors), cudaMemcpyDeviceToHost, stream), "draft failure");
        check(cudaStreamSynchronize(stream), "draft attention completion");
        if (errors != 0U || expected_keys != captured_keys || expected_values != captured_values ||
            std::memcmp(expected.data(), captured.data(), sizeof(expected)) != 0)
            throw std::runtime_error("resident draft attention differs at the replay position");
    }
    check(cudaGraphExecDestroy(replay), "draft attention destroy replay");
    check(cudaStreamDestroy(stream), "draft attention destroy stream");
}

}  // namespace

// strix-cuda-inkling2-mini-window-program-test MODEL.safetensors [--full-head]
// [--dspark FILE] [--hybrid] [--profile exact|fast|turbo] [--paged-kv FORM]
int main(int argc, char** argv) {
    try {
        if (argc < 2) throw std::invalid_argument("expected MODEL.safetensors");
        resident_draft_attention_positions();
        return strix::inkling2::test::window_program_command(argv[1],
            std::span(argv + 2, static_cast<std::size_t>(argc - 2)));
    } catch (const std::exception& error) {
        std::cout << "WINFIX ERROR " << error.what() << '\n';
        return 2;
    }
}
