#include "core/row_transforms.hpp"
#include "attn_core/prepared_gqa.hpp"
#include "cuda/core/prepared_kv_write.hpp"
#include "cuda/core/prepared_gqa_glue.cuh"
#include "strix/attn/kv_grouped_rows.hpp"
#include "strix/cuda_core/attention.hpp"
#include "strix/cuda_core/norms.hpp"
#include "strix/device/runtime.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
namespace cuda = strix::cuda_core;
namespace device = strix::device::native;
namespace sf = strix::weight::scalar_float;
using Fp8 = strix::attn::kv_grouped_rows::Fp8;

constexpr unsigned kRows = 37U;
constexpr unsigned kDim = 128U;
constexpr unsigned kHeads = 2U;
constexpr unsigned kBias = 16U;
constexpr unsigned kCutoff = 19U;
constexpr unsigned kRing = 16U;

std::vector<float> make_image(std::size_t n, unsigned phase) {
    std::vector<float> image(n);
    for (std::size_t i = 0; i < n; ++i)
        image[i] = std::ldexp(static_cast<float>(static_cast<int>((i * 13U + phase) % 127U) - 63),
                              static_cast<int>((i / 32U) % 5U) - 12);
    return image;
}

std::vector<float> widened_reference(const std::vector<float>& input) {
    constexpr strix::kv::Shape shape{1U, kDim};
    constexpr auto storage = strix::kv::plane_layout(Fp8::form, shape, kRows);
    static_assert(storage.has_value());
    std::vector<std::uint16_t> bf16(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) bf16[i] = sf::bf16_encode(input[i]);
    std::array<std::uint32_t, kRows> positions{};
    std::iota(positions.begin(), positions.end(), 0U);
    std::vector<std::byte> packed(storage->bytes);
    if (!strix::kv::row_codec::pack_rows(Fp8::form, shape, kRows, packed, bf16, positions))
        throw std::runtime_error("could not construct host FP8 reference");
    std::vector<float> result(input.size());
    for (unsigned row = 0; row < kRows; ++row) {
        for (unsigned x = 0; x < kDim; ++x) {
            const auto code = std::to_integer<std::uint8_t>(packed[row * kDim + x]);
            const auto scale = std::to_integer<int>(packed[storage->scale_offset + row * (kDim / Fp8::group) + x / Fp8::group]);
            const auto rounded = sf::bf16_encode(std::ldexp(sf::e4m3(code), scale - 127));
            result[row * kDim + x] = sf::u2f(std::uint32_t{rounded} << 16U);
        }
    }
    return result;
}

void upload(const std::vector<float>& source, const device::Buffer<float>& dest) {
    device::check(cudaMemcpy(dest.data(), source.data(), source.size() * sizeof(float), cudaMemcpyHostToDevice), "upload");
}

std::vector<float> run(const std::vector<float>& keys, const std::vector<float>& values,
                       bool fp8, bool mapped, bool wrapped) {
    const unsigned slots = wrapped ? kRing : kRows;
    const unsigned device_slots = mapped ? kCutoff : slots;
    const auto stride = fp8 ? Fp8{kDim}.stride() : kDim * sizeof(std::uint16_t);
    device::Buffer<std::uint8_t> k_cache(device_slots * stride), v_cache(device_slots * stride);
    const auto tail_bytes = mapped ? (slots - device_slots) * stride : 0U;
    device::MappedHostBuffer<std::uint8_t> k_tail(tail_bytes), v_tail(tail_bytes);
    const cuda::PreparedKvTail tail = mapped
        ? cuda::PreparedKvTail{k_tail.span().data(), v_tail.span().data(), device_slots} : cuda::PreparedKvTail{};
    device::Buffer<float> q(kRows * kHeads * kDim), k(keys.size()), v(values.size());
    device::Buffer<float> bias(kRows * kHeads * kBias), sinks(kRows * kHeads), out(q.span().size());
    device::Buffer<unsigned> failure(1U);
    upload(make_image(q.span().size(), 19U), q);
    upload(keys, k);
    upload(values, v);
    upload(make_image(bias.span().size(), 71U), bias);
    upload(make_image(sinks.span().size(), 3U), sinks);
    device::check(cudaMemset(failure.data(), 0, sizeof(unsigned)), "clear failure");
    const cuda::AttentionDims dims{kHeads, 1U, kDim, 0.125F, slots};
    unsigned first = 0U;
    for (const unsigned rows : {11U, 5U, 6U, 9U, 6U}) {
        const auto row = std::size_t{first};
        const cuda::PreparedBf16Flash prepared{bias.data() + row * kHeads * kBias, sinks.data() + row * kHeads,
                                               kBias, wrapped ? 8U : 0U, wrapped};
        const auto* queries = q.data() + row * kHeads * kDim;
        const auto* source_k = k.data() + row * kDim;
        const auto* source_v = v.data() + row * kDim;
        auto* output = out.data() + row * kHeads * kDim;
        cudaError_t status;
        if (fp8) {
            status = cuda::append_attention_prepared_fp8(dims, prepared, queries, source_k, source_v,
                k_cache.data(), v_cache.data(), first, rows, output, nullptr, failure.data(), tail);
        } else if (mapped) {
            status = cuda::append_attention_prepared_bf16_tail(dims, prepared, queries, source_k, source_v,
                k_cache.data(), v_cache.data(), first, rows, output, nullptr, failure.data(), tail);
        } else {
            status = cuda::append_attention_prepared_bf16(dims, prepared, queries, source_k, source_v,
                reinterpret_cast<__nv_bfloat16*>(k_cache.data()), reinterpret_cast<__nv_bfloat16*>(v_cache.data()),
                first, rows, output, nullptr, cuda::FlashPipe::pad2, failure.data());
        }
        device::check(status, "prepared append");
        first += rows;
    }
    unsigned failed = 0U;
    device::check(cudaMemcpy(&failed, failure.data(), sizeof(failed), cudaMemcpyDeviceToHost), "read failure");
    if (failed != 0U) throw std::runtime_error("prepared attention flagged an operand");
    std::vector<float> result(out.span().size());
    device::check(cudaMemcpy(result.data(), out.data(), out.span().size_bytes(), cudaMemcpyDeviceToHost), "read output");
    return result;
}

template <class T>
std::vector<T> download(const device::Buffer<T>& source) {
    std::vector<T> result(source.span().size());
    device::check(cudaMemcpy(result.data(), source.data(), source.span().size_bytes(), cudaMemcpyDeviceToHost), "read");
    return result;
}

template <bool Ordered>
std::vector<std::uint32_t> convolution_store(bool fused, bool dynamic, bool wrapped, bool device_position) {
    namespace conv = strix::core::causal_conv;
    namespace transforms = strix::core::row_transforms;
    using Ops = std::conditional_t<Ordered, conv::OrderedOps, conv::IncumbentOps>;
    constexpr unsigned heads = 2U, width = heads * kDim, taps = 4U;
    constexpr float epsilon = 1e-6F, clip = 0.125F;
    const unsigned slots = wrapped ? 5U : kRows;
    const strix::core::ShortConvolution plan{width, taps, dynamic ? heads : 0U, 1.0F, dynamic ? 3.0F : 2.0F};
    device::Buffer<float> raw_k(width), raw_v(width), lags_k(width * taps), lags_v(width * taps);
    device::Buffer<float> dyn_k(heads * taps), dyn_v(heads * taps);
    device::Buffer<float> history_k(width * (taps - 1U)), history_v(width * (taps - 1U)), key(width), value(width);
    device::Buffer<std::uint16_t> cache_k(slots * width), cache_v(slots * width);
    device::Buffer<unsigned> position(1U), failure(1U);
    upload(make_image(lags_k.span().size(), 21U), lags_k);
    upload(make_image(lags_v.span().size(), 17U), lags_v);
    upload(make_image(history_k.span().size(), 23U), history_k);
    upload(make_image(history_v.span().size(), 27U), history_v);
    device::check(cudaMemset(cache_k.data(), 0x37, cache_k.span().size_bytes()), "seed K cache");
    device::check(cudaMemset(cache_v.data(), 0x37, cache_v.span().size_bytes()), "seed V cache");
    device::check(cudaMemset(failure.data(), 0, sizeof(unsigned)), "clear failure");
    const auto* positions = device_position ? position.data() : nullptr;
    std::vector<std::uint32_t> output;
    for (unsigned row = 3U; row < 11U; ++row) {
        upload(make_image(width, 31U + row), raw_k);
        upload(make_image(width, 47U + row), raw_v);
        if (dynamic) {
            upload(make_image(heads * taps, 51U + row), dyn_k);
            upload(make_image(heads * taps, 71U + row), dyn_v);
        }
        device::check(cudaMemcpy(position.data(), &row, sizeof(row), cudaMemcpyHostToDevice), "position");
        const auto host_position = device_position ? 0U : row;
        const auto* dk = dynamic ? dyn_k.data() : nullptr;
        const auto* dv = dynamic ? dyn_v.data() : nullptr;
        if (fused) {
            device::check(cuda::enqueue_prepared_kv_convolution({plan,
                {raw_k.data(), lags_k.data(), dk, history_k.data(), key.data()},
                {raw_v.data(), lags_v.data(), dv, history_v.data(), value.data()},
                {cache_k.data(), cache_v.data(), slots, wrapped, failure.data()},
                positions, host_position, heads, epsilon, clip, Ordered}, nullptr), "fused convolution and store");
        } else {
            for (float* raw : {raw_k.data(), raw_v.data(), dyn_k.data(), dyn_v.data()})
                device::check(transforms::elements(raw == raw_k.data() || raw == raw_v.data() ? width : heads * taps,
                    transforms::Bf16Round{raw}, nullptr), "round operands");
            device::check(conv::launch_with_store<false, false, Ops>(
                plan, {1U, raw_k.data(), lags_k.data(), dk, history_k.data(), key.data()}, nullptr), "key convolution");
            device::check(conv::launch_with_store<false, false, Ops>(
                plan, {1U, raw_v.data(), lags_v.data(), dv, history_v.data(), value.data()}, nullptr), "value convolution");
            device::check(transforms::l2_clip_bf16(
                {key.data(), nullptr, key.data(), 1U, heads, kDim, epsilon, clip, {}}, nullptr), "clip");
            device::check(transforms::elements(width, transforms::Bf16Round{value.data()}, nullptr), "round value");
            const cuda::GroupedView shape{1U, heads, kDim};
            device::check(cuda::rmsnorm_bf16(value.data(), shape, nullptr, value.data(), shape, epsilon, nullptr), "RMS");
            const cuda::AttentionDims dims{heads, heads, kDim, 0.125F, slots};
            device::check(cuda::kv_store_prepared_bf16(dims, key.data(), value.data(),
                reinterpret_cast<__nv_bfloat16*>(cache_k.data()), reinterpret_cast<__nv_bfloat16*>(cache_v.data()),
                host_position, 1U, wrapped, nullptr, positions), "separate store");
        }
        for (const auto* image : {&key, &value, &history_k, &history_v})
            for (float element : download(*image)) output.push_back(sf::f2u(element));
        for (const auto* cache : {&cache_k, &cache_v})
            for (const auto element : download(*cache)) output.push_back(element);
        output.push_back(download(failure).front());
    }
    return output;
}

template <bool Ordered>
void check_fused_convolution_store() {
    for (const bool dynamic : {false, true}) {
        for (const bool device_position : {false, true}) {
            for (const bool wrapped : {false, true}) {
                if (convolution_store<Ordered>(false, dynamic, wrapped, device_position) !=
                    convolution_store<Ordered>(true, dynamic, wrapped, device_position))
                    throw std::runtime_error("short convolution and KV store changed bits");
            }
        }
    }
}

// These are the post-projection images. The fixture varies physical width,
// partition and padding without changing the arithmetic producer in either arm.
struct PrologueShape {
    static constexpr unsigned kQueryHeads = 4U, kKvHeads = 2U, kHeadWidth = 128U;
    static constexpr unsigned kQueryWidth = kQueryHeads * kHeadWidth, kKvWidth = kKvHeads * kHeadWidth;
    static constexpr unsigned kRelativeWidth = 16U, kRelativeExtent = 1024U, kConvTaps = 5U;
    static constexpr unsigned kPositionFloor = 8192U;
    static constexpr float kPositionAlpha = 0.1F, kAttentionEpsilon = 1e-6F;
    static constexpr float kQkClip = 0.125F, kRelativeClip = 0.25F;
    static constexpr float kFullConvDivisor = 3.0F, kLocalConvDivisor = 2.2360679774997898F;
};

std::vector<std::uint32_t> prologue_images(bool fused, unsigned rows, bool full, bool lane_mode,
                                          bool relative_image, bool wrapped, bool paged = false,
                                          strix::kv::Form form = strix::kv::Form::bf16) {
    namespace gqa = strix::attn_core;
    namespace pk = gqa::paged_kv;
    namespace grouped = strix::attn::kv_grouped_rows;
    namespace state = strix::state;
    using Shape = PrologueShape;
    using Backend = gqa::PreparedGqaRowsDevice<Shape, cudaStream_t>;
    constexpr unsigned qh = Shape::kQueryHeads, kh = Shape::kKvHeads, d = Shape::kHeadWidth;
    constexpr unsigned kw = Shape::kKvWidth, rw = Shape::kRelativeWidth, re = Shape::kRelativeExtent;
    constexpr unsigned taps = Shape::kConvTaps, history_size = (taps - 1U) * kw;
    constexpr unsigned slots = 67U;
    const unsigned position = full ? (rows == 1U ? 8193U : 8189U) : 63U;
    const bool device_position = !lane_mode && rows == 1U;
    const unsigned capacity = wrapped ? slots : position + rows;
    constexpr unsigned stride = 2U;
    const unsigned owners = lane_mode ? rows : 2U;
    const unsigned block_rows = grouped::page_rows_for(form);
    const unsigned blocks = (capacity + block_rows - 1U) / block_rows;
    const auto row_bytes = grouped::dispatch(form, [&]<strix::kv::Form Form>() {
        return grouped::Row<Form>{kh, d}.bytes();
    }, std::size_t{0U});
    const auto plane_bytes = block_rows * row_bytes;
    const auto block_bytes = 2U * plane_bytes;
    const std::size_t cache_size = std::size_t{owners} * capacity * kw;
    if (lane_mode && !wrapped) throw std::logic_error("fixture lane store requires the ring");
    device::Buffer<float> q(rows * qh * d), k(rows * kw), v(rows * kw), rk(rows * kw), rv(rows * kw);
    device::Buffer<float> r(rows * qh * rw), logits(rows * qh * re), sinks(rows * qh);
    device::Buffer<float> lk(taps * kw), lv(taps * kw), dk(rows * kh * taps), dv(rows * kh * taps);
    device::Buffer<float> hk(owners * history_size), hv(owners * history_size), tk(rows * kw), tv(rows * kw);
    device::Buffer<std::uint16_t> kg(qh * d), rg(qh * rw), rb(rw * re);
    device::Buffer<std::uint16_t> kc(paged ? 0U : cache_size), vc(paged ? 0U : cache_size);
    device::Buffer<std::uint8_t> pool(paged ? owners * blocks * block_bytes : 0U);
    device::Buffer<std::uintptr_t> tables(paged ? owners * blocks : 0U);
    device::Buffer<unsigned> failure(1), positions(rows * stride), indices(rows * stride), flags(rows * stride);
    device::Buffer<state::SlotEntry> entries(6U * owners);
    const auto write = []<class T>(const std::vector<T>& src, const device::Buffer<T>& dst) {
        device::check(cudaMemcpy(dst.data(), src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    };
    const auto clear = [](const auto& buf, int byte) {
        device::check(cudaMemset(buf.data(), byte, buf.span().size_bytes()), "seed");
    };
    const auto bf16_image = [&](const auto& buf, unsigned salt) {
        std::vector<std::uint16_t> bits;
        for (const float x : make_image(buf.span().size(), salt)) bits.push_back(sf::bf16_encode(x));
        write(bits, buf);
    };
    bf16_image(kg, 23U);
    bf16_image(rg, 25U);
    bf16_image(rb, 31U);
    unsigned salt = 33U;
    for (const auto* buf : {&q, &rk, &rv, &r, &sinks, &lk, &lv, &dk, &dv, &hk, &hv}) {
        auto image = make_image(buf->span().size(), salt += 7U);
        for (auto& x : image) x *= 1.013625F;  // include FP32 bits below the BF16 boundary
        upload(image, *buf);
    }
    for (const auto* buf : {&logits, &tk, &tv}) clear(*buf, 0x37);
    if (paged) {
        clear(pool, 0x37);
        std::vector<std::uintptr_t> page_ptrs(tables.span().size());
        for (std::size_t i = 0U; i < page_ptrs.size(); ++i)
            page_ptrs[i] = reinterpret_cast<std::uintptr_t>(pool.data() + i * block_bytes);
        write(page_ptrs, tables);
    } else {
        clear(kc, 0x37);
        clear(vc, 0x37);
    }
    clear(failure, 0);
    std::vector<unsigned> hp(rows * stride), hi(rows * stride), hf(rows * stride);
    std::vector<state::SlotEntry> directory(6U * owners);
    std::vector<gqa::PreparedGqaGroup> groups;
    const auto pages = [&](unsigned owner) {
        return paged ? grouped::Pages{tables.data() + std::size_t{owner} * blocks, 0U, plane_bytes, {}, block_rows}
                     : grouped::Pages{};
    };
    const auto cache = [&](unsigned owner) -> gqa::PreparedGqaCache {
        if (paged) return {{nullptr, nullptr, capacity, wrapped, failure.data()}, pages(owner), form};
        return {{kc.data() + std::size_t{owner} * capacity * kw, vc.data() + std::size_t{owner} * capacity * kw,
                 capacity, wrapped, nullptr}};
    };
    const auto group = [&](unsigned owner, unsigned first, unsigned count, unsigned base) {
        groups.push_back({first, count, hk.data() + owner * history_size, hv.data() + owner * history_size,
                          tk.data() + base * kw, tv.data() + base * kw, cache(owner)});
    };
    if (lane_mode) {
        for (unsigned row = 0U; row < rows; ++row) {
            // Slot zero stays isolated at every physical width. The next
            // three rows form a taped window. Later requests use reverse
            // slots, and the final padded lane carries a poison slot index.
            hp[row * stride] = (full && row == 0U) ? 8193U : position + (row < 4U ? row : row * 3U);
            hi[row * stride] = row == 0U ? 0U : row < 4U ? 1U : rows - row + 1U;
            hf[row * stride] = state::kLaneWrites | (row == 1U ? state::kLaneTape : 0U);
            if (rows > 4U && row == rows - 1U) {
                hi[row * stride] = UINT32_MAX;
                hf[row * stride] = 0U;
            }
        }
        for (unsigned slot = 0U; slot < owners; ++slot) {
            directory[slot].base = reinterpret_cast<std::uintptr_t>(hk.data() + slot * history_size);
            directory[owners + slot].base = reinterpret_cast<std::uintptr_t>(hv.data() + slot * history_size);
            directory[2U * owners + slot].base = reinterpret_cast<std::uintptr_t>(
                paged ? static_cast<const void*>(pages(slot).blocks) : cache(slot).destination.keys);
            directory[3U * owners + slot].base = reinterpret_cast<std::uintptr_t>(cache(slot).destination.values);
            directory[4U * owners + slot].base = reinterpret_cast<std::uintptr_t>(tk.data());
            directory[5U * owners + slot].base = reinterpret_cast<std::uintptr_t>(tv.data());
        }
        write(hp, positions);
        write(hi, indices);
        write(hf, flags);
        write(directory, entries);
    } else {
        const unsigned first_rows = rows > 7U && rows < 129U ? rows / 2U : rows;
        group(0U, device_position ? 0U : position, first_rows, 0U);
        if (rows != first_rows) group(1U, position + 1U, rows - first_rows, first_rows);
        if (device_position) {
            hp[0] = position;
            write(hp, positions);
        }
    }
    const state::LaneView view{positions.data(), indices.data(), flags.data(), entries.data(), stride, owners, rows};
    const gqa::PreparedGqaStepLanes lanes{view, {0U, 0U}, {1U, 0U}, {4U, 0U}, {5U, 0U}};
    const auto* lane_ptr = lane_mode ? &lanes : nullptr;
    gqa::PreparedGqaGlueArgs a{};
    a.full = full;
    a.relative_image = relative_image;
    a.device_position = device_position ? positions.data() : nullptr;
    a.query = q.data();
    a.query_gain = kg.data();
    a.raw_keys = rk.data();
    a.raw_values = rv.data();
    a.dynamic_keys = full ? dk.data() : nullptr;
    a.dynamic_values = full ? dv.data() : nullptr;
    a.key_convolution = lk.data();
    a.value_convolution = lv.data();
    a.key = k.data();
    a.value = v.data();
    a.relative_features = r.data();
    a.relative_gain = rg.data();
    a.relative_bias = rb.data();
    a.relative_logits = logits.data();
    a.sinks = sinks.data();
    a.failure = failure.data();
    a.value_rms_epsilon = Shape::kAttentionEpsilon;
    const gqa::PreparedGqaCacheLanes lane_cache{{2U, 0U}, {3U, 0U}, pages(0U),
        {paged ? 2U : state::kNoLanePlane, 0U}, capacity, wrapped, failure.data(), form};
    if (fused) {
        device::check(cuda::enqueue_prepared_gqa_glue<Shape>(a, rows, groups, lane_ptr, true, lane_cache, nullptr), "fused prologue");
    } else {
        const Backend backend{nullptr};
        const strix::core::ShortConvolution plan{kw, taps, full ? kh : 0U, 1.0F,
            full ? Shape::kFullConvDivisor : Shape::kLocalConvDivisor};
        const auto conv = [&](float* raw, float* dynamic, const float* lag, float* out, bool key) {
            device::check(backend.round(raw, rows * kw), "round raw");
            if (full) device::check(backend.round(dynamic, rows * kh * taps), "round dynamic");
            if (lane_mode) {
                device::check(backend.convolve_lanes(plan, rows, raw, lag, full ? dynamic : nullptr,
                    state::LaneState<float>{view, key ? lanes.key_history : lanes.value_history,
                                            key ? lanes.key_tape : lanes.value_tape}, out), "lane convolution");
            } else {
                unsigned base = 0U;
                for (const auto& g : groups) {
                    auto* history = key ? g.key_history : g.value_history;
                    auto* tape = key ? g.key_tape : g.value_tape;
                    device::check(backend.store_rows(raw + base * kw, g.rows * kw, tape, false), "tape");
                    device::check(backend.convolve(plan, g.rows, raw + base * kw, lag,
                        full ? dynamic + base * kh * taps : nullptr, history, out + base * kw), "group convolution");
                    base += g.rows;
                }
            }
        };
        conv(rk.data(), dk.data(), lk.data(), k.data(), true);
        conv(rv.data(), dv.data(), lv.data(), v.data(), false);
        const auto clip = [&](float* buf, const std::uint16_t* gain, unsigned width, float cap) {
            if (lane_mode) {
                device::check(backend.clip_rows(buf, gain, rows, qh, width, cap, full, positions.data(), stride), "lane clip");
            } else {
                unsigned base = 0U;
                for (const auto& g : groups) {
                    device::check(backend.clip(buf + base * qh * width, gain, g.rows, qh, width, cap, full,
                        g.first_position, full ? a.device_position : nullptr), "group clip");
                    base += g.rows;
                }
            }
        };
        clip(q.data(), kg.data(), d, Shape::kQkClip);
        clip(r.data(), rg.data(), rw, Shape::kRelativeClip);
        device::check(backend.clip(k.data(), nullptr, rows, kh, d, Shape::kQkClip, false, 0U), "K clip");
        device::check(backend.round(v.data(), rows * kw), "round V");
        const cuda::GroupedView layout{rows, kh, d};
        device::check(cuda::rmsnorm_bf16(v.data(), layout, nullptr, v.data(), layout, Shape::kAttentionEpsilon,
            nullptr), "V RMS");
        if (relative_image)
            device::check(backend.relative_logits(r.data(), rb.data(), logits.data(), rows, failure.data()), "bias");
        device::check(backend.round(sinks.data(), rows * qh, failure.data()), "round sinks");
        const auto store = [&](unsigned base, unsigned count, unsigned first, const auto& dest) {
            const cuda::AttentionDims dims{qh, kh, d, 0.125F, dest.slots};
            device::check(cuda::kv_store_prepared_bf16(dims, k.data() + base * kw, v.data() + base * kw,
                reinterpret_cast<__nv_bfloat16*>(dest.keys), reinterpret_cast<__nv_bfloat16*>(dest.values),
                first, count, wrapped, nullptr, a.device_position), "KV store");
        };
        const auto page_store = [&](unsigned base, unsigned count, unsigned first, grouped::Pages destination) {
            const pk::Append append{destination, k.data() + base * kw, v.data() + base * kw, first, count,
                                    kh, d, capacity, wrapped, failure.data()};
            device::check(grouped::dispatch(form, [&]<strix::kv::Form Form>() {
                if (lane_mode) {
                    const strix::attn::PagedStepLanes page_lanes{view, lane_cache.table, pages(0U), 0U, rows};
                    return pk::enqueue_lanes<Form>(append, page_lanes, nullptr);
                }
                return pk::enqueue<Form>(append, nullptr, a.device_position);
            }, cudaErrorInvalidValue), "paged KV store");
        };
        if (paged && lane_mode) {
            page_store(0U, rows, position, pages(0U));
        } else if (lane_mode) {
            for (unsigned row = 0U; row < rows; ++row) {
                if (hf[row * stride] == 0U) continue;
                const auto offset = std::size_t{hi[row * stride]} * capacity * kw;
                store(row, 1U, hp[row * stride], gqa::PreparedKvDestination{kc.data() + offset, vc.data() + offset,
                    capacity, wrapped, nullptr});
            }
        } else {
            unsigned base = 0U;
            for (const auto& g : groups) {
                if (paged) page_store(base, g.rows, g.first_position, g.cache.pages);
                else store(base, g.rows, g.first_position, g.cache.destination);
                base += g.rows;
            }
        }
    }
    std::vector<std::uint32_t> receipt;
    for (const auto* image : {&q, &k, &v, &r, &logits, &sinks, &hk, &hv, &tk, &tv})
        for (const float value : download(*image)) receipt.push_back(sf::f2u(value));
    if (paged) {
        for (const auto value : download(pool)) receipt.push_back(value);
    } else {
        for (const auto* plane : {&kc, &vc})
            for (const auto value : download(*plane)) receipt.push_back(value);
    }
    const auto flag = download(failure).front();
    if (flag != 0U) throw std::runtime_error("finite prologue fixture set its failure word");
    return receipt;
}

void check_prologue_images() {
    const auto compare = [](unsigned rows, bool full, bool lanes, bool relative, bool wrapped, bool paged = false,
                            strix::kv::Form form = strix::kv::Form::bf16) {
        const auto a = prologue_images(false, rows, full, lanes, relative, wrapped, paged, form);
        const auto b = prologue_images(true, rows, full, lanes, relative, wrapped, paged, form);
        if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(a.front())) != 0) {
            const auto diff = std::mismatch(a.begin(), a.end(), b.begin(), b.end());
            std::fprintf(stderr, "prologue rows=%u full=%d lanes=%d relative=%d wrap=%d paged=%d form=%u word=%td\n",
                         rows, full, lanes, relative, wrapped, paged, static_cast<unsigned>(form), diff.first - a.begin());
            throw std::runtime_error("fused prologue changed bytes");
        }
    };
    for (const bool full : {false, true}) {
        for (const unsigned rows : {1U, 8U, 32U, 64U, 65U}) {
            compare(rows, full, false, true, true);
            compare(rows, full, true, true, true);
        }
        constexpr unsigned wide_rows = 65U;
        const auto solo = prologue_images(true, 1U, full, true, true, true);
        const auto cohort = prologue_images(true, wide_rows, full, true, true, true);
        using Shape = PrologueShape;
        unsigned base = 0U;
        for (const unsigned width : {Shape::kQueryWidth, Shape::kKvWidth, Shape::kKvWidth,
                Shape::kQueryHeads * Shape::kRelativeWidth, Shape::kQueryHeads * Shape::kRelativeExtent,
                Shape::kQueryHeads}) {
            if (std::memcmp(solo.data() + base, cohort.data() + std::size_t{base} * wide_rows,
                            std::size_t{width} * sizeof(solo.front())) != 0)
                throw std::runtime_error("slot zero depends on cohort width");
            base += width;
        }
        compare(33U, full, false, false, true);
        for (const auto form : {strix::kv::Form::bf16, strix::kv::Form::nvfp4_g16_paged,
                                strix::kv::Form::int4_g16, strix::kv::Form::int8_token}) {
            compare(12U, full, false, true, true, true, form);
            compare(65U, full, true, true, true, true, form);
        }
        compare(2048U, full, false, true, false);
    }
    std::puts("prepared-kv-view: fused prologue memcmp PASS");
}

void same(const std::vector<float>& expected, const std::vector<float>& actual, const char* label) {
    if (expected.size() != actual.size() ||
        std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)) != 0)
        throw std::runtime_error(label);
    std::printf("prepared-kv-view: %s PASS\n", label);
}
}  // namespace

int main() try {
    check_prologue_images();
    const auto k = make_image(kRows * kDim, 7U);
    const auto v = make_image(kRows * kDim, 31U);
    const auto qk = widened_reference(k);
    const auto qv = widened_reference(v);
    same(run(k, v, false, false, false), run(k, v, false, true, false), "bf16-mapped");
    const auto fp8 = run(k, v, true, false, false);
    same(run(qk, qv, false, false, false), fp8, "fp8-reference");
    same(fp8, run(k, v, true, true, false), "fp8-mapped");
    same(run(qk, qv, false, false, true), run(k, v, true, false, true), "fp8-ring");
    check_fused_convolution_store<false>();
    check_fused_convolution_store<true>();
    std::puts("prepared-kv-view: fused short convolution PASS");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "prepared-kv-view: FAIL %s\n", e.what());
    return 1;
}
