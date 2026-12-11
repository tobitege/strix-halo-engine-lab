#pragma once

#include "strix/attention_split_plan.hpp"
#include "strix/attn/kv_page_rows.hpp"
#include "strix/kv_storage.hpp"
#include "strix/lowprec/contract.hpp"
#include "strix/numeric/f16_bits.hpp"
#include "strix/weight/formats/scalar_float.hpp"
#include "attn_core/relative_bias.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <string_view>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_KV_Q_DEVICE __device__ __forceinline__
#define STRIX_KV_Q_HD __host__ __device__
#else
#define STRIX_KV_Q_DEVICE inline
#define STRIX_KV_Q_HD
#endif

namespace strix::lowprec::kv_q {

// Numerical contract of the tiled candidate. Native Q has one FP32 scale
// per query row. K uses its stored scales at each group boundary. PV folds
// each token's V scale into P before a second quantization per query row,
// key tile and value scale group. The denominator uses unrounded FP32 P.
// The fallback rounds Q, expanded K/V and P to BF16 before the products.
// Published rows and computed scale products and scores must be finite.
inline constexpr unsigned tile_rows = 16U;
inline constexpr unsigned group_size = format_info(Format::nvfp4).default_scale.group_size;

inline constexpr Operand int8_token = kv::operand(kv::Form::int8_token);
inline constexpr Operand int8_g16{Format::int8, {ScaleGranularity::group, ScaleEncoding::fp32, group_size}};
inline constexpr Operand int4_g16{Format::int4, {ScaleGranularity::group, ScaleEncoding::fp32, group_size}};
inline constexpr Operand fp8_token{Format::fp8_e4m3, {ScaleGranularity::token_head, ScaleEncoding::fp32}};
inline constexpr Operand nvfp4{Format::nvfp4};
inline constexpr Operand bf16{Format::bf16};
inline constexpr Operand fp16{Format::fp16};
inline constexpr Operand fp8_g32 = kv::operand(kv::Form::e4m3_e8m0_g32);
inline constexpr Operand nvfp4_row = kv::operand(kv::Form::nvfp4_g16_row);

inline constexpr bool supported(Operand op) {
    return op == bf16 || op == fp16 || op == int8_token || op == int8_g16 || op == int4_g16 || op == nvfp4 || op == fp8_token ||
           op == fp8_g32 || op == nvfp4_row ||
           op == Operand{Format::fp8_e4m3, {ScaleGranularity::row, ScaleEncoding::fp32}};
}

STRIX_KV_Q_HD inline constexpr std::uint64_t key_position(const auto& args, std::size_t key) {
    return args.selection.key_positions ? args.selection.key_positions[key] : args.kv_position + key;
}

STRIX_KV_Q_HD inline constexpr std::size_t physical_extent(const KvQRowSelection& selection, std::size_t rows) {
    return selection.map || selection.pages ? selection.physical_rows : rows;
}

STRIX_KV_Q_HD inline constexpr std::size_t physical_row(const auto& args, std::size_t key) {
    const auto& s = args.selection;
    if (s.map) return s.map[key];
    if (!s.pages) return key;
    return attn::kv_pages::row(s, key_position(args, key));
}

STRIX_KV_Q_HD inline constexpr bool key_visible(const auto& args, std::size_t query_row, std::size_t key_row) {
    if (args.selection.key_limits && key_row >= args.selection.key_limits[query_row]) return false;
    const std::uint64_t q = args.query_position + query_row;
    const std::uint64_t k = key_position(args, key_row);
    if (k > q) return !args.causal;
    return args.window == 0U || q - k < args.window;
}

STRIX_KV_Q_HD inline constexpr unsigned tiles(unsigned rows) {
    return rows / tile_rows + (rows % tile_rows != 0U ? 1U : 0U);
}

inline bool bind_plane(OperandView& view, Operand op, std::size_t rows, std::size_t cols, std::size_t heads) {
    operand::Bound bound;
    if (!operand::bind(op, view, rows, cols, bound, heads)) return false;
    view = bound.view;
    return true;
}

inline bool bind_read(const KvQReadContract& contract, KvQReadArgs& args) {
    const auto& selection = args.selection;
    constexpr auto limit = std::numeric_limits<unsigned>::max() - 63U;
    const bool q_supported = contract.q == Operand{Format::fp32} || contract.q == bf16 || contract.q == fp16;
    if (!q_supported || contract.output != Format::fp32 || !supported(contract.k) || !supported(contract.v) ||
        !valid(contract) || !std::isfinite(args.softmax_scale) || args.head_dim == 0U || args.head_dim > limit ||
        args.value_dim == 0U || args.value_dim > limit || args.query_rows > limit || args.kv_rows > limit ||
        args.query_heads == 0U || args.query_heads > 65535U || args.kv_heads == 0U ||
        args.query_heads % args.kv_heads != 0U ||
        ((selection.map || selection.pages) && args.kv_rows != 0U && selection.physical_rows == 0U) ||
        (selection.pages && (selection.map || selection.page_rows == 0U ||
                             selection.physical_rows % selection.page_rows != 0U ||
                             (args.kv_rows != 0U && selection.page_count == 0U))) ||
        selection.physical_rows > limit ||
        (args.query_rows != 0U && args.query_rows - 1U > UINT64_MAX - args.query_position) ||
        (args.kv_rows != 0U && args.kv_rows - 1U > UINT64_MAX - args.kv_position)) return false;
    if (args.query_rows == 0U) return true;
    const auto physical_rows = physical_extent(selection, args.kv_rows);
    if (args.kv_rows != 0U && (!bind_plane(args.k, contract.k, physical_rows, args.head_dim, args.kv_heads) ||
                              !bind_plane(args.v, contract.v, physical_rows, args.value_dim, args.kv_heads))) return false;
    const auto value_bytes = args.value_dim * sizeof(float);
    if (!args.output.data || reinterpret_cast<std::uintptr_t>(args.output.data) % alignof(float) != 0U ||
        args.output.row_stride_bytes % alignof(float) != 0U || args.output.plane_stride_bytes % alignof(float) != 0U)
        return false;
    return operand::detail::bind_bytes(args.output.data, args.query_rows, args.query_heads, value_bytes,
                                       args.output.row_stride_bytes, args.output.plane_stride_bytes) &&
           bind_plane(args.q, contract.q, args.query_rows, args.head_dim, args.query_heads);
}

inline bool valid_read(const KvQReadContract& contract, KvQReadArgs args) {
    return bind_read(contract, args);
}

inline constexpr bool native_contract(const KvQReadContract& contract, Format format) {
    if (contract.k.format != format || contract.v.format != format) return false;
    if (format == Format::bf16)
        return contract.q == bf16 && contract.accumulate == Accumulate::fp32 &&
               contract.rounding == Rounding::nearest_even;
    if (format == Format::fp16)
        return contract.q == Operand{Format::fp32} && contract.accumulate == Accumulate::fp32 &&
               contract.rounding == Rounding::nearest_even;
    const bool integer = format == Format::int4 || format == Format::int8;
    return contract.accumulate == (integer ? Accumulate::i32_then_fp32 : Accumulate::fp32) &&
           contract.rounding == Rounding::nearest_even_saturate;
}

struct Options {
    attn_core::RelativeBiasRows bias{};
    attn_core::AttentionSinkRows sinks{};
};

struct Lane {
    KvQReadArgs read{};
    Options options{};
    std::uint64_t generation = 0; // Zero marks an inactive lane.
};

// Prepared BF16 consumers retain their slot-major query/output images and
// read a canonical head-major slab. Their fixed-order masks require a dense
// logical prefix; sparse selections bind the general kv_q reader.
STRIX_KV_Q_HD inline bool prepared_paged_bf16(const Lane& lane, unsigned heads, unsigned kv_heads, unsigned dim) {
    const auto& a = lane.read;
    const auto& s = a.selection;
    const auto head_bytes = std::size_t{dim} * sizeof(float);
    const auto kv_bytes = std::size_t{dim} * sizeof(std::uint16_t);
    return dim != 0U && a.causal && a.query_heads == heads && a.kv_heads == kv_heads &&
           a.head_dim == dim && a.value_dim == dim &&
           a.q.data && a.output.data && a.k.data && a.v.data && a.k.data != a.v.data && a.q.data != a.output.data &&
           reinterpret_cast<std::uintptr_t>(a.q.data) % 16U == 0U &&
           reinterpret_cast<std::uintptr_t>(a.output.data) % 16U == 0U &&
           reinterpret_cast<std::uintptr_t>(a.k.data) % 16U == 0U &&
           reinterpret_cast<std::uintptr_t>(a.v.data) % 16U == 0U &&
           a.q.row_stride_bytes == heads * head_bytes && a.output.row_stride_bytes == heads * head_bytes &&
           a.q.plane_stride_bytes == head_bytes && a.output.plane_stride_bytes == head_bytes &&
           (!a.q.column_stride_bytes || a.q.column_stride_bytes == sizeof(float)) &&
           s.pages && s.page_rows && s.physical_rows && s.physical_rows <= UINT32_MAX &&
           s.physical_rows % s.page_rows == 0U && s.page_count && !s.map && !s.key_positions && !s.key_limits &&
           a.k.row_stride_bytes == kv_bytes && a.v.row_stride_bytes == kv_bytes &&
           s.physical_rows <= SIZE_MAX / kv_bytes &&
           a.k.plane_stride_bytes == s.physical_rows * kv_bytes && a.v.plane_stride_bytes == s.physical_rows * kv_bytes &&
           (lane.options.bias.extent == 0U || (lane.options.bias.logits && lane.options.bias.heads == heads)) &&
           (!lane.options.sinks.logits || lane.options.sinks.heads == heads);
}

struct KeyInterval {
    unsigned begin, end;
};

STRIX_KV_Q_HD inline constexpr KeyInterval visible_interval(const auto& args, unsigned first_query,
                                                            unsigned rows, unsigned key_rows) {
    if (args.selection.key_positions) return {0, key_rows};
    const auto earliest = args.query_position + first_query;
    const auto latest = earliest + (rows - 1U);
    std::uint64_t end = key_rows;
    if (args.causal) {
        if (latest < args.kv_position) end = 0;
        else if (latest - args.kv_position < end) end = latest - args.kv_position + 1U;
    }
    const auto past = earliest > args.kv_position ? earliest - args.kv_position : 0U;
    const auto first = args.window != 0U && past >= args.window ? past - args.window + 1U : 0U;
    return {static_cast<unsigned>(first < end ? first : end), static_cast<unsigned>(end)};
}

struct SplitWorkspace {
    unsigned lanes = 0, query_rows = 0, query_heads = 0, value_dim = 0, splits = 0;

    [[nodiscard]] constexpr std::size_t bytes() const noexcept {
        constexpr auto max = std::numeric_limits<std::size_t>::max();
        if (lanes == 0U || query_rows == 0U || query_heads == 0U || value_dim == 0U ||
            splits == 0U || splits > attn_split::kMaxSplits ||
            std::size_t{value_dim} + 2U > max / sizeof(float)) return 0U;
        std::size_t extent = (std::size_t{value_dim} + 2U) * sizeof(float);
        for (const auto n : {lanes, query_rows, query_heads, splits}) {
            if (extent > max / n) return 0U;
            extent *= n;
        }
        return extent;
    }
    STRIX_KV_Q_HD constexpr std::size_t record(unsigned lane, unsigned head, unsigned row, unsigned split) const {
        return (((std::size_t{lane} * query_heads + head) * query_rows + row) * splits + split) *
               (std::size_t{value_dim} + 2U);
    }
};

// Execution order is recorded alongside the separately selected storage and
// precision identity. A one-row GQA tile shares the K/V reads across heads.
[[nodiscard]] constexpr std::string_view schedule_identity(bool grouped_heads, bool split_keys) noexcept {
    if (grouped_heads) return split_keys ? "kvq-t16-gqa-split-asc-v1" : "kvq-t16-gqa-online-v1";
    return split_keys ? "kvq-t16-row-split-asc-v1" : "kvq-t16-row-online-v1";
}

struct TileSplit {
    attn_split::DecodeSplitPlan plan{};
    unsigned origin = 0;
    STRIX_KV_Q_HD constexpr KeyInterval interval(unsigned chunk) const {
        return {plan.chunk_begin(chunk) - origin, plan.chunk_end(chunk) - origin};
    }
};

// Split bands are aligned to absolute key positions for dense/ring/page
// views and to selection order for a sparse view.
STRIX_KV_Q_HD inline constexpr TileSplit split_tile(const auto& args, unsigned first_query,
                                                    unsigned rows, unsigned key_rows) {
    const auto keys = visible_interval(args, first_query, rows, key_rows);
    if (keys.begin == keys.end) return {};
    const auto origin = args.selection.key_positions ? 0U : static_cast<unsigned>(args.kv_position);
    return {attn_split::decode_split_interval(origin + keys.begin, origin + (keys.end - 1U)), origin};
}

namespace detail {
namespace sf = weight::scalar_float;

struct Read {
    operand::Bound query, k, v;
    OutputView output;
    KvQRowSelection selection;
    unsigned query_rows, key_rows, key_width, value_width, physical_rows;
    std::uint64_t query_position, kv_position, window;
    float score_scale;
    bool causal;
    Options options;
    unsigned head;
};

STRIX_KV_Q_DEVICE const void* byte_offset(const void* address, std::size_t offset) {
    return address ? static_cast<const std::uint8_t*>(address) + offset : nullptr;
}

STRIX_KV_Q_DEVICE OperandView plane(OperandView view, unsigned index) {
    view.data = byte_offset(view.data, std::size_t(index) * view.plane_stride_bytes);
    view.scales = byte_offset(view.scales, std::size_t(index) * view.scale_plane_stride_bytes);
    view.outer_scales = static_cast<const float*>(
        byte_offset(view.outer_scales, std::size_t(index) * view.outer_plane_stride_bytes));
    return view;
}

STRIX_KV_Q_DEVICE Read bind_head(const KvQReadArgs& args, const KvQReadContract& contract, unsigned query_head,
                               Options options = {}) {
    const auto& selection = args.selection;
    const auto kv_head = static_cast<unsigned>(query_head / (args.query_heads / args.kv_heads));
    OutputView output = args.output;
    output.data = static_cast<std::uint8_t*>(output.data) + std::size_t(query_head) * output.plane_stride_bytes;
    return {{contract.q, plane(args.q, query_head)}, {contract.k, plane(args.k, kv_head)},
            {contract.v, plane(args.v, kv_head)}, output, selection,
            static_cast<unsigned>(args.query_rows), static_cast<unsigned>(args.kv_rows),
            static_cast<unsigned>(args.head_dim), static_cast<unsigned>(args.value_dim),
            static_cast<unsigned>(physical_extent(selection, args.kv_rows)),
            args.query_position, args.kv_position, args.window, args.softmax_scale, args.causal,
            options, query_head};
}

template <Format F>
STRIX_KV_Q_DEVICE float value_scale(const operand::Bound& bound, unsigned row, unsigned d) {
    const float scale = operand::scale(bound, row, d);
    if constexpr (F == Format::nvfp4) return scale * operand::outer_scale(bound, row);
    else return scale;
}

struct Scratch {
    float scores[tile_rows * tile_rows];
    float product[tile_rows * tile_rows];
    float folded[tile_rows * tile_rows];
    float query_scale[tile_rows], running_max[tile_rows], sum[tile_rows], alpha[tile_rows];
    float probability_scale[tile_rows];
    std::uint32_t physical[tile_rows];
    bool live[tile_rows];
};

inline constexpr std::size_t shared_bytes(unsigned value_width) {
    return sizeof(Scratch) + sizeof(float) * tile_rows * static_cast<std::size_t>(value_width);
}

template <Format F>
STRIX_KV_Q_DEVICE constexpr unsigned code_word_bits() {
    if constexpr (F == Format::bf16 || F == Format::fp16) return 16U;
    if constexpr (F == Format::int4 || F == Format::nvfp4) return 4U;
    return 8U;
}

template <Format F>
STRIX_KV_Q_DEVICE unsigned pack_code(float x, float s) {
    if constexpr (F == Format::bf16) {
        return sf::bf16_encode(x);
    } else if constexpr (F == Format::fp16) {
        return numeric::f16_bits::f32_to_f16_bits(x);
    } else {
        const float u = s == 0.0F ? 0.0F : x / s;
        if constexpr (F == Format::fp8_e4m3) return sf::e4m3_encode(u);
        if constexpr (F == Format::nvfp4) return sf::e2m1_encode(u);
        constexpr int limit = F == Format::int4 ? 7 : 127;
        const float clamped = fminf(static_cast<float>(limit), fmaxf(static_cast<float>(-limit), u));
        const auto integer = static_cast<int>(rintf(clamped));
        return static_cast<unsigned>(integer) & ((1U << code_word_bits<F>()) - 1U);
    }
}

template <Format F>
STRIX_KV_Q_DEVICE float amplitude_scale(float amax) {
    if constexpr (F == Format::bf16 || F == Format::fp16) return 1.0F;
    if constexpr (F == Format::int4) return amax / 7.0F;
    if constexpr (F == Format::fp8_e4m3) return amax / 448.0F;
    if constexpr (F == Format::nvfp4) return amax / 6.0F;
    return amax / 127.0F;
}

template <Format F>
STRIX_KV_Q_DEVICE std::uint32_t word(const auto& values, unsigned row, unsigned start) {
    constexpr unsigned bits = code_word_bits<F>();
    std::uint32_t out = 0;
    for (unsigned j = 0; j < 32U / bits; ++j) out |= values(row, start + j) << (bits * j);
    return out;
}

// Scalar BF16 product for targets without a supported BF16 fragment ABI.
STRIX_KV_Q_DEVICE void scalar_bf16(unsigned lane, const auto& a, const auto& b, float* product) {
    for (unsigned i = lane; i < tile_rows * tile_rows; i += 32U) {
        float sum = 0.0F;
        for (unsigned k = 0; k < tile_rows; ++k) {
            const float x = sf::u2f(a(i / tile_rows, k) << 16U);
            const float y = sf::u2f(b(i % tile_rows, k) << 16U);
            sum = fmaf(x, y, sum);
        }
        product[i] = sum;
    }
}

STRIX_KV_Q_DEVICE float maximum(float a, float b) { return fmaxf(a, b); }

STRIX_KV_Q_DEVICE float sink_score(const Read& args, unsigned row) {
    return args.options.sinks.logits ? args.options.sinks.sink(row, args.head) : sf::u2f(0xff800000U);
}

#if defined(__HIPCC__) || defined(__CUDACC__)
struct Partial {
    float* record = nullptr; // [max, denominator, numerator...]
    std::size_t row_stride = 0;
    KeyInterval keys{};
};

// Backend supplies one 16x16 product with a format-specific K step. The inputs
// are indexed as rows of A and rows of B^T. The warp publishes FP32 partials
// (exactly widened i32 for signed integer products) in row-major order.
template <class Backend, Format F, bool Grouped = false>
STRIX_KV_Q_DEVICE void run_tile(const Read& args, unsigned first_query, unsigned lane, Scratch& s, float* accum,
                               Partial partial = {}, unsigned rows_in_group = 1U) {
    constexpr bool unscaled = F == Format::bf16 || F == Format::fp16;
    constexpr unsigned key_step = Backend::template key_step<F>();
    const float negative_infinity = sf::u2f(0xff800000U);
    const unsigned live_queries = args.query_rows - first_query;
    const unsigned rows = Grouped ? rows_in_group : live_queries < tile_rows ? live_queries : tile_rows;
    const auto kv_index = [](unsigned row, unsigned column) { return row * tile_rows + column; };
    const auto no_scale = [](unsigned, unsigned) { return 0x38U; }; // E4M3 one
    const auto query_live = [&](unsigned row) { return row < rows; };
    const auto query_row = [&](unsigned row) { return first_query + (Grouped ? 0U : row); };
    const auto query_head = [&](unsigned row) { return args.head + (Grouped ? row : 0U); };
    const auto query = [&](unsigned row, unsigned feature) {
        return query_live(row) && feature < args.key_width
                   ? operand::value(args.query, query_row(row), feature, Grouped ? row : 0U) : 0.0F;
    };
    const auto visible = [&](unsigned row, unsigned key) {
        return query_live(row) && key_visible(args, query_row(row), key);
    };

    if (lane < tile_rows) {
        float amax = 0.0F;
        if constexpr (!unscaled)
            for (unsigned d = 0; d < args.key_width; ++d) amax = maximum(amax, fabsf(query(lane, d)));
        s.query_scale[lane] = amplitude_scale<F>(amax);
        const auto sink = partial.record || !query_live(lane) || !args.options.sinks.logits ? negative_infinity
                          : args.options.sinks.sink(query_row(lane), query_head(lane));
        s.running_max[lane] = sink;
        s.sum[lane] = sink == negative_infinity ? 0.0F : 1.0F;
    }
    const std::size_t output_elements = std::size_t(tile_rows) * args.value_width;
    for (std::size_t i = lane; i < output_elements; i += 32U) accum[i] = 0.0F;
    Backend::sync();

    const auto [begin, end] = partial.record ? partial.keys
                                          : visible_interval(args, first_query, Grouped ? 1U : rows, args.key_rows);
    for (unsigned block = begin == end ? tiles(end) : begin / tile_rows; block < tiles(end); ++block) {
        const unsigned first_key = block * tile_rows;
        if (lane < tile_rows) {
            const unsigned row = first_key + lane;
            bool used = false;
            if (row >= begin && row < end) {
                for (unsigned q = 0; q < rows; ++q) used = used || visible(q, row);
            }
            const auto physical = used ? physical_row(args, row) : args.physical_rows;
            s.physical[lane] = static_cast<std::uint32_t>(physical);
            s.live[lane] = used && physical < args.physical_rows;
        }
        for (unsigned i = lane; i < tile_rows * tile_rows; i += 32U) s.scores[i] = 0.0F;
        Backend::sync();

        const unsigned k_steps = args.key_width / key_step + (args.key_width % key_step != 0U ? 1U : 0U);
        for (unsigned step = 0; step < k_steps; ++step) {
            const unsigned feature = step * key_step;
            const auto qa = [&](unsigned row, unsigned d) {
                return pack_code<F>(query(row, feature + d), s.query_scale[row]);
            };
            const auto kb = [&](unsigned key, unsigned d) {
                if (!s.live[key] || feature + d >= args.key_width) return 0U;
                if constexpr (F == Format::bf16)
                    return static_cast<unsigned>(sf::bf16_encode(operand::value(args.k, s.physical[key], feature + d)));
                else return operand::raw_code(args.k, s.physical[key], feature + d);
            };
            const auto ks = [&](unsigned key, unsigned group) {
                const unsigned d = feature + group * group_size;
                return s.live[key] && d < args.key_width ? operand::raw_scale(args.k, s.physical[key], d) : 0U;
            };
            Backend::template product<F>(lane, qa, kb, no_scale, ks, s.product);
            Backend::sync();
            for (unsigned i = lane; i < tile_rows * tile_rows; i += 32U) {
                const unsigned row = i / tile_rows, key = i % tile_rows;
                if constexpr (unscaled) {
                    s.scores[i] += s.product[i];
                } else if (s.live[key]) {
                    const float scale = F == Format::nvfp4 ? operand::outer_scale(args.k, s.physical[key])
                                                         : value_scale<F>(args.k, s.physical[key], feature);
                    s.scores[i] = fmaf(s.product[i], s.query_scale[row] * scale, s.scores[i]);
                }
            }
            Backend::sync();
        }

        if (lane < tile_rows) {
            auto* p = s.scores + lane * tile_rows;
            float tile_max = negative_infinity;
            for (unsigned j = 0; j < tile_rows; ++j) {
                const unsigned key = first_key + j;
                if (s.live[j] && visible(lane, key)) {
                    p[j] *= args.score_scale;
                    if (args.options.bias.extent != 0U)
                        p[j] += args.options.bias.score_bias_absolute(query_row(lane), query_head(lane),
                            args.query_position + query_row(lane), key_position(args, key));
                } else {
                    p[j] = negative_infinity;
                }
                tile_max = maximum(tile_max, p[j]);
            }
            const float next_max = maximum(s.running_max[lane], tile_max);
            const float alpha = tile_max == negative_infinity ? 1.0F : expf(s.running_max[lane] - next_max);
            float sum = 0.0F;
            for (unsigned j = 0; j < tile_rows; ++j) {
                p[j] = p[j] == negative_infinity ? 0.0F : expf(p[j] - next_max);
                sum += p[j];
            }
            s.alpha[lane] = alpha;
            s.sum[lane] = s.sum[lane] * alpha + sum;
            s.running_max[lane] = next_max;
        }
        Backend::sync();

        for (unsigned output_tile = 0; output_tile < tiles(args.value_width); ++output_tile) {
            const unsigned feature = output_tile * tile_rows;
            if constexpr (!unscaled) {
                // A V scale depends on token and feature group. Multiply it into
                // P before quantizing; factoring one scale out of V's dot would
                // change the answer. The softmax denominator is always FP32 P.
                if (lane < tile_rows) {
                    float amax = 0.0F;
                    for (unsigned j = 0; j < tile_rows; ++j) {
                        const auto i = kv_index(lane, j);
                        const float p = s.scores[i];
                        const float folded = p == 0.0F ? 0.0F : p * value_scale<F>(args.v, s.physical[j], feature);
                        s.folded[i] = folded;
                        amax = maximum(amax, fabsf(folded));
                    }
                    s.probability_scale[lane] = amplitude_scale<F>(amax);
                }
                Backend::sync();
            }
            const auto pa = [&](unsigned row, unsigned key) {
                if (key >= tile_rows) return 0U;
                const unsigned i = kv_index(row, key);
                if constexpr (unscaled) return pack_code<F>(s.scores[i], 1.0F);
                else return pack_code<F>(s.folded[i], s.probability_scale[row]);
            };
            const auto vb = [&](unsigned column, unsigned key) {
                const unsigned d = feature + column;
                if (key >= tile_rows || !s.live[key] || d >= args.value_width) return 0U;
                if constexpr (F == Format::bf16)
                    return static_cast<unsigned>(sf::bf16_encode(operand::value(args.v, s.physical[key], d)));
                else return operand::raw_code(args.v, s.physical[key], d);
            };
            Backend::template product<F>(lane, pa, vb, no_scale, no_scale, s.product);
            Backend::sync();
            for (unsigned i = lane; i < tile_rows * tile_rows; i += 32U) {
                const unsigned row = i / tile_rows, column = feature + i % tile_rows;
                if (column >= args.value_width) continue;
                auto& out = accum[std::size_t(row) * args.value_width + column];
                const float scale = unscaled ? 1.0F : s.probability_scale[row];
                out = fmaf(s.product[i], scale, s.alpha[row] * out);
            }
            Backend::sync();
        }
    }

    if (partial.record && lane < rows) {
        auto* record = partial.record + lane * partial.row_stride;
        record[0] = s.running_max[lane];
        record[1] = s.sum[lane];
    }
    for (std::size_t i = lane; i < std::size_t(rows) * args.value_width; i += 32U) {
        const std::size_t row = i / args.value_width;
        if (partial.record) {
            partial.record[row * partial.row_stride + 2U + i % args.value_width] = accum[i];
        } else {
            auto* dst = static_cast<std::uint8_t*>(args.output.data) +
                        (Grouped ? first_query * args.output.row_stride_bytes + row * args.output.plane_stride_bytes :
                                   (first_query + row) * args.output.row_stride_bytes);
            reinterpret_cast<float*>(dst)[i % args.value_width] =
                s.sum[row] == 0.0F ? 0.0F : accum[i] / s.sum[row];
        }
    }
}
#endif
} // namespace detail
} // namespace strix::lowprec::kv_q

#undef STRIX_KV_Q_HD
#undef STRIX_KV_Q_DEVICE
