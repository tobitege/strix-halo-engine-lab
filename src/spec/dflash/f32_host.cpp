// Host reference drafter.
#include "strix/env_flags.hpp"
#include "gemma4/dflash/dflash.hpp"
#include "spec/dflash/host_checks.hpp"
#include "strix/spec/greedy_prefix.hpp"
#include "gemma4/exl3/format.hpp"
#include "strix/attn/tagged_block_plan.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace strix::gemma4::dflash {
using host_detail::require;
using host_detail::finite;
namespace {

using AttentionPlan = attn::tagged_block::Plan<window, block, attention_chunk>;

void check_matrix(const Bf16Matrix& m, std::size_t outputs, std::size_t width) {
    require(m.outputs == outputs && m.width == width && m.bits.size() == outputs * width,
            "invalid matrix dimensions");
    for (std::uint16_t b : m.bits) require((b & 0x7f80U) != 0x7f80U, "nonfinite BF16 weight");
}

void check_norm(std::span<const float> w, std::size_t width) {
    require(w.size() == width, "invalid norm dimensions");
    finite(w);
}

} // namespace

void Shape::validate() const {
    require(hidden > 0 && hidden <= 2560 && layers > 0 && layers <= 5 && heads > 0 && heads <= 32 &&
            kv_heads > 0 && heads == 4 * kv_heads && head_dim > 0 && head_dim <= 128 &&
            head_dim % 2 == 0 && inter > 0 && inter <= 5120, "invalid draft shape");
}

void Weights::validate() const {
    shape.validate();
    const Shape& s = shape;
    check_matrix(fc, s.hidden, s.tap_width());
    check_norm(context_norm, s.hidden);
    check_norm(final_norm, s.hidden);
    require(layer.size() == s.layers, "layer count mismatch");
    for (const auto& w : layer) {
        check_matrix(w.q, s.q_width(), s.hidden);
        check_matrix(w.k, s.kv_width(), s.hidden);
        check_matrix(w.v, s.kv_width(), s.hidden);
        check_matrix(w.o, s.hidden, s.q_width());
        check_matrix(w.gate, s.inter, s.hidden);
        check_matrix(w.up, s.inter, s.hidden);
        check_matrix(w.down, s.hidden, s.inter);
        check_norm(w.input_norm, s.hidden);
        check_norm(w.ffn_norm, s.hidden);
        check_norm(w.q_norm, s.head_dim);
        check_norm(w.k_norm, s.head_dim);
    }
    require(std::isfinite(logit_scale) && logit_scale > 0.0F && std::isfinite(logit_cap) && logit_cap >= 0.0F,
            "invalid draft logit policy");
    require(std::isfinite(checkpoint_embedding_scale), "invalid embedding scale metadata");
}

void RopeView::validate() const {
    require(positions > 0 && positions <= position_limit && head_dim > 0 && head_dim % 2 == 0 &&
            cosine.size() == std::size_t{positions} * (head_dim / 2) && sine.size() == cosine.size(),
            "invalid RoPE table dimensions");
    finite(cosine);
    finite(sine);
}

bool context_visible(std::uint64_t query, std::uint64_t anchor, std::uint64_t key) {
    return key < anchor && key >= AttentionPlan::first(query, 0U);
}

std::vector<std::uint64_t> visible_positions(std::uint64_t anchor, std::uint32_t row) {
    require(row < block && anchor <= position_limit - block, "invalid full draft block position");
    const auto first = AttentionPlan::first(anchor, row);
    std::vector<std::uint64_t> result;
    for (std::uint64_t p = first; p < anchor + block; ++p) result.push_back(p);
    return result;
}

Verdict verify_greedy(std::span<const std::uint32_t> proposals, std::span<const std::uint32_t> greedy,
                      std::size_t budget, std::span<const std::uint32_t> eos, Acceptance* stats) {
    require(proposals.size() <= max_drafts && greedy.size() == proposals.size() + 1, "invalid verify window");
    Verdict v;
    const auto matches = spec::greedy_matching_prefix(proposals, greedy);
    const auto available = greedy.first(std::min(budget, matches + 1));
    const auto stop = std::ranges::find_first_of(available, eos);
    v.stopped = stop != available.end();
    const auto emitted = static_cast<std::size_t>(stop - available.begin()) + std::size_t(v.stopped);
    v.emitted.assign(available.begin(), available.begin() + std::ptrdiff_t(emitted));
    v.eligible = static_cast<std::uint32_t>(std::min(proposals.size(), emitted));
    v.accepted = static_cast<std::uint32_t>(std::min(matches, emitted));
    v.processed = static_cast<std::uint32_t>(v.emitted.size());
    if (stats) {
        ++stats->cycles;
        stats->attempted += proposals.size();
        stats->eligible += v.eligible;
        stats->accepted += v.accepted;
        stats->emitted += v.emitted.size();
        for (std::size_t d = 0; d < v.eligible; ++d) {
            ++stats->depth_eligible[d];
            if (d < v.accepted) ++stats->depth_accepted[d];
            else ++stats->rejection_depth[d];
        }
        if (!proposals.empty() && v.accepted == proposals.size()) ++stats->all_accepted;
    }
    return v;
}

std::uint32_t admit_window(std::uint32_t requested, std::uint64_t position, std::size_t budget,
                           bool enabled, bool serial_policy, double conservative_speedup, bool automatic) {
    require(requested <= max_drafts && position < position_limit, "invalid window request");
    if (!enabled || serial_policy || budget <= 1 || position > position_limit - block) return 0;
    if (automatic && (!std::isfinite(conservative_speedup) || conservative_speedup < 1.05)) return 0;
    return static_cast<std::uint32_t>(std::min<std::size_t>(requested, budget - 1));
}


namespace {

void linear(const Bf16Matrix& w, std::span<const float> x, std::size_t rows, std::span<float> out) {
    require(x.size() == rows * w.width && out.size() == rows * w.outputs &&
            w.bits.size() == std::size_t{w.width} * w.outputs, "linear shape mismatch");
    for (std::uint32_t o = 0; o < w.outputs; ++o) {
        const auto* row = w.bits.data() + std::size_t{o} * w.width;
        for (std::size_t r = 0; r < rows; ++r)
            out[r * w.outputs + o] = gemma4::chunk16_dot(
                [&](std::uint32_t i) { return gemma4::bf16_value(row[i]); }, x.data() + r * w.width, w.width);
    }
    finite(out);
}

void norm_rows(std::span<const float> x, std::span<const float> w, std::span<float> out) {
    require(!w.empty() && x.size() % w.size() == 0 && out.size() == x.size(), "norm shape mismatch");
    for (std::size_t r = 0; r < x.size() / w.size(); ++r) {
        const float* row = x.data() + r * w.size();
        require(std::isfinite(gemma4::lane_dot(row, row, static_cast<std::uint32_t>(w.size()))), "nonfinite norm reduction");
        gemma4::rms_norm(x.data() + r * w.size(), w.data(), out.data() + r * w.size(), static_cast<std::uint32_t>(w.size()));
    }
    finite(out);
}

void norm_rope(std::span<float> values, std::span<const float> weight, RopeView rope, std::uint64_t position) {
    require(position < rope.positions && weight.size() == rope.head_dim && values.size() % rope.head_dim == 0,
            "head norm/RoPE shape mismatch");
    const std::size_t half = rope.head_dim / 2;
    for (std::size_t h = 0; h < values.size() / rope.head_dim; ++h) {
        float* v = values.data() + h * rope.head_dim;
        require(std::isfinite(gemma4::lane_dot(v, v, rope.head_dim)), "nonfinite head norm reduction");
        gemma4::rms_norm(v, weight.data(), v, rope.head_dim);
        gemma4::apply_rope(v, rope.head_dim, static_cast<std::uint32_t>(half),
                           rope.cosine.data() + position * half, rope.sine.data() + position * half);
    }
    finite(values);
}

std::size_t row_bytes(WeightFormat format, std::uint32_t width) {
    switch (format) {
    case WeightFormat::bf16: return std::size_t{width} * 2;
    case WeightFormat::f32: return std::size_t{width} * 4;
    case WeightFormat::q8_0: require(width % 32 == 0, "Q8 row alignment"); return std::size_t{width / 32} * 34;
    case WeightFormat::q4_k: require(width % 256 == 0, "Q4 row alignment"); return std::size_t{width / 256} * 144;
    case WeightFormat::q6_k: require(width % 256 == 0, "Q6 row alignment"); return std::size_t{width / 256} * 210;
    case WeightFormat::exl3_mul1: break;
        default: break;
    }
    throw std::runtime_error("dflash: unsupported target weight format");
}

void check_view(LinearView view) {
    if (view.format == WeightFormat::exl3_mul1) { exl3::validate(view); return; }
    require(view.data && view.inputs > 0 && view.outputs > 0 && view.row_bytes >= row_bytes(view.format, view.inputs),
            "invalid target linear view");
}

float coefficient(LinearView view, std::uint32_t row, std::uint32_t i) {
    const auto* p = view.data + std::size_t{row} * view.row_bytes;
    switch (view.format) {
    case WeightFormat::bf16: return gemma4::bf16_value(gemma4::load16(p + 2 * i));
    case WeightFormat::f32: {
        p += 4 * i;
        return std::bit_cast<float>(std::uint32_t{p[0]} | (std::uint32_t{p[1]} << 8) |
                                    (std::uint32_t{p[2]} << 16) | (std::uint32_t{p[3]} << 24));
    }
    case WeightFormat::q8_0: return gemma4::q8_0_value(p + std::size_t{i / 32} * 34, i % 32);
    case WeightFormat::q4_k: return gemma4::q4_k_value(p + std::size_t{i / 256} * 144, i % 256);
    case WeightFormat::q6_k: return gemma4::q6_k_value(p + std::size_t{i / 256} * 210, i % 256);
    case WeightFormat::exl3_mul1: break;
        default: break;
    }
    throw std::runtime_error("dflash: unsupported coefficient format");
}

} // namespace

DraftContext::DraftContext(Shape shape) : shape_(shape) {
    shape_.validate();
    k_.resize(std::size_t{shape.layers} * window * shape.kv_width());
    v_.resize(k_.size());
    tags_.fill(-1);
}

bool DraftContext::contains(std::uint64_t position) const {
    return position < position_limit && tags_[position % window] == static_cast<std::int64_t>(position);
}
std::span<const float> DraftContext::key(std::uint32_t layer, std::uint64_t position) const {
    require(layer < shape_.layers && contains(position), "missing committed draft key");
    return std::span<const float>(k_).subspan((std::size_t{layer} * window + position % window) * shape_.kv_width(), shape_.kv_width());
}
std::span<const float> DraftContext::value(std::uint32_t layer, std::uint64_t position) const {
    require(layer < shape_.layers && contains(position), "missing committed draft value");
    return std::span<const float>(v_).subspan((std::size_t{layer} * window + position % window) * shape_.kv_width(), shape_.kv_width());
}

void DraftContext::append(const Weights& w, RopeView rope, std::span<const float> taps,
                           std::span<const std::uint64_t> positions) {
    require(w.shape == shape_ && w.layer.size() == shape_.layers && rope.head_dim == shape_.head_dim &&
            taps.size() == positions.size() * shape_.tap_width(), "context append shape mismatch");
    if (positions.empty()) return;
    rope.validate();
    finite(taps);
    require(!initialized_ || positions.front() == frontier_, "duplicate, gap or rollback in committed context");
    for (std::size_t i = 0; i < positions.size(); ++i)
        require(positions[i] < position_limit && positions[i] < rope.positions &&
                positions[i] == positions.front() + i, "invalid committed positions");
    // Only the recent prefill tail is needed; staging all retained layers makes failure atomic.
    const std::size_t skip = positions.size() > window ? positions.size() - window : 0;
    positions = positions.subspan(skip);
    taps = taps.subspan(skip * shape_.tap_width());
    const std::size_t n = positions.size(), kw = shape_.kv_width();
    std::vector<float> projected(n * shape_.hidden), c(projected.size());
    linear(w.fc, taps, n, projected);
    norm_rows(projected, w.context_norm, c);
    std::vector<float> keys(std::size_t{shape_.layers} * n * kw), values(keys.size());
    for (std::uint32_t l = 0; l < shape_.layers; ++l) {
        auto kl = std::span<float>(keys).subspan(std::size_t{l} * n * kw, n * kw);
        auto vl = std::span<float>(values).subspan(std::size_t{l} * n * kw, n * kw);
        linear(w.layer[l].k, c, n, kl);
        linear(w.layer[l].v, c, n, vl); // deliberately no V norm
        for (std::size_t r = 0; r < n; ++r) norm_rope(kl.subspan(r * kw, kw), w.layer[l].k_norm, rope, positions[r]);
    }
    for (std::uint32_t l = 0; l < shape_.layers; ++l)
        for (std::size_t r = 0; r < n; ++r) {
            const std::size_t source = (std::size_t{l} * n + r) * kw;
            const std::size_t dest = (std::size_t{l} * window + positions[r] % window) * kw;
            std::copy_n(keys.data() + source, kw, k_.data() + dest);
            std::copy_n(values.data() + source, kw, v_.data() + dest);
        }
    for (auto p : positions) tags_[p % window] = static_cast<std::int64_t>(p);
    frontier_ = positions.back() + 1;
    initialized_ = true;
}

std::vector<float> block_forward(const Weights& w, const DraftContext& context, RopeView rope,
                                 std::span<const float> embedded, std::uint64_t position,
                                 ForwardDiagnostics* diagnostics) {
    const Shape& s = w.shape;
    require(context.shape() == s && context.frontier() == position && w.layer.size() == s.layers &&
            embedded.size() == std::size_t{block} * s.hidden && position <= position_limit - block &&
            rope.head_dim == s.head_dim && position + block <= rope.positions, "invalid draft block");
    rope.validate();
    finite(embedded);
    if (diagnostics) diagnostics->gates.clear();
    const auto all_positions = visible_positions(position, 0);
    for (auto p : all_positions) if (p < position) require(context.contains(p), "incomplete committed context tail");
    const std::size_t qw = s.q_width(), kw = s.kv_width();
    std::vector<float> residual(embedded.begin(), embedded.end()), x(residual.size()), output(residual.size()),
        q(block * qw), kb(block * kw), vb(block * kw), att(block * qw), gate(std::size_t{block} * s.inter), up(gate.size());
    for (std::uint32_t l = 0; l < s.layers; ++l) {
        const auto& lw = w.layer[l];
        norm_rows(residual, lw.input_norm, x);
        linear(lw.q, x, block, q); linear(lw.k, x, block, kb); linear(lw.v, x, block, vb);
        for (std::uint32_t r = 0; r < block; ++r) {
            norm_rope(std::span<float>(q).subspan(r * qw, qw), lw.q_norm, rope, position + r);
            norm_rope(std::span<float>(kb).subspan(r * kw, kw), lw.k_norm, rope, position + r);
        }
        for (std::uint32_t r = 0; r < block; ++r) {
            const auto visible = visible_positions(position, r);
            auto key = [&](std::uint64_t p) {
                return p < position ? context.key(l, p) : std::span<const float>(kb).subspan((p - position) * kw, kw);
            };
            auto value = [&](std::uint64_t p) {
                return p < position ? context.value(l, p) : std::span<const float>(vb).subspan((p - position) * kw, kw);
            };
            for (std::uint32_t h = 0; h < s.heads; ++h) {
                const std::size_t g = h / 4, hd = s.head_dim;
                const float* query = q.data() + r * qw + h * hd;
                std::vector<float> scores(visible.size());
                float maximum = -std::numeric_limits<float>::infinity();
                for (std::size_t j = 0; j < visible.size(); ++j) {
                    scores[j] = gemma4::lane_dot(query, key(visible[j]).data() + g * hd, s.head_dim) * attention_scale;
                    maximum = std::max(maximum, scores[j]);
                }
                finite(scores);
                for (float& score : scores) {
                    const float delta = score - maximum;
                    require(std::isfinite(delta), "nonfinite softmax difference");
                    score = gemma4::declared_exp(delta);
                }
                std::vector<float> numerator(hd, 0.0F), partial(hd, 0.0F);
                float denominator = 0.0F, part = 0.0F;
                std::uint64_t chunk = visible.front() / gemma4::attention_chunk;
                auto merge = [&] {
                    denominator = denominator + part;
                    for (std::size_t d = 0; d < hd; ++d) numerator[d] = numerator[d] + partial[d];
                    part = 0.0F;
                    std::fill(partial.begin(), partial.end(), 0.0F);
                };
                for (std::size_t j = 0; j < visible.size(); ++j) {
                    const auto next_chunk = visible[j] / gemma4::attention_chunk;
                    if (next_chunk != chunk) { merge(); chunk = next_chunk; }
                    part = part + scores[j];
                    const float* v = value(visible[j]).data() + g * hd;
                    for (std::size_t d = 0; d < hd; ++d) partial[d] = partial[d] + scores[j] * v[d];
                }
                merge();
                for (std::size_t d = 0; d < hd; ++d) att[r * qw + h * hd + d] = numerator[d] / denominator;
            }
        }
        finite(att);
        linear(lw.o, att, block, output);
        for (std::size_t i = 0; i < residual.size(); ++i) residual[i] = residual[i] + output[i];
        norm_rows(residual, lw.ffn_norm, x);
        linear(lw.gate, x, block, gate); linear(lw.up, x, block, up);
        if (diagnostics) {
            const auto range = std::minmax_element(gate.begin(), gate.end());
            diagnostics->gates.push_back({*range.first, *range.second,
                static_cast<std::size_t>(std::count_if(gate.begin(), gate.end(),
                    [](float value) { return value < -88.0F; }))});
        }
        for (std::size_t i = 0; i < gate.size(); ++i) gate[i] = declared_silu(gate[i]) * up[i];
        finite(gate);
        linear(lw.down, gate, block, output);
        for (std::size_t i = 0; i < residual.size(); ++i) residual[i] = residual[i] + output[i];
        finite(residual);
    }
    norm_rows(residual, w.final_norm, output);
    return output;
}

std::vector<float> embed_block(std::uint32_t anchor, LinearView table) {
    check_view(table);
    require(anchor < table.outputs && mask_id < table.outputs, "embedding token out of range");
    std::vector<float> result(std::size_t{block} * table.inputs);
    for (std::uint32_t r = 0; r < block; ++r)
        for (std::uint32_t i = 0; i < table.inputs; ++i)
            result[std::size_t{r} * table.inputs + i] = gemma4::embedding_value(coefficient(table, r == 0 ? anchor : mask_id, i));
    finite(result);
    return result;
}

std::array<std::uint32_t, max_drafts> proposals_from_hidden(const Weights& w,
    std::span<const float> normalized_block, LinearView head) {
    check_view(head);
    require(std::isfinite(w.logit_scale) && w.logit_scale > 0.0F && std::isfinite(w.logit_cap) && w.logit_cap >= 0.0F,
            "invalid draft head policy");
    require(head.inputs == w.shape.hidden && normalized_block.size() == std::size_t{block} * head.inputs,
            "target head shape mismatch");
    finite(normalized_block);
    std::array<std::uint32_t, max_drafts> result{};
    std::array<float, max_drafts> best;
    best.fill(-std::numeric_limits<float>::infinity());
    if (head.format == WeightFormat::exl3_mul1) {
        std::vector<float> logits(std::size_t(max_drafts) * head.outputs);
        exl3::linear(head, normalized_block.data() + head.inputs, max_drafts, logits.data());
        for (unsigned d = 0; d < max_drafts; ++d)
            for (unsigned token = 0; token < head.outputs; ++token) {
                float logit = logits[std::size_t(d) * head.outputs + token] * w.logit_scale;
                require(std::isfinite(logit), "nonfinite EXL3 draft logit");
                if (w.logit_cap > 0.0F) logit = gemma4::declared_tanh(logit / w.logit_cap) * w.logit_cap;
                if (gemma4::better(logit, token, best[d], result[d])) { best[d] = logit; result[d] = token; }
            }
        return result;
    }
    for (std::uint32_t token = 0; token < head.outputs; ++token) {
        std::vector<float> decoded(head.inputs);
        for (std::uint32_t i = 0; i < head.inputs; ++i) decoded[i] = coefficient(head, token, i);
        finite(decoded);
        for (std::uint32_t d = 0; d < max_drafts; ++d) {
            float logit = gemma4::chunk16_dot([&](std::uint32_t i) { return decoded[i]; },
                normalized_block.data() + std::size_t{d + 1} * head.inputs, head.inputs) * w.logit_scale;
            require(std::isfinite(logit), "nonfinite draft logit");
            if (w.logit_cap > 0.0F) {
                const float scaled = logit / w.logit_cap;
                require(std::isfinite(scaled), "nonfinite draft cap input");
                logit = gemma4::declared_tanh(scaled) * w.logit_cap;
            }
            if (gemma4::better(logit, token, best[d], result[d])) { best[d] = logit; result[d] = token; }
        }
    }
    return result;
}

} // namespace strix::gemma4::dflash
