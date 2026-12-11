#pragma once
// The production calls of the Inkling 2 Mini spec program (Inkling2StepCalls, hip_binders_inkling2.hpp) on the loaded
// resident backend: the decode walk of MiniResidentForward::ChunkForward<false> (inkling2_mini_resident_forward.hpp
// run / run_layer / the pass hooks / convolve / convolve_add) for one row, cut at the spec's call groups. Same backend
// calls, same images, same order, same fast-path admissions (attention_tail, moe_tail, try_layer_read_norm,
// try_layer_input_set, try_output_read_norm, try_convolve_add). Not mirrored: the copy fold (an aliasing of images,
// same bits), draft taps, calibration moments and the step clocks (no effect on the logits).
//
// The session transaction stays the caller's (MiniResidentSessionState::append around the program submit, as
// MiniResidentForward::append); `begin` binds the step's chunk and the embedding row the decoder prepared, and the
// head / pick of the decoder are the caller's hooks (the resident decoder's finalize and greedy).
#include "exec/hip_binders_inkling2.hpp"
#include "inkling2/inkling2_mini_resident_forward.hpp"

#include <array>
#include <functional>
#include <stdexcept>
#include <string>

namespace strix::exec {

template <class Backend>
class Inkling2Walk final : public Inkling2StepCalls {
public:
    using Forward = inkling2::MiniResidentForward<Backend>;
    using Rows = inkling2::MiniMutableRows;
    using ConstRows = inkling2::MiniConstRows;
    struct Hooks {
        std::function<void(const HipStepHost&, ConstRows embeddings)> embed;   // embedding + embed norm, decoder's
        std::function<void(const HipStepHost&, ConstRows final_rows)> head;    // the decoder's finalize (LM head)
        std::function<void(HipStepOut*)> pick;                                 // the decoder's greedy into the output
    };

    // `workspace.activations` is carved as ChunkForward carves it (16 images of one row); `embeddings` / `output` are
    // the decoder's input and final rows.
    Inkling2Walk(Backend& backend, inkling2::MiniResidentSessionState& session, inkling2::MiniResidentForwardWorkspace workspace,
                 ConstRows embeddings, Rows output, Hooks hooks)
        : backend_(backend), session_(session), embeddings_(embeddings), output_(output), hooks_(std::move(hooks)) {
        constexpr auto elements = inkling2::mini_resident_activation_elements(1U) / inkling2::kMiniResidentImages;
        if (workspace.activations.size() < inkling2::mini_resident_activation_elements(1U) || embeddings.size() != elements ||
            output.size() != elements)
            throw std::invalid_argument("inkling2 spec walk: incomplete workspace");
        auto arena = workspace.activations;
        const auto take = [&] {
            const auto image = arena.first(elements);
            arena = arena.subspan(elements);
            return image;
        };
        hidden_ = take();
        entry_hidden_ = take();
        for (auto& block : block_storage_) block = take();
        for (auto& message : message_bank_) message = take();
        for (auto& read : readout_) read = take();
        for (auto& input : attention_input_) input = take();
        operator_output_ = take();
        residual_ = take();
        bank_ = {ConstRows(message_bank_[0]), ConstRows(message_bank_[1])};
    }

    // The chunk of the step about to be submitted (inside the caller's session append).
    void begin(inkling2::MiniResidentChunk chunk) {
        if (chunk.rows != 1U) throw std::invalid_argument("inkling2 spec walk: one decode row");
        chunk_ = chunk;
        block_count_ = entry_blocks_ = 0U;
    }

    void embed(const HipStepHost& step) override {
        if (hooks_.embed) hooks_.embed(step, embeddings_);
        backend_.copy(embeddings_, hidden_);  // ChunkForward::run, first == 0
    }

    void copy(Inkling2Copy what, Inkling2Visit v) override {
        switch (what) {
        case Inkling2Copy::save_core_entry:  // save_core_entry()
            entry_blocks_ = block_count_;
            backend_.copy(ConstRows(hidden_), entry_hidden_);
            return;
        case Inkling2Copy::restore_core_entry:  // restore_core_entry()
            backend_.copy(ConstRows(entry_hidden_), hidden_);
            block_count_ = entry_blocks_;
            return;
        case Inkling2Copy::capture_boundary:  // the layer-12 boundary is the newest committed block: no copy
            return;
        case Inkling2Copy::save_block: {  // run_layer block hand-over (non-fold form)
            (void)v;
            const auto block = block_storage_.at(block_count_);
            backend_.copy(ConstRows(hidden_), block);
            blocks_[block_count_++] = block;
            return;
        }
        }
    }

    void attention_input(Inkling2Visit v) override {
        enter(v);
        const auto physical = visit_.physical_layer;
        const bool full = inkling2::is_full_attention(physical);
        separate_ = full || visit_.pass != 0U;
        bool input_ready = false;
        if (physical != 0U) {
            const auto site = "attn_res.attn_queries." + std::to_string(physical - 1U);
            const auto queries = full ? 3U : 1U;
            input_ready = try_layer_read_norm(hidden_, site, queries, inkling2::MessagePath::query);
            if (!input_ready) residual_read(hidden_, site, queries);
        }
        if (!input_ready && full && visit_.pass == 0U) {
            const ConstRows q_raw = physical == 0U ? ConstRows(hidden_) : ConstRows(readout_[0]);
            const std::array<ConstRows, 3> raw{q_raw, readout_[1], readout_[2]};
            const std::array<Rows, 3> normalized{attention_input_[0], attention_input_[1], attention_input_[2]};
            if constexpr (requires { backend_.try_layer_input_set(visit_, raw, normalized); })
                input_ready = backend_.try_layer_input_set(visit_, raw, normalized);
        }
        if (!input_ready) {
            const ConstRows q_raw = physical == 0U ? ConstRows(hidden_) : ConstRows(readout_[0]);
            constexpr bool site_batch = requires { backend_.begin_controller_batch(); };
            if constexpr (site_batch) if (separate_) backend_.begin_controller_batch();
            backend_.layer_input(visit_, inkling2::MessagePath::query, q_raw, previous(), attention_input_[0]);
            if (separate_) {
                backend_.layer_input(visit_, inkling2::MessagePath::key, full ? ConstRows(readout_[1]) : q_raw, previous(),
                                     attention_input_[1]);
                backend_.layer_input(visit_, inkling2::MessagePath::value, full ? ConstRows(readout_[2]) : q_raw, previous(),
                                     attention_input_[2]);
            }
            if constexpr (site_batch) if (separate_) backend_.end_controller_batch();
        }
    }

    void attention(Inkling2Visit v) override {
        same(v);
        const ConstRows query = attention_input_[0], key = attention_input_[separate_ ? 1U : 0U],
                        value = attention_input_[separate_ ? 2U : 0U];
        block_start_ = inkling2::starts_residual_block(visit_);
        bool tailed = false, attended = false;
        mlp_read_ = mlp_normed_ = false;
        mlp_site_ = "attn_res.mlp_queries." + std::to_string(visit_.physical_layer);
        if constexpr (requires { backend_.attention_tail_enabled(); }) {
            const auto path = static_cast<unsigned>(inkling2::MiniConvolutionStream::attention);
            if (visit_state_.tape[path].empty() && backend_.attention_tail_enabled()) {
                typename Backend::TailReadout readout{blocks(), mlp_site_, readout_[0], attention_input_[0]};
                tailed = backend_.attention_tail(visit_, chunk_, query, key, value, visit_state_, operator_output_,
                                                 visit_state_.history[path], residual_,
                                                 block_start_ ? ConstRows{} : ConstRows(hidden_), block_start_ ? nullptr : &readout);
                mlp_read_ = readout.done;
                mlp_normed_ = readout.normed;
                attended = true;
            }
        }
        if (!attended) backend_.attention(visit_, chunk_, query, key, value, visit_state_, operator_output_);
        if (block_start_) {
            if (!tailed) convolve(inkling2::MiniConvolutionStream::attention, operator_output_, residual_);
            // the block hand-over itself is the spec's save_block copy (copy(Inkling2Copy::save_block))
        } else if (!tailed) {
            convolve_add(inkling2::MiniConvolutionStream::attention, operator_output_, residual_, hidden_, residual_, true, false);
        }
    }

    void moe(Inkling2Visit v) override {
        same(v);
        if (mlp_read_ && !mlp_normed_) {
            backend_.layer_input(visit_, inkling2::MessagePath::moe, ConstRows(readout_[0]), previous(), attention_input_[0]);
        } else if (!mlp_read_ && !try_layer_read_norm(residual_, mlp_site_, 1U, inkling2::MessagePath::moe)) {
            residual_read(residual_, mlp_site_, 1U);
            backend_.layer_input(visit_, inkling2::MessagePath::moe, ConstRows(readout_[0]), previous(), attention_input_[0]);
        }
        if constexpr (requires { backend_.moe_tail_enabled(); }) {
            const auto path = static_cast<unsigned>(inkling2::MiniConvolutionStream::moe);
            if (visit_state_.tape[path].empty() && backend_.moe_tail_enabled()) {
                backend_.moe_tail(visit_, ConstRows(attention_input_[0]), operator_output_, visit_state_.history[path],
                                  ConstRows(residual_), readout_[0], hidden_);
                return;
            }
        }
        backend_.moe(visit_, ConstRows(attention_input_[0]), operator_output_);
        convolve_add(inkling2::MiniConvolutionStream::moe, operator_output_, readout_[0], residual_, hidden_, false, true);
    }

    void capture_bank(Inkling2Visit) override {  // capture_previous_pass (issued at the pass end, before the restore)
        if (block_count_ != entry_blocks_ + 2U) throw std::logic_error("inkling2 spec walk: incomplete previous-pass bank");
        backend_.capture_message_bank(std::array<ConstRows, 2>{blocks_[block_count_ - 1U], ConstRows(hidden_)}, message_bank_);
    }

    void final_norm() override {  // ChunkForward::run tail
        bool ready = false;
        if constexpr (requires { backend_.try_output_read_norm(blocks(), hidden_, readout_[0], output_); })
            ready = backend_.try_output_read_norm(blocks(), hidden_, readout_[0], output_);
        if (!ready) {
            residual_read(hidden_, "attn_res.output_query", 1U);
            backend_.norm(ConstRows(readout_[0]), "norm.weight", output_);
        }
    }

    void head(const HipStepHost& step) override {
        if (!hooks_.head) throw std::logic_error("inkling2 spec walk: no head hook");
        hooks_.head(step, ConstRows(output_));
    }

    void pick(HipStepOut* out) override {
        if (!hooks_.pick) throw std::logic_error("inkling2 spec walk: no pick hook");
        hooks_.pick(out);
    }

private:
    // The logical visit of (layer, pass) in the walk's schedule, its session rows and paged binding (run_layer head).
    void enter(Inkling2Visit v) {
        constexpr auto order = inkling2::MiniLayers::schedule();
        bool found = false;
        for (const auto& visit : order)
            if (visit.physical_layer == static_cast<unsigned>(v.layer) && visit.pass == v.pass) {
                visit_ = visit;
                found = true;
            }
        if (!found) throw std::invalid_argument("inkling2 spec walk: no such visit");
        current_ = v;
        visit_state_ = session_.visit(visit_);
        if constexpr (requires { backend_.bind_paged_attention(visit_, session_, 0U, visit_state_.kv); })
            backend_.bind_paged_attention(visit_, session_, 0U, visit_state_.kv);
    }
    void same(Inkling2Visit v) const {
        if (v.layer != current_.layer || v.pass != current_.pass)
            throw std::logic_error("inkling2 spec walk: a call outside the entered visit");
    }
    std::span<const ConstRows> previous() const {
        if (visit_.pass == 0U) return {};
        return std::span<const ConstRows>(bank_);
    }
    std::span<const ConstRows> blocks() const { return std::span<const ConstRows>(blocks_).first(block_count_); }
    void residual_read(ConstRows current, std::string_view site, unsigned queries) {
        backend_.residual_read(blocks(), current, site, std::span<const Rows>(readout_).first(queries));
    }
    bool try_layer_read_norm(ConstRows current, std::string_view site, unsigned queries, inkling2::MessagePath path) {
        if constexpr (requires {
            backend_.try_layer_read_norm(blocks(), current, site, std::span(readout_), std::span(attention_input_), visit_, path);
        }) {
            return backend_.try_layer_read_norm(blocks(), current, site, std::span(readout_).first(queries),
                                                std::span(attention_input_).first(queries), visit_, path);
        }
        return false;
    }
    void convolve(inkling2::MiniConvolutionStream stream, ConstRows input, Rows output) {
        const auto path = static_cast<unsigned>(stream);
        backend_.convolve(visit_, stream, input, visit_state_.history[path], output);
    }
    void convolve_add(inkling2::MiniConvolutionStream stream, ConstRows input, Rows convolution, ConstRows residual, Rows sum,
                      bool convolution_first, bool round_sum) {
        const auto path = static_cast<unsigned>(stream);
        const auto try_fused = [&] {
            if constexpr (requires {
                backend_.try_convolve_add(visit_, stream, input, visit_state_.history[0], convolution, residual, sum,
                                          convolution_first, round_sum);
            }) {
                return visit_state_.tape[path].empty() &&
                       backend_.try_convolve_add(visit_, stream, input, visit_state_.history[path], convolution, residual, sum,
                                                 convolution_first, round_sum);
            }
            return false;
        };
        hip_decode::submit_convolve_add(try_fused, [&] { convolve(stream, input, convolution); }, [&] {
            if (convolution_first) backend_.add(ConstRows(convolution), residual, sum, round_sum);
            else backend_.add(residual, ConstRows(convolution), sum, round_sum);
        });
    }

    static constexpr std::size_t kBlocks = inkling2::kPhysicalLayers / inkling2::kResidualBlockLayers;
    Backend& backend_;
    inkling2::MiniResidentSessionState& session_;
    ConstRows embeddings_;
    Rows output_;
    Hooks hooks_;
    inkling2::MiniResidentChunk chunk_{};
    inkling2::LayerVisit visit_{};
    Inkling2Visit current_{};
    inkling2::MiniResidentVisitState visit_state_{};
    Rows hidden_, entry_hidden_, operator_output_, residual_;
    std::array<Rows, kBlocks> block_storage_{};
    std::array<Rows, 2> message_bank_{};
    std::array<ConstRows, 2> bank_{};
    std::array<Rows, 3> readout_{}, attention_input_{};
    std::array<ConstRows, kBlocks> blocks_{};
    unsigned block_count_ = 0, entry_blocks_ = 0;
    bool separate_ = false, block_start_ = false, mlp_read_ = false, mlp_normed_ = false;
    std::string mlp_site_;
};

} // namespace strix::exec
