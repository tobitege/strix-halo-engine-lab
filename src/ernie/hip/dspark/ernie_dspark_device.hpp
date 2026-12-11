#pragma once
// ERNIE 5.5 Flash Preview DSpark drafter on the device, in the one DSpark home (src/dspark_common, next to the DeepSeek /
// MiniMax Markov kernels; model adapter on the shared families; rank 1, the rank that holds the tapped layers 40/41/42 and
// the lm_head). The Device of the shared strix/spec/dspark_block_forward.hpp (BlockForwardBinding):
//
//   write_taps(tap, block, rows, first) the target's stream rows of a tap layer -> the BF16 stream mean in the tap slots
//                                      of positions [first, first+rows) (device kernel, dspark_common/tap_mean_device.hpp;
//                                      no host copy, no fence; a rejected row's slot is rewritten by the next window).
//   append_context(first, rows)        f = RMS(B(W_feat . concat(a_0, a_1, a_2)), w_feat) per committed row (FP8 feature
//                                      projection on the shared row sweep), then per block i the key/value row
//                                      c_i = RMS(B(W_kv_i f), w_kv_i) with the draft RoPE at the row's true position into
//                                      the block's own cache (AttentionLayer::context_rows).
//   run_block(ids, anchor)             embeddings of [anchor, 1024 x 6] on four streams, three decoders (ResidualSite ->
//                                      AttentionLayer::block_rows bidirectional over context + block -> ResidualSite ->
//                                      FfnLayer, all under "model.mtp.I."), the mtp head closure (hc_head_*, model.mtp.norm)
//                                      and the shared lm_head: the base logits z_j of the seven rows, once.
//   select(row, prev)                  b = markov_w2 . markov_w1[:, prev]; scores = z_row + b; MultiMax (shared hinges) once;
//                                      the first maximum by the shared device argmax (core::ResidentGreedy; one id to
//                                      the host, never the scores). Markov rows are read in order by the binding (prev = last pick).
//
// Every operator is a shared family call (dense row sweep, hc_core, ops/norm, row_transforms, the ERNIE attention / FFN
// classes bound to the drafter's tensors); no kernel body lives here. The embedding rows of the target live on rank 0: the
// caller provides them (Embedder), the draft path asks for the anchor's row and reuses the constant noise row.
#include "core/resident_greedy.hpp"
#include "../../../spec/dspark/device/tap_mean_device.hpp"
#include "ernie/hip/attention_device.hpp"
#include "ernie/hip/block_device.hpp"
#include "ernie/hip/ffn_device.hpp"
#include "strix/ernie/draft.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace strix::ernie::device {

class DsparkDevice {
public:
    static constexpr unsigned kBlock = dspark_declaration.block, kLayers = dspark_declaration.layers;
    static constexpr unsigned kRank = model::narrow<unsigned>(draft_data::drafter::rank);
    static constexpr unsigned kTapWidth = static_cast<unsigned>(dspark_taps.size()) * kHidden, kContextChunk = 64U;
    // Tap slots: a ring of positions (slot = position % kTapRing). The binding projects pending rows before the ring
    // could wrap onto them (at most kTapRing / 2 pending + one verify window ahead).
    static constexpr unsigned kTapRing = 256U;
    // Fills row[0..4096) with the BF16 embedding row of the token (already BF16-valued floats).
    using Embedder = std::function<void(std::uint32_t id, std::span<float> row)>;

    DsparkDevice(Weights& w, Embedder embed, unsigned positions, std::uint32_t fill_token, hipStream_t stream,
                 unsigned slots = 1U)
        : embed_(std::move(embed)), fill_token_(fill_token), positions_(positions), s_(stream),
          proj_(&w.matrix("model.mtp.feature_projection.weight")), feature_gain_(gain_bits(w, "model.mtp.feature_norm.weight")),
          head_fn_(fn_rows(w, "model.mtp.mhc_contract.hc_head_fn", kStreams)),
          head_base_(w.vector("model.mtp.mhc_contract.hc_head_base", kStreams)),
          head_scale_(w.vector("model.mtp.mhc_contract.hc_head_scale", 1)), head_gain_(gain_bits(w, "model.mtp.norm.weight")),
          lm_head_(&w.matrix("lm_head.weight")), w2_(&w.matrix("model.mtp.markov_head.markov_w2.weight")), site_scratch_(w, kBlock), ffn_scratch_(kBlock) {
        for (unsigned i = 0; i < kLayers; ++i) {
            const std::string p = "model.mtp." + std::to_string(i) + ".";
            sites_.push_back(std::make_unique<ResidualSite>(w, p + "self_attention_hyper_connection.", p + "input_layernorm.weight", site_scratch_));
            sites_.push_back(std::make_unique<ResidualSite>(w, p + "mlp_hyper_connection.", p + "post_attention_layernorm.weight", site_scratch_));
            ffn_.push_back(std::make_unique<FfnLayer>(w, p, true, ffn_scratch_));
            // layer 1 selects the HCA shape; the tensors are the drafter block's, RoPE is plain interleaved at theta 8M;
            // no compressor: the key list is the sliding window alone (dspark_declaration kv = own_ring of the window)
            attention_.push_back(std::make_unique<AttentionLayer>(w, 1U, positions, p, 8.0e6, nullptr,
                                                                  AttentionLayer::History::window_only, slots));
        }
        w.host().read("model.lm_head.multimax_ranges", hinges_.thresholds);
        w.host().read("model.lm_head.multimax_ts", hinges_.gains);
        vocab_ = lm_head_->view.outputs;
        if (w2_->view.outputs != vocab_ || w2_->view.inputs != kRank) throw std::runtime_error("ERNIE dspark: markov_w2 shape");
        // markov_w1 [256][vocab] -> [vocab][256]: the column of a token becomes a contiguous row (load-time data)
        const auto w1 = w.host_values("model.mtp.markov_head.markov_w1.weight", std::size_t{kRank} * vocab_);
        w1t_.resize(w1.size());
        for (unsigned r = 0; r < kRank; ++r)
            for (std::size_t v = 0; v < vocab_; ++v) w1t_[v * kRank + r] = w1[std::size_t{r} * vocab_ + v];
        fp_mix_ = static_cast<Mix*>(w.allocate(sizeof(Mix) * kBlock));
        fp_partial_ = static_cast<float*>(w.allocate(sizeof(float) * hcc::mix_partial_floats<kHeadSpec>(kBlock, kHidden)));
        streams_ = dev<float>(std::size_t{kBlock} * kFlat);
        next_ = dev<float>(std::size_t{kBlock} * kFlat);
        x_ = dev<float>(std::size_t{kBlock} * kHidden);
        branch_ = dev<float>(std::size_t{kBlock} * kHidden);
        collapsed_ = dev<float>(std::size_t{kBlock} * kHidden);
        row_ = dev<float>(std::size_t{kBlock} * kHidden);
        logits_ = dev<float>(std::size_t{kBlock} * vocab_);
        bias_ = dev<float>(vocab_);
        scores_ = dev<float>(vocab_);
        e_ = dev<float>(kRank);
        taps_ = dev<float>(std::size_t{slots} * kTapRing * kTapWidth);
        greedy_ = std::make_unique<core::ResidentGreedy>(1U, vocab_);
        f_ = dev<float>(std::size_t{kContextChunk} * kHidden);
        f_norm_ = dev<float>(std::size_t{kContextChunk} * kHidden);
        stage_.resize(std::size_t{kBlock} * kFlat);
    }
    DsparkDevice(const DsparkDevice&) = delete;
    DsparkDevice& operator=(const DsparkDevice&) = delete;
    ~DsparkDevice() {
        for (void* p : owned_) (void)hipFree(p);
    }

    [[nodiscard]] std::size_t device_bytes() const {
        std::size_t bytes = bytes_;
        for (const auto& a : attention_) bytes += a->device_bytes();
        for (const auto& f : ffn_) bytes += f->device_bytes();
        bytes += ffn_scratch_.bytes();
        return bytes;
    }
    [[nodiscard]] unsigned vocab() const { return vocab_; }
    void select_slot(unsigned slot) {
        for (auto& layer : attention_) layer->select_slot(slot);
        active_slot_ = slot;
    }

    // Tap layer `tap` (index into dspark_taps) of target rows at positions [first, first+rows): block = their stream
    // rows [rows][4][4096] on the device; written into the ring slots (two launches when the ring wraps).
    void write_taps(unsigned tap, const float* block, unsigned rows, unsigned first, unsigned lane = 0U) {
        if (tap >= dspark_taps.size() || rows > kTapRing / 2U || std::uint64_t{first} + rows > positions_)
            throw std::invalid_argument("ERNIE dspark: tap rows outside the slots");
        for (unsigned done = 0; done < rows;) {
            const unsigned slot = (first + done) % kTapRing, n = std::min(rows - done, kTapRing - slot);
            check(::strix::dspark::taps::enqueue_stream_mean_bf16<kStreams>(
                      block + std::size_t{done} * kFlat, n, kHidden,
                      tap_rows(lane, slot) + std::size_t{tap} * kHidden, kTapWidth, s_),
                  "dspark tap mean");
            done += n;
        }
    }

    // Diagnostic (STRIX_ERNIE_DSPARK_HOST_TAPS=1): host-computed taps [rows][4096] of tap layer `tap` into the slots.
    void upload_taps(unsigned tap, std::span<const float> host, unsigned rows, unsigned first,
                     unsigned lane = 0U) {
        for (unsigned done = 0; done < rows;) {
            const unsigned slot = (first + done) % kTapRing, n = std::min(rows - done, kTapRing - slot);
            check(hipMemcpy2DAsync(tap_rows(lane, slot) + std::size_t{tap} * kHidden,
                                   kTapWidth * sizeof(float), host.data() + std::size_t{done} * kHidden,
                                   kHidden * sizeof(float), kHidden * sizeof(float), n, hipMemcpyHostToDevice, s_),
                  "dspark host taps upload");
            done += n;
        }
        check(hipStreamSynchronize(s_), "dspark host taps sync");
    }

    // The committed rows [first, first+rows) from their tap slots into the rings (stream order, no fence).
    void append_context(unsigned first, unsigned rows) {
        if (std::uint64_t{first} + rows > positions_ || rows > kTapRing) throw std::invalid_argument("ERNIE dspark: context rows");
        for (unsigned done = 0; done < rows;) {
            const unsigned slot = (first + done) % kTapRing;
            const unsigned n = std::min({kContextChunk, rows - done, kTapRing - slot});
            check(linear<true>(*proj_, tap_rows(active_slot_, slot), f_, n, s_), "dspark feature projection");
            const norm::Bf16RmsRows rms{f_, feature_gain_, f_norm_, n, kHidden, kHidden, kHidden};
            check(norm::enqueue_rms_bf16_rows(rms, kHcEps, norm::RmsRowsReduction::parallel, s_), "dspark feature norm");
            for (auto& a : attention_) check(a->context_rows(f_norm_, n, first + done, s_), "dspark context rows");
            done += n;
        }
    }

    void run_block(std::span<const std::uint32_t> ids, unsigned anchor) {
        if (ids.size() != kBlock) throw std::invalid_argument("ERNIE dspark: block rows");
        for (unsigned r = 0; r < kBlock; ++r) {
            const auto row = std::span(stage_).subspan(std::size_t{r} * kFlat, kFlat);
            if (r > 0U && ids[r] == fill_token_) std::copy_n(fill_row().begin(), kHidden, row.begin());
            else embed_(ids[r], row.first(kHidden));
            for (unsigned st = 1; st < kStreams; ++st)
                std::copy_n(row.begin(), kHidden, row.begin() + std::ptrdiff_t{st} * kHidden);
        }
        check(hipMemcpyAsync(streams_, stage_.data(), stage_.size() * sizeof(float), hipMemcpyHostToDevice, s_), "dspark embed upload");
        for (unsigned i = 0; i < kLayers; ++i) {
            const auto& att = *sites_[2U * i];
            check(att.collapse(streams_, kBlock, x_, s_), "dspark attention collapse");
            check(attention_[i]->block_rows(x_, kBlock, anchor, branch_, s_), "dspark attention");
            check(att.expand(branch_, streams_, kBlock, next_, s_), "dspark attention expand");
            const auto& mlp = *sites_[2U * i + 1U];
            check(mlp.collapse(next_, kBlock, x_, s_), "dspark ffn collapse");
            check(ffn_[i]->rows(x_, kBlock, branch_, s_), "dspark ffn");
            check(mlp.expand(branch_, next_, kBlock, streams_, s_), "dspark ffn expand");
        }
        // the head closure of the Head class with the drafter's parameters, without the hinges (they follow the Markov sum)
        const norm::Bf16RmsRows rms{collapsed_, head_gain_, row_, kBlock, kHidden, kHidden, kHidden};
        check(hcc::enqueue_mixes<kHeadSpec>(streams_, head_fn_, head_base_, head_scale_, kBlock, kHidden, 0U, kHcEps, kHcEps,
                                            fp_mix_, fp_partial_, s_), "dspark head mixes");
        check(hcc::enqueue_collapse<kHeadSpec>(streams_, fp_mix_, kBlock, kHidden, collapsed_, s_), "dspark head collapse");
        check(norm::enqueue_rms_bf16_rows(rms, kHcEps, norm::RmsRowsReduction::serial_reference, s_), "dspark head norm");
        check(linear<true>(*lm_head_, row_, logits_, kBlock, s_), "dspark lm_head");
    }

    std::uint32_t select(unsigned row, std::uint32_t prev) {
        if (row >= kBlock || prev >= vocab_) throw std::invalid_argument("ERNIE dspark: select arguments");
        check(hipMemcpyAsync(e_, w1t_.data() + std::size_t{prev} * kRank, kRank * sizeof(float), hipMemcpyHostToDevice, s_),
              "dspark markov row");
        check(linear<true>(*w2_, e_, bias_, 1U, s_), "dspark markov projection");
        check(core::row_transforms::elements(vocab_, core::row_transforms::Add{logits_ + std::size_t{row} * vocab_, bias_, scores_}, s_),
              "dspark markov sum");
        check(core::enqueue_logit_hinges(1U, vocab_, scores_, hinges_, true, s_), "dspark multimax");
        greedy_->enqueue(std::span<const float>(scores_, vocab_), s_);
        check(hipStreamSynchronize(s_), "dspark select sync");
        const auto id = greedy_->token(0);
        if (id == ::strix::head_argmax::kNone) throw std::runtime_error("ERNIE dspark: no finite draft score");
        return id;
    }

private:
    using Mix = hcc::MixRow<kHeadSpec>;
    template <class T> T* dev(std::size_t count) {
        void* p = nullptr;
        check(hipMalloc(&p, count * sizeof(T)), "dspark scratch");
        owned_.push_back(p);
        bytes_ += count * sizeof(T);
        return static_cast<T*>(p);
    }
    const std::vector<float>& fill_row() {
        if (fill_.empty()) {
            fill_.resize(kHidden);
            embed_(fill_token_, fill_);
        }
        return fill_;
    }

    float* tap_rows(unsigned lane, unsigned slot) {
        return taps_ + (std::size_t{lane} * kTapRing + slot) * kTapWidth;
    }

    Embedder embed_;
    std::uint32_t fill_token_;
    unsigned positions_;
    hipStream_t s_;
    const Matrix* proj_;
    const std::uint16_t* feature_gain_;
    const float *head_fn_, *head_base_, *head_scale_;
    const std::uint16_t* head_gain_;
    const Matrix* lm_head_;
    const Matrix* w2_;
    SiteScratch site_scratch_;  // shared by the sites of the drafter's layers
    FfnScratch ffn_scratch_;    // shared by its FFNs
    std::vector<std::unique_ptr<ResidualSite>> sites_;
    std::vector<std::unique_ptr<AttentionLayer>> attention_;
    std::vector<std::unique_ptr<FfnLayer>> ffn_;
    core::LinearQuadraticHinges hinges_{};
    unsigned vocab_ = 0;
    unsigned active_slot_ = 0;
    std::vector<float> w1t_, stage_, fill_;
    std::unique_ptr<core::ResidentGreedy> greedy_;  // the shared device argmax of select()
    Mix* fp_mix_ = nullptr;
    float* fp_partial_ = nullptr;
    float *streams_ = nullptr, *next_ = nullptr, *x_ = nullptr, *branch_ = nullptr, *collapsed_ = nullptr, *row_ = nullptr,
          *logits_ = nullptr, *bias_ = nullptr, *scores_ = nullptr, *e_ = nullptr, *taps_ = nullptr, *f_ = nullptr, *f_norm_ = nullptr;
    std::vector<void*> owned_;
    std::size_t bytes_ = 0;
};

} // namespace strix::ernie::device
