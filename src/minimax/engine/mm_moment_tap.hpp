#pragma once
// Calibration taps of the MiniMax pair engine (off unless STRIX_MM_MOMENTS_OUT is set; rank 0 only: the inputs of the q/k/v
// projections and of the head are the same rows on both ranks). One window per gate_logits call (its token ids), the
// rows of every layer's normed attention input and of the scored final-norm rows, accumulated as per-column second
// moments (diagonal layout: 6144 values per input, the whole 60-layer set stays in host memory) and written after each
// window as a strix-calib-moments file the calibrated packer reads (--moments, techniques rtn / importance).
// o_proj is not tapped: its input is split by head across the ranks (each rank sees half of the 8192 columns).
#include "minimax/engine/mm_sp4_attn.hpp"
#include "strix/weight/calib_moments.hpp"

#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::minimax::sp4attn {

class MomentTap {
public:
    MomentTap(std::string path, std::string prefix, unsigned layers, std::uint32_t hidden)
        : path_(std::move(path)), prefix_(std::move(prefix)), hidden_(hidden),
          set_(0U, weight::calib::MomentLayout::diagonal) {
        for (unsigned l = 0; l < layers; ++l) {
            const std::vector<std::string> consumers{tensor_name(prefix_, l, Site::q), tensor_name(prefix_, l, Site::k),
                                                     tensor_name(prefix_, l, Site::v)};
            attn_.push_back(&set_.declare("L" + std::to_string(l) + ".attn_in", hidden_, consumers));
        }
        const std::vector<std::string> head{tensor_name(prefix_, 0, Site::head)};
        head_ = &set_.declare("head_in", hidden_, head);
    }
    // A new calibration window: its token ids are the provenance of every row added until the next call.
    void begin_window(std::span<const std::uint32_t> ids) {
        window_ = set_.add_window(ids);
        open_ = true;
    }
    void add_attention(unsigned layer, const float* host_rows, std::size_t rows) { add(attn_.at(layer), host_rows, rows); }
    void add_head(const float* host_rows, std::size_t rows) { add(head_, host_rows, rows); }
    // Publish the set (every window so far); the file is rewritten whole, so a failed window leaves the last good one.
    void write() const { set_.write(path_); }
    [[nodiscard]] const std::string& path() const noexcept { return path_; }

private:
    void add(weight::calib::InputMoments* input, const float* rows, std::size_t n) {
        if (!open_) throw std::logic_error("moment tap: rows before a window");
        weight::calib::InputMoments* const targets[1] = {input};
        set_.add(window_, targets, rows, n);
    }
    std::string path_, prefix_;
    std::uint32_t hidden_;
    weight::calib::MomentSet set_;
    std::vector<weight::calib::InputMoments*> attn_;
    weight::calib::InputMoments* head_ = nullptr;
    std::size_t window_ = 0;
    bool open_ = false;
};

}  // namespace strix::minimax::sp4attn
