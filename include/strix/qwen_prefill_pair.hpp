#pragma once
#include "strix/qwen_prefill_pipeline.hpp"
#include "strix/pair/pipe.hpp"
#include "strix/pair/stage_map.hpp"
#include "strix/dist/pipeline_timeline.hpp"
#include "strix/env_flags.hpp"
#include <array>
#include <algorithm>
#include <memory>
#include <cstdlib>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <span>
#include <thread>
#include <chrono>
#include <cstdio>
#include "strix/levers.hpp"

namespace strix::pair::layers { struct StageSeamPort; }  // strix/pair/layer_pipeline.hpp

namespace strix::qwen_pp {
inline bool pipe_enabled() {
    const char* value = ::strix::levers::raw("STRIX_QWEN_PF_PIPE");
    return value && std::string_view(value) == "1";
}
inline bool pipe_profile_enabled() {
    const char* value = ::strix::levers::raw("STRIX_QWEN_PF_PIPE_PROFILE");
    return value && std::string_view(value) == "1";
}
// The pipe, staging contract and CRC are the shared two-stage seam (strix/pair/pipe.hpp); Qwen adds
// only its seam header contract: magic, rows, cut and its HC words.
using pair::seam_piece_bytes;
using pair::SeamCrc;
using pair::PipeStaging;
using pair::PipeFrame;
// STRIX_PAIR_TIMING=1 columns (one row per chunk; the state handoff is row `count`).
// chunk: whole chunk on the compute thread; seam-*: the seam call (acquire wait, producer fence, pack/load);
// d2h-wait/crc/wire/ack-wait/header-wait/h2d-wait: progress thread; handoff: post-prefill state transfer.
enum PairTimingColumn : std::size_t { pt_chunk, pt_seam_wait, pt_seam_fence, pt_seam_pack, pt_d2h_wait, pt_crc, pt_wire,
    pt_ack_wait, pt_header_wait, pt_h2d_wait, pt_handoff, pt_columns };
inline std::vector<const char*> pair_timing_columns() {
    return {"chunk", "seam-wait", "seam-fence", "seam-pack", "d2h-wait", "crc", "wire", "ack-wait", "header-wait", "h2d-wait", "handoff"};
}
std::shared_ptr<PipeStaging> make_hip_pipe_staging(std::size_t capacity);
// Seam header slot of the producer's row size (0..7 frame, 8..39 folded markers, 40 crc, 41 count, 42 wire,
// 43..44 stage-map words): free in the two-stage pipe.
inline constexpr std::size_t seam_row_bytes_slot = 45U;
class Pipe : public pair::Pipe {
public:
    Pipe(unsigned rank, std::uint64_t count, Send send, Receive receive, std::function<void()> abort,
        pair::StageCut cut = 24U, std::function<std::shared_ptr<PipeStaging>()> staging = {}, Checksum checksum = {},
        TransferPiece transfer_piece = {}, dist::PipelineTimeline* timeline = nullptr,
        PairGeometry geometry = PairGeometry::flash_next(), bool delivery_verified = false)
        : pair::Pipe(rank, count, std::move(send), std::move(receive), std::move(abort),
              options(checked_cut(cut, geometry), count, timeline, geometry.seam, delivery_verified), std::move(staging),
              std::move(checksum), std::move(transfer_piece)) {}
    // The pipe's options at v > 1 (StagePipes): the same timing columns, profile and recheck switches as the
    // two-stage pipe; the caller adds its validator.
    static pair::PipeOptions stage_options(dist::PipelineTimeline* timeline, bool delivery_verified) {
        pair::PipeOptions value;
        value.timeline = timeline;
        value.timing = {pt_d2h_wait, pt_crc, pt_wire, pt_ack_wait, pt_header_wait, pt_h2d_wait};
        value.profile_label = "qwen-stage-profile";
        value.profile = pipe_profile_enabled();
        value.recheck_sent = envcfg::flag("STRIX_PAIR_SEAM_RECHECK", false);
        value.delivery_verified = delivery_verified;
        return value;
    }
private:
    static std::uint64_t checked_cut(pair::StageCut cut, const PairGeometry& geometry) {
        if (cut.layer == 0U || cut.layer >= geometry.layers) throw std::invalid_argument("pair prefill invalid cut");
        return cut.wire();
    }
    static pair::PipeOptions options(std::uint64_t cut, std::uint64_t count, dist::PipelineTimeline* timeline,
                                     SeamGeometry seam, bool delivery_verified) {
        pair::PipeOptions value;
        value.timeline = timeline;
        value.delivery_verified = delivery_verified;
        value.timing = {pt_d2h_wait, pt_crc, pt_wire, pt_ack_wait, pt_header_wait, pt_h2d_wait};
        value.profile_label = "qwen-pair-profile";
        value.profile = pipe_profile_enabled();
        value.recheck_sent = envcfg::flag("STRIX_PAIR_SEAM_RECHECK", false);
        value.validate = [cut, count, seam](const pair::PipeHeader& header, std::uint64_t sequence) {
            if (header[0] != Seam::magic || header[1] != sequence || header[42] != 3U ||
                header[41] != count || header[3] == 0U || header[3] > 16384U ||
                header[4] != cut || header[7] > 32U)
                throw std::runtime_error("pair prefill invalid seam header or cut mismatch");
            // Both ranks must carry the same model geometry: the producer stamps its row size.
            if (header[seam_row_bytes_slot] != seam.row_bytes())
                throw std::runtime_error("pair prefill seam row size mismatch (the ranks run different model geometries)");
            return static_cast<std::size_t>(header[3]) * seam.row_bytes();
        };
        return value;
    }
};
// Engine validator of an interleaved (v > 1, wire 4) Qwen seam: StagePipes has already checked [42]-[44], so [43] is
// the boundary whose cut [4] must carry; the Qwen words are the two-stage contract's ([0], [3], [7], row size).
inline std::function<std::size_t(const pair::PipeHeader&, std::uint64_t)> stage_seam_validator(
    const pair::StageMap& map, SeamGeometry seam) {
    return [cuts = map.cuts, seam](const pair::PipeHeader& header, std::uint64_t sequence) {
        if (header[0] != Seam::magic || header[1] != sequence || header[3] == 0U || header[3] > 16384U ||
            header[7] > 32U || header[43] + 2U > cuts.size() || header[4] != cuts[header[43] + 1U].wire())
            throw std::runtime_error("pair prefill invalid stage seam header or cut mismatch");
        if (header[seam_row_bytes_slot] != seam.row_bytes())
            throw std::runtime_error("pair prefill seam row size mismatch (the ranks run different model geometries)");
        return static_cast<std::size_t>(header[3]) * seam.row_bytes();
    };
}
// One pipeline per process; all native tile owners share its ordered chunk sequence.
struct PipeContext {
    Pipe* pipe = nullptr;
    unsigned rank = 0;
    std::uint64_t sequence = 0;
    std::uint64_t identity = 0;
    std::uint32_t cut = 24;
    dist::PipelineTimeline* timeline = nullptr; // STRIX_PAIR_TIMING=1 only
    bool half = false; // half-layer cut: stage A also runs the attention sub-block of layer `cut`
    // Interleaved virtual stages (v > 1 pair and the one-node emulation): the shared executor's seam port of the
    // running step (pair::layers::prefill / prefill_local, StageOps::step) instead of `pipe`, and the step's map; the
    // executor owns the frames and their acquire / release order. Set by stage_ops around each cursor advance.
    const pair::layers::StageSeamPort* seams = nullptr;
    const pair::StageMap* stage_map = nullptr;
};
inline PipeContext pipe_context;
inline std::uint64_t token_hash(std::span<const std::uint32_t> tokens) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (const auto token : tokens) { hash ^= token; hash *= 1099511628211ULL; }
    return hash;
}
} // namespace strix::qwen_pp
