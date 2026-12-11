#pragma once

#include "strix/pair/lane_overlap.hpp"
#include "strix/pair/layer_pipeline.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::pair::layers {

// Each stage commits one row per lane for this cohort, importing/exporting the seam in lane order.
// On the last stage it fills the token reply. A cohort keeps that row shape between serial and rotated runs.
struct CohortDecodeOps {
    std::size_t row_bytes = 0;
    std::function<void(std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> ids,
                       std::span<std::byte> seam, std::span<std::uint32_t> top)> forward;
};

struct CohortDecodeStats {
    std::vector<std::vector<std::uint32_t>> ids;
    RotationStats rotation;
};

// All stages enter with the same cohorts and count; only the head's initial IDs are used. Each duplex link
// carries seams downstream and replies upstream. As in rotate_decode_cohorts, the link must buffer up to
// depth - 1 replies while another seam is sent. The caller aborts all its links on failure.
inline CohortDecodeStats decode_cohorts(const Placement& place, const DecodeCohorts& cohorts,
    std::span<const std::uint32_t> initial, std::uint32_t count, const Link* up, const Link* down,
    const CohortDecodeOps& ops, bool rotate) {
    place.check();
    if ((up != nullptr) == place.embeds() || (down != nullptr) == place.head() || cohorts.size() != place.stages() ||
        initial.empty() || !ops.forward || ops.row_bytes == 0U)
        throw std::invalid_argument("layer cohort decode: invalid placement, cohorts or binding");
    const auto lanes = initial.size();
    if (ops.row_bytes > std::numeric_limits<std::size_t>::max() - sizeof(std::uint32_t) ||
        ops.row_bytes + sizeof(std::uint32_t) > (std::numeric_limits<std::size_t>::max() - decode_header_bytes) / lanes)
        throw std::invalid_argument("layer cohort decode: seam too large");
    std::vector<bool> seen(lanes);
    for (const auto& cohort : cohorts)
        for (const auto lane : cohort) {
            if (lane >= lanes || seen[lane]) throw std::invalid_argument("layer cohort decode: invalid lane ownership");
            seen[lane] = true;
        }
    if (!std::ranges::all_of(seen, [](bool value) { return value; }))
        throw std::invalid_argument("layer cohort decode: missing lane");

    CohortDecodeStats out;
    out.ids.resize(lanes);
    if (count == 0U) return out;

    std::vector<std::uint32_t> tokens(initial.begin(), initial.end());
    if (down) down->receive(std::as_writable_bytes(std::span(tokens)));
    if (up) up->send(std::as_bytes(std::span(tokens)));
    for (std::size_t lane = 0; lane < lanes; ++lane) out.ids[lane].push_back(tokens[lane]);

    constexpr std::uint64_t cohort_seam_magic = 0x4d4145534843ULL, reply_magic = 0x594c5045524843ULL;
    std::vector<std::uint64_t> issued(cohorts.size()), finished(cohorts.size());
    std::vector<std::uint32_t> inputs(lanes), picks(lanes);
    std::vector<std::byte> packet(decode_header_bytes + lanes * (ops.row_bytes + sizeof(std::uint32_t)));
    const auto send = [](const Link& link, std::span<std::byte> data, std::uint64_t magic, std::size_t cohort, std::uint64_t round) {
        SeamCrc crc;
        crc.update(data.subspan(decode_header_bytes));
        const std::uint64_t header[] = {magic, cohort, round, crc.value()};
        std::memcpy(data.data(), header, sizeof header);
        link.send(data);
    };
    const auto receive = [](const Link& link, std::span<std::byte> data, std::uint64_t magic, std::size_t cohort, std::uint64_t round) {
        link.receive(data);
        std::uint64_t header[4];
        std::memcpy(header, data.data(), sizeof header);
        SeamCrc crc;
        crc.update(data.subspan(decode_header_bytes));
        if (header[0] != magic || header[1] != cohort || header[2] != round || header[3] != crc.value())
            throw std::runtime_error("layer cohort decode: frame order or checksum mismatch");
    };
    const auto remember = [&](std::size_t c, std::span<const std::uint32_t> top) {
        for (std::size_t r = 0; r < top.size(); ++r) {
            const auto lane = cohorts[c][r];
            tokens[lane] = top[r];
            out.ids[lane].push_back(top[r]);
        }
    };
    const auto issue = [&](std::size_t c) {
        const auto& group = cohorts[c];
        if (group.empty() || issued[c] == count - 1U) return false;
        const auto round = issued[c]++;
        const auto ids = std::span(inputs).first(group.size());
        const auto top = std::span(picks).first(group.size());
        const auto id_bytes = std::as_writable_bytes(ids);
        const auto reply = std::span(packet).first(decode_header_bytes + id_bytes.size());
        const auto seam_frame = std::span(packet).first(reply.size() + group.size() * ops.row_bytes);
        const auto seam = seam_frame.subspan(reply.size());
        if (up) {
            receive(*up, seam_frame, cohort_seam_magic, c, round);
            std::ranges::copy(reply.subspan(decode_header_bytes), id_bytes.begin());
        } else {
            for (std::size_t r = 0; r < group.size(); ++r) ids[r] = tokens[group[r]];
            std::ranges::copy(id_bytes, reply.subspan(decode_header_bytes).begin());
        }
        ops.forward(group, ids, seam, top);
        if (down) send(*down, seam_frame, cohort_seam_magic, c, round);
        else {
            remember(c, top);
            if (up) {
                std::ranges::copy(std::as_bytes(top), reply.subspan(decode_header_bytes).begin());
                send(*up, reply, reply_magic, c, round);
            }
        }
        return true;
    };
    const auto finish = [&](std::size_t c) {
        if (!down) return;  // the head publishes replies as soon as its pass completes
        const auto top = std::span(picks).first(cohorts[c].size());
        const auto reply = std::span(packet).first(decode_header_bytes + top.size_bytes());
        receive(*down, reply, reply_magic, c, finished[c]++);
        std::ranges::copy(reply.subspan(decode_header_bytes), std::as_writable_bytes(top).begin());
        remember(c, top);
        if (up) up->send(reply);
    };
    out.rotation = rotate_decode_cohorts(cohorts.size(), issue, finish, rotate ? cohorts.size() : 1U);
    return out;
}

}  // namespace strix::pair::layers
