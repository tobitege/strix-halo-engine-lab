#pragma once

#include "strix/ple_discard_safety.hpp"

#include <cstdint>
#include <span>
#include <string>

namespace strix {

class MappedModelFile;
struct ManifestTensor;
struct ModelManifest;
struct RuntimeTensorBinding;

inline constexpr char ple_paged_switch[] = "STRIX_PLE_PAGED";
inline constexpr unsigned ple_paged_max_readers = 64U;
inline constexpr std::uint64_t ple_paged_page_bytes = 4096U;
inline constexpr std::uint64_t ple_paged_cache_pages = 512U;
inline constexpr std::uint64_t ple_paged_cache_bytes = ple_paged_page_bytes * ple_paged_cache_pages;

// STRIX_PLE_IO_STATS=1: the paged readers count their row copies (each copy is the page-fault IO
// of a cold row) and the callers' waits, and print one "ple-paged-io/v1" line on stderr at exit.
// The data for choosing --ple-max-inflight-ios: compare cold/warm row latency and caller wait
// across reader caps at the served concurrency. Off: no clock reads, no counters.
inline constexpr char ple_paged_io_stats_switch[] = "STRIX_PLE_IO_STATS";
inline constexpr unsigned ple_paged_io_latency_buckets = 24U;
struct PagedPleIoStats {
    std::uint64_t batches = 0, rows = 0, bytes = 0;
    std::uint64_t row_ns_total = 0, row_ns_max = 0;
    // Caller time blocked on a batch that had not finished (finish/cancel); waits = such blocks.
    std::uint64_t wait_ns_total = 0, waits = 0;
    // Most row copies running at the same time, and the reader cap of the latest batch.
    std::uint64_t peak_inflight = 0, readers = 0;
    // Row copy latency: bucket b counts copies in [2^b, 2^(b+1)) ns (b = 0 also holds 0 ns; the last is open).
    std::uint64_t row_ns_log2[ple_paged_io_latency_buckets] = {};
};
[[nodiscard]] bool ple_paged_io_stats_from(const char* value);
[[nodiscard]] bool ple_paged_io_stats_enabled();
[[nodiscard]] PagedPleIoStats paged_ple_io_stats();
void reset_paged_ple_io_stats();
// Counts under an explicit switch (tests; the run-time switch is read once).
void force_paged_ple_io_stats(bool enabled);
[[nodiscard]] std::string format_paged_ple_io_stats(const PagedPleIoStats& stats);

[[nodiscard]] bool ple_paged_from(const char* value);
[[nodiscard]] bool ple_paged_enabled();
[[nodiscard]] const ManifestTensor& paged_ple_table(const ModelManifest& manifest);
struct PagedPleInterior { std::uint64_t offset, bytes; };
[[nodiscard]] PagedPleInterior paged_ple_interior(const ManifestTensor& table,
    std::uint64_t file_bytes, std::uint64_t page);

// Keep the checked GGUF mapping as the source, make its unregistered table
// interior random-access, and advise away the pages read by the model hash.
// The return value counts advised bytes. The kernel can retain clean pages.
[[nodiscard]] std::uint64_t prepare_paged_ple_table(const MappedModelFile& file,
    const ManifestTensor& table, const RuntimeTensorBinding& binding,
    std::span<const ple_reclaim::RegisteredBacking> registered);

}  // namespace strix
