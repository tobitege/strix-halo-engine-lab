// Shared device PLE hot-cache hash/gather and fill kernels (included in the caller's anonymous namespace).
template <std::uint32_t TableType>
__global__ void device_ple_hash_gather_kernel(DevicePleHistoryHash h, const void* table,
    const std::uint32_t* token, const std::uint64_t* position, const std::uint32_t* previous,
    std::uint16_t* gathered, std::uint32_t vocabulary, std::uint64_t context,
    std::uint32_t* status, DevicePleHotCache cache) {
    device_ple_cached_hash_gather<TableType, true>(h, table, token, position, previous, gathered, vocabulary, context,
        status, &cache);
}
// Fill of the hot row cache from the rows the gather just produced. Runs after the gather on the same
// stream, so no probe is concurrent with it; hot_cache_fill_stores gives every touched slot at most one
// writer and skips a head whose probe hit (its slot already holds these bytes), so only misses store.
// A gather that set the status (invalid input or a refused block) stores nothing.
__global__ void device_ple_cache_fill_kernel(DevicePleHotCache cache, const std::uint16_t* gathered,
    std::uint32_t heads, std::uint32_t width, std::uint32_t* status) {
    if (atomicAdd(status, 0U)) return;
    const auto element = static_cast<std::uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (element >= heads * width) return;
    const auto head = element / width;
    if (!ple_device::hot_cache_fill_stores(cache.row_ids, head, cache.shift)) return;
    const auto feature = element % width;
    const auto row = ple_device::hot_cache_fill_row(cache.row_ids[head]);
    const auto slot = ple_device::hot_cache_slot(row, cache.shift);
    cache.rows[slot * width + feature] = gathered[element];
    if (feature == 0U) cache.tags[slot] = ple_device::hot_cache_tag(row);
}
