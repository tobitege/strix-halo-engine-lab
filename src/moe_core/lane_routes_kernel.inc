// Shared device kernel for batched per-lane MoE route construction (included in the caller's anonymous namespace).
__global__ void build_lane_routes_kernel(const std::uint32_t* ids, unsigned split, std::uint32_t* experts_out, std::uint32_t* begins,
                                         std::uint32_t* rows_out, std::uint32_t* slots, std::uint32_t* order, std::uint32_t* low_counts) {
    if (threadIdx.x != 0U) return;
    batch::build_lane_routes(ids, blockIdx.x * block_size, block_size, top_k, split, batch::route_slot_rows,
                             blockIdx.x * batch::lane_route_slots, batch::lane_route_slots, experts_out, begins, rows_out, slots, order,
                             low_counts);
}
