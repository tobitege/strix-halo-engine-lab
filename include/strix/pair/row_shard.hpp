#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace strix::pair {

// Equal-sized messages in both directions. Each tile contains complete rows,
// and the last odd row of a prompt can follow on the incumbent path.
template<std::size_t Width>
struct ShardRows {
    unsigned first, count;
    [[nodiscard]] constexpr std::size_t elements(std::size_t width = Width) const {
        return std::size_t{first} * width;
    }
    [[nodiscard]] constexpr std::size_t bytes(std::size_t row_bytes = Width * sizeof(float)) const {
        return std::size_t{count} * row_bytes;
    }
};

[[nodiscard]] constexpr bool shardable_rows(unsigned rows) { return rows >= 2 && rows % 2 == 0; }

[[nodiscard]] constexpr unsigned row_shard_tiles(unsigned rows, unsigned pipeline) {
    return pipeline == 2 && rows >= 4 && rows % 4 == 0 ? 2U : 1U;
}

template<std::size_t Width>
[[nodiscard]] constexpr ShardRows<Width> row_shard_tile(unsigned rows, unsigned pipeline, unsigned tile) {
    if (!shardable_rows(rows) || tile >= row_shard_tiles(rows, pipeline))
        throw std::invalid_argument("TP2 row shard: invalid tile");
    const unsigned count = rows / row_shard_tiles(rows, pipeline);
    return {tile * count, count};
}

template<std::size_t Width>
[[nodiscard]] constexpr ShardRows<Width> row_shard_owner(ShardRows<Width> tile, unsigned rank) {
    if (!shardable_rows(tile.count) || rank > 1 || tile.count > std::numeric_limits<unsigned>::max() - tile.first)
        throw std::invalid_argument("TP2 row shard: invalid row range or rank");
    const unsigned count = tile.count / 2;
    return {tile.first + rank * count, count};
}

enum class RowShardStep { pre_attn, attn, reduce_attn, post_attn, pre_ffn, ffn, reduce_ffn, post_ffn };

// One compute queue and an independent transfer queue. Publish attention A's
// RS before computing B. The grouped FFN waits for both gathers and publishes
// each tile's RS separately. Both ranks emit the same phase order.
template<class Emit>
void run_row_shard_layer(unsigned tiles, Emit&& emit) {
    if (tiles != 1 && tiles != 2) throw std::invalid_argument("TP2 row shard: invalid tile count");
    emit(RowShardStep::pre_attn, 0);
    if (tiles == 2) emit(RowShardStep::pre_attn, 1);
    emit(RowShardStep::attn, 0);
    emit(RowShardStep::reduce_attn, 0);
    if (tiles == 2) emit(RowShardStep::attn, 1);
    emit(RowShardStep::post_attn, 0);
    emit(RowShardStep::pre_ffn, 0);
    if (tiles == 2) {
        emit(RowShardStep::reduce_attn, 1);
        emit(RowShardStep::post_attn, 1);
        emit(RowShardStep::pre_ffn, 1);
    }
    emit(RowShardStep::ffn, 0);
    emit(RowShardStep::reduce_ffn, 0);
    if (tiles == 2) emit(RowShardStep::reduce_ffn, 1);
    emit(RowShardStep::post_ffn, 0);
    if (tiles == 2) emit(RowShardStep::post_ffn, 1);
}

}  // namespace strix::pair
