// Staged K16 expert tile body (mma_tile.cuh `projection`), as text so a prologue instance shares it and the incumbent
// kernel keeps its machine code. Hooks:
//   STRIX_TILE_ROWS_BIND                      after the row slice: bind what the prologue needs from `rows`
//   STRIX_TILE_ACTIVATION_PAIR(dst, row, k)   dst = the BF16 pair of activation row `row`, elements k, k + 1
    using Shape = TileShape<MBlocks, OutputTile>;
    if ((args.failure && *args.failure != 0U) || (args.tile_count && blockIdx.z >= *args.tile_count)) return;
    view::TileRows rows = args.tiles[blockIdx.z];
    {  // row slice y (both forms: a tile above the CTA rows runs as slices that keep each row's m16 position)
        const unsigned first_row = Shape::first_row(blockIdx.y);
        if (first_row >= rows.rows) return;
        rows.input += std::size_t{first_row} * rows.input_row;
        rows.output += std::size_t{first_row} * rows.output_row;
        rows.rows -= first_row;
    }
    STRIX_TILE_ROWS_BIND
    const unsigned thread = threadIdx.x, lane = thread & 31U, warp = thread >> 5U;
    const unsigned pair = Shape::activation_pair(thread);
    const unsigned first_output = Shape::first_output(blockIdx.x);
    const unsigned weight_row = Shape::weight_row(thread), weight_pair = Shape::weight_first_pair(thread);
    __shared__ __align__(16) std::uint32_t activations[2][Shape::kRows][kWordPitch];
    __shared__ __align__(16) std::uint32_t weights[2][OutputTile][kWordPitch];
    const packed::PackedOperand<Format> source{rows.weights};
    float acc[Shape::kWarpMBlocks][Shape::kWarpNBlocks][4]{};
    std::uint32_t activation[Shape::kActivationLoads]{}, decoded[Shape::kWeightPairs];

    run_staged(args.inputs / kKStep, [&](unsigned step) {
        const unsigned k = Shape::k_start(step);
#pragma unroll
        for (unsigned load = 0; load < Shape::kActivationLoads; ++load) {
            const unsigned input_row = Shape::activation_row(thread, load);
            if (input_row < rows.rows) {
                STRIX_TILE_ACTIVATION_PAIR(activation[load], input_row, k + 2U * pair)
            }
        }
        if (weight_row < OutputTile)
            decode_aligned<Shift>(source, first_output + weight_row, k, weight_pair, decoded);
    }, [&](int buffer) {
#pragma unroll
        for (unsigned load = 0; load < Shape::kActivationLoads; ++load)
            activations[buffer][Shape::activation_row(thread, load)][pair] = activation[load];
        if (weight_row < OutputTile) {
#pragma unroll
            for (unsigned i = 0; i < Shape::kWeightPairs; ++i)
                weights[buffer][weight_row][weight_pair + i] = decoded[i];
        }
    }, [&](int buffer) {
        unsigned a[Shape::kWarpMBlocks][4];
#pragma unroll
        for (unsigned m = 0; m < Shape::kWarpMBlocks; ++m)
            ldsm_a(a[m], &activations[buffer][Shape::fragment_row(warp, m)][0], kWordPitch, lane);
#pragma unroll
        for (unsigned n = 0; n < Shape::kWarpNBlocks; n += Shape::kNBlocksPerLoad) {
            unsigned b[2U * Shape::kNBlocksPerLoad];
            ldsm_b(b, &weights[buffer][Shape::fragment_column(warp, n)][0], kWordPitch, lane);
#pragma unroll
            for (unsigned m = 0; m < Shape::kWarpMBlocks; ++m) {
#pragma unroll
                for (unsigned part = 0; part < Shape::kNBlocksPerLoad; ++part)
                    mma_k16<true>(acc[m][n + part], a[m], b[2U * part], b[2U * part + 1U]);
            }
        }
    });

#pragma unroll
    for (unsigned m = 0; m < Shape::kWarpMBlocks; ++m) {
#pragma unroll
        for (unsigned n = 0; n < Shape::kWarpNBlocks; ++n) {
#pragma unroll
            for (unsigned i = 0; i < 4U; ++i) {
                const unsigned row = Shape::output_row(warp, m, lane, i);
                const unsigned column = first_output + Shape::output_column(warp, n, lane, i);
                if (row < rows.rows) rows.output[std::size_t{row} * rows.output_row + column] = acc[m][n][i];
            }
        }
    }
