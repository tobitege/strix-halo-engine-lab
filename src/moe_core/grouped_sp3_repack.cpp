#include "moe_core/grouped_sp3_repack.hpp"

#include "strix/weight/host_lowbit_gptq.hpp"

namespace strix::moe_core::grouped_strixpack {

// Encode a matrix in physical row order. The header base covers the entire
// matrix, including both halves of a fused gate/up.
sp3_format::Header encode_sp3_matrix(const Sp3Site& site, std::span<const float> values,
                                           std::span<std::uint8_t> matrix) {
    if (values.size() != site.rows * site.columns || matrix.size() != site.matrix_bytes)
        throw std::invalid_argument("SP3 expert matrix: size disagrees with site plan");
    auto header = sp3_format::make_header<Sp3Storage>(values.data(), site.rows, site.columns,
                                                     sp3_format::default_table<3>());
    auto* payload = matrix.data() + sp3_format::kHeaderBytes;
    if (!sp3_format::encode_rows<Sp3Storage>(values.data(), site.rows, site.columns, header, payload,
                                            nullptr, nullptr, sp3_format::ScaleSelection::nearest_max))
        throw std::invalid_argument("SP3 expert matrix: nonfinite source");
    sp3_format::mark_foldable<Sp3Storage>(header, payload, site.rows, site.columns);
    header.write(matrix.data());
    return header;
}

// All source reads are bounded slices of the already-open local checkpoint.
// Only the current expert is widened. No temporary device image is needed.
static sp3_format::Header repack_sp3_expert(const packed::ExpertSlabView& slab, const Sp3Site& site,
                                           std::size_t expert, std::span<std::uint8_t> matrix) {
    packed::MatrixView view;
    if (const auto status = slab.matrix(expert, view); !status) throw std::runtime_error(status.detail);
    packed::StagedMatrix source;
    if (const auto status = source.load(view); !status) throw std::runtime_error(status.detail);
    std::vector<float> values(site.rows * site.columns);
    for (std::size_t row = 0; row < site.rows; ++row) {
        if (const auto status = source.decode_row(row, std::span(values).subspan(row * site.columns, site.columns)); !status)
            throw std::runtime_error(status.detail);
    }
    return encode_sp3_matrix(site, values, matrix);
}

Sp3Slab repack_sp3_site(const packed::ExpertSlabView& source, unsigned threads) {
    const auto site = Sp3Site::make(source);
    Sp3Slab slab{site, std::vector<std::uint8_t>(site.bytes), std::vector<std::int8_t>(site.experts)};
    if (threads == 0U) threads = std::thread::hardware_concurrency();
    weight::lowbit::gptq::detail::parallel_for(site.experts, threads, [&](std::size_t expert) {
        const auto bytes = std::span(slab.bytes).subspan(expert * site.matrix_bytes, site.matrix_bytes);
        slab.bases[expert] = repack_sp3_expert(source, site, expert, bytes).base;
    });
    return slab;
}

}  // namespace strix::moe_core::grouped_strixpack
