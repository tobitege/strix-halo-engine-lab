#include "catalog.hpp"
#include "strix/ggml_dequant.hpp"
#include "strix/gguf_reader.hpp"
#include "strix/moe/h32.hpp"
namespace strix::weight::detail {
namespace {
Status planes4_geometry(const Parameters& parameters, Geometry& geometry) {
    const auto status = fixed<32,34>(parameters, geometry);
    geometry.tile_n = 4;
    geometry.row_addressable = false;
    return status;
}
}
std::span<const FormatDescriptor> ggml_formats() {
 static const FormatDescriptor formats[] = {
  descriptor({"gguf.q4_0",1},"GGUF:2",quantized_linear,true,fixed<32,18>),
  descriptor({"gguf.q4_1",1},"GGUF:3",quantized_linear,false,fixed<32,20>),
  descriptor({"gguf.q5_0",1},"GGUF:6",quantized_linear,true,fixed<32,22>),
  descriptor({"gguf.q5_1",1},"GGUF:7",quantized_linear,true,fixed<32,24>),
  descriptor(kQ8WeightStorage,"GGUF:8",quantized_linear,true,fixed<32,34>,true),
  descriptor({"gguf.q8_1",1},"GGUF:9",quantized_linear,false,fixed<32,36>),
  descriptor({"gguf.q3_k",1},"GGUF:11",quantized_linear,true,fixed<256,110>),
  descriptor({"gguf.q4_k",1},"GGUF:12",quantized_linear,true,fixed<256,144>),
  descriptor({"gguf.q5_k",1},"GGUF:13",quantized_linear,true,fixed<256,176>),
  descriptor({"gguf.q6_k",1},"GGUF:14",quantized_linear,true,fixed<256,210>),
  descriptor({"gguf.q8_k",1},"GGUF:15",quantized_linear,false,fixed<256,292>),
  descriptor({"gguf.iq2_xs",1},"GGUF:17",quantized_linear,false,fixed<256,74>),
  descriptor({"gguf.iq3_xxs",1},"GGUF:18",quantized_linear,true,fixed<256,98>,true),
  descriptor({"gguf.iq1_s",1},"GGUF:19",quantized_linear,false,fixed<256,50>),
  descriptor({"gguf.iq4_nl",1},"GGUF:20",quantized_linear,true,fixed<32,18>,true),
  descriptor({"gguf.iq3_s",1},"GGUF:21",quantized_linear,true,fixed<256,110>,true),
  descriptor({"gguf.iq2_s",1},"GGUF:22",quantized_linear,true,fixed<256,82>,true),
  descriptor({"gguf.iq4_xs",1},"GGUF:23",quantized_linear,true,fixed<256,136>,true),
  descriptor({"gguf.iq1_m",1},"GGUF:29",quantized_linear,false,fixed<256,56>),
  descriptor({"gguf.tq1_0",1},"GGUF:34",quantized_linear,false,fixed<256,54>),
  descriptor({"gguf.tq2_0",1},"GGUF:35",quantized_linear,false,fixed<256,66>),
  descriptor({"gguf.q2_0.strix",1},"GGUF:42",quantized_linear,true,fixed<64,18>,true),
  // Converted NVFP4 tile pack (gguf_reader.hpp kNvfp4TilePack): container geometry only; global scales live in a table tensor.
  descriptor({"gguf.nvfp4_tile.strix",1},"GGUF:43",quantized_linear,false,fixed<128,72>),
  // Private IU4 g64 dense pack (core/iu4.hpp): container geometry only, no ggml semantic decoder.
  descriptor({"gguf.iu4_g64.strix",1},"GGUF:200",quantized_linear,false,fixed<64,34>),
  // Private H32 IQ4_NL: the expert operand is in a transformed input basis; the semantic decoder (decode_ggml)
  // returns the weights in the input basis, so admission and reference paths see the expert's own values.
  descriptor({"gguf.h32_iq4_nl.strix",1},"GGUF:201",quantized_linear,true,fixed<32,18>),
  descriptor(kQ8Planes4WeightStorage,"GGUF:202",quantized_linear,true,planes4_geometry)
 };
 return formats;
}
Status decode_ggml(const WeightView& view,std::vector<Byte>& raw,std::vector<float>& out) {
 auto type = gguf_type(view.storage);
 if (type == gguf::type_strix_q8_0_planes4) {
    const auto matrix = q8_decode::Matrix::from_shape(static_cast<std::uint32_t>(view.shape.dims[1]),
        static_cast<std::uint32_t>(view.shape.dims[0]));
    auto image = std::span(reinterpret_cast<std::uint8_t*>(raw.data()), raw.size());
    std::vector<std::uint8_t> scratch(matrix.staging_bytes());
    q8_decode::repack_in_place(matrix, image, scratch, q8_decode::Layout::native);
    type = 8U;
 }
 if (type == moe_core::h32::gguf_type) {
    // h32-iq4-nl-v1 stores IQ4_NL blocks of each K32 block in the pack basis (signs, then the normalized Sylvester
    // Hadamard). The semantic weight is the inverse image: the Hadamard (its own inverse), then the same signs.
    namespace h32 = moe_core::h32;
    ggml_dequant::dequantize_row(static_cast<std::uint32_t>(ggml_dequant::Type::iq4_nl),raw,out);
    for (std::size_t base = 0; base + h32::width <= out.size(); base += h32::width) {
        float* v = out.data() + base;
        for (unsigned stride = 1U; stride < h32::width; stride *= 2U)
            for (unsigned j = 0; j < h32::width; ++j) {
                if (j & stride) continue;
                const float lo = v[j], hi = v[j + stride];
                v[j] = lo + hi;
                v[j + stride] = lo - hi;
            }
        for (unsigned j = 0; j < h32::width; ++j) v[j] = h32::sign(v[j] * h32::norm, j);
    }
    return {Error::ok,{}};
 }
 ggml_dequant::dequantize_row(type,raw,out);
 return {Error::ok,{}};
}
}
