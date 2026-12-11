#pragma once
// Image input of the Qwen servers (HIP strix-hip-decode-token --http-serve --vision, CUDA strix-cuda-qwen-serve
// --vision), the host half: the projector file, the Qwen adapter, a tower backend chosen by the caller (device tower,
// or the shared FP32 host reference when none is given), the embed cache and the shared ApiMediaBridge the API front
// doors call (one OpenAI image_url part, base64 / data URL -> its interned rows with (t, h, w) positions). Remote URLs
// follow the shared media fetch policy (off unless the service enables it). The engine side resolves a request's
// virtual ids through vision::plan_image_prompt and runs it under the backend's image prompt hooks.
#include "qwen/vision/qwen_image_binding.hpp"
#include "qwen/vision/qwen_vision.hpp"
#include "strix/model_content_hash.hpp"
#include "strix/serve/media.hpp"
#include "strix/session/embed_rows.hpp"
#include "strix/vision/api_media.hpp"
#include "strix/vision/embed_cache.hpp"
#include "strix/vision/encoder.hpp"
#include "strix/vision/gguf_weights.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::qwen_vision {

inline constexpr const char* kImageText = "<|image_pad|>";
inline constexpr const char* kVisionStartText = "<|vision_start|>";
inline constexpr const char* kVisionEndText = "<|vision_end|>";

struct ServeVisionStack {
    vision::GgufWeights source;
    VisionConfig model;
    std::unique_ptr<VisionAdapter> adapter;
    vision::EncoderWeights weights;
    std::unique_ptr<vision::EncoderBackend> encoder;
    std::unique_ptr<vision::EmbedCache> cache;
    session::EmbedInterner interner;
    std::shared_ptr<vision::ApiMediaBridge> bridge;
    explicit ServeVisionStack(vision::GgufWeights&& s) : source(std::move(s)) {}
};

// make_backend(config, weights): a loaded device tower (HIP Encoder / CudaEncoder); empty: the host reference.
using ServeVisionBackend = std::function<std::unique_ptr<vision::EncoderBackend>(const vision::EncoderConfig&, const vision::EncoderWeights&)>;

// encode(text) -> ids with special tokens parsed (the server's tokenizer). Throws on any refusal (the server then
// does not start).
[[nodiscard]] inline std::unique_ptr<ServeVisionStack> make_serve_vision_stack(
    const std::filesystem::path& file, const std::function<std::vector<std::uint32_t>(const std::string&)>& encode,
    std::uint32_t lm_hidden, const serve::media::Limits& limits, const ServeVisionBackend& make_backend = {}) {
    const LanguageBinding lm = qwen4_35b_a3b_binding();
    if (lm_hidden != lm.hidden) throw std::invalid_argument("--vision: the served model is not the bound Qwen4 width");
    auto st = std::make_unique<ServeVisionStack>(vision::GgufWeights{file, vision_gguf_limits()});
    st->model = validate_vision(st->source.info());
    require_qwen4_35b_a3b_tower(st->model);
    require_vision_matches_language(st->model, lm);
    if (encode(kImageText) != std::vector<std::uint32_t>{lm.image_token} ||
        encode(kVisionStartText) != std::vector<std::uint32_t>{lm.vision_start} ||
        encode(kVisionEndText) != std::vector<std::uint32_t>{lm.vision_end})
        throw std::runtime_error("--vision: the tokenizer does not hold the image tokens of this model");
    const auto sha = sha256_bytes_fast(std::span<const std::byte>(st->source.bytes()));
    st->adapter = std::make_unique<VisionAdapter>(st->model, model_content_identity_hex(sha), lm);
    st->adapter->bind(st->source, st->weights);
    const vision::EncoderConfig cfg = st->adapter->config();
    if (make_backend) st->encoder = make_backend(cfg, st->weights);
    if (!st->encoder) st->encoder = std::make_unique<vision::ReferenceEncoder>(cfg, st->weights);
    st->cache = std::make_unique<vision::EmbedCache>(vision::EmbedCache::budget_from_env());
    vision::ApiMediaOptions o;
    o.placeholder = kImageText;
    o.part_prefix = kVisionStartText;
    o.part_suffix = kVisionEndText;
    o.max_rows = st->adapter->resize().max_rows;
    o.lm_width = lm.hidden;
    o.axes = 3;  // (t, h, w) per row: the M-RoPE positions of vision::plan_image_prompt
    o.limits.max_bytes = limits.max_image_bytes;
    o.limits.max_pixels = limits.max_pixels;
    st->bridge = std::make_shared<vision::ApiMediaBridge>(*st->adapter, *st->encoder, st->weights, st->cache.get(), st->interner, std::move(o));
    return st;
}

}  // namespace strix::qwen_vision
