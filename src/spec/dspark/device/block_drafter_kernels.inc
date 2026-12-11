// One block drafter, device kernels (DeepSeek V4.1 DSpark block: rotary, FP8 KV entries, block attention, embedding,
// confidence, extra-vocabulary row gather). Single source for the HIP body (src/deepseek41/dspark/hip_ds41_dspark.hip)
// and the CUDA body (src/cuda/models/ds41/ds41_dspark.cu): both include this file inside their own anonymous
// namespace, so every kernel keeps internal linkage and the arithmetic of the tuned code it was taken from (the text
// is the former per-backend copy; the two copies were identical except for the hooks below).
//
// The including body supplies, before the include:
//   - the model geometry and codecs (hidden, hc, stream_width, heads, head_dim, rope_dim, markov_rank,
//     confidence_width, entry_bytes, attention_scale, max_keys; rope_pair, fp8_scale_code, fp8_element, scale_value,
//     declared_exp) - for DS41 from strix::ds41::dspark;
//   - f16_device(bits) and butterfly(v): the 32-lane ascending butterfly of the backend;
//   - block_draft_xor(v, d): one 32-lane xor shuffle of the backend;
//   - BlockDraftKeys and block_draft_keys(BlockDraftKeys): how block_attention_kernel learns the key count of the
//     step (HIP: a launch argument; CUDA: DraftParams in device memory, so one captured graph serves every step).
// No include guard on purpose: a fragment for one translation unit's namespace.

__global__ __launch_bounds__(256) void rope_kernel(float* x, unsigned row_width, unsigned head_width, const float* table, bool inverse) {
    const unsigned r = blockIdx.x, pairs = row_width / head_width * (rope_dim / 2U);
    const float* t = table + static_cast<std::size_t>(r) * rope_dim;
    for (unsigned item = threadIdx.x; item < pairs; item += 256U) {
        const unsigned h = item / (rope_dim / 2U), i = item % (rope_dim / 2U);
        float* tail = x + static_cast<std::size_t>(r) * row_width + static_cast<std::size_t>(h) * head_width + (head_width - rope_dim);
        rope_pair(tail[2U * i], tail[2U * i + 1U], t[i], t[rope_dim / 2U + i], inverse);
    }
}
__global__ __launch_bounds__(32) void fp8_entries_kernel(const float* x, std::uint8_t* entries, unsigned capacity, unsigned long long first) {
    const unsigned lane = threadIdx.x, g = blockIdx.x, r = blockIdx.y;
    const float v = x[static_cast<std::size_t>(r) * head_dim + 32U * g + lane];
    float amax = fabsf(v);
    for (int d = 16; d != 0; d /= 2) amax = fmaxf(amax, block_draft_xor(amax, d));
    const std::uint8_t code = fp8_scale_code(amax);
    const unsigned long long slot = capacity != 0U ? (first + r) % capacity : r;
    std::uint8_t* entry = entries + slot * entry_bytes;
    entry[32U * g + lane] = fp8_element(v, scale_value(code));
    if (lane == 0U) entry[head_dim + g] = code;
}
// Block (head, row): 8 waves score the keys (wave w takes keys w, w + 8, ...), then every thread forms two output
// dimensions in key order.
__global__ __launch_bounds__(256) void block_attention_kernel(const float* q, const float* key_values, BlockDraftKeys key_count, const float* sinks,
                                                              float* out) {
    __shared__ float scores[max_keys];
    __shared__ float weights[max_keys];
    __shared__ float total;
    const unsigned keys = block_draft_keys(key_count);
    const unsigned h = blockIdx.x, r = blockIdx.y, lane = threadIdx.x % 32U, wave = threadIdx.x / 32U;
    const float* qh = q + (static_cast<std::size_t>(r) * heads + h) * head_dim;
    for (unsigned j = wave; j < keys; j += 8U) {
        const float* k = key_values + static_cast<std::size_t>(j) * head_dim;
        float acc = 0.0F;
        for (unsigned d = lane; d < head_dim; d += 32U) acc = acc + qh[d] * k[d];
        acc = butterfly(acc);
        if (lane == 0U) scores[j] = acc * attention_scale;
    }
    __syncthreads();
    float m = scores[0];
    for (unsigned j = 1; j < keys; ++j) m = scores[j] > m ? scores[j] : m;
    for (unsigned j = threadIdx.x; j < keys; j += 256U) weights[j] = declared_exp(scores[j] - m);
    __syncthreads();
    if (threadIdx.x == 0U) {
        float sum = 0.0F;
        for (unsigned j = 0; j < keys; ++j) sum = sum + weights[j];
        total = sum + declared_exp(sinks[h] - m);
    }
    __syncthreads();
    for (unsigned d = threadIdx.x; d < head_dim; d += 256U) {
        float acc = 0.0F;
        for (unsigned j = 0; j < keys; ++j) acc = acc + weights[j] * key_values[static_cast<std::size_t>(j) * head_dim + d];
        out[(static_cast<std::size_t>(r) * heads + h) * head_dim + d] = acc / total;
    }
}
__global__ __launch_bounds__(256) void embed_block_kernel(const std::uint16_t* table, const std::uint32_t* tokens, float* streams) {
    const unsigned i = blockIdx.x * 256U + threadIdx.x, r = blockIdx.y;
    if (i >= hidden) return;
    const float v = f16_device(table[static_cast<std::size_t>(tokens[r]) * hidden + i]);
    for (unsigned k = 0; k < hc; ++k) streams[static_cast<std::size_t>(r) * stream_width + k * hidden + i] = v;
}
__global__ __launch_bounds__(32) void confidence_kernel(const float* weight, const float* x, const float* markov, float* out) {
    const unsigned lane = threadIdx.x, r = blockIdx.x;
    const float* xr = x + static_cast<std::size_t>(r) * hidden;
    const float* er = markov + static_cast<std::size_t>(r) * markov_rank;
    float acc = 0.0F;
    for (unsigned j = lane; j < confidence_width; j += 32U) acc = acc + weight[j] * (j < hidden ? xr[j] : er[j - hidden]);
    acc = butterfly(acc);
    if (lane == 0U) out[r] = acc;
}
__global__ __launch_bounds__(256) void gather_rows_kernel(const std::uint8_t* table, unsigned long long row_bytes, const std::uint32_t* ids,
                                                          unsigned first, std::uint8_t* out) {
    const unsigned r = first + blockIdx.y;
    const std::uint8_t* src = table + static_cast<unsigned long long>(ids[r]) * row_bytes;
    std::uint8_t* dst = out + static_cast<unsigned long long>(r) * row_bytes;
    for (unsigned long long i = blockIdx.x * 256ULL + threadIdx.x; i < row_bytes; i += 256ULL * gridDim.x) dst[i] = src[i];
}
