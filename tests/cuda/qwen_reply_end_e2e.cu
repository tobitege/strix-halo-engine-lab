// Reply-end keep identity fixture (strix-cuda-qwen-serve --reply-cache): a finished reply's lane, kept through the
// server's prefix cache adapter (serve::ConversationSnapshotCache), must resume a follow-up turn exactly as a cold
// prefill of the whole conversation does.
//
// For every reply length R in --replies: session 0 prefills the prompt and decodes about R greedy tokens (MTP drafts
// when a sidecar is loaded, the same verify/commit loop as the server); the adapter keeps that lane. Then
//   decoded-state:  the decoded lane == a cold prefill of prompt + reply (state digest: KV, index, MTP pairs, fixed);
//   follow-up:      restore into a fresh session, prefill the follow-up turn, decode 64: digest, ids and logits ==
//                   a cold prefill of the whole follow-up prompt;
//   changed-reply:  a follow-up whose reply differs in its last kept token must not restore the reply end.
// PASS on every line is the EXACT receipt that lets --reply-cache default on.
#include "../../apps/cuda_qwen_prefix_cache.hpp"
#include "strix/cuda/qwen_prefill.hpp"
#include "strix/model_content_hash.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace qp = strix::cuda::qwen_prefill;
namespace px = strix::cuda::qwen_prefix;
using Clock = std::chrono::steady_clock;

namespace {
struct Buffer {
    std::byte* data = nullptr;
    explicit Buffer(std::uint64_t bytes) {
        const auto rc = cudaMallocHost(&data, bytes);
        if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    }
    ~Buffer() { if (data) cudaFreeHost(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

double ms(Clock::time_point from) { return std::chrono::duration<double, std::milli>(Clock::now() - from).count(); }

double prefill(qp::Prefill& e, qp::SessionId session, const std::vector<std::uint32_t>& tokens, std::uint64_t from,
               std::uint32_t chunk) {
    const auto begin = Clock::now();
    const auto end = tokens.size() - 1;
    while (from < end) {
        const auto rows = static_cast<std::uint32_t>(std::min<std::uint64_t>(chunk, end - from));
        from = e.prefill_chunk(session, tokens, end, from, rows);
    }
    return ms(begin);
}

// Same definition as qwen_prefix_cache_e2e: every defined byte of the lane (the last MTP pair is not yet written).
strix::ModelContentIdentity digest(qp::Prefill& e, qp::SessionId session, bool mtp) {
    constexpr std::uint64_t block = 256;
    strix::Sha256Fast hash;
    const auto length = e.length(session);
    Buffer rows(block * e.row_bytes()), fixed(e.fixed_bytes());
    for (std::uint64_t first = 0; first < length; first += block) {
        const auto count = std::min<std::uint64_t>(block, length - first);
        e.export_rows(session, first, count, rows.data);
        const auto qsa_bytes = count * 12 * 2304;
        hash.update({rows.data, static_cast<std::size_t>(qsa_bytes)});
        if (mtp) {
            const auto pairs = std::min<std::uint64_t>(count, length - 1 - first);
            hash.update({rows.data + qsa_bytes, static_cast<std::size_t>(pairs * 2048)});
            hash.update({rows.data + qsa_bytes + count * 2048, static_cast<std::size_t>(pairs * 256)});
        }
    }
    e.export_fixed(session, fixed.data);
    hash.update({fixed.data, static_cast<std::size_t>(e.fixed_bytes())});
    return hash.finalize();
}

struct Decode {
    std::vector<std::uint32_t> ids;
    std::vector<strix::ModelContentIdentity> logits;
    bool operator==(const Decode&) const = default;
};

// Greedy verify/commit loop of the serialized server. Records every committed token (a window may pass `want`), so
// the session length is prompt - 1 + ids.size() afterwards, as at a server reply end.
Decode decode(qp::Prefill& e, qp::SessionId session, std::uint32_t pending, bool mtp, std::uint32_t depth, float min_p,
              std::size_t want) {
    Decode out;
    auto position = e.length(session);
    while (out.ids.size() < want) {
        std::vector<std::uint32_t> rows{pending};
        if (mtp && depth) {
            const auto drafts = e.draft(session, pending, depth, min_p);
            rows.insert(rows.end(), drafts.tokens.begin(), drafts.tokens.end());
        }
        const auto r = e.verify_cohort({{session, rows.data(), static_cast<std::uint32_t>(rows.size()), position}}, true).at(0);
        if (!r.ok) { e.commit_cohort({0}); throw std::runtime_error(r.error); }
        std::uint32_t keep = 1;
        while (keep < rows.size() && rows[keep] == r.argmax[keep - 1]) ++keep;
        e.commit_cohort({keep});
        position += keep;
        pending = r.argmax[keep - 1];
        const auto vocab = r.logits.size() / rows.size();
        for (std::uint32_t j = 0; j < keep; ++j) {
            out.ids.push_back(r.argmax[j]);
            out.logits.push_back(strix::sha256_bytes_fast(std::as_bytes(std::span(r.logits.data() + j * vocab, vocab))));
        }
    }
    return out;
}

std::vector<std::uint32_t> read_tokens(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open --prompt-tokens");
    const auto bytes = in.tellg();
    if (bytes < 0 || bytes % 4) throw std::runtime_error("prompt tokens must be uint32 LE");
    std::vector<std::uint32_t> tokens(static_cast<std::size_t>(bytes) / 4);
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(tokens.data()), bytes)) throw std::runtime_error("short prompt tokens");
    for (auto token : tokens) if (token >= 248320) throw std::invalid_argument("prompt token out of vocabulary");
    return tokens;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        qp::Config c;
        c.decode = true;
        c.export_state = false;
        c.release_by_layer = false;
        std::string token_path, replies = "1,37,200";
        std::uint32_t chunk = 1024, depth = 7, follow = 48;
        float min_p = 0.7F;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            const auto next = [&]() -> std::string {
                if (i + 1 == argc) throw std::invalid_argument(a + " needs a value");
                return argv[++i];
            };
            if (a == "--model") c.model_gguf = next();
            else if (a == "--mtp-sidecar") c.mtp_sidecar_gguf = next();
            else if (a == "--draft-vocab") c.draft_vocab = next();
            else if (a == "--tables") c.tables_dir = next();
            else if (a == "--rope-table") c.rope_table = next();
            else if (a == "--max-positions") c.max_positions = static_cast<std::uint32_t>(std::stoul(next()));
            else if (a == "--block-rows") c.block_schedule = {static_cast<std::uint32_t>(std::stoul(next()))};
            else if (a == "--prefill-chunk") chunk = static_cast<std::uint32_t>(std::stoul(next()));
            else if (a == "--mtp-depth") depth = static_cast<std::uint32_t>(std::stoul(next()));
            else if (a == "--min-p") min_p = std::stof(next());
            else if (a == "--prompt-tokens") token_path = next();
            else if (a == "--replies") replies = next();
            else if (a == "--follow-up") follow = static_cast<std::uint32_t>(std::stoul(next()));
            else throw std::invalid_argument("unknown option " + a);
        }
        if (!chunk || depth > 7 || !follow || c.model_gguf.empty() || c.tables_dir.empty() || c.rope_table.empty() ||
            token_path.empty())
            throw std::invalid_argument("required: --model --tables --rope-table --prompt-tokens; depth <= 7, chunk, follow-up > 0");
        const auto prompt = read_tokens(token_path);
        std::vector<std::size_t> lengths;
        std::istringstream list(replies);
        for (std::string word; std::getline(list, word, ',');) lengths.push_back(std::stoull(word));
        const auto longest = *std::max_element(lengths.begin(), lengths.end());
        if (prompt.size() < 2 + follow || prompt.size() + longest + 8 + follow + 64 + 8 >= c.max_positions)
            throw std::invalid_argument("prompt + replies + follow-up + 64 decode rows must fit --max-positions");

        qp::Prefill e(c);
        const bool mtp = !c.mtp_sidecar_gguf.empty();
        px::Settings settings;
        settings.reply = true;
        px::Cache cache(c, settings);
        const auto cold = e.create_session(), kept = e.create_session();
        // The follow-up user turn: a fixed slice of the prompt (any tokens; the comparison is against a cold prefill).
        const std::vector<std::uint32_t> turn(prompt.begin(), prompt.begin() + follow);
        unsigned failures = 0;
        for (const auto want : lengths) {
            // Reply: prompt prefill + decode on session 0, then the server's capture.
            prefill(e, 0, prompt, 0, chunk);
            const auto reply = decode(e, 0, prompt.back(), mtp, depth, min_p, std::max<std::size_t>(want, 1));
            const auto decoded = digest(e, 0, mtp);
            const auto capture_ms = cache.capture_reply(e, 0, prompt, reply.ids);
            const auto frontier = px::reply_frontier(prompt.size(), reply.ids.size(), e.length(0));

            auto conversation = prompt;
            conversation.insert(conversation.end(), reply.ids.begin(), reply.ids.end());
            prefill(e, cold, conversation, 0, chunk);
            const bool state_ok = frontier && e.length(cold) == frontier && digest(e, cold, mtp) == decoded;
            failures += !state_ok;
            std::cout << (state_ok ? "PASS" : "FAIL") << " decoded-state R=" << reply.ids.size() << " frontier=" << frontier
                      << " capture_ms=" << capture_ms << " bytes=" << frontier * e.row_bytes() + e.fixed_bytes() << '\n';

            auto followup = conversation;
            followup.insert(followup.end(), turn.begin(), turn.end());
            const auto cold_ms = prefill(e, cold, followup, 0, chunk);
            const auto cold_state = digest(e, cold, mtp);
            const auto cold_ids = decode(e, cold, followup.back(), mtp, depth, min_p, 64);
            double restore_ms = 0;
            const auto restored = cache.restore(e, kept, followup, restore_ms);
            const auto suffix_ms = prefill(e, kept, followup, restored, chunk);
            const auto kept_state = digest(e, kept, mtp);
            const auto kept_ids = decode(e, kept, followup.back(), mtp, depth, min_p, 64);
            const bool follow_ok = restored == frontier && kept_state == cold_state && kept_ids == cold_ids;
            failures += !follow_ok;
            std::cout << (follow_ok ? "PASS" : "FAIL") << " follow-up R=" << reply.ids.size() << " restored=" << restored
                      << " restore_ms=" << restore_ms << " suffix_prefill_ms=" << suffix_ms << " cold_prefill_ms=" << cold_ms
                      << " ids_equal=" << (kept_ids.ids == cold_ids.ids) << " logits_equal=" << (kept_ids.logits == cold_ids.logits)
                      << '\n';

            // A different reply (last kept token changed) must miss the reply end.
            auto changed = followup;
            changed[prompt.size() + reply.ids.size() - 1] = (changed[prompt.size() + reply.ids.size() - 1] + 1) % 248320;
            double miss_ms = 0;
            const auto miss = cache.restore(e, kept, changed, miss_ms);
            const bool miss_ok = miss < frontier;
            failures += !miss_ok;
            std::cout << (miss_ok ? "PASS" : "FAIL") << " changed-reply R=" << reply.ids.size() << " restored=" << miss << '\n';
        }
        std::cout << "stats " << cache.stats_json() << '\n';
        e.destroy_session(kept);
        e.destroy_session(cold);
        return failures ? 1 : 0;
    } catch (const std::exception& ex) { std::cerr << "FAIL " << ex.what() << '\n'; return 1; }
}
