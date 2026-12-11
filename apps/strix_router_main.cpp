// strix-router: places API requests across independent engine replicas (one full engine per node).
// Each replica is an ordinary strix HTTP server; the router only reads its status route and forwards bytes.

#include "strix/model_description.hpp"
#include "strix/profile/model_preset.hpp"
#include "strix/serve/http_server.hpp"
#include "strix/serve/replica_proxy.hpp"

#include <atomic>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

namespace {

std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop.store(true); }

void usage() {
    std::cout <<
        "usage: strix-router --replica http://HOST:PORT [--replica ...] [options]\n"
        "  --listen HOST:PORT        address to serve on (default 127.0.0.1:8090)\n"
        "  --pair                    route a model across exactly two running replicas\n"
        "  --print-effective-config  resolve the pair without connecting to its workers\n"
        "  --work-aware[=tokens]     place by outstanding token estimates (opt-in)\n"
        "  --work-aware=priced       place by expected milliseconds: prefill and decode ledgers priced with live\n"
        "                            time-to-first-token and per-event estimates from SSE streams (opt-in)\n"
        "  --no-work-aware           count requests (default)\n"
        "  --idle-peer-guard         an idle replica takes a shared-prefix request from a busy one (opt-in;\n"
        "                            --no-idle-peer-guard = default)\n"
        "  --guard-min-prefix-tokens N  shortest matched prefix a busy replica keeps despite an idle peer (default 0:\n"
        "                            one --block-bytes block with --work-aware=priced, 16 blocks otherwise)\n"
        "  --guard-cost-ratio X      priced: ... while its prefill-side cost is below X times the idle peer's\n"
        "                            (default 0.85; the decode both would pay is not compared)\n"
        "  --slot-cap                never place more generations on a worker than its slots_total; the rest wait\n"
        "                            in the admission queue (opt-in; --no-slot-cap = default)\n"
        "  --max-queued N            requests that may wait for a slot, 0 = none (default: 4 x healthy slots)\n"
        "  --queue-timeout-ms N      longest wait for a slot before 503 + Retry-After (default 30000)\n"
        "  --queue-aging-tokens-per-ms X  queue order: prompt tokens minus X per waited ms (default 8); a short\n"
        "                            prompt's head start is bounded by half the queue timeout\n"
        "  --cohort-dilation X       priced policy: decode slowdown per request already decoding on a replica,\n"
        "                            as measured for this deployment (default 0 = no cohort term)\n"
        "  --estimator-warmup-samples N  samples discarded after a start, replacement or recovery (default 1)\n"
        "  --estimator-stale-placements N  placements after which an unsampled estimate is retried, 0 = never\n"
        "                            (default 32)\n"
        "  --kv-bytes-per-token N|worker  KV reserved per estimated token; 0 = none (default); worker = the\n"
        "                            value the workers publish in their status capacity (opt-in), none when\n"
        "                            they publish none\n"
        "  --poll-ms N               status poll period per replica set (default 250)\n"
        "  --connect-timeout-ms N    connect timeout to a replica (default 2000)\n"
        "  --idle-timeout-s N        longest silence accepted from a replica, 0 = none (default 0)\n"
        "  --block-bytes N           prompt block size of the prefix affinity (default 1024)\n"
        "  --affinity-entries N      affinity table slots (default 4096)\n"
        "  --max-connections N       concurrent client connections (default 256)\n"
        "  --status-target PATH      replica status route (default /api/status)\n"
        "  --description PATH        model TOML: admit the replicas only if its [multi_device] resolves the\n"
        "                            replica form for this many endpoints (same resolver as strix run/serve --device-count N)\n"
        "  --placement replica      select the declared replica form explicitly\n"
        "  --profile exact|fast|turbo  tier of that admission (default: the model's presets.default)\n"
        "Placement: named session, then longest shared prompt prefix (unless that replica is more than one\n"
        "request busier), then least busy. The opt-in policies above change the last two steps.\n"
        "Router routes: GET /router/status, GET /health.\n";
}

long long number(std::string_view name, std::string_view text, long long low, long long high) {
    long long value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || value < low || value > high)
        throw std::invalid_argument(std::string(name) + ": expected a number in [" + std::to_string(low) + ", "
            + std::to_string(high) + "]");
    return value;
}

double real(std::string_view name, std::string_view text, double low, double high) {
    double value = 0.0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || !(value >= low && value <= high))
        throw std::invalid_argument(std::string(name) + ": expected a number in [" + std::to_string(low) + ", "
            + std::to_string(high) + "]");
    return value;
}

} // namespace

int main(int argc, char** argv) {
    try {
        strix::serve::ReplicaProxyConfig proxy_config;
        strix::serve::HttpServerConfig server_config;
        server_config.port = 8090;
        server_config.max_connections = 256;
        int poll_ms = 250;
        std::string description_path;
        std::optional<strix::profile::Name> tier;
        bool explicit_replica = false;
        bool print = false;
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg = argv[i];
            if (arg == "--help" || arg == "-h") { usage(); return 0; }
            if (arg == "--pair") {
                if (proxy_config.pair) throw std::invalid_argument("duplicate --pair");
                proxy_config.pair = true;
                continue;
            }
            if (arg == "--print-effective-config") { print = true; continue; }
            using strix::serve::WorkPolicy;
            if (arg == "--work-aware" || arg == "--work-aware=tokens") { proxy_config.work = WorkPolicy::tokens; continue; }
            if (arg == "--work-aware=priced") { proxy_config.work = WorkPolicy::priced; continue; }
            if (arg == "--no-work-aware") { proxy_config.work = WorkPolicy::count; continue; }
            if (arg.starts_with("--work-aware=")) throw std::invalid_argument("--work-aware: expected tokens or priced");
            if (arg == "--idle-peer-guard") { proxy_config.idle_peer_guard = true; continue; }
            if (arg == "--no-idle-peer-guard") { proxy_config.idle_peer_guard = false; continue; }
            if (arg == "--slot-cap") { proxy_config.slot_cap = true; continue; }
            if (arg == "--no-slot-cap") { proxy_config.slot_cap = false; continue; }
            if (i + 1 >= argc) throw std::invalid_argument(std::string(arg) + ": missing value");
            const std::string_view value = argv[++i];
            if (arg == "--replica") {
                auto endpoint = strix::serve::parse_replica_endpoint(value);
                if (!endpoint) throw std::invalid_argument("--replica: expected http://HOST:PORT");
                proxy_config.replicas.push_back(std::move(*endpoint));
            } else if (arg == "--listen") {
                auto endpoint = strix::serve::parse_replica_endpoint(value);
                if (!endpoint) throw std::invalid_argument("--listen: expected HOST:PORT");
                server_config.bind_address = endpoint->host;
                server_config.port = endpoint->port;
            } else if (arg == "--poll-ms") poll_ms = static_cast<int>(number(arg, value, 10, 60000));
            else if (arg == "--connect-timeout-ms") proxy_config.connect_timeout_ms = static_cast<int>(number(arg, value, 1, 600000));
            else if (arg == "--idle-timeout-s") proxy_config.idle_timeout_ms = static_cast<int>(number(arg, value, 0, 86400) * 1000);
            else if (arg == "--block-bytes") proxy_config.block_bytes = static_cast<std::size_t>(number(arg, value, 16, 1 << 20));
            else if (arg == "--kv-bytes-per-token") {
                proxy_config.kv_from_workers = value == "worker";
                proxy_config.kv_bytes_per_token = proxy_config.kv_from_workers ? 0U :
                    static_cast<std::uint64_t>(number(arg, value, 0, std::numeric_limits<long long>::max()));
            }
            else if (arg == "--max-queued") proxy_config.max_queued = static_cast<std::size_t>(number(arg, value, 0, 1 << 24));
            else if (arg == "--queue-timeout-ms") proxy_config.queue_timeout_ms = static_cast<int>(number(arg, value, 0, 3600000));
            else if (arg == "--queue-aging-tokens-per-ms") proxy_config.queue_aging_tokens_per_ms = real(arg, value, 0.0, 1e9);
            else if (arg == "--cohort-dilation") proxy_config.cohort_dilation = real(arg, value, 0.0, 1e3);
            else if (arg == "--guard-min-prefix-tokens") proxy_config.guard_min_prefix_tokens =
                static_cast<std::uint64_t>(number(arg, value, 0, std::numeric_limits<long long>::max()));
            else if (arg == "--guard-cost-ratio") proxy_config.guard_cost_ratio = real(arg, value, 1e-6, 1e6);
            else if (arg == "--estimator-warmup-samples") proxy_config.estimator_warmup_samples =
                static_cast<std::uint32_t>(number(arg, value, 0, 1 << 20));
            else if (arg == "--estimator-stale-placements") proxy_config.estimator_stale_placements =
                static_cast<std::uint32_t>(number(arg, value, 0, 1 << 20));
            else if (arg == "--affinity-entries") proxy_config.affinity_entries = static_cast<std::size_t>(number(arg, value, 1, 1 << 24));
            else if (arg == "--max-connections") server_config.max_connections = static_cast<unsigned>(number(arg, value, 1, 65535));
            else if (arg == "--status-target") proxy_config.status_target = std::string(value);
            else if (arg == "--description") description_path = std::string(value);
            else if (arg == "--placement") {
                if (value != "replica") throw std::invalid_argument("--placement requires replica");
                explicit_replica = true;
            } else if (arg == "--profile") tier = strix::profile::parse_tier(value);
            else throw std::invalid_argument("unknown option " + std::string(arg));
        }
        if (proxy_config.pair && (proxy_config.replicas.size() != 2U || description_path.empty()))
            throw std::invalid_argument("--pair requires a model description and two --replica endpoints");
        if (print && description_path.empty()) throw std::invalid_argument("--print-effective-config needs --description");
        if (proxy_config.replicas.empty()) { usage(); return 2; }
        if (proxy_config.replicas.size() > strix::serve::ReplicaRouter::kMaxReplicas)
            throw std::invalid_argument("at most 64 replicas");
        strix::serve::ReplicaProxy proxy(proxy_config);
        if (!description_path.empty()) {
            const auto preset = strix::profile::resolve_replica_router(strix::model_description::load(description_path),
                tier, static_cast<std::uint32_t>(proxy_config.replicas.size()), explicit_replica);
            if (print) {
                auto effective = preset.config;
                if (proxy_config.pair) effective.set("pair_decode", strix::serve::Json("replica"));
                std::cout << effective.dump() << '\n';
                return 0;
            }
            proxy.admit_distinct_workers();
            std::cout << "effective-multi-device " << preset.config.find("multi_device")->dump() << std::endl;
        } else {
            if (tier) throw std::invalid_argument("--profile needs --description");
            if (explicit_replica) throw std::invalid_argument("--placement needs --description");
            proxy.refresh();
        }
        strix::serve::HttpServer server(server_config,
            [&](const strix::serve::HttpRequest& request, strix::serve::HttpResponseWriter& response) {
                proxy.handle(request, response);
            });
        server.listen();
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);
        std::thread poller([&] {
            while (!g_stop.load()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(poll_ms));
                if (g_stop.load()) break;
                proxy.refresh();
            }
            server.stop();
        });
        std::size_t healthy = 0;
        for (const auto& s : proxy.states()) healthy += s.healthy ? 1U : 0U;
        std::cout << "strix-router listening on " << server_config.bind_address << ":" << server.port() << ", "
                  << healthy << "/" << proxy_config.replicas.size() << " replicas healthy" << std::endl;
        server.serve();
        g_stop.store(true);
        poller.join();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "strix-router: " << e.what() << "\n";
        return 1;
    }
}
