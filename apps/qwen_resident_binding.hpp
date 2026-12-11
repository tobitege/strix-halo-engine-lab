#pragma once

#include "hip_decode_options.hpp"
#include "qwen_pair_transport.hpp"
#include "strix/deploy/device.hpp"
#include "strix/levers.hpp"
#include "strix/qwen_resident_pair.hpp"
#include "strix/serve/json.hpp"

#include <cmath>
#include <cstdlib>
#include <exception>

namespace strix::qwen_resident {

struct Binding {
    unsigned rank = 0;
    std::unique_ptr<qwen_pp::PairTransport> link;
    deploy::resident::Admission route;
    std::optional<deploy::resident::Session> session;

    void resolve(const decode_cli::Options& o, const ModelContract& model, const ModelManifest& manifest,
                 const ModelContentIdentity& content, const auto& compile_owners) {
        namespace rs = deploy::resident;
        if (o.context_tokens > UINT32_MAX) throw std::invalid_argument("resident pair context exceeds u32");
        rs::Request request;
        request.form = *o.pair_form;
        request.profile = o.product_profile.profile == profile::Name::standard ? "exact" :
            profile::name(o.product_profile.profile);
        request.context = static_cast<std::uint32_t>(o.context_tokens);
        request.slots = o.http_serve ? std::max(1U, o.http_batch) : 1U;
        const bool layer_pair = request.form == rs::Form::layer_pair_serve;
        const char* transport = ::strix::levers::raw("STRIX_QWEN_PF_PIPE_TRANSPORT");
        request.link = transport ? transport : "usb4auto";
        const char* rank_text = ::strix::levers::raw("STRIX_QWEN_PF_PIPE_RANK");
        if (rank_text) rank = pair::env_rank("STRIX_QWEN_PF_PIPE");
        const auto local = deploy::probe_device();
        const auto* topology = device::resolved_process_topology();
        const auto* declared_link = topology && device::topology_declared() ? device::local_pair_link(*topology) : nullptr;
        auto devices = o.deployment_spec ? deploy::inspection_devices(*o.deployment_spec, rank, local)
                                         : std::vector<deploy::DeviceFacts>{local};
        if (!rs::split_state(request.form) && devices.size() == 1 && topology && topology->size() == 2)
            devices.resize(2); // incumbent resolution needs the node count only

        const auto shape = shape_of(model);
        std::vector<std::uint64_t> weights(static_cast<std::size_t>(shape.layers));
        std::uint64_t embed = 0, head = 0;
        for (const auto& t : manifest.tensors) {
            auto& owner = t.layer && *t.layer < weights.size() ? weights[*t.layer] :
                t.role == TensorRole::output_head ? head : embed;
            owner = deploy::checked_add(owner, t.byte_size);
        }
        auto inv = inventory(shape, std::move(weights), embed, head, 0, o.known_prefix_prefill_rows, {"pipeline"}, 0, 1);
        inv.link = request.link;
        inv.decode_seam_row_bytes = shape.decode_seam_row_bytes();
        const rs::Costs costs{positive_env("STRIX_QWEN_PAIR_LINK_BPS", declared_link ? declared_link->gbytes_ps * 1e9 : 0.0),
                              positive_env("STRIX_QWEN_PAIR_SINGLE_STEP_US", 0.0)};
        if (layer_pair && !o.print_effective_config) {
            if (!rank_text) throw std::invalid_argument("layer-pair-serve requires --rank 0|1");
            link = std::make_unique<qwen_pp::PairTransport>(rank, request.link.c_str());
            devices = deploy::exchange_pair_facts(rank, local, exchange());
        }
        route = rs::admit(request, devices, inv, costs);
        if (layer_pair && route.admitted) {
            const auto check_backing = [&]() -> std::string {
                if (!o.known_prefix_prefill_rows || !o.known_prefix_window || !o.known_prefix_full_rows ||
                    o.known_prefix_output_policy == KnownWindowOutputPolicy::state_only)
                    return "layer-pair-serve requires a tiled prefill plan with terminal logits";
                const auto owners = compile_owners(o);
                if (!owners.owner_error.empty()) return owners.owner_error;
                // The current HIP loader reserves a full checkpoint and state arena.
                // Also check that actual envelope until range-addressed loading is bound.
                deploy::Footprint full;
                for (const auto& [name, bytes] : owners.owners) full.extra.emplace_back(name, bytes);
                full.staging = route.plan.ranks.front().footprint.staging;
                if (!owners.model_backing || !owners.state_d1) return "resident pair owner inventory lacks an owner";
                for (std::size_t i = 0; i < devices.size(); ++i) {
                    const auto id = static_cast<std::uint32_t>(i);
                    const auto fit = deploy::fit_rank(id, id, devices[i], route.plan.ranks[i].margin_bytes,
                        request.context, 1, [&] { return full; });
                    if (!fit.fits) return "resident pair full backing rank " + std::to_string(id) + ": " + fit.reason;
                }
                return {};
            };
            std::string refusal;
            try { refusal = check_backing(); }
            catch (const std::exception& e) { refusal = e.what(); }
            if (!refusal.empty()) {
                route.admitted = false;
                route.reason = std::move(refusal);
                route.digest = rs::route_digest(request, route, inv.model);
            }
        }
        std::fprintf(stderr, "qwen-pair-form form=%s digest=%s reason=%s\n", rs::name(route.form).data(),
                     route.digest.c_str(), route.reason.c_str());
        if (link) {
            session.emplace(rank, route, exchange());
            if (!session->open()) throw std::invalid_argument("resident pair: " + session->refusal());
            pair::PairHello hello;
            hello.protocol = 0x51575250U; // QWRP
            hello.rank = rank;
            hello.model_sha256 = content.bytes;
            hello.context = request.context;
            hello.slots = request.slots;
            hello.max_rows = o.known_prefix_prefill_rows;
            hello.contract = {route.cut, o.http_serve, inv.decode_seam_row_bytes};
            constexpr std::string_view fields[] = {"layer cut", "entry point", "decode seam bytes"};
            (void)pair::exchange_hello(hello, exchange(), fields);
        }
    }

    [[nodiscard]] serve::Json json() const {
        auto out = serve::Json::object();
        out.set("form", serve::Json(std::string(deploy::resident::name(route.form))));
        out.set("admitted", serve::Json(route.admitted));
        out.set("digest", serve::Json(route.digest));
        out.set("reason", serve::Json(route.reason));
        out.set("cut", serve::Json(static_cast<std::uint64_t>(route.cut)));
        out.set("step_link_bytes", serve::Json(route.step_link_bytes));
        out.set("step_link_us", serve::Json(route.step_link_us));
        return out;
    }

    [[nodiscard]] deploy::Exchange exchange() const {
        return [wire = link.get()](auto out, auto in) { wire->exchange_control(out, in); };
    }

private:
    static double positive_env(const char* key, double fallback) {
        const auto* value = ::strix::levers::raw(key);
        if (!value) return fallback;
        char* end = nullptr;
        const auto parsed = std::strtod(value, &end);
        if (end == value || *end || !std::isfinite(parsed) || parsed <= 0.0)
            throw std::invalid_argument(std::string(key) + " requires a positive finite value");
        return parsed;
    }
};

class AbortOnUnwind {
public:
    explicit AbortOnUnwind(qwen_pp::PairTransport* link) : link_(link) {}
    ~AbortOnUnwind() {
        if (link_ && std::uncaught_exceptions() > exceptions_) {
            try { link_->abort("resident pair execution failed"); } catch (...) {}
        }
    }
private:
    qwen_pp::PairTransport* link_;
    int exceptions_ = std::uncaught_exceptions();
};

} // namespace strix::qwen_resident
