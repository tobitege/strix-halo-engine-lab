// Included after the Qwen host compiler and HTTP bindings, strix/device/process_topology.hpp,
// strix/pair/link_flags.hpp and qwen_pair_control.hpp (host only: no device route is needed here).
struct QwenDeployment {
    std::shared_ptr<const strix::deploy::Plan> plan;
    std::string effective_json;
    std::unique_ptr<strix::dist::Transport> pair_link;
    std::string execution_identity;  // published on the HTTP status for replica admission
    static unsigned rank() {
        const char* r = ::strix::levers::raw("STRIX_QWEN_PF_PIPE_RANK");
        return r && std::string_view(r) == "1" ? 1U : 0U;
    }
    struct WholeOwners {
        strix::deploy::Footprint footprint;
        std::uint64_t slot_retained = 0, slot_peak = 0, slot_state = 0;
        std::string refusal;
    };
    static WholeOwners whole_owners(const strix::decode_cli::EffectiveConfig& effective,
        const strix::ModelContract& model, const strix::ModelManifest& manifest,
        const strix::decode_cli::PrefillMemory& memory, const auto& compile_owners, bool pipeline,
        bool invalid_single = false) {
        namespace dp = strix::deploy;
        namespace dc = strix::decode_cli;
        const auto& o = effective.options;
        WholeOwners result;
        auto& [f, slot_retained, slot_peak, slot_state, refusal] = result;
        refusal = dc::deployment_startup_refusal(effective);
        if (invalid_single)
            refusal = "Qwen single binding requires one local measured node; supply that node's inventory";
        if (o.rotary.mode() != strix::RotaryMode::native || o.residency != strix::HipModelResidencyMode::registered_file_mapping ||
            o.execution.mode != strix::DecodeExecutionMode::eager)
            refusal = "Qwen deployment: rotary/copy/graph owner envelope not bound; use native registered eager route";
        // The plan fits every owner, host and device, against the node's one measured memory figure.
        if (!dc::one_memory_pool(memory))
            refusal = "Qwen deployment prices one shared memory pool; this node has a separate host pool";
        if (pipeline && o.http_serve) refusal = "Qwen pipeline is a CLI prefill/handoff route; HTTP pipeline is unavailable";
        if (refusal.empty() && !o.known_prefix_prefill_rows)
            refusal = "Qwen deployment requires tiled prefill; route declined: " + effective.reason;
        if (refusal.empty()) try {
            // Reuse the compiler's owner registry (also used by effective-config
            // admission), including the closed retained/staging census. This is
            // an upper bound across phases, not another parameter-size estimate.
            const auto req = compile_owners(o);
            if (!req.owner_error.empty()) refusal = req.owner_error;
            for (const auto& [name, bytes] : req.owners) {
                // HTTP owns a different bridge envelope, already sized by its
                // existing asset-verified admission callback below.
                if (o.http_serve && name.starts_with("mtp_") && name != "mtp_m1_keys" && name != "mtp_m1_scratch_metadata") continue;
                if (name == "model_backing") f.weights = dp::checked_add(f.weights, bytes);
                else if (name == "target_kv" || name == "gdn_matrix" || name == "gdn_convolution" ||
                         name == "ple_convolution" || name == "target_raw_index" || name == "ngram_history" ||
                         name == "position_history" || name == "state_alignment_and_d1_shadow" ||
                         name == "qsa_decode_pool" || name == "mtp_m1_keys" || name == "mtp_m1_scratch_metadata")
                    f.kv_total = dp::checked_add(f.kv_total, bytes);
                else if (name.find("staging") != name.npos) f.staging = dp::checked_add(f.staging, bytes);
                else f.extra.emplace_back(name, bytes);
            }
            if (!f.weights || !f.kv_total) refusal = "Qwen compiler returned an incomplete owner inventory";
            // Reclassify compiled workspace once, leaving every other owner named.
            for (auto& [name, bytes] : f.extra)
                if (name == "prefill_workspace_and_status" || name == "tail_workspaces_and_status" ||
                    name == "serial_scratch" || name == "qsa_score_ring" || name == "terminal_logits_stripes") {
                    f.workspace = dp::checked_add(f.workspace, bytes); bytes = 0;
                }
            // external_host/device describe aliases of owners already in this
            // registry; do not charge their aggregate again.
            if (o.http_serve) {
                dc::validate_http_serving_memory(o,memory);
                const auto serving = memory.serving ? memory.serving(o) : dc::HttpServingMemory{};
                f.extra.emplace_back("http_bridge_shared", std::max(serving.shared_host, serving.shared_device));
                auto slot = std::max(serving.slot_host, serving.slot_device);
                const auto pool = dc::qsa_mtp_pool_bytes(o, model, strix::qpf2k::has_gsq_gate(manifest));
                if (slot < pool) throw std::invalid_argument("HTTP bridge inventory smaller than shared QSA pool");
                slot_peak = slot-pool;
                slot_retained = req.http_slot_retained;
                slot_state = req.http_slot_state;
                if (!slot_retained) throw std::invalid_argument("HTTP retained stack inventory unavailable");
                strix::SerialSessionStateLayoutRequest state_request;
                state_request.context_tokens = o.context_tokens;
                state_request.recurrent_storage = o.gdn_recurrent_storage;
                f.staging = dp::checked_add(f.staging, dc::qwen_http_batch_staging_reserve(o, model,
                    strix::build_serial_session_state_layout(model, state_request)));
            }
            const auto cache = o.http_serve && o.prefix_cache ? std::max<std::uint64_t>(o.prefix_cache_host_bytes, 4ULL<<30) : o.prefix_cache_host_bytes;
            f.extra.emplace_back("prefix_cache_upper_bound", cache);
            // Bound capture/replacement staging by complete existing state
            // reservations; this includes both checkpoint images and controls.
            if (cache) f.staging = dp::checked_add(f.staging, dp::checked_mul(f.kv_total, 4));
            if (o.supplied_options.contains("--session-ram-bytes")) f.extra.emplace_back("session_ram", o.session_ram_bytes);
            else f.elastic_extra.emplace_back("session_ram", o.session_ram_bytes);
            if (pipeline) f.staging = dp::checked_add(f.staging,
                dp::checked_mul(2ULL*o.known_prefix_prefill_rows, strix::qwen_pp::SeamGeometry::of(model.hidden_size, model.hc_count).row_bytes()));
            for (const char* identity : {"serial_execution_identity", "serial_kernel_plan_identity",
                                       "prefill_execution_identity", "prefill_kernel_plan_identity"})
                f.extra.emplace_back(std::string(identity) + ":" + std::to_string(req.organization.at(identity)), 0);
        } catch (const std::exception& e) { refusal = e.what(); }
        return result;
    }
    static strix::pair::ModeDecision resolve_pair_mode(const strix::decode_cli::EffectiveConfig& effective,
        const strix::ModelContract& model, const strix::ModelManifest& manifest,
        const strix::decode_cli::PrefillMemory& memory, const auto& compile_owners,
        std::string_view execution, const std::optional<strix::pair::PlanGeometry>& planned = std::nullopt,
        const strix::deploy::Plan* refused_plan = nullptr) {
        namespace dp = strix::deploy;
        namespace pair = strix::pair;
        // A refused deployment plan refuses every mode (cx-pairrev3 HIGH 2). Inspection reports it; a live rank opens
        // the control link and aborts it with the plan's reason, so the peer fails with that cause instead of waiting.
        if (refused_plan && refused_plan->refused) {
            auto refused = pair::plan_refused_mode(*effective.options.pair_mode, *refused_plan);
            if (effective.options.print_effective_config) return refused;
            const auto local_rank = pair::env_rank("STRIX_QWEN_PF_PIPE");
            auto link = strix::qwen_pp::open_pair_control(local_rank);
            try { link->abort_pair({local_rank, pair::FailureReason::protocol}, refused.reason); } catch (...) {}
            throw std::invalid_argument("--pair-mode: " + refused.reason);
        }
        const auto& o = effective.options;
        if (o.context_tokens > UINT32_MAX) throw std::invalid_argument("pair mode context exceeds u32");
        // Without a deployment plan the geometry is the command line's: an HTTP worker pins its slot count.
        if (!planned && o.http_serve && !o.http_batch_explicit)
            throw std::invalid_argument("--pair-mode HTTP requires --http-batch N (0 for a serial worker) or --deploy");
        const auto context = planned ? planned->context : static_cast<std::uint32_t>(o.context_tokens);
        const auto slots = planned ? planned->slots : (o.http_serve ? std::max(o.http_batch_cap, 1U) : 1U);
        const auto spec = o.deployment_spec ? *o.deployment_spec : dp::Spec{};
        const auto local = dp::probe_device();
        const auto [f, slot_retained, slot_peak, slot_state, refusal] =
            whole_owners(effective, model, manifest, memory, compile_owners, false);
        const strix::qwen::deployment::Provider provider(f, context, slots, "replica",
            std::string(strix::profile::name(o.product_profile.profile)), refusal, slot_retained, slot_peak, slot_state);
        pair::ModeInventory inventory{
            [&](unsigned node) { return provider.footprint(spec, {"replica", {"native", "native"}, context, slots, 2}, node); },
            {}, true, {}, false};
        const auto decide = [&](const auto& devices) {
            return pair::resolve_mode(*o.pair_mode, devices, context, slots, pair::mode_margin(spec), inventory);
        };
        const auto* topology = strix::device::resolved_process_topology();
        if (topology && topology->size() != 2U && strix::device::topology_declared())
            throw std::invalid_argument("--pair-mode requires a two-rank topology");
        if (o.print_effective_config) return decide(pair::mode_inspection_devices(spec, rank(), local));
        const auto local_rank = pair::env_rank("STRIX_QWEN_PF_PIPE");
        auto link = strix::qwen_pp::open_pair_control(local_rank);
        // Abort scope from link ownership: a rank that fails in any of the three exchanges (or in its own census or
        // decision) tells the peer instead of leaving it blocked in the next exchange.
        try {
            const dp::Exchange exchange = [&](auto out, auto in) { link->exchange(out, in); };
            const auto devices = dp::exchange_pair_facts(local_rank, local, exchange);
            inventory.whole = pair::exchange_mode_owners(local_rank, inventory.whole, exchange);
            auto decision = decide(devices);
            pair::agree_mode(decision, execution, exchange);
            return decision;
        } catch (const std::exception& e) {
            try { link->abort_pair({local_rank, pair::FailureReason::protocol}, e.what()); } catch (...) {}
            throw;
        }
    }
    void resolve(strix::decode_cli::EffectiveConfig& effective, const strix::ModelContract& model,
                 const strix::ModelManifest& manifest, const strix::decode_cli::PrefillMemory& memory,
                 const auto& compile_owners) {
        namespace dp = strix::deploy;
        namespace dc = strix::decode_cli;
        auto& o = effective.options;
        auto spec = *o.deployment_spec;
        if (!strix::deploy::pinned(spec, "context")) {
            if (o.context_tokens > UINT32_MAX) throw std::invalid_argument("deployment context exceeds u32");
            spec.context = static_cast<std::uint32_t>(o.context_tokens);
        }
        if (spec.topology == "tp2") {
            dp::Plan refused;
            refused.devices = spec.devices;
            refused.requested = std::move(spec);
            refused.refusal = "Qwen Flash has no TP2 executor";
            plan = std::make_shared<const dp::Plan>(std::move(refused));
            effective_json = dc::effective_config_json(effective);
            return;
        }
        const bool pipeline = strix::qwen_pp::pipe_enabled();
        const std::string topology = pipeline ? (spec.topology == "disaggregated" ? "disaggregated" : "pipeline") :
            (spec.topology == "single" ? "single" :
             ((spec.nodes == 2 || spec.devices.size() == 2 || spec.topology == "replica" || spec.topology == "replicas") ? "replica" : "single"));
        if (!spec.nodes) spec.nodes = spec.devices.empty() ? (topology == "single" ? 1 : 2) : static_cast<std::uint32_t>(spec.devices.size());
        auto [f, slot_retained, slot_peak, slot_state, refusal] =
            whole_owners(effective, model, manifest, memory, compile_owners, pipeline,
                         topology == "single" && (spec.nodes != 1 || spec.devices.size() > 1));
        const auto local = dp::probe_device();
        std::uint32_t max_slots = 1;
        if (dc::ordinary_http_batch_slots(o) && slot_retained) {
            // Loose finite search ceiling; resolve still charges every owner and
            // checks each measured rank. CLI --http-batch N remains a cap.
            const auto per_slot = dp::checked_add(slot_retained, slot_peak);
            max_slots = static_cast<std::uint32_t>(std::clamp<std::uint64_t>(local.mem_free_bytes/per_slot, 1, 65536));
            if (o.http_batch_cap) max_slots = std::min(max_slots, o.http_batch_cap);
        }
        strix::qwen::deployment::Provider provider(std::move(f), static_cast<std::uint32_t>(o.context_tokens), max_slots, topology,
            std::string(strix::profile::name(o.product_profile.profile)), refusal, slot_retained, slot_peak, slot_state);
        const auto* transport_env = ::strix::levers::raw("STRIX_QWEN_PF_PIPE_TRANSPORT");
        const std::string transport = transport_env ? transport_env : "usb4auto";
        if (spec.link == "auto") spec.link = pipeline ? transport : "none";
        else if (pipeline && spec.link != transport && !(spec.link == "usb4-auto" && transport == "usb4auto"))
            throw std::invalid_argument("deployment link pin differs from pair transport");
        dp::Plan p;
        if (pipeline && !o.deploy_check && !o.print_effective_config) {
            pair_link = strix::qwen_pp::open_deployment_link(transport, rank());
            p = dp::resolve_pair(spec, provider, rank(), local, [&](auto out, auto in) { pair_link->exchange(out, in); });
        } else p = dp::resolve(spec, dp::inspection_devices(spec, rank(), local), provider);
        if (!p.refused) {
            const auto node = topology == "single" ? 0U : rank();
            for (const auto& [name, bytes] : p.ranks.at(node).footprint.extra)
                if (name == "session_ram") o.session_ram_bytes = bytes;
            if (dc::ordinary_http_batch_slots(o)) {
                o.http_batch_cap = p.chosen.slots;
                o.http_batch = p.chosen.slots; // applied count; preserve explicit/automatic provenance
            }
        }
        plan = std::make_shared<const dp::Plan>(std::move(p));
        effective_json = dc::effective_config_json(effective);
    }
    std::string json() const {
        auto out = plan->to_json(); out.pop_back();
        return out + ",\"effective_config\":" + effective_json + "}";
    }
    // request_contract: http_request_contract() of the serving options (final after HTTP admission).
    strix::serve::DeploymentCallbacks callbacks(const std::string& request_contract = {}) const {
        strix::serve::DeploymentCallbacks out;
        if (!execution_identity.empty())
            out.execution_identity = [id = request_contract.empty() ? execution_identity : execution_identity + "|" + request_contract] { return id; };
        if (!plan) return out;
        out.deployment_json = [body = json()] { return body; };
        out.deployment_id = [p = plan] { return p->hash(); };
        return out;
    }
};
