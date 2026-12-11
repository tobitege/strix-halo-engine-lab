#pragma once

#include "strix/gguf_reader.hpp"
#include "strix/model_content_hash.hpp"
#include "strix/qwen35/mtp/mtp_draft_profiles.hpp"
#include "strix/spec/draft/drafter_discovery.hpp"

#include <algorithm>
#include <exception>
#include <filesystem>
#include <system_error>

namespace strix::session {

// The profile registry as discovery candidates (the discovery itself is engine-neutral).
// The identity a model file declares for drafter discovery (empty architecture: unreadable or not a GGUF).
struct MtpTargetShape {
    std::string architecture;
    std::uint64_t layers=0, hidden=0;
    std::uint64_t nextn=0;   // <arch>.nextn_predict_layers: MTP blocks a published pack counts in block_count
};
inline MtpTargetShape mtp_target_shape(const gguf::FileInfo& info) {
    MtpTargetShape shape;
    const auto* arch=info.find_metadata("general.architecture");
    if (!arch || !arch->string_value) return shape;
    shape.architecture=*arch->string_value;
    const auto number=[&](const std::string& key) -> std::uint64_t {
        const auto* e=info.find_metadata(shape.architecture+"."+key);
        if (!e) return 0;
        if (e->unsigned_value) return *e->unsigned_value;
        return e->signed_value && *e->signed_value>0 ? static_cast<std::uint64_t>(*e->signed_value) : 0;
    };
    shape.layers=number("block_count");
    shape.hidden=number("embedding_length");
    shape.nextn=number("nextn_predict_layers");
    return shape;
}
inline MtpTargetShape mtp_target_shape(const std::filesystem::path& model) {
    try { return mtp_target_shape(gguf::read_file(model)); }
    catch (const std::exception&) { return {}; }
}
inline bool mtp_draft_matches_shape(const MtpDraftProfile& profile, const MtpTargetShape& shape) {
    return mtp_draft_target_matches(profile,shape.architecture,shape.layers,shape.hidden) ||
        (shape.nextn != 0 && shape.layers > shape.nextn &&
         mtp_draft_target_matches(profile,shape.architecture,shape.layers-shape.nextn,shape.hidden));
}
inline std::string required_qwen4_drafter() {
    return "Qwen4 MTP requires drafter=" + std::string(mtp_qwen4_draft_profile.name) + " (" +
        std::string(mtp_qwen4_draft_profile.source_path) + ")";
}

class Qwen4DrafterRefusal : public std::invalid_argument {
public:
    using std::invalid_argument::invalid_argument;
};
inline void verify_qwen4_drafter(const std::filesystem::path& path) {
    try {
        if (std::filesystem::file_size(path) == mtp_qwen4_draft_profile.sidecar_bytes &&
            model_content_identity_hex(sha256_file_content(path,FileHashPolicy::cached)) == mtp_qwen4_draft_profile.sidecar_sha256)
            return;
    } catch (const std::exception& error) {
        throw Qwen4DrafterRefusal(required_qwen4_drafter()+"; cannot verify "+path.string()+": "+error.what());
    }
    throw Qwen4DrafterRefusal(required_qwen4_drafter()+"; sidecar size/SHA-256 mismatch: "+path.string());
}

// Registry drafts trained for this target only: a draft file in MTP/ beside another model is never bound (its size and
// name match, its weights do not). `rejected` names the drafts present beside the model but left out, and why.
inline std::vector<DrafterCandidate> mtp_drafter_candidates(const std::filesystem::path& model,
    const MtpTargetShape& target, std::vector<std::string>* rejected=nullptr) {
    std::vector<DrafterCandidate> result;
    const auto directory=(model.has_parent_path() ? model.parent_path() : std::filesystem::path("."))/mtp_drafter_dir;
    for (const auto& p:mtp_draft_profiles) {
        if (!mtp_draft_matches_shape(p,target)) {
            std::error_code ec;
            if (rejected && std::filesystem::exists(directory/p.logical_name,ec)) rejected->push_back("draft "+std::string(p.name)+" targets "+std::string(p.target.architecture)+" "+
                std::to_string(p.target.layers)+" x "+std::to_string(p.target.hidden)+", the model declares "+
                (target.architecture.empty() ? std::string("no readable identity") : target.architecture+" "+
                 std::to_string(target.layers)+" x "+std::to_string(target.hidden)));
            continue;
        }
        result.push_back({p.name,p.source_path,p.logical_name,p.sidecar_bytes,mtp_drafter_dir,"mtp"});
    }
    return result;
}

// Registry profile of a loaded draft sidecar, keyed on its SHA-256 (the identity the HIP route resolves). Only a file
// whose size matches a registry draft is hashed (cached policy, the same hash verify_qwen4_drafter reads); an empty
// path, an unreadable file or an unregistered draft is unprofiled (nullptr). Backends read their own min-p column of
// the returned profile through resolve_mtp_draft_min_probability.
inline const MtpDraftProfile* mtp_drafter_profile_of(const std::filesystem::path& sidecar) {
    if (sidecar.empty()) return nullptr;
    std::error_code ec;
    const auto bytes = std::filesystem::file_size(sidecar, ec);
    if (ec) return nullptr;
    const bool sized = std::any_of(mtp_draft_profiles.begin(), mtp_draft_profiles.end(),
                                   [&](const MtpDraftProfile& p) { return p.sidecar_bytes == bytes; });
    if (!sized) return nullptr;
    try {
        const auto* profile = find_mtp_draft_profile_by_sha256(
            model_content_identity_hex(sha256_file_content(sidecar, FileHashPolicy::cached)));
        return profile != nullptr && profile->sidecar_bytes == bytes ? profile : nullptr;
    } catch (const std::exception&) {
        return nullptr;
    }
}
}  // namespace strix::session
