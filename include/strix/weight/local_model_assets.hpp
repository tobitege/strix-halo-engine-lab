#pragma once

#include "strix/env_flags.hpp"

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace strix::weight {
namespace local_assets {
namespace fs = std::filesystem;

[[nodiscard]] inline bool is_file(const fs::path& path) {
    std::error_code error;
    return fs::is_regular_file(path, error);
}

[[nodiscard]] inline bool is_directory(const fs::path& path) {
    std::error_code error;
    return fs::is_directory(path, error);
}

[[nodiscard]] inline bool equal_name(std::string_view a, std::string_view b) noexcept {
    const auto lower = [](char c) { return c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c; };
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (lower(a[i]) != lower(b[i])) return false;
    return true;
}

// Prefer exact spelling. If two differently cased entries are present, let
// the user choose with an explicit path.
template <class Predicate>
[[nodiscard]] fs::path unique_child(const fs::path& parent, Predicate accepts, bool* ambiguous = nullptr) {
    std::error_code error;
    fs::path match;
    for (fs::directory_iterator it(parent, error), end; it != end && !error; it.increment(error)) {
        if (!accepts(it->path())) continue;
        if (!match.empty()) {
            if (ambiguous) *ambiguous = true;
            return {};
        }
        match = it->path();
    }
    return error ? fs::path{} : match;
}

template <class Predicate>
[[nodiscard]] fs::path named_child(const fs::path& path, Predicate accepts, bool* ambiguous = nullptr) {
    if (accepts(path)) return path;
    const auto name = path.filename().string();
    const auto parent = path.has_parent_path() ? path.parent_path() : fs::path(".");
    return unique_child(parent, [&](const fs::path& entry) {
        return equal_name(entry.filename().string(), name) && accepts(entry);
    }, ambiguous);
}

template <class Predicate>
[[nodiscard]] fs::path snapshot(const fs::path& repo, Predicate accepts, bool* ambiguous = nullptr) {
    const auto snapshots = repo / "snapshots";
    std::ifstream ref(repo / "refs" / "main");
    std::string revision;
    if (ref >> revision && revision.find_first_not_of("0123456789abcdefABCDEF") == std::string::npos) {
        const auto candidate = snapshots / revision;
        if (accepts(candidate)) return candidate;
    }
    // An offline cache may have a pinned revision and no main ref.
    return unique_child(snapshots, accepts, ambiguous);
}

[[nodiscard]] constexpr std::string_view repo_basename(std::string_view repo) noexcept {
    const auto slash = repo.find('/');
    return slash == std::string_view::npos ? repo : repo.substr(slash + 1U);
}

[[nodiscard]] inline std::string cache_repo_name(std::string_view repo) {
    const auto slash = repo.find('/');
    if (slash == std::string_view::npos || slash == 0U || slash + 1U == repo.size() ||
        repo.find('/', slash + 1U) != std::string_view::npos || repo.find('\\') != std::string_view::npos)
        return {};
    return "models--" + std::string(repo.substr(0, slash)) + "--" + std::string(repo.substr(slash + 1U));
}

[[nodiscard]] inline fs::path hub_cache() {
    if (const auto* path = envcfg::text("HF_HUB_CACHE"); path && *path) return path;
    if (const auto* path = envcfg::text("HUGGINGFACE_HUB_CACHE"); path && *path) return path;
    if (const auto* path = envcfg::text("HF_HOME"); path && *path) return fs::path(path) / "hub";
    if (const auto* path = envcfg::text("XDG_CACHE_HOME"); path && *path)
        return fs::path(path) / "huggingface" / "hub";
    if (const auto* home = envcfg::text("HOME"); home && *home)
        return fs::path(home) / ".cache" / "huggingface" / "hub";
    return {};
}
}  // namespace local_assets

struct LocalCheckpointLayout {
    std::string_view name, repo, shard;
};

[[nodiscard]] inline std::filesystem::path resolve_local_checkpoint(
    const std::filesystem::path& requested, const LocalCheckpointLayout& layout,
    const std::filesystem::path& registry_root = {}) {
    namespace fs = std::filesystem;
    using namespace local_assets;
    const auto in_directory = [&](const fs::path& directory) -> fs::path {
        for (const auto name : {layout.shard, std::string_view("model.safetensors")}) {
            const auto candidate = directory / name;
            if (!name.empty() && is_file(candidate)) return candidate;
        }
        return {};
    };
    if (!requested.empty()) {
        // Explicit files keep their loader's existing diagnostics.
        if (!local_assets::is_directory(requested)) return requested;
        if (const auto found = in_directory(requested); !found.empty()) return found;
        bool ambiguous = false;
        const auto found = snapshot(requested, [&](const auto& entry) { return !in_directory(entry).empty(); }, &ambiguous);
        if (!found.empty())
            if (const auto checkpoint = in_directory(found); !checkpoint.empty()) return checkpoint;
        if (ambiguous)
            throw std::invalid_argument("Ambiguous cached checkpoints in " + requested.string() +
                                        "; pass --checkpoint with a snapshot path");
        throw std::invalid_argument("No checkpoint in " + requested.string() + "; expected " +
                                    std::string(layout.shard) + " or model.safetensors");
    }
    // A generic shard in the working directory has no model identity.
    if (!layout.shard.empty() && layout.shard != "model.safetensors" && is_file(fs::path(".") / layout.shard))
        return fs::path(".") / layout.shard;
    const auto published = repo_basename(layout.repo);
    for (const fs::path& parent : {fs::path("."), fs::path("models"), registry_root / "models"}) {
        for (const auto name : {layout.name, published}) {
            if (name.empty()) continue;
            const auto dir = named_child(parent / name, [&](const auto& entry) { return !in_directory(entry).empty(); });
            if (!dir.empty())
                if (const auto checkpoint = in_directory(dir); !checkpoint.empty()) return checkpoint;
        }
    }
    const auto hub = hub_cache();
    const auto repo = cache_repo_name(layout.repo);
    if (!hub.empty() && !repo.empty()) {
        bool ambiguous = false;
        const auto dir = snapshot(hub / repo, [&](const auto& entry) { return !in_directory(entry).empty(); }, &ambiguous);
        if (!dir.empty())
            if (const auto checkpoint = in_directory(dir); !checkpoint.empty()) return checkpoint;
        if (ambiguous)
            throw std::invalid_argument("Ambiguous cached checkpoints in " + (hub / repo).string() +
                                        "; pass --checkpoint with a snapshot path");
    }
    throw std::invalid_argument("No checkpoint for " + std::string(layout.name) + ". Put " +
        std::string(layout.shard) + " in the working directory or put the checkpoint in models/" +
        std::string(layout.name) + ", install the " + std::string(layout.repo) +
        " snapshot in the Hugging Face cache, or pass --checkpoint FILE|DIR");
}

}  // namespace strix::weight
