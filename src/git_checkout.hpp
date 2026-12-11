#pragma once

#include <filesystem>
#include <system_error>

namespace strix {

inline bool has_git_checkout_marker(const std::filesystem::path& directory) {
    const auto marker = directory / ".git";
    std::error_code error;
    auto status = std::filesystem::symlink_status(marker, error);
    // An initialized Git directory has a HEAD. A linked worktree has a gitfile.
    // A filesystem sandbox may reserve the name with an empty directory.
    if (std::filesystem::is_directory(status))
        status = std::filesystem::symlink_status(marker / "HEAD", error);
    return std::filesystem::exists(status) ||
           (error && error != std::errc::no_such_file_or_directory && error != std::errc::not_a_directory);
}

} // namespace strix
