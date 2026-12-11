// Shared group-key scheduling for forward bindings included in class scope.
struct GroupKeyWindow {
    std::uint32_t first = 0;
    std::uint32_t count = 0;
};

// The window publishes token keys before pooling. The first closed group may
// start before the window, so keep its leading tokens live through the last
// store. A zero count also lets callers retain their sequential fallback.
[[nodiscard]] static constexpr GroupKeyWindow group_key_window(std::uint32_t start, std::uint32_t rows,
                                                                std::uint32_t ratio, std::uint32_t ring) {
    if (ratio == 0U) return {};
    const auto leading = start % ratio;
    const auto live = std::uint64_t{leading} + rows;
    if (live > ring) return {};
    return {start / ratio, static_cast<std::uint32_t>(live / ratio)};
}
