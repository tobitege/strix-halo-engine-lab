#pragma once

#include "strix/deploy/resident_pair.hpp"

#include <algorithm>
#include <functional>
#include <utility>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::qwen_resident {

// Both entry points use the same request loop. The final layer owner returns a
// token ID after prefill and each decode step. The coordinator alone emits and
// decides when to close the epoch. Rank 1 can then wait for the next prompt.
class DecodePair {
public:
    using Send = std::function<void(std::span<const std::byte>)>;
    using Receive = std::function<void(std::span<std::byte>)>;
    using Prefill = std::function<std::optional<std::uint32_t>(std::span<const std::uint32_t>)>;
    using Decode = std::function<std::optional<std::uint32_t>(std::uint32_t)>;
    using Emit = std::function<bool(std::uint32_t)>;

    DecodePair(unsigned rank, deploy::resident::Session& session, Send send, Receive receive,
               std::uint64_t context, std::uint64_t vocab, Prefill prefill, Decode decode)
        : rank_(rank), session_(session), send_(std::move(send)), receive_(std::move(receive)),
          context_(context), vocab_(vocab), prefill_(std::move(prefill)), decode_(std::move(decode)) {}

    [[nodiscard]] std::uint64_t position() const { return position_; }
    [[nodiscard]] std::uint64_t context() const { return context_; }
    [[nodiscard]] bool accepts_prompt(std::span<const std::uint32_t> prompt) const {
        return !prompt.empty() && prompt.size() <= context_ &&
            std::all_of(prompt.begin(), prompt.end(), [&](auto id) { return id < vocab_; });
    }

    void request(std::span<const std::uint32_t> prompt, const Emit& emit) {
        if (rank_ != 0) throw std::logic_error("only rank 0 submits resident prompts");
        validate_prompt(prompt);
        const auto size = static_cast<std::uint64_t>(prompt.size());
        send_(std::as_bytes(std::span(&size, 1)));
        send_(std::as_bytes(prompt));
        run(prompt, emit);
    }

    void serve_peer() {
        if (rank_ != 1) throw std::logic_error("only rank 1 serves the resident peer");
        for (;;) {
            std::uint64_t size = 0;
            receive_(std::as_writable_bytes(std::span(&size, 1)));
            if (!size) return;
            if (size == idle_message) continue;
            if (size > context_) throw std::invalid_argument("resident prompt exceeds context");
            std::vector<std::uint32_t> prompt(static_cast<std::size_t>(size));
            receive_(std::as_writable_bytes(std::span(prompt)));
            validate_prompt(prompt);
            run(prompt, {});
        }
    }

    void keepalive() const {
        send_(std::as_bytes(std::span(&idle_message, 1)));
    }

    void shutdown() const {
        if (rank_ != 0) throw std::logic_error("only rank 0 closes the resident worker");
        const std::uint64_t size = 0;
        send_(std::as_bytes(std::span(&size, 1)));
    }

private:
    static constexpr std::uint64_t idle_message = UINT64_MAX;

    void validate_prompt(std::span<const std::uint32_t> prompt) const {
        if (!accepts_prompt(prompt))
            throw std::invalid_argument("resident prompt is empty or outside context/vocabulary");
    }

    std::uint32_t prediction(std::optional<std::uint32_t> local) const {
        std::uint64_t token = local.value_or(UINT32_MAX);
        if (rank_ == 1) send_(std::as_bytes(std::span(&token, 1)));
        else receive_(std::as_writable_bytes(std::span(&token, 1)));
        if (token >= vocab_ || token > UINT32_MAX) throw std::runtime_error("invalid resident prediction");
        return static_cast<std::uint32_t>(token);
    }

    void run(std::span<const std::uint32_t> prompt, const Emit& emit) {
        using State = deploy::resident::Session::State;
        if (session_.state() == State::cancelled && !session_.reopen())
            throw std::runtime_error(session_.refusal());
        if (session_.state() != State::open) throw std::logic_error("resident session is unavailable");
        auto token = prediction(prefill_(prompt));
        position_ = static_cast<std::uint64_t>(prompt.size());
        for (;;) {
            const bool stop = rank_ == 0 && (!emit || !emit(token) || position_ == context_);
            if (!session_.coordinator_step(stop, send_, receive_)) return;
            token = prediction(decode_(token));
            ++position_;
        }
    }

    unsigned rank_;
    deploy::resident::Session& session_;
    Send send_;
    Receive receive_;
    std::uint64_t context_, vocab_, position_ = 0;
    Prefill prefill_;
    Decode decode_;
};

} // namespace strix::qwen_resident
