// strix::serve::HttpKeepAliveClient over loopback (POSIX): requests reuse one connection, a Connection: close reply
// makes the next request reconnect, and a connection the server dropped silently is retried once on a fresh one.
#include "strix/serve/http_client.hpp"
#include "strix/serve/http_wire.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

namespace {

void require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

struct Listener {
    int fd = -1;
    int port = 0;
    Listener() {
        fd = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        require(::bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0, "bind");
        require(::listen(fd, 4) == 0, "listen");
        socklen_t n = sizeof(a);
        require(::getsockname(fd, reinterpret_cast<sockaddr*>(&a), &n) == 0, "getsockname");
        port = ntohs(a.sin_port);
    }
    ~Listener() { ::close(fd); }
};

// Serves `replies` requests per accepted connection (a plan entry per connection); `close_last` answers the last
// one of a connection with Connection: close, otherwise the connection is dropped without notice after it.
void serve(Listener& l, std::vector<int> plan, bool close_last, std::atomic<int>& accepted, std::vector<std::string>& seen) {
    for (const int replies : plan) {
        const int s = ::accept(l.fd, nullptr, nullptr);
        ++accepted;
        std::string carry;
        for (int i = 0; i < replies; ++i) {
            strix::serve::HttpWireMessage m;
            if (!strix::serve::wire_read_message(s, m, 1U << 20U, false, carry).empty()) break;
            seen.push_back(m.start + "|" + m.body);
            const bool last = i + 1 == replies;
            const std::string body = "r" + std::to_string(seen.size());
            const std::string head = std::string("HTTP/1.1 200 OK\r\nContent-Length: ") + std::to_string(body.size()) +
                (last && close_last ? "\r\nConnection: close" : "\r\nConnection: keep-alive") + "\r\n\r\n";
            strix::serve::wire_send_all(s, head.data(), head.size());
            strix::serve::wire_send_all(s, body.data(), body.size());
        }
        ::close(s);
    }
}

void test_reuse_and_close() {
    Listener l;
    std::atomic<int> accepted{0};
    std::vector<std::string> seen;
    std::thread server([&] { serve(l, {3, 1}, true, accepted, seen); });
    strix::serve::HttpKeepAliveClient c("http://127.0.0.1:" + std::to_string(l.port), 10);
    for (int i = 1; i <= 4; ++i) {
        const auto [status, body] = c.post("/x", {{"Content-Type", "text/plain"}}, "b" + std::to_string(i));
        require(status == 200, "status 200");
        require(body == "r" + std::to_string(i), "reply body in order");
    }
    server.join();
    require(accepted == 2, "three requests on one connection, the fourth after Connection: close on a new one");
    require(seen.size() == 4 && seen[0] == "POST /x HTTP/1.1|b1" && seen[3] == "POST /x HTTP/1.1|b4", "request lines and bodies");
}

void test_silent_drop_retry() {
    Listener l;
    std::atomic<int> accepted{0};
    std::vector<std::string> seen;
    std::thread server([&] { serve(l, {1, 1}, false, accepted, seen); });
    strix::serve::HttpKeepAliveClient c("http://127.0.0.1:" + std::to_string(l.port), 10);
    require(c.get("/a").second == "r1", "first reply");
    std::this_thread::sleep_for(std::chrono::milliseconds(50));  // the server has closed the connection
    const auto [status, body] = c.get("/b");
    require(status == 200 && body == "r2", "retried once on a fresh connection");
    server.join();
    require(accepted == 2, "reconnected once");
}

}  // namespace

int main() {
    test_reuse_and_close();
    test_silent_drop_retry();
    std::printf("serve http keep-alive tests passed\n");
    return 0;
}
