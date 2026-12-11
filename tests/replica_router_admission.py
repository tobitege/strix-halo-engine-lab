"""Exercise policy admission with loopback workers that report their instance IDs."""

import contextlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time


class Handler(BaseHTTPRequestHandler):
    def handle(self):
        try:
            super().handle()
        except (ConnectionResetError, BrokenPipeError):
            pass  # The test may stop the router during a poll.

    def do_GET(self):
        status = {"state": "ready", "capacity": {"slots_total": 1}}
        if self.server.worker_id is not None:
            status["worker_instance_id"] = self.server.worker_id
        if self.server.execution is not None:
            status["execution_identity"] = self.server.execution
        body = json.dumps(status).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@contextlib.contextmanager
def worker(worker_id):
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.worker_id = worker_id
        server.execution = None
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


def run(router, description, a, b, refusal=None, pair=False):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    cmd = [router, "--description", str(description), "--listen", f"127.0.0.1:{port}",
           "--replica", f"http://127.0.0.1:{a.server_port}",
           "--replica", f"http://127.0.0.1:{b.server_port}", "--poll-ms", "20"]
    if pair:
        cmd.append("--pair")
        inspected = subprocess.run(cmd + ["--print-effective-config"], check=True, capture_output=True, text=True)
        assert json.loads(inspected.stdout)["pair_decode"] == "replica", inspected.stdout
    with (tempfile.TemporaryFile(mode="w+", encoding="utf-8", dir=description.parent) as log,
          subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT) as proc):
        def output():
            log.seek(0)
            return log.read()

        try:
            if refusal:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired as exc:
                    raise AssertionError(f"router did not refuse {refusal}: {output()}") from exc
                log_text = output()
                assert proc.returncode == 1 and refusal in log_text, log_text
                assert "effective-multi-device" not in log_text, log_text
                return

            def await_health(count):
                deadline = time.monotonic() + 5
                while proc.poll() is None and time.monotonic() < deadline:
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=0.5)
                    try:
                        conn.request("GET", "/health")
                        if json.load(conn.getresponse())["replicas_healthy"] == count:
                            return
                    except OSError:
                        pass
                    finally:
                        conn.close()
                    time.sleep(0.02)
                raise AssertionError(f"router did not report {count} healthy workers: {output()}")

            await_health(2)
            b.worker_id = a.worker_id
            await_health(0)
            b.worker_id = "replacement"
            await_health(2)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)


def router_status(router, a, b, *flags):
    """Start the router with policy flags and return its /router/status document."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    cmd = [router, "--listen", f"127.0.0.1:{port}", "--replica", f"http://127.0.0.1:{a.server_port}",
           "--replica", f"http://127.0.0.1:{b.server_port}", "--poll-ms", "20", *flags]
    with subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True) as proc:
        try:
            deadline = time.monotonic() + 5
            while proc.poll() is None and time.monotonic() < deadline:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=0.5)
                try:
                    conn.request("GET", "/router/status")
                    return json.load(conn.getresponse())
                except OSError:
                    time.sleep(0.02)
                finally:
                    conn.close()
            raise AssertionError(f"router did not answer with {flags}: {proc.stderr.read() if proc.poll() is not None else ''}")
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)


def refused(router, a, b, needle, *flags):
    cmd = [router, "--replica", f"http://127.0.0.1:{a.server_port}", "--replica", f"http://127.0.0.1:{b.server_port}", *flags]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    assert done.returncode == 1 and needle in done.stderr, (flags, done.returncode, done.stderr)


def policy_switches(router, a, b):
    """The policies without a device qualification are opt-in; each has an on and an off switch."""
    default = router_status(router, a, b)
    assert default["work_policy"] == "count" and "work_aware" not in default, default
    assert default["slot_cap"] is False and default["idle_peer_guard"] is False, default
    assert default["cohort_dilation"] == 0 and default["estimator_source"] == "off", default

    opted = router_status(router, a, b, "--work-aware=priced", "--slot-cap", "--idle-peer-guard",
                          "--cohort-dilation", "0.03", "--guard-min-prefix-tokens", "1024", "--guard-cost-ratio", "0.9",
                          "--queue-aging-tokens-per-ms", "4", "--estimator-warmup-samples", "2",
                          "--estimator-stale-placements", "16", "--max-queued", "8", "--queue-timeout-ms", "1000")
    assert opted["work_policy"] == "priced" and opted["work_aware"] is True, opted
    assert opted["slot_cap"] is True and opted["idle_peer_guard"] is True, opted
    assert abs(opted["cohort_dilation"] - 0.03) < 1e-12 and opted["estimator_source"] == "sse-token-events", opted

    # --work-aware keeps the meaning it had before the priced policy existed: token sums.
    for flag in ("--work-aware", "--work-aware=tokens"):
        tokens = router_status(router, a, b, flag)
        assert tokens["work_policy"] == "tokens" and tokens["work_aware"] is True, tokens

    # Each off switch restores the default after its on switch.
    off = router_status(router, a, b, "--work-aware=priced", "--no-work-aware", "--slot-cap", "--no-slot-cap",
                        "--idle-peer-guard", "--no-idle-peer-guard")
    assert off["work_policy"] == "count" and off["slot_cap"] is False and off["idle_peer_guard"] is False, off

    refused(router, a, b, "--work-aware: expected tokens or priced", "--work-aware=fast")
    refused(router, a, b, "--cohort-dilation: expected a number", "--cohort-dilation", "-1")
    refused(router, a, b, "--cohort-dilation: expected a number", "--cohort-dilation", "nan")
    refused(router, a, b, "--guard-cost-ratio: expected a number", "--guard-cost-ratio", "0")
    refused(router, a, b, "--queue-aging-tokens-per-ms: expected a number", "--queue-aging-tokens-per-ms", "x")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp, worker("first") as a, worker("first") as b:
        description = Path(temp) / "model.toml"
        description.write_text("name = 'router-test'\n[multi_device]\nversion = 1\ndefault = 'replica'\n"
                               "[multi_device.forms.replica]\nranks = 2\n", encoding="utf-8")
        run(sys.argv[1], description, a, b, "worker instance is already configured")
        b.worker_id = None
        run(sys.argv[1], description, a, b, "worker_instance_id")
        b.worker_id = "second"
        run(sys.argv[1], description, a, b)
        run(sys.argv[1], description, a, b, "execution_identity", pair=True)
        a.execution, b.execution = "pack|fast", "pack|exact"
        run(sys.argv[1], description, a, b, "execution_identity differs", pair=True)
        b.execution = a.execution
        run(sys.argv[1], description, a, b, pair=True)
        policy_switches(sys.argv[1], a, b)
    print("replica router admission: duplicate and missing IDs and executions refused, equal executions served and rechecked; "
          "policy switches default off")
