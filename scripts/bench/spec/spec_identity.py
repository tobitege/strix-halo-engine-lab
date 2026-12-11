#!/usr/bin/env python3
"""Speculation default check of one served engine: ids and speed with the engine's default drafting vs drafting off.

Run the same greedy request against two starts of the same server (arm "on" = the production command, arm "off" = the
same command with STRIX_MTP=0 / --no-mtp), then compare. Speculation never changes greedy output, so the completions must
be identical; the speed ratio is the gain of the default drafting route. Standard library only.

  spec_identity.py run --url URL --model NAME (--prompt-file F | --prompt TEXT) --label ARM --out ARM.json
                       [--max-tokens 300] [--concurrency 1] [--warmup 1] [--timeout 240] [--body-extra JSON]
                       [--client-result FILE]
      One burst of CONCURRENCY identical streamed completions (temperature 0). Per lane: text sha256, generated
      tokens (server usage, else streamed chunks), time to first token, decode tok/s after the first token. Every
      lane must produce the same text (batch invariance). Any "draft_chain" / "speculation*" / "lane_spec*" object the
      server attaches to a chunk is kept (the speculation receipt of the request).
      Writes ARM.json; --client-result writes the serve-decode.sh client contract (completed / failed).
      Prints:  SPEC-ARM label=ARM C=1 tokens=300 agg_tok_s=.. decode_tok_s=.. ttft_s=.. text_sha=12hex lanes_equal=yes
  spec_identity.py compare OFF.json ON.json [--engine NAME]
      Prints:  IDENTITY NAME PASS|FAIL (text sha and token count equal, every lane)
               GAIN NAME decode=x.xxx agg=x.xxx (ON / OFF)
      Exit 1 on an identity failure.
  spec_identity.py --selftest
      Serves a deterministic fake stream on 127.0.0.1 and checks run + compare (PASS and FAIL paths).
  spec_identity.py fake-server --port P [--text 'a|b|c']
      The same fake stream as a standalone server (kit self-test of spec-default.sh without an engine).

Kit use: scripts/bench/common/serve-decode.sh --client-cmd 'python3 scripts/bench/spec/spec_identity.py run
  --url "$KIT_URL" --model M --prompt-file P --label on --out "$KIT_RUN_DIR/spec.json"
  --client-result "$KIT_RUN_DIR/client-result.json"' -- SERVER_CMD...
"""
import argparse
import hashlib
import http.server
import json
import os
import signal
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

RECEIPT_KEYS = ("draft_chain", "speculation", "speculation_selector", "lane_spec", "drafter", "draft")


def _receipts(obj, found):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if any(key == k or key.startswith(k + "_") for k in RECEIPT_KEYS) and isinstance(value, (dict, list, str)):
                found.setdefault(key, value)
            _receipts(value, found)
    elif isinstance(obj, list):
        for value in obj:
            _receipts(value, found)


def one_request(url, payload, timeout, barrier, out, lane):
    try:
        barrier.wait(timeout=30)
        start = time.perf_counter()
        first = None
        chunks = 0
        text = []
        usage = None
        receipts = {}
        request = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw in response:
                if not raw.startswith(b"data: "):
                    continue
                data = raw[6:].strip()
                if data == b"[DONE]":
                    break
                row = json.loads(data)
                if "error" in row:
                    raise RuntimeError(str(row["error"]))
                for choice in row.get("choices", []):
                    piece = choice.get("text") or (choice.get("delta") or {}).get("content") or ""
                    if piece:
                        if first is None:
                            first = time.perf_counter()
                        text.append(piece)
                        chunks += 1
                if row.get("usage"):
                    usage = row["usage"]
                _receipts(row, receipts)
        end = time.perf_counter()
        body = "".join(text)
        tokens = int(usage.get("completion_tokens", chunks)) if isinstance(usage, dict) else chunks
        decode_s = end - first if first is not None else 0.0
        out[lane] = dict(lane=lane, text_sha256=hashlib.sha256(body.encode()).hexdigest(), tokens=tokens,
                         ttft_s=(first - start) if first is not None else None, e2e_s=end - start, start=start, end=end,
                         decode_tok_s=(tokens - 1) / decode_s if tokens > 1 and decode_s > 0 else None,
                         receipts=receipts, error=None)
    except (OSError, ValueError, RuntimeError, urllib.error.URLError, threading.BrokenBarrierError) as error:
        out[lane] = dict(lane=lane, error="%s: %s" % (type(error).__name__, error))


def cmd_run(args):
    if args.prompt_file:
        with open(args.prompt_file, encoding="utf-8") as stream:
            prompt = stream.read()
    else:
        prompt = args.prompt
    if not prompt:
        raise SystemExit("a nonempty --prompt or --prompt-file is required")
    extra = json.loads(args.body_extra)
    if not isinstance(extra, dict):
        raise SystemExit("--body-extra: not a JSON object")
    payload = dict(model=args.model, prompt=prompt, max_tokens=args.max_tokens, temperature=0, stream=True)
    payload.update(extra)
    url = args.url.rstrip("/") + "/v1/completions"
    for _ in range(args.warmup):  # graph captures and first-touch costs stay out of the measured burst
        warm = [None]
        one_request(url, dict(payload, max_tokens=16), args.timeout, threading.Barrier(1), warm, 0)
        if warm[0]["error"]:
            print("SPEC-ERROR label=%s warmup %s" % (args.label, warm[0]["error"][:300]))
            return 1
    lanes = [None] * args.concurrency
    barrier = threading.Barrier(args.concurrency)
    threads = [threading.Thread(target=one_request, args=(url, payload, args.timeout, barrier, lanes, i))
               for i in range(args.concurrency)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    ok = [lane for lane in lanes if lane and not lane["error"]]
    failed = len(lanes) - len(ok)
    shas = {lane["text_sha256"] for lane in ok}
    wall = (max(l["end"] for l in ok) - min(l["start"] for l in ok)) if ok else 0.0
    result = dict(schema="strix-spec-identity/v1", label=args.label, concurrency=args.concurrency,
                  max_tokens=args.max_tokens, lanes=lanes, completed=len(ok), failed=failed,
                  lanes_equal=len(shas) == 1 and not failed,
                  agg_tok_s=sum(l["tokens"] for l in ok) / wall if wall > 0 else None)
    with open(args.out, "w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=1)
        stream.write("\n")
    if args.client_result:
        with open(args.client_result, "w", encoding="utf-8") as stream:
            json.dump(dict(completed=len(ok), failed=failed), stream)
            stream.write("\n")
    lane0 = ok[0] if ok else {}
    fmt = lambda v: "-" if v is None else "%.3f" % v
    print("SPEC-ARM label=%s C=%d tokens=%s agg_tok_s=%s decode_tok_s=%s ttft_s=%s text_sha=%s lanes_equal=%s failed=%d"
          % (args.label, args.concurrency, lane0.get("tokens", "-"), fmt(result["agg_tok_s"]),
             fmt(lane0.get("decode_tok_s")), fmt(lane0.get("ttft_s")), lane0.get("text_sha256", "-")[:12],
             "yes" if result["lanes_equal"] else "no", failed))
    for key, value in sorted(lane0.get("receipts", {}).items()):
        print("SPEC-RECEIPT label=%s %s=%s" % (args.label, key, json.dumps(value, sort_keys=True)[:400]))
    for lane in lanes:
        if lane and lane["error"]:
            print("SPEC-ERROR label=%s lane=%d %s" % (args.label, lane["lane"], lane["error"][:300]))
    return 0 if not failed and result["lanes_equal"] else 1


def compare(off, on):
    """Identity (every lane of both arms: same text and token count) and the ON / OFF speed ratios."""
    lanes = [l for arm in (off, on) for l in arm["lanes"]]
    ok = bool(lanes) and all(l and not l.get("error") for l in lanes)
    if ok:
        ref = lanes[0]
        ok = all(l["text_sha256"] == ref["text_sha256"] and l["tokens"] == ref["tokens"] for l in lanes)
    ratio = lambda a, b: (b / a) if a and b else None
    decode_off = [l["decode_tok_s"] for l in off["lanes"] if l and l.get("decode_tok_s")]
    decode_on = [l["decode_tok_s"] for l in on["lanes"] if l and l.get("decode_tok_s")]
    mean = lambda v: sum(v) / len(v) if v else None
    return dict(identity="PASS" if ok else "FAIL", decode=ratio(mean(decode_off), mean(decode_on)),
                agg=ratio(off.get("agg_tok_s"), on.get("agg_tok_s")))


def cmd_compare(args):
    with open(args.off, encoding="utf-8") as stream:
        off = json.load(stream)
    with open(args.on, encoding="utf-8") as stream:
        on = json.load(stream)
    if off["concurrency"] != on["concurrency"] or off["max_tokens"] != on["max_tokens"]:
        raise SystemExit("compare: the two arms ran different bursts")
    row = compare(off, on)
    fmt = lambda v: "-" if v is None else "%.3f" % v
    name = args.engine or on.get("label", "engine")
    print("IDENTITY %s C=%d %s" % (name, on["concurrency"], row["identity"]))
    print("GAIN %s C=%d decode=%s agg=%s (%s / %s)" % (name, on["concurrency"], fmt(row["decode"]), fmt(row["agg"]),
                                                       on.get("label"), off.get("label")))
    return 0 if row["identity"] == "PASS" else 1


class _Fake(http.server.BaseHTTPRequestHandler):
    text = ["Hello", " world", "!"]
    receipt = {"draft_chain": {"chains": 2, "launched": 9, "kept": 5}}

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["temperature"] == 0 and body["stream"]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for piece in self.text:
            self.wfile.write(b"data: " + json.dumps({"choices": [{"text": piece}]}).encode() + b"\n\n")
        tail = {"choices": [], "usage": {"completion_tokens": len(self.text)}, "strix": self.receipt}
        self.wfile.write(b"data: " + json.dumps(tail).encode() + b"\n\ndata: [DONE]\n\n")

    def do_GET(self):  # readiness probe of the kits (GET /v1/models)
        body = json.dumps({"object": "list", "data": [{"id": "fake"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def selftest():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = "http://127.0.0.1:%d" % server.server_address[1]
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        def run(label, conc):
            out = os.path.join(tmp, label + ".json")
            rc = main(["run", "--url", url, "--model", "m", "--prompt", "p", "--label", label, "--out", out,
                       "--max-tokens", "3", "--concurrency", str(conc),
                       "--client-result", os.path.join(tmp, label + "-client.json")])
            with open(out, encoding="utf-8") as stream:
                return rc, json.load(stream), out
        rc, off, off_path = run("off", 2)
        if rc or off["completed"] != 2 or not off["lanes_equal"] or off["lanes"][0]["tokens"] != 3:
            failures.append("run off")
        if off["lanes"][0]["receipts"].get("draft_chain", {}).get("kept") != 5:
            failures.append("receipt capture")
        with open(os.path.join(tmp, "off-client.json"), encoding="utf-8") as stream:
            if json.load(stream) != {"completed": 2, "failed": 0}:
                failures.append("client contract")
        rc, on, on_path = run("on", 2)
        if compare(off, on)["identity"] != "PASS" or main(["compare", off_path, on_path]) != 0:
            failures.append("compare PASS")
        _Fake.text = ["Hello", " there", "!"]
        rc, bad, bad_path = run("bad", 2)
        if compare(off, bad)["identity"] != "FAIL" or main(["compare", off_path, bad_path]) != 1:
            failures.append("compare FAIL")
    server.shutdown()
    print("spec_identity selftest %s" % ("ok" if not failures else "FAIL: " + ", ".join(failures)))
    return 1 if failures else 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["--selftest"]:
        return selftest()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--url", required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--prompt-file")
    run.add_argument("--prompt")
    run.add_argument("--label", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--max-tokens", type=int, default=300)
    run.add_argument("--concurrency", type=int, default=1)
    run.add_argument("--timeout", type=float, default=240.0)
    run.add_argument("--body-extra", default="{}")
    run.add_argument("--client-result")
    run.add_argument("--warmup", type=int, default=1, help="short (16-token) requests before the burst (default 1)")
    fake = sub.add_parser("fake-server", help="deterministic local stream for kit self-tests (no engine)")
    fake.add_argument("--port", type=int, required=True)
    fake.add_argument("--text", default="Hello, world!", help="comma-free pieces separated by '|'")
    cmp_ = sub.add_parser("compare")
    cmp_.add_argument("off")
    cmp_.add_argument("on")
    cmp_.add_argument("--engine")
    args = parser.parse_args(argv)
    if args.command == "fake-server":
        _Fake.text = args.text.split("|")
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        try:
            http.server.ThreadingHTTPServer(("127.0.0.1", args.port), _Fake).serve_forever()
        except KeyboardInterrupt:
            pass
        return 0
    if args.command == "run":
        if args.concurrency < 1 or args.max_tokens < 1:
            raise SystemExit("--concurrency and --max-tokens must be positive")
        return cmd_run(args)
    return cmd_compare(args)


if __name__ == "__main__":
    sys.exit(main())
