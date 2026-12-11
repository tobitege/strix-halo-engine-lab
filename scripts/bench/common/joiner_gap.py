#!/usr/bin/env python3
"""Long prompt joining a running cohort: the decoding lanes' inter-token gap and the joiner's time to first token.

    joiner_gap.py --port P --incumbents N [--warm-events 8] [--incumbent-max-tokens 256] [--joiner-chars 20000]
                  [--joiner-max-tokens 16] [--body-extra JSON] [--tag NAME]

N streaming chat requests start together (greedy) and decode. Once every one has streamed --warm-events events,
one more request joins with a long generated prompt (numbered plain-text lines, about 4 characters per token). The
script prints ONE JSON line: the joiner's TTFT (submit to first streamed content), and over the admission window
(joiner submit to joiner first content) the incumbents' largest inter-event gap, their events in the window and the
gap before the window (steady decode). Ids: the server's strix-serve-request/v1 receipt lines carry the generated ids
of every request (serve_request_ids.py); the joiner and incumbent answers are also hashed here (text sha) so two arms
can be compared for identity. Standard library only; one OpenAI-compatible /v1/chat/completions server.
"""

import argparse
import hashlib
import http.client
import json
import threading
import time


def joiner_text(chars):
    words = ("river", "copper", "lantern", "meadow", "signal", "harbor", "violet", "engine", "orchard", "basalt")
    lines, n = [], 0
    while sum(len(x) + 1 for x in lines) < chars:
        lines.append(f"Line {n}: the {words[n % 10]} near the {words[(n * 7 + 3) % 10]} counts {n * 13 % 997}.")
        n += 1
    return "Read the log below, then answer with its last line number only.\n" + "\n".join(lines)


class Stream(threading.Thread):
    def __init__(self, port, content, max_tokens, extra):
        super().__init__(daemon=True)
        self.port, self.max_tokens, self.extra, self.content = port, max_tokens, extra, content
        self.events, self.text, self.error, self.submit = [], [], None, None

    def run(self):
        body = {"model": "default", "messages": [{"role": "user", "content": self.content}], "stream": True,
                "temperature": 0, "max_tokens": self.max_tokens}
        body.update(self.extra)
        try:
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=600)
            self.submit = time.monotonic()
            conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                self.error = f"http {resp.status}: {resp.read(300)!r}"
                return
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                for choice in json.loads(line[5:]).get("choices", []):
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        self.events.append(time.monotonic())
                        self.text.append(piece)
        except Exception as exc:  # reported in the JSON line
            self.error = repr(exc)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--incumbents", type=int, required=True)
    ap.add_argument("--warm-events", type=int, default=8)
    ap.add_argument("--incumbent-max-tokens", type=int, default=256)
    ap.add_argument("--joiner-chars", type=int, default=20000)
    ap.add_argument("--joiner-max-tokens", type=int, default=16)
    ap.add_argument("--body-extra", default="{}")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    extra = json.loads(a.body_extra)
    topics = ("a lighthouse", "a glacier", "a violin", "a desert town", "a beehive", "a comet", "a library", "a tide pool")
    inc = [Stream(a.port, f"Write a long, detailed story about {topics[k % len(topics)]}.", a.incumbent_max_tokens, extra)
           for k in range(a.incumbents)]
    for s in inc:
        s.start()
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline and not all(len(s.events) >= a.warm_events or s.error or not s.is_alive() for s in inc):
        time.sleep(0.005)
    joiner = Stream(a.port, joiner_text(a.joiner_chars), a.joiner_max_tokens, extra)
    joiner.start()
    joiner.join(600)
    for s in inc:
        s.join(600)
    out = {"tag": a.tag, "incumbents": a.incumbents, "joiner_chars": a.joiner_chars,
           "errors": [s.error for s in inc + [joiner] if s.error]}
    if joiner.events and joiner.submit is not None:
        t0, t1 = joiner.submit, joiner.events[0]
        gaps, before, in_window = [], [], 0
        for s in inc:
            ev = s.events
            for i in range(1, len(ev)):
                if ev[i] > t0 and ev[i - 1] < t1:
                    gaps.append(ev[i] - ev[i - 1])
                elif ev[i] <= t0:
                    before.append(ev[i] - ev[i - 1])
            in_window += sum(1 for t in ev if t0 < t <= t1)
        gaps.sort()
        before.sort()
        out.update({
            "joiner_ttft_ms": round((t1 - t0) * 1e3, 1),
            "incumbent_gap_max_ms": round(gaps[-1] * 1e3, 1) if gaps else None,
            "incumbent_events_in_window": in_window,
            "incumbent_gap_p50_before_ms": round(before[len(before) // 2] * 1e3, 1) if before else None,
            "incumbents_still_decoding_at_join": sum(1 for s in inc if s.events and s.events[-1] > t0),
        })
    out["joiner_text_sha"] = hashlib.sha256("".join(joiner.text).encode()).hexdigest()[:12]
    out["incumbent_text_sha"] = hashlib.sha256("|".join("".join(s.text) for s in inc).encode()).hexdigest()[:12]
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
