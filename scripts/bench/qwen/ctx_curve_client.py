#!/usr/bin/env python3
"""Served long-context curve: one streamed request per context length on an already running Qwen server.

  ctx_curve_client.py mkids BASE.ids OUTDIR --sizes 2K,4K,...,256K [--out-tokens 256]
      Writes OUTDIR/c<S>.ids (raw text continuation, no chat frame, so the answer runs to the token limit) of
      S - out_tokens prompt tokens, cycled from BASE.ids at a different offset per size (no shared prefix between
      sizes, so no prefix-cache hit), plus OUTDIR/warm.ids (1,024 tokens, its own offset).
  ctx_curve_client.py run --port P --ids-dir DIR --sizes ... [--max-tokens 256] [--deadline EPOCH] --out OUT.jsonl
      First a discarded warm-up request (warm.ids, 32 tokens), then one request per size, ascending, temperature 0,
      stream true. Per size one JSON line and one 'CURVE' text line: client TTFT, prompt tokens, cached_tokens,
      prefill tok/s (prompt / TTFT and the server's prefill_ms), decode tok/s ((n - 1) / (last - first token) and the
      server's decode_tokens_per_second), MTP accepted / proposed, a digest of the generated ids. A size whose
      predicted time no longer fits before --deadline is printed as SKIP (budget), not run.
Only the standard library.
"""
import argparse
import hashlib
import http.client
import json
import os
import sys
import time


def size_of(s):
    s = s.strip().upper()
    return int(s[:-1]) * 1024 if s.endswith("K") else int(s)


def rd(path):
    with open(path) as f:
        return [int(x) for x in f.read().split()]


def wr(path, ids):
    with open(path, "w") as f:
        f.write(" ".join(str(x) for x in ids) + "\n")


def cyc(body, off, n):
    return [body[(off + i) % len(body)] for i in range(n)]


def mkids(a):
    base = rd(a.base)
    body = base[3:]  # drop a leading chat header: raw continuation text only
    os.makedirs(a.outdir, exist_ok=True)
    for k, s in enumerate(a.sizes.split(",")):
        n = size_of(s)
        wr(os.path.join(a.outdir, f"c{n}.ids"), cyc(body, 997 * (k + 1) * 7 % len(body), n - a.out_tokens))
    wr(os.path.join(a.outdir, "warm.ids"), cyc(body, len(body) // 2, 1024))
    print("MKIDS", a.outdir, a.sizes, "out_tokens", a.out_tokens)


def find_key(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = find_key(v, key)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_key(v, key)
            if r is not None:
                return r
    return None


def request(port, ids, max_tokens, timeout):
    body = json.dumps({"prompt": ids, "max_tokens": max_tokens, "temperature": 0, "stream": True,
                       "return_token_ids": True}).encode()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    t0 = time.monotonic()
    conn.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
    resp = conn.getresponse()
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}: {resp.read()[:300]!r}")
    stamps, finals, buf = [], [], b""
    while True:
        line = resp.readline()
        if not line:
            break
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        now = time.monotonic()
        msg = json.loads(data)
        for ch in msg.get("choices") or []:
            if ch.get("text"):
                stamps.append(now)
        if "usage" in msg or "strix" in msg or "timings" in msg:
            finals.append(msg)
    conn.close()
    return t0, stamps, finals


def run(a):
    sizes = [size_of(s) for s in a.sizes.split(",")]
    out = open(a.out, "a")
    pf_rate, dc_rate = 2500.0, 40.0  # first-size prediction only (tok/s); replaced by measured values
    warm = rd(os.path.join(a.ids_dir, "warm.ids"))
    t0, st, fin = request(a.port, warm, 32, 300)
    print(f"WARM prompt={len(warm)} ttft_ms={1000 * (st[0] - t0) if st else -1:.0f} (discarded)", flush=True)
    for n in sizes:
        ids = rd(os.path.join(a.ids_dir, f"c{n}.ids"))
        need = 1.3 * (len(ids) / pf_rate + a.max_tokens / dc_rate) + 5
        left = a.deadline - time.time() if a.deadline else 1e9
        if need > left:
            print(f"SKIP ctx={n} predicted {need:.0f} s > {left:.0f} s left (budget)", flush=True)
            continue
        try:
            t0, st, fin = request(a.port, ids, a.max_tokens, max(60, left))
        except Exception as e:  # noqa: BLE001 - one line per failed size, the curve continues
            print(f"FAIL ctx={n} {type(e).__name__}: {str(e)[:200]}", flush=True)
            continue
        last = fin[-1] if fin else {}
        gen = find_key(last, "token_ids") or []
        r = {"ctx": n, "prompt": len(ids), "out": len(st), "ttft_ms": 1000 * (st[0] - t0) if st else None,
             "client_dec_tok_s": (len(st) - 1) / (st[-1] - st[0]) if len(st) > 1 and st[-1] > st[0] else None,
             "cached_tokens": find_key(last, "cached_tokens"), "prompt_tokens": find_key(last, "prompt_tokens"),
             "completion_tokens": find_key(last, "completion_tokens"),
             "prefill_ms": find_key(last, "prefill_ms"), "decode_ms": find_key(last, "decode_ms"),
             "server_dec_tok_s": find_key(last, "decode_tokens_per_second"),
             "mtp_accepted": find_key(last, "mtp_accepted"), "mtp_proposed": find_key(last, "mtp_proposed"),
             "ids_sha": hashlib.sha256(" ".join(map(str, gen)).encode()).hexdigest()[:12] if gen else None}
        r["client_pf_tok_s"] = len(ids) / (r["ttft_ms"] / 1000) if r["ttft_ms"] else None
        r["server_pf_tok_s"] = len(ids) / (r["prefill_ms"] / 1000) if r["prefill_ms"] else None
        out.write(json.dumps(r) + "\n")
        out.flush()
        f = lambda v, p=1: "-" if v is None else f"{v:.{p}f}"  # noqa: E731
        print(f"CURVE ctx={n} prompt={len(ids)} cached={r['cached_tokens']} ttft_ms={f(r['ttft_ms'], 0)} "
              f"pf_tok_s={f(r['client_pf_tok_s'])} srv_pf_ms={f(r['prefill_ms'], 0)} srv_pf_tok_s={f(r['server_pf_tok_s'])} "
              f"out={r['out']} dec_tok_s={f(r['client_dec_tok_s'])} srv_dec_tok_s={f(r['server_dec_tok_s'])} "
              f"mtp={r['mtp_accepted']}/{r['mtp_proposed']} ids={r['ids_sha']}", flush=True)
        if r["client_pf_tok_s"]:
            pf_rate = r["client_pf_tok_s"]
        if r["client_dec_tok_s"]:
            dc_rate = r["client_dec_tok_s"]
    return 0


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mkids")
    m.add_argument("base")
    m.add_argument("outdir")
    m.add_argument("--sizes", required=True)
    m.add_argument("--out-tokens", type=int, default=256)
    r = sub.add_parser("run")
    r.add_argument("--port", type=int, required=True)
    r.add_argument("--ids-dir", required=True)
    r.add_argument("--sizes", required=True)
    r.add_argument("--max-tokens", type=int, default=256)
    r.add_argument("--deadline", type=float, default=0)
    r.add_argument("--out", required=True)
    a = p.parse_args()
    return mkids(a) if a.cmd == "mkids" else run(a)


if __name__ == "__main__":
    sys.exit(main())
