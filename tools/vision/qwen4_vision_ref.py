#!/usr/bin/env python3
"""Independent numpy (FP64) forward of the Qwen4 35B-A3B image tower and merger from the checkpoint's model.visual.*
safetensors, written from the model definition (transformers Qwen-VL class: learned positions resampled with linspace,
2D rotary, pre-norm blocks with LayerNorm, GELU-tanh MLP; merger LayerNorm, 2x2 slot-major merge, GELU, linear).
It reads the tower input (patches in merge-block order) that strix-qwen4-vision writes, so it checks the conversion,
the binding, the positions, the tower and the merger; the processor (resize) is checked separately.

  qwen4_vision_ref.py VISUAL.safetensors PATCHES.f32 GRID.u32 OURS_ROWS.f32 [OURS_HIDDEN.f32]
Prints per-row cosine minimum / mean and relative L2 of the rows (and of the hidden rows when given).
"""
import json
import struct
import sys

import numpy as np


def load(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for k, t in h.items():
            if k == "__metadata__":
                continue
            a, b = t["data_offsets"]
            f.seek(base + a)
            raw = np.frombuffer(f.read(b - a), dtype=np.uint16).astype(np.uint32) << 16
            out[k[len("model.visual."):]] = raw.view(np.float32).astype(np.float64).reshape(t["shape"])
        return out


def layernorm(x, w, b, eps=1e-6):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


def gelu(x):
    from math import erf
    return 0.5 * x * (1.0 + np.vectorize(erf)(x / np.sqrt(2.0)))


def torch_linspace(end, n):
    if n == 1:
        return np.zeros(1, np.float32)
    step = np.float32(end) / np.float32(n - 1)
    i = np.arange(n, dtype=np.float32)
    lo = i * step
    hi = np.float32(end) - (np.float32(n - 1) - i) * step
    return np.where(np.arange(n) < n // 2, lo, hi).astype(np.float32)


def main():
    if len(sys.argv) < 5:
        raise SystemExit(__doc__)
    w = load(sys.argv[1])
    gh, gw = np.fromfile(sys.argv[3], dtype=np.uint32).tolist()
    W = w["pos_embed.weight"].shape[1]
    patches = np.fromfile(sys.argv[2], dtype=np.float32).astype(np.float64).reshape(gh * gw, -1)
    m = 2
    # patch coordinates in merge-block order
    ys, xs = [], []
    for by in range(gh // m):
        for bx in range(gw // m):
            for dy in range(m):
                for dx in range(m):
                    ys.append(by * m + dy); xs.append(bx * m + dx)
    ys, xs = np.array(ys), np.array(xs)
    pw = w["patch_embed.proj.weight"].reshape(W, -1)  # (c, t, y, x)
    x = patches @ pw.T + w["patch_embed.proj.bias"]
    # learned positions
    G = int(round(np.sqrt(w["pos_embed.weight"].shape[0])))
    hy, wx = torch_linspace(G - 1, gh), torch_linspace(G - 1, gw)
    fy, fx = hy[ys].astype(np.float64), wx[xs].astype(np.float64)
    y0, x0 = np.floor(fy).astype(int), np.floor(fx).astype(int)
    y1, x1 = np.minimum(np.ceil(fy).astype(int), G - 1), np.minimum(np.ceil(fx).astype(int), G - 1)
    dy, dx = (fy - y0)[:, None], (fx - x0)[:, None]
    P = w["pos_embed.weight"]
    x = x + P[y0 * G + x0] * (1 - dy) * (1 - dx) + P[y0 * G + x1] * (1 - dy) * dx + P[y1 * G + x0] * dy * (1 - dx) + P[y1 * G + x1] * dy * dx
    # rotary
    heads = 16
    D = W // heads
    dim = D // 2
    inv = 1.0 / (10000.0 ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
    emb = np.concatenate([ys[:, None] * inv, xs[:, None] * inv], axis=1)
    emb = np.concatenate([emb, emb], axis=1)
    cos, sin = np.cos(emb)[:, None, :], np.sin(emb)[:, None, :]

    def rot(t):
        h = t.shape[-1] // 2
        return t * cos + np.concatenate([-t[..., h:], t[..., :h]], axis=-1) * sin

    L = 1 + max(int(k.split(".")[1]) for k in w if k.startswith("blocks."))
    N = x.shape[0]
    for l in range(L):
        b = lambda n: w[f"blocks.{l}.{n}"]
        h = layernorm(x, b("norm1.weight"), b("norm1.bias"))
        qkv = (h @ b("attn.qkv.weight").T + b("attn.qkv.bias")).reshape(N, 3, heads, D)
        q, k, v = rot(qkv[:, 0]), rot(qkv[:, 1]), qkv[:, 2]
        s = np.einsum("qhd,khd->hqk", q, k) / np.sqrt(D)
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        o = np.einsum("hqk,khd->qhd", s, v).reshape(N, W)
        x = x + o @ b("attn.proj.weight").T + b("attn.proj.bias")
        h = layernorm(x, b("norm2.weight"), b("norm2.bias"))
        h = gelu_tanh(h @ b("mlp.linear_fc1.weight").T + b("mlp.linear_fc1.bias"))
        x = x + h @ b("mlp.linear_fc2.weight").T + b("mlp.linear_fc2.bias")
    hidden = layernorm(x, w["merger.norm.weight"], w["merger.norm.bias"])
    z = hidden.reshape(-1, 4 * W) @ w["merger.linear_fc1.weight"].T + w["merger.linear_fc1.bias"]
    rows = gelu(z) @ w["merger.linear_fc2.weight"].T + w["merger.linear_fc2.bias"]

    def report(name, ref, ours):
        ours = ours.reshape(ref.shape).astype(np.float64)
        cos_r = (ref * ours).sum(1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(ours, axis=1))
        rel = np.linalg.norm(ref - ours) / np.linalg.norm(ref)
        print(f"{name}: rows {ref.shape[0]} cos min {cos_r.min():.7f} mean {cos_r.mean():.7f} rel_l2 {rel:.3e}")
        return cos_r.min(), rel

    worst = report("rows", rows, np.fromfile(sys.argv[4], dtype=np.float32))
    if len(sys.argv) > 5:
        report("hidden", hidden, np.fromfile(sys.argv[5], dtype=np.float32))
    ok = worst[0] >= 0.99999 and worst[1] <= 1e-3
    print("GATE", "PASS" if ok else "FAIL", "(host FP32 vs FP64 reference: cos min >= 0.99999, rel_l2 <= 1e-3)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
