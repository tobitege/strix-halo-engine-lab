#!/usr/bin/env python3
"""Dump post-RoPE Q/K and cache V from the CPU Qwen reference (BF16 cache, FP32 Q)."""

import argparse
from pathlib import Path
import struct

import numpy as np

from ref_forward import Model, linear, rms


def bf16(x):
    bits = x.astype("<f4").view("<u4")
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype("<u2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("ids", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=[3])
    args = parser.parse_args()
    ids = [int(token) for token in args.ids.read_text().replace(",", " ").split()]
    model = Model(args.gguf)
    layers = set(args.layers)
    if any(layer < 0 or layer >= model.L or not model.is_attn(layer) for layer in layers):
        parser.error("--layers must name full-attention layers")
    args.out.mkdir(parents=True, exist_ok=True)
    positions = np.arange(len(ids))
    x = model.embed(ids)
    for layer in range(max(layers) + 1):
        if layer in layers:
            name = f"blk.{layer}"
            g, d = model.g, model.hd
            h = rms(x, g.full(f"{name}.attn_norm.weight"), model.eps)
            q = linear(g, h, f"{name}.attn_q.weight").reshape(len(ids), model.nh, 2 * d)[..., :d]
            k = linear(g, h, f"{name}.attn_k.weight").reshape(len(ids), model.nkv, d)
            v = linear(g, h, f"{name}.attn_v.weight").reshape(k.shape)
            q = model.rope(rms(q, g.full(f"{name}.attn_q_norm.weight"), model.eps), positions)
            k = model.rope(rms(k, g.full(f"{name}.attn_k_norm.weight"), model.eps), positions)
            path = args.out / f"layer-{layer}.kv"
            with path.open("wb") as stream:
                stream.write(struct.pack("<4s4I", b"KVQ1", len(ids), model.nkv, model.nh, d))
                bf16(k).tofile(stream)
                bf16(v).tofile(stream)
                q.astype("<f4").tofile(stream)
            print(path, flush=True)
        if layer < max(layers):
            x = model.layer(layer, x, positions)
            print(f"completed layer {layer}", flush=True)


if __name__ == "__main__":
    main()
