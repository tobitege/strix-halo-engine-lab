#!/usr/bin/env python3
"""Qwen4 35B-A3B image tower: the checkpoint's model.visual.* safetensors -> the GGUF projector file the shared vision
adapter reads (src/qwen/vision/qwen_vision.hpp: general.architecture = clip, clip.projector_type = qwen3vl_merger).

Needs numpy only. BF16 bytes are copied unchanged; the Conv3d patch kernel [1152][3][2][16][16] is split along the
frame axis into v.patch_embd.weight (frame 0) and v.patch_embd.weight.1 (frame 1). Geometry from config.json
vision_config (models/qwen4-35b-a3b.toml [vision]); mean / std 0.5 from the processor.

  qwen4_visual_gguf.py IN.safetensors OUT.gguf
"""
import json
import struct
import sys

import numpy as np

GGUF_BF16 = 30
ALIGN = 32


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for name, t in header.items():
            if name == "__metadata__":
                continue
            if t["dtype"] != "BF16":
                raise SystemExit(f"{name}: dtype {t['dtype']}, expected BF16")
            a, b = t["data_offsets"]
            f.seek(base + a)
            data = np.frombuffer(f.read(b - a), dtype=np.uint16).reshape(t["shape"])
            out[name] = data
        return out


def tensor_map(st):
    layers = 1 + max(int(k.split(".")[3]) for k in st if k.startswith("model.visual.blocks."))
    v = "model.visual."
    out = []
    w = st[v + "patch_embed.proj.weight"]  # [1152][3][2][16][16]
    if w.ndim != 5 or w.shape[2] != 2:
        raise SystemExit("patch_embed.proj.weight must be [out][3][2][p][p]")
    out.append(("v.patch_embd.weight", np.ascontiguousarray(w[:, :, 0])))
    out.append(("v.patch_embd.weight.1", np.ascontiguousarray(w[:, :, 1])))
    out.append(("v.patch_embd.bias", st[v + "patch_embed.proj.bias"]))
    out.append(("v.position_embd.weight", st[v + "pos_embed.weight"]))
    names = {"norm1": "ln1", "norm2": "ln2", "attn.qkv": "attn_qkv", "attn.proj": "attn_out",
             "mlp.linear_fc1": "ffn_up", "mlp.linear_fc2": "ffn_down"}
    for l in range(layers):
        for src, dst in names.items():
            for kind in ("weight", "bias"):
                out.append((f"v.blk.{l}.{dst}.{kind}", st[f"{v}blocks.{l}.{src}.{kind}"]))
    for src, dst in (("merger.norm", "v.post_ln"), ("merger.linear_fc1", "mm.0"), ("merger.linear_fc2", "mm.2")):
        for kind in ("weight", "bias"):
            out.append((f"{dst}.{kind}", st[f"{v}{src}.{kind}"]))
    used = {f"{v}patch_embed.proj.weight", f"{v}patch_embed.proj.bias", f"{v}pos_embed.weight"}
    used |= {f"{v}blocks.{l}.{s}.{k}" for l in range(layers) for s in names for k in ("weight", "bias")}
    used |= {f"{v}{s}.{k}" for s in ("merger.norm", "merger.linear_fc1", "merger.linear_fc2") for k in ("weight", "bias")}
    extra = sorted(set(st) - used)
    if extra:
        raise SystemExit("unexpected tensors (DeepStack or another tower?): " + ", ".join(extra[:8]))
    return layers, out


def put_str(b, s):
    s = s.encode()
    b += struct.pack("<Q", len(s)) + s


def write_gguf(path, layers, tensors, meta_extra):
    w = tensors[3][1].shape[1]  # pos_embed [2304][1152]
    meta = [
        ("general.architecture", "str", "clip"),
        ("general.type", "str", "mmproj"),
        ("general.name", "str", "Qwen4-35B-A3B vision"),
        ("clip.projector_type", "str", "qwen3vl_merger"),
        ("clip.has_vision_encoder", "bool", True),
        ("clip.use_gelu", "bool", True),
        ("clip.vision.block_count", "u32", layers),
        ("clip.vision.embedding_length", "u32", w),
        ("clip.vision.feed_forward_length", "u32", dict(tensors)["v.blk.0.ffn_up.weight"].shape[0]),
        ("clip.vision.attention.head_count", "u32", meta_extra["heads"]),
        ("clip.vision.projection_dim", "u32", dict(tensors)["mm.2.weight"].shape[0]),
        ("clip.vision.patch_size", "u32", tensors[0][1].shape[-1]),
        ("clip.vision.spatial_merge_size", "u32", 2),
        ("clip.vision.attention.layer_norm_epsilon", "f32", 1e-6),
        ("clip.vision.image_mean", "f32arr", [0.5, 0.5, 0.5]),
        ("clip.vision.image_std", "f32arr", [0.5, 0.5, 0.5]),
        ("clip.vision.is_deepstack_layers", "boolarr", [False] * layers),
        ("general.source.url", "str", meta_extra["url"]),
        ("general.source.revision", "str", meta_extra["revision"]),
    ]
    b = bytearray(b"GGUF") + struct.pack("<IQQ", 3, len(tensors), len(meta))
    for key, kind, value in meta:
        put_str(b, key)
        if kind == "str":
            b += struct.pack("<I", 8); put_str(b, value)
        elif kind == "bool":
            b += struct.pack("<IB", 7, 1 if value else 0)
        elif kind == "u32":
            b += struct.pack("<II", 4, value)
        elif kind == "f32":
            b += struct.pack("<If", 6, value)
        elif kind == "f32arr":
            b += struct.pack("<IIQ", 9, 6, len(value)) + struct.pack(f"<{len(value)}f", *value)
        elif kind == "boolarr":
            b += struct.pack("<IIQ", 9, 7, len(value)) + bytes(1 if x else 0 for x in value)
    offset = 0
    for name, a in tensors:
        put_str(b, name)
        dims = list(reversed(a.shape))  # GGUF order: innermost first
        b += struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        b += struct.pack("<IQ", GGUF_BF16, offset)
        offset += (a.size * 2 + ALIGN - 1) // ALIGN * ALIGN
    b += b"\0" * ((-len(b)) % ALIGN)
    with open(path, "wb") as f:
        f.write(b)
        for _, a in tensors:
            raw = np.ascontiguousarray(a).tobytes()
            f.write(raw)
            f.write(b"\0" * ((-len(raw)) % ALIGN))


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    st = read_safetensors(sys.argv[1])
    layers, tensors = tensor_map(st)
    write_gguf(sys.argv[2], layers, tensors, {"heads": 16, "url": "https://huggingface.co/Qwen/Qwen4-35B-A3B",
                                               "revision": "c06f0c19d9411aba77f8d5948f69ae825c7161cb"})
    print(f"{sys.argv[2]}: {len(tensors)} tensors, {layers} blocks")


if __name__ == "__main__":
    main()
